import os
import numpy as np
import cv2
import time
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import pyiqa 
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用黑体显示中文
plt.rcParams['axes.unicode_minus'] = False    # 正常显示负号
def safe_imread(path):
    try:
        img_bytes = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("解码失败，可能是非图像文件")
        return img
    except Exception as e:
        print(f"[错误] 无法读取图像: {path}\n原因: {e}")
        return None

# 无参考评价指标：FADE 
def calculate_fade_proxy(img_bgr):
    img = img_bgr.astype(np.float32) / 255.0
    dark = np.min(img, axis=2)
    v = np.max(img, axis=2)
    s = (v - dark) / (v + 1e-6)
    proxy_score = (np.mean(dark) / (np.mean(s) + 0.2)) * 1.5
    return proxy_score

# 核心算法：DCGLP 
class DCGLP:
    def __init__(self, patch_ratio=0.01, t_min=0.05, gf_r=40, gf_eps=1e-3, sky_thresh=0.07, sky_pct=10):
        self.patch_ratio = patch_ratio
        self.t_min = t_min
        self.gf_r = gf_r
        self.gf_eps = gf_eps
        self.sky_thresh = sky_thresh
        self.sky_pct = sky_pct

    def _guided_filter(self, p, I):
        mean_I = cv2.boxFilter(I, cv2.CV_64F, (self.gf_r, self.gf_r))
        mean_p = cv2.boxFilter(p, cv2.CV_64F, (self.gf_r, self.gf_r))
        mean_Ip = cv2.boxFilter(I * p, cv2.CV_64F, (self.gf_r, self.gf_r))
        cov_Ip = mean_Ip - mean_I * mean_p

        mean_II = cv2.boxFilter(I * I, cv2.CV_64F, (self.gf_r, self.gf_r))
        var_I = mean_II - mean_I * mean_I

        a = cov_Ip / (var_I + self.gf_eps)
        b = mean_p - a * mean_I

        mean_a = cv2.boxFilter(a, cv2.CV_64F, (self.gf_r, self.gf_r))
        mean_b = cv2.boxFilter(b, cv2.CV_64F, (self.gf_r, self.gf_r))

        return mean_a * I + mean_b

    def _estimate_A(self, I):
        gray = np.min(I, axis=2)
        num_pixels = max(1, int(gray.size * 0.001))
        indices = np.argpartition(gray.ravel(), -num_pixels)[-num_pixels:]
        indices_2d = np.unravel_index(indices, gray.shape)
        return np.mean(I[indices_2d], axis=0)

    def _windowed_grad(self, d):
        grad_x = cv2.Sobel(d, cv2.CV_64F, 1, 0, ksize=1)
        grad_y = cv2.Sobel(d, cv2.CV_64F, 0, 1, ksize=1)
        grad = np.abs(grad_x) + np.abs(grad_y)
        return cv2.GaussianBlur(grad, (0, 0), 1.5)

    def run(self, I):
        H_dim, W_dim = I.shape[:2]
        win_size = (max(3, int(min(H_dim, W_dim) * self.patch_ratio)),
                    max(3, int(min(H_dim, W_dim) * self.patch_ratio)))

        A = self._estimate_A(I)
        I_norm = I / (A + 1e-6)
        d = np.min(I_norm, axis=2)

        grad_d = self._windowed_grad(d) + 1e-6

        S = 1.0 / grad_d
        H = d / grad_d

        E_S = cv2.boxFilter(S, cv2.CV_64F, win_size)
        E_H = cv2.boxFilter(H, cv2.CV_64F, win_size)
        E_SS = cv2.boxFilter(S**2, cv2.CV_64F, win_size)
        E_SH = cv2.boxFilter(S * H, cv2.CV_64F, win_size)

        k = (E_SH - E_S * E_H + 1e-6) / (E_SS - E_S**2 + 1e-6)
        t_raw = 1.0 / (k + 1.0)

        grad_var = cv2.boxFilter(grad_d**2, cv2.CV_64F, win_size) - cv2.boxFilter(grad_d, cv2.CV_64F, win_size)**2
        sky_mask = (grad_var < self.sky_thresh) & (d > np.percentile(d, 80))

        non_sky_t = t_raw[~sky_mask]
        if len(non_sky_t) > 0:
            sky_t = np.percentile(non_sky_t, self.sky_pct)
            t_raw[sky_mask] = sky_t

        gray = cv2.cvtColor(I.astype(np.float32), cv2.COLOR_BGR2GRAY)
        t_final = self._guided_filter(t_raw, gray)
        t_final = np.clip(t_final, self.t_min, 1.0)

        J = (I - A) / np.expand_dims(t_final, axis=2) + A
        return np.clip(J, 0, 1), t_final

# 全局大气光 A 的统计提取
def get_official_A(I, patch_size):
    dark_c = np.min(I, axis=2)
    kernel = np.ones((patch_size, patch_size), np.uint8)
    dark_channel = cv2.erode(dark_c, kernel)
    k_val = max(1, int(I.shape[0] * I.shape[1] * 0.001))
    threshold = np.partition(dark_channel.ravel(), -k_val)[-k_val]
    return np.median(I[dark_channel >= threshold], axis=0)

class DCP:
    def __init__(self, patch_size=15, omega=0.95, t_min=0.1):
        self.patch_size, self.omega, self.t_min = patch_size, omega, t_min
    def run(self, I, A):
        I_norm = I / (A + 1e-6)
        min_c = np.min(I_norm, axis=2)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (self.patch_size, self.patch_size))
        dark = cv2.erode(min_c, kernel)
        t_raw = 1.0 - self.omega * dark
        gray = cv2.cvtColor(I.astype(np.float32), cv2.COLOR_BGR2GRAY)
        t_final = np.clip(DCGLP(gf_r=self.patch_size * 4, gf_eps=1e-3)._guided_filter(t_raw, gray), self.t_min, 1.0)
        return np.clip((I - A) / np.expand_dims(t_final, axis=2) + A, 0, 1), t_final

class ROP:
    def __init__(self, t_min=0.05): self.t_min = t_min
    def run(self, I, A):
        diff = I - A
        norm_A = np.linalg.norm(A) + 1e-6
        t_raw = 1.0 + np.sum(diff * A, axis=2) / (norm_A ** 2)
        t_final = np.clip(cv2.GaussianBlur(t_raw, (7, 7), 1.5), self.t_min, 1.0)
        return np.clip((I - A) / np.expand_dims(t_final, axis=2) + A, 0, 1), t_final

class SLP:
    def __init__(self, patch_ratio=0.01, t_min=0.05):
        self.patch_ratio, self.t_min = patch_ratio, t_min
    def run(self, I, A):
        H_dim, W_dim = I.shape[:2]
        win_size = (max(3, int(min(H_dim, W_dim) * self.patch_ratio)), max(3, int(min(H_dim, W_dim) * self.patch_ratio)))
        I_norm = I / (A + 1e-6)
        V, min_c = np.max(I_norm, axis=2) + 1e-6, np.min(I_norm, axis=2)
        X, Y = 1.0 / V, 1.0 - min_c / V
        E_X, E_Y = cv2.boxFilter(X, cv2.CV_64F, win_size), cv2.boxFilter(Y, cv2.CV_64F, win_size)
        E_XX, E_XY = cv2.boxFilter(X**2, cv2.CV_64F, win_size), cv2.boxFilter(X * Y, cv2.CV_64F, win_size)
        Cov_XY, Var_X = E_XY - E_X * E_Y, E_XX - E_X**2 + 1e-6
        k = Cov_XY / Var_X
        b = E_Y - k * E_X
        t_raw = 1.0 - k / (1.0 - np.clip(b, 0, 0.99) + 1e-6)
        gray = cv2.cvtColor(I.astype(np.float32), cv2.COLOR_BGR2GRAY)
        t_final = np.clip(DCGLP(gf_r=win_size[0]*4, gf_eps=1e-3)._guided_filter(t_raw, gray), self.t_min, 1.0)
        return np.clip((I - A) / np.expand_dims(t_final, axis=2) + A, 0, 1), t_final

# 修正后的 AOD-Net 基线
class AODNetModel(nn.Module):
    def __init__(self):
        super(AODNetModel, self).__init__()
        self.conv1 = nn.Conv2d(3, 3, 1, 1)
        self.conv2 = nn.Conv2d(3, 3, 3, 1, 1)
        self.conv3 = nn.Conv2d(6, 3, 5, 1, 2)
        self.conv4 = nn.Conv2d(6, 3, 7, 1, 3)
        self.conv5 = nn.Conv2d(12, 3, 3, 1, 1)
        self.b_relu = nn.ReLU()

    def forward(self, x):
        x1 = self.b_relu(self.conv1(x))
        x2 = self.b_relu(self.conv2(x1))
        x3 = self.b_relu(self.conv3(torch.cat((x1, x2), 1)))
        x4 = self.b_relu(self.conv4(torch.cat((x2, x3), 1)))
        # 关键修复：去掉 K 估计后的 ReLU，允许负值（论文原始设计）
        k = self.conv5(torch.cat((x1, x2, x3, x4), 1))
        # 输出 = K * I - K + 1
        out = k * x - k + 1.0
        return out

class AODNetBaseline:
    def __init__(self, weight_path):
        """
        weight_path: AOD-Net 预训练权重文件路径（.pth）
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AODNetModel().to(self.device)
        if not os.path.exists(weight_path):
            raise FileNotFoundError(f"AOD-Net 权重文件不存在: {weight_path}")
        self.model.load_state_dict(torch.load(weight_path, map_location=self.device))
        self.model.eval()

    def run(self, I):
        """
        I: 输入图像，范围 [0,1]，BGR 格式（与 OpenCV 一致）
        返回: (去雾图像 [0,1] RGB?, 透射率占位图)
        """
        # 1. BGR → RGB (AOD-Net 基于 RGB 训练)
        I_rgb = cv2.cvtColor((I * 255).astype(np.uint8), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # 2. 转换为 tensor
        img_tensor = torch.from_numpy(I_rgb).float().permute(2, 0, 1).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output_tensor = self.model(img_tensor)

        out_img = output_tensor.squeeze().cpu().numpy().transpose(1, 2, 0)
        out_img = np.clip(out_img, 0, 1)

        t_dummy = np.ones_like(I[:, :, 0]) * 0.5
        return out_img, t_dummy

# 真实场景双重无参考评估入口 (NIQE + FADE)
def benchmark_real_world(img_path, aod_weight_path, num_runs=1):
    """
    img_path: 输入有雾图像路径
    aod_weight_path: AOD-Net 预训练权重路径（.pth 文件）
    """
    print("=" * 75)
    print(" 统计建模大赛：真实场景无参考双指标测试 (RUSH/真实雾)".center(60))
    print("=" * 75)
    
    img_bgr = safe_imread(img_path)
    if img_bgr is None: return
    img = img_bgr.astype(np.float64) / 255.0
    I = img.copy()
    H_dim, W_dim = I.shape[:2]
    patch_size_glp = int(round(0.01 * np.sqrt(H_dim * W_dim)))
    win_size_glp = (patch_size_glp, patch_size_glp)
    A_shared = get_official_A(I, patch_size_glp)

    results = {}
    
    # 运行各算法
    print("正在运行 DCGLP ...")
    results['DCGLP'] = {'J': DCGLP().run(I.copy())[0], 't': DCGLP().run(I.copy())[1]}
    print("正在运行 DCP ...")
    results['DCP'] = {'J': DCP().run(I.copy(), A_shared)[0], 't': DCP().run(I.copy(), A_shared)[1]}
    print("正在运行 ROP ...")
    results['ROP'] = {'J': ROP().run(I.copy(), A_shared)[0], 't': ROP().run(I.copy(), A_shared)[1]}
    print("正在运行 SLP ...")
    results['SLP'] = {'J': SLP().run(I.copy(), A_shared)[0], 't': SLP().run(I.copy(), A_shared)[1]}
    print("正在运行 AOD-Net ...")
    aod = AODNetBaseline(aod_weight_path)
    results['AOD-Net'] = {'J': aod.run(I.copy())[0], 't': aod.run(I.copy())[1]}

    # 运行 GLP
    print("正在运行 GLP ...")
    I_copy = I.copy()
    AA = np.ones_like(I_copy) * A_shared
    grad_x = cv2.Sobel(I_copy, cv2.CV_64F, 1, 0, ksize=1) / 2.0  
    grad_y = cv2.Sobel(I_copy, cv2.CV_64F, 0, 1, ksize=1) / 2.0
    FXY = np.sqrt(grad_x**2 + grad_y**2) * 1.0 + 0.01 / 255.0
    ksize = patch_size_glp if patch_size_glp % 2 == 1 else patch_size_glp + 1
    FXY = cv2.GaussianBlur(FXY, (ksize, ksize), 0.5)
    Y, X = I_copy / FXY, AA / FXY      
    E_X = np.mean([cv2.boxFilter(X[..., c], cv2.CV_64F, win_size_glp) for c in range(3)], axis=0)
    E_Y = np.mean([cv2.boxFilter(Y[..., c], cv2.CV_64F, win_size_glp) for c in range(3)], axis=0)
    E_XX = np.mean([cv2.boxFilter(X[..., c]**2, cv2.CV_64F, win_size_glp) for c in range(3)], axis=0)
    E_XY = np.mean([cv2.boxFilter(X[..., c] * Y[..., c], cv2.CV_64F, win_size_glp) for c in range(3)], axis=0)
    E_YY = np.mean([cv2.boxFilter(Y[..., c]**2, cv2.CV_64F, win_size_glp) for c in range(3)], axis=0)
    Cov_XY, Var_X, Var_Y = E_XY - E_X * E_Y, E_XX - E_X**2, E_YY - E_Y**2
    k = Cov_XY / (Var_X + 1e-6)
    t_glp = np.clip(1.0 - k, 0.05, 1.0)
    if np.any(Var_Y / (E_YY + 1e-6) > 0.07):
        t_sl = t_glp[Var_Y / (E_YY + 1e-6) > 0.07]
        t_glp = np.clip(t_glp, np.mean(t_sl[t_sl < np.percentile(t_sl, 10)]) if np.any(t_sl < np.percentile(t_sl, 10)) else 0.05, 1.0)
    t_glp = DCGLP(gf_r=4*patch_size_glp, gf_eps=0.01)._guided_filter(t_glp, cv2.cvtColor(I_copy.astype(np.float32), cv2.COLOR_BGR2GRAY))
    results['GLP'] = {'J': np.clip((I_copy - AA) / (np.expand_dims(t_glp, axis=2)**0.8) + AA, 0, 1), 't': t_glp}

    os.makedirs("fade_eval_images", exist_ok=True)
    cv2.imwrite("fade_eval_images/Input.png", img_bgr)
    for name in results:
        if name == 'AOD-Net':
            out_bgr = cv2.cvtColor((results[name]['J'] * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            cv2.imwrite(f"fade_eval_images/{name}.png", out_bgr)
        else:
            cv2.imwrite(f"fade_eval_images/{name}.png", (results[name]['J'] * 255).astype(np.uint8))

    # ===================== 计算 NIQE 与 FADE 双重无参考指标 =====================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    niqe_metric = pyiqa.create_metric('niqe', device=device) 
    
    print(f"\n[提示] 两个无参考指标（NIQE / FADE）均为：数值越小，代表图像越清晰自然。")
    print(f"[提示] FADE 为纯 Python 代理映射值。官方严格分数请使用 fade_eval_images 文件夹中的图像在 MATLAB 运行。")
    
    models_order = ['DCP', 'ROP', 'SLP', 'GLP', 'AOD-Net', 'DCGLP']
    print("-" * 55)
    print(f"{'Method':<12} | {'NIQE (↓更优)':<15} | {'FADE_Proxy (↓更优)':<15}")
    print("-" * 55)

    results['Input'] = {'J': img}
    models_order_with_input = ['Input'] + models_order
    
    for name in models_order_with_input:
        if name == 'AOD-Net':
        
            j_rgb = results[name]['J']
        elif name == 'Input':
    
            j_rgb = cv2.cvtColor((results[name]['J'] * 255).astype(np.uint8), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        else:
            j_rgb = cv2.cvtColor((results[name]['J'] * 255).astype(np.uint8), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        
        j_tensor = torch.from_numpy(j_rgb).float().permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.no_grad():
            niqe_val = niqe_metric(j_tensor).item()
        results[name]['niqe'] = niqe_val
        
        # 计算 FADE_Proxy 
        if name == 'AOD-Net':
            j_bgr = cv2.cvtColor((results[name]['J'] * 255).astype(np.uint8), cv2.COLOR_RGB2BGR).astype(np.float32) / 255.0
        else:
            j_bgr = results[name]['J']
        fade_val = calculate_fade_proxy(j_bgr)
        results[name]['fade'] = fade_val
        
        if name == 'Input':
            print(f"{name:<12} | {niqe_val:<15.4f} | {fade_val:<15.4f} (原始有雾)")
            print("-" * 55)
        else:
            print(f"{name:<12} | {niqe_val:<15.4f} | {fade_val:<15.4f}")
            
    print("=" * 75)

    # ===================== 绘制带有双重指标的完美对称网格 =====================
    def to_rgb_for_display(img_array, is_rgb=False):
        """将图像转换为 RGB 用于 matplotlib 显示"""
        if is_rgb:
            return (img_array * 255).astype(np.uint8)
        else:
            return cv2.cvtColor((img_array * 255).astype(np.uint8), cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(24, 8))
    
    for i, model_name in enumerate(models_order):
        # 第一行：画透射率图
        plt.subplot(2, 6, i + 1)
        if model_name == 'AOD-Net':
            # AOD-Net 的透射率图为占位，在标题中说明
            plt.imshow(results[model_name]['t'], cmap="gray", vmin=0, vmax=1)
            plt.title(f"{model_name}\n(占位透射率)")
        else:
            plt.imshow(results[model_name]['t'], cmap="jet", vmin=0, vmax=1)
            plt.title(f"{model_name}\nTransmission")
        plt.axis("off")

        plt.subplot(2, 6, i + 7) 
        if model_name == 'AOD-Net':
            # AOD-Net 输出为 RGB，直接显示
            plt.imshow(to_rgb_for_display(results[model_name]['J'], is_rgb=True))
        else:
            plt.imshow(to_rgb_for_display(results[model_name]['J'], is_rgb=False))
        
        n_val = results[model_name]['niqe']
        f_val = results[model_name]['fade']
        plt.title(f"NIQE: {n_val:.2f} | FADE: {f_val:.2f}")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig("real_world_noref_metrics.png", dpi=300, bbox_inches="tight")
    plt.show()
if __name__ == '__main__':
    # 根据实际路径修改以下参数或循环统计
    hazy_image_path = r"[已隐去]\Desktop\tongji\参考GLP\hazy images\lviv_input.png"
    aod_weight_path = r"[已隐去]\Desktop\tongji\main\final_model.pth"
    benchmark_real_world(hazy_image_path, aod_weight_path)