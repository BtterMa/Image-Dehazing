import numpy as np
import cv2
import time
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as calculate_psnr
from skimage.metrics import structural_similarity as calculate_ssim

# ==========================================
# 辅助函数：安全读取图像
# ==========================================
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

# ==========================================
# 核心算法：DCGLP (暗通道梯度线先验 - 本文方法)
# ==========================================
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

# ==========================================
# 官方基线工具：全局大气光 A 的统计提取
# ==========================================
def get_official_A(I, patch_size):
    dark_c = np.min(I, axis=2)
    kernel = np.ones((patch_size, patch_size), np.uint8)
    dark_channel = cv2.erode(dark_c, kernel)
    
    num_pixels = I.shape[0] * I.shape[1]
    k_val = max(1, int(num_pixels * 0.001))
    threshold = np.partition(dark_channel.ravel(), -k_val)[-k_val]
    
    mask = dark_channel >= threshold
    A = np.median(I[mask], axis=0)
    return A

# ==========================================
# 对比基线 1：DCP (暗通道先验, He et al., 2011)
# ==========================================
class DCP:
    def __init__(self, patch_size=15, omega=0.95, t_min=0.1):
        self.patch_size = patch_size
        self.omega = omega
        self.t_min = t_min

    def run(self, I, A):
        I_norm = I / (A + 1e-6)
        min_c = np.min(I_norm, axis=2)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (self.patch_size, self.patch_size))
        dark = cv2.erode(min_c, kernel)
        
        t_raw = 1.0 - self.omega * dark
        gray = cv2.cvtColor(I.astype(np.float32), cv2.COLOR_BGR2GRAY)
        gf = DCGLP(gf_r=self.patch_size * 4, gf_eps=1e-3)
        t_final = gf._guided_filter(t_raw, gray)
        t_final = np.clip(t_final, self.t_min, 1.0)
        
        J = (I - A) / np.expand_dims(t_final, axis=2) + A
        return np.clip(J, 0, 1), t_final

# ==========================================
# 对比基线 2：ROP (秩一先验, Liu et al., 2023)
# ==========================================
class ROP:
    def __init__(self, t_min=0.05):
        self.t_min = t_min

    def run(self, I, A):
        diff = I - A
        norm_A = np.linalg.norm(A) + 1e-6
        projection = np.sum(diff * A, axis=2) / (norm_A ** 2)
        
        t_raw = 1.0 + projection
        t_raw = cv2.GaussianBlur(t_raw, (7, 7), 1.5)
        t_final = np.clip(t_raw, self.t_min, 1.0)
        
        J = (I - A) / np.expand_dims(t_final, axis=2) + A
        return np.clip(J, 0, 1), t_final

# ==========================================
# 对比基线 3：SLP (饱和线先验, Ling et al., 2023)
# ==========================================
class SLP:
    def __init__(self, patch_ratio=0.01, t_min=0.05):
        self.patch_ratio = patch_ratio
        self.t_min = t_min

    def run(self, I, A):
        H_dim, W_dim = I.shape[:2]
        win_size = (max(3, int(min(H_dim, W_dim) * self.patch_ratio)),
                    max(3, int(min(H_dim, W_dim) * self.patch_ratio)))
        
        I_norm = I / (A + 1e-6)
        V = np.max(I_norm, axis=2) + 1e-6
        min_c = np.min(I_norm, axis=2)
        S = 1.0 - min_c / V
        
        X = 1.0 / V
        Y = S
        
        E_X = cv2.boxFilter(X, cv2.CV_64F, win_size)
        E_Y = cv2.boxFilter(Y, cv2.CV_64F, win_size)
        E_XX = cv2.boxFilter(X**2, cv2.CV_64F, win_size)
        E_XY = cv2.boxFilter(X * Y, cv2.CV_64F, win_size)
        
        Cov_XY = E_XY - E_X * E_Y
        Var_X = E_XX - E_X**2 + 1e-6
        
        k = Cov_XY / Var_X
        b = E_Y - k * E_X
        
        t_raw = 1.0 - k / (1.0 - np.clip(b, 0, 0.99) + 1e-6)
        
        gray = cv2.cvtColor(I.astype(np.float32), cv2.COLOR_BGR2GRAY)
        gf = DCGLP(gf_r=win_size[0]*4, gf_eps=1e-3)
        t_final = gf._guided_filter(t_raw, gray)
        t_final = np.clip(t_final, self.t_min, 1.0)
        
        J = (I - A) / np.expand_dims(t_final, axis=2) + A
        return np.clip(J, 0, 1), t_final

# ==========================================
# 实验评测与全家福可视化入口
# ==========================================
def benchmark(img_path, gt_path=None, num_runs=3):
    print("=" * 60)
    print(" 统计建模大赛主实验与对比实验基准测试 ".center(50))
    print("=" * 60)
    
    # 1. 图像准备
    img_bgr = safe_imread(img_path)
    if img_bgr is None: return
    img = img_bgr.astype(np.float64) / 255.0
    I = img.copy()
    H_dim, W_dim = I.shape[:2]
    
    patch_size_glp = int(round(0.01 * np.sqrt(H_dim * W_dim)))
    win_size_glp = (patch_size_glp, patch_size_glp)
    
    # 提取公共大气光供基线方法使用
    A_shared = get_official_A(I, patch_size_glp)

    results = {}
    
    # ===================== 本文方法: DCGLP =====================
    dcglp_model = DCGLP()
    start_time = time.time()
    for _ in range(num_runs):
        J_dcglp, t_dcglp = dcglp_model.run(I.copy())
    results['DCGLP'] = {'J': J_dcglp, 't': t_dcglp, 'time': (time.time() - start_time) / num_runs}

    # ===================== 基线 1: DCP =====================
    dcp_model = DCP()
    start_time = time.time()
    for _ in range(num_runs):
        J_dcp, t_dcp = dcp_model.run(I.copy(), A_shared)
    results['DCP'] = {'J': J_dcp, 't': t_dcp, 'time': (time.time() - start_time) / num_runs}

    # ===================== 基线 2: ROP =====================
    rop_model = ROP()
    start_time = time.time()
    for _ in range(num_runs):
        J_rop, t_rop = rop_model.run(I.copy(), A_shared)
    results['ROP'] = {'J': J_rop, 't': t_rop, 'time': (time.time() - start_time) / num_runs}

    # ===================== 基线 3: SLP =====================
    slp_model = SLP()
    start_time = time.time()
    for _ in range(num_runs):
        J_slp, t_slp = slp_model.run(I.copy(), A_shared)
    results['SLP'] = {'J': J_slp, 't': t_slp, 'time': (time.time() - start_time) / num_runs}

    # ===================== 基线 4: GLP (官方联合) =====================
    start_time = time.time()
    for _ in range(num_runs):
        I_copy = I.copy()
        AA = np.ones_like(I_copy) * A_shared

        grad_x = cv2.Sobel(I_copy, cv2.CV_64F, 1, 0, ksize=1) / 2.0  
        grad_y = cv2.Sobel(I_copy, cv2.CV_64F, 0, 1, ksize=1) / 2.0
        FXY = np.sqrt(grad_x**2 + grad_y**2) * 1.0 + 0.01 / 255.0
        ksize = patch_size_glp if patch_size_glp % 2 == 1 else patch_size_glp + 1
        FXY = cv2.GaussianBlur(FXY, (ksize, ksize), 0.5)

        Y = I_copy / FXY
        X = AA / FXY      
        
        E_X = np.mean([cv2.boxFilter(X[..., c], cv2.CV_64F, win_size_glp) for c in range(3)], axis=0)
        E_Y = np.mean([cv2.boxFilter(Y[..., c], cv2.CV_64F, win_size_glp) for c in range(3)], axis=0)
        E_XX = np.mean([cv2.boxFilter(X[..., c]**2, cv2.CV_64F, win_size_glp) for c in range(3)], axis=0)
        E_XY = np.mean([cv2.boxFilter(X[..., c] * Y[..., c], cv2.CV_64F, win_size_glp) for c in range(3)], axis=0)
        E_YY = np.mean([cv2.boxFilter(Y[..., c]**2, cv2.CV_64F, win_size_glp) for c in range(3)], axis=0)

        Cov_XY = E_XY - E_X * E_Y
        Var_X = E_XX - E_X**2
        Var_Y = E_YY - E_Y**2
        
        k = Cov_XY / (Var_X + 1e-6)
        t_glp = 1.0 - k
        t_glp = np.clip(t_glp, 0.05, 1.0)
        
        vart_proxy = Var_Y / (E_YY + 1e-6)
        sky_mask_glp = vart_proxy > 0.07 
        
        if np.any(sky_mask_glp):
            t_sl = t_glp[sky_mask_glp]
            t_l = np.percentile(t_sl, 10)
            t_min = np.mean(t_sl[t_sl < t_l]) if np.any(t_sl < t_l) else 0.05
            t_glp = np.clip(t_glp, t_min, 1.0)

        gray_glp = cv2.cvtColor(I_copy.astype(np.float32), cv2.COLOR_BGR2GRAY)
        temp_gf = DCGLP(gf_r=4*patch_size_glp, gf_eps=0.01)
        t_glp = temp_gf._guided_filter(t_glp, gray_glp)
        
        J_glp = (I_copy - AA) / (np.expand_dims(t_glp, axis=2)**0.8) + AA
        J_glp = np.clip(J_glp, 0, 1)
        
    results['GLP'] = {'J': J_glp, 't': t_glp, 'time': (time.time() - start_time) / num_runs}

    # ===================== 计算指标 =====================
    print(f"{'Method':<10} | {'Time (ms)':<10} | {'PSNR (dB)':<10} | {'SSIM':<10}")
    print("-" * 50)
    
    if gt_path is not None:
        gt_bgr = safe_imread(gt_path)
        gt = gt_bgr.astype(np.float64) / 255.0
        gt_8u = (gt * 255).astype(np.uint8)
        
        for name in ['DCP', 'ROP', 'SLP', 'GLP', 'DCGLP']:
            j_8u = (results[name]['J'] * 255).astype(np.uint8)
            psnr_val = calculate_psnr(gt_8u, j_8u)
            ssim_val = calculate_ssim(gt_8u, j_8u, channel_axis=2)
            results[name]['psnr'] = psnr_val
            results[name]['ssim'] = ssim_val
            print(f"{name:<10} | {results[name]['time']*1000:8.1f} | {psnr_val:8.2f} | {ssim_val:8.4f}")
    else:
        for name in ['DCP', 'ROP', 'SLP', 'GLP', 'DCGLP']:
            print(f"{name:<10} | {results[name]['time']*1000:8.1f} | {'N/A':<10} | {'N/A':<10}")
    print("=" * 60)

    # ===================== 绘制全家福对比图 =====================
    def to_rgb(img_array):
        return cv2.cvtColor((img_array * 255).astype(np.uint8), cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(20, 10))
    
    # 第 1 行：Input, DCP, ROP, SLP
    plt.subplot(2, 4, 1)
    plt.imshow(to_rgb(img))
    plt.title("Input Hazy Image")
    plt.axis("off")

    plt.subplot(2, 4, 2)
    plt.imshow(to_rgb(results['DCP']['J']))
    plt.title("DCP (TPAMI 2011)")
    plt.axis("off")

    plt.subplot(2, 4, 3)
    plt.imshow(to_rgb(results['ROP']['J']))
    plt.title("ROP (TPAMI 2023)")
    plt.axis("off")

    plt.subplot(2, 4, 4)
    plt.imshow(to_rgb(results['SLP']['J']))
    plt.title("SLP (TIP 2023)")
    plt.axis("off")

    # 第 2 行：GLP, DCGLP, t_GLP, t_DCGLP
    plt.subplot(2, 4, 5)
    plt.imshow(to_rgb(results['GLP']['J']))
    plt.title("GLP (Baseline)")
    plt.axis("off")

    plt.subplot(2, 4, 6)
    plt.imshow(to_rgb(results['DCGLP']['J']))
    plt.title("DCGLP (Ours)")
    plt.axis("off")

    plt.subplot(2, 4, 7)
    plt.imshow(results['GLP']['t'], cmap="jet", vmin=0, vmax=1)
    plt.title("GLP Transmission")
    plt.axis("off")

    plt.subplot(2, 4, 8)
    plt.imshow(results['DCGLP']['t'], cmap="jet", vmin=0, vmax=1)
    plt.title("DCGLP Transmission")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig("ablation_and_baselines.png", dpi=300, bbox_inches="tight")
    plt.show()

if __name__ == '__main__':
    benchmark(
        img_path=r"[已隐去]\Desktop\tongji\data\SOTS\outdoor\outdoor\hazy\0189_0.85_0.2.jpg", 
        gt_path=r"[已隐去]\Desktop\tongji\data\SOTS\outdoor\outdoor\gt\0189.png"
    )