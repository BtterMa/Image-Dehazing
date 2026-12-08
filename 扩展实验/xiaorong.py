import os
import glob
import numpy as np
import cv2
import time
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as calculate_psnr
from skimage.metrics import structural_similarity as calculate_ssim
from tqdm import tqdm
#路径自行设置
HAZY_DIR = r"[已隐去]\Desktop\tongji\data\SOTS\outdoor\outdoor\hazy"
GT_DIR = r"[已隐去]\Desktop\tongji\data\SOTS\outdoor\outdoor\gt"

NUM_TEST_IMAGES = 200 
OUTPUT_DIR = "./ablation_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def safe_imread(path):
    try:
        img_bytes = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None
# 支持 4 种消融变体的 DCGLP
class AblationDCGLP:
    def __init__(self, patch_ratio=0.01, t_min=0.05, gf_r=40, gf_eps=1e-3, sky_thresh=0.07, sky_pct=10):
        self.patch_ratio = patch_ratio
        self.t_min = t_min
        self.gf_r = gf_r
        self.gf_eps = gf_eps
        self.sky_thresh = sky_thresh
        self.sky_pct = sky_pct

    def _estimate_A(self, I):
        """采用百分位法快速估计全局大气光"""
        gray = np.min(I, axis=2)
        num_pixels = max(1, int(gray.size * 0.001))
        indices = np.argpartition(gray.ravel(), -num_pixels)[-num_pixels:]
        indices_2d = np.unravel_index(indices, gray.shape)
        return np.mean(I[indices_2d], axis=0)

    def _windowed_grad(self, d):
        """局部窗口梯度算子"""
        grad_x = cv2.Sobel(d, cv2.CV_64F, 1, 0, ksize=1)
        grad_y = cv2.Sobel(d, cv2.CV_64F, 0, 1, ksize=1)
        grad = np.abs(grad_x) + np.abs(grad_y)
        return cv2.GaussianBlur(grad, (0, 0), 1.5)

    def _guided_filter(self, p, I):
        """快速引导滤波"""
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

    def run(self, I, variant='M4'):
        """
        variant: 
            'M1' - 基础单通道回归 (含截距)
            'M2' - M1 + 零截距约束 (过原点)
            'M3' - M2 + 天空统计奇异点修正
            'M4' - M3 + 引导滤波平滑 (完整版)
        """
        H_dim, W_dim = I.shape[:2]
        win_size = (max(3, int(min(H_dim, W_dim) * self.patch_ratio)),
                    max(3, int(min(H_dim, W_dim) * self.patch_ratio)))

        A = self._estimate_A(I)
        I_norm = I / (A + 1e-6)
        d = np.min(I_norm, axis=2)

        grad_d = self._windowed_grad(d) + 1e-6
        S = d / grad_d
        H = 1.0 / grad_d

        E_S = cv2.boxFilter(S, cv2.CV_64F, win_size)
        E_H = cv2.boxFilter(H, cv2.CV_64F, win_size)
        E_SH = cv2.boxFilter(S * H, cv2.CV_64F, win_size)
        E_HH = cv2.boxFilter(H * H, cv2.CV_64F, win_size)
        # ---------------- M1 & M2 逻辑 ----------------
        if variant == 'M1':
            # 标准 OLS 求解斜率: Cov(S,H) / Var(H)
            var_H = E_HH - E_H**2 + 1e-6
            cov_SH = E_SH - E_S * E_H
            k = cov_SH / var_H
        else:
            # M2/M3/M4: 过原点 OLS (零截距约束): E[SH] / E[H^2]
            k = E_SH / (E_HH + 1e-6)
        t_raw = 1.0 - 0.95 * k
        t_raw = np.clip(t_raw, 0.05, 1.0) 
        # ---------------- M3 逻辑 (天空奇异点修正) ----------------
        if variant in ['M3', 'M4']:
            grad_var = cv2.boxFilter(grad_d**2, cv2.CV_64F, win_size) - cv2.boxFilter(grad_d, cv2.CV_64F, win_size)**2
            sky_mask = (grad_var < self.sky_thresh) & (d > np.percentile(d, 80))
            non_sky_t = t_raw[~sky_mask]
            if len(non_sky_t) > 0:
                sky_t = np.percentile(non_sky_t, self.sky_pct)
                t_raw[sky_mask] = sky_t
        # ---------------- M4 逻辑 (引导滤波后处理) ----------------
        if variant == 'M4':
            gray = cv2.cvtColor(I.astype(np.float32), cv2.COLOR_BGR2GRAY)
            dynamic_r = max(15, int(min(H_dim, W_dim) * 0.02))
            temp_gf = AblationDCGLP(gf_r=dynamic_r, gf_eps=1e-3)
            t_final = temp_gf._guided_filter(t_raw, gray)
        else:
            t_final = t_raw

        t_final = np.clip(t_final, self.t_min, 1.0)
        
        t_final_gamma = np.power(t_final, 0.8) 
        J = (I - A) / np.expand_dims(t_final_gamma, axis=2) + A
        
        return np.clip(J, 0, 1), t_final

def run_ablation():
    hazy_files = glob.glob(os.path.join(HAZY_DIR, "*.jpg")) + glob.glob(os.path.join(HAZY_DIR, "*.png"))
    
    if not hazy_files:
        print(f"[错误] 未在 {HAZY_DIR} 找到图像文件，请检查路径！")
        return
    # 这里挑一张图片可视化展示，自行挑选或随机  
    # np.random.seed(42)
    # selected_files = np.random.choice(hazy_files, min(NUM_TEST_IMAGES, len(hazy_files)), replace=False)
    selected_files = [r"[已隐去]\Desktop\tongji\data\SOTS\outdoor\outdoor\hazy\0025_0.8_0.16.jpg"]
    
    variants = ['M1', 'M2', 'M3', 'M4']
    metrics = {v: {'psnr': [], 'ssim': []} for v in variants}
    
    model = AblationDCGLP()
    
    print("=" * 65)
    print(" 🚀 开始 DCGLP 四大变体消融实验".center(55))
    print("=" * 65)

    best_viz_img = None
    best_viz_results = {}
    
    for img_path in tqdm(selected_files, desc="处理图像中"):
        filename = os.path.basename(img_path)
        # 兼容 SOTS 命名规则 (例如 0001_0.8_0.2.jpg -> 0001.png)
        base_id = filename.split('_')[0] 
        gt_path = os.path.join(GT_DIR, f"{base_id}.png")
        
        img_bgr = safe_imread(img_path)
        gt_bgr = safe_imread(gt_path)
        
        if img_bgr is None or gt_bgr is None:
            continue
            
        I = img_bgr.astype(np.float64) / 255.0
        GT = gt_bgr.astype(np.float64) / 255.0
        GT_8u = (GT * 255).astype(np.uint8)
        
        current_results = {}
        for v in variants:
            J, t = model.run(I.copy(), variant=v)
            J_8u = (J * 255).astype(np.uint8)
            
            p_val = calculate_psnr(GT_8u, J_8u)
            s_val = calculate_ssim(GT_8u, J_8u, channel_axis=2)
            
            metrics[v]['psnr'].append(p_val)
            metrics[v]['ssim'].append(s_val)
            current_results[v] = {'J': J, 't': t, 'psnr': p_val}
            
        # 挑选一张图用于可视化
        best_viz_img = I
        best_viz_results = current_results
    print("\n" + "=" * 60)
    print(f"{'消融模块 (Variant)':<28} | {'PSNR (dB)':<10} | {'SSIM':<10}")
    print("-" * 60)
    labels = {
        'M1': 'M1: 基础单通道回归',
        'M2': 'M2: + 零截距约束 (核心)',
        'M3': 'M3: + 天空区域修正',
        'M4': 'M4: + 引导滤波 (完整方法)'
    }
    for v in variants:
        avg_psnr = np.mean(metrics[v]['psnr'])
        avg_ssim = np.mean(metrics[v]['ssim'])
        print(f"{labels[v]:<26} | {avg_psnr:8.2f} | {avg_ssim:8.4f}")
    print("=" * 60)

    if best_viz_img is not None:
        def to_rgb(img_array):
            return cv2.cvtColor((img_array * 255).astype(np.uint8), cv2.COLOR_BGR2RGB)

        plt.figure(figsize=(22, 9))
        for i, v in enumerate(variants):
            # 第一行：透射率图
            plt.subplot(2, 4, i + 1)
            plt.imshow(best_viz_results[v]['t'], cmap="jet", vmin=0, vmax=1)
            title_text = labels[v].split(':')[0] 
            plt.title(f"{title_text} Transmission Map", fontsize=14, pad=10)
            plt.axis("off")

            # 第二行：去雾结果
            plt.subplot(2, 4, i + 5)
            plt.imshow(to_rgb(best_viz_results[v]['J']))
            plt.title(f"{title_text} Result (PSNR: {best_viz_results[v]['psnr']:.2f})", fontsize=14, pad=10)
            plt.axis("off")

        plt.tight_layout()
        viz_path = os.path.join(OUTPUT_DIR, "ablation_visual_fixed.png")
        plt.savefig(viz_path, dpi=300, bbox_inches="tight")
        print(f"\n[成功] 论文消融对比图已保存至: {viz_path}")
        print("快去打开 ablation_visual_fixed.png ！")
        plt.show()

if __name__ == '__main__':
    run_ablation()