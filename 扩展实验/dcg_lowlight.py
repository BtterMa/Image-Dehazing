import numpy as np
import cv2
import time

class DCGLP:

    def __init__(self, patch_ratio=0.01, t_min=0.05, gf_r=40, gf_eps=1e-3, sky_thresh=0.07, sky_pct=10, mode='lowlight'):
        self.patch_ratio = patch_ratio
        self.t_min = t_min
        self.gf_r = gf_r
        self.gf_eps = gf_eps
        self.sky_thresh = sky_thresh
        self.sky_pct = sky_pct
        self.mode = mode.lower()
        if self.mode not in ['standard', 'underwater', 'lowlight']:
            raise ValueError("mode 必须是 'standard', 'underwater' 或 'lowlight'")

    def _guided_filter(self, I, p, r, eps):
        """O(N) 复杂度的快速引导滤波"""
        r = int(r)
        ksize = (r, r)
        mI  = cv2.boxFilter(I,     -1, ksize)
        mp  = cv2.boxFilter(p,     -1, ksize)
        mIp = cv2.boxFilter(I * p, -1, ksize)
        mII = cv2.boxFilter(I * I, -1, ksize)
        a = (mIp - mI * mp) / (mII - mI * mI + eps)
        b = mp - a * mI
        return cv2.boxFilter(a, -1, ksize) * I + cv2.boxFilter(b, -1, ksize)

    def _estimate_A(self, I):
        """估计全局大气光/环境光"""
        if self.mode == 'underwater':
            dark = np.min(I[:, :, 0:2], axis=2) 
        else:
            dark = np.min(I, axis=2)
            
        n = max(1, int(dark.size * 0.001))
        idx = np.argpartition(dark.ravel(), -n)[-n:]
        return np.mean(I.reshape(-1, 3)[idx], axis=0)

    def _windowed_grad(self, img, r):
        """O(N) 复杂度的窗口化梯度提取"""
        dx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        dy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        grad = np.abs(dx) + np.abs(dy)
        sigma = max(1.0, r / 3.0)
        ks = min(r * 2 + 1, 31) | 1  
        return cv2.GaussianBlur(grad, (ks, ks), sigma)

    def _color_balance(self, img):
        """水下专用的色彩平衡补偿"""
        result = np.copy(img)
        avg_b, avg_g, avg_r = np.mean(result[:, :, 0]), np.mean(result[:, :, 1]), np.mean(result[:, :, 2])
        avg_all = (avg_b + avg_g + avg_r) / 3.0
        result[:, :, 0] = np.clip(result[:, :, 0] * (avg_all / avg_b), 0, 1)
        result[:, :, 1] = np.clip(result[:, :, 1] * (avg_all / avg_g), 0, 1)
        result[:, :, 2] = np.clip(result[:, :, 2] * (avg_all / avg_r), 0, 1)
        return result

    def run(self, I, A=None):
        h, w = I.shape[:2]
        # 物理意义：将极暗的区域翻转为类似“浓雾”的高亮高散射区域
        if self.mode == 'lowlight':
            I_process = 1.0 - I
        else:
            I_process = I

        if A is None:
            A = self._estimate_A(I_process)

        r = max(5, int(round(self.patch_ratio * (h * w) ** 0.5)))

        # 归一化与暗通道计算
        I_norm = I_process / (A + 1e-6)
        if self.mode == 'underwater':
            d = np.min(I_norm[:, :, 0:2], axis=2) 
        else:
            d = np.min(I_norm, axis=2)

        eps = 1e-6
        grad_d = self._windowed_grad(d, r) + eps

        # 构造 DCGLP 统计变量
        S = 1.0 / grad_d          
        H = d / grad_d             

        # O(N) 复杂度的最小二乘回归
        ksize = (r, r)
        mS  = cv2.boxFilter(S,     -1, ksize)
        mH  = cv2.boxFilter(H,     -1, ksize)
        mSS = cv2.boxFilter(S * S, -1, ksize)
        mSH = cv2.boxFilter(S * H, -1, ksize)

        var_S  = mSS - mS * mS
        cov_SH = mSH - mS * mH
        k = cov_SH / (var_S + eps)

        # 求解透射率（即光照分布）
        k_pos = np.maximum(k, 0.0)
        t_raw = 1.0 / (k_pos + 1.0)

        # 奇异点处理（天空或极强光源区域）
        T_sky = cv2.boxFilter(np.abs(k - cv2.boxFilter(k, -1, ksize)), -1, ksize) / (
                cv2.boxFilter(np.abs(k), -1, ksize) + eps)
        sky_mask = (T_sky < self.sky_thresh) & (mS > np.percentile(mS, 90))
        if sky_mask.any():
            non_sky_t = t_raw[~sky_mask]
            if non_sky_t.size > 0:
                t_fill = np.percentile(non_sky_t, self.sky_pct)
                t_raw[sky_mask] = t_fill

        # 引导滤波边缘保留平滑
        gray = np.mean(I_process, axis=2)
        t_ref = self._guided_filter(gray, t_raw, self.gf_r, self.gf_eps)
        t_final = np.clip(t_ref, self.t_min, 1.0)
        J_process = (I_process - A) / t_final[:, :, np.newaxis] + A
        J_process = np.clip(J_process, 0, 1)
        
        if self.mode == 'lowlight':
            J = 1.0 - J_process
            J = np.power(J, 0.85) 
        else:
            J = J_process

        if self.mode == 'underwater':
            J = self._color_balance(J)
            
        return J, t_final


def benchmark_lowlight(img_path='dark_street.jpg'):
    import matplotlib.pyplot as plt

    bgr = cv2.imread(img_path)
    if bgr is None:
        print(f"找不到图像: {img_path}")
        return
    I = bgr.astype(np.float64) / 255.0

    model = DCGLP(mode='lowlight', patch_ratio=0.015) 
    # 注：低光照图像由于噪声较大，可适当调大 patch_ratio 获取更稳定的局部统计量

    A = model._estimate_A(1.0 - I) # 注意 A 是在反色图上估计的

    # 计时
    t0 = time.perf_counter()
    for _ in range(3):
        J, illu_map = model.run(I, A)
    elapsed = (time.perf_counter() - t0) / 3 * 1000
    print(f"低光照增强 DCGLP 平均耗时: {elapsed:.1f} ms")

    def to_rgb(x):
        return cv2.cvtColor((np.clip(x, 0, 1) * 255).astype(np.uint8), cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3, 1); plt.imshow(to_rgb(I));     
    plt.title("原始极低光照图像", fontdict={'family': 'SimHei', 'size': 14}); plt.axis('off')
    
    plt.subplot(1, 3, 2); plt.imshow(to_rgb(J));     
    plt.title(f"DCGLP 逆向增强 ({elapsed:.0f}ms)", fontdict={'family': 'SimHei', 'size': 14}); plt.axis('off')
    
    plt.subplot(1, 3, 3); plt.imshow(illu_map, cmap='hot'); 
    plt.title("估计的空间光照图 (Illumination Map)", fontdict={'family': 'SimHei', 'size': 14}); plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('lowlight_result.png', dpi=150)
    plt.show()
    print("结果已保存至 lowlight_result.png")

if __name__ == '__main__':
    benchmark_lowlight(r"[已隐去]\Desktop\tongji\main\night2.jpg")