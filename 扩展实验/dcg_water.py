import numpy as np
import cv2
import time
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']   
plt.rcParams['axes.unicode_minus'] = False     
class DCGLP:
    """
    Dark Channel Gradient Line Prior (DCGLP) - 支持大气去雾与水下复原
    """

    def __init__(self, patch_ratio=0.01, t_min=0.05, gf_r=40, gf_eps=1e-3, sky_thresh=0.07, sky_pct=10, is_underwater=False):
        self.patch_ratio = patch_ratio
        self.t_min = t_min
        self.gf_r = gf_r
        self.gf_eps = gf_eps
        self.sky_thresh = sky_thresh
        self.sky_pct = sky_pct
        # 水下模式开关
        self.is_underwater = is_underwater

    def _guided_filter(self, I, p, r, eps):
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
        if self.is_underwater:
            dark = np.min(I[:, :, 0:2], axis=2) 
        else:
            dark = np.min(I, axis=2)
            
        n = max(1, int(dark.size * 0.001))
        idx = np.argpartition(dark.ravel(), -n)[-n:]
        return np.mean(I.reshape(-1, 3)[idx], axis=0)

    def _windowed_grad(self, img, r):
        dx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        dy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        grad = np.abs(dx) + np.abs(dy)
        sigma = max(1.0, r / 3.0)
        ks = min(r * 2 + 1, 31) | 1  
        return cv2.GaussianBlur(grad, (ks, ks), sigma)

    def _color_balance(self, img):
        """水下复原专用的白平衡后处理"""
        result = np.copy(img)
        avg_b = np.mean(result[:, :, 0])
        avg_g = np.mean(result[:, :, 1])
        avg_r = np.mean(result[:, :, 2])
        avg_all = (avg_b + avg_g + avg_r) / 3.0
        
        result[:, :, 0] = np.clip(result[:, :, 0] * (avg_all / avg_b), 0, 1)
        result[:, :, 1] = np.clip(result[:, :, 1] * (avg_all / avg_g), 0, 1)
        result[:, :, 2] = np.clip(result[:, :, 2] * (avg_all / avg_r), 0, 1)
        return result

    def run(self, I, A=None):
        h, w = I.shape[:2]
        if A is None:
            A = self._estimate_A(I)

        r = max(5, int(round(self.patch_ratio * (h * w) ** 0.5)))
        I_norm = I / (A + 1e-6)
        if self.is_underwater:
            d = np.min(I_norm[:, :, 0:2], axis=2) 
        else:
            d = np.min(I_norm, axis=2)

        eps = 1e-6
        grad_d = self._windowed_grad(d, r) + eps

        S = 1.0 / grad_d          
        H = d / grad_d             

        ksize = (r, r)
        mS  = cv2.boxFilter(S,     -1, ksize)
        mH  = cv2.boxFilter(H,     -1, ksize)
        mSS = cv2.boxFilter(S * S, -1, ksize)
        mSH = cv2.boxFilter(S * H, -1, ksize)

        var_S  = mSS - mS * mS
        cov_SH = mSH - mS * mH
        k = cov_SH / (var_S + eps)

        k_pos = np.maximum(k, 0.0)
        t_raw = 1.0 / (k_pos + 1.0)

        T_sky = cv2.boxFilter(np.abs(k - cv2.boxFilter(k, -1, ksize)), -1, ksize) / (
                cv2.boxFilter(np.abs(k), -1, ksize) + eps)
        sky_mask = (T_sky < self.sky_thresh) & (mS > np.percentile(mS, 90))
        if sky_mask.any():
            non_sky_t = t_raw[~sky_mask]
            if non_sky_t.size > 0:
                t_fill = np.percentile(non_sky_t, self.sky_pct)
                t_raw[sky_mask] = t_fill

        gray = np.mean(I, axis=2)
        t_ref = self._guided_filter(gray, t_raw, self.gf_r, self.gf_eps)
        t_final = np.clip(t_ref, self.t_min, 1.0)

        J = (I - A) / t_final[:, :, np.newaxis] + A
        J = np.clip(J, 0, 1)
        
        if self.is_underwater:
            J = self._color_balance(J)
            
        return J, t_final

def benchmark(img_path='underwater.jpg'):
    import matplotlib.pyplot as plt

    bgr = cv2.imread(img_path)
    if bgr is None:
        print(f"找不到图像: {img_path}")
        return
    I = bgr.astype(np.float64) / 255.
    # 实例化模型时，打开水下模式
    model = DCGLP(is_underwater=True)
    A = model._estimate_A(I)
    # 计时
    t0 = time.perf_counter()
    for _ in range(5):
        J, t_map = model.run(I, A)
    elapsed = (time.perf_counter() - t0) / 5 * 1000
    print(f"水下模式 DCGLP 平均耗时: {elapsed:.1f} ms")

    def to_rgb(x):
        return cv2.cvtColor((np.clip(x, 0, 1) * 255).astype(np.uint8), cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3, 1); plt.imshow(to_rgb(I));     plt.title("原始水下图像"); plt.axis('off')
    plt.subplot(1, 3, 2); plt.imshow(to_rgb(J));     plt.title(f"水下 DCGLP 复原 ({elapsed:.0f}ms)"); plt.axis('off')
    plt.subplot(1, 3, 3); plt.imshow(t_map, cmap='jet'); plt.title("水下透射率图"); plt.axis('off')
    plt.tight_layout()
    plt.savefig('underwater_result.png', dpi=150)
    plt.show()
    print("结果已保存至 underwater_result.png")

if __name__ == '__main__':
    benchmark(r"[已隐去]\Desktop\tongji\main\water.jpg")