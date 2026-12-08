import numpy as np
import cv2
import time

class DCGLP:
    """
    Dark Channel Gradient Line Prior (DCGLP)

    物理推导：
      d = d_J·t + (1-t)，局部t恒定 => ∇d ≈ t·∇d_J
      令 S = 1/|∇d|，H = d/|∇d|
      => H = (1/t - 1)·S + d_J/|∇d_J|  即 H = k·S + b
      => t = 1/(k+1)

    与GLP本质区别：
      1. 暗通道单通道操作（GLP三通道），速度约快3倍
      2. 回归方向：H对S（GLP是S对H）
      3. 透射率公式：t=1/(k+1)（GLP是t=1-k）
    """

    def __init__(self, patch_ratio=0.01, t_min=0.05, gf_r=40, gf_eps=1e-3, sky_thresh=0.07, sky_pct=10):
        self.patch_ratio = patch_ratio
        self.t_min = t_min
        self.gf_r = gf_r
        self.gf_eps = gf_eps
        self.sky_thresh = sky_thresh
        self.sky_pct = sky_pct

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
        dark = np.min(I, axis=2)
        n = max(1, int(dark.size * 0.001))
        idx = np.argpartition(dark.ravel(), -n)[-n:]
        return np.mean(I.reshape(-1, 3)[idx], axis=0)

    def _windowed_grad(self, img, r):
        # Sobel + 高斯平滑模拟窗口积分，O(N)
        dx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        dy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        grad = np.abs(dx) + np.abs(dy)
        sigma = max(1.0, r / 3.0)
        ks = min(r * 2 + 1, 31) | 1  # 奇数
        return cv2.GaussianBlur(grad, (ks, ks), sigma)

    def run(self, I, A=None):
        """
        I: float64 [0,1] BGR, shape (H,W,3)
        返回: (dehazed, t_map)
        """
        h, w = I.shape[:2]
        if A is None:
            A = self._estimate_A(I)

        r = max(5, int(round(self.patch_ratio * (h * w) ** 0.5)))

        # 1. 暗通道归一化
        d = np.min(I / (A + 1e-6), axis=2)

        # 2. 窗口梯度
        eps = 1e-6
        grad_d = self._windowed_grad(d, r) + eps

        # 3. 回归变量（物理推导）
        S = 1.0 / grad_d          # 1/|∇d|
        H = d / grad_d             # d/|∇d|

        # 4. 局部OLS：H = k·S + b，用boxFilter实现O(N)
        ksize = (r, r)
        mS  = cv2.boxFilter(S,     -1, ksize)
        mH  = cv2.boxFilter(H,     -1, ksize)
        mSS = cv2.boxFilter(S * S, -1, ksize)
        mSH = cv2.boxFilter(S * H, -1, ksize)

        var_S  = mSS - mS * mS
        cov_SH = mSH - mS * mH
        k = cov_SH / (var_S + eps)

        # 5. 透射率：t = 1/(k+1)，k应为正值
        k_pos = np.maximum(k, 0.0)
        t_raw = 1.0 / (k_pos + 1.0)

        # 6. 天空区域检测（k的局部std/mean小且mean大 => 天空）
        #    用ε百分位数的非天空透射率填充天空，抑制噪声放大
        T_sky = cv2.boxFilter(np.abs(k - cv2.boxFilter(k, -1, ksize)), -1, ksize) / (
                cv2.boxFilter(np.abs(k), -1, ksize) + eps)
        sky_mask = (T_sky < self.sky_thresh) & (mS > np.percentile(mS, 90))
        if sky_mask.any():
            non_sky_t = t_raw[~sky_mask]
            if non_sky_t.size > 0:
                t_fill = np.percentile(non_sky_t, self.sky_pct)
                t_raw[sky_mask] = t_fill

        # 7. 引导滤波精修
        gray = np.mean(I, axis=2)
        t_ref = self._guided_filter(gray, t_raw, self.gf_r, self.gf_eps)
        t_final = np.clip(t_ref, self.t_min, 1.0)

        # 8. 场景恢复
        J = (I - A) / t_final[:, :, np.newaxis] + A
        return np.clip(J, 0, 1), t_final


def benchmark(img_path='2.png'):
    import matplotlib.pyplot as plt

    bgr = cv2.imread(img_path)
    if bgr is None:
        print(f"找不到图像: {img_path}")
        return
    I = bgr.astype(np.float64) / 255.0

    model = DCGLP()
    A = model._estimate_A(I)

    # 计时
    t0 = time.perf_counter()
    for _ in range(5):
        J, t_map = model.run(I, A)
    elapsed = (time.perf_counter() - t0) / 5 * 1000
    print(f"DCGLP 平均耗时: {elapsed:.1f} ms  图像尺寸: {I.shape[1]}x{I.shape[0]}")

    # 标准GLP基线（三通道，S对H回归，t=1-k）
    def glp_baseline(I, A, r=15):
        eps = 1e-6
        t_list = []
        for c in range(3):
            Ic = I[:, :, c] / (A[c] + eps)
            dx = cv2.Sobel(Ic, cv2.CV_64F, 1, 0, ksize=3)
            dy = cv2.Sobel(Ic, cv2.CV_64F, 0, 1, ksize=3)
            grad = np.abs(dx) + np.abs(dy) + eps
            S = 1.0 / grad
            H = Ic / grad
            ksize = (r, r)
            mS  = cv2.boxFilter(S,     -1, ksize)
            mH  = cv2.boxFilter(H,     -1, ksize)
            mHH = cv2.boxFilter(H * H, -1, ksize)
            mSH = cv2.boxFilter(S * H, -1, ksize)
            var_H  = mHH - mH * mH
            cov_SH = mSH - mS * mH
            k = cov_SH / (var_H + eps)
            t_list.append(1.0 - k)
        t_glp = np.mean(t_list, axis=0)
        gray = np.mean(I, axis=2)
        t_glp = model._guided_filter(gray, t_glp, 40, 1e-3)
        t_glp = np.clip(t_glp, 0.05, 1.0)
        J = (I - A) / t_glp[:, :, np.newaxis] + A
        return np.clip(J, 0, 1), t_glp

    t0 = time.perf_counter()
    for _ in range(5):
        J_glp, t_glp = glp_baseline(I, A)
    elapsed_glp = (time.perf_counter() - t0) / 5 * 1000
    print(f"GLP基线 平均耗时: {elapsed_glp:.1f} ms")
    print(f"速度提升: {elapsed_glp/elapsed:.2f}x")

    def to_rgb(x):
        return cv2.cvtColor((np.clip(x, 0, 1) * 255).astype(np.uint8), cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(18, 10))
    plt.subplot(2, 3, 1); plt.imshow(to_rgb(I));     plt.title("原始有雾图像"); plt.axis('off')
    plt.subplot(2, 3, 2); plt.imshow(to_rgb(J_glp)); plt.title(f"GLP基线 ({elapsed_glp:.0f}ms)"); plt.axis('off')
    plt.subplot(2, 3, 3); plt.imshow(to_rgb(J));     plt.title(f"DCGLP-本方法 ({elapsed:.0f}ms)"); plt.axis('off')
    plt.subplot(2, 3, 5); plt.imshow(t_glp,  cmap='jet'); plt.title("GLP透射率图"); plt.axis('off')
    plt.subplot(2, 3, 6); plt.imshow(t_map,  cmap='jet'); plt.title("DCGLP透射率图"); plt.axis('off')
    plt.tight_layout()
    plt.savefig('result_comparison.png', dpi=150)
    plt.show()
    print("结果已保存至 result_comparison.png")


if __name__ == '__main__':
    benchmark('2.png')
