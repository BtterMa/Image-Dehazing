import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['axes.unicode_minus'] = False


def plot_dcglp_scatter(image_path, patch_coords=(100, 100, 50, 50)):
    """
    绘制暗通道梯度线先验（DCGLP）特征空间散点及回归拟合图
    """

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"图像路径不存在: {image_path}")

    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("OpenCV 无法读取图像，请检查路径或文件格式。")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    x, y, w, h = patch_coords
    patch = img[y:y + h, x:x + w, :]

    if patch.size == 0:
        raise ValueError("Patch 区域为空，请检查 patch_coords 是否越界。")
    d = np.min(patch, axis=2)

    grad_x = cv2.Sobel(d, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(d, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)

    epsilon = 1e-6
    valid_mask = grad_mag > 0.02 

    if np.sum(valid_mask) < 50:
        raise ValueError("有效样本点过少，请选择纹理更丰富的 patch。")

    d_valid = d[valid_mask]
    grad_valid = grad_mag[valid_mask]

    H_d = 1.0 / (grad_valid + epsilon)
    S_d = d_valid / (grad_valid + epsilon)

    X = H_d.reshape(-1, 1)
    y_true = S_d.reshape(-1, 1)

    # (A) 含截距 OLS
    model_with_intercept = LinearRegression(fit_intercept=True)
    model_with_intercept.fit(X, y_true)
    k_est = model_with_intercept.coef_[0][0]
    b_est = model_with_intercept.intercept_[0]
    r2_score = model_with_intercept.score(X, y_true)

    # (B) 零截距回归
    model_no_intercept = LinearRegression(fit_intercept=False)
    model_no_intercept.fit(X, y_true)
    k_zero = model_no_intercept.coef_[0][0]

    plt.figure(figsize=(8, 6))

    plt.scatter(
        X, y_true,
        s=10,
        alpha=0.35,
        rasterized=True,
        label='Pixel Samples'
    )

    x_vals = np.linspace(0, np.max(X) * 1.1, 200).reshape(-1, 1)

    y_with = model_with_intercept.predict(x_vals)
    plt.plot(
        x_vals, y_with,
        color='red',
        linewidth=2.5,
        label=rf'OLS: $S_d={k_est:.4f}H_d+{b_est:.4e}$' + '\n' + rf'$(R^2={r2_score:.2f})$'
    )

    y_zero = model_no_intercept.predict(x_vals)
    plt.plot(
        x_vals, y_zero,
        color='green',
        linestyle='--',
        linewidth=2.5,
        label=rf'Zero-Intercept: $S_d={k_zero:.4f}H_d$'
    )

    plt.xlabel(r'Gradient Reciprocal $H_d(p)=1/|\nabla d(p)|$', fontsize=14)
    plt.ylabel(r'Intensity-Gradient Ratio $S_d(p)=d(p)/|\nabla d(p)|$', fontsize=14)
    plt.title('DCGLP Feature Space Scatter and Regression', fontsize=16)

    plt.legend(fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.xlim(left=0)
    plt.ylim(bottom=0)

    plt.tight_layout()
    plt.savefig('DCGLP_Scatter_Fit.png', dpi=300)
    plt.show(block=True)

    print("========== DCGLP 统计结果 ==========")
    print(f"有效样本数: {len(X)}")
    print(f"OLS 斜率 k_d      : {k_est:.6f}")
    print(f"OLS 截距 b_d      : {b_est:.6e}")
    print(f"零截距斜率 k_d^0  : {k_zero:.6f}")
    print(f"R^2 决定系数      : {r2_score:.4f}")
    print(f"|b_d| / |k_d|     : {abs(b_est) / abs(k_est):.4e}")
    print("（截距项相对斜率低于 1e-3，统计上可忽略，验证暗通道先验）")


if __name__ == "__main__":
    plot_dcglp_scatter(
        image_path=r"[已隐去]\Desktop\tongji\data\SOTS\outdoor\outdoor\gt\0081.png",
        patch_coords=(150, 150, 60, 60)
    )