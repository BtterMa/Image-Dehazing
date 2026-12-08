import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns

# 读取你准备好的局部图片
bgr_patch = cv2.imread('my_patch.png')
if bgr_patch is None:
    raise ValueError("找不到图片，请检查路径是否正确！")
gray_patch = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2GRAY)
# 归一化到 [0, 1] 的浮点数格式
patch = gray_patch.astype(np.float64) / 255.0
dx = cv2.Sobel(patch, cv2.CV_64F, 1, 0, ksize=3)
dy = cv2.Sobel(patch, cv2.CV_64F, 0, 1, ksize=3)
grad_raw = np.abs(dx) + np.abs(dy)

r = 5 
sigma = max(1.0, r / 3.0)
ks = min(r * 2 + 1, 31) | 1 
grad_smoothed = cv2.GaussianBlur(grad_raw, (ks, ks), sigma)

plt.rcParams['font.sans-serif'] = ['SimHei']  
sns.set_theme(style="whitegrid", font="SimHei")

fig = plt.figure(figsize=(15, 5))
# 子图 1：原始梯度热力图
ax1 = plt.subplot(1, 3, 1)
im1 = ax1.imshow(grad_raw, cmap='jet')
ax1.set_title("未加权的原始 Sobel 梯度", fontsize=14)
ax1.axis('off')
fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
# 子图 2：高斯加权平滑后的梯度热力图
ax2 = plt.subplot(1, 3, 2)
im2 = ax2.imshow(grad_smoothed, cmap='jet')
ax2.set_title("施加高斯权重后的平滑梯度", fontsize=14)
ax2.axis('off')
fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
# 子图 3：统计分布直方图与 KDE 曲线对比
ax3 = plt.subplot(1, 3, 3)
# 展平矩阵以进行统计分析
raw_flat = grad_raw.flatten()
smooth_flat = grad_smoothed.flatten()

sns.kdeplot(raw_flat, fill=True, color="red", alpha=0.3, label="原始梯度分布", ax=ax3)
sns.kdeplot(smooth_flat, fill=True, color="blue", alpha=0.3, label="加权平滑梯度分布", ax=ax3)

std_raw = np.std(raw_flat)
std_smooth = np.std(smooth_flat)

ax3.set_title("局部梯度特征统计分布对比", fontsize=14)
ax3.set_xlabel("梯度幅值", fontsize=12)
ax3.set_ylabel("概率密度", fontsize=12)
ax3.legend(fontsize=11)

text_str = f"原始标准差 $\\sigma$: {std_raw:.3f}\n平滑标准差 $\\sigma$: {std_smooth:.3f}\n方差显著收敛"
props = dict(boxstyle='round', facecolor='white', alpha=0.8)
ax3.text(0.95, 0.5, text_str, transform=ax3.transAxes, fontsize=12,
         verticalalignment='center', horizontalalignment='right', bbox=props)

plt.tight_layout()

plt.savefig("gradient_distribution_comparison.png", dpi=600, bbox_inches='tight')
plt.show()

print("配图生成完毕，已保存为 gradient_distribution_comparison.png")