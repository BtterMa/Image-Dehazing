import cv2
import numpy as np
import matplotlib.pyplot as plt

def get_dark_channel(img, patch_size=15):
    """
    计算图像的暗通道
    """
    # 计算每个像素RGB三通道的最小值
    min_channel = np.min(img, axis=2)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark_channel = cv2.erode(min_channel, kernel)
    return dark_channel

def estimate_atmospheric_light(img, dark_channel):
    """
    估计全局大气光矢量 A (三维常数矢量)
    """
    h, w = img.shape[:2]
    img_size = h * w
    num_pixels = int(max(img_size * 0.001, 1)) 

  
    dark_vec = dark_channel.reshape(img_size)
    img_vec = img.reshape(img_size, 3)
    
    indices = np.argsort(dark_vec)[::-1][:num_pixels]

    A = np.max(img_vec[indices], axis=0)
    return A

def global_scale_normalization(img_path):
    """
    执行全局尺度归一化并生成对比图
    """
 
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        print("未找到图像，请检查路径")
        return
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_normalized = img_rgb.astype(np.float64) / 255.0


    dark_channel = get_dark_channel(img_normalized)
    A = estimate_atmospheric_light(img_normalized, dark_channel)
    print(f"估计的全局大气光矢量 A (R, G, B): {A}")

    epsilon = 1e-6
    img_Ac = np.empty_like(img_normalized)
    for c in range(3):
        img_Ac[:, :, c] = img_normalized[:, :, c] / (A[c] + epsilon)
    
    # 将观测变量严格约束在 [0, 1] 的概率空间内
    img_Ac = np.clip(img_Ac, 0.0, 1.0)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    axes[0].imshow(img_normalized)
    axes[0].set_title('Original Hazy Image $I(p)$', fontsize=14)
    axes[0].axis('off')
    
    axes[1].imshow(img_Ac)
    axes[1].set_title('Normalized Image $IA_c(p) = I_c(p)/A_c$', fontsize=14)
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.show()

# 运行测试 (请将路径替换为你自己的测试图路径，例如 SOTS 数据集中的图)
if __name__ == "__main__":
    global_scale_normalization(r"[已隐去]\Desktop\tongji\data\UnannotatedHazyImages\BD_Bing_159.jpeg")
    # global_scale_normalization(r"[已隐去]\Desktop\tongji\data\SOTS\outdoor\outdoor\hazy\0158_0.8_0.2.jpg")
    pass