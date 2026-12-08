import os
import glob
import numpy as np
import cv2
import matplotlib.pyplot as plt
from tqdm import tqdm

HAZY_DIR = r"[已隐去]\Desktop\tongji\data\SOTS\outdoor\outdoor\hazy"
NUM_TEST_IMAGES = 50  # 建议跑50张以上以获得足够密集的统计样本
OUTPUT_DIR = "./equivalence_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def safe_imread(path):
    try:
        img_bytes = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
    except Exception:
        return None

def windowed_grad(img_layer):
    grad_x = cv2.Sobel(img_layer, cv2.CV_64F, 1, 0, ksize=1)
    grad_y = cv2.Sobel(img_layer, cv2.CV_64F, 0, 1, ksize=1)
    grad = np.abs(grad_x) + np.abs(grad_y)
    return cv2.GaussianBlur(grad, (0, 0), 1.5)

def extract_equivalence_stats():
    hazy_files = glob.glob(os.path.join(HAZY_DIR, "*.jpg")) + glob.glob(os.path.join(HAZY_DIR, "*.png"))
    np.random.seed(42)
    selected_files = np.random.choice(hazy_files, min(NUM_TEST_IMAGES, len(hazy_files)), replace=False)
    
    all_std_k = []
    all_errors = []
    
    patch_ratio = 0.01
    
    for img_path in tqdm(selected_files, desc="提取等价性统计特征"):
        I = safe_imread(img_path)
        if I is None: continue
        I = I.astype(np.float64) / 255.0
        H_dim, W_dim = I.shape[:2]
        win_size = (max(3, int(min(H_dim, W_dim) * patch_ratio)),
                    max(3, int(min(H_dim, W_dim) * patch_ratio)))
        A = np.mean(np.sort(I.reshape(-1, 3), axis=0)[-int(I.size*0.001):], axis=0)
        I_norm = I / (A + 1e-6)
        # --- 计算三通道各自的斜率 ---
        k_channels = []
        for c in range(3):
            Ic = I_norm[:, :, c]
            grad_Ic = windowed_grad(Ic) + 1e-6
            Sc = Ic / grad_Ic
            Hc = 1.0 / grad_Ic
            
            E_ScHc = cv2.boxFilter(Sc * Hc, cv2.CV_64F, win_size)
            E_HcHc = cv2.boxFilter(Hc * Hc, cv2.CV_64F, win_size)
            kc = E_ScHc / (E_HcHc + 1e-6)
            k_channels.append(kc)
            
        k_channels = np.stack(k_channels, axis=-1) 
        # --- 计算暗通道的斜率 ---
        d = np.min(I_norm, axis=2)
        grad_d = windowed_grad(d) + 1e-6
        Sd = d / grad_d
        Hd = 1.0 / grad_d
        
        E_SdHd = cv2.boxFilter(Sd * Hd, cv2.CV_64F, win_size)
        E_HdHd = cv2.boxFilter(Hd * Hd, cv2.CV_64F, win_size)
        k_dcglp = E_SdHd / (E_HdHd + 1e-6)
  
        std_k = np.std(k_channels, axis=-1)
    
        t_glp = 1.0 - np.mean(k_channels, axis=-1)
        t_dcglp = 1.0 - k_dcglp
        error_t = np.abs(t_dcglp - t_glp)
        
        mask = (std_k > 0.001) & (std_k < 0.5)
        sample_indices = np.random.choice(np.where(mask.flatten())[0], size=min(2000, np.sum(mask)), replace=False)
        
        all_std_k.extend(std_k.flatten()[sample_indices])
        all_errors.extend(error_t.flatten()[sample_indices])

    return np.array(all_std_k), np.array(all_errors)

def plot_equivalence(std_k, errors):
    plt.figure(figsize=(16, 6))
    
    # 子图1：三通道斜率标准差分布直方图
    plt.subplot(1, 2, 1)
    # 使用 KDE 曲线和平滑直方图
    counts, bins, patches = plt.hist(std_k, bins=50, density=True, color='skyblue', edgecolor='white', alpha=0.7)
    plt.axvline(np.mean(std_k), color='red', linestyle='dashed', linewidth=2, label=f'Mean = {np.mean(std_k):.3f}')
    plt.title("Distribution of 3-Channel Slope Std ($std(k_r, k_g, k_b)$)", fontsize=14)
    plt.xlabel("Standard Deviation $\sigma_k$", fontsize=12)
    plt.ylabel("Density", fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.scatter(std_k, errors, alpha=0.1, color='teal', s=10, label='Empirical Absolute Error')
    
    theoretical_bound = np.sqrt(2/3) * np.sort(std_k)
    plt.plot(np.sort(std_k), theoretical_bound, color='crimson', linewidth=2, label='Theoretical Upper Bound ($\sqrt{2/3}\sigma_k$)')
    
    plt.title("Equivalence Verification: Error vs. Std", fontsize=14)
    plt.xlabel("Standard Deviation $\sigma_k$", fontsize=12)
    plt.ylabel("Absolute Error $|t_{DCGLP} - t_{GLP}|$", fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    viz_path = os.path.join(OUTPUT_DIR, "equivalence_verification.png")
    plt.savefig(viz_path, dpi=300, bbox_inches="tight")
    print(f"\n[成功] 等价性统计验证图已保存至: {viz_path}")
    plt.show()

if __name__ == '__main__':
    print("=" * 60)
    print(" 开始命题3等价性统计验证... ".center(50))
    print("=" * 60)
    std_data, err_data = extract_equivalence_stats()
    plot_equivalence(std_data, err_data)