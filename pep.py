import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Check current folder
print("Current Folder:", os.getcwd())
print("Files:", os.listdir())

# Read image
img = cv2.imread("minion.jpg", cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Error: Image not found!")
    exit()

# ---------- Gaussian Noise ----------
gaussian = np.random.normal(0, 25, img.shape)
gaussian_noisy = img + gaussian
gaussian_noisy = np.clip(gaussian_noisy, 0, 255).astype(np.uint8)

# ---------- Salt & Pepper Noise ----------
sp_noisy = img.copy()

prob = 0.02
rnd = np.random.rand(*img.shape)

sp_noisy[rnd < prob / 2] = 0
sp_noisy[rnd > 1 - prob / 2] = 255

# ---------- Display Images ----------
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(img, cmap="gray")
plt.title("Original")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(gaussian_noisy, cmap="gray")
plt.title("Gaussian Noise")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(sp_noisy, cmap="gray")
plt.title("Salt & Pepper Noise")
plt.axis("off")

plt.tight_layout()
plt.show()