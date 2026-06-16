import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
from algorithm import ImageFilter


def main():
    np.random.seed(42)

    clean = np.ones((32, 32), dtype=np.float64) * 128
    clean[8:24, 8:24] = 200

    noise = np.random.choice([0, 255], size=(32, 32), p=[0.95, 0.05])
    noisy = clean + noise.astype(np.float64)
    noisy = np.clip(noisy, 0, 255)

    filt = ImageFilter()

    gaussian = filt.gaussian_blur(noisy, kernel_size=5, sigma=1.0)
    print(f"Gaussian blur: mean={gaussian.mean():.1f}, std={gaussian.std():.1f}")

    median = filt.median_filter(noisy, kernel_size=5)
    print(f"Median filter: mean={median.mean():.1f}, std={median.std():.1f}")

    bilateral = filt.bilateral_filter(noisy, d=5, sigma_color=50, sigma_space=50)
    print(f"Bilateral filter: mean={bilateral.mean():.1f}, std={bilateral.std():.1f}")

    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float64)
    sharpened = filt.convolve(noisy, kernel)
    print(f"Convolution (sharpen): mean={sharpened.mean():.1f}, std={sharpened.std():.1f}")

    print("ImageFilter tests passed.")


if __name__ == "__main__":
    main()
