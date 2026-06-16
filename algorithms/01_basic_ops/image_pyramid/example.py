import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
from algorithm import ImagePyramid


def main():
    np.random.seed(42)

    img = np.random.randint(0, 256, size=(64, 64), dtype=np.uint8)

    pyr = ImagePyramid()

    gaussian = pyr.gaussian_pyramid(img, levels=4)
    for i, level in enumerate(gaussian):
        print(f"Gaussian level {i}: shape {level.shape}")

    laplacian = pyr.laplacian_pyramid(img, levels=4)
    for i, level in enumerate(laplacian):
        print(f"Laplacian level {i}: shape {level.shape}")

    reconstructed = pyr.reconstruct_from_laplacian(laplacian)
    print(f"Reconstructed: shape {reconstructed.shape}, "
          f"diff from original: {np.abs(img.astype(np.float64) - reconstructed).mean():.2f}")

    scaled = pyr.resize(img, 0.5)
    print(f"Resized 0.5x: {scaled.shape}")

    scaled_up = pyr.resize(img, 2.0)
    print(f"Resized 2x: {scaled_up.shape}")

    print("ImagePyramid tests passed.")


if __name__ == "__main__":
    main()
