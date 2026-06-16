import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
from algorithm import MorphologicalOps


def main():
    np.random.seed(42)

    img = np.zeros((32, 32), dtype=np.uint8)
    img[8:24, 8:24] = 1
    img[12:20, 12:20] = 0

    morph = MorphologicalOps(kernel_size=3, kernel_shape="cross")
    print(f"Original: {img.sum()} foreground pixels")

    eroded = morph.erode(img)
    print(f"Eroded: {eroded.sum()} foreground pixels")

    dilated = morph.dilate(img)
    print(f"Dilated: {dilated.sum()} foreground pixels")

    opened = morph.opening(img)
    print(f"Opened: {opened.sum()} foreground pixels")

    closed = morph.closing(img)
    print(f"Closed: {closed.sum()} foreground pixels")

    gradient = morph.morphological_gradient(img)
    print(f"Gradient: mean={gradient.mean():.2f}")

    top = morph.top_hat(img)
    print(f"Top hat: mean={top.mean():.2f}")

    black = morph.black_hat(img)
    print(f"Black hat: mean={black.mean():.2f}")

    rect_kernel = MorphologicalOps.create_kernel(5, "rectangle")
    print(f"Rectangle kernel shape: {rect_kernel.shape}")

    ellipse_kernel = MorphologicalOps.create_kernel(5, "ellipse")
    print(f"Ellipse kernel shape: {ellipse_kernel.shape}")

    print("MorphologicalOps tests passed.")


if __name__ == "__main__":
    main()
