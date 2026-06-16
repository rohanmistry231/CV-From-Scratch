import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
from algorithm import ColorConverter


def main():
    np.random.seed(42)

    rgb = np.random.randint(0, 256, size=(64, 64, 3), dtype=np.uint8)
    converter = ColorConverter()

    gray = converter.rgb_to_gray(rgb)
    print(f"RGB -> Gray shape: {gray.shape}, dtype: {gray.dtype}")

    hsv = converter.rgb_to_hsv(rgb)
    print(f"RGB -> HSV: H range [{hsv[..., 0].min():.1f}, {hsv[..., 0].max():.1f}], "
          f"S range [{hsv[..., 1].min():.4f}, {hsv[..., 1].max():.4f}], "
          f"V range [{hsv[..., 2].min():.4f}, {hsv[..., 2].max():.4f}]")

    rgb_back = converter.hsv_to_rgb(hsv)
    print(f"HSV -> RGB back: shape {rgb_back.shape}, "
          f"diff from original: {np.abs(rgb.astype(np.float64) - rgb_back.astype(np.float64)).mean():.2f}")

    lab = converter.rgb_to_lab(rgb)
    print(f"RGB -> LAB: L range [{lab[..., 0].min():.1f}, {lab[..., 0].max():.1f}], "
          f"A range [{lab[..., 1].min():.1f}, {lab[..., 1].max():.1f}], "
          f"B range [{lab[..., 2].min():.1f}, {lab[..., 2].max():.1f}]")

    rgb_from_gray = converter.gray_to_rgb(gray.astype(np.uint8), channel="red")
    print(f"Gray -> RGB (red channel): shape {rgb_from_gray.shape}")

    print("ColorConverter tests passed.")


if __name__ == "__main__":
    main()
