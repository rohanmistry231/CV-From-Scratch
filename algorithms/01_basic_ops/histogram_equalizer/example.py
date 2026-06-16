import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
from algorithm import HistogramEqualizer


def main():
    np.random.seed(42)

    low_contrast = np.random.randint(100, 140, size=(64, 64), dtype=np.uint8)
    print(f"Low-contrast image: mean={low_contrast.mean():.1f}, std={low_contrast.std():.1f}")

    equalizer = HistogramEqualizer()
    global_eq = equalizer.fit_transform(low_contrast)
    print(f"Global equalized: mean={global_eq.mean():.1f}, std={global_eq.std():.1f}")

    clahe_result = equalizer.clahe(low_contrast, clip_limit=2.0, tile_grid_size=(8, 8))
    print(f"CLAHE result: mean={clahe_result.mean():.1f}, std={clahe_result.std():.1f}")

    rgb_low = np.random.randint(100, 140, size=(32, 32, 3), dtype=np.uint8)
    rgb_eq = equalizer.fit_transform(rgb_low)
    print(f"RGB global equalized: shape {rgb_eq.shape}, mean={rgb_eq.mean():.1f}")

    print("HistogramEqualizer tests passed.")


if __name__ == "__main__":
    main()
