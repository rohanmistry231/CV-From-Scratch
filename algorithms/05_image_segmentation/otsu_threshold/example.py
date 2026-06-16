import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "_alg", os.path.join(os.path.dirname(__file__), "algorithm.py")
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
OtsuThreshold = _mod.OtsuThreshold


def main() -> None:
    np.random.seed(42)

    h, w = 64, 64
    fg = np.random.normal(loc=180, scale=15, size=(h, w // 2))
    bg = np.random.normal(loc=50, scale=10, size=(h, w // 2))
    image = np.clip(np.concatenate([bg, fg], axis=1), 0, 255).astype(np.uint8)

    otsu = OtsuThreshold()
    binary = otsu.fit_transform(image)

    fg_ratio = np.sum(binary == 255) / binary.size
    bg_ratio = np.sum(binary == 0) / binary.size

    print(f"Optimal threshold: {otsu.threshold_:.1f}")
    print(f"Foreground ratio:  {fg_ratio:.3f}")
    print(f"Background ratio:  {bg_ratio:.3f}")


if __name__ == "__main__":
    main()
