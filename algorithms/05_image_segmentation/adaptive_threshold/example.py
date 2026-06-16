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
AdaptiveThreshold = _mod.AdaptiveThreshold


def main() -> None:
    np.random.seed(42)

    h, w = 64, 64
    ramp = np.linspace(0, 100, w).reshape(1, w)
    illumination = np.tile(ramp, (h, 1))
    circles = np.zeros((h, w))
    cx, cy = w // 4, h // 2
    x, y = np.ogrid[:h, :w]
    circles[(x - cy) ** 2 + (y - cx) ** 2 < 300] = 180
    cx2, cy2 = 3 * w // 4, h // 2
    circles[(x - cy2) ** 2 + (y - cx2) ** 2 < 300] = 180
    image = np.clip(illumination + circles, 0, 255).astype(np.uint8)

    adapt = AdaptiveThreshold(block_size=15, C=5, method="mean")
    binary = adapt.transform(image)

    print(f"Block size: {adapt.block_size}, C: {adapt.C}")
    print(f"Mean pixel value: {image.mean():.1f}")
    print(f"Foreground ratio:  {np.sum(binary == 255) / binary.size:.3f}")
    print(f"Background ratio:  {np.sum(binary == 0) / binary.size:.3f}")


if __name__ == "__main__":
    main()
