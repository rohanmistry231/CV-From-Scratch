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
ConnectedComponents = _mod.ConnectedComponents


def main() -> None:
    np.random.seed(42)

    image = np.zeros((32, 32), dtype=np.uint8)
    image[2:10, 2:10] = 255
    image[2:10, 20:28] = 255
    image[20:28, 10:22] = 255

    cc = ConnectedComponents(connectivity=8)
    labeled = cc.label(image)
    stats = cc.label_stats(labeled)

    print("Labeled image:\n", labeled)
    print()
    for label_id, s in stats.items():
        print(f"Component {label_id}: area={s['area']}, "
              f"centroid=({s['centroid'][0]:.1f}, {s['centroid'][1]:.1f})")


if __name__ == "__main__":
    main()
