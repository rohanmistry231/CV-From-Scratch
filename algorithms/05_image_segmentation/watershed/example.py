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
Watershed = _mod.Watershed


def main() -> None:
    np.random.seed(42)

    size = 20
    image = np.zeros((size, size), dtype=np.float64)
    y, x = np.ogrid[:size, :size]
    image[(x - 5) ** 2 + (y - 5) ** 2 < 25] = 200
    image[(x - 14) ** 2 + (y - 5) ** 2 < 25] = 200
    image[(x - 5) ** 2 + (y - 14) ** 2 < 25] = 200
    image = np.clip(image, 0, 255).astype(np.uint8)

    binary = (image > 0).astype(np.uint8) * 255
    dist = Watershed.distance_transform(binary)

    local_min = np.zeros((size, size), dtype=np.int32)
    local_min[5, 5] = 1
    local_min[14, 5] = 2
    local_min[5, 14] = 3

    ws = Watershed()
    labels = ws.segment(image, markers=local_min)

    print("Image shape:", image.shape)
    print("Number of segments:", len(np.unique(labels)) - 1)
    print("Labels:\n", labels)


if __name__ == "__main__":
    main()
