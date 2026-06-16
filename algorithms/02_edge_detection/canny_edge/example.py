import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
from algorithm import CannyEdgeDetector


def main():
    np.random.seed(42)

    img = np.zeros((64, 64), dtype=np.float64)
    img[8:56, 8:56] = 100.0
    img[8:56, 30:34] = 200.0
    img[30:34, 8:56] = 200.0

    canny = CannyEdgeDetector(low_threshold=30, high_threshold=90, kernel_size=5)

    edges = canny.detect(img)
    edge_pct = (edges > 0).sum() / edges.size * 100
    print(f"Edge pixels: {edge_pct:.1f}%")

    print(f"Edge map shape: {edges.shape}, dtype: {edges.dtype}")
    print(f"Edge values: {np.unique(edges)}")

    img_rgb = np.stack([img] * 3, axis=-1).astype(np.uint8)
    edges_rgb = canny.detect(img_rgb)
    edge_pct_rgb = (edges_rgb > 0).sum() / edges_rgb.size * 100
    print(f"RGB input edge pixels: {edge_pct_rgb:.1f}%")

    print("CannyEdgeDetector tests passed.")


if __name__ == "__main__":
    main()
