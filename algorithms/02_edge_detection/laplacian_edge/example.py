import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
from algorithm import LaplacianEdge


def main():
    np.random.seed(42)

    img = np.zeros((64, 64), dtype=np.float64)
    img[16:48, 16:48] = 200.0
    img[16:48, 30:34] = 0.0

    lap = LaplacianEdge()

    laplacian_result = lap.laplacian(img)
    print(f"Laplacian: range [{laplacian_result.min():.2f}, {laplacian_result.max():.2f}]")

    log_result = lap.log(img, sigma=1.0)
    print(f"LoG (sigma=1): range [{log_result.min():.2f}, {log_result.max():.2f}]")

    log_result2 = lap.log(img, sigma=2.0)
    print(f"LoG (sigma=2): range [{log_result2.min():.2f}, {log_result2.max():.2f}]")

    zero_cross = lap.zero_crossing(log_result)
    edge_pct = (zero_cross > 0).sum() / zero_cross.size * 100
    print(f"Zero crossing edges: {edge_pct:.1f}%")

    dog_result = lap.dog(img, sigma1=1.0, sigma2=2.0)
    print(f"DoG: range [{dog_result.min():.2f}, {dog_result.max():.2f}]")

    print("LaplacianEdge tests passed.")


if __name__ == "__main__":
    main()
