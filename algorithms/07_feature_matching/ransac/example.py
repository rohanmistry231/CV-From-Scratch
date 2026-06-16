import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from algorithms.ransac import RANSAC

np.random.seed(42)


def main():
    n_inliers = 40
    n_outliers = 20
    true_H = np.array([[1.0, 0.3, 5.0],
                       [0.2, 0.9, 3.0],
                       [0.0, 0.0, 1.0]])

    src = np.random.randn(n_inliers + n_outliers, 2) * 10
    ones = np.hstack([src, np.ones((len(src), 1))])
    dst_all = (ones @ true_H.T)
    dst = dst_all[:, :2] / dst_all[:, 2:3]

    dst[n_inliers:] += np.random.randn(n_outliers, 2) * 20

    ransac = RANSAC(n_iterations=500, threshold=3.0, min_inliers=10)
    H = ransac.fit(src, dst)

    print(f"Estimated homography:\n{H}")
    print(f"Inliers: {np.sum(ransac.inlier_mask_)}/{len(src)}")

    error = np.linalg.norm(H - true_H, 'fro')
    print(f"Frobenius error from ground truth: {error:.4f}")


if __name__ == "__main__":
    main()
