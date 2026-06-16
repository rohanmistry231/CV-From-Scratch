import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from algorithms.feature_matcher import FeatureMatcher

np.random.seed(42)


def main():
    n_points = 20
    original = np.random.randn(n_points, 64)
    noisy = original + np.random.randn(n_points, 64) * 0.1

    matcher = FeatureMatcher(norm_type='l2')
    matches = matcher.match(original, noisy)
    correct = sum(1 for m in matches if m[0] == m[1])
    print(f"L2 matching: {correct}/{n_points} correct matches")

    knn = matcher.knn_match(original, noisy, k=2)
    filtered = matcher.ratio_test(knn, ratio=0.75)
    print(f"After ratio test: {len(filtered)} matches kept")

    binary_d1 = (np.random.randn(10, 32) > 0).astype(np.uint8)
    binary_d2 = (np.random.randn(10, 32) > 0).astype(np.uint8)
    matcher_h = FeatureMatcher(norm_type='hamming')
    h_matches = matcher_h.match(binary_d1, binary_d2)
    print(f"Hamming match example: idx1={h_matches[0][0]}, idx2={h_matches[0][1]}, dist={h_matches[0][2]}")


if __name__ == "__main__":
    main()
