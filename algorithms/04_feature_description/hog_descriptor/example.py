import sys
import os
import importlib
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
module = importlib.import_module("algorithms.04_feature_description.hog_descriptor.algorithm")
HOGDescriptor = module.HOGDescriptor


def main():
    np.random.seed(42)

    image = np.zeros((64, 64), dtype=np.float64)
    image[16:48, 24:40] = 1.0

    detector = HOGDescriptor(cell_size=8, block_size=2, nbins=9)
    features = detector.compute(image)

    print(f"Feature vector shape: {features.shape}")
    print(f"Feature vector size: {features.size}")
    print(f"Min: {features.min():.6f}, Max: {features.max():.6f}")
    print(f"Mean: {features.mean():.6f}, Std: {features.std():.6f}")
    print(f"First 10 values: {features[:10]}")


if __name__ == "__main__":
    main()
