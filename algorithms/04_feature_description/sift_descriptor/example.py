import sys
import os
import importlib
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
module = importlib.import_module(
    "algorithms.04_feature_description.sift_descriptor.algorithm"
)
SIFTDescriptor = module.SIFTDescriptor


def main():
    np.random.seed(42)

    image = np.zeros((32, 32), dtype=np.float64)
    image[8:24, 8:24] = np.random.rand(16, 16) * 0.5 + 0.5

    keypoints = [
        (10, 10, 1.0, 0.0),
        (10, 22, 1.0, 0.0),
        (22, 10, 1.0, 0.0),
        (22, 22, 1.0, 0.0),
    ]

    detector = SIFTDescriptor(num_bins=8, cell_size=4, num_cells=4)
    descriptors = detector.compute(image, keypoints)

    print(f"Descriptors shape: {descriptors.shape}")
    print(f"Descriptor size: {descriptors.shape[1]} (expected: 128)")
    print(f"Number of keypoints: {descriptors.shape[0]}")
    if descriptors.shape[0] > 0:
        print(f"First descriptor (first 16 values): {descriptors[0, :16]}")
        print(f"Descriptor 0 norm: {np.linalg.norm(descriptors[0]):.6f}")


if __name__ == "__main__":
    main()
