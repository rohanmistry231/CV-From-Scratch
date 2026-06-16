import sys
import os
import importlib
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
module = importlib.import_module("algorithms.03_feature_detection.blob_detector.algorithm")
BlobDetector = module.BlobDetector


def main():
    np.random.seed(42)

    image = np.zeros((32, 32), dtype=np.float64)

    yy, xx = np.ogrid[:32, :32]
    circle1 = (yy - 8) ** 2 + (xx - 16) ** 2 <= 9
    circle2 = (yy - 24) ** 2 + (xx - 8) ** 2 <= 16
    circle3 = (yy - 16) ** 2 + (xx - 24) ** 2 <= 4
    image[circle1] = 0.8
    image[circle2] = 0.9
    image[circle3] = 0.7

    detector = BlobDetector(min_sigma=1, max_sigma=4, num_sigma=10, threshold=0.1)
    blobs = detector.detect(image)

    print(f"Detected {len(blobs)} blobs")
    for y, x, sigma, response in blobs:
        radius = sigma * np.sqrt(2)
        print(f"  Blob at ({y}, {x}) - sigma: {sigma:.2f}, radius: {radius:.2f}, response: {response:.4f}")


if __name__ == "__main__":
    main()
