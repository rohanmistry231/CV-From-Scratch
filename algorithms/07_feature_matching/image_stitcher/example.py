import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from algorithms.image_stitcher import ImageStitcher

np.random.seed(42)


def make_test_image(width, height, offset=0):
    img = np.zeros((height, width), dtype=np.uint8)
    for y in range(height):
        img[y, :] = np.linspace(0, 255, width, dtype=np.uint8)
    img = img + offset
    img = np.clip(img + np.random.randint(-10, 10, img.shape), 0, 255).astype(np.uint8)
    return img


def main():
    width, height = 100, 60
    overlap = 50

    img1 = make_test_image(width, height, offset=0)
    img2 = make_test_image(width, height, offset=40)

    stitcher = ImageStitcher(ratio=0.75, n_matches=4)
    result = stitcher.stitch(img1, img2)

    print(f"Image 1 shape: {img1.shape}")
    print(f"Image 2 shape: {img2.shape}")
    print(f"Stitched shape: {result.shape}")
    print(f"Stitched width = {result.shape[1]} (expected ~{width + overlap})")


if __name__ == "__main__":
    main()
