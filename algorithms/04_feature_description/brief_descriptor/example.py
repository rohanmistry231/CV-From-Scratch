import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from brief_descriptor import BRIEFDescriptor


def main():
    np.random.seed(42)

    image1 = np.random.randint(0, 256, size=(64, 64), dtype=np.uint8)
    image2 = image1.copy()
    image2[20:40, 20:40] = np.random.randint(0, 256, size=(20, 20), dtype=np.uint8)

    keypoints = [(15, 15), (30, 30), (45, 45), (10, 50), (50, 10)]

    brief = BRIEFDescriptor(n_bits=256, patch_size=45)
    desc1 = brief.compute(image1, keypoints)
    desc2 = brief.compute(image2, keypoints)

    print(f"Image 1 descriptors shape: {desc1.shape}")
    print(f"Image 2 descriptors shape: {desc2.shape}")

    matches = brief.match(desc1, desc2)
    print(f"\nMatches (idx1, idx2, Hamming distance):")
    for m in matches[:10]:
        print(f"  {m}")


if __name__ == "__main__":
    main()
