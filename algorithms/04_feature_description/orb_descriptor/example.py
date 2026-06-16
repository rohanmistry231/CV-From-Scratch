import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from orb_descriptor import ORBDescriptor


def main():
    np.random.seed(42)

    image = np.random.randint(0, 256, size=(32, 32), dtype=np.uint8)
    image[12:20, 12:20] = 200
    image[14:18, 14:18] = 30

    orb = ORBDescriptor(n_features=10, scale_factor=1.2, n_levels=4)
    keypoints, descriptors = orb.detect_and_compute(image)

    print(f"Detected {len(keypoints)} keypoints")
    print(f"Descriptors shape: {descriptors.shape}")

    for i, (y, x, scale, angle) in enumerate(keypoints[:5]):
        print(f"  KP {i}: ({y:.1f}, {x:.1f}), scale={scale:.2f}, angle={angle:.3f} rad")


if __name__ == "__main__":
    main()
