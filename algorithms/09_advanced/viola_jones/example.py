import sys
import os
import importlib.util

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np

_algo_path = os.path.join(
    os.path.dirname(__file__), "algorithm.py"
)
_spec = importlib.util.spec_from_file_location("vj_algorithm", os.path.abspath(_algo_path))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
ViolaJonesDetector = _mod.ViolaJonesDetector


def main() -> None:
    np.random.seed(42)

    pos_images = []
    for _ in range(5):
        img = np.random.rand(24, 24) * 30
        img[6:18, 6:18] += 150
        pos_images.append(np.clip(img, 0, 255).astype(np.uint8))

    neg_images = []
    for _ in range(5):
        img = np.random.rand(24, 24) * 255
        neg_images.append(img.astype(np.uint8))

    detector = ViolaJonesDetector(num_classifiers=3)
    detector.train(pos_images, neg_images)

    print(f"Trained {len(detector.classifiers_)} weak classifiers")

    test_pos = np.clip(
        np.random.rand(48, 48) * 30 + 150, 0, 255
    ).astype(np.uint8)
    detections = detector.detect(test_pos)
    print(f"Detections on positive image: {len(detections)}")
    for det in detections:
        print(f"  Box: x={det[0]}, y={det[1]}, w={det[2]}, h={det[3]}")

    test_neg = np.random.randint(0, 255, (48, 48), dtype=np.uint8)
    detections_neg = detector.detect(test_neg)
    print(f"Detections on negative image: {len(detections_neg)}")

    print("ViolaJonesDetector example completed.")


if __name__ == "__main__":
    main()
