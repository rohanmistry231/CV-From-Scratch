import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from algorithms.meanshift_tracker import MeanShiftTracker

np.random.seed(42)


def main():
    h, w = 80, 80
    frames = []
    for t in range(10):
        frame = np.zeros((h, w), dtype=np.uint8)
        cx, cy = 20 + t * 3, 20 + t * 2
        for dy in range(-5, 6):
            for dx in range(-5, 6):
                if dx * dx + dy * dy <= 25:
                    yy, xx = cy + dy, cx + dx
                    if 0 <= yy < h and 0 <= xx < w:
                        frame[yy, xx] = 200
        frames.append(frame)

    tracker = MeanShiftTracker(max_iter=10, epsilon=1.0)
    tracker.initialize(frames[0], (15, 15, 15, 15))

    print("Frame  |  Position (y, x)")
    print("-------|-----------------")
    for t, frame in enumerate(frames):
        roi = tracker.track(frame) if t > 0 else tracker.roi
        print(f"  {t:2d}   |  ({roi[0]:3d}, {roi[1]:3d})")

    print(f"\nTarget histogram bins: {len(tracker.target_hist)}")


if __name__ == "__main__":
    main()
