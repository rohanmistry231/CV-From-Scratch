import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from algorithms.background_subtractor import BackgroundSubtractor

np.random.seed(42)


def main():
    h, w = 50, 50
    bg = np.ones((h, w), dtype=np.uint8) * 128

    bgs = BackgroundSubtractor(history=5, threshold=20, learning_rate=0.3)

    for t in range(10):
        frame = bg.copy()
        obj_x, obj_y = 20 + t, 20 + t // 2
        if 0 <= obj_y < h and 0 <= obj_x < w:
            frame[obj_y:obj_y + 5, obj_x:obj_x + 5] = 255

        fg = bgs.apply(frame)
        fg_ratio = np.sum(fg > 0) / fg.size

        if t == 0:
            print(f"Frame {t}: fg ratio = {fg_ratio:.3f} (expected ~0, init)")
        elif t >= 1:
            print(f"Frame {t}: fg ratio = {fg_ratio:.3f} (object at ({obj_x}, {obj_y}))")

    print(f"\nFinal background mean: {np.mean(bgs.get_background()):.1f}")


if __name__ == "__main__":
    main()
