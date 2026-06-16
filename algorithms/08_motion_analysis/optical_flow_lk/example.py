import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from algorithms.optical_flow_lk import LucasKanadeOpticalFlow

np.random.seed(42)


def main():
    h, w = 40, 50
    img1 = np.random.rand(h, w).astype(np.float64)

    shift_x, shift_y = 2.0, 1.0
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    map_x = np.clip(xx + shift_x, 0, w - 1)
    map_y = np.clip(yy + shift_y, 0, h - 1)
    img2 = np.zeros_like(img1)
    for y in range(h):
        for x in range(w):
            sx, sy = map_x[y, x], map_y[y, x]
            x0, y0 = int(np.floor(sx)), int(np.floor(sy))
            x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
            if x0 >= 0 and y0 >= 0:
                wa = (x1 - sx) * (y1 - sy)
                wb = (sx - x0) * (y1 - sy)
                wc = (x1 - sx) * (sy - y0)
                wd = (sx - x0) * (sy - y0)
                img2[y, x] = (wa * img1[y0, x0] + wb * img1[y0, x1] +
                              wc * img1[y1, x0] + wd * img1[y1, x1])

    lk = LucasKanadeOpticalFlow(window_size=5)
    flow_x, flow_y = lk.compute(img1, img2)

    mean_vx = np.mean(flow_x[5:-5, 5:-5])
    mean_vy = np.mean(flow_y[5:-5, 5:-5])
    print(f"Ground truth flow: ({shift_x}, {shift_y})")
    print(f"Mean estimated flow: ({mean_vx:.3f}, {mean_vy:.3f})")


if __name__ == "__main__":
    main()
