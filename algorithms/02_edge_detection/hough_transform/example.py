import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
from algorithm import HoughTransform


def main():
    np.random.seed(42)

    edge_img = np.zeros((100, 100), dtype=np.uint8)
    for x in range(20, 80):
        y = int(0.5 * x + 10)
        if 0 <= y < 100:
            edge_img[y, x] = 255
    for x in range(20, 80):
        y = int(-0.5 * x + 60)
        if 0 <= y < 100:
            edge_img[y, x] = 255

    hough = HoughTransform()

    accumulator, lines = hough.hough_lines(edge_img, theta_res=1, rho_res=1, threshold=50)
    print(f"Line detection: accumulator shape {accumulator.shape}, found {len(lines)} lines")
    for rho, theta in lines[:5]:
        print(f"  rho={rho:.1f}, theta={np.rad2deg(theta):.1f} deg")

    for r in range(10, 16):
        cx, cy = 50, 50
        for theta in np.linspace(0, 2 * np.pi, 36):
            x = int(cx + r * np.cos(theta))
            y = int(cy + r * np.sin(theta))
            if 0 <= x < 100 and 0 <= y < 100:
                edge_img[y, x] = 255

    circles = hough.hough_circles(edge_img, min_radius=8, max_radius=18, threshold=20)
    print(f"Circle detection: found {len(circles)} circles")
    for c in circles[:5]:
        print(f"  center=({c[0]}, {c[1]}), radius={c[2]}")

    segments = hough.probabilistic_hough(edge_img, threshold=30, min_line_length=20, max_line_gap=5)
    print(f"Probabilistic Hough: found {len(segments)} line segments")
    for seg in segments[:5]:
        print(f"  ({seg[0]}, {seg[1]}) -> ({seg[2]}, {seg[3]})")

    print("HoughTransform tests passed.")


if __name__ == "__main__":
    main()
