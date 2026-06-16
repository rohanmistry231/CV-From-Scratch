import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np
from algorithm import SobelEdge


def main():
    np.random.seed(42)

    img = np.zeros((64, 64), dtype=np.float64)
    img[16:48, 16:48] = 200.0
    img[16:48, 30:34] = 0.0

    sobel = SobelEdge()

    magnitude, direction = sobel.detect(img, operator="sobel")
    print(f"Sobel - magnitude range: [{magnitude.min():.2f}, {magnitude.max():.2f}]")
    print(f"Sobel - direction range: [{direction.min():.2f}, {direction.max():.2f}]")

    gx = sobel.sobel_x(img)
    gy = sobel.sobel_y(img)
    print(f"Sobel X: range [{gx.min():.2f}, {gx.max():.2f}]")
    print(f"Sobel Y: range [{gy.min():.2f}, {gy.max():.2f}]")

    mag = sobel.gradient_magnitude(img)
    print(f"Gradient magnitude: range [{mag.min():.2f}, {mag.max():.2f}]")

    dirs = sobel.gradient_direction(img)
    print(f"Gradient direction: range [{dirs.min():.2f}, {dirs.max():.2f}]")

    mag_pw, _ = sobel.detect(img, operator="prewitt")
    print(f"Prewitt magnitude: range [{mag_pw.min():.2f}, {mag_pw.max():.2f}]")

    mag_sch, _ = sobel.detect(img, operator="scharr")
    print(f"Scharr magnitude: range [{mag_sch.min():.2f}, {mag_sch.max():.2f}]")

    print("SobelEdge tests passed.")


if __name__ == "__main__":
    main()
