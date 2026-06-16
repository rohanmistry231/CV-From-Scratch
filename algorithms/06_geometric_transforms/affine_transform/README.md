# Affine Transform

> **Category:** 06 — Geometric Transforms

---

## 1. One-Line Summary

Apply 2D affine transformations (rotation, scaling, translation, shearing) to images using inverse mapping and bilinear interpolation.

## 2. Intuition

An affine transform preserves parallelism (lines remain lines, parallel lines stay parallel). It maps every pixel in the output image back to a floating-point position in the input, then samples via interpolation.

## 3. The Math

A 2D affine transform is a 2×3 matrix \( M \):

\[
M = \begin{bmatrix}
a & b & t_x \\
c & d & t_y
\end{bmatrix}
\quad
\begin{bmatrix} x' \\ y' \end{bmatrix}
= M \begin{bmatrix} x \\ y \\ 1 \end{bmatrix}
\]

**Inverse mapping:** For each output pixel \((x', y')\), compute \((x, y) = M^{-1}(x', y')\) and interpolate.

**Bilinear interpolation:** \( f(x,y) = (1-w_x)(1-w_y)f_{00} + w_x(1-w_y)f_{10} + (1-w_x)w_y f_{01} + w_x w_y f_{11} \)

## 4. Pseudocode

```
for each output pixel (x', y'):
    (x, y) = M^{-1} @ (x', y', 1)
    sample = bilinear_interpolate(input, y, x)
    output[y', x'] = sample
```

## 5. Assumptions & When to Use

- Input is a 2D image (grayscale or multi-channel).
- Useful for image registration, data augmentation, and geometric normalization.

## 6. Pros & Cons

| Pros | Cons |
|------|------|
| Preserves straight lines | Shearing can introduce aliasing |
| Composition of transforms is still affine | Only handles linear mappings |
| Efficient inverse mapping avoids holes | Cropping or padding decisions needed at edges |

## 7. Time & Complexity

- **Time:** \( O(H_{out} W_{out}) \) — one interpolation per output pixel.
- **Space:** \( O(H_{out} W_{out}) \) for the output image.

## 8. Hyperparameters

- `matrix` — optional 2×3 initial affine matrix.
- `output_shape` — size of the output image.

## 9. Implementation Notes

- Uses **inverse mapping** to avoid holes in the output.
- Interpolation is bilinear (4 nearest neighbors).
- Rotation is counter-clockwise in degrees.
- Matrices are automatically converted to 3×3 for inversion, then sliced back to 2×3.

## 10. How to Run

```bash
python algorithms/06_geometric_transforms/affine_transform/example.py
```

## 11. Interview Q&A

**Q1: What is the difference between forward and inverse mapping?**
A1: Forward mapping loops over input pixels and scatters them, which can create holes. Inverse mapping loops over output pixels and gathers, avoiding holes.

**Q2: Why is bilinear interpolation preferred over nearest-neighbor?**
A2: Bilinear produces smoother results with less aliasing. Nearest-neighbor preserves hard edges but can look blocky.

**Q3: Can an affine transform represent a perspective distortion?**
A3: No — affine preserves parallelism. Perspective requires a full 3×3 homography.

**Q4: How do you compose two affine transforms?**
A4: Convert both to 3×3 matrices (add [0,0,1] row), multiply, and drop the last row.

## 12. Further Reading

- [Affine Transformations — Wikipedia](https://en.wikipedia.org/wiki/Affine_transformation)
- [OpenCV: Affine Transformations](https://docs.opencv.org/master/d4/d61/tutorial_warp_affine.html)
- [Szeliski, R. — Computer Vision: Algorithms and Applications](http://szeliski.org/Book/)
