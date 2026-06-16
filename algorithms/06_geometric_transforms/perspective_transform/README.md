# Perspective Transform

> **Category:** 06 — Geometric Transforms

---

## 1. One-Line Summary

Compute a 3×3 homography from point correspondences using the Direct Linear Transform (DLT) and warp images with perspective distortion.

## 2. Intuition

A perspective (projective) transform maps straight lines to straight lines but does not preserve parallelism — parallel lines converge at vanishing points. It is the most general 2D linear transformation.

## 3. The Math

**Homography:** A 3×3 matrix \( H \) such that for corresponding points:

\[
\begin{bmatrix} u \\ v \\ 1 \end{bmatrix}
\sim H
\begin{bmatrix} x \\ y \\ 1 \end{bmatrix}
\quad\Rightarrow\quad
\begin{bmatrix} u \\ v \end{bmatrix}
=
\begin{bmatrix}
h_{00}x + h_{01}y + h_{02} \\
h_{10}x + h_{11}y + h_{12} \\
h_{20}x + h_{21}y + h_{22}
\end{bmatrix}
\]

**DLT:** Each correspondence gives two equations; 4+ correspondences produce an overdetermined system solved by SVD.

## 4. Pseudocode

```
build matrix A (2N × 9) from point pairs
[−x, −y, −1,  0,  0,  0, ux, uy, u]
[ 0,  0,  0, −x, −y, −1, vx, vy, v]
solve Ah = 0 via SVD (last row of V^T)
reshape to 3×3, normalize so H[2,2] = 1
```

## 5. Assumptions & When to Use

- At least 4 non-collinear point correspondences.
- Good for image stitching, perspective correction, AR marker detection.
- Points must be in general position (no three collinear in each set).

## 6. Pros & Cons

| Pros | Cons |
|------|------|
| Handles full 8-DOF perspective warp | Requires explicit point correspondences |
| DLT is closed-form (no iteration) | Sensitive to noise in point positions |
| Can be used for camera calibration | Over 4 points → least-squares still sensitive to outliers |

## 7. Time & Complexity

- **Time:** \( O(N) \) for building A, \( O(1) \) for 9×9 SVD.
- **Warp:** \( O(HW) \) per output pixel.
- **Space:** \( O(N + 9^2) \) for A and SVD.

## 8. Hyperparameters

- `src_points`, `dst_points` — point correspondences (N ≥ 4).
- `output_shape` — warp output size.

## 9. Implementation Notes

- DLT constructs a \( 2N \times 9 \) matrix A and solves via `np.linalg.svd`.
- The homography is normalized so that \( H_{22} = 1 \).
- Warping uses inverse mapping with bilinear interpolation.

## 10. How to Run

```bash
python algorithms/06_geometric_transforms/perspective_transform/example.py
```

## 11. Interview Q&A

**Q1: How many point correspondences are needed?**
A1: At least 4 (each gives 2 equations, homography has 8 degrees of freedom). More pairs → more robust.

**Q2: Why is a homography a 3×3 matrix with 8 DOF?**
A2: It is homogeneous — scale doesn't matter. The 9 elements have 8 independent ratios.

**Q3: What happens if three points are collinear?**
A3: The matrix A becomes rank-deficient and the solution degenerates (singular SVD).

**Q4: How does DLT handle >4 points?**
A4: It builds an overdetermined system and finds the least-squares solution (minimizing \(\|Ah\|\) subject to \(\|h\|=1\)).

## 12. Further Reading

- [Hartley & Zisserman — Multiple View Geometry in Computer Vision](https://www.robots.ox.ac.uk/~vgg/hzbook/)
- [OpenCV: Homography](https://docs.opencv.org/master/d9/dab/tutorial_homography.html)
- [DLT — Wikipedia](https://en.wikipedia.org/wiki/Direct_linear_transformation)
