# Harris Corner Detector

> **Category:** 03 Feature Detection

---

## 1. One-Line Summary
The Harris corner detector identifies points in an image where intensity changes sharply in multiple directions, using the eigenvalues of the second-moment matrix.

## 2. Intuition
Corners are regions where shifting a small window in any direction produces a large intensity change. Harris measures this via the auto-correlation matrix M; if both eigenvalues are large, the point is a corner.

## 3. The Math
Compute the structure tensor (second-moment matrix):

```
M = | Σ Ix²   Σ Ixy |
    | Σ Ixy   Σ Iy²  |
```

Corner response: `R = det(M) - k · trace(M)² = λ₁λ₂ - k(λ₁ + λ₂)²`

where `Ix`, `Iy` are image gradients (Sobel), summed over a Gaussian window.

## 4. Pseudocode
```
1. Compute Ix, Iy using Sobel kernels
2. Compute Ixx = Ix², Iyy = Iy², Ixy = Ix·Iy
3. Apply Gaussian blur to Ixx, Iyy, Ixy → Sxx, Syy, Sxy
4. For each pixel:
   R = (Sxx·Syy - Sxy²) - k·(Sxx + Syy)²
5. Threshold R and apply non-maximum suppression
6. Return corner coordinates
```

## 5. Assumptions & When to Use
- Assumes corners are at intersections of two edges
- Works well for textured scenes, tracking, and matching
- Not invariant to scale changes (corners at one scale may disappear at another)

## 6. Pros & Cons
**Pros:** Simple, fast, rotation-invariant, widely understood
**Cons:** Not scale-invariant, sensitive to noise, threshold-dependent

## 7. Time & Space Complexity
- **Time:** O(H·W·k²) per image (H×W, k kernel size)
- **Space:** O(H·W) for gradient and response maps

## 8. Hyperparameters
- `k` – free parameter (typically 0.04–0.06)
- `threshold` – minimum response to keep a corner
- `window_size` – Sobel kernel size and Gaussian sigma

## 9. Implementation Notes
- Uses pure NumPy with manual convolution (no OpenCV)
- Sobel gradients are computed with 3×3 kernels
- Gaussian weighting is approximated by smoothing with a Gaussian kernel
- NMS suppresses weaker corners within a `min_distance` radius

## 10. How to Run
```bash
python algorithms/03_feature_detection/harris_corner/example.py
```

## 11. Interview Q&A

**Q1: Why is the Harris detector rotation-invariant?**
A: The response R is based on eigenvalues of M, which are rotation-invariant because M is a symmetric tensor and eigenvalues are preserved under rotation.

**Q2: What happens if both eigenvalues are small?**
A: The pixel lies in a flat region; the response R is near zero.

**Q3: How does k affect detection?**
A: Higher k reduces the number of false corners but may miss true corners. Typical values are 0.04–0.06.

**Q4: What is the difference between Harris and Shi-Tomasi?**
A: Harris uses R = det(M) - k·trace(M)²; Shi-Tomasi uses the minimum eigenvalue λ_min directly.

**Q5: Why apply Gaussian weighting to the gradient products?**
A: To give more importance to gradients near the center of the window, reducing noise sensitivity.

## 12. Further Reading
- Harris, C. & Stephens, M. "A Combined Corner and Edge Detector." Alvey Vision Conference, 1988.
- Szeliski, R. "Computer Vision: Algorithms and Applications."
