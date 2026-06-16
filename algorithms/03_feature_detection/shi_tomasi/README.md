# Shi-Tomasi Corner Detector

> **Category:** 03 Feature Detection

---

## 1. One-Line Summary
Shi-Tomasi corner detector uses the minimum of the two eigenvalues of the structure tensor as the corner measure, often performing better than Harris.

## 2. Intuition
Instead of combining eigenvalues with a formula, Shi-Tomasi directly uses the smaller eigenvalue. A corner should have both eigenvalues large; the minimum captures the "weakest" direction — both must be strong.

## 3. The Math
Structure tensor M:

```
M = | Σ Ix²   Σ Ixy |
    | Σ Ixy   Σ Iy²  |
```

Corner score: `R = min(λ₁, λ₂)` where λ₁, λ₂ are eigenvalues of M.

## 4. Pseudocode
```
1. Compute Ix, Iy with Sobel
2. Compute Ixx, Iyy, Ixy
3. Gaussian blur the products
4. For each pixel: compute eigenvalues of M, score = min(λ₁, λ₂)
5. Threshold at quality_level * max_score
6. Apply NMS with min_distance
7. Return top max_corners
```

## 5. Assumptions & When to Use
- Assumes corners are stable under small affine transformations
- Used in OpenCV's goodFeaturesToTrack
- Works well for tracking and optical flow

## 6. Pros & Cons
**Pros:** Better than Harris in many cases, simple eigenvalue criterion
**Cons:** Not scale-invariant, more expensive than Harris (eigenvalue computation)

## 7. Time & Space Complexity
- **Time:** O(H·W) for gradient computation, O(H·W) for eigenvalue decomposition per pixel
- **Space:** O(H·W) for score map

## 8. Hyperparameters
- `max_corners` – maximum number of corners to return
- `quality_level` – fraction of the maximum score used as threshold
- `min_distance` – minimum distance between corners

## 9. Implementation Notes
- Uses `np.linalg.eigvalsh` for symmetric eigenvalue decomposition
- NMS is distance-based rather than grid-based
- Score map is computed pixelwise

## 10. How to Run
```bash
python algorithms/03_feature_detection/shi_tomasi/example.py
```

## 11. Interview Q&A

**Q1: How does Shi-Tomasi improve over Harris?**
A: It uses min(λ₁, λ₂) directly instead of the heuristic R = det - k·trace², which can be more stable.

**Q2: What makes a good corner in Shi-Tomasi?**
A: Both eigenvalues of M must be large; the minimum eigenvalue measures the weakest gradient direction.

**Q3: When would you use Harris over Shi-Tomasi?**
A: Harris is slightly faster (no eigenvalue decomposition) and works well when k is tuned properly.

**Q4: How does quality_level work?**
A: The threshold is quality_level × max_score; only corners above this threshold are considered.

## 12. Further Reading
- Shi, J. & Tomasi, C. "Good Features to Track." CVPR, 1994.
- OpenCV documentation on goodFeaturesToTrack.
