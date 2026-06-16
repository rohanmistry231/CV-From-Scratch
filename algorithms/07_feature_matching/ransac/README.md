# RANSAC

> **Category:** 07 Feature Matching

---

## 1. One-Line Summary
Robustly estimates a homography from point correspondences by iteratively sampling minimal subsets and selecting the model with the most inliers.

## 2. Intuition
Correspondences between images are rarely all correct (outliers exist). RANSAC repeatedly picks 4 random matches, computes a homography, and counts how many points agree. The homography with the largest consensus wins.

## 3. The Math
**DLT (Direct Linear Transform)**: Build a $2n \times 9$ matrix $A$ from $n$ point pairs and solve $Ah = 0$ via SVD. The solution is the last singular vector reshaped into $3 \times 3$.

**Reprojection error**: $\|H \cdot p_s - p_d\|_2 < \text{threshold}$ determines inliers.

## 4. Pseudocode
```
best_H = None, best_count = 0
for i in range(n_iterations):
    sample 4 random matches
    H = DLT(sample)
    count inliers with reprojection error < threshold
    if count > best_count:
        best_H, best_count = H, count
refit best_H on all inliers
return best_H
```

## 5. Assumptions & When to Use
- At least 4 good matches exist (for homography)
- Scene is planar or camera rotates purely
- Outliers are a minority (< 50% is helpful but not required)

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Very robust to outliers | Non-deterministic result |
| Simple to implement | Must tune threshold and iterations |
| Generalizable to other problems | Struggles when inliers < 50% |

## 7. Time & Space Complexity
- **Time**: O(K * N) where K = iterations, N = points
- **Space**: O(N) for points and inlier mask

## 8. Hyperparameters
- `n_iterations`: more iterations → higher chance of finding good model
- `threshold`: inlier cutoff in pixel distance
- `min_inliers`: reject models that don't have enough support

## 9. Implementation Notes
- Homography refit on all inliers at the end improves accuracy
- SVD-based DLT is numerically stable
- Seed set to `42` for reproducibility

## 10. How to Run
```
cd CV-From-Scratch
python -m algorithms.ransac.example
```

## 11. Interview Q&A

**Q: How many iterations does RANSAC need?**
A: $K = \frac{\log(1-p)}{\log(1-w^s)}$ where $p$ is desired probability of success, $w$ is inlier ratio, $s$ is sample size (4 for homography).

**Q: What happens if more than 50% of matches are outliers?**
A: Standard RANSAC may fail. Use PROSAC or MLESAC which are more robust in high-outlier scenarios.

**Q: Why 4 points for homography?**
A: Each point pair gives 2 equations. Homography has 8 degrees of freedom, so 4 pairs (8 equations) are the minimum needed.

**Q: What's the difference between DLT and direct inversion?**
A: DLT solves the homogeneous system $Ah=0$ via SVD, which handles the scale ambiguity naturally and is numerically stable even with noisy data.

## 12. Further Reading
- Fischler & Bolles, "Random Sample Consensus: A Paradigm for Model Fitting" (1981)
- Hartley & Zisserman, "Multiple View Geometry in Computer Vision"
