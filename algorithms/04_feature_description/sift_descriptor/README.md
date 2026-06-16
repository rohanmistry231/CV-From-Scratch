# SIFT Descriptor

> **Category:** 04 Feature Description

---

## 1. One-Line Summary
SIFT (Scale-Invariant Feature Transform) descriptor computes 128-dimensional gradient orientation histograms from 4×4 cells around each keypoint, normalized for illumination and rotation invariance.

## 2. Intuition
Around each detected keypoint, the descriptor captures gradient distributions in a local region. By rotating coordinates to the keypoint's orientation and using Gaussian weighting, it achieves rotation invariance. Normalization provides illumination robustness.

## 3. The Math
Descriptor: 4×4 cells × 8 orientation bins = 128 dimensions

Gaussian weighting: `w(x,y) = exp(-((x-x₀)² + (y-y₀)²) / (2·σ²))`

Tri-linear interpolation distributes each sample to neighboring bins.

Final normalization (L2 then clip at 0.2 then L2 again).

## 4. Pseudocode
```
1. For each keypoint:
2.   Extract rotated patch at keypoint orientation
3.   Compute gradient magnitude and direction
4.   Divide into 4×4 cells
5.   Build 8-bin histogram per cell (tri-linear interpolation)
6.   Apply Gaussian window weighting
7.   Concatenate → 128-dim vector
8.   Normalize, clip at 0.2, renormalize
```

## 5. Assumptions & When to Use
- Keypoints have already been detected (this is descriptor-only)
- Patch contains sufficient texture for meaningful gradients
- Works well for matching, object recognition, and 3D reconstruction

## 6. Pros & Cons
**Pros:** Robust to scale, rotation, illumination; highly discriminative
**Cons:** Computationally expensive, patented (now expired), large descriptor

## 7. Time & Space Complexity
- **Time:** O(K·C²·num_bins) per keypoint (K keypoints, C = cell_size·num_cells)
- **Space:** O(K·128) for descriptors

## 8. Hyperparameters
- `num_bins` – orientation bins per cell (typically 8)
- `cell_size` – pixel size of each cell (typically 4)
- `num_cells` – cells per dimension (typically 4, giving 4×4 grid)

## 9. Implementation Notes
- Descriptor-only implementation (no DoG keypoint detection)
- Keypoints are provided as (y, x, sigma, orientation) tuples
- Orientation is automatically assigned if not provided
- Uses tri-linear interpolation for smooth bin assignment

## 10. How to Run
```bash
python algorithms/04_feature_description/sift_descriptor/example.py
```

## 11. Interview Q&A

**Q1: Why is the descriptor 128 dimensions?**
A: 4×4 spatial cells × 8 orientation bins = 128. This balances discriminability and robustness.

**Q2: How does SIFT achieve rotation invariance?**
A: The descriptor is computed relative to the keypoint's dominant orientation; coordinates are rotated before histogramming.

**Q3: What is the purpose of clipping at 0.2 during normalization?**
A: Reduces the influence of large gradient magnitudes (non-linear illumination effects) — prevents a single bin from dominating.

**Q4: What is tri-linear interpolation in SIFT?**
A: Each gradient sample is distributed to the 8 nearest bin centers (2 spatial × 2 spatial × 2 orientation) weighted by distance, reducing boundary artifacts.

## 12. Further Reading
- Lowe, D. "Distinctive Image Features from Scale-Invariant Keypoints." IJCV, 2004.
- Szeliski, R. "Computer Vision: Algorithms and Applications."
