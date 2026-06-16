# HOG Descriptor

> **Category:** 04 Feature Description

---

## 1. One-Line Summary
Histogram of Oriented Gradients (HOG) describes image structure by counting gradient orientations in local cells normalized over overlapping blocks.

## 2. Intuition
Object appearance and shape can be characterized by the distribution of local intensity gradients. HOG divides the image into cells, computes histograms of gradient directions, and normalizes over blocks for illumination invariance.

## 3. The Math
Gradient magnitude and angle:
```
g = √(gx² + gy²),  θ = atan2(gy, gx)
```

Each pixel votes into its cell's orientation histogram weighted by gradient magnitude. Blocks of cells are L2-normalized:

```
v ← v / √(||v||² + ε)
v ← clip(v, 0, 0.2)
v ← v / √(||v||² + ε)
```

## 4. Pseudocode
```
1. Compute gradient magnitude and direction
2. Divide image into cells (e.g. 8×8)
3. For each cell, build orientation histogram (9 bins)
4. Group cells into blocks (e.g. 2×2)
5. Normalize each block (L2-Hys)
6. Concatenate all block vectors
```

## 5. Assumptions & When to Use
- Object edges and corners are well-captured by gradient distributions
- Works well for pedestrian detection and object recognition
- Assumes consistent object orientation and scale

## 6. Pros & Cons
**Pros:** Excellent for object detection (especially people), robust to illumination
**Cons:** Computationally expensive, not rotation invariant, large feature vector

## 7. Time & Space Complexity
- **Time:** O(H·W) for gradients, O(H·W·B) for histogramming
- **Space:** O((H/cell_size)·(W/cell_size)·nbins·block_size²) for feature vector

## 8. Hyperparameters
- `cell_size` – size of each cell (e.g., 8×8)
- `block_size` – cells per block (e.g., 2×2)
- `nbins` – orientation bins (typically 9)
- `orientations` – 'unsigned' (0-180°) or 'signed' (0-360°)

## 9. Implementation Notes
- Uses Sobel gradients for x and y derivatives
- Bilinear interpolation between bins (simplified to nearest bin here)
- L2-Hys normalization: L2 norm, clip to 0.2, renormalize
- Feature vector length: n_blocks_y × n_blocks_x × block_size² × nbins

## 10. How to Run
```bash
python algorithms/04_feature_description/hog_descriptor/example.py
```

## 11. Interview Q&A

**Q1: Why normalize over blocks?**
A: Block normalization provides invariance to illumination and contrast changes.

**Q2: Why use unsigned gradients (0-180°)?**
A: For pedestrian detection, the direction of the gradient (light-to-dark vs dark-to-light) doesn't matter; unsigned gradients reduce the feature dimension and improve performance.

**Q3: How is HOG different from SIFT?**
A: HOG operates on a dense grid, while SIFT computes descriptors at sparse keypoints. Both use gradient histograms.

**Q4: What is the typical feature vector size for a 64×128 image with default parameters?**
A: With cell_size=8, block_size=2, nbins=9: (7×15) × 4 × 9 = 3780 dimensions.

## 12. Further Reading
- Dalal, N. & Triggs, B. "Histograms of Oriented Gradients for Human Detection." CVPR, 2005.
- OpenCV HOG documentation.
