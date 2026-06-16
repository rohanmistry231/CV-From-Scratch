# Blob Detector (LoG)

> **Category:** 03 Feature Detection

---

## 1. One-Line Summary
Blob detector finds regions with distinct brightness in an image using Laplacian of Gaussian (LoG) scale-space maxima.

## 2. Intuition
Blobs are regions that are brighter or darker than their surroundings. Convolving with a LoG filter at multiple scales produces strong responses at blob centers. Finding local maxima across both space and scale yields blob positions and sizes.

## 3. The Math
LoG kernel: `LoG(x, y; σ) = (x² + y² - 2σ²) / σ⁴ · exp(-(x² + y²) / (2σ²))`

Scale-normalized: `LoGₙₒᵣₘ = σ² · LoG`

Blob radius: `r = σ · √2`

## 4. Pseudocode
```
1. For each sigma in scale range:
   a. Create LoG kernel of appropriate size
   b. Convolve image with LoG kernel
   c. Multiply by σ² for scale normalization
2. Find local maxima in 3D space (y, x, sigma)
3. Threshold responses
4. Return blob positions and sigma (radius)
```

## 5. Assumptions & When to Use
- Blobs are roughly circular/elliptical with Gaussian-like intensity profile
- Works well for detecting objects, keypoints, and regions of interest
- Assumes blob contrast is significant relative to the threshold

## 6. Pros & Cons
**Pros:** Scale-invariant, detects regions (not just corners), robust
**Cons:** Computationally expensive (multiple convolutions), sensitive to threshold

## 7. Time & Complexity
- **Time:** O(N·H·W·k²) for N scales with kernel size k
- **Space:** O(H·W·N) for the scale space

## 8. Hyperparameters
- `min_sigma` / `max_sigma` – range of blob sizes to detect
- `num_sigma` – number of scale steps
- `threshold` – minimum absolute response for a blob

## 9. Implementation Notes
- Scale-normalized LoG responses enable fair comparison across scales
- 3D non-maximum suppression over (y, x, sigma) neighborhood
- Kernel size adapts to sigma (2·ceil(3σ) + 1)

## 10. How to Run
```bash
python algorithms/03_feature_detection/blob_detector/example.py
```

## 11. Interview Q&A

**Q1: Why multiply LoG by σ²?**
A: Scale normalization ensures that blob responses at different scales are comparable; otherwise larger blobs produce weaker responses.

**Q2: What is the relationship between sigma and blob radius?**
A: The blob radius r = σ · √2 for a LoG filter; the filter has its strongest response at this radius.

**Q3: How does the LoG differ from the DoG?**
A: Difference of Gaussians (DoG) approximates LoG and is computationally cheaper. LoG is more theoretically principled.

**Q4: Can this detect both bright and dark blobs?**
A: Yes — bright blobs produce positive LoG responses and dark blobs produce negative responses; take absolute value or check sign.

## 12. Further Reading
- Lindeberg, T. "Feature Detection with Automatic Scale Selection." IJCV, 1998.
- Lowe, D. "Distinctive Image Features from Scale-Invariant Keypoints." IJCV, 2004.
