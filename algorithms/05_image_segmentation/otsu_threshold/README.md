# Otsu's Threshold

> **Category:** 05 — Image Segmentation

---

## 1. One-Line Summary

Automatically compute the optimal threshold to binarize a grayscale image by minimizing intra-class intensity variance.

## 2. Intuition

Otsu's method treats the image as having two classes of pixels (foreground and background) and picks the threshold that makes the two classes as "tight" (low variance) as possible while being as far apart as possible.

## 3. The Math

For every possible threshold \( t \in [0, 255] \):

- \( w_0(t), w_1(t) \) — class weights (proportion of pixels)
- \( \mu_0(t), \mu_1(t) \) — class means

Between-class variance:

\[
\sigma^2_b(t) = w_0(t) \, w_1(t) \, [\mu_0(t) - \mu_1(t)]^2
\]

The optimal threshold is \( t^* = \arg\max_t \sigma^2_b(t) \).

## 4. Pseudocode

```
hist = histogram(image, bins=256)
total = sum(hist)
sum_total = sum(i * hist[i] for i)
sum_bg = 0, w_bg = 0, var_max = 0
for t in 0..255:
    w_bg += hist[t]
    if w_bg == 0 or w_bg == total: continue
    mu_bg = sum_bg / w_bg
    mu_fg = (sum_total - sum_bg) / (total - w_bg)
    var = w_bg * (total - w_bg) * (mu_bg - mu_fg)^2
    if var > var_max: var_max = var, threshold = t
return threshold
```

## 5. Assumptions & When to Use

- **Bimodal histogram** — the image intensity distribution should have two roughly separate peaks.
- Use for documents, OCR, simple object/background separation.
- Avoid when illumination is uneven (use adaptive thresholding instead).

## 6. Pros & Cons

| Pros | Cons |
|------|------|
| Fast, one-pass histogram scan | Fails on unimodal / flat histograms |
| No hyperparameters to tune | Sensitive to noise |
| Deterministic result | Assumes two classes only |

## 7. Time & Space Complexity

- **Time:** \( O(HW + B) \) where \( B = 256 \) bins.
- **Space:** \( O(B) \) for histogram.

## 8. Hyperparameters

None — fully automatic.

## 9. Implementation Notes

- Histogram is computed with `np.histogram`.
- Between-class variance is computed incrementally to avoid recomputing means from scratch at each threshold.
- Input is silently clipped to \([0, 255]\) and cast to float64 internally.

## 10. How to Run

```bash
python algorithms/05_image_segmentation/otsu_threshold/example.py
```

## 11. Interview Q&A

**Q1: Why does Otsu maximize between-class variance instead of minimizing within-class variance?**
A1: The two are equivalent — total variance is constant, so minimizing within-class variance automatically maximizes between-class variance.

**Q2: What happens if the histogram is completely flat?**
A2: The between-class variance will be near zero for all thresholds; the method returns the first threshold with maximal (still small) variance, usually near the middle.

**Q3: Can Otsu handle more than two classes?**
A3: Yes — multi-Otsu extends the same idea to multiple thresholds by maximizing inter-class variance for \( k \) classes (combinatorial search, often approximated).

**Q4: Why 256 bins specifically?**
A4: Standard 8-bit images have 256 gray levels. For 16-bit images, you would use 65536 bins or quantize.

## 12. Further Reading

- [Otsu, N. — A threshold selection method from gray-level histograms (1979)](https://ieeexplore.ieee.org/document/4310076)
- [scikit-image threshold_otsu docs](https://scikit-image.org/docs/stable/api/skimage.filters.html#threshold-otsu)
- [OpenCV threshold tutorial](https://docs.opencv.org/master/d7/d4d/tutorial_py_thresholding.html)
