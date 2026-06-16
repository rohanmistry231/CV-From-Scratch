# Adaptive Threshold

> **Category:** 05 — Image Segmentation

---

## 1. One-Line Summary

Compute per-pixel thresholds based on local neighborhood statistics to binarize images with non-uniform illumination.

## 2. Intuition

Instead of a single global threshold, each pixel gets its own threshold computed from a small window around it. This handles shadows, gradients, and uneven lighting that would defeat Otsu's method.

## 3. The Math

For each pixel \((i, j)\) with a block of size \(b \times b\):

**Mean method:**

\[
T(i,j) = \frac{1}{b^2} \sum_{u=-b/2}^{b/2} \sum_{v=-b/2}^{b/2} I(i+u, j+v) - C
\]

**Gaussian method:**

\[
T(i,j) = \sum_{u}\sum_{v} w_{uv} \, I(i+u, j+v) - C
\]
where \(w_{uv}\) is a Gaussian kernel with \(\sigma = b/6\).

Output: binary pixel \(B(i,j) = 255\) if \(I(i,j) > T(i,j)\), else 0.

## 4. Pseudocode

```
pad image with edge replication
if method == 'mean':
    kernel = ones(block) / block^2
else:
    kernel = gaussian_kernel(block, sigma=block/6)
local_threshold = convolve(padded, kernel) - C
binary = (original > local_threshold) * 255
```

## 5. Assumptions & When to Use

- Illumination varies slowly across the image.
- Foreground and background have locally distinct intensities.
- Good for documents, scanned pages, OCR, and camera-captured text.

## 6. Pros & Cons

| Pros | Cons |
|------|------|
| Handles non-uniform lighting | More expensive than global threshold |
| No global intensity assumption | Block size must be tuned |
| Works on complex backgrounds | Noise in dark regions can cause false positives |

## 7. Time & Space Complexity

- **Time:** \( O(HW b^2) \) naive; \( O(HW) \) with integral-image acceleration.
- **Space:** \( O(HW) \) for output and padded image.

## 8. Hyperparameters

- `block_size` — odd integer, neighborhood size (default 11).
- `C` — constant subtracted from the local mean (default 2).
- `method` — `'mean'` or `'gaussian'`.

## 9. Implementation Notes

- Block size is forced to odd if even is provided.
- Padding uses `mode='edge'` to avoid boundary artifacts.
- Gaussian sigma is set to `block_size / 6` so the kernel covers ±3σ.

## 10. How to Run

```bash
python algorithms/05_image_segmentation/adaptive_threshold/example.py
```

## 11. Interview Q&A

**Q1: Why must `block_size` be odd?**
A1: So the kernel has a well-defined center pixel, making the window symmetric around each pixel.

**Q2: What happens if `block_size` is too large?**
A2: The threshold approaches a global threshold, losing the adaptive benefit. Large blocks also blur across illumination boundaries.

**Q3: How does the Gaussian method differ from the mean method?**
A3: Gaussian gives more weight to pixels near the center of the block, producing smoother threshold surfaces and reducing block artifact boundaries.

**Q4: What is the role of `C`?**
A4: `C` fine-tunes the sensitivity — a larger `C` makes fewer pixels classified as foreground (darker threshold).

## 12. Further Reading

- [Adaptive Thresholding — ImageJ docs](https://imagej.net/plugins/auto-local-threshold)
- [OpenCV: Image Thresholding](https://docs.opencv.org/master/d7/d4d/tutorial_py_thresholding.html)
- [Wellner, P. — Adaptive Thresholding for Document Analysis (1993)](https://web.archive.org/web/20191221201927/http://www.leptonica.com/papers/adaptive-threshold.pdf)
