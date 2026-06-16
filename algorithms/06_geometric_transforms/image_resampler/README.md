# Image Resampler

> **Category:** 06 — Geometric Transforms

---

## 1. One-Line Summary

Resize, scale, and rotate images using four interpolation methods: nearest-neighbour, bilinear, bicubic, and Lanczos.

## 2. Intuition

When resizing, output pixels map to fractional positions in the input. Interpolation estimates the colour at fractional positions by weighting nearby known pixel values — simpler methods are faster, advanced methods are smoother.

## 3. The Math

**Nearest-neighbour:** \(f(x,y) = f(\lfloor x \rfloor, \lfloor y \rfloor)\).

**Bilinear:** Weighted average of the 4 nearest integer pixels (see affine transform).

**Bicubic:** Weighted sum of the 16 nearest pixels using the cubic convolution kernel:

\[
k(t) = \begin{cases}
(\alpha+2)|t|^3 - (\alpha+3)|t|^2 + 1 & |t| < 1 \\
\alpha|t|^3 - 5\alpha|t|^2 + 8\alpha|t| - 4\alpha & 1 \le |t| < 2 \\
0 & \text{otherwise}
\end{cases}
\]

with \(\alpha = -0.5\).

**Lanczos:** Windowed sinc with kernel:

\[
L(t) = \begin{cases}
\frac{a \sin(\pi t) \sin(\pi t / a)}{\pi^2 t^2} & |t| < a \\
0 & \text{otherwise}
\end{cases}
\]

where \(a = 3\) (default window size).

## 4. Pseudocode

```
for each output pixel (y', x'):
    y_src = y' * y_ratio
    x_src = x' * x_ratio
    output[y', x'] = interpolate(input, y_src, x_src, method)
```

## 5. Assumptions & When to Use

- Use **nearest** for pixel-art / categorical masks (preserves hard edges).
- Use **bilinear** for general-purpose speed/quality trade-off.
- Use **bicubic** / **Lanczos** for photographic upsampling (smooth gradients).
- Avoid nearest for natural images (creates jaggies).

## 6. Pros & Cons

| Method | Speed | Quality | Aliasing |
|--------|-------|---------|----------|
| Nearest | Fastest | Lowest | Blocky |
| Bilinear | Fast | Good | Soft |
| Bicubic | Moderate | Better | Minimal |
| Lanczos | Slowest | Best | Minimal |

## 7. Time & Complexity

- **Nearest:** \( O(HW) \) — 1 pixel lookup.
- **Bilinear:** \( O(HW) \) — 4 lookups + weighting.
- **Bicubic:** \( O(HW) \) — 16 lookups + kernels.
- **Lanczos:** \( O(HW) \) — \( 4a^2 \) lookups + kernels.
- **Space:** \( O(H_{out}W_{out}) \) for output.

## 8. Hyperparameters

- `method` — interpolation method (`'nearest'`, `'bilinear'`, `'bicubic'`, `'lanczos'`).
- `factor` — scale factor (for `scale` method).

## 9. Implementation Notes

- Bicubic uses \(\alpha = -0.5\) (the common "keys" variant).
- Lanczos uses \(a = 3\) (window radius 3).
- All methods normalize coordinates so the image center is preserved.
- The Lanczos kernel is normalized by dividing by the sum of weights to avoid intensity drift at edges.

## 10. How to Run

```bash
python algorithms/06_geometric_transforms/image_resampler/example.py
```

## 11. Interview Q&A

**Q1: What causes aliasing in nearest-neighbour downsampling?**
A1: Nyquist violation — high-frequency details are undersampled, causing moiré patterns. Anti-aliasing (blur before downsampling) is required.

**Q2: Why is the Lanczos kernel considered a "windowed sinc"?**
A2: The ideal reconstruction filter is the sinc function (infinite support). Lanczos truncates and windows it with a sinc of width \(a\) to make it practical.

**Q3: What does the bicubic \(\alpha\) parameter control?**
A3: \(\alpha = -0.5\) gives the best approximation of the sinc function; \(\alpha = -0.75\) or \(-1\) produces sharper/smoother results.

**Q4: When would you use nearest-neighbour over other methods?**
A4: For segmentations masks or pixel art where preserving exact pixel boundaries is more important than smoothness.

## 12. Further Reading

- [Keys, R. — Cubic Convolution Interpolation for Digital Image Processing (1981)](https://ieeexplore.ieee.org/document/1163711)
- [Lanczos Resampling — Wikipedia](https://en.wikipedia.org/wiki/Lanczos_resampling)
- [The Quest for the Perfect Resampling Filter — Paul Heckbert](https://www.researchgate.net/publication/221099360_Zooming_guaranteed_in_Image_Resampling)
