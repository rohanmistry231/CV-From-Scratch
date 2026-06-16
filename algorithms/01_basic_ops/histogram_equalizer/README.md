# Histogram Equalizer

> **Category:** 01_basic_ops

---

## 1. One-Line Summary
Improve image contrast by redistributing pixel intensities using the cumulative distribution function, with optional CLAHE for local contrast enhancement.

## 2. Intuition
A low-contrast image has a narrow histogram. Equalization spreads pixel values across the full range by mapping each intensity to its CDF percentile, effectively "flattening" the histogram. CLAHE does this locally in tiles to avoid amplifying noise in uniform regions.

## 3. The Math
- **CDF**: `F(k) = sum_{i=0}^{k} h(i)` where `h` is the histogram
- **Equalization mapping**: `T(k) = ((F(k) - F_min) / (N - F_min)) * 255`
- **CLAHE clip limit**: Excess pixels above clip_limit are redistributed uniformly before CDF computation

## 4. Pseudocode
```
fit(image):
    hist = histogram(image, 256)
    cdf = cumsum(hist)
    mapping = ((cdf - cdf.min) / (cdf.max - cdf.min)) * 255
    store mapping

transform(image):
    return mapping[image]

clahe(image, clip_limit, tile_grid):
    divide image into tile_grid tiles
    for each tile:
        hist = histogram(tile)
        clip hist at clip_limit
        cdf = cumsum(clipped_hist)
        build mapping
    equalize each tile
    bilinear_interpolate between tiles
```

## 5. Assumptions & When to Use
- Assumes 8-bit images (0-255 range)
- Global equalization works well for single-peak histograms
- CLAHE is better for images with both bright and dark regions
- Not suitable when preserving original brightness is critical

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Simple, fast, interpretable | Can amplify noise in near-uniform regions |
| CLAHE handles local contrast well | Tile grid size is a hyperparameter needing tuning |
| No training required | Over-equalization can look unnatural |
| Works on grayscale and RGB | RGB processing per-channel can introduce color shifts |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Global fit/transform | O(H*W) | O(256) |
| CLAHE | O(H*W) | O(H*W + tile_grid_x * tile_grid_y * 256) |

## 8. Hyperparameters
- `clip_limit` (CLAHE): Maximum histogram height per tile. Higher = more contrast.
- `tile_grid_size`: Number of tiles per row/column. Typically (8,8) or (16,16).

## 9. Implementation Notes
- `fit` computes mapping from histogram, `transform` applies it via lookup table
- CLAHE uses bilinear interpolation between adjacent tiles to avoid block artifacts
- For RGB images, equalization is applied to luminance channel only

## 10. How to Run
```
python algorithms/_01_basic_ops/histogram_equalizer/example.py
```

## 11. Interview Q&A
**Q1: What is the difference between global histogram equalization and CLAHE?**
A: Global equalization uses one histogram for the whole image; CLAHE works on local tiles and interpolates between them, preventing over-amplification of noise.

**Q2: Why does histogram equalization sometimes make images look worse?**
A: It stretches the histogram to cover the full range, which can amplify noise in low-contrast regions and create unnatural-looking results.

**Q3: How does the clip limit in CLAHE work?**
A: Any histogram bin exceeding the clip limit has its excess uniformly redistributed to all bins, preventing any single intensity from dominating a tile.

**Q4: Can histogram equalization be applied to color images?**
A: Yes, but applying it independently to R, G, B channels shifts colors. Better to convert to HSV/HSL, equalize only the value/luminance channel, then convert back.

## 12. Further Reading
- [Wikipedia: Histogram equalization](https://en.wikipedia.org/wiki/Histogram_equalization)
- [CLAHE paper (Zuiderveld, 1994)](https://www.researchgate.net/publication/2389153_Contrast_Limited_Adaptive_Histgram_Equalization)
- [OpenCV: CLAHE tutorial](https://docs.opencv.org/master/d5/daf/tutorial_py_histogram_equalization.html)
