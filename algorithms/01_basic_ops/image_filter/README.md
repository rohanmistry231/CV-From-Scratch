# Image Filter

> **Category:** 01_basic_ops

---

## 1. One-Line Summary
Apply spatial filtering operations — Gaussian, median, and bilateral filters — using direct 2D convolution with NumPy.

## 2. Intuition
Image filters replace each pixel with a function of its neighbors. Gaussian blur averages nearby pixels with a bell-shaped weight, median filtering takes the middle value (great for salt-and-pepper noise), and bilateral filtering preserves edges by weighting both spatial distance and intensity difference.

## 3. The Math
- **Convolution**: `I'(x,y) = sum_{dx=-k}^{k} sum_{dy=-k}^{k} I(x+dx, y+dy) * K(dx, dy)`
- **Gaussian kernel**: `G(x,y) = 1/(2*pi*sigma^2) * exp(-(x^2+y^2)/(2*sigma^2))`
- **Median filter**: `I'(x,y) = median{I(x+dx, y+dy) for all dx, dy in window}`
- **Bilateral filter**: `I'(x,y) = 1/W * sum G_s * G_r * I(x+dx, y+dy)` where `G_s` is spatial Gaussian and `G_r` is range (intensity) Gaussian

## 4. Pseudocode
```
gaussian_blur(image, kernel_size, sigma):
    kernel = create_gaussian_kernel(kernel_size, sigma)
    return convolve(image, kernel)

median_filter(image, kernel_size):
    pad image
    for each pixel:
        patch = neighbors
        result[i,j] = median(patch)
    return result

bilateral_filter(image, d, sigma_color, sigma_space):
    spatial_kernel = gaussian of distances
    for each pixel:
        color_weight = gaussian of intensity differences
        weights = spatial_kernel * color_weight
        result = sum(patch * weights) / sum(weights)
```

## 5. Assumptions & When to Use
- Gaussian: isotropic noise, blurring for pyramid construction
- Median: salt-and-pepper noise, impulse noise removal
- Bilateral: edge-preserving smoothing, stylization
- All assume pixel neighborhoods are spatially coherent

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| All are interpretable spatial operations | Sliding window loops are slow on large kernels |
| Bilateral preserves edges while smoothing | Bilateral filter is O(d^2 * H * W) per pixel |
| Median is excellent for impulse noise | No frequency-domain filtering |
| No external dependencies | |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Convolve (k×k kernel) | O(H*W*k²) | O(H*W) |
| Gaussian blur | O(H*W*k²) | O(H*W) |
| Median filter | O(H*W*k² log k²) | O(H*W) |
| Bilateral filter | O(H*W*d²) | O(H*W) |

## 8. Hyperparameters
- `kernel_size` / `d`: Size of the neighborhood window (odd integer)
- `sigma`: Standard deviation for Gaussian; larger = more blur
- `sigma_color`: Bilateral — range sigma; higher = more color blending
- `sigma_space`: Bilateral — spatial sigma; higher = more spatial blending

## 9. Implementation Notes
- Convolution uses naive O(k²) loops per pixel — not optimized
- Padding is "constant" (zero) by default
- Median filter uses NumPy's `np.median`, which sorts the window
- Bilateral filter precomputes the spatial kernel for efficiency

## 10. How to Run
```
python algorithms/_01_basic_ops/image_filter/example.py
```

## 11. Interview Q&A
**Q1: What is the difference between Gaussian blur and median filtering?**
A: Gaussian blur is a linear filter that averages neighbors with a bell-shaped weight; median is a nonlinear filter that takes the median. Median removes impulse noise better and preserves edges.

**Q2: How does the bilateral filter manage to preserve edges?**
A: It multiplies the spatial Gaussian weight by a range (intensity) Gaussian weight. If a neighboring pixel has a very different intensity, its weight is reduced, so edges aren't blurred.

**Q3: What causes the "ringing" artifact in Gaussian filters?**
A: Gaussian filters in the frequency domain are smooth low-pass, so they don't typically ring. Ringing is more common with ideal (brick-wall) filters or with truncation of the Gaussian kernel.

**Q4: When would you use a median filter over a bilateral filter?**
A: Median is best for salt-and-pepper noise (random white/black pixels) since it completely removes isolated outliers. Bilateral is better for general noise while preserving strong edges.

## 12. Further Reading
- [Wikipedia: Gaussian filter](https://en.wikipedia.org/wiki/Gaussian_filter)
- [Wikipedia: Median filter](https://en.wikipedia.org/wiki/Median_filter)
- [Bilateral filter (Tomasi & Manduchi, 1998)](https://people.csail.mit.edu/sparis/bf_course/)
