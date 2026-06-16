# Image Pyramid

> **Category:** 01_basic_ops

---

## 1. One-Line Summary
Build Gaussian and Laplacian image pyramids — multi-scale representations where each level is a downsampled, blurred version of the previous — and reconstruct the original image from the Laplacian pyramid.

## 2. Intuition
An image pyramid stores the same image at multiple scales. The Gaussian pyramid is a stack of progressively blurred and downsampled images. The Laplacian pyramid stores the differences between Gaussian levels, enabling perfect reconstruction — useful for image compression, blending, and multi-scale analysis.

## 3. The Math
- **Gaussian pyramid level**: `G_{i+1} = blur(G_i)` then subsample by 2
- **Laplacian pyramid level**: `L_i = G_i - upsample(G_{i+1})`
- **Reconstruction**: `G_i = L_i + upsample(G_{i+1})`
- **Bilinear interpolation** for resize: weighted average of the 4 nearest pixels

## 4. Pseudocode
```
gaussian_pyramid(image, levels):
    pyramid = [image]
    for _ in range(levels - 1):
        blurred = gaussian_blur(pyramid[-1])
        down = resize(blurred, 0.5)
        pyramid.append(down)
    return pyramid

laplacian_pyramid(image, levels):
    gaussian = gaussian_pyramid(image, levels)
    for each level i:
        laplacian[i] = gaussian[i] - upsample(gaussian[i+1])
    return laplacian

reconstruct_from_laplacian(pyramid):
    img = pyramid[-1]
    for level from last-1 to 0:
        img = upsample(img) + pyramid[level]
    return img
```

## 5. Assumptions & When to Use
- Image dimensions should be powers of 2 for clean pyramid construction
- Gaussian blur prevents aliasing during downsampling
- Use Laplacian pyramid for image blending (e.g., panorama stitching)
- Use Gaussian pyramid for feature detection at multiple scales

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Multi-scale representation is widely useful | Requires power-of-2 dimensions for exact reconstruction |
| Laplacian pyramid enables lossless reconstruction | Bilinear resize is slow and basic |
| Intuitive and easy to implement | No subpixel accuracy |
| Useful for blending, compression, feature detection | |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Gaussian pyramid (L levels) | O(H*W + H/2*W/2 + ...) ≈ O(H*W) | O(H*W) total |
| Laplacian pyramid | O(H*W) | O(H*W) |
| Reconstruction | O(H*W) | O(H*W) |
| Resize | O(H_out * W_out) | O(H_out * W_out) |

## 8. Hyperparameters
- `levels`: Number of pyramid levels (default depends on image size)
- `scale` in `resize`: Scale factor (0.5 for down, 2.0 for up)

## 9. Implementation Notes
- Gaussian kernel is 5×5 with sigma=1.0 (fixed)
- Resize uses bilinear interpolation (no anti-aliasing filter for downsampling)
- Laplacian levels may have shape mismatches at non-power-of-2 sizes — handled by reshaping the upsample
- Reconstruction from Laplacian pyramid should be lossy only due to rounding

## 10. How to Run
```
python algorithms/_01_basic_ops/image_pyramid/example.py
```

## 11. Interview Q&A
**Q1: Why do you blur before downsampling?**
A: Blurring removes high frequencies that would cause aliasing (Moiré patterns) when the image is subsampled. This is the anti-aliasing filter required by the Nyquist-Shannon sampling theorem.

**Q2: What is the difference between Gaussian and Laplacian pyramids?**
A: The Gaussian pyramid contains blurred, downsampled images. The Laplacian pyramid contains the differences between successive Gaussian levels — it's a band-pass representation.

**Q3: Is reconstruction from a Laplacian pyramid lossless?**
A: With exact arithmetic, yes. In practice, quantization of the Laplacian levels (e.g., for compression) introduces loss.

**Q4: What is a typical application of Laplacian pyramids?**
A: Image blending — each level of the two source images is blended separately, then reconstructed. This avoids visible seams at different spatial scales (used in panorama stitching).

## 12. Further Reading
- [Wikipedia: Pyramid (image processing)](https://en.wikipedia.org/wiki/Pyramid_(image_processing))
- [Burt & Adelson (1983): Laplacian pyramid](https://doi.org/10.1109/TCOM.1983.1095851)
- [OpenCV: Image Pyramids](https://docs.opencv.org/master/dc/dff/tutorial_py_pyramids.html)
