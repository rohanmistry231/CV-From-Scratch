# Image Restoration

> **Category:** 09 Advanced
---
## 1. One-Line Summary
A collection of image restoration techniques: denoising (Gaussian, median, bilateral, NL-Means), deconvolution (Wiener filter), and inpainting (Fast Marching Method).

## 2. Intuition
Images get corrupted by noise, blur, and missing regions. Different restoration methods exploit different assumptions: Gaussian filtering blurs noise but also edges; bilateral filtering respects edges by weighting pixels by intensity similarity; NL-Means finds and averages similar patches; Wiener deconvolution inverts known blur in frequency space; inpainting fills holes by propagating surrounding information.

## 3. The Math
**Gaussian filter**: \( G(x,y) = \frac{1}{2\pi\sigma^2}e^{-\frac{x^2+y^2}{2\sigma^2}} \)

**Bilateral filter**: \( w(i,j) = \exp\left(-\frac{\|p_i-p_j\|^2}{2\sigma_s^2}\right) \exp\left(-\frac{(I_i-I_j)^2}{2\sigma_c^2}\right) \)

**NL-Means**: \( NL[I](p) = \frac{1}{C(p)}\sum_{q\in\Omega} I(q) \cdot \exp\left(-\frac{\|I(N_p)-I(N_q)\|^2}{h^2}\right) \)

**Wiener deconvolution** (frequency domain):
\[
F(u,v) = \frac{G(u,v) \cdot \overline{H}(u,v)}{|H(u,v)|^2 + K}
\]

## 4. Pseudocode
```
# Denoising
result = gaussian_filter(image, sigma)
result = median_filter(image, kernel_size) 
result = bilateral_filter(image, d, sigma_color, sigma_space)
result = nl_means(image, h, patch_size, search_window)

# Deconvolution
F = fft2(G) * conj(H) / (|H|^2 + K)
result = ifft2(F)

# Inpainting
boundary = get_boundary(mask)
for pixel in boundary:
    result[pixel] = weighted_average_of_known_neighbors(pixel)
```

## 5. Assumptions & When to Use
- Gaussian denoising: noise is additive white Gaussian
- Bilateral: smooth regions with sharp edges
- NL-Means: image has repeating patterns/patches
- Wiener: PSF (blur kernel) is known, noise is stationary
- Inpainting: missing regions are small relative to image

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| All methods are well-understood and proven | Gaussian blurs edges |
| Bilateral preserves edges | Bilateral is slow (O(d^2 HW)) |
| NL-Means handles structured noise well | NL-Means is computationally expensive |
| Wiener is optimal for known PSF | Requires exact PSF knowledge |

## 7. Time & Space Complexity
- **Gaussian**: O(HWk^2) with kernel size k
- **Median**: O(HWk^2 log k)
- **Bilateral**: O(HWd^2)
- **NL-Means**: O(HW s^2 p^2) with search window s, patch p
- **Wiener**: O(HW log(HW)) via FFT
- **Inpainting**: O(NHW) where N = iterations

## 8. Hyperparameters
- **Gaussian**: sigma (noise level)
- **Median**: kernel_size
- **Bilateral**: d, sigma_color, sigma_space
- **NL-Means**: h (filter strength), patch_size, search_window
- **Wiener**: K (noise-to-signal ratio)

## 9. Implementation Notes
- All methods use pure NumPy (no scipy, opencv, or pillow)
- FFT-based Wiener filter uses np.fft.fft2 / ifft2
- NL-Means uses a simplified exhaustive search within the window
- Inpainting uses a Fast Marching-like boundary propagation (simplified)

## 10. How to Run
```bash
python algorithms/09_advanced/image_restoration/example.py
```

## 11. Interview Q&A
**Q1: Why does Gaussian blurring remove noise but also blur edges?**
A1: It weights all nearby pixels equally regardless of intensity difference, so it averages across edges, reducing high-frequency content.

**Q2: How does bilateral filtering preserve edges?**
A2: It multiplies the spatial Gaussian by a range Gaussian that down-weights pixels with very different intensities, so edges are not averaged across.

**Q3: What is the key idea behind Non-Local Means?**
A3: Instead of averaging nearby pixels, it averages all pixels (within a search window) whose surrounding patches look similar to the target patch.

**Q4: Why does Wiener deconvolution use a K term?**
A4: K regularizes the division when |H|^2 is very small (which would amplify noise). It acts as a noise-to-signal ratio, trading off deblurring vs. noise amplification.

**Q5: How does inpainting know which direction to propagate?**
A5: The Fast Marching Method processes pixels from the boundary inward in order of distance, ensuring smooth propagation of structure.

## 12. Further Reading
- Gonzalez & Woods, "Digital Image Processing"
- Buades, Coll, Morel, "A Non-Local Algorithm for Image Denoising" (2005)
- Telea, "An Image Inpainting Technique Based on the Fast Marching Method" (2004)
- Wiener, "Extrapolation, Interpolation, and Smoothing of Stationary Time Series" (1949)
