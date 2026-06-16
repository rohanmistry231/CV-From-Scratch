# Laplacian Edge Detection

> **Category:** 02_edge_detection

---

## 1. One-Line Summary
Detect edges using second-order derivative operators: Laplacian, Laplacian of Gaussian (LoG), zero-crossing detection, and Difference of Gaussians (DoG).

## 2. Intuition
While Sobel/Canny use first derivatives (peaks = edges), Laplacian-based methods use second derivatives (zero-crossings = edges). The Laplacian responds strongly to intensity changes but is very sensitive to noise — so we precede it with Gaussian blurring (LoG). Zero-crossings in the LoG output correspond to edge locations.

## 3. The Math
- **Laplacian**: `∇²I = ∂²I/∂x² + ∂²I/∂y²` ≈ `[[0,1,0],[1,-4,1],[0,1,0]] * I`
- **LoG**: `∇²(G * I) = (∇²G) * I` (blur first, then Laplacian)
- **Zero-crossing**: A pixel is an edge if its neighbors have opposite signs
- **DoG**: Approximation of LoG: `G(sigma1) - G(sigma2)` where sigma1 < sigma2

## 4. Pseudocode
```
laplacian(image):
    kernel = [[0,1,0],[1,-4,1],[0,1,0]]
    return convolve(image, kernel)

log(image, sigma):
    kernel = gaussian_kernel(sigma)
    blurred = convolve(image, kernel)
    return laplacian(blurred)

zero_crossing(image):
    for each pixel:
        check 8 neighbors for sign change
        if positive and negative neighbors exist:
            mark as edge

dog(image, sigma1, sigma2):
    g1 = gaussian_blur(image, sigma1)
    g2 = gaussian_blur(image, sigma2)
    return g1 - g2
```

## 5. Assumptions & When to Use
- Edges are zero-crossings of the second derivative
- Best used with Gaussian pre-smoothing (LoG) for noise reduction
- Zero-crossing gives closed contours (unlike gradient methods)
- DoG is computationally cheaper than LoG and a good approximation

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Produces closed, connected edges | Very sensitive to noise (without blurring) |
| Rotationally invariant (isotropic) | Zero-crossing threshold is hard to set |
| DoG is fast and approximates LoG | Double edges at sharp transitions |
| No need for gradient directions | |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Laplacian | O(H*W*9) | O(H*W) |
| LoG | O(H*W*k² + H*W*9) | O(H*W) |
| Zero-crossing | O(H*W) | O(H*W) |
| DoG | O(H*W*k1² + H*W*k2²) | O(H*W) |

## 8. Hyperparameters
- `sigma`: Standard deviation of the Gaussian for LoG/DoG
- `kernel_size`: Size of the Gaussian kernel (default = 2*ceil(3*sigma) + 1)
- `sigma1, sigma2`: For DoG — sigma1 < sigma2

## 9. Implementation Notes
- LoG blurs first then applies Laplacian (equivalent to applying LoG kernel directly)
- Zero-crossing looks at 3×3 neighborhoods for sign changes
- DoG is simpler and faster than LoG but a less accurate edge detector
- Output is binary (0 or 255) for zero-crossing, float for LoG/DoG

## 10. How to Run
```
python algorithms/_02_edge_detection/laplacian_edge/example.py
```

## 11. Interview Q&A
**Q1: What is the fundamental difference between first-derivative and second-derivative edge detection?**
A: First-derivative methods (Sobel, Canny) find peaks in the gradient magnitude. Second-derivative methods (Laplacian) find zero-crossings — locations where the second derivative changes sign.

**Q2: Why is the Laplacian alone not practical for edge detection?**
A: It amplifies high-frequency noise dramatically. That's why it's almost always combined with Gaussian smoothing (LoG).

**Q3: How does DoG approximate LoG?**
A: The difference of two Gaussians with different sigmas approximates the Mexican-hat shape of the LoG kernel, especially when sigma1/sigma2 ≈ 1.6 (Marr's ratio).

**Q4: What is the advantage of zero-crossing over gradient thresholding?**
A: Zero-crossings produce closed contours (no gaps), while gradient thresholding can produce broken edges. However, zero-crossings can also produce spurious edges in flat regions with slight noise.

## 12. Further Reading
- [Wikipedia: Laplacian operator](https://en.wikipedia.org/wiki/Laplacian_operator)
- [Marr & Hildreth (1980): Theory of edge detection](https://doi.org/10.1098/rspb.1980.0020)
- [Wikipedia: Difference of Gaussians](https://en.wikipedia.org/wiki/Difference_of_Gaussians)
