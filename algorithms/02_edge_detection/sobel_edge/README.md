# Sobel Edge Detection

> **Category:** 02_edge_detection

---

## 1. One-Line Summary
Detect edges by computing the gradient magnitude and direction using Sobel (or Prewitt/Scharr) convolution kernels.

## 2. Intuition
Edges are areas of rapid intensity change. By convolving with horizontal and vertical derivative kernels, we get the gradient at each pixel. The magnitude tells us "how strong" the edge is, and the direction tells us its orientation.

## 3. The Math
- **Sobel X**: `G_x = [[-1,0,1],[-2,0,2],[-1,0,1]] * I`
- **Sobel Y**: `G_y = [[-1,-2,-1],[0,0,0],[1,2,1]] * I`
- **Magnitude**: `|G| = sqrt(G_x^2 + G_y^2)`
- **Direction**: `theta = arctan2(G_y, G_x)`
- **Prewitt**: simpler 3×3 derivative (uniform weighting)
- **Scharr**: better rotational symmetry (heavier center weighting)

## 4. Pseudocode
```
sobel_x(image):
    return convolve(image, SOBEL_X_KERNEL)

sobel_y(image):
    return convolve(image, SOBEL_Y_KERNEL)

detect(image, operator="sobel"):
    select kernel pair based on operator
    gx = sobel_x(image)
    gy = sobel_y(image)
    magnitude = sqrt(gx^2 + gy^2)
    direction = arctan2(gy, gx)
    return magnitude, direction
```

## 5. Assumptions & When to Use
- Assumes edges are step-like intensity transitions
- Works on grayscale images; RGB is converted internally
- Use as a building block for Canny edge detection
- Scharr preferred when gradient accuracy matters

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Simple, fast, well-understood | Sensitive to noise (no built-in smoothing) |
| Multiple operator options (Sobel, Prewitt, Scharr) | Only 3×3 kernels (no multi-scale) |
| Gives both magnitude and direction | Fixed kernel orientation (horizontal/vertical) |
| Separable kernels enable optimization | |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Single gradient pass | O(H*W*9) | O(H*W) |
| Magnitude + Direction | O(H*W) | O(H*W) |
| All three operators | O(H*W) each | O(H*W) |

## 8. Hyperparameters
- `operator`: `"sobel"`, `"prewitt"`, or `"scharr"` — determines which kernel pair to use

## 9. Implementation Notes
- RGB input is converted to grayscale via luminance weighting
- Gradient direction is in radians, range [-pi, pi]
- No thresholding — raw magnitude is returned; threshold externally
- All kernels are 3×3 fixed size

## 10. How to Run
```
python algorithms/_02_edge_detection/sobel_edge/example.py
```

## 11. Interview Q&A
**Q1: How does the Sobel operator differ from simple central differencing?**
A: Sobel uses a 3×3 kernel that gives more weight to the center row/column, providing some noise suppression via implicit smoothing, unlike a simple [-1,0,1] central difference.

**Q2: Why is the Scharr operator considered better than Sobel?**
A: Scharr has better rotational symmetry and gives more accurate gradient magnitude and direction, especially for diagonal edges.

**Q3: What does the gradient direction represent?**
A: The direction is perpendicular to the edge orientation — it points in the direction of steepest intensity change.

**Q4: How would you get only the strongest edges from the Sobel output?**
A: Apply a threshold to the magnitude: `edges = magnitude > threshold`. For adaptive thresholding, use Otsu's method or a percentage of the max magnitude.

## 12. Further Reading
- [Wikipedia: Sobel operator](https://en.wikipedia.org/wiki/Sobel_operator)
- [Wikipedia: Prewitt operator](https://en.wikipedia.org/wiki/Prewitt_operator)
- [Scharr operator paper](https://doi.org/10.1007/978-3-540-45243-0_14)
