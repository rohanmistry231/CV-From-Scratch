# Canny Edge Detector

> **Category:** 02_edge_detection

---

## 1. One-Line Summary
A multi-stage edge detector that produces clean, thin, binary edges by combining Gaussian smoothing, gradient computation, non-maximum suppression, double thresholding, and hysteresis tracking.

## 2. Intuition
Canny is the gold standard of edge detection. It starts by smoothing noise, finds gradient magnitude and direction, thins edges to single-pixel width (NMS), classifies pixels as strong/weak/background by double thresholding, then only keeps weak edges connected to strong ones (hysteresis). This produces one-pixel-wide, continuous edges.

## 3. The Math
1. **Gaussian blur**: `I_smooth = G * I` (reduce noise)
2. **Sobel gradients**: `G_x, G_y, M = sqrt(G_x² + G_y²), θ = atan2(G_y, G_x)`
3. **NMS**: Quantize angle to 0°, 45°, 90°, 135°. Suppress pixel if not max along gradient direction
4. **Double threshold**: If M > high_threshold → strong; if M > low_threshold → weak; else suppress
5. **Hysteresis**: Keep weak edges if connected (8-neighbor) to any strong edge

## 4. Pseudocode
```
detect(image):
    blurred = gaussian_blur(image, kernel_size)
    magnitude, direction = sobel_gradients(blurred)
    suppressed = non_max_suppression(magnitude, direction)
    strong, weak = double_threshold(suppressed, low, high)
    edges = hysteresis(strong, weak)
    return edges

non_max_suppression(magnitude, direction):
    quantize direction to 0, 45, 90, 135 degrees
    for each pixel:
        compare with two neighbors along gradient direction
        keep if pixel is local maximum

hysteresis(strong, weak):
    start from strong edges
    recursively add weak edges that are connected to strong
```

## 5. Assumptions & When to Use
- Input should be grayscale with reasonable contrast
- Kernel_size controls smoothing; larger = fewer but stronger edges
- low_threshold : high_threshold ratio ~1:2 or 1:3
- Works well when edges are sharp and noise is moderate

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Produces thin, clean, single-pixel edges | More computationally expensive than Sobel |
| Hysteresis tracking produces continuous contours | Sensitive to threshold parameters |
| Good localization of edges | May miss faint edges if high threshold is too high |
| Widely used benchmark | |

## 7. Time & Space Complexity
| Step | Time | Space |
|------|------|-------|
| Gaussian blur | O(H*W*k²) | O(H*W) |
| Sobel gradients | O(H*W) | O(H*W) |
| Non-max suppression | O(H*W) | O(H*W) |
| Hysteresis | O(H*W) | O(H*W) |

## 8. Hyperparameters
- `low_threshold`: Minimum gradient magnitude for a weak edge
- `high_threshold`: Minimum gradient magnitude for a strong edge
- `kernel_size`: Size of the Gaussian blur kernel (odd integer)

## 9. Implementation Notes
- Non-max suppression quantizes gradient direction to 4 angles
- Hysteresis uses iterative neighbor checking (not recursion) to avoid stack overflow
- Output is binary uint8 (0 or 255)
- The implementation assumes edges are lighter than background

## 10. How to Run
```
python algorithms/_02_edge_detection/canny_edge/example.py
```

## 11. Interview Q&A
**Q1: What problem does non-maximum suppression solve?**
A: Without NMS, edges are thick (multiple pixels wide). NMS thins them to single-pixel width by suppressing pixels that aren't local maxima along the gradient direction.

**Q2: Why does Canny use two thresholds instead of one?**
A: A single threshold either produces broken edges (too high) or noisy edges (too low). Two thresholds with hysteresis let weak but connected edges survive while suppressing isolated noise.

**Q3: What happens if the Gaussian kernel size is too large?**
A: Edges become more blurred, so only strong, large-scale edges survive. Fine details and sharp corners are lost.

**Q4: Why is Canny considered optimal for edge detection?**
A: Canny formulated three criteria: good detection (low error rate), good localization (edges close to true edges), and minimal response (one response per edge). His algorithm optimizes all three.

## 12. Further Reading
- [Canny, J. (1986): A Computational Approach to Edge Detection](https://doi.org/10.1109/TPAMI.1986.4767851)
- [Wikipedia: Canny edge detector](https://en.wikipedia.org/wiki/Canny_edge_detector)
- [OpenCV: Canny tutorial](https://docs.opencv.org/master/da/d5c/tutorial_canny_detector.html)
