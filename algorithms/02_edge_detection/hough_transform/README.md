# Hough Transform

> **Category:** 02_edge_detection

---

## 1. One-Line Summary
Detect parametric shapes (lines and circles) in edge images by voting in parameter space using the Hough transform, with standard, probabilistic, and circle variants.

## 2. Intuition
Each edge pixel "votes" for all possible shapes that could pass through it. Peaks in the accumulator array correspond to real shapes. For lines, each pixel votes for all (rho, theta) pairs. For circles, each pixel votes for all (a, b) centers at each radius. Probabilistic Hough uses random sampling for efficiency.

## 3. The Math
- **Line (normal form)**: `rho = x*cos(theta) + y*sin(theta)` where rho is distance from origin, theta is angle of the normal
- **Circle**: `(x - a)^2 + (y - b)^2 = r^2`
- **Accumulator**: Discrete grid over parameter space; each edge pixel increments cells

## 4. Pseudocode
```
hough_lines(edge_image, theta_res, rho_res, threshold):
    thetas = arange(-90, 90, theta_res)
    d = sqrt(h^2 + w^2)
    rhos = arange(-d, d, rho_res)
    accumulator = zeros(len(rhos), len(thetas))
    for each edge pixel (x, y):
        for each theta:
            rho = x*cos(theta) + y*sin(theta)
            accumulator[rho_idx, theta_idx] += 1
    return peaks where accumulator > threshold

hough_circles(edge_image, min_radius, max_radius, threshold):
    for each radius r:
        accumulator = zeros(h, w)
        for each edge pixel (x, y):
            for theta in 0..360:
                a = x - r*cos(theta)
                b = y - r*sin(theta)
                accumulator[b, a] += 1
        find peaks > threshold

probabilistic_hough(edge_image, threshold, min_length, max_gap):
    randomly sample edge pixels
    for each sample, find line support
    merge collinear segments
```

## 5. Assumptions & When to Use
- Input must be a binary edge image (output of Canny/Sobel)
- Lines should be approximately straight
- Circles should be approximately circular
- Parameter resolution affects accuracy and speed
- Use probabilistic Hough for real-time line detection

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Robust to noise and occlusion | Computationally expensive for high resolution |
| Can detect multiple instances | Circle detection is O(N * R * 360) |
| Probabilistic variant is efficient | Parameter tuning required (threshold, resolution) |
| Works with any parametric shape | |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| hough_lines | O(N * T) where N=edges, T=thetas | O(R * T) |
| hough_circles | O(N * R * 360) | O(H * W * R) |
| probabilistic_hough | O(samples * T) | O(H * W) |

## 8. Hyperparameters
- `theta_res` / `rho_res`: Angular and distance resolution for lines
- `threshold`: Minimum votes to count as a detection
- `min_radius` / `max_radius`: Radius range for circle detection
- `min_line_length` / `max_line_gap`: Line segment merging parameters

## 9. Implementation Notes
- Theta range is [-90, 90) degrees (sufficient for all line orientations)
- Rho range covers the full diagonal of the image
- Circle detection iterates over all radii and 360 angles per edge pixel
- Probabilistic Hough uses random sampling without replacement

## 10. How to Run
```
python algorithms/_02_edge_detection/hough_transform/example.py
```

## 11. Interview Q&A
**Q1: Why do we parameterize lines as (rho, theta) instead of (m, b)?**
A: The (m, b) parameterization cannot represent vertical lines (infinite slope). The normal form (rho, theta) handles all orientations uniformly.

**Q2: How does the Hough transform handle noise?**
A: Noise pixels vote randomly, producing low accumulator values. By setting a threshold, we only keep peaks that indicate genuine shape support.

**Q3: Why is circle detection so much slower than line detection?**
A: Circle detection has 3 parameters (a, b, r), making it a 3D accumulator. It iterates over all radii × 360 angles per edge pixel, versus 1D theta for lines.

**Q4: What is the advantage of probabilistic Hough over standard Hough?**
A: Probabilistic Hough only processes a random subset of edge pixels, making it much faster. It also directly outputs line segments (with endpoints) rather than infinite lines.

## 12. Further Reading
- [Wikipedia: Hough transform](https://en.wikipedia.org/wiki/Hough_transform)
- [Duda & Hart (1972): Use of the Hough transformation to detect lines](https://doi.org/10.1145/361237.361242)
- [OpenCV: Hough Line Transform](https://docs.opencv.org/master/d9/db0/tutorial_hough_lines.html)
