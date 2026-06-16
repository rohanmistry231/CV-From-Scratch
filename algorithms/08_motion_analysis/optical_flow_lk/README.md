# Lucas-Kanade Optical Flow

> **Category:** 08 Motion Analysis

---

## 1. One-Line Summary
Estimates dense motion vectors between two consecutive frames by solving the optical flow equation in local neighborhoods.

## 2. Intuition
If a pixel moves between two frames, its brightness stays roughly constant. The Lucas-Kanade method assumes all pixels in a small window move together, setting up a least-squares system to solve for $(v_x, v_y)$.

## 3. The Math
**Brightness constancy**: $I(x, y, t) = I(x + dx, y + dy, t + dt)$

**Taylor expansion**: $I_x v_x + I_y v_y + I_t = 0$

**Least squares**: $A^T A v = A^T b$, where $A = [I_x, I_y]$, $b = -I_t$, for all pixels in the window.

## 4. Pseudocode
```
compute Ix, Iy (spatial gradients), It (temporal difference)
for each pixel (x, y):
    collect Ix, Iy, It in window centered at (x, y)
    solve Av = b via least squares
    store vx, vy
```

## 5. Assumptions & When to Use
- Brightness constancy (assumes consistent lighting)
- Small motion (sub-pixel to few pixels)
- Spatial coherence (neighbors move together)

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Dense flow estimation | Fails on large displacements |
| Simple and fast | Assumes Lambertian surfaces |
| Closed-form least squares | Aperture problem in uniform regions |

## 7. Time & Space Complexity
- **Time**: O(HWk²) where k = window size
- **Space**: O(HW) for flow fields and gradients

## 8. Hyperparameters
- `window_size`: larger windows smooth over more area but lose detail
- `levels`: pyramid levels for coarse-to-fine tracking

## 9. Implementation Notes
- Gradients are computed via central differences
- Pyramid flow handles larger displacements by downsampling
- Borders are excluded from flow computation (no full window available)

## 10. How to Run
```
cd CV-From-Scratch
python -m algorithms.optical_flow_lk.example
```

## 11. Interview Q&A

**Q: What is the aperture problem?**
A: In a region with uniform texture, only motion perpendicular to edges can be detected. The system $Av = b$ becomes rank-deficient.

**Q: How does the image pyramid help?**
A: Downsampling reduces apparent motion. Coarse-scale flow corrects large displacements, then refinement at finer scales adds precision.

**Q: Why use least squares instead of a single-pixel equation?**
A: One pixel gives one equation but two unknowns ($v_x, v_y$). The window provides $k^2$ equations, making the system overdetermined and solvable.

**Q: What happens if $A^T A$ is singular?**
A: The flow cannot be estimated at that pixel. Common in flat, textureless regions.

## 12. Further Reading
- Lucas & Kanade, "An Iterative Image Registration Technique with an Application to Stereo Vision" (1981)
- Bouguet, "Pyramidal Implementation of the Lucas Kanade Feature Tracker" (2000)
