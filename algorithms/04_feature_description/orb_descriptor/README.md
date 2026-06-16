## One-Line Summary

ORB (Oriented FAST and Rotated BRIEF) is a fast, rotation-invariant binary feature detector and descriptor that combines FAST corner detection with Harris filtering and steered BRIEF.

## Intuition

ORB improves upon BRIEF by adding orientation information and multi-scale detection. It finds corners using FAST, ranks them with the Harris measure, computes a dominant orientation via intensity centroid, and then rotates the BRIEF sampling pattern by that angle before generating the binary descriptor. This makes the descriptor rotation-invariant while remaining extremely fast.

## The Math

**FAST corner score:** A pixel \(p\) is a corner if at least \(N\) contiguous pixels on the Bresenham circle of radius 3 are all brighter than \(I_p + t\) or all darker than \(I_p - t\) (typically \(N = 9\)).

**Harris corner measure:**
\[
R = \det(M) - k \cdot \operatorname{trace}(M)^2
\quad
M = \begin{bmatrix}
\sum I_x^2 & \sum I_x I_y \\
\sum I_x I_y & \sum I_y^2
\end{bmatrix}
\]

**Orientation via intensity centroid:**
\[
m_{pq} = \sum_{x,y} x^p y^q I(x,y)
\qquad
C = \left(\frac{m_{10}}{m_{00}}, \frac{m_{01}}{m_{00}}\right)
\qquad
\theta = \operatorname{atan2}(m_{01}, m_{10})
\]

**Steered BRIEF:** Pre-generated pixel-pair offsets \((u_i, v_i)\) are rotated by \(\theta\):
\[
\begin{pmatrix} u_i' \\ v_i' \end{pmatrix}
= R_\theta \begin{pmatrix} u_i \\ v_i \end{pmatrix}
\]

Each test: bit \(= 1\) if \(I(\mathbf{p} + \mathbf{u}') < I(\mathbf{p} + \mathbf{v}')\).

## Pseudocode

```
Input: grayscale image I, n_features, scale_factor, n_levels
Output: keypoints list, binary descriptors D

1. Build scale pyramid: for level = 0..n_levels-1:
   scale = 1 / (scale_factor^level), resize I
2. For each pyramid level:
   a. Run FAST-9 corner detection
   b. Score corners with Harris measure, keep top K per level
   c. For each corner (y, x):
      - Compute orientation θ via intensity centroid
      - Add (y * scale, x * scale, scale, θ) to keypoints
3. Sort keypoints, keep top n_features
4. For each keypoint (y, x, scale, θ):
   - Rotate 256 precomputed pixel-pair offsets by θ
   - Sample rotated pairs, produce 256-bit descriptor
5. Return keypoints and (N, 256) binary descriptor array
```

## Assumptions / When to Use

- Need rotation-invariant binary features for real-time applications.
- Suitable for SLAM, panorama stitching, and object tracking on resource-constrained devices.
- Assumes sufficient texture/corners exist in the scene.
- Not fully affine-invariant; scale invariance is discrete (pyramid levels).

## Pros / Cons

| Pros | Cons |
|------|------|
| Very fast — much faster than SIFT/SURF | Discrete scale invariance only |
| Rotation invariant | No full affine invariance |
| Binary descriptors → fast matching | Fewer features detected in low-texture areas |
| Free to use (no patent restrictions) | Less robust to extreme blur than SIFT |

## Time / Space Complexity

- **Detection:** \(O(H \cdot W)\) per pyramid level.
- **Descriptor:** \(O(N \cdot 256)\) for N keypoints.
- **Space:** \(N \times 256\) bits for descriptors, plus pyramid \(O(H \cdot W)\).

## Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `n_features` | 10 | Maximum number of keypoints |
| `scale_factor` | 1.2 | Ratio between pyramid levels |
| `n_levels` | 4 | Number of pyramid octaves |

## Implementation Notes

- FAST threshold is hardcoded to 20; Harris k = 0.04.
- Orientation uses a radius of 6 pixels for the intensity centroid patch.
- The 256 BRIEF pair offsets are pre-generated with seed 42 and clipped to a 31×31 patch.
- Rotation is applied by rounding rotated offsets to integer coordinates.

## How to Run

```bash
python algorithms/04_feature_description/orb_descriptor/example.py
```

## Interview Q&A

**Q1: Why does ORB use the Harris measure to filter FAST corners?**
A: FAST produces many weak edges. The Harris corner measure ranks corners by "cornerness," keeping only the most stable and repeatable keypoints.

**Q2: How does ORB achieve rotation invariance?**
A: It computes a dominant orientation using the intensity centroid (first-order moments) within a circular patch, then rotates the BRIEF sampling pattern by that angle before computing the descriptor.

**Q3: What is the difference between BRIEF and rBRIEF (used in ORB)?**
A: rBRIEF (rotation-aware BRIEF) rotates the test-pair offsets by the keypoint's orientation, making the descriptor rotation-invariant. Standard BRIEF uses fixed axis-aligned offsets and fails under rotation.

**Q4: Why does ORB use a scale pyramid instead of scale-space like SIFT?**
A: ORB prioritizes speed. A simple pyramid with nearest-neighbour down-sampling is much faster than constructing a full DoG scale-space, and discrete scale levels are sufficient for many applications.

**Q5: What happens when two keypoints have identical locations at different scales?**
A: ORB's pyramid detects features independently per level. The keypoints differ in their `scale` attribute, so they represent the same location at different resolutions and are both retained.

## Further Reading

- Rublee et al., "ORB: an efficient alternative to SIFT or SURF", ICCV 2011.
- Rosten & Drummond, "Machine learning for high-speed corner detection", ECCV 2006.
- Harris & Stephens, "A combined corner and edge detector", Alvey Vision Conference 1988.
- Calonder et al., "BRIEF: Binary Robust Independent Elementary Features", ECCV 2010.
