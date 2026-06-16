# Image Stitcher

> **Category:** 07 Feature Matching

---

## 1. One-Line Summary
Stitches two overlapping images by estimating a homography and warping one onto the other's coordinate frame.

## 2. Intuition
When two images share overlapping content, we can compute the geometric transformation (homography) that aligns them, then blend the aligned images into a single panoramic view.

## 3. The Math
**Homography**: a $3 \times 3$ matrix $H$ such that $p' = H p$ maps points from one image to the other.

**Warping**: for each output pixel, apply $H^{-1}$ to find the source pixel and interpolate.

**Blending**: $I_{\text{blended}} = \frac{I_1 \cdot M_1 + I_2 \cdot M_2}{M_1 + M_2}$ where $M$ are binary masks.

## 4. Pseudocode
```
detect features / use manual correspondences
match features
RANSAC to estimate homography H
compute output canvas size from warped corners
warp img2 into canvas via inverse mapping + bilinear interpolation
blend overlapping region with averaging
return canvas
```

## 5. Assumptions & When to Use
- Images have sufficient overlap (30–50%)
- Scene is planar or camera rotates about its optical center
- Images have similar exposure / brightness

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Creates wide FOV from ordinary cameras | Assumes planar scene or pure rotation |
| Fully automatic pipeline | Ghosting in non-planar parallax regions |
| Works with unordered image sets | Must handle exposure differences |

## 7. Time & Space Complexity
- **Time**: O(HW) for warping + O(KN) for RANSAC
- **Space**: O(HW) for output canvas

## 8. Hyperparameters
- `ratio`: Lowe's ratio threshold for feature matching
- `n_matches`: minimum matches required before stitching

## 9. Implementation Notes
- Uses inverse warping with bilinear interpolation for smooth results
- Blending uses simple averaging of overlapping regions
- RANSAC from the same package is used for homography estimation

## 10. How to Run
```
cd CV-From-Scratch
python -m algorithms.image_stitcher.example
```

## 11. Interview Q&A

**Q: Why use inverse warping instead of forward warping?**
A: Inverse warping prevents holes in the output. Every output pixel maps cleanly to exactly one source location.

**Q: How do you handle exposure differences between images?**
A: Gain compensation, multi-band blending, or histogram matching before blending.

**Q: What causes ghosting in panoramas?**
A: Parallax (non-planar scenes) or moving objects. Use seam finding or deghosting algorithms.

**Q: Why is a homography insufficient for general 3D scenes?**
A: Homography assumes the scene is planar. For general 3D scenes, the relationship is an epipolar geometry requiring a fundamental matrix.

## 12. Further Reading
- Brown & Lowe, "Automatic Panoramic Image Stitching using Invariant Features" (2007)
- Szeliski, "Image Alignment and Stitching: A Tutorial" (2006)
