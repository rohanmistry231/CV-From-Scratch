# FAST Corner Detector

> **Category:** 03 Feature Detection

---

## 1. One-Line Summary
FAST (Features from Accelerated Segment Test) detects corners by examining a circle of 16 pixels around each candidate pixel for contiguous bright or dark pixels.

## 2. Intuition
A corner pixel should be significantly brighter or darker than a contiguous arc of pixels on a circle around it. FAST tests only a few pixels to quickly reject non-corners, making it extremely fast.

## 3. The Math
Bresenham circle of radius 3 (16 pixels):

Center intensity `Ip`, threshold `t`. Pixel `p → x` is a corner if there exist `n` (typically 12) contiguous pixels on the circle where all are brighter (`≥ Ip + t`) or all are darker (`≤ Ip - t`).

## 4. Pseudocode
```
1. For each pixel (y, x) with sufficient border:
2.   Compare center Ip with 16 circle pixels
3.   Check for 12 contiguous brighter or darker pixels
4.   If found, compute corner score
5.   Apply non-maximum suppression
6. Return corners
```

## 5. Assumptions & When to Use
- Corners are sharp intensity changes (high contrast)
- Used in real-time applications (SLAM, tracking) where speed is critical
- Assumes sufficient texture for corner detection

## 6. Pros & Cons
**Pros:** Extremely fast, simple to implement, machine learning optimization possible
**Cons:** Not scale-invariant, not rotation-invariant, threshold-sensitive, many false positives in noise

## 7. Time & Space Complexity
- **Time:** O(H·W) — each pixel requires only a few comparisons
- **Space:** O(1) for computation, O(K) for corner list

## 8. Hyperparameters
- `threshold` – intensity difference threshold (higher = fewer corners)
- `nonmax_suppression` – whether to apply NMS

## 9. Implementation Notes
- Uses 16-point Bresenham circle with radius 3
- Implements contiguous segment check using circular array trick
- Corner score is sum of absolute differences for NMS
- NMS suppresses corners within a 3-pixel radius

## 10. How to Run
```bash
python algorithms/03_feature_detection/fast_corner/example.py
```

## 11. Interview Q&A

**Q1: How many pixels does the FAST test use?**
A: A circle of radius 3 pixels with 16 pixels (Bresenham circle).

**Q2: What is the high-speed test for FAST?**
A: Test pixels 1, 5, 9, 13 (top, right, bottom, left). If at least 3 are brighter or darker, test the full set; otherwise reject immediately.

**Q3: How is FAST different from Harris?**
A: FAST is much faster (binary comparisons vs gradient computations) but produces more false positives and is not rotation/scale invariant.

**Q4: What scoring function is used for NMS?**
A: The sum of absolute differences between the center pixel and the contiguous bright/dark arc pixels.

## 12. Further Reading
- Rosten, E. & Drummond, T. "Machine Learning for High-Speed Corner Detection." ECCV, 2006.
- Rosten, E., Porter, R., & Drummond, T. "Faster and Better: A Machine Learning Approach to Corner Detection." TPAMI, 2010.
