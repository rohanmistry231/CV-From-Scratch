# MeanShift Tracker

> **Category:** 08 Motion Analysis

---

## 1. One-Line Summary
Tracks an object by iteratively shifting a search window toward the mode of its color histogram backprojection.

## 2. Intuition
Build a histogram of the target's appearance in the first frame. In subsequent frames, compute a probability map by backprojecting this histogram. The mean-shift algorithm slides the window toward the region of highest probability density.

## 3. The Math
**Histogram backprojection**: each pixel gets the value of its bin in the target histogram.

**Mean-shift vector**: $m(x) = \frac{\sum_i K(x_i - x) w(x_i) x_i}{\sum_i K(x_i - x) w(x_i)} - x$, where $w$ is the backprojection weight.

**Convergence**: shift the window until movement is below $\epsilon$.

## 4. Pseudocode
```
# Initialize
compute target histogram from ROI

# Track
for each frame:
    compute probability image via backprojection
    repeat until convergence:
        compute center of mass of probability in window
        shift window center to center of mass
    return new window position
```

## 5. Assumptions & When to Use
- Object appearance doesn't change drastically
- Object moves smoothly (small inter-frame displacement)
- Scene has some color/gradient distinctiveness

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| No motion model needed | Fixed window size (doesn't handle scale change) |
| Simple, efficient | Histogram loses spatial information |
| Works on non-rigid objects | Fails if background has similar histogram |

## 7. Time & Space Complexity
- **Time**: O(N * iter) per frame, N = window pixels
- **Space**: O(HW) for probability image

## 8. Hyperparameters
- `max_iter`: maximum mean-shift iterations per frame
- `epsilon`: convergence threshold in pixels

## 9. Implementation Notes
- Uses grayscale histogram (16 bins) for simplicity
- Backprojection normalizes by max value for numerical stability
- Window size remains fixed throughout tracking (no scale adaptation)

## 10. How to Run
```
cd CV-From-Scratch
python -m algorithms.meanshift_tracker.example
```

## 11. Interview Q&A

**Q: How does CAMSHIFT differ from MeanShift?**
A: CAMSHIFT (Continuously Adaptive Mean Shift) adds window size adaptation by computing the orientation and scale from the probability moments.

**Q: What is the main weakness of histogram-based tracking?**
A: Spatial information is lost. An object with the same histogram as background clutter will be lost. Spatial kernel weighting partially mitigates this.

**Q: How do you handle occlusions?**
A: Basic mean-shift has no occlusion handling. Use a Kalman filter or particle filter to predict through occlusions.

**Q: Why use Bhattacharyya coefficient in mean-shift tracking?**
A: The Bhattacharyya coefficient measures similarity between target and candidate histograms. Maximizing it drives the mean-shift update. However, our implementation uses center-of-mass for simplicity.

## 12. Further Reading
- Comaniciu, Ramesh & Meer, "Real-Time Tracking of Non-Rigid Objects using Mean Shift" (2000)
- Bradski, "Computer Vision Face Tracking for Use in a Perceptual User Interface" (1998)
