# Kalman Tracker

> **Category:** 08 Motion Analysis

---

## 1. One-Line Summary
A Kalman filter for smooth 2D object tracking using a constant-velocity motion model, combining noisy measurements with predictions.

## 2. Intuition
Object detections from individual frames are noisy. The Kalman filter maintains a belief over the object's state (position + velocity). It predictively steps the state forward, then fuses the prediction with each new measurement, weighting each by its uncertainty.

## 3. The Math
**Predict**:
$$x_{t|t-1} = F x_{t-1}$$
$$P_{t|t-1} = F P_{t-1} F^T + Q$$

**Update**:
$$K_t = P_{t|t-1} H^T (H P_{t|t-1} H^T + R)^{-1}$$
$$x_t = x_{t|t-1} + K_t (z_t - H x_{t|t-1})$$
$$P_t = (I - K_t H) P_{t|t-1}$$

## 4. Pseudocode
```
init(x, y): set state = [x, y, 0, 0], uncertainty = large
predict(): x = F @ x, P = F P F^T + Q
update(mx, my):
    K = P H^T (H P H^T + R)^-1
    x += K (z - H x)
    P = (I - K H) P
```

## 5. Assumptions & When to Use
- Gaussian noise in both process and measurements
- Linear dynamics (constant velocity)
- Object motion is smooth and predictable

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Optimal under Gaussian noise | Assumes linear dynamics |
| Smoothes noisy detections | Poor sudden maneuvers |
| Provides uncertainty estimates | Requires tuning Q and R |

## 7. Time & Space Complexity
- **Time**: O(1) per predict/update (small matrix ops)
- **Space**: O(1) (4×4 matrices)

## 8. Hyperparameters
- `dt`: time step between frames
- `process_noise` (Q): how much we trust the motion model
- `measurement_noise` (R): how much we trust the detector

## 9. Implementation Notes
- State vector: [x, y, vx, vy]
- Initial covariance is set high (100) to express uncertainty
- Predict-only mode saves and restores state for look-ahead queries

## 10. How to Run
```
cd CV-From-Scratch
python -m algorithms.kalman_tracker.example
```

## 11. Interview Q&A

**Q: What do Q and R represent?**
A: Q (process noise) models how much the object can accelerate unexpectedly. R (measurement noise) models detector error. High Q / low R makes the filter trust measurements more.

**Q: How would you handle non-linear motion?**
A: Use an Extended Kalman Filter (EKF) or Unscented Kalman Filter (UKF) which linearize or sample the non-linear dynamics.

**Q: What happens if no measurement arrives?**
A: The filter can continue predicting using the motion model. This is how trackers handle occlusions — predict through the gap.

**Q: Why initialize with high covariance?**
A: Initial velocity is unknown (set to 0). High covariance lets the filter quickly adjust velocity based on early measurements rather than being overconfident in zero velocity.

## 12. Further Reading
- Kalman, "A New Approach to Linear Filtering and Prediction Problems" (1960)
- Welch & Bishop, "An Introduction to the Kalman Filter" (2006)
