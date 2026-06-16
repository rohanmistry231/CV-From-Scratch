import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from algorithms.kalman_tracker import KalmanTracker

np.random.seed(42)


def main():
    true_trajectory = np.array([
        [0, 0], [1, 1], [2, 2], [3, 3], [4, 4],
        [5, 5], [6, 6], [7, 7], [8, 8], [9, 9]
    ], dtype=float)

    measurements = true_trajectory + np.random.randn(10, 2) * 0.5

    tracker = KalmanTracker(dt=1.0, process_noise=1e-4, measurement_noise=0.5)
    tracker.init(measurements[0, 0], measurements[0, 1])

    filtered = [tracker.x[:2, 0].copy()]
    for t in range(1, len(measurements)):
        pred = tracker.predict()
        upd = tracker.update(measurements[t, 0], measurements[t, 1])
        filtered.append(upd)

    filtered = np.array(filtered)
    print("Step | Measured   | Filtered   | True")
    print("-----|------------|------------|------")
    for t in range(len(measurements)):
        print(f"  {t}  | ({measurements[t, 0]:6.2f}, {measurements[t, 1]:6.2f}) "
              f"| ({filtered[t, 0]:6.2f}, {filtered[t, 1]:6.2f}) "
              f"| ({true_trajectory[t, 0]:2.0f}, {true_trajectory[t, 1]:2.0f})")

    future = tracker.predict_only(steps=3)
    print("\nFuture predictions (steps 10–12):")
    for t, pos in enumerate(future):
        print(f"  Step {10 + t}: ({pos[0]:.2f}, {pos[1]:.2f})")

    meas_error = np.mean(np.sqrt(np.sum((measurements - true_trajectory) ** 2, axis=1)))
    filt_error = np.mean(np.sqrt(np.sum((filtered - true_trajectory) ** 2, axis=1)))
    print(f"\nMean measurement error: {meas_error:.3f}")
    print(f"Mean filtered error:   {filt_error:.3f}")


if __name__ == "__main__":
    main()
