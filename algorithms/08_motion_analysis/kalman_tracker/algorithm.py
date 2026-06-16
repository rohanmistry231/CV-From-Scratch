import numpy as np


class KalmanTracker:
    """Kalman filter for 2D object tracking with constant velocity model.

    State: [x, y, vx, vy]
    Measurement: [x, y]

    Parameters
    ----------
    dt : float, default=1.0
        Time step between frames.
    process_noise : float, default=1e-5
        Process noise covariance scale.
    measurement_noise : float, default=1e-1
        Measurement noise covariance scale.
    """

    def __init__(self, dt=1.0, process_noise=1e-5, measurement_noise=1e-1):
        self.dt = dt
        self.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=float)

        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=float)

        q = process_noise
        self.Q = np.eye(4) * q

        r = measurement_noise
        self.R = np.eye(2) * r

        self.P = np.eye(4) * 100.0
        self.x = np.zeros((4, 1), dtype=float)
        self._initialized = False

    def init(self, x, y):
        """Initialize state with first detection.

        Parameters
        ----------
        x : float
            Initial x position.
        y : float
            Initial y position.
        """
        self.x = np.array([[x], [y], [0.0], [0.0]], dtype=float)
        self.P = np.eye(4) * 100.0
        self._initialized = True

    def predict(self):
        """Predict next state using motion model.

        Returns
        -------
        ndarray of shape (2,)
            Predicted (x, y) position.
        """
        if not self._initialized:
            raise RuntimeError("Tracker not initialized. Call init() first.")
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:2, 0].copy()

    def update(self, measured_x, measured_y):
        """Update state with new measurement.

        Parameters
        ----------
        measured_x : float
            Measured x position.
        measured_y : float
            Measured y position.

        Returns
        -------
        ndarray of shape (2,)
            Updated (x, y) position.
        """
        if not self._initialized:
            raise RuntimeError("Tracker not initialized. Call init() first.")

        z = np.array([[measured_x], [measured_y]], dtype=float)

        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y
        I = np.eye(4)
        self.P = (I - K @ self.H) @ self.P

        return self.x[:2, 0].copy()

    def predict_only(self, steps=5):
        """Predict future positions without measurements.

        Parameters
        ----------
        steps : int, default=5
            Number of future steps to predict.

        Returns
        -------
        ndarray of shape (steps, 2)
            Predicted (x, y) positions.
        """
        if not self._initialized:
            raise RuntimeError("Tracker not initialized. Call init() first.")

        x_saved = self.x.copy()
        P_saved = self.P.copy()
        positions = []

        for _ in range(steps):
            self.x = self.F @ self.x
            self.P = self.F @ self.P @ self.F.T + self.Q
            positions.append(self.x[:2, 0].copy())

        self.x = x_saved
        self.P = P_saved
        return np.array(positions)
