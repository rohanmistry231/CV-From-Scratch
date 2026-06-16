import numpy as np


class MeanShiftTracker:
    """Mean-shift based object tracker using histogram backprojection.

    Parameters
    ----------
    max_iter : int, default=10
        Maximum number of mean-shift iterations per frame.
    epsilon : float, default=1.0
        Convergence threshold (minimum shift distance).
    """

    def __init__(self, max_iter=10, epsilon=1.0):
        self.max_iter = max_iter
        self.epsilon = epsilon
        self.roi = None
        self.target_hist = None
        self._initialized = False

    def initialize(self, image, roi):
        """Initialize tracker with an image region.

        Parameters
        ----------
        image : ndarray of shape (H, W) or (H, W, C)
            Initial frame.
        roi : tuple of int
            Region of interest (y, x, h, w).
        """
        self.roi = roi
        if image.ndim == 3:
            gray = np.mean(image, axis=2).astype(np.uint8)
        else:
            gray = image.astype(np.uint8)
        y, x, h, w = roi
        region = gray[y:y + h, x:x + w]
        self.target_hist = self._compute_histogram(region)
        self._initialized = True

    def track(self, next_image):
        """Track object in the next frame.

        Parameters
        ----------
        next_image : ndarray of shape (H, W) or (H, W, C)
            Next video frame.

        Returns
        -------
        tuple of int
            New position (y, x, h, w) of the tracked region.
        """
        if not self._initialized:
            raise RuntimeError("Tracker not initialized. Call initialize() first.")

        if next_image.ndim == 3:
            gray = np.mean(next_image, axis=2).astype(np.uint8)
        else:
            gray = next_image.astype(np.uint8)

        prob = self.backproject(gray, self.target_hist)
        y, x, h, w = self.roi

        for _ in range(self.max_iter):
            new_y, new_x = self.mean_shift_step(prob, (y, x, h, w))
            shift = np.sqrt((new_x - x) ** 2 + (new_y - y) ** 2)
            y, x = new_y, new_x
            if shift < self.epsilon:
                break

        self.roi = (int(round(y)), int(round(x)), h, w)
        return self.roi

    def backproject(self, image, histogram):
        """Compute probability of each pixel belonging to target.

        Parameters
        ----------
        image : ndarray of shape (H, W)
            Grayscale image.
        histogram : ndarray of shape (bins,)
            Target histogram.

        Returns
        -------
        ndarray of shape (H, W)
            Probability image.
        """
        bins = len(histogram)
        idx = np.clip((image * bins / 256).astype(int), 0, bins - 1)
        prob = histogram[idx]
        prob = prob / (np.max(prob) + 1e-10)
        return prob

    def mean_shift_step(self, prob_image, window):
        """Perform a single mean-shift iteration.

        Parameters
        ----------
        prob_image : ndarray of shape (H, W)
            Probability image.
        window : tuple of int
            Current window (y, x, h, w).

        Returns
        -------
        tuple of float
            New (y, x) center position.
        """
        y, x, h, w = window
        half_h, half_w = h // 2, w // 2

        y_start = max(0, y)
        y_end = min(prob_image.shape[0], y + h)
        x_start = max(0, x)
        x_end = min(prob_image.shape[1], x + w)

        roi_prob = prob_image[y_start:y_end, x_start:x_end]
        if roi_prob.size == 0 or np.sum(roi_prob) == 0:
            return float(y), float(x)

        yy, xx = np.meshgrid(np.arange(roi_prob.shape[0]),
                             np.arange(roi_prob.shape[1]), indexing='ij')
        total = np.sum(roi_prob)
        new_y = y_start + np.sum(yy * roi_prob) / total
        new_x = x_start + np.sum(xx * roi_prob) / total

        new_y = new_y - half_h
        new_x = new_x - half_w
        new_y = max(0.0, min(prob_image.shape[0] - h, new_y))
        new_x = max(0.0, min(prob_image.shape[1] - w, new_x))

        return new_y, new_x

    @staticmethod
    def _compute_histogram(region, bins=16):
        hist, _ = np.histogram(region.ravel(), bins=bins, range=(0, 256))
        hist = hist.astype(float)
        hist /= (np.sum(hist) + 1e-10)
        return hist
