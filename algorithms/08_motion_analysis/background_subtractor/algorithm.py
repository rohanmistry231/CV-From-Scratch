import numpy as np


class BackgroundSubtractor:
    """Background subtraction using running Gaussian average.

    Parameters
    ----------
    history : int, default=50
        Number of frames used for initial background estimation.
    threshold : float, default=25
        Threshold for foreground detection (|pixel - mean| > threshold).
    learning_rate : float, default=0.01
        Update rate for background model.
    """

    def __init__(self, history=50, threshold=25, learning_rate=0.01):
        self.history = history
        self.threshold = threshold
        self.learning_rate = learning_rate
        self.background = None
        self.var = None
        self.frame_count = 0
        self._initialized = False

    def apply(self, frame):
        """Apply background subtraction to get foreground mask.

        Parameters
        ----------
        frame : ndarray of shape (H, W) or (H, W, C)
            Current video frame.

        Returns
        -------
        ndarray of shape (H, W)
            Binary foreground mask (255 = foreground, 0 = background).
        """
        frame = frame.astype(float)
        if frame.ndim == 3:
            frame = np.mean(frame, axis=2)

        if not self._initialized:
            self.background = frame.copy()
            self.var = np.ones_like(frame) * 30.0
            self._initialized = True
            return np.zeros_like(frame, dtype=np.uint8)

        diff = np.abs(frame - self.background)
        fg_mask = (diff > self.threshold).astype(np.uint8) * 255

        self.running_gaussian(frame)

        return fg_mask

    def get_background(self):
        """Get the current background estimate.

        Returns
        -------
        ndarray
            Current background model.
        """
        if self.background is None:
            return None
        return self.background.astype(np.uint8)

    def running_gaussian(self, frame):
        """Update running Gaussian mean and variance.

        Parameters
        ----------
        frame : ndarray of shape (H, W)
            Current frame (grayscale).
        """
        lr = self.learning_rate
        diff = frame - self.background
        self.background += lr * diff
        self.var = (1 - lr) * self.var + lr * diff ** 2

    def mog2(self, frame, n_gaussians=3):
        """Simplified Mixture of Gaussians background model (single Gaussian).

        Parameters
        ----------
        frame : ndarray of shape (H, W) or (H, W, C)
            Current frame.
        n_gaussians : int, default=3
            Number of Gaussian components (unused in simplified version).

        Returns
        -------
        ndarray of shape (H, W)
            Binary foreground mask.
        """
        return self.apply(frame)
