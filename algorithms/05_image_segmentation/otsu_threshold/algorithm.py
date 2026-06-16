import numpy as np


class OtsuThreshold:
    """Otsu's thresholding for image binarization.

    Computes the optimal threshold that minimizes intra-class variance
    (equivalently maximizes between-class variance).
    """

    def __init__(self) -> None:
        self.threshold_: float | None = None

    def fit(self, image: np.ndarray) -> float:
        """Compute the optimal threshold using Otsu's method.

        Parameters
        ----------
        image : np.ndarray
            Grayscale input image of shape (H, W) with dtype uint8 [0, 255].

        Returns
        -------
        threshold : float
            Optimal threshold value.
        """
        image = self._validate(image)
        hist, _ = np.histogram(image, bins=256, range=(0, 256))
        total_pixels = hist.sum()

        sum_total = np.dot(np.arange(256), hist)
        sum_bg = 0.0
        w_bg = 0.0
        var_max = 0.0
        threshold = 0

        for t in range(256):
            w_bg += hist[t]
            if w_bg == 0:
                continue
            w_fg = total_pixels - w_bg
            if w_fg == 0:
                break
            sum_bg += t * hist[t]
            mu_bg = sum_bg / w_bg
            mu_fg = (sum_total - sum_bg) / w_fg
            var_between = w_bg * w_fg * (mu_bg - mu_fg) ** 2
            if var_between > var_max:
                var_max = var_between
                threshold = t

        self.threshold_ = float(threshold)
        return self.threshold_

    def transform(self, image: np.ndarray) -> np.ndarray:
        """Apply the computed threshold to produce a binary image.

        Parameters
        ----------
        image : np.ndarray
            Grayscale input image of shape (H, W).

        Returns
        -------
        binary : np.ndarray
            Binary image (uint8): 255 where pixel > threshold, else 0.
        """
        if self.threshold_ is None:
            raise RuntimeError("Call fit() before transform().")
        image = self._validate(image)
        return (image > self.threshold_).astype(np.uint8) * 255

    def fit_transform(self, image: np.ndarray) -> np.ndarray:
        """Compute threshold and binarize in one step.

        Parameters
        ----------
        image : np.ndarray
            Grayscale input image of shape (H, W).

        Returns
        -------
        binary : np.ndarray
            Binary image (uint8).
        """
        self.fit(image)
        return self.transform(image)

    @staticmethod
    def _validate(image: np.ndarray) -> np.ndarray:
        image = np.asarray(image, dtype=np.float64)
        if image.ndim != 2:
            raise ValueError(f"Expected 2D image, got shape {image.shape}")
        image = np.clip(image, 0, 255)
        return image
