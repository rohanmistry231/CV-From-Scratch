import numpy as np


class ShiTomasiDetector:
    """Shi-Tomasi corner detector using minimum eigenvalue criterion.

    Parameters
    ----------
    max_corners : int, optional
        Maximum number of corners to return, by default 25.
    quality_level : float, optional
        Minimum quality threshold (fraction of max score), by default 0.01.
    min_distance : int, optional
        Minimum Euclidean distance between corners, by default 10.
    """

    def __init__(self, max_corners: int = 25, quality_level: float = 0.01,
                 min_distance: int = 10):
        self.max_corners = max_corners
        self.quality_level = quality_level
        self.min_distance = min_distance

    def detect(self, image: np.ndarray) -> list:
        """Detect Shi-Tomasi corners in a grayscale image.

        Parameters
        ----------
        image : np.ndarray
            Input grayscale image of shape (H, W).

        Returns
        -------
        list of tuple
            List of (y, x, score) tuples sorted by score descending.
        """
        image = image.astype(np.float64)
        if image.ndim == 3:
            image = np.mean(image, axis=2)

        sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
        sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)

        Ix = self._convolve(image, sobel_x)
        Iy = self._convolve(image, sobel_y)

        Ixx = Ix ** 2
        Iyy = Iy ** 2
        Ixy = Ix * Iy

        kernel = self._gaussian_kernel(5, 1.5)
        Sxx = self._convolve(Ixx, kernel)
        Syy = self._convolve(Iyy, kernel)
        Sxy = self._convolve(Ixy, kernel)

        h, w = image.shape
        score_map = np.zeros((h, w), dtype=np.float64)

        for y in range(h):
            for x in range(w):
                M = np.array([[Sxx[y, x], Sxy[y, x]],
                              [Sxy[y, x], Syy[y, x]]])
                eigvals = np.linalg.eigvalsh(M)
                score_map[y, x] = min(eigvals[0], eigvals[1])

        corners = self._nms(score_map)
        return corners

    def _nms(self, score_map: np.ndarray) -> list:
        """Apply non-maximum suppression and thresholding.

        Parameters
        ----------
        score_map : np.ndarray
            Corner score map of shape (H, W).

        Returns
        -------
        list of tuple
            List of (y, x, score) tuples.
        """
        h, w = score_map.shape
        threshold = self.quality_level * np.max(score_map)

        ys, xs = np.where(score_map > threshold)
        candidates = list(zip(ys, xs, score_map[ys, xs]))
        candidates.sort(key=lambda c: c[2], reverse=True)

        selected = []
        for y, x, s in candidates:
            keep = True
            for sy, sx, _ in selected:
                if abs(y - sy) < self.min_distance and abs(x - sx) < self.min_distance:
                    keep = False
                    break
            if keep:
                selected.append((int(y), int(x), float(s)))
            if len(selected) >= self.max_corners:
                break

        return selected

    def _convolve(self, image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        """Perform 2D convolution with zero padding.

        Parameters
        ----------
        image : np.ndarray
            Input image of shape (H, W).
        kernel : np.ndarray
            Convolution kernel of shape (K, K).

        Returns
        -------
        np.ndarray
            Convolved image of shape (H, W).
        """
        h, w = image.shape
        kh, kw = kernel.shape
        pad_h = kh // 2
        pad_w = kw // 2

        padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')
        output = np.zeros_like(image)

        for y in range(h):
            for x in range(w):
                output[y, x] = np.sum(padded[y:y + kh, x:x + kw] * kernel)

        return output

    def _gaussian_kernel(self, size: int, sigma: float) -> np.ndarray:
        """Create a 2D Gaussian kernel.

        Parameters
        ----------
        size : int
            Kernel size (must be odd).
        sigma : float
            Standard deviation of the Gaussian.

        Returns
        -------
        np.ndarray
            Gaussian kernel of shape (size, size).
        """
        ax = np.linspace(-(size // 2), size // 2, size)
        xx, yy = np.meshgrid(ax, ax)
        kernel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
        kernel /= np.sum(kernel)
        return kernel
