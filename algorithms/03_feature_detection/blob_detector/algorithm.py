import numpy as np


class BlobDetector:
    """Blob detector using Laplacian of Gaussian (LoG) scale space.

    Parameters
    ----------
    min_sigma : float, optional
        Minimum sigma for scale space, by default 1.
    max_sigma : float, optional
        Maximum sigma for scale space, by default 4.
    num_sigma : int, optional
        Number of sigma steps, by default 10.
    threshold : float, optional
        Response threshold for blob detection, by default 0.2.
    """

    def __init__(self, min_sigma: float = 1, max_sigma: float = 4,
                 num_sigma: int = 10, threshold: float = 0.2):
        self.min_sigma = min_sigma
        self.max_sigma = max_sigma
        self.num_sigma = num_sigma
        self.threshold = threshold

    def detect(self, image: np.ndarray) -> list:
        """Detect blobs in a grayscale image using LoG scale space.

        Parameters
        ----------
        image : np.ndarray
            Input grayscale image of shape (H, W).

        Returns
        -------
        list of tuple
            List of (y, x, sigma, response) for each detected blob.
        """
        image = image.astype(np.float64)
        if image.ndim == 3:
            image = np.mean(image, axis=2)

        scale_space = self.log_scale_space(image, self.min_sigma, self.max_sigma,
                                           self.num_sigma)
        blobs = self._detect_blobs(scale_space, image.shape)
        return blobs

    def log_scale_space(self, image: np.ndarray, min_sigma: float,
                        max_sigma: float, num_sigma: int) -> np.ndarray:
        """Build Laplacian of Gaussian scale space.

        Parameters
        ----------
        image : np.ndarray
            Input image of shape (H, W).
        min_sigma : float
            Minimum sigma value.
        max_sigma : float
            Maximum sigma value.
        num_sigma : int
            Number of sigma scales.

        Returns
        -------
        np.ndarray
            Scale space array of shape (H, W, num_sigma).
        """
        sigmas = np.linspace(min_sigma, max_sigma, num_sigma)
        h, w = image.shape
        scale_space = np.zeros((h, w, num_sigma), dtype=np.float64)

        for i, sigma in enumerate(sigmas):
            size = int(2 * np.ceil(3 * sigma) + 1)
            if size < 3:
                size = 3
            kernel = self._log_kernel(size, sigma)
            response = self._convolve(image, kernel)
            scale_space[:, :, i] = response * (sigma ** 2)

        return scale_space

    def _detect_blobs(self, scale_space: np.ndarray, image_shape: tuple) -> list:
        """Find local maxima in scale-space.

        Parameters
        ----------
        scale_space : np.ndarray
            Scale space of shape (H, W, num_sigma).
        image_shape : tuple
            Original image shape (H, W).

        Returns
        -------
        list of tuple
            List of (y, x, sigma, response) for each blob.
        """
        h, w, num_sigma = scale_space.shape
        sigmas = np.linspace(self.min_sigma, self.max_sigma, num_sigma)
        blobs = []

        for s in range(num_sigma):
            for y in range(1, h - 1):
                for x in range(1, w - 1):
                    val = scale_space[y, x, s]
                    if abs(val) < self.threshold:
                        continue
                    y0 = max(0, y - 1)
                    y1 = min(h, y + 2)
                    x0 = max(0, x - 1)
                    x1 = min(w, x + 2)
                    s0 = max(0, s - 1)
                    s1 = min(num_sigma, s + 2)
                    patch = scale_space[y0:y1, x0:x1, s0:s1]
                    if abs(val) >= np.max(np.abs(patch)):
                        radius = sigmas[s] * np.sqrt(2)
                        blobs.append((int(y), int(x), float(sigmas[s]), float(val),
                                      float(radius)))

        blobs.sort(key=lambda b: b[3], reverse=True)
        result = [(y, x, sigma, r) for y, x, sigma, val, r in blobs]
        return result

    def _log_kernel(self, size: int, sigma: float) -> np.ndarray:
        """Create a Laplacian of Gaussian kernel.

        Parameters
        ----------
        size : int
            Kernel size (must be odd).
        sigma : float
            Standard deviation of the Gaussian.

        Returns
        -------
        np.ndarray
            LoG kernel of shape (size, size).
        """
        ax = np.linspace(-(size // 2), size // 2, size)
        xx, yy = np.meshgrid(ax, ax)
        r2 = xx ** 2 + yy ** 2
        kernel = (r2 - 2 * sigma ** 2) / (sigma ** 4) * np.exp(-r2 / (2 * sigma ** 2))
        kernel -= np.mean(kernel)
        return kernel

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
