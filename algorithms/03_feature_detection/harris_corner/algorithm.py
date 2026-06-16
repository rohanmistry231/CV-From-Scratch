import numpy as np


class HarrisCornerDetector:
    """Harris corner detector for detecting interest points in images.

    Parameters
    ----------
    k : float, optional
        Harris detector free parameter, by default 0.04.
    threshold : float, optional
        Minimum corner response value to consider a corner, by default 1e-6.
    window_size : int, optional
        Size of the Sobel kernel for gradient computation, by default 3.
    """

    def __init__(self, k: float = 0.04, threshold: float = 1e-6, window_size: int = 3):
        self.k = k
        self.threshold = threshold
        self.window_size = window_size

    def detect(self, image: np.ndarray) -> list:
        """Detect Harris corners in a grayscale image.

        Parameters
        ----------
        image : np.ndarray
            Input grayscale image of shape (H, W).

        Returns
        -------
        list of tuple
            List of (y, x, response) for each detected corner.
        """
        response = self.compute_response(image)
        corners = self.get_corners(response, self.threshold, min_distance=1)
        return corners

    def compute_response(self, image: np.ndarray) -> np.ndarray:
        """Compute the Harris corner response map R.

        Parameters
        ----------
        image : np.ndarray
            Input grayscale image of shape (H, W).

        Returns
        -------
        np.ndarray
            Corner response map of shape (H, W).
        """
        image = image.astype(np.float64)
        if image.ndim == 3:
            image = np.mean(image, axis=2)

        Ix = np.zeros_like(image)
        Iy = np.zeros_like(image)
        sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
        sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)

        Ix = self._convolve(image, sobel_x)
        Iy = self._convolve(image, sobel_y)

        Ixx = Ix ** 2
        Iyy = Iy ** 2
        Ixy = Ix * Iy

        sigma = self.window_size
        size = int(2 * sigma + 1)
        kernel = self._gaussian_kernel(size, sigma)
        Sxx = self._convolve(Ixx, kernel)
        Syy = self._convolve(Iyy, kernel)
        Sxy = self._convolve(Ixy, kernel)

        det = Sxx * Syy - Sxy ** 2
        trace = Sxx + Syy
        R = det - self.k * trace ** 2

        return R

    def get_corners(self, response: np.ndarray, threshold: float,
                    min_distance: int = 1) -> list:
        """Get corner coordinates from response map using thresholding and NMS.

        Parameters
        ----------
        response : np.ndarray
            Corner response map of shape (H, W).
        threshold : float
            Minimum response value.
        min_distance : int, optional
            Minimum distance between corners for NMS, by default 1.

        Returns
        -------
        list of tuple
            List of (y, x, response) tuples sorted by response descending.
        """
        h, w = response.shape
        corners = []

        local_max = np.ones_like(response, dtype=bool)
        offset = min_distance
        for y in range(h):
            for x in range(w):
                if response[y, x] < threshold:
                    local_max[y, x] = False
                    continue
                y0 = max(0, y - offset)
                y1 = min(h, y + offset + 1)
                x0 = max(0, x - offset)
                x1 = min(w, x + offset + 1)
                if response[y, x] < np.max(response[y0:y1, x0:x1]):
                    local_max[y, x] = False

        ys, xs = np.where(local_max)
        for y, x in zip(ys, xs):
            corners.append((int(y), int(x), float(response[y, x])))

        corners.sort(key=lambda c: c[2], reverse=True)
        return corners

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

        output[output < 0] = 0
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
