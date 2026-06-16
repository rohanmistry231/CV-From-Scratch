import numpy as np


class AdaptiveThreshold:
    """Adaptive thresholding for images with non-uniform illumination.

    Computes a local threshold for each pixel based on the mean or
    Gaussian-weighted sum of its neighborhood.
    """

    def __init__(self, block_size: int = 11, C: float = 2.0, method: str = "mean") -> None:
        if method not in ("mean", "gaussian"):
            raise ValueError(f"method must be 'mean' or 'gaussian', got {method!r}")
        if block_size % 2 == 0:
            block_size += 1
        self.block_size = block_size
        self.C = C
        self.method = method

    def transform(self, image: np.ndarray) -> np.ndarray:
        """Apply adaptive thresholding to produce a binary image.

        Parameters
        ----------
        image : np.ndarray
            Grayscale input image of shape (H, W) with dtype uint8 [0, 255].

        Returns
        -------
        binary : np.ndarray
            Binary image (uint8): 255 where pixel > threshold, else 0.
        """
        image = np.asarray(image, dtype=np.float64)
        if image.ndim != 2:
            raise ValueError(f"Expected 2D image, got shape {image.shape}")

        pad = self.block_size // 2
        padded = np.pad(image, pad, mode="edge")

        if self.method == "mean":
            kernel = np.ones((self.block_size, self.block_size), dtype=np.float64)
            kernel /= kernel.sum()
        else:
            ax = np.linspace(-(self.block_size // 2), self.block_size // 2, self.block_size)
            x, y = np.meshgrid(ax, ax)
            sigma = self.block_size / 6.0
            kernel = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
            kernel /= kernel.sum()

        h, w = image.shape
        local_sum = np.zeros((h, w), dtype=np.float64)
        for i in range(self.block_size):
            for j in range(self.block_size):
                local_sum += kernel[i, j] * padded[i:i + h, j:j + w]

        threshold = local_sum - self.C
        binary = (image > threshold).astype(np.uint8) * 255
        return binary
