import numpy as np


class LaplacianEdge:
    LAPLACIAN_KERNEL = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)

    @staticmethod
    def _convolve(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        if image.ndim == 3:
            gray = np.dot(image[..., :3], [0.299, 0.587, 0.114])
        else:
            gray = image.copy().astype(np.float64)
        k_h, k_w = kernel.shape
        pad_h, pad_w = k_h // 2, k_w // 2
        h, w = gray.shape
        padded = np.pad(gray, ((pad_h, pad_h), (pad_w, pad_w)), mode="reflect")
        result = np.zeros((h, w), dtype=np.float64)
        for i in range(h):
            for j in range(w):
                result[i, j] = np.sum(padded[i:i + k_h, j:j + k_w] * kernel)
        return result

    def laplacian(self, image: np.ndarray) -> np.ndarray:
        return self._convolve(image, self.LAPLACIAN_KERNEL)

    @staticmethod
    def _gaussian_kernel(size: int, sigma: float) -> np.ndarray:
        ax = np.linspace(-(size // 2), size // 2, size)
        x, y = np.meshgrid(ax, ax)
        kernel = np.exp(-(x**2 + y**2) / (2 * sigma**2))
        kernel /= kernel.sum()
        return kernel

    def log(self, image: np.ndarray, sigma: float, kernel_size: int = None) -> np.ndarray:
        if kernel_size is None:
            kernel_size = int(2 * np.ceil(3 * sigma) + 1)
        gk = self._gaussian_kernel(kernel_size, sigma)
        blurred = self._convolve(image, gk)
        return self._convolve(blurred, self.LAPLACIAN_KERNEL)

    def zero_crossing(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 3:
            gray = np.dot(image[..., :3], [0.299, 0.587, 0.114])
        else:
            gray = image.copy()
        h, w = gray.shape
        result = np.zeros((h, w), dtype=np.uint8)
        for i in range(1, h - 1):
            for j in range(1, w - 1):
                patch = gray[i - 1:i + 2, j - 1:j + 2]
                pos = np.any(patch > 0)
                neg = np.any(patch < 0)
                if pos and neg:
                    result[i, j] = 255
        return result

    def dog(self, image: np.ndarray, sigma1: float, sigma2: float) -> np.ndarray:
        k1 = int(2 * np.ceil(3 * sigma1) + 1)
        k2 = int(2 * np.ceil(3 * sigma2) + 1)
        g1 = self._convolve(image, self._gaussian_kernel(k1, sigma1))
        g2 = self._convolve(image, self._gaussian_kernel(k2, sigma2))
        return g1 - g2
