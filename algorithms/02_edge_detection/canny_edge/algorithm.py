import numpy as np


class CannyEdgeDetector:
    def __init__(self, low_threshold: float = 50, high_threshold: float = 150, kernel_size: int = 5):
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold
        self.kernel_size = kernel_size

    @staticmethod
    def _gaussian_blur(image: np.ndarray, kernel_size: int) -> np.ndarray:
        sigma = kernel_size / 6.0
        ax = np.linspace(-(kernel_size // 2), kernel_size // 2, kernel_size)
        x, y = np.meshgrid(ax, ax)
        kernel = np.exp(-(x**2 + y**2) / (2 * sigma**2))
        kernel /= kernel.sum()
        if image.ndim == 3:
            gray = np.dot(image[..., :3], [0.299, 0.587, 0.114])
        else:
            gray = image.copy().astype(np.float64)
        pad = kernel_size // 2
        padded = np.pad(gray, pad, mode="reflect")
        h, w = gray.shape
        result = np.zeros((h, w), dtype=np.float64)
        for i in range(h):
            for j in range(w):
                result[i, j] = np.sum(padded[i:i + kernel_size, j:j + kernel_size] * kernel)
        return result

    @staticmethod
    def _sobel_gradients(image: np.ndarray) -> tuple:
        sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
        sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
        pad = 1
        padded = np.pad(image, pad, mode="reflect")
        h, w = image.shape
        gx = np.zeros((h, w), dtype=np.float64)
        gy = np.zeros((h, w), dtype=np.float64)
        for i in range(h):
            for j in range(w):
                gx[i, j] = np.sum(padded[i:i + 3, j:j + 3] * sobel_x)
                gy[i, j] = np.sum(padded[i:i + 3, j:j + 3] * sobel_y)
        magnitude = np.sqrt(gx ** 2 + gy ** 2)
        direction = np.arctan2(gy, gx)
        return magnitude, direction

    @staticmethod
    def non_max_suppression(magnitude: np.ndarray, direction: np.ndarray) -> np.ndarray:
        h, w = magnitude.shape
        suppressed = np.zeros((h, w), dtype=np.float64)
        angle = direction * 180.0 / np.pi
        angle[angle < 0] += 180.0

        for i in range(1, h - 1):
            for j in range(1, w - 1):
                q = 255.0
                r = 255.0
                if (0 <= angle[i, j] < 22.5) or (157.5 <= angle[i, j] <= 180.0):
                    q = magnitude[i, j + 1]
                    r = magnitude[i, j - 1]
                elif 22.5 <= angle[i, j] < 67.5:
                    q = magnitude[i + 1, j - 1]
                    r = magnitude[i - 1, j + 1]
                elif 67.5 <= angle[i, j] < 112.5:
                    q = magnitude[i + 1, j]
                    r = magnitude[i - 1, j]
                elif 112.5 <= angle[i, j] < 157.5:
                    q = magnitude[i - 1, j - 1]
                    r = magnitude[i + 1, j + 1]
                if magnitude[i, j] >= q and magnitude[i, j] >= r:
                    suppressed[i, j] = magnitude[i, j]
        return suppressed

    @staticmethod
    def _double_threshold(image: np.ndarray, low: float, high: float) -> tuple:
        strong = np.zeros_like(image, dtype=np.uint8)
        weak = np.zeros_like(image, dtype=np.uint8)
        strong[image >= high] = 255
        weak[(image >= low) & (image < high)] = 80
        return strong, weak

    @staticmethod
    def hysteresis(strong: np.ndarray, weak: np.ndarray) -> np.ndarray:
        h, w = strong.shape
        edge_map = strong.copy()
        weak_copy = weak.copy()
        for i in range(1, h - 1):
            for j in range(1, w - 1):
                if weak_copy[i, j] == 80:
                    neighborhood = weak_copy[i - 1:i + 2, j - 1:j + 2]
                    if np.any(neighborhood == 255):
                        edge_map[i, j] = 255
                    else:
                        edge_map[i, j] = 0
        return edge_map

    def detect(self, image: np.ndarray) -> np.ndarray:
        blurred = self._gaussian_blur(image, self.kernel_size)
        magnitude, direction = self._sobel_gradients(blurred)
        suppressed = self.non_max_suppression(magnitude, direction)
        strong, weak = self._double_threshold(suppressed, self.low_threshold, self.high_threshold)
        edges = self.hysteresis(strong, weak)
        return edges
