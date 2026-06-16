import numpy as np


class SobelEdge:
    SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    SOBEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
    PREWITT_X = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
    PREWITT_Y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float64)
    SCHARR_X = np.array([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]], dtype=np.float64)
    SCHARR_Y = np.array([[-3, -10, -3], [0, 0, 0], [3, 10, 3]], dtype=np.float64)

    @staticmethod
    def _convolve(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        if image.ndim == 3:
            gray = np.dot(image[..., :3], [0.299, 0.587, 0.114])
        else:
            gray = image.copy().astype(np.float64)
        k_h, k_w = kernel.shape
        pad_h, pad_w = k_h // 2, k_w // 2
        h, w = gray.shape
        padded = np.pad(gray, ((pad_h, pad_h), (pad_w, pad_w)), mode="constant")
        result = np.zeros((h, w), dtype=np.float64)
        for i in range(h):
            for j in range(w):
                result[i, j] = np.sum(padded[i:i + k_h, j:j + k_w] * kernel)
        return result

    def detect(self, image: np.ndarray, operator: str = "sobel") -> tuple:
        if operator.lower() == "sobel":
            gx = self._convolve(image, self.SOBEL_X)
            gy = self._convolve(image, self.SOBEL_Y)
        elif operator.lower() == "prewitt":
            gx = self._convolve(image, self.PREWITT_X)
            gy = self._convolve(image, self.PREWITT_Y)
        elif operator.lower() == "scharr":
            gx = self._convolve(image, self.SCHARR_X)
            gy = self._convolve(image, self.SCHARR_Y)
        else:
            raise ValueError(f"Unknown operator: {operator}")
        magnitude = np.sqrt(gx ** 2 + gy ** 2)
        direction = np.arctan2(gy, gx)
        return magnitude, direction

    def sobel_x(self, image: np.ndarray) -> np.ndarray:
        return self._convolve(image, self.SOBEL_X)

    def sobel_y(self, image: np.ndarray) -> np.ndarray:
        return self._convolve(image, self.SOBEL_Y)

    def gradient_magnitude(self, image: np.ndarray) -> np.ndarray:
        gx = self._convolve(image, self.SOBEL_X)
        gy = self._convolve(image, self.SOBEL_Y)
        return np.sqrt(gx ** 2 + gy ** 2)

    def gradient_direction(self, image: np.ndarray) -> np.ndarray:
        gx = self._convolve(image, self.SOBEL_X)
        gy = self._convolve(image, self.SOBEL_Y)
        return np.arctan2(gy, gx)
