import numpy as np


class MorphologicalOps:
    def __init__(self, kernel_size: int = 3, kernel_shape: str = "cross"):
        self.kernel_size = kernel_size
        self.kernel_shape = kernel_shape
        self.kernel = self.create_kernel(kernel_size, kernel_shape)

    @staticmethod
    def create_kernel(size: int, shape: str = "cross") -> np.ndarray:
        k = np.zeros((size, size), dtype=np.uint8)
        center = size // 2
        if shape == "cross":
            k[center, :] = 1
            k[:, center] = 1
        elif shape == "rectangle":
            k[:, :] = 1
        elif shape == "ellipse":
            for i in range(size):
                for j in range(size):
                    if ((i - center) / center) ** 2 + ((j - center) / center) ** 2 <= 1:
                        k[i, j] = 1
        else:
            raise ValueError(f"Unknown shape: {shape}")
        return k

    def erode(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 3:
            return np.stack([self._erode_binary(image[..., c]) for c in range(image.shape[2])], axis=-1)
        return self._erode_binary(image)

    def _erode_binary(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape
        k_h, k_w = self.kernel.shape
        pad_h, pad_w = k_h // 2, k_w // 2
        if image.dtype == np.float64 or image.max() > 1:
            return self._erode_gray(image)
        padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode="constant", constant_values=1)
        result = np.ones((h, w), dtype=np.uint8)
        for i in range(h):
            for j in range(w):
                region = padded[i:i + k_h, j:j + k_w]
                result[i, j] = np.min(region[self.kernel == 1])
        return result

    def _erode_gray(self, image: np.ndarray) -> np.ndarray:
        if image.dtype == np.float64 or image.max() > 1:
            pad_img = image.copy()
        else:
            pad_img = image.astype(np.float64)
        h, w = pad_img.shape
        k_h, k_w = self.kernel.shape
        pad_h, pad_w = k_h // 2, k_w // 2
        padded = np.pad(pad_img, ((pad_h, pad_h), (pad_w, pad_w)), mode="constant", constant_values=255)
        result = np.zeros((h, w), dtype=np.float64)
        for i in range(h):
            for j in range(w):
                region = padded[i:i + k_h, j:j + k_w]
                result[i, j] = np.min(region[self.kernel == 1])
        if image.dtype == np.uint8:
            return result.astype(np.uint8)
        return result

    def dilate(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 3:
            return np.stack([self._dilate_binary(image[..., c]) for c in range(image.shape[2])], axis=-1)
        return self._dilate_binary(image)

    def _dilate_binary(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape
        k_h, k_w = self.kernel.shape
        pad_h, pad_w = k_h // 2, k_w // 2
        if image.dtype == np.float64 or image.max() > 1:
            return self._dilate_gray(image)
        padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode="constant", constant_values=0)
        result = np.zeros((h, w), dtype=np.uint8)
        for i in range(h):
            for j in range(w):
                region = padded[i:i + k_h, j:j + k_w]
                result[i, j] = np.max(region[self.kernel == 1])
        return result

    def _dilate_gray(self, image: np.ndarray) -> np.ndarray:
        if image.dtype == np.float64 or image.max() > 1:
            pad_img = image.copy()
        else:
            pad_img = image.astype(np.float64)
        h, w = pad_img.shape
        k_h, k_w = self.kernel.shape
        pad_h, pad_w = k_h // 2, k_w // 2
        padded = np.pad(pad_img, ((pad_h, pad_h), (pad_w, pad_w)), mode="constant", constant_values=0)
        result = np.zeros((h, w), dtype=np.float64)
        for i in range(h):
            for j in range(w):
                region = padded[i:i + k_h, j:j + k_w]
                result[i, j] = np.max(region[self.kernel == 1])
        if image.dtype == np.uint8:
            return result.astype(np.uint8)
        return result

    def opening(self, image: np.ndarray) -> np.ndarray:
        return self.dilate(self.erode(image))

    def closing(self, image: np.ndarray) -> np.ndarray:
        return self.erode(self.dilate(image))

    def morphological_gradient(self, image: np.ndarray) -> np.ndarray:
        return self.dilate(image).astype(np.float64) - self.erode(image).astype(np.float64)

    def top_hat(self, image: np.ndarray) -> np.ndarray:
        return image.astype(np.float64) - self.opening(image).astype(np.float64)

    def black_hat(self, image: np.ndarray) -> np.ndarray:
        return self.closing(image).astype(np.float64) - image.astype(np.float64)
