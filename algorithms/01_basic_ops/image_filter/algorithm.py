import numpy as np


def _create_gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    ax = np.linspace(-(size // 2), size // 2, size)
    x, y = np.meshgrid(ax, ax)
    kernel = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    kernel /= kernel.sum()
    return kernel


def _pad_image(img: np.ndarray, pad_width: int) -> np.ndarray:
    if img.ndim == 2:
        return np.pad(img, pad_width, mode="constant")
    return np.pad(img, ((pad_width, pad_width), (pad_width, pad_width), (0, 0)), mode="constant")


class ImageFilter:
    @staticmethod
    def convolve(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        k_h, k_w = kernel.shape
        pad_h, pad_w = k_h // 2, k_w // 2
        if image.ndim == 3:
            padded = _pad_image(image, max(pad_h, pad_w))
            result = np.zeros_like(image, dtype=np.float64)
            h, w = image.shape[:2]
            for c in range(image.shape[2]):
                for i in range(h):
                    for j in range(w):
                        result[i, j, c] = np.sum(
                            padded[i:i + k_h, j:j + k_w, c] * kernel
                        )
            return result
        else:
            padded = _pad_image(image, max(pad_h, pad_w))
            result = np.zeros_like(image, dtype=np.float64)
            h, w = image.shape
            for i in range(h):
                for j in range(w):
                    result[i, j] = np.sum(padded[i:i + k_h, j:j + k_w] * kernel)
            return result

    @staticmethod
    def gaussian_blur(image: np.ndarray, kernel_size: int, sigma: float) -> np.ndarray:
        kernel = _create_gaussian_kernel(kernel_size, sigma)
        return ImageFilter.convolve(image, kernel)

    @staticmethod
    def median_filter(image: np.ndarray, kernel_size: int) -> np.ndarray:
        pad = kernel_size // 2
        if image.ndim == 3:
            padded = _pad_image(image, pad)
            result = np.zeros_like(image)
            h, w = image.shape[:2]
            for c in range(image.shape[2]):
                for i in range(h):
                    for j in range(w):
                        result[i, j, c] = np.median(padded[i:i + kernel_size, j:j + kernel_size, c])
            return result
        else:
            padded = _pad_image(image, pad)
            result = np.zeros_like(image)
            h, w = image.shape
            for i in range(h):
                for j in range(w):
                    result[i, j] = np.median(padded[i:i + kernel_size, j:j + kernel_size])
            return result

    @staticmethod
    def bilateral_filter(image: np.ndarray, d: int, sigma_color: float, sigma_space: float) -> np.ndarray:
        pad = d // 2
        if image.ndim == 3:
            h, w = image.shape[:2]
            if image.shape[2] == 3:
                result = np.zeros_like(image, dtype=np.float64)
                padded = _pad_image(image, pad)
                spatial_kernel = np.zeros((d, d), dtype=np.float64)
                for i in range(d):
                    for j in range(d):
                        spatial_kernel[i, j] = np.exp(
                            -((i - pad) ** 2 + (j - pad) ** 2) / (2 * sigma_space ** 2)
                        )
                for i in range(h):
                    for j in range(w):
                        for c in range(3):
                            patch = padded[i:i + d, j:j + d, c]
                            center = padded[i + pad, j + pad, c]
                            color_weight = np.exp(-((patch - center) ** 2) / (2 * sigma_color ** 2))
                            weights = spatial_kernel * color_weight
                            result[i, j, c] = np.sum(patch * weights) / np.sum(weights + 1e-8)
                return result.astype(image.dtype)
            else:
                return image
        else:
            h, w = image.shape
            result = np.zeros_like(image, dtype=np.float64)
            padded = _pad_image(image, pad)
            spatial_kernel = np.zeros((d, d), dtype=np.float64)
            for i in range(d):
                for j in range(d):
                    spatial_kernel[i, j] = np.exp(
                        -((i - pad) ** 2 + (j - pad) ** 2) / (2 * sigma_space ** 2)
                    )
            for i in range(h):
                for j in range(w):
                    patch = padded[i:i + d, j:j + d]
                    center = padded[i + pad, j + pad]
                    color_weight = np.exp(-((patch - center) ** 2) / (2 * sigma_color ** 2))
                    weights = spatial_kernel * color_weight
                    result[i, j] = np.sum(patch * weights) / np.sum(weights + 1e-8)
            return result.astype(image.dtype)
