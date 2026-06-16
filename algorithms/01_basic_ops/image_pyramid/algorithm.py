import numpy as np


def _gaussian_kernel(size: int = 5, sigma: float = 1.0) -> np.ndarray:
    ax = np.linspace(-(size // 2), size // 2, size)
    x, y = np.meshgrid(ax, ax)
    kernel = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    kernel /= kernel.sum()
    return kernel


class ImagePyramid:
    @staticmethod
    def resize(image: np.ndarray, scale: float) -> np.ndarray:
        if scale == 1.0:
            return image.copy()
        h, w = image.shape[:2]
        new_h, new_w = int(h * scale), int(w * scale)
        if image.ndim == 3:
            result = np.zeros((new_h, new_w, image.shape[2]), dtype=np.float64)
        else:
            result = np.zeros((new_h, new_w), dtype=np.float64)

        for i in range(new_h):
            src_y = i / scale
            y0, y1 = int(np.floor(src_y)), min(int(np.ceil(src_y)), h - 1)
            fy = src_y - y0
            for j in range(new_w):
                src_x = j / scale
                x0, x1 = int(np.floor(src_x)), min(int(np.ceil(src_x)), w - 1)
                fx = src_x - x0
                if image.ndim == 3:
                    for c in range(image.shape[2]):
                        top = (1 - fx) * image[y0, x0, c] + fx * image[y0, x1, c]
                        bot = (1 - fx) * image[y1, x0, c] + fx * image[y1, x1, c]
                        result[i, j, c] = (1 - fy) * top + fy * bot
                else:
                    top = (1 - fx) * image[y0, x0] + fx * image[y0, x1]
                    bot = (1 - fx) * image[y1, x0] + fx * image[y1, x1]
                    result[i, j] = (1 - fy) * top + fy * bot
        return result.astype(image.dtype)

    @staticmethod
    def _convolve(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        k_h, k_w = kernel.shape
        pad_h, pad_w = k_h // 2, k_w // 2
        if image.ndim == 3:
            padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w), (0, 0)), mode="reflect")
            result = np.zeros_like(image, dtype=np.float64)
            h, w = image.shape[:2]
            for c in range(image.shape[2]):
                for i in range(h):
                    for j in range(w):
                        result[i, j, c] = np.sum(padded[i:i + k_h, j:j + k_w, c] * kernel)
            return result
        else:
            padded = np.pad(image, pad_h, mode="reflect")
            result = np.zeros_like(image, dtype=np.float64)
            h, w = image.shape
            for i in range(h):
                for j in range(w):
                    result[i, j] = np.sum(padded[i:i + k_h, j:j + k_w] * kernel)
            return result

    def gaussian_pyramid(self, image: np.ndarray, levels: int) -> list:
        pyramid = [image.copy().astype(np.float64)]
        kernel = _gaussian_kernel()
        for _ in range(levels - 1):
            blurred = self._convolve(pyramid[-1], kernel)
            down = self.resize(blurred, 0.5)
            pyramid.append(down)
        return pyramid

    def laplacian_pyramid(self, image: np.ndarray, levels: int) -> list:
        gaussian = self.gaussian_pyramid(image, levels)
        laplacian = []
        for i in range(levels - 1):
            up = self.resize(gaussian[i + 1], 2.0)
            if up.shape != gaussian[i].shape:
                up = self.resize(gaussian[i + 1],
                                 gaussian[i].shape[1] / gaussian[i + 1].shape[1])
            laplacian.append(gaussian[i].astype(np.float64) - up.astype(np.float64))
        laplacian.append(gaussian[-1].astype(np.float64))
        return laplacian

    @staticmethod
    def reconstruct_from_laplacian(pyramid: list) -> np.ndarray:
        img = pyramid[-1].copy().astype(np.float64)
        pyr = ImagePyramid()
        for level in reversed(range(len(pyramid) - 1)):
            up = pyr.resize(img, pyramid[level].shape[1] / max(img.shape[1], 1))
            if up.shape != pyramid[level].shape:
                up = pyr.resize(img,
                                pyramid[level].shape[1] / max(img.shape[1], 1))
            img = up + pyramid[level].astype(np.float64)
        return img.astype(pyramid[0].dtype)
