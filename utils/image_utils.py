import numpy as np


def read_image(path: str) -> np.ndarray:
    try:
        from PIL import Image
        return np.array(Image.open(path))
    except ImportError:
        pass
    try:
        import matplotlib.pyplot as plt
        return plt.imread(path)
    except ImportError:
        pass
    raise ImportError("read_image requires PIL or matplotlib")


def rgb_to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return np.dot(img[..., :3], [0.299, 0.587, 0.114])


def normalize(img: np.ndarray) -> np.ndarray:
    img_min, img_max = img.min(), img.max()
    if img_max - img_min == 0:
        return np.zeros_like(img)
    return (img - img_min) / (img_max - img_min)


def pad_image(
    img: np.ndarray,
    pad_width: int,
    mode: str = "constant",
) -> np.ndarray:
    if img.ndim == 2:
        return np.pad(img, pad_width, mode=mode)
    return np.pad(img, ((pad_width, pad_width), (pad_width, pad_width), (0, 0)), mode=mode)


def create_gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    ax = np.linspace(-(size // 2), size // 2, size)
    x, y = np.meshgrid(ax, ax)
    kernel = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    kernel /= kernel.sum()
    return kernel
