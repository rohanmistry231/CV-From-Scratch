import numpy as np


class ImageResampler:
    """Image resampling with multiple interpolation methods.

    Supports nearest-neighbour, bilinear, bicubic (alpha=-0.5),
    and Lanczos (a=3) interpolation.
    """

    def __init__(self, method: str = "bilinear") -> None:
        self.method = self._validate_method(method)

    @staticmethod
    def _validate_method(method: str) -> str:
        valid = ("nearest", "bilinear", "bicubic", "lanczos")
        if method not in valid:
            raise ValueError(f"method must be one of {valid}, got {method!r}")
        return method

    def resize(self, image: np.ndarray, new_shape: tuple[int, int],
               method: str | None = None) -> np.ndarray:
        """Resize image to new dimensions.

        Parameters
        ----------
        image : np.ndarray
            Input image of shape (H, W) or (H, W, C).
        new_shape : tuple[int, int]
            Target (H, W).
        method : str | None
            Override interpolation method.

        Returns
        -------
        resized : np.ndarray
            Resized image.
        """
        method = method or self.method
        h_out, w_out = new_shape
        image = np.asarray(image, dtype=np.float64)
        if image.ndim == 2:
            image = image[:, :, None]
        h_in, w_in, c = image.shape

        y_ratio = h_in / h_out
        x_ratio = w_in / w_out
        yy = np.arange(h_out) * y_ratio + (y_ratio - 1) / 2
        xx = np.arange(w_out) * x_ratio + (x_ratio - 1) / 2
        y_grid, x_grid = np.meshgrid(yy, xx, indexing="ij")

        output = np.zeros((h_out, w_out, c), dtype=np.float64)
        for ch in range(c):
            output[:, :, ch] = self._get_pixel(image[:, :, ch], y_grid, x_grid, method)
        return output.squeeze()

    def scale(self, image: np.ndarray, factor: float,
              method: str | None = None) -> np.ndarray:
        """Scale image by a given factor.

        Parameters
        ----------
        image : np.ndarray
            Input image.
        factor : float
            Scale factor (>1 enlarges, <1 shrinks).
        method : str | None
            Override interpolation method.

        Returns
        -------
        scaled : np.ndarray
            Scaled image.
        """
        h, w = image.shape[:2]
        new_h, new_w = int(round(h * factor)), int(round(w * factor))
        return self.resize(image, (new_h, new_w), method)

    def rotate(self, image: np.ndarray, angle: float,
               method: str | None = None) -> np.ndarray:
        """Rotate image by angle (degrees) around its center.

        Parameters
        ----------
        image : np.ndarray
            Input image.
        angle : float
            Rotation angle in degrees (counter-clockwise).
        method : str | None
            Override interpolation method.

        Returns
        -------
        rotated : np.ndarray
            Rotated image.
        """
        method = method or self.method
        image = np.asarray(image, dtype=np.float64)
        if image.ndim == 2:
            image = image[:, :, None]
        h_in, w_in, c = image.shape

        theta = np.radians(angle)
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        corners = np.array([[-0.5, -0.5], [w_in - 0.5, -0.5],
                            [w_in - 0.5, h_in - 0.5], [-0.5, h_in - 0.5]])
        rot_corners = corners @ np.array([[cos_t, -sin_t], [sin_t, cos_t]]).T
        min_x, min_y = rot_corners.min(axis=0)
        max_x, max_y = rot_corners.max(axis=0)
        w_out, h_out = int(np.ceil(max_x - min_x)), int(np.ceil(max_y - min_y))
        tx, ty = -min_x, -min_y
        inv_rot = np.array([[cos_t, sin_t], [-sin_t, cos_t]])

        yy, xx = np.mgrid[:h_out, :w_out]
        src = (np.stack([xx, yy], axis=-1).astype(np.float64) - [tx, ty]) @ inv_rot.T + [0.5, 0.5]
        sx, sy = src[:, :, 0], src[:, :, 1]

        output = np.zeros((h_out, w_out, c), dtype=np.float64)
        for ch in range(c):
            output[:, :, ch] = self._get_pixel(image[:, :, ch], sy, sx, method)
        return output.squeeze()

    def _get_pixel(self, channel: np.ndarray, y: np.ndarray, x: np.ndarray,
                   method: str) -> np.ndarray:
        """Sample pixel values at floating-point coordinates.

        Parameters
        ----------
        channel : np.ndarray
            Single-channel image.
        y, x : np.ndarray
            Float coordinates of shape (H_out, W_out).
        method : str
            Interpolation method.

        Returns
        -------
        values : np.ndarray
            Interpolated values.
        """
        if method == "nearest":
            return self._nearest(channel, y, x)
        elif method == "bilinear":
            return self._bilinear(channel, y, x)
        elif method == "bicubic":
            return self._bicubic(channel, y, x)
        elif method == "lanczos":
            return self._lanczos(channel, y, x)
        raise ValueError(f"Unknown method: {method}")

    @staticmethod
    def _clip(y: np.ndarray, x: np.ndarray, h: int, w: int
              ) -> tuple[np.ndarray, np.ndarray]:
        y = np.clip(y, 0, h - 1)
        x = np.clip(x, 0, w - 1)
        return y, x

    @staticmethod
    def _nearest(channel: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
        h, w = channel.shape
        yi = np.clip(np.round(y).astype(np.int32), 0, h - 1)
        xi = np.clip(np.round(x).astype(np.int32), 0, w - 1)
        return channel[yi, xi]

    @staticmethod
    def _bilinear(channel: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
        h, w = channel.shape
        y0 = np.clip(np.floor(y).astype(np.int32), 0, h - 2)
        x0 = np.clip(np.floor(x).astype(np.int32), 0, w - 2)
        y1, x1 = y0 + 1, x0 + 1
        wy = y - y0.astype(np.float64)
        wx = x - x0.astype(np.float64)
        c00, c10 = channel[y0, x0], channel[y1, x0]
        c01, c11 = channel[y0, x1], channel[y1, x1]
        top = c00 + (c01 - c00) * wx
        bot = c10 + (c11 - c10) * wx
        return top + (bot - top) * wy

    @staticmethod
    def _bicubic(channel: np.ndarray, y: np.ndarray, x: np.ndarray,
                 alpha: float = -0.5) -> np.ndarray:
        h, w = channel.shape
        yi = np.clip(np.floor(y).astype(np.int32), 1, h - 3)
        xi = np.clip(np.floor(x).astype(np.int32), 1, w - 3)
        fy = y - yi.astype(np.float64)
        fx = x - xi.astype(np.float64)

        def cubic_kernel(t: np.ndarray) -> np.ndarray:
            t = np.abs(t)
            a = alpha
            b1 = ((a + 2) * t - (a + 3)) * t * t + 1
            b2 = ((a * t - 5 * a) * t + 8 * a) * t - 4 * a
            b1 = np.where(t < 1, b1, 0.0)
            b2 = np.where((t >= 1) & (t < 2), b2, 0.0)
            return b1 + b2

        out = np.zeros_like(y, dtype=np.float64)
        for dy in range(-1, 3):
            wy = cubic_kernel(fy - dy)
            for dx in range(-1, 3):
                wx = cubic_kernel(fx - dx)
                out += wy * wx * channel[
                    np.clip(yi + dy, 0, h - 1),
                    np.clip(xi + dx, 0, w - 1),
                ]
        return out

    @staticmethod
    def _lanczos(channel: np.ndarray, y: np.ndarray, x: np.ndarray,
                 a: int = 3) -> np.ndarray:
        h, w = channel.shape
        yi = np.clip(np.floor(y).astype(np.int32), 0, h - 1)
        xi = np.clip(np.floor(x).astype(np.int32), 0, w - 1)
        fy = y - yi.astype(np.float64)
        fx = x - xi.astype(np.float64)

        def lanczos_kernel(t: np.ndarray) -> np.ndarray:
            tiny = 1e-10
            t = np.abs(t)
            result = np.where(np.abs(t) < tiny, 1.0,
                              a * np.sin(np.pi * t) * np.sin(np.pi * t / a) / (np.pi ** 2 * t ** 2))
            return np.where(t >= a, 0.0, result)

        out = np.zeros_like(y, dtype=np.float64)
        for dy in range(-a + 1, a):
            wy = lanczos_kernel(fy - dy)
            for dx in range(-a + 1, a):
                wx = lanczos_kernel(fx - dx)
                out += wy * wx * channel[
                    np.clip(yi + dy, 0, h - 1),
                    np.clip(xi + dx, 0, w - 1),
                ]
        norm = np.zeros_like(y, dtype=np.float64)
        for dy in range(-a + 1, a):
            wy = lanczos_kernel(fy - dy)
            for dx in range(-a + 1, a):
                wx = lanczos_kernel(fx - dx)
                norm += wy * wx
        norm = np.where(np.abs(norm) < 1e-10, 1.0, norm)
        return out / norm
