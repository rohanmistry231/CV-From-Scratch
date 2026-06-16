import numpy as np


class ColorConverter:
    @staticmethod
    def rgb_to_gray(img: np.ndarray) -> np.ndarray:
        if img.ndim == 2:
            return img.copy()
        weights = np.array([0.299, 0.587, 0.114])
        return np.dot(img[..., :3], weights)

    @staticmethod
    def gray_to_rgb(img: np.ndarray, channel: str = "gray") -> np.ndarray:
        h, w = img.shape[:2]
        rgb = np.zeros((h, w, 3), dtype=img.dtype)
        if channel == "red":
            rgb[..., 0] = img
        elif channel == "green":
            rgb[..., 1] = img
        elif channel == "blue":
            rgb[..., 2] = img
        else:
            rgb[..., :3] = img[..., np.newaxis]
        return rgb

    @staticmethod
    def rgb_to_hsv(img: np.ndarray) -> np.ndarray:
        img = img.astype(np.float64) / 255.0
        r, g, b = img[..., 0], img[..., 1], img[..., 2]
        maxc = np.maximum(np.maximum(r, g), b)
        minc = np.minimum(np.minimum(r, g), b)
        diff = maxc - minc

        h = np.zeros_like(maxc)
        s = np.zeros_like(maxc)
        v = maxc.copy()

        mask = diff != 0
        rc = np.zeros_like(r)
        gc = np.zeros_like(g)
        bc = np.zeros_like(b)
        rc[mask] = (maxc[mask] - r[mask]) / diff[mask]
        gc[mask] = (maxc[mask] - g[mask]) / diff[mask]
        bc[mask] = (maxc[mask] - b[mask]) / diff[mask]

        r_max = (maxc == r) & mask
        g_max = (maxc == g) & mask
        b_max = (maxc == b) & mask
        h[r_max] = bc[r_max] - gc[r_max]
        h[g_max] = 2.0 + rc[g_max] - bc[g_max]
        h[b_max] = 4.0 + gc[b_max] - rc[b_max]
        h = (h / 6.0) % 1.0
        h *= 360.0

        s = np.where(v != 0, diff / v, 0.0)

        hsv = np.stack([h, s, v], axis=-1)
        return hsv

    @staticmethod
    def hsv_to_rgb(img: np.ndarray) -> np.ndarray:
        h, s, v = img[..., 0], img[..., 1], img[..., 2]
        h = h / 360.0
        hi = (h * 6.0).astype(np.int32) % 6
        f = (h * 6.0) - np.floor(h * 6.0)
        p = v * (1.0 - s)
        q = v * (1.0 - f * s)
        t = v * (1.0 - (1.0 - f) * s)

        r = np.zeros_like(v)
        g = np.zeros_like(v)
        b = np.zeros_like(v)

        mask0 = hi == 0
        mask1 = hi == 1
        mask2 = hi == 2
        mask3 = hi == 3
        mask4 = hi == 4
        mask5 = hi == 5
        r[mask0], g[mask0], b[mask0] = v[mask0], t[mask0], p[mask0]
        r[mask1], g[mask1], b[mask1] = q[mask1], v[mask1], p[mask1]
        r[mask2], g[mask2], b[mask2] = p[mask2], v[mask2], t[mask2]
        r[mask3], g[mask3], b[mask3] = p[mask3], q[mask3], v[mask3]
        r[mask4], g[mask4], b[mask4] = t[mask4], p[mask4], v[mask4]
        r[mask5], g[mask5], b[mask5] = v[mask5], p[mask5], q[mask5]

        rgb = np.stack([r, g, b], axis=-1)
        return (rgb * 255.0).astype(np.uint8)

    @staticmethod
    def rgb_to_lab(img: np.ndarray) -> np.ndarray:
        img = img.astype(np.float64) / 255.0

        def linearize(c):
            mask = c > 0.04045
            out = np.zeros_like(c)
            out[mask] = ((c[mask] + 0.055) / 1.055) ** 2.4
            out[~mask] = c[~mask] / 12.92
            return out

        r, g, b = linearize(img[..., 0]), linearize(img[..., 1]), linearize(img[..., 2])
        x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
        y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
        z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b

        xn, yn, zn = 0.95047, 1.0, 1.08883
        x /= xn
        y /= yn
        z /= zn

        def f(t):
            mask = t > (6.0 / 29.0) ** 3
            out = np.zeros_like(t)
            out[mask] = t[mask] ** (1.0 / 3.0)
            out[~mask] = t[~mask] / (3.0 * (6.0 / 29.0) ** 2) + 4.0 / 29.0
            return out

        fx, fy, fz = f(x), f(y), f(z)
        L = 116.0 * fy - 16.0
        a = 500.0 * (fx - fy)
        b = 200.0 * (fy - fz)
        return np.stack([L, a, b], axis=-1)
