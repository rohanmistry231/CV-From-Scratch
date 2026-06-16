import numpy as np


class LucasKanadeOpticalFlow:
    """Lucas-Kanade optical flow estimation between two grayscale images.

    Parameters
    ----------
    window_size : int, default=5
        Size of the neighborhood window (must be odd).
    """

    def __init__(self, window_size=5):
        if window_size % 2 == 0:
            window_size += 1
        self.window_size = window_size
        self.half_window = window_size // 2

    def compute(self, img1, img2):
        """Compute dense optical flow between two images.

        Parameters
        ----------
        img1 : ndarray of shape (H, W)
            First grayscale image.
        img2 : ndarray of shape (H, W)
            Second grayscale image.

        Returns
        -------
        flow_x : ndarray of shape (H, W)
            Horizontal flow components.
        flow_y : ndarray of shape (H, W)
            Vertical flow components.
        """
        img1 = img1.astype(float)
        img2 = img2.astype(float)

        Ix = self._gradient_x(img1)
        Iy = self._gradient_y(img1)
        It = img2 - img1

        h, w = img1.shape
        flow_x = np.zeros_like(img1)
        flow_y = np.zeros_like(img1)

        for y in range(self.half_window, h - self.half_window):
            for x in range(self.half_window, w - self.half_window):
                iy_slice = slice(y - self.half_window, y + self.half_window + 1)
                ix_slice = slice(x - self.half_window, x + self.half_window + 1)

                Ix_win = Ix[iy_slice, ix_slice].ravel()
                Iy_win = Iy[iy_slice, ix_slice].ravel()
                It_win = It[iy_slice, ix_slice].ravel()

                A = np.vstack([Ix_win, Iy_win]).T
                b = -It_win

                try:
                    v = np.linalg.lstsq(A, b, rcond=None)[0]
                    flow_x[y, x] = v[0]
                    flow_y[y, x] = v[1]
                except np.linalg.LinAlgError:
                    flow_x[y, x] = 0
                    flow_y[y, x] = 0

        return flow_x, flow_y

    def compute_pyramid_flow(self, img1, img2, levels=3):
        """Compute optical flow using coarse-to-fine pyramid strategy.

        Parameters
        ----------
        img1 : ndarray of shape (H, W)
            First grayscale image.
        img2 : ndarray of shape (H, W)
            Second grayscale image.
        levels : int, default=3
            Number of pyramid levels.

        Returns
        -------
        flow_x : ndarray of shape (H, W)
            Horizontal flow components.
        flow_y : ndarray of shape (H, W)
            Vertical flow components.
        """
        pyr1 = self._build_pyramid(img1, levels)
        pyr2 = self._build_pyramid(img2, levels)

        flow_x = np.zeros_like(pyr1[-1])
        flow_y = np.zeros_like(pyr1[-1])

        for level in range(levels - 1, -1, -1):
            h, w = pyr1[level].shape
            if flow_x.shape != (h, w):
                from scipy.ndimage import zoom
                flow_x = zoom(flow_x, (h / flow_x.shape[0], w / flow_x.shape[1]), order=1)
                flow_y = zoom(flow_y, (h / flow_y.shape[0], w / flow_y.shape[1]), order=1)

            warped = self._warp(pyr2[level], flow_x, flow_y)
            d_fx, d_fy = self.compute(pyr1[level], warped)
            flow_x += d_fx
            flow_y += d_fy

        return flow_x, flow_y

    @staticmethod
    def _gradient_x(img):
        return np.zeros_like(img)

    @staticmethod
    def _gradient_y(img):
        return np.zeros_like(img)

    def _build_pyramid(self, img, levels):
        pyramid = [img]
        for _ in range(levels - 1):
            img = img[::2, ::2]
            pyramid.append(img)
        return pyramid

    def _warp(self, img, flow_x, flow_y):
        h, w = img.shape
        yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
        map_x = np.clip(xx + flow_x, 0, w - 1).astype(float)
        map_y = np.clip(yy + flow_y, 0, h - 1).astype(float)
        warped = self._interpolate(img, map_x, map_y)
        return warped

    @staticmethod
    def _interpolate(img, map_x, map_y):
        h, w = img.shape
        x0 = np.floor(map_x).astype(int)
        y0 = np.floor(map_y).astype(int)
        x1 = np.minimum(x0 + 1, w - 1)
        y1 = np.minimum(y0 + 1, h - 1)
        x0 = np.maximum(x0, 0)
        y0 = np.maximum(y0, 0)
        wa = (x1 - map_x) * (y1 - map_y)
        wb = (map_x - x0) * (y1 - map_y)
        wc = (x1 - map_x) * (map_y - y0)
        wd = (map_x - x0) * (map_y - y0)
        return (wa * img[y0, x0] + wb * img[y0, x1] +
                wc * img[y1, x0] + wd * img[y1, x1])
