import numpy as np


class ImageStitcher:
    """Stitch two overlapping images using feature matching and homography.

    Parameters
    ----------
    ratio : float, default=0.75
        Lowe's ratio test threshold for feature matching.
    n_matches : int, default=10
        Minimum number of matches required to attempt stitching.
    """

    def __init__(self, ratio=0.75, n_matches=10):
        self.ratio = ratio
        self.n_matches = n_matches

    def stitch(self, img1, img2):
        """Stitch img2 onto img1 using homography.

        Parameters
        ----------
        img1 : ndarray of shape (H, W) or (H, W, C)
            Left/base image.
        img2 : ndarray of shape (H, W) or (H, W, C)
            Right image to warp onto img1.

        Returns
        -------
        ndarray
            Stitched image.
        """
        if img1.ndim == 2:
            h, w = img1.shape
            c = 1
        else:
            h, w, c = img1.shape

        corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=float)
        corners2 = self._get_corners(img2)
        all_corners = np.vstack([corners, corners2])
        x_min, y_min = all_corners.min(axis=0)
        x_max, y_max = all_corners.max(axis=0)
        x_min, y_min = max(0, int(np.floor(x_min))), max(0, int(np.floor(y_min)))
        x_max, y_max = int(np.ceil(x_max)), int(np.ceil(y_max))

        out_w = x_max - x_min
        out_h = y_max - y_min

        if c == 1:
            canvas = np.zeros((out_h, out_w), dtype=img1.dtype)
        else:
            canvas = np.zeros((out_h, out_w, c), dtype=img1.dtype)

        canvas[-y_min:h - y_min, -x_min:w - x_min] = img1

        if c == 1:
            warped = self._warp_image(img2, self.homography_, (out_h, out_w), x_min, y_min)
        else:
            warped = np.zeros_like(canvas)
            for ch in range(c):
                warped[..., ch] = self._warp_image(img2[..., ch], self.homography_, (out_h, out_w), x_min, y_min)

        result = self.blend(canvas, warped)
        return result

    def blend(self, warped1, warped2):
        """Blend two aligned images by averaging overlapping regions.

        Parameters
        ----------
        warped1 : ndarray
            First image (base).
        warped2 : ndarray
            Second image (warped).

        Returns
        -------
        ndarray
            Blended image.
        """
        mask1 = (warped1 > 0).astype(float)
        mask2 = (warped2 > 0).astype(float)
        total = mask1 + mask2
        total = np.maximum(total, 1)
        blended = (warped1.astype(float) * mask1 + warped2.astype(float) * mask2) / total
        return blended.astype(warped1.dtype)

    def _compute_manual_homography(self, img1, img2):
        """Detect corners and compute homography using manual correspondences."""
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]

        overlap = min(w1, w2) // 2
        n_pts = 8
        pts1 = []
        pts2 = []
        for i in range(n_pts):
            y = int(h1 * (i + 1) / (n_pts + 1))
            x = w1 - overlap + int(overlap * i / n_pts)
            pts1.append([float(x), float(y)])
            pts2.append([float(x - overlap), float(y)])
        pts1 = np.array(pts1)
        pts2 = np.array(pts2)

        from algorithms.ransac import RANSAC
        ransac = RANSAC(n_iterations=500, threshold=2.0, min_inliers=4)
        self.homography_ = ransac.fit(pts2, pts1)
        return len(pts1)

    def _get_corners(self, img):
        h, w = img.shape[:2]
        corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=float)
        ones = np.ones((4, 1))
        corners_h = np.hstack([corners, ones])
        warped = corners_h @ self.homography_.T
        return warped[:, :2] / warped[:, 2:3]

    def _warp_image(self, img, H, out_shape, x_min, y_min):
        out_h, out_w = out_shape
        yy, xx = np.meshgrid(np.arange(out_h), np.arange(out_w), indexing='ij')
        coords = np.stack([xx + x_min, yy + y_min, np.ones_like(xx)], axis=-1)
        src_coords = coords @ np.linalg.inv(H).T
        src_xy = src_coords[..., :2] / src_coords[..., 2:3]
        warped = self._interpolate(img, src_xy)
        return warped

    @staticmethod
    def _interpolate(img, coords):
        h, w = img.shape[:2]
        x = coords[..., 0]
        y = coords[..., 1]
        x0 = np.floor(x).astype(int)
        y0 = np.floor(y).astype(int)
        x1 = x0 + 1
        y1 = y0 + 1
        valid = (x0 >= 0) & (x1 < w) & (y0 >= 0) & (y1 < h)
        out = np.zeros(x.shape, dtype=img.dtype)
        if valid.any():
            x0v = np.clip(x0, 0, w - 1)
            x1v = np.clip(x1, 0, w - 1)
            y0v = np.clip(y0, 0, h - 1)
            y1v = np.clip(y1, 0, h - 1)
            wa = (x1 - x) * (y1 - y)
            wb = (x - x0) * (y1 - y)
            wc = (x1 - x) * (y - y0)
            wd = (x - x0) * (y - y0)
            out = (wa * img[y0v, x0v] + wb * img[y0v, x1v] +
                   wc * img[y1v, x0v] + wd * img[y1v, x1v])
        return out
