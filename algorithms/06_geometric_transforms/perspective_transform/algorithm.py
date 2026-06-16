import numpy as np


class PerspectiveTransform:
    """Perspective (homography) transformation using DLT.

    Computes a 3x3 homography from point correspondences and warps
    images using inverse mapping with bilinear interpolation.
    """

    @staticmethod
    def compute_homography(src_points: np.ndarray, dst_points: np.ndarray) -> np.ndarray:
        """Compute 3x3 homography from 4+ point correspondences using DLT.

        Parameters
        ----------
        src_points : np.ndarray
            Source points of shape (N, 2).
        dst_points : np.ndarray
            Destination points of shape (N, 2).

        Returns
        -------
        H : np.ndarray
            3x3 homography matrix (normalised so H[2,2] = 1).
        """
        src = np.asarray(src_points, dtype=np.float64)
        dst = np.asarray(dst_points, dtype=np.float64)
        n = src.shape[0]
        if dst.shape[0] != n:
            raise ValueError("src_points and dst_points must have same length")
        if n < 4:
            raise ValueError(f"Need at least 4 point pairs, got {n}")

        A = []
        for i in range(n):
            x, y = src[i]
            u, v = dst[i]
            A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
            A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
        A = np.asarray(A, dtype=np.float64)

        _, _, Vt = np.linalg.svd(A)
        H = Vt[-1].reshape(3, 3)
        H /= H[2, 2]
        return H

    def warp(self, image: np.ndarray, homography: np.ndarray,
             output_shape: tuple[int, int] | None = None) -> np.ndarray:
        """Warp image using a homography with bilinear interpolation.

        Parameters
        ----------
        image : np.ndarray
            Input image of shape (H, W) or (H, W, C).
        homography : np.ndarray
            3x3 homography matrix.
        output_shape : tuple[int, int] | None
            Output size (H, W). Defaults to input size.

        Returns
        -------
        warped : np.ndarray
            Warped image.
        """
        image = np.asarray(image, dtype=np.float64)
        if image.ndim == 2:
            image = image[:, :, None]
        h_in, w_in, c = image.shape
        if output_shape is None:
            h_out, w_out = h_in, w_in
        else:
            h_out, w_out = output_shape

        H = np.asarray(homography, dtype=np.float64)
        H_inv = np.linalg.inv(H)

        yy, xx = np.mgrid[:h_out, :w_out]
        ones = np.ones_like(xx)
        src_h = H_inv @ np.stack([xx, yy, ones], axis=0).reshape(3, -1)
        src_h /= src_h[2]
        sx = src_h[0].reshape(h_out, w_out)
        sy = src_h[1].reshape(h_out, w_out)

        output = np.zeros((h_out, w_out, c), dtype=np.float64)
        for ch in range(c):
            output[:, :, ch] = self._interpolate(image[:, :, ch], sy, sx)

        return output.squeeze()

    @staticmethod
    def transform_point(point: np.ndarray, homography: np.ndarray) -> np.ndarray:
        """Transform a single 2D point by the homography.

        Parameters
        ----------
        point : np.ndarray
            Point (x, y) of shape (2,) or (N, 2).
        homography : np.ndarray
            3x3 homography matrix.

        Returns
        -------
        transformed : np.ndarray
            Transformed point(s) of same shape.
        """
        point = np.asarray(point, dtype=np.float64)
        H = np.asarray(homography, dtype=np.float64)
        if point.ndim == 1:
            p = np.array([point[0], point[1], 1.0])
            tp = H @ p
            return (tp[:2] / tp[2]).astype(np.float64)
        n = point.shape[0]
        p = np.column_stack([point, np.ones(n)])
        tp = (H @ p.T).T
        tp[:, :2] /= tp[:, 2:3]
        return tp[:, :2].astype(np.float64)

    @staticmethod
    def _interpolate(channel: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
        h, w = channel.shape
        y0 = np.floor(y).astype(np.int32)
        x0 = np.floor(x).astype(np.int32)
        y1 = y0 + 1
        x1 = x0 + 1
        y1 = np.clip(y1, 0, h - 1)
        x1 = np.clip(x1, 0, w - 1)
        y0 = np.clip(y0, 0, h - 1)
        x0 = np.clip(x0, 0, w - 1)

        wy = y - y0.astype(np.float64)
        wx = x - x0.astype(np.float64)

        c00 = channel[y0, x0]
        c10 = channel[y1, x0]
        c01 = channel[y0, x1]
        c11 = channel[y1, x1]

        top = c00 + (c01 - c00) * wx
        bot = c10 + (c11 - c10) * wx
        return top + (bot - top) * wy
