import numpy as np


class AffineTransform:
    """2D affine transformations with bilinear interpolation.

    Supports rotation, scaling, translation, shearing, and arbitrary
    2x3 affine matrices.
    """

    def __init__(self, matrix: np.ndarray | None = None) -> None:
        self.matrix = matrix

    def rotate(self, image: np.ndarray, angle: float, center: tuple[float, float] | None = None) -> np.ndarray:
        """Rotate image by a given angle (degrees).

        Parameters
        ----------
        image : np.ndarray
            Input image of shape (H, W) or (H, W, C).
        angle : float
            Rotation angle in degrees (counter-clockwise).
        center : tuple[float, float] | None
            Rotation center (x, y). Defaults to image center.

        Returns
        -------
        rotated : np.ndarray
            Rotated image.
        """
        h, w = image.shape[:2]
        if center is None:
            cx, cy = w / 2.0, h / 2.0
        else:
            cx, cy = center
        mat = self.get_rotation_matrix(angle, cx, cy)
        return self.transform(image, mat)

    def scale(self, image: np.ndarray, sx: float, sy: float) -> np.ndarray:
        """Scale image by factors (sx, sy).

        Parameters
        ----------
        image : np.ndarray
            Input image.
        sx : float
            Scale factor along x.
        sy : float
            Scale factor along y.

        Returns
        -------
        scaled : np.ndarray
            Scaled image.
        """
        mat = self.get_scale_matrix(sx, sy)
        h, w = image.shape[:2]
        new_h, new_w = int(round(h * sy)), int(round(w * sx))
        return self.transform(image, mat, output_shape=(new_h, new_w))

    def translate(self, image: np.ndarray, tx: float, ty: float) -> np.ndarray:
        """Translate image by (tx, ty) pixels.

        Parameters
        ----------
        image : np.ndarray
            Input image.
        tx : float
            Translation in x.
        ty : float
            Translation in y.

        Returns
        -------
        translated : np.ndarray
            Translated image.
        """
        mat = self.get_translation_matrix(tx, ty)
        return self.transform(image, mat)

    def shear(self, image: np.ndarray, shx: float, shy: float) -> np.ndarray:
        """Shear image by factors (shx, shy).

        Parameters
        ----------
        image : np.ndarray
            Input image.
        shx : float
            Shear factor along x.
        shy : float
            Shear factor along y.

        Returns
        -------
        sheared : np.ndarray
            Sheared image.
        """
        mat = self.get_shear_matrix(shx, shy)
        return self.transform(image, mat)

    def transform(self, image: np.ndarray, matrix: np.ndarray, output_shape: tuple[int, int] | None = None) -> np.ndarray:
        """Apply an affine transformation with bilinear interpolation.

        Parameters
        ----------
        image : np.ndarray
            Input image of shape (H, W) or (H, W, C).
        matrix : np.ndarray
            2x3 affine transformation matrix.
        output_shape : tuple[int, int] | None
            Output image size (H, W). Defaults to input size.

        Returns
        -------
        output : np.ndarray
            Transformed image.
        """
        image = np.asarray(image, dtype=np.float64)
        if image.ndim == 2:
            image = image[:, :, None]
        h_in, w_in, c = image.shape
        if output_shape is None:
            h_out, w_out = h_in, w_in
        else:
            h_out, w_out = output_shape

        mat = np.asarray(matrix, dtype=np.float64)
        if mat.shape != (2, 3):
            raise ValueError(f"Expected 2x3 matrix, got {mat.shape}")
        affine_3x3 = np.vstack([mat, [[0, 0, 1]]])
        inv = np.linalg.inv(affine_3x3)[:2]

        yy, xx = np.mgrid[:h_out, :w_out]
        ones = np.ones_like(xx)
        src = inv @ np.stack([xx, yy, ones], axis=0).reshape(3, -1)
        sx, sy = src[0].reshape(h_out, w_out), src[1].reshape(h_out, w_out)

        output = np.zeros((h_out, w_out, c), dtype=np.float64)
        for ch in range(c):
            output[:, :, ch] = self._interpolate(image[:, :, ch], sy, sx)

        return output.squeeze()

    @staticmethod
    def get_rotation_matrix(angle: float, cx: float = 0.0, cy: float = 0.0) -> np.ndarray:
        """Create a 2x3 rotation matrix around (cx, cy).

        Parameters
        ----------
        angle : float
            Angle in degrees.
        cx, cy : float
            Center of rotation.

        Returns
        -------
        mat : np.ndarray
            2x3 affine matrix.
        """
        theta = np.radians(angle)
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        return np.array([
            [cos_t, -sin_t, cx * (1 - cos_t) + cy * sin_t],
            [sin_t, cos_t, cy * (1 - cos_t) - cx * sin_t],
        ], dtype=np.float64)

    @staticmethod
    def get_scale_matrix(sx: float, sy: float) -> np.ndarray:
        """Create a 2x3 scaling matrix."""
        return np.array([[sx, 0, 0], [0, sy, 0]], dtype=np.float64)

    @staticmethod
    def get_translation_matrix(tx: float, ty: float) -> np.ndarray:
        """Create a 2x3 translation matrix."""
        return np.array([[1, 0, tx], [0, 1, ty]], dtype=np.float64)

    @staticmethod
    def get_shear_matrix(shx: float, shy: float) -> np.ndarray:
        """Create a 2x3 shearing matrix."""
        return np.array([[1, shx, 0], [shy, 1, 0]], dtype=np.float64)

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
