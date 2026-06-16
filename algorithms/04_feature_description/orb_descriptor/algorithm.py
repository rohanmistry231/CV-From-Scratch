import numpy as np


class ORBDescriptor:
    """Simplified educational ORB (Oriented FAST and Rotated BRIEF) descriptor.

    Detects keypoints with multi-scale FAST + Harris corner measure, computes
    orientation via intensity centroid, and describes them with steered BRIEF.

    Parameters
    ----------
    n_features : int
        Maximum number of keypoints to retain.
    scale_factor : float
        Scale factor between pyramid levels (< 1 means down-sampling).
    n_levels : int
        Number of pyramid octaves.

    Attributes
    ----------
    brief_offsets : np.ndarray
        Pre-generated 256 pixel-pair offsets for rBRIEF (31x31 patch).
    """

    def __init__(self, n_features: int = 10, scale_factor: float = 1.2, n_levels: int = 4):
        self.n_features = n_features
        self.scale_factor = scale_factor
        self.n_levels = n_levels
        rng = np.random.RandomState(42)
        half = 15
        offsets = rng.randint(-half, half + 1, size=(256, 4))
        self.brief_offsets = offsets

    def _fast_corners(self, image: np.ndarray, threshold: int = 20) -> list:
        """FAST-9 corner detection (simplified, no machine-learning segment test).

        Parameters
        ----------
        image : np.ndarray
            Grayscale image (H, W).
        threshold : int
            Intensity difference threshold.

        Returns
        -------
        corners : list of (y, x)
            Detected corner positions.
        """
        H, W = image.shape
        corners = []
        BR = 3
        offsets = [(-3, 0), (-3, 1), (-2, 2), (-1, 3), (0, 3),
                   (1, 3), (2, 2), (3, 1), (3, 0), (3, -1),
                   (2, -2), (1, -3), (0, -3), (-1, -3), (-2, -2), (-3, -1)]

        for y in range(BR, H - BR):
            for x in range(BR, W - BR):
                Ip = int(image[y, x])
                bright = 0
                dark = 0
                for dy, dx in offsets:
                    val = int(image[y + dy, x + dx])
                    if val >= Ip + threshold:
                        bright += 1
                    elif val <= Ip - threshold:
                        dark += 1
                    if bright >= 9 or dark >= 9:
                        corners.append((y, x))
                        break
        return corners

    def _harris_score(self, image: np.ndarray, y: int, x: int, k: float = 0.04) -> float:
        """Harris corner response at a single pixel."""
        half = 2
        patch = image[max(0, y - half):y + half + 1, max(0, x - half):x + half + 1]
        patch = patch.astype(np.float64)
        gy, gx = np.gradient(patch)
        Ixx = np.sum(gx * gx)
        Iyy = np.sum(gy * gy)
        Ixy = np.sum(gx * gy)
        det = Ixx * Iyy - Ixy * Ixy
        trace = Ixx + Iyy
        return det - k * trace * trace

    def _select_best(self, corners: list, image: np.ndarray, n: int) -> list:
        """Keep the top-N corners by Harris response."""
        scored = [(self._harris_score(image, y, x), y, x) for (y, x) in corners]
        scored.sort(reverse=True, key=lambda t: t[0])
        return [(y, x) for (_, y, x) in scored[:n]]

    def build_pyramid(self, image: np.ndarray) -> list:
        """Construct a scale pyramid.

        Parameters
        ----------
        image : np.ndarray
            Input grayscale image.

        Returns
        -------
        pyramid : list of np.ndarray
            List of images at decreasing resolutions.
        """
        pyramid = [image]
        for level in range(1, self.n_levels):
            scale = 1.0 / (self.scale_factor ** level)
            h, w = image.shape
            nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
            scaled = np.zeros((nh, nw), dtype=image.dtype)
            for i in range(nh):
                for j in range(nw):
                    si = min(int(i / scale), h - 1)
                    sj = min(int(j / scale), w - 1)
                    scaled[i, j] = image[si, sj]
            pyramid.append(scaled)
        return pyramid

    def compute_orientation(self, image: np.ndarray, y: int, x: int, sigma: float = 1.5) -> float:
        """Compute orientation using the intensity centroid method.

        Parameters
        ----------
        image : np.ndarray
            Grayscale image.
        y, x : int
            Keypoint coordinates.
        sigma : float
            Not used directly; kept for interface compatibility.

        Returns
        -------
        angle : float
            Dominant orientation in radians.
        """
        radius = 6
        m10, m01, m00 = 0.0, 0.0, 0.0
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                yi = y + dy
                xi = x + dx
                if 0 <= yi < image.shape[0] and 0 <= xi < image.shape[1]:
                    val = float(image[yi, xi])
                    m00 += val
                    m10 += dx * val
                    m01 += dy * val
        if m00 == 0:
            return 0.0
        cx = m10 / m00
        cy = m01 / m00
        return np.arctan2(cy, cx)

    def detect_and_compute(self, image: np.ndarray) -> tuple:
        """Detect keypoints and compute rBRIEF descriptors.

        Parameters
        ----------
        image : np.ndarray
            Input grayscale image (H, W).

        Returns
        -------
        keypoints : list of (y, x, scale, angle)
            Detected keypoints with scale and orientation.
        descriptors : np.ndarray
            Binary descriptor array of shape (N, 256) with 0/1 values.
        """
        pyramid = self.build_pyramid(image)
        all_kp = []

        for level, img in enumerate(pyramid):
            scale = 1.0 / (self.scale_factor ** level)
            corners = self._fast_corners(img, threshold=20)
            if not corners:
                continue
            best = self._select_best(corners, img, max(1, self.n_features // self.n_levels))
            for y, x in best:
                angle = self.compute_orientation(img, y, x)
                all_kp.append((y, x, scale, angle))

        all_kp.sort(key=lambda kp: kp[0])
        all_kp = all_kp[:self.n_features]

        if not all_kp:
            return [], np.zeros((0, 256), dtype=np.uint8)

        descriptors = np.zeros((len(all_kp), 256), dtype=np.uint8)
        H, W = image.shape

        for i, (y, x, scale, angle) in enumerate(all_kp):
            y_int, x_int = int(round(y)), int(round(x))
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            for j in range(256):
                dy1, dx1, dy2, dx2 = self.brief_offsets[j]
                ry1 = int(round(dy1 * cos_a - dx1 * sin_a))
                rx1 = int(round(dy1 * sin_a + dx1 * cos_a))
                ry2 = int(round(dy2 * cos_a - dx2 * sin_a))
                rx2 = int(round(dy2 * sin_a + dx2 * cos_a))
                y1 = y_int + ry1
                x1 = x_int + rx1
                y2 = y_int + ry2
                x2 = x_int + rx2
                v1 = image[y1, x1] if (0 <= y1 < H and 0 <= x1 < W) else 0
                v2 = image[y2, x2] if (0 <= y2 < H and 0 <= x2 < W) else 0
                descriptors[i, j] = 1 if v1 < v2 else 0

        return all_kp, descriptors
