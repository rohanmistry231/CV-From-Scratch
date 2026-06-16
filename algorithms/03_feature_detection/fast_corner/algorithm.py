import numpy as np


class FASTCornerDetector:
    """FAST (Features from Accelerated Segment Test) corner detector.

    Parameters
    ----------
    threshold : int, optional
        Intensity difference threshold, by default 20.
    nonmax_suppression : bool, optional
        Whether to apply non-maximum suppression, by default True.
    """

    def __init__(self, threshold: int = 20, nonmax_suppression: bool = True):
        self.threshold = threshold
        self.nonmax_suppression = nonmax_suppression

    def detect(self, image: np.ndarray) -> list:
        """Detect FAST corners in a grayscale image.

        Parameters
        ----------
        image : np.ndarray
            Input grayscale image of shape (H, W).

        Returns
        -------
        list of tuple
            List of (y, x, score) for each detected corner.
        """
        image = image.astype(np.float64)
        if image.ndim == 3:
            image = np.mean(image, axis=2)

        h, w = image.shape
        corners = []

        for y in range(3, h - 3):
            for x in range(3, w - 3):
                if self._segment_test(image, y, x, self.threshold):
                    score = self._corner_score(image, y, x, self.threshold)
                    corners.append((y, x, score))

        if self.nonmax_suppression:
            corners = self._apply_nms(corners)

        corners.sort(key=lambda c: c[2], reverse=True)
        return corners

    def _segment_test(self, image: np.ndarray, y: int, x: int,
                      threshold: float) -> bool:
        """Test if pixel at (y, x) is a FAST corner using the 16-pixel circle.

        Parameters
        ----------
        image : np.ndarray
            Input grayscale image.
        y : int
            Row coordinate of center pixel.
        x : int
            Column coordinate of center pixel.
        threshold : float
            Intensity difference threshold.

        Returns
        -------
        bool
            True if the pixel is a corner.
        """
        Ip = image[y, x]

        circle = [
            (0, -3), (1, -3), (2, -2), (3, -1),
            (3, 0), (3, 1), (2, 2), (1, 3),
            (0, 3), (-1, 3), (-2, 2), (-3, 1),
            (-3, 0), (-3, -1), (-2, -2), (-1, -3)
        ]

        bright = 0
        dark = 0
        for dy, dx in circle:
            val = image[y + dy, x + dx]
            if val >= Ip + threshold:
                bright += 1
            elif val <= Ip - threshold:
                dark += 1

        n = 12
        if bright < n and dark < n:
            return False

        return self._check_contiguous(circle, image, y, x, Ip, threshold, n)

    def _check_contiguous(self, circle: list, image: np.ndarray, y: int, x: int,
                          Ip: float, threshold: float, n: int) -> bool:
        """Check if N contiguous pixels on the circle are all brighter or darker.

        Parameters
        ----------
        circle : list of tuple
            Bresenham circle offsets.
        image : np.ndarray
            Input image.
        y : int
            Center row.
        x : int
            Center column.
        Ip : float
            Center pixel intensity.
        threshold : float
            Intensity threshold.
        n : int
            Number of contiguous pixels required.

        Returns
        -------
        bool
            True if contiguous segment test passes.
        """
        vals = np.array([image[y + dy, x + dx] for dy, dx in circle], dtype=np.float64)

        bright = vals >= Ip + threshold
        dark = vals <= Ip - threshold

        def has_contiguous(mask):
            extended = np.concatenate([mask, mask[:n - 1]])
            for i in range(16):
                if np.all(extended[i:i + n]):
                    return True
            return False

        return has_contiguous(bright) or has_contiguous(dark)

    def _corner_score(self, image: np.ndarray, y: int, x: int,
                      threshold: float) -> float:
        """Compute corner score for NMS.

        Parameters
        ----------
        image : np.ndarray
            Input image.
        y : int
            Center row.
        x : int
            Center column.
        threshold : float
            Intensity threshold.

        Returns
        -------
        float
            Corner strength score.
        """
        Ip = image[y, x]

        circle = [
            (0, -3), (1, -3), (2, -2), (3, -1),
            (3, 0), (3, 1), (2, 2), (1, 3),
            (0, 3), (-1, 3), (-2, 2), (-3, 1),
            (-3, 0), (-3, -1), (-2, -2), (-1, -3)
        ]

        vals = np.array([image[y + dy, x + dx] for dy, dx in circle], dtype=np.float64)

        bright_mask = vals >= Ip + threshold
        dark_mask = vals <= Ip - threshold

        if np.any(bright_mask):
            bright_diff = vals - Ip
            bright_diff[~bright_mask] = 0
            score_b = float(np.sum(bright_diff))
        else:
            score_b = 0.0

        if np.any(dark_mask):
            dark_diff = Ip - vals
            dark_diff[~dark_mask] = 0
            score_d = float(np.sum(dark_diff))
        else:
            score_d = 0.0

        return max(score_b, score_d)

    def _apply_nms(self, corners: list) -> list:
        """Apply non-maximum suppression on detected corners.

        Parameters
        ----------
        corners : list of tuple
            List of (y, x, score).

        Returns
        -------
        list of tuple
            Filtered corners after NMS.
        """
        if not corners:
            return []

        corner_map = {}
        for y, x, s in corners:
            corner_map[(y, x)] = s

        selected = []
        for y, x, s in corners:
            keep = True
            for dy in range(-3, 4):
                for dx in range(-3, 4):
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = y + dy, x + dx
                    if (ny, nx) in corner_map and corner_map[(ny, nx)] > s:
                        keep = False
                        break
                if not keep:
                    break
            if keep:
                selected.append((y, x, s))

        return selected
