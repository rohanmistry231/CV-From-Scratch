import numpy as np


class Watershed:
    """Watershed segmentation by flooding from markers.

    Segments an image into regions by treating the gradient magnitude
    as a topographic surface and flooding from local minima or
    user-supplied markers.
    """

    def __init__(self) -> None:
        self.labels_: np.ndarray | None = None

    def segment(self, image: np.ndarray, markers: np.ndarray | None = None) -> np.ndarray:
        """Perform watershed segmentation.

        Parameters
        ----------
        image : np.ndarray
            Grayscale input image of shape (H, W).
        markers : np.ndarray | None
            Marker array of shape (H, W) with unique int per region
            (background=0). If None, local minima of the gradient
            magnitude are used as seeds.

        Returns
        -------
        labels : np.ndarray
            Labeled image of same shape, each region a unique int.
        """
        image = np.asarray(image, dtype=np.float64)
        if image.ndim != 2:
            raise ValueError(f"Expected 2D image, got shape {image.shape}")

        grad = self._gradient_magnitude(image)

        if markers is None:
            markers = self._local_minima(grad)

        labels = self._flood(grad, markers)
        self.labels_ = labels
        return labels

    @staticmethod
    def distance_transform(binary: np.ndarray) -> np.ndarray:
        """Compute Euclidean distance to the nearest zero pixel.

        Parameters
        ----------
        binary : np.ndarray
            Binary image (uint8), nonzero = foreground.

        Returns
        -------
        dist : np.ndarray
            Distance map (float64).
        """
        binary = (binary > 0).astype(np.float64)
        h, w = binary.shape
        dist = np.full((h, w), np.inf, dtype=np.float64)
        q = np.argwhere(binary == 0)
        if q.shape[0] == 0:
            return np.ones((h, w), dtype=np.float64) * max(h, w)
        y, x = q[:, 0:1], q[:, 1:2]
        yy, xx = np.ogrid[:h, :w]
        dist = np.min(np.sqrt((yy.ravel()[:, None] - y.T) ** 2 + (xx.ravel()[:, None] - x.T) ** 2), axis=1)
        return dist.astype(np.float64)

    @staticmethod
    def _gradient_magnitude(image: np.ndarray) -> np.ndarray:
        gy, gx = np.gradient(image)
        return np.sqrt(gx ** 2 + gy ** 2)

    @staticmethod
    def _local_minima(grad: np.ndarray) -> np.ndarray:
        h, w = grad.shape
        markers = np.zeros((h, w), dtype=np.int32)
        label = 1
        for i in range(1, h - 1):
            for j in range(1, w - 1):
                patch = grad[i - 1:i + 2, j - 1:j + 2]
                if grad[i, j] == patch.min() and grad[i, j] < patch.mean() * 0.5:
                    markers[i, j] = label
                    label += 1
        return markers

    @staticmethod
    def _flood(grad: np.ndarray, markers: np.ndarray) -> np.ndarray:
        h, w = grad.shape
        labels = markers.copy().astype(np.int32)
        flat = grad.ravel()
        order = np.argsort(flat)
        for idx in order:
            i, j = divmod(idx, w)
            if labels[i, j] != 0:
                continue
            neighbor_labels = set()
            for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                ni, nj = i + di, j + dj
                if 0 <= ni < h and 0 <= nj < w and labels[ni, nj] != 0:
                    neighbor_labels.add(labels[ni, nj])
            if len(neighbor_labels) == 1:
                labels[i, j] = neighbor_labels.pop()
            elif len(neighbor_labels) > 1:
                labels[i, j] = min(neighbor_labels)
        return labels
