import numpy as np


class SIFTDescriptor:
    """Simplified SIFT descriptor (descriptor computation only, no keypoint detection).

    Parameters
    ----------
    num_bins : int, optional
        Number of orientation bins per cell, by default 8.
    cell_size : int, optional
        Size of each cell in pixels, by default 4.
    num_cells : int, optional
        Number of cells per dimension (total cells = num_cells²), by default 4.
    """

    def __init__(self, num_bins: int = 8, cell_size: int = 4, num_cells: int = 4):
        self.num_bins = num_bins
        self.cell_size = cell_size
        self.num_cells = num_cells
        self.descriptor_size = num_cells * num_cells * num_bins

    def compute(self, image: np.ndarray, keypoints: list) -> np.ndarray:
        """Compute SIFT descriptors for given keypoints.

        Parameters
        ----------
        image : np.ndarray
            Input grayscale image of shape (H, W).
        keypoints : list of tuple
            List of (y, x, sigma, orientation) for each keypoint.

        Returns
        -------
        np.ndarray
            Descriptors array of shape (n_keypoints, descriptor_size).
        """
        image = image.astype(np.float64)
        if image.ndim == 3:
            image = np.mean(image, axis=2)

        descriptors = []
        for kp in keypoints:
            if len(kp) == 2:
                y, x = kp
                sigma = 1.0
                orientation = 0.0
            elif len(kp) == 3:
                y, x, sigma = kp
                orientation = 0.0
            else:
                y, x, sigma, orientation = kp

            orientation = self._assign_orientation(image, y, x, sigma)
            desc = self._compute_descriptor(image, y, x, sigma, orientation)
            descriptors.append(desc)

        return np.array(descriptors)

    def _compute_descriptor(self, image: np.ndarray, y: int, x: int,
                            sigma: float, orientation: float) -> np.ndarray:
        """Compute 128-dim descriptor for a single keypoint.

        Parameters
        ----------
        image : np.ndarray
            Input image.
        y : int
            Keypoint row.
        x : int
            Keypoint column.
        sigma : float
            Keypoint scale.
        orientation : float
            Keypoint orientation in radians.

        Returns
        -------
        np.ndarray
            Normalized 128-dimensional descriptor.
        """
        h, w = image.shape
        window_radius = int(self.cell_size * self.num_cells * sigma * 0.5)

        y0 = max(0, y - window_radius)
        y1 = min(h, y + window_radius + 1)
        x0 = max(0, x - window_radius)
        x1 = min(w, x + window_radius + 1)

        patch = image[y0:y1, x0:x1].copy()
        if patch.size == 0:
            return np.zeros(self.descriptor_size)

        sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
        sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)

        grad_x = self._convolve(patch, sobel_x)
        grad_y = self._convolve(patch, sobel_y)

        magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-6)
        angle = np.arctan2(grad_y, grad_x)

        angle = angle - orientation
        angle = np.mod(angle, 2 * np.pi)

        bin_width = 2 * np.pi / self.num_bins
        cell_px = self.cell_size * sigma

        descriptor = np.zeros(self.descriptor_size)

        ph, pw = patch.shape
        gaussian_weight = self._make_gaussian(ph, pw, window_radius * 0.5)

        for py in range(ph):
            for px in range(pw):
                mag = magnitude[py, px] * gaussian_weight[py, px]

                rel_y = py - ph / 2.0
                rel_x = px - pw / 2.0

                rot_y = rel_y * np.cos(orientation) - rel_x * np.sin(orientation)
                rot_x = rel_y * np.sin(orientation) + rel_x * np.cos(orientation)

                cell_y = rot_y / cell_px + self.num_cells / 2.0 - 0.5
                cell_x = rot_x / cell_px + self.num_cells / 2.0 - 0.5

                if cell_y < -1 or cell_y >= self.num_cells or \
                   cell_x < -1 or cell_x >= self.num_cells:
                    continue

                bin_idx = int(angle[py, px] / bin_width) % self.num_bins

                for cy in range(max(0, int(cell_y)), min(self.num_cells, int(cell_y) + 2)):
                    for cx in range(max(0, int(cell_x)), min(self.num_cells, int(cell_x) + 2)):
                        wy = 1.0 - abs(cell_y - cy)
                        wx = 1.0 - abs(cell_x - cx)
                        if wy <= 0 or wx <= 0:
                            continue
                        idx = (cy * self.num_cells + cx) * self.num_bins + bin_idx
                        descriptor[idx] += mag * wy * wx

        norm = np.sqrt(np.sum(descriptor ** 2) + 1e-6)
        if norm > 0:
            descriptor = descriptor / norm
        descriptor = np.clip(descriptor, 0, 0.2)
        norm = np.sqrt(np.sum(descriptor ** 2) + 1e-6)
        if norm > 0:
            descriptor = descriptor / norm

        return descriptor

    def _assign_orientation(self, image: np.ndarray, y: int, x: int,
                            sigma: float) -> float:
        """Assign dominant orientation to a keypoint.

        Parameters
        ----------
        image : np.ndarray
            Input image.
        y : int
            Keypoint row.
        x : int
            Keypoint column.
        sigma : float
            Keypoint scale.

        Returns
        -------
        float
            Dominant orientation in radians.
        """
        h, w = image.shape
        radius = int(3 * sigma)
        y0 = max(0, y - radius)
        y1 = min(h, y + radius + 1)
        x0 = max(0, x - radius)
        x1 = min(w, x + radius + 1)

        patch = image[y0:y1, x0:x1].astype(np.float64)
        if patch.size < 9:
            return 0.0

        sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
        sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)

        grad_x = self._convolve(patch, sobel_x)
        grad_y = self._convolve(patch, sobel_y)

        magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-6)
        angle = np.arctan2(grad_y, grad_x)
        angle = np.mod(angle, 2 * np.pi)

        bins = 36
        hist = np.zeros(bins)
        bin_width = 2 * np.pi / bins

        ph, pw = patch.shape
        g_weights = self._make_gaussian(ph, pw, radius * 0.5)

        for py in range(ph):
            for px in range(pw):
                mag = magnitude[py, px] * g_weights[py, px]
                bin_idx = int(angle[py, px] / bin_width) % bins
                hist[bin_idx] += mag

        max_bin = int(np.argmax(hist))
        orientation = max_bin * bin_width + bin_width / 2
        return orientation

    def _make_gaussian(self, h: int, w: int, sigma: float) -> np.ndarray:
        """Create 2D Gaussian weight matrix.

        Parameters
        ----------
        h : int
            Height.
        w : int
            Width.
        sigma : float
            Standard deviation.

        Returns
        -------
        np.ndarray
            Gaussian weights of shape (h, w).
        """
        cy, cx = h / 2.0, w / 2.0
        yy, xx = np.ogrid[:h, :w]
        weights = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sigma ** 2))
        return weights

    def _convolve(self, image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        """Perform 2D convolution with zero padding.

        Parameters
        ----------
        image : np.ndarray
            Input image of shape (H, W).
        kernel : np.ndarray
            Convolution kernel of shape (K, K).

        Returns
        -------
        np.ndarray
            Convolved image of shape (H, W).
        """
        h, w = image.shape
        kh, kw = kernel.shape
        pad_h = kh // 2
        pad_w = kw // 2

        padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')
        output = np.zeros_like(image)

        for y in range(h):
            for x in range(w):
                output[y, x] = np.sum(padded[y:y + kh, x:x + kw] * kernel)

        return output
