import numpy as np


class HOGDescriptor:
    """Histogram of Oriented Gradients (HOG) descriptor.

    Parameters
    ----------
    cell_size : int, optional
        Size of each cell in pixels, by default 8.
    block_size : int, optional
        Number of cells per block, by default 2.
    nbins : int, optional
        Number of orientation bins, by default 9.
    orientations : str, optional
        'unsigned' (0-180) or 'signed' (0-360), by default 'unsigned'.
    """

    def __init__(self, cell_size: int = 8, block_size: int = 2,
                 nbins: int = 9, orientations: str = 'unsigned'):
        self.cell_size = cell_size
        self.block_size = block_size
        self.nbins = nbins
        self.orientations = orientations

    def compute(self, image: np.ndarray) -> np.ndarray:
        """Compute HOG feature vector for a grayscale image.

        Parameters
        ----------
        image : np.ndarray
            Input grayscale image of shape (H, W).

        Returns
        -------
        np.ndarray
            HOG feature vector.
        """
        image = image.astype(np.float64)
        if image.ndim == 3:
            image = np.mean(image, axis=2)

        h, w = image.shape

        sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
        sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)

        grad_x = self._convolve(image, sobel_x)
        grad_y = self._convolve(image, sobel_y)

        magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-6)
        angle = np.arctan2(grad_y, grad_x)

        if self.orientations == 'unsigned':
            angle = np.mod(angle, np.pi)
            bin_width = np.pi / self.nbins
        else:
            angle = np.mod(angle, 2 * np.pi)
            bin_width = 2 * np.pi / self.nbins

        n_cells_y = h // self.cell_size
        n_cells_x = w // self.cell_size

        cell_hist = np.zeros((n_cells_y, n_cells_x, self.nbins), dtype=np.float64)

        for cy in range(n_cells_y):
            for cx in range(n_cells_x):
                y0 = cy * self.cell_size
                y1 = y0 + self.cell_size
                x0 = cx * self.cell_size
                x1 = x0 + self.cell_size

                cell_mag = magnitude[y0:y1, x0:x1]
                cell_ang = angle[y0:y1, x0:x1]

                for dy in range(self.cell_size):
                    for dx in range(self.cell_size):
                        mag = cell_mag[dy, dx]
                        ang = cell_ang[dy, dx]
                        bin_idx = int(ang / bin_width) % self.nbins
                        cell_hist[cy, cx, bin_idx] += mag

        n_blocks_y = n_cells_y - self.block_size + 1
        n_blocks_x = n_cells_x - self.block_size + 1
        if n_blocks_y <= 0 or n_blocks_x <= 0:
            raise ValueError(
                f"Image too small: need at least "
                f"{self.cell_size * (self.block_size + 1)} pixels in each dimension"
            )

        features = []
        eps = 1e-5

        for by in range(n_blocks_y):
            for bx in range(n_blocks_x):
                block = cell_hist[by:by + self.block_size,
                                  bx:bx + self.block_size, :]
                block_vec = block.flatten()
                norm = np.sqrt(np.sum(block_vec ** 2) + eps)
                block_vec = block_vec / norm
                block_vec = np.clip(block_vec, 0, 0.2)
                norm = np.sqrt(np.sum(block_vec ** 2) + eps)
                block_vec = block_vec / norm
                features.append(block_vec)

        return np.concatenate(features)

    def visualize(self, image: np.ndarray) -> np.ndarray:
        """Generate a HOG visualization image.

        Parameters
        ----------
        image : np.ndarray
            Input grayscale image of shape (H, W).

        Returns
        -------
        np.ndarray
            Visualization image with gradient orientations overlaid.
        """
        image = image.astype(np.float64)
        if image.ndim == 3:
            image = np.mean(image, axis=2)

        h, w = image.shape

        sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
        sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)

        grad_x = self._convolve(image, sobel_x)
        grad_y = self._convolve(image, sobel_y)

        magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-6)
        angle = np.arctan2(grad_y, grad_x)

        if self.orientations == 'unsigned':
            angle = np.mod(angle, np.pi)
            bin_width = np.pi / self.nbins
        else:
            angle = np.mod(angle, 2 * np.pi)
            bin_width = 2 * np.pi / self.nbins

        n_cells_y = h // self.cell_size
        n_cells_x = w // self.cell_size

        vis = np.zeros((h, w), dtype=np.float64)

        for cy in range(n_cells_y):
            for cx in range(n_cells_x):
                y0 = cy * self.cell_size
                y1 = y0 + self.cell_size
                x0 = cx * self.cell_size
                x1 = x0 + self.cell_size

                cell_mag = magnitude[y0:y1, x0:x1]
                cell_ang = angle[y0:y1, x0:x1]

                hist = np.zeros(self.nbins)
                for dy in range(self.cell_size):
                    for dx in range(self.cell_size):
                        mag = cell_mag[dy, dx]
                        ang = cell_ang[dy, dx]
                        bin_idx = int(ang / bin_width) % self.nbins
                        hist[bin_idx] += mag

                if np.max(hist) > 0:
                    hist = hist / np.max(hist)

                center_y = y0 + self.cell_size // 2
                center_x = x0 + self.cell_size // 2

                for b in range(self.nbins):
                    theta = b * bin_width + bin_width / 2
                    dy2 = int(np.sin(theta) * self.cell_size // 2 * hist[b])
                    dx2 = int(np.cos(theta) * self.cell_size // 2 * hist[b])
                    if 0 <= center_y + dy2 < h and 0 <= center_x + dx2 < w:
                        vis[center_y, center_x] += hist[b] * 0.3

        vis = vis / np.max(vis) * 255 if np.max(vis) > 0 else vis
        return vis.astype(np.uint8)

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
