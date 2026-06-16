import numpy as np

class BRIEFDescriptor:
    """Binary Robust Independent Elementary Features descriptor.

    Parameters
    ----------
    n_bits : int
        Number of binary tests (descriptor length).
    patch_size : int
        Size of the patch (must be odd) from which test pairs are sampled.

    Attributes
    ----------
    test_offsets : np.ndarray
        Array of shape (n_bits, 4) with (dy1, dx1, dy2, dx2) offsets.
    half_patch : int
        Half the patch size, used for boundary checks.
    """

    def __init__(self, n_bits: int = 256, patch_size: int = 45):
        self.n_bits = n_bits
        self.patch_size = patch_size
        self.half_patch = patch_size // 2
        rng = np.random.RandomState(42)
        sigma = patch_size / 5.0
        offsets = rng.normal(0, sigma, size=(n_bits, 4)).astype(np.int32)
        offsets = np.clip(offsets, -self.half_patch, self.half_patch)
        self.test_offsets = offsets

    def _gaussian_blur(self, image: np.ndarray, sigma: float = 2.0) -> np.ndarray:
        """Apply Gaussian smoothing via separable convolution."""
        size = int(2 * np.ceil(3 * sigma) + 1)
        ax = np.linspace(-(size // 2), size // 2, size)
        kernel_1d = np.exp(-0.5 * (ax / sigma) ** 2)
        kernel_1d /= kernel_1d.sum()
        blurred = np.apply_along_axis(lambda x: np.convolve(x, kernel_1d, mode="same"), axis=1, arr=image)
        blurred = np.apply_along_axis(lambda x: np.convolve(x, kernel_1d, mode="same"), axis=0, arr=blurred)
        return blurred

    def compute(self, image: np.ndarray, keypoints: list) -> np.ndarray:
        """Compute BRIEF descriptors for given keypoints.

        Parameters
        ----------
        image : np.ndarray
            Input grayscale image (H, W).
        keypoints : list of (y, x)
            Keypoint positions.

        Returns
        -------
        descriptors : np.ndarray
            Binary descriptor array of shape (len(keypoints), n_bits) with 0/1 values.
        """
        blurred = self._gaussian_blur(image, sigma=2.0)
        H, W = blurred.shape
        descriptors = np.zeros((len(keypoints), self.n_bits), dtype=np.uint8)

        for i, (y, x) in enumerate(keypoints):
            y, x = int(round(y)), int(round(x))
            for j in range(self.n_bits):
                dy1, dx1, dy2, dx2 = self.test_offsets[j]
                y1, x1 = y + dy1, x + dx1
                y2, x2 = y + dy2, x + dx2
                in_bounds1 = (0 <= y1 < H) and (0 <= x1 < W)
                in_bounds2 = (0 <= y2 < H) and (0 <= x2 < W)
                val1 = blurred[y1, x1] if in_bounds1 else 0
                val2 = blurred[y2, x2] if in_bounds2 else 0
                descriptors[i, j] = 1 if val1 < val2 else 0

        return descriptors

    @staticmethod
    def hamming_distance(desc1: np.ndarray, desc2: np.ndarray) -> int:
        """Compute Hamming distance between two binary descriptors.

        Parameters
        ----------
        desc1, desc2 : np.ndarray
            1-D binary arrays of the same length.

        Returns
        -------
        distance : int
            Number of differing bits.
        """
        return int(np.sum(desc1 != desc2))

    def match(self, desc1: np.ndarray, desc2: np.ndarray) -> list:
        """Brute-force matching between two sets of descriptors.

        For each descriptor in desc1, finds the nearest neighbour in desc2
        (minimum Hamming distance).

        Parameters
        ----------
        desc1 : np.ndarray
            Descriptors from the first image, shape (M, n_bits).
        desc2 : np.ndarray
            Descriptors from the second image, shape (N, n_bits).

        Returns
        -------
        matches : list of (idx1, idx2, distance)
            Matches sorted by distance (ascending).
        """
        matches = []
        for i in range(desc1.shape[0]):
            best_idx, best_dist = -1, self.n_bits + 1
            for j in range(desc2.shape[0]):
                dist = self.hamming_distance(desc1[i], desc2[j])
                if dist < best_dist:
                    best_dist = dist
                    best_idx = j
            if best_idx != -1:
                matches.append((i, best_idx, best_dist))
        matches.sort(key=lambda m: m[2])
        return matches
