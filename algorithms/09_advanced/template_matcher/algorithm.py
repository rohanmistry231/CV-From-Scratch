import numpy as np


class TemplateMatcher:
    """Template matching using various similarity measures.

    Parameters
    ----------
    method : str, optional
        Matching method: 'sqdiff', 'ccorr', or 'ncc', by default 'ncc'.
    """

    def __init__(self, method: str = 'ncc'):
        valid = {'sqdiff', 'ccorr', 'ncc'}
        if method not in valid:
            raise ValueError(f"method must be one of {valid}, got '{method}'")
        self.method = method

    def match(self, image: np.ndarray, template: np.ndarray) -> np.ndarray:
        """Compute the correlation (or distance) map between image and template.

        Alias for match_template.

        Parameters
        ----------
        image : np.ndarray
            Input image of shape (H, W).
        template : np.ndarray
            Template patch of shape (h, w) where h <= H, w <= W.

        Returns
        -------
        np.ndarray
            Correlation/distance map of shape (H - h + 1, W - w + 1).
        """
        return self.match_template(image, template)

    def match_template(self, image: np.ndarray,
                       template: np.ndarray) -> np.ndarray:
        """Slide the template over the image and compute similarity at each position.

        Parameters
        ----------
        image : np.ndarray
            Input image of shape (H, W).
        template : np.ndarray
            Template patch of shape (h, w).

        Returns
        -------
        np.ndarray
            Response map of shape (H - h + 1, W - w + 1).
        """
        if image.ndim == 3:
            image = np.dot(image[..., :3], [0.299, 0.587, 0.114])
        if template.ndim == 3:
            template = np.dot(template[..., :3], [0.299, 0.587, 0.114])

        image = image.astype(np.float64)
        template = template.astype(np.float64)
        h, w = image.shape
        th, tw = template.shape
        result = np.zeros((h - th + 1, w - tw + 1), dtype=np.float64)

        for y in range(result.shape[0]):
            for x in range(result.shape[1]):
                patch = image[y:y + th, x:x + tw]
                result[y, x] = self._compute_similarity(patch, template)

        return result

    def _compute_similarity(self, patch: np.ndarray,
                            template: np.ndarray) -> float:
        """Compute similarity between a patch and the template.

        Parameters
        ----------
        patch : np.ndarray
            Image patch of shape (h, w).
        template : np.ndarray
            Template of shape (h, w).

        Returns
        -------
        float
            Similarity value.
        """
        if self.method == 'sqdiff':
            return -np.sum((patch - template) ** 2)
        elif self.method == 'ccorr':
            return np.sum(patch * template)
        elif self.method == 'ncc':
            p_mean = np.mean(patch)
            t_mean = np.mean(template)
            p_diff = patch - p_mean
            t_diff = template - t_mean
            num = np.sum(p_diff * t_diff)
            denom = np.sqrt(np.sum(p_diff ** 2) * np.sum(t_diff ** 2)) + 1e-10
            return num / denom
        return 0.0

    @staticmethod
    def min_max_loc(correlation_map: np.ndarray) -> tuple:
        """Find the locations and values of the global minimum and maximum.

        Parameters
        ----------
        correlation_map : np.ndarray
            Response map from match_template.

        Returns
        -------
        tuple
            (min_loc, max_loc, min_val, max_val) where each location is
            (y, x) tuple.
        """
        min_idx = np.unravel_index(np.argmin(correlation_map),
                                   correlation_map.shape)
        max_idx = np.unravel_index(np.argmax(correlation_map),
                                   correlation_map.shape)
        min_val = correlation_map[min_idx]
        max_val = correlation_map[max_idx]
        return (int(min_idx[0]), int(min_idx[1])), \
               (int(max_idx[0]), int(max_idx[1])), \
               float(min_val), float(max_val)

    def multi_scale_match(self, image: np.ndarray, template: np.ndarray,
                          scale_range: tuple = (0.5, 2.0),
                          n_scales: int = 10) -> tuple:
        """Match the template at multiple scales to handle size variation.

        Parameters
        ----------
        image : np.ndarray
            Input image of shape (H, W).
        template : np.ndarray
            Template patch of shape (h, w).
        scale_range : tuple, optional
            (min_scale, max_scale) range, by default (0.5, 2.0).
        n_scales : int, optional
            Number of scales to try, by default 10.

        Returns
        -------
        tuple
            (best_y, best_x, best_scale, best_value) where (best_y, best_x)
            is the location in the original image coordinates.
        """
        if image.ndim == 3:
            image = np.dot(image[..., :3], [0.299, 0.587, 0.114])
        image = image.astype(np.float64)

        best_val = -np.inf
        best_pos = (0, 0)
        best_scale = 1.0

        scales = np.linspace(scale_range[0], scale_range[1], n_scales)
        for s in scales:
            th = max(1, int(template.shape[0] * s))
            tw = max(1, int(template.shape[1] * s))
            if th > image.shape[0] or tw > image.shape[1]:
                continue
            resized_t = self._resize(template, th, tw)
            result = self.match_template(image, resized_t)
            _, max_loc, _, max_val = self.min_max_loc(result)
            if max_val > best_val:
                best_val = max_val
                best_pos = max_loc
                best_scale = s

        return (int(best_pos[0]), int(best_pos[1]),
                float(best_scale), float(best_val))

    @staticmethod
    def _resize(img: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
        """Resize image using bilinear interpolation.

        Parameters
        ----------
        img : np.ndarray
            Input image of shape (H, W).
        new_h, new_w : int
            Target dimensions.

        Returns
        -------
        np.ndarray
            Resized image of shape (new_h, new_w).
        """
        h, w = img.shape
        if h == new_h and w == new_w:
            return img.copy()

        out = np.zeros((new_h, new_w), dtype=np.float64)
        y_ratio = h / new_h
        x_ratio = w / new_w

        for yi in range(new_h):
            for xi in range(new_w):
                y = yi * y_ratio
                x = xi * x_ratio
                y0, x0 = int(np.floor(y)), int(np.floor(x))
                y1 = min(y0 + 1, h - 1)
                x1 = min(x0 + 1, w - 1)
                dy = y - y0
                dx = x - x0
                top = img[y0, x0] * (1 - dx) + img[y0, x1] * dx
                bot = img[y1, x0] * (1 - dx) + img[y1, x1] * dx
                out[yi, xi] = top * (1 - dy) + bot * dy

        return out
