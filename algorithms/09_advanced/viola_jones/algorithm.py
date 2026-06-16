import numpy as np


class ViolaJonesDetector:
    """Simplified Viola-Jones face detector using Haar-like features and AdaBoost.

    Parameters
    ----------
    num_classifiers : int, optional
        Number of weak classifiers to select in AdaBoost, by default 5.
    """

    def __init__(self, num_classifiers: int = 5):
        self.num_classifiers = num_classifiers
        self.classifiers_ = []
        self.feature_coords_ = []

    @staticmethod
    def integral_image(image: np.ndarray) -> np.ndarray:
        """Compute the integral image for fast rectangle sum computation.

        Parameters
        ----------
        image : np.ndarray
            Input grayscale image of shape (H, W).

        Returns
        -------
        np.ndarray
            Integral image of shape (H, W) where each pixel (i,j) is the sum
            of all pixels above and to the left of (i,j).
        """
        return np.cumsum(np.cumsum(image.astype(np.float64), axis=0), axis=1)

    @staticmethod
    def _rectangle_sum(ii: np.ndarray, x: int, y: int, w: int, h: int) -> float:
        """Compute sum of pixels in a rectangle using the integral image.

        Parameters
        ----------
        ii : np.ndarray
            Integral image.
        x, y : int
            Top-left corner coordinates.
        w, h : int
            Width and height of the rectangle.

        Returns
        -------
        float
            Sum of pixel values in the rectangle.
        """
        x2, y2 = x + w - 1, y + h - 1
        A = ii[y - 1, x - 1] if y > 0 and x > 0 else 0.0
        B = ii[y - 1, x2] if y > 0 else 0.0
        C = ii[y2, x - 1] if x > 0 else 0.0
        D = ii[y2, x2]
        return D - B - C + A

    def haar_features(self, image: np.ndarray) -> np.ndarray:
        """Generate all possible Haar-like features for a given image.

        Computes three types of features:
        - 2-rectangle (edge): horizontal and vertical
        - 3-rectangle (line): horizontal and vertical
        - 4-rectangle (four-rect)

        Parameters
        ----------
        image : np.ndarray
            Input grayscale image of shape (H, W).

        Returns
        -------
        np.ndarray
            Feature vector of shape (num_features,).
        """
        h, w = image.shape
        ii = self.integral_image(image)
        features = []
        min_size = 2

        for fw in range(min_size, w + 1):
            for fh in range(min_size, h + 1):
                for x in range(0, w - fw + 1):
                    for y in range(0, h - fh + 1):
                        if fw % 2 == 0:
                            hw = fw // 2
                            white = self._rectangle_sum(ii, x, y, hw, fh)
                            black = self._rectangle_sum(ii, x + hw, y, hw, fh)
                            features.append(white - black)
                        if fh % 2 == 0:
                            hh = fh // 2
                            white = self._rectangle_sum(ii, x, y, fw, hh)
                            black = self._rectangle_sum(ii, x, y + hh, fw, hh)
                            features.append(white - black)
                        if fw % 3 == 0:
                            tw = fw // 3
                            left = self._rectangle_sum(ii, x, y, tw, fh)
                            mid = self._rectangle_sum(ii, x + tw, y, tw, fh)
                            right = self._rectangle_sum(ii, x + 2 * tw, y, tw, fh)
                            features.append(left + right - mid)
                        if fh % 3 == 0:
                            th = fh // 3
                            top = self._rectangle_sum(ii, x, y, fw, th)
                            mid = self._rectangle_sum(ii, x, y + th, fw, th)
                            bot = self._rectangle_sum(ii, x, y + 2 * th, fw, th)
                            features.append(top + bot - mid)
                        if fw % 2 == 0 and fh % 2 == 0:
                            hw, hh = fw // 2, fh // 2
                            tl = self._rectangle_sum(ii, x, y, hw, hh)
                            tr = self._rectangle_sum(ii, x + hw, y, hw, hh)
                            bl = self._rectangle_sum(ii, x, y + hh, hw, hh)
                            br = self._rectangle_sum(ii, x + hw, y + hh, hw, hh)
                            features.append(tl + br - tr - bl)

        return np.array(features, dtype=np.float64)

    @staticmethod
    def weak_classifier(feature_values: np.ndarray, labels: np.ndarray,
                        weights: np.ndarray) -> tuple:
        """Find the best threshold for a single feature as a weak classifier.

        Parameters
        ----------
        feature_values : np.ndarray
            Feature values for all training samples.
        labels : np.ndarray
            Binary labels (1 for positive, -1 for negative).
        weights : np.ndarray
            Sample weights.

        Returns
        -------
        tuple
            (threshold, polarity, error) where polarity is +/-1 indicating
            the direction of the comparison.
        """
        sorted_idx = np.argsort(feature_values)
        sorted_vals = feature_values[sorted_idx]
        sorted_labels = labels[sorted_idx]
        sorted_weights = weights[sorted_idx]

        total_pos = np.sum(sorted_weights[sorted_labels == 1])
        total_neg = np.sum(sorted_weights[sorted_labels == -1])

        pos_seen = 0.0
        neg_seen = 0.0
        best_error = np.inf
        best_threshold = 0.0
        best_polarity = 1

        for i in range(len(sorted_vals)):
            pos_seen += sorted_weights[i] if sorted_labels[i] == 1 else 0.0
            neg_seen += sorted_weights[i] if sorted_labels[i] == -1 else 0.0

            if i < len(sorted_vals) - 1 and sorted_vals[i] == sorted_vals[i + 1]:
                continue

            error_left = pos_seen + (total_neg - neg_seen)
            error_right = neg_seen + (total_pos - pos_seen)

            if error_left < best_error:
                best_error = error_left
                best_threshold = sorted_vals[i]
                best_polarity = 1

            if error_right < best_error:
                best_error = error_right
                best_threshold = sorted_vals[i]
                best_polarity = -1

        return best_threshold, best_polarity, best_error

    def adaboost(self, features: np.ndarray, labels: np.ndarray,
                 T: int) -> list:
        """Train an AdaBoost classifier on binary features.

        Parameters
        ----------
        features : np.ndarray
            Training features of shape (n_samples, n_features).
        labels : np.ndarray
            Training labels of shape (n_samples,) with values 1 or -1.
        T : int
            Number of boosting rounds.

        Returns
        -------
        list of tuple
            List of (threshold, polarity, alpha, feature_idx) for each round.
        """
        n_samples, n_features = features.shape
        weights = np.ones(n_samples) / n_samples
        classifiers = []

        for _ in range(T):
            w_sum = np.sum(weights)
            if w_sum > 0:
                weights /= w_sum
            best_feat = -1
            best_thresh = 0.0
            best_polarity = 1
            best_error = np.inf

            for j in range(n_features):
                thresh, polarity, error = self.weak_classifier(
                    features[:, j], labels, weights
                )
                if error < best_error:
                    best_error = error
                    best_thresh = thresh
                    best_polarity = polarity
                    best_feat = j

            if best_error >= 0.5:
                break

            beta = best_error / max(1.0 - best_error, 1e-10)
            alpha = np.log(1.0 / max(beta, 1e-10))

            predictions = np.ones(n_samples)
            if best_polarity == 1:
                predictions[features[:, best_feat] <= best_thresh] = -1
            else:
                predictions[features[:, best_feat] > best_thresh] = -1

            weights *= np.exp(-alpha * labels * predictions)
            classifiers.append((best_thresh, best_polarity, alpha, best_feat))

        return classifiers

    def train(self, pos_images: list, neg_images: list) -> None:
        """Train the Viola-Jones detector using positive and negative examples.

        Parameters
        ----------
        pos_images : list of np.ndarray
            List of positive example images (containing the target object).
        neg_images : list of np.ndarray
            List of negative example images (not containing the target object).

        Returns
        -------
        None
        """
        np.random.seed(42)
        all_features = []
        labels = []

        for img in pos_images:
            if img.ndim == 3:
                img = np.dot(img[..., :3], [0.299, 0.587, 0.114])
            fv = self.haar_features(img)
            all_features.append(fv)
            labels.append(1)

        for img in neg_images:
            if img.ndim == 3:
                img = np.dot(img[..., :3], [0.299, 0.587, 0.114])
            fv = self.haar_features(img)
            all_features.append(fv)
            labels.append(-1)

        feat_matrix = np.array(all_features, dtype=np.float64)
        labels_arr = np.array(labels, dtype=np.float64)

        self.classifiers_ = self.adaboost(
            feat_matrix, labels_arr, self.num_classifiers
        )

    def detect(self, image: np.ndarray, scale_factor: float = 1.1,
               min_neighbors: int = 3) -> list:
        """Run sliding window detection at multiple scales.

        Parameters
        ----------
        image : np.ndarray
            Input grayscale image of shape (H, W).
        scale_factor : float, optional
            Scale multiplier between successive scales, by default 1.1.
        min_neighbors : int, optional
            Minimum number of overlapping detections to retain a window,
            by default 3 (not fully implemented in simplified version).

        Returns
        -------
        list of tuple
            List of (x, y, w, h) bounding boxes for detected objects.
        """
        if image.ndim == 3:
            gray = np.dot(image[..., :3], [0.299, 0.587, 0.114])
        else:
            gray = image.copy().astype(np.float64)

        if not self.classifiers_:
            return []

        h, w = gray.shape
        base_size = 24
        detections = []
        scale = 1.0

        while base_size * scale <= min(h, w):
            sh = int(base_size * scale)
            sw = int(base_size * scale)
            resized = self._resize(gray, sh, sw)

            step = max(1, int(scale))
            for y in range(0, resized.shape[0] - sh + 1, step):
                for x in range(0, resized.shape[1] - sw + 1, step):
                    patch = resized[y:y + sh, x:x + sw]
                    score = self._classify_patch(patch)
                    if score > 0:
                        fx = int(x / scale)
                        fy = int(y / scale)
                        fw = int(sw / scale)
                        fh = int(sh / scale)
                        detections.append((fx, fy, fw, fh))

            scale *= scale_factor

        if min_neighbors > 0:
            detections = self._non_max_suppression(detections)

        return detections

    def _classify_patch(self, patch: np.ndarray) -> float:
        """Classify a single image patch using the trained ensemble.

        Parameters
        ----------
        patch : np.ndarray
            Image patch to classify.

        Returns
        -------
        float
            Weighted sum of classifier responses. Positive means detected.
        """
        patch_rs = self._resize(patch, 24, 24)
        fv = self.haar_features(patch_rs)
        score = 0.0
        for thresh, polarity, alpha, feat_idx in self.classifiers_:
            if feat_idx < len(fv):
                if polarity == 1:
                    score += alpha if fv[feat_idx] > thresh else -alpha
                else:
                    score += alpha if fv[feat_idx] <= thresh else -alpha
        return score

    @staticmethod
    def _resize(image: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
        """Resize image using nearest-neighbor interpolation.

        Parameters
        ----------
        image : np.ndarray
            Input image of shape (H, W).
        new_h, new_w : int
            Target dimensions.

        Returns
        -------
        np.ndarray
            Resized image of shape (new_h, new_w).
        """
        h, w = image.shape
        y_ratio = h / new_h
        x_ratio = w / new_w
        ys = np.floor(np.arange(new_h) * y_ratio).astype(np.int32)
        xs = np.floor(np.arange(new_w) * x_ratio).astype(np.int32)
        ys = np.clip(ys, 0, h - 1)
        xs = np.clip(xs, 0, w - 1)
        return image[np.ix_(ys, xs)]

    @staticmethod
    def _non_max_suppression(detections: list, overlap_thresh: float = 0.3
                              ) -> list:
        """Apply non-maximum suppression to remove overlapping detections.

        Parameters
        ----------
        detections : list of tuple
            List of (x, y, w, h) bounding boxes.
        overlap_thresh : float, optional
            Minimum overlap ratio to suppress, by default 0.3.

        Returns
        -------
        list of tuple
            Filtered list of bounding boxes.
        """
        if not detections:
            return []

        boxes = np.array(detections, dtype=np.float64)
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 0] + boxes[:, 2]
        y2 = boxes[:, 1] + boxes[:, 3]
        areas = boxes[:, 2] * boxes[:, 3]
        idxs = np.argsort(areas)[::-1]
        keep = []

        while len(idxs) > 0:
            i = idxs[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[idxs[1:]])
            yy1 = np.maximum(y1[i], y1[idxs[1:]])
            xx2 = np.minimum(x2[i], x2[idxs[1:]])
            yy2 = np.minimum(y2[i], y2[idxs[1:]])
            inter = np.maximum(0, xx2 - xx1 + 1) * np.maximum(0, yy2 - yy1 + 1)
            overlap = inter / np.minimum(areas[i], areas[idxs[1:]])
            idxs = idxs[1:][overlap < overlap_thresh]

        return [detections[i] for i in keep]
