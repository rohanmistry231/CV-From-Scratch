import numpy as np


class RANSAC:
    """RANSAC for homography estimation from point correspondences.

    Parameters
    ----------
    n_iterations : int, default=1000
        Number of RANSAC iterations.
    threshold : float, default=3.0
        Maximum distance to consider a point as inlier.
    min_inliers : int, default=10
        Minimum number of inliers to accept a model.
    """

    def __init__(self, n_iterations=1000, threshold=3.0, min_inliers=10):
        self.n_iterations = n_iterations
        self.threshold = threshold
        self.min_inliers = min_inliers
        self.homography_ = None
        self.inlier_mask_ = None

    def fit(self, src_points, dst_points):
        """Estimate homography from matched point pairs using RANSAC.

        Parameters
        ----------
        src_points : ndarray of shape (N, 2)
            Source points.
        dst_points : ndarray of shape (N, 2)
            Destination points.

        Returns
        -------
        ndarray of shape (3, 3)
            Estimated homography matrix.
        """
        matches = list(zip(range(len(src_points)), range(len(dst_points))))
        return self.find_homography(matches, src_points, dst_points)

    def find_homography(self, matches, src_points, dst_points):
        """Run RANSAC to find the best homography from matches.

        Parameters
        ----------
        matches : list of tuple
            List of (src_idx, dst_idx) correspondences.
        src_points : ndarray of shape (N, 2)
            Source points.
        dst_points : ndarray of shape (N, 2)
            Destination points.

        Returns
        -------
        ndarray of shape (3, 3)
            Best homography matrix.
        """
        np.random.seed(42)
        best_H = None
        best_inliers = []
        n_matches = len(matches)

        if n_matches < 4:
            raise ValueError("Need at least 4 matches to compute homography")

        for _ in range(self.n_iterations):
            sample_idx = np.random.choice(n_matches, 4, replace=False)
            src_sample = np.array([src_points[matches[i][0]] for i in sample_idx])
            dst_sample = np.array([dst_points[matches[i][1]] for i in sample_idx])

            try:
                H = self.compute_homography_dlt(src_sample, dst_sample)
            except np.linalg.LinAlgError:
                continue

            projected = self.project(src_points, H)
            errors = np.sqrt(np.sum((projected - dst_points) ** 2, axis=1))
            inliers = np.where(errors < self.threshold)[0]

            if len(inliers) > len(best_inliers):
                best_inliers = inliers
                best_H = H

        if best_H is not None and len(best_inliers) >= self.min_inliers:
            src_inliers = src_points[best_inliers]
            dst_inliers = dst_points[best_inliers]
            best_H = self.compute_homography_dlt(src_inliers, dst_inliers)

        self.homography_ = best_H
        self.inlier_mask_ = np.zeros(len(matches), dtype=bool)
        if best_inliers is not None:
            self.inlier_mask_[best_inliers] = True
        return best_H

    @staticmethod
    def compute_homography_dlt(src, dst):
        """Compute homography using Direct Linear Transform with SVD.

        Parameters
        ----------
        src : ndarray of shape (N, 2)
            Source points.
        dst : ndarray of shape (N, 2)
            Destination points.

        Returns
        -------
        ndarray of shape (3, 3)
            Homography matrix.
        """
        n = len(src)
        A = []
        for i in range(n):
            x, y = src[i]
            u, v = dst[i]
            A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
            A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
        A = np.array(A)
        _, _, Vt = np.linalg.svd(A)
        H = Vt[-1].reshape(3, 3)
        H /= H[2, 2]
        return H

    @staticmethod
    def project(points, homography):
        """Apply homography to points.

        Parameters
        ----------
        points : ndarray of shape (N, 2)
            Input points.
        homography : ndarray of shape (3, 3)
            Homography matrix.

        Returns
        -------
        ndarray of shape (N, 2)
            Transformed points.
        """
        ones = np.ones((len(points), 1))
        pts_h = np.hstack([points, ones])
        projected_h = pts_h @ homography.T
        projected = projected_h[:, :2] / projected_h[:, 2:3]
        return projected
