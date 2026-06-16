import numpy as np


class FeatureMatcher:
    """Feature descriptor matching using distance metrics.

    Parameters
    ----------
    norm_type : str, default='l2'
        Distance metric to use. Options: 'l2', 'hamming'.
    """

    def __init__(self, norm_type='l2'):
        self.norm_type = norm_type

    def match(self, desc1, desc2):
        """For each descriptor in desc1, find the nearest neighbor in desc2.

        Parameters
        ----------
        desc1 : ndarray of shape (N, D)
            First set of descriptors.
        desc2 : ndarray of shape (M, D)
            Second set of descriptors.

        Returns
        -------
        list of tuple
            List of (idx1, idx2, distance) for each match.
        """
        matches = []
        for i in range(len(desc1)):
            if self.norm_type == 'l2':
                dists = np.sqrt(np.sum((desc2 - desc1[i]) ** 2, axis=1))
            elif self.norm_type == 'hamming':
                dists = np.array([self.hamming_distance(desc1[i], d) for d in desc2])
            else:
                raise ValueError(f"Unknown norm_type: {self.norm_type}")
            j = np.argmin(dists)
            matches.append((i, int(j), float(dists[j])))
        return matches

    def knn_match(self, desc1, desc2, k=2):
        """Find top-k nearest neighbors for each descriptor in desc1.

        Parameters
        ----------
        desc1 : ndarray of shape (N, D)
            First set of descriptors.
        desc2 : ndarray of shape (M, D)
            Second set of descriptors.
        k : int, default=2
            Number of nearest neighbors to find.

        Returns
        -------
        list of list of tuple
            For each descriptor in desc1, a list of (idx2, distance) tuples.
        """
        knn_matches = []
        for i in range(len(desc1)):
            if self.norm_type == 'l2':
                dists = np.sqrt(np.sum((desc2 - desc1[i]) ** 2, axis=1))
            elif self.norm_type == 'hamming':
                dists = np.array([self.hamming_distance(desc1[i], d) for d in desc2])
            else:
                raise ValueError(f"Unknown norm_type: {self.norm_type}")
            sorted_idx = np.argsort(dists)
            knn_matches.append([(int(j), float(dists[j])) for j in sorted_idx[:k]])
        return knn_matches

    @staticmethod
    def ratio_test(knn_matches, ratio=0.75):
        """Apply Lowe's ratio test to filter matches.

        Parameters
        ----------
        knn_matches : list of list of tuple
            KNN matches from knn_match.
        ratio : float, default=0.75
            Maximum ratio between best and second-best distance.

        Returns
        -------
        list of tuple
            Filtered list of (idx1, idx2, distance) matches.
        """
        filtered = []
        for i, pair in enumerate(knn_matches):
            if len(pair) >= 2 and pair[0][1] / pair[1][1] < ratio:
                filtered.append((i, pair[0][0], pair[0][1]))
        return filtered

    @staticmethod
    def l2_distance(d1, d2):
        """Compute L2 distance between two descriptors.

        Parameters
        ----------
        d1 : ndarray
            First descriptor.
        d2 : ndarray
            Second descriptor.

        Returns
        -------
        float
            Euclidean distance.
        """
        return float(np.sqrt(np.sum((d1 - d2) ** 2)))

    @staticmethod
    def hamming_distance(d1, d2):
        """Compute Hamming distance between two binary descriptors.

        Parameters
        ----------
        d1 : ndarray
            First binary descriptor (0s and 1s).
        d2 : ndarray
            Second binary descriptor (0s and 1s).

        Returns
        -------
        int
            Hamming distance (count of differing bits).
        """
        return int(np.sum(d1 != d2))
