import numpy as np


class ConnectedComponents:
    """Two-pass connected component labeling for binary images.

    Supports 4- or 8-connectivity.
    """

    def __init__(self, connectivity: int = 8) -> None:
        if connectivity not in (4, 8):
            raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")
        self.connectivity = connectivity

    def label(self, binary_image: np.ndarray) -> np.ndarray:
        """Label connected components in a binary image.

        Parameters
        ----------
        binary_image : np.ndarray
            Binary image (uint8), nonzero pixels are foreground.

        Returns
        -------
        labeled : np.ndarray
            Labeled image (int32) with background=0 and each
            component having a unique positive integer label.
        """
        binary = (binary_image > 0).astype(np.uint8)
        h, w = binary.shape
        labels = np.zeros((h, w), dtype=np.int32)
        next_label = 1
        eq_table: dict[int, int] = {}

        if self.connectivity == 4:
            neighbor_offsets = [(-1, 0), (0, -1)]
        else:
            neighbor_offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1)]

        for i in range(h):
            for j in range(w):
                if binary[i, j] == 0:
                    continue
                neighbor_labels = set()
                for di, dj in neighbor_offsets:
                    ni, nj = i + di, j + dj
                    if 0 <= ni < h and 0 <= nj < w and labels[ni, nj] != 0:
                        neighbor_labels.add(labels[ni, nj])
                if not neighbor_labels:
                    labels[i, j] = next_label
                    next_label += 1
                else:
                    min_label = min(neighbor_labels)
                    labels[i, j] = min_label
                    for nl in neighbor_labels:
                        if nl != min_label:
                            self._union(eq_table, nl, min_label)

        root_map: dict[int, int] = {}
        final_label = 1
        for i in range(h):
            for j in range(w):
                if labels[i, j] != 0:
                    root = self._find(eq_table, labels[i, j])
                    if root not in root_map:
                        root_map[root] = final_label
                        final_label += 1
                    labels[i, j] = root_map[root]

        return labels

    @staticmethod
    def label_stats(labeled_image: np.ndarray) -> dict[int, dict[str, float]]:
        """Compute statistics for each labeled component.

        Parameters
        ----------
        labeled_image : np.ndarray
            Labeled image from ``label()``.

        Returns
        -------
        stats : dict
            Mapping {label: {'area': int, 'centroid': (y, x)}}.
        """
        labels = np.asarray(labeled_image, dtype=np.int32)
        stats: dict[int, dict] = {}
        for label in np.unique(labels):
            if label == 0:
                continue
            mask = labels == label
            area = int(np.sum(mask))
            ys, xs = np.where(mask)
            centroid = (float(ys.mean()), float(xs.mean()))
            stats[int(label)] = {"area": area, "centroid": centroid}
        return stats

    @staticmethod
    def _union(table: dict[int, int], a: int, b: int) -> None:
        ra = ConnectedComponents._find(table, a)
        rb = ConnectedComponents._find(table, b)
        if ra != rb:
            table[ra] = rb

    @staticmethod
    def _find(table: dict[int, int], x: int) -> int:
        while x in table:
            x = table[x]
        return x
