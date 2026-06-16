import numpy as np


class HistogramEqualizer:
    def __init__(self, clip_limit: float = None, tile_grid_size: tuple = None):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size
        self._hist = None
        self._cdf = None
        self._mapping = None

    def fit(self, image: np.ndarray) -> "HistogramEqualizer":
        if image.ndim == 3:
            image = np.dot(image[..., :3], [0.299, 0.587, 0.114])
        self._hist, _ = np.histogram(image, bins=256, range=(0, 256))
        self._cdf = self._hist.cumsum()
        self._cdf = (self._cdf - self._cdf.min()) * 255 / (self._cdf.max() - self._cdf.min() + 1e-8)
        self._cdf = self._cdf.astype(np.uint8)
        self._mapping = self._cdf
        return self

    def transform(self, image: np.ndarray) -> np.ndarray:
        if self._mapping is None:
            raise RuntimeError("call fit() before transform()")
        if image.ndim == 3:
            gray = np.dot(image[..., :3], [0.299, 0.587, 0.114])
            equalized = self._mapping[gray.astype(np.uint8)]
            return np.stack([equalized] * 3, axis=-1)
        return self._mapping[image.astype(np.uint8)]

    def fit_transform(self, image: np.ndarray) -> np.ndarray:
        return self.fit(image).transform(image)

    @staticmethod
    def _clip_histogram(hist: np.ndarray, clip_limit: float) -> np.ndarray:
        clip_limit = max(1, int(clip_limit))
        excess = np.sum(np.maximum(hist - clip_limit, 0))
        hist = np.minimum(hist, clip_limit)
        bonus = excess // 256
        hist += bonus
        remaining = excess - bonus * 256
        for i in range(int(remaining)):
            hist[i] += 1
        return hist

    @staticmethod
    def _interpolate_tiles(tiles: np.ndarray, grid_h: int, grid_w: int, tile_h: int, tile_w: int,
                           img_h: int, img_w: int) -> np.ndarray:
        result = np.zeros((img_h, img_w), dtype=np.float64)
        for i in range(grid_h):
            for j in range(grid_w):
                y_start = i * tile_h
                x_start = j * tile_w
                y_end = min(y_start + tile_h, img_h)
                x_end = min(x_start + tile_w, img_w)
                y_end_tile = y_end - y_start
                x_end_tile = x_end - x_start
                tile_block = tiles[i, j][:y_end_tile, :x_end_tile]
                y_span = slice(y_start, y_end)
                x_span = slice(x_start, x_end)

                if i == 0 and j == 0:
                    result[y_span, x_span] = tile_block
                elif i == 0:
                    prev_tile = tiles[i, j - 1][:y_end_tile, :x_end_tile]
                    for x in range(x_end_tile):
                        alpha = x / x_end_tile
                        result[y_span, x_start + x] = (1 - alpha) * prev_tile[:, x] + alpha * tile_block[:, x]
                elif j == 0:
                    prev_tile = tiles[i - 1, j][:y_end_tile, :x_end_tile]
                    for y in range(y_end_tile):
                        alpha = y / y_end_tile
                        result[y_start + y, x_span] = (1 - alpha) * prev_tile[y, :] + alpha * tile_block[y, :]
                else:
                    tl = tiles[i - 1, j - 1][:y_end_tile, :x_end_tile]
                    tr = tiles[i - 1, j][:y_end_tile, :x_end_tile]
                    bl = tiles[i, j - 1][:y_end_tile, :x_end_tile]
                    br = tile_block
                    for y in range(y_end_tile):
                        for x in range(x_end_tile):
                            dy = y / y_end_tile
                            dx = x / x_end_tile
                            top = (1 - dx) * tl[y, x] + dx * tr[y, x]
                            bot = (1 - dx) * bl[y, x] + dx * br[y, x]
                            result[y_start + y, x_start + x] = (1 - dy) * top + dy * bot
        return result.astype(np.uint8)

    def clahe(self, image: np.ndarray, clip_limit: float = 2.0, tile_grid_size: tuple = (8, 8)) -> np.ndarray:
        if image.ndim == 3:
            gray = np.dot(image[..., :3], [0.299, 0.587, 0.114])
        else:
            gray = image.copy().astype(np.float64)

        img_h, img_w = gray.shape
        grid_h, grid_w = tile_grid_size
        tile_h = img_h // grid_h
        tile_w = img_w // grid_w

        cdf_maps = np.zeros((grid_h, grid_w, 256), dtype=np.float64)
        for i in range(grid_h):
            for j in range(grid_w):
                y_start = i * tile_h
                x_start = j * tile_w
                tile = gray[y_start:y_start + tile_h, x_start:x_start + tile_w]
                hist, _ = np.histogram(tile, bins=256, range=(0, 256))
                hist = self._clip_histogram(hist, clip_limit * tile_h * tile_w / 256.0)
                cdf = hist.cumsum()
                cdf = (cdf - cdf.min()) * 255 / (cdf.max() - cdf.min() + 1e-8)
                cdf_maps[i, j] = cdf

        tiles = np.zeros((grid_h, grid_w, tile_h, tile_w), dtype=np.uint8)
        for i in range(grid_h):
            for j in range(grid_w):
                y_start = i * tile_h
                x_start = j * tile_w
                tile = gray[y_start:y_start + tile_h, x_start:x_start + tile_w]
                tile_indices = tile.astype(np.int32)
                tiles[i, j] = np.take(cdf_maps[i, j], tile_indices).astype(np.uint8)

        return self._interpolate_tiles(tiles, grid_h, grid_w, tile_h, tile_w, img_h, img_w)
