import numpy as np


class HoughTransform:
    @staticmethod
    def hough_lines(edge_image: np.ndarray, theta_res: float = 1.0, rho_res: float = 1.0,
                    threshold: int = 100) -> tuple:
        h, w = edge_image.shape
        thetas = np.deg2rad(np.arange(-90, 90, theta_res))
        d = int(np.sqrt(h**2 + w**2))
        rhos = np.arange(-d, d + 1, rho_res)
        accumulator = np.zeros((len(rhos), len(thetas)), dtype=np.int64)

        y_idxs, x_idxs = np.nonzero(edge_image > 0)
        for x, y in zip(x_idxs, y_idxs):
            for t_idx, theta in enumerate(thetas):
                rho = x * np.cos(theta) + y * np.sin(theta)
                r_idx = int(np.round((rho + d) / rho_res))
                if 0 <= r_idx < len(rhos):
                    accumulator[r_idx, t_idx] += 1

        lines = []
        for r_idx in range(len(rhos)):
            for t_idx in range(len(thetas)):
                if accumulator[r_idx, t_idx] >= threshold:
                    rho = rhos[r_idx]
                    theta = thetas[t_idx]
                    lines.append((rho, theta))
        return accumulator, lines

    @staticmethod
    def hough_circles(edge_image: np.ndarray, min_radius: int, max_radius: int,
                      threshold: int = 100) -> list:
        h, w = edge_image.shape
        circles = []

        y_idxs, x_idxs = np.nonzero(edge_image > 0)
        edges = list(zip(x_idxs, y_idxs))

        for r in range(min_radius, max_radius + 1):
            accumulator = np.zeros((h, w), dtype=np.int64)
            for x, y in edges:
                for theta in np.linspace(0, 2 * np.pi, 360):
                    a = int(x - r * np.cos(theta))
                    b = int(y - r * np.sin(theta))
                    if 0 <= a < w and 0 <= b < h:
                        accumulator[b, a] += 1
            for b in range(h):
                for a in range(w):
                    if accumulator[b, a] >= threshold:
                        circles.append((a, b, r))
        return circles

    @staticmethod
    def probabilistic_hough(edge_image: np.ndarray, threshold: int = 50,
                            min_line_length: int = 50, max_line_gap: int = 10) -> list:
        h, w = edge_image.shape
        y_idxs, x_idxs = np.nonzero(edge_image > 0)
        points = list(zip(x_idxs, y_idxs))

        thetas = np.deg2rad(np.arange(-90, 90, 1))
        d = int(np.sqrt(h**2 + w**2))

        lines = []
        used = np.zeros(edge_image.shape, dtype=bool)

        for x, y in points:
            if used[y, x]:
                continue
            accumulator = {}
            for t_idx, theta in enumerate(thetas):
                rho = x * np.cos(theta) + y * np.sin(theta)
                r_idx = int(round(rho + d))
                if r_idx not in accumulator:
                    accumulator[r_idx] = []
                accumulator[r_idx].append(theta)
            for r_idx, theta_list in accumulator.items():
                if len(theta_list) >= threshold:
                    rho = r_idx - d
                    theta = np.median(theta_list)
                    line_points = []
                    for px, py in points:
                        if used[py, px]:
                            continue
                        dist = abs(px * np.cos(theta) + py * np.sin(theta) - rho)
                        if dist < 1.0:
                            line_points.append((px, py))
                            used[py, px] = True
                    if line_points:
                        xs = [p[0] for p in line_points]
                        ys = [p[1] for p in line_points]
                        x1, x2 = min(xs), max(xs)
                        y1, y2 = min(ys), max(ys)
                        length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
                        if length >= min_line_length:
                            lines.append((x1, y1, x2, y2))
                    break
        return lines
