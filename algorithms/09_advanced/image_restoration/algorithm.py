import numpy as np


class ImageRestoration:
    """Image restoration methods including denoising, deconvolution, and inpainting.

    All methods use only NumPy; no external image processing libraries are required.
    """

    @staticmethod
    def _gaussian_kernel(size: int, sigma: float) -> np.ndarray:
        """Create a 2D Gaussian kernel.

        Parameters
        ----------
        size : int
            Kernel size (must be odd).
        sigma : float
            Standard deviation.

        Returns
        -------
        np.ndarray
            Gaussian kernel of shape (size, size).
        """
        ax = np.linspace(-(size // 2), size // 2, size)
        xx, yy = np.meshgrid(ax, ax)
        kernel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
        kernel /= np.sum(kernel)
        return kernel

    @staticmethod
    def _convolve2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        """Perform 2D convolution with zero padding.

        Parameters
        ----------
        image : np.ndarray
            Input image of shape (H, W).
        kernel : np.ndarray
            Convolution kernel of shape (k, k).

        Returns
        -------
        np.ndarray
            Convolved image of shape (H, W).
        """
        h, w = image.shape
        kh, kw = kernel.shape
        pad_h, pad_w = kh // 2, kw // 2
        padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')
        result = np.zeros_like(image, dtype=np.float64)
        for y in range(h):
            for x in range(w):
                result[y, x] = np.sum(padded[y:y + kh, x:x + kw] * kernel)
        return result

    def denoise_gaussian(self, image: np.ndarray, sigma: float) -> np.ndarray:
        """Denoise an image using Gaussian filtering.

        Parameters
        ----------
        image : np.ndarray
            Input image of shape (H, W) or (H, W, C).
        sigma : float
            Standard deviation of the Gaussian kernel.

        Returns
        -------
        np.ndarray
            Denoised image of same shape as input.
        """
        size = int(2 * np.ceil(3 * sigma) + 1)
        kernel = self._gaussian_kernel(size, sigma)
        return self._apply_per_channel(image, kernel, self._convolve2d)

    @staticmethod
    def _apply_per_channel(image: np.ndarray, kernel: np.ndarray,
                           func) -> np.ndarray:
        """Apply a 2D operation to each channel of an image.

        Parameters
        ----------
        image : np.ndarray
            Input image.
        kernel : np.ndarray
            Kernel to pass to func.
        func : callable
            Function that takes (channel, kernel) and returns processed channel.

        Returns
        -------
        np.ndarray
            Processed image.
        """
        if image.ndim == 2:
            return func(image, kernel)
        result = np.zeros_like(image, dtype=np.float64)
        for c in range(image.shape[2]):
            result[..., c] = func(image[..., c].astype(np.float64), kernel)
        return result.astype(image.dtype)

    def denoise_median(self, image: np.ndarray, kernel_size: int) -> np.ndarray:
        """Denoise an image using median filtering.

        Parameters
        ----------
        image : np.ndarray
            Input image of shape (H, W) or (H, W, C).
        kernel_size : int
            Size of the median filter window (must be odd).

        Returns
        -------
        np.ndarray
            Denoised image of same shape as input.
        """
        return self._apply_per_channel(
            image, kernel_size, self._median_filter_channel
        )

    @staticmethod
    def _median_filter_channel(channel: np.ndarray,
                               kernel_size: int) -> np.ndarray:
        """Apply median filter to a single channel.

        Parameters
        ----------
        channel : np.ndarray
            Input channel of shape (H, W).
        kernel_size : int
            Filter window size.

        Returns
        -------
        np.ndarray
            Filtered channel.
        """
        h, w = channel.shape
        pad = kernel_size // 2
        padded = np.pad(channel, pad, mode='constant')
        result = np.zeros_like(channel, dtype=np.float64)
        for y in range(h):
            for x in range(w):
                result[y, x] = np.median(padded[y:y + kernel_size,
                                          x:x + kernel_size])
        return result

    def denoise_bilateral(self, image: np.ndarray, d: int,
                          sigma_color: float,
                          sigma_space: float) -> np.ndarray:
        """Denoise an image using bilateral filtering.

        Preserves edges while smoothing by combining spatial and color
        proximity weighting.

        Parameters
        ----------
        image : np.ndarray
            Input image of shape (H, W) or (H, W, C).
        d : int
            Diameter of the filter window.
        sigma_color : float
            Standard deviation for color (intensity) distance.
        sigma_space : float
            Standard deviation for spatial distance.

        Returns
        -------
        np.ndarray
            Denoised image.
        """
        return self._apply_per_channel(
            image, (d, sigma_color, sigma_space), self._bilateral_channel
        )

    @staticmethod
    def _bilateral_channel(channel: np.ndarray,
                           params: tuple) -> np.ndarray:
        """Apply bilateral filter to a single channel.

        Parameters
        ----------
        channel : np.ndarray
            Input channel of shape (H, W).
        params : tuple
            (d, sigma_color, sigma_space).

        Returns
        -------
        np.ndarray
            Filtered channel.
        """
        d, sigma_color, sigma_space = params
        pad = d // 2
        h, w = channel.shape
        padded = np.pad(channel, pad, mode='constant')
        result = np.zeros_like(channel, dtype=np.float64)

        spatial_kernel = np.zeros((d, d), dtype=np.float64)
        for i in range(d):
            for j in range(d):
                spatial_kernel[i, j] = np.exp(
                    -((i - pad) ** 2 + (j - pad) ** 2) / (2 * sigma_space ** 2)
                )

        for y in range(h):
            for x in range(w):
                patch = padded[y:y + d, x:x + d]
                center = padded[y + pad, x + pad]
                color_weight = np.exp(
                    -((patch - center) ** 2) / (2 * sigma_color ** 2)
                )
                weights = spatial_kernel * color_weight
                result[y, x] = np.sum(patch * weights) / (np.sum(weights) + 1e-8)

        return result

    def denoise_nl_means(self, image: np.ndarray, h: float = 10.0,
                         patch_size: int = 3,
                         search_window: int = 5) -> np.ndarray:
        """Denoise an image using simplified Non-Local Means.

        For each pixel, find similar patches in a search window and average
        them weighted by patch similarity.

        Parameters
        ----------
        image : np.ndarray
            Input image of shape (H, W) or (H, W, C).
        h : float, optional
            Filter strength parameter, by default 10.0.
        patch_size : int, optional
            Side length of comparison patches (odd), by default 3.
        search_window : int, optional
            Side length of search window (odd), by default 5.

        Returns
        -------
        np.ndarray
            Denoised image.
        """
        return self._apply_per_channel(
            image, (h, patch_size, search_window), self._nl_means_channel
        )

    @staticmethod
    def _nl_means_channel(channel: np.ndarray, params: tuple) -> np.ndarray:
        """Apply Non-Local Means to a single channel.

        Parameters
        ----------
        channel : np.ndarray
            Input channel of shape (H, W).
        params : tuple
            (h, patch_size, search_window).

        Returns
        -------
        np.ndarray
            Denoised channel.
        """
        h_param, ps, sw = params
        pad_ps = ps // 2
        pad_sw = sw // 2
        img_h, img_w = channel.shape
        padded = np.pad(channel, pad_ps + pad_sw, mode='reflect')
        result = np.zeros_like(channel, dtype=np.float64)

        for y in range(img_h):
            for x in range(img_w):
                cy = y + pad_ps + pad_sw
                cx = x + pad_ps + pad_sw
                ref_patch = padded[cy - pad_ps:cy + pad_ps + 1,
                                   cx - pad_ps:cx + pad_ps + 1]
                total_w = 0.0
                total_val = 0.0

                for dy in range(-pad_sw, pad_sw + 1):
                    for dx in range(-pad_sw, pad_sw + 1):
                        ny = cy + dy
                        nx = cx + dx
                        cand_patch = padded[ny - pad_ps:ny + pad_ps + 1,
                                            nx - pad_ps:nx + pad_ps + 1]
                        dist = np.sum((ref_patch - cand_patch) ** 2)
                        w = np.exp(-dist / (h_param ** 2 + 1e-10))
                        total_w += w
                        total_val += w * padded[ny, nx]

                result[y, x] = total_val / (total_w + 1e-10)

        return result

    @staticmethod
    def _pad_fft(image: np.ndarray, psf_shape: tuple) -> np.ndarray:
        """Pad image to avoid circular convolution artifacts in FFT.

        Parameters
        ----------
        image : np.ndarray
            Input image of shape (H, W).
        psf_shape : tuple
            Shape of the point spread function (h, w).

        Returns
        -------
        np.ndarray
            Padded image.
        """
        h, w = image.shape
        ph, pw = psf_shape
        out_h = h + ph - 1
        out_w = w + pw - 1
        padded = np.zeros((out_h, out_w), dtype=np.float64)
        padded[:h, :w] = image
        return padded

    def deconvolution(self, image: np.ndarray, psf: np.ndarray,
                      method: str = 'wiener', K: float = 0.01) -> np.ndarray:
        """Perform image deconvolution (deblurring) in the frequency domain.

        Parameters
        ----------
        image : np.ndarray
            Input blurred image of shape (H, W).
        psf : np.ndarray
            Point spread function (blur kernel) of shape (h, w).
        method : str, optional
            Deconvolution method, by default 'wiener'.
            Only 'wiener' is implemented.
        K : float, optional
            Noise-to-signal ratio for Wiener filter, by default 0.01.

        Returns
        -------
        np.ndarray
            Deconvolved image of same shape as input.
        """
        if image.ndim == 3:
            gray = np.dot(image[..., :3], [0.299, 0.587, 0.114])
        else:
            gray = image.astype(np.float64)

        if method == 'wiener':
            return self._wiener_deconv(gray, psf, K)
        raise ValueError(f"Unknown method: {method}")

    @staticmethod
    def _wiener_deconv(image: np.ndarray, psf: np.ndarray,
                       K: float) -> np.ndarray:
        """Wiener deconvolution: F = G * conj(H) / (|H|^2 + K).

        Parameters
        ----------
        image : np.ndarray
            Blurred image.
        psf : np.ndarray
            Point spread function.
        K : float
            Noise-to-signal ratio.

        Returns
        -------
        np.ndarray
            Restored image.
        """
        h, w = image.shape
        ph, pw = psf.shape

        padded_img = np.zeros_like(image)
        padded_img[:h, :w] = image

        padded_psf = np.zeros_like(image)
        padded_psf[:ph, :pw] = psf
        padded_psf = np.fft.ifftshift(padded_psf)

        G = np.fft.fft2(padded_img)
        H = np.fft.fft2(padded_psf)
        H_conj = np.conj(H)
        H_sq = np.abs(H) ** 2

        F = G * H_conj / (H_sq + K)
        result = np.real(np.fft.ifft2(F))
        result = result[:h, :w]
        result = np.clip(result, 0, 255)
        return result.astype(image.dtype)

    def deblur(self, image: np.ndarray, kernel: np.ndarray,
               method: str = 'wiener') -> np.ndarray:
        """Deblur an image given a known blur kernel.

        Wrapper around deconvolution.

        Parameters
        ----------
        image : np.ndarray
            Input blurred image of shape (H, W).
        kernel : np.ndarray
            Blur kernel (point spread function).
        method : str, optional
            Deconvolution method, by default 'wiener'.

        Returns
        -------
        np.ndarray
            Deblurred image.
        """
        return self.deconvolution(image, kernel, method=method)

    @staticmethod
    def _inpaint_telea(image: np.ndarray, mask: np.ndarray,
                       max_iter: int = 1000) -> np.ndarray:
        """Simplified inpainting using a Fast Marching-like approach.

        Propagates boundary pixels inward by averaging known neighbors.

        Parameters
        ----------
        image : np.ndarray
            Input image of shape (H, W).
        mask : np.ndarray
            Binary mask where non-zero pixels are to be inpainted.
        max_iter : int, optional
            Maximum iterations, by default 1000.

        Returns
        -------
        np.ndarray
            Inpainted image.
        """
        result = image.astype(np.float64).copy()
        mask_bool = mask > 0

        for _ in range(max_iter):
            boundary = ImageRestoration._get_boundary(mask_bool)
            if len(boundary) == 0:
                break

            for y, x in boundary:
                neighbors = []
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dy == 0 and dx == 0:
                            continue
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < result.shape[0] and 0 <= nx < result.shape[1]:
                            if not mask_bool[ny, nx]:
                                dist = np.sqrt(dy ** 2 + dx ** 2)
                                neighbors.append((result[ny, nx], dist))

                if neighbors:
                    total_w = sum(1.0 / (d + 1e-10) for _, d in neighbors)
                    weighted = sum(v / (d + 1e-10) for v, d in neighbors)
                    result[y, x] = weighted / total_w
                    mask_bool[y, x] = False

        return result

    @staticmethod
    def _get_boundary(mask: np.ndarray) -> list:
        """Get the boundary pixels of a mask (pixels in mask with known neighbors).

        Parameters
        ----------
        mask : np.ndarray
            Boolean mask of shape (H, W).

        Returns
        -------
        list of tuple
            List of (y, x) boundary coordinates.
        """
        boundary = []
        h, w = mask.shape
        for y in range(h):
            for x in range(w):
                if not mask[y, x]:
                    continue
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < h and 0 <= nx < w and not mask[ny, nx]:
                            boundary.append((y, x))
                            break
                    else:
                        continue
                    break
        return boundary

    def inpaint(self, image: np.ndarray, mask: np.ndarray,
                method: str = 'telea') -> np.ndarray:
        """Inpaint missing regions in an image.

        Parameters
        ----------
        image : np.ndarray
            Input image of shape (H, W) or (H, W, C).
        mask : np.ndarray
            Binary mask where non-zero pixels indicate regions to inpaint.
        method : str, optional
            Inpainting method, by default 'telea'.

        Returns
        -------
        np.ndarray
            Inpainted image.
        """
        if method != 'telea':
            raise ValueError(f"Unknown method: {method}")

        if image.ndim == 2:
            return self._inpaint_telea(image, mask)

        result = np.zeros_like(image, dtype=np.float64)
        for c in range(image.shape[2]):
            result[..., c] = self._inpaint_telea(
                image[..., c].astype(np.float64), mask
            )
        return result.astype(image.dtype)
