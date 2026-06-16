import sys
import os
import importlib.util

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np

_algo_path = os.path.join(
    os.path.dirname(__file__), "algorithm.py"
)
_spec = importlib.util.spec_from_file_location("ir_algorithm", os.path.abspath(_algo_path))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
ImageRestoration = _mod.ImageRestoration


def main() -> None:
    np.random.seed(42)

    h, w = 32, 32
    original = np.zeros((h, w), dtype=np.float64)
    original[8:24, 8:24] = 200.0
    original[12:20, 12:20] = 50.0
    original += np.random.normal(0, 2, (h, w))
    original = np.clip(original, 0, 255)

    noise = np.random.normal(0, 30, (h, w))
    noisy = np.clip(original + noise, 0, 255)

    restore = ImageRestoration()

    denoised_gaussian = restore.denoise_gaussian(noisy, sigma=1.5)
    gaussian_mse = np.mean((original - denoised_gaussian) ** 2)

    denoised_median = restore.denoise_median(noisy, kernel_size=3)
    median_mse = np.mean((original - denoised_median) ** 2)

    denoised_bilateral = restore.denoise_bilateral(
        noisy, d=5, sigma_color=50.0, sigma_space=1.5
    )
    bilateral_mse = np.mean((original - denoised_bilateral) ** 2)

    denoised_nlm = restore.denoise_nl_means(
        noisy, h=15, patch_size=3, search_window=3
    )
    nlm_mse = np.mean((original - denoised_nlm) ** 2)

    print(f"Noisy MSE:            {np.mean((original - noisy) ** 2):.2f}")
    print(f"Gaussian denoise MSE: {gaussian_mse:.2f}")
    print(f"Median denoise MSE:   {median_mse:.2f}")
    print(f"Bilateral denoise MSE:{bilateral_mse:.2f}")
    print(f"NL-Means denoise MSE: {nlm_mse:.2f}")

    psf = np.ones((5, 5)) / 25.0
    blurred = restore._convolve2d(original, psf)
    deconvolved = restore.deconvolution(blurred, psf, method='wiener', K=0.01)
    deconv_mse = np.mean((original - deconvolved) ** 2)
    print(f"\nBlurred MSE:   {np.mean((original - blurred) ** 2):.2f}")
    print(f"Deconv MSE:    {deconv_mse:.2f}")

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[4:10, 4:10] = 1
    known = original.copy().astype(np.float64)
    known[mask > 0] = 0
    inpainted = restore.inpaint(known, mask, method='telea')
    inpaint_mse = np.mean((original[mask > 0] - inpainted[mask > 0]) ** 2)
    print(f"\nInpaint MSE (masked region): {inpaint_mse:.2f}")

    print("\nImageRestoration example completed.")


if __name__ == "__main__":
    main()
