import sys
import os
import importlib.util

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import numpy as np

_algo_path = os.path.join(
    os.path.dirname(__file__), "algorithm.py"
)
_spec = importlib.util.spec_from_file_location("tm_algorithm", os.path.abspath(_algo_path))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
TemplateMatcher = _mod.TemplateMatcher


def main() -> None:
    np.random.seed(42)

    img_size = 64
    tmpl_size = 16

    image = np.random.rand(img_size, img_size) * 0.2
    template = np.random.rand(tmpl_size, tmpl_size) * 0.2

    insert_y, insert_x = 20, 30
    patch = np.random.rand(tmpl_size, tmpl_size) * 0.8 + 0.1
    image[insert_y:insert_y + tmpl_size, insert_x:insert_x + tmpl_size] = patch
    template = patch.copy()

    matcher = TemplateMatcher(method='ncc')
    result = matcher.match(image, template)

    min_loc, max_loc, min_val, max_val = matcher.min_max_loc(result)
    print(f"NCC — Best match at (y={max_loc[0]}, x={max_loc[1]})")
    print(f"  Expected:      (y={insert_y}, x={insert_x})")
    print(f"  Max NCC value: {max_val:.4f}")
    print(f"  Min NCC value: {min_val:.4f}")

    matcher_sqdiff = TemplateMatcher(method='sqdiff')
    result_sq = matcher_sqdiff.match(image, template)
    _, max_loc_sq, _, max_val_sq = matcher_sqdiff.min_max_loc(result_sq)
    print(f"\nSQDIFF — Best match at (y={max_loc_sq[0]}, x={max_loc_sq[1]})")
    print(f"  Max SQDIFF value: {max_val_sq:.4f}")

    matcher_ccorr = TemplateMatcher(method='ccorr')
    result_cc = matcher_ccorr.match(image, template)
    _, max_loc_cc, _, max_val_cc = matcher_ccorr.min_max_loc(result_cc)
    print(f"\nCCORR — Best match at (y={max_loc_cc[0]}, x={max_loc_cc[1]})")
    print(f"  Max CCORR value: {max_val_cc:.4f}")

    best_y, best_x, best_scale, best_val = matcher.multi_scale_match(
        image, template, scale_range=(0.8, 1.5), n_scales=5
    )
    print(f"\nMulti-scale — Best match at (y={best_y}, x={best_x})")
    print(f"  Best scale: {best_scale:.3f}")
    print(f"  Best value: {best_val:.4f}")

    print("\nTemplateMatcher example completed.")


if __name__ == "__main__":
    main()
