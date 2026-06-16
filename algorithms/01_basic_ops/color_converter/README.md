# Color Converter

> **Category:** 01_basic_ops

---

## 1. One-Line Summary
Convert images between color spaces (RGB, Gray, HSV, and simplified LAB) using only NumPy.

## 2. Intuition
Different color spaces reveal different properties of an image. RGB is great for display, HSV separates color from intensity, and LAB approximates human perception. Converting between them lets you work in whatever space is best for your task.

## 3. The Math
- **RGB to Gray**: `L = 0.299R + 0.587G + 0.114B`
- **RGB to HSV**: Hue from angle in hexagon, Saturation = `(max - min) / max`, Value = `max`
- **HSV to RGB**: Inverse mapping via sector interpolation
- **RGB to LAB** (simplified): Linearize RGB, convert to XYZ via matrix multiply, then nonlinear mapping to L, a, b

## 4. Pseudocode
```
rgb_to_gray(img):
    return dot(img[..., :3], [0.299, 0.587, 0.114])

rgb_to_hsv(img):
    compute max, min, diff for each pixel
    hue = (max == R ? (G-B)/diff : max == G ? 2+(B-R)/diff : 4+(R-G)/diff)
    saturation = diff / max (0 if max==0)
    value = max
    return stack(hue*60, sat, value)

hsv_to_rgb(img):
    hi = floor(hue/60) % 6
    f = hue/60 - floor(hue/60)
    p = v * (1-s)
    q = v * (1-f*s)
    t = v * (1-(1-f)*s)
    return interpolate based on hi
```

## 5. Assumptions & When to Use
- Input RGB values are in [0, 255] for uint8 or [0, 1] for float
- HSV hue output in [0, 360), saturation and value in [0, 1]
- LAB is a simplified approximation; use a full implementation for color science
- Use HSV for color-based segmentation, LAB for perceptual difference metrics

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| No external dependencies beyond NumPy | LAB approximation not ICC-compliant |
| Handles all standard conversions | Slower than optimized library implementations |
| Vectorized where possible | No support for HLS, YUV, or CMYK |
| Clip-safe gray-to-RGB mapping | |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| rgb_to_gray | O(H*W) | O(H*W) |
| rgb_to_hsv | O(H*W) | O(H*W) |
| hsv_to_rgb | O(H*W) | O(H*W) |
| rgb_to_lab | O(H*W) | O(H*W) |

## 8. Hyperparameters
- `channel` in `gray_to_rgb`: one of `"red"`, `"green"`, `"blue"`, `"gray"` (copies to all channels)

## 9. Implementation Notes
- All methods are `@staticmethod` — no state needed
- HSV uses modular arithmetic for wrap-around at 360 degrees
- LAB uses D65 illuminant as reference white point
- Gray-to-RGB broadcasting avoids explicit loops

## 10. How to Run
```
python algorithms/_01_basic_ops/color_converter/example.py
```

## 11. Interview Q&A
**Q1: Why is the weighted sum [0.299, 0.587, 0.114] used for grayscale conversion?**
A: These weights match human luminance perception — green contributes most, blue least.

**Q2: What happens to HSV hue when R=G=B (gray pixel)?**
A: The hue is undefined (or set to 0) since saturation is 0 and hue carries no information.

**Q3: How does the simplified LAB differ from the full CIE Lab standard?**
A: The simplified version skips the nonlinear piecewise function for very dark colors and uses approximate XYZ primaries.

**Q4: Can you convert a grayscale image back to full color?**
A: No — grayscale loses color information. `gray_to_rgb` simply replicates the luminance across R, G, B channels.

## 12. Further Reading
- [Wikipedia: Color space](https://en.wikipedia.org/wiki/Color_space)
- [CIE 1931 color space](https://en.wikipedia.org/wiki/CIE_1931_color_space)
- [RGB to HSV conversion](https://en.wikipedia.org/wiki/HSL_and_HSV)
