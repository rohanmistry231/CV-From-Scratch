# Template Matcher

> **Category:** 09 Advanced
---
## 1. One-Line Summary
Slide a template over an image and compute a similarity score at every position to locate the best match.

## 2. Intuition
Think of template matching as a 2D convolution where the kernel is the template itself. At each position, the overlap between the template and the image patch is measured. The location with the highest (or lowest, depending on method) score is where the template best fits.

## 3. The Math
**SQDIFF** (Sum of Squared Differences):
\[
R(x,y) = -\sum_{i,j} \big(I(x+i,y+j) - T(i,j)\big)^2
\]

**CCORR** (Cross-Correlation):
\[
R(x,y) = \sum_{i,j} I(x+i,y+j) \cdot T(i,j)
\]

**NCC** (Normalized Cross-Correlation):
\[
R(x,y) = \frac{\sum (I-\bar{I})(T-\bar{T})}{\sqrt{\sum (I-\bar{I})^2 \sum (T-\bar{T})^2}}
\]

## 4. Pseudocode
```
for each (y, x) in image where template fits:
    patch = image[y:y+h, x:x+w]
    result[y,x] = similarity(patch, template)
return result
```

## 5. Assumptions & When to Use
- Template is not rotated or scaled (use multi-scale for scale invariance)
- Image has consistent lighting (NCC handles contrast changes)
- Template appears at least once in the image

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Simple, no training required | Not rotation-invariant |
| Works for any object with a known pattern | Sensitive to scale changes (without multi-scale) |
| NCC is robust to linear lighting changes | Computationally expensive for large templates |

## 7. Time & Space Complexity
- **Time**: \( O((H-h+1)(W-w+1) \cdot h \cdot w) \)
- **Space**: \( O(HW) \) for result map

## 8. Hyperparameters
- `method`: 'sqdiff', 'ccorr', or 'ncc'
- `scale_range` / `n_scales`: for multi-scale matching

## 9. Implementation Notes
- NCC is invariant to linear brightness/contrast changes
- SQDIFF returns negative values in result map (max response = best)
- Multi-scale resize uses bilinear interpolation

## 10. How to Run
```bash
python algorithms/09_advanced/template_matcher/example.py
```

## 11. Interview Q&A
**Q1: Why is NCC preferred over CCORR?**
A1: NCC normalizes for local mean and variance, making it robust to lighting changes that would throw off plain cross-correlation.

**Q2: What happens if the template does not appear in the image?**
A2: The best match location will still be returned, but the score will be low. A threshold on the score can be used to decide if a match exists.

**Q3: How would you make template matching rotation-invariant?**
A3: Generate rotated versions of the template and match each, or use feature-based matching (SIFT/ORB) instead.

**Q4: What is the computational bottleneck?**
A4: The nested sliding-window loop. For large images or templates, use FFT-based correlation for O(N log N) performance.

## 12. Further Reading
- OpenCV template matching tutorial
- Lewis, "Fast Normalized Cross-Correlation" (1995)
- Brunelli, "Template Matching Techniques in Computer Vision" (2009)
