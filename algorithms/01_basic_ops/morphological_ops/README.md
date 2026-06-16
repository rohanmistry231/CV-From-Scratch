# Morphological Operations

> **Category:** 01_basic_ops

---

## 1. One-Line Summary
Apply morphological transformations (erosion, dilation, opening, closing, and derivatives) to binary or grayscale images using a structuring element.

## 2. Intuition
Morphological operations probe an image with a small shape (structuring element). Erosion shrinks foreground regions, dilation grows them. Combining them in sequence (opening = erosion + dilation, closing = dilation + erosion) removes small objects or fills holes.

## 3. The Math
- **Erosion**: `(A ⊖ B)(x,y) = min{A(x+dx, y+dy) for (dx,dy) in B}`
- **Dilation**: `(A ⊕ B)(x,y) = max{A(x+dx, y+dy) for (dx,dy) in B}`
- **Opening**: `A ∘ B = (A ⊖ B) ⊕ B`
- **Closing**: `A ∙ B = (A ⊕ B) ⊖ B`
- **Gradient**: `G = (A ⊕ B) - (A ⊖ B)`
- **Top hat**: `T = A - (A ∘ B)`
- **Black hat**: `H = (A ∙ B) - A`

## 4. Pseudocode
```
create_kernel(size, shape):
    if shape == "cross": set center row and column
    if shape == "rectangle": fill all
    if shape == "ellipse": fill based on ellipse equation

erode(image):
    for each pixel:
        result = min(image[patch] where kernel==1)

dilate(image):
    for each pixel:
        result = max(image[patch] where kernel==1)

opening(image): dilate(erode(image))
closing(image): erode(dilate(image))
```

## 5. Assumptions & When to Use
- Binary images (0/1) for classical morphology; grayscale uses min/max
- Structuring element should match object shape being processed
- Use erosion to remove thin protrusions, dilation to fill gaps
- Opening removes small bright spots; closing fills small dark holes

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Simple, deterministic, geometric | Only works well on well-segmented binary images |
| Opening/closing are idempotent (applying again does nothing) | Sensitive to structuring element choice |
| Gradient highlights object boundaries | Not suitable for natural images directly |
| Top/black hat useful for uneven illumination | |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Erosion / Dilation | O(H*W*k²) | O(H*W) |
| Opening / Closing | O(H*W*k²) | O(H*W) |
| Gradient / Top hat / Black hat | O(H*W*k²) | O(H*W) |

## 8. Hyperparameters
- `kernel_size`: Size of the structuring element (odd integer)
- `kernel_shape`: `"cross"`, `"rectangle"`, or `"ellipse"`

## 9. Implementation Notes
- Binary images use uint8 with values 0 and 1
- Grayscale images use min/max operations over the kernel footprint
- For gradient, top hat, and black hat, the result is cast to float for signed output
- The kernel is applied as a binary mask (non-zero entries define the neighborhood)

## 10. How to Run
```
python algorithms/_01_basic_ops/morphological_ops/example.py
```

## 11. Interview Q&A
**Q1: What is the difference between erosion and dilation?**
A: Erosion replaces a pixel with the minimum value in its neighborhood (shrinks foreground), dilation replaces with the maximum (expands foreground).

**Q2: Why is opening useful in document image processing?**
A: Opening removes small bright noise dots and thin lines while preserving larger text regions. It's also used to separate connected objects.

**Q3: What does it mean that opening and closing are idempotent?**
A: Applying the same operation multiple times produces the same result as applying it once. E.g., `opening(opening(img)) == opening(img)`.

**Q4: How would you remove both small bright spots and small dark holes?**
A: Apply opening to remove bright spots, then closing to fill the holes: `closing(opening(img))`.

## 12. Further Reading
- [Wikipedia: Mathematical morphology](https://en.wikipedia.org/wiki/Mathematical_morphology)
- [OpenCV: Morphological transformations](https://docs.opencv.org/master/d9/d61/tutorial_py_morphological_ops.html)
- [Image Processing, Analysis, and Machine Vision (Sonka et al.)](https://www.springer.com/gp/book/9781133593607)
