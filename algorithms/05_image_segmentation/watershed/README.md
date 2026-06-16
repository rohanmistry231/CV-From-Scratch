# Watershed Segmentation

> **Category:** 05 — Image Segmentation

---

## 1. One-Line Summary

Segment an image by flooding a topographic surface (gradient magnitude) from markers, assigning each pixel to the first marker it touches.

## 2. Intuition

Think of the image gradient as a landscape — high gradients are ridges, low gradients are valleys. "Flooding" from marker points fills basins until they meet at ridge lines, producing segment boundaries along edges.

## 3. The Math

1. Gradient magnitude: \( G = \sqrt{G_x^2 + G_y^2} \) where \( G_x, G_y \) are computed via central differences.
2. Sort all pixels by their gradient value (ascending).
3. Initialize each marker with a unique label.
4. Process pixels in order: assign each unlabeled pixel the label of its lowest-labeled neighbor.
5. When two different labels meet, that pixel becomes a watershed boundary.

## 4. Pseudocode

```
grad = gradient_magnitude(image)
if markers is None:
    markers = local_minima(grad)
labels = markers.copy()
for pixel in sorted_pixels_by_gradient:
    neighbor_labels = unique(labels[neighbors(pixel)])
    if len(neighbor_labels) == 1:
        labels[pixel] = neighbor_label
    elif len(neighbor_labels) > 1:
        labels[pixel] = min(neighbor_labels)  # boundary pixel
```

## 5. Assumptions & When to Use

- Objects are separated by intensity edges.
- Good for touching/overlapping objects (cells, particles).
- Requires markers to avoid over-segmentation.

## 6. Pros & Cons

| Pros | Cons |
|------|------|
| Handles touching objects well | Sensitive to noise (over-segmentation) |
| Closed, connected boundaries | Marker placement is critical |
| Works on any dimensional data | Computationally expensive on large images |

## 7. Time & Space Complexity

- **Time:** \( O(HW \log HW) \) due to sorting pixels by gradient.
- **Space:** \( O(HW) \) for labels, gradient, and sorted indices.

## 8. Hyperparameters

- `markers` — seed points (user-provided or auto-detected local minima).
- No other tunable parameters in this implementation.

## 9. Implementation Notes

- Gradient is computed with `np.gradient` (central differences).
- Auto-markers are pixels that are 3×3 local minima significantly below the local mean.
- Flooding loops over sorted pixel indices; this is a simplified (not hierarchical) watershed.

## 10. How to Run

```bash
python algorithms/05_image_segmentation/watershed/example.py
```

## 11. Interview Q&A

**Q1: What causes over-segmentation in watershed?**
A1: Too many local minima (noise, texture). The solution is to smooth the gradient or use marker-controlled watershed.

**Q2: How does the marker-controlled watershed differ from the standard one?**
A2: Instead of using every local minimum as a seed, the user provides markers, greatly reducing over-segmentation.

**Q3: Why sort pixels by gradient value?**
A3: Flooding from low-gradient regions first ensures that flat areas fill before edges, mimicking the physical water-filling process.

**Q4: What is a watershed boundary?**
A4: A pixel where two different labels meet during flooding — it becomes a "dam" separating the basins.

## 12. Further Reading

- [Beucher, S. — The Watershed Transformation (1992)](https://www.researchgate.net/publication/2573078_The_Watershed_Transformation)
- [scikit-image watershed docs](https://scikit-image.org/docs/stable/api/skimage.segmentation.html#watershed)
- [OpenCV: Image Segmentation with Watershed](https://docs.opencv.org/master/d3/db4/tutorial_py_watershed.html)
