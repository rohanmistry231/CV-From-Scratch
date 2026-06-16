# Connected Components

> **Category:** 05 — Image Segmentation

---

## 1. One-Line Summary

Assign a unique integer label to each connected region of foreground pixels in a binary image using a two-pass algorithm.

## 2. Intuition

Scan the image twice: the first pass assigns provisional labels and records equivalences (two labels that belong to the same component); the second pass replaces provisional labels with their final, merged labels.

## 3. The Math

**Connectivity:** Two pixels are connected if they are adjacent vertically/horizontally (4-connectivity) or also diagonally (8-connectivity).

**Union-Find:** Equivalence resolution uses a disjoint-set forest (with path compression) to merge equivalent labels in near-constant time.

## 4. Pseudocode

```
# Pass 1
for each pixel p in raster order:
    if p is background: continue
    neighbors = labels of already-visited connected neighbors
    if no neighbor is labeled:
        assign new provisional label
    else:
        assign min(neighbors), record equivalences

# Pass 2
for each pixel p:
    replace provisional label with its root label
```

## 5. Assumptions & When to Use

- Binary input (foreground/background).
- Good for object counting, blob analysis, and region property extraction.

## 6. Pros & Cons

| Pros | Cons |
|------|------|
| Simple and fast | Only works on binary images |
| Deterministic result | 8-connectivity can merge diagonally adjacent objects |
| Provides per-component stats | Two-pass can be memory-intensive for very large images |

## 7. Time & Space Complexity

- **Time:** \( O(HW) \) — two linear passes, near-constant union-find operations.
- **Space:** \( O(HW) \) for the label image + \( O(k) \) for the equivalence table, where \( k \) is the number of provisional labels.

## 8. Hyperparameters

- `connectivity` — `4` or `8`.

## 9. Implementation Notes

- Foreground is any nonzero pixel.
- Union-find uses simple path compression (no rank heuristic) to keep the code minimal.
- The `label_stats` method computes area (pixel count) and centroid (mean y, x).

## 10. How to Run

```bash
python algorithms/05_image_segmentation/connected_components/example.py
```

## 11. Interview Q&A

**Q1: Why do we need two passes?**
A1: The first pass can't know future equivalences; the second pass resolves them to produce a consistent labeling.

**Q2: What is the difference between 4- and 8-connectivity?**
A2: 4-connectivity considers only N/S/E/W neighbors; 8-connectivity also includes diagonals (NE/NW/SE/SW).

**Q3: How does union-find help?**
A3: It stores equivalence mappings (label A = label B) in a tree structure, allowing fast lookups and merges. Path compression flattens the tree for subsequent lookups.

**Q4: Can this be extended to grayscale images?**
A4: Not directly — grayscale requires a threshold or similarity criterion first. The standard approach is to binarize, then label.

## 12. Further Reading

- [Rosenfeld, A. — Connectivity in Digital Pictures (1970)](https://doi.org/10.1145/321035.321040)
- [Two-pass Connected Component Labeling — Wikipedia](https://en.wikipedia.org/wiki/Connected-component_labeling)
- [scikit-image `measure.label`](https://scikit-image.org/docs/stable/api/skimage.measure.html#label)
