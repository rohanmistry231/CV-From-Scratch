# Feature Matcher

> **Category:** 07 Feature Matching

---

## 1. One-Line Summary
A class that matches feature descriptors between two sets using L2 or Hamming distance, with support for Lowe's ratio test.

## 2. Intuition
After extracting descriptors from two images, we need to know which points correspond. The simplest strategy is to take each descriptor from the first set and find its closest neighbor in the second set by some distance metric.

## 3. The Math
**L2 distance**: $\|d_1 - d_2\|_2 = \sqrt{\sum_{i}(d_{1i} - d_{2i})^2}$

**Hamming distance**: number of positions where binary vectors differ: $\sum_i [d_{1i} \neq d_{2i}]$

**Lowe's ratio test**: keep match if $\frac{\text{best distance}}{\text{second best distance}} < \text{ratio}$

## 4. Pseudocode
```
for each descriptor d1 in desc1:
    compute distances from d1 to all desc2
    find index of minimum distance
    store match (idx1, idx2, distance)
```

## 5. Assumptions & When to Use
- Descriptors must have compatible dimensionality within each set
- L2 works for floating-point descriptors (SIFT, SURF); Hamming for binary (ORB, BRIEF)
- Ratio test assumes distinctiveness — fails on repetitive textures

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Simple and fast for small sets | Brute-force O(NM) — not scalable |
| Two distance metrics supported | No spatial verification |
| Ratio test improves precision | Threshold sensitive |

## 7. Time & Space Complexity
- **Time**: O(NM) naive matching, O(N log M) with KD-tree / FLANN
- **Space**: O(N + M) for descriptors, O(N) for match list

## 8. Hyperparameters
- `norm_type`: distance metric selection
- `k`: number of nearest neighbors for KNN
- `ratio`: Lowe's ratio test threshold (typical 0.7–0.8)

## 9. Implementation Notes
- Uses exhaustive (brute-force) search for simplicity
- Hamming distance expects binary descriptors (0s and 1s)
- Ratio test requires at least 2 neighbors per descriptor

## 10. How to Run
```
cd CV-From-Scratch
python -m algorithms.feature_matcher.example
```

## 11. Interview Q&A

**Q: Why does Lowe's ratio test work?**
A: Distinctive features have a uniquely close match; ambiguous features have two similarly close matches. A low ratio filters out ambiguous matches.

**Q: When would you use Hamming over L2?**
A: When descriptors are binary (ORB, BRIEF, BRISK) — Hamming is much faster (XOR + popcount) and more appropriate than L2 on binary vectors.

**Q: What's the main limitation of brute-force matching?**
A: O(NM) complexity is prohibitive for large descriptor sets. Use approximate nearest neighbor (FLANN) or spatial indexing.

**Q: How would you make matching rotation-invariant?**
A: This is handled at the descriptor extraction stage, not matching. The matcher assumes descriptors are already invariant to the desired transformations.

## 12. Further Reading
- Lowe, "Distinctive Image Features from Scale-Invariant Keypoints" (2004)
- Mikolajczyk & Schmid, "A Performance Evaluation of Local Descriptors" (2005)
