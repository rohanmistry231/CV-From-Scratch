# Viola-Jones Detector

> **Category:** 09 Advanced
---
## 1. One-Line Summary
A simplified face detection algorithm that uses Haar-like features and AdaBoost to build a cascade of weak classifiers for object detection.

## 2. Intuition
Instead of scanning an image pixel-by-pixel with a single complex classifier, Viola-Jones computes simple rectangular features very quickly using an integral image, then lets AdaBoost select the most discriminative features. The cascade structure rejects obvious non-faces early, making detection extremely fast.

## 3. The Math
**Integral image**: \( ii(x,y) = \sum_{x' \le x, y' \le y} i(x',y') \) — any rectangle sum requires only 4 array lookups.

**Haar-like features**: Differences between sums of adjacent rectangular regions (edge, line, four-rectangle patterns).

**AdaBoost**: Combines weak classifiers \( h_t(x) \) into a strong classifier:
\[
H(x) = \operatorname{sign}\left(\sum_{t=1}^{T} \alpha_t h_t(x)\right)
\]
where \( \alpha_t = \frac{1}{2}\ln\left(\frac{1-\epsilon_t}{\epsilon_t}\right) \) and \( \epsilon_t \) is the weighted error.

## 4. Pseudocode
```
ii = integral_image(image)
features = generate_haar_features(ii)  # all positions, scales
classifiers = adaboost(features, labels, T)
for each scale and window position:
    score = sum(alpha_t * h_t(patch_features))
    if score > 0: keep as detection
apply non-maximum suppression
return bounding boxes
```

## 5. Assumptions & When to Use
- Objects have consistent orientation and scale
- Positive examples share common rectangular contrast patterns (e.g., eyes darker than forehead)
- Not suitable for rotated or heavily occluded objects

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Extremely fast inference with cascade | Requires many positive training examples |
| Integral image makes feature computation O(1) | Sensitive to lighting variations |
| AdaBoost selects most useful features | Not rotation-invariant |

## 7. Time & Space Complexity
- **Training**: \( O(T \cdot N \cdot F) \) where T = classifiers, N = samples, F = features
- **Detection**: \( O(S \cdot W \cdot H) \) where S = scales, per-scale O(1) feature eval
- **Space**: \( O(HW) \) for integral image + \( O(F) \) for features

## 8. Hyperparameters
- `num_classifiers`: number of weak learners to select
- `scale_factor`: ratio between successive detection scales (1.1–1.5)
- `min_neighbors`: minimum overlapping detections to keep a window

## 9. Implementation Notes
- This is a simplified educational version, not production-grade
- Haar features are computed exhaustively (not sampled)
- Weak classifiers use a single-threshold decision stump
- Nearest-neighbor resize used for multi-scale detection

## 10. How to Run
```bash
python algorithms/09_advanced/viola_jones/example.py
```

## 11. Interview Q&A
**Q1: Why is the integral image important for Viola-Jones?**
A1: It enables O(1) computation of any rectangle sum, which is essential since hundreds of thousands of Haar features are evaluated per window.

**Q2: How does the cascade improve speed?**
A2: Early stages use very few features to reject obvious non-faces; only windows that pass all stages reach the full classifier. Most windows are rejected after 1–2 stages.

**Q3: Why does AdaBoost use weighted training?**
A3: After each round, misclassified samples get higher weight, forcing the next weak classifier to focus on hard examples.

**Q4: What types of Haar features exist?**
A4: Two-rectangle (edge) features, three-rectangle (line) features, and four-rectangle features — each captures different contrast patterns.

## 12. Further Reading
- Viola & Jones, "Rapid Object Detection using a Boosted Cascade of Simple Features" (2001)
- Viola & Jones, "Robust Real-Time Face Detection" (2004)
- OpenCV Cascade Classifier documentation
