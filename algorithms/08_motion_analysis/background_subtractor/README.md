# Background Subtractor

> **Category:** 08 Motion Analysis

---

## 1. One-Line Summary
Separates foreground (moving) objects from a static background using a running Gaussian average model.

## 2. Intuition
A scene's background changes slowly (lighting, camera noise) while foreground objects move quickly. By maintaining a running average and variance, pixels that deviate significantly from the model are labeled as foreground.

## 3. The Math
**Running mean**: $\mu_t = (1 - \alpha) \mu_{t-1} + \alpha \cdot I_t$

**Running variance**: $\sigma^2_t = (1 - \alpha) \sigma^2_{t-1} + \alpha (I_t - \mu_t)^2$

**Foreground decision**: $|I_t - \mu_t| > T$

## 4. Pseudocode
```
if first frame:
    background = frame
else:
    diff = |frame - background|
    foreground = diff > threshold
    update mean: background += lr * (frame - background)
    update var:  var = (1-lr)*var + lr * diff**2
return foreground
```

## 5. Assumptions & When to Use
- Static camera
- Relatively constant lighting
- Background appears more frequently than foreground

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Fast, real-time capable | Falls with sudden lighting changes |
| Adaptive to slow changes | Cannot handle multimodal backgrounds (waving trees) |
| Low memory footprint | Ghosting when objects stop moving |

## 7. Time & Space Complexity
- **Time**: O(HW) per frame
- **Space**: O(HW) for mean + variance models

## 8. Hyperparameters
- `learning_rate`: adaptation speed (higher = faster but noisier)
- `threshold`: sensitivity to foreground
- `history`: frames used for initialization

## 9. Implementation Notes
- Handles both grayscale and RGB (converts to grayscale automatically)
- MoG2 wrapper is simplified to single Gaussian for this implementation
- First frame initializes background model

## 10. How to Run
```
cd CV-From-Scratch
python -m algorithms.background_subtractor.example
```

## 11. Interview Q&A

**Q: Why use a running average instead of frame differencing?**
A: Running average adapts to gradual lighting changes. Frame differencing is simpler but produces holes when objects stop moving.

**Q: What is the main failure mode of running Gaussian?**
A: Multimodal backgrounds (waving trees, water, escalators). MoG (Mixture of Gaussians) solves this with multiple distributions per pixel.

**Q: How do you initialize the background?**
A: First frame directly used as initial mean. Variance is set to a default (30). Median initialization over N frames works better for busy scenes.

**Q: What is the ghosting effect?**
A: When a foreground object becomes stationary and becomes part of the background, its previous location appears as a "ghost" foreground for a while until the model adapts.

## 12. Further Reading
- Stauffer & Grimson, "Adaptive Background Mixture Models for Real-Time Tracking" (1999)
- Zivkovic, "Improved Adaptive Gaussian Mixture Model for Background Subtraction" (2004)
