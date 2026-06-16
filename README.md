# CV From Scratch

### Every Computer Vision Algorithm, Implemented From Scratch in Python.

> **The only repo you need to understand how computer vision works under the hood.**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)]()
[![NumPy](https://img.shields.io/badge/NumPy-only-orange.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)]()
[![Algorithms](https://img.shields.io/badge/Algorithms-34-purple.svg)]()

---

## What Is This?

This is a **comprehensive, interview-ready** collection of **34 computer vision algorithms** — all coded from scratch using only Python and NumPy. No OpenCV. No Pillow. No scikit-image. Just pure math turned into working code.

Every algorithm comes with:

- **Clean Python implementation** — class-based, well-typed, importable
- **README with theory** — intuition, math, pseudocode, complexity analysis
- **Runnable example** — demo on synthetic image data with printed output
- **Interview Q&A** — real questions you'll face, with crisp answers

---

## Repository Structure

```
cv-from-scratch/
│
├── README.md
├── pyproject.toml
├── requirements.txt
├── LICENSE
│
├── utils/
│   ├── metrics.py
│   ├── preprocessing.py
│   └── image_utils.py          ← image I/O, conversion, kernel creation
│
└── algorithms/
    ├── 01_basic_ops/            ← 5 algorithms
    ├── 02_edge_detection/       ← 4 algorithms
    ├── 03_feature_detection/    ← 4 algorithms
    ├── 04_feature_description/  ← 4 algorithms
    ├── 05_image_segmentation/   ← 4 algorithms
    ├── 06_geometric_transforms/ ← 3 algorithms
    ├── 07_feature_matching/     ← 3 algorithms
    ├── 08_motion_analysis/      ← 4 algorithms
    └── 09_advanced/             ← 3 algorithms
```

---

## Full Algorithm Index

### 1. Basic Image Operations
| # | Algorithm | Description |
|---|-----------|-------------|
| 1 | Color Converter | RGB ↔ Gray, RGB ↔ HSV, RGB → LAB |
| 2 | Histogram Equalizer | Global equalization + CLAHE |
| 3 | Image Filter | Gaussian blur, median filter, bilateral filter, convolution |
| 4 | Morphological Ops | Erosion, dilation, opening, closing, gradient, top/black hat |
| 5 | Image Pyramid | Gaussian pyramid, Laplacian pyramid, reconstruction |

### 2. Edge Detection
| # | Algorithm | Description |
|---|-----------|-------------|
| 6 | Sobel Edge | Sobel, Prewitt, Scharr gradient operators |
| 7 | Canny Edge | Full Canny: NMS, double threshold, hysteresis |
| 8 | Laplacian Edge | Laplacian, LoG, zero-crossing, DoG |
| 9 | Hough Transform | Line detection, circle detection, probabilistic Hough |

### 3. Feature Detection
| # | Algorithm | Description |
|---|-----------|-------------|
| 10 | Harris Corner | Harris corner detector with NMS |
| 11 | Shi-Tomasi | Good features to track (min eigenvalue) |
| 12 | Blob Detector | LoG scale-space blob detection |
| 13 | FAST Corner | Features from Accelerated Segment Test |

### 4. Feature Description
| # | Algorithm | Description |
|---|-----------|-------------|
| 14 | HOG Descriptor | Histogram of Oriented Gradients |
| 15 | SIFT Descriptor | 128-dim SIFT descriptor (simplified) |
| 16 | ORB Descriptor | Multi-scale FAST + rBRIEF (256-bit) |
| 17 | BRIEF Descriptor | Binary robust independent elementary features |

### 5. Image Segmentation
| # | Algorithm | Description |
|---|-----------|-------------|
| 18 | Otsu Threshold | Optimal global thresholding |
| 19 | Adaptive Threshold | Local mean/Gaussian thresholding |
| 20 | Watershed | Marker-based watershed segmentation |
| 21 | Connected Components | Two-pass labeling with 4/8 connectivity |

### 6. Geometric Transforms
| # | Algorithm | Description |
|---|-----------|-------------|
| 22 | Affine Transform | Rotation, scaling, translation, shearing |
| 23 | Perspective Transform | Homography estimation (DLT) + warping |
| 24 | Image Resampler | Nearest, bilinear, bicubic, Lanczos interpolation |

### 7. Feature Matching
| # | Algorithm | Description |
|---|-----------|-------------|
| 25 | Feature Matcher | Brute-force matching, kNN, Lowe's ratio test |
| 26 | RANSAC | Robust homography estimation with outlier rejection |
| 27 | Image Stitcher | Panorama stitching with blending |

### 8. Motion Analysis
| # | Algorithm | Description |
|---|-----------|-------------|
| 28 | Lucas-Kanade Optical Flow | Dense optical flow with pyramid refinement |
| 29 | Background Subtractor | Running Gaussian, MoG foreground detection |
| 30 | MeanShift Tracker | Color histogram-based object tracking |
| 31 | Kalman Tracker | State estimation for object tracking |

### 9. Advanced
| # | Algorithm | Description |
|---|-----------|-------------|
| 32 | Viola-Jones Detector | Haar-like features, integral image, AdaBoost cascade |
| 33 | Template Matcher | NCC, CCORR, SQDIFF, multi-scale matching |
| 34 | Image Restoration | Denoising, Wiener deconvolution, inpainting |

---

## Getting Started

```bash
git clone https://github.com/rohanmistry231/cv-from-scratch.git
cd cv-from-scratch
pip install -r requirements.txt

cd algorithms/01_basic_ops/image_filter/
python example.py
```

---

## Rules of This Repo

| Rule | Why |
|---|---|
| **No CV library in algorithm code** | The whole point is learning what's inside the box |
| **NumPy only** | Vectorized math is how real implementations work |
| **Every algo has a README** | Code without explanation teaches nothing |
| **Every README has interview Q&A** | Make your study immediately useful |
| **Synthetic test images** | No external data dependencies |

---

## License

MIT — use it, learn from it, build on it.

---

> *"You don't truly understand an algorithm until you can implement it from scratch."*
