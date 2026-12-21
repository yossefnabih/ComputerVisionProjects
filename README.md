# Computer Vision Projects

Portfolio of computer-vision projects built for **CSE381/CSE5635 Computer Vision** at MSA University
(Prof. Ghada Abdelhady), from classical image processing to deep learning.
Each folder is a self-contained project with its own README, `requirements.txt` and demo.

| # | Project | Tier | Key techniques | Key result |
|---|---------|------|----------------|------------|
| 01 | [Document & ID Scanner](01-document-scanner) | 1 | Canny, contours + Hough corners, homography, shading removal, OCR → PDF | 97 % corner detection · OCR 14.8 % → 91.5 % |
| 02 | [Ring-Road Lane Detector](02-lane-detector) | 1 | Adaptive paint mask, Canny, HoughLinesP, temporal tracking, departure warning | 110/110 frames correct (day + night) · warning F1 92–94 % |
| 03 | [Panorama Stitcher](03-panorama-stitcher) | 1 | SIFT, RANSAC, auto-ordering, cylindrical projection, multi-band blending | 6 photos → 180° panorama · 99–100 % sharpness kept |
| 05 | [Bubble-Sheet Exam Grader](05-bubble-sheet-grader) | 1 | Marker homography, contour refinement, adaptive fill ratio, item analysis | 3,840/3,840 answers correct on 96 sheets · ambiguous marks flagged |
| 07 | [Smart Parking Occupancy](07-smart-parking) | 2 | Log-gradient edge energy, Otsu auto-threshold, hysteresis, MOG2 baseline | 99.3 % on a held-out clip (MOG2 alone: 42 %) |
| 08 | [Fruit & Produce Sizer](08-fruit-sizer) | 2 | Lab 8 calibration, ArUco + solvePnP, GrabCut, 3-D spheroid fit to silhouette rays | 0.30 mm mean error (flat method: 12.5 mm) |
| 11 | [Build-Your-Own ISP Web Demo](11-isp-web-demo) | 2 | Unprocessing, Malvar-He-Cutler demosaic, auto white balance, CCM, Gradio app | every stage scored vs ground truth |
| 12 | [AR Campus Guide](12-ar-campus-guide) | 2 | ArUco board, solvePnP, pose disambiguation, One-Euro filter, 3-D overlay | overlay within 0.7–0.9 px (median), 0 pose flips |
| 13 | Leaf-Disease Classifier | 3 | Color/texture + kNN baseline vs transfer-learned CNN | _coming soon_ |
| 14 | Arabic Character Classifier | 3 | Binarization, connected components, CNN | _coming soon_ |
| 16 | Junction Vehicle Counter | 3 | MOG2, line-crossing counter, CNN classifier | _coming soon_ |
| 18 | Medical Screening Classifier | 3 | Transfer learning, precision/recall, occlusion maps | _coming soon_ |

Project numbers follow the course's project catalog.

## Built with
Python · OpenCV · NumPy · PyTorch/TensorFlow · Gradio

## Author
**Youssef Ahmed Nabih** — Computer Systems Engineering, MSA University (with the University of Greenwich)
