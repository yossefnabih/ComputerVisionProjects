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
| 07 | Smart Parking Occupancy | 2 | MOG2, per-bay ROIs, temporal smoothing | _coming soon_ |
| 08 | Fruit & Produce Sizer | 2 | Camera calibration, solvePnP, GrabCut, metric measurement | _coming soon_ |
| 11 | Build-Your-Own-ISP Demo | 2 | Black level, demosaicing, white balance, gamma, Gradio | _coming soon_ |
| 12 | AR Campus Guide | 2 | Calibration, ArUco, solvePnP, pose overlay | _coming soon_ |
| 13 | Leaf-Disease Classifier | 3 | Color/texture + kNN baseline vs transfer-learned CNN | _coming soon_ |
| 14 | Arabic Character Classifier | 3 | Binarization, connected components, CNN | _coming soon_ |
| 16 | Junction Vehicle Counter | 3 | MOG2, line-crossing counter, CNN classifier | _coming soon_ |
| 18 | Medical Screening Classifier | 3 | Transfer learning, precision/recall, occlusion maps | _coming soon_ |

Project numbers follow the course's project catalog.

## Built with
Python · OpenCV · NumPy · PyTorch/TensorFlow · Gradio

## Author
**Youssef Ahmed Nabih** — Computer Systems Engineering, MSA University (with the University of Greenwich)
