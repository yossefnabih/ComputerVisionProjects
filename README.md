# Computer Vision Projects

A collection of practical computer-vision tools, from classical geometry and image processing to deep
learning. Each one solves a concrete problem end to end: document scanning, driver assistance, exam
grading, parking monitoring, measurement, camera processing, augmented reality, plant disease
screening, Arabic handwriting and traffic counting.

Every project is self-contained and ships with:
- **a command-line tool** you can run on your own photos or video
- **an evaluation script** that measures accuracy against exact ground truth, with ablations showing
  what each design choice contributes
- **a README** with results, method, known limitations and a demo GIF
- **pinned dependencies** (`requirements.txt`)

| # | Project | Area | Key techniques | Key result |
|---|---------|------|----------------|------------|
| 01 | [Document & ID Scanner](01-document-scanner) | Document imaging | Canny, contours + Hough corners, homography, shading removal, OCR → PDF | 97 % corner detection · OCR 14.8 % → 91.5 % |
| 02 | [Ring-Road Lane Detector](02-lane-detector) | Driver assistance | Adaptive paint mask, Canny, HoughLinesP, temporal tracking, departure warning | 110/110 frames correct (day + night) · warning F1 92–94 % |
| 03 | [Panorama Stitcher](03-panorama-stitcher) | Computational photography | SIFT, RANSAC, auto-ordering, cylindrical projection, multi-band blending | 6 photos → 180° panorama · 99–100 % sharpness kept |
| 05 | [Bubble-Sheet Exam Grader](05-bubble-sheet-grader) | Education / OMR | Marker homography, contour refinement, adaptive fill ratio, item analysis | 3,840/3,840 answers correct on 96 sheets · ambiguous marks flagged |
| 07 | [Smart Parking Occupancy](07-smart-parking) | Smart city / video analytics | Log-gradient edge energy, Otsu auto-threshold, hysteresis, MOG2 baseline | 99.3 % on a held-out clip (MOG2 alone: 42 %) |
| 08 | [Fruit & Produce Sizer](08-fruit-sizer) | Metrology / agri-tech | Camera calibration, ArUco + solvePnP, GrabCut, 3-D spheroid fit to silhouette rays | 0.30 mm mean error (flat method: 12.5 mm) |
| 11 | [Build-Your-Own ISP Web Demo](11-isp-web-demo) | Camera pipeline | Unprocessing, Malvar-He-Cutler demosaic, auto white balance, CCM, Gradio app | every stage scored vs ground truth |
| 12 | [AR Campus Guide](12-ar-campus-guide) | Augmented reality | ArUco board, solvePnP, pose disambiguation, One-Euro filter, 3-D overlay | overlay within 0.7–0.9 px (median), 0 pose flips |
| 13 | [Tomato Leaf Disease Classifier](13-leaf-disease-classifier) | Agri-tech / deep learning | Colour/texture + SVM baseline, CNN, background-swap augmentation, Grad-CAM | field-background accuracy 27 % → 79 % |
| 14 | [Arabic Handwritten Character Reader](14-arabic-character-classifier) | OCR / deep learning | Size normalisation, HOG + SVM baseline, CNN, connected-component word reader | 96.5 % on unseen writers (published: 94.9 %) |
| 16 | [Junction Vehicle Counter & Classifier](16-junction-vehicle-counter) | Traffic analytics | MOG2 + shadow removal, Hungarian tracking, ground-plane homography, CNN on crops | totals within 1–2 % · 86–90 % types correct · speed ±4–5 km/h |

## Built with
Python · OpenCV · NumPy · SciPy · scikit-image · scikit-learn · Gradio · TensorFlow/Keras

## Author
**Youssef Ahmed Nabih**, Computer Systems Engineer · [GitHub](https://github.com/yossefnabih)

Licensed under the [MIT License](LICENSE).
