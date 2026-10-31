# 🔍 Automatic PCB Defect Detection Using Python Image Processing

An image-processing-based system for detecting potential defects in Printed Circuit Boards (PCBs) using Python and OpenCV.

This project compares a defect-free reference PCB image with a test PCB image to identify differences and highlight potential defects. It also compares **Fixed Thresholding and Otsu Thresholding** to evaluate their performance.

## 📌 Project Overview

Printed Circuit Boards (PCBs) are essential components in electronic devices. Detecting manufacturing defects is important for maintaining product quality and reliability.

Manual PCB inspection can be time-consuming and may lead to inconsistent results. This project explores how traditional computer vision techniques can automate part of the inspection process.

The system uses image subtraction, thresholding, morphological operations, and contour detection to identify potential defect regions.

### 🎯 Objectives

- Develop an automated PCB defect detection system using Python.
- Compare a reference PCB image with a test PCB image.
- Detect potential defects using image subtraction.
- Compare Fixed Thresholding and Otsu Thresholding.
- Reduce image noise using morphological operations.
- Identify potential defect regions using contour detection.
- Evaluate detection performance using Precision, Recall, F1 Score, and IoU-based matching.
- Measure and compare processing time.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Image processing and defect detection |
| NumPy | Numerical operations and image arrays |
| Matplotlib | Image visualization |
| Pandas | Evaluation tables and CSV export |

## ⚙️ How It Works

The system follows these main steps:

```text
Reference PCB Image       Test PCB Image
         |                       |
         v                       v
      Grayscale Conversion and Gaussian Blur
                       |
                       v
                Image Subtraction
                       |
                       v
                Thresholding
                 /           \
                v             v
       Fixed Threshold     Otsu Threshold
                \             /
                 v           v
              Morphological Operations
                       |
                       v
                 Contour Detection
                       |
                       v
              Defect Region Detection
                       |
                       v
                Bounding Boxes
                       |
                       v
              Performance Evaluation
                       |
                       v
             Results and Visualization
```

### 1. Image Preprocessing

The reference and test PCB images are converted to grayscale. Gaussian blur is applied to reduce small variations and image noise.

### 2. Image Subtraction

The absolute difference between the two images is calculated.

Pixels with significant differences become candidates for defect detection.

### 3. Thresholding

Two thresholding methods are implemented.

**Fixed Thresholding**

Uses a manually selected threshold value to distinguish significant pixel differences from smaller variations.

**Otsu Thresholding**

Automatically selects a threshold based on the grayscale histogram of the difference image.

Both methods use the same subsequent processing steps to allow a comparison.

### 4. Morphological Operations

Morphological opening and closing are applied to improve the binary defect mask.

- Opening helps remove small noise regions.
- Closing helps fill small gaps and connect nearby pixels.

### 5. Contour Detection

Contours are extracted from the cleaned binary image. Regions smaller than the configured minimum area are ignored.

Bounding boxes are drawn around the remaining candidate defect regions.

### 6. Performance Evaluation

When ground-truth annotations are available, predicted defect boxes are compared with annotated defect locations using Intersection over Union (IoU).

The system calculates evaluation metrics and records the processing time for each thresholding method.

## 📂 Project Structure

```text
PCB-Defect-Detection-Using-Python/
│
├── main.py
├── README.md
├── requirements.txt
│
├── images/
│   ├── reference.jpg
│   ├── test.jpg
│   └── annotation.txt
│
└── outputs/
    ├── 01_reference.jpg
    ├── 02_test.jpg
    ├── 03_fixed_difference.jpg
    ├── 04_fixed_threshold.jpg
    ├── 05_fixed_cleaned_mask.jpg
    ├── 06_fixed_detection.jpg
    ├── 07_otsu_threshold.jpg
    ├── 08_otsu_cleaned_mask.jpg
    ├── 09_otsu_detection.jpg
    └── evaluation_results.csv
```

## 🚀 Installation and Setup

### Prerequisites

- Python 3.10 or a compatible newer version
- pip package manager
- A reference PCB image
- A corresponding test PCB image

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/PCB-Defect-Detection-Using-Python.git
```

Replace `YOUR-USERNAME` with your GitHub username.

### Step 2: Navigate to the Project

```bash
cd PCB-Defect-Detection-Using-Python
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

If you have not created `requirements.txt`, create one containing:

```text
opencv-python
numpy
matplotlib
pandas
```

Then install the packages using the command above.

### Step 4: Prepare the Images

Place your images in the `images` directory.

- `reference.jpg`: Defect-free reference PCB.
- `test.jpg`: PCB image to inspect.
- `annotation.txt`: Ground-truth defect annotations for evaluation.

The reference and test images should be correctly aligned and have the same original dimensions for reliable comparison.

### Step 5: Run the Program

```bash
python main.py
```

The program processes the images using both thresholding methods, displays the results, and saves the output images and evaluation table.

## 📊 Evaluation Metrics

The system uses the following metrics to assess detection performance.

| Metric | Description |
|---|---|
| True Positive (TP) | A predicted defect that successfully matches a ground-truth defect |
| False Positive (FP) | A predicted defect that does not match a ground-truth defect |
| False Negative (FN) | A ground-truth defect that the system fails to detect |
| Precision | Proportion of predicted defects that are correct |
| Recall | Proportion of actual defects that are detected |
| F1 Score | Harmonic mean of Precision and Recall |
| IoU | Measures the overlap between predicted and ground-truth bounding boxes |
| Processing Time | Time taken by the detection pipeline |

### Evaluation Formulas

**Precision**

Precision = TP / (TP + FP)

**Recall**

Recall = TP / (TP + FN)

**F1 Score**

F1 = 2 × Precision × Recall / (Precision + Recall)

**IoU**

IoU = Intersection Area / Union Area

The implementation also reports a custom detection score:

Detection Score = TP / (TP + FP + FN)

This score is labelled `Accuracy` in the current implementation. It is not conventional classification accuracy because true-negative regions are not counted.

## 📈 Results and Comparison

The program generates visual outputs for both thresholding methods.

## 🖼️ Visual Results

### Fixed Threshold Detection

![Fixed Threshold Detection](outputs/06_fixed_detection.jpg)

### Otsu Threshold Detection

![Otsu Threshold Detection](outputs/09_otsu_detection.jpg)

| Output | Purpose |
|---|---|
| Difference Image | Highlights differences between the reference and test images |
| Fixed Threshold Image | Shows the result of manually selected thresholding |
| Fixed Cleaned Mask | Shows the fixed-threshold mask after morphological operations |
| Fixed Detection | Displays detected regions using fixed thresholding |
| Otsu Threshold Image | Shows the result of automatic threshold selection |
| Otsu Cleaned Mask | Shows the cleaned Otsu mask |
| Otsu Detection | Displays detected regions using Otsu thresholding |

The `evaluation_results.csv` file contains the measured results for both methods.

The results can be used to compare detection counts, processing time, Precision, Recall, F1 Score, and the custom detection score.

Actual performance depends on image alignment, illumination, PCB characteristics, defect size, and the selected processing parameters.

## ⚠️ Limitations

- The system relies on a suitable reference PCB image.
- Differences in image alignment can produce false detections.
- Lighting variations may affect image subtraction.
- Small defects may be missed or removed during noise filtering.
- The method may struggle with complex backgrounds and substantial image variations.
- The current implementation uses traditional image processing rather than a trained machine-learning model.
- Reliable evaluation requires correctly formatted ground-truth annotations.

## 🔮 Future Improvements

Possible improvements include:

- Implementing image registration to compensate for alignment differences.
- Testing adaptive thresholding and additional image segmentation methods.
- Optimizing morphological operations and minimum-area filtering.
- Evaluating performance on a larger collection of annotated PCB images.
- Supporting individual PCB defect classification.
- Exploring machine-learning and deep-learning-based defect detection.
- Developing a graphical user interface for easier inspection.
- Building a real-time PCB inspection prototype.

## 📚 Dataset

The project can be tested using suitable reference/test PCB image pairs and corresponding defect annotations.

One possible research dataset is [DeepPCB](https://github.com/tangsanli5201/DeepPCB).

If DeepPCB or another third-party dataset is used, retain the original dataset attribution and follow its applicable licence and usage conditions.

## 👨‍💻 Author

**Oshan Bhawantha**

Electrical and Electronic Engineering Undergraduate

Interests: Embedded Systems, Robotics, PCB Design, and Computer Vision.

## 📄 License

This project is intended for educational and research purposes.

If you choose to distribute this project publicly, add a suitable open-source licence and ensure that the dataset and other included assets permit your intended use.
