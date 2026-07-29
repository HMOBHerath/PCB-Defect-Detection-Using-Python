import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
import time


#File paths
reference_path = "images/reference.jpg"
test_path = "images/test.jpg"
annotation_path = "images/annotation.txt"
output_folder = "outputs"

os.makedirs(output_folder, exist_ok=True)

#Settings
FIXED_THRESHOLD_VALUE = 30
MIN_DEFECT_AREA = 50
IOU_THRESHOLD = 0.15

#Read images
reference = cv2.imread(reference_path)
test = cv2.imread(test_path)

if reference is None:
    print("Reference image not found. Check images/reference.jpg")
    exit()

if test is None:
    print("Test image not found. Check images/test.jpg")
    exit()

#Resize test image to match reference image
test = cv2.resize(test, (reference.shape[1], reference.shape[0]))

#Load ground-truth annotation boxes
def load_ground_truth_boxes(file_path):
    """
    Reads DeepPCB annotation file.
    Format:
    x1,y1,x2,y2,type
    """
    boxes = []

    if not os.path.exists(file_path):
        print("Annotation file not found. Evaluation will be skipped.")
        return boxes

    with open(file_path, "r") as file:
        lines = file.readlines()

    for line in lines:
        line = line.strip()

        if line == "":
            continue

        line = line.replace(",", " ")
        parts = line.split()

        if len(parts) >= 5:
            x1 = int(float(parts[0]))
            y1 = int(float(parts[1]))
            x2 = int(float(parts[2]))
            y2 = int(float(parts[3]))
            defect_type = int(float(parts[4]))

            boxes.append({
                "box": [x1, y1, x2, y2],
                "type": defect_type
            })

    return boxes


ground_truth_boxes = load_ground_truth_boxes(annotation_path)


#IoU calculation
def calculate_iou(boxA, boxB):
    """
    Calculates Intersection over Union between two boxes.
    Each box format:
    [x1, y1, x2, y2]
    """

    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    intersection_width = max(0, xB - xA)
    intersection_height = max(0, yB - yA)
    intersection_area = intersection_width * intersection_height

    boxA_area = max(0, boxA[2] - boxA[0]) * max(0, boxA[3] - boxA[1])
    boxB_area = max(0, boxB[2] - boxB[0]) * max(0, boxB[3] - boxB[1])

    union_area = boxA_area + boxB_area - intersection_area

    if union_area == 0:
        return 0

    return intersection_area / union_area



#Evaluation function
def evaluate_detection(predicted_boxes, ground_truth_boxes, iou_threshold):
    """
    Compares predicted boxes with ground-truth boxes.
    Calculates:
    TP, FP, FN, Precision, Recall, F1-score, Accuracy
    """

    if len(ground_truth_boxes) == 0:
        return {
            "TP": "N/A",
            "FP": "N/A",
            "FN": "N/A",
            "Precision": "N/A",
            "Recall": "N/A",
            "F1 Score": "N/A",
            "Accuracy": "N/A"
        }

    matched_gt = set()
    true_positive = 0
    false_positive = 0

    for pred_box in predicted_boxes:
        best_iou = 0
        best_gt_index = -1

        for i, gt_item in enumerate(ground_truth_boxes):
            if i in matched_gt:
                continue

            gt_box = gt_item["box"]
            iou = calculate_iou(pred_box, gt_box)

            if iou > best_iou:
                best_iou = iou
                best_gt_index = i

        if best_iou >= iou_threshold:
            true_positive += 1
            matched_gt.add(best_gt_index)
        else:
            false_positive += 1

    false_negative = len(ground_truth_boxes) - len(matched_gt)

    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) > 0 else 0
    recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) > 0 else 0
    f1_score = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    #Simple object-detection accuracy definition
    accuracy = true_positive / (true_positive + false_positive + false_negative) if (true_positive + false_positive + false_negative) > 0 else 0

    return {
        "TP": true_positive,
        "FP": false_positive,
        "FN": false_negative,
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1 Score": round(f1_score, 4),
        "Accuracy": round(accuracy, 4)
    }


# 7. Main detection function
def detect_defects(method_name):
    """
    Detects PCB defects using either:
    1. Fixed thresholding
    2. Otsu thresholding
    """

    start_time = time.perf_counter()

    # Convert images to grayscale
    gray_ref = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    gray_test = cv2.cvtColor(test, cv2.COLOR_BGR2GRAY)

    # Apply Gaussian blur to reduce noise
    gray_ref_blur = cv2.GaussianBlur(gray_ref, (5, 5), 0)
    gray_test_blur = cv2.GaussianBlur(gray_test, (5, 5), 0)

    # Calculate absolute difference between reference and test image
    diff = cv2.absdiff(gray_ref_blur, gray_test_blur)

    # Apply thresholding
    if method_name == "Fixed Threshold":
        used_threshold, thresh = cv2.threshold(
            diff,
            FIXED_THRESHOLD_VALUE,
            255,
            cv2.THRESH_BINARY
        )

    elif method_name == "Otsu Threshold":
        used_threshold, thresh = cv2.threshold(
            diff,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

    else:
        print("Invalid method name.")
        exit()

    # Morphological operations to remove noise and fill small gaps
    kernel = np.ones((5, 5), np.uint8)
    clean = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)

    # Find contours from cleaned binary mask
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Draw detections
    output = test.copy()
    predicted_boxes = []
    total_defect_area = 0

    for contour in contours:
        area = cv2.contourArea(contour)

        if area > MIN_DEFECT_AREA:
            x, y, w, h = cv2.boundingRect(contour)

            x1 = x
            y1 = y
            x2 = x + w
            y2 = y + h

            predicted_boxes.append([x1, y1, x2, y2])
            total_defect_area += area

            cv2.rectangle(output, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(output, "Defect", (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    end_time = time.perf_counter()
    processing_time = end_time - start_time

    image_area = reference.shape[0] * reference.shape[1]
    defect_percentage = (total_defect_area / image_area) * 100

    evaluation = evaluate_detection(predicted_boxes, ground_truth_boxes, IOU_THRESHOLD)

    result = {
        "Method": method_name,
        "Used Threshold": round(used_threshold, 2),
        "Detected Defect Regions": len(predicted_boxes),
        "Total Defect Area Pixels": round(total_defect_area, 2),
        "Defect Percentage": round(defect_percentage, 4),
        "Processing Time Seconds": round(processing_time, 6),
        "Ground Truth Defects": len(ground_truth_boxes),
        "TP": evaluation["TP"],
        "FP": evaluation["FP"],
        "FN": evaluation["FN"],
        "Precision": evaluation["Precision"],
        "Recall": evaluation["Recall"],
        "F1 Score": evaluation["F1 Score"],
        "Accuracy": evaluation["Accuracy"]
    }

    return result, diff, thresh, clean, output


#Run both methods
fixed_result, fixed_diff, fixed_thresh, fixed_clean, fixed_output = detect_defects("Fixed Threshold")
otsu_result, otsu_diff, otsu_thresh, otsu_clean, otsu_output = detect_defects("Otsu Threshold")

# 9. Create evaluation table
results_table = pd.DataFrame([fixed_result, otsu_result])

print("\nEvaluation Results")
print(results_table.to_string(index=False))

results_table.to_csv(os.path.join(output_folder, "evaluation_results.csv"), index=False)


#Save output images
cv2.imwrite(os.path.join(output_folder, "01_reference.jpg"), reference)
cv2.imwrite(os.path.join(output_folder, "02_test.jpg"), test)

cv2.imwrite(os.path.join(output_folder, "03_fixed_difference.jpg"), fixed_diff)
cv2.imwrite(os.path.join(output_folder, "04_fixed_threshold.jpg"), fixed_thresh)
cv2.imwrite(os.path.join(output_folder, "05_fixed_cleaned_mask.jpg"), fixed_clean)
cv2.imwrite(os.path.join(output_folder, "06_fixed_detection.jpg"), fixed_output)

cv2.imwrite(os.path.join(output_folder, "07_otsu_threshold.jpg"), otsu_thresh)
cv2.imwrite(os.path.join(output_folder, "08_otsu_cleaned_mask.jpg"), otsu_clean)
cv2.imwrite(os.path.join(output_folder, "09_otsu_detection.jpg"), otsu_output)


#Display comparison results

plt.figure(figsize=(14, 8))

plt.subplot(2, 4, 1)
plt.imshow(cv2.cvtColor(reference, cv2.COLOR_BGR2RGB))
plt.title("Reference PCB")
plt.axis("off")

plt.subplot(2, 4, 2)
plt.imshow(cv2.cvtColor(test, cv2.COLOR_BGR2RGB))
plt.title("Test PCB")
plt.axis("off")

plt.subplot(2, 4, 3)
plt.imshow(fixed_diff, cmap="gray")
plt.title("Difference")
plt.axis("off")

plt.subplot(2, 4, 4)
plt.imshow(fixed_thresh, cmap="gray")
plt.title("Fixed Threshold")
plt.axis("off")

plt.subplot(2, 4, 5)
plt.imshow(fixed_clean, cmap="gray")
plt.title("Fixed Cleaned Mask")
plt.axis("off")

plt.subplot(2, 4, 6)
plt.imshow(cv2.cvtColor(fixed_output, cv2.COLOR_BGR2RGB))
plt.title("Fixed Detection")
plt.axis("off")

plt.subplot(2, 4, 7)
plt.imshow(otsu_thresh, cmap="gray")
plt.title("Otsu Threshold")
plt.axis("off")

plt.subplot(2, 4, 8)
plt.imshow(cv2.cvtColor(otsu_output, cv2.COLOR_BGR2RGB))
plt.title("Otsu Detection")
plt.axis("off")

plt.tight_layout()
plt.show()
