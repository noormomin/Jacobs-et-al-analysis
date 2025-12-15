# Input the name of the folder with all of your images
input_folder = 'EJ'

import os
import cv2
import numpy as np

pad = 3

output_root = os.path.join(input_folder, 'slices')
os.makedirs(output_root, exist_ok=True)

def group_and_sort_contours(contours, row_tolerance=40):
    # Get bounding boxes
    boxes = [cv2.boundingRect(c) for c in contours]
    # Sort by y-coordinate
    boxes = sorted(zip(contours, boxes), key=lambda b: b[1][1])

    rows = []
    current_row = []
    last_y = -float('inf')

    for contour, (x, y, w, h) in boxes:
        if abs(y - last_y) > row_tolerance and current_row:
            # Sort current row left-to-right
            rows.append(sorted(current_row, key=lambda b: b[1][0]))
            current_row = []
        current_row.append((contour, (x, y, w, h)))
        last_y = y

    if current_row:
        rows.append(sorted(current_row, key=lambda b: b[1][0]))

    # Flatten sorted contours
    sorted_contours = [cnt for cnt, _ in rows[0]]
    for row in rows[1:]:
        sorted_contours.extend([cnt for cnt, _ in row])
    return sorted_contours

# Loop over all .png images in the input folder
for fname in os.listdir(input_folder):
    if not fname.lower().endswith('.png'):
        continue

    image_path = os.path.join(input_folder, fname)
    base_name = os.path.splitext(fname)[0]
    print(f"Processing: {fname}")

    img = cv2.imread(image_path)
    if img is None:
        print(f"⚠️ Failed to load {fname}")
        continue

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)

    kernel = np.ones((3, 3), np.uint8)
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    sorted_contours = group_and_sort_contours(contours, row_tolerance=40)

    height, width = gray.shape
    valid_crops = []

    for cnt in sorted_contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        if x <= 10 or y <= 10 or x + w >= width - 10 or y + h >= height - 10 or area < 8000:
            continue
        valid_crops.append(cnt)

    # Output subfolder per image
    image_output_folder = os.path.join(output_root, base_name)
    os.makedirs(image_output_folder, exist_ok=True)

    for idx, cnt in enumerate(valid_crops, start=1):
        x, y, w, h = cv2.boundingRect(cnt)
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(width, x + w + pad)
        y2 = min(height, y + h + pad)

        crop = img[y1:y2, x1:x2]
        filename = os.path.join(image_output_folder, f'{base_name}_{idx:02d}.png')
        cv2.imwrite(filename, crop)