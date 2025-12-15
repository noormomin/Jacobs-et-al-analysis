# Input the name of the folder with all of your images
input_folder = "high_resolution"

import os
import cv2
import numpy as np
import pandas as pd

tissue_th = 50
healthy_th = 210

transparent = 240

# --- Setup paths and thresholds ---
slices_root = os.path.join(input_folder, 'slices')
output_root = os.path.join(input_folder, 'processed_fibrosis')
os.makedirs(output_root, exist_ok=True)

# Stub functions (adjust if needed)
def read_image(path):
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE)

def process_image(img):
    return img  # Add filtering here if needed

# Results DataFrame
df_percent_fibrosis = pd.DataFrame(columns=['image', 'slice', 'percent fibrosis'])

# --- Traverse all subfolders under /slices ---
for image_folder in sorted(os.listdir(slices_root)):
    image_slices_path = os.path.join(slices_root, image_folder)
    if not os.path.isdir(image_slices_path):
        continue

    print(f"Processing: {image_folder}")
    output_image_folder = os.path.join(output_root, image_folder)
    os.makedirs(output_image_folder, exist_ok=True)

    for fname in sorted(os.listdir(image_slices_path)):
        if not fname.lower().endswith('.png'):
            continue

        slice_path = os.path.join(image_slices_path, fname)
        count_str = fname.split('_')[-1].split('.')[0]  # e.g. '03' from 'slice_03.png'
        count = int(count_str)
        base_image_name = image_folder

        # Process image
        img_raw = read_image(slice_path)
        image_processed = process_image(img_raw)

        # Create a background mask to exclude near-white pixels
        background_mask = image_processed < transparent  # True for tissue, False for background

        # Threshold tissue and healthy
        _, im_th_tissue = cv2.threshold(image_processed, tissue_th, 255, cv2.THRESH_BINARY_INV)
        _, im_th_healthy = cv2.threshold(image_processed, healthy_th, 255, cv2.THRESH_BINARY_INV)

        # Apply the mask to exclude background from threshold maps
        im_th_tissue_masked = np.where(background_mask, im_th_tissue, 255).astype(np.uint8)
        im_th_healthy_masked = np.where(background_mask, im_th_healthy, 255).astype(np.uint8)

        # Only count pixels in masked regions (non-background)
        tissue_pixels = np.count_nonzero(im_th_tissue_masked == 0)
        healthy_pixels = np.count_nonzero(im_th_healthy_masked == 0)

        percent_fibrosis = ((tissue_pixels - healthy_pixels) / tissue_pixels * 100) if tissue_pixels else np.nan

        # Save threshold images
        base_out_name = f"{base_image_name}_{count:02d}"
        cv2.imwrite(os.path.join(output_image_folder, f"{base_out_name}_tissue.png"), im_th_tissue_masked)
        cv2.imwrite(os.path.join(output_image_folder, f"{base_out_name}_healthy.png"), im_th_healthy_masked)

        # Add row to DataFrame
        df = pd.DataFrame([[base_image_name, count, percent_fibrosis]],
                          columns=['image', 'slice', 'percent fibrosis'])
        df_percent_fibrosis = pd.concat([df_percent_fibrosis, df], ignore_index=True)

# --- Save final results ---
csv_path = os.path.join(input_folder, 'fibrosis_results.csv')
df_percent_fibrosis.to_csv(csv_path, index=False)
print(f"✅ Done. Results saved to {csv_path}")