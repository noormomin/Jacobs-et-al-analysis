import os
import cv2
import numpy as np
import pandas as pd

# === USER PARAMETERS ===
input_folder = "high_resolution/slices"
output_folder = "high_resolution/output"
csv_path = "high_resolution/output.csv"

# Create output folder
os.makedirs(output_folder, exist_ok=True)

def compute_fibrosis_fraction(img_bgr):
    """
    Detect fibrosed (red) tissue vs healthy (beige/yellow) and exclude white background.
    Returns: (fibrosis_fraction, overlay_image, binary_mask)
    """

    # Convert to LAB color space (better separation of lightness/color)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    # Step 1: remove pure white background
    # Convert also to grayscale for better detection of blank slide
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Pixels that are not bright/white are tissue
    # tweak thresholds if needed for slightly darker/lighter slides
    tissue_mask = gray < 230  # lower = more aggressive background removal

    # Step 2: Identify fibrosed regions (high 'A' = red, moderate 'B' = not yellow)
    fibrosis_mask = (A > 120) & (B < 170) & tissue_mask

    # Step 3: Compute fraction relative to tissue area only
    total_tissue_pixels = np.sum(tissue_mask)
    fibrosis_fraction = np.sum(fibrosis_mask) / total_tissue_pixels if total_tissue_pixels > 0 else 0
    # Step 4: Visualization overlays
    overlay = img_bgr.copy()
    overlay[fibrosis_mask] = [0, 0, 255]  # mark fibrosed regions as bright red
    blended = cv2.addWeighted(img_bgr, 0.6, overlay, 0.4, 0)

    return fibrosis_fraction, blended, fibrosis_mask, tissue_mask

# === MAIN LOOP ===
results = []

for filename in os.listdir(input_folder):
    if not filename.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
        continue

    path = os.path.join(input_folder, filename)
    img = cv2.imread(path)
    if img is None:
        print(f"⚠️ Skipping {filename} (could not read)")
        continue

    frac, overlay, fibrosis_mask, tissue_mask = compute_fibrosis_fraction(img)

    # Save overlay
    cv2.imwrite(os.path.join(output_folder, f"{os.path.splitext(filename)[0]}_overlay.png"), overlay)

    # Save fibrosis mask
    cv2.imwrite(os.path.join(output_folder, f"{os.path.splitext(filename)[0]}_fibrosis_mask.png"),
                (fibrosis_mask.astype(np.uint8) * 255))

    # Save tissue mask (for QA)
    cv2.imwrite(os.path.join(output_folder, f"{os.path.splitext(filename)[0]}_tissue_mask.png"),
                (tissue_mask.astype(np.uint8) * 255))

    results.append({"filename": filename, "percent_fibrosed": frac * 100})
    print(f"{filename}: {frac*100:.2f}% fibrosis")

# Save summary CSV
pd.DataFrame(results).to_csv(csv_path, index=False)
print(f"\n✅ CSV saved: {csv_path}")
print(f"✅ Output images saved in: {output_folder}")