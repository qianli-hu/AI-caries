#!/usr/bin/env python3
"""
EXECUTION ORDER: Step 3 (after Step 2a/2b, can run in parallel with Step 6)

Split diagnosis chart images into upper and lower regions.

This script processes images from /home/qianli/data/merged/<patient_name>/extracted_diagnosis_test/
that start with "diagnosis_img" and splits each image into 2 regions (upper and lower).
Each split image is saved in a split_images subfolder with naming: original_name + "split_upper0" or "split_lower0".png
"""
import os
import cv2
import numpy as np
from pathlib import Path
import glob


def split_image_by_regions(image_path, output_dir):
    """
    Split an image into upper and lower regions and save them.
    
    Args:
        image_path (str): Path to the input image
        output_dir (str): Directory to save the split images
    """
    # Read the image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not read image {image_path}")
        return
    
    # Get image dimensions
    height, width = img.shape[:2]
    
    # Calculate middle point for y-axis only
    mid_y = height // 2
    
    print(f"Image dimensions: {width}x{height}")
    print(f"Middle point: y={mid_y}")
    
    # Split into upper and lower regions
    # Upper region
    upper_region = img[0:mid_y, 0:width]
    
    # Lower region
    lower_region = img[mid_y:height, 0:width]
    
    # Get the base filename without extension
    base_name = Path(image_path).stem
    
    # Create output directory for this image
    image_output_dir = Path(output_dir) / "split_images"
    image_output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save each region with new naming convention
    regions = {
        'split_upper0': upper_region,  # Upper region
        'split_lower0': lower_region   # Lower region
    }
    
    for region_name, region_img in regions.items():
        output_filename = f"{base_name}_{region_name}.png"
        output_path = image_output_dir / output_filename
        cv2.imwrite(str(output_path), region_img)
        print(f"Saved: {output_path}")
    
    print(f"Completed splitting {base_name}\n")


def process_patient_images(patient_dir):
    """
    Process all diagnosis images for a single patient.
    
    Args:
        patient_dir (str): Path to patient directory
    """
    # Look for extracted_diagnosis_test folder
    diagnosis_dir = Path(patient_dir) / "extracted_diagnosis_test"
    
    if not diagnosis_dir.exists():
        print(f"No extracted_diagnosis_test folder found in {patient_dir}")
        return
    
    # Find all images that start with "diagnosis_img"
    pattern = str(diagnosis_dir / "diagnosis_img*.png")
    image_files = glob.glob(pattern)
    
    if not image_files:
        print(f"No diagnosis_img*.png files found in {diagnosis_dir}")
        return
    
    print(f"Found {len(image_files)} diagnosis images in {diagnosis_dir}")
    
    # Process each image
    for image_path in sorted(image_files):
        print(f"Processing: {Path(image_path).name}")
        split_image_by_regions(image_path, diagnosis_dir)


def main():
    """Main function to process all patient directories."""
    
    # Define base path
    base_path = Path("/home/qianli/data/merged")
    
    if not base_path.exists():
        print(f"Error: Base path {base_path} does not exist")
        return
    
    # Find all patient directories
    patient_dirs = [d for d in base_path.iterdir() if d.is_dir()]
    
    if not patient_dirs:
        print(f"No patient directories found in {base_path}")
        return
    
    print(f"Found {len(patient_dirs)} patient directories:")
    for patient_dir in patient_dirs:
        print(f"  - {patient_dir.name}")
    print()
    
    # Process each patient directory
    for patient_dir in sorted(patient_dirs):
        print(f"Processing patient: {patient_dir.name}")
        process_patient_images(patient_dir)
        print("-" * 50)
    
    print("All patient images processed successfully!")


if __name__ == "__main__":
    main()

