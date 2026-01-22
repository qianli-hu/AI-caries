#!/usr/bin/env python3
"""
EXECUTION ORDER: Step 5 (after Step 4)

Combine split grid results into 4-quadrant format.

This script combines upper/lower split grid results back into the 4-quadrant format
and creates tooth_chart_results_corrected0.jsonl.

Input: /home/qianli/data/merged/<patient>/extracted_diagnosis_test/
       - split_images_grid/ (upper and lower grid files)
       - diagnosis_groups.txt
Output: /home/qianli/data/merged/<patient>/extracted_diagnosis_test/tooth_chart_results_corrected0.jsonl
"""
import json
import os
from pathlib import Path
from typing import Dict, List, Any


def load_diagnosis_groups(diagnosis_groups_path: str) -> List[str]:
    """Load diagnosis groups from text file."""
    with open(diagnosis_groups_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    # Filter out empty lines
    return [line.strip() for line in lines if line.strip()]


def load_grid_data(grid_path: str) -> List[List[Dict[str, str]]]:
    """Load grid data from JSON file."""
    with open(grid_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def combine_diagnosis_with_grids(patient_folder: str, base_data_path: str = "data/merge") -> None:
    """
    Combine diagnosis groups with grid information and create total JSONL.
    
    Args:
        patient_folder: Name of the patient folder
        base_data_path: Base path for data directory
    """
    # Define paths
    data_path = os.path.join(base_data_path, patient_folder, "extracted_diagnosis_test")
    diagnosis_groups_path = os.path.join(data_path, "diagnosis_groups.txt")
    grids_path = os.path.join(data_path, "split_images_grid")
    output_path = os.path.join(data_path, "tooth_chart_results_corrected0.jsonl")
    
    # Load diagnosis groups
    diagnosis_groups = load_diagnosis_groups(diagnosis_groups_path)
    print(f"Loaded {len(diagnosis_groups)} diagnosis groups")
    
    # Create output data structure
    output_data = []
    
    # Process each diagnosis group
    for i, diagnosis in enumerate(diagnosis_groups, 1):
        print(f"Processing diagnosis {i}: {diagnosis}")
        
        # Load upper and lower grid data for this diagnosis
        upper_grid_path = os.path.join(grids_path, f"diagnosis_img_{i}_split_upper_grid.txt")
        lower_grid_path = os.path.join(grids_path, f"diagnosis_img_{i}_split_lower_grid.txt")
        
        # Check if files exist
        if not os.path.exists(upper_grid_path):
            print(f"Warning: Upper grid file not found: {upper_grid_path}")
            upper_grid_data = [[], []]
        else:
            upper_grid_data = load_grid_data(upper_grid_path)
        
        if not os.path.exists(lower_grid_path):
            print(f"Warning: Lower grid file not found: {lower_grid_path}")
            lower_grid_data = [[], []]
        else:
            lower_grid_data = load_grid_data(lower_grid_path)
        
        # Ensure we have the right structure (2 quadrants each)
        if len(upper_grid_data) < 2:
            upper_grid_data.extend([[] for _ in range(2 - len(upper_grid_data))])
        if len(lower_grid_data) < 2:
            lower_grid_data.extend([[] for _ in range(2 - len(lower_grid_data))])
        
        # Combine into the required format:
        # [left upper, right upper, left lower, right lower]
        # Each quadrant should be a single merged dictionary, not a list of dictionaries
        def merge_quadrant_data(quadrant_data):
            """Merge a list of dictionaries into a single dictionary."""
            merged = {}
            for tooth_dict in quadrant_data:
                merged.update(tooth_dict)
            return merged
        
        combined_quadrants = [
            merge_quadrant_data(upper_grid_data[0]),  # left upper
            merge_quadrant_data(upper_grid_data[1]),  # right upper  
            merge_quadrant_data(lower_grid_data[0]),  # left lower
            merge_quadrant_data(lower_grid_data[1])   # right lower
        ]
        
        # Create the diagnosis entry
        diagnosis_entry = {diagnosis: combined_quadrants}
        output_data.append(diagnosis_entry)
    
    # Write to JSONL file
    with open(output_path, 'w', encoding='utf-8') as f:
        for entry in output_data:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    
    print(f"Output written to: {output_path}")
    print(f"Created {len(output_data)} diagnosis entries")


def process_all_patients(base_data_path: str = "/home/qianli/data/merged"):
    """Process all patients in the data directory."""
    print(f"Processing all patients in: {base_data_path}")
    
    if not os.path.exists(base_data_path):
        print(f"❌ Error: Directory not found: {base_data_path}")
        return
    
    # Get all patient folders
    patient_folders = []
    for item in os.listdir(base_data_path):
        item_path = os.path.join(base_data_path, item)
        if os.path.isdir(item_path):
            # Check if it has the required structure
            diagnosis_path = os.path.join(item_path, "extracted_diagnosis_test", "diagnosis_groups.txt")
            if os.path.exists(diagnosis_path):
                patient_folders.append(item)
    
    if not patient_folders:
        print("❌ No valid patient folders found.")
        print("Each patient folder should contain: extracted_diagnosis_test/diagnosis_groups.txt")
        return
    
    print(f"Found {len(patient_folders)} patients")
    
    # Process each patient
    successful = 0
    failed = 0
    
    for i, patient_folder in enumerate(patient_folders, 1):
        print(f"\n{'='*60}")
        print(f"Processing patient {i}/{len(patient_folders)}: {patient_folder}")
        print(f"{'='*60}")
        
        try:
            combine_diagnosis_with_grids(patient_folder, base_data_path)
            successful += 1
            print(f"✅ Successfully processed: {patient_folder}")
        except Exception as e:
            failed += 1
            print(f"❌ Failed to process {patient_folder}: {e}")
    
    print(f"\n{'='*60}")
    print(f"BATCH PROCESSING COMPLETE")
    print(f"{'='*60}")
    print(f"✅ Successful: {successful}")
    print(f"❌ Failed: {failed}")
    print(f"📊 Total: {len(patient_folders)}")


if __name__ == "__main__":
    # Process all patients by default
    process_all_patients()

