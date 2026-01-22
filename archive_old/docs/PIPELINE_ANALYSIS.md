# Experimental Pipeline Analysis

## Overview
This document maps the experimental pipeline for processing dental caries diagnosis data from Word documents to training datasets for Qwen2-VL model.

## Pipeline Structure

### Step 1: Extract Diagnosis Section (2.1)
**Purpose**: Extract images and text from the "诊断" (diagnosis) section of Word documents.

#### Current Scripts:
1. **`archive/extract_diagnosis_test0.ipynb`**
   - Extracts images and text from "诊断" section
   - Handles first type (with images)
   - Output: Images saved to `extracted_diagnosis_test/` folder
   - Text saved to `diagnosis_groups.txt`

2. **`raw data cleaning/extract_second_type.ipynb`**
   - Handles second type of diagnosis (text only, no photos)
   - Processes diagnosis sections without images
   - Output: Text-only diagnosis data

#### Legacy Scripts:
- `archive/extract_diagnosis.ipynb` - Older extraction code
- `archive/extract_first_type.ipynb` - Older first type extraction
- `archive/extract_first_type_augmented.ipynb` - Augmented version

---

### Step 2: Process Diagnosis Charts with Gemini AI (2.2)
**Purpose**: Extract which teeth are bad, which symptoms, and which surfaces are affected using Gemini AI.

#### Current Scripts (Process by Upper/Lower Jaw Separately):
1. **`raw data cleaning/split_charts.ipynb`**
   - Splits diagnosis chart images into upper and lower regions
   - Input: `extracted_diagnosis_test/diagnosis_img_*.png`
   - Output: `extracted_diagnosis_test/split_images/diagnosis_img_*_split_upper0.png` and `*_split_lower0.png`
   - Each split image contains 2 quadrants (left and right)

2. **`image manipulation/AI_process_split_charts.py`** ⭐ **CURRENT SCRIPT**
   - Processes split charts (2 quadrants per image) with Gemini AI
   - Uses reference image with examples
   - Processes upper and lower jaws separately
   - Input: `extracted_diagnosis_test/split_images/`
   - Output: `extracted_diagnosis_test/split_images_grid/diagnosis_img_*_split_upper_grid.txt` and `*_split_lower_grid.txt`
   - Format: JSON list of two lists `[Left, Right]` with tooth dictionaries

3. **`raw data cleaning/split_grids_to_total_json.ipynb`**
   - Combines split grid results into final JSONL format
   - Merges upper and lower jaw data
   - Input: `split_images_grid/` folder
   - Output: `tooth_chart_results_corrected0.jsonl`
   - Format: One JSON object per diagnosis group with 4 quadrants (UL, UR, LL, LR)

#### Legacy Scripts (Process All 4 Quadrants Together):
- `archive/process_diagnosis_img.ipynb` - Processes all 4 quadrants together (legacy)
- `archive/process_diagnosis_img_test0.ipynb` - Test version of legacy code
- `raw data cleaning/AI_process_split_charts.ipynb` - Notebook version (may be legacy)

---

### Step 3: Resize Images
**Purpose**: Resize patient photos to correct dimensions for training.

#### Current Script:
**`image manipulation/resize & augment2.ipynb`** ⭐ **CURRENT SCRIPT**
- Resizes photos to 600x400 or 400x600 (based on aspect ratio)
- Processes only: `术前上颌.JPG`, `术前下颌.JPG`, `术前正中开口.JPG`
- Creates augmented versions (tilt and shift)
- Output: `/data/training_data/resized_photos/600400_version0/`
- This matches the output format seen in `output/val_teeth_only4.json` and `output/val_symptom_only1.json`

#### Legacy Script:
- `raw data cleaning/resize_image.ipynb` - Resizes to 560x560 (not used in current pipeline)

---

### Step 4: Generate Training/Validation Data (2.3)
**Purpose**: Convert extracted information into train/val files for Qwen2-VL.

#### Current Scripts:

1. **`generate_final_training data/generate_teeth_only4.ipynb`** ⭐ **CURRENT SCRIPT**
   - Generates `teeth_only4` dataset
   - Input: 
     - Images: `/data/training_data/resized_photos/600400_version0/`
     - Chart data: `tooth_chart_results_corrected0.jsonl` or `tooth_chart_results.jsonl`
   - Output: `train_teeth_only4.json` and `val_teeth_only4.json`
   - Format: JSON with conversations asking to identify healthy teeth
   - Filters: Only patients with 10 teeth (excludes patients with "6" molars)

2. **`generate_final_training data/generate_symptom_only1.ipynb`** ⭐ **CURRENT SCRIPT**
   - Generates `symptom_only1` dataset
   - Input: Same as above
   - Output: `train_symptom_only1.json` and `val_symptom_only1.json`
   - Format: JSON with conversations asking to identify symptoms for affected teeth
   - Symptoms: 慢性牙髓炎, 根尖周炎, 残根, 深窝沟, 深龋, 牙髓炎

#### Legacy Scripts:
- `generate_final_training data/generate_teeth_only_data2.ipynb` - Older version
- `generate_final_training data/generate_symptom_only0.ipynb` - Older version
- `generate_final_training data/generate_training_data0.ipynb` - Different dataset format
- `generate_final_training data/generate_training_data_1.ipynb` - Different dataset format

---

## Data Flow Summary

```
Word Documents (病历.docx)
    ↓
[Step 1] Extract Diagnosis
    ├─ extract_diagnosis_test0.ipynb → Images + Text
    └─ extract_second_type.ipynb → Text only (no images)
    ↓
extracted_diagnosis_test/
    ├─ diagnosis_img_*.png
    └─ diagnosis_groups.txt
    ↓
[Step 2a] Split Charts
    └─ split_charts.ipynb
    ↓
split_images/
    ├─ diagnosis_img_*_split_upper0.png
    └─ diagnosis_img_*_split_lower0.png
    ↓
[Step 2b] Process with Gemini
    └─ AI_process_split_charts.py
    ↓
split_images_grid/
    ├─ diagnosis_img_*_split_upper_grid.txt
    └─ diagnosis_img_*_split_lower_grid.txt
    ↓
[Step 2c] Combine Results
    └─ split_grids_to_total_json.ipynb
    ↓
tooth_chart_results_corrected0.jsonl
    ↓
[Step 3] Resize Images (parallel)
    └─ resize & augment2.ipynb
    ↓
600400_version0/ (resized photos)
    ↓
[Step 4] Generate Training Data
    ├─ generate_teeth_only4.ipynb → train/val_teeth_only4.json
    └─ generate_symptom_only1.ipynb → train/val_symptom_only1.json
```

---

## Key Files and Directories

### Input Data:
- `/data/training_data/AI_Caries_raw_data/` - Original Word documents
- `/data/merged/` - Processed patient folders

### Intermediate Outputs:
- `extracted_diagnosis_test/` - Extracted diagnosis images and text
- `split_images/` - Split upper/lower chart images
- `split_images_grid/` - Gemini AI processing results
- `tooth_chart_results_corrected0.jsonl` - Combined chart results

### Final Outputs:
- `/data/training_data/resized_photos/600400_version0/` - Resized patient photos
- `output/train_teeth_only4.json` and `output/val_teeth_only4.json`
- `output/train_symptom_only1.json` and `output/val_symptom_only1.json`

---

## Current vs Legacy Code

### ✅ Current (Active) Scripts:
1. `archive/extract_diagnosis_test0.ipynb` - Extract diagnosis
2. `raw data cleaning/extract_second_type.ipynb` - Extract text-only diagnosis
3. `raw data cleaning/split_charts.ipynb` - Split charts
4. `image manipulation/AI_process_split_charts.py` - Process with Gemini (by jaw)
5. `raw data cleaning/split_grids_to_total_json.ipynb` - Combine results
6. `image manipulation/resize & augment2.ipynb` - Resize images
7. `generate_final_training data/generate_teeth_only4.ipynb` - Generate teeth dataset
8. `generate_final_training data/generate_symptom_only1.ipynb` - Generate symptom dataset

### ❌ Legacy (Should be cleaned):
- All files in `archive/` folder (except `extract_diagnosis_test0.ipynb` if still used)
- `raw data cleaning/resize_image.ipynb` (560x560, not used)
- `raw data cleaning/AI_process_split_charts.ipynb` (notebook version, may be legacy)
- Older versions in `generate_final_training data/`:
  - `generate_teeth_only_data2.ipynb`
  - `generate_symptom_only0.ipynb`
  - `generate_training_data0.ipynb`
  - `generate_training_data_1.ipynb`

---

## Notes for Refactoring

1. **Image Size**: Current pipeline uses 600x400 or 400x600 (from `resize & augment2.ipynb`), not 560x560
2. **Processing Method**: Current method processes charts by upper/lower jaw separately (2 quadrants per image), not all 4 quadrants together
3. **Dataset Names**: Current datasets are `teeth_only4` and `symptom_only1`
4. **File Naming**: Output files should contain these keywords to identify current vs legacy code
5. **Dependencies**: Each step depends on outputs from previous steps - maintain this order

---

## Next Steps for Refactoring

1. Create a unified pipeline script that chains all steps
2. Clean up legacy code in `archive/` folder
3. Standardize file paths and configurations
4. Add validation checks between pipeline steps
5. Document input/output formats for each step
6. Create configuration file for paths and parameters

