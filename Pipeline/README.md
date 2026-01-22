# AI Caries Detection Pipeline

This folder contains the essential Python scripts for processing dental caries diagnosis data from Word documents to generate training datasets for vision-language models.

## Pipeline Overview

The pipeline processes patient diagnosis data through the following stages:

1. **Extraction** - Extract diagnosis information from Word documents (with/without images)
2. **Image Processing** - Split charts and process with AI
3. **Data Combination** - Combine processed results into structured format
4. **Photo Processing** - Resize and augment patient photos
5. **Dataset Generation** - Generate training datasets for teeth and symptom detection

## Execution Order

### Step 1a: Extract First Type (With Images)
**File:** `step1a_extract_first_type.py`
- **Purpose:** Extract diagnosis section including text and images from Word documents for patients with image-based diagnoses
- **Input:** `/data/training_data/AI_Caries_raw_data/<patient>/病历.docx`
- **Output:** `/home/qianli/data/merged/<patient>/extracted_diagnosis_test/`
  - `diagnosis_img_*.png` - Extracted diagnosis images
  - `diagnosis_groups.txt` - Extracted diagnosis text groups
- **Can run in parallel with:** Step 1b

### Step 1b: Extract Second Type (Text Only)
**File:** `step1b_extract_second_type.py`
- **Purpose:** Process text-only diagnosis patients and create tooth chart results from text labels
- **Input:** `/data/training_data/AI_Caries_raw_data/<patient>/病历.docx`
- **Output:** `/home/qianli/data/merged/<patient>/extracted_diagnosis_test/`
  - `diagnosis_groups.txt` - Extracted diagnosis text groups
  - `tooth_chart_results.jsonl` - Tooth chart data from text labels
- **Can run in parallel with:** Step 1a

### Step 2: Split Charts
**File:** `step2_split_charts.py`
- **Purpose:** Split diagnosis chart images into upper and lower regions
- **Input:** `/home/qianli/data/merged/<patient>/extracted_diagnosis_test/diagnosis_img_*.png`
- **Output:** `/home/qianli/data/merged/<patient>/extracted_diagnosis_test/split_images/`
  - `diagnosis_img_*_split_upper0.png` - Upper region images
  - `diagnosis_img_*_split_lower0.png` - Lower region images
- **Dependencies:** After Step 1a/1b
- **Can run in parallel with:** Step 5

### Step 3: Extract Charts with Gemini AI
**File:** `step3_extract_charts_with_gemini.py`
- **Purpose:** Extract tooth chart information from split images using Gemini AI
- **Input:** `/home/qianli/data/merged/<patient>/extracted_diagnosis_test/split_images/`
- **Output:** `/home/qianli/data/merged/<patient>/extracted_diagnosis_test/split_images_grid/`
  - `diagnosis_img_*_split_upper_grid.txt` - Upper region grid data (JSON)
  - `diagnosis_img_*_split_lower_grid.txt` - Lower region grid data (JSON)
- **Dependencies:** After Step 2
- **Requirements:** 
  - `GOOGLE_API_KEY` environment variable
  - Reference image at `/home/qianli/data/code/reference_image/reference_image5.jpg`

### Step 4: Combine Split Grid Results
**File:** `step4_split_grids_to_total_json.py`
- **Purpose:** Combine upper/lower split grid results back into 4-quadrant format
- **Input:** 
  - `/home/qianli/data/merged/<patient>/extracted_diagnosis_test/split_images_grid/`
  - `/home/qianli/data/merged/<patient>/extracted_diagnosis_test/diagnosis_groups.txt`
- **Output:** `/home/qianli/data/merged/<patient>/extracted_diagnosis_test/tooth_chart_results_corrected0.jsonl`
  - Format: `{symptom: [UL, UR, LL, LR]}` where each quadrant is a dictionary of teeth
- **Dependencies:** After Step 3

### Step 5: Resize and Augment Photos
**File:** `step5_resize_augment.py`
- **Purpose:** Resize patient photos and create augmented versions
- **Input:** `/data/training_data/AI_Caries_raw_data/<patient>/`
  - `术前上颌.JPG`
  - `术前下颌.JPG`
  - `术前正中开口.JPG`
- **Output:** `/data/training_data/resized_photos/600400_version0/<patient>/`
  - Original resized images (600x400 or 400x600)
  - Shifted versions (`*_shift_*.jpg`)
  - Tilted versions (`*_tilt_*.jpg`)
- **Can run in parallel with:** Steps 2-4

### Step 6a: Generate Teeth-Only Dataset
**File:** `step6a_generate_teeth_only4.py`
- **Purpose:** Generate training dataset for identifying healthy teeth
- **Input:**
  - Images: `/data/training_data/resized_photos/600400_version0/`
  - Charts: `/home/qianli/data/merged/<patient>/extracted_diagnosis_test/tooth_chart_results_corrected0.jsonl` (or `tooth_chart_results.jsonl` for text-only)
- **Output:** `/home/qianli/data/code/Qwen2-VL-Finetune/data/`
  - `train_teeth_only4.json` - Training samples
  - `val_teeth_only4.json` - Validation samples
  - `augmentation_report.csv` - Augmentation statistics
- **Dependencies:** After Steps 4 and 5
- **Can run in parallel with:** Step 6b

### Step 6b: Generate Symptom-Only Dataset
**File:** `step6b_generate_symptom_only1.py`
- **Purpose:** Generate training dataset for identifying symptoms on affected teeth
- **Input:**
  - Images: `/data/training_data/resized_photos/600400_version0/`
  - Charts: `/home/qianli/data/merged/<patient>/extracted_diagnosis_test/tooth_chart_results_corrected0.jsonl` (or `tooth_chart_results.jsonl` for text-only)
- **Output:** `/home/qianli/data/code/Qwen2-VL-Finetune/data/`
  - `train_symptom_only1.json` - Training samples
  - `val_symptom_only1.json` - Validation samples
  - `augmentation_report_symptom_only1.csv` - Augmentation statistics
- **Dependencies:** After Steps 4 and 5
- **Can run in parallel with:** Step 6a

## Utility Functions

### `find_text_only_diagnosis.py`
- **Purpose:** Utility function to check if a patient's diagnosis section contains text but no images
- **Usage:** Imported by `step1a_extract_first_type.py` and `step1b_extract_second_type.py`
- **Not executed directly**

## Quick Start

### Prerequisites
- Python 3.x
- Required packages: `zipfile`, `xml.etree.ElementTree`, `PIL`, `cv2`, `numpy`, `google.genai`, `tqdm`, `pandas`
- `GOOGLE_API_KEY` environment variable (for Step 3)

### Running the Pipeline

1. **Extract diagnosis data:**
   ```bash
   python step1a_extract_first_type.py    # For patients with images
   python step1b_extract_second_type.py   # For text-only patients
   ```

2. **Process images:**
   ```bash
   python step2_split_charts.py
   python step3_extract_charts_with_gemini.py
   python step4_split_grids_to_total_json.py
   ```

3. **Resize photos (can run in parallel):**
   ```bash
   python step5_resize_augment.py
   ```

4. **Generate training datasets:**
   ```bash
   python step6a_generate_teeth_only4.py
   python step6b_generate_symptom_only1.py
   ```

## Data Flow

```
Raw Word Documents (病历.docx)
    ↓
[Step 1a/1b] Extract Diagnosis
    ↓
Split Images [Step 2]
    ↓
Gemini Processing [Step 3]
    ↓
Combine Results [Step 4]
    ↓
[Step 5] Resize Photos (parallel)
    ↓
[Step 6a/6b] Generate Training Data
    ↓
Training Datasets (JSON files)
```

## Notes

- Steps 1a and 1b can run in any order (they process different patient types)
- Step 5 can run in parallel with Steps 2-4
- Steps 6a and 6b can run in any order (they generate different datasets)
- All scripts read from `/home/qianli/data/merged/` after Step 1
- Text-only patients use `tooth_chart_results.jsonl` instead of `tooth_chart_results_corrected0.jsonl`

## File Structure

```
current/
├── README.md                              # This file
├── find_text_only_diagnosis.py            # Utility function
├── step1a_extract_first_type.py           # Step 1a
├── step1b_extract_second_type.py          # Step 1b
├── step2_split_charts.py                  # Step 2
├── step3_extract_charts_with_gemini.py    # Step 3
├── step4_split_grids_to_total_json.py     # Step 4
├── step5_resize_augment.py                # Step 5
├── step6a_generate_teeth_only4.py         # Step 6a
└── step6b_generate_symptom_only1.py       # Step 6b
```
