# Current Pipeline Structure

## Complete Pipeline Flow

```
┌─────────────────────────────────────────────────────────────┐
│ STEP 1: Initial Extraction from Raw Data                    │
│                                                              │
│ Script: archive/extract_diagnosis.ipynb                     │
│ Input:  /data/training_data/AI_Caries_raw_data/<patient>/   │
│         - 病历.docx                                          │
│ Output: /data/training_data/AI_Caries_raw_data/<patient>/   │
│         - extracted_diagnosis/                               │
│           - diagnosis_img_*.png                              │
│           - diagnosis_groups.txt                             │
└─────────────────────────────────────────────────────────────┘
                            │
        ┌───────────────────┴───────────────────┐
        │                                         │
        │ [First Type: With Images]              │ [Second Type: Text Only]
        │                                         │
        ▼                                         ▼
┌──────────────────────────────┐    ┌──────────────────────────────┐
│ STEP 2a: Process First Type   │    │ STEP 2b: Process Second Type │
│                                │    │                              │
│ Script: archive/extract_first_│    │ Script: raw data cleaning/   │
│         type.ipynb             │    │         extract_second_type. │
│                                │    │         ipynb                │
│ Input:  /data/training_data/  │    │ Input:  /data/training_data/  │
│         AI_Caries_raw_data/    │    │         AI_Caries_raw_data/   │
│         <patient>/             │    │         <patient>/            │
│                                │    │                              │
│ Output: /data/merged/         │    │ Output: /data/merged/         │
│         <patient>/             │    │         <patient>/            │
│         extracted_diagnosis_   │    │         extracted_diagnosis_  │
│         test/                  │    │         test/                 │
│         - diagnosis_img_*.png  │    │         - diagnosis_groups.  │
│         - diagnosis_groups.txt │    │           txt                 │
│                                │    │         - tooth_chart_       │
│                                │    │           results.jsonl      │
└──────────────────────────────┘    └──────────────────────────────┘
        │                                         │
        └───────────────────┬───────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│ STEP 3: Split Charts into Upper/Lower Regions               │
│                                                              │
│ Script: raw data cleaning/split_charts.ipynb                │
│ Input:  /data/merged/<patient>/extracted_diagnosis_test/    │
│         - diagnosis_img_*.png                                │
│ Output: /data/merged/<patient>/extracted_diagnosis_test/    │
│         - split_images/                                      │
│           - diagnosis_img_*_split_upper0.png                 │
│           - diagnosis_img_*_split_lower0.png                  │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│ STEP 4: Process Split Charts with Gemini AI                 │
│                                                              │
│ Script: image manipulation/AI_process_split_charts.py       │
│ Input:  /data/merged/<patient>/extracted_diagnosis_test/    │
│         - split_images/                                      │
│           - diagnosis_img_*_split_upper0.png                 │
│           - diagnosis_img_*_split_lower0.png                  │
│                                                              │
│ Output: /data/merged/<patient>/extracted_diagnosis_test/    │
│         - split_images_grid/                                 │
│           - diagnosis_img_*_split_upper_grid.txt              │
│           - diagnosis_img_*_split_lower_grid.txt              │
│                                                              │
│ Note: Processes 2 quadrants per image (left and right)      │
│       Output format: [[left_quadrant], [right_quadrant]]    │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│ STEP 5: Combine Split Grid Results                           │
│                                                              │
│ Script: raw data cleaning/split_grids_to_total_json.ipynb  │
│ Input:  /data/merged/<patient>/extracted_diagnosis_test/    │
│         - split_images_grid/                                 │
│           - diagnosis_img_*_split_upper_grid.txt              │
│           - diagnosis_img_*_split_lower_grid.txt              │
│         - diagnosis_groups.txt                                │
│                                                              │
│ Output: /data/merged/<patient>/extracted_diagnosis_test/    │
│         - tooth_chart_results_corrected0.jsonl               │
│                                                              │
│ Note: Combines upper/lower results back to 4-quadrant format│
│       Format: [UL, UR, LL, LR]                               │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│ STEP 6: Resize Patient Photos (Parallel Process)            │
│                                                              │
│ Script: image manipulation/resize & augment2.ipynb          │
│ Input:  /data/training_data/AI_Caries_raw_data/<patient>/   │
│         - 术前上颌.JPG                                        │
│         - 术前下颌.JPG                                        │
│         - 术前正中开口.JPG                                    │
│                                                              │
│ Output: /data/training_data/resized_photos/                 │
│         600400_version0/<patient>/                          │
│         - 术前上颌.jpg (600x400 or 400x600)                  │
│         - 术前下颌.jpg                                        │
│         - 术前正中开口.jpg                                    │
│         - *_shift_*.jpg (augmented)                          │
│         - *_tilt_*.jpg (augmented)                           │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│ STEP 7: Generate Training Data                              │
│                                                              │
│ Script A: generate_final_training data/                     │
│           generate_teeth_only4.ipynb                        │
│                                                              │
│ Input:  - Images: /data/training_data/resized_photos/       │
│           600400_version0/                                   │
│         - Charts: /data/merged/<patient>/                    │
│           extracted_diagnosis_test/                          │
│           tooth_chart_results_corrected0.jsonl               │
│                                                              │
│ Output: - train_teeth_only4.json                            │
│         - val_teeth_only4.json                               │
│                                                              │
│ Format: Identifies healthy teeth from images                 │
│                                                              │
│ ───────────────────────────────────────────────────────────│
│                                                              │
│ Script B: generate_final_training data/                     │
│           generate_symptom_only1.ipynb                      │
│                                                              │
│ Input:  - Same as Script A                                   │
│                                                              │
│ Output: - train_symptom_only1.json                           │
│         - val_symptom_only1.json                             │
│                                                              │
│ Format: Identifies symptoms for affected teeth               │
│         Symptoms: 慢性牙髓炎, 根尖周炎, 残根, 深窝沟, 深龋, 牙髓炎│
└─────────────────────────────────────────────────────────────┘
```

---

## Script Summary

### Step 1: Initial Extraction
- **Script:** `archive/extract_diagnosis.ipynb`
- **Purpose:** Extract images and text from "诊断" section
- **Output Location:** Same folder as input (`extracted_diagnosis/`)

### Step 2a: Process First Type (With Images)
- **Script:** `archive/extract_first_type.ipynb`
- **Purpose:** Copy/process patients with images to `/data/merged/`
- **Output Location:** `/data/merged/<patient>/extracted_diagnosis_test/`

### Step 2b: Process Second Type (Text Only)
- **Script:** `raw data cleaning/extract_second_type.ipynb`
- **Purpose:** Process text-only diagnosis patients to `/data/merged/`
- **Output Location:** `/data/merged/<patient>/extracted_diagnosis_test/`
- **Special:** Creates `tooth_chart_results.jsonl` from text labels

### Step 3: Split Charts
- **Script:** `raw data cleaning/split_charts.ipynb`
- **Purpose:** Split diagnosis charts into upper/lower regions
- **Output:** `split_images/` folder with upper/lower images

### Step 4: Process with Gemini AI
- **Script:** `image manipulation/AI_process_split_charts.py`
- **Purpose:** Extract tooth information from split charts using Gemini
- **Output:** `split_images_grid/` folder with JSON results
- **Format:** 2 quadrants per image (left and right)

### Step 5: Combine Results
- **Script:** `raw data cleaning/split_grids_to_total_json.ipynb`
- **Purpose:** Combine split grid results into 4-quadrant format
- **Output:** `tooth_chart_results_corrected0.jsonl`

### Step 6: Resize Images
- **Script:** `image manipulation/resize & augment2.ipynb`
- **Purpose:** Resize patient photos to 600x400 or 400x600
- **Output:** `600400_version0/` folder
- **Note:** Creates augmented versions (shift, tilt)

### Step 7: Generate Training Data
- **Script A:** `generate_final_training data/generate_teeth_only4.ipynb`
  - Generates teeth-only dataset (identifies healthy teeth)
- **Script B:** `generate_final_training data/generate_symptom_only1.ipynb`
  - Generates symptom dataset (identifies symptoms for affected teeth)

---

## Key Directories

### Input:
- `/data/training_data/AI_Caries_raw_data/` - Original Word documents

### Intermediate:
- `/data/training_data/AI_Caries_raw_data/<patient>/extracted_diagnosis/` - Initial extraction
- `/data/merged/<patient>/extracted_diagnosis_test/` - Processed data

### Output:
- `/data/training_data/resized_photos/600400_version0/` - Resized photos
- `output/train_teeth_only4.json` and `output/val_teeth_only4.json`
- `output/train_symptom_only1.json` and `output/val_symptom_only1.json`

---

## Execution Order

1. Run `extract_diagnosis.ipynb` (initial extraction)
2. Run `extract_first_type.ipynb` (first type patients)
3. Run `extract_second_type.ipynb` (second type patients)
4. Run `split_charts.ipynb` (split charts)
5. Run `AI_process_split_charts.py` (Gemini processing)
6. Run `split_grids_to_total_json.ipynb` (combine results)
7. Run `resize & augment2.ipynb` (resize photos - can run in parallel)
8. Run `generate_teeth_only4.ipynb` (generate teeth dataset)
9. Run `generate_symptom_only1.ipynb` (generate symptom dataset)

---

## Notes

- Steps 2a and 2b can be run in any order (they process different patient types)
- Step 6 (resize) can run in parallel with steps 3-5
- Steps 8 and 9 can run in any order (they generate different datasets)
- All scripts read from `/data/merged/` after step 2

