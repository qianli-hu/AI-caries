# Pipeline Verification & Missing Links Analysis

## 1. Difference between `extract_diagnosis.ipynb` and `extract_diagnosis_test0.ipynb`

### Key Differences:

| Feature | `extract_diagnosis.ipynb` | `extract_diagnosis_test0.ipynb` |
|---------|---------------------------|----------------------------------|
| **Output Folder** | `extracted_diagnosis` | `extracted_diagnosis_test` |
| **Output Location** | Saves in **same folder** as input (`/data/training_data/AI_Caries_raw_data/<patient>/`) | Saves in **same folder** as input (`/data/training_data/AI_Caries_raw_data/<patient>/`) |
| **Text Grouping** | Groups text by **each image** (one text group per image) | Groups text by **numbered diagnosis points** (one text group per diagnosis point) |
| **Number Handling** | Doesn't handle numbered points specially | Handles numbered points (like "1.", "2.") - saves text when number is encountered |
| **File Overwrite** | Checks if folder exists and skips | **Always overwrites** - clears old contents |
| **Error Handling** | Basic | Checks if `病历.docx` exists before processing |
| **Status** | ❌ **Legacy** | ✅ **Current** (but saves to wrong location - see issue below) |

### Code Differences:

**extract_diagnosis.ipynb:**
- Uses `extracted_diagnosis` folder name
- Groups text: collects text until image is found, then saves group
- Skips if folder already exists

**extract_diagnosis_test0.ipynb:**
- Uses `extracted_diagnosis_test` folder name (variable `EXTRACTED_FOLDER_NAME`)
- Groups text: saves group when numbered point (like "1.") is encountered OR when image is found
- Always overwrites existing files
- Better error handling

---

## 2. Which Scripts Generate Images into `data/merged/<patient_name>/extracted_diagnosis_test/`?

### ⚠️ **CRITICAL FINDING: LOCATION MISMATCH!**

**Current Situation:**
- `extract_diagnosis_test0.ipynb` saves to: `/data/training_data/AI_Caries_raw_data/<patient>/extracted_diagnosis_test/`
- But pipeline expects: `/data/merged/<patient>/extracted_diagnosis_test/`

**Scripts that reference `/data/merged/`:**
1. `archive/extract_first_type.ipynb` - **Saves directly to `/data/merged/`** ✅
   - Has `output_base = "/data/merged"`
   - Function signature: `extract_diagnosis_with_images(folder_path, output_base_dir)`
   - Creates: `/data/merged/<patient>/extracted_diagnosis_test/`
   - **This is likely the ACTUAL script used**, not `extract_diagnosis_test0.ipynb`!

2. `image manipulation/AI_process_split_charts.py` - **Reads from `/data/merged/`** ✅
   - Line 288: `BASE_DATA_DIR = "/home/qianli/data/merged"`
   - Expects: `extracted_diagnosis_test/split_images/`

3. `raw data cleaning/split_charts.ipynb` - **Reads from `/data/merged/`** ✅
   - Expects: `extracted_diagnosis_test/diagnosis_img_*.png`

4. `raw data cleaning/split_grids_to_total_json.ipynb` - **Reads from `/data/merged/`** ✅
   - Expects: `extracted_diagnosis_test/split_images_grid/`

5. `generate_final_training data/generate_teeth_only4.ipynb` - **Reads from `/data/merged/`** ✅
   - Line references: `text_base_dir: str = "/data/merged"`

### **The Solution:**

**`extract_first_type.ipynb` saves directly to `/data/merged/`!**

- Function accepts `output_base_dir` parameter
- Creates output at: `os.path.join(output_base_dir, folder_name, EXTRACTED_FOLDER_NAME)`
- When called with `output_base = "/data/merged"`, it creates `/data/merged/<patient>/extracted_diagnosis_test/`

**Conclusion:** 
- `extract_first_type.ipynb` is likely the **ACTUAL script used** in the pipeline
- `extract_diagnosis_test0.ipynb` may be a test/development version that saves to original location
- Both use the same text grouping logic (by diagnosis point), so they're functionally equivalent except for output location

**Recommendation:** 
- Verify which script is actually used in production
- If `extract_diagnosis_test0.ipynb` is preferred, modify it to accept `output_base_dir` like `extract_first_type.ipynb` does

---

## 3. Image Resizing Scripts - Which One(s) Are Used?

### Two Resizing Scripts Found:

#### Script 1: `raw data cleaning/resize_image.ipynb`
- **Target Size:** 560x560 pixels
- **Output:** `/data/training_data/resized_photos/560_version1/`
- **Status:** ❌ **NOT USED** (legacy)
- **Evidence:** Output files use `600400_version0`, not `560_version1`

#### Script 2: `image manipulation/resize & augment2.ipynb` ⭐ **CURRENT**
- **Target Size:** 600x400 OR 400x600 (based on aspect ratio)
- **Output:** `/data/training_data/resized_photos/600400_version0/`
- **Processes Only:** `术前上颌.JPG`, `术前下颌.JPG`, `术前正中开口.JPG`
- **Creates Augmentations:** 
  - Original resized
  - Shifted version (`_shift_<x>_<y>.jpg`)
  - Tilted version (`_tilt_<angle>_<pos/neg>.jpg`)
- **Status:** ✅ **CURRENTLY USED**
- **Evidence:** 
  - Output JSON files reference `600400_version0/` paths
  - Matches the output format in `val_teeth_only4.json` and `val_symptom_only1.json`

### Verification from Output Files:
```json
// From output/val_teeth_only4.json
"image": ["600400_version0/432-徐弈博-2024-01-12全麻/术前上颌.jpg"]
```

**Conclusion:** Only `resize & augment2.ipynb` is used. The 560x560 script is legacy.

---

## 4. Missing Links Between Pipeline Steps

### ✅ **Verified Connections:**

1. **Step 1 → Step 2a:**
   - ✅ `extract_diagnosis_test0.ipynb` creates `extracted_diagnosis_test/diagnosis_img_*.png`
   - ✅ `split_charts.ipynb` reads from `extracted_diagnosis_test/diagnosis_img_*.png`
   - ⚠️ **BUT:** Location mismatch! (see issue below)

2. **Step 2a → Step 2b:**
   - ✅ `split_charts.ipynb` creates `extracted_diagnosis_test/split_images/diagnosis_img_*_split_upper0.png`
   - ✅ `AI_process_split_charts.py` reads from `extracted_diagnosis_test/split_images/`

3. **Step 2b → Step 2c:**
   - ✅ `AI_process_split_charts.py` creates `extracted_diagnosis_test/split_images_grid/*_grid.txt`
   - ✅ `split_grids_to_total_json.ipynb` reads from `extracted_diagnosis_test/split_images_grid/`

4. **Step 2c → Step 4:**
   - ✅ `split_grids_to_total_json.ipynb` creates `tooth_chart_results_corrected0.jsonl`
   - ✅ `generate_teeth_only4.ipynb` reads `tooth_chart_results_corrected0.jsonl` or `tooth_chart_results.jsonl`

5. **Step 3 → Step 4:**
   - ✅ `resize & augment2.ipynb` creates `600400_version0/<patient>/术前上颌.jpg`
   - ✅ `generate_teeth_only4.ipynb` reads from `600400_version0/`

### ❌ **Missing/Broken Links:**

#### **Issue 1: Location Mismatch for Diagnosis Extraction**

**Problem:**
- `extract_diagnosis_test0.ipynb` saves to: `/data/training_data/AI_Caries_raw_data/<patient>/extracted_diagnosis_test/`
- All subsequent scripts expect: `/data/merged/<patient>/extracted_diagnosis_test/`

**Possible Solutions:**
1. **Use `extract_first_type.ipynb`** which already copies to `/data/merged/`
2. **Modify `extract_diagnosis_test0.ipynb`** to accept `output_base` parameter
3. **Add a copy step** between extraction and splitting

**Current Workaround:** 
- `extract_first_type.ipynb` has the logic to copy to `/data/merged/`
- But it uses different text grouping logic (by image vs by diagnosis point)

#### **Issue 2: Inconsistent Path References**

**Problem:**
- Some scripts use `/data/merged/`
- Some scripts use `/home/qianli/data/merged/`
- These might be the same location (symlink?) but should be standardized

**Files with path references:**
- `AI_process_split_charts.py`: `/home/qianli/data/merged`
- `split_grids_to_total_json.ipynb`: `/home/qianli/data/merged`
- `generate_teeth_only4.ipynb`: `/data/merged`

**Recommendation:** Standardize all paths to use a configuration file or environment variable.

#### **Issue 3: Missing Validation Between Steps**

**Problem:**
- No validation that required files exist before next step
- No checksum/verification of file integrity
- No logging of which files were processed successfully

**Recommendation:** Add validation checks:
- After extraction: verify images and text files exist
- After splitting: verify split images exist
- After Gemini processing: verify grid files exist
- After combining: verify JSONL file is valid

---

## Summary of Findings

### ✅ What Works:
1. Image resizing: `resize & augment2.ipynb` is the correct script (600x400/400x600)
2. Chart processing: Split → Gemini → Combine pipeline is connected
3. Training data generation: Reads from correct locations

### ❌ What Needs Fixing:
1. **CRITICAL:** `extract_diagnosis_test0.ipynb` doesn't copy to `/data/merged/`
   - Either modify it or use `extract_first_type.ipynb` (but text grouping differs)
2. Path standardization needed (some use `/data/merged`, some `/home/qianli/data/merged`)
3. Missing validation between pipeline steps

### 🔍 Questions to Resolve:
1. Is `/data/merged` and `/home/qianli/data/merged` the same location?
2. Is there a manual copy step from `AI_Caries_raw_data` to `merged`?
3. Which text grouping method is correct: by image or by diagnosis point?

---

## Recommended Actions

1. **Immediate:** Verify if files are manually copied or if `extract_first_type.ipynb` is used
2. **Short-term:** Standardize all paths to use one base directory
3. **Short-term:** Add validation checks between pipeline steps
4. **Long-term:** Create unified pipeline script that chains all steps with error handling

