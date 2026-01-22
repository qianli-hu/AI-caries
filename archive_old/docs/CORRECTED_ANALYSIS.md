# Corrected Pipeline Analysis - Answering Your Questions

## 1. Why I Said `extract_diagnosis.ipynb` is Legacy - CORRECTION

**I was WRONG to label it as legacy.** Here's the corrected analysis:

### `extract_diagnosis.ipynb`:
- Uses folder: `extracted_diagnosis` (without "_test")
- Saves to: Same folder as input (`/data/training_data/AI_Caries_raw_data/<patient>/`)
- Text grouping: By image (one text group per image)
- **Does NOT reference `/data/tooth_chart_results5`** ✅
- Status: **May be CURRENT** (you're right - if `/data/tooth_chart_results5` is not used, this is likely more current)

### `extract_diagnosis_test0.ipynb`:
- Uses folder: `extracted_diagnosis_test` (with "_test")
- Saves to: Same folder as input (`/data/training_data/AI_Caries_raw_data/<patient>/`)
- Text grouping: By numbered diagnosis points
- **References `/data/tooth_chart_results5`** in Cell 1 (line 4835) ❌
- Status: **May be TEST/LEGACY** (if `/data/tooth_chart_results5` is not used)

**Conclusion:** You're correct - `extract_diagnosis.ipynb` is likely MORE CURRENT because it doesn't reference the unused path.

---

## 2. Is `extract_diagnosis_test0.ipynb` Upstream of `extract_first_type.ipynb`?

**NO - They are SEPARATE implementations.**

### Evidence:
- `extract_first_type.ipynb` defines its own `extract_diagnosis_with_images()` function (line 1818)
- It does NOT import or call `extract_diagnosis_test0.ipynb`
- Both have similar function names but are independent implementations

### Key Difference:
- `extract_diagnosis_test0.ipynb`: Saves to input folder, no `output_base_dir` parameter
- `extract_first_type.ipynb`: Accepts `output_base_dir` parameter, saves to `/data/merged/`

**They are parallel implementations, not upstream/downstream.**

---

## 3. Difference Between `extract_first_type` and `extract_first_type_augmented`

### Key Difference Found:

**`extract_first_type_augmented.ipynb` includes ADDITIONAL PROCESSING STEPS:**

- **`extract_first_type.ipynb`**: Only extracts diagnosis (images + text)
  - Stops after saving to `/data/merged/<patient>/extracted_diagnosis_test/`
  
- **`extract_first_type_augmented.ipynb`**: Extracts diagnosis AND processes with Gemini
  - Extracts diagnosis (same as above)
  - **ALSO calls `process_diagnosis_img`** to generate `tooth_chart_results.jsonl`
  - Creates complete pipeline in one script

### Evidence:
- `extract_first_type_augmented.ipynb` has 368 references to `tooth_chart_results.jsonl`
- It includes code to process images with Gemini AI after extraction
- Output shows: `/data/merged/<patient>/extracted_diagnosis_test/tooth_chart_results.jsonl`

**Conclusion:** 
- "Augmented" = **Full pipeline** (extraction + Gemini processing)
- `extract_first_type.ipynb` = **Extraction only**
- `extract_first_type_augmented.ipynb` = **Extraction + Processing**

**However:** The current pipeline uses separate scripts for each step, so `extract_first_type_augmented` may be a legacy "all-in-one" version.

---

## 4. You're Right About `extract_diagnosis.ipynb` Being More Current

**Evidence:**
- `extract_diagnosis_test0.ipynb` references `/data/tooth_chart_results5` (line 4835)
- This path is NOT used anywhere else in the pipeline
- `extract_diagnosis.ipynb` does NOT reference this unused path

**Conclusion:** 
- `extract_diagnosis.ipynb` is likely MORE CURRENT
- `extract_diagnosis_test0.ipynb` may be a test version with outdated paths

**However, there's still the location issue:**
- `extract_diagnosis.ipynb` saves to: `/data/training_data/AI_Caries_raw_data/<patient>/extracted_diagnosis/`
- Pipeline expects: `/data/merged/<patient>/extracted_diagnosis_test/`

**So the question is:** Which is the actual current script?
1. `extract_diagnosis.ipynb` (no unused paths, but wrong location)
2. `extract_first_type.ipynb` (correct location `/data/merged/`, but may have unused code)
3. `extract_first_type_augmented.ipynb` (correct location, possibly enhanced)

---

## 5. Which File Uses 2 Quadrants for Gemini AI?

**Answer: `image manipulation/AI_process_split_charts.py`** ✅

### Evidence:
- Line 26-143: PROMPT specifically mentions "two regions (left and right)"
- Line 36: "Each chart is divided into **two regions** (left and right) by a **thick dark vertical line**"
- Line 38-40: "Your output must therefore be a **list of two elements**"
- Line 84: "Return a JSON **list of two lists**, corresponding to `[Left, Right]`"

### This is the CURRENT script that:
- Processes split images (upper/lower jaws separately)
- Each split image contains 2 quadrants (left and right)
- Uses Gemini AI to extract tooth information
- Output format: `[[left_quadrant], [right_quadrant]]`

### Related Scripts:
- `raw data cleaning/split_charts.ipynb` - Splits full charts into upper/lower (creates 2-quadrant images)
- `image manipulation/AI_process_split_charts.py` - Processes the 2-quadrant images with Gemini
- `raw data cleaning/split_grids_to_total_json.ipynb` - Combines results back to 4-quadrant format

---

## Summary of Corrections

### ✅ Corrected Understanding:

1. **`extract_diagnosis.ipynb`** - Likely CURRENT (no unused paths)
   - But saves to wrong location (needs to go to `/data/merged/`)

2. **`extract_diagnosis_test0.ipynb`** - Likely TEST/LEGACY
   - References unused `/data/tooth_chart_results5` path

3. **`extract_first_type.ipynb`** - Saves to correct location
   - May be the bridge between extraction and pipeline

4. **`extract_first_type_augmented.ipynb`** - Possibly CURRENT
   - Saves to correct location, may have enhancements

5. **2-Quadrant Gemini Script:** `image manipulation/AI_process_split_charts.py` ✅

### 🔍 Remaining Questions:

1. What does "augmented" mean in `extract_first_type_augmented`?
2. Is there a manual copy step from `AI_Caries_raw_data` to `/data/merged/`?
3. Which extraction script is actually used in production?
4. Why does `extract_diagnosis_test0` reference unused `/data/tooth_chart_results5`?

---

## Recommended Next Steps

1. **Verify actual usage:** Check which extraction script was last run/modified
2. **Check file timestamps:** See which scripts are most recently used
3. **Verify "augmented":** Read `extract_first_type_augmented.ipynb` to see what's different
4. **Standardize:** Pick one extraction script and ensure it saves to `/data/merged/`

