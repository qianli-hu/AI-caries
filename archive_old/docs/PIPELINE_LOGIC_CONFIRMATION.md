# Pipeline Logic Confirmation

## Your Proposed Logic ✅

**Step 1:** Use `extract_diagnosis.ipynb` to extract raw data from Word documents
- Extracts images and text from "诊断" section
- Saves to: `/data/training_data/AI_Caries_raw_data/<patient>/extracted_diagnosis/`

**Step 2:** Use `extract_first_type.ipynb` to process first type (with images) → `/data/merged/`
- Processes patients with images in diagnosis
- Saves to: `/data/merged/<patient>/extracted_diagnosis_test/`

**Step 3:** Use `extract_second_type.ipynb` to process second type (text only) → `/data/merged/`
- Processes patients with text-only diagnosis (no images)
- Saves to: `/data/merged/<patient>/extracted_diagnosis_test/`
- Creates `tooth_chart_results.jsonl` directly from text labels

---

## Confirmation: This Logic is COHERENT ✅

### Evidence:

1. **`extract_diagnosis.ipynb`** - Initial Extraction
   - Reads from: `/data/training_data/AI_Caries_raw_data/`
   - Saves to: Same folder (`extracted_diagnosis/`)
   - Purpose: Initial extraction from raw Word documents
   - Output: Images + text groups

2. **`extract_first_type.ipynb`** - Process First Type (with images)
   - Reads from: `/data/training_data/AI_Caries_raw_data/`
   - Saves to: `/data/merged/<patient>/extracted_diagnosis_test/`
   - Has `output_base_dir` parameter (set to `/data/merged`)
   - Skips text-only diagnosis (calls `find_text_only_diagnosis()`)
   - Purpose: Copy/process first type patients to merged dataset

3. **`extract_second_type.ipynb`** - Process Second Type (text only)
   - Reads from: `/data/training_data/AI_Caries_raw_data/`
   - Saves to: `/data/merged/<patient>/extracted_diagnosis_test/`
   - Has `output_base_dir = "/data/merged"`
   - Only processes text-only diagnosis
   - Creates `tooth_chart_results.jsonl` from text labels
   - Purpose: Process text-only patients to merged dataset

**This creates a complete pipeline:**
```
Raw Word Docs → extract_diagnosis (initial extraction)
                ↓
         ┌──────┴──────┐
         ↓             ↓
extract_first_type  extract_second_type
(with images)      (text only)
         ↓             ↓
    /data/merged/  /data/merged/
```

---

## Confirmation: No Essential Difference in Core Extraction

### Core Extraction Logic Comparison:

**`extract_diagnosis.ipynb` vs `extract_diagnosis_test0.ipynb`**

#### ✅ **IDENTICAL Core Logic:**
1. **XML Parsing:** Both parse `word/document.xml` the same way
2. **Image Extraction:** Both extract images from DOCX zip identically
3. **Diagnosis Section Detection:** Both use same logic (`"诊断"` → `治疗计划|医嘱|处置意见`)
4. **Image Saving:** Both save images as `diagnosis_img_*.png`
5. **Text Collection:** Both collect text from `<t>` tags the same way

#### ⚠️ **ONLY Differences (Non-Essential):**

| Feature | `extract_diagnosis.ipynb` | `extract_diagnosis_test0.ipynb` |
|---------|---------------------------|----------------------------------|
| **Output Folder** | `extracted_diagnosis` | `extracted_diagnosis_test` |
| **Text Grouping** | By image (one group per image) | By diagnosis point (one group per numbered point) |
| **Number Handling** | Skips numbered points | Uses numbered points as group separators |
| **File Overwrite** | Skips if folder exists | Always overwrites |
| **Error Check** | Basic | Checks if `病历.docx` exists |

#### **Conclusion:**
For the **essential raw data generation** (extracting images and text from Word docs), there is **NO DIFFERENCE**. The core extraction logic is identical.

The differences are only in:
- Output folder naming
- Text grouping strategy (by image vs by diagnosis point)
- File handling behavior (skip vs overwrite)

**Both scripts extract the same raw data from Word documents.**

---

## Complete Pipeline Flow

```
┌─────────────────────────────────────────┐
│  Raw Word Documents                     │
│  /data/training_data/AI_Caries_raw_data/│
└──────────────┬──────────────────────────┘
               │
               │ [Step 1: Initial Extraction]
               ↓
    ┌──────────────────────────┐
    │ extract_diagnosis.ipynb   │
    │ - Extract images + text   │
    │ - Save to same folder     │
    │   (extracted_diagnosis/)  │
    └──────────────┬─────────────┘
                   │
        ┌──────────┴──────────┐
        │                     │
        │ [Step 2: First Type]│ [Step 3: Second Type]
        ↓                     ↓
┌──────────────────┐  ┌──────────────────┐
│extract_first_type│  │extract_second_type│
│(with images)     │  │(text only)        │
│                  │  │                   │
│- Reads from raw  │  │- Reads from raw   │
│- Saves to       │  │- Saves to         │
│  /data/merged/   │  │  /data/merged/    │
│- Creates:        │  │- Creates:         │
│  extracted_      │  │  extracted_       │
│  diagnosis_test/ │  │  diagnosis_test/  │
│                  │  │  + tooth_chart_    │
│                  │  │    results.jsonl  │
└──────────────────┘  └──────────────────┘
        │                     │
        └──────────┬──────────┘
                   │
                   ↓
        ┌──────────────────────┐
        │  /data/merged/       │
        │  <patient>/           │
        │  extracted_diagnosis_│
        │  test/               │
        │  - diagnosis_img_*.png│
        │  - diagnosis_groups. │
        │    txt                │
        │  - tooth_chart_      │
        │    results.jsonl     │
        │    (2nd type only)   │
        └──────────────────────┘
```

---

## Summary

### ✅ Your Logic is CORRECT:

1. **`extract_diagnosis.ipynb`** = Initial extraction from raw data
2. **`extract_first_type.ipynb`** = Process first type → `/data/merged/`
3. **`extract_second_type.ipynb`** = Process second type → `/data/merged/`

### ✅ Your Observation is CORRECT:

**For essential raw data generation, there is NO difference between:**
- `extract_diagnosis.ipynb`
- `extract_diagnosis_test0.ipynb`

**They both:**
- Parse Word documents the same way
- Extract images identically
- Extract text identically
- Save images the same way

**The only differences are:**
- Output folder name (`extracted_diagnosis` vs `extracted_diagnosis_test`)
- Text grouping strategy (by image vs by diagnosis point)
- File handling (skip existing vs overwrite)

**These differences don't affect the core extraction of raw data from Word documents.**

---

## Recommendation

Your pipeline logic is sound:
1. Use `extract_diagnosis.ipynb` for initial extraction (or `extract_diagnosis_test0.ipynb` - they're equivalent for extraction)
2. Use `extract_first_type.ipynb` to process first type patients to `/data/merged/`
3. Use `extract_second_type.ipynb` to process second type patients to `/data/merged/`

This creates a clean separation:
- **Raw extraction** → stays in raw data folder
- **Processed data** → goes to `/data/merged/` for pipeline use

