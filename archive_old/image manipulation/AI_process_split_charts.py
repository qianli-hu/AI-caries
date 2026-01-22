#!/usr/bin/env python3
"""
Process split diagnosis images with 2 quadrants using Gemini AI.

This script processes images from patient folders that have been split into
upper/lower regions, where each image contains only 2 quadrants.

Input: /home/qianli/data/merged/<numbered_patient_folder>麻/extracted_diagnosis_test/split_images
Output: /home/qianli/data/merged/<numbered_patient_folder>麻/extracted_diagnosis_test/split_images_grid
"""

import os
import json
import glob
from pathlib import Path
from google import genai
from google.genai import types
from tqdm import tqdm
import logging
  
# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Gemini AI prompt for 2-quadrant dental charts
PROMPT = """Task:

You are a children's dentist: make the best clinical judgments.  
You will be given two images in this order:

1. A **reference image** containing 3 worked examples with ground-truth JSON outputs (study these carefully).  
2. A **target image** that you must analyze and return JSON for.

*****
Image & Structure
- Each chart is divided into **two regions** (left and right) by a **thick dark vertical line** in the center.
- These regions correspond to the two sides of the dental arch shown.
- Your output must therefore be a **list of two elements**, in the following order:
  - index `0` → left region of the chart  
  - index `1` → right region of the chart
- Each region usually contains teeth labeled **A–E**, sometimes "6" for molars.
- Occasionally, teeth are labeled **1–5** instead of A–E; in that case **map 1→A, 2→B, 3→C, 4→D, 5→E**, and use the letters (A–E) in the output.  
  Keep "6" as the numeric label for molars.
- Superscripts or text above each tooth represent the **affected surfaces**.

*****
Valid Surface Abbreviations (only these)
- M = Mesial  
- D = Distal  
- O = Occlusal  
- B = Buccal  
- L = Lingual  
- I = Incisal  
- La = Labial  
- P = Palatal  

Combinations such as `MO`, `DOB`, `LaPI`, `MDLaP`, `MDLaPI` are valid.

*****
Error-Handling, Autocorrect & Consistency Rules
- **Never drop visible surface letters** — include all visible surfaces, even if overlapping or partially obscured.
- **No repetition of letters** in any surface code (e.g., `OO` → `O` or correct clinically to `DO` if plausible).  
  Exception: `L` and `La` are distinct (so `LaL` is valid).
- **Do not invent new letters.**
- **OCR autocorrect rules (apply aggressively when blurry):**
  - `T` → `I`
  - `N` → `M`
  - `H` → `D`
  - Lowercase → uppercase (except keep `La` = capital L + lowercase a)
- **D vs I:** Carefully distinguish **D (Distal)** vs **I (Incisal)**. Prefer clinically plausible surfaces.
- When OCR gives implausible repetitions like `MOO` or `ODD`, collapse duplicates and infer the most likely correct combination.
- If the text is ambiguous and no confident correction can be made, choose the **most conservative valid interpretation** (e.g., just `"O"`).

*****
Critical Error Conditions (must be avoided)
- Marking a region as `{}` or `[]` when teeth are clearly visible.
- Adding teeth in a region that is clearly empty.
- Mixing teeth between left and right regions (respect the **dark vertical divider** — it separates the two halves).
- Using invalid surface letters (outside allowed abbreviations).
- Dropping visible surfaces or creating duplicates (`OO`, `DD`, etc.).

*****
Output Format (strict)
- Return a JSON **list of two lists**, corresponding to `[Left, Right]`.
- Each inner list contains a **sequence of tooth dictionaries**, ordered **left to right** as they appear visually.
- Each dictionary must include:
  - The tooth label (A–E or 6)
  - The surface code (or `""` if no code is visible)
- **If no teeth are present in either region, return an empty list `[]` for that region.**
- **If no teeth are present in both regions, return `[[], []]`.**

Example:
```json
[
  [{"A": "MO"}, {"B": ""}, {"C": "DOB"}],
  [{"A": ""}, {"B": "O"}]
]

Example with empty regions:
```json
[
  [],
  [{"A": "MO"}]
]

Example with no teeth at all:
```json
[
  [],
  []
]

Ground truths (for the reference image uploaded)
Example 1:
[
[{"6": "OB"}],
[{"C": "MDLa"}, {"E": "MOBL"}, {"6": "MOBL"}]
]

Example 2:
[
[{"E": "MOP"}, {"D": "MDO"}, {"C": "La"}, {"B": "MDLaPI"}, {"A": "MDLaPI"}],
[{"A": "MDLaPI"}, {"B": "MDLaPI"}, {"C": "La"}, {"D": "MDO"}]
]

Example 3:
[
[{"E": ""}, {"D": ""}],
[{"D": ""}]
]

Final Instruction
Now analyze the target image and return only the JSON output in the exact format described above.

Output a list of two regions, [Left, Right], divided by the dark vertical line.

Within each region, include teeth in left-to-right visual order.

Map any numeric 1–5 labels to A–E.

Avoid duplicate surface letters and never omit visible teeth.

Return only the JSON list — no explanations or extra text."""

def process_single_image(client, uploaded_ref_image, image_path, max_retries=5):
    """
    Process a single split image using Gemini AI.
    
    Args:
        client: Gemini client instance
        uploaded_ref_image: Uploaded reference image
        image_path (str): Path to the image file
        max_retries (int): Maximum number of retry attempts
        
    Returns:
        dict: Parsed JSON result or None if failed
    """
    logger.info(f"Processing image: {os.path.basename(image_path)}")
    
    try:
        with open(image_path, 'rb') as f:
            image_bytes = f.read()
        
        # Prepare content for Gemini
        contents = []
        if uploaded_ref_image:
            contents.append(uploaded_ref_image)
        contents.extend([
            PROMPT,
            types.Part.from_bytes(
                data=image_bytes,
                mime_type='image/jpeg',
            )
        ])
        
        # Call Gemini API with retries
        for attempt in range(max_retries):
            try:
                response = client.models.generate_content(
                    model='gemini-2.5-flash',
                    contents=contents
                )
                
                result_text = response.text.strip()
                
                # Clean up response if it's wrapped in code blocks
                if result_text.startswith("```"):
                    result_text = result_text.split('\n', 1)[1].rsplit('```', 1)[0]
                
                # Parse JSON
                result = json.loads(result_text)
                
                # Validate result format
                if isinstance(result, list) and len(result) == 2:
                    logger.info(f"Successfully processed {os.path.basename(image_path)}")
                    return result
                else:
                    logger.warning(f"Invalid result format for {os.path.basename(image_path)}: {result}")
                    if attempt < max_retries - 1:
                        continue
                    
            except json.JSONDecodeError as e:
                logger.warning(f"JSON decode error for {os.path.basename(image_path)} (attempt {attempt + 1}): {e}")
                if attempt < max_retries - 1:
                    continue
            except Exception as e:
                logger.warning(f"API error for {os.path.basename(image_path)} (attempt {attempt + 1}): {e}")
                if attempt < max_retries - 1:
                    continue
        
        logger.error(f"Failed to process {os.path.basename(image_path)} after {max_retries} attempts")
        return None
        
    except Exception as e:
        logger.error(f"Error processing {os.path.basename(image_path)}: {e}")
        return None

def process_patient_folder(client, uploaded_ref_image, patient_folder_path):
    """
    Process all split images in a patient folder.
    
    Args:
        client: Gemini client instance
        uploaded_ref_image: Uploaded reference image
        patient_folder_path (str): Path to patient folder
    """
    patient_name = os.path.basename(patient_folder_path)
    logger.info(f"Processing patient folder: {patient_name}")
    
    # Define input and output paths according to the specified format
    input_dir = os.path.join(patient_folder_path, "extracted_diagnosis_test", "split_images")
    output_dir = os.path.join(patient_folder_path, "extracted_diagnosis_test", "split_images_grid")
    
    # Check if input directory exists
    if not os.path.exists(input_dir):
        logger.warning(f"Input directory not found: {input_dir}")
        return
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"Output directory: {output_dir}")
    
    # Find all image files
    image_extensions = ['*.png', '*.jpg', '*.jpeg']
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(input_dir, ext)))
    
    if not image_files:
        logger.warning(f"No image files found in {input_dir}")
        return
    
    # Sort files for consistent processing order
    image_files.sort()
    logger.info(f"Found {len(image_files)} images to process")
    
    # Process each image
    for image_path in tqdm(image_files, desc=f"Processing {patient_name}"):
        # Generate output filename according to the specified format
        # Input: diagnosis_img_1_split_lower0.png -> diagnosis_img_1_split_lower_grid.txt
        # Remove the extra "0" after lower/upper
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        # Remove the trailing "0" if it exists after lower/upper
        if base_name.endswith('0') and ('_lower0' in base_name or '_upper0' in base_name):
            base_name = base_name[:-1]  # Remove the last character (0)
        output_filename = f"{base_name}_grid.txt"
        output_path = os.path.join(output_dir, output_filename)
        
        # Skip if output already exists
        if os.path.exists(output_path):
            logger.info(f"Output already exists, skipping: {output_filename}")
            continue
        
        # Process image
        result = process_single_image(client, uploaded_ref_image, image_path)
        
        if result is not None:
            # Save result to file
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            logger.info(f"Saved result to: {output_filename}")
        else:
            logger.error(f"Failed to process: {os.path.basename(image_path)}")

def main():
    """Main function to run the image processing."""
    # Configuration
    BASE_DATA_DIR = "/home/qianli/data/merged"
    REFERENCE_IMAGE_PATH = "/home/qianli/data/code/reference_image/reference_image5.jpg"  # Update this path
    
    # Get API key
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        logger.error("GOOGLE_API_KEY environment variable not set")
        return
    
    # Check if base directory exists
    if not os.path.exists(BASE_DATA_DIR):
        logger.error(f"Base data directory not found: {BASE_DATA_DIR}")
        return
    
    # Initialize Gemini client
    client = genai.Client(api_key=api_key)
    
    # Upload reference image if available
    uploaded_ref_image = None
    if REFERENCE_IMAGE_PATH and os.path.exists(REFERENCE_IMAGE_PATH):
        try:
            uploaded_ref_image = client.files.upload(file=REFERENCE_IMAGE_PATH)
            logger.info(f"Reference image uploaded: {REFERENCE_IMAGE_PATH}")
        except Exception as e:
            logger.warning(f"Failed to upload reference image: {e}")
    else:
        logger.warning("No reference image provided or file not found. Processing without reference.")
    
    # Find all patient folders
    patient_folders = []
    for item in os.listdir(BASE_DATA_DIR):
        item_path = os.path.join(BASE_DATA_DIR, item)
        if os.path.isdir(item_path) and not item.startswith('.'):
            patient_folders.append(item_path)
    
    logger.info(f"Found {len(patient_folders)} patient folders")
    
    # Process each patient folder
    for patient_folder in tqdm(patient_folders, desc="Processing patients"):
        try:
            process_patient_folder(client, uploaded_ref_image, patient_folder)
        except Exception as e:
            logger.error(f"Error processing patient folder {patient_folder}: {e}")
            continue
    
    logger.info("Processing completed!")

if __name__ == "__main__":
    main()
