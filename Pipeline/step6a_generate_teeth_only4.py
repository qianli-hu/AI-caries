from find_text_only_diagnosis import find_text_only_diagnosis

"""
EXECUTION ORDER: Step 7a (after Steps 5 and 6, can run in parallel with Step 7b)

Generate training data to 1. include only 10 teeth patients 2. describe teeth from left to right 3. output only healthy teeth as a list
"""

#!/usr/bin/env python3
import os
import json
import random
import cv2
import numpy as np
import zipfile
import re
import pandas as pd
from xml.etree import ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class TeethOnlyTrainingDatasetGenerator:
    def __init__(self, 
                 image_base_dir: str = "/data/training_data/resized_photos/600400_version0",
                 text_base_dir: str = "/home/qianli/data/merged",
                 raw_data_dir: str = "/data/training_data/AI_Caries_raw_data",
                 output_dir: str = "/home/qianli/data/code/Qwen2-VL-Finetune/data"):
        self.image_base_dir = Path(image_base_dir)
        self.text_base_dir = Path(text_base_dir)
        self.raw_data_dir = Path(raw_data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        random.seed(42)
        np.random.seed(42)
        
        # Expected image patterns
        self.expected_images = {
            "upper": "术前上颌",
            "lower": "术前下颌", 
            "centric": "术前正中开口"
        }
        
        # Image variation keywords (matching photo_resizer_augmenter.py output)
        self.variation_keywords = ["original", "tilt"]  # Exclude "shift"
        
        # Augmentation tracking
        self.augmentation_stats = {
            "both_foremost_false_high": 0,  # 40 copies
            "both_foremost_false_low": 0,   # 20 copies
            "both_second_ninth_healthy": 0, # 10 copies
            "one_foremost_false": 0,        # 10 copies
            "at_least_8_healthy": 0,        # 5 copies
            "other": 0                      # 1 copy (no augmentation)
        }
        
    def find_patient_directories(self) -> List[Path]:
        """Find patient directories that have both images and JSONL data"""
        patient_dirs = []
        if not self.image_base_dir.exists():
            logger.error(f"Image base directory {self.image_base_dir} does not exist!")
            return patient_dirs
            
        for patient_folder in self.image_base_dir.iterdir():
            if patient_folder.is_dir():
                # Check for JSONL files in text directory
                text_patient_dir = self.text_base_dir / patient_folder.name / "extracted_diagnosis_test"
                corrected_jsonl = text_patient_dir / "tooth_chart_results_corrected0.jsonl"
                fallback_jsonl = text_patient_dir / "tooth_chart_results.jsonl"
                
                if corrected_jsonl.exists() or fallback_jsonl.exists():
                    patient_dirs.append(patient_folder)
                else:
                    logger.debug(f"No JSONL data found for patient: {patient_folder.name}")
        return patient_dirs
    
    def load_jsonl_data(self, patient_name: str, patient_folder: Path) -> Tuple[Optional[List[Dict]], bool]:
        """Load JSONL data for a patient, using corrected version unless patient has text-only diagnosis. Returns (data, used_fallback)"""
        text_patient_dir = self.text_base_dir / patient_name / "extracted_diagnosis_test"
        corrected_jsonl = text_patient_dir / "tooth_chart_results_corrected0.jsonl"
        fallback_jsonl = text_patient_dir / "tooth_chart_results.jsonl"
        
        # Check if patient has text-only diagnosis
        has_text_only_diagnosis = find_text_only_diagnosis(patient_name)
        
        # Use fallback if patient has text-only diagnosis, otherwise prefer corrected
        if has_text_only_diagnosis:
            jsonl_file = fallback_jsonl
            used_fallback = True
        else:
            jsonl_file = corrected_jsonl if corrected_jsonl.exists() else fallback_jsonl
            used_fallback = not corrected_jsonl.exists()
        
        try:
            data = []
            with open(jsonl_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        data.append(json.loads(line))
            return data, used_fallback
        except Exception as e:
            logger.error(f"Error loading JSONL file {jsonl_file}: {e}")
            return None, used_fallback
    
    def parse_tooth_damage(self, jsonl_data: List[Dict]) -> Tuple[Optional[Dict[str, Dict[str, List[bool]]]], bool]:
        """Parse JSONL data to extract tooth damage information. Returns (damage_data, has_6th_teeth)"""
        # Initialize with 6 teeth (A-F), will drop 6th if not present
        damage_data = {
            "upper": {"left": [False] * 6, "right": [False] * 6},
            "lower": {"left": [False] * 6, "right": [False] * 6}
        }
        
        # Track which teeth are actually present
        present_teeth = set()
        
        for entry in jsonl_data:
            for symptom, jaw_data in entry.items():
                # jaw_data is a list of 4 elements: [upper_left, upper_right, lower_left, lower_right]
                for jaw_idx, teeth_dict in enumerate(jaw_data):
                    if not teeth_dict:  # Skip empty dicts
                        continue
                    
                    # Determine jaw and side
                    if jaw_idx == 0:  # upper_left
                        jaw, side = "upper", "left"
                    elif jaw_idx == 1:  # upper_right
                        jaw, side = "upper", "right"
                    elif jaw_idx == 2:  # lower_left
                        jaw, side = "lower", "left"
                    else:  # lower_right
                        jaw, side = "lower", "right"
                    
                    # Mark affected teeth as True
                    for tooth, surface in teeth_dict.items():
                        if tooth in ['A', 'B', 'C', 'D', 'E', '6']:
                            if tooth == '6':
                                # Track 6th teeth presence for exclusion
                                present_teeth.add(tooth)
                                continue
                            tooth_idx = ord(tooth) - ord('A')  # A=0, B=1, etc.
                            damage_data[jaw][side][tooth_idx] = True
                            present_teeth.add(tooth)
        
        # Check if 6th teeth ("6") are present - if so, exclude this patient
        has_6th_teeth = '6' in present_teeth
        if has_6th_teeth:
            return None, True
        
        # Drop 6th position since 6th tooth not present
        for jaw in damage_data:
            for side in damage_data[jaw]:
                damage_data[jaw][side] = damage_data[jaw][side][:5]
        
        return damage_data, False
    
    def determine_augmentation_category(self, damage_data: Dict[str, List[bool]], jaw: str) -> str:
        """Determine which augmentation category a jaw belongs to based on tooth health patterns"""
        jaw_data = damage_data[jaw]
        
        # Get left-to-right teeth in the same order as generate_expected_output
        left_teeth = jaw_data["left"][::-1]  # E to A
        right_teeth = jaw_data["right"]      # A to E
        all_teeth = left_teeth + right_teeth
        
        # Check foremost teeth (leftmost and rightmost)
        leftmost_healthy = not left_teeth[0]  # Left_E (index 0)
        rightmost_healthy = not right_teeth[-1]  # Right_E (index -1)
        
        # Count healthy teeth (False values)
        healthy_count = sum(1 for tooth in all_teeth if not tooth)
        
        # Determine category
        if leftmost_healthy and rightmost_healthy:
            if healthy_count > 5:
                return "both_foremost_false_high"
            else:
                return "both_foremost_false_low"
        # 3) Both 2nd and 9th positions healthy (left-to-right indexing 1..10)
        elif (len(all_teeth) >= 9) and (not all_teeth[1]) and (not all_teeth[8]):
            return "both_second_ninth_healthy"
        elif leftmost_healthy or rightmost_healthy:
            return "one_foremost_false"
        elif healthy_count >= 8:
            return "at_least_8_healthy"
        else:
            return "other"
    
    def get_augmentation_multiplier(self, category: str) -> int:
        """Get the number of copies to create for each category"""
        multipliers = {
            "both_foremost_false_high": 16,
            "both_foremost_false_low": 8,
            "both_second_ninth_healthy": 16,
            "one_foremost_false": 3,
            "at_least_8_healthy": 2,
            "other": 1
        }
        return multipliers.get(category, 1)
    
    def find_images_in_patient_folder(self, patient_folder: Path) -> Dict[str, Dict[str, List[Path]]]:
        """Find images with different variations (original, tilt, shift)"""
        images = {
            "upper": {"original": [], "tilt": [], "shift": []},
            "lower": {"original": [], "tilt": [], "shift": []},
            "centric": {"original": [], "tilt": [], "shift": []}
        }
        
        for image_type, expected_name in self.expected_images.items():
            for file_path in patient_folder.iterdir():
                if file_path.is_file() and file_path.suffix.lower() in ['.jpg', '.jpeg']:
                    filename = file_path.name.lower()
                    expected_lower = expected_name.lower()
                    
                    if expected_lower in filename:
                        # Check for variation type based on photo_resizer_augmenter.py naming
                        if "_tilt_" in filename:
                            images[image_type]["tilt"].append(file_path)
                        elif "_shift_" in filename:
                            images[image_type]["shift"].append(file_path)
                        else:
                            # If no variation keyword, treat as original
                            images[image_type]["original"].append(file_path)
        
        return images
    
    def create_prompts(self) -> Dict[str, str]:
        """Create prompts for upper and lower jaw analysis"""
        prompts = {
            "upper": """You are a dentist examining a child's upper jaw image. Scan the teeth from left to right.

There are 10 teeth positions numbered left to right: teeth_one, teeth_two, teeth_three, teeth_four, teeth_five, teeth_six, teeth_seven, teeth_eight, teeth_nine, teeth_ten.

Output ONLY the teeth that appear healthy and normal. When in doubt, label as healthy.

Output format: A Python list of healthy tooth numbers, e.g., ["teeth_one", "teeth_three", "teeth_six"]
""",
            
            "lower": """You are a dentist examining a lower jaw X-ray image. Scan the teeth from left to right.

There are 10 teeth positions numbered left to right: teeth_one, teeth_two, teeth_three, teeth_four, teeth_five, teeth_six, teeth_seven, teeth_eight, teeth_nine, teeth_ten.

Output ONLY the teeth that appear healthy and normal. When in doubt, label as healthy.

Output format: A Python list of healthy tooth numbers, e.g., ["teeth_one", "teeth_three", "teeth_six"]
"""
        }
        return prompts
    
    def generate_expected_output(self, damage_data: Dict[str, List[bool]], jaw: str) -> str:
        """Generate expected output listing only healthy teeth"""
        jaw_data = damage_data[jaw]
        
        # Correct left-to-right ordering: [left_E, left_D, left_C, left_B, left_A, right_A, right_B, right_C, right_D, right_E]
        # Left side needs to be reversed (E is leftmost, A is leftmost center)
        # Right side stays normal (A is rightmost center, E is rightmost)
        left_to_right_teeth = []
        
        # Add left side teeth in reverse order (E to A)
        left_to_right_teeth.extend(jaw_data["left"][::-1])
        
        # Add right side teeth in normal order (A to E)
        left_to_right_teeth.extend(jaw_data["right"])
        
        # Collect only healthy teeth (False values = healthy)
        healthy_teeth = []
        name_map = {
            1: "teeth_one", 2: "teeth_two", 3: "teeth_three", 4: "teeth_four", 5: "teeth_five",
            6: "teeth_six", 7: "teeth_seven", 8: "teeth_eight", 9: "teeth_nine", 10: "teeth_ten"
        }
        for i, is_damaged in enumerate(left_to_right_teeth, start=1):
            if not is_damaged:  # False means healthy
                healthy_teeth.append(name_map[i])
        
        # Return as Python list string
        return json.dumps(healthy_teeth, ensure_ascii=False)

    def count_healthy_teeth(self, damage_data: Dict[str, List[bool]], jaw: str) -> int:
        """Return the count of healthy teeth (False) for a given jaw in left-to-right order."""
        jaw_data = damage_data[jaw]
        left_to_right_teeth = []
        left_to_right_teeth.extend(jaw_data["left"][::-1])
        left_to_right_teeth.extend(jaw_data["right"])
        return sum(1 for tooth_is_damaged in left_to_right_teeth if not tooth_is_damaged)

    def count_per_tooth_in_samples(self, samples: List[Dict[str, Any]]) -> Dict[int, int]:
        """Count healthy occurrences per tooth index (1..10) across generated samples by parsing expected outputs."""
        name_to_index = {
            "teeth_one": 1, "teeth_two": 2, "teeth_three": 3, "teeth_four": 4, "teeth_five": 5,
            "teeth_six": 6, "teeth_seven": 7, "teeth_eight": 8, "teeth_nine": 9, "teeth_ten": 10
        }
        counts: Dict[int, int] = {i: 0 for i in range(1, 11)}
        for s in samples:
            try:
                conv = s.get("conversations", [])
                if len(conv) < 2:
                    continue
                expected_str = conv[1].get("value", "[]")
                healthy_list = json.loads(expected_str)
                for name in healthy_list:
                    idx = name_to_index.get(name)
                    if idx is not None:
                        counts[idx] += 1
            except Exception:
                continue
        return counts
    
    def create_training_sample(self, 
                             patient_name: str,
                             jaw: str,
                             image_variation: str,
                             images: Dict[str, Dict[str, List[Path]]],
                             damage_data: Dict[str, Dict[str, List[bool]]],
                             prompts: Dict[str, str]) -> Optional[Dict[str, Any]]:
        """Create a single training sample"""
        sample_id = f"{patient_name}_{jaw}_{image_variation}"
        
        # Get images for the specified jaw and variation
        jaw_images = images.get(jaw, {}).get(image_variation, [])
        if not jaw_images:
            logger.warning(f"No {image_variation} images found for {sample_id}, skipping this sample")
            return None
        
        # Randomly select one image from available variations
        selected_image = random.choice(jaw_images)
        image_path = f"600400_version0/{patient_name}/{selected_image.name}"
        
        # Generate expected output
        expected_output = self.generate_expected_output(damage_data, jaw)
        
        # Create conversation
        conversation = [
            {
                "from": "human",
                "value": f"<image>\n{prompts[jaw]}"
            },
            {
                "from": "gpt", 
                "value": expected_output
            }
        ]
        
        return {
            "id": sample_id,
            "image": [image_path],
            "conversations": conversation
        }
    
    def generate_patient_samples(self, patient_folder: Path, damage_data: Dict[str, Dict[str, List[bool]]], prompts: Dict[str, str], upsample: bool = True) -> List[Dict[str, Any]]:
        """Generate all samples for a single patient with optional augmentation using sampling with replacement (cycling through images)"""
        patient_name = patient_folder.name
        images = self.find_images_in_patient_folder(patient_folder)
        samples = []
        
        # Map each jaw to its category
        jaw_categories = {}
        for jaw in ["upper", "lower"]:
            category = self.determine_augmentation_category(damage_data, jaw)
            jaw_categories[jaw] = category
        
        # If no upsampling (for validation set), use multiplier of 1 for all categories
        if not upsample:
            # Generate samples without upsampling (validation): use ONLY original image (no variants)
            for jaw in ["upper", "lower"]:
                for variation in ["original"]:
                    jaw_images = images.get(jaw, {}).get(variation, [])
                    if not jaw_images:
                        continue
                    
                    # Just use one sample per variation (no augmentation)
                    selected_image = jaw_images[0]
                    sample_id = f"{patient_name}_{jaw}_{variation}"
                    
                    expected_output = self.generate_expected_output(damage_data, jaw)
                    conversation = [
                        {
                            "from": "human",
                            "value": f"<image>\n{prompts[jaw]}"
                        },
                        {
                            "from": "gpt", 
                            "value": expected_output
                        }
                    ]
                    
                    image_path = f"600400_version0/{patient_name}/{selected_image.name}"
                    sample = {
                        "id": sample_id,
                        "image": [image_path],
                        "conversations": conversation
                    }
                    samples.append(sample)
            
            return samples
        
        # Define processing order to reflect new rule
        category_order = [
            "both_foremost_false_high",
            "both_foremost_false_low",
            "both_second_ninth_healthy",
            "one_foremost_false",
            "at_least_8_healthy",
            "other"
        ]
        
        # Process jaws in the specified order (with upsampling for training set)
        for category in category_order:
            for jaw in ["upper", "lower"]:
                if jaw_categories[jaw] != category:
                    continue
                
                multiplier = self.get_augmentation_multiplier(category)
                samples_created_for_this_jaw = 0
                
                # Generate samples for each variation
                for variation in self.variation_keywords:
                    # Get available images for this jaw and variation
                    jaw_images = images.get(jaw, {}).get(variation, [])
                    if not jaw_images:
                        continue
                    
                    # Sample with replacement (cycling through available images)
                    # Create N samples, cycling through available images
                    for i in range(multiplier):
                        # Select image by cycling through available images
                        image_idx = i % len(jaw_images)
                        selected_image = jaw_images[image_idx]
                        
                        # Create sample ID
                        sample_id = f"{patient_name}_{jaw}_{variation}_aug_{i}" if i > 0 else f"{patient_name}_{jaw}_{variation}"
                        
                        # Generate expected output
                        expected_output = self.generate_expected_output(damage_data, jaw)
                        
                        # Create conversation
                        conversation = [
                            {
                                "from": "human",
                                "value": f"<image>\n{prompts[jaw]}"
                            },
                            {
                                "from": "gpt", 
                                "value": expected_output
                            }
                        ]
                        
                        # Create sample
                        image_path = f"600400_version0/{patient_name}/{selected_image.name}"
                        sample = {
                            "id": sample_id,
                            "image": [image_path],
                            "conversations": conversation
                        }
                        samples.append(sample)
                        samples_created_for_this_jaw += 1
                
                # Track statistics - count actual samples created
                if samples_created_for_this_jaw > 0:
                    self.augmentation_stats[category] += samples_created_for_this_jaw
        
        return samples
    
    def generate_dataset(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Generate the complete dataset with proper patient-level train/val split to avoid data leakage"""
        logger.info("Starting teeth-only dataset generation...")
        patient_dirs = self.find_patient_directories()
        if not patient_dirs:
            logger.error("No patient directories found!")
            return [], []
        
        logger.info(f"Found {len(patient_dirs)} patient directories")
        
        # STEP 1: Collect all valid patients first (patient-level split to avoid data leakage)
        valid_patients = []
        excluded_patients = []
        fallback_patients = []
        
        for patient_folder in patient_dirs:
            patient_name = patient_folder.name
            
            # Load and parse JSONL data
            jsonl_data, used_fallback = self.load_jsonl_data(patient_name, patient_folder)
            if jsonl_data is None:
                logger.error(f"Failed to load JSONL data for {patient_name}")
                continue
            
            if used_fallback:
                fallback_patients.append(patient_name)
            
            damage_data, has_6th_teeth = self.parse_tooth_damage(jsonl_data)
            if has_6th_teeth:
                excluded_patients.append(patient_name)
                continue
            
            valid_patients.append({
                'folder': patient_folder,
                'name': patient_name,
                'damage_data': damage_data
            })
        
        # Summarize exclusions and fallback usage without listing patients
        logger.info(f"🚫 Excluded patients with 6th teeth: {len(excluded_patients)}")
        logger.info(f"🔄 Used fallback JSONL for patients: {len(fallback_patients)}")
        
        # STEP 2: Split patients (not samples!) into train/val to avoid data leakage
        logger.info(f"📋 Found {len(valid_patients)} valid patients")
        random.shuffle(valid_patients)
        split_idx = int(len(valid_patients) * 0.85)
        train_patients = valid_patients[:split_idx]
        val_patients = valid_patients[split_idx:]
        
        logger.info(f"📊 Patient split: {len(train_patients)} train patients, {len(val_patients)} val patients")
        
        # STEP 3: Generate samples separately for train and val patients
        prompts = self.create_prompts()
        train_samples = []
        val_samples = []
        
        # Reset stats for separate tracking (optional - could track separately)
        self.augmentation_stats = {
            "both_foremost_false_high": 0,
            "both_foremost_false_low": 0,
            "both_second_ninth_healthy": 0,
            "one_foremost_false": 0,
            "at_least_8_healthy": 0,
            "other": 0
        }
        
        logger.info("Generating TRAIN samples...")
        for patient_info in train_patients:
            patient_name = patient_info['name']
            patient_folder = patient_info['folder']
            damage_data = patient_info['damage_data']
            
            logger.debug(f"Processing train patient: {patient_name}")
            patient_samples = self.generate_patient_samples(patient_folder, damage_data, prompts)
            train_samples.extend(patient_samples)
            logger.debug(f"Generated {len(patient_samples)} samples for {patient_name}")
        
        logger.info("Generating VAL samples...")
        for patient_info in val_patients:
            patient_name = patient_info['name']
            patient_folder = patient_info['folder']
            damage_data = patient_info['damage_data']
            
            logger.debug(f"Processing val patient: {patient_name}")
            patient_samples = self.generate_patient_samples(patient_folder, damage_data, prompts, upsample=False)
            val_samples.extend(patient_samples)
            logger.debug(f"Generated {len(patient_samples)} samples for {patient_name}")
        
        # Compute healthy tooth counts for reporting
        def total_healthy_for(patients: List[Dict[str, Any]]) -> int:
            total = 0
            for p in patients:
                dmg = p['damage_data']
                total += self.count_healthy_teeth(dmg, 'upper')
                total += self.count_healthy_teeth(dmg, 'lower')
            return total

        train_healthy = total_healthy_for(train_patients)
        val_healthy = total_healthy_for(val_patients)
        
        # Count per-tooth healthy occurrences
        def count_per_tooth_healthy(patients: List[Dict[str, Any]]) -> Dict[int, int]:
            """Count how many times each tooth position is healthy across all patients"""
            tooth_counts = {i: 0 for i in range(1, 11)}  # teeth_one through teeth_ten
            for p in patients:
                dmg = p['damage_data']
                for jaw in ['upper', 'lower']:
                    jaw_data = dmg[jaw]
                    left_to_right = list(jaw_data["left"][::-1]) + list(jaw_data["right"])
                    for i, is_damaged in enumerate(left_to_right, start=1):
                        if not is_damaged:  # healthy
                            tooth_counts[i] += 1
            return tooth_counts
        
        train_per_tooth = count_per_tooth_healthy(train_patients)
        val_per_tooth = count_per_tooth_healthy(val_patients)
        
        name_map = {
            1: "teeth_one", 2: "teeth_two", 3: "teeth_three", 4: "teeth_four", 5: "teeth_five",
            6: "teeth_six", 7: "teeth_seven", 8: "teeth_eight", 9: "teeth_nine", 10: "teeth_ten"
        }
        
        logger.info(f"✅ Generated {len(train_samples)} train samples, {len(val_samples)} val samples")
        logger.info(f"📊 Dataset sizes: train={len(train_samples)}, val={len(val_samples)}")
        logger.info(f"🦷 Total healthy teeth (patient ground truth): train={train_healthy}, val={val_healthy}")
        logger.info("\nPer-tooth healthy occurrences (original, by patient jaws):")
        for i in range(1, 11):
            logger.info(f"  {name_map[i]}: train={train_per_tooth[i]}, val={val_per_tooth[i]}")
        
        # Per-tooth counts in the fully generated, augmented datasets
        train_aug_per_tooth = self.count_per_tooth_in_samples(train_samples)
        val_aug_per_tooth = self.count_per_tooth_in_samples(val_samples)
        logger.info("\nPer-tooth healthy occurrences (final augmented datasets):")
        for i in range(1, 11):
            logger.info(f"  {name_map[i]}: train={train_aug_per_tooth[i]}, val={val_aug_per_tooth[i]}")
        
        # Create and display augmentation statistics DataFrame
        self.create_augmentation_report()
        
        return train_samples, val_samples
    
    def create_augmentation_report(self):
        """Create and display augmentation statistics DataFrame"""
        # Create DataFrame
        df_data = []
        for category, count in self.augmentation_stats.items():
            multiplier = self.get_augmentation_multiplier(category)
            # count is now total samples created for this category
            # Original jaws can be estimated as count / (multiplier * variations_per_jaw)
            # But let's just show total samples created
            df_data.append({
                "Category": category,
                "Total_Samples_Created": count,
                "Target_Multiplier": multiplier,
                "Description": self.get_category_description(category)
            })
        
        df = pd.DataFrame(df_data)
        
        # Display the report
        logger.info("=" * 80)
        logger.info("AUGMENTATION STATISTICS REPORT")
        logger.info("=" * 80)
        print("\nAugmentation Statistics:")
        print(df.to_string(index=False))
        
        # Save to CSV
        csv_path = self.output_dir / "augmentation_report.csv"
        df.to_csv(csv_path, index=False)
        logger.info(f"\nAugmentation report saved to: {csv_path}")
        logger.info("=" * 80)
    
    def get_category_description(self, category: str) -> str:
        """Get human-readable description for each category"""
        descriptions = {
            "both_foremost_false_high": "Both outermost healthy & >5 total healthy (40x)",
            "both_foremost_false_low": "Both outermost healthy & ≤5 total healthy (20x)",
            "both_second_ninth_healthy": "Both 2nd and 9th healthy (10x)",
            "one_foremost_false": "One outermost healthy (10x)",
            "at_least_8_healthy": "At least 8 out of 10 teeth healthy (5x)",
            "other": "Other cases - no augmentation (1x)"
        }
        return descriptions.get(category, "Unknown category")
    
    def save_dataset(self, train_samples: List[Dict[str, Any]], val_samples: List[Dict[str, Any]]):
        """Save the dataset to JSON files"""
        train_file = self.output_dir / "train_teeth_only4.json"
        with open(train_file, 'w', encoding='utf-8') as f:
            json.dump(train_samples, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved training data to {train_file}")
        
        val_file = self.output_dir / "val_teeth_only4.json"
        with open(val_file, 'w', encoding='utf-8') as f:
            json.dump(val_samples, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved validation data to {val_file}")

def main():
    generator = TeethOnlyTrainingDatasetGenerator()
    train_samples, val_samples = generator.generate_dataset()
    
    if train_samples or val_samples:
        generator.save_dataset(train_samples, val_samples)
        logger.info("Teeth-only dataset generation completed successfully!")
    else:
        logger.error("No samples generated!")

if __name__ == "__main__":
    main()
