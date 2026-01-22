#!/usr/bin/env python3
"""
EXECUTION ORDER: Step 7b (after Steps 5 and 6, can run in parallel with Step 7a)

Generate symptom-only training dataset.
Identifies symptoms for affected teeth from images and chart data.
"""
import json
import logging
import random
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from xml.etree import ElementTree as ET


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

from find_text_only_diagnosis import find_text_only_diagnosis
logger = logging.getLogger(__name__)


class TeethSymptomTrainingDatasetGenerator:
    def __init__(
        self,
        image_base_dir: str = "/data/training_data/resized_photos/600400_version0",
        text_base_dir: str = "/home/qianli/data/merged",
        raw_data_dir: str = "/data/training_data/AI_Caries_raw_data",
        output_dir: str = "/home/qianli/data/code/Qwen2-VL-Finetune/data",
    ):
        self.image_base_dir = Path(image_base_dir)
        self.text_base_dir = Path(text_base_dir)
        self.raw_data_dir = Path(raw_data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        random.seed(42)
        np.random.seed(42)

        self.expected_images = {
            "upper": "术前上颌",
            "lower": "术前下颌",
            "centric": "术前正中开口",
        }
        self.variation_keywords = ["original", "tilt"]
        self.allowed_symptoms = {
            "深龋",
            "根尖周炎",
            "牙髓炎",
            "残根",
            "慢性牙髓炎",
            "深窝沟",
        }
        # Symptom-specific augmentation multipliers
        self.symptom_multipliers = {
            "牙髓炎": 2,
            "深窝沟": 2,
            "慢性牙髓炎": 2,
            "根尖周炎": 1,
            "残根": 2,
        }
        # Initialize stats for each symptom
        self.augmentation_stats: Dict[str, int] = {
            symptom: 0 for symptom in self.symptom_multipliers.keys()
        }
        self.augmentation_stats["no_rarer_symptoms"] = 0

    

    def find_patient_directories(self) -> List[Path]:
        patient_dirs: List[Path] = []
        if not self.image_base_dir.exists():
            logger.error(f"Image base directory {self.image_base_dir} does not exist!")
            return patient_dirs

        for patient_folder in self.image_base_dir.iterdir():
            if not patient_folder.is_dir():
                continue
            text_patient_dir = self.text_base_dir / patient_folder.name / "extracted_diagnosis_test"
            corrected_jsonl = text_patient_dir / "tooth_chart_results_corrected0.jsonl"
            fallback_jsonl = text_patient_dir / "tooth_chart_results.jsonl"
            if corrected_jsonl.exists() or fallback_jsonl.exists():
                patient_dirs.append(patient_folder)
        return patient_dirs

    def load_jsonl_data(self, patient_name: str, patient_folder: Path) -> Tuple[Optional[List[Dict[str, Any]]], bool]:
        text_patient_dir = self.text_base_dir / patient_name / "extracted_diagnosis_test"
        corrected_jsonl = text_patient_dir / "tooth_chart_results_corrected0.jsonl"
        fallback_jsonl = text_patient_dir / "tooth_chart_results.jsonl"

        has_text_only_diagnosis = find_text_only_diagnosis(patient_name)
        if has_text_only_diagnosis:
            jsonl_file = fallback_jsonl
            used_fallback = True
        else:
            jsonl_file = corrected_jsonl if corrected_jsonl.exists() else fallback_jsonl
            used_fallback = not corrected_jsonl.exists()

        try:
            data: List[Dict[str, Any]] = []
            with open(jsonl_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        data.append(json.loads(line))
            return data, used_fallback
        except Exception as exc:
            logger.error(f"Error loading JSONL file {jsonl_file}: {exc}")
            return None, used_fallback

    def parse_tooth_symptoms(
        self, jsonl_data: List[Dict[str, Any]]
    ) -> Tuple[Optional[Dict[str, Dict[str, List[List[str]]]]], bool, Set[str], Dict[str, Dict[str, List[bool]]]]:
        symptom_data: Dict[str, Dict[str, List[Set[str]]]] = {
            "upper": {"left": [set() for _ in range(6)], "right": [set() for _ in range(6)]},
            "lower": {"left": [set() for _ in range(6)], "right": [set() for _ in range(6)]},
        }
        has_non_allowed: Dict[str, Dict[str, List[bool]]] = {
            "upper": {"left": [False] * 6, "right": [False] * 6},
            "lower": {"left": [False] * 6, "right": [False] * 6},
        }
        present_teeth: Set[str] = set()
        symptom_catalog: Set[str] = set()

        for entry in jsonl_data:
            for symptom, jaw_data in entry.items():
                symptom_catalog.add(symptom)
                if not isinstance(jaw_data, list) or len(jaw_data) != 4:
                    continue
                for jaw_idx, teeth_dict in enumerate(jaw_data):
                    if not teeth_dict:
                        continue
                    if jaw_idx == 0:
                        jaw, side = "upper", "left"
                    elif jaw_idx == 1:
                        jaw, side = "upper", "right"
                    elif jaw_idx == 2:
                        jaw, side = "lower", "left"
                    else:
                        jaw, side = "lower", "right"
                    for tooth, _surface in teeth_dict.items():
                        if tooth in ["A", "B", "C", "D", "E", "6"]:
                            if tooth == "6":
                                present_teeth.add("6")
                                continue
                            idx = ord(tooth) - ord("A")
                            if symptom in self.allowed_symptoms:
                                symptom_data[jaw][side][idx].add(symptom)
                            else:
                                has_non_allowed[jaw][side][idx] = True
                            present_teeth.add(tooth)

        if "6" in present_teeth:
            return None, True, symptom_catalog, {}

        final_data: Dict[str, Dict[str, List[List[str]]]] = {"upper": {"left": [], "right": []}, "lower": {"left": [], "right": []}}
        final_has_non_allowed: Dict[str, Dict[str, List[bool]]] = {"upper": {"left": [], "right": []}, "lower": {"left": [], "right": []}}
        for jaw in ["upper", "lower"]:
            for side in ["left", "right"]:
                trimmed = symptom_data[jaw][side][:5]
                final_data[jaw][side] = [sorted(list(symptoms)) for symptoms in trimmed]
                final_has_non_allowed[jaw][side] = has_non_allowed[jaw][side][:5]

        return final_data, False, symptom_catalog, final_has_non_allowed

    def get_symptom_multiplier(self, symptom_data: Dict[str, Dict[str, List[List[str]]]], jaw: str) -> int:
        """Get the maximum multiplier for symptoms present in a jaw.
        
        Returns the highest multiplier among all symptoms present in the jaw.
        If no symptoms with multipliers are present, returns 1.
        """
        jaw_data = symptom_data[jaw]
        left_to_right_teeth = list(jaw_data["left"][::-1]) + list(jaw_data["right"])
        
        max_multiplier = 1
        present_symptoms = set()
        
        for tooth_symptoms in left_to_right_teeth:
            for symptom in tooth_symptoms:
                if symptom in self.symptom_multipliers:
                    present_symptoms.add(symptom)
                    multiplier = self.symptom_multipliers[symptom]
                    max_multiplier = max(max_multiplier, multiplier)
        
        return max_multiplier, present_symptoms

    def find_images_in_patient_folder(self, patient_folder: Path) -> Dict[str, Dict[str, List[Path]]]:
        images = {
            "upper": {"original": [], "tilt": [], "shift": []},
            "lower": {"original": [], "tilt": [], "shift": []},
            "centric": {"original": [], "tilt": [], "shift": []},
        }
        for image_type, expected_name in self.expected_images.items():
            for file_path in patient_folder.iterdir():
                if not (file_path.is_file() and file_path.suffix.lower() in [".jpg", ".jpeg"]):
                    continue
                filename = file_path.name.lower()
                expected_lower = expected_name.lower()
                if expected_lower not in filename:
                    continue
                if "_tilt_" in filename:
                    images[image_type]["tilt"].append(file_path)
                elif "_shift_" in filename:
                    images[image_type]["shift"].append(file_path)
                else:
                    images[image_type]["original"].append(file_path)
        return images

    def create_prompts(self, symptom_list: List[str] = None) -> Dict[str, str]:
        allowed_symptom_list = sorted(list(self.allowed_symptoms))
        symptom_lines = "\n".join(f"- {symptom}" for symptom in allowed_symptom_list)
        example_output = '{"teeth_one": "深龋", "teeth_three": "牙髓炎", "teeth_five": ""}'

        upper_prompt = f"""You are a dentist examining a child's upper jaw image. Review the teeth from left to right and identify every tooth that shows signs of disease.

You MUST only use symptoms from this exact list:
{symptom_lines}

For each affected tooth, assign the symptom from the list above that best matches the condition. If you are not sure about a tooth's condition or if it does not match any symptom in the list, use an empty string "" as the value.

Respond ONLY with a JSON object. The keys must be tooth identifiers (teeth_one through teeth_ten) and the values must be symptoms taken verbatim from the list above, or an empty string "" if uncertain. If no teeth appear unhealthy, respond with {{}}.

Example output:
{example_output}
"""

        lower_prompt = f"""You are a dentist examining a child's lower jaw image. Review the teeth from left to right and identify every tooth that shows signs of disease.

You MUST only use symptoms from this exact list:
{symptom_lines}

For each affected tooth, assign the symptom from the list above that best matches the condition. If you are not sure about a tooth's condition or if it does not match any symptom in the list, use an empty string "" as the value.

Respond ONLY with a JSON object. The keys must be tooth identifiers (teeth_one through teeth_ten) and the values must be symptoms taken verbatim from the list above, or an empty string "" if uncertain. If no teeth appear unhealthy, respond with {{}}.

Example output:
{example_output}
"""
        return {"upper": upper_prompt, "lower": lower_prompt}

    def generate_expected_output(
        self, 
        symptom_data: Dict[str, Dict[str, List[List[str]]]], 
        jaw: str,
        has_non_allowed: Optional[Dict[str, Dict[str, List[bool]]]] = None
    ) -> str:
        jaw_data = symptom_data[jaw]
        left_to_right_teeth = list(jaw_data["left"][::-1]) + list(jaw_data["right"])
        left_to_right_non_allowed = []
        if has_non_allowed:
            non_allowed_jaw = has_non_allowed[jaw]
            left_to_right_non_allowed = list(non_allowed_jaw["left"][::-1]) + list(non_allowed_jaw["right"])
        
        name_map = {
            1: "teeth_one",
            2: "teeth_two",
            3: "teeth_three",
            4: "teeth_four",
            5: "teeth_five",
            6: "teeth_six",
            7: "teeth_seven",
            8: "teeth_eight",
            9: "teeth_nine",
            10: "teeth_ten",
        }
        result: Dict[str, str] = {}
        for i, symptoms in enumerate(left_to_right_teeth, start=1):
            if not symptoms:
                continue
            
            # If this tooth had any non-allowed symptoms, use empty string
            if has_non_allowed and i <= len(left_to_right_non_allowed) and left_to_right_non_allowed[i - 1]:
                result[name_map[i]] = ""
            elif len(symptoms) > 1:
                # If multiple allowed symptoms, use the first one (single symptom output)
                result[name_map[i]] = symptoms[0]
            else:
                # Single allowed symptom
                result[name_map[i]] = symptoms[0]
        
        return json.dumps(result, ensure_ascii=False)

    def count_healthy_teeth(self, symptom_data: Dict[str, Dict[str, List[List[str]]]], jaw: str) -> int:
        jaw_data = symptom_data[jaw]
        left_to_right_teeth = list(jaw_data["left"][::-1]) + list(jaw_data["right"])
        return sum(1 for tooth in left_to_right_teeth if not tooth)

    def count_per_tooth_in_samples(self, samples: List[Dict[str, Any]]) -> Dict[int, int]:
        """Count how many times each tooth position appears as affected in samples."""
        name_to_index = {
            "teeth_one": 1,
            "teeth_two": 2,
            "teeth_three": 3,
            "teeth_four": 4,
            "teeth_five": 5,
            "teeth_six": 6,
            "teeth_seven": 7,
            "teeth_eight": 8,
            "teeth_nine": 9,
            "teeth_ten": 10,
        }
        counts: Dict[int, int] = {i: 0 for i in range(1, 11)}
        for sample in samples:
            conv = sample.get("conversations", [])
            if len(conv) < 2:
                continue
            try:
                expected_str = conv[1].get("value", "{}")
                data = json.loads(expected_str)
            except Exception:
                continue
            for tooth_name in data.keys():
                idx = name_to_index.get(tooth_name)
                if idx is not None:
                    counts[idx] += 1
        return counts

    def count_symptom_occurrences_per_tooth(self, samples: List[Dict[str, Any]]) -> Dict[str, Dict[int, int]]:
        """Count occurrences of each symptom per tooth position across all samples.
        
        Returns: Dict[symptom, Dict[tooth_position, count]]
        Example: {"牙髓炎": {1: 5, 3: 2, 7: 1}, "深龋": {2: 10, 4: 8}, ...}
        """
        name_to_index = {
            "teeth_one": 1,
            "teeth_two": 2,
            "teeth_three": 3,
            "teeth_four": 4,
            "teeth_five": 5,
            "teeth_six": 6,
            "teeth_seven": 7,
            "teeth_eight": 8,
            "teeth_nine": 9,
            "teeth_ten": 10,
        }
        
        # Initialize counts for all symptoms (including empty string)
        symptom_counts: Dict[str, Dict[int, int]] = {}
        all_symptoms = set(self.allowed_symptoms) | {""}
        
        for symptom in all_symptoms:
            symptom_counts[symptom] = {i: 0 for i in range(1, 11)}
        
        for sample in samples:
            conv = sample.get("conversations", [])
            if len(conv) < 2:
                continue
            try:
                expected_str = conv[1].get("value", "{}")
                data = json.loads(expected_str)
            except Exception:
                continue
            
            for tooth_name, symptom in data.items():
                idx = name_to_index.get(tooth_name)
                if idx is not None:
                    # Use empty string as key if symptom is empty
                    symptom_key = symptom if symptom else ""
                    if symptom_key not in symptom_counts:
                        symptom_counts[symptom_key] = {i: 0 for i in range(1, 11)}
                    symptom_counts[symptom_key][idx] += 1
        
        return symptom_counts

    def create_training_sample(
        self,
        patient_name: str,
        jaw: str,
        image_variation: str,
        images: Dict[str, Dict[str, List[Path]]],
        symptom_data: Dict[str, Dict[str, List[List[str]]]],
        prompts: Dict[str, str],
    ) -> Optional[Dict[str, Any]]:
        sample_id = f"{patient_name}_{jaw}_{image_variation}"
        jaw_images = images.get(jaw, {}).get(image_variation, [])
        if not jaw_images:
            logger.warning(f"No {image_variation} images found for {sample_id}, skipping this sample")
            return None
        selected_image = random.choice(jaw_images)
        image_path = f"600400_version0/{patient_name}/{selected_image.name}"
        expected_output = self.generate_expected_output(symptom_data, jaw)
        conversation = [
            {"from": "human", "value": f"<image>\n{prompts[jaw]}"},
            {"from": "gpt", "value": expected_output},
        ]
        return {"id": sample_id, "image": [image_path], "conversations": conversation}

    def generate_patient_samples(
        self,
        patient_folder: Path,
        symptom_data: Dict[str, Dict[str, List[List[str]]]],
        prompts: Dict[str, str],
        upsample: bool = True,
        has_non_allowed: Optional[Dict[str, Dict[str, List[bool]]]] = None,
    ) -> List[Dict[str, Any]]:
        patient_name = patient_folder.name
        images = self.find_images_in_patient_folder(patient_folder)
        samples: List[Dict[str, Any]] = []

        if not upsample:
            # Validation set: no augmentation, original images only
            for jaw in ["upper", "lower"]:
                jaw_images = images.get(jaw, {}).get("original", [])
                if not jaw_images:
                    continue
                selected_image = jaw_images[0]
                sample_id = f"{patient_name}_{jaw}_original"
                expected_output = self.generate_expected_output(symptom_data, jaw, has_non_allowed)
                conversation = [
                    {"from": "human", "value": f"<image>\n{prompts[jaw]}"},
                    {"from": "gpt", "value": expected_output},
                ]
                image_path = f"600400_version0/{patient_name}/{selected_image.name}"
                samples.append({"id": sample_id, "image": [image_path], "conversations": conversation})
            return samples

        # Training set: symptom-based augmentation
        for jaw in ["upper", "lower"]:
            multiplier, present_symptoms = self.get_symptom_multiplier(symptom_data, jaw)
            
            samples_created = 0
            for variation in self.variation_keywords:
                jaw_images = images.get(jaw, {}).get(variation, [])
                if not jaw_images:
                    continue
                
                for i in range(multiplier):
                    image_idx = i % len(jaw_images)
                    selected_image = jaw_images[image_idx]
                    sample_id = (
                        f"{patient_name}_{jaw}_{variation}_aug_{i}"
                        if i > 0
                        else f"{patient_name}_{jaw}_{variation}"
                    )
                    expected_output = self.generate_expected_output(symptom_data, jaw, has_non_allowed)
                    conversation = [
                        {"from": "human", "value": f"<image>\n{prompts[jaw]}"},
                        {"from": "gpt", "value": expected_output},
                    ]
                    image_path = f"600400_version0/{patient_name}/{selected_image.name}"
                    samples.append({"id": sample_id, "image": [image_path], "conversations": conversation})
                    samples_created += 1
            
            # Track statistics: count samples for each present symptom
            if present_symptoms:
                # If multiple symptoms present, count samples for each
                for symptom in present_symptoms:
                    self.augmentation_stats[symptom] += samples_created
            else:
                self.augmentation_stats["no_rarer_symptoms"] += samples_created
        
        return samples

    def generate_dataset(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        logger.info("Starting teeth symptom dataset generation...")
        patient_dirs = self.find_patient_directories()
        if not patient_dirs:
            logger.error("No patient directories found!")
            return [], []

        logger.info(f"Found {len(patient_dirs)} patient directories")

        valid_patients = []
        excluded_patients = 0
        fallback_patients = 0
        global_symptoms: Set[str] = set()

        for patient_folder in patient_dirs:
            patient_name = patient_folder.name
            jsonl_data, used_fallback = self.load_jsonl_data(patient_name, patient_folder)
            if jsonl_data is None:
                continue
            if used_fallback:
                fallback_patients += 1
            symptom_data, has_6th_teeth, symptom_catalog, has_non_allowed = self.parse_tooth_symptoms(jsonl_data)
            global_symptoms.update(symptom_catalog)
            if has_6th_teeth or symptom_data is None:
                excluded_patients += 1
                continue
            valid_patients.append(
                {
                    "folder": patient_folder, 
                    "name": patient_name, 
                    "symptom_data": symptom_data,
                    "has_non_allowed": has_non_allowed
                }
            )

        logger.info(f"🚫 Excluded patients with 6th teeth: {excluded_patients}")
        logger.info(f"🔄 Used fallback JSONL for patients: {fallback_patients}")
        logger.info(f"📋 Found {len(valid_patients)} valid patients")

        if not valid_patients:
            logger.error("No valid patients remain after filtering")
            return [], []

        random.shuffle(valid_patients)
        split_idx = int(len(valid_patients) * 0.85)
        train_patients = valid_patients[:split_idx]
        val_patients = valid_patients[split_idx:]

        logger.info(f"📊 Patient split: {len(train_patients)} train patients, {len(val_patients)} val patients")

        prompts = self.create_prompts()

        train_samples: List[Dict[str, Any]] = []
        val_samples: List[Dict[str, Any]] = []

        # Initialize stats for each symptom
        self.augmentation_stats: Dict[str, int] = {
            symptom: 0 for symptom in self.symptom_multipliers.keys()
        }
        self.augmentation_stats["no_rarer_symptoms"] = 0

        logger.info("Generating TRAIN samples...")
        for patient_info in train_patients:
            patient_samples = self.generate_patient_samples(
                patient_info["folder"], 
                patient_info["symptom_data"], 
                prompts,
                has_non_allowed=patient_info.get("has_non_allowed")
            )
            train_samples.extend(patient_samples)

        logger.info("Generating VAL samples...")
        for patient_info in val_patients:
            patient_samples = self.generate_patient_samples(
                patient_info["folder"], 
                patient_info["symptom_data"], 
                prompts, 
                upsample=False,
                has_non_allowed=patient_info.get("has_non_allowed")
            )
            val_samples.extend(patient_samples)

        def total_healthy_for(patients: List[Dict[str, Any]]) -> int:
            total = 0
            for patient in patients:
                data = patient["symptom_data"]
                total += self.count_healthy_teeth(data, "upper")
                total += self.count_healthy_teeth(data, "lower")
            return total

        train_healthy = total_healthy_for(train_patients)
        val_healthy = total_healthy_for(val_patients)

        def count_per_tooth_healthy(patients: List[Dict[str, Any]]) -> Dict[int, int]:
            tooth_counts = {i: 0 for i in range(1, 11)}
            for patient in patients:
                data = patient["symptom_data"]
                for jaw in ["upper", "lower"]:
                    jaw_data = data[jaw]
                    left_to_right = list(jaw_data["left"][::-1]) + list(jaw_data["right"])
                    for idx, symptoms in enumerate(left_to_right, start=1):
                        if not symptoms:
                            tooth_counts[idx] += 1
            return tooth_counts

        train_per_tooth = count_per_tooth_healthy(train_patients)
        val_per_tooth = count_per_tooth_healthy(val_patients)

        name_map = {
            1: "teeth_one",
            2: "teeth_two",
            3: "teeth_three",
            4: "teeth_four",
            5: "teeth_five",
            6: "teeth_six",
            7: "teeth_seven",
            8: "teeth_eight",
            9: "teeth_nine",
            10: "teeth_ten",
        }

        logger.info(f"✅ Generated {len(train_samples)} train samples, {len(val_samples)} val samples")
        logger.info(f"📊 Dataset sizes: train={len(train_samples)}, val={len(val_samples)}")
        logger.info(f"🦷 Total healthy teeth (patient ground truth): train={train_healthy}, val={val_healthy}")
        logger.info("\nPer-tooth healthy occurrences (original, by patient jaws):")
        for i in range(1, 11):
            logger.info(f"  {name_map[i]}: train={train_per_tooth[i]}, val={val_per_tooth[i]}")

        train_aug_per_tooth = self.count_per_tooth_in_samples(train_samples)
        val_aug_per_tooth = self.count_per_tooth_in_samples(val_samples)
        logger.info("\nPer-tooth affected occurrences (final datasets):")
        for i in range(1, 11):
            logger.info(f"  {name_map[i]}: train={train_aug_per_tooth[i]}, val={val_aug_per_tooth[i]}")

        # Count symptom occurrences per tooth position
        train_symptom_counts = self.count_symptom_occurrences_per_tooth(train_samples)
        val_symptom_counts = self.count_symptom_occurrences_per_tooth(val_samples)
        
        logger.info("\n" + "="*80)
        logger.info("SYMPTOM OCCURRENCES PER TOOTH POSITION")
        logger.info("="*80)
        logger.info("\nTraining Set:")
        for symptom in sorted(train_symptom_counts.keys()):
            symptom_display = '"" (empty/uncertain)' if symptom == "" else symptom
            logger.info(f"\n  {symptom_display}:")
            for i in range(1, 11):
                count = train_symptom_counts[symptom][i]
                if count > 0:
                    logger.info(f"    {name_map[i]}: {count} occurrences")
        
        logger.info("\nValidation Set:")
        for symptom in sorted(val_symptom_counts.keys()):
            symptom_display = '"" (empty/uncertain)' if symptom == "" else symptom
            logger.info(f"\n  {symptom_display}:")
            for i in range(1, 11):
                count = val_symptom_counts[symptom][i]
                if count > 0:
                    logger.info(f"    {name_map[i]}: {count} occurrences")
        
        logger.info("\n" + "="*80)

        self.create_augmentation_report()

        return train_samples, val_samples

    def create_augmentation_report(self):
        df_data = []
        for symptom, count in self.augmentation_stats.items():
            if symptom == "no_rarer_symptoms":
                description = "Samples without rarer symptoms (1× multiplier)"
                multiplier = 1
            else:
                multiplier = self.symptom_multipliers.get(symptom, 1)
                description = f"Samples with {symptom} (×{multiplier} multiplier)"
            
            df_data.append(
                {
                    "Symptom": symptom,
                    "Total_Samples_Created": count,
                    "Multiplier": multiplier,
                    "Description": description,
                }
            )
        df = pd.DataFrame(df_data)
        logger.info("=" * 80)
        logger.info("AUGMENTATION STATISTICS REPORT")
        logger.info("=" * 80)
        print("\nAugmentation Statistics:")
        print(df.to_string(index=False))
        csv_path = self.output_dir / "augmentation_report_symptom_only1.csv"
        df.to_csv(csv_path, index=False)
        logger.info(f"\nAugmentation report saved to: {csv_path}")
        logger.info("=" * 80)

    def save_dataset(self, train_samples: List[Dict[str, Any]], val_samples: List[Dict[str, Any]]):
        train_file = self.output_dir / "train_symptom_only1.json"
        with open(train_file, "w", encoding="utf-8") as f:
            json.dump(train_samples, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved training data to {train_file}")

        val_file = self.output_dir / "val_symptom_only1.json"
        with open(val_file, "w", encoding="utf-8") as f:
            json.dump(val_samples, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved validation data to {val_file}")


def main():
    generator = TeethSymptomTrainingDatasetGenerator()
    train_samples, val_samples = generator.generate_dataset()
    if train_samples or val_samples:
        generator.save_dataset(train_samples, val_samples)
        logger.info("Teeth symptom dataset generation completed successfully!")
    else:
        logger.error("No samples generated!")


if __name__ == "__main__":
    main()


