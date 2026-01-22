#!/usr/bin/env python3
"""
Common validation helper for symptom_only1.json validation.
Provides unified validation logic for all models.
STANDALONE - no external dependencies.
"""

import os
import json
import logging
from typing import Any, Dict, List, Optional
from datetime import datetime
from collections import Counter

# ============================================================================
# Constants
# ============================================================================

TOOTH_NAMES = [
    "teeth_one",
    "teeth_two",
    "teeth_three",
    "teeth_four",
    "teeth_five",
    "teeth_six",
    "teeth_seven",
    "teeth_eight",
    "teeth_nine",
    "teeth_ten",
]

ALLOWED_SYMPTOMS = {
    "深龋",
    "根尖周炎",
    "牙髓炎",
    "残根",
    "慢性牙髓炎",
    "深窝沟",
    "",  # Empty string: either original had non-allowed symptom (too niche) or AI uncertain
}

# ============================================================================
# Logging
# ============================================================================

def setup_logging(log_dir: str, logger_name: str) -> logging.Logger:
    """Setup logging with file and console handlers."""
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)

    log_file = os.path.join(
        log_dir, f"{logger_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    )

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.INFO)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


# ============================================================================
# Utilities
# ============================================================================

def parse_prediction_response(raw_response: str) -> Any:
    """Parse prediction response, handling JSON extraction."""
    raw_response = raw_response.strip()
    if not raw_response:
        return None

    try:
        return json.loads(raw_response)
    except json.JSONDecodeError:
        pass

    start_idx = raw_response.find("{")
    end_idx = raw_response.rfind("}")
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        try:
            return json.loads(raw_response[start_idx : end_idx + 1])
        except json.JSONDecodeError:
            pass

    return raw_response


def load_symptom_percentages(
    train_file: str, val_file: str, logger: logging.Logger
) -> Dict[str, Dict[str, float]]:
    """Load symptom percentages from train/val files."""
    symptom_percentages = {}
    
    for file_path, dataset_name in [(train_file, "train"), (val_file, "val")]:
        if not os.path.exists(file_path):
            logger.warning(f"Symptom file not found: {file_path}")
            continue
        
        symptom_counter = Counter()
        total_teeth_with_symptoms = 0
        
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        for sample in data:
            conversations = sample.get("conversations", [])
            if len(conversations) < 2:
                continue
            
            try:
                gt = json.loads(conversations[1].get("value", "{}"))
                if isinstance(gt, dict):
                    for tooth_name, symptom in gt.items():
                        if symptom is not None:
                            symptom_counter[symptom] += 1
                            total_teeth_with_symptoms += 1
            except json.JSONDecodeError:
                continue
        
        if dataset_name not in symptom_percentages:
            symptom_percentages[dataset_name] = {}
        
        for symptom in ALLOWED_SYMPTOMS:
            count = symptom_counter.get(symptom, 0)
            pct = (count / total_teeth_with_symptoms * 100) if total_teeth_with_symptoms > 0 else 0.0
            symptom_percentages[dataset_name][symptom] = {
                "count": count,
                "percentage": pct,
                "total_teeth_with_symptoms": total_teeth_with_symptoms,
            }
    
    return symptom_percentages


# ============================================================================
# Metric Calculations
# ============================================================================

def calculate_sample_metrics_per_symptom(
    ground_truth: Dict[str, str], prediction: Any
) -> Optional[Dict[str, Dict[str, int]]]:
    """
    Calculate per-symptom metrics (TP, FP, TN, FN) for each symptom.
    """
    if not isinstance(prediction, dict):
        return None

    per_symptom_metrics: Dict[str, Dict[str, int]] = {}
    
    for symptom in ALLOWED_SYMPTOMS:
        per_symptom_metrics[symptom] = {"TP": 0, "FP": 0, "TN": 0, "FN": 0}

    for tooth_name in TOOTH_NAMES:
        gt_symptom = ground_truth.get(tooth_name)
        pred_symptom = prediction.get(tooth_name)
        
        gt_has_symptom = gt_symptom is not None and gt_symptom != ""
        pred_has_symptom = pred_symptom is not None and pred_symptom != ""
        
        gt_symptom_value = gt_symptom if gt_has_symptom else None
        pred_symptom_value = pred_symptom if pred_has_symptom else None

        for symptom in ALLOWED_SYMPTOMS:
            if symptom == "":
                gt_has_this_symptom = (gt_symptom == "")
                pred_has_this_symptom = (pred_symptom == "")
            else:
                gt_has_this_symptom = gt_symptom_value == symptom
                pred_has_this_symptom = pred_symptom_value == symptom
            
            if gt_has_this_symptom and pred_has_this_symptom:
                per_symptom_metrics[symptom]["TP"] += 1
            elif not gt_has_this_symptom and pred_has_this_symptom:
                per_symptom_metrics[symptom]["FP"] += 1
            elif not gt_has_this_symptom and not pred_has_this_symptom:
                per_symptom_metrics[symptom]["TN"] += 1
            else:
                per_symptom_metrics[symptom]["FN"] += 1

    return per_symptom_metrics


def calculate_tooth_level_metrics(
    ground_truth: Dict[str, str], prediction: Any
) -> Optional[Dict[str, int]]:
    """
    Calculate tooth-level metrics using standard TP/FP/TN/FN definitions.
    This evaluates each tooth ONCE.
    """
    if not isinstance(prediction, dict):
        return None
    
    metrics = {"TP": 0, "FP": 0, "TN": 0, "FN": 0}
    
    for tooth_name in TOOTH_NAMES:
        gt_symptom = ground_truth.get(tooth_name)
        pred_symptom = prediction.get(tooth_name)
        
        gt_present = gt_symptom is not None
        pred_present = pred_symptom is not None
        
        gt_has_symptom = gt_present and gt_symptom != ""
        pred_has_symptom = pred_present and pred_symptom != ""
        
        if gt_present and pred_present:
            if gt_has_symptom and pred_has_symptom:
                if gt_symptom == pred_symptom:
                    metrics["TP"] += 1
                else:
                    metrics["FN"] += 1
            elif gt_has_symptom and not pred_has_symptom:
                metrics["FN"] += 1
            elif not gt_has_symptom and pred_has_symptom:
                metrics["FN"] += 1
            else:
                metrics["FN"] += 1
        elif gt_present and not pred_present:
            metrics["FN"] += 1
        elif not gt_present and pred_present:
            metrics["FP"] += 1
        else:
            metrics["TN"] += 1
    
    return metrics


# ============================================================================
# Validation Loop
# ============================================================================

def run_validation_loop(
    dataset_path: str,
    image_folder: str,
    model_name: str,
    test_function,
    output_dir: str,
    logger: logging.Logger,
    train_symptom_file: str,
    val_symptom_file: str,
    model_config: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Run validation loop for symptom_only1 dataset.
    
    Args:
        dataset_path: Path to val_symptom_only1.json
        image_folder: Path to image folder
        model_name: Name of the model
        test_function: Function that takes (sample, image_folder) and returns prediction dict
        output_dir: Output directory for results
        logger: Logger instance
        train_symptom_file: Path to train_symptom_only1.json
        val_symptom_file: Path to val_symptom_only1.json
        model_config: Optional model config dict
    """
    logger.info(f"Loading symptom percentages from train/val files...")
    symptom_percentages = load_symptom_percentages(train_symptom_file, val_symptom_file, logger)
    
    logger.info(f"Loading validation dataset: {dataset_path}")
    with open(dataset_path, "r", encoding="utf-8") as f:
        val_data = json.load(f)

    samples = val_data
    logger.info(f"Found {len(samples)} samples in validation set")

    all_per_symptom_metrics: Dict[str, Dict[str, int]] = {}
    for symptom in ALLOWED_SYMPTOMS:
        all_per_symptom_metrics[symptom] = {"TP": 0, "FP": 0, "TN": 0, "FN": 0}
    
    overall_tooth_metrics = {"TP": 0, "FP": 0, "TN": 0, "FN": 0}
    detailed_results: List[Dict[str, Any]] = []
    processed_count = 0

    for i, sample in enumerate(samples):

        # testing
        if i >= 3:
            break
        
        sample_id = sample.get("id", f"sample_{i}")
        logger.info(
            f"[{i + 1}/{len(samples)}] Processing sample: {sample_id}"
        )
        if (i + 1) % 10 == 0 or i == 0:
            logger.info(
                f"Progress: {i + 1}/{len(samples)} samples processed"
            )

        logger.info(f"[{i + 1}/{len(samples)}] Generating prediction for {sample_id}...")
        result = test_function(sample, image_folder)
        logger.info(f"[{i + 1}/{len(samples)}] Prediction generated for {sample_id}")
        if not result:
            logger.warning(f"Skipping sample {sample_id} due to generation error")
            continue

        prediction = result.get("prediction")
        raw_response = result.get("raw_response", "")

        try:
            ground_truth = json.loads(sample["conversations"][1]["value"])
        except json.JSONDecodeError:
            logger.warning(f"Ground truth JSON decode failed for {sample_id}")
            continue

        if not isinstance(ground_truth, dict):
            logger.warning(f"Ground truth is not a dict for {sample_id}")
            continue

        per_symptom_metrics = calculate_sample_metrics_per_symptom(ground_truth, prediction)
        tooth_level_metrics = calculate_tooth_level_metrics(ground_truth, prediction)

        if not per_symptom_metrics or not tooth_level_metrics:
            logger.warning(f"Could not compute metrics for sample {sample_id}")
            continue

        for symptom, m in per_symptom_metrics.items():
            for key in ["TP", "FP", "TN", "FN"]:
                all_per_symptom_metrics[symptom][key] += m[key]
        
        for key in ["TP", "FP", "TN", "FN"]:
            overall_tooth_metrics[key] += tooth_level_metrics[key]

        detailed_results.append({
            "id": sample_id,
            "ground_truth": ground_truth,
            "prediction": prediction,
            "raw_response": raw_response,
        })
        processed_count += 1

    if not detailed_results:
        logger.error("No valid samples processed")
        return None

    logger.info(f"Processed {processed_count} valid samples")

    final_per_symptom_metrics: Dict[str, Dict[str, Any]] = {}
    per_symptom_total_tp = per_symptom_total_fp = per_symptom_total_tn = per_symptom_total_fn = 0

    for symptom in ALLOWED_SYMPTOMS:
        tp = all_per_symptom_metrics[symptom]["TP"]
        fp = all_per_symptom_metrics[symptom]["FP"]
        tn = all_per_symptom_metrics[symptom]["TN"]
        fn = all_per_symptom_metrics[symptom]["FN"]

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        final_per_symptom_metrics[symptom] = {
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

        per_symptom_total_tp += tp
        per_symptom_total_fp += fp
        per_symptom_total_tn += tn
        per_symptom_total_fn += fn

    per_symptom_overall_precision = per_symptom_total_tp / (per_symptom_total_tp + per_symptom_total_fp) if (per_symptom_total_tp + per_symptom_total_fp) > 0 else 0.0
    per_symptom_overall_recall = per_symptom_total_tp / (per_symptom_total_tp + per_symptom_total_fn) if (per_symptom_total_tp + per_symptom_total_fn) > 0 else 0.0
    per_symptom_overall_f1 = 2 * per_symptom_overall_precision * per_symptom_overall_recall / (per_symptom_overall_precision + per_symptom_overall_recall) if (per_symptom_overall_precision + per_symptom_overall_recall) > 0 else 0.0
    
    overall_total_tp = overall_tooth_metrics["TP"]
    overall_total_fp = overall_tooth_metrics["FP"]
    overall_total_tn = overall_tooth_metrics["TN"]
    overall_total_fn = overall_tooth_metrics["FN"]
    
    overall_precision = overall_total_tp / (overall_total_tp + overall_total_fp) if (overall_total_tp + overall_total_fp) > 0 else 0.0
    overall_recall = overall_total_tp / (overall_total_tp + overall_total_fn) if (overall_total_tp + overall_total_fn) > 0 else 0.0
    overall_f1 = 2 * overall_precision * overall_recall / (overall_precision + overall_recall) if (overall_precision + overall_recall) > 0 else 0.0

    logger.info("=" * 80)
    logger.info(f"{model_name.upper()} SYMPTOM-ONLY1 VALIDATION RESULTS")
    logger.info("=" * 80)
    logger.info(f"Samples tested: {len(detailed_results)}")
    
    logger.info(f"\n{'='*80}")
    logger.info("OVERALL TOOTH-LEVEL METRICS (Standard TP/FP/TN/FN)")
    logger.info(f"{'='*80}")
    logger.info(f"Overall Precision: {overall_precision:.4f}")
    logger.info(f"Overall Recall: {overall_recall:.4f}")
    logger.info(f"Overall F1: {overall_f1:.4f}")
    logger.info(f"TP: {overall_total_tp}, FP: {overall_total_fp}, TN: {overall_total_tn}, FN: {overall_total_fn}")
    
    logger.info(f"\n{'='*80}")
    logger.info("PER-SYMPTOM METRICS")
    logger.info(f"{'='*80}")
    logger.info(f"Per-Symptom Overall Precision: {per_symptom_overall_precision:.4f}")
    logger.info(f"Per-Symptom Overall Recall: {per_symptom_overall_recall:.4f}")
    logger.info(f"Per-Symptom Overall F1: {per_symptom_overall_f1:.4f}")

    logger.info("\nPer-symptom metrics:")
    logger.info(f"{'Symptom':<20s} {'Train%':<8s} {'Val%':<8s} {'Precision':<10s} {'Recall':<10s} {'F1':<10s} {'TP':<6s} {'FP':<6s} {'TN':<6s} {'FN':<6s}")
    logger.info("-" * 90)
    
    sorted_symptoms = sorted([s for s in ALLOWED_SYMPTOMS if s != ""]) + [""]
    
    for symptom in sorted_symptoms:
        m = final_per_symptom_metrics[symptom]
        train_pct = symptom_percentages.get("train", {}).get(symptom, {}).get("percentage", 0.0)
        val_pct = symptom_percentages.get("val", {}).get(symptom, {}).get("percentage", 0.0)
        symptom_display = '"" (empty/uncertain)' if symptom == "" else symptom
        logger.info(
            f"{symptom_display:<20s} {train_pct:>6.2f}% {val_pct:>6.2f}% "
            f"{m['precision']:>9.4f} {m['recall']:>9.4f} {m['f1']:>9.4f} "
            f"{m['TP']:>5d} {m['FP']:>5d} {m['TN']:>5d} {m['FN']:>5d}"
        )

    os.makedirs(output_dir, exist_ok=True)
    results_file = os.path.join(
        output_dir,
        f"{model_name.replace('/', '_').replace('-', '_')}_symptom_only1_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
    )

    final_results = {
        "summary": {
            "model": model_name,
            "dataset": "val_symptom_only1",
            "data_size": len(detailed_results),
            "overall_precision": overall_precision,
            "overall_recall": overall_recall,
            "overall_f1": overall_f1,
            "overall_tp": overall_total_tp,
            "overall_fp": overall_total_fp,
            "overall_tn": overall_total_tn,
            "overall_fn": overall_total_fn,
            "per_symptom_overall_precision": per_symptom_overall_precision,
            "per_symptom_overall_recall": per_symptom_overall_recall,
            "per_symptom_overall_f1": per_symptom_overall_f1,
            "per_symptom_total_tp": per_symptom_total_tp,
            "per_symptom_total_fp": per_symptom_total_fp,
            "per_symptom_total_tn": per_symptom_total_tn,
            "per_symptom_total_fn": per_symptom_total_fn,
        },
        "symptom_percentages": symptom_percentages,
        "per_symptom_metrics": final_per_symptom_metrics,
        "detailed_results": detailed_results,
    }

    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(final_results, f, ensure_ascii=False, indent=2)

    logger.info(f"Results saved to: {results_file}")
    logger.info("=" * 60)

    return final_results

