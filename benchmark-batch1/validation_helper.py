#!/usr/bin/env python3
"""
Common validation helper for val_teeth_only4.json.
Provides unified validation logic for all models.
STANDALONE - no external dependencies.
"""

import os
import json
import logging
from typing import Any, Dict, List, Optional
from datetime import datetime

# ============================================================================
# Constants and Core Functions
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
TOOTH_NAME_TO_INDEX = {name: idx for idx, name in enumerate(TOOTH_NAMES)}


def parse_prediction_response(raw_response: str) -> Any:
    """Parse model response, trying JSON first, then extracting JSON from text."""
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

    start_idx = raw_response.find("[")
    end_idx = raw_response.rfind("]")
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        try:
            return json.loads(raw_response[start_idx : end_idx + 1])
        except json.JSONDecodeError:
            pass

    return raw_response


def normalize_teeth_name(name: str) -> Optional[str]:
    """Normalize tooth name to match TOOTH_NAMES format."""
    if not isinstance(name, str):
        return None
    normalized = name.strip().lower().replace("-", "_").replace(" ", "_")
    if normalized in TOOTH_NAME_TO_INDEX:
        return normalized
    return None


def convert_teeth_list_to_bools(teeth: Any) -> Optional[List[bool]]:
    """
    Convert teeth list/dict to boolean array.
    Returns list of 10 booleans where True = healthy, False = unhealthy.
    """
    bools = [True] * len(TOOTH_NAMES)

    if isinstance(teeth, str):
        try:
            teeth = json.loads(teeth)
        except json.JSONDecodeError:
            teeth = [teeth]

    candidates: List[str] = []
    if isinstance(teeth, list):
        candidates = [item for item in teeth if isinstance(item, str)]
    elif isinstance(teeth, dict):
        for value in teeth.values():
            if isinstance(value, list):
                candidates.extend([item for item in value if isinstance(item, str)])
            elif isinstance(value, str):
                candidates.append(value)
    elif teeth in (None, "", False):
        candidates = []
    else:
        return bools

    for item in candidates:
        normalized = normalize_teeth_name(item)
        if normalized is not None:
            idx = TOOTH_NAME_TO_INDEX[normalized]
            bools[idx] = False

    return bools


def calculate_sample_metrics_teeth_only4(
    ground_truth: Any, prediction: Any
) -> Optional[Dict[str, Dict[str, Any]]]:
    """
    Calculate per-tooth metrics for val_teeth_only4 format.
    Returns dict with per-tooth TP/FP/TN/FN and _bools for debugging.
    """
    gt_bools = convert_teeth_list_to_bools(ground_truth)
    pred_bools = convert_teeth_list_to_bools(prediction)

    if gt_bools is None or pred_bools is None:
        return None

    per_tooth_metrics: Dict[str, Dict[str, Any]] = {}
    for idx, tooth_name in enumerate(TOOTH_NAMES):
        gt_val = gt_bools[idx]
        pred_val = pred_bools[idx]

        if gt_val and pred_val:
            tp, fp, tn, fn = 1, 0, 0, 0
        elif not gt_val and pred_val:
            tp, fp, tn, fn = 0, 1, 0, 0
        elif not gt_val and not pred_val:
            tp, fp, tn, fn = 0, 0, 1, 0
        else:
            tp, fp, tn, fn = 0, 0, 0, 1

        per_tooth_metrics[tooth_name] = {"TP": tp, "FP": fp, "TN": tn, "FN": fn}

    per_tooth_metrics["_bools"] = {"ground_truth": gt_bools, "prediction": pred_bools}
    return per_tooth_metrics


def aggregate_metrics(
    all_per_tooth_metrics: Dict[str, Dict[str, int]]
) -> Dict[str, Any]:
    """Aggregate per-tooth metrics into overall statistics."""
    final_per_tooth_metrics: Dict[str, Dict[str, float]] = {}
    total_tp = total_fp = total_tn = total_fn = 0

    for tooth_pos, totals in all_per_tooth_metrics.items():
        tp = totals["TP"]
        fp = totals["FP"]
        tn = totals["TN"]
        fn = totals["FN"]

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        final_per_tooth_metrics[tooth_pos] = {
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,
            "precision": precision,
            "recall": recall,
        }

        total_tp += tp
        total_fp += fp
        total_tn += tn
        total_fn += fn

    overall_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    overall_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0

    return {
        "per_tooth_metrics": final_per_tooth_metrics,
        "overall_precision": overall_precision,
        "overall_recall": overall_recall,
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_tn": total_tn,
        "total_fn": total_fn,
    }


# ============================================================================
# Validation Helper Functions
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
    console_handler.setLevel(logging.WARNING)
    
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


def run_validation_loop(
    dataset_path: str,
    image_folder: str,
    model_name: str,
    test_function,
    output_dir: str,
    logger: logging.Logger,
    model_config: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Run validation loop for val_teeth_only4.json.
    
    Args:
        dataset_path: Path to val_teeth_only4.json
        image_folder: Base folder for images
        model_name: Name of the model being validated
        test_function: Function that takes (sample, image_folder) and returns
                      dict with keys: "prediction", "raw_response", "usage" (optional)
        output_dir: Directory to save results
        logger: Logger instance
        model_config: Optional dict with model config (e.g., pricing info)
    
    Returns:
        Dict with validation results or None if failed
    """
    os.makedirs(output_dir, exist_ok=True)
    
    logger.info(f"Loading dataset: {dataset_path}")
    with open(dataset_path, "r", encoding="utf-8") as f:
        val_data = json.load(f)
    
    samples = val_data
    logger.info(f"Found {len(samples)} samples in dataset")
    
    all_per_tooth_metrics: Dict[str, Dict[str, int]] = {}
    detailed_results: List[Dict[str, Any]] = []
    total_input_tokens = 0
    total_output_tokens = 0
    
    processed_count = 0
    
    for i, sample in enumerate(samples):
        print(i)
    
        sample_id = sample.get("id", f"sample_{i}")
        logger.info(f"[{model_name}] Testing sample {i + 1}/{len(samples)}: {sample_id}")
        
        if (i + 1) % 10 == 0 or i == 0:
            logger.info(f"Progress: {i + 1}/{len(samples)} samples processed")
        
        result = test_function(sample, image_folder)
        if not result:
            logger.warning(f"Skipping sample {sample_id} due to generation error")
            continue
        
        prediction = result.get("prediction")
        raw_response = result.get("raw_response", "")
        usage = result.get("usage")
        
        if usage:
            if isinstance(usage, dict):
                total_input_tokens += usage.get("input_tokens", 0)
                total_output_tokens += usage.get("output_tokens", 0)
            elif hasattr(usage, "input_tokens"):
                total_input_tokens += getattr(usage, "input_tokens", 0)
                total_output_tokens += getattr(usage, "output_tokens", 0)
        
        ground_truth = json.loads(sample["conversations"][1]["value"])
        
        sample_metrics = calculate_sample_metrics_teeth_only4(ground_truth, prediction)
        processed_ground_truth = ground_truth
        processed_prediction = prediction
        
        if sample_metrics and "_bools" in sample_metrics:
            bool_info = sample_metrics.pop("_bools")
            processed_ground_truth = bool_info["ground_truth"]
            processed_prediction = bool_info["prediction"]
        
        if not sample_metrics:
            logger.warning(f"Could not compute metrics for sample {sample_id}")
            continue
        
        for tooth_pos, metrics in sample_metrics.items():
            if tooth_pos not in all_per_tooth_metrics:
                all_per_tooth_metrics[tooth_pos] = {"TP": 0, "FP": 0, "TN": 0, "FN": 0}
            for metric in ["TP", "FP", "TN", "FN"]:
                all_per_tooth_metrics[tooth_pos][metric] += metrics[metric]
        
        processed_count += 1
        
        detailed_results.append(
            {
                "id": sample_id,
                "ground_truth": processed_ground_truth,
                "prediction": processed_prediction,
                "raw_response": raw_response,
            }
        )
    
    if not detailed_results:
        logger.error(f"No valid samples processed for {model_name}")
        return None
    
    logger.info(f"Processed {processed_count} valid samples")
    
    aggregated = aggregate_metrics(all_per_tooth_metrics)
    
    estimated_cost = 0.0
    if model_config:
        input_cost = model_config.get("input_cost_per_1M", 0.0)
        output_cost = model_config.get("output_cost_per_1M", 0.0)
        estimated_cost = (
            (total_input_tokens / 1_000_000) * input_cost
            + (total_output_tokens / 1_000_000) * output_cost
        )
    
    logger.info("=" * 60)
    logger.info(f"{model_name.upper()} VALIDATION RESULTS")
    logger.info("=" * 60)
    logger.info(f"Samples tested: {len(detailed_results)}")
    logger.info(f"Overall Precision: {aggregated['overall_precision']:.4f}")
    logger.info(f"Overall Recall: {aggregated['overall_recall']:.4f}")
    logger.info(f"Total TP: {aggregated['total_tp']}")
    logger.info(f"Total FP: {aggregated['total_fp']}")
    logger.info(f"Total TN: {aggregated['total_tn']}")
    logger.info(f"Total FN: {aggregated['total_fn']}")
    if total_input_tokens > 0 or total_output_tokens > 0:
        logger.info(f"Total input tokens: {total_input_tokens}")
        logger.info(f"Total output tokens: {total_output_tokens}")
    if estimated_cost > 0:
        logger.info(f"Estimated cost: ${estimated_cost:.4f}")
    
    results_file = os.path.join(
        output_dir,
        f"{model_name.replace('/', '_')}_val_teeth_only4_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
    )
    
    final_results = {
        "summary": {
            "model": model_name,
            "dataset": "val_teeth_only4",
            "data_size": len(detailed_results),
            "overall_precision": aggregated["overall_precision"],
            "overall_recall": aggregated["overall_recall"],
            "total_tp": aggregated["total_tp"],
            "total_fp": aggregated["total_fp"],
            "total_tn": aggregated["total_tn"],
            "total_fn": aggregated["total_fn"],
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "estimated_cost": estimated_cost,
        },
        "per_tooth_metrics": aggregated["per_tooth_metrics"],
        "detailed_results": detailed_results,
    }
    
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(final_results, f, ensure_ascii=False, indent=2)
    
    logger.info(f"Results saved to: {results_file}")
    logger.info("=" * 60)
    
    return final_results
