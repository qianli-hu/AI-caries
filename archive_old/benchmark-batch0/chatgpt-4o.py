# set api key
import os
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
assert OPENAI_API_KEY, "Set OPENAI_API_KEY in your environment"

#!/usr/bin/env python3

import os
import json
import base64
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

from PIL import Image
from openai import OpenAI

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
MODELS: Dict[str, Dict[str, float]] = {
    "gpt-4o": {
        "name": "gpt-4o",
        "input_cost_per_1M": 2.50,
        "output_cost_per_1M": 10.00,
    }
}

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

OUTPUT_ROOT = "/home/qianli/data/code/Qwen2-VL-Finetune/output/validation_result/chatgpt"
LOG_DIR = os.path.join(OUTPUT_ROOT, "logs")

VAL_TEETH4_DATA_PATH = "/home/qianli/data/code/Qwen2-VL-Finetune/data/val_teeth_only4.json"
IMAGE_FOLDER = "/data/training_data/resized_photos"

# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------

def setup_logging() -> logging.Logger:
    os.makedirs(LOG_DIR, exist_ok=True)

    logger = logging.getLogger("openai_comprehensive_validation")
    logger.setLevel(logging.INFO)

    log_file = os.path.join(
        LOG_DIR, f"openai_comprehensive_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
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


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def load_image_as_base64(image_path: str) -> str:
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def detect_dataset_format(sample: Dict[str, Any]) -> str:
    ground_truth = json.loads(sample["conversations"][1]["value"])

    if isinstance(ground_truth, dict) and {
        "count",
        "left",
        "right",
    }.issubset(ground_truth.keys()):
        return "val_teeth_only1"

    if isinstance(ground_truth, list):
        return "val_teeth_only4"

    if isinstance(ground_truth, dict):
        return "val6_corrected"

    return "unknown"


def parse_prediction_response(raw_response: str) -> Any:
    raw_response = raw_response.strip()
    if not raw_response:
        return None

    # Try direct JSON parse
    try:
        return json.loads(raw_response)
    except json.JSONDecodeError:
        pass

    # Try to extract JSON object
    start_idx = raw_response.find("{")
    end_idx = raw_response.rfind("}")
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        try:
            return json.loads(raw_response[start_idx : end_idx + 1])
        except json.JSONDecodeError:
            pass

    # Try to extract JSON array
    start_idx = raw_response.find("[")
    end_idx = raw_response.rfind("]")
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        try:
            return json.loads(raw_response[start_idx : end_idx + 1])
        except json.JSONDecodeError:
            pass

    return raw_response


def normalize_teeth_name(name: str) -> Optional[str]:
    if not isinstance(name, str):
        return None
    normalized = name.strip().lower().replace("-", "_").replace(" ", "_")
    if normalized in TOOTH_NAME_TO_INDEX:
        return normalized
    return None


def convert_teeth_list_to_bools(teeth: Any) -> Optional[List[bool]]:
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


# -----------------------------------------------------------------------------
# Prediction + Metrics
# -----------------------------------------------------------------------------

def test_single_sample(
    client: OpenAI, model_name: str, sample: Dict[str, Any], image_folder: str
) -> Optional[Dict[str, Any]]:
    prompt = sample["conversations"][0]["value"]
    clean_prompt = prompt.replace("<image>\n", "").replace("<image>", "").strip()

    content = [{"type": "text", "text": clean_prompt}]

    for img_path in sample["image"]:
        full_path = os.path.join(image_folder, img_path)
        if os.path.exists(full_path):
            base64_image = load_image_as_base64(full_path)
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                }
            )
        else:
            logger.warning(f"Image not found: {full_path}")

    if len(content) <= 1:
        return None

    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": content}],
        max_tokens=1024,
    )

    raw_response = response.choices[0].message.content
    prediction = parse_prediction_response(raw_response)

    return {
        "prediction": prediction,
        "raw_response": raw_response,
        "usage": response.usage,
    }


def calculate_sample_metrics_val6(
    ground_truth: Dict[str, Any], prediction: Dict[str, Any]
) -> Optional[Dict[str, Dict[str, int]]]:
    tooth_positions = [
        "left_tooth_A",
        "left_tooth_B",
        "left_tooth_C",
        "left_tooth_D",
        "left_tooth_E",
        "right_tooth_A",
        "right_tooth_B",
        "right_tooth_C",
        "right_tooth_D",
        "right_tooth_E",
    ]

    gt_teeth = set()
    for key, value in ground_truth.items():
        if "tooth" in key.lower() and value not in [False, "F", "false", ""]:
            parts = key.split("_")
            if len(parts) >= 4:
                side = parts[1]
                tooth_letter = parts[-1]
                tooth_pos = f"{side}_tooth_{tooth_letter}"
                if tooth_pos in tooth_positions:
                    gt_teeth.add(tooth_pos)

    pred_teeth = set()
    if isinstance(prediction, dict):
        for key, value in prediction.items():
            if "tooth" in key.lower() and value not in [False, "F", "false", ""]:
                parts = key.split("_")
                if len(parts) >= 4:
                    side = parts[1]
                    tooth_letter = parts[-1]
                    tooth_pos = f"{side}_tooth_{tooth_letter}"
                    if tooth_pos in tooth_positions:
                        pred_teeth.add(tooth_pos)

    per_tooth_metrics: Dict[str, Dict[str, int]] = {}
    for tooth_pos in tooth_positions:
        gt_affected = tooth_pos in gt_teeth
        pred_affected = tooth_pos in pred_teeth

        if gt_affected and pred_affected:
            tp, fp, tn, fn = 1, 0, 0, 0
        elif gt_affected and not pred_affected:
            tp, fp, tn, fn = 0, 0, 0, 1
        elif not gt_affected and pred_affected:
            tp, fp, tn, fn = 0, 1, 0, 0
        else:
            tp, fp, tn, fn = 0, 0, 1, 0

        per_tooth_metrics[tooth_pos] = {"TP": tp, "FP": fp, "TN": tn, "FN": fn}

    return per_tooth_metrics


def calculate_sample_metrics_teeth_only1(
    ground_truth: Dict[str, Any], prediction: Dict[str, Any]
) -> Optional[Dict[str, Dict[str, int]]]:
    if not isinstance(prediction, dict):
        return None

    if "left" not in prediction or "right" not in prediction:
        return None

    pred_left = prediction.get("left", [])[:5]
    pred_right = prediction.get("right", [])[:5]
    gt_left = ground_truth.get("left", [])[:5]
    gt_right = ground_truth.get("right", [])[:5]

    while len(pred_left) < 5:
        pred_left.append(False)
    while len(pred_right) < 5:
        pred_right.append(False)
    while len(gt_left) < 5:
        gt_left.append(False)
    while len(gt_right) < 5:
        gt_right.append(False)

    tooth_positions = ["A", "B", "C", "D", "E"]
    per_tooth_metrics: Dict[str, Dict[str, int]] = {}

    for i, tooth in enumerate(tooth_positions):
        for side in ["left", "right"]:
            gt_value = gt_left[i] if side == "left" else gt_right[i]
            pred_value = pred_left[i] if side == "left" else pred_right[i]

            tooth_key = f"{side}_tooth_{tooth}"

            if gt_value and pred_value:
                per_tooth_metrics[tooth_key] = {"TP": 1, "FP": 0, "TN": 0, "FN": 0}
            elif not gt_value and pred_value:
                per_tooth_metrics[tooth_key] = {"TP": 0, "FP": 1, "TN": 0, "FN": 0}
            elif not gt_value and not pred_value:
                per_tooth_metrics[tooth_key] = {"TP": 0, "FP": 0, "TN": 1, "FN": 0}
            else:
                per_tooth_metrics[tooth_key] = {"TP": 0, "FP": 0, "TN": 0, "FN": 1}

    return per_tooth_metrics


def calculate_sample_metrics_teeth_only4(
    ground_truth: Any, prediction: Any
) -> Optional[Dict[str, Dict[str, Any]]]:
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


# -----------------------------------------------------------------------------
# Validation Loop
# -----------------------------------------------------------------------------

def run_validation_for_dataset(
    dataset_name: str,
    dataset_file: str,
    model_name: str,
    model_config: Dict[str, float],
    image_folder: str,
    output_dir: str,
) -> Optional[Dict[str, Any]]:
    os.makedirs(output_dir, exist_ok=True)

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        logger.error("OPENAI_API_KEY not found in environment variables")
        return None

    client = OpenAI(api_key=api_key)

    logger.info(f"Loading {dataset_file}...")
    with open(dataset_file, "r", encoding="utf-8") as f:
        val_data = json.load(f)

    samples = val_data
    logger.info(f"Found {len(samples)} samples in dataset for {model_name}")

    dataset_format: Optional[str] = None
    all_per_tooth_metrics: Dict[str, Dict[str, int]] = {}
    detailed_results: List[Dict[str, Any]] = []
    total_input_tokens = 0
    total_output_tokens = 0

    processed_count = 0

    count = 0
    for i, sample in enumerate(samples):
        logger.info(
            f"[{model_name}] Testing sample {i + 1}/{len(samples)}: {sample.get('id', 'UNKNOWN_ID')}"
        )
        if (i + 1) % 10 == 0 or i == 0:
            logger.info(
                f"Progress: {i + 1}/{len(samples)} samples processed"
            )

        if dataset_format is None:
            dataset_format = detect_dataset_format(sample)
            logger.info(f"Detected dataset format: {dataset_format}")

        result = test_single_sample(client, model_name, sample, image_folder)
        if not result:
            logger.warning(f"Skipping sample {sample['id']} due to generation error")
            continue

        prediction = result["prediction"]
        raw_response = result["raw_response"]
        usage = result["usage"]

        if usage:
            total_input_tokens += usage.prompt_tokens
            total_output_tokens += usage.completion_tokens

        ground_truth = json.loads(sample["conversations"][1]["value"])

        sample_metrics: Optional[Dict[str, Dict[str, Any]]] = None
        processed_ground_truth = ground_truth
        processed_prediction = prediction

        if dataset_format == "val6_corrected":
            sample_metrics = calculate_sample_metrics_val6(ground_truth, prediction)
        elif dataset_format == "val_teeth_only1":
            sample_metrics = calculate_sample_metrics_teeth_only1(ground_truth, prediction)
        elif dataset_format == "val_teeth_only4":
            sample_metrics = calculate_sample_metrics_teeth_only4(ground_truth, prediction)
            if sample_metrics and "_bools" in sample_metrics:
                bool_info = sample_metrics.pop("_bools")
                processed_ground_truth = bool_info["ground_truth"]
                processed_prediction = bool_info["prediction"]
        else:
            logger.warning(f"Unknown dataset format for sample {sample['id']}")
            continue

        if not sample_metrics:
            logger.warning(f"Could not compute metrics for sample {sample['id']}")
            continue

        for tooth_pos, metrics in sample_metrics.items():
            if tooth_pos not in all_per_tooth_metrics:
                all_per_tooth_metrics[tooth_pos] = {"TP": 0, "FP": 0, "TN": 0, "FN": 0}
            for metric in ["TP", "FP", "TN", "FN"]:
                all_per_tooth_metrics[tooth_pos][metric] += metrics[metric]

        processed_count += 1

        detailed_results.append(
            {
                "id": sample["id"],
                "ground_truth": processed_ground_truth,
                "prediction": processed_prediction,
                "raw_response": raw_response,
            }
        )

    if not detailed_results:
        logger.error(f"No valid samples processed for {dataset_name}")
        return None
    else:
        logger.info(f"Processed {processed_count} valid samples for {dataset_name}")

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

    estimated_cost = 0.0
    if total_input_tokens > 0:
        estimated_cost += (total_input_tokens / 1e6) * model_config["input_cost_per_1M"]
    if total_output_tokens > 0:
        estimated_cost += (total_output_tokens / 1e6) * model_config["output_cost_per_1M"]

    logger.info("=" * 60)
    logger.info(f"OPENAI {model_name.upper()} {dataset_name.upper()} VALIDATION RESULTS")
    logger.info("=" * 60)
    logger.info(f"Samples tested: {len(detailed_results)}")
    logger.info(f"Overall Precision: {overall_precision:.4f}")
    logger.info(f"Overall Recall: {overall_recall:.4f}")
    logger.info(f"Total TP: {total_tp}")
    logger.info(f"Total FP: {total_fp}")
    logger.info(f"Total TN: {total_tn}")
    logger.info(f"Total FN: {total_fn}")
    logger.info(f"Total Input Tokens: {total_input_tokens}")
    logger.info(f"Total Output Tokens: {total_output_tokens}")
    logger.info(f"Estimated Cost: ${estimated_cost:.4f}")

    os.makedirs(output_dir, exist_ok=True)
    sanitized_model = model_name.replace("/", "-")
    results_file = os.path.join(
        output_dir,
        f"chatgpt_{sanitized_model}_{dataset_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
    )

    final_results = {
        "summary": {
            "model": model_name,
            "dataset": dataset_name,
            "data_size": len(detailed_results),
            "overall_precision": overall_precision,
            "overall_recall": overall_recall,
            "total_tp": total_tp,
            "total_fp": total_fp,
            "total_tn": total_tn,
            "total_fn": total_fn,
            "estimated_cost_usd": estimated_cost,
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
        },
        "per_tooth_metrics": final_per_tooth_metrics,
        "detailed_results": detailed_results,
    }

    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(final_results, f, ensure_ascii=False, indent=2)

    logger.info(f"Results saved to: {results_file}")
    logger.info("=" * 60)

    return final_results


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    global logger
    logger = setup_logging()

    all_results: Dict[str, Any] = {}

    for model_name, model_config in MODELS.items():
        logger.info("\n" + "=" * 60)
        logger.info(f"Starting validation for {model_name}")
        logger.info("=" * 60)

        result_val6 = run_validation_for_dataset(
            "val6_corrected",
            VAL6_DATA_PATH,
            model_name,
            model_config,
            IMAGE_FOLDER,
            OUTPUT_ROOT,
        )
        all_results[f"{model_name}_val6_corrected"] = result_val6

        result_teeth1 = run_validation_for_dataset(
            "val_teeth_only1",
            VAL_TEETH1_DATA_PATH,
            model_name,
            model_config,
            IMAGE_FOLDER,
            OUTPUT_ROOT,
        )
        all_results[f"{model_name}_val_teeth_only1"] = result_teeth1

        result_teeth4 = run_validation_for_dataset(
            "val_teeth_only4",
            VAL_TEETH4_DATA_PATH,
            model_name,
            model_config,
            IMAGE_FOLDER,
            OUTPUT_ROOT,
        )
        all_results[f"{model_name}_val_teeth_only4"] = result_teeth4

    logger.info("\n" + "=" * 60)
    logger.info("ALL OPENAI MODELS VALIDATION COMPLETE")
    logger.info("=" * 60)

    for key, result in all_results.items():
        if result:
            logger.info(
                f"{key}: Precision={result['summary']['overall_precision']:.4f}, "
                f"Recall={result['summary']['overall_recall']:.4f}, "
                f"Cost=${result['summary']['estimated_cost_usd']:.4f}"
            )


if __name__ == "__main__":
    main()
