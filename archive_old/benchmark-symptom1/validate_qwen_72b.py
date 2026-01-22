#!/usr/bin/env python3
"""
Validation script for Qwen 2.5-72B via DashScope API on val_symptom_only1.json.
"""

import os
import base64
import logging
import time
from typing import Any, Dict, Optional
from dashscope import MultiModalConversation

from validation_helper import (
    setup_logging,
    run_validation_loop,
    parse_prediction_response,
)

# Configuration
MODEL_NAME = "qwen2-vl-72b-instruct"
VAL_DATA_PATH = "/home/qianli/data/code/Qwen2-VL-Finetune/data/val_symptom_only1.json"
IMAGE_FOLDER = "/data/training_data/resized_photos"
OUTPUT_ROOT = "/home/qianli/data/code/Qwen2-VL-Finetune/output/validation_result/qwen_72b"
LOG_DIR = os.path.join(OUTPUT_ROOT, "logs")
TRAIN_SYMPTOM_FILE = "/home/qianli/data/code/Qwen2-VL-Finetune/data/train_symptom_only1.json"
VAL_SYMPTOM_FILE = "/home/qianli/data/code/Qwen2-VL-Finetune/data/val_symptom_only1.json"

## harcode your api key here if needed
logger = logging.getLogger(__name__)


def load_image_as_base64(image_path: str) -> str:
    """Load image and convert to base64."""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def test_single_sample(sample: Dict[str, Any], image_folder: str) -> Optional[Dict[str, Any]]:
    """Test a single sample with Qwen 72B."""
    prompt = sample["conversations"][0]["value"].replace("<image>\n", "").replace("<image>", "").strip()
    
    messages = [{"role": "user", "content": []}]
    
    for img_path in sample["image"]:
        full_path = os.path.join(image_folder, img_path)
        if os.path.exists(full_path):
            base64_image = load_image_as_base64(full_path)
            messages[0]["content"].append({
                "image": f"data:image/jpeg;base64,{base64_image}"
            })
        else:
            logger.warning(f"Image not found: {full_path}")
    
    if not messages[0]["content"]:
        return None
    
    messages[0]["content"].append({"text": prompt})
    
    max_retries = 5
    
    for attempt in range(max_retries):
        try:
            response = MultiModalConversation.call(
                model=MODEL_NAME,
                messages=messages,
                api_key=DASHSCOPE_API_KEY,
            )
            
            if response.status_code == 200:
                raw_response = response.output.choices[0].message.content[0].get("text", "")
                prediction = parse_prediction_response(raw_response)
                
                return {
                    "prediction": prediction,
                    "raw_response": raw_response,
                }
            else:
                error_msg = getattr(response, "message", "Unknown error")
                if response.status_code == 400 and "inappropriate content" in str(error_msg).lower():
                    if attempt < max_retries - 1:
                        delay = 2.0 * (attempt + 1)
                        logger.warning(
                            f"Content moderation flag (attempt {attempt + 1}/{max_retries}). "
                            f"Retrying after {delay:.1f}s delay..."
                        )
                        time.sleep(delay)
                        continue
                    else:
                        logger.warning(
                            f"Content flagged as inappropriate after {max_retries} attempts. "
                            f"Sample: {sample.get('id', 'unknown')}"
                        )
                        return None
                else:
                    logger.error(f"API error: {response.status_code} - {error_msg}")
                    return None
                    
        except Exception as e:
            if attempt < max_retries - 1:
                delay = 2.0 * (attempt + 1)
                logger.warning(f"Error (attempt {attempt + 1}/{max_retries}): {e}. Retrying after {delay:.1f}s...")
                time.sleep(delay)
                continue
            else:
                logger.error(f"Error calling API after {max_retries} attempts: {e}")
                return None
    
    return None


def main():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    
    global logger
    logger = setup_logging(LOG_DIR, "qwen_72b_validation")
    
    logger.info("=" * 80)
    logger.info("Starting validation for Qwen 2.5-72B (via DashScope API)")
    logger.info("=" * 80)
    
    result = run_validation_loop(
        VAL_DATA_PATH,
        IMAGE_FOLDER,
        MODEL_NAME,
        test_single_sample,
        OUTPUT_ROOT,
        logger,
        TRAIN_SYMPTOM_FILE,
        VAL_SYMPTOM_FILE,
    )
    
    if result:
        logger.info("\n" + "=" * 60)
        logger.info("VALIDATION COMPLETE")
        logger.info("=" * 60)
        logger.info(
            f"Overall Precision: {result['summary']['overall_precision']:.4f}, "
            f"Overall Recall: {result['summary']['overall_recall']:.4f}, "
            f"Overall F1: {result['summary']['overall_f1']:.4f}"
        )
    else:
        logger.error("Validation failed")


if __name__ == "__main__":
    main()

