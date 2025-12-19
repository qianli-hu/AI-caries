#!/usr/bin/env python3
"""
Validation script for GLM-4.5V via Zhipu AI API on val_symptom_only1.json.
"""

import os
import base64
import logging
import requests
from typing import Any, Dict, Optional

from validation_helper import (
    setup_logging,
    run_validation_loop,
    parse_prediction_response,
)

# Configuration
MODEL_NAME = "glm-4.5v"
VAL_DATA_PATH = "/home/qianli/data/code/Qwen2-VL-Finetune/data/val_symptom_only1.json"
IMAGE_FOLDER = "/data/training_data/resized_photos"
OUTPUT_ROOT = "/home/qianli/data/code/Qwen2-VL-Finetune/output/validation_result/glm_4_5v"
LOG_DIR = os.path.join(OUTPUT_ROOT, "logs")
TRAIN_SYMPTOM_FILE = "/home/qianli/data/code/Qwen2-VL-Finetune/data/train_symptom_only1.json"
VAL_SYMPTOM_FILE = "/home/qianli/data/code/Qwen2-VL-Finetune/data/val_symptom_only1.json"

# API Key - hardcoded fallback
ZHIPU_API_KEY = os.getenv("ZHIPU_API_KEY", "6694175be8104b61a306599a764e0022.0AiogtyHPsmXeYVQ")
ZHIPU_API_BASE = "https://open.bigmodel.cn/api/paas/v4/chat/completions"

logger = logging.getLogger(__name__)


def load_image_as_base64(image_path: str) -> str:
    """Load image and convert to base64."""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def test_single_sample(sample: Dict[str, Any], image_folder: str) -> Optional[Dict[str, Any]]:
    """Test a single sample with GLM-4.5V."""
    prompt = sample["conversations"][0]["value"].replace("<image>\n", "").replace("<image>", "").strip()
    
    content = [{"type": "text", "text": prompt}]
    
    for img_path in sample["image"]:
        full_path = os.path.join(image_folder, img_path)
        if os.path.exists(full_path):
            base64_image = load_image_as_base64(full_path)
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{base64_image}"
                }
            })
        else:
            logger.warning(f"Image not found: {full_path}")
    
    if len(content) <= 1:
        return None
    
    try:
        headers = {
            "Authorization": f"Bearer {ZHIPU_API_KEY}",
            "Content-Type": "application/json",
        }
        
        payload = {
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": content
                }
            ],
            "max_tokens": 1024,
        }
        
        response = requests.post(ZHIPU_API_BASE, headers=headers, json=payload)
        response.raise_for_status()
        
        result = response.json()
        
        raw_response = result["choices"][0]["message"]["content"]
        prediction = parse_prediction_response(raw_response)
        
        return {
            "prediction": prediction,
            "raw_response": raw_response,
        }
    except Exception as e:
        logger.error(f"Error calling API: {e}")
        return None


def main():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    
    global logger
    logger = setup_logging(LOG_DIR, "glm_4_5v_validation")
    
    logger.info("=" * 80)
    logger.info("Starting validation for GLM-4.5V (via Zhipu AI API)")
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

