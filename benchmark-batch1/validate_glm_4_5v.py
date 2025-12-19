#!/usr/bin/env python3
"""
Validation script for GLM-4.5V via Zhipu AI API on val_teeth_only4.json.
"""

import os
import base64
import logging
from typing import Any, Dict, Optional
import requests
import json as json_lib

from validation_helper import (
    setup_logging,
    run_validation_loop,
    parse_prediction_response,
)

# Configuration
MODEL_NAME = "glm-4.5v"
MODEL_CONFIG = {
    "input_cost_per_1M": 0.0,
    "output_cost_per_1M": 0.0,
}

VAL_TEETH4_DATA_PATH = "/home/qianli/data/code/Qwen2-VL-Finetune/data/val_teeth_only4.json"
IMAGE_FOLDER = "/data/training_data/resized_photos"
OUTPUT_ROOT = "/home/qianli/data/code/Qwen2-VL-Finetune/output/validation_result/glm_4_5v"
LOG_DIR = os.path.join(OUTPUT_ROOT, "logs")

logger = logging.getLogger(__name__)

ZHIPU_API_BASE = "https://open.bigmodel.cn/api/paas/v4/chat/completions"


def load_image_as_base64(image_path: str) -> str:
    """Load image and convert to base64."""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def test_single_sample(sample: Dict[str, Any], image_folder: str) -> Optional[Dict[str, Any]]:
    """Test a single sample with GLM-4.5V API."""
    prompt = sample["conversations"][0]["value"]
    clean_prompt = prompt.replace("<image>\n", "").replace("<image>", "").strip()
    
    content = [{"type": "text", "text": clean_prompt}]
    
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
        # Try environment variable first, then fallback to hardcoded key
        api_key = os.getenv("ZHIPU_API_KEY")
        if not api_key:
            api_key = "6694175be8104b61a306599a764e0022.0AiogtyHPsmXeYVQ"
        
        headers = {
            "Authorization": f"Bearer {api_key}",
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
        
        usage = None
        if "usage" in result:
            usage = {
                "input_tokens": result["usage"].get("prompt_tokens", 0),
                "output_tokens": result["usage"].get("completion_tokens", 0),
            }
        
        return {
            "prediction": prediction,
            "raw_response": raw_response,
            "usage": usage,
        }
    except Exception as e:
        logger.error(f"Error calling API: {e}")
        return None


def main():
    global logger
    logger = setup_logging(LOG_DIR, "glm_4_5v_validation")
    
    # Try environment variable first, then fallback to hardcoded key
    api_key = os.getenv("ZHIPU_API_KEY")
    if not api_key:
        api_key = "6694175be8104b61a306599a764e0022.0AiogtyHPsmXeYVQ"
        logger.info("Using hardcoded API key (ZHIPU_API_KEY not found in environment)")
    else:
        logger.info("Using API key from environment variable")
    
    logger.info(f"Starting validation for {MODEL_NAME}")
    
    result = run_validation_loop(
        VAL_TEETH4_DATA_PATH,
        IMAGE_FOLDER,
        MODEL_NAME,
        test_single_sample,
        OUTPUT_ROOT,
        logger,
        MODEL_CONFIG,
    )
    
    if result:
        logger.info(
            f"{MODEL_NAME}: Precision={result['summary']['overall_precision']:.4f}, "
            f"Recall={result['summary']['overall_recall']:.4f}"
        )
    else:
        logger.error(f"{MODEL_NAME}: Validation failed")


if __name__ == "__main__":
    main()

