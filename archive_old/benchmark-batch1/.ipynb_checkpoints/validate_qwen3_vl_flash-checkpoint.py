#!/usr/bin/env python3
"""
Validation script for Qwen3-VL-flash via DashScope API on val_teeth_only4.json.
"""

import os
import base64
import logging
from typing import Any, Dict, Optional

import dashscope
from dashscope import MultiModalConversation

# Try to import from same directory first (for cloud/benchmarks folder), then try APIs folder
import sys

# Handle both script execution and notebook execution
try:
    current_dir = os.path.dirname(__file__)
except NameError:
    # Running in notebook or interactive mode
    current_dir = os.getcwd()

apis_dir = os.path.join(current_dir, "..", "APIs")

# Add current directory and APIs directory to path
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
if apis_dir not in sys.path:
    sys.path.insert(0, apis_dir)

from validation_helper import setup_logging, run_validation_loop
from validation_helpers import parse_prediction_response

# Configuration
MODEL_NAME = "qwen-vl-flash"
MODEL_CONFIG = {
    "input_cost_per_1M": 0.0,
    "output_cost_per_1M": 0.0,
}

VAL_TEETH4_DATA_PATH = "/home/qianli/data/code/Qwen2-VL-Finetune/data/val_teeth_only4.json"
IMAGE_FOLDER = "/data/training_data/resized_photos"
OUTPUT_ROOT = "/home/qianli/data/code/Qwen2-VL-Finetune/output/validation_result/further_validation/qwen3_vl_flash"
LOG_DIR = os.path.join(OUTPUT_ROOT, "logs")

logger = logging.getLogger(__name__)


def load_image_as_base64(image_path: str) -> str:
    """Load image and convert to base64."""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def test_single_sample(sample: Dict[str, Any], image_folder: str) -> Optional[Dict[str, Any]]:
    """Test a single sample with Qwen3-VL-flash API."""
    prompt = sample["conversations"][0]["value"]
    clean_prompt = prompt.replace("<image>\n", "").replace("<image>", "").strip()
    
    messages = [{"role": "user", "content": []}]
    
    for img_path in sample["image"]:
        full_path = os.path.join(image_folder, img_path)
        if os.path.exists(full_path):
            base64_image = load_image_as_base64(full_path)
            messages[0]["content"].append(
                {"image": f"data:image/jpeg;base64,{base64_image}"}
            )
        else:
            logger.warning(f"Image not found: {full_path}")
    
    if not messages[0]["content"]:
        return None
    
    messages[0]["content"].append({"text": clean_prompt})
    
    try:
        response = MultiModalConversation.call(
            model=MODEL_NAME,
            messages=messages,
        )
        
        if response.status_code == 200:
            content = response.output.choices[0].message.content
            if isinstance(content, list) and len(content) > 0:
                raw_response = content[0].get("text", "")
            elif isinstance(content, str):
                raw_response = content
            else:
                raw_response = str(content)
            
            prediction = parse_prediction_response(raw_response)
            
            usage = response.usage if hasattr(response, "usage") else None
            
            return {
                "prediction": prediction,
                "raw_response": raw_response,
                "usage": usage,
            }
        else:
            error_msg = getattr(response, "message", "Unknown error")
            logger.error(f"API error: {response.status_code} - {error_msg}")
            return None
    except Exception as e:
        logger.error(f"Error calling API: {e}")
        return None


def main():
    global logger
    logger = setup_logging(LOG_DIR, "qwen3_vl_flash_validation")
    
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        logger.error("DASHSCOPE_API_KEY not found in environment variables")
        return
    
    dashscope.api_key = api_key
    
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

