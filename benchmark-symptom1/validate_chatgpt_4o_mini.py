#!/usr/bin/env python3
"""
Validation script for ChatGPT 4o-mini on val_symptom_only1.json.
"""

import os
import base64
import logging
import time
from typing import Any, Dict, Optional
from openai import OpenAI
from openai import RateLimitError, APIError

from validation_helper import (
    setup_logging,
    run_validation_loop,
    parse_prediction_response,
)

# Configuration
MODEL_NAME = "gpt-4o-mini"
VAL_DATA_PATH = "/home/qianli/data/code/Qwen2-VL-Finetune/data/val_symptom_only1.json"
IMAGE_FOLDER = "/data/training_data/resized_photos"
OUTPUT_ROOT = "/home/qianli/data/code/Qwen2-VL-Finetune/output/validation_result/chatgpt_4o_mini"
LOG_DIR = os.path.join(OUTPUT_ROOT, "logs")
TRAIN_SYMPTOM_FILE = "/home/qianli/data/code/Qwen2-VL-Finetune/data/train_symptom_only1.json"
VAL_SYMPTOM_FILE = "/home/qianli/data/code/Qwen2-VL-Finetune/data/val_symptom_only1.json"
logger = logging.getLogger(__name__)
_client = None


def get_client():
    """Get OpenAI client."""
    global _client
    if _client is None:
        _client = OpenAI(api_key=OPENAI_API_KEY)
    return _client


def load_image_as_base64(image_path: str) -> str:
    """Load image and convert to base64."""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def test_single_sample(sample: Dict[str, Any], image_folder: str) -> Optional[Dict[str, Any]]:
    """Test a single sample with ChatGPT 4o-mini."""
    client = get_client()
    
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
    
    max_retries = 5
    base_delay = 1.0
    
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": content}],
                max_tokens=1024,
            )
            
            raw_response = response.choices[0].message.content or ""
            prediction = parse_prediction_response(raw_response)
            
            return {
                "prediction": prediction,
                "raw_response": raw_response,
            }
            
        except (RateLimitError, APIError) as e:
            error_str = str(e)
            is_rate_limit = isinstance(e, RateLimitError) or "rate limit" in error_str.lower()
            wait_time = base_delay * (2 ** attempt)
            
            if "retry-after" in error_str.lower():
                import re
                match = re.search(r'retry[_-]after[:\s]+(\d+)', error_str, re.IGNORECASE)
                if match:
                    wait_time = float(match.group(1))
            
            if is_rate_limit and attempt < max_retries - 1:
                logger.warning(
                    f"Rate limit hit (attempt {attempt + 1}/{max_retries}). "
                    f"Waiting {wait_time:.2f}s before retry..."
                )
                time.sleep(wait_time)
                continue
            elif is_rate_limit:
                logger.error(f"Rate limit error after {max_retries} attempts: {e}")
                return None
            else:
                logger.error(f"API error: {e}")
                return None
        except Exception as e:
            logger.error(f"Unexpected error calling API: {e}")
            return None
    
    return None


def main():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    
    global logger
    logger = setup_logging(LOG_DIR, "chatgpt_4o_mini_validation")
    
    logger.info("=" * 80)
    logger.info("Starting validation for ChatGPT 4o-mini")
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

