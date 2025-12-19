#!/usr/bin/env python3
"""
Validation script for Gemini 2.5 Flash via Google AI API on val_symptom_only1.json.
"""

import os
import logging
import time
from typing import Any, Dict, Optional
from google import genai
from google.genai import types

from validation_helper import (
    setup_logging,
    run_validation_loop,
    parse_prediction_response,
)

# Configuration
MODEL_NAME = "models/gemini-2.5-flash"
VAL_DATA_PATH = "/home/qianli/data/code/Qwen2-VL-Finetune/data/val_symptom_only1.json"
IMAGE_FOLDER = "/data/training_data/resized_photos"
OUTPUT_ROOT = "/home/qianli/data/code/Qwen2-VL-Finetune/output/validation_result/gemini"
LOG_DIR = os.path.join(OUTPUT_ROOT, "logs")
TRAIN_SYMPTOM_FILE = "/home/qianli/data/code/Qwen2-VL-Finetune/data/train_symptom_only1.json"
VAL_SYMPTOM_FILE = "/home/qianli/data/code/Qwen2-VL-Finetune/data/val_symptom_only1.json"

# API Key - hardcoded fallback
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "YOUR_API_KEY_HERE")  # Replace with your key

logger = logging.getLogger(__name__)
_client = None


def get_client():
    """Get Google AI client."""
    global _client
    if _client is None:
        _client = genai.Client(api_key=GOOGLE_API_KEY)
    return _client


def load_image_as_part(image_path: str) -> types.Part:
    """Load image as Part for Gemini API."""
    with open(image_path, "rb") as f:
        data = f.read()
    return types.Part.from_bytes(data=data, mime_type="image/jpeg")


def test_single_sample(sample: Dict[str, Any], image_folder: str) -> Optional[Dict[str, Any]]:
    """Test a single sample with Gemini."""
    client = get_client()
    
    prompt = sample["conversations"][0]["value"].replace("<image>\n", "").replace("<image>", "").strip()
    
    contents = [prompt]
    
    for img_path in sample["image"]:
        full_path = os.path.join(image_folder, img_path)
        if os.path.exists(full_path):
            contents.append(load_image_as_part(full_path))
        else:
            logger.warning(f"Image not found: {full_path}")
    
    if len(contents) <= 1:
        return None
    
    max_retries = 5
    
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=contents,
            )
            
            raw_response = response.text or ""
            prediction = parse_prediction_response(raw_response)
            
            return {
                "prediction": prediction,
                "raw_response": raw_response,
            }
            
        except Exception as e:
            error_str = str(e)
            if "rate limit" in error_str.lower() or "429" in error_str:
                if attempt < max_retries - 1:
                    delay = 3.0 * (attempt + 1)
                    logger.warning(
                        f"Rate limit hit (attempt {attempt + 1}/{max_retries}). "
                        f"Waiting {delay:.1f}s before retry..."
                    )
                    time.sleep(delay)
                    continue
                else:
                    logger.error(f"Rate limit error after {max_retries} attempts: {e}")
                    return None
            else:
                logger.error(f"Error calling API: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                return None
    
    return None


def main():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    
    global logger
    logger = setup_logging(LOG_DIR, "gemini_validation")
    
    if GOOGLE_API_KEY == "YOUR_API_KEY_HERE":
        logger.warning("Using default API key placeholder. Please set GOOGLE_API_KEY environment variable or update the script.")
    
    logger.info("=" * 80)
    logger.info("Starting validation for Gemini 2.5 Flash")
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

