#!/usr/bin/env python3
"""
Validation script for Qwen 2.5-VL-7B-Instruct base model (no fine-tuning) on val_symptom_only1.json.
"""

import os
import json
import logging
import torch
from PIL import Image
from typing import Any, Dict, Optional
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

from validation_helper import (
    setup_logging,
    run_validation_loop,
    parse_prediction_response,
)

# Configuration
MODEL_NAME = "Qwen/Qwen2.5-VL-7B-Instruct"
VAL_DATA_PATH = "/home/qianli/data/code/Qwen2-VL-Finetune/data/val_symptom_only1.json"
IMAGE_FOLDER = "/data/training_data/resized_photos"
OUTPUT_ROOT = "/home/qianli/data/code/Qwen2-VL-Finetune/output/validation_result/qwen_2_5_vl_7b"
LOG_DIR = os.path.join(OUTPUT_ROOT, "logs")
TRAIN_SYMPTOM_FILE = "/home/qianli/data/code/Qwen2-VL-Finetune/data/train_symptom_only1.json"
VAL_SYMPTOM_FILE = "/home/qianli/data/code/Qwen2-VL-Finetune/data/val_symptom_only1.json"

logger = logging.getLogger(__name__)
torch.backends.cuda.matmul.allow_tf32 = True

_model = None
_processor = None


def load_base_model():
    """Load the base model (no fine-tuning)."""
    global _model, _processor
    if _model is None or _processor is None:
        logger.info(f"Loading base model: {MODEL_NAME}")
        _processor = AutoProcessor.from_pretrained(MODEL_NAME, trust_remote_code=True)
        _model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        _model.eval()
    return _model, _processor


def load_images(sample: Dict[str, Any], image_folder: str):
    """Load images from sample."""
    images = []
    for img_path in sample.get("image", []):
        full_path = os.path.join(image_folder, img_path)
        if os.path.exists(full_path):
            images.append(Image.open(full_path).convert("RGB"))
        else:
            logger.warning(f"Image not found: {full_path}")
    return images


def test_single_sample(sample: Dict[str, Any], image_folder: str) -> Optional[Dict[str, Any]]:
    """Test a single sample."""
    model, processor = load_base_model()
    
    images = load_images(sample, image_folder)
    if not images:
        return None

    prompt = sample["conversations"][0]["value"].replace("<image>\n", "").replace("<image>", "").strip()

    messages = [
        {
            "role": "user",
            "content": [{"type": "image", "image": img} for img in images]
            + [{"type": "text", "text": prompt}],
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=text,
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
            pad_token_id=processor.tokenizer.eos_token_id,
        )

    generated = outputs[0][inputs["input_ids"].shape[1]:]
    raw_response = processor.tokenizer.decode(generated, skip_special_tokens=True)
    prediction = parse_prediction_response(raw_response)

    return {
        "prediction": prediction,
        "raw_response": raw_response,
    }


def main():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    
    global logger
    logger = setup_logging(LOG_DIR, "qwen_7b_base_validation")
    
    logger.info("=" * 80)
    logger.info("Starting validation for Qwen 2.5-VL-7B-Instruct (base model)")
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

