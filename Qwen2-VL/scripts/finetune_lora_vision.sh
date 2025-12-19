#!/bin/bash
set -e

# ===== Model (3B) =====
MODEL_NAME="Qwen/Qwen2.5-VL-3B-Instruct"

export PYTHONPATH=src:$PYTHONPATH

# ===== Hardware / batching (1 GPU) =====
GLOBAL_BATCH_SIZE=16
BATCH_PER_DEVICE=1
NUM_DEVICES=1
GRAD_ACCUM_STEPS=$((GLOBAL_BATCH_SIZE / (BATCH_PER_DEVICE * NUM_DEVICES)))

# ===== I/O (reuse your existing paths) =====
OUTPUT_DIR="output/3B/symptom_only1"
mkdir -p "$OUTPUT_DIR"
LOG_FILE="$OUTPUT_DIR/training_symptom1.log"

DATA_JSON="/home/qianli/data/code/Qwen2-VL-Finetune/data/train_symptom_only1.json"
IMG_DIR="/home/qianli/data/training_data/resized_photos"

# ===== Train: Vision-LoRA only (freeze bases) =====
deepspeed src/train/train_sft.py \
    --use_liger True \
    --lora_enable True \
    --vision_lora True \
    --use_dora False \
    --lora_namespan_exclude "['lm_head', 'embed_tokens']" \
    --lora_rank 64 \
    --lora_alpha 100 \
    --lora_dropout 0.05 \
    --num_lora_modules -1 \
    --deepspeed scripts/zero3.json \
    --model_id "$MODEL_NAME" \
    --data_path "$DATA_JSON" \
    --image_folder "$IMG_DIR" \
    --remove_unused_columns False \
    --freeze_vision_tower True \
    --freeze_llm True \
    --freeze_merger False \
    --bf16 True \
    --fp16 False \
    --disable_flash_attn2 False \
    --output_dir "$OUTPUT_DIR" \
    --num_train_epochs 2 \
    --per_device_train_batch_size $BATCH_PER_DEVICE \
    --gradient_accumulation_steps $GRAD_ACCUM_STEPS \
    --learning_rate 1.5e-4 \
    --weight_decay 0.05 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --gradient_checkpointing True \
    --report_to tensorboard \
    --lazy_preprocess True \
    --save_strategy "steps" \
    --save_steps 50 \
    --save_total_limit 3 \
    --dataloader_num_workers 4 \
    2>&1 | tee "$LOG_FILE"

# ===== Notes =====
# - This run trains ONLY LoRA adapters on the vision side; all base modules are frozen.
# - If underfitting, try unfreezing the merger at a tiny LR:
#     --freeze_merger False --merger_lr 5e-6
#   (keep vision base frozen; keep --vision_lora True)
# - If you need more visual detail, you can add:
#     --image_min_pixels $((256 * 28 * 28)) --image_max_pixels $((1280 * 28 * 28))

