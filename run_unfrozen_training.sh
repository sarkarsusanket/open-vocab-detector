#!/usr/bin/env bash
# Unfrozen run: ViT + text tower + conv stem all trainable, split-instances on.
# Warm start from the night run's best heads (step 106k, AP50 0.104); fresh optimizer/schedule.
# Scope: 1 epoch of datav1 (14M) + datav2-00..04 (5M) = 19M images, eff. batch 32 -> 600k steps.
# Measured: ~87 images/s on GPUs 1,2 at batch 16/GPU -> ~2.5-3 days.
set -euo pipefail
cd /home/susanket/ovod/src/train

export CUDA_VISIBLE_DEVICES=1,2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

torchrun --nproc_per_node=2 --master_port=29544 train.py \
  --model-id /data/susanket/vlm/checkpoints/region-vit-l14/hf-layout-step15000 \
  --train-parquet "/data/susanket/vlm/datav1/image-*.parquet" "/data/susanket/vlm/datav2/image-0[0-4].parquet" \
  --val-parquet "/data/susanket/vlm/datav2/image-0[5-6].parquet" \
  --masks-dir /data/susanket/vlm/datav1/masks \
  --vocab /home/susanket/ovod/runs/real_vocab.txt \
  --out-dir /home/susanket/ovod/runs/ovseg_unfrozen \
  --warm-start /home/susanket/ovod/runs/ovseg_datav12/best.pt \
  --unfreeze-backbone --unfreeze-text --conv-stem --split-instances \
  --steps 600000 --warmup 2000 --batch-size 16 --accum 1 \
  --lr 1e-4 --backbone-lr 2e-6 --weight-decay 0.05 --clip-grad 1.0 \
  --num-neg 100 --max-instances 100 --workers 8 \
  --image-size 448 --mask-size 112 \
  --val-every 5000 --val-samples 500 \
  --save-every 5000 --log-every 50 \
  --seed 0 \
  2>&1 | tee /home/susanket/ovod/runs/ovseg_unfrozen/train.log