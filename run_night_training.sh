#!/usr/bin/env bash
# Night training: open-vocab segmenter on datav1 + datav2, 2x H100 (GPUs 1,2).
# Init backbone: region-vit-l14 step-15k checkpoint (converted to HF layout).
set -euo pipefail
cd /home/susanket/ovod/src/train

export CUDA_VISIBLE_DEVICES=1,2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

torchrun --nproc_per_node=2 --master_port=29540 train.py \
  --model-id /data/susanket/vlm/checkpoints/region-vit-l14/hf-layout-step15000 \
  --train-parquet "/data/susanket/vlm/datav1/image-*.parquet" "/data/susanket/vlm/datav2/image-0[0-4].parquet" \
  --val-parquet "/data/susanket/vlm/datav2/image-0[5-6].parquet" \
  --masks-dir /data/susanket/vlm/datav1/masks \
  --vocab /home/susanket/ovod/runs/real_vocab.txt \
  --out-dir /home/susanket/ovod/runs/ovseg_datav12 \
  --steps 150000 --warmup 1000 --batch-size 8 --accum 1 \
  --lr 1e-4 --backbone-lr 2e-6 --weight-decay 0.05 --clip-grad 1.0 \
  --num-neg 100 --max-instances 100 --workers 8 \
  --split-instances \
  --image-size 448 --mask-size 112 \
  --val-every 2000 --val-samples 500 \
  --save-every 2000 --log-every 50 \
  --seed 0 \
  2>&1 | tee /home/susanket/ovod/runs/ovseg_datav12/train.log
