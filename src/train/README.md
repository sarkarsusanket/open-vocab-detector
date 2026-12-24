# ovseg: decoder-free open-vocabulary segmenter

Needs: torch, transformers, scipy, numpy, pillow, pyarrow (parquet only).

## Data
JSONL (one line per image; paths relative to the file; one mask layer per keyword):
    {"image": "a.jpg", "masks": "a.npy", "keywords": ["building", "road"]}
or your existing parquet + masks/block_XX/{stem}.npy + {stem}_map.csv.

By default one keyword layer = one target. Use --split-instances to make each
connected component its own instance (touching objects stay merged).

## Train
    torchrun --nproc_per_node=4 train.py --model-id /path/to/clip-vit-l-14 \
      --train-parquet "/data/susanket/vlm/datav0/block_0[0-7].parquet" \
      --val-parquet /data/susanket/vlm/datav0/block_08.parquet \
      --masks-dir /data/susanket/vlm/datav0/masks \
      --holdout holdout.txt --split-instances --out-dir runs/seg --batch-size 8

(Change the block names to yours. Drop --holdout if you don't want an unseen split.)
Resume with --resume runs/seg/last.pt. Fine-tune the ViT with --unfreeze-backbone.

## Predict
    python predict.py --checkpoint runs/seg/best.pt --image x.jpg --keywords building road

Checkpoints hold only trainable weights; the CLIP directory is still needed.
Validation AP50 is measured at 112x112 on each image's keywords plus 30 absent ones,
so compare it between your own runs, not with published numbers.