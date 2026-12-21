# EO open-vocabulary detection — training (OWL-ViT heads on our VLM)

Trains the **OWL-ViT v1 detection heads** (class "linear probe" + box "MLP") on our
EO data, with the **CLIP ViT-B/32 backbone from our VLM** (`last.ckpt`) as the
feature extractor.

Two modes:

- **default: frozen backbone** — only the detection heads are trained from scratch
- **`--unfreeze-clip`** — end-to-end fine-tuning: the backbone is also trained
  (at `--clip-lr`, default 1e-5, while the heads use `--lr`)

## Layout

| file | what |
|---|---|
| `backbone.py` | loads `OpenAICLIP` from `open-vlm/src/model.py` + the Lightning `last.ckpt`; freezing is opt-in (`freeze=False` for end-to-end) |
| `owlvit.py` | `OwlViTDetector`: CLIP + `class_head` (Linear 512→512, "lin probe") + `box_head` (3-layer MLP → cxcywh, "mlp") + learnable `no_obj` vector, `logit_scale`/`logit_shift`; Hungarian-matched loss (CE over [batch query bank + no-object] + L1 + GIoU); `freeze_clip` flag decides whether gradients flow into the towers |
| `data.py` | `EoMaskDataset`: streams `datav0/block_XX.parquet` (256×256 JPEG patches) + `masks/block_XX/{stem}.npy` (binary instance layers) + `{stem}_map.csv` (layer → object name); **masks are converted to boxes** (min/max of each layer); `mask_block*` artifact layers, full-image blobs (`max_coverage=0.9`) and generic scene names (stoplist) are filtered out |
| `objdet_aug.py` | `ObjDetAugDataset`: streams the **obj-det-aug** collection (`/data/susanket/data/obj-det-aug`: 1.01 M 256×256 object-aware crops of DIOR / FAIR1M v1+v2 / xView, boxes + category per object in `meta/{split}.jsonl`); same `(image, boxes, queries)` sample format, so the `train.py` collate/loss work unchanged |
| `train.py` | CLI training loop (AdamW + warmup/cosine, heads-only or full-model checkpoints, single-GPU or multi-GPU DDP via torchrun); `--objdet-aug <root> --epochs N` switches the data source from datav0 to obj-det-aug |
| `train_hfowl.py` | **Model A**: fine-tunes the pretrained HF `google/owlvit-base-patch32` (`OwlViTForObjectDetection`) end-to-end on obj-det-aug (768×768 input) — same DETR-style Hungarian loss, with the no-object class realised as a fixed EOS-token query through the model's own (fine-tuned) text tower |
| `eval.py` | zero-shot detection eval on a held-out block: per-class AP@IoU, mAP, example boxes (loads both checkpoint kinds) |

## What is trained

- **always from scratch** (~0.8 M params): `class_head`, `box_head`, `no_obj`, `logit_scale`, `logit_shift`
- **frozen by default**: CLIP image + text towers (151 M params, from
  `/data/susanket/vlm/reasoning-finetune/lightning_logs/version_0/checkpoints/last.ckpt`)
- **with `--unfreeze-clip`**: the CLIP towers are fine-tuned end-to-end too
  (151 M params at `--clip-lr`, heads at `--lr` — two AdamW param groups)

## Data

- train: `datav0/block_01..block_05.parquet` (blocks 08–11 have no masks)
- val:   `datav0/block_06.parquet` (held out; pass `--val-block` to change)
- each image: 1–6 object layers → 1–6 gt boxes + text queries (131 distinct classes)

### Mask-quality filters (on by default)

Auditing ~1,800 images showed **~20% of mask layers are full-image blobs** and many
carry generic scene-level labels (`landscape`, `terrain`, `urban area`, …) — weak
supervision (the box is trivially the whole frame). Two filters clean this:

| filter | default | flag to change |
|---|---|---|
| drop layers whose foreground > `max_coverage` of the image | `0.90` | `--max-coverage 1.0` (off) |
| drop exact query names in the stoplist | 21 generic names | `--no-stoplist` |

Together they remove ~24% of layers (measured on 816 layers in `block_03`:
146 by coverage, 137 by stoplist, 84 caught by both → 199 total removed).
Tune in `src/train/data.py` (`DEFAULT_MAX_COVERAGE`, `DEFAULT_STOPLIST`)
or per-run via the flags.

## Run

```bash
cd /home/susanket/ovod

# train, FROZEN backbone (default, ~1-2 h for 5000 steps @ batch 128 on one H100)
python -m src.train.train --gpu 2 --batch-size 128 --steps 5000 --lr 1e-4 --warmup 200 --out-dir /data/susanket/ovod/runs/owlvit_eo

# train, END-TO-END on GPUs 1+2 (DDP) (backbone @ 1e-5, heads @ 1e-4) — slower, more VRAM
CUDA_VISIBLE_DEVICES=1,2 torchrun --nproc_per_node=2 --master_port=29511 -m src.train.train --unfreeze-clip --clip-lr 1e-5 --batch-size 64 --steps 5000 --lr 1e-4 --warmup 500 --out-dir /data/susanket/ovod/runs/owlvit_eo_unfrozen --no-stoplist --max-coverage 0.8

# MULTI-GPU in general (DDP; --batch-size is PER-GPU, data sharded per rank, only rank 0 logs/saves):
# CUDA_VISIBLE_DEVICES=1,2 torchrun --nproc_per_node=2 --master_port=29511 -m src.train.train ...

# evaluate on the held-out block (pass the matching checkpoint)
python -m src.train.eval --gpu 2 --head /data/susanket/ovod/runs/owlvit_eo_frozen/heads-3000.pt --parquet /data/susanket/vlm/datav0/block_06.parquet --num-samples 2000
```

### Training on the obj-det-aug crop dataset (DIOR / FAIR1M / xView)

`--objdet-aug` switches the data source (1.01 M train samples, 108 categories;
val/test splits available for eval). Boxes are already boxes — no mask
conversion, and the quality filters don't apply (every sample has ≥1 object).

```bash
# Model B — our CLIP backbone (last.ckpt) + heads FROM SCRATCH, end-to-end,
# backbone @ 1e-5 so it doesn't drift; ~3 epochs ≈ 23.8k steps @ batch 128
python -m src.train.train --gpu 2 --objdet-aug /data/susanket/data/obj-det-aug \
    --unfreeze-clip --clip-lr 1e-5 --epochs 3 --batch-size 128 --workers 8 \
    --lr 1e-4 --warmup 500 --out-dir /data/susanket/ovod/runs/owlvit_scratch_objdetaug

# Model A — FINE-TUNE the pretrained HF OWL-ViT (google/owlvit-base-patch32)
# on the same data (768×768 input); heads @ 1e-4, backbone @ 1e-5; 5 epochs
python -m src.train.train_hfowl --gpu 1 \
    --data-root /data/susanket/data/obj-det-aug \
    --epochs 5 --batch-size 64 --workers 8 \
    --lr 1e-4 --clip-lr 1e-5 --warmup 500 \
    --out-dir /data/susanket/ovod/runs/owlvit_hf_finetune
```

Model A checkpoints (`hfowl-last.pt`, `hfowl-<step>.pt`) are the full
`OwlViTForObjectDetection` state dict — load with
`OwlViTForObjectDetection.from_pretrained(weights)` +
`load_state_dict(ckpt["state"])`, query with the wrapped form
`"a photo of a {category}"`. Model B checkpoints are the usual `model-*.pt`
(full end-to-end) and work in `eval.py` / the before-after notebook.

Evaluate either model on the obj-det-aug **val** split (same harness,
per-query 11-point AP@0.5) — this is the apples-to-apples comparison:

```bash
python -m src.train.eval_objdet --backend hf   --head /data/susanket/ovod/runs/owlvit_hf_finetune/hfowl-last.pt --gpu 1 --num-samples 500
python -m src.train.eval_objdet --backend ours --head /data/susanket/ovod/runs/owlvit_scratch_objdetaug/model-last.pt --gpu 2 --num-samples 500
# (omit --head for the base-weight baseline: pretrained HF / fresh heads)
```

Checkpoints live under `--out-dir`, plus `train.jsonl` (per-step stats):

- frozen run: **heads only** (a few MB) — `heads-last.pt`, `heads-<step>.pt`;
  the backbone is always `last.ckpt`
- `--unfreeze-clip` run: **full model** (backbone + heads, ~600 MB) —
  `model-last.pt`, `model-<step>.pt`; `eval.py` loads either kind (it builds the
  backbone from `last.ckpt` and overwrites with whatever the checkpoint contains)

## Notes

- Query format at training time is the **bare object name** from the mask maps
  (e.g. `fields`, `highway`); query with the same strings at inference.
- Boxes are normalised cxcywh in [0,1]; multiply by the pixel size of the image
  you fed (256 for the raw patches, or your mosaic tile size).
- `no_obj` (OWL-ViT's "padding" query) is what teaches background tokens to score
  low — it replaces explicit negative text labels.
- Frozen mode is the safe default (heads learn fast, backbone stays general).
  End-to-end (`--unfreeze-clip`) can squeeze out a bit more accuracy but is
  slower and risks overfitting the backbone to this small EO box set — compare
  both with `eval.py`.
