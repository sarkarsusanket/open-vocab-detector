"""Evaluate the trained detection heads on a held-out block.

For every sampled image, the model is queried with the image's own object classes
(zero-shot, open-vocabulary) and the top-K token boxes are matched against the
mask-derived ground-truth boxes (IoU >= --iou). Reports per-class AP (COCO-style
101-point interpolation) and mAP, plus a few example detections.

Example:

    python -m src.train.eval \
        --ckpt /data/susanket/vlm/reasoning-finetune/lightning_logs/version_0/checkpoints/last.ckpt \
        --head /data/susanket/ovod/runs/owlvit_eo/heads-last.pt \
        --parquet /data/susanket/vlm/datav0/block_06.parquet \
        --masks-dir /data/susanket/vlm/datav0/masks \
        --num-samples 2000 --gpu 2
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch

DEFAULT_IOU = 0.5


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="/data/susanket/vlm/reasoning-finetune/lightning_logs/version_0/checkpoints/last.ckpt")
    p.add_argument("--open-vlm-repo", default=os.environ.get("OPEN_VLM_REPO", "/home/susanket/open-vlm"))
    p.add_argument("--head", default="/data/susanket/ovod/runs/owlvit_eo/heads-last.pt")
    p.add_argument("--parquet", default="/data/susanket/vlm/datav0/block_06.parquet")
    p.add_argument("--masks-dir", default="/data/susanket/vlm/datav0/masks")
    p.add_argument("--num-samples", type=int, default=2000)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--min-score", type=float, default=0.05, help="drop detections with score below this")
    p.add_argument("--iou", type=float, default=DEFAULT_IOU)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu", type=int, default=2)
    p.add_argument("--show", type=int, default=3, help="how many example detections to print")
    p.add_argument("--save-examples", default=None,
                   help="directory to save example detection images as PNG (GT boxes + top detections drawn)")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# AP
# --------------------------------------------------------------------------- #
def iou_obb3(a, b) -> float:
    """IoU of two 3-corner oriented rectangles (3,2) each (4th corner implied)."""
    from src.train.obb import obb3_to_4, quad_iou
    return quad_iou(obb3_to_4(np.asarray(a, float)), obb3_to_4(np.asarray(b, float)))


def average_precision(dets, n_gt, iou_thr):
    """dets: list of (score, gt_idx|-1); COCO-style 101-point AP."""
    if n_gt == 0 or not dets:
        return 0.0
    dets = sorted(dets, key=lambda d: -d[0])
    tp = np.array([1.0 if d[1] >= 0 else 0.0 for d in dets])
    fp = 1.0 - tp
    cum_tp, cum_fp = np.cumsum(tp), np.cumsum(fp)
    prec = cum_tp / np.arange(1, len(dets) + 1)
    rec = cum_tp / n_gt
    interp = []
    for r in np.linspace(0.0, 1.0, 101):
        sel = prec[rec >= r]
        interp.append(float(sel.max()) if sel.size else 0.0)
    return float(np.mean(interp))


def match_detections(scores: list, boxes: list, gt_boxes: list, iou_thr) -> list:
    """Greedily match (in score order) predicted boxes to unused gt boxes.

    Returns list of (score, gt_idx|-1, det_idx) in descending score order.
    """
    order = np.argsort(-np.asarray(scores))
    used = set()
    out = []
    for i in order:
        best_j, best_iou = -1, 0.0
        for j, gb in enumerate(gt_boxes):
            if j in used:
                continue
            v = iou_obb3(boxes[i], gb)
            if v > best_iou:
                best_j, best_iou = j, v
        out.append((float(scores[i]), best_j if best_iou >= iou_thr else -1, int(i)))
    return out


# --------------------------------------------------------------------------- #
# example image saving
# --------------------------------------------------------------------------- #
PALETTE = [(228, 87, 46), (57, 86, 174), (88, 129, 87), (182, 145, 63),
           (202, 74, 94), (40, 114, 113), (140, 47, 57)]


def _obb3_to_px(b, w, h):
    """3 corners (3,2) normalised -> 4 px corners (4,2) for drawing (incl. implied 4th)."""
    b = np.asarray(b, float)
    p4 = np.stack([b[0], b[1], b[2], b[0] + b[2] - b[1]])
    return (p4 * np.array([w, h])).astype(int).tolist()


def save_example_image(path, sample, queries, out, top_k=5):
    """Draw GT boxes (white) + top-k detections per query (colored) onto the image."""
    from PIL import Image, ImageDraw

    arr = (sample["image"].permute(1, 2, 0).cpu().numpy().astype(np.float32) * 255).clip(0, 255)
    im = Image.fromarray(arr.astype("uint8"))
    d = ImageDraw.Draw(im)
    w, h = im.size

    for name, box in zip(sample["queries"], sample["boxes"]):
        px = _obb3_to_px(box, w, h)
        d.polygon(px, outline=(255, 255, 255), width=2)
        d.text((px[0][0] + 2, max(0, px[0][1] - 11)), f"GT {name}", fill=(255, 255, 255))

    for qi, q in enumerate(queries):
        scores, boxes = out[qi]
        if not len(boxes):
            continue
        col = PALETTE[qi % len(PALETTE)]
        for k in scores.argsort(descending=True)[:top_k]:
            px = _obb3_to_px(boxes[k], w, h)
            d.polygon(px, outline=col, width=3)
            d.text((px[0][0] + 2, px[1][1] + 1), f"{q} {float(scores[k]):.2f}", fill=col)
    im.save(path)
    return path


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    args = parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    torch.manual_seed(args.seed)

    from transformers import AutoTokenizer
    from src.train.backbone import load_frozen_clip
    from src.train.owlvit import OwlViTDetector
    from src.train.data import EoMaskDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip = load_frozen_clip(args.ckpt, repo=args.open_vlm_repo)
    model = OwlViTDetector(clip, embed_dim=512).to(device)
    head = torch.load(args.head, map_location="cpu", weights_only=True)
    model.load_state_dict(head["state"], strict=False)
    model.eval()
    print(f"loaded heads from {args.head} (step {head.get('step')})")

    tokenizer = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch16")
    ds = EoMaskDataset([args.parquet], args.masks_dir, image_size=224, seed=args.seed,
                       max_samples=args.num_samples)

    per_class_dets: dict = {}   # class -> list[(score, gt_idx)]
    n_gt_per_class: dict = {}
    examples = []
    saved_images = []
    save_dir = args.save_examples
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    n_img = 0
    for i, s in enumerate(ds, 1):
        queries = sorted(set(s["queries"]))
        enc = tokenizer(queries, padding=True, truncation=True, max_length=77, return_tensors="pt")
        img = s["image"].to(device)
        out = model.detect(img, enc["input_ids"].to(device), enc["attention_mask"].to(device),
                           top_k=args.top_k, min_score=args.min_score)
        for qi, q in enumerate(queries):
            scores, boxes = out[qi]
            gt_boxes = [np.asarray(s["boxes"][j].tolist())
                        for j, gq in enumerate(s["queries"]) if gq == q]
            n_gt_per_class[q] = n_gt_per_class.get(q, 0) + len(gt_boxes)
            if not len(gt_boxes):
                continue
            dets = match_detections([float(v) for v in scores],
                                   [np.asarray(b.tolist()) for b in boxes],
                                   gt_boxes, args.iou)
            per_class_dets.setdefault(q, []).extend(dets)
            if len(examples) < args.show and dets and dets[0][1] >= 0:
                examples.append((s["img_name"], q, dets[0][0], tuple(boxes[dets[0][2]])))
                if save_dir is not None and len(saved_images) < max(args.show, 1):
                    path = os.path.join(save_dir, f"example-{len(saved_images):02d}-{s['img_name']}.png")
                    save_example_image(path, s, queries, out)
                    saved_images.append(path)
        n_img += 1
        if i % 500 == 0:
            print(f"  evaluated {i}/{args.num_samples} images", flush=True)

    print(f"\nevaluated {n_img} images | {len(n_gt_per_class)} classes\n")
    aps = {}
    for q in sorted(n_gt_per_class, key=lambda k: -n_gt_per_class[k]):
        n_gt = n_gt_per_class[q]
        n_det = len(per_class_dets.get(q, []))
        ap = average_precision(per_class_dets.get(q, []), n_gt, args.iou)
        aps[q] = ap
        print(f"  {q:<28} gt {n_gt:>5} | dets {n_det:>5} | AP@{args.iou} {ap:.3f}")
    mAP = float(np.mean(list(aps.values()))) if aps else 0.0
    print(f"\n  mAP@{args.iou} = {mAP:.3f}")

    if examples:
        print("\nexample detections (score, box in 256px mosaic coords):")
        for name, q, sc, b in examples:
            pts = " ".join(f"({float(v):.3f},{float(w):.3f})" for v, w in np.asarray(b))
            print(f"  {name} | {q} | {sc:.3f} | corners={pts}")

    if saved_images:
        print(f"\nsaved {len(saved_images)} example images -> {save_dir}/")
        for p in saved_images:
            print(f"  {p}")


if __name__ == "__main__":
    main()
