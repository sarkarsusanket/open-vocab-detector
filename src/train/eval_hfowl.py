"""Sanity eval for Model A (fine-tuned HF OWL-ViT): per-query mAP on obj-det-aug val.

Runs the (optionally fine-tuned) ``OwlViTForObjectDetection`` over N val samples
with ALL of the split's category queries (wrapped ``"a photo of a {name}"`` + the
no-object EOS column), takes the top-k patches per image per query, and computes
the 11-point AP@IoU=0.5 per query (greedy matching, COCO-style TP/FP).

    python -m src.train.eval_hfowl --gpu 1 --num-samples 300 \
        --head /data/susanket/ovod/runs/owlvit_hf_finetune/hfowl-last.pt

``--head`` is optional: without it you get the PRETRAIN baseline (useful for a
before/after comparison).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from src.train.objdet_aug import ObjDetAugDataset
from src.train.train_hfowl import QUERY_WRAP

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default="/data/susanket/ovod/owlvit-base-patch32")
    p.add_argument("--head", default=None, help="hfowl-*.pt checkpoint (optional; default = pretrained baseline)")
    p.add_argument("--data-root", default="/data/susanket/data/obj-det-aug")
    p.add_argument("--split", default="val")
    p.add_argument("--num-samples", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--top-k", type=int, default=20, help="candidate patches per image per query")
    p.add_argument("--min-score", type=float, default=0.05)
    p.add_argument("--iou-thr", type=float, default=0.5)
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def xyxy_cxcywh(b):
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)


def iou_xyxy(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(N,4) vs (M,4) xyxy -> (N,M) IoU."""
    ax0, ay0, ax1, ay1 = a.unbind(-1)
    bx0, by0, bx1, by1 = b.unbind(-1)
    ix0 = torch.maximum(ax0[:, None], bx0[None, :])
    iy0 = torch.maximum(ay0[:, None], by0[None, :])
    ix1 = torch.minimum(ax1[:, None], bx1[None, :])
    iy1 = torch.minimum(ay1[:, None], by1[None, :])
    inter = (ix1 - ix0).clamp(min=0) * (iy1 - iy0).clamp(min=0)
    aa = (ax1 - ax0).clamp(min=0) * (ay1 - ay0).clamp(min=0)
    bb = (bx1 - bx0).clamp(min=0) * (by1 - by0).clamp(min=0)
    return inter / (aa[:, None] + bb[None, :] - inter).clamp(min=1e-9)


def ap11(tp_flags: list[bool], n_gt: int) -> float:
    """11-point AP from an ordered TP/FP list (VOC metric)."""
    if n_gt == 0:
        return 0.0
    tp = np.cumsum(np.asarray(tp_flags, dtype=float))
    fp = np.cumsum(np.asarray(tp_flags, dtype=float) * 0 + (~np.asarray(tp_flags, dtype=bool)))
    prec = tp / (tp + fp)
    rec = tp / n_gt
    ap = 0.0
    for t in np.arange(0.1, 1.01, 0.1):
        m = rec >= t
        if m.any():
            ap += prec[m].max()
    return ap / 10.0


@torch.no_grad()
def main():
    args = parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    from transformers import AutoTokenizer, OwlViTForObjectDetection

    det = OwlViTForObjectDetection.from_pretrained(args.weights)
    if args.head:
        ck = torch.load(args.head, map_location="cpu", weights_only=True)
        det.load_state_dict(ck["state"], strict=False)
        print(f"loaded checkpoint step {ck.get('step')} from {args.head}")
    else:
        print("no --head given: evaluating the PRETRAINED weights (baseline)")
    det = det.to(device).eval()
    tok = AutoTokenizer.from_pretrained(args.weights)

    ds = ObjDetAugDataset(args.data_root, split=args.split, image_size=768,
                          max_samples=args.num_samples, seed=args.seed)
    cats = ds.categories
    N = len(cats)
    print(f"eval samples: {ds.n} | queries: {N} categories | top-{args.top_k} @ min-score {args.min_score}")

    def collate(batch):
        images = torch.stack([b["image"] for b in batch])
        bank = [QUERY_WRAP.format(c) for c in cats]
        enc = tok(bank, padding=True, truncation=True, max_length=76, return_tensors="pt")
        return dict(images=images, bank_ids=enc["input_ids"], bank_mask=enc["attention_mask"],
                    gt_boxes=[b["boxes"] for b in batch],
                    gt_cats=[[cats.index(q) for q in b["queries"]] for b in batch])

    loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers,
                        collate_fn=collate, pin_memory=True)

    # per-query candidate lists: (score, image_idx, box xyxy in [0,1])
    cands = [[] for _ in range(N)]
    gt = {c: [] for c in range(N)}   # per-query GT boxes (xyxy, [0,1]) with image index

    t0 = time.time()
    n_done = 0
    for batch in loader:
        B = batch["images"].shape[0]
        L = batch["bank_ids"].shape[1]
        ids = torch.cat([batch["bank_ids"],
                         torch.full((1, L), tok.eos_token_id, dtype=torch.long)], dim=0)
        no_mask = torch.zeros(1, L, dtype=torch.long)
        no_mask[0, 0] = 1
        mask = torch.cat([batch["bank_mask"], no_mask], dim=0)
        ids = ids.unsqueeze(0).expand(B, -1, -1).reshape(B * (N + 1), L).to(device)
        mask = mask.unsqueeze(0).expand(B, -1, -1).reshape(B * (N + 1), L).to(device)
        pv = batch["images"].to(device)
        mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
        std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)
        out = det(input_ids=ids, pixel_values=(pv - mean) / std, attention_mask=mask)
        logits = out.logits.float()          # (B, P, N+1)
        boxes = out.pred_boxes.float()       # (B, P, 4) cxcywh
        scores = torch.sigmoid(logits[:, :, :N])          # (B, P, N)
        xyxy = xyxy_cxcywh(boxes)                          # (B, P, 4)
        for i in range(B):
            topk = scores[i].t().topk(args.top_k, dim=1).indices   # (N, k): top-k patches per query
            for q in range(N):
                idx = topk[q]
                s = scores[i, idx, q]
                for j in range(idx.shape[0]):
                    if s[j].item() < args.min_score:
                        continue
                    cands[q].append((s[j].item(), i, xyxy[i, idx[j]].cpu().numpy()))
            # box j belongs to gt_cats[i][j] (dataset yields boxes/queries in order)
            for ci, b in zip(batch["gt_cats"][i], batch["gt_boxes"][i]):
                bb = xyxy_cxcywh(b.unsqueeze(0)).numpy().ravel()
                gt[ci].append((i, bb))
        n_done += B
        print(f"  {n_done}/{ds.n} images | {time.time()-t0:.0f}s", flush=True)

    # ---- AP per query ----
    aps = []
    detail = []
    for q in range(N):
        if not gt[q]:
            continue
        gts = np.asarray([g[1] for g in gt[q]])             # (G, 4)
        n_gt = gts.shape[0]
        if not cands[q]:
            aps.append(0.0)
            detail.append((cats[q], 0.0, 0, n_gt))
            continue
        cands[q].sort(key=lambda t: -t[0])
        used = np.zeros(n_gt, dtype=bool)
        tp_flags = []
        for sc, im, box in cands[q]:
            ious = iou_xyxy(torch.tensor(box)[None, :], torch.tensor(gts)).ravel()
            order = np.argsort(-ious)
            hit = -1
            for gi in order:
                if not used[gi] and ious[gi] >= args.iou_thr:
                    hit = int(gi)
                    break
            if hit >= 0:
                used[hit] = True
                tp_flags.append(True)
            else:
                tp_flags.append(False)
        ap = ap11(tp_flags, n_gt)
        aps.append(ap)
        detail.append((cats[q], ap, sum(tp_flags), n_gt))

    detail.sort(key=lambda d: -d[1])
    mAP = float(np.mean(aps)) if aps else 0.0
    print(f"\nmAP@{args.iou_thr:.1f} (11-point, {len(aps)} queries with GT, {ds.n} images) = {mAP:.4f}")
    print(f"  mean over queries with AP>0: {float(np.mean([a for a in aps if a > 0])) if any(a > 0 for a in aps) else 0:.4f}")
    print("\n  best 10:")
    for name, ap, tp, ngt in detail[:10]:
        print(f"    {name:<28} AP {ap:.3f}  ({tp}/{ngt} gt matched)")
    print("  worst 10 (of those with GT):")
    for name, ap, tp, ngt in detail[-10:]:
        print(f"    {name:<28} AP {ap:.3f}  ({tp}/{ngt} gt matched)")


if __name__ == "__main__":
    main()
