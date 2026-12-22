"""Apples-to-apples eval of BOTH trained models on the obj-det-aug val split.

Backends:
  hf   — Model A: fine-tuned HF OwlViTForObjectDetection (hfowl-*.pt),
         queries wrapped "a photo of a {name}" (as trained/pretrained)
  ours — Model B: our CLIP + OWL-ViT heads (model-*.pt from src.train.train),
         queries = BARE category names (as trained)

Same harness as eval_hfowl.py: top-k patches per image per query, 11-point
AP@0.5 per category (greedy IoU matching).

    python -m src.train.eval_objdet --backend hf   --head runs/owlvit_hf_finetune/hfowl-last.pt --gpu 1
    python -m src.train.eval_objdet --backend ours --head runs/owlvit_scratch_objdetaug/model-last.pt --gpu 2
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.train.eval_hfowl import ap11, CLIP_MEAN, CLIP_STD
from src.train.obb import obb3_to_4, quad_iou
from src.train.objdet_aug import ObjDetAugDataset
from src.train.train_hfowl import QUERY_WRAP


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=["hf", "ours"], required=True)
    p.add_argument("--head", default=None,
                   help="checkpoint (hfowl-*.pt for hf; model-*.pt for ours); default = base weights")
    p.add_argument("--weights", default="/data/susanket/ovod/owlvit-base-patch32", help="HF base weights (hf backend)")
    p.add_argument("--ckpt", default="/data/susanket/vlm/reasoning-finetune/lightning_logs/version_0/checkpoints/last.ckpt",
                   help="CLIP backbone (ours backend)")
    p.add_argument("--model-id", default="/data/susanket/vlm/checkpoints/Pretrained",
                   help="HF CLIP model dir for ours backend when the head checkpoint uses --backbone-kind hf")
    p.add_argument("--open-vlm-repo", default="/home/susanket/open-vlm")
    p.add_argument("--data-root", default="/data/susanket/data/obj-det-aug")
    p.add_argument("--split", default="val")
    p.add_argument("--num-samples", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--min-score", type=float, default=0.05)
    p.add_argument("--iou-thr", type=float, default=0.5)
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


class HFBackend:
    def __init__(self, args, device, cats):
        from transformers import AutoTokenizer, OwlViTForObjectDetection
        self.det = OwlViTForObjectDetection.from_pretrained(args.weights)
        if args.head:
            self.det.load_state_dict(torch.load(args.head, map_location="cpu", weights_only=True)["state"], strict=False)
        self.det = self.det.to(device).eval()
        self.tok = AutoTokenizer.from_pretrained(args.weights)
        self.eos = self.tok.eos_token_id
        self.cats = cats

    @torch.no_grad()
    def forward(self, pv, bank_ids, bank_mask, device):
        B = pv.shape[0]
        N, L = bank_ids.shape[0], bank_ids.shape[1]
        no_ids = torch.zeros(1, L, dtype=bank_ids.dtype, device=device)
        no_ids[0, 0] = self.eos
        no_mask = torch.zeros(1, L, dtype=bank_mask.dtype, device=device)
        no_mask[0, 0] = 1
        ids = torch.cat([bank_ids.to(device), no_ids], dim=0)            # (N+1, L)
        mask = torch.cat([bank_mask.to(device), no_mask], dim=0)
        ids = ids.unsqueeze(0).repeat(B, 1, 1).reshape(B * (N + 1), -1)
        mask = mask.unsqueeze(0).repeat(B, 1, 1).reshape(B * (N + 1), -1)
        mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
        std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)
        out = self.det(input_ids=ids, pixel_values=(pv.to(device) - mean) / std, attention_mask=mask)
        logits = out.logits[:, :, :N].float()      # (B, P, N)
        c = out.pred_boxes.float()                 # (B, P, 4) cxcywh in (0,1)
        x0, y0, x1, y1 = (c[..., 0] - c[..., 2] / 2, c[..., 1] - c[..., 3] / 2,
                          c[..., 0] + c[..., 2] / 2, c[..., 1] + c[..., 3] / 2)
        quads = torch.stack([torch.stack([x0, y0], -1), torch.stack([x0, y1], -1),
                             torch.stack([x1, y1], -1), torch.stack([x1, y0], -1)], dim=-2)  # (B, P, 4, 2)
        return torch.sigmoid(logits), quads


class OursBackend:
    def __init__(self, args, device, cats):
        from transformers import AutoTokenizer
        from src.train.owlvit import OwlViTDetector
        cfg = {}
        if args.head:
            ck = torch.load(args.head, map_location="cpu", weights_only=True)
            cfg = ck.get("config", {}) or {}
        self.image_size = int(cfg.get("image_size", 224))
        if cfg.get("backbone_kind") == "hf":
            from src.train.backbone import load_hf_clip
            clip = load_hf_clip(cfg.get("model_id", args.model_id), freeze=True)
            embed_dim = clip.embed_dim
            tok_name = "openai/clip-vit-large-patch14"
        else:
            from src.train.backbone import load_frozen_clip
            clip = load_frozen_clip(args.ckpt, repo=args.open_vlm_repo, freeze=True)
            embed_dim = int(cfg.get("embed_dim", 512))
            tok_name = "openai/clip-vit-base-patch16"
        self.mine = OwlViTDetector(clip, embed_dim=embed_dim, freeze_clip=True).to(device)
        if args.head:
            self.mine.load_state_dict(ck["state"], strict=False)
        self.mine.eval()
        self.tok = AutoTokenizer.from_pretrained(tok_name)
        self.cats = cats

    @torch.no_grad()
    def forward(self, pv, bank_ids, bank_mask, device):
        B = pv.shape[0]
        N = bank_ids.shape[0]
        # image_features normalizes CLIP stats internally — pass raw [0,1] pv.
        patches = self.mine.image_features(pv.to(device))               # (B, T, D)
        class_feats = F.normalize(self.mine.class_head(patches), dim=-1)
        bank = self.mine.text_features(bank_ids.to(device), bank_mask.to(device))
        all_q = torch.cat([bank, F.normalize(self.mine.no_obj.float(), dim=-1)[None]], dim=0)
        scale = torch.exp(self.mine.logit_scale.clamp(max=6.0))
        logits = scale * (class_feats @ all_q.t()) + self.mine.logit_shift   # (B, T, N+1)
        p3 = self.mine.box_head(patches).reshape(B, patches.shape[1], 3, 2)   # 3 OBB corners
        p4 = p3[..., 0, :] + p3[..., 2, :] - p3[..., 1, :]                    # implied 4th corner (B,T,2)
        quads = torch.cat([p3, p4.unsqueeze(-2)], dim=-2)                    # (B, T, 4, 2)
        return torch.sigmoid(logits[:, :, :N]), quads


def main():
    args = parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    _img_px = 768 if args.backend == "hf" else None
    if args.backend == "ours" and args.head:
        try:
            _cfg = torch.load(args.head, map_location="cpu", weights_only=True).get("config", {}) or {}
            _img_px = int(_cfg.get("image_size", 224))
        except Exception:
            _img_px = 224
    ds = ObjDetAugDataset(args.data_root, split=args.split, image_size=_img_px,
                          max_samples=args.num_samples, seed=args.seed)
    cats = ds.categories
    N = len(cats)
    wrap = (lambda c: QUERY_WRAP.format(c)) if args.backend == "hf" else (lambda c: c)
    bank = [wrap(c) for c in cats]
    print(f"backend={args.backend} | {ds.n} val samples | {N} queries | top-{args.top_k} @ min-score {args.min_score}")
    if args.head:
        print(f"checkpoint: {args.head}")
    else:
        print("no --head: BASE weights (pretrained HF / last.ckpt + fresh heads)")

    backend = HFBackend(args, device, cats) if args.backend == "hf" else OursBackend(args, device, cats)

    def collate(batch):
        images = torch.stack([b["image"] for b in batch])
        e = backend.tok(bank, padding=True, truncation=True,
                        max_length=(76 if args.backend == "hf" else 77), return_tensors="pt")
        return dict(images=images, bank_ids=e["input_ids"], bank_mask=e["attention_mask"],
                    gt_boxes=[b["boxes"] for b in batch],
                    gt_cats=[[cats.index(q) for q in b["queries"]] for b in batch])

    loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers,
                        collate_fn=collate, pin_memory=True)

    cands = [[] for _ in range(N)]
    gt = {c: [] for c in range(N)}
    t0 = time.time()
    n_done = 0
    for batch in loader:
        scores, quads = backend.forward(batch["images"], batch["bank_ids"], batch["bank_mask"], device)
        B = scores.shape[0]
        for i in range(B):
            topk = scores[i].t().topk(args.top_k, dim=1).indices   # (N, k)
            for q in range(N):
                idx = topk[q]
                sc = scores[i, idx, q]
                for j in range(idx.shape[0]):
                    if sc[j].item() < args.min_score:
                        continue
                    cands[q].append((sc[j].item(), i, quads[i, idx[j]].cpu().numpy()))
            for ci, b in zip(batch["gt_cats"][i], batch["gt_boxes"][i]):
                gt[ci].append((i, obb3_to_4(np.asarray(b.tolist())).ravel()))
        n_done += B
        if n_done % (args.batch_size * 4) < args.batch_size:
            print(f"  {n_done}/{ds.n} images | {time.time()-t0:.0f}s", flush=True)

    aps, detail = [], []
    for q in range(N):
        if not gt[q]:
            continue
        gts = np.asarray([g[1] for g in gt[q]])
        n_gt = gts.shape[0]
        if not cands[q]:
            aps.append(0.0)
            detail.append((cats[q], 0.0, 0, n_gt))
            continue
        cands[q].sort(key=lambda t: -t[0])
        used = np.zeros(n_gt, dtype=bool)
        tp_flags = []
        gts4 = gts.reshape(-1, 4, 2)
        for sc, im, box in cands[q]:
            ious = np.array([quad_iou(box, g) for g in gts4])
            hit = -1
            for gi in np.argsort(-ious):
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
    print(f"\n[{args.backend}] mAP@{args.iou_thr:.1f} (11-point, {len(aps)} queries, {ds.n} images) = {mAP:.4f}")
    print("  best 10:")
    for name, ap, tp, ngt in detail[:10]:
        print(f"    {name:<28} AP {ap:.3f}  ({tp}/{ngt} gt matched)")
    print("  worst 10:")
    for name, ap, tp, ngt in detail[-10:]:
        print(f"    {name:<28} AP {ap:.3f}  ({tp}/{ngt} gt matched)")


if __name__ == "__main__":
    main()
