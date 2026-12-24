"""Visual sanity: overlay GT OBBs (white) + top predictions (colored) on val images.

Picks val images that contain TILTED ground-truth objects (the interesting case
for the new 3-corner head), runs the model, and saves a PNG per image.

    CUDA_VISIBLE_DEVICES=2 python visual_check_obb.py \
        --head /data/susanket/ovod/runs/owlvit_obb_scratch/model-5000.pt --num 6
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

import sys
sys.path.insert(0, "/home/susanket/ovod")

ROOT = "/data/susanket/data/obj-det-aug"
CKPT = "/data/susanket/vlm/reasoning-finetune/lightning_logs/version_0/checkpoints/last.ckpt"
REPO = "/home/susanket/open-vlm"
PALETTE = [(255, 80, 80), (80, 200, 80), (80, 120, 255), (255, 200, 40),
           (220, 80, 220), (80, 220, 220), (255, 140, 40)]


def is_tilted3(b, eps=1e-5):
    b = np.asarray(b, float)
    e1, e2 = b[1] - b[0], b[2] - b[1]
    return abs(float(e1[0] * e2[1] - e1[1] * e2[0])) > eps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--head", default=None, help="model-*.pt checkpoint; default = fresh heads")
    p.add_argument("--num", type=int, default=6, help="how many tilted images to render")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--min-score", type=float, default=0.02)
    p.add_argument("--out", default="/tmp/opencode/obb_visual")
    a = p.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")
    torch.manual_seed(0)
    device = torch.device("cuda")
    os.makedirs(a.out, exist_ok=True)

    from transformers import AutoTokenizer
    from src.train.backbone import load_frozen_clip
    from ovod.src.train.model import OwlViTDetector
    from src.train.objdet_aug import ObjDetAugDataset
    from ovod.src.train.loss import obb3_to_4

    ds = ObjDetAugDataset(ROOT, split="val", image_size=224, seed=0)
    cats = ds.categories
    N = len(cats)
    tok = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch16")

    clip = load_frozen_clip(CKPT, repo=REPO, freeze=True)
    model = OwlViTDetector(clip, embed_dim=512, freeze_clip=True).to(device)
    if a.head:
        ck = torch.load(a.head, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["state"], strict=False)
        print(f"loaded heads from {a.head}")
    model.eval()
    bank = cats
    enc = tok(bank, padding=True, truncation=True, max_length=77, return_tensors="pt")
    bid, bmask = enc["input_ids"].to(device), enc["attention_mask"].to(device)

    # collect tilted-GT samples
    tilted = []
    for s in ds:
        if any(is_tilted3(b) for b in s["boxes"]):
            tilted.append(s)
        if len(tilted) >= a.num:
            break
    print(f"rendering {len(tilted)} tilted-GT images (top-{a.top_k} @ min-score {a.min_score})")

    with torch.no_grad():
        for k, s in enumerate(tilted):
            img = s["image"].unsqueeze(0).to(device)
            mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
            patches = model.image_features((img - mean) / std)
            cf = F.normalize(model.class_head(patches), dim=-1)
            q = model.text_features(bid, bmask)
            all_q = torch.cat([q, F.normalize(model.no_obj.float(), dim=-1)[None]], dim=0)
            scale = torch.exp(model.logit_scale.clamp(max=6.0))
            logits = scale * (cf[0] @ all_q.t()) + model.logit_shift          # (T, N+1)
            boxes3 = model.box_head(patches[0]).reshape(-1, 3, 2)            # (T, 3, 2)

            canvas = (img[0].cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
            draw = ImageDraw.Draw(Image.fromarray(canvas))
            W = canvas.shape[1]
            # GT OBBs (white)
            for b in s["boxes"]:
                p4 = (obb3_to_4(np.asarray(b, float)) * np.array([W, W])).astype(int)
                draw.polygon([tuple(x) for x in p4], outline=(255, 255, 255), width=2)
                draw.text((int(p4[0][0]) + 2, max(0, int(p4[0][1]) - 11)), "GT", fill=(255, 255, 255))
            # top predictions per query (colored)
            for qi in range(N):
                sc = logits[:, qi]
                order = torch.argsort(sc, descending=True)[: a.top_k]
                for j, tk in enumerate(order):
                    if sc[tk].item() < a.min_score:
                        break
                    p3 = boxes3[tk].cpu().numpy()
                    p4 = (obb3_to_4(p3) * np.array([W, W])).astype(int)
                    col = PALETTE[qi % len(PALETTE)]
                    draw.polygon([tuple(x) for x in p4], outline=col, width=3)
                    draw.text((int(p4[0][0]) + 2, int(p4[1][1]) + 1),
                              f"{cats[qi][:14]} {sc[tk].item():.2f}", fill=col)
            out = os.path.join(a.out, f"tilt-{k:02d}-{s['img_name']}")
            Image.fromarray(canvas).save(out)
            ntilt = sum(is_tilted3(b) for b in s["boxes"])
            print(f"  saved {out}  ({len(s['boxes'])} GT, {ntilt} tilted)")
    print(f"done -> {a.out}")


if __name__ == "__main__":
    main()
