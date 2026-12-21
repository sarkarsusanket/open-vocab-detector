"""Model A — fine-tune the PRETRAINED HF OWL-ViT (google/owlvit-base-patch32) on
the obj-det-aug dataset (DIOR / DIOR-R / FAIR1M v1+v2 / xView 256x256 crops,
upscaled to the model's native 768x768).

The whole model is fine-tuned (vision tower + text tower + both heads):
  * detection heads  (``class_head``, ``box_head``, ``layer_norm``) @ --lr
  * backbone         (``owlvit.*``)                                @ --clip-lr

Training objective — the same DETR-style scheme as ``src/train/owlvit.py``,
transplanted onto the HF architecture:

  * per-batch query bank of the distinct category names, wrapped the way the
    pretrained model was used ("a photo of a {name}"), plus a NO-OBJECT column:
    a fixed EOS-token sequence whose text embedding (from the model's own,
    fine-tuned text tower) plays the role of our learnable ``no_obj`` vector.
    The class head treats it as just one more query, so every patch token gets
    a supervised label (its query, or no-object) — this is what suppresses
    background.
  * per image: Hungarian matching between the 576 patch tokens and the GT
    boxes, cost = L1 + (1-GIoU) - class logit for the GT query (DETR-style).
  * loss = CE over [bank..., no-object] for every patch token
         + 5 * (L1 + (1-GIoU)) on the matched pairs only.

Notes:
  * ``pred_boxes`` are already sigmoided cxcywh in (0,1); ``logits`` are raw
    (the inference path scores them with ``sigmoid``), so CE is consistent.
  * bf16 autocast, AdamW with warmup + cosine decay, grad clipping.

Single GPU (one model per GPU; Model B runs in parallel on the other):

    python -m src.train.train_hfowl \\
        --data-root /data/susanket/data/obj-det-aug \\
        --epochs 5 --batch-size 64 --workers 8 --gpu 1 \\
        --out-dir /data/susanket/ovod/runs/owlvit_hf_finetune
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader

from src.train.owlvit import box_cost_matrix, box_cost_rows, giou_rows  # shared box math
from src.train.objdet_aug import ObjDetAugDataset

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)  # == the model's preprocessor
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
QUERY_WRAP = "a photo of a {}"  # how the pretrained model is prompted


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default="/data/susanket/ovod/owlvit-base-patch32",
                   help="local HF weights dir for google/owlvit-base-patch32")
    p.add_argument("--data-root", default="/data/susanket/data/obj-det-aug")
    p.add_argument("--split", default="train")
    p.add_argument("--epochs", type=float, default=5.0,
                   help="epochs over the split (steps are derived; --steps overrides)")
    p.add_argument("--steps", type=int, default=None, help="explicit step count (overrides --epochs)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4, help="LR for the detection heads")
    p.add_argument("--clip-lr", type=float, default=1e-5, help="LR for the fine-tuned backbone")
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--box-weight", type=float, default=5.0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--out-dir", default="/data/susanket/ovod/runs/owlvit_hf_finetune")
    return p.parse_args()


class HFOWLDetector(nn.Module):
    """Wraps ``OwlViTForObjectDetection`` with the training loss.

    DDP-safe: every iteration goes through ``nn.Module.forward`` (here), which
    calls the HF model's own ``forward``.
    """

    def __init__(self, det: nn.Module, eos_token_id: int):
        super().__init__()
        self.det = det
        self.eos_token_id = int(eos_token_id)

    @staticmethod
    def _prep(images: torch.Tensor) -> torch.Tensor:
        """(B,3,H,W) in [0,1] -> CLIP-normalised (matches the HF preprocessor)."""
        mean = torch.tensor(CLIP_MEAN, device=images.device, dtype=images.dtype).view(1, 3, 1, 1)
        std = torch.tensor(CLIP_STD, device=images.device, dtype=images.dtype).view(1, 3, 1, 1)
        return (images - mean) / std

    def forward(
        self,
        images: torch.Tensor,
        bank_ids: torch.Tensor,
        bank_mask: torch.Tensor,
        gt_boxes,
        gt_qidx,
        box_weight: float = 5.0,
    ):
        """One training step.

        images     : (B, 3, 768, 768) in [0, 1]
        bank_ids   : (Q, L) tokenised wrapped queries of the batch (no no-object yet)
        bank_mask  : (Q, L)
        gt_boxes[i]  : (G_i, 4) cxcywh normalised
        gt_qidx[i]   : (G_i,) index (into the bank) of each gt box's category
        """
        B = images.shape[0]
        Q, L = bank_ids.shape

        # no-object query = a single EOS token; the (fine-tuned) text tower gives
        # it its embedding, so it is a learnable "padding" word like our no_obj vector
        no_ids = torch.zeros(1, L, dtype=bank_ids.dtype, device=bank_ids.device)
        no_ids[0, 0] = self.eos_token_id
        no_mask = torch.zeros(1, L, dtype=bank_mask.dtype, device=bank_mask.device)
        no_mask[0, 0] = 1
        ids = torch.cat([bank_ids, no_ids], dim=0)                # (Q+1, L)
        mask = torch.cat([bank_mask, no_mask], dim=0)
        # HF expects (batch_size * num_queries, L), image-major
        ids = ids.unsqueeze(0).expand(B, -1, -1).reshape(B * (Q + 1), L)
        mask = mask.unsqueeze(0).expand(B, -1, -1).reshape(B * (Q + 1), L)

        out = self.det(input_ids=ids, pixel_values=self._prep(images), attention_mask=mask)
        logits = out.logits.float()          # (B, P, Q+1) raw logits
        boxes = out.pred_boxes.float()       # (B, P, 4) sigmoid cxcywh in (0,1)
        P = logits.shape[1]
        no_idx = Q
        dev = images.device

        total_ce, total_box, n_matched = torch.zeros((), device=dev), torch.zeros((), device=dev), 0
        match_iou = []
        for i in range(B):
            pb = boxes[i]                    # (P, 4)
            G = gt_boxes[i].shape[0]
            if G == 0:
                total_ce = total_ce + F.cross_entropy(
                    logits[i], torch.full((P,), no_idx, dtype=torch.long, device=dev))
                continue
            gt_b, gt_q = gt_boxes[i], gt_qidx[i]
            # DETR-style matching cost: box terms minus the class logit for the gt query
            cost = box_cost_matrix(pb, gt_b) - logits[i, :, gt_q]      # (P, G)
            rows, cols = linear_sum_assignment(cost.detach().cpu().numpy())
            rows_t, cols_t = torch.as_tensor(rows, device=dev), torch.as_tensor(cols, device=dev)

            ce_target = torch.full((P,), no_idx, dtype=torch.long, device=dev)
            ce_target[rows_t] = gt_q[cols_t]
            total_ce = total_ce + F.cross_entropy(logits[i], ce_target)

            total_box = total_box + box_cost_rows(pb[rows_t], gt_b[cols_t]).mean()
            n_matched += int(rows_t.numel())
            with torch.no_grad():
                match_iou.append(float(giou_rows(pb[rows_t], gt_b[cols_t]).mean()))

        loss = total_ce / B + box_weight * total_box / B
        stats = dict(
            loss=float(loss.detach()),
            cls=float(total_ce.detach() / B),
            box=float(total_box.detach() / B) if n_matched else 0.0,
            matched=n_matched,
            mean_match_iou=sum(match_iou) / len(match_iou) if match_iou else 0.0,
        )
        return loss, stats


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from transformers import AutoTokenizer, OwlViTForObjectDetection

    print(f"GPU          : {os.environ.get('CUDA_VISIBLE_DEVICES')}")
    print(f"weights      : {args.weights}")
    print(f"data         : {args.data_root} (split={args.split})")

    det = OwlViTForObjectDetection.from_pretrained(args.weights)
    tok = AutoTokenizer.from_pretrained(args.weights)
    eos_id = tok.eos_token_id
    print(f"eos token    : {eos_id} (used as the no-object query)")

    model = HFOWLDetector(det, eos_token_id=eos_id).to(device)
    n_head = sum(p.numel() for n, p in model.named_parameters()
                 if n.split(".")[1] in ("class_head", "box_head", "layer_norm"))
    n_back = sum(p.numel() for p in model.parameters()) - n_head
    print(f"trainable    : {n_head/1e6:.2f}M heads @ {args.lr:.0e} | "
          f"{n_back/1e6:.1f}M backbone @ {args.clip_lr:.0e}")

    ds = ObjDetAugDataset(args.data_root, split=args.split, image_size=768, seed=args.seed)
    steps = args.steps if args.steps is not None else int(round(args.epochs * ds.n / args.batch_size))
    if args.steps is not None:
        print(f"train samples: {ds.n} | categories: {len(ds.categories)} | steps: {steps} (explicit) @ batch {args.batch_size}")
    else:
        print(f"train samples: {ds.n} | categories: {len(ds.categories)} | "
              f"steps: {steps} ({args.epochs} epochs @ batch {args.batch_size})")

    def collate(batch):
        images = torch.stack([b["image"] for b in batch])
        bank = sorted({q for b in batch for q in b["queries"]})
        q2i = {q: i for i, q in enumerate(bank)}
        gt_boxes = [b["boxes"] for b in batch]
        gt_qidx = [torch.tensor([q2i[q] for q in b["queries"]], dtype=torch.long) for b in batch]
        enc = tok([QUERY_WRAP.format(q) for q in bank], padding=True, truncation=True,
                  max_length=76, return_tensors="pt")
        return dict(images=images, gt_boxes=gt_boxes, gt_qidx=gt_qidx,
                    bank_ids=enc["input_ids"], bank_mask=enc["attention_mask"])

    loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers,
                        collate_fn=collate, pin_memory=True)
    model.train()

    head_params, back_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (back_params if n.split(".")[1] == "owlvit" else head_params).append(p)
    opt = torch.optim.AdamW(
        [dict(params=head_params, lr=args.lr), dict(params=back_params, lr=args.clip_lr)],
        weight_decay=args.weight_decay, betas=(0.9, 0.999))

    def lr_lambda(step):
        if step < args.warmup:
            return (step + 1) / max(1, args.warmup)
        prog = (step - args.warmup) / max(1, steps - args.warmup)
        return args.min_lr / args.lr + 0.5 * (1 - args.min_lr / args.lr) * (1 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "train.jsonl")

    def to_device(batch):
        out = {}
        for k, v in batch.items():
            if torch.is_tensor(v):
                out[k] = v.to(device, non_blocking=True)
            elif isinstance(v, list) and v and torch.is_tensor(v[0]):
                out[k] = [x.to(device, non_blocking=True) for x in v]
            else:
                out[k] = v
        return out

    it = iter(loader)
    t0 = time.time()
    n_samples = 0
    for step in range(1, steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            ds.epoch += 1
            it = iter(loader)
            batch = next(it)

        batch = to_device(batch)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, stats = model(batch["images"], batch["bank_ids"], batch["bank_mask"],
                                batch["gt_boxes"], batch["gt_qidx"], box_weight=args.box_weight)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(head_params + back_params, args.grad_clip)
        opt.step()
        sched.step()
        n_samples += batch["images"].shape[0]

        if step % args.log_every == 0 or step == 1:
            sps = n_samples / max(1e-9, time.time() - t0)
            eta_h = (steps - step) / max(1e-9, sps) / 3600
            msg = (f"step {step:>6}/{steps} | loss {stats['loss']:.4f} "
                   f"(cls {stats['cls']:.4f}, box {stats['box']:.4f}) | "
                   f"matched {stats['matched']}/{batch['images'].shape[0]*576} "
                   f"meanIoU {stats['mean_match_iou']:.3f} | "
                   f"lr {opt.param_groups[0]['lr']:.2e}/{opt.param_groups[1]['lr']:.2e} | "
                   f"{sps:.1f} img/s | ETA {eta_h:.1f}h")
            print(msg, flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps(dict(step=step, **stats,
                                        lr_head=opt.param_groups[0]["lr"],
                                        lr_back=opt.param_groups[1]["lr"],
                                        samples=n_samples, msg=msg)) + "\n")

        if (args.save_every and step % args.save_every == 0) or step == steps:
            state = {k: v.detach().cpu() for k, v in model.det.state_dict().items()}
            ck = dict(state=state, step=step, stats=stats,
                      config=dict(weights=args.weights, data_root=args.data_root,
                                  split=args.split, epochs=args.epochs, steps=steps,
                                  batch_size=args.batch_size, lr=args.lr, clip_lr=args.clip_lr,
                                  image_size=768, seed=args.seed))
            torch.save(ck, os.path.join(args.out_dir, f"hfowl-{step}.pt"))
            torch.save(ck, os.path.join(args.out_dir, "hfowl-last.pt"))
            print(f"saved checkpoint -> {os.path.join(args.out_dir, f'hfowl-{step}.pt')}", flush=True)

    print(f"done. {n_samples} images in {time.time()-t0:.0f}s | checkpoints in {args.out_dir}")


if __name__ == "__main__":
    main()
