"""Train the OWL-ViT detection heads (class linear probe + box MLP) on the EO mask data.

By default the CLIP ViT-B/32 backbone from the open-vlm ``last.ckpt`` is FROZEN
and only the detection heads are trained from scratch. Pass ``--unfreeze-clip``
for end-to-end fine-tuning (backbone at ``--clip-lr``, heads at ``--lr``).
Instance masks are converted to boxes as targets (see ``data.py``).

Example (2 GPUs available: pick a free one with --gpu):

    python -m src.train.train \
        --ckpt /data/susanket/vlm/reasoning-finetune/lightning_logs/version_0/checkpoints/last.ckpt \
        --parquet-dir /data/susanket/vlm/datav0 \
        --masks-dir /data/susanket/vlm/datav0/masks \
        --out-dir /data/susanket/ovod/runs/owlvit_eo \
        --batch-size 128 --steps 5000 --workers 8 --gpu 2

Multi-GPU (DDP via torchrun; effective batch = --batch-size x #GPUs, data sharded per rank):

    torchrun --nproc_per_node=2 --master_port=29511 -m src.train.train \
        --batch-size 64 --steps 5000 --workers 8 \
        --out-dir /data/susanket/ovod/runs/owlvit_eo

    # restrict to specific GPUs:
    CUDA_VISIBLE_DEVICES=1,2 torchrun --nproc_per_node=2 --master_port=29511 -m src.train.train ...
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

# NOTE: import order matters — the open-vlm model module pins CUDA_VISIBLE_DEVICES
# via setdefault at import time, so the GPU must be chosen BEFORE importing it.


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="/data/susanket/vlm/reasoning-finetune/lightning_logs/version_0/checkpoints/last.ckpt",
                   help="open-vlm Lightning checkpoint (frozen CLIP ViT-B/32 backbone)")
    p.add_argument("--open-vlm-repo", default=os.environ.get("OPEN_VLM_REPO", "/home/susanket/open-vlm"))
    p.add_argument("--parquet-dir", default="/data/susanket/vlm/datav0")
    p.add_argument("--masks-dir", default="/data/susanket/vlm/datav0/masks")
    p.add_argument("--train-blocks", nargs="*", default=None,
                   help="parquet block stems to train on (default: all with a mask dir, minus val)")
    p.add_argument("--val-block", default="block_06", help="block held out of training")
    p.add_argument("--objdet-aug", default=None,
                   help="obj-det-aug dataset root (meta/*.jsonl + images/); if set, train on it instead of the parquet blocks")
    p.add_argument("--epochs", type=float, default=None,
                   help="with --objdet-aug: train N epochs (steps = N * samples / (batch x GPUs))")
    p.add_argument("--max-coverage", type=float, default=0.90,
                   help="drop mask layers covering more than this fraction of the image (1.0 = off; default 0.9)")
    p.add_argument("--no-stoplist", action="store_true",
                   help="keep generic scene-level names (landscape, terrain, ...) as queries")
    p.add_argument("--resume-step", type=int, default=None,
                   help="override the step stored in --resume (for cross-world-size resume, "
                        "e.g. a 2-GPU DDP checkpoint resumed on 1 GPU: map by images seen, "
                        "start_step_ddp * world_size_ddp / world_size_new)")
    p.add_argument("--resume", default=None,
                   help="checkpoint (model-*.pt) to resume from: loads weights, continues the "
                        "step counter, LR schedule, and data position (optimizer is rebuilt fresh)")
    p.add_argument("--out-dir", default="/data/susanket/ovod/runs/owlvit_eo")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--lr", type=float, default=1e-4, help="LR for the detection heads")
    p.add_argument("--unfreeze-clip", action="store_true",
                   help="end-to-end: also fine-tune the CLIP backbone (heads use --lr, backbone uses --clip-lr)")
    p.add_argument("--clip-lr", type=float, default=1e-5, help="backbone LR when --unfreeze-clip")
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu", type=int, default=2, help="single-GPU mode; ignored under torchrun (use CUDA_VISIBLE_DEVICES)")
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--save-every", type=int, default=1000)
    return p.parse_args()


def discover_blocks(args):
    """Parquet files to train on (top-level block_XX.parquet with a mask dir, minus val)."""
    files = sorted(glob.glob(os.path.join(args.parquet_dir, "block_*.parquet")))
    keep = []
    for f in files:
        stem = os.path.splitext(os.path.basename(f))[0]
        if stem == args.val_block:
            continue
        if args.train_blocks and stem not in args.train_blocks:
            continue
        if not os.path.isdir(os.path.join(args.masks_dir, stem)):
            continue  # no masks for this block -> unusable for detection training
        keep.append(f)
    if not keep:
        raise FileNotFoundError("no train blocks found (check --parquet-dir / --masks-dir / --val-block)")
    return keep


def to_device(batch: dict, device: torch.device) -> dict:
    """Move tensors to `device`, including lists of tensors (gt_boxes / gt_qidx)."""
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        elif isinstance(v, list) and v and torch.is_tensor(v[0]):
            out[k] = [x.to(device, non_blocking=True) for x in v]
        else:
            out[k] = v
    return out


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    # --- distributed (torchrun) or single-GPU --------------------------------
    # Under torchrun each rank takes LOCAL_RANK; all ranks must see all
    # (user-selected) GPUs BEFORE the backbone module is imported, because
    # open-vlm's model.py pins CUDA_VISIBLE_DEVICES via setdefault at import.
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1 and "LOCAL_RANK" in os.environ
    if distributed:
        local_rank = int(os.environ["LOCAL_RANK"])
        os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3")
        dist.init_process_group(backend="nccl", device_id=torch.device(f"cuda:{local_rank}"))
        torch.cuda.set_device(local_rank)
    else:
        local_rank, world_size = 0, 1
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    is_main = local_rank == 0

    from transformers import AutoTokenizer
    from src.train.backbone import load_frozen_clip
    from src.train.owlvit import OwlViTDetector, count_trainable
    from src.train.data import EoMaskDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.objdet_aug:
        from src.train.objdet_aug import ObjDetAugDataset
        ds = ObjDetAugDataset(args.objdet_aug, split="train", image_size=224, seed=args.seed)
    else:
        files = discover_blocks(args)
        ds = EoMaskDataset(files, args.masks_dir, image_size=224, seed=args.seed,
                           max_coverage=(args.max_coverage if args.max_coverage < 1.0 else None),
                           exclude_names=() if args.no_stoplist else None)
    ds.rank, ds.world_size = local_rank, world_size   # DDP data sharding (inherited by forked workers)

    if is_main:
        print(f"GPUs         : {world_size} (DDP)" if distributed else f"GPU          : {os.environ.get('CUDA_VISIBLE_DEVICES')}")
        if distributed:
            print(f"note         : --batch-size is PER-GPU; effective batch = {args.batch_size * world_size}")
        if args.objdet_aug:
            print(f"data         : obj-det-aug | {ds.n} train samples | {len(ds.categories)} categories")
            if args.epochs is not None:
                args.steps = int(round(args.epochs * ds.n / (args.batch_size * world_size)))
                print(f"plan         : {args.epochs} epochs -> {args.steps} steps @ batch {args.batch_size} x {world_size} GPU(s)")
            elif args.steps is not None:
                pass
            else:
                args.steps = 5000
                print(f"plan         : no --epochs given; defaulting to {args.steps} steps")
        else:
            print(f"train blocks : {[os.path.basename(f) for f in files]}")
            print(f"val block    : {args.val_block}")
            print(f"filters      : max-coverage={ds.max_coverage if ds.max_coverage is not None else 'off'} | "
                  f"stoplist={'off' if args.no_stoplist else f'{len(ds.exclude_names)} generic names'}")
        print(f"backbone ckpt: {args.ckpt}")

    clip = load_frozen_clip(args.ckpt, repo=args.open_vlm_repo, freeze=not args.unfreeze_clip)
    model = OwlViTDetector(clip, embed_dim=512, freeze_clip=not args.unfreeze_clip).to(device)
    n_train = count_trainable(model)
    n_frozen = sum(p.numel() for p in clip.parameters() if not p.requires_grad)
    n_clip_train = sum(p.numel() for p in clip.parameters() if p.requires_grad)
    if is_main:
        print(f"mode         : {f'END-TO-END (backbone @ lr {args.clip_lr:.0e})' if args.unfreeze_clip else 'frozen backbone, heads only'}")
        print(f"trainable    : {n_train/1e6:.2f}M params (heads" + (f" + CLIP {n_clip_train/1e6:.1f}M" if args.unfreeze_clip else "") + ")")
        print(f"frozen       : {n_frozen/1e6:.1f}M params (CLIP ViT-B/32)" if not args.unfreeze_clip else "")

    tokenizer = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch16")

    def collate(batch):
        images = torch.stack([b["image"] for b in batch])
        bank = sorted({q for b in batch for q in b["queries"]})
        q2i = {q: i for i, q in enumerate(bank)}
        gt_boxes = [b["boxes"] for b in batch]
        gt_qidx = [torch.tensor([q2i[q] for q in b["queries"]], dtype=torch.long) for b in batch]
        enc = tokenizer(bank, padding=True, truncation=True, max_length=77, return_tensors="pt")
        return dict(images=images, gt_boxes=gt_boxes, gt_qidx=gt_qidx,
                    bank_ids=enc["input_ids"], bank_mask=enc["attention_mask"])

    loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers,
                        collate_fn=collate, pin_memory=True)
    model.train()

    head_params, clip_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (clip_params if n.startswith("clip.") else head_params).append(p)
    param_groups = [dict(params=head_params, lr=args.lr)]
    if clip_params:
        param_groups.append(dict(params=clip_params, lr=args.clip_lr))
    opt = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay, betas=(0.9, 0.999))

    if distributed:
        # wrap AFTER building the optimizer (same parameter objects); DDP only
        # syncs grads for requires_grad params, so the frozen backbone is untouched.
        # Every param group (clip image+text towers, class_head, box_head, no_obj,
        # logit_scale/shift) receives a gradient on every batch — obj-det-aug has
        # >=1 box per sample, so the box loss always touches box_head. We therefore
        # do NOT need find_unused_parameters; leaving it True makes DDP derive the
        # reduction order from the (data-dependent) autograd graph, which desyncs
        # the two ranks' NCCL allreduce sequences and deadlocks the first step
        # after a resume. A fixed bucket order is what we want.
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], find_unused_parameters=False)

    def lr_lambda(step):
        if step < args.warmup:
            return (step + 1) / max(1, args.warmup)
        prog = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.min_lr / args.lr + 0.5 * (1 - args.min_lr / args.lr) * (1 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # --- optional resume from a saved checkpoint --------------------------------
    start_step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=True)
        state = ck["state"]
        # DDP wraps the model, but we load into the underlying module.
        base = model.module if distributed else model
        # Warm-start across architectures: `load_state_dict(strict=False)` still
        # raises on a SHAPE mismatch (it only tolerates missing/unexpected keys),
        # so drop checkpoint tensors whose shape differs from the current model
        # (e.g. a 512->6 box projection loaded into a 512->5 head). The shared
        # layers (e.g. the box_head hidden MLPs, backbone, class_head) load as-is.
        cur = base.state_dict()
        skipped = [k for k in state if k not in cur or cur[k].shape != state[k].shape]
        state = {k: v for k, v in state.items() if k not in skipped}
        base.load_state_dict(state, strict=False)
        if is_main and skipped:
            print(f"resume       : warm-start; skipped {len(skipped)} shape-mismatched "
                  f"tensor(s): {skipped}")
        start_step = int(ck.get("step", 0))
        if args.resume_step is not None and args.resume_step != start_step:
            if is_main:
                print(f"resume       : {args.resume} (stored step {start_step}) "
                      f"-> overriding to step {args.resume_step} (cross-world-size mapping)")
            start_step = args.resume_step
        else:
            if is_main:
                print(f"resume       : {args.resume} (step {start_step}/{args.steps})")
            cfg = ck.get("config", {})
            if cfg.get("unfreeze_clip") is not None and bool(cfg["unfreeze_clip"]) != args.unfreeze_clip:
                print(f"warning      : checkpoint unfreeze_clip={cfg['unfreeze_clip']} != current {args.unfreeze_clip}")
            if args.steps <= start_step:
                raise SystemExit(f"checkpoint is at step {start_step}; nothing left to do (args.steps={args.steps})")
        # Fast-forward the LR schedule to the saved step (pure function of step, no state).
        for _ in range(start_step):
            sched.step()
        if is_main:
            print(f"resume       : LR fast-forwarded to step {start_step} -> head lr {opt.param_groups[0]['lr']:.2e}")

    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "train.jsonl")

    it = iter(loader)
    if start_step:
        # Replay the exact data consumption of the interrupted run (same next()/
        # StopIteration logic as the main loop below) so the shuffle position is
        # identical. ~start_step batches of loading, a couple of minutes at most.
        t_skip = time.time()
        for _ in range(start_step):
            try:
                next(it)
            except StopIteration:
                ds.epoch += 1
                it = iter(loader)
                next(it)
        if is_main:
            print(f"resume       : data replayed to epoch {ds.epoch} "
                  f"({start_step} batches in {time.time()-t_skip:.0f}s)", flush=True)
        # Both ranks must reach the same point before the first training step.
        # Replay is ~start_step single-threaded next() calls, so a small CPU
        # skew lets one rank enter the first backward (NCCL allreduce) while the
        # other is still replaying — the allreduce then has no partner and the
        # group deadlocks. A barrier removes the skew.
        if distributed:
            print(f"[rank {local_rank}] replay done, waiting at barrier", flush=True)
            dist.barrier()
            print(f"[rank {local_rank}] barrier passed, entering training loop", flush=True)
    t0 = time.time()
    n_samples = 0
    for step in range(start_step + 1, args.steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            ds.epoch += 1
            it = iter(loader)
            batch = next(it)

        batch = to_device(batch, device)
        if distributed and step == start_step + 1:
            g_per_img = [int(b.shape[0]) for b in batch["gt_boxes"]]
            print(f"[rank {local_rank}] step {step} pre-forward: n_img={len(g_per_img)} "
                  f"total_gt={sum(g_per_img)} G[:8]={g_per_img[:8]}", flush=True)
        opt.zero_grad(set_to_none=True)
        loss, stats = model(batch["images"], batch["gt_boxes"], batch["gt_qidx"],
                            batch["bank_ids"], batch["bank_mask"])
        if distributed and step == start_step + 1:
            print(f"[rank {local_rank}] step {step} post-forward: loss={stats['loss']:.4f} "
                  f"matched={stats['matched']}", flush=True)
        loss.backward()
        if distributed and step == start_step + 1:
            print(f"[rank {local_rank}] step {step} post-backward: OK", flush=True)
            base = model.module if distributed else model
            unused = [n for n, p in base.named_parameters()
                      if p.requires_grad and p.grad is None]
            if unused:
                print(f"[rank {local_rank}] step {step} UNUSED ({len(unused)}): "
                      f"{unused[:12]}{' ...' if len(unused) > 12 else ''}", flush=True)
            else:
                print(f"[rank {local_rank}] step {step} all params used", flush=True)
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(head_params + clip_params, args.grad_clip)
        opt.step()
        sched.step()
        n_samples += batch["images"].shape[0]

        if is_main and (step % args.log_every == 0 or step == 1):
            sps = n_samples / max(1e-9, time.time() - t0)
            head_lr = opt.param_groups[0]["lr"]
            clip_lr_now = opt.param_groups[1]["lr"] if len(opt.param_groups) > 1 else None
            msg = (f"step {step:>6}/{args.steps} | loss {stats['loss']:.4f} "
                   f"(cls {stats['cls']:.4f}, box {stats['box']:.4f}) | "
                   f"matched {stats['matched']}/{batch['images'].shape[0]*49} "
                   f"meanIoU {stats['mean_match_iou']:.3f} | lr {head_lr:.2e}"
                   + (f", clip {clip_lr_now:.2e}" if clip_lr_now is not None else "")
                   + f" | {sps:.1f} img/s")
            print(msg, flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps(dict(step=step, **stats, lr=head_lr,
                                        clip_lr=clip_lr_now,
                                        samples=n_samples, msg=msg)) + "\n")

        if is_main and ((args.save_every and step % args.save_every == 0) or step == args.steps):
            if args.unfreeze_clip:
                # full model: fine-tuned backbone + heads (eval.py loads it with strict=False)
                state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                name = f"model-{step}.pt"
                last = "model-last.pt"
            else:
                # heads only (backbone stays last.ckpt)
                state = {k: v.detach().cpu() for k, v in model.state_dict().items()
                         if k.startswith(("class_head", "box_head", "no_obj", "logit_scale", "logit_shift"))}
                name = f"heads-{step}.pt"
                last = "heads-last.pt"
            ck = dict(state=state, step=step, stats=stats,
                      config=dict(ckpt=args.ckpt, open_vlm_repo=args.open_vlm_repo,
                                  data=args.objdet_aug or "datav0",
                                  batch_size=args.batch_size, lr=args.lr,
                                  unfreeze_clip=bool(args.unfreeze_clip), clip_lr=args.clip_lr,
                                  seed=args.seed, image_size=224, embed_dim=512))
            torch.save(ck, os.path.join(args.out_dir, name))
            torch.save(ck, os.path.join(args.out_dir, last))
            print(f"saved checkpoint -> {os.path.join(args.out_dir, name)}", flush=True)

    if distributed:
        dist.barrier()
        dist.destroy_process_group()
    if is_main:
        print(f"done. {n_samples} images in {time.time()-t0:.0f}s | checkpoints in {args.out_dir}")


if __name__ == "__main__":
    main()
