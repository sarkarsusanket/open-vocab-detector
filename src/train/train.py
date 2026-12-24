"""Train the segmenter.  Single GPU:  python train.py --model-id DIR --train-manifest t.jsonl ...
Multi GPU:  torchrun --nproc_per_node=4 train.py ...   (--batch-size is per GPU)"""
import argparse
import contextlib
import json
import math
import os
import random
import signal
import time
from datetime import timedelta
from glob import glob

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader

try:
    from .data import KeywordMaskDataset, clean, collate
    from .loss import compute_loss
    from .model import OVSegmenter, TextCache, predict
except ImportError:
    from data import KeywordMaskDataset, clean, collate
    from loss import compute_loss
    from model import OVSegmenter, TextCache, predict


def parse_args(argv=None):
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    a = p.add_argument
    a("--model-id", required=True, help="Hugging Face CLIP ViT-L/14 directory (or hub id)")
    a("--out-dir", required=True)
    for split in ("train", "val"):
        a(f"--{split}-manifest")
        a(f"--{split}-parquet", nargs="+", help="parquet files or globs")
    a("--masks-dir", help="mask root for parquet input")
    a("--holdout", help="text file of keywords never trained on (reported as unseen)")
    a("--vocab", help="text file of extra keywords to draw negatives from")
    a("--split-instances", action="store_true", help="connected components -> instances")
    a("--template", default="a satellite image of {}")
    a("--layers", type=int, nargs="+", default=[6, 12, 18, 24])
    a("--dim", type=int, default=256)
    a("--image-size", type=int, default=448)
    a("--mask-size", type=int, default=112)
    a("--unfreeze-backbone", action="store_true")
    a("--unfreeze-text", action="store_true", help="train the text tower too (disables TextCache)")
    a("--conv-stem", action="store_true", help="high-res conv stem on RGB, added into the pixel field")
    a("--steps", type=int, default=40000)
    a("--warmup", type=int, default=1000)
    a("--batch-size", type=int, default=8)
    a("--accum", type=int, default=1)
    a("--lr", type=float, default=1e-4)
    a("--backbone-lr", type=float, default=2e-6)
    a("--weight-decay", type=float, default=0.05)
    a("--clip-grad", type=float, default=1.0)
    a("--num-neg", type=int, default=100)
    a("--max-instances", type=int, default=100)
    a("--workers", type=int, default=4)
    a("--amp", choices=["auto", "bf16", "fp16", "none"], default="auto")
    a("--log-every", type=int, default=20)
    a("--val-every", type=int, default=1000)
    a("--val-samples", type=int, default=500)
    a("--save-every", type=int, default=500)
    a("--resume", help="checkpoint, e.g. out/last.pt")
    a("--warm-start", help="load only model weights from this checkpoint (fresh optimizer/schedule); "
                           "use to fine-tune a frozen-backbone run with the backbone/text unfrozen")
    a("--seed", type=int, default=0)
    args = p.parse_args(argv)
    if args.steps < 1 or args.accum < 1 or args.batch_size < 1:
        p.error("steps, accum and batch-size must be positive")
    return args


def read_words(path):
    if not path:
        return []
    with open(path) as f:
        return [clean(l) for l in f if l.strip()]


def expand(patterns):
    if not patterns:
        return None
    files = sorted({f for pat in patterns for f in glob(pat)})
    if not files:
        raise FileNotFoundError(f"no files match {patterns}")
    return files


def build_model(cfg):
    from transformers import CLIPModel
    clip = CLIPModel.from_pretrained(cfg["model_id"])
    return OVSegmenter(clip, cfg["layers"], cfg["dim"], cfg["mask_size"], not cfg["unfreeze_backbone"],
                       conv_stem=cfg.get("conv_stem", False), unfreeze_text=cfg.get("unfreeze_text", False))


def build_tokenizer(model_id):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_id)


def trainable_state(model):
    return {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}


def load_trainable(model, state):
    """Name-based copy: load every checkpointed tensor the model also has trainable.
    Params present in one but not the other are left at their init (e.g. a new conv stem,
    or text params from a checkpoint trained with --unfreeze-text loaded into a frozen model)."""
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    all_names = {n for n, _ in model.named_parameters()}
    missing_in_ckpt = set(params) - set(state)
    extra_in_ckpt = set(state) - set(params)
    structural = {n for n in extra_in_ckpt if n not in all_names}
    if structural:
        raise RuntimeError(f"checkpoint has {len(structural)} params the model doesn't contain, "
                           f"e.g. {sorted(structural)[:5]}")
    if extra_in_ckpt:  # e.g. text params from an --unfreeze-text run loaded into a frozen model
        print(f"[load_trainable] ignoring {len(extra_in_ckpt)} checkpoint params that are frozen "
              f"in this model, e.g. {sorted(extra_in_ckpt)[:5]}", flush=True)
    if missing_in_ckpt:
        print(f"[load_trainable] {len(missing_in_ckpt)} model params not in checkpoint, "
              f"kept at init, e.g. {sorted(missing_in_ckpt)[:5]}", flush=True)
    with torch.no_grad():
        for n, p in params.items():
            if n in state:
                p.copy_(state[n])


def atomic_save(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


MAX_DET_PER_QUERY = 300        # cap detections considered per query during val (see evaluate)


@torch.no_grad()
def evaluate(model, loader, text, pool, holdout, device, autocast, max_samples, seed=0):
    """Mask AP50. Each image is queried with its own keywords plus sampled absent ones."""
    model.eval()
    rng = random.Random(seed)
    dets, npos, seen_images = {}, {}, 0
    for batch in loader:
        with autocast():
            out = model(batch["image"].to(device))
        for i, (gt, words, present) in enumerate(zip(batch["masks"], batch["keywords"], batch["present"])):
            if seen_images >= max_samples:
                break
            seen_images += 1
            negatives = sorted(set(pool) - set(present))
            queries = sorted(set(words)) + rng.sample(negatives, min(30, len(negatives)))
            masks, scores, cls = predict(out, i, text(queries), score_thresh=0.01)
            masks, gt = masks.cpu().flatten(1).float(), (gt > 0.5).flatten(1).float()
            for k, word in enumerate(queries):
                gidx = [j for j, w in enumerate(words) if w == word and gt[j].any()]
                npos[word] = npos.get(word, 0) + len(gidx)
                used = set()
                # cap + vectorize: as the model gets confident, predict() returns many more
                # masks at score_thresh=0.01; the old per-(det, gt) full-mask product made
                # val O(dets*gt) and hung at 175k. One matmul per query + a top-N cap keeps
                # it bounded (AP50 semantics unchanged for IoU>=0.5 matches).
                idx = (cls.cpu() == k).nonzero().flatten()[:MAX_DET_PER_QUERY]
                iou_rows = []
                if idx.numel() and gidx:
                    gj = torch.tensor(gidx)
                    inter = masks[idx] @ gt[gj].t()                       # (d, g)
                    iou = inter / (masks[idx].sum(1)[:, None] + gt[gj].sum(1)[None, :]
                                   - inter).clamp(min=1)
                    iou_rows = iou.tolist()
                for a, d in enumerate(idx.tolist()):
                    best, match = 0.5, None
                    if iou_rows:
                        row = iou_rows[a]
                        for jj, j in enumerate(gidx):
                            if j not in used and row[jj] >= best:
                                best, match = row[jj], j
                    if match is not None:
                        used.add(match)
                    dets.setdefault(word, []).append((float(scores[d]), match is not None))
        if seen_images >= max_samples:
            break
    ap = {}
    for word, n in npos.items():
        if not n:
            continue
        hits = torch.tensor([t for _, t in sorted(dets.get(word, []), reverse=True)], dtype=torch.float64)
        if not len(hits):
            ap[word] = 0.0
            continue
        tp = hits.cumsum(0)
        precision = tp / torch.arange(1, len(hits) + 1)
        precision = precision.flip(0).cummax(0).values.flip(0)
        ap[word] = float((precision * hits).sum() / n)
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    return dict(ap50=mean(list(ap.values())),
                ap50_seen=mean([v for w, v in ap.items() if w not in holdout]),
                ap50_unseen=mean([v for w, v in ap.items() if w in holdout]),
                images=seen_images, classes=len(ap))


def main(argv=None):
    args = parse_args(argv)
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    cuda = torch.cuda.is_available()
    device = torch.device(f"cuda:{local}" if cuda else "cpu")
    if cuda:
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(hours=2))
    main_rank = rank == 0
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed)  # identical weight init on all ranks
    os.makedirs(args.out_dir, exist_ok=True)

    def all_reduce(value, op=dist.ReduceOp.SUM):
        if world == 1:
            return float(value)
        t = torch.tensor(float(value), device=device)
        dist.all_reduce(t, op=op)
        return t.item()

    ckpt = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    cfg = {k: getattr(args, k) for k in
           ("model_id", "layers", "dim", "image_size", "mask_size", "unfreeze_backbone",
            "unfreeze_text", "conv_stem", "template")}
    if ckpt:
        changed = {k for k in cfg if k != "model_id" and cfg[k] != ckpt["config"].get(k)}
        if changed:
            # allowed for warm starts (e.g. night ckpt -> unfrozen run); load_trainable still
            # raises on real structural mismatches
            print(f"[resume] config differs from checkpoint in {sorted(changed)} (warm start?)", flush=True)

    holdout = set(read_words(args.holdout))
    model = build_model(cfg).to(device)
    if ckpt:
        load_trainable(model, ckpt["model"])
    if args.warm_start:
        wckpt = torch.load(args.warm_start, map_location="cpu", weights_only=True)
        load_trainable(model, wckpt["model"])
        del wckpt
    text = TextCache(model, build_tokenizer(args.model_id), args.template, device,
                     cache=not args.unfreeze_text)

    start = ckpt["step"] if ckpt else 0
    common = dict(masks_dir=args.masks_dir, image_size=args.image_size, mask_size=args.mask_size,
                  max_instances=args.max_instances, split_instances=args.split_instances)
    train_set = KeywordMaskDataset(args.train_manifest, expand(args.train_parquet), rank=rank,
                                   world=world, seed=args.seed + start, exclude=holdout, **common)
    loader = DataLoader(train_set, args.batch_size, num_workers=args.workers, collate_fn=collate,
                        pin_memory=cuda, persistent_workers=args.workers > 0)
    val_loader = None
    if args.val_manifest or args.val_parquet:
        if args.val_parquet and set(expand(args.val_parquet)) & set(expand(args.train_parquet) or []):
            raise ValueError("train and val parquet files overlap")
        val_set = KeywordMaskDataset(args.val_manifest, expand(args.val_parquet), train=False, **common)
        val_loader = DataLoader(val_set, args.batch_size, num_workers=min(args.workers, 2),
                                collate_fn=collate)

    head, head_nd, back, back_nd = [], [], [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            lists = (back, back_nd) if n.startswith("clip.") else (head, head_nd)
            lists[p.ndim < 2].append(p)
    groups = [dict(params=ps, lr=lr, weight_decay=wd) for ps, lr, wd in (
        (head, args.lr, args.weight_decay), (head_nd, args.lr, 0.0),
        (back, args.backbone_lr, args.weight_decay), (back_nd, args.backbone_lr, 0.0)) if ps]
    params = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW(groups)

    def lr_at(step):
        if step < args.warmup:
            return (step + 1) / args.warmup
        t = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * t))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    amp = args.amp
    if amp == "auto":
        amp = "none" if not cuda else ("bf16" if torch.cuda.is_bf16_supported() else "fp16")
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and amp == "fp16")

    def autocast():
        if amp == "none":
            return contextlib.nullcontext()
        return torch.autocast(device.type, dtype=torch.bfloat16 if amp == "bf16" else torch.float16)

    bank = dict.fromkeys(read_words(args.vocab))
    best = -1.0
    if ckpt:
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        bank.update(dict.fromkeys(ckpt["bank"]))
        best = ckpt["best"]
    for w in holdout:
        bank.pop(w, None)

    net = model
    if world > 1:
        net = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local] if cuda else None)

    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))

    def save(step, name="last.pt"):
        if main_rank:
            atomic_save(dict(model=trainable_state(model), optimizer=opt.state_dict(),
                             scheduler=sched.state_dict(), scaler=scaler.state_dict(), step=step,
                             config=cfg, bank=list(bank), best=best),
                        os.path.join(args.out_dir, name))

    def log(record):
        if main_rank:
            print(json.dumps(record), flush=True)
            with open(os.path.join(args.out_dir, "log.jsonl"), "a") as f:
                f.write(json.dumps(record) + "\n")

    batches = iter(loader)
    neg_rng = random.Random(args.seed + 17 * rank + start)
    skipped, t0 = 0, time.time()
    model.train()
    for step in range(start, args.steps):
        opt.zero_grad(set_to_none=True)
        totals = {}
        for micro in range(args.accum):
            batch = next(batches)
            positives = list(dict.fromkeys(w for ws in batch["keywords"] for w in ws))
            pool = [w for w in bank if w not in set(positives)]
            vocab = positives + neg_rng.sample(pool, min(args.num_neg, len(pool)))
            bank.update(dict.fromkeys(positives))
            valid = torch.tensor([[w in set(k) or w not in set(p) for w in vocab]
                                  for k, p in zip(batch["keywords"], batch["present"])], device=device)
            index = {w: i for i, w in enumerate(vocab)}
            targets = [(m.to(device), torch.tensor([index[w] for w in k], dtype=torch.long, device=device))
                       for m, k in zip(batch["masks"], batch["keywords"])]
            num_pos = max(1.0, all_reduce(sum(len(m) for m in batch["masks"])) / world)
            sync = micro == args.accum - 1 or world == 1
            with contextlib.nullcontext() if sync else net.no_sync():
                text_emb = text(vocab)
                with autocast():
                    out = net(batch["image"].to(device, non_blocking=True))
                loss, stats = compute_loss(out, targets, text_emb, valid, num_pos)
                scaler.scale(loss / args.accum).backward()
            stats["loss"] = float(loss.detach())
            for k, v in stats.items():
                totals[k] = totals.get(k, 0.0) + v / args.accum

        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(params, args.clip_grad)
        # gradients are synchronised, so every rank takes the same branch
        if torch.isfinite(gnorm):
            scaler.step(opt)
            sched.step()  # only advance the LR schedule on steps that actually updated
            skipped = 0
        else:
            skipped += 1
            if skipped >= 20:
                raise RuntimeError("20 non-finite gradient steps in a row; stopping")
        scaler.update()
        done = step + 1

        if done % args.log_every == 0 or done == start + 1:
            log(dict(step=done, **{k: round(v, 4) for k, v in totals.items()},
                     lr=opt.param_groups[0]["lr"], vocab=len(bank), skipped=skipped,
                     sec=round(time.time() - t0, 1)))
        if val_loader is not None and (done % args.val_every == 0 or done == args.steps):
            if main_rank:
                neg_pool = sorted(set(bank) | holdout)
                metrics = evaluate(model, val_loader, text, neg_pool, holdout, device, autocast,
                                   args.val_samples)
                log(dict(step=done, **metrics))
                if metrics["ap50"] is not None and metrics["ap50"] > best:
                    best = metrics["ap50"]
                    save(done, "best.pt")
            if world > 1:
                dist.barrier()
            model.train()
        stopping = all_reduce(len(stop), dist.ReduceOp.MAX) > 0
        if done % args.save_every == 0 or done == args.steps or stopping:
            save(done)
        if stopping:
            break
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()