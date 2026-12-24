"""One-to-one (Hungarian) matching between the 1024 tokens and the GT masks."""
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

try:
    from .model import mask_logits
except ImportError:
    from model import mask_logits

WEIGHTS = dict(cls=2.0, obj=1.0, bce=5.0, dice=5.0, center=2.0)


def focal(logits, target, alpha=0.25, gamma=2.0):
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = logits.sigmoid()
    pt = p * target + (1 - p) * (1 - target)
    return (alpha * target + (1 - alpha) * (1 - target)) * (1 - pt) ** gamma * ce


def focal_cost(logits):
    z = torch.zeros_like(logits)
    return focal(logits, z + 1) - focal(logits, z)


@torch.no_grad()
def match(pixel, emb, bias, cls_logits, obj_logits, gt, labels, grid, chunk=256):
    """Returns (token indices, gt indices)."""
    g = gt.flatten(1)                                     # (G, P)
    bce, dice = [], []
    for e in emb.split(chunk):
        x = mask_logits(pixel, e, bias).flatten(1)        # (n, P)
        bce.append((F.softplus(-x) @ g.T + F.softplus(x) @ (1 - g).T) / g.shape[1])
        p = x.sigmoid()
        dice.append(1 - (2 * p @ g.T + 1) / (p.sum(1, keepdim=True) + g.sum(1)[None] + 1))
    # prefer tokens that lie on the object (speeds up and stabilises matching)
    cover = F.adaptive_max_pool2d(gt[None], grid)[0].flatten(1)   # (G, T)
    center = 1 - (cover.T > 0.25).float()
    cost = (WEIGHTS["cls"] * focal_cost(cls_logits)[:, labels]
            + WEIGHTS["obj"] * focal_cost(obj_logits)[:, None]
            + WEIGHTS["bce"] * torch.cat(bce) + WEIGHTS["dice"] * torch.cat(dice)
            + WEIGHTS["center"] * center)
    cost = torch.nan_to_num(cost, nan=1e6, posinf=1e6, neginf=-1e6)
    rows, cols = linear_sum_assignment(cost.cpu().numpy())
    dev = gt.device
    return torch.as_tensor(rows, device=dev), torch.as_tensor(cols, device=dev)


def compute_loss(out, targets, text, valid, num_pos):
    """targets[i] = (masks (G,M,M) in [0,1], labels (G,) into the batch vocabulary)
    text (K,D); valid (B,K) bool: classes whose presence/absence is known for image i.
    num_pos: matched-mask count, averaged over GPUs."""
    zero = 0.0 * (out["pixel"].float().sum() + out["mask_emb"].float().sum() + out["mask_bias"])
    parts = dict(cls=zero, obj=zero, bce=zero, dice=zero)
    iou_sum, n = 0.0, 0
    for i, (gt, labels) in enumerate(targets):
        logits = out["scale"].float() * (out["class_emb"][i] @ text.T) + out["class_bias"].float()
        obj = out["objectness"][i].float()
        cls_t, obj_t = torch.zeros_like(logits), torch.zeros_like(obj)
        if len(gt):
            r, c = match(out["pixel"][i], out["mask_emb"][i], out["mask_bias"],
                         logits.detach(), obj.detach(), gt, labels, out["grid"])
            obj_t[r] = 1
            cls_t[r, labels[c]] = 1
            x = mask_logits(out["pixel"][i], out["mask_emb"][i][r], out["mask_bias"])
            y = gt[c]
            parts["bce"] = parts["bce"] + F.binary_cross_entropy_with_logits(
                x, y, reduction="none").mean((1, 2)).sum()
            p, t = x.sigmoid().flatten(1), y.flatten(1)
            parts["dice"] = parts["dice"] + (
                1 - (2 * (p * t).sum(1) + 1) / (p.sum(1) + t.sum(1) + 1)).sum()
            with torch.no_grad():
                a, b = p > 0.5, t > 0.5
                iou_sum += ((a & b).sum(1) / (a | b).sum(1).clamp(min=1)).sum().item()
                n += len(r)
        parts["cls"] = parts["cls"] + (focal(logits, cls_t) * valid[i][None]).sum()
        parts["obj"] = parts["obj"] + focal(obj, obj_t).sum()
    total = zero + sum(WEIGHTS[k] * v for k, v in parts.items()) / num_pos
    stats = {k: float(v.detach()) / num_pos for k, v in parts.items()}
    stats["matched_iou"] = iou_sum / max(n, 1)
    return total, stats