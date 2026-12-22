"""OWL-ViT-style open-vocabulary detection heads on a CLIP backbone.

Architecture (OWL-ViT v1, Minderer et al. 2022 — "Simple Open-Vocabulary Object
Detection with Vision Transformers"), PyTorch, trained for EO use cases:

  BACKBONE (any module with forward_image / forward_text; see src/train/backbone.py)
    image tower : CLIP vision encoder -> patch tokens in the joint space
                  (e.g. ViT-L/14 @448px: 1024 tokens x 768-d, position embeddings
                  interpolated to the input resolution)
    text tower  : CLIP           -> query embeddings (EOS-pooled)

  TRAINED FROM SCRATCH (this file)
    class_head  : "linear probe"  Linear(512 -> 512) mapping patch tokens into the joint space
     box_head    : "mlp"           3-layer MLP 512 -> 512 -> 512 -> 6 = 3 corners (x, y) of the
                                   oriented (tilted) rectangle; 4th corner = p0 + p2 - p1
    no_obj      : learnable no-object query vector (labels background tokens, OWL-ViT "padding")
    logit_scale : learnable temperature of the class logits (init ln(1/0.07), official CLIP)
    logit_shift : learnable bias of the class logits (init 0)

Training objective (per image, DETR-style Hungarian matching between the 49 tokens
and the ground-truth boxes derived from the instance masks):

  * class  : cross-entropy over [gt queries of the batch bank + no-object column]
             every token gets a label — matched tokens -> their query,
             unmatched tokens -> no-object (this is what suppresses background)
   * box    : canonical-corner L1 + (1 - quad IoU) on matched token/gt-box pairs only

Inference: score every token against each query, take the top-k tokens per query,
return their boxes (same scheme as the HF ``post_process_grounded_object_detection``).
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


# --------------------------------------------------------------------------- #
# OBB geometry: tilted rectangles as 3 canonical corners, coords in [0, 1]
# --------------------------------------------------------------------------- #
def rect4_from_3(p3: torch.Tensor) -> torch.Tensor:
    """Three consecutive corners (N,3,2) or (3,2) -> full 4-corner rectangle."""
    if p3.dim() == 2:
        return torch.stack([p3[0], p3[1], p3[2], p3[0] + p3[2] - p3[1]])
    p4 = p3[:, 0] + p3[:, 2] - p3[:, 1]                                        # (N, 2)
    return torch.cat([p3, p4.unsqueeze(1)], dim=1)


def signed_area_batch(c4: torch.Tensor) -> torch.Tensor:
    """(N,4,2) cyclic corners -> (N,) signed shoelace area."""
    x, y = c4[..., 0], c4[..., 1]
    x2, y2 = torch.roll(x, -1, dims=-1), torch.roll(y, -1, dims=-1)
    return 0.5 * (x * y2 - x2 * y).sum(dim=-1)


def canonicalize(c4: torch.Tensor) -> torch.Tensor:
    """(N,4,2) rectangle corners in ANY cyclic order/direction -> canonical (N,4,2):
    start = lexicographically smallest (x, y) corner; direction fixed to positive
    signed area. Vectorized + differentiable (index selection is discrete; values flow)."""
    N, dev = c4.shape[0], c4.device
    # lexicographic min (x first, y breaks ties): stable-sort by y, then first min-x
    order = torch.argsort(c4[:, :, 1], dim=1, stable=True)               # (N,4)
    x_of = torch.gather(c4[:, :, 0], 1, order)
    i0 = order[torch.arange(N, device=dev), torch.argmin(x_of, dim=1)]  # (N,)
    fwd_idx = (i0.unsqueeze(0) + torch.arange(4, device=dev).unsqueeze(1)) % 4
    bwd_idx = (i0.unsqueeze(0) + torch.tensor([0, 3, 2, 1], device=dev).unsqueeze(1)) % 4

    def gather(idx):                                                          # (4,N) -> (N,4,2)
        idx = idx.transpose(0, 1)
        return torch.gather(c4, 1, idx.unsqueeze(-1).expand(-1, -1, 2))

    fwd, bwd = gather(fwd_idx), gather(bwd_idx)
    return torch.where(signed_area_batch(fwd).view(-1, 1, 1) < 0, bwd, fwd)


def _sh_clip(pts: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Sutherland-Hodgman: clip polygon (M,2) by the left side of directed edge a->b.
    Returns (K,2), K may be 0. Differentiable in the vertex coordinates."""
    M = pts.shape[0]
    out = []
    for i in range(M):
        p0, p1 = pts[i], pts[(i + 1) % M]
        s0 = (b[0] - a[0]) * (p0[1] - a[1]) - (b[1] - a[1]) * (p0[0] - a[0])
        s1 = (b[0] - a[0]) * (p1[1] - a[1]) - (b[1] - a[1]) * (p1[0] - a[0])
        in0, in1 = bool(s0 >= 0), bool(s1 >= 0)
        if in0:
            out.append(p0)
        if in0 != in1:
            t = s0 / (s0 - s1)
            out.append(p0 + t * (p1 - p0))
    if not out:
        return torch.zeros((0, 2), device=pts.device)
    return torch.stack(out, dim=0)


def _poly_area(pts: torch.Tensor) -> torch.Tensor:
    if pts.shape[0] < 3:
        return pts.new_zeros(())
    x, y = pts[:, 0], pts[:, 1]
    x2, y2 = torch.roll(x, -1), torch.roll(y, -1)
    return (0.5 * (x * y2 - x2 * y).sum()).abs()


def quad_iou(a4: torch.Tensor, b4: torch.Tensor) -> torch.Tensor:
    """IoU of two quads (4,2) — differentiable almost everywhere."""
    inter_pts = a4
    for i in range(4):
        inter_pts = _sh_clip(inter_pts, b4[i], b4[(i + 1) % 4])
        if inter_pts.shape[0] < 3:
            return a4.new_zeros(())
    inter = _poly_area(inter_pts)
    union = _poly_area(a4) + _poly_area(b4) - inter
    return inter / union.clamp(min=1e-9)


# Fast differentiable quad-IoU for the LOSS (batched over all matched pairs, fully
# vectorized on GPU). It approximates the exact polygon-IoU with ~1-2% mean error
# (verified against shapely) by integrating a smooth inside-indicator over a coarse
# grid — cheap enough to run on every step (the exact Sutherland-Hodgman clip above
# is ~4000x slower and is kept only for reference / one-off checks).
# Evaluation uses the EXACT shapely quad IoU (src.train.obb.quad_iou), so the
# reported mAP is not affected by this approximation.
GRID_IOU_N = 32          # grid resolution (N x N sample points)
GRID_IOU_T = 0.01        # sigmoid temperature for the soft inside-indicator


def quad_iou_grid(a4: torch.Tensor, b4: torch.Tensor,
                  n: int = GRID_IOU_N, t: float = GRID_IOU_T) -> torch.Tensor:
    """IoU of (M,4,2) vs (M,4,2) quads, differentiable in the corners.

    Both quads are canonicalized first (positive signed area, fixed start
    corner), so "inside" = cross(edge, p - a) >= 0 for every edge regardless
    of the winding the box head currently predicts. Edges are unit-normalized
    before the cross product so `cross` is a true signed *distance* — without
    this, small boxes have |cross| << t everywhere and coverage saturates
    near 0.5, giving ~0.8 IoU for disjoint tiny boxes.
    """
    dev = a4.device
    g = torch.linspace(0.5 / n, 1 - 0.5 / n, n, device=dev)
    xs, ys = torch.meshgrid(g, g, indexing="ij")
    pts = torch.stack([xs.flatten(), ys.flatten()], dim=-1)          # (P, 2)

    a4 = canonicalize(a4)
    b4 = canonicalize(b4)

    def coverage(corners: torch.Tensor) -> torch.Tensor:             # (M, P)
        a = corners
        e = torch.roll(corners, -1, dims=1) - corners                # (M, 4, 2)
        e = e / e.norm(dim=-1, keepdim=True).clamp(min=1e-6)         # unit edges -> true signed distance
        d = pts[None] - a[:, :, None, :]                             # (M, 4, P, 2)
        ex = e[:, :, 0].unsqueeze(-1)                                # (M, 4, 1)
        ey = e[:, :, 1].unsqueeze(-1)                                # (M, 4, 1)
        cross = ex * d[..., 1] - ey * d[..., 0]                      # (M, 4, P)
        # soft-min of the per-edge signed distances, then a single sigmoid:
        softmin = -t * torch.logsumexp(-cross / t, dim=1)            # (M, P)
        return torch.sigmoid(softmin / t)

    ca = coverage(a4)
    cb = coverage(b4)
    # Soft-set IoU via min/max (NOT the probabilistic product): this gives
    # IoU(A, A) = 1 exactly and IoU(A, B) = area(A)/area(B) when A is inside B,
    # which the product formulation does not. Differentiable almost everywhere.
    inter = torch.min(ca, cb).sum(dim=-1)
    union = torch.max(ca, cb).sum(dim=-1)
    return inter / union.clamp(min=1e-9)


def quad_iou_rows(pred3: torch.Tensor, gt3: torch.Tensor) -> torch.Tensor:
    """Matched pairs (M,3,2) -> (M,) quad IoU (fast differentiable grid version)."""
    return quad_iou_grid(rect4_from_3(pred3), rect4_from_3(gt3))


def obb_cost_rows(pred3: torch.Tensor, gt3: torch.Tensor) -> torch.Tensor:
    """Matched pairs (M,3,2) -> (M,): canonical L1 + (1 - quad IoU)."""
    l1 = (canonicalize(rect4_from_3(pred3)) - canonicalize(rect4_from_3(gt3))).abs().mean(dim=(-1, -2))
    return l1 + (1.0 - quad_iou_rows(pred3, gt3))


def obb_cost_matrix(pred3: torch.Tensor, gt3: torch.Tensor) -> torch.Tensor:
    """(T,3,2) tokens vs (G,3,2) gt boxes -> (T,G) matching cost (canonical L1;
    no IoU here, so the full T x G matrix stays cheap)."""
    pc = canonicalize(rect4_from_3(pred3))                                   # (T,4,2)
    gc = canonicalize(rect4_from_3(gt3))                                     # (G,4,2)
    return (pc[:, None, :, :] - gc[None, :, :, :]).abs().mean(dim=(-1, -2))


# Backward-compat aliases: older (abandoned Model A) code and some importers
# reference the pre-OBB names. They now map to the OBB equivalents so the
# import chain (eval_objdet -> eval_hfowl -> train_hfowl -> owlvit) keeps working.
box_cost_matrix = obb_cost_matrix
box_cost_rows = obb_cost_rows
giou_rows = quad_iou_rows


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
class OwlViTDetector(nn.Module):
    """CLIP backbone (frozen or fine-tuned) + trainable OWL-ViT detection heads.

    ``clip`` is any module exposing:
      forward_image(image) -> (B, D) cls features
      forward_image(image, return_patches=True) -> (cls (B, D), patches (B, T, D))
      forward_text(input_ids, attention_mask) -> (Q, D)
    (``open-vlm/src/model.py::OpenAICLIP`` or ``src.train.backbone._HFClipAdapter``).
    """

    def __init__(self, clip, embed_dim: int = 512, hidden_dim: Optional[int] = None,
                 freeze_clip: bool = True):
        super().__init__()
        self.clip = clip
        self.freeze_clip = bool(freeze_clip)
        hidden_dim = hidden_dim or embed_dim
        # --- "lin probe": class head into the joint (text) space -------------
        self.class_head = nn.Linear(embed_dim, embed_dim)
        # OWL-ViT "padding" vector: the no-object class every background token is
        # trained to match (replaces the need for explicit negative text labels).
        # Init as a random unit vector: it is L2-normalised in the loss, and
        # normalising exactly-zero vectors has 1/eps gradients (must never be 0).
        self.no_obj = nn.Parameter(torch.zeros(embed_dim))
        with torch.no_grad():
            self.no_obj.copy_(F.normalize(torch.randn(embed_dim), dim=-1))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))
        self.logit_shift = nn.Parameter(torch.tensor(0.0))
        # --- "mlp": box head --------------------------------------------------
        # outputs 6 numbers = 3 consecutive corners (x, y) of the (tilted)
        # rectangle; the 4th corner is implied (p0 + p2 - p1). Coords in [0, 1].
        self.box_head = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, 6),
        )
        # box head starts near-constant: a small axis-aligned box at image centre
        # (canonical corner order); the probe keeps kaiming init so logits start near 0.
        nn.init.zeros_(self.box_head[-1].weight)
        with torch.no_grad():
            self.box_head[-1].bias.copy_(torch.tensor([0.4, 0.4, 0.4, 0.6, 0.6, 0.6]))
        if self.freeze_clip:
            for p in self.clip.parameters():
                p.requires_grad_(False)
            self.clip.eval()
        # The CLIP model's own logit_scale/logit_bias are for zero-shot
        # classification and are NOT part of our detection loss (we train our
        # own logit_scale/logit_shift). Left trainable, they are permanent
        # "unused params": DDP's find_unused_parameters path discovers unused
        # params through the (data-dependent) autograd graph, which is racy and
        # desyncs the two ranks' NCCL allreduce order, deadlocking the first
        # step. Freeze them — they carry no detection signal.
        for _name in ("logit_scale", "logit_bias"):
            _p = getattr(self.clip, _name, None)
            if isinstance(_p, nn.Parameter):
                _p.requires_grad_(False)

    # ------------------------------------------------------------------ input
    def _normalise_image(self, image: torch.Tensor) -> torch.Tensor:
        """(B,3,H,W) in [0,1] -> CLIP-normalised (the backbone is unnormalised)."""
        mean = torch.tensor(CLIP_MEAN, device=image.device, dtype=image.dtype).view(1, 3, 1, 1)
        std = torch.tensor(CLIP_STD, device=image.device, dtype=image.dtype).view(1, 3, 1, 1)
        return (image - mean) / std

    def image_features(self, image: torch.Tensor) -> torch.Tensor:
        """(B,3,H,W) in [0,1] -> (B, T, D) patch tokens.

        Frozen backbone: computed under no_grad and detached (cheaper, no
        activation storage). Unfrozen: gradients flow into the image tower.
        """
        image = self._normalise_image(image)
        if self.freeze_clip:
            with torch.no_grad():
                _, patches = self.clip.forward_image(image, return_patches=True)
            return patches.detach().float()
        _, patches = self.clip.forward_image(image, return_patches=True)
        return patches.float()

    def text_features(self, input_ids: torch.Tensor,
                      attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """(Q, L) token ids -> (Q, D) L2-normalised query embeddings.

        Frozen: no_grad path; unfrozen: gradients flow into the text tower.
        """
        if self.freeze_clip:
            with torch.no_grad():
                f = self.clip.forward_text(input_ids, attention_mask)
        else:
            f = self.clip.forward_text(input_ids, attention_mask)
        return F.normalize(f.float(), dim=-1)

    # ------------------------------------------------------------------- loss
    def training_step(
        self,
        image: torch.Tensor,
        gt_boxes: List[torch.Tensor],
        gt_query_idx: List[torch.Tensor],
        bank_ids: torch.Tensor,
        bank_mask: torch.Tensor,
        cls_weight: float = 1.0,
        box_weight: float = 5.0,
    ) -> Tuple[torch.Tensor, dict]:
        """One matched detection loss over a batch.

        image          : (B, 3, 224, 224) in [0,1]
        gt_boxes[i]     : (G_i, 3, 2) three-corner OBB boxes (normalised coords) of image i
        gt_query_idx[i] : (G_i,) indices (into the bank) of each gt box's query
        bank_ids/mask   : (Q, L) the distinct query strings of the batch, tokenised
        """
        B = image.shape[0]
        patches = self.image_features(image)                    # (B, T, D)
        T, D = patches.shape[1], patches.shape[2]

        class_feats = F.normalize(self.class_head(patches), dim=-1)          # (B, T, D)
        box_pred = self.box_head(patches).reshape(B, T, 3, 2)                        # (B, T, 3, 2) OBB corners

        bank = self.text_features(bank_ids, bank_mask)                       # (Q, D)
        no_obj = F.normalize(self.no_obj.float(), dim=-1)                   # (D,)
        all_q = torch.cat([bank, no_obj[None]], dim=0)                      # (Q+1, D)
        scale = torch.exp(self.logit_scale.clamp(max=6.0))
        logits = (scale * (class_feats @ all_q.t())) + self.logit_shift      # (B, T, Q+1)

        no_obj_idx = all_q.shape[0] - 1
        total_ce, total_box, n_matched = 0.0, 0.0, 0
        match_iou = []
        for i in range(B):
            G = gt_boxes[i].shape[0]
            if G == 0:
                # no objects: every token must be no-object
                total_ce = total_ce + F.cross_entropy(logits[i], torch.full((T,), no_obj_idx,
                                                                            device=image.device))
                continue
            gt_b = gt_boxes[i]
            gt_q = gt_query_idx[i]
            gt_qf = bank[gt_q]                                              # (G, D)

            cost = (1.0 - class_feats[i] @ gt_qf.t()) + obb_cost_matrix(box_pred[i], gt_b)  # (T, G)
            rows, cols = linear_sum_assignment(cost.detach().cpu().numpy())
            rows_t, cols_t = torch.as_tensor(rows), torch.as_tensor(cols)

            ce_target = torch.full((T,), no_obj_idx, dtype=torch.long, device=image.device)
            ce_target[rows_t] = gt_q[cols_t]
            total_ce = total_ce + F.cross_entropy(logits[i], ce_target)

            mb = obb_cost_rows(box_pred[i][rows_t], gt_b[cols_t])
            total_box = total_box + mb.mean()
            n_matched += int(rows_t.numel())
            with torch.no_grad():
                match_iou.append(float(quad_iou_rows(box_pred[i][rows_t], gt_b[cols_t]).mean()))

        loss = cls_weight * total_ce / B + box_weight * total_box / B
        stats = dict(
            loss=float(loss.detach()),
            cls=float(total_ce.detach() / B),
            box=float(total_box.detach() / B) if n_matched else 0.0,
            matched=n_matched,
            mean_match_iou=float(sum(match_iou) / len(match_iou)) if match_iou else 0.0,
        )
        return loss, stats

    def forward(
        self,
        image: torch.Tensor,
        gt_boxes: List[torch.Tensor],
        gt_query_idx: List[torch.Tensor],
        bank_ids: torch.Tensor,
        bank_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        """``forward`` entry point (``DistributedDataParallel`` only calls ``forward``)."""
        return self.training_step(image, gt_boxes, gt_query_idx, bank_ids, bank_mask)

    # ------------------------------------------------------------- inference
    @torch.no_grad()
    def detect(
        self,
        image: torch.Tensor,
        query_ids: torch.Tensor,
        query_mask: Optional[torch.Tensor] = None,
        top_k: int = 10,
        min_score: float = 0.0,
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Detect for ONE image (3,224,224 in [0,1]) against ``query_ids`` (nq, L).

        Returns per-query (scores, boxes) for the top_k tokens with score >= min_score.
        ``boxes`` are (k, 3, 2) three consecutive corners of the (tilted) rectangle,
        normalised coords; the 4th
        corner is p0 + p2 - p1.
        """
        self.eval()
        patches = self.image_features(image[None] if image.dim() == 3 else image)  # (1, T, D)
        class_feats = F.normalize(self.class_head(patches), dim=-1)               # (1, T, D)
        q = self.text_features(query_ids, query_mask)                               # (nq, D)
        nq = q.shape[0]
        all_q = torch.cat([q, F.normalize(self.no_obj.float(), dim=-1)[None]], dim=0)
        scale = torch.exp(self.logit_scale.clamp(max=6.0))
        logits = scale * (class_feats[0] @ all_q.t()) + self.logit_shift           # (T, nq+1)
        boxes = self.box_head(patches[0]).reshape(patches.shape[1], 3, 2)                              # (T, 3, 2)

        out = []
        for qi in range(nq):
            s = torch.sigmoid(logits[:, qi])
            keep = (s >= min_score).nonzero().flatten()
            keep = keep[s[keep].argsort(descending=True)][:top_k]
            out.append((s[keep], boxes[keep]))
        return out


def count_trainable(model: OwlViTDetector) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
