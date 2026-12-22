"""Dataset: ``obj-det-aug`` — 256x256 object-aware crops (DIOR, DIOR-R, FAIR1M v1/v2, xView).

Layout (``/data/susanket/data/obj-det-aug/README.md``):

  images/{split}/{id}.png   256x256 RGB PNG
  masks/{split}/{id}.png    class-id PNG (not needed here — the meta rows carry boxes)
  meta/{split}.jsonl        one JSON row per sample:
      {"image": "images/train/...png",
       "objects": [{"class_id": 10, "category": "golffield", "box": [x, y, w, h],
                    "polygon": [[x, y], ...]}, ...]}
      where ``box`` is the axis-aligned [x, y, w, h] in 256px space and
      ``polygon`` is the per-object contour (used for the oriented target).

The dataset is an ``IterableDataset`` compatible with the ``src.train.train``
collate: it yields

    dict(image=(3, S, S) float32 in [0, 1],
         boxes=(G, 3, 2) three-corner OBB tensor (normalised coords),
         queries=list[str]  (the sample's category names),
         img_name=str)

Boxes are the object's **oriented bounding box (tilted rectangles allowed)**:
the meta polygon is reduced to its min-area rotated rectangle and stored as
**three canonical corners** (3, 2) in normalised coords (see ``src.train.obb``)
— the same format the box head regresses. Targets are normalised, so the same
rows serve a 224px model (our CLIP backbone) or a 768px model (the HF OWL-ViT).

**Build is cached.** Computing the min-area rect for ~1M objects takes minutes,
so the parsed index + OBB targets are written once to ``meta/{split}_obb3.npz``
and loaded (a few seconds) on every subsequent run. The cache is invalidated
automatically if the source ``meta/{split}.jsonl`` mtime or size changes.
"""
from __future__ import annotations

import json
import os
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import IterableDataset

from src.train.obb import poly_to_obb3

TILE_PX = 256.0  # the space meta/*.jsonl boxes are defined in


def _obb3_from_object(o: dict) -> Optional[np.ndarray]:
    """One meta object -> 3 canonical OBB corners in normalised [0, 1] coords.

    Prefers the object's ``polygon`` (min-area rotated rectangle); falls back
    to the axis-aligned ``box`` (a special case of the OBB representation).
    Returns None if the object has no usable geometry.
    """
    pts = o.get("polygon")
    if pts is not None and len(pts) >= 3:
        obb3 = poly_to_obb3(np.asarray(pts, dtype=np.float32))
    else:
        b = o.get("box")
        if not b:
            return None
        x, y, w, h = (float(v) for v in b)
        if w <= 0 or h <= 0:
            return None
        obb3 = np.asarray([[x, y], [x, y + h], [x + w, y + h]], dtype=np.float64)
    return (obb3 / TILE_PX).astype(np.float32)


# --------------------------------------------------------------------------- #
# numpy geometry (augmentation / crop transforms) — mirrors owlvit.canonicalize
# --------------------------------------------------------------------------- #
def _signed_area_np(c4: np.ndarray) -> float:
    """(4,2) cyclic corners -> signed shoelace area."""
    x, y = c4[:, 0], c4[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def canonicalize_np(c4: np.ndarray) -> np.ndarray:
    """(4,2) rectangle corners in ANY cyclic order/direction -> canonical (4,2):
    start = lexicographically smallest (x, y) corner; direction fixed to
    positive signed area. Same convention as ``owlvit.canonicalize``."""
    c4 = np.asarray(c4, dtype=np.float64)
    # lexicographic min: smallest x, then smallest y among those
    i0 = int(np.lexsort((c4[:, 1], c4[:, 0]))[0])
    fwd = np.roll(c4, -i0, axis=0)
    if _signed_area_np(fwd) < 0:
        return np.stack([fwd[0], fwd[3], fwd[2], fwd[1]], axis=0)
    return fwd


def canonicalize_boxes_np(boxes: np.ndarray) -> np.ndarray:
    """(G,3,2) three-corner boxes -> canonical (G,3,2) (implied 4th = p0+p2-p1)."""
    if boxes.shape[0] == 0:
        return boxes
    c4 = np.concatenate([boxes, (boxes[:, 0] + boxes[:, 2] - boxes[:, 1])[:, None]], axis=1)
    return np.stack([canonicalize_np(c)[:3] for c in c4], axis=0).astype(np.float32)


def transform_boxes_np(boxes: np.ndarray, fn) -> np.ndarray:
    """Apply a coordinate map ``fn(x, y) -> (x', y')`` to every corner of
    (G,3,2) boxes, then re-canonicalize. Handles flips/rotations/crops."""
    if boxes.shape[0] == 0:
        return boxes
    pts = boxes.reshape(-1, 2).astype(np.float64)
    xs, ys = fn(pts[:, 0].copy(), pts[:, 1].copy())
    moved = np.stack([xs, ys], axis=-1).reshape(-1, 3, 2)
    return canonicalize_boxes_np(moved)


def _flip_lr(boxes):
    return transform_boxes_np(boxes, lambda x, y: (1.0 - x, y))


def _flip_tb(boxes):
    return transform_boxes_np(boxes, lambda x, y: (x, 1.0 - y))


# PIL transpose ROTATE_90 is a visual counter-clockwise turn; in [0,1] coords
# with y down the corner map is (x, y) -> (y, 1 - x) (verified against a
# 4-colour test image). ROTATE_270 is the inverse, ROTATE_180 is (1-x, 1-y).
_ROTATE_FN = {
    Image.Transpose.ROTATE_90: lambda x, y: (y, 1.0 - x),
    Image.Transpose.ROTATE_180: lambda x, y: (1.0 - x, 1.0 - y),
    Image.Transpose.ROTATE_270: lambda x, y: (1.0 - y, x),
}


def _box_center(box3: np.ndarray) -> np.ndarray:
    """Centre of a (3,2) box = mean of its four corners."""
    p4 = box3[0] + box3[2] - box3[1]
    return np.stack([box3[0], box3[1], box3[2], p4], axis=0).mean(axis=0)


def _build_index(meta: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Parse ``meta`` and compute OBB targets. Returns flat arrays (no per-sample cap)."""
    cat2i: dict = {}
    images: List[str] = []
    nboxes: List[int] = []
    boxes_parts: List[np.ndarray] = []
    catidx_parts: List[np.ndarray] = []
    with open(meta) as f:
        for line in f:
            r = json.loads(line)
            catidx = []
            boxes = []
            for o in r["objects"]:
                obb3 = _obb3_from_object(o)
                if obb3 is None:
                    continue
                name = o["category"]
                ci = cat2i.setdefault(name, len(cat2i))
                boxes.append(obb3)
                catidx.append(ci)
            if not boxes:
                continue
            images.append(r["image"])
            nboxes.append(len(boxes))
            boxes_parts.append(np.stack(boxes, axis=0))
            catidx_parts.append(np.asarray(catidx, dtype=np.int32))

    categories: List[str] = [None] * len(cat2i)
    for name, i in cat2i.items():
        categories[i] = name

    offsets = np.concatenate([[0], np.cumsum(np.asarray(nboxes, dtype=np.int64))])
    boxes = np.concatenate(boxes_parts, axis=0) if boxes_parts else np.zeros((0, 3, 2), np.float32)
    catidx = np.concatenate(catidx_parts) if catidx_parts else np.zeros((0,), np.int32)
    return (np.asarray(images, dtype="U4096"), np.asarray(nboxes, dtype=np.int32),
            offsets, boxes, catidx, categories)


class ObjDetAugDataset(IterableDataset):
    """Streams (image, gt_boxes, queries) samples from an obj-det-aug root.

    Args:
        root        : dataset root (must contain ``meta/{split}.jsonl``)
        split       : train | val | test
        image_size  : square model input size (224 or 768)
        max_boxes   : cap on gt boxes per sample; if exceeded, the kept boxes are
                      chosen intelligently (rarest category first, then smallest);
                      None = no cap
        max_samples : stop after N samples per epoch (None = full split)
        seed        : base seed; per-worker/epoch sharding is derived from it
        use_cache   : load/write the one-time npz build cache (default True)
        augment     : flips + 90-degree rotations with corner transform and
                      re-canonicalization (train only; off by default so eval is
                      untouched)
        balance_alpha : class-balanced sampling exponent: an image's weight is
                      (frequency of its rarest category) ** -alpha, normalised
                      to median 1 and clipped to [1/cap, cap]; 0 = uniform shuffle.
        balance_cap  : clip bound for the balanced weights (default 10x).
        split_at    : if an image has more than this many boxes, yield it as up
                      to four quadrant sub-crops instead of one full tile
                      (each crop keeps boxes whose centre lies in it), so the
                      token budget is not exceeded and dense tiles get finer
                      effective scale; None = never split.

    DDP: ``train.py`` sets ``rank``/``world_size`` before the DataLoader is
    built; forked workers inherit them, so every rank+worker pair gets a
    disjoint slice (same scheme as ``EoMaskDataset``).
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        image_size: int = 224,
        max_boxes: Optional[int] = None,
        max_samples: Optional[int] = None,
        seed: int = 0,
        use_cache: bool = True,
        augment: bool = False,
        balance_alpha: float = 0.0,
        balance_cap: float = 10.0,
        split_at: Optional[int] = None,
    ):
        super().__init__()
        self.root = str(root)
        self.split = split
        self.image_size = int(image_size)
        self.max_boxes = max_boxes
        self.max_samples = max_samples
        self.seed = int(seed)
        self.epoch = 0
        self.augment = bool(augment)
        self.balance_alpha = float(balance_alpha)
        self.balance_cap = float(balance_cap)
        self.split_at = split_at

        meta = os.path.join(self.root, "meta", f"{split}.jsonl")
        cache = os.path.join(self.root, "meta", f"{split}_obb3.npz")
        st = os.stat(meta)
        want = (int(st.st_mtime), int(st.st_size))

        loaded = False
        if use_cache and os.path.exists(cache):
            try:
                with np.load(cache, allow_pickle=False) as d:
                    if tuple(int(x) for x in d["src_mtime_size"]) == want:
                        self._images = d["images"]
                        self._nboxes = d["nboxes"]
                        self._offsets = d["offsets"]
                        self._boxes = d["boxes"]
                        self._catidx = d["catidx"]
                        self._categories = [str(x) for x in d["categories"]]
                        loaded = True
            except Exception:
                loaded = False

        if not loaded:
            images, nboxes, offsets, boxes, catidx, categories = _build_index(meta)
            self._images, self._nboxes = images, nboxes
            self._offsets, self._boxes, self._catidx = offsets, boxes, catidx
            self._categories = categories
            if use_cache:
                self._write_cache(cache, want, images, nboxes, offsets, boxes, catidx, categories)

        self.categories = self._categories
        self.n = int(self._images.shape[0])
        if self.n == 0:
            raise FileNotFoundError(f"no usable samples in {meta}")

        # Category statistics (used by balanced sampling and hard-negative
        # mining in train.py's collate). cooc only for the train split: val/eval
        # never builds a query bank of absent categories.
        self.cat_freq = np.bincount(self._catidx, minlength=len(self.categories)).astype(np.float64)
        self.cooc = self._build_cooc() if split == "train" else None
        self._weights = self._build_weights() if self.balance_alpha > 0 else None

    def _build_cooc(self) -> np.ndarray:
        """(C, C) category co-occurrence counts over images (diagonal = freq)."""
        C = len(self.categories)
        cooc = np.zeros((C, C), dtype=np.float64)
        for i in range(self.n):
            cats = np.unique(self._catidx[int(self._offsets[i]):int(self._offsets[i + 1])])
            if cats.size > 1:
                cooc[np.ix_(cats, cats)] += 1.0
            elif cats.size == 1:
                cooc[cats[0], cats[0]] += 1.0
        return cooc

    def _build_weights(self) -> np.ndarray:
        """Per-image balanced-sampling weights from the rarest category present.

        weight = (min cat frequency in image) ** -balance_alpha, normalised to
        median 1 and clipped to [1/cap, cap] so a handful of ultra-rare images
        cannot dominate an epoch.
        """
        w = np.empty(self.n, dtype=np.float64)
        for i in range(self.n):
            w[i] = float(self.cat_freq[self._catidx[int(self._offsets[i]):int(self._offsets[i + 1])]].min())
        w = np.power(w, -self.balance_alpha)
        med = np.median(w) or 1.0
        return np.clip(w / med, 1.0 / self.balance_cap, self.balance_cap)

    def _write_cache(self, cache, want, images, nboxes, offsets, boxes, catidx, categories):
        # np.savez appends ".npz" to any name not already ending in ".npz",
        # so the temp name must itself end in ".npz" for os.replace to find it.
        tmp = os.path.splitext(cache)[0] + ".tmp.npz"
        np.savez_compressed(
            tmp,
            src_mtime_size=np.asarray(want, dtype=np.int64),
            images=images, nboxes=nboxes, offsets=offsets,
            boxes=boxes, catidx=catidx,
            categories=np.asarray(categories, dtype="U4096"),
        )
        os.replace(tmp, cache)

    # ------------------------------------------------------------ iteration
    def _make_sample(self, img: Image.Image, boxes: np.ndarray,
                     catidx: np.ndarray, rng: np.random.RandomState,
                     img_name: str) -> dict:
        """One (possibly augmented / capped) sample from a PIL image + boxes."""
        if self.augment:
            if rng.rand() < 0.5:                                   # horizontal flip
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                boxes = _flip_lr(boxes)
            if rng.rand() < 0.5:                                   # vertical flip
                img = img.transpose(Image.FLIP_TOP_BOTTOM)
                boxes = _flip_tb(boxes)
            if rng.rand() < 0.35:                                  # rotate by 90/180/270
                k = int(rng.randint(1, 4))
                tr = (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180,
                      Image.Transpose.ROTATE_270)[k - 1]
                img = img.transpose(tr)
                boxes = transform_boxes_np(boxes, _ROTATE_FN[tr])
        if self.max_boxes is not None and boxes.shape[0] > self.max_boxes:
            # intelligent cap: rarest category first, then smallest area
            e = np.linalg.norm(boxes[:, 1] - boxes[:, 0], axis=1)
            f = np.linalg.norm(boxes[:, 2] - boxes[:, 1], axis=1)
            order = np.lexsort((e * f, self.cat_freq[catidx]))
            keep = order[: self.max_boxes]
            boxes, catidx = boxes[keep], catidx[keep]
        img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
        t = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        return dict(image=t, boxes=torch.as_tensor(boxes, dtype=torch.float32),
                    queries=[self.categories[c] for c in catidx],
                    img_name=img_name)

    def _samples_for_index(self, i: int, rng: np.random.RandomState):
        """Yield sample(s) for dataset index `i` (one full tile, or quadrant
        sub-crops when the image is denser than `split_at`)."""
        a, b = int(self._offsets[i]), int(self._offsets[i + 1])
        catidx = self._catidx[a:b].copy()
        boxes = self._boxes[a:b].copy()
        rel = str(self._images[i])
        path = os.path.join(self.root, rel)
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            return
        name = os.path.basename(rel)
        if self.split_at is not None and boxes.shape[0] > self.split_at:
            W, H = img.size
            for oy in (0, H // 2):
                for ox in (0, W // 2):
                    qx0, qy0, qw, qh = ox / W, oy / H, (W - ox) / W, (H - oy) / H
                    centres = np.stack([_box_center(bx) for bx in boxes], axis=0)
                    keep = ((centres[:, 0] >= qx0) & (centres[:, 0] < qx0 + qw)
                            & (centres[:, 1] >= qy0) & (centres[:, 1] < qy0 + qh))
                    if not bool(keep.any()):
                        continue
                    crop = img.crop((ox, oy, ox + int(round(qw * W)), oy + int(round(qh * H))))
                    sub = transform_boxes_np(
                        boxes[keep],
                        lambda x, y: ((x - qx0) / qw, (y - qy0) / qh))
                    yield self._make_sample(crop, sub, catidx[keep], rng, name)
            return
        yield self._make_sample(img, boxes, catidx, rng, name)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        world = getattr(self, "world_size", 1)
        rank = getattr(self, "rank", 0)
        if info is not None:
            global_idx = rank * info.num_workers + info.id
            wseed = self.seed * 1000 + global_idx
        else:
            global_idx, wseed = rank, self.seed * 1000 + rank
        rng = np.random.RandomState((wseed + self.epoch * 7919) % (2 ** 32))  # augmentation only
        # The epoch permutation/draw must be IDENTICAL in every worker/rank:
        # workers take strided slices of it, so per-worker seeds would make
        # the permutations differ and samples overlap / get skipped.
        perm_rng = np.random.RandomState((self.seed * 1000 + self.epoch * 7919) % (2 ** 32))
        if self._weights is not None:
            # class-balanced draw with replacement: exactly `n` draws/epoch
            p = self._weights / self._weights.sum()
            idx = perm_rng.choice(self.n, size=self.n, replace=True, p=p)
        else:
            idx = np.arange(self.n)
            perm_rng.shuffle(idx)
        if info is not None:
            idx = idx[global_idx :: world * info.num_workers]
        else:
            idx = idx[rank :: world]

        produced = 0
        for i in idx:
            for sample in self._samples_for_index(int(i), rng):
                yield sample
                produced += 1
                if self.max_samples is not None and produced >= self.max_samples:
                    return
