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
        max_boxes   : cap on gt boxes per sample (largest first); None = no cap
        max_samples : stop after N samples per epoch (None = full split)
        seed        : base seed; per-worker/epoch sharding is derived from it
        use_cache   : load/write the one-time npz build cache (default True)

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
    ):
        super().__init__()
        self.root = str(root)
        self.split = split
        self.image_size = int(image_size)
        self.max_boxes = max_boxes
        self.max_samples = max_samples
        self.seed = int(seed)
        self.epoch = 0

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
    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        world = getattr(self, "world_size", 1)
        rank = getattr(self, "rank", 0)
        idx = np.arange(self.n)
        if info is not None:
            global_idx = rank * info.num_workers + info.id
            idx = idx[global_idx :: world * info.num_workers]
            wseed = self.seed * 1000 + global_idx
        else:
            idx = idx[rank :: world]
            wseed = self.seed * 1000 + rank
        rng = np.random.RandomState((wseed + self.epoch * 7919) % (2 ** 32))
        rng.shuffle(idx)

        produced = 0
        for i in idx:
            i = int(i)
            a, b = int(self._offsets[i]), int(self._offsets[i + 1])
            catidx = self._catidx[a:b]
            boxes = self._boxes[a:b]
            if self.max_boxes is not None and catidx.shape[0] > self.max_boxes:
                catidx = catidx[: self.max_boxes]
                boxes = boxes[: self.max_boxes]
            rel = str(self._images[i])
            path = os.path.join(self.root, rel)
            try:
                img = Image.open(path).convert("RGB")
            except Exception:
                continue
            img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
            t = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
            yield dict(image=t, boxes=torch.as_tensor(boxes, dtype=torch.float32),
                       queries=[self.categories[c] for c in catidx],
                       img_name=os.path.basename(rel))
            produced += 1
            if self.max_samples is not None and produced >= self.max_samples:
                return
