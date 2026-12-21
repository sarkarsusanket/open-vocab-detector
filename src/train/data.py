"""Dataset: EO satellite patches (parquet) + instance masks -> detection samples.

Data layout (``/data/susanket/vlm/datav0``):

  block_XX.parquet                    : rows with ``image`` (JPEG bytes, 256x256 RGB),
                                        ``img_name`` (e.g. ``Google-15-15_23409_15448.jpg``),
                                        captions, ...
  masks/block_XX/{stem}.npy           : uint8 (L, 256, 256) — L binary instance-mask layers
  masks/block_XX/{stem}_map.csv       : ``layer,object,num_instances,max_score,mean_score,pixels``
                                        — maps each mask layer to its object name

Each mask layer with foreground pixels becomes one ground-truth box
(min/max of the mask, clipped + small padding); the object name becomes its text
query. Layers whose name starts with one of ``exclude_prefixes`` (default
``mask_block`` — a pipeline artifact, not a real object) are dropped.

Quality filters (both on by default, see ``EoMaskDataset.__init__``):

  * ``max_coverage`` (default 0.90) — drop layers whose foreground exceeds that
    fraction of the image. ~20% of the mask layers are full-image blobs whose box
    is trivially the whole frame — a weak supervision signal.
  * ``exclude_names`` (default ``DEFAULT_STOPLIST``) — exact query names to drop:
    generic scene-level terms (``landscape``, ``terrain``, ``urban area``, ...)
    that almost never denote a real object.

The dataset is an ``IterableDataset`` that streams row-groups (10k rows each,
~150MB) and skips rows without masks, so memory stays bounded and no huge
index has to be built up front.
"""
from __future__ import annotations

import csv
import io
import os
import random
from typing import Dict, List, Optional, Sequence

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import IterableDataset

DEFAULT_EXCLUDE = ("mask_block",)

# Generic scene-level query names — almost never a real object; when they appear
# as masks they are typically full-image blobs (see mask-quality audit).
DEFAULT_STOPLIST = (
    "landscape", "rural landscape", "arid landscape", "agricultural landscape",
    "urban area", "rural area", "suburban area", "residential area",
    "residential neighborhood", "urban residential area",
    "terrain", "environment", "aerial image", "aerial view",
    "land", "surface", "surfaces", "ground", "earth",
    "vegetation", "greenery",
)

# drop mask layers covering more than this fraction of the image (full-image blobs)
DEFAULT_MAX_COVERAGE = 0.90


# --------------------------------------------------------------------------- #
# mask -> box
# --------------------------------------------------------------------------- #
def parse_mask_map(path: str) -> List[str]:
    """Object names per layer, in layer order (column ``object``)."""
    names: List[str] = []
    with open(path) as f:
        rd = csv.reader(f)
        try:
            header = next(rd)
        except StopIteration:
            return names
        if "object" in header:
            idx = header.index("object")
        else:
            idx = 1
        for row in rd:
            if len(row) > idx and row[idx].strip():
                names.append(row[idx].strip())
    return names


def mask_to_box(layer: np.ndarray, min_px: int = 4, pad_px: int = 2) -> Optional[tuple]:
    """Binary (H, W) mask -> (x0, y0, x1, y1) pixel box, padded & clipped; None if empty."""
    ys, xs = np.nonzero(layer > 0)
    if xs.size < min_px:
        return None
    h, w = layer.shape
    x0 = max(0, int(xs.min()) - pad_px)
    y0 = max(0, int(ys.min()) - pad_px)
    x1 = min(w, int(xs.max()) + 1 + pad_px)
    y1 = min(h, int(ys.max()) + 1 + pad_px)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def boxes_to_obb3(boxes: Sequence[tuple], w: int, h: int) -> torch.Tensor:
    """(x0,y0,x1,y1) pixel boxes in a w x h image -> normalised 3-corner OBB (G,3,2).

    Axis-aligned boxes are a special case of the oriented-rectangle
    representation (the head can still learn tilted boxes)."""
    from src.train.obb import canonical_rect
    if not boxes:
        return torch.zeros((0, 3, 2))
    out = []
    for x0, y0, x1, y1 in boxes:
        c = canonical_rect(np.asarray([[x0, y0], [x0, y1], [x1, y1], [x1, y0]], dtype=np.float64))
        out.append(c[:3])
    b = torch.tensor(np.stack(out, axis=0), dtype=torch.float32)
    return b / torch.tensor([w, h])


# --------------------------------------------------------------------------- #
# dataset
# --------------------------------------------------------------------------- #
class EoMaskDataset(IterableDataset):
    """Streams (image, gt_boxes, gt_queries) samples from parquet + mask dirs.

    Args:
        parquet_files   : parquet block files to read (each ~1M rows, 100 row-groups)
        masks_dir       : dir containing ``block_XX/`` mask subdirs (matched by file stem)
        image_size      : square model input size (224 for ViT-B/32 @ 7x7 grid)
        exclude_prefixes: object-name prefixes to skip (pipeline artifacts)
        exclude_names   : exact object names to skip (default ``DEFAULT_STOPLIST`` —
                          generic scene-level terms); pass ``()`` to disable
        max_coverage    : drop mask layers whose foreground exceeds this fraction of
                          the image (default 0.90); ``None`` or >= 1.0 disables
        max_boxes       : cap on gt boxes per image (keeps the largest first, by area)
        min_px          : ignore masks with fewer than this many foreground pixels
        seed            : base seed; per-worker/epoch sharding is derived from it
        max_samples     : stop after N samples (None = stream the full file set)
    """

    def __init__(
        self,
        parquet_files: Sequence[str],
        masks_dir: str,
        image_size: int = 224,
        exclude_prefixes: Sequence[str] = DEFAULT_EXCLUDE,
        exclude_names: Optional[Sequence[str]] = DEFAULT_STOPLIST,
        max_coverage: Optional[float] = DEFAULT_MAX_COVERAGE,
        max_boxes: int = 8,
        min_px: int = 4,
        seed: int = 0,
        max_samples: Optional[int] = None,
    ):
        super().__init__()
        self.parquet_files = [str(p) for p in parquet_files]
        self.masks_dir = masks_dir
        self.image_size = image_size
        self.exclude_prefixes = tuple(exclude_prefixes)
        self.exclude_names = frozenset(exclude_names if exclude_names is not None else DEFAULT_STOPLIST)
        self.max_coverage = float(max_coverage) if max_coverage is not None and max_coverage < 1.0 else None
        self.max_boxes = int(max_boxes)
        self.min_px = int(min_px)
        self.seed = int(seed)
        self.max_samples = max_samples
        self.epoch = 0

    # ------------------------------------------------------------- iteration
    def _units(self) -> List[tuple]:
        """(file, row_group) units — the sharding granularity."""
        units = []
        for f in self.parquet_files:
            try:
                nrg = pq.ParquetFile(f).metadata.num_row_groups
            except Exception:
                continue
            units.extend((f, rg) for rg in range(nrg))
        return units

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        units = self._units()
        # DDP: train.py sets ``rank``/``world_size`` before the DataLoader is built;
        # workers (forked) inherit them, so every rank+worker pair gets a disjoint slice.
        world = getattr(self, "world_size", 1)
        rank = getattr(self, "rank", 0)
        if info is not None:
            global_idx = rank * info.num_workers + info.id
            units = units[global_idx :: world * info.num_workers]
            wseed = self.seed * 1000 + global_idx
        else:
            units = units[rank :: world]
            wseed = self.seed * 1000 + rank
        rng = random.Random(wseed + self.epoch * 7919)
        rng.shuffle(units)

        produced = 0
        for f, rg in units:
            block = os.path.splitext(os.path.basename(f))[0]
            mdir = os.path.join(self.masks_dir, block)
            if not os.path.isdir(mdir):
                continue
            pf = pq.ParquetFile(f)
            try:
                rows = pf.read_row_group(rg, columns=["image", "img_name"]).to_pylist()
            except Exception:
                continue
            for row in rows:
                sample = self._maybe_sample(row["img_name"], row["image"], mdir)
                if sample is None:
                    continue
                yield sample
                produced += 1
                if self.max_samples is not None and produced >= self.max_samples:
                    return

    # ------------------------------------------------------------ sample build
    def _excluded(self, name: str) -> bool:
        return any(name.startswith(p) for p in self.exclude_prefixes)

    def _maybe_sample(self, img_name: str, image_bytes: bytes, mdir: str) -> Optional[Dict]:
        stem = os.path.splitext(os.path.basename(img_name))[0]
        mpath = os.path.join(mdir, stem + ".npy")
        if not os.path.isfile(mpath):
            return None
        map_path = os.path.join(mdir, stem + "_map.csv")
        if not os.path.isfile(map_path):
            return None

        try:
            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except Exception:
            return None
        try:
            masks = np.load(mpath, allow_pickle=False)
            names = parse_mask_map(map_path)
        except Exception:
            return None
        if masks.ndim != 3 or not names:
            return None

        boxes: List[tuple] = []
        queries: List[str] = []
        total_px = masks.shape[1] * masks.shape[2]
        for li in range(min(masks.shape[0], len(names))):
            nm = names[li]
            if self._excluded(nm) or nm in self.exclude_names:
                continue
            if self.max_coverage is not None and int((masks[li] > 0).sum()) > self.max_coverage * total_px:
                continue  # full-image blob — weak target
            b = mask_to_box(masks[li], min_px=self.min_px)
            if b is None:
                continue
            boxes.append(b)
            queries.append(nm)

        if not boxes:
            return None
        if len(boxes) > self.max_boxes:  # keep the largest
            order = sorted(range(len(boxes)),
                           key=lambda i: (boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]),
                           reverse=True)[: self.max_boxes]
            boxes = [boxes[i] for i in order]
            queries = [queries[i] for i in order]

        w, h = img.size
        img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
        t = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        return dict(image=t, boxes=boxes_to_obb3(boxes, w, h), queries=queries,
                    img_name=os.path.basename(img_name))
