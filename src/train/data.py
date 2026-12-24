"""Keyword-mask datasets. Every sample is
   image (3,S,S) float [0,1] | masks (G,M,M) float [0,1] | keywords [G] | present {all keywords}

Two on-disk formats:
  * JSONL manifest, one per line: {"image": path, "masks": path.npy, "keywords": [..]}
    (masks: (L,H,W), one layer per keyword; paths relative to the manifest)
  * your parquet layout: block_XX.parquet + masks/block_XX/{stem}.npy + {stem}_map.csv
"""
import ast
import csv
import io
import json
import os
import random
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from torch.utils.data import IterableDataset, get_worker_info

STOPLIST = frozenset("""landscape|rural landscape|arid landscape|agricultural landscape|urban area|
rural area|suburban area|residential area|residential neighborhood|urban residential area|terrain|
environment|aerial image|aerial view|land|surface|surfaces|ground|earth|vegetation|greenery""".replace("\n", "").split("|"))


def clean(word):
    return " ".join(str(word).lower().replace("_", " ").split())


def _find_mask_dir(roots, stem):
    """Locate the mask dir for a parquet stem: exact match, else a dir sharing the
    trailing numeric suffix (image-00 -> mask-00). roots: candidate mask dirs, tried
    in order; the first hit wins."""
    suffix = stem.rsplit("-", 1)[-1] if "-" in stem else stem
    for root in roots:
        if os.path.isdir(os.path.join(root, stem)):
            return root, stem
        try:
            names = os.listdir(root)
        except OSError:
            continue
        cands = sorted(n for n in names
                       if os.path.isdir(os.path.join(root, n)) and n.endswith(suffix))
        if cands:
            return root, cands[0]
    return None, None


class KeywordMaskDataset(IterableDataset):
    def __init__(self, manifest=None, parquet=None, masks_dir=None, image_size=448, mask_size=112,
                 train=True, rank=0, world=1, seed=0, exclude=(), max_instances=100,
                 min_pixels=4, max_coverage=0.9, split_instances=False):
        if bool(manifest) == bool(parquet):
            raise ValueError("give exactly one of manifest / parquet")
        if parquet and not masks_dir:
            raise ValueError("parquet input needs masks_dir")
        self.image_size, self.mask_size, self.train = image_size, mask_size, train
        self.rank, self.world, self.seed = rank, world, seed
        self.exclude = frozenset(map(clean, exclude))
        self.max_instances, self.min_pixels = max_instances, min_pixels
        self.max_coverage, self.split_instances = max_coverage, split_instances
        self.manifest, self.masks_dir = manifest, masks_dir
        if manifest:
            with open(manifest) as f:
                self.records = [json.loads(l) for l in f if l.strip()]
            if not self.records:
                raise ValueError(f"{manifest} is empty")
            self.units = [(i, min(i + 64, len(self.records))) for i in range(0, len(self.records), 64)]
        else:
            import pyarrow.parquet as pq
            self.units = []
            for f in parquet:
                stem = Path(f).stem
                # a masks/ dir next to the parquet wins; the given masks_dir is the fallback
                roots = [str(Path(f).parent / "masks")] if (Path(f).parent / "masks").is_dir() else []
                if masks_dir:
                    roots.append(str(masks_dir))
                root, mdir = _find_mask_dir(roots, stem)
                if mdir is None:
                    warnings.warn(f"no mask dir for {f} under {roots}; skipping file")
                    continue
                self.units += [(str(f), root, mdir, g)
                               for g in range(pq.ParquetFile(f).metadata.num_row_groups)]
            if not self.units:
                raise ValueError("no parquet row groups with a matching mask directory")

    def _records(self, unit):
        """-> list of (id, image path or bytes, mask path, keywords path or list)."""
        if self.manifest:
            root = Path(self.manifest).parent
            return [(r.get("image"), str(root / r["image"]), str(root / r["masks"]), r["keywords"])
                    for r in self.records[unit[0]:unit[1]]]
        import pyarrow.parquet as pq
        f, root, mdir, group = unit
        pf = pq.ParquetFile(f)
        cols = pf.schema_arrow.names
        img_col = next((c for c in ("image", "image_bytes") if c in cols), None)
        name_col = next((c for c in ("img_name", "file_name") if c in cols), None)
        if img_col is None or name_col is None:
            raise ValueError(f"{f}: need image/img_name or image_bytes/file_name columns, got {cols}")
        rows = pf.read_row_group(group, columns=[img_col, name_col]).to_pylist()
        # keywords: per-stem {stem}_map.csv (block_XX layout) or one block-level
        # {maskdir}.csv with file_name,key_elements (datav layout)
        kwmap = None
        block_csv = os.path.join(root, mdir + ".csv")
        if os.path.isfile(block_csv):
            kwmap = {}
            with open(block_csv, newline="") as fh:
                for r in csv.DictReader(fh):
                    kwmap[r["file_name"]] = r.get("key_elements") or "[]"
        out = []
        for r in rows:
            base = os.path.join(root, mdir, Path(r[name_col]).stem)
            if not os.path.isfile(base + ".npy"):
                continue
            if kwmap is not None:
                try:
                    kws = ast.literal_eval(kwmap.get(r[name_col], "[]"))
                except (ValueError, SyntaxError):
                    kws = []
                keywords = [str(k) for k in kws] if isinstance(kws, (list, tuple)) else []
            else:
                keywords = base + "_map.csv"
            out.append((r[name_col], r[img_col], base + ".npy", keywords))
        return out

    def _load(self, image, mask_path, keywords):
        if isinstance(keywords, str):
            with open(keywords, newline="") as f:
                keywords = [row["object"] for row in csv.DictReader(f)]  # keeps empty rows aligned
        names = [clean(k) for k in keywords]
        masks = np.load(mask_path, allow_pickle=False)
        if masks.ndim != 3 or len(masks) != len(names):
            raise ValueError(f"masks {masks.shape} do not match {len(names)} keywords")
        img = Image.open(io.BytesIO(image) if isinstance(image, bytes) else image).convert("RGB")
        img = img.resize((self.image_size,) * 2, Image.BILINEAR)
        img = torch.from_numpy(np.array(img, dtype=np.float32) / 255).permute(2, 0, 1)
        kept = []  # (area, mask, keyword)
        for layer, name in zip(masks > 0, names):
            if (not name or name in STOPLIST or name in self.exclude or name.startswith("mask block")
                    or layer.mean() > self.max_coverage):
                continue
            if self.split_instances:
                lab, n = ndimage.label(layer)
                parts = [lab == j for j in range(1, n + 1)]
            else:
                parts = [layer]
            kept += [(int(p.sum()), p, name) for p in parts if p.sum() >= self.min_pixels]
        kept.sort(key=lambda x: -x[0])
        kept = kept[:self.max_instances]
        if kept:
            m = torch.from_numpy(np.stack([k[1] for k in kept])).float()[None]
            m = F.interpolate(m, (self.mask_size,) * 2, mode="area")[0]  # soft: small objects survive
        else:
            m = torch.zeros(0, self.mask_size, self.mask_size)
        # "present" also lists dropped/excluded words so they are never used as negatives
        return dict(image=img, masks=m, keywords=[k[2] for k in kept],
                    present=sorted({n for n in names if n}))

    @staticmethod
    def _augment(s, rng):
        dims = [d for d in (-1, -2) if rng.random() < 0.5]
        k = rng.randrange(4)
        for key in ("image", "masks"):
            x = s[key].flip(dims) if dims else s[key]
            s[key] = torch.rot90(x, k, (-2, -1)).contiguous()
        return s

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        shard, nshards = self.rank * nw + wid, self.world * nw
        if not self.train:  # one deterministic pass (evaluation: rank 0, no sharding by GPU)
            shard, nshards = wid, nw
        epoch, errors = 0, 0
        while True:
            order = list(self.units)
            if self.train:
                random.Random(self.seed + epoch).shuffle(order)  # SAME order on every shard
            by_unit = len(order) >= nshards
            mine = order[shard::nshards] if by_unit else order
            rng = random.Random(self.seed * 1000 + shard + epoch * 100_003)
            produced = 0
            for unit in mine:
                try:
                    records = self._records(unit)
                except Exception as e:
                    warnings.warn(f"cannot read unit {unit}: {e}")
                    continue
                if not by_unit:
                    records = records[shard::nshards]
                if self.train:
                    rng.shuffle(records)
                for rid, image, mask_path, keywords in records:
                    try:
                        s = self._load(image, mask_path, keywords)
                    except Exception as e:
                        errors += 1
                        if errors <= 5 or errors % 1000 == 0:
                            warnings.warn(f"bad sample {rid} ({errors} so far): {e}")
                        continue
                    if not s["keywords"]:
                        continue
                    produced += 1
                    yield self._augment(s, rng) if self.train else s
            if not self.train:
                return
            if not produced:
                raise RuntimeError(f"shard {shard} found no usable samples; check paths/filters")
            epoch += 1


def collate(batch):
    return dict(image=torch.stack([s["image"] for s in batch]),
                **{k: [s[k] for s in batch] for k in ("masks", "keywords", "present")})