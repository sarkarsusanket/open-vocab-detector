"""ovseg: decoder-free open-vocabulary segmenter (CLIP ViT backbone + light heads).

Works both as a package (``import src.train`` / ``python -m src.train.train``)
and as flat scripts run from inside this directory (``python train.py ...``).
"""
try:
    from .model import OVSegmenter, TextCache, mask_logits, predict  # noqa: F401
    from .data import KeywordMaskDataset, collate, clean  # noqa: F401
    from .loss import compute_loss  # noqa: F401
except ImportError:  # flat/script context: this dir is not imported as a package
    from model import OVSegmenter, TextCache, mask_logits, predict  # noqa: F401
    from data import KeywordMaskDataset, collate, clean  # noqa: F401
    from loss import compute_loss  # noqa: F401
