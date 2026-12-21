"""Load the frozen CLIP ViT-B/32 backbone from the open-vlm Lightning checkpoint.

The architecture class lives in ``/home/susanket/open-vlm/src/model.py``
(``OpenAICLIP`` + ``build_model_from_state_dict`` + ``load_clip_checkpoint_state_dict``).
We load that single file by path with ``importlib`` so its ``src`` package does not
collide with this repo's ``src`` package, and so the import happens only when the
user has already chosen the GPU (that module pins ``CUDA_VISIBLE_DEVICES`` via
``setdefault`` at import time).
"""
from __future__ import annotations

import importlib.util
import os
from typing import Union
from pathlib import Path

DEFAULT_REPO = os.environ.get("OPEN_VLM_REPO", "/home/susanket/open-vlm")


def load_clip_module(repo: str = DEFAULT_REPO):
    """Import ``<repo>/src/model.py`` as a standalone module (no package collision)."""
    path = os.path.join(repo, "src", "model.py")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} not found (set OPEN_VLM_REPO to the open-vlm repo)")
    spec = importlib.util.spec_from_file_location("_openvlm_clip_model", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_frozen_clip(
    ckpt_path: Union[str, Path],
    repo: str = DEFAULT_REPO,
    freeze: bool = True,
):
    """Build the OpenAICLIP (ViT-B/32) from a Lightning checkpoint.

    With ``freeze=True`` (default) all backbone parameters get
    ``requires_grad=False`` (train heads only); with ``freeze=False`` the whole
    model is trainable (end-to-end fine-tuning).
    Call this *after* setting ``CUDA_VISIBLE_DEVICES``.
    """
    mod = load_clip_module(repo)
    sd = mod.load_clip_checkpoint_state_dict(str(ckpt_path))
    clip = mod.build_model_from_state_dict(sd)
    clip.eval()
    if freeze:
        for p in clip.parameters():
            p.requires_grad_(False)
    return clip
