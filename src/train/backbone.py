"""Backbones for the OWL-ViT heads.

Two flavours:

* ``load_frozen_clip`` — the legacy OpenAICLIP ViT-B/32 from the open-vlm
  Lightning ``last.ckpt`` (open-vlm repo, see below).
* ``load_hf_clip`` — a Hugging Face ``CLIPModel`` (e.g. laion CLIP-ViT-L/14,
  DataComp.XL) wrapped in :class:`_HFClipAdapter`, which exposes the same
  interface ``OwlViTDetector`` was written against:

      forward_image(image, return_patches=True) -> (cls, patches (B, T, D))
      forward_text(input_ids, attention_mask)   -> (Q, D)

  The adapter projects the vision encoder's patch tokens through
  ``visual_projection`` (1024-d hidden -> 768-d joint space, dropping CLS),
  so heads see the same kind of embeddings as with the open-vlm backbone.
  HF's ``CLIPVisionEmbeddings`` interpolates position embeddings to the input
  resolution, so 448px input works without retraining the embeddings
  (32x32 = 1024 tokens for patch 14). ``get_text_features`` already applies
  ``text_projection`` and L2-normalises.
"""

from __future__ import annotations

import importlib.util
import os
from typing import Optional, Tuple, Union
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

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


class _HFClipAdapter(nn.Module):
    """Expose a Hugging Face ``CLIPModel`` through the open-vlm-style interface.

    Attributes used by callers: ``embed_dim`` (projection dim, e.g. 768),
    ``patch_size`` (e.g. 14). The underlying model is kept as ``self.model``
    so every parameter still lives under ``clip.*`` in ``OwlViTDetector``
    (the train loop's head/backbone param-group split relies on that).
    """

    def __init__(self, clip_model):
        super().__init__()
        self.model = clip_model
        cfg = clip_model.config
        self.embed_dim = int(cfg.projection_dim)
        self.patch_size = int(cfg.vision_config.patch_size)

    def forward_image(self, image: torch.Tensor,
                      return_patches: bool = False) -> Tuple[torch.Tensor, ...]:
        """(B,3,H,W) -> (B,D) cls features, or (cls, patches (B,T,D)) if asked."""
        if not return_patches:
            return self.model.get_image_features(pixel_values=image)
        native = int(self.model.config.vision_config.image_size)
        interp = image.shape[-1] != native or image.shape[-2] != native
        hidden = self.model.vision_model(
            pixel_values=image, interpolate_pos_encoding=interp).last_hidden_state
        # Drop CLS, project raw vision hidden -> joint space. NOTE: do NOT
        # apply post_layernorm here — HF applies it only to the CLS pooler
        # output, and the detection heads are trained on these unnormalized
        # features (applying it halves matched IoU for a trained checkpoint).
        # Side effect: post_layernorm gets no gradient in unfrozen runs;
        # acceptable single-GPU, would need handling if DDP is ever used.
        patches = self.model.visual_projection(hidden[:, 1:, :])
        return hidden[:, :1], patches

    def forward_text(self, input_ids: torch.Tensor,
                     attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """(Q,L) token ids -> (Q,D) projected + L2-normalised text embeddings.

        Pools the last non-pad (EOS) hidden state and applies
        ``text_projection`` explicitly — transformers 5.x's
        ``get_text_features`` returns a pooled-output object whose tensor
        field varies, so the manual path keeps this stable.
        """
        out = self.model.text_model(input_ids=input_ids,
                                    attention_mask=attention_mask)
        if attention_mask is None:
            idx = torch.full((input_ids.shape[0],), input_ids.shape[1] - 1,
                             device=input_ids.device, dtype=torch.long)
        else:
            idx = attention_mask.sum(1) - 1
        eos = out.last_hidden_state[torch.arange(input_ids.shape[0],
                                                 device=input_ids.device), idx]
        return F.normalize(self.model.text_projection(eos), dim=-1)


def load_hf_clip(
    model_id: Union[str, Path],
    freeze: bool = True,
):
    """Load a Hugging Face ``CLIPModel`` (local dir or hub id) via the adapter.

    With ``freeze=True`` (default) all backbone parameters get
    ``requires_grad=False`` (train heads only); with ``freeze=False`` the whole
    model is trainable. Call this *after* choosing the GPU.
    """
    from transformers import CLIPModel

    clip = _HFClipAdapter(CLIPModel.from_pretrained(str(model_id)))
    clip.eval()
    if freeze:
        for p in clip.parameters():
            p.requires_grad_(False)
    return clip
