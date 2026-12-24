"""Decoder-free open-vocabulary segmenter on a CLIP ViT.

  image 448 -> ViT-L -> layers 6/12/18/24 -> fuse + trans. conv -> pixel feats F (256x112x112)
                     -> last-layer tokens (1024) -> mask MLP (1024x256)
                                                 -> class head (1024x768) . text (Kx768)
                                                 -> objectness (1024x1)
  mask_k = mask_embed_k . F      (computed only for the tokens that are needed)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
PRIOR = math.log(0.01 / 0.99)  # initial sigmoid output of 0.01 for rare positives


def norm(c):
    return nn.GroupNorm(32 if c % 32 == 0 else 1, c)


class PixelDecoder(nn.Module):
    def __init__(self, width, dim, n_levels, mask_size):
        super().__init__()
        self.mask_size = mask_size
        self.lateral_norm = nn.ModuleList(nn.LayerNorm(width) for _ in range(n_levels))
        self.lateral = nn.ModuleList(nn.Linear(width, dim) for _ in range(n_levels))
        # +2 coordinate channels: helps separate identical-looking instances
        self.fuse = nn.Sequential(nn.Conv2d(dim + 2, dim, 3, padding=1), norm(dim), nn.GELU())
        self.up = nn.Sequential(
            nn.ConvTranspose2d(dim, dim, 2, stride=2), norm(dim), nn.GELU(),
            nn.ConvTranspose2d(dim, dim, 2, stride=2), norm(dim), nn.GELU())
        self.out = nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1), norm(dim), nn.GELU(),
                                 nn.Conv2d(dim, dim, 1))

    def forward(self, levels, grid):
        x = sum(l(n(t)) for l, n, t in zip(self.lateral, self.lateral_norm, levels))
        b, _, c = x.shape
        x = x.transpose(1, 2).reshape(b, c, *grid)
        ys, xs = (torch.linspace(-1, 1, s, device=x.device, dtype=x.dtype) for s in grid)
        coords = torch.stack(torch.meshgrid(ys, xs, indexing="ij"))[None].expand(b, -1, -1, -1)
        x = self.up(self.fuse(torch.cat([x, coords], 1)))
        x = F.interpolate(x, (self.mask_size,) * 2, mode="bilinear", align_corners=False)
        return self.out(x)


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, o))


class OVSegmenter(nn.Module):
    def __init__(self, clip, layers=(6, 12, 18, 24), dim=256, mask_size=112, freeze_backbone=True,
                 conv_stem=False, unfreeze_text=False):
        super().__init__()
        clip = clip.float()
        vcfg = clip.config.vision_config
        n, width = vcfg.num_hidden_layers, vcfg.hidden_size
        if not all(1 <= l <= n for l in layers) or layers[-1] != n:
            raise ValueError(f"layers {layers} must lie in 1..{n} and end at {n}")
        self.clip, self.layers, self.dim = clip, tuple(layers), dim
        self.patch = vcfg.patch_size
        self.freeze_backbone = freeze_backbone
        clip.requires_grad_(False)
        if not freeze_backbone:
            clip.vision_model.requires_grad_(True)
        # text tower is frozen by design (TextCache relies on it); --unfreeze-text opts out
        self.unfreeze_text = unfreeze_text
        if unfreeze_text:
            clip.text_model.requires_grad_(True)

        self.pixel = PixelDecoder(width, dim, len(layers), mask_size)
        self.mask_mlp = mlp(width, dim, dim)
        self.mask_bias = nn.Parameter(torch.tensor(-2.0))
        # class head starts as a copy of CLIP's own visual projection
        self.class_head = nn.Linear(width, clip.config.projection_dim, bias=False)
        with torch.no_grad():
            self.class_head.weight.copy_(clip.visual_projection.weight)
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.class_bias = nn.Parameter(torch.tensor(PRIOR))
        self.objectness = mlp(width, dim, 1)
        nn.init.constant_(self.objectness[-1].bias, PRIOR)
        # optional high-res conv stem on the raw image, merged into the pixel field:
        # gives the decoder true-resolution edge/local cues the 32x32 token grid cannot express
        self.stem = None
        if conv_stem:
            self.stem = nn.Sequential(
                nn.Conv2d(3, dim, 3, stride=2, padding=1), norm(dim), nn.GELU(),
                nn.Conv2d(dim, dim, 3, stride=2, padding=1), norm(dim), nn.GELU(),
                nn.Conv2d(dim, dim, 1))

        self._feats = {}
        for l in self.layers:
            clip.vision_model.encoder.layers[l - 1].register_forward_hook(self._hook(l))

    def _hook(self, key):
        def fn(_module, _inp, out):
            self._feats[key] = out[0] if isinstance(out, tuple) else out
        return fn

    def train(self, mode=True):
        super().train(mode)
        self.clip.text_model.eval()
        if self.freeze_backbone:
            self.clip.eval()
        return self

    def forward(self, image):
        """image: (B,3,H,W) float in [0,1]."""
        h, w = image.shape[-2:]
        if h % self.patch or w % self.patch:
            raise ValueError(f"image size {(h, w)} must be divisible by patch size {self.patch}")
        mean = image.new_tensor(CLIP_MEAN).view(1, 3, 1, 1)
        std = image.new_tensor(CLIP_STD).view(1, 3, 1, 1)
        grid = (h // self.patch, w // self.patch)
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_backbone):
            self.clip.vision_model(pixel_values=(image - mean) / std, interpolate_pos_encoding=True)
        levels = [self._feats[l][:, 1:] for l in self.layers]  # drop CLS
        self._feats.clear()
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_backbone):
            tokens = self.clip.vision_model.post_layernorm(levels[-1])
        pixel = self.pixel(levels, grid)
        if self.stem is not None:
            s = self.stem(image)
            if s.shape[-2:] != pixel.shape[-2:]:
                s = F.interpolate(s, pixel.shape[-2:], mode="bilinear", align_corners=False)
            pixel = pixel + s
        return dict(
            pixel=pixel,                                                          # (B,C,M,M)
            mask_emb=self.mask_mlp(tokens),                                  # (B,T,C)
            class_emb=F.normalize(self.class_head(tokens).float(), dim=-1),  # (B,T,D)
            objectness=self.objectness(tokens).squeeze(-1),                  # (B,T)
            grid=grid,
            mask_bias=self.mask_bias,
            scale=self.log_scale.clamp(max=math.log(100.0)).exp(),
            class_bias=self.class_bias)

    def encode_text(self, input_ids, attention_mask):
        # no @no_grad here: with --unfreeze-text the loss must flow through the text tower
        out = self.clip.text_model(input_ids=input_ids, attention_mask=attention_mask)
        eos = attention_mask.sum(1) - 1  # requires right padding
        h = out.last_hidden_state[torch.arange(len(input_ids), device=input_ids.device), eos]
        return F.normalize(self.clip.text_projection(h).float(), dim=-1)


class TextCache:
    """keyword -> embedding. Exact while the text tower is frozen; with --unfreeze-text the
    tower trains, so caching is disabled and every call re-encodes."""

    def __init__(self, model, tokenizer, template, device, max_items=200_000, cache=True):
        if "{}" not in template:
            raise ValueError("template must contain {}")
        tokenizer.padding_side = "right"
        self.model, self.tok, self.template = model, tokenizer, template
        self.device, self.max_items, self.cache, self.cache_enabled = device, max_items, {}, cache

    def _encode(self, words):
        out = {}
        for i in range(0, len(words), 256):
            chunk = words[i:i + 256]
            enc = self.tok([self.template.format(w) for w in chunk], padding=True,
                            truncation=True, max_length=77, return_tensors="pt")
            emb = self.model.encode_text(enc["input_ids"].to(self.device),
                                         enc["attention_mask"].to(self.device))
            for w, e in zip(chunk, emb.cpu()):
                out[w] = e
        return out

    def __call__(self, words):
        if not self.cache_enabled:
            emb = self._encode(list(dict.fromkeys(words)))
            return torch.stack([emb[w] for w in words]).to(self.device)
        missing = [w for w in dict.fromkeys(words) if w not in self.cache]
        if len(self.cache) + len(missing) > self.max_items:
            self.cache.clear()
            missing = list(dict.fromkeys(words))
        self.cache.update(self._encode(missing))
        return torch.stack([self.cache[w] for w in words]).to(self.device)


def mask_logits(pixel, emb, bias):
    """pixel (C,M,M), emb (N,C) -> (N,M,M) in float32."""
    c, h, w = pixel.shape
    out = emb.float() @ pixel.float().reshape(c, h * w)
    return (out / math.sqrt(c) + bias.float()).reshape(len(emb), h, w)


@torch.no_grad()
def predict(out, i, text, score_thresh=0.3, topk=300, nms_iou=0.5, max_det=100):
    """Detections for image i: (masks (N,M,M) bool, scores (N,), class ids (N,))."""
    logits = out["scale"].float() * (out["class_emb"][i] @ text.T) + out["class_bias"].float()
    prob = (logits.sigmoid() * out["objectness"][i].float().sigmoid()[:, None]).sqrt()
    scores, flat = prob.flatten().topk(min(topk, prob.numel()))
    keep = scores >= score_thresh
    scores, flat = scores[keep], flat[keep]
    tok, cls = flat // len(text), flat % len(text)
    uniq, inv = tok.unique(return_inverse=True)
    m = mask_logits(out["pixel"][i], out["mask_emb"][i][uniq], out["mask_bias"]).sigmoid()[inv]
    binary = m > 0.5
    area = binary.flatten(1).sum(1)
    quality = (m * binary).flatten(1).sum(1) / area.clamp(min=1)
    scores = scores * quality
    order = scores.argsort(descending=True)
    order = order[area[order] > 0]
    flatm = binary.flatten(1).float()
    inter = flatm @ flatm.T
    iou = inter / (area[:, None] + area[None] - inter).clamp(min=1)
    kept = []
    for j in order.tolist():
        if all(cls[j] != cls[k] or iou[j, k] <= nms_iou for k in kept):
            kept.append(j)
            if len(kept) == max_det:
                break
    kept = torch.tensor(kept, dtype=torch.long, device=scores.device)
    return binary[kept], scores[kept], cls[kept]