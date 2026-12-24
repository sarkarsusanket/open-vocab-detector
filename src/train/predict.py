"""python predict.py --checkpoint out/best.pt --image x.jpg --keywords "building" "swimming pool" """
import argparse

import numpy as np
import torch
from PIL import Image

try:
    from .model import TextCache, predict
    from .train import build_model, build_tokenizer, load_trainable
except ImportError:
    from model import TextCache, predict
    from train import build_model, build_tokenizer, load_trainable


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--keywords", nargs="+", required=True)
    p.add_argument("--threshold", type=float, default=0.3)
    p.add_argument("--out", default="overlay.png")
    p.add_argument("--model-id", help="override the backbone path stored in the checkpoint")
    args = p.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = dict(ckpt["config"])
    cfg["model_id"] = args.model_id or cfg["model_id"]
    model = build_model(cfg).to(device).eval()
    load_trainable(model, ckpt["model"])
    text = TextCache(model, build_tokenizer(cfg["model_id"]), cfg["template"], device)

    original = Image.open(args.image).convert("RGB")
    size = cfg["image_size"]
    x = torch.from_numpy(np.array(original.resize((size, size), Image.BILINEAR), dtype=np.float32) / 255)
    with torch.no_grad():
        out = model(x.permute(2, 0, 1)[None].to(device))
    masks, scores, cls = predict(out, 0, text(args.keywords), score_thresh=args.threshold)

    canvas = np.array(original, dtype=np.float32)
    rng = np.random.default_rng(0)
    for mask, score, c in zip(masks.cpu(), scores.tolist(), cls.tolist()):
        m = np.array(Image.fromarray(mask.numpy().astype(np.uint8) * 255).resize(original.size)) > 127
        canvas[m] = 0.5 * canvas[m] + 0.5 * rng.integers(0, 256, 3)
        print(f"{args.keywords[c]}\t{score:.3f}\t{int(m.sum())} px")
    Image.fromarray(canvas.astype(np.uint8)).save(args.out)
    print(f"{len(scores)} detections -> {args.out}")


if __name__ == "__main__":
    main()