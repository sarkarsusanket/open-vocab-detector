#!/usr/bin/env python
"""Interactive mask explorer for the ovseg open-vocabulary segmenter.

Given a location name (la_2, manhattan, ...): fetch the ESRI Wayback mosaic, run the
segmenter over every tile, and serve a web page where you can

  * see ALL detected masks over the imagery (one distinct colour + thick border each),
  * click an object -> find the K most similar objects in the whole mosaic
    (object-to-object, via pooled CLIP class embeddings),
  * type a query -> find the K most similar objects (open-vocab, text tower).

Usage:
    python scripts/segmentation_explorer.py [--port 8022] [--gpu 1] [--max-masks 6000]
then open http://localhost:8022
"""
import argparse
import base64
import hashlib
import io
import json
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

REPO = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np                                        # noqa: E402
import torch                                                 # noqa: E402
from PIL import Image                                         # noqa: E402
from scipy import ndimage                                       # noqa: E402

sys.path.insert(0, str(REPO / "src" / "train"))

# ------------------------------- config -------------------------------
CKPT = REPO / "runs" / "ovseg_datav12" / "best.pt"
BACKBONE = "/data/susanket/vlm/checkpoints/region-vit-l14/hf-layout-step15000"
TILE_URL_TMPL = ("https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/"
                  "WMTS/1.0.0/default028mm/MapServer/tile/{release_id}/{zoom}/{y}/{x}")
WAYBACK_RELEASES = {3026: 2014, 239: 2018, 45134: 2022, 26334: 2026}
TILE_CACHE = REPO / "runs" / "wayback_cache"          # shared with the notebook
TILE_SIZE = 256
MODEL_PX = 448                                          # model input (patch 14 -> 32x32 tokens)
DEFAULT_OBJ = 0.15
DEFAULT_K = 50

RAW_LOCATIONS = {
    "manhattan": {"top_left": (42.37849583369029, -71.04230645648772),
                  "bottom_right": (42.3602141529977, -70.99470886897842)},
    "manhattan_2": {"top_left": (42.37912634651354, -71.10564716190132),
                    "bottom_right": (42.37536967873321, -71.09543703374825)},
    "la": {"top_left": (33.908523629626536, -118.20248077947053),
           "bottom_right": (33.8880365675152, -118.17900936443247)},
    "la_2": {"top_left": (33.895977759168304, -118.23766231533472),
             "bottom_right": (33.88863994206477, -118.22375342543438)},
    "austin": {"top_left": (30.275569636223256, -97.76157733083943),
               "bottom_right": (30.262672480853897, -97.73168745067963)},
    "sf_downtown": {"top_left": (37.8020, -122.4210), "bottom_right": (37.7840, -122.3880)},
    "chicago_loop": {"top_left": (41.8860, -87.6420), "bottom_right": (41.8690, -87.6120)},
    "seattle_dt": {"top_left": (47.6180, -122.3520), "bottom_right": (47.6000, -122.3220)},
    "london_canary_wharf": {"top_left": (51.5120, -0.0360), "bottom_right": (51.4970, -0.0040)},
    "tokyo_shibuya": {"top_left": (35.6670, 139.7140), "bottom_right": (35.6510, 139.6880)},
    "bengaluru_mg_road": {"top_left": (12.9820, 77.5920), "bottom_right": (12.9670, 77.6180)},
}

_CFG = dict(max_masks=6000)

# ------------------------------- model -------------------------------
_state = {}
_lock = threading.Lock()


def load_model():
    """Load the segmenter + text cache once (thread-safe)."""
    if "model" in _state:
        return _state["model"], _state["text"]
    with _lock:
        if "model" in _state:
            return _state["model"], _state["text"]
        from train import build_model, build_tokenizer, load_trainable
        from model import TextCache, mask_logits
        ck = torch.load(CKPT, map_location="cpu", weights_only=True)
        cfg = dict(ck["config"])
        cfg["model_id"] = BACKBONE
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = build_model(cfg).to(device).eval()
        load_trainable(model, ck["model"])
        text = TextCache(model, build_tokenizer(BACKBONE), cfg["template"], device)
        _state.update(model=model, text=text, device=device, mask_logits=mask_logits)
        return model, text


# ------------------------------- wayback -------------------------------
def _lonlat_to_tile_frac(lat, lon, z):
    n = 2.0 ** z
    return ((lon + 180.0) / 360.0 * n,
            (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n)


def _fetch_tile(url, retries=3, timeout=20):
    TILE_CACHE.mkdir(parents=True, exist_ok=True)
    path = TILE_CACHE / (hashlib.md5(url.encode()).hexdigest() + ".png")
    if path.is_file():
        try:
            return Image.open(path).convert("RGB")
        except Exception:
            path.unlink(missing_ok=True)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                if resp.status == 200 and (data := resp.read()):
                    tmp = path.with_suffix(".tmp")
                    tmp.write_bytes(data)
                    os.replace(tmp, path)
                    return Image.open(io.BytesIO(data)).convert("RGB")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
        except Exception:
            pass
        time.sleep(1.5 ** attempt)
    return None


def fetch_extent_mosaic(extent, zoom, release_id, max_tiles=1500, workers=16):
    min_lon, min_lat, max_lon, max_lat = extent
    x0f, y0f = _lonlat_to_tile_frac(max_lat, min_lon, zoom)
    x1f, y1f = _lonlat_to_tile_frac(min_lat, max_lon, zoom)
    n = 2 ** zoom
    x_min, x_max = max(0, int(x0f)), min(n - 1, int(x1f))
    y_min, y_max = max(0, int(y0f)), min(n - 1, int(y1f))
    nx, ny = x_max - x_min + 1, y_max - y_min + 1
    if nx * ny > max_tiles:
        raise ValueError(f"extent needs {nx * ny} tiles (> {max_tiles}); shrink the bbox")
    coords = [(x, y) for y in range(y_min, y_max + 1) for x in range(x_min, x_max + 1)]

    def job(xy):
        x, y = xy
        return (x, y), _fetch_tile(TILE_URL_TMPL.format(release_id=release_id, zoom=zoom, y=y, x=x))

    tiles = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for key, img in ex.map(job, coords):
            tiles[key] = img
    mosaic = Image.new("RGB", (nx * TILE_SIZE, ny * TILE_SIZE), (40, 40, 40))
    for (x, y), img in tiles.items():
        if img is not None:
            if img.size != (TILE_SIZE, TILE_SIZE):
                img = img.resize((TILE_SIZE, TILE_SIZE), Image.BILINEAR)
            mosaic.paste(img, ((x - x_min) * TILE_SIZE, (y - y_min) * TILE_SIZE))
    left = int(round((x0f - x_min) * TILE_SIZE))
    top = int(round((y0f - y_min) * TILE_SIZE))
    right = max(int(round((x1f - x_min) * TILE_SIZE)), left + 1)
    bottom = max(int(round((y1f - y_min) * TILE_SIZE)), top + 1)
    return mosaic.crop((left, top, right, bottom))


def split_tiles(mosaic, tile_px):
    w, h = mosaic.size
    ncols, nrows = w // tile_px, h // tile_px
    used = mosaic.crop((0, 0, ncols * tile_px, nrows * tile_px))
    tiles = [(r, c, used.crop((c * tile_px, r * tile_px, (c + 1) * tile_px, (r + 1) * tile_px)))
             for r in range(nrows) for c in range(ncols)]
    return tiles, used


# ------------------------------- colours / masks -------------------------------
def distinct_colors(n):
    import matplotlib.colors as mcolors
    return [mcolors.hsv_to_rgb(((i * 0.618033988749895) % 1.0,
                                0.9 if i % 2 == 0 else 0.55,
                                1.0 if i % 3 else 0.7)) for i in range(n)]


def mask_png(mask112, color):
    """(fill_png_b64, border_png_b64) for a (112,112) bool mask in `color` (0-1 rgb)."""
    mask = np.asarray(mask112) > 0
    border = mask & ~ndimage.binary_erosion(mask, iterations=1, border_value=1)
    out = []
    for sel in (mask, border):
        arr = np.zeros((*mask.shape, 4), np.uint8)
        arr[..., :3] = (np.array(color) * 255).astype(np.uint8)
        arr[..., 3] = np.where(sel, 255, 0)
        buf = io.BytesIO()
        Image.fromarray(arr, "RGBA").save(buf, "PNG")
        out.append(base64.b64encode(buf.getvalue()).decode())
    return out


def pooled_embedding(emb_tile, mask112):
    """Mean of the L2-normalised CLIP class embeddings of the patch tokens a mask covers."""
    tok = np.array(Image.fromarray((np.asarray(mask112) * 255).astype(np.uint8))
                   .resize((32, 32), Image.NEAREST)) > 127
    rows = emb_tile[tok.flatten()]
    if not len(rows):
        return np.zeros(emb_tile.shape[1], np.float32)
    v = rows.mean(0)
    n = np.linalg.norm(v)
    return (v / n if n > 0 else v).astype(np.float32)


# ------------------------------- per-location store -------------------------------
STORES = {}          # name -> {"obj","zoom","release_id","max_masks","store"}
_store_lock = threading.Lock()


def prepare(name, obj_thresh=DEFAULT_OBJ, zoom=18, release_id=26334, max_masks=None):
    max_masks = _CFG["max_masks"] if max_masks is None else max_masks
    with _store_lock:
        cached = STORES.get(name)
        if cached and cached["obj"] == obj_thresh and cached["zoom"] == zoom \
                and cached["release_id"] == release_id and cached["max_masks"] == max_masks:
            return cached["store"]
        model, text = load_model()
        device = _state["device"]
        mask_logits = _state["mask_logits"]
        spec = RAW_LOCATIONS[name]
        tl, br = spec["top_left"], spec["bottom_right"]
        extent = (min(tl[1], br[1]), min(tl[0], br[0]), max(tl[1], br[1]), max(tl[0], br[0]))
        mosaic = fetch_extent_mosaic(extent, zoom, release_id)
        tiles, used = split_tiles(mosaic, MODEL_PX)
        W, H = used.size
        lat_c = 0.5 * (tl[0] + br[0])
        m_per_px = 156543.03392 * math.cos(math.radians(lat_c)) / (2 ** zoom)

        recs = []          # (mask112, objectness score, class_emb tile, row, col)
        t0 = time.time()
        for s in range(0, len(tiles), 32):
            chunk = tiles[s:s + 32]
            x = torch.stack([torch.from_numpy(np.array(t[2].resize((MODEL_PX, MODEL_PX), Image.BILINEAR),
                                              dtype=np.float32) / 255).permute(2, 0, 1) for t in chunk]).to(device)
            with torch.no_grad():
                out = model(x)
            obj = out["objectness"].float().sigmoid()
            cls = out["class_emb"].float()
            for i, (row, col, _img) in enumerate(chunk):
                keep = (obj[i] > obj_thresh).nonzero(as_tuple=True)[0]
                if not len(keep):
                    continue
                m = mask_logits(out["pixel"][i].float(), out["mask_emb"][i].float()[keep],
                                out["mask_bias"]).sigmoid() > 0.5
                area = m.flatten(1).sum(1)
                sel = area > 0
                m, keep, area = m[sel], keep[sel], area[sel]
                if not len(m):
                    continue
                flat = m.flatten(1).float()
                inter = flat @ flat.T
                iou = inter / (area[:, None] + area[None] - inter).clamp(min=1)
                order = area.argsort(descending=True)
                kept_local = []
                for j in order.tolist():
                    if all(iou[j, k] <= 0.5 for k in kept_local):
                        kept_local.append(j)
                emb_tile = cls[i].cpu().numpy()
                for j in kept_local:
                    recs.append((m[j].cpu().numpy(), float(obj[i][keep[j]].item()), emb_tile, row, col))
        recs.sort(key=lambda r: -r[1])
        recs = recs[:max_masks]
        colors = distinct_colors(len(recs))

        def _encode(idx_rec):
            idx, (mask, score, emb_tile, row, col) = idx_rec
            fill, border = mask_png(mask, colors[idx])
            return (dict(id=idx, row=row, col=col, score=round(score, 4),
                         area=int(np.asarray(mask).sum()), fill=fill, border=border),
                    pooled_embedding(emb_tile, mask))

        with ThreadPoolExecutor(max_workers=16) as ex:
            encoded = list(ex.map(_encode, enumerate(recs)))
        payload = [e[0] for e in encoded]
        embs = [e[1] for e in encoded]
        emb = np.stack(embs).astype(np.float32) if embs else np.zeros((0, 768), np.float32)
        # centre the CLIP "cone": subtract the location-mean direction, re-normalise, so
        # object-to-object similarities span a meaningful range instead of all ~1
        mu = emb.mean(0, keepdims=True) if len(emb) else np.zeros((1, 768), np.float32)
        emb = emb - mu
        emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
        buf = io.BytesIO()
        used.save(buf, "PNG")
        store = dict(name=name, obj=obj_thresh, zoom=zoom, release_id=release_id,
                     max_masks=max_masks, mosaic_bytes=buf.getvalue(),
                     mosaic_size=(W, H), tile_px=MODEL_PX, m_per_px=m_per_px,
                     extent=extent, n_tiles=len(tiles), masks=payload, emb=emb, mu=mu,
                     prep_s=round(time.time() - t0, 1))
        STORES[name] = dict(obj=obj_thresh, zoom=zoom, release_id=release_id,
                            max_masks=max_masks, store=store)
        return store


_HIT = {}   # (name, obj) -> {mask_id: bool array} click-hit-test cache


def hit_test(name, store, x, y):
    """Id of the highest-objectness mask containing mosaic point (x, y), or None."""
    arrs = _HIT.setdefault((name, store["obj"]), {})
    tile = store["tile_px"]
    best = None
    for d in store["masks"]:
        x0, y0 = d["col"] * tile, d["row"] * tile
        if not (x0 <= x < x0 + tile and y0 <= y < y0 + tile):
            continue
        lx = min(111, int((x - x0) * 112 / tile))
        ly = min(111, int((y - y0) * 112 / tile))
        arr = arrs.get(d["id"])
        if arr is None:
            arr = np.array(Image.open(io.BytesIO(base64.b64decode(d["fill"]))).split()[-1]) > 127
            arrs[d["id"]] = arr
        if arr[ly, lx]:
            if best is None or d["score"] > best["score"]:
                best = d
    return None if best is None else best["id"]


def _topk(sims, k, exclude_id=None):
    k = min(k, len(sims))
    if k == 0:
        return []
    idx = np.argpartition(-sims, k - 1)[:k]
    idx = idx[np.argsort(-sims[idx])]
    if exclude_id is not None:
        idx = [int(i) for i in idx if int(i) != exclude_id][:k]
    return [dict(id=int(i), sim=round(float(sims[i]), 4)) for i in idx]


# ------------------------------- http -------------------------------
HTML = """<!doctype html><html><head><meta charset="utf">
<title>ovseg mask explorer</title><style>
 body{margin:0;font-family:Helvetica,Arial,sans-serif;background:#0f172a;color:#e2e8f0;display:flex;height:100vh}
 #side{width:340px;padding:14px;overflow-y:auto;background:#111827;border-right:1px solid #1f2937;box-sizing:border-box}
 #main{flex:1;overflow:auto;display:flex;align-items:flex-start;justify-content:center;padding:10px}
 h1{font-size:16px;margin:0 0 10px}label{font-size:12px;color:#94a3b8;display:block;margin:10px 0 3px}
 select,input[type=text]{width:100%;box-sizing:border-box;background:#1e293b;color:#e2e8f0;border:1px solid #334155;
   border-radius:6px;padding:6px;font-size:13px}
 button{background:#2563eb;color:#fff;border:0;border-radius:6px;padding:7px 12px;font-size:13px;cursor:pointer;margin-top:8px}
 button:hover{background:#1d4ed8}button.ghost{background:#334155}
 #status{font-size:12px;color:#94a3b8;margin-top:8px;white-space:pre-wrap}
 #results{margin-top:10px;font-size:12px}
 .row{display:flex;justify-content:space-between;gap:6px;padding:3px 6px;border-radius:4px;cursor:pointer}
 .row:hover{background:#1e293b}
 canvas{image-rendering:pixelated;max-width:100%;height:auto;cursor:crosshair;background:#000}
 .hint{font-size:11px;color:#64748b;margin-top:6px;line-height:1.5}
</style></head><body>
<div id="side">
 <h1>ovseg mask explorer</h1>
 <label>location</label><select id="loc"></select>
 <label>objectness threshold (text-free proposals)</label><input type="text" id="obj" value="0.15">
 <button id="load">load location</button>
 <label>find by query (open-vocab)</label>
 <input type="text" id="q" placeholder="swimming pool, road, tree...">
 <button id="search">find top-K similar</button>
 <label>K = <span id="kv">50</span></label><input type="range" id="k" min="1" max="500" value="50" style="width:100%">
 <button id="clear" class="ghost">clear highlights</button>
 <div id="status">pick a location and press load</div>
 <div id="results"></div>
 <div class="hint">click any mask on the map to find objects similar to it (object-to-object).
 Each object has its own colour; search results are drawn bold with thick borders.</div>
</div>
<div id="main"><canvas id="cv"></canvas></div>
<script>
const $=id=>document.getElementById(id);
async function j(url){const r=await fetch(url);if(!r.ok)throw new Error((await r.text()).slice(0,200));return r.json();}
let masks=[],byId=new Map(),fillImgs=new Map(),borderImgs=new Map(),results=new Map(),selId=null,curLoc=null,tilePx=448;

fetch("/api/locations").then(r=>r.json()).then(names=>{
  const s=$("loc");names.forEach(n=>{const o=document.createElement("option");o.value=o.textContent=n;s.appendChild(o);});
});

$("load").onclick=loadLocation;
$("loc").onchange=loadLocation;
$("search").onclick=runQuery;
$("q").onkeydown=e=>{if(e.key==="Enter")runQuery();};
$("k").oninput=()=>$("kv").textContent=$("k").value;
$("clear").onclick=()=>{results.clear();selId=null;redraw();$("results").innerHTML="";setStatus("highlights cleared");};

function setStatus(t){$("status").textContent=t;}

async function loadLocation(){
  const name=$("loc").value,obj=parseFloat($("obj").value)||0.15;
  curLoc=name;results.clear();selId=null;masks=[];byId=new Map();fillImgs.clear();borderImgs.clear();
  setStatus("preparing "+name+" (fetching wayback tiles + running the segmenter)...");
  $("results").innerHTML="";
  const t0=performance.now();
  let data;
  try{data=await j("/api/location/"+encodeURIComponent(name)+"?obj="+obj);}
  catch(e){setStatus("error: "+e.message);return;}
  masks=data.masks;tilePx=data.tile_px;
  masks.forEach(m=>byId.set(m.id,m));
  const cv=$("cv");cv.width=data.mosaic_size[0];cv.height=data.mosaic_size[1];
  const ctx=cv.getContext("2d");ctx.imageSmoothingEnabled=false;
  const bg=new Image();
  bg.onload=()=>{ctx.drawImage(bg,0,0);};
  bg.src="/api/location/"+encodeURIComponent(name)+"/mosaic.png?t="+Date.now();
  let loaded=0;
  masks.forEach(m=>{
    const im=new Image();
    im.onload=()=>{loaded++;fillImgs.set(m.id,im);
      if(loaded%250===0||loaded===masks.length)setStatus(`loaded ${loaded}/${masks.length} masks`);
      ctx.globalAlpha=0.30;ctx.drawImage(im,m.col*tilePx,m.row*tilePx,tilePx,tilePx);ctx.globalAlpha=1;};
    im.src="data:image/png;base64,"+m.fill;
  });
  setStatus(`loaded ${masks.length} masks in ${((performance.now()-t0)/1000).toFixed(1)}s `+
    `(z${data.zoom} ${data.year} | ${data.m_per_px.toFixed(2)} m/px | ${data.n_tiles} tiles | obj>${obj})`);
  renderResults([]);
}

function redraw(){
  const ctx=$("cv").getContext("2d");
  for(const id of results.keys()){
    const m=byId.get(id);if(!m)continue;
    const f=fillImgs.get(id),b=borderImgs.get(id);
    if(f){ctx.globalAlpha=0.55;ctx.drawImage(f,m.col*tilePx,m.row*tilePx,tilePx,tilePx);ctx.globalAlpha=1;}
    if(b){ctx.drawImage(b,m.col*tilePx,m.row*tilePx,tilePx,tilePx);}
  }
  if(selId!=null){
    const m=byId.get(selId);
    if(m){ctx.strokeStyle="#ffffff";ctx.lineWidth=3;
      ctx.strokeRect(m.col*tilePx+1,m.row*tilePx+1,tilePx-2,tilePx-2);}
  }
}

function loadBorders(ids){
  ids.forEach(id=>{
    if(borderImgs.has(id))return;
    const m=byId.get(id);if(!m)return;
    const im=new Image();im.onload=()=>{borderImgs.set(id,im);redraw();};
    im.src="data:image/png;base64,"+m.border;
  });
}

$("cv").addEventListener("click",async e=>{
  const cv=$("cv"),r=cv.getBoundingClientRect();
  const x=Math.floor((e.clientX-r.left)*cv.width/r.width);
  const y=Math.floor((e.clientY-r.top)*cv.height/r.height);
  if(!curLoc)return;
  let d;try{d=await j(`/api/location/${encodeURIComponent(curLoc)}/hit?x=${x}&y=${y}`);}
  catch(err){setStatus("hit error: "+err.message);return;}
  if(d.id==null){setStatus("no mask at that point");selId=null;redraw();return;}
  selId=d.id;setStatus(`clicked mask #${d.id} (objectness ${d.score}) — finding similar...`);
  const k=parseInt($("k").value);
  let res;try{res=await j(`/api/location/${encodeURIComponent(curLoc)}/similar?mask_id=${d.id}&k=${k}`);}
  catch(err){setStatus("similar error: "+err.message);return;}
  showResults(res.results,`similar to mask #${d.id}`);
});

async function runQuery(){
  if(!curLoc){setStatus("load a location first");return;}
  const q=$("q").value.trim();if(!q){setStatus("type a query");return;}
  const k=parseInt($("k").value);
  setStatus(`querying "${q}" ...`);
  let res;try{res=await j(`/api/location/${encodeURIComponent(curLoc)}/query?q=${encodeURIComponent(q)}&k=${k}`);}
  catch(err){setStatus("query error: "+err.message);return;}
  showResults(res.results,`query "${q}"`);
}

function showResults(list,label){
  results.clear();
  list.forEach(r=>results.set(r.id,r));
  loadBorders(list.map(r=>r.id));
  redraw();
  renderResults(list,label);
  setStatus(`${label}: ${list.length} masks`);
}

function renderResults(list,label){
  const box=$("results");box.innerHTML="";
  if(!list.length){box.innerHTML=label?`<div class="hint">${label}: 0 masks</div>`:"";return;}
  const head=document.createElement("div");head.className="hint";head.textContent=label+` — top ${list.length}`;
  box.appendChild(head);
  list.slice(0,200).forEach(r=>{
    const m=byId.get(r.id);if(!m)return;
    const div=document.createElement("div");div.className="row";
    div.innerHTML=`<span>#${r.id}</span><span>sim ${r.sim.toFixed(3)}</span><span>obj ${m.score.toFixed(3)}</span><span>${m.area}px</span>`;
    div.onclick=()=>{selId=r.id;redraw();};
    box.appendChild(div);
  });
}
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            self._route(u.path, q)
        except Exception as e:
            self._send(500, json.dumps(dict(error=f"{type(e).__name__}: {e}")))

    def _route(self, path, q):
        if path == "/":
            self._send(200, HTML, "text/html; charset=utf-8")
        elif path == "/api/locations":
            self._send(200, json.dumps(list(RAW_LOCATIONS)))
        elif path.startswith("/api/location/"):
            parts = path.strip("/").split("/")
            name = parts[2]
            if name not in RAW_LOCATIONS:
                self._send(404, json.dumps(dict(error=f"unknown location {name!r}")))
                return
            store = prepare(name, obj_thresh=float(q.get("obj", DEFAULT_OBJ)),
                            max_masks=int(q.get("max_masks", _CFG["max_masks"])))
            sub = parts[3] if len(parts) > 3 else None
            if sub is None:
                self._send(200, json.dumps(dict(
                    name=name, zoom=store["zoom"], year=WAYBACK_RELEASES.get(store["release_id"], "?"),
                    m_per_px=store["m_per_px"], n_tiles=store["n_tiles"],
                    mosaic_size=store["mosaic_size"], tile_px=store["tile_px"],
                    obj=store["obj"], n_masks=len(store["masks"]), masks=store["masks"])))
            elif sub == "mosaic.png":
                self._send(200, store["mosaic_bytes"], "image/png")
            elif sub == "hit":
                self._send(200, json.dumps(dict(id=hit_test(name, store, float(q.get("x", -1)), float(q.get("y", -1))))))
            elif sub == "similar":
                emb = store["emb"]
                mid = int(q.get("mask_id", -1))
                if not len(emb) or not (0 <= mid < len(emb)):
                    self._send(200, json.dumps(dict(results=[])))
                    return
                sims = emb @ emb[mid]
                self._send(200, json.dumps(dict(results=_topk(sims, int(q.get("k", DEFAULT_K)), exclude_id=mid))))
            elif sub == "query":
                emb = store["emb"]
                text = q.get("q", "").strip()
                if not len(emb) or not text:
                    self._send(200, json.dumps(dict(results=[])))
                    return
                _, text_cache = load_model()
                qv = text_cache([text])[0].float().cpu().numpy()
                qv = qv - store["mu"][0]
                qv = qv / (np.linalg.norm(qv) + 1e-9)
                sims = emb @ qv
                self._send(200, json.dumps(dict(results=_topk(sims, int(q.get("k", DEFAULT_K))))))
            else:
                self._send(404, json.dumps(dict(error="not found")))
        else:
            self._send(404, json.dumps(dict(error="not found")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8022)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--max-masks", type=int, default=6000)
    args = ap.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    _CFG["max_masks"] = args.max_masks
    load_model()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"ovseg explorer on http://{args.host}:{args.port}  (locations: {', '.join(RAW_LOCATIONS)})")
    srv.serve_forever()


if __name__ == "__main__":
    main()
