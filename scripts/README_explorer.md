# ovseg mask explorer

Interactive web page for exploring the open-vocab segmenter's masks on live ESRI Wayback imagery.

## Run
```bash
python scripts/segmentation_explorer.py --port 8022 [--gpu 1] [--max-masks 6000]
# open http://localhost:8022
```

## What it does
- **Location dropdown** (la_2, manhattan, austin, ...): fetches the Wayback mosaic for the
  extent (tiles disk-cached under `runs/wayback_cache/`, shared with the notebook), runs the
  segmenter over every 448px tile, and shows **all** detected masks — one distinct colour +
  thick border per object (the style from the notebook).
- **Click any mask** on the map → object-to-object search: the K most similar objects in the
  whole mosaic (cosine similarity of pooled CLIP class embeddings, mean-centred to kill the
  CLIP "cone" so similarities are meaningful).
- **Type a query** ("swimming pool", "road", ...) → open-vocab search: the K most similar
  objects via the frozen CLIP text tower.
- **Objectness threshold** input re-runs the text-free proposal stage (lower = more masks).
- **K slider** controls how many results each search returns; the side panel lists
  id / similarity / objectness / area, clickable.

## Notes
- Masks are tile-local (objects straddling a tile boundary appear as two masks — same
  limitation as training/eval).
- Search quality reflects the model: best val AP50 ≈ 0.10, so text-query similarities are low
  (~0.5 after centring) and tiny masks can top queries — compare within a query, use area to judge.
- `--max-masks` caps stored detections per location (memory guard; each mask is a 112² bool).
- Locations live in `RAW_LOCATIONS` at the top of the script — add your own (lat, lon) pair.
