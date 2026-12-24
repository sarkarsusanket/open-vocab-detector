#!/usr/bin/env bash
# Quick status for the night training run. Usage: ./monitor_training.sh [follow]
RUN=/home/susanket/ovod/runs/ovseg_datav12
LOG=$RUN/log.jsonl
if [ ! -f "$LOG" ]; then echo "no log yet at $LOG"; exit 1; fi

echo "== processes =="
pgrep -af "train[.]py.*ovseg_datav12" | head -4 || echo "NOT RUNNING"
echo "== gpus =="
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "== latest train metrics =="
grep -v ap50 "$LOG" | tail -3
echo "== latest val (ap50) =="
grep ap50 "$LOG" | tail -3
echo "== checkpoints =="
ls -la "$RUN"/*.pt 2>/dev/null | awk '{print $5, $9}'
echo "== rate / ETA =="
python - "$LOG" <<'EOF'
import json, sys, time
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
tr = [r for r in rows if "loss" in r]
if not tr:
    print("no train rows yet"); sys.exit()
last = tr[-1]
rate = last["step"] / max(last["sec"], 1)
eta_h = (150000 - last["step"]) / max(rate, 1e-9) / 3600
print(f"step {last['step']}/150000  loss={last['loss']:.3f}  matched_iou={last.get('matched_iou', 0):.3f}  "
      f"{rate:.1f} steps/s  ETA {eta_h:.1f} h")
EOF
