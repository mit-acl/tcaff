#!/bin/bash
# Real data: open Kimera-Multi subset in DATA (/data, see fetch_kimera_subset.sh). FastSAM on the
# CPU takes the most time; detections that are already in OUT are used again.
# Arguments go to kimera_align.py, for example: --set tcaff.h_diff=1 tcaff.wh_scale_diff=4
# Exit code: 0 if the run reaches its end; STRICT=1: 0 only if criterion C4 passes.
set -eu -o pipefail
DATA="${DATA:-/data}"
OUT="${OUT:-/out}"
IMGSZ="${IMGSZ:-256}"
cd "$(dirname "$0")/.."
for r in sparkal1 sparkal2; do
    [ -s "$OUT/$r.json" ] || python3 docker/kimera_detect.py --data "$DATA" --robot "$r" \
        --imgsz "$IMGSZ" --out "$OUT/$r.json" 2>&1 | { grep --line-buffered -v "Speed\|^$\|^0:" || true; }
done
python3 docker/kimera_align.py --data "$DATA" --out "$OUT" "$@" | tee "$OUT/kimera_align.log"
if [ "${STRICT:-0}" = 1 ]; then
    grep -q '^\[C4\].*PASS$' "$OUT/kimera_align.log"
fi
