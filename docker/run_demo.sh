#!/bin/bash
# Demo on simulated data. The default is short; FULL=1 runs all simulated criteria (about 1 h).
# Settings: OUT (/out), SEEDS, MOT_SEEDS, DURATION (s), WHICH (C2,C3,C3b,C5), STRICT.
#
# Exit code: 0 if the working parts work, that is, the installation, criterion C1 (demo.py) and a
# comparison that runs to its end. STRICT=1: 0 only if every criterion that was run passes.
set -u
OUT="${OUT:-/out}"
if [ "${FULL:-0}" = 1 ]; then
    SEEDS="${SEEDS:-10}"; WHICH="${WHICH:-C2,C3,C3b,C5}"
else
    SEEDS="${SEEDS:-2}"; WHICH="${WHICH:-C2}"
fi
MOT_SEEDS="${MOT_SEEDS:-3}"
DURATION="${DURATION:-120}"
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
cd "$HERE/.." || exit 1
PARAMS=demo/params/tcaff_mot_dataset.yaml
WORKING=0

echo "[demo] 1/3 installation"
python3 - <<'PY' || WORKING=1
import clipperpy
import plot_utils
import robotdatapy
import tcaff.fastsam3D.fastsam3D
import tcaff.mot.multi_object_tracker
import tcaff.tcaff.tcaff_manager
print("[demo] tcaff, robotdatapy, plot_utils, FastSAM and clipperpy", clipperpy.__version__, "import")
PY

echo "[demo] 2/3 released demo.py on a simulated four-robot data set, ${DURATION} s"
python3 docker/make_dataset.py --params "$PARAMS" --out "$WORK/set" --duration "$DURATION" || exit 1
TCAFF_MOT_DATASET="$WORK/set" python3 demo/demo.py --params "$PARAMS" \
    --output "$OUT/tcaff_mot_dataset.png" > "$OUT/demo_py.log" 2>&1
echo "[demo] demo.py exit code $?"
grep -A6 "Final results" "$OUT/demo_py.log" || tail -n 15 "$OUT/demo_py.log"
python3 docker/check_demo.py "$OUT/demo_py.log" | tee "$OUT/c1.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || WORKING=1

echo "[demo] 3/3 TCAFF against single CLIPPER solutions, simulated robots, ${SEEDS} seed(s)"
python3 docker/compare_sim.py --which "$WHICH" --seeds "$SEEDS" --mot-seeds "$MOT_SEEDS" \
    --duration "$DURATION" --out "$OUT" 2>&1 | grep --line-buffered -v "cv_bridge" | tee "$OUT/compare_sim.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || WORKING=1

echo "[demo] criteria, limits fixed before the first run:"
cat "$OUT/c1.log" "$OUT/compare_sim.log" | grep -E '^\[C[0-9]\].*(PASS|FAIL)$' | sed 's/^/  /'
FAILED=$(cat "$OUT/c1.log" "$OUT/compare_sim.log" | grep -cE '^\[C[0-9]\].*FAIL$')
for c in C2 C3 C5; do
    case ",$WHICH," in *",$c,"*) ;; *) echo "  [$c] not run (FULL=1 runs it)";; esac
done
echo "  [C4] real data, separate: docker/run_kimera.sh"
[ "$WORKING" -eq 0 ] && echo "[demo] working parts: OK" || echo "[demo] working parts: FAIL"
if [ "${STRICT:-0}" = 1 ] && [ "$FAILED" -gt 0 ]; then
    echo "[demo] STRICT=1: $FAILED criteria failed"
    exit 1
fi
exit "$WORKING"
