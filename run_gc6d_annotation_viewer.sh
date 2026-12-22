#!/usr/bin/env bash
# Web viewer for the fixed GraspClutter6D part + material annotations (cvat_fixed/ on the Extreme SSD).
#
#   bash run_gc6d_annotation_viewer.sh                # build (CPU, ~1 min), then serve
#   bash run_gc6d_annotation_viewer.sh --build-only   # rebuild after the annotations change
#   bash run_gc6d_annotation_viewer.sh --serve-only   # serve what was built
#
# The server binds 127.0.0.1:$PORT only (default 8767), so it is not reachable from the network. On
# your own machine forward the port, with VS Code's Ports tab or `ssh -N -L 8767:127.0.0.1:8767 <server>`,
# then open http://127.0.0.1:8767/ . Ctrl-C stops it. SRC is only read; everything goes to OUT.
set -euo pipefail
cd "$(dirname "$0")"

SRC=${SRC:-"/media/ennovatex/Extreme SSD/Graspclutter6D_part_material/cvat_fixed"}
OUT=${OUT:-results/gc6d_cvat_fixed_viewer}
PORT=${PORT:-8767}
MODE=${1:-}
case "$MODE" in ""|--build-only|--serve-only) ;; *) echo "usage: $0 [--build-only | --serve-only]"; exit 2;; esac

source ./pixi_setup.sh >/dev/null       # TMPDIR + caches on /scratch2, never on the full /
PY=$PWD/.pixi/envs/default/bin/python

if [ "$MODE" != --serve-only ]; then
  "$PY" viz_gc6d_annotations.py --src "$SRC" --out "$OUT"
fi
[ "$MODE" = --build-only ] && exit 0
[ -f "$OUT/index.html" ] || { echo "no $OUT/index.html yet: run without --serve-only first"; exit 1; }
echo "serving $OUT on http://127.0.0.1:$PORT/  (Ctrl-C to stop)"
exec "$PY" -m http.server "$PORT" --bind 127.0.0.1 --directory "$OUT"
