#!/bin/bash
# Run the 15 classical hyperparameter variants one after another on the local GPU.
# Usage: scripts/anomaly/variants/run_local.sh [variant ...]   (default: all 15)
SCRIPTS_DIR="$(cd "$(dirname "$0")/.." && pwd)"
RESULTS_DIR="$(cd "$SCRIPTS_DIR/../.." && pwd)/results/anomaly"
mkdir -p "$RESULTS_DIR/logs/variants"

VARIANTS="${*:-alpha10x2 alpha10x3 alpha20x3 alpha40x3 alpha40x5 alpha60x3 lr5e4 lr5e5 overlap50 wpde01_wbc01 wpde1_wbc1 phi16x2 sub3x2x3 phi64x3 sub8x4x8}"

setsid nohup bash -c '
cd "'"$SCRIPTS_DIR"'"
for m in '"$VARIANTS"'; do
    echo "=== Starting $m ($(date)) ==="
    uv run python variants/${m}.py > "'"$RESULTS_DIR"'/logs/variants/${m}.log" 2>&1
    echo "=== Finished $m, exit $? ($(date)) ==="
done
echo "All done."
' > "$RESULTS_DIR/logs/variants/run_all.log" 2>&1 < /dev/null &

echo "PID: $!"
echo "Progress: tail -f $RESULTS_DIR/logs/variants/run_all.log"
