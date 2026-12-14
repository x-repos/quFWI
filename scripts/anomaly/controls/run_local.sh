#!/bin/bash
# R2-1 controls: the hybrid with the PQC replaced by a classical head, run one after another on the local GPU.
# Usage: scripts/anomaly/controls/run_local.sh [N_STEPS] [control ...]   (default: 200000, pqc_linear pqc_mlp)
SCRIPTS_DIR="$(cd "$(dirname "$0")/.." && pwd)"
RESULTS_DIR="$(cd "$SCRIPTS_DIR/../.." && pwd)/results/anomaly"
mkdir -p "$RESULTS_DIR/logs/controls"

N_STEPS="${1:-200000}"; shift
CONTROLS="${*:-pqc_linear pqc_mlp}"

setsid nohup bash -c '
cd "'"$SCRIPTS_DIR"'"
for m in '"$CONTROLS"'; do
    echo "=== Starting $m, '"$N_STEPS"' steps ($(date)) ==="
    uv run python controls/${m}.py --n_steps '"$N_STEPS"' > "'"$RESULTS_DIR"'/logs/controls/${m}.log" 2>&1
    echo "=== Finished $m, exit $? ($(date)) ==="
done
echo "All done."
' > "$RESULTS_DIR/logs/controls/run_all.log" 2>&1 < /dev/null &

echo "PID: $!"
echo "Progress: tail -f $RESULTS_DIR/logs/controls/run_all.log"
