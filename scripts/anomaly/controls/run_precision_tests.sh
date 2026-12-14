#!/bin/bash
# Precision vs architecture tests (R2-1 + float64 question), run one after another on the local GPU.
#   A   : classical FBPINN in float64            (compare: classical float32 seeds 0-2)
#   B   : control (PQC -> linear head), float64  (compare: hybrid float64 seeds 0-2), resumed from step 5,000
#   B32 : control (PQC -> linear head), float32  (compare: B)
# Stage 1 takes every run to 30k steps (where the hybrid first reaches L1 <= 0.0285); stage 2 extends them.
SCRIPTS_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOGS="$(cd "$SCRIPTS_DIR/../.." && pwd)/results/anomaly/logs/precision"
mkdir -p "$LOGS"
setsid nohup bash -c '
cd "'"$SCRIPTS_DIR"'"
run() { name=$1; shift
    echo "=== Starting $name: $* ($(date)) ==="
    uv run python "$@" >> "'"$LOGS"'/${name}.log" 2>&1
    echo "=== Finished $name, exit $? ($(date)) ==="; }
run B32 controls/pqc_linear.py --float32 --n_steps 30000 --run_name pqc_linear_f32
run B   controls/pqc_linear.py --resume 30000
run A   fwi_classical.py --float64 --n_steps 30000 --run_name fwi_classical_f64
run B32 controls/pqc_linear.py --float32 --resume 70000 --run_name pqc_linear_f32
run B   controls/pqc_linear.py --resume 70000
run A   fwi_classical.py --float64 --resume 100000 --run_name fwi_classical_f64
echo "All done."
' > "$LOGS/run_all.log" 2>&1 < /dev/null &
echo "PID: $!"
