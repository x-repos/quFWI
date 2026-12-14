#!/bin/bash
# Run SPECFEM2D (CPU) for the checkerboard model and collect the training data.
#
# Usage: scripts/checkerboard/specfem/run.sh F0 OUT_DIR [FACTOR]
#   F0       dominant frequency of the Ricker source (Hz)
#   FACTOR   source amplitude factor (default: the value in DATA/SOURCE)
#   OUT_DIR  where event1/{seismograms,wavefields} are written; the SPECFEM run itself
#            happens in OUT_DIR/run (copy of DATA/ with f0 set, plus OUTPUT_FILES/)

set -euo pipefail

SPECFEM_DIR="${SPECFEM_DIR:-/home/x/Programs/specfem2d}"
SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
F0="$1"
OUT="$(mkdir -p "$2" && cd "$2" && pwd)"
FACTOR="${3:-}"
RUN="$OUT/run"

rm -rf "$RUN" "$OUT/event1"
mkdir -p "$RUN/DATA" "$RUN/OUTPUT_FILES" "$OUT/event1/seismograms" "$OUT/event1/wavefields"
cp "$SRC_DIR"/DATA/{Par_file,SOURCE,STATIONS,interfaces_flat.dat} "$RUN/DATA/"
sed -i "s/^f0 .*/f0                              = ${F0}/" "$RUN/DATA/SOURCE"
[ -n "$FACTOR" ] && sed -i "s/^factor .*/factor                          = ${FACTOR}/" "$RUN/DATA/SOURCE"
sed -i 's/^GPU_MODE .*/GPU_MODE                        = .false./' "$RUN/DATA/Par_file"
python3 "$SRC_DIR/generate_tomo.py" "$RUN/DATA/tomo_checkerboard.dat"

cd "$RUN"
grep -E "^(f0|factor)" DATA/SOURCE
echo "=== xmeshfem2D ==="
mpirun -np 1 "$SPECFEM_DIR/bin/xmeshfem2D" > OUTPUT_FILES/output_mesher.txt
echo "=== xspecfem2D ==="
mpirun -np 1 "$SPECFEM_DIR/bin/xspecfem2D" > OUTPUT_FILES/output_solver.txt

cp OUTPUT_FILES/AA.S*.BXX.semd OUTPUT_FILES/AA.S*.BXZ.semd "$OUT/event1/seismograms/"
for ts in 0002000 0002300 0005000; do
    for c in "OUTPUT_FILES/wavefield${ts}_01_000.txt" "OUTPUT_FILES/wavefield${ts}_01.txt"; do
        [ -f "$c" ] && { cp "$c" "$OUT/event1/wavefields/wavefield${ts}_01_000.txt"; break; }
    done
done
for c in OUTPUT_FILES/wavefield_grid_for_dumps_000.txt OUTPUT_FILES/wavefield_grid_for_dumps.txt; do
    [ -f "$c" ] && { cp "$c" "$OUT/event1/wavefields/wavefield_grid_for_dumps_000.txt"; break; }
done
echo "Seismograms: $(ls "$OUT/event1/seismograms" | wc -l), wavefields: $(ls "$OUT/event1/wavefields" | wc -l) -> $OUT/event1"
