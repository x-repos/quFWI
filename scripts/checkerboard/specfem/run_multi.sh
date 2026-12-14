#!/bin/bash
# Run SPECFEM2D (CPU) for the checkerboard model with several sources fired at the same time (one simulation, summed
# wavefield), and collect the training data in the same layout as run.sh. Everything except the sources is run.sh's
# set-up (DATA/Par_file, STATIONS, tomography model); every source is a copy of DATA/SOURCE with its own position.
#
# Usage: scripts/checkerboard/specfem/run_multi.sh F0 OUT_DIR FACTOR "XS1,ZS1 XS2,ZS2 ..."
#   F0       dominant frequency of the source time function (Hz), the same for every source
#   OUT_DIR  where event1/{seismograms,wavefields} are written; the SPECFEM run itself happens in OUT_DIR/run
#   FACTOR   source amplitude factor, the same for every source (e.g. -18.0d9, the value of the 40 Hz data)
#   last     source positions in SPECFEM coordinates (m, z up), e.g. "500.,100. 500.,250. 500.,450."
# With one position this gives the same run as run.sh F0 OUT_DIR FACTOR when the position is 500.,250.

set -euo pipefail

SPECFEM_DIR="${SPECFEM_DIR:-/home/x/Programs/specfem2d}"
SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
F0="$1"
OUT="$(mkdir -p "$2" && cd "$2" && pwd)"
FACTOR="$3"
read -ra POS <<< "$4"
NSRC=${#POS[@]}
RUN="$OUT/run"

rm -rf "$RUN" "$OUT/event1"
mkdir -p "$RUN/DATA" "$RUN/OUTPUT_FILES" "$OUT/event1/seismograms" "$OUT/event1/wavefields"
cp "$SRC_DIR"/DATA/{Par_file,STATIONS,interfaces_flat.dat} "$RUN/DATA/"
: > "$RUN/DATA/SOURCE"
for p in "${POS[@]}"; do
    xs="${p%,*}"; zs="${p#*,}"
    sed -e "s/^xs .*/xs                              = ${xs}/" \
        -e "s/^zs .*/zs                              = ${zs}/" \
        -e "s/^f0 .*/f0                              = ${F0}/" \
        -e "s/^factor .*/factor                          = ${FACTOR}/" "$SRC_DIR/DATA/SOURCE" >> "$RUN/DATA/SOURCE"
    echo >> "$RUN/DATA/SOURCE"
done
sed -i "s/^NSOURCES .*/NSOURCES                        = ${NSRC}/" "$RUN/DATA/Par_file"
sed -i 's/^GPU_MODE .*/GPU_MODE                        = .false./' "$RUN/DATA/Par_file"
python3 "$SRC_DIR/generate_tomo.py" "$RUN/DATA/tomo_checkerboard.dat"

cd "$RUN"
grep -E "^NSOURCES" DATA/Par_file
grep -E "^(xs|zs|f0|factor)" DATA/SOURCE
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
