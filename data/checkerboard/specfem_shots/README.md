# Checkerboard data for the runs with three sources

Three SPECFEM2D simulations of the 3 x 3 checkerboard model, one per source, with the same
receivers and snapshot times as `data/checkerboard/specfem` (source time function with
`f0 = 40` Hz, amplitude factor `-18.0d9`). Each folder holds `event1/seismograms`,
`event1/wavefields` and the SPECFEM input files of that simulation in `DATA_used/`.

| Folder | SPECFEM source position (m) | Source in the inversion domain (km) | Depth (km) |
|--------|-----------------------------|-------------------------------------|------------|
| `z400` | `xs = 500`, `zs = 400`      | `x = 0.35`, `z = 0.35`              | 0.10       |
| `z250` | `xs = 500`, `zs = 250`      | `x = 0.35`, `z = 0.20`              | 0.25       |
| `z100` | `xs = 500`, `zs = 100`      | `x = 0.35`, `z = 0.05`              | 0.40       |

The inversion domain is the SPECFEM domain without the absorbing layers: `x = xs - 0.15 km`,
`z = zs - 0.05 km`, with the free surface at `z = 0.45 km`.

Each simulation was made with

```bash
scripts/checkerboard/specfem/run_multi.sh 40 OUT_DIR -18.0d9 "500.,ZS"
```

for `ZS` = 100, 250 and 400. The runs with three sources read the folders in the order
`z250`, `z100`, `z400` (see the README in the repository root).
