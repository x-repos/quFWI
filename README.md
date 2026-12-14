# `quFWI`: Accelerating physics-informed neural networks for full waveform inversion using a hybrid quantum-classical finite-basis architecture

Hybrid quantum-classical Full Waveform Inversion (FWI) using FBPINNs (Finite Basis Physics-Informed Neural Networks) with JAX.

## Overview

This repository implements the acoustic FWI problem using both:
- **Classical FBPINNs** (`scripts/anomaly/fwi_classical.py`) — fully connected networks
- **Quantum-hybrid FBPINNs** (`scripts/anomaly/fwi_quantum.py`) — classical layers + variational quantum circuit (PQC)

The quantum circuit implementation (`src/qufwi/pqcs/`) is a standalone JAX module with no fbpinns dependency, enabling future comparison work (e.g., PennyLane).

## Installation

```bash
uv sync
```

This installs all dependencies including JAX with CUDA 12 GPU support. To run scripts:

```bash
uv run python scripts/anomaly/fwi_classical.py
```

## Usage

```bash
# Classical FWI
uv run python scripts/anomaly/fwi_classical.py

# Quantum-hybrid FWI
uv run python scripts/anomaly/fwi_quantum.py

# Resume from checkpoint
uv run python scripts/anomaly/fwi_classical.py --resume 200000

# Multi-GPU training: shards the training points across all visible GPUs.
# Results go to results/anomaly/{summaries,models}/fwi_classical_2gpu/ (for 2 GPUs)
CUDA_VISIBLE_DEVICES=0,1 uv run python scripts/anomaly/fwi_classical.py --multi_gpu
CUDA_VISIBLE_DEVICES=0,1 uv run python scripts/anomaly/fwi_classical.py --multi_gpu --resume 500000

# Custom run name / step count. Results live in results/anomaly/{summaries,models}/<run_name>/.
# A fresh run clears its own results directory (the default name "fwi_classical" is the
# reference run), so give experiments their own name to keep existing results intact.
uv run python scripts/anomaly/fwi_classical.py --run_name my_experiment --n_steps 50000

# Monitor training
tensorboard --logdir results/anomaly/summaries/
```

### Checkerboard benchmark

`scripts/checkerboard/` holds the scripts of the 3 x 3 checkerboard benchmark (40 Hz data):
`fwi_classical.py` and `fwi_quantum.py` for one source, and `fwi_classical_shots.py` and
`fwi_quantum_shots.py` for several sources used in sequence (one wavefield network per source,
one shared velocity network, one source per iteration). The checkerboard runs of the paper
were started through the wrapper `variant.py`. It sets the loss weight and the seed and starts
every run from the same cached training data, so that the seed changes the initial network
values only.

```bash
# Once: the first run of a one-source script writes the cached training data
# results/checkerboard/cache/specfem_data.npz (a short run is enough).
uv run python scripts/checkerboard/fwi_classical.py --run_name cache --n_steps 200

# Settings of the runs in the paper: PDE loss weight 0.01, start from step 0 with the cached
# data, reduced-precision (TensorFloat-32) GPU mode off.
export NVIDIA_TF32_OVERRIDE=0 VARIANT='{"w_pde":0.01}' FRESH=1

# One source, seed 2, 500,000 iterations. MULTI_GPU=1 shards the training points across
# all visible GPUs (the runs of the paper used two).
SEED=2 MULTI_GPU=1 QUFWI_SCRIPT=scripts/checkerboard/fwi_classical.py \
    uv run python scripts/checkerboard/variant.py cls_w001_seed2 500000
SEED=2 MULTI_GPU=1 QUFWI_SCRIPT=scripts/checkerboard/fwi_quantum.py \
    uv run python scripts/checkerboard/variant.py hyb_w001_seed2_fp 500000

# Three sources in sequence (depths 0.25, 0.40 and 0.10 km), seed 1,
# 1,500,000 iterations in total = 500,000 per source.
S=data/checkerboard/specfem_shots
export QUFWI_SHOT_DIRS=$S/z250,$S/z100,$S/z400
SEED=1 QUFWI_SCRIPT=scripts/checkerboard/fwi_classical_shots.py \
    uv run python scripts/checkerboard/variant.py cls_3shots_eq_w001_seed1 1500000
SEED=1 MULTI_GPU=1 QUFWI_SCRIPT=scripts/checkerboard/fwi_quantum_shots.py \
    uv run python scripts/checkerboard/variant.py hyb_3shots_eq_w001_seed1 1500000
```

The checkerboard data were computed with SPECFEM2D; `scripts/checkerboard/specfem/` holds the
input files and the scripts that run the simulations (see also
`data/checkerboard/specfem_shots/README.md`).

## Results

<p align="center">
<img src="results/anomaly/plots/l1_and_velocity.png" width="420">
</p>

**Anomaly benchmark.** **(a)** True velocity model with the source (star) and the receivers (triangles). **(b)** Homogeneous initial model. **(c)** Velocity model of the quantum-hybrid FBPINN after 70,000 iterations. **(d)** L1 velocity error against the iteration for three seeds of the classical FBPINN (blue), of the quantum-hybrid FBPINN (red) and of a classical FBPINN of the same size (black), and for 15 classical hyperparameter variants (gray).

<p align="center">
<img src="results/anomaly/plots/metrics_losses.png" width="420">
</p>

**Training loss on the anomaly benchmark.** Total loss and its weighted terms for **(a)** the classical FBPINN (500,000 iterations) and **(b)** the quantum-hybrid FBPINN (70,000 iterations), against the iteration on logarithmic axes.

<p align="center">
<img src="results/checkerboard/plots/true_and_inverted.png" width="420">
</p>

**Checkerboard benchmark.** **(a)** True velocity model. **(b)** Homogeneous initial model. **(c)** Classical FBPINN and **(d)** quantum-hybrid FBPINN after 500,000 iterations; *R* is the recovered share of the pattern amplitude.

<p align="center">
<img src="results/checkerboard/plots/three_sources.png" width="420">
</p>

**Checkerboard benchmark with three sources used in sequence.** **(a)** True velocity model with the three sources. **(b)** Quantum-hybrid FBPINN after 500,000 iterations per source. **(c)** L1 velocity error (solid line) and recovered share *R* (dashed line) against the number of iterations per source.

## Repository layout

```
data/                    SPECFEM synthetic seismic data (inputs, tracked)
  anomaly/specfem/       anomaly benchmark
  checkerboard/
    specfem/             checkerboard benchmark, one source
    specfem_shots/       checkerboard benchmark, three sources (one simulation per source)
results/                 all outputs; local except the files listed below
  anomaly/
    summaries/<run>/     TensorBoard events, metrics.npz, figures, physical fields
    models/<run>/        checkpoints (model_<step>.jax)
    cache/               preprocessed SPECFEM data (specfem_data.npz)
    logs/                logs written by scripts/anomaly/run_*.sh
    plots/               paper figures
  checkerboard/plots/    paper figures
  pennylane/             PQC-vs-PennyLane benchmark data and figure
scripts/
  anomaly/               FWI training: fwi_classical.py, fwi_quantum.py, variants/,
                         run_local.sh, run_slurm.sh
  checkerboard/          checkerboard benchmark: one-source and multi-source training scripts,
                         the run wrapper variant.py, specfem/ (SPECFEM2D inputs and run scripts)
  pennylane/             benchmarks comparing the custom PQC against PennyLane
src/qufwi/
  paths.py               repository layout: data and results roots
  fbpinns/               core FBPINNs framework (merged classical + quantum)
  pqcs/                  standalone PQC library (JAX only, no fbpinns dependency)
```

Under `results/` only the paper figures and the reference runs `fwi_classical` and
`fwi_classical_multigpu` are tracked (see `.gitignore`); every other run is local.
To write outputs elsewhere, e.g. a scratch filesystem on a cluster, set
`QUFWI_RESULTS_DIR` (and `QUFWI_DATA_DIR` for the inputs) before running a script.

## Dependencies

Managed via `pyproject.toml` and `uv.lock`. Core dependencies:

- JAX >= 0.8 (with CUDA 12)
- Optax >= 0.2
- NumPy, SciPy, Matplotlib, TensorboardX

## Citation
Please cite the following if you use quFWI in your research
```bash
@misc{nguyen2026acceleratingphysicsinformedneuralnetworks,
      title={Accelerating physics-informed neural networks for full waveform inversion using a hybrid quantum-classical finite-basis architecture}, 
      author={Hoang Anh Nguyen and Divakar Vashisth and Ali Tura},
      year={2026},
      eprint={2606.01110},
      archivePrefix={arXiv},
      primaryClass={physics.geo-ph},
      url={https://arxiv.org/abs/2606.01110}, 
}
```
