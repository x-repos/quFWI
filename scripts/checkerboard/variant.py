"""Wrapper for short what-if runs on x's GPU (scratch only).
usage: variant.py NAME TOTAL_STEPS ; env: QUFWI_SCRIPT (training script), VARIANT (json of constants to change),
SOBOL_SEED (fresh PDE points when != 0), SEED (network start values), FRESH=1 (start from step 0 with the cached training data instead of resuming)."""
import os, sys, json, importlib.util
os.environ['XLA_FLAGS'] = '--xla_gpu_enable_command_buffer='
os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', '.75')   # as in the gpu4 main run
import numpy as np, scipy.stats.qmc as qmc
_Sobol = qmc.Sobol
_SS = int(os.environ.get("SOBOL_SEED", "0"))
def _S(d, *a, seed=None, **k): return _Sobol(d, *a, seed=(_SS if seed == 0 else seed), **k)
qmc.Sobol = _S   # SOBOL_SEED != 0 gives a fresh set of PDE points (only when no collocation.npz is restored)
import jax, __main__
script = os.environ["QUFWI_SCRIPT"]
spec = importlib.util.spec_from_file_location("fq", script); fq = importlib.util.module_from_spec(spec); sys.modules["fq"] = fq; spec.loader.exec_module(fq)
for k in dir(fq):
    if not k.startswith("__"): setattr(__main__, k, getattr(fq, k))   # checkpoints pickle __main__.<class>
cfg = json.loads(os.environ.get("VARIANT", "{}"))
names = {"lr": "LEARNING_RATE", "w_pde": "W_PDE", "w_bc": "W_BC", "w_seismo": "W_SEISMO", "w_ic1": "W_IC1", "w_ic2": "W_IC2"}
for k, v in cfg.items():
    assert hasattr(fq, names[k]), names[k]
    print(f"VARIANT {names[k]}: {getattr(fq, names[k])} -> {v}", flush=True); setattr(fq, names[k], v)
fq.SAVE_PLOTS = False if hasattr(fq, "SAVE_PLOTS") else None
print("devices", jax.devices(), "x64", jax.config.jax_enable_x64, "script", os.path.basename(script), flush=True)
total = int(sys.argv[2])
seed = int(os.environ.get("SEED", "0"))   # network start values only: the training data stay those of the cached file
mg = os.environ.get("MULTI_GPU", "0") == "1"   # shard the training points across all visible GPUs
import qufwi; print("MULTI_GPU", mg, "qufwi from", os.path.dirname(qufwi.__file__), flush=True)
print("SEED", seed, flush=True)
if os.environ.get("FRESH", "0") == "1":
    from qufwi import paths
    cache = os.path.join(paths.results_path('checkerboard', 'cache'), 'specfem_data.npz')
    _d = dict(np.load(cache, allow_pickle=True))
    fq.load_specfem_data = lambda *a, **k: _d      # same training data as the main run (its cached file)
    print("FRESH start from step 0 with cached data", cache, flush=True)
    fq.main(resume_total_steps=0, total_steps=total, multi_gpu=mg, run_name=sys.argv[1], seed=seed)
else:
    fq.main(resume_total_steps=total, multi_gpu=mg, run_name=sys.argv[1], seed=seed)
