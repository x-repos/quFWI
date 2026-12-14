"""Checkerboard FWI with several shots, each fired alone, taking turns: QUANTUM-HYBRID version (7 Dec 2026).

Made from fwi_classical_shots.py (3 Dec 2026) by ~/.cache/qufwi_lrtest/ms3s/make_quantum_shots.py: the same training loop,
with the base script fwi_quantum.py, i.e. the hybrid wavefield networks (classical layers [3, 32, 32, 4], 4-qubit circuit,
output scaling) and the hybrid velocity network ([2, 20, 20, 20, 4], 4-qubit circuit). Nothing else is changed.

One wavefield network per shot (the hybrid FBPINN of fwi_quantum.py) and ONE velocity network shared by all shots.
Every training step uses one shot (step i -> shot i mod N): that shot's two start snapshots, its records at the
receivers, the free-surface term and the wave equation with the shared velocity. Only one wavefield is computed
per step, so memory and time per step are those of the one-shot run. Each wavefield network has its own Adam state
and step count; the velocity network is updated in every step with its own Adam state.
With one shot the run is the one-shot run of fwi_quantum.py (same start values, points and updates).

Data: QUFWI_SHOT_DIRS = comma-separated folders, each holding event1/{seismograms,wavefields} of ONE source
(SPECFEM2D, same receivers and snapshot times). The first folder is shot 0: its data are the "problem" data, so the
saved predictions (physical_*.npz), pictures and the report always show shot 0.
Outputs as fwi_quantum.py; metrics.npz has one more column "shot" (the shot of that step, -1 for the start entry);
checkpoints model_*.jax have a sixth entry with the wavefield networks and Adam states of all shots.

fwi_quantum.py is imported, not changed. Constants set on THIS module (W_PDE, LEARNING_RATE, ...) are the ones used.
"""
import os
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp
import optax
from jax import random, vmap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fwi_quantum as base                        # noqa: E402
from fwi_quantum import *                         # noqa: E402,F401,F403  (constants, problem, trainer, helpers)
from qufwi.fbpinns.trainers import _common_train_initialisation   # noqa: E402

SUMMARY_FREQ = 1000       # console line
TEST_FREQ = 5000          # L1 velocity (+ pictures)
MODEL_SAVE_FREQ = 10000   # checkpoint, metrics.npz, physical_*.npz
BC_DRAW_SEED = base.BC_SEED   # free-surface points: the draw of the cached one-shot data (seed 0) for every network seed


def shot_adam(learning_rate):
    """optax.adam with one state for the wavefield network and one for everything else (the velocity network),
    so that each keeps its own moments and step count. State: (state of the wavefield network, state of the rest)."""
    opt = optax.adam(learning_rate)

    def split(t):
        return {"network": t["network"]}, {k: v for k, v in t.items() if k != "network"}

    def init(params):
        a, b = split(params)
        return (opt.init(a), opt.init(b))

    def update(grads, state, params=None):
        ga, gb = split(grads)
        ua, sa = opt.update(ga, state[0])
        ub, sb = opt.update(gb, state[1])
        return {**ub, **ua}, (sa, sb)

    return optax.GradientTransformation(init, update)


class FBPINNTrainerShots(FBPINNTrainerFWI16):
    """Trainer of fwi_quantum.py with one wavefield network per shot; one shot per step, taking turns."""

    def __init__(self, c, shot_data, resume_step=0):
        super().__init__(c, resume_step=resume_step)
        self.shot_data = shot_data
        self.n_shots = len(shot_data)
        self.metrics["shot"] = []
        self._shot = -1
        self._extra_fn = None
        if resume_step > 0:
            metrics_path = os.path.join(c.summary_out_dir, "metrics.npz")
            if os.path.exists(metrics_path):
                saved = np.load(metrics_path)
                if "shot" in saved:
                    self.metrics["shot"] = saved["shot"][:len(self.metrics["step"])].tolist()
            while len(self.metrics["shot"]) < len(self.metrics["step"]):
                self.metrics["shot"].append(-1)

    def _report(self, i, pstep, fstep, u_test_losses, start0, start1, report_time,
                u_exact, x_batch_test, test_inputs, all_params, all_opt_states,
                model_fns, problem, decomposition,
                active, merge_active, active_opt_states, active_params, x_batch,
                lossval):
        if lossval is not None:
            self.metrics["shot"].append(self._shot)          # the parent adds this step's other columns
        out = super()._report(
            i, pstep, fstep, u_test_losses, start0, start1, report_time,
            u_exact, x_batch_test, test_inputs, all_params, all_opt_states,
            model_fns, problem, decomposition,
            active, merge_active, active_opt_states, active_params, x_batch,
            lossval)
        while len(self.metrics["shot"]) < len(self.metrics["step"]):   # the entry of step 0 (made by _test)
            self.metrics["shot"].append(-1)
        return out

    def _save_model(self, i, model):
        super()._save_model(i, tuple(model) + (self._extra_fn(),))

    def train(self):
        c, writer = self.c, self.writer
        N = self.n_shots
        resume_step = self.resume_step
        to_jax = lambda x: jnp.array(x) if isinstance(x, np.ndarray) else x

        key = random.PRNGKey(c.seed)
        np.random.seed(c.seed)
        key0 = key

        all_params = {"static": {}, "trainable": {}}
        domain, problem, decomposition = c.domain, c.problem, c.decomposition
        for tag, cl, kwargs in zip(
            ["domain", "problem", "decomposition"],
            [domain, problem, decomposition],
            [c.domain_init_kwargs, c.problem_init_kwargs, c.decomposition_init_kwargs],
        ):
            ps_ = cl.init_params(**kwargs)
            if ps_[0]: all_params["static"][tag] = ps_[0]
            if ps_[1]: all_params["trainable"][tag] = ps_[1]
        m = all_params["static"]["decomposition"]["m"]
        logger.info(f"Total number of subdomains: {m}; shots: {N} (one wavefield network each, one velocity network)")

        # wavefield networks: shot 0 starts exactly as the one-shot run of this seed, the others from their own keys
        network = c.network
        args_ = c.network_init_kwargs.values()
        init_nets = lambda keys: vmap(network.init_params, in_axes=(0,) + (None,) * len(args_))(jnp.array(keys), *args_)
        key, *subkeys = random.split(key, m + 1)
        ps_ = init_nets(subkeys)
        if ps_[0]: all_params["static"]["network"] = {"subdomain": ps_[0]}
        if ps_[1]: all_params["trainable"]["network"] = {"subdomain": ps_[1]}
        nets = [all_params["trainable"]["network"]]
        for s in range(1, N):
            _, *sk = random.split(random.fold_in(key0, s), m + 1)
            nets.append({"subdomain": init_nets(sk)[1]})

        model_fns = (
            decomposition.norm_fn, network.network_fn, decomposition.unnorm_fn,
            decomposition.window_fn, problem.constraining_fn,
        )

        ckpt_active = None
        if resume_step > 0:
            assert len(self.checkpoint_data) == 6, "checkpoint was not written by the shots trainer"
            _, ck_params, ck_opt, ckpt_active, ck_utl, ck_extra = self.checkpoint_data
            self.checkpoint_data = None
            assert int(ck_extra["n_shots"]) == N, f"checkpoint has {ck_extra['n_shots']} shots, the run {N}"
            ck_params = jax.tree_util.tree_map(to_jax, ck_params)
            ck_opt = jax.tree_util.tree_map(to_jax, ck_opt)
            ckpt_active = jnp.array(ckpt_active) if isinstance(ckpt_active, np.ndarray) else ckpt_active
            all_params["trainable"] = ck_params["trainable"]
            if "network" in ck_params["static"]:
                all_params["static"]["network"] = ck_params["static"]["network"]
            nets = [jax.tree_util.tree_map(to_jax, n) for n in ck_extra["nets"]]
            all_params["trainable"]["network"] = nets[0]
            logger.info(f"Resumed trainable parameters of {N} shots from step {resume_step}")

        scheduler = c.scheduler(all_params=all_params, n_steps=c.n_steps - resume_step, **c.scheduler_kwargs)

        (optimiser, opt0, optimiser_fn, loss_fn, key,
         constraints_global, x_batch_global, constraint_offsets_global, constraint_fs_global, jmapss,
         x_batch_test, u_exact) = _common_train_initialisation(c, key, all_params, problem, domain)

        coll_path = self._collocation_path(c.summary_out_dir)
        if resume_step == 0:
            self._save_collocation(x_batch_global, constraint_offsets_global, constraint_fs_global)
            rest = {k: v for k, v in all_params["trainable"].items() if k != "network"}
            net_opts = [opt0[0]] + [optimiser.init({**rest, "network": nets[s]})[0] for s in range(1, N)]
            all_opt_states = opt0
            u_test_losses = []
        else:
            if os.path.exists(coll_path):
                saved_xbg = jnp.array(np.load(coll_path)["x_batch_global"])
                assert saved_xbg.shape == x_batch_global.shape, "saved collocation points do not fit this run"
                x_batch_global = saved_xbg
                pde_size = int(constraint_offsets_global[1]) if len(constraint_offsets_global) > 1 else x_batch_global.shape[0]
                constraints_global[0][0] = x_batch_global[:pde_size]
                logger.info(f"Restored collocation points from {coll_path}")
            else:
                self._save_collocation(x_batch_global, constraint_offsets_global, constraint_fs_global)
            all_opt_states = ck_opt
            net_opts = [jax.tree_util.tree_map(to_jax, o) for o in ck_extra["net_opts"]]
            u_test_losses = ck_utl.tolist() if hasattr(ck_utl, "tolist") else list(ck_utl)
            del ck_params, ck_opt, ck_extra
            logger.info("Resumed optimizer states from checkpoint")

        # the training data of each shot: same points, that shot's snapshots and records
        def constraints_of(s):
            d = self.shot_data[s]
            cg = [list(c_) for c_ in constraints_global]
            cg[1] = [cg[1][0], jnp.array(d["U_ini1x"]), jnp.array(d["U_ini1z"])]
            cg[2] = [cg[2][0], jnp.array(d["U_ini2x"]), jnp.array(d["U_ini2z"])]
            cg[3] = [cg[3][0], jnp.array(d["Sx"]), jnp.array(d["Sz"])]
            for a, b in zip(cg[1] + cg[2] + cg[3], constraints_global[1] + constraints_global[2] + constraints_global[3]):
                assert a.shape == b.shape and a.dtype == b.dtype, "shot data do not fit the problem data"
            return cg
        cg0 = constraints_of(0)
        for a, b in zip(cg0[1] + cg0[2] + cg0[3], constraints_global[1] + constraints_global[2] + constraints_global[3]):
            assert bool(jnp.all(a == b)), "shot 0 must be the problem's data"

        logger.info("Getting test data inputs..")
        active_test_ = jnp.ones(m, dtype=int)
        takes_, all_ims_, (_, _, _, cut_all_, _) = get_inputs(x_batch_test, active_test_, all_params, decomposition)
        test_inputs = (takes_, all_ims_, cut_all_)

        pstep, fstep = 0, 0
        start0, start1, report_time = time.time(), time.time(), 0.0
        lossval = None
        active = ckpt_active
        A_nets, A_opts, cons = [None] * N, [None] * N, [None] * N
        self._extra_fn = lambda: {"n_shots": N, "nets": list(A_nets), "net_opts": list(A_opts)}

        for i, active_ in enumerate(scheduler):
            gi = i + resume_step

            if active_ is not None:
                if i != 0:
                    raise NotImplementedError("the shots trainer needs all subdomains active all the time")
                active = active_
                assert bool(np.all(np.array(active) == 1)), "the shots trainer needs all subdomains active"

                for s in range(N - 1, -1, -1):          # shot 0 last, so that its inputs are the ones kept
                    all_params["trainable"]["network"] = nets[s]
                    active, merge_active, aos, ap, fixed_params, static_params, takess, cons[s], x_batch = \
                        self._get_update_inputs(
                            gi, active, all_params, (net_opts[s], all_opt_states[1]),
                            x_batch_global, constraints_of(s), constraint_fs_global,
                            constraint_offsets_global, decomposition, problem,
                        )
                    A_nets[s], A_opts[s] = ap["network"], aos[0]
                rest_p = {k: v for k, v in ap.items() if k != "network"}      # the shared part (velocity network)
                rest_o = aos[1]

                if getattr(c, "multi_gpu", False):
                    takess = shard_takess_across_devices(takess)

                startc = time.time()
                logger.info(f"[i: {gi}/{c.n_steps}] Compiling update step..")
                static_params_dynamic, static_params_static = partition(static_params)
                update = FBPINN_update.lower(
                    optimiser_fn, (A_opts[0], rest_o),
                    {**rest_p, "network": A_nets[0]}, fixed_params, static_params_dynamic, static_params_static,
                    takess, cons[0], model_fns, jmapss, loss_fn,
                ).compile()
                logger.info(f"[i: {gi}/{c.n_steps}] Compiling done ({time.time() - startc:.2f} s)")
                p, f = total_size(A_nets[0]), flops_cost_analysis(update.cost_analysis()) * num_take_shards(takess)

                if resume_step == 0:                    # report the start model (shot 0)
                    u_test_losses, start1, report_time = self._report(
                        gi, pstep, fstep, u_test_losses, start0, start1, report_time,
                        u_exact, x_batch_test, test_inputs, all_params, all_opt_states,
                        model_fns, problem, decomposition,
                        active, merge_active, (A_opts[0], rest_o), {**rest_p, "network": A_nets[0]}, x_batch,
                        lossval)

            # one training step with the shot whose turn it is
            s = gi % N
            lossval, self._loss_components, aos, ap = update(
                (A_opts[s], rest_o), {**rest_p, "network": A_nets[s]}, fixed_params, static_params_dynamic,
                takess, cons[s],
            )
            A_nets[s], A_opts[s] = ap["network"], aos[0]
            rest_p = {k: v for k, v in ap.items() if k != "network"}
            rest_o = aos[1]
            self._shot = s
            pstep, fstep = pstep + p, fstep + f

            # report: always with shot 0's wavefield network in place (its data are the problem's data)
            u_test_losses, start1, report_time = self._report(
                gi + 1, pstep, fstep, u_test_losses, start0, start1, report_time,
                u_exact, x_batch_test, test_inputs, all_params, all_opt_states,
                model_fns, problem, decomposition,
                active, merge_active, (A_opts[0], rest_o), {**rest_p, "network": A_nets[0]}, x_batch,
                lossval,
            )

        self._save_metrics()
        writer.close()
        logger.info(f"[i: {gi + 1}/{c.n_steps}] Training complete")

        all_params["trainable"] = merge_active({**rest_p, "network": A_nets[0]}, all_params["trainable"])
        return all_params


SHOT_KEYS = ("X_init1", "U_ini1x", "U_ini1z", "X_init2", "U_ini2x", "U_ini2z", "X_S", "Sx", "Sz", "X_BC_t",
             "U_specx", "U_specz", "xx", "zz", "l_sub")


def load_shots(dirs):
    """Training data of every shot with the loader of fwi_quantum.py (same free-surface draw for all)."""
    shots = []
    for d in dirs:
        print(f"Loading shot data from {d}")
        shots.append(base.load_specfem_data(data_dir=d, bc_seed=BC_DRAW_SEED))
    for k in ("X_init1", "X_init2", "X_S", "X_BC_t", "xx", "zz"):
        for s in shots[1:]:
            assert np.array_equal(np.asarray(s[k]), np.asarray(shots[0][k])), f"shots differ in {k}"
    return shots


def main(resume_total_steps=0, multi_gpu=False, run_name=None, total_steps=None, pde_batch_shape=None, seed=0):

    pde_batch_shape = tuple(pde_batch_shape) if pde_batch_shape else PDE_BATCH_SHAPE
    dirs = [d for d in os.environ.get("QUFWI_SHOT_DIRS", "").split(",") if d]
    if not dirs:
        raise SystemExit("set QUFWI_SHOT_DIRS to the comma-separated data folders of the shots")
    N = len(dirs)

    cache_dir = paths.results_path('checkerboard', 'cache')
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, f"shots{N}_{run_name if run_name else RUN_NAME}.npz")

    if resume_total_steps > 0:
        print("=" * 60)
        print(f"Resuming training, target total steps: {resume_total_steps}")
        print("=" * 60)
        z = dict(np.load(cache_file, allow_pickle=True))
        assert [str(v) for v in z["dirs"]] == dirs, f"cached shots {list(z['dirs'])} are not QUFWI_SHOT_DIRS {dirs}"
        shots = [{k: z[f"s{s}_{k}"] for k in SHOT_KEYS} for s in range(N)]
        print(f"Loaded cached data of {N} shots from {cache_file}")
        n_steps = resume_total_steps
    else:
        print("=" * 60)
        print(f"Step 1: Loading SPECFEM data of {N} shots")
        print("=" * 60)
        shots = load_shots(dirs)
        np.savez(cache_file, dirs=np.array(dirs), **{f"s{s}_{k}": shots[s][k] for s in range(N) for k in SHOT_KEYS})
        print(f"Saved preprocessed data to {cache_file}")
        n_steps = total_steps if total_steps else TRAINING_STEPS
    data = shots[0]

    n_ic = data["X_init1"].shape[0]
    n_seismo = data["X_S"].shape[0]
    n_bc = data["X_BC_t"].shape[0]
    l_sub = data["l_sub"]
    print(f"\nData summary ({N} shots, each fired alone; shot 0 = {dirs[0]}):")
    print(f"  IC points:        {n_ic} (40x40 grid) per snapshot and shot")
    print(f"  Seismometer data: {n_seismo} ({n_seis} receivers x {l_sub} time samples) per shot")
    print(f"  BC points:        {n_bc}")
    print(f"  Domain (phys):    [0, {ax:.3f}] x [0, {az:.3f}] km, t=[{t_st}, {t_m}] s")
    for s in range(N):
        print(f"  shot {s}: records rms {float(np.sqrt((shots[s]['Sx']**2).mean() + (shots[s]['Sz']**2).mean())):.4f}  {dirs[s]}")

    xmin = np.array([0.0, 0.0, 0.0])
    xmax = np.array([ax / Lx, az / Lz, t_m - t_st])

    c = Constants(
        run=run_name if run_name else RUN_NAME,
        experiment="checkerboard",
        seed=seed,

        domain=RectangularDomainND,
        domain_init_kwargs=dict(xmin=xmin, xmax=xmax),

        problem=AcousticFWIScalarPotential,
        problem_init_kwargs=dict(
            Lx=Lx, Lz=Lz,
            vel_background=VEL_BACKGROUND,
            vel_amplitude=VEL_AMPLITUDE,
            vel_seed=VEL_SEED + seed,
            vel_layer_sizes=VEL_LAYER_SIZES,
            vel_box=VEL_BOX,
            mask_steepness=MASK_STEEPNESS,
            vel_classical_layer_sizes=VEL_CLASSICAL_LAYER_SIZES,
            vel_n_qubits=VEL_N_QUBITS,
            vel_n_quantum_layers=VEL_N_QUANTUM_LAYERS,
            X_init1=data["X_init1"], U_ini1x=data["U_ini1x"], U_ini1z=data["U_ini1z"],
            X_init2=data["X_init2"], U_ini2x=data["U_ini2x"], U_ini2z=data["U_ini2z"],
            X_S=data["X_S"], Sx=data["Sx"], Sz=data["Sz"],
            X_BC_t=data["X_BC_t"],
            U_specx=data["U_specx"], U_specz=data["U_specz"],
            xx_eval=data["xx"], zz_eval=data["zz"],
            w_pde=W_PDE, w_ic1=W_IC1, w_ic2=W_IC2, w_seismo=W_SEISMO, w_bc=W_BC,
        ),

        decomposition=RectangularDecompositionND,
        decomposition_init_kwargs=dict(
            subdomain_xs=[
                np.linspace(0, ax / Lx, N_SUBDOMAINS_X),
                np.linspace(0, az / Lz, N_SUBDOMAINS_Z),
                np.linspace(0, t_m - t_st, N_SUBDOMAINS_T),
            ],
            subdomain_ws=[
                OVERLAP_FRACTION * np.ones(N_SUBDOMAINS_X),
                OVERLAP_FRACTION * np.ones(N_SUBDOMAINS_Z),
                OVERLAP_FRACTION * np.ones(N_SUBDOMAINS_T),
            ],
            unnorm=(0., 1.),
        ),

        network=HybridQuantumFCN,
        network_init_kwargs=dict(
            classical_layer_sizes=SUBDOMAIN_LAYER_SIZES,
            n_qubits=N_QUBITS,
            n_quantum_layers=N_QUANTUM_LAYERS,
        ),

        ns=(pde_batch_shape, (n_ic,), (n_ic,), (n_seismo,), (n_bc,)),
        n_test=N_TEST,
        sampler="sobol",

        n_steps=n_steps,
        optimiser=shot_adam,
        optimiser_kwargs=dict(learning_rate=LEARNING_RATE),

        summary_freq=SUMMARY_FREQ,
        test_freq=TEST_FREQ,
        model_save_freq=MODEL_SAVE_FREQ,

        show_figures=SHOW_PLOTS,
        save_figures=SAVE_PLOTS,
        multi_gpu=multi_gpu,
    )

    print(f"\nShots: {N}, one per step in turn (step i -> shot i mod {N}); one wavefield network per shot, one velocity network")
    print(f"Velocity network (hybrid): classical {VEL_CLASSICAL_LAYER_SIZES + [VEL_N_QUBITS]}, {VEL_N_QUBITS} qubits, "
          f"{VEL_N_QUANTUM_LAYERS} circuit layers")
    print(f"Loss weights: PDE={W_PDE}, IC1={W_IC1}, IC2={W_IC2}, Seismo={W_SEISMO}, BC={W_BC}")
    print(f"Subdomains: {N_SUBDOMAINS_X}x{N_SUBDOMAINS_Z}x{N_SUBDOMAINS_T}; per-subdomain network (hybrid): classical {SUBDOMAIN_LAYER_SIZES}, "
          f"{N_QUBITS} qubits, {N_QUANTUM_LAYERS} circuit layers")
    print("PQC evaluation: " + ("matrix form (qufwi.pqcs.fast)" if use_matrix_form() else "gate-by-gate statevector"))
    print(f"64-bit floats: {jax.config.jax_enable_x64}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Training steps: {n_steps} in total (about {n_steps // N} per shot)")
    print(f"Seed: {seed} (wavefield network of shot 0 as the one-shot run, velocity network {VEL_SEED + seed}, free-surface draw {BC_DRAW_SEED})")
    print(f"PDE collocation points: {'x'.join(map(str, pde_batch_shape))} = {int(np.prod(pde_batch_shape)):,}")
    print(f"Run name: {c.run}")
    print(f"Results: {c.summary_out_dir}")
    print(f"Devices: {jax.devices()} (multi_gpu={multi_gpu})")

    print("\n" + "=" * 60)
    print("Step 3: Training")
    print("=" * 60)

    trainer = FBPINNTrainerShots(c, shots, resume_step=n_steps if resume_total_steps > 0 else 0)
    return trainer.train()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Checkerboard FWI with several shots taking turns (FBPINN, quantum hybrid)")
    parser.add_argument('--resume', type=int, default=0, metavar='TOTAL_STEPS')
    parser.add_argument('--multi_gpu', action='store_true')
    parser.add_argument('--run_name', type=str, default=None, metavar='NAME')
    parser.add_argument('--pde_points', type=int, nargs=3, default=None, metavar=('NX', 'NZ', 'NT'))
    parser.add_argument('--n_steps', type=int, default=None, metavar='STEPS')
    parser.add_argument('--seed', type=int, default=0, metavar='S')
    parser.add_argument('--float32', action='store_true', help='as fwi_quantum.py: float32 instead of the default float64 '
                        '(variant.py, the launcher of the runs, never enables float64, so its runs are float32)')
    args = parser.parse_args()
    if not args.float32:
        jax.config.update("jax_enable_x64", True)
    os.environ['XLA_FLAGS'] = '--xla_gpu_enable_command_buffer='
    os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', '.75')
    main(resume_total_steps=args.resume, multi_gpu=args.multi_gpu, run_name=args.run_name,
         total_steps=args.n_steps, pde_batch_shape=args.pde_points, seed=args.seed)
