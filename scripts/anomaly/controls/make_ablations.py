#!/usr/bin/env python3
"""Two ablation scripts for the question "where does the gain of the hybrid layout over the classical baseline come from"
(30 Nov 2026). The network without the circuit (controls/pqc_mlp.py) differs from the classical baseline (fwi_classical.py) in
(1) the layout (backbone squeezed to 4 numbers, small head), (2) a trainable output scale that starts near zero (weight and
bias uniform in +-0.02) on every wavefield network and on the velocity network, (3) a shallower velocity network.
  cls_outscale.py : the classical baseline with ONLY the output scale added (same layers, same layer start values per seed;
                    the scale's start values are the ones the hybrid and the controls draw for the same seed).
                    Evaluation and checkpoint steps as in the hybrid scripts (500 / 1000), so that the curves have the same grid.
  mlp_noscale.py  : the no-circuit network (MLP head) with the output scale REMOVED (output = head output; same start values).
Sources: the frozen copies of 22 Nov in ~/.cache/qufwi_lrtest/code_an. Every replacement must match exactly once.
Usage: make_ablations.py OUT_DIR     (writes OUT_DIR/scripts/anomaly/cls_outscale.py and OUT_DIR/scripts/anomaly/controls/mlp_noscale.py)"""
import os, sys
SRC = "/home/x/.cache/qufwi_lrtest/code_an/scripts/anomaly/"
OUT = sys.argv[1].rstrip("/") + "/scripts/anomaly/"


def patch(text, pairs, name):
    for a, b in pairs:
        n = text.count(a)
        if n != 1:
            sys.exit(f"{name}: {n} matches for: {a[:80]!r}")
        text = text.replace(a, b)
    return text


# ---------------------------------------------------------------- A: classical baseline + output scale
A = [
    ("from qufwi.fbpinns.networks import FCN\n",
     '''from qufwi.fbpinns.networks import FCN, Network


class ScaledFCN(Network):
    """Ablation: the classical FCN with the hybrid's output scale (trainable weight and bias, uniform in +-0.02 at the start).
    Layers: FCN.init_params(key, layer_sizes), unchanged. Scale keys: the fifth key of random.split(key, 5), as the hybrid does."""

    @staticmethod
    def init_params(key, layer_sizes):
        _, trainable_params = FCN.init_params(key, layer_sizes)
        output_key = random.split(key, 5)[4]
        w_out_key, b_out_key = random.split(output_key)
        v = 0.02  # same output scaling as the hybrid
        trainable_params["output_weight"] = random.uniform(w_out_key, (), minval=-v, maxval=v)
        trainable_params["output_bias"] = random.uniform(b_out_key, (), minval=-v, maxval=v)
        return {}, trainable_params

    @staticmethod
    def network_fn(params, x):
        tp = params["trainable"]["network"]["subdomain"]
        layers = tp["layers"]
        for w, b in layers[:-1]:
            x = jnp.tanh(jnp.dot(w, x) + b)
        w, b = layers[-1]
        x = jnp.dot(w, x) + b
        return tp["output_weight"] * x + tp["output_bias"]

'''),
    ("        key, classical_key, _, _, _ = jax.random.split(key, 5)\n",
     "        key, classical_key, _, _, output_key = jax.random.split(key, 5)\n"),
    ('''        trainable_params = {
            "vel_layers": vel_layers,
        }
''',
     '''        # Ablation: output scale as in the hybrid (same key, same range)
        w_out_key, b_out_key = jax.random.split(output_key)
        v_out = 0.02
        vel_output_weight = jax.random.uniform(w_out_key, (), minval=-v_out, maxval=v_out)
        vel_output_bias = jax.random.uniform(b_out_key, (), minval=-v_out, maxval=v_out)

        trainable_params = {
            "vel_layers": vel_layers,
            "vel_output_weight": vel_output_weight,
            "vel_output_bias": vel_output_bias,
        }
'''),
    ('''        vel_layers = all_params["trainable"]["problem"]["vel_layers"]
''',
     '''        vel_layers = all_params["trainable"]["problem"]["vel_layers"]
        vel_output_weight = all_params["trainable"]["problem"]["vel_output_weight"]
        vel_output_bias = all_params["trainable"]["problem"]["vel_output_bias"]
'''),
    ("        alpha_star = jnp.tanh(h @ w.T + b)  # (n, 1), range [-1, 1]\n",
     "        alpha_star = jnp.tanh(vel_output_weight * (h @ w.T + b) + vel_output_bias)  # (n, 1), range [-1, 1]\n"),
    ("        network=FCN,\n", "        network=ScaledFCN,\n"),
    ("        summary_freq=1000,", "        summary_freq=100,"),
    ("        test_freq=5000,", "        test_freq=500,"),
    ("        model_save_freq=10000,", "        model_save_freq=1000,"),
]
# ---------------------------------------------------------------- B: no-circuit network without the output scale
B = [
    ('''        trainable_params = {
            "classical_layers": classical_params,
            "head_layers": head_layers,
            "output_weight": output_weight,
            "output_bias": output_bias,
        }
''',
     '''        trainable_params = {   # ablation: no output scale (output_weight, output_bias are drawn above but not used)
            "classical_layers": classical_params,
            "head_layers": head_layers,
        }
'''),
    ('''        return jnp.array([tp["output_weight"] * head_output + tp["output_bias"]])\n''',
     '''        return jnp.array([head_output])\n'''),
    ('''            "vel_head_layers": vel_head_layers,
            "vel_output_weight": vel_output_weight,
            "vel_output_bias": vel_output_bias,
''',
     '''            "vel_head_layers": vel_head_layers,
'''),
    ('''        vel_output_weight = tp["vel_output_weight"]
        vel_output_bias = tp["vel_output_bias"]
''', ""),
    ("            return vel_output_weight * qout + vel_output_bias\n", "            return qout\n"),
]
os.makedirs(OUT + "controls", exist_ok=True)
a = patch(open(SRC + "fwi_classical.py").read(), A, "cls_outscale")
open(OUT + "cls_outscale.py", "w").write(a)
b = patch(open(SRC + "controls/pqc_mlp.py").read(), B, "mlp_noscale")
open(OUT + "controls/mlp_noscale.py", "w").write(b)
if os.path.exists(SRC + "initial_velocity.npy"):
    sys.exit("initial_velocity.npy exists next to fwi_classical.py: copy it next to cls_outscale.py")
print("written:", OUT + "cls_outscale.py", OUT + "controls/mlp_noscale.py")
