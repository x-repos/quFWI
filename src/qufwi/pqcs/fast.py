"""Exact, cheaper evaluation of the PQC in qufwi.pqcs.circuit ("matrix form").

The circuit is |0..0> -> RY(basis_i * x_i) on each qubit -> L x [fused RZ.RY.RX per qubit, CNOT ladder] -> mean_i <Z_i>.
After the embedding the state is the real product vector p = kron_i [cos(a_i/2), sin(a_i/2)], and everything after it
is a fixed unitary U(theta). Therefore

    output = p^T M(theta) p,     M(theta) = Re(U^H D U),   D = diag(mean Z eigenvalue),

with M real symmetric (2^n x 2^n). M depends only on theta, so it is computed once per network and per training step
instead of simulating every gate for every input point. The value equals quantum_circuit() up to floating-point
rounding (checked for values, first and second input derivatives and parameter gradients).

Set the environment variable QUFWI_PQC=gates to use the original gate-by-gate statevector simulation everywhere.
"""

import os

import numpy as np
import jax
import jax.numpy as jnp

from qufwi.pqcs.gates import quantum_gates, apply_single_qubit_gate, apply_cnot


def use_matrix_form():
    "False when QUFWI_PQC=gates (the original gate-by-gate statevector simulation)"
    return os.environ.get("QUFWI_PQC", "matrix").lower() != "gates"


def variational_unitary(theta):
    "U(theta) as a (2^n, 2^n) complex64 matrix (columns = images of the basis states); theta has shape (L, n, 3)"
    n_layers, n_qubits = theta.shape[0], theta.shape[1]
    RX, RY, RZ = quantum_gates(theta)

    def run(state):
        for layer in range(n_layers):
            for wire in range(n_qubits):
                gate = RZ(theta[layer, wire, 2]) @ RY(theta[layer, wire, 1]) @ RX(theta[layer, wire, 0])
                state = apply_single_qubit_gate(state, gate, wire, n_qubits)
            for wire in range(n_qubits - 1):
                state = apply_cnot(state, wire, wire + 1, n_qubits)
        return state

    return jax.vmap(run)(jnp.eye(2 ** n_qubits, dtype=jnp.complex64)).T


def observable_matrix(theta):
    "M(theta) = Re(U^H D U), real symmetric (2^n, 2^n)"
    n_qubits = theta.shape[1]
    k = np.arange(2 ** n_qubits)
    bits = (k[:, None] >> np.arange(n_qubits - 1, -1, -1)[None, :]) & 1   # qubit i = tensor axis i (most significant first)
    U = variational_unitary(theta)
    d = jnp.asarray((1.0 - 2.0 * bits).mean(axis=1), dtype=U.real.dtype)
    M = jnp.real(jnp.conj(U).T @ (d[:, None] * U))
    return 0.5 * (M + M.T)


def product_state(angles):
    "Real product vector kron_i [cos(a_i/2), sin(a_i/2)], shape (2^n,)"
    c, s = jnp.cos(angles / 2), jnp.sin(angles / 2)
    p = jnp.stack([c[0], s[0]])
    for i in range(1, angles.shape[0]):
        p = (p[:, None] * jnp.stack([c[i], s[i]])[None, :]).reshape(-1)
    return p


def fast_circuit(x_classical, basis, M):
    "Same value as quantum_circuit(x_classical, basis, theta, ...) for M = observable_matrix(theta)"
    p = product_state(basis * x_classical)
    return p @ (M @ p)
