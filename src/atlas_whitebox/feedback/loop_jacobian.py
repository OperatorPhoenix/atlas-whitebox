"""feedback/loop_jacobian.py — the cross-neuron loop Jacobian + eigen/loop-product (atom-swarm lift).

Promoted from the atom-swarm breadboard `swarm/loop-jacobian-2x2/` (agent-built + machine-zero-gated +
adversarially re-verified; CHIDI-T principles 12–14, Thomas feedback circuits). A two-neuron feedback loop's
LOCAL stability is the k×k Jacobian of the MLP correction map — the OFF-DIAGONAL generalization of A20
`mlp_layer_gain` (which reads only the 1-axis diagonal J[i,i]) and A19 `controller_multiplier` (one neuron).

NATIVE read (docs/ATLAS_TOOLS.md): recompute from the weights (the MLP read/write matrices + the exact pre-MLP
LayerNorm Jacobian at the operating residual); no hook. Gated by `--feedback-check` (the diagonal ties A20
machine-zero; the whole J equals the finite-difference Jacobian of the recon's own MLP-write map).
"""
import numpy as np

def loop_jacobian(model, layer, dirs, x, pre, backend=None, act_prime=None):
    """The k×k CROSS-NEURON LOOP JACOBIAN of MLP `layer`'s correction map on unit axes `dirs` [k, d] at operating
    point (x, pre):

        J[i, j] = Σ_n f'(pre_n) · (r_n · J_norm(x) · dir_j) · (w_n · dir_i)

    r_n = the MLP in-proj read column of neuron n, w_n = the write row, f' = the activation derivative, J_norm the
    EXACT pre-MLP LayerNorm Jacobian at x (the LN-shadow included). The OFF-DIAGONAL generalization of
    `mlp_layer_gain` (A20): the diagonal J[i,i] == `mlp_layer_gain(model, layer, dir_i, x, pre)` by construction;
    the cross term (r_n·J_norm·dir_j)(w_n·dir_i), j≠i, is what this reader adds. `x`/`pre` are the layer's
    `mlp_in`/`pre` at ONE position (from recon internals; loop positions in the caller). Returns J [k, k]
    (row i = correction on dir_i, col j = state on dir_j). Compose with `loop_eigs` / `loop_product`. FIRST-ORDER:
    exact against an infinitesimal injection (the finite-difference Jacobian of the from-weights MLP-write map)."""
    from ..backends.gpt2 import GPT2
    backend = backend or GPT2
    if act_prime is None:
        from ..backends.gpt2 import gelu_new_prime as act_prime
    from ..backends import norm_jacobian
    gamma, _beta, center, eps, _ib = backend.mlp_pre(model, layer)
    R = np.asarray(backend.mlp_in_proj(model, layer), np.float64)
    W = np.asarray(backend.mlp_neuron_writes(model, layer)[0], np.float64)
    fp = np.asarray(act_prime(np.asarray(pre, np.float64)), np.float64)
    Jn = norm_jacobian(np.asarray(x, np.float64), np.asarray(gamma, np.float64), center, eps)
    Dd = np.asarray(dirs, np.float64)
    read = R.T @ (Jn @ Dd.T)
    write = W @ Dd.T
    return (write * fp[:, None]).T @ read

def loop_eigs(J, decay=1.0):
    """Eigenvalues of the local loop map decay·I + J (the linearization of x_{t+1} = decay·x_t + correction(x_t)):
    complex ⇒ OSCILLATE, real same-sign ⇒ MONOTONE, real opposite-sign ⇒ TOGGLE."""
    J = np.asarray(J, np.float64)
    return np.linalg.eigvals(decay * np.eye(len(J)) + J)

def loop_product(J):
    """Thomas' 2×2 signed feedback-circuit indicator Π = J[0,1]·J[1,0] — >0 a POSITIVE circuit (multistability
    possible), <0 a NEGATIVE circuit (oscillation possible), ≈0 no circuit (CHIDI-T principles 12–14)."""
    J = np.asarray(J, np.float64)
    return float(J[0, 1] * J[1, 0])
