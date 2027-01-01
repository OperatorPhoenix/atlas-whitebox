"""feedback/swiglu.py — the loop-Jacobian + erase-ratio readers carried to the SwiGLU (llama) MLP (atom-swarm lift).

Promoted from the atom-swarm breadboard `swarm/swiglu-feedback/` (agent-built + machine-zero-gated + adversarially
re-verified). The GELU readers (`loop_jacobian` / `erase_ratio`) assume the scalar map act = f(u); the SwiGLU MLP
(llama: down_proj( silu(gate_proj·x) ⊙ up_proj·x )) has a PRODUCT activation act_j = silu(g_j)·u_j over TWO read
columns (gate r_g, up r_u), so its response derivative carries TWO terms, not the single f'(pre). These are the
SwiGLU analogs, each gated to the recon's own quantity.

NATIVE reads (docs/ATLAS_TOOLS.md): recompute from the weights (the gate/up read columns + write rows + the exact
pre-MLP RMSNorm Jacobian); no hook. Gated by `--feedback-check` (the SwiGLU J == the finite-difference Jacobian of
the recon's own SwiGLU write map; the diagonal == A20 `swiglu_layer_gain`; e′ == the recon's own isolated-write
erase fraction Δw_j·ĝ/a).
"""
import numpy as np

def swiglu_loop_jacobian(model, layer, dirs, x, backend=None):
    """The k×k CROSS-NEURON loop Jacobian of a GATED (SwiGLU) MLP's correction map on unit axes `dirs` [k, d] at
    operating point x (recon internals `mlp_in`[t]):

        J[i,j] = Σ_n [ silu'(g_n)·(r_gn·J_norm·dir_j)·u_n + silu(g_n)·(r_un·J_norm·dir_j) ] · (w_n·dir_i)

    r_gn/r_un the gate/up read columns, w_n the write row, J_norm the EXACT pre-MLP RMSNorm Jacobian at x. The
    read-derivative da_n/ddir_j carries BOTH SwiGLU paths (the GELU `loop_jacobian`'s single f'(pre) cannot express
    it). OFF-DIAGONAL generalization of `readers.swiglu_layer_gain` (A20): the diagonal J[i,i] ==
    `swiglu_layer_gain(model, layer, dir_i, x)` by construction. Compose with `loop_eigs`/`loop_product`.
    FIRST-ORDER: exact against the finite-difference Jacobian of the from-weights SwiGLU write map. Returns J [k, k]
    (row i = correction on dir_i, col j = state on dir_j)."""
    from ..backends.llama import LLAMA, silu, silu_prime
    from ..backends import norm_forward, norm_jacobian
    backend = backend or LLAMA
    gamma, center, eps = backend.mlp_norm(model, layer)
    gamma = np.asarray(gamma, np.float64)
    x = np.asarray(x, np.float64)
    Dd = np.asarray(dirs, np.float64)
    Rg = np.asarray(backend.mlp_in_proj(model, layer), np.float64)
    Ru = np.asarray(backend.mlp_up_proj(model, layer), np.float64)
    W = np.asarray(backend.mlp_neuron_writes(model, layer)[0], np.float64)
    h = norm_forward(x, gamma, None, center, eps)
    g, u = (h @ Rg, h @ Ru)
    JdD = norm_jacobian(x, gamma, center, eps) @ Dd.T
    read = silu_prime(g)[:, None] * (Rg.T @ JdD) * u[:, None] + silu(g)[:, None] * (Ru.T @ JdD)
    write = W @ Dd.T
    return write.T @ read

def swiglu_erase_ratio(model, layer, j, ids, read_pos, backend=None, recon_out=None):
    """The per-pass ERASE RATIO of SwiGLU neuron `j` on its OWN folded (gate) read axis ĝ, in closed form:

        e′ = act_j · k_write / a ,   act_j = silu(g_j)·u_j ,   a = x·ĝ ,   k_write = w_j·ĝ

    (x = the MLP branch input at `read_pos`; ĝ = `neuron_controller`'s folded GATE read axis). The SwiGLU form of
    `erase_ratio`: the activation is the PRODUCT silu(g)·u (both read columns), not the GELU scalar f(u). e′ < 0 =
    self-erasing (damper), 0 = outward (w·ĝ=0), > 0 = self-amplifying — same reading as the GELU form, on the
    isolated-write ground truth Δw_j·ĝ/a. Returns {e_prime, act_j, g, u, k_write, a, ghat}."""
    from ..backends.llama import LLAMA, silu
    from ..backends import norm_forward
    from ..readers import neuron_controller
    backend = backend or LLAMA
    k = neuron_controller(model, layer, j, backend=backend)
    gamma, center, eps = backend.mlp_norm(model, layer)
    _l, _rf, _w, internals = recon_out if recon_out is not None else backend.recon(model, list(ids))
    x = np.asarray(internals[layer]['mlp_in'], np.float64)[read_pos]
    ghat = k['ghat']
    a = float(x @ ghat)
    r_g = np.asarray(backend.mlp_in_proj(model, layer), np.float64)[:, j]
    r_u = np.asarray(backend.mlp_up_proj(model, layer), np.float64)[:, j]
    h = norm_forward(x, np.asarray(gamma, np.float64), None, center, eps)
    g = float(h @ r_g)
    u = float(h @ r_u)
    act_j = silu(g) * u
    return {'e_prime': act_j * k['k_write'] / a, 'act_j': act_j, 'g': g, 'u': u, 'k_write': k['k_write'], 'a': a, 'ghat': ghat}
