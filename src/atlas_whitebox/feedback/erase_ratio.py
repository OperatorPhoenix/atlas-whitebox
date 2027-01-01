"""feedback/erase_ratio.py — the per-pass damper erase ratio as a closed-form read (atom-swarm lift).

Promoted from the atom-swarm breadboard `swarm/erase-ratio/` (agent-built + machine-zero-gated + adversarially
re-verified). A self-suppress (damper) MLP neuron removes a KNOWN fraction of the incoming component on its own
folded read axis ĝ each forward pass — the LEVEL fraction (the −⅓-per-pass consumption calibration, [008] median /
[035] e′ ≈ −1/(h+1)), DISTINCT from what `neuron_controller`/`controller_multiplier` (A19) return: the SLOPE
multiplier m = 1 + f'(u)·k_read·k_write/σ. This reader returns the LEVEL e′, built from the SAME controller pieces.

NATIVE read (docs/ATLAS_TOOLS.md): recompute from the weights via `neuron_controller` + the realized (a, σ) of the
forward; no hook. Gated by `--feedback-check` (e′_closed == the recon's own erase fraction Δw_j·ĝ/a, where Δw_j is
the isolated write from the one sanctioned from-weights removal `recon(remove=('neuron',L,j))`).
"""
import numpy as np

def erase_ratio(model, layer, j, ids, read_pos, backend=None, act=None, recon_out=None):
    """The per-pass ERASE RATIO of MLP neuron `j` on its OWN folded read axis ĝ, in closed form:

        e′ = f(u) · k_write / a ,   u = k_read·a/σ + c₀ ,   a = x·ĝ ,   k_write = w_j·ĝ

    (x = the MLP branch input at `read_pos`; σ the pre-MLP norm scale; f the activation). e′ is the LEVEL fraction
    the incoming read-axis component `a` is scaled by on one pass — negative = self-erasing (a damper), 0 = outward
    (writes off its read axis; the A17 containment pole), positive = self-amplifying. Built on `neuron_controller`'s
    constants (k_read/k_write/c₀/ĝ) + the realized (a, σ) of THIS forward; DISTINCT from `controller_multiplier`
    (the slope). Returns {e_prime, u, f_u, k_read, k_write, c0, a, sigma, ghat}."""
    from ..backends.gpt2 import GPT2, gelu_new
    from ..backends import norm_sigma
    from ..readers import neuron_controller, controller_u
    backend = backend or GPT2
    if act is None:
        act = gelu_new
    k = neuron_controller(model, layer, j, backend=backend)
    _l, _rf, _w, internals = recon_out if recon_out is not None else backend.recon(model, list(ids))
    _gamma, _beta, center, eps, _in_bias = backend.mlp_pre(model, layer)
    x = np.asarray(internals[layer]['mlp_in'], np.float64)[read_pos]
    a = float(x @ k['ghat'])
    sigma = norm_sigma(x, center, eps)
    u = float(controller_u(k, a, sigma))
    f_u = float(act(u))
    e_prime = f_u * k['k_write'] / a
    return {'e_prime': e_prime, 'u': u, 'f_u': f_u, 'k_read': k['k_read'], 'k_write': k['k_write'], 'c0': k['c0'], 'a': a, 'sigma': sigma, 'ghat': k['ghat']}
