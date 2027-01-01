"""A GATED UNIT'S RESPONSE WITH NO DIRECTION CHOSEN: the Frobenius norm of the unit's rank-one Jacobian, the input norm's
scale sigma held, for a SwiGLU unit j (a dense model's MLP neuron, a routed expert's unit, a shared expert's unit).

THE DEFINITION (lane DEMO1's, A7: `release/DEMO1/followup_b.py`, part intact). Unit j reads h = gamma * x / sigma
(sigma = sqrt(mean(x^2) + eps), the norm's input x) and writes w * act_j * d_j, act_j = silu(g) * u, g = G_j . h,
u = U_j . h (G_j, U_j its gate and up rows, d_j its write column, w a routing weight or 1). With sigma held,
    d(write)/dx = w d_j (gamma * (silu'(g) u G_j + silu(g) U_j))^T / sigma,
a rank-one matrix, so its Frobenius norm is
    R = |w| ||d_j|| ||gamma * (rg G_j + ru U_j)|| / sigma,   rg = silu'(g) u,  ru = silu(g),
      = w ||d_j|| sqrt(rg^2 ngg + 2 rg ru ngu + ru^2 nuu) / sigma          (w >= 0)
with ngg = ||gamma*G_j||^2, nuu = ||gamma*U_j||^2, ngu = (gamma*G_j).(gamma*U_j), three numbers a unit carries for every
token. gamma is the norm's effective multiplier: the weight itself for Llama/Qwen2, 1 + weight for the zero-centred
RMSNorm of Qwen3.5 (`backends.qwen3_5_moe.rmsnorm_zc`).

WHERE IT CAME FROM. The reader was written twice: inline in lane DEMO1's `followup_b.py` (at `de01b21a83`), and as a
scalar function in lane MASK1's `mask1_response.py` ("no code imported"; at `673a2fcd7e`), its three numbers formed by
lane MASK1's `mask1_weights.py` (the same commit). This owner is lane MASK1's form, lifted (lane LIFT, A9, 2026-11-12):
`sig`, `silu`, `silu_prime` and
`resp_of` VERBATIM from `mask1_response.py`, and `jacobian_norms` the expression of `mask1_weights.py` (gate and up rows
[F, d], gamma [d]) made a function. The release's two copies stay as the record of their runs; new code imports this
owner. `silu` here is x * sigmoid(x) as both copies wrote it, which can differ from `backends.llama.silu`
(x / (1 + e^-x)) in the last bit; `silu_prime` is bit for bit `backends.llama.silu_prime`'s formula.

ADDED (lane LIFT): `resp_condition`, the expanded form's error amplification. The scalar form expands a squared norm, so
where gamma*(rg G_j + ru U_j) nearly cancels it loses relative accuracy as (|rg| sqrt(ngg) + |ru| sqrt(nuu))^2 / q,
q the expanded square, times a few units of the rounding of the three numbers (their sums over the width); on generic
units it is near 1 (lane MASK1's tie of the scalar to the explicit vector, 6.5e-16 at 16 sample experts). The gate plants
a unit each way.

NOT BUILT HERE (named): the per-unit response along a chosen direction (that is `readers.swiglu_layer_gain(...,
per_neuron=True)`); the response with sigma released (the norm's own Jacobian); a well-conditioned vector form from the
rows at each token (the gate's explicit path, which costs the width per unit and token). Gate: `--unit-response-check`
(`atlas_tools/_check_unit_response.py`).
"""
import numpy as np

def sig(x):
    return 1.0 / (1.0 + np.exp(-x))

def silu(x):
    return x * sig(x)

def silu_prime(x):
    s = sig(x)
    return s * (1.0 + x * (1.0 - s))

def resp_of(wt, rn, g, u, ngg, nuu, ngu, sigma):
    rg, ru = (silu_prime(g) * u, silu(g))
    q = rg * rg * ngg + 2 * rg * ru * ngu + ru * ru * nuu
    return wt * rn * np.sqrt(np.maximum(q, 0.0)) / sigma

def jacobian_norms(G, U, gam):
    """The three numbers of each unit's sigma-held rank-one Jacobian, from its gate rows G [F, d], up rows U [F, d] and the
    norm's effective multiplier gam [d]: (ngg, nuu, ngu) = (||gam*G_j||^2, ||gam*U_j||^2, (gam*G_j).(gam*U_j)), each [F]
    (lane MASK1's `mask1_weights.py`, its expression)."""
    G_arr = np.asarray(G, dtype=np.float64)
    U_arr = np.asarray(U, dtype=np.float64)
    gam_arr = np.asarray(gam, dtype=np.float64)
    if G_arr.ndim != 2 or U_arr.ndim != 2 or G_arr.shape != U_arr.shape or (G_arr.size == 0):
        raise ValueError(f'G and U must be non-empty 2D arrays with identical shape; got {G_arr.shape} and {U_arr.shape}')
    if gam_arr.ndim != 1 or gam_arr.shape[0] != G_arr.shape[1]:
        raise ValueError(f'gam must be 1D of length {G_arr.shape[1]}; got {gam_arr.shape}')
    Gg, Ug = (G_arr * gam_arr[None, :], U_arr * gam_arr[None, :])
    return ((Gg * Gg).sum(1), (Ug * Ug).sum(1), (Gg * Ug).sum(1))

def resp_condition(g, u, ngg, nuu, ngu):
    """How much the expanded form amplifies the rounding of its inputs: (|rg| sqrt(ngg) + |ru| sqrt(nuu))^2 / q (inf where
    q <= 0). The relative error of `resp_of` is about half of this times the relative rounding of ngg, nuu, ngu."""
    rg, ru = (silu_prime(g) * u, silu(g))
    q = rg * rg * ngg + 2 * rg * ru * ngu + ru * ru * nuu
    top = (np.abs(rg) * np.sqrt(ngg) + np.abs(ru) * np.sqrt(nuu)) ** 2
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(q > 0, top / np.where(q > 0, q, 1.0), np.inf)
