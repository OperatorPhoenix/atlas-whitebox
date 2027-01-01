"""prior/beta_floor.py — the β-prior stationary logit floor (atom-swarm lift).

Promoted from the atom-swarm breadboard `swarm/beta-floor/` (agent-built + machine-zero-gated + adversarially
re-verified). The final LayerNorm gives logit_v = (γ·(x−μ)/σ)@U[v] + β@U[v]; the SECOND term (U@β)[v] is
INDEPENDENT of the residual x — a per-token, context-free offset: the STATIONARY PRIOR the choice surface floats
on (a LEVEL, not a movement; [034] corr(U·β, ln π) 0.66–0.68; [038] perturbation flips land in its top decile; the
canon EDC floor). The engine's fan returns only the SCALAR margin projection con['ln_f_bias']=β·d for ONE
(target−foil) direction; no reader assembled the WHOLE-VOCAB floor softmax(U@β) as a distribution — this drawer does.

NATIVE reads (docs/ATLAS_TOOLS.md): recompute from the weights (U and β); no hook. Backend-parametric (β=None on
RMSNorm backends → no floor). Gated by `--prior-check` (the LN identity closes on any net; a planted U@β=log p is
recovered exact; the constant-residual token reads the floor directly; the nulls hold).
"""
import numpy as np

def beta_floor(model, backend=None):
    """The context-free STATIONARY logit floor the choice surface sits on: floor = U @ β  [V]. From the final LN
    logit_v = (γ·(x−μ)/σ)@U[v] + β@U[v], the second term (U@β)[v] is INDEPENDENT of the residual — a per-token
    offset. β=None (RMSNorm backends: no learned bias) → zeros (no floor)."""
    from ..backends.gpt2 import GPT2
    backend = backend or GPT2
    U = np.asarray(backend.unembed(model), np.float64)
    _gamma, beta, _center, _eps = backend.final_norm(model)
    if beta is None:
        return np.zeros(U.shape[0])
    return U @ np.asarray(beta, np.float64)

def beta_floor_prior(model, backend=None):
    """softmax(U@β) — the whole-vocab stationary PRIOR distribution (the object the engine's scalar
    con['ln_f_bias']=β·d never assembles)."""
    z = beta_floor(model, backend)
    e = np.exp(z - z.max())
    return e / e.sum()

def floor_identity_residual(model, ids, backend=None):
    """THE IDENTITY (the gate form): for `ids`, max|recon_logits − centered_term − floor| over all positions, where
    centered_term[pos] = (γ·(x−μ)/σ) @ Uᵀ at resid_final[pos] and floor = U@β. This is a STRUCTURAL identity of the
    final LN — it closes to fp64 machine-zero on ANY net (planted or random). Returns max|Δ|."""
    from ..backends.gpt2 import GPT2
    backend = backend or GPT2
    logits, resid_final, _w, _i = backend.recon(model, list(ids))
    U = np.asarray(backend.unembed(model), np.float64)
    gamma, _beta, center, eps = backend.final_norm(model)
    gamma = np.asarray(gamma, np.float64)
    x = np.asarray(resid_final, np.float64)
    xc = x - x.mean(-1, keepdims=True) if center else x
    sig = np.sqrt((xc * xc).mean(-1, keepdims=True) + eps)
    term = xc / sig * gamma @ U.T
    floor = beta_floor(model, backend)
    return float(np.abs(np.asarray(logits, np.float64) - term - floor[None, :]).max())
