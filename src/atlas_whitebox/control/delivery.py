"""control/delivery.py — delivery_pullback: the FIXED-NORM delivered-margin coordinate of a write row.

The [167] delivery-direction read, lifted (atlas-whitebox `167-delivery-rebind/run_167.py` +
`design_reads_d1d2.py`, the σ-fixed ĝ construction). `backends.fan_through_norm` is LINEAR in its
write argument at a FIXED realized norm σ_s, so the map δw ↦ Δm_s^{σ-fixed}(δw) — a write
perturbation's exact contribution to a decided margin direction d through the final norm, holding
σ fixed — is a covector r_s (the row-space PULLBACK of the margin):

    Δm_s^{σ-fixed}(δw) = ⟨r_s, δw⟩ ,      r_s = pullback(γ_f, σ_s, d) .

r_s is recovered by BASIS APPLICATION of `fan_through_norm` (the [167] recipe) and certified linear
at machine zero (≤1e-12; the in-run σ-fixed linearity certificate comes along as the reader's own
certificate). Its unit direction r̂_s = r_s/‖r_s‖ is σ-INDEPENDENT (r scales as 1/σ). For a write
row w the DELIVERY PROJECTION is w·r̂_s, and the σ-fixed ERASE FAMILY that cancels the row's delivered
push is δ_s(u) = −u·(w·r̂_s)·r̂_s (run_167.py's graft). LayerNorm centers the write (center=True);
RMSNorm does not — backend-parametric via the same kernel.
"""
import numpy as np
from ..backends import fan_through_norm, norm_sigma

def delivery_pullback(gamma, sigma, d_margin, center=True, cert_seed=0, n_cert=3, cert_tol=1e-12):
    """The row-space pullback covector r_s of the σ-fixed delivered margin, via basis application of
    `fan_through_norm` (the [167] recipe), with the linearity certificate.

    gamma    : [d]     the final-norm scale (γ_f).
    sigma    : float   the state's FIXED realized normalization scale σ_s (`backends.norm_sigma`).
    d_margin : [d]     the decided margin direction in logit space (e.g. U[top] − U[runner]).
    center   : LayerNorm (True) centers the write; RMSNorm (False) does not.

    Returns {"r", "rhat", "cert_max_err"}: r_s [d] with Δm_s^{σ-fixed}(δw) = ⟨r_s, δw⟩ (EXACT, since
    the σ-fixed fan is linear), r̂_s = r_s/‖r_s‖ (σ-independent), and the max |fan(v) − ⟨r_s, v⟩| over
    n_cert random probes (≤ cert_tol; raises otherwise — the σ-fixed linearity certificate)."""
    gamma = np.asarray(gamma, np.float64)
    d_margin = np.asarray(d_margin, np.float64)
    d = gamma.shape[-1]
    r = np.array([fan_through_norm(e, gamma, sigma, d_margin, center) for e in np.eye(d)], np.float64)
    rng = np.random.default_rng(cert_seed)
    max_err = 0.0
    for _ in range(n_cert):
        v = rng.standard_normal(d)
        max_err = max(max_err, abs(fan_through_norm(v, gamma, sigma, d_margin, center) - float(v @ r)))
    if max_err > cert_tol:
        raise AssertionError(f'delivery_pullback: σ-fixed linearity certificate FAIL {max_err:.3e} > {cert_tol:.0e}')
    nrm = float(np.linalg.norm(r))
    return {'r': r, 'rhat': r / nrm, 'cert_max_err': float(max_err), 'r_norm': nrm}

def delivery_projection(write_row, rhat):
    """The delivered-margin projection of a write row onto the unit pullback: w·r̂_s (the [167]
    proj_w860_ghat). |w·r̂_s| is how much of the row lands on the decided margin at fixed norm."""
    return float(np.asarray(write_row, np.float64) @ np.asarray(rhat, np.float64))

def erase_family(write_row, rhat, u):
    """The σ-fixed ERASE family δ_s(u) = −u·(w·r̂_s)·r̂_s — the write-row edit that cancels a fraction
    u of the row's DELIVERED push onto the decided margin (run_167.py's grafted_write). `u` scalar or
    [S]; returns [d] (scalar u) or [S, d]. Grafting −(w·r̂_s)·r̂_s (u=1) removes the delivered
    component while leaving the σ-orthogonal part of w intact."""
    w = np.asarray(write_row, np.float64)
    rhat = np.asarray(rhat, np.float64)
    proj = float(w @ rhat)
    u = np.asarray(u, np.float64)
    if u.ndim == 0:
        return -float(u) * proj * rhat
    return -np.multiply.outer(u, proj * rhat)

def delivery_pullback_at_state(model, ids, pos, d_margin, backend=None, center=None, eps=None, cert_seed=0, n_cert=3, cert_tol=1e-12):
    """Convenience: recon ONE base state, read its fixed realized norm σ_s at `pos`, and build the
    delivery pullback for the logit direction `d_margin`. Returns the `delivery_pullback` dict plus
    "sigma" and "pos". Backend-parametric (gpt2 fp64 the gated requirement)."""
    if backend is None:
        from ..backends.gpt2 import GPT2
        backend = GPT2
    gamma, beta, ctr, ef = backend.final_norm(model)
    gamma = np.asarray(gamma, np.float64)
    if center is None:
        center = ctr
    if eps is None:
        eps = ef
    with backend.exact_context():
        ro = backend.recon(model, ids)
    resid_final = np.asarray(ro[1], np.float64)
    sigma = float(norm_sigma(resid_final[pos], center, eps))
    out = delivery_pullback(gamma, sigma, d_margin, center=center, cert_seed=cert_seed, n_cert=n_cert, cert_tol=cert_tol)
    out['sigma'] = sigma
    out['pos'] = pos
    return out
