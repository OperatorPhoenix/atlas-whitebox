"""typed_transport.profile — the [170] tap-mass type profile + divergence + nulls (VERBATIM numerics).

The reader that had leaked into experiments/{170,171} (design_reads_170b.profile/dstat, run_170.state_reads,
run_171.profile_stat — three recopies of one machinery). Lifted once, callable scalar or batched.

The object: for a bridge left-singular basis U over the taps and its singular values sv, the sv²-weighted
per-type tap-mass PROFILE of the top-b left singular vectors —

    profile_τ = Σ_{k<b} w_k · ( Σ_{i∈τ} U[i,k]²  /  Σ_i U[i,k]² ),      w_k = sv_k² / Σ_{k'<b} sv_{k'}²

— its chi-square divergence D from the GLOBAL tap-count shares, the per-type ENRICHMENT e_τ = profile_τ/share_τ,
the WITHIN-LAYER type-label permutation null (the null absorbs the layer-mixture offset), the two-sided per-type
enrichment p, and the RANDOM-SUBSPACE calibration D (a random orthonormal b-frame through the identical machinery
— the napkin-139-P5 / 20b calibration class, which is what caught the frequency-contaminated basis).

Numerics are byte-VERBATIM with the banked experiments so the [170] burned reads reproduce at 0.0
(gate cell g, the banked-anchor tie).
"""
from __future__ import annotations
import numpy as np
from .bridge import b_covered

def tap_mass_profile(U, sv, b, type_codes, K):
    """The sv²-weighted per-type tap-mass profile of the top-b left singular vectors (VERBATIM [170]).

    U: (n_taps, ≥b) left singular basis; sv: (≥b,) singular values; type_codes: (n_taps,) in 0..K-1.
    Returns profile (K,) summing to 1.
    """
    U = np.asarray(U, np.float64)
    sv = np.asarray(sv, np.float64)
    codes = np.asarray(type_codes, np.int64)
    b = min(int(b), U.shape[1])
    w = sv[:b] ** 2 / (sv[:b] ** 2).sum()
    prof = np.zeros(K, np.float64)
    for k in range(b):
        u2 = U[:, k] ** 2
        m = np.array([u2[codes == tn].sum() for tn in range(K)]) / u2.sum()
        prof += w[k] * m
    return prof

def tap_mass_profile_batch(U, sv, b, code_matrix, K):
    """The BATCHED form: `code_matrix` is (M, n_taps) of type codes (M label assignments — e.g. the M
    permutation draws), returning (M, K) profiles through the IDENTICAL sv²-weighted machinery. Vectorized
    over M; ties the per-row scalar `tap_mass_profile` at the napkin-10 reduction floor (gate cell d)."""
    U = np.asarray(U, np.float64)
    sv = np.asarray(sv, np.float64)
    code_matrix = np.asarray(code_matrix, np.int64)
    b = min(int(b), U.shape[1])
    w = sv[:b] ** 2 / (sv[:b] ** 2).sum()
    u2 = U[:, :b] ** 2
    col_mass = u2.sum(axis=0)
    M = code_matrix.shape[0]
    prof = np.zeros((M, K), np.float64)
    for tn in range(K):
        sel = (code_matrix == tn).astype(np.float64)
        per_col = sel @ u2
        prof[:, tn] = per_col / col_mass @ w
    return prof

def divergence_D(profile, shares):
    """The chi-square divergence D = Σ_τ (profile_τ − share_τ)² / share_τ (VERBATIM). Accepts a single
    profile (K,) → float, or a batch (M, K) → (M,)."""
    profile = np.asarray(profile, np.float64)
    shares = np.asarray(shares, np.float64)
    d = ((profile - shares) ** 2 / shares).sum(axis=-1)
    return float(d) if d.ndim == 0 else d

def enrichment(profile, shares):
    """Per-type enrichment e_τ = profile_τ / share_τ (VERBATIM). Single (K,) or batch (M, K)."""
    return np.asarray(profile, np.float64) / np.asarray(shares, np.float64)

def type_label_permutation_null(U, sv, b, type_codes, layers, K, shares, n_perm, seed):
    """The WITHIN-LAYER type-label permutation null (VERBATIM [170]): each draw permutes type codes inside
    each layer (bridge + sv fixed), recomputes the profile and its D. Returns (null_D (n_perm,),
    null_prof (n_perm, K)). The permutation MOVES the profile (non-vacuous, napkin 20b) — the null absorbs
    the per-layer type-mixture offset by construction, so no hand correction."""
    U = np.asarray(U, np.float64)
    sv = np.asarray(sv, np.float64)
    codes = np.asarray(type_codes, np.int64)
    layers = np.asarray(layers)
    rng = np.random.default_rng(seed)
    layer_vals = sorted(set((int(x) for x in layers)))
    layer_idx = {l: np.where(layers == l)[0] for l in layer_vals}
    null_D = np.empty(n_perm, np.float64)
    null_prof = np.empty((n_perm, K), np.float64)
    for i in range(n_perm):
        tp = codes.copy()
        for l in layer_vals:
            idx = layer_idx[l]
            tp[idx] = tp[idx][rng.permutation(len(idx))]
        pr = tap_mass_profile(U, sv, b, tp, K)
        null_prof[i] = pr
        null_D[i] = divergence_D(pr, shares)
    return (null_D, null_prof)

def per_type_p(profile, null_prof, shares):
    """The two-sided per-type enrichment p: fraction of null profiles at least as far from the share as
    the observed (VERBATIM [170], the −1e-15 tie slack)."""
    profile = np.asarray(profile, np.float64)
    null_prof = np.asarray(null_prof, np.float64)
    shares = np.asarray(shares, np.float64)
    out = {}
    for j in range(len(shares)):
        dev = abs(profile[j] - shares[j])
        out[j] = float((abs(null_prof[:, j] - shares[j]) >= dev - 1e-15).mean())
    return out

def random_subspace_calibration(n_taps, b, type_codes, K, shares, seed):
    """The random-subspace calibration D (VERBATIM [170] / napkin 139-P5): a random orthonormal b-frame
    over the taps (QR of a Gaussian), uniform sv, through the IDENTICAL profile→D machinery. This is the
    calibration class that must ride in every basis fan — it caught the frequency-contaminated basis."""
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((int(n_taps), int(b)))
    Q, _ = np.linalg.qr(G)
    prof = tap_mass_profile(Q, np.ones(int(b)), int(b), type_codes, K)
    return float(divergence_D(prof, shares))

def profile_report(U, sv, tap_types, *, b=None, eps_cover=None, cap=24, n_perm=1000, seed_perm=0, seed_rand=1):
    """The full [170] statistic block on one (U, sv): D_obs, the within-layer permutation null (p50/p95/p99),
    per-type enrichment + two-sided p, the random-subspace calibration D, and the exact permutation p_exact.
    `tap_types` is a tapspace.TapTypes; b defaults to the covered-rank rule (b_covered) capped at `cap`.
    """
    U = np.asarray(U, np.float64)
    sv = np.asarray(sv, np.float64)
    codes, layers = (tap_types.type_codes, tap_types.layers)
    K, shares = (tap_types.K, tap_types.shares)
    if b is None:
        b = b_covered(sv, eps_cover=eps_cover, cap=cap) if eps_cover is not None else b_covered(sv, cap=cap)
    b = min(int(b), U.shape[1])
    prof = tap_mass_profile(U, sv, b, codes, K)
    D_obs = divergence_D(prof, shares)
    enr = enrichment(prof, shares)
    null_D, null_prof = type_label_permutation_null(U, sv, b, codes, layers, K, shares, n_perm, seed_perm)
    ptype = per_type_p(prof, null_prof, shares)
    D_rand = random_subspace_calibration(U.shape[0], b, codes, K, shares, seed_rand)
    p_exact = float((1 + int((null_D >= D_obs).sum())) / (1 + n_perm))
    names = tap_types.type_names
    return dict(b_used=int(b), D_obs=float(D_obs), null_p50=float(np.median(null_D)), null_p95=float(np.quantile(null_D, 0.95)), null_p99=float(np.quantile(null_D, 0.99)), null_min=float(null_D.min()), null_max=float(null_D.max()), p_exact=p_exact, clears_p95=bool(D_obs > float(np.quantile(null_D, 0.95))), D_randsub=D_rand, profile={names[j]: float(prof[j]) for j in range(K)}, enrichment={names[j]: float(enr[j]) for j in range(K)}, per_type_p={names[j]: ptype[j] for j in range(K)}, shares={names[j]: float(shares[j]) for j in range(K)})
