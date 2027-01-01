"""typed_transport.blockrot — the block-rotation null + off-type mixing statistic (the [173]-facing primitive).

The question: does a STATE CHANGE (U_s → U_s') rotate WITHIN type-labelled tap blocks (each type's
carried mass preserved, R block-diagonal by type), or does it MIX mass ACROSS type blocks? This is the
geometry primitive [173] (read-axis geometry) and [175] stand on; the sibling [173] instance owns the
condition-axis reader — this drawer owns the label-block mass primitive.

THE OFF-TYPE MIXING STATISTIC
  per-type subspace mass:  m_τ(U) = (1/b) Σ_{i∈τ} Σ_{k<b} U[i,k]²  = (1/b) Σ_{i∈τ} P[i,i]   (P = U_bU_bᵀ)
  — a share (Σ_τ m_τ = 1), a PROJECTOR diagonal, so it is O(b) GAUGE-INVARIANT (U → UQ leaves it fixed).
  off-type mixing:  T_mix(U_s, U_s') = Σ_τ ( m_τ(U_s') − m_τ(U_s) )²
  REACHABLE RANGE: T_mix ∈ [0, 2]  (0 iff the two per-type mass profiles agree; 2 iff disjoint point masses).

THE INVARIANCE (why the block-rotation is the CONTROL, not the significance null — napkin 20b):
  a within-type-block orthogonal R (block-diagonal by type) preserves per-type mass EXACTLY —
  m_τ(RU) = m_τ(U) for every τ — so T_mix(U, RU) = 0 at machine zero. A block-rotation surrogate is
  therefore the NEGATIVE CONTROL (its T_mix distribution is a point mass at 0); using it as a
  SIGNIFICANCE null for T_mix would be vacuous by construction (the transform is an invariance of the
  statistic — the exact napkin-20b trap). The non-vacuous SIGNIFICANCE null is the WITHIN-LAYER
  TYPE-LABEL PERMUTATION (`label_permutation_null_mixing`): relabelling MOVES the per-type masses, so its
  T_mix distribution has width — that is the null a real cross-type-mixing claim scores against.

FAILABLE (gate cell f): a planted within-block rotation → T_mix ≈ 0 (a leak shows T_mix > 0); a planted
cross-type mass move → T_mix well above 0 and above the label-permutation p95 (detected).
"""
from __future__ import annotations
import numpy as np

def per_type_subspace_mass(U, type_codes, K, b=None):
    """The normalized per-type projector-diagonal mass m_τ (a share, O(b)-gauge-invariant). U (n, ≥b)."""
    U = np.asarray(U, np.float64)
    codes = np.asarray(type_codes, np.int64)
    b = U.shape[1] if b is None else min(int(b), U.shape[1])
    p_diag = (U[:, :b] ** 2).sum(axis=1)
    m = np.array([p_diag[codes == t].sum() for t in range(K)], np.float64)
    tot = m.sum()
    return m / tot if tot > 0 else m

def off_type_mixing(U_s, U_sp, type_codes, K, b_s=None, b_sp=None):
    """T_mix = Σ_τ (m_τ(U_s') − m_τ(U_s))² ∈ [0, 2]. 0 under a within-type-block rotation (the mass
    profile is preserved); > 0 when the state change moves mass across type blocks."""
    m0 = per_type_subspace_mass(U_s, type_codes, K, b_s)
    m1 = per_type_subspace_mass(U_sp, type_codes, K, b_sp)
    return float(((m1 - m0) ** 2).sum())

def block_rotation_surrogate(U, block_codes, K, seed, b=None):
    """A within-block orthogonal surrogate R·U (R block-diagonal by `block_codes`): each type block's tap
    rows get their own random orthogonal mix. Preserves per-type mass EXACTLY, so off_type_mixing(U, ·)
    is 0 at machine zero — the NEGATIVE CONTROL / label-preserving block-rotation null. U (n, b_cols)."""
    U = np.asarray(U, np.float64)
    codes = np.asarray(block_codes, np.int64)
    b = U.shape[1] if b is None else min(int(b), U.shape[1])
    out = U[:, :b].copy()
    rng = np.random.default_rng(seed)
    for t in range(K):
        idx = np.where(codes == t)[0]
        if len(idx) <= 1:
            continue
        G = rng.standard_normal((len(idx), len(idx)))
        Q, _ = np.linalg.qr(G)
        out[idx] = Q @ out[idx]
    return out

def label_permutation_null_mixing(U_s, U_sp, type_codes, layers, K, n_perm, seed, b_s=None, b_sp=None):
    """The non-vacuous SIGNIFICANCE null for T_mix: within-LAYER type-label permutation (both bases fixed;
    the labels relabelled together each draw). Relabelling MOVES the per-type masses → a non-degenerate
    T_mix distribution. Returns null_T (n_perm,). (Contrast block_rotation_surrogate, which is the
    invariance-CONTROL and gives T≡0.)"""
    U_s = np.asarray(U_s, np.float64)
    U_sp = np.asarray(U_sp, np.float64)
    codes = np.asarray(type_codes, np.int64)
    layers = np.asarray(layers)
    b_s = U_s.shape[1] if b_s is None else min(int(b_s), U_s.shape[1])
    b_sp = U_sp.shape[1] if b_sp is None else min(int(b_sp), U_sp.shape[1])
    p0 = (U_s[:, :b_s] ** 2).sum(axis=1)
    p1 = (U_sp[:, :b_sp] ** 2).sum(axis=1)
    layer_vals = sorted(set((int(x) for x in layers)))
    layer_idx = {l: np.where(layers == l)[0] for l in layer_vals}
    rng = np.random.default_rng(seed)
    null_T = np.empty(n_perm, np.float64)
    for i in range(n_perm):
        tp = codes.copy()
        for l in layer_vals:
            idx = layer_idx[l]
            tp[idx] = tp[idx][rng.permutation(len(idx))]
        m0 = np.array([p0[tp == t].sum() for t in range(K)])
        m0 /= m0.sum()
        m1 = np.array([p1[tp == t].sum() for t in range(K)])
        m1 /= m1.sum()
        null_T[i] = float(((m1 - m0) ** 2).sum())
    return null_T

def off_type_mixing_report(U_s, U_sp, tap_types, *, b_s=None, b_sp=None, n_perm=1000, seed=0):
    """Convenience: T_mix + its within-layer label-permutation significance null (p50/p95/p-value) +
    the reachable range. `tap_types` is a tapspace.TapTypes."""
    codes, layers, K = (tap_types.type_codes, tap_types.layers, tap_types.K)
    T = off_type_mixing(U_s, U_sp, codes, K, b_s, b_sp)
    null_T = label_permutation_null_mixing(U_s, U_sp, codes, layers, K, n_perm, seed, b_s, b_sp)
    p = float((1 + int((null_T >= T).sum())) / (1 + n_perm))
    return dict(T_mix=T, reachable_range=[0.0, 2.0], null_p50=float(np.median(null_T)), null_p95=float(np.quantile(null_T, 0.95)), null_min=float(null_T.min()), null_max=float(null_T.max()), p_exact=p, clears_p95=bool(T > float(np.quantile(null_T, 0.95))), m_s={tap_types.type_names[t]: float(v) for t, v in enumerate(per_type_subspace_mass(U_s, codes, K, b_s))}, m_sp={tap_types.type_names[t]: float(v) for t, v in enumerate(per_type_subspace_mass(U_sp, codes, K, b_sp))})
