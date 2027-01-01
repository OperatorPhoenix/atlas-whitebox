"""sufficiency/axis.py — TIER 1: the local axis / subspace sufficiency test (FM.164–FM.166, FM.196,
FM.211).

THE DIFFERENTIAL FORM. Consumes a matrix-free `chains.LinOp` (matvec + rmatvec), never a matrix.

WHY THIS EXISTS — six scalar bets, zero successes, all scored on the wrong quantity. C65, C68, C91's
trajectory scalar, C92's CS→fate, C100's radius→fate, C107's fate score. FM.166 gives the **two**
conditions a scalar axis must satisfy, and they are DIFFERENT conditions:

    β = Q Jᵀd = 0    (LEFT  — the scalar future is insensitive to local fiber tangents)
    c = Q J d  = 0    (RIGHT — the axis tangent maps back into the axis)          [Q = I − ddᵀ]

Every one of those six bets was scored on the same-axis contraction

    α = dᵀJd

which tests NEITHER. `loop_gain` inserts a rank-one projector (FM.148) and retains ONE term of an
exact D-term fan (FM.149). `cycle_gain` multiplies two separately maximized secants (FM.153). `CS`
and the fixed-fan radius are exact fan arithmetic with no transport in them at all. The six
refutations are therefore NOT evidence that no scalar closes — they are evidence that the instrument
never tested the condition that would decide it.

So: **α is emitted ONLY alongside ‖β‖ and ‖c‖.** They are three different objects. A reader that
reports α alone is the failure mode this drawer was built to end, and gate cell 7 (large α, BOTH
residuals large, and a TWIN operator with the same α and zero residuals) fails for any reader that
regresses to a diagonal contraction.

NO SYMMETRY ASSUMPTION. `β = Q Jᵀd` REQUIRES `rmatvec`. FM.399 is explicit that
`top_eigen(symmetry_check=True)` validates the SUPPLIED rmatvec against matvec — it does NOT
establish `A = Aᵀ`. This is the general nonsymmetric path: the adjoint probe runs on EVERY call, and
a failing rmatvec VOIDs every other field (a wrong adjoint makes β meaningless, and a β computed
from a wrong adjoint is worse than no β at all).

NOT ANOTHER SᵀMS. `feedback.loop_jacobian` already returns the projected block `J_code = SᵀMS`
(FM.210). This drawer returns its COMPLEMENT — the off-subspace residual `(I − P_S)MS` — and repairs
the known FM.211 gap: `loop_jacobian`'s gate uses ORTHONORMAL planted axes, so it never exercises
the Gram correction `A_S = δI + G⁻¹J_code` nor the off-subspace residual (FM §13.11 item 3).

THE ONE RULE OF EVIDENCE: this module is linear algebra over caller-supplied closures. It never
installs a hook and never mutates a parameter. In practice the operator is
`backends.gpt2_torch.bridge_linop` / `margin_pullback` — the certified matrix-free slice
(FM.172–FM.173) — whose matvec/rmatvec are the exact forward/reverse derivatives of ONE from-weights
function, so an operator built from a model is still a native read.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from ..chains import LinOp, adjoint_residual, top_singular
from .void import Void, is_void
__all__ = ['AxisResidual', 'DiagError', 'SubspaceResidual', 'axis_sufficiency', 'diagonal_product_error', 'subspace_sufficiency']
ADJOINT_BAR = 1e-08
GRAM_COND_BAR = 10000000000.0
SEED = 20260713

@dataclass
class AxisResidual:
    """FM.166's two conditions, separately, plus the contraction that tests neither.

    `alpha` is NEVER emitted without `beta_norm` and `c_norm` beside it: when the adjoint probe
    fails, or the axis is degenerate, ALL of them are the same `Void`."""
    alpha: object
    beta: object
    c: object
    beta_norm: object
    c_norm: object
    beta_rel: object
    c_rel: object
    scale: object
    r_adjoint: float
    r_alg: object
    d: np.ndarray
    dim: int
    scale_converged: object = None
    void: object = None

@dataclass
class DiagError:
    """FM.196 — the EXACT error made by the diagonal product, the object that tells us for the first
    time what `loop_gain` (FM.150) / `cycle_gain` (FM.153) / every same-axis contraction in the
    project was actually missing:

        |dᵀJ_q K_qp d − (dᵀJ_q d)(dᵀK_qp d)| = |(Q J_qᵀ d)ᵀ(Q K_qp d)| ≤ ‖Q J_qᵀd‖ ‖Q K_qp d‖
    """
    exact: object
    bound: object
    cs_slack: object
    alpha_return: object
    alpha_transport: object
    product: object
    composed: object
    r_alg: object
    r_adjoint_return: float
    r_adjoint_transport: float
    void: object = None

@dataclass
class SubspaceResidual:
    """FM.165 (the off-subspace residual) + FM.211 (the Gram correction).

    `total = rᵀ 𝖦_qp d` where `𝖦_qp = J_return·K_qp` is FM.164's loop operator. NOTE the symbol
    collision in the plan: that `𝖦` is NOT the Gram `G = SᵀS`; both appear here and are named
    `total`/`gram` respectively."""
    retained: object
    residual: object
    total: object
    r_alg: object
    gram: object
    gram_cond: float
    A_S: object
    A_uncorrected: object
    gram_correction_gap: object
    J_code: object
    invariant_subspace_residual: object
    decay: float
    r_adjoint_return: float
    r_adjoint_transport: float
    void: object = None

def _probe(op, seed=SEED, n_pairs=3):
    """The FM.399 adjoint guard on a supplied (matvec, rmatvec) pair. Returns the worst relative
    residual. This runs on EVERY Tier-1 call: β = Q Jᵀd is meaningless without a true adjoint."""
    worst, _pairs = adjoint_residual(op, seed=seed, n_pairs=n_pairs)
    return float(worst)

def _unit(d):
    d = np.asarray(d, np.float64).ravel()
    nrm = float(np.linalg.norm(d))
    return (d, nrm)

def _square(op, name):
    m, n = op.shape
    if m != n:
        raise ValueError(f"{name}: FM.166's conditions need a square state map, got {op.shape}")
    return n

def _op_scale(op, seed=SEED):
    """σ₁(op) via the certified matrix-free `chains.top_singular` (never assembled). Returns
    (sigma1, converged)."""
    out = top_singular(op, k=1, seed=seed, n_seeds=1, check_adjoint=False)
    return (float(out['singular_values'][0]), bool(out['converged']))

def axis_sufficiency(op, d, *, adjoint_probe=True, seed=SEED, adjoint_bar=ADJOINT_BAR, scale=True):
    """FM.166's TWO conditions for a unit axis `d` and state map `J` (a `chains.LinOp`), computed
    exactly and SEPARATELY, with the contraction that tests neither reported beside them:

        α = dᵀJd,      β = Q Jᵀd  (LEFT),      c = Q J d  (RIGHT),      Q = I − ddᵀ

    ‖β‖ = 0 ⟺ the future is insensitive to the fiber (left/future-sufficiency).
    ‖c‖ = 0 ⟺ the axis line is invariant (right/invariant-line).
    α alone tests NEITHER. All three are emitted, always — or none of them are.

    `β` requires `rmatvec`. This is why Tier 1 CANNOT be built on a matvec-only operator, and why
    the FM.399 adjoint probe runs on every call: a supplied rmatvec that fails it makes every
    downstream number meaningless, so `r_adjoint` fires and every other field VOIDs."""
    if not isinstance(op, LinOp):
        raise TypeError('axis_sufficiency: op must be a chains.LinOp (matvec + rmatvec). A matvec-only operator cannot supply β = Q Jᵀd — that is the point.')
    D = _square(op, 'axis_sufficiency')
    d, nrm = _unit(d)
    if d.shape[0] != D:
        raise ValueError(f'axis_sufficiency: d has dim {d.shape[0]}, operator is {op.shape}')

    def _voided(v, r_adj=float('nan')):
        return AxisResidual(alpha=v, beta=v, c=v, beta_norm=v, c_norm=v, beta_rel=v, c_rel=v, scale=v, r_adjoint=r_adj, r_alg=v, d=d, dim=D, void=v)
    if not np.all(np.isfinite(d)) or nrm <= 0.0:
        return _voided(Void('zero_norm_axis', {'norm': nrm}))
    d = d / nrm
    r_adj = _probe(op, seed=seed) if adjoint_probe else float('nan')
    if adjoint_probe and (not r_adj <= float(adjoint_bar)):
        return _voided(Void('adjoint_failed', {'r_adjoint': r_adj, 'bar': float(adjoint_bar)}), r_adj)
    Jd = op.matvec(d)
    Jtd = op.rmatvec(d)
    alpha = float(d @ Jd)
    alpha_adj = float(d @ Jtd)
    r_alg = abs(alpha - alpha_adj)
    beta = Jtd - alpha * d
    c = Jd - alpha * d
    beta_norm = float(np.linalg.norm(beta))
    c_norm = float(np.linalg.norm(c))
    if scale:
        sigma1, converged = _op_scale(op, seed=seed)
    else:
        sigma1, converged = (None, None)
    if scale and sigma1 <= 0.0:
        zs = Void('zero_operator_scale', {'sigma1': sigma1})
        beta_rel = c_rel = zs
    elif scale:
        beta_rel, c_rel = (beta_norm / sigma1, c_norm / sigma1)
    else:
        beta_rel = c_rel = Void('zero_operator_scale', {'note': 'scale=False: no σ₁ was computed'})
    return AxisResidual(alpha=alpha, beta=beta, c=c, beta_norm=beta_norm, c_norm=c_norm, beta_rel=beta_rel, c_rel=c_rel, scale=sigma1, r_adjoint=r_adj, r_alg=r_alg, d=d, dim=D, scale_converged=converged, void=None)

def diagonal_product_error(op_return, op_transport, d, *, adjoint_probe=True, seed=SEED, adjoint_bar=ADJOINT_BAR):
    """FM.196 — the EXACT error made by the diagonal product on a composed map.

    For a return/consumer Jacobian `J_q` and a stack/transport map `K_qp`, the diagonal product
    (`loop_gain`, `cycle_gain`, every same-axis contraction in the project) computes
    `(dᵀJ_q d)(dᵀK_qp d)` where the truth is `dᵀJ_q K_qp d`. The discrepancy is EXACTLY

        |(Q J_qᵀ d)ᵀ (Q K_qp d)|   ≤   ‖Q J_qᵀ d‖₂ · ‖Q K_qp d‖₂

    Both the exact value AND the Cauchy–Schwarz bound are returned; `r_alg` is the closure of
    FM.196's identity (the two ways of computing the discrepancy must agree to the fp floor)."""
    for nm, op in (('op_return', op_return), ('op_transport', op_transport)):
        if not isinstance(op, LinOp):
            raise TypeError(f'diagonal_product_error: {nm} must be a chains.LinOp')
    D = _square(op_return, 'diagonal_product_error(op_return)')
    if op_transport.shape != (D, D):
        raise ValueError(f'diagonal_product_error: op_transport {op_transport.shape} != ({D},{D})')
    d, nrm = _unit(d)

    def _voided(v, ra=float('nan'), rt=float('nan')):
        return DiagError(exact=v, bound=v, cs_slack=v, alpha_return=v, alpha_transport=v, product=v, composed=v, r_alg=v, r_adjoint_return=ra, r_adjoint_transport=rt, void=v)
    if not np.all(np.isfinite(d)) or nrm <= 0.0:
        return _voided(Void('zero_norm_axis', {'norm': nrm}))
    d = d / nrm
    ra = _probe(op_return, seed=seed) if adjoint_probe else float('nan')
    rt = _probe(op_transport, seed=seed) if adjoint_probe else float('nan')
    if adjoint_probe and (not (ra <= float(adjoint_bar) and rt <= float(adjoint_bar))):
        return _voided(Void('adjoint_failed', {'r_adjoint_return': ra, 'r_adjoint_transport': rt, 'bar': float(adjoint_bar)}), ra, rt)
    Jtd = op_return.rmatvec(d)
    Kd = op_transport.matvec(d)
    alpha_return = float(d @ Jtd)
    alpha_transport = float(d @ Kd)
    product = alpha_return * alpha_transport
    composed = float(Jtd @ Kd)
    QJtd = Jtd - alpha_return * d
    QKd = Kd - alpha_transport * d
    exact_direct = abs(composed - product)
    exact_fm196 = abs(float(QJtd @ QKd))
    bound = float(np.linalg.norm(QJtd)) * float(np.linalg.norm(QKd))
    return DiagError(exact=exact_direct, bound=bound, cs_slack=bound - exact_direct, alpha_return=alpha_return, alpha_transport=alpha_transport, product=product, composed=composed, r_alg=abs(exact_direct - exact_fm196), r_adjoint_return=ra, r_adjoint_transport=rt, void=None)

def subspace_sufficiency(op_return, op_transport, S, r, d, *, decay=1.0, adjoint_probe=True, seed=SEED, adjoint_bar=ADJOINT_BAR, gram_cond_bar=GRAM_COND_BAR):
    """FM.165 + FM.211 — the off-subspace residual and the Gram-corrected projected map, for a
    proposed subspace `S` (columns; NOT assumed orthonormal — that is the ungated FM.211 gap).

        G   = SᵀS,     P_S = S G⁻¹ Sᵀ
        retained = rᵀ J_q P_S K_qp d
        R_S(r,d) = rᵀ J_q (I − P_S) K_qp d                                            [FM.165]
        A_S = δI + G⁻¹ J_code,     J_code = SᵀMS,     M = J_q·K_qp                    [FM.211]

    `retained + residual == rᵀ 𝖦_qp d` BY CONSTRUCTION; that closure is asserted and returned as
    `r_alg`. `A_S` is the coordinate-correct matrix to feed `feedback.loop_eigs` (the source passes
    `δI + J_code`, correct only when `G = I`); `A_uncorrected` and `gram_correction_gap` make the
    difference visible. `invariant_subspace_residual = ‖(I − P_S)MS‖_F` is FM.211's `R_S`: even with
    `G = I` the projected eigenvalues describe a true invariant restriction ONLY when it is zero.

    An ill-conditioned `G` returns `VOID(singular_gram)` with the condition number reported. It is
    NOT silently pseudo-inverted."""
    for nm, op in (('op_return', op_return), ('op_transport', op_transport)):
        if not isinstance(op, LinOp):
            raise TypeError(f'subspace_sufficiency: {nm} must be a chains.LinOp')
    D = _square(op_return, 'subspace_sufficiency(op_return)')
    if op_transport.shape != (D, D):
        raise ValueError(f'subspace_sufficiency: op_transport {op_transport.shape} != ({D},{D})')
    S = np.asarray(S, np.float64)
    if S.ndim != 2 or S.shape[0] != D:
        raise ValueError(f'subspace_sufficiency: S must be (D,k) with D={D}, got {S.shape}')
    r = np.asarray(r, np.float64).ravel()
    d = np.asarray(d, np.float64).ravel()
    if r.shape[0] != D or d.shape[0] != D:
        raise ValueError(f'subspace_sufficiency: r/d must have dim {D}')
    k = S.shape[1]

    def _voided(v, cond=float('nan'), ra=float('nan'), rt=float('nan')):
        return SubspaceResidual(retained=v, residual=v, total=v, r_alg=v, gram=v, gram_cond=cond, A_S=v, A_uncorrected=v, gram_correction_gap=v, J_code=v, invariant_subspace_residual=v, decay=float(decay), r_adjoint_return=ra, r_adjoint_transport=rt, void=v)
    ra = _probe(op_return, seed=seed) if adjoint_probe else float('nan')
    rt = _probe(op_transport, seed=seed) if adjoint_probe else float('nan')
    if adjoint_probe and (not (ra <= float(adjoint_bar) and rt <= float(adjoint_bar))):
        return _voided(Void('adjoint_failed', {'r_adjoint_return': ra, 'r_adjoint_transport': rt, 'bar': float(adjoint_bar)}), float('nan'), ra, rt)
    G = S.T @ S
    gram_cond = float(np.linalg.cond(G)) if k else float('inf')
    if not np.isfinite(gram_cond) or gram_cond > float(gram_cond_bar):
        return _voided(Void('singular_gram', {'gram_cond': gram_cond, 'bar': float(gram_cond_bar), 'k': int(k)}), gram_cond, ra, rt)
    Ginv = np.linalg.inv(G)

    def P_S(x):
        return S @ (Ginv @ (S.T @ x))
    Kd = op_transport.matvec(d)
    Jtr = op_return.rmatvec(r)
    total = float(Jtr @ Kd)
    P_Kd = P_S(Kd)
    retained = float(Jtr @ P_Kd)
    residual = float(Jtr @ (Kd - P_Kd))
    r_alg = abs(retained + residual - total)
    MS = np.column_stack([op_return.matvec(op_transport.matvec(S[:, j])) for j in range(k)])
    J_code = S.T @ MS
    A_S = float(decay) * np.eye(k) + Ginv @ J_code
    A_unc = float(decay) * np.eye(k) + J_code
    resid_S = MS - np.column_stack([P_S(MS[:, j]) for j in range(k)])
    inv_resid = float(np.linalg.norm(resid_S, ord='fro'))
    return SubspaceResidual(retained=retained, residual=residual, total=total, r_alg=r_alg, gram=G, gram_cond=gram_cond, A_S=A_S, A_uncorrected=A_unc, gram_correction_gap=float(np.max(np.abs(A_S - A_unc))) if k else 0.0, J_code=J_code, invariant_subspace_residual=inv_resid, decay=float(decay), r_adjoint_return=ra, r_adjoint_transport=rt, void=None)
