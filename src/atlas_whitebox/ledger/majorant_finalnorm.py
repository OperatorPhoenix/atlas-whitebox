"""ledger/majorant_finalnorm.py — the zero-depth final-norm crossing bound (deliverable D).

WARRANTY_MAJORANT_PLAN §9, entered into scope by the s49 rider on MAJORANT_FEASIBILITY_S44: the
SHARP path supremum of the normalized-residual third derivative on FM.130's last-layer affine
family, and the readout |phi'''| bound FM.402's cubic remainder consumes there. A DIFFERENT
substrate from the LSE tower (`majorant.py`): the only nonlinearity is the final norm.

THE OBJECT. On the centered residual (P_f = the LayerNorm centering projector applied to both
inputs): r(t) = r0 + t*delta, n(t) = r(t)/sigma(t), sigma^2 = ||r||^2/D + eps_f. The crossing
scalar is phi(t) = alpha^T n(t) + b with alpha = P_f(gamma_f ⊙ d) and b the t-independent
constant (beta_f/b^U live ONLY in b — they are deliberately NOT inputs; no derivative of phi can
depend on them).

THE THEOREM (sharp, all eps_f >= 0; r0 not parallel to delta). The motion — including every
t-derivative — lies in the 2-plane Pi = span{r0, delta}; with the impact parameter
p = ||r0 x delta||/||delta|| (the distance from the origin to the path line in Pi):

    sup_t ||n'''(t)|| = 3 * sqrt(D) * lambda^3,     lambda = ||delta|| / sqrt(p^2 + D*eps_f),

an EQUALITY attained at closest approach t* = -(r0.delta)/||delta||^2; and at the scalar grain

    |phi'''(t)| <= (3/2) * sqrt(D) * Omega * lambda^3,     Omega = 2 * ||proj_Pi alpha||

(the planar diameter — NOT ||gamma_f||_inf: the readout direction is projected onto the motion
plane, never bounded coordinatewise). eps_f is the ENABLER: it enters only as +D*eps_f under the
impact parameter, strictly reduces the bound, and keeps it finite in the p -> 0 corner.

PARALLEL TYPING. r0 ∥ delta (p == 0: the path line passes through the origin) means the motion
has NO angular component — with eps_f = 0 the normalized residual is constant and every
derivative vanishes. The reader TYPES this case (kind="PARALLEL", bounds 0.0 at the rotational
grain) instead of dividing by a vanishing p (the plan's cell-2 discipline: a typed zero, never a
blow-up). Detection is RELATIVE (p <= parallel_rtol * ||r0_c||); the gate plants the exact case
with integer arithmetic (the exact-value tier of napkin 10).

Domain (the plan §9 verbatim): FM.130's last-layer MLP output-row scale/graft family (and the
NeoX last-layer parallel sibling); GPT-2/Llama last-layer head scale is NOT affine-eligible
(FM.128's serial MLP response). Requires delta_c != 0. Pure numpy; no model, no forward.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class FinalNormCrossingBound:
    """The §9 record: kind = "GENERIC" | "PARALLEL"; sup_n3 = the SHARP sup_t ||n'''(t)||;
    phi3_bound = the readout-grain bound (3/2)*sqrt(D)*Omega*lambda^3; sigma_min = the
    closest-approach norm scale sqrt(p^2/D + eps_f); t_star = the attaining abscissa (GENERIC)."""
    kind: str
    D: int
    eps_f: float
    p: float
    lam: float
    omega: float
    sup_n3: float
    phi3_bound: float
    sigma_min: float
    t_star: float | None

def finalnorm_crossing_bound(r0, delta, gamma_f, d, eps_f, *, center=True, parallel_rtol=1e-12):
    """The §9 sharp bound record on (r0, delta, gamma_f, d, eps_f). `center=True` applies the
    LayerNorm centering projector P_f to r0/delta/(gamma_f ⊙ d) (pass center=False only if the
    inputs are already centered). See the module docstring for the theorem and the typed
    PARALLEL branch."""
    r0 = np.asarray(r0, dtype=np.float64).ravel()
    delta = np.asarray(delta, dtype=np.float64).ravel()
    gamma_f = np.asarray(gamma_f, dtype=np.float64).ravel()
    d = np.asarray(d, dtype=np.float64).ravel()
    if not r0.shape == delta.shape == gamma_f.shape == d.shape:
        raise ValueError(f'r0, delta, gamma_f, d must share one shape (got {r0.shape}, {delta.shape}, {gamma_f.shape}, {d.shape})')
    D = int(r0.size)
    eps_f = float(eps_f)
    if eps_f < 0.0:
        raise ValueError('eps_f must be >= 0')

    def _c(v):
        return v - v.mean() if center else v
    r0c = _c(r0)
    dc = _c(delta)
    alpha = _c(gamma_f * d)
    nd = float(np.linalg.norm(dc))
    if nd == 0.0:
        raise ValueError('delta must be nonzero after centering (the §9 domain: P_f Delta != 0)')
    nr = float(np.linalg.norm(r0c))
    dot = float(r0c @ dc)
    cross2 = nr * nr * nd * nd - dot * dot
    p = math.sqrt(max(cross2, 0.0)) / nd
    if p <= parallel_rtol * nr or nr == 0.0:
        return FinalNormCrossingBound(kind='PARALLEL', D=D, eps_f=eps_f, p=p, lam=0.0, omega=0.0, sup_n3=0.0, phi3_bound=0.0, sigma_min=math.sqrt(p * p / D + eps_f), t_star=None)
    lam = nd / math.sqrt(p * p + D * eps_f)
    sup_n3 = 3.0 * math.sqrt(D) * lam ** 3
    e1 = r0c / nr
    d_perp = dc - dc @ e1 * e1
    npd = float(np.linalg.norm(d_perp))
    e2 = d_perp / npd
    proj2 = float(alpha @ e1) ** 2 + float(alpha @ e2) ** 2
    omega = 2.0 * math.sqrt(max(proj2, 0.0))
    phi3_bound = 1.5 * math.sqrt(D) * omega * lam ** 3
    return FinalNormCrossingBound(kind='GENERIC', D=D, eps_f=eps_f, p=p, lam=lam, omega=omega, sup_n3=sup_n3, phi3_bound=phi3_bound, sigma_min=math.sqrt(p * p / D + eps_f), t_star=-dot / (nd * nd))
