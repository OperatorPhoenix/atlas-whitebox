"""ledger/deviation_bound.py — the R1 deviation-recurrence comparison / OU-validity reader.

Deliverable (C) of the R1-noise instrument (`R1_NOISE_INSTRUMENTATION_S44.md`, frozen s44 at 788971f);
the three signatures frozen in `MAJORANT_FEASIBILITY_S44.md` §5.2 (W7 deliverable B), gated behind the
`factored_ou.py` assembler (deliverable A) which this module consumes. Replaces the OU-validity
*population test* (`R1_OU_CLOSURE_DERIVATION_S44.md` §6 items 1/3 — an empirical chi^2 adequacy
measurement) with a COMPUTED inequality:

  * ou_comparison_step (W7.4): one step of the discrete quadratic (Riccati-type) comparison recurrence
        e_{t+1} <= m_t e_t + (eta/2) kappa_t e_t^2 + eta*drive + eta^2*||c||.
  * ou_validity_ratio (W7.6): the OU-linearization honesty certificate
        rho_lin = kappa_t e_t / (2 lambda_ret)  (the FM.388-honesty analogue for the OU drift).
  * ou_comparison_envelope (W7.5): the self-consistent fixed-point bound + the chi<1 closure verdict +
        the rho_lin trustworthy verdict.

THE COEFFICIENT kappa_t. The comparison remainder is a VECTOR rho_t = drift - Hess.delta_theta in
R^{2Vd} (W7.1), ||rho_t|| <= kappa_seg/2 (W7.2), kappa_seg = sup_s sup_{||e||=1} |D^3 L(gamma(s))
[delta_theta, delta_theta, e]|. The landed `majorant.d3_operator_majorant` supplies the LOGIT-space
g'''-node (D^3 f term); for the FULL R1 PARAMETER-space kappa_seg the Faa di Bruno cross-terms
D^2 f[.,Z''] must be added (the OperatorMajorant docstring defers exactly this to "deliverable B").
This module supplies both: `realized_kappa_seg` (the exact param-space operator norm via the assembler,
the tight valid coefficient) and `r1_operator_kappa` (a closed-form conservative param-space majorant).

INDEFINITENESS IS HANDLED, NOT ASSUMED AWAY (W7 §4.6). m_t = ||M_t|| (spectral, on the retained
quotient) and lambda_ret (retained, positive) come from `factored_ou.retained_eigsys`; NEVER 1 - eta
lambda_min with a possibly-negative lambda_min. Magnitude reach is certified only where rho_lin < theta_lin
and chi < 1; ordinal elsewhere (H2/[226]).

PURE. numpy only; imports `majorant` (the landed kappa g'''-node) and `factored_ou` (the R1 assembler)
and `train.softmax_rows`. Gate: `_check_r1_noise.py`. NONCLAIMS: no stochastic-population run; the drive
scale for the MEAN recurrence is 0 (R1.20) and the pathwise Bernstein tail (W7 §4.6 route-2) is a named
page-2 follow-up out of this freeze's scope.
"""
import math
from dataclasses import dataclass
import numpy as np
from .majorant import d3_operator_majorant, osc, D3_CONST
from .train import softmax_rows
from . import factored_ou as fo
__all__ = ['ou_comparison_step', 'ou_validity_ratio', 'ou_comparison_envelope', 'DeviationBound', 'realized_kappa_seg', 'r1_operator_kappa']

def ou_comparison_step(e_t, *, m_t, kappa_t, drive_scale, c_scale, eta):
    """One step of the discrete quadratic comparison recurrence (W7.4):
    e_{t+1}_bound = m_t e_t + 0.5 eta kappa_t e_t^2 + eta drive_scale + eta^2 c_scale."""
    return m_t * e_t + 0.5 * eta * kappa_t * e_t ** 2 + eta * drive_scale + eta ** 2 * c_scale

def ou_validity_ratio(*, kappa_t, e_t, lambda_ret, eta):
    """rho_lin = kappa_t e_t / (2 lambda_ret)  (W7.6); the OU-linearization honesty certificate.
    eta is accepted for signature completeness (the ratio is eta-free; see W7 §4.4 order bookkeeping)."""
    if lambda_ret <= 0.0 or not np.isfinite(lambda_ret):
        return float('inf')
    return kappa_t * e_t / (2.0 * lambda_ret)

@dataclass
class DeviationBound:
    """The self-consistent OU deviation bound + verdicts (W7.5/W7.6).

    e_inf_bound   the stable fixed-point envelope of the comparison recurrence (W7.5), or inf
    chi           the quadratic-feedback ratio chi = eta kappa e_inf / (2(1-m)); closes iff chi < 1
    closes        m < 1 AND the fixed point is real AND chi < 1 (the linearization does not run away)
    rho_lin       the OU-linearization honesty ratio (= chi under 1-m ~ eta lambda_ret; W7 §4.4)
    trustworthy   closes AND rho_lin < theta_lin (magnitude reach is admissible)
    """
    e_inf_bound: float
    chi: float
    closes: bool
    rho_lin: float
    trustworthy: bool

def ou_comparison_envelope(*, m, kappa, drive_scale, eta, theta_lin=0.1):
    """The self-consistent fixed-point bound (W7.5) + the chi<1 closure verdict + the rho_lin verdict.

    The comparison recurrence e_{t+1} = m e + (eta/2) kappa e^2 + eta drive has fixed points solving
    (eta kappa/2) e^2 - (1-m) e + eta drive = 0. The STABLE (smaller) root is the envelope; it is real
    iff (1-m)^2 >= 2 eta^2 kappa drive and m < 1. chi = eta kappa e_inf/(2(1-m)); closes iff chi < 1.
    rho_lin == chi (they coincide under 1-m ~ eta lambda_ret, W7 §4.4). Returns a DeviationBound."""
    m = float(m)
    kappa = float(kappa)
    drive = float(drive_scale)
    eta = float(eta)
    if not m < 1.0 or not np.isfinite(m):
        return DeviationBound(float('inf'), float('inf'), False, float('inf'), False)
    gap = 1.0 - m
    if kappa <= 0.0:
        e_inf = eta * drive / gap
        chi = 0.0
        closes = True
    else:
        disc = gap * gap - 2.0 * eta * eta * kappa * drive
        if disc < 0.0:
            return DeviationBound(float('inf'), float('inf'), False, float('inf'), False)
        e_inf = (gap - math.sqrt(disc)) / (eta * kappa)
        chi = eta * kappa * e_inf / (2.0 * gap)
        closes = chi < 1.0
    rho_lin = chi
    trustworthy = bool(closes and rho_lin < theta_lin)
    return DeviationBound(float(e_inf), float(chi), bool(closes), float(rho_lin), trustworthy)

def realized_kappa_seg(E, U, dE, dU, n_x, N, P_emp, *, s_x=None, n_seg=17, T=1.0, fd_eps=1e-05):
    """The EXACT R1 PARAMETER-space kappa_seg = sup_{s in [0,T]} ||D^3 L(gamma(s))[dtheta,dtheta,.]||_2,
    via the assembler: f(s) = Hess(gamma(s)) . dtheta (a vector in R^{2Vd}); D^3 L[.,.,.] = f'(s); the
    operator norm is ||f'(s)||_2 (the ell2 dual). gamma(s) = (E + s dE, U + s dU). The tight VALID
    coefficient the comparison bound uses. Pure; uses factored_ou.hess_matvec (no dense assembly)."""
    E = np.asarray(E, np.float64)
    U = np.asarray(U, np.float64)
    dE = np.asarray(dE, np.float64)
    dU = np.asarray(dU, np.float64)
    P_emp = np.asarray(P_emp, np.float64)
    if s_x is None:
        s_x = n_x / N

    def hv(s):
        Es = E + s * dE
        Us = U + s * dU
        Zs = Es @ Us
        ps = softmax_rows(Zs)
        Gs = s_x[:, None] * (ps - P_emp)
        hE, hU = fo.hess_matvec(Es, Us, Gs, ps, s_x, dE, dU)
        return fo.flatten(hE, hU)
    kappa = 0.0
    for s in np.linspace(0.0, T, n_seg):
        d1 = (hv(s + fd_eps) - hv(s - fd_eps)) / (2.0 * fd_eps)
        kappa = max(kappa, float(np.linalg.norm(d1)))
    return kappa

def r1_operator_kappa(dE, dU, E, U, *, n_x=None, counts=None, segment=(0.0, 1.0)):
    """A closed-form CONSERVATIVE R1 parameter-space kappa_seg majorant (Faa di Bruno, W7 §4.2).

    D^3 L[dtheta,dtheta,e] = D^3 f[a,a,e~] + 2 D^2 f[a, gamma] + D^2 f[e~, 2 beta], with a = dE U + E dU
    the induced velocity, e~ = dE_e U + E dU_e the induced probe, beta = dE dU, gamma = dE dU_e + dE_e dU.
    Per-row uniform-tilt bounds |g'''[a,a,c]| <= osc(a)^2 osc(c)/4, |g''[c,d]| <= osc(c)osc(d)/4, and the
    per-unit-e probe/mixed osc bounds Pe_x = 2(||Ubar||_op + ||dU||_op + ||Ebar[x]|| + ||dE[x]||),
    Pg_x = 2(||dE[x]|| + ||dU||_op) (segment-safe on [0,T], T = max|t0|,|t1|). Rdot_x = osc(a_x) + 2 T
    osc(beta_x). kappa <= sum_x (n_x/N)[ (Rdot_x^2/4) Pe_x + 2 (Rdot_x/4) Pg_x + (Pe_x/2) osc(beta_x) ].
    A VALID (loose) upper bound — the parameter-space majorant the g'''-node alone does not supply."""
    dE = np.asarray(dE, np.float64)
    dU = np.asarray(dU, np.float64)
    E = np.asarray(E, np.float64)
    U = np.asarray(U, np.float64)
    V, d = E.shape
    if (n_x is None) == (counts is None):
        raise ValueError('provide exactly one of n_x or counts')
    nx = np.asarray(counts, np.float64).sum(axis=1) if counts is not None else np.asarray(n_x, np.float64)
    w = nx / nx.sum()
    t0, t1 = (float(segment[0]), float(segment[1]))
    T = max(abs(t0), abs(t1))
    a = dE @ U + E @ dU
    beta = dE @ dU
    osc_a = np.ptp(a, axis=1)
    osc_b = np.ptp(beta, axis=1)
    Rdot = osc_a + 2.0 * T * osc_b
    U_op = float(np.linalg.norm(U, 2))
    dU_op = float(np.linalg.norm(dU, 2))
    E_rows = np.linalg.norm(E, axis=1)
    dE_rows = np.linalg.norm(dE, axis=1)
    Pe = 2.0 * (U_op + T * dU_op + E_rows + T * dE_rows)
    Pg = 2.0 * (dE_rows + dU_op)
    term1 = Rdot ** 2 / 4.0 * Pe
    term2 = 2.0 * (Rdot / 4.0) * Pg
    term3 = Pe / 2.0 * osc_b
    return float((w * (term1 + term2 + term3)).sum())
