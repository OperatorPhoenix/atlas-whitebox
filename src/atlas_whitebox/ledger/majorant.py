"""ledger/majorant.py — the ledger path-supremum MAJORANT reader (the WARRANTY_MAJORANT lift).

The one dead crosswalk row was `automation.warranty.warranty_bound`: a SAMPLED D3/D4 grid is not
`sup_t |phi'''(t)|` — a spike between grid points defeats it (FM §30.7–30.9; OPEN_AUTHORITY, never
CERTIFIED). This drawer supplies the honest object §30.9 itself named ("an independently proved global
D4 bound … or validated path supremum") on the ledger §20 substrates, where it CLOSES in closed form.

THE CORE LEMMA (WARRANTY_MAJORANT_PLAN §2 / FM §30.6). Along one softmax table row, fix a base logit
`w` and a direction `u`, and let g(t) = LSE(w + t u) = log sum_y exp(w_y + t u_y). With p_t the tilted
softmax measure, the classical cumulant identities are g'' = Var_{p_t}(u), g''' = mu_3(u; p_t),
g'''' = mu_4(u; p_t) − 3 Var(u)^2. For ANY probability measure supported on a set of diameter
r = osc(u) = max_y u_y − min_y u_y:

    Var   <= r^2/4                          (Popoviciu)
    |mu_3| <= Var * max|u−Eu| <= r^3/4      (and the SHARP two-point extremal r^3/(6*sqrt 3))
    mu_4  <= Var * r^2 <= r^4/4    =>  |g''''| <= mu_4 + 3 Var^2 <= r^4/4 + 3 r^4/16 = 7 r^4/16

Because these hold for EVERY measure on the support — hence for p_t at every t — they are UNIFORM over
the entire path, with no grid, no sampling, no spike escape:

    sup_t |g'''(t)|  <= (1/4)  osc(u)^3          sup_t |g''''(t)| <= (7/16) osc(u)^4.

`osc` annihilates the per-row additive gauge (FM.246's unidentified constant), so the bound is stated in
gauge-invariant coordinates by construction (see `osc`, and the gate's gauge cell).

THE R0 CORPUS MAJORANT (§3, path-GLOBAL, exact constants). The R0 loss (FM.248–FM.249) is, up to a
W-independent constant, L(W) = const + sum_x (n_x/N) [ LSE(W_x) − <P_emp,x, W_x> ]. The linear term has
NO derivatives above order one, so for a parameter direction `delta` with row oscillations
r_x = osc(delta_x):

    sup_t |D^3 L(W + t delta)| <= (1/4)  sum_x (n_x/N) r_x^3      (r0_majorant.d3_majorant)
    sup_t |D^4 L(W + t delta)| <= (7/16) sum_x (n_x/N) r_x^4      (r0_majorant.d4_majorant)

A TRUE path-supremum majorant: global in t, closed-form, computable from (n_x, delta) alone, immune by
construction to the between-grid spike. No segment needed for R0. The per-row `osc`-weighted sum is
strictly tighter than a max-over-rows aggregate, and (being direction-explicit) it RANKS directions and
rows by band-trustworthiness.

THE FM.388 HONESTY MARGIN (§6–§7). The freedom band `b_j = sqrt(2 eps f_bar_j)` (FM.387) is the
QUADRATIC-model reach of a margin coordinate; the band is honest only when the Taylor remainder past the
quadratic, R_{>=3}, is negligible against the quadratic loss it spends. `honesty_margin` prices exactly
that. PRECISELY WHAT IS COMPARED (the plan asks this be documented):

  * PRECONDITION on the caller. `delta` is the parameter displacement to the freedom-band EDGE — the
    KKT step delta* = sqrt(2 eps / f) H^+ g (field.reachable_delta's geometry) — so that the quadratic
    loss it spends is exactly `epsilon`: (1/2) delta*^T H delta* = epsilon. The caller owns H and builds
    delta*; the reader NEVER touches H. It certifies |R_{>=3}| from osc(delta) alone.
  * quad_term  = epsilon                     — the quadratic loss the band spends at its edge.
  * r3_bound   = d3_majorant / 6             — the FM.402 remainder bound |R_2(1)| <= (|alpha|^3/6)
                                               sup_{[0,1]}|phi'''|, at the unit band step alpha = 1,
                                               with sup_{[0,1]}|phi'''| <= d3_majorant (path-global).
  * honesty_ratio = r3_bound / epsilon;  trustworthy = (ratio < honesty_threshold).
  * band = sqrt(2 eps f_tau)                 — the FM.387 margin band itself, reported for reference.

The band is CERTIFIED honest when honesty_ratio << 1: the certified remainder is small against the
quadratic term the band already spends. The threshold is a policy choice (default 0.1), disclosed, never
a promise about tightness.

THE R1 FACTORED EXTENSION (§4, segment-relative). For Z = EU and a joint direction (delta_E, delta_U)
the logit path is quadratic, W_x(t) = w_x + t a_x + t^2 b_x with a = delta_E U + E delta_U,
b = delta_E delta_U. By Faa di Bruno (W''' = 0):

    phi'''  = g'''[Wdot,Wdot,Wdot] + 3 g''[Wdot,Wddot]
    phi'''' = g''''[Wdot^4] + 6 g'''[Wdot,Wdot,Wddot] + 3 g''[Wddot,Wddot]

with Wdot = a + 2t b, Wddot = 2 b. On a declared segment [t0, t1] (T = max(|t0|,|t1|)),
osc(Wdot(t)) <= osc(a) + 2 T osc(b) =: Rdot and osc(Wddot) = 2 osc(b) =: Rddot, and the §2 uniform
moment bounds (|g''[c,d]| <= osc(c) osc(d)/4, |g'''[c,c,d]| <= osc(c)^2 osc(d)/4) close every term:

    d3_majorant_R1 = sum_x (n_x/N) [ (1/4) Rdot^3 + (3/4) Rdot Rddot ]
    d4_majorant_R1 = sum_x (n_x/N) [ (7/16) Rdot^4 + (6/4) Rdot^2 Rddot + (3/4) Rddot^2 ].

Segment-relative, still spike-immune, still gauge-clean; the substrate is INDEFINITE along such paths
and the majorant assumes no PSD anywhere.

PURE. numpy only; no model, backend, forward, callback, RNG, or tolerance. Gate: `_check_majorant.py`.
NONCLAIMS (plan §8): not the general `warranty_bound` API (arbitrary loss, stays OPEN_AUTHORITY); no
GPT-2-class / deep-composition extension (the chain-rule constants blow up with depth); no tightness or
usefulness promise (disclosed, never asserted); no admission into FM (a later §61.8 static refresh
compiles it if the source lands).
"""
import math
from dataclasses import dataclass
import numpy as np
D3_CONST = 0.25
D3_CONST_SHARP = 1.0 / (6.0 * math.sqrt(3.0))
D4_CONST = 7.0 / 16.0
D3_OP_CONST = math.sqrt(2.0) / 4.0
__all__ = ['osc', 'MajorantR0', 'r0_majorant', 'HonestyMargin', 'honesty_margin', 'MajorantR1', 'r1_majorant_ab', 'r1_majorant', 'OperatorMajorant', 'd3_operator_majorant', 'D3_CONST', 'D3_CONST_SHARP', 'D4_CONST', 'D3_OP_CONST']

def osc(delta):
    """Per-row oscillation osc(delta_x) = max_y delta_x[y] − min_y delta_x[y], row-wise.

    GAUGE (FM.246): unchanged by adding a per-row additive constant, because max and min shift by the
    same constant. `delta` is (n_rows, vocab) — the parameter direction as per-row blocks over the
    vocabulary axis. Returns a length-n_rows vector of nonnegative oscillations."""
    delta = np.asarray(delta, dtype=np.float64)
    if delta.ndim != 2:
        raise ValueError(f'delta must be 2-D (rows x vocab); got shape {delta.shape}')
    return np.ptp(delta, axis=1)

def _weights(n_x, counts, n_rows):
    """Resolve the corpus row weights n_x (and N = sum) from either an explicit n_x vector or a
    (V x V) count table `counts` (n_x = row sums). Exactly one must be supplied."""
    if (n_x is None) == (counts is None):
        raise ValueError('provide exactly one of n_x (per-row weights) or counts (V x V table)')
    if counts is not None:
        C = np.asarray(counts, dtype=np.float64)
        if C.ndim != 2:
            raise ValueError(f'counts must be a 2-D table; got shape {C.shape}')
        nx = C.sum(axis=1)
    else:
        nx = np.asarray(n_x, dtype=np.float64).ravel()
    if nx.shape != (n_rows,):
        raise ValueError(f'row weights shape {nx.shape} != ({n_rows},) rows of delta')
    if np.any(nx < 0):
        raise ValueError('row weights n_x must be nonnegative counts')
    N = float(nx.sum())
    if N <= 0.0:
        raise ValueError('total weight N = sum(n_x) must be positive')
    return (nx, N)

@dataclass(frozen=True)
class MajorantR0:
    """The R0 corpus-loss majorant record (WARRANTY_MAJORANT_PLAN §3).

    osc          per-row oscillation osc(delta_x)                                   [n_rows]
    weight       n_x / N                                                            [n_rows]
    n_x, N       the corpus row weights and their total
    d3_contrib   per-row contribution D3_CONST (n_x/N) osc^3 (sums to d3_majorant)  [n_rows]
    d4_contrib   per-row contribution D4_CONST (n_x/N) osc^4 (sums to d4_majorant)  [n_rows]
    d3_majorant  sup_t |D^3 L(W + t delta)| bound = (1/4)  sum (n_x/N) osc^3        (path-global)
    d4_majorant  sup_t |D^4 L(W + t delta)| bound = (7/16) sum (n_x/N) osc^4        (path-global)
    d3_majorant_sharp  the tighter, still-valid two-point-extremal D3 bound (1/(6 sqrt 3) constant)
    """
    osc: np.ndarray
    weight: np.ndarray
    n_x: np.ndarray
    N: float
    d3_contrib: np.ndarray
    d4_contrib: np.ndarray
    d3_majorant: float
    d4_majorant: float
    d3_majorant_sharp: float

def r0_majorant(delta, *, n_x=None, counts=None):
    """The R0 corpus-loss D3/D4 path-supremum majorant for parameter direction `delta`.

    delta: (n_rows, vocab) per-row blocks. Weights via n_x OR counts (exactly one). PATH-GLOBAL: the
    returned d3_/d4_majorant bound sup over ALL t of |D^3 L| / |D^4 L| along W + t delta — no segment,
    no sampling, immune to the between-grid spike. Pure closed form."""
    o = osc(delta)
    nx, N = _weights(n_x, counts, o.shape[0])
    w = nx / N
    o3 = o ** 3
    o4 = o ** 4
    d3c = D3_CONST * w * o3
    d4c = D4_CONST * w * o4
    return MajorantR0(osc=o, weight=w, n_x=nx, N=N, d3_contrib=d3c, d4_contrib=d4c, d3_majorant=float(d3c.sum()), d4_majorant=float(d4c.sum()), d3_majorant_sharp=float((D3_CONST_SHARP * w * o3).sum()))

@dataclass(frozen=True)
class HonestyMargin:
    """The FM.388 freedom-band honesty record (see the module docstring for PRECISELY what is compared).

    epsilon         the quadratic loss budget the band spends at its edge (= quad_term)
    f_tau           caller-supplied freedom g^T H^+ g (a retained-subspace value)
    band            sqrt(2 epsilon f_tau) — the FM.387 margin band, reported for reference
    d3_majorant     the path-global R0 D3 majorant for delta
    r3_bound        d3_majorant / 6 — the FM.402 remainder bound |R_{>=3}| at the unit band step
    quad_term       = epsilon
    honesty_ratio   r3_bound / epsilon
    honesty_threshold  the (policy) cutoff; trustworthy = honesty_ratio < honesty_threshold
    trustworthy     the certified verdict: the band's quadratic reach dominates the certified remainder
    """
    epsilon: float
    f_tau: float
    band: float
    d3_majorant: float
    r3_bound: float
    quad_term: float
    honesty_ratio: float
    honesty_threshold: float
    trustworthy: bool

def honesty_margin(delta, epsilon, f_tau, *, n_x=None, counts=None, honesty_threshold=0.1):
    """Price the FM.388 remainder against the FM.387 band's quadratic term for the band-step `delta`.

    PRECONDITION: `delta` is the parameter step to the freedom-band edge, so (1/2) delta^T H delta =
    epsilon (the caller builds it from H; the reader never touches H). Returns a HonestyMargin: the
    certified |R_{>=3}| bound r3_bound = d3_majorant/6 vs the quadratic term epsilon, and the verdict.
    honesty_threshold is a disclosed policy cutoff, not a tightness promise."""
    epsilon = float(epsilon)
    f_tau = float(f_tau)
    if epsilon <= 0.0:
        raise ValueError('epsilon (the quadratic loss budget) must be positive')
    if f_tau < 0.0:
        raise ValueError('f_tau (freedom g^T H^+ g) must be nonnegative')
    rec = r0_majorant(delta, n_x=n_x, counts=counts)
    r3 = rec.d3_majorant / 6.0
    ratio = r3 / epsilon
    return HonestyMargin(epsilon=epsilon, f_tau=f_tau, band=math.sqrt(2.0 * epsilon * f_tau), d3_majorant=rec.d3_majorant, r3_bound=float(r3), quad_term=epsilon, honesty_ratio=float(ratio), honesty_threshold=float(honesty_threshold), trustworthy=bool(ratio < honesty_threshold))

@dataclass(frozen=True)
class MajorantR1:
    """The R1 factored quadratic-path majorant record (WARRANTY_MAJORANT_PLAN §4).

    segment      the declared (t0, t1); T = max(|t0|, |t1|) sets the uniform osc bounds
    osc_a, osc_b per-row osc of the path's linear coeff a_x and quadratic coeff b_x        [n_rows]
    r_dot        Rdot = osc(a) + 2 T osc(b) = the uniform-over-segment bound on osc(Wdot)   [n_rows]
    r_ddot       Rddot = 2 osc(b) = osc(Wddot)                                              [n_rows]
    weight, N    n_x/N and its total
    d3_contrib   per-row (n_x/N)[(1/4)Rdot^3 + (3/4)Rdot Rddot]  (sums to d3_majorant)      [n_rows]
    d4_contrib   per-row (n_x/N)[(7/16)Rdot^4 + (3/2)Rdot^2 Rddot + (3/4)Rddot^2]           [n_rows]
    d3_majorant  sup_{t in segment} |D^3 L| bound;  d4_majorant  the D4 counterpart
    """
    segment: tuple
    osc_a: np.ndarray
    osc_b: np.ndarray
    r_dot: np.ndarray
    r_ddot: np.ndarray
    weight: np.ndarray
    N: float
    d3_contrib: np.ndarray
    d4_contrib: np.ndarray
    d3_majorant: float
    d4_majorant: float

def r1_majorant_ab(a, b, *, n_x=None, counts=None, segment=(0.0, 1.0)):
    """The R1 majorant from the path coefficients directly: W_x(t) = w_x + t a_x + t^2 b_x.

    a, b: (n_rows, vocab) per-row linear and quadratic path coefficients. `segment` = (t0, t1) is the
    declared range; the bound is uniform over it. This is the pure mathematical core — any quadratic
    logit path, not only the factored one. Weights via n_x OR counts (exactly one)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.ndim != 2 or a.shape != b.shape:
        raise ValueError(f'a and b must be equal 2-D (rows x vocab); got {a.shape} and {b.shape}')
    oa = np.ptp(a, axis=1)
    ob = np.ptp(b, axis=1)
    nx, N = _weights(n_x, counts, oa.shape[0])
    w = nx / N
    t0, t1 = (float(segment[0]), float(segment[1]))
    T = max(abs(t0), abs(t1))
    rdot = oa + 2.0 * T * ob
    rddot = 2.0 * ob
    d3c = w * (D3_CONST * rdot ** 3 + 3.0 * D3_CONST * rdot * rddot)
    d4c = w * (D4_CONST * rdot ** 4 + 6.0 * D3_CONST * rdot ** 2 * rddot + 3.0 * D3_CONST * rddot ** 2)
    return MajorantR1(segment=(t0, t1), osc_a=oa, osc_b=ob, r_dot=rdot, r_ddot=rddot, weight=w, N=N, d3_contrib=d3c, d4_contrib=d4c, d3_majorant=float(d3c.sum()), d4_majorant=float(d4c.sum()))

def r1_majorant(delta_E, delta_U, E, U, *, n_x=None, counts=None, segment=(0.0, 1.0)):
    """The R1 majorant for the FACTORED direction (delta_E, delta_U) about (E, U): Z = EU.

    Assembles the quadratic-path coefficients a = delta_E U + E delta_U, b = delta_E delta_U and defers
    to `r1_majorant_ab`. Shapes: E (V, d), U (d, V), delta_E (V, d), delta_U (d, V)."""
    dE = np.asarray(delta_E, dtype=np.float64)
    dU = np.asarray(delta_U, dtype=np.float64)
    E = np.asarray(E, dtype=np.float64)
    U = np.asarray(U, dtype=np.float64)
    a = dE @ U + E @ dU
    b = dE @ dU
    return r1_majorant_ab(a, b, n_x=n_x, counts=counts, segment=segment)

@dataclass(frozen=True)
class OperatorMajorant:
    """The mixed-multilinear D^3 L operator-norm majorant record (MAJORANT_FEASIBILITY_S44 W7.2/W7.3).

    kappa is a SEMINORM on directions, NOT a scalar path-derivative:

        kappa = sup_{s in segment} sup_{||e||_2 = 1} | D^3 L(gamma(s)) [v, v, e] |,

    with v = delta the induced logit VELOCITY direction (path-global for R0; the segment-uniform Rdot for
    the R1 quadratic path) and e a UNIT LOGIT-space probe. It is the coefficient of the OU-linearization
    remainder (W7.2): with rho_t = drift - Hess*delta_theta, ||rho_t|| <= kappa/2. Degree-2 homogeneous in
    delta, degree-1 in the probe. Closed form in osc(delta_x), osc(b_x), and the corpus weights n_x/N.

    DERIVATION (WARRANTY_MAJORANT_PLAN §2 general contraction, restated on the page §3). For one row,
    |g'''[v,v,e]| = |E_p[(v-Ev)^2 (e-Ee)]| <= max_y|e_y-Ee| * Var_p(v) <= osc(e) * osc(v)^2/4, uniform in
    the tilt (any measure on the support). The global unit-probe sup over rows is the ell2 dual with
    osc(e_x) <= sqrt(2) ||e_x||_2 (sharp at the two-point +/-), giving

        kappa = (sqrt2/4) * sqrt( sum_x (n_x/N)^2 osc(v_x)^4 )        (D3_OP_CONST = sqrt2/4).

    SCOPE (honest). For R0 (b=None) the parameter IS the logit table, so this IS the parameter-space
    operator norm of the linearization remainder (W7.2 exact; Z''=0, no cross-term). For R1 (b given) this
    is the segment-uniform LOGIT-space g'''-node operator norm: the FULL R1 parameter operator norm carries
    additional D^2 f[.,Z''] cross-terms that need the factored geometry (E,U) and are assembled in the
    phase-2 deviation_bound module (deliverable B), not here. This reader supplies the reusable g'''-node
    and the R0 coefficient; it makes NO parameter-space R1 claim.

    kappa          the operator-norm majorant (float)
    osc_v          per-row osc of the induced logit velocity v_x (= osc(delta_x) for R0; Rdot_x for R1) [n_rows]
    var_bound      per-row Var bound osc_v^2/4 (the g''' coefficient)                                   [n_rows]
    weight, N      n_x/N and its total
    per_row_sq     per-row w_x^2 osc_v^4 (sums to (kappa/D3_OP_CONST)^2)                                 [n_rows]
    d3_self        the FULLY-CONTRACTED node d3_majorant (= r0/r1_majorant.d3_majorant on the same inputs),
                   for the §7.1 self-probe reproduce tie (exact float, same code path)
    d3_self_sharp  the sharp-constant fully-contracted node (R0 only; None for R1)
    segment        (t0, t1) for R1, else None (R0 path-global)
    """
    kappa: float
    osc_v: np.ndarray
    var_bound: np.ndarray
    weight: np.ndarray
    N: float
    per_row_sq: np.ndarray
    d3_self: float
    d3_self_sharp: float
    segment: tuple

def d3_operator_majorant(delta, *, n_x=None, counts=None, segment=None, b=None):
    """The mixed-multilinear D^3 L operator-norm majorant kappa (MAJORANT_FEASIBILITY_S44 W7.A).

    delta: (n_rows, vocab). R0 (b=None, segment=None): delta is the direction; kappa is PATH-GLOBAL (the
    linear term kills D^{>=3}; the tilted-measure bound is uniform in t). R1 (b given): delta plays the
    linear path coeff `a`, b the quadratic coeff, of W_x(t)=w_x+t a_x+t^2 b_x; the velocity osc is bounded
    uniformly on `segment=(t0,t1)` by Rdot_x = osc(a_x) + 2 max(|t0|,|t1|) osc(b_x). Weights via n_x OR
    counts (exactly one). Returns an OperatorMajorant. Pure closed form; kappa >= the realized operator
    norm by construction (validated by the dense-scan gate cell). d3_self ties the shipped r0/r1 majorant
    (same code path) for the anchor reproduce tie."""
    delta = np.asarray(delta, dtype=np.float64)
    if delta.ndim != 2:
        raise ValueError(f'delta must be 2-D (rows x vocab); got shape {delta.shape}')
    nx, N = _weights(n_x, counts, delta.shape[0])
    w = nx / N
    if b is None:
        if segment is not None:
            raise ValueError('segment is only meaningful for the R1 quadratic path (b given); R0 is path-global (pass b to use a segment)')
        osc_v = osc(delta)
        rec0 = r0_majorant(delta, n_x=nx)
        d3_self = rec0.d3_majorant
        d3_self_sharp = rec0.d3_majorant_sharp
        seg = None
    else:
        b = np.asarray(b, dtype=np.float64)
        if b.shape != delta.shape:
            raise ValueError(f'b must match delta shape {delta.shape}; got {b.shape}')
        t0, t1 = (0.0, 1.0) if segment is None else (float(segment[0]), float(segment[1]))
        T = max(abs(t0), abs(t1))
        osc_v = osc(delta) + 2.0 * T * osc(b)
        rec1 = r1_majorant_ab(delta, b, n_x=nx, segment=(t0, t1))
        d3_self = rec1.d3_majorant
        d3_self_sharp = None
        seg = (t0, t1)
    var_bound = osc_v ** 2 / 4.0
    per_row_sq = w ** 2 * osc_v ** 4
    kappa = float(D3_OP_CONST * math.sqrt(float(per_row_sq.sum())))
    return OperatorMajorant(kappa=kappa, osc_v=osc_v, var_bound=var_bound, weight=w, N=N, per_row_sq=per_row_sq, d3_self=float(d3_self), d3_self_sharp=None if d3_self_sharp is None else float(d3_self_sharp), segment=seg)
_SQRT_2PI = math.sqrt(2.0 * math.pi)

def _gauss_pdf(a):
    a = np.asarray(a, dtype=np.float64)
    return np.exp(-0.5 * a * a) / _SQRT_2PI

def gelu_d2(a):
    """phi''(a) = pdf(a) * (2 - a^2) for erf-GELU phi(a) = a*Phi(a)."""
    a = np.asarray(a, dtype=np.float64)
    return _gauss_pdf(a) * (2.0 - a * a)

def gelu_d3(a):
    """phi'''(a) = pdf(a) * a * (a^2 - 4)."""
    a = np.asarray(a, dtype=np.float64)
    return _gauss_pdf(a) * a * (a * a - 4.0)

def gelu_d4(a):
    """phi''''(a) = pdf(a) * (-a^4 + 7 a^2 - 4)."""
    a = np.asarray(a, dtype=np.float64)
    a2 = a * a
    return _gauss_pdf(a) * (-(a2 * a2) + 7.0 * a2 - 4.0)
_GELU_CRIT = {2: (0.0, 2.0, -2.0), 3: tuple((s * math.sqrt((7.0 + sgn * math.sqrt(33.0)) / 2.0) for s in (1.0, -1.0) for sgn in (-1.0, 1.0))), 4: (0.0, math.sqrt(2.0), -math.sqrt(2.0), 3.0, -3.0)}
_GELU_FN = {2: gelu_d2, 3: gelu_d3, 4: gelu_d4}

@dataclass(frozen=True)
class GeluDerivativeBounds:
    """EXACT suprema of |phi''|, |phi'''|, |phi''''| for erf-GELU, global or interval-restricted
    (MAJORANT_FEASIBILITY_S44 s49 rider, deliverable C1). `interval=None` means the whole line; the
    arg_* fields are the attaining abscissae. The composed one-layer chain-rule tree (C2) is NOT this
    object — it remains a named derivation debt (the rider's typed remainder)."""
    sup_d2: float
    sup_d3: float
    sup_d4: float
    arg_d2: float
    arg_d3: float
    arg_d4: float
    interval: tuple | None

def _interval_sup(order, interval):
    fn = _GELU_FN[order]
    if interval is None:
        cands = list(_GELU_CRIT[order])
    else:
        lo, hi = (float(interval[0]), float(interval[1]))
        if not lo <= hi:
            raise ValueError(f'interval must be ordered; got ({lo}, {hi})')
        cands = [lo, hi] + [c for c in _GELU_CRIT[order] if lo < c < hi]
    vals = [abs(float(fn(c))) for c in cands]
    i = int(np.argmax(vals))
    return (vals[i], float(cands[i]))

def gelu_derivative_bounds(interval=None):
    """The exact |phi''|/|phi'''|/|phi''''| suprema for erf-GELU on `interval` (a closed [lo, hi]) or
    globally (None), by endpoint + interior-critical-point evaluation over the CLOSED-FORM critical
    sets. Returns GeluDerivativeBounds. The per-coordinate segment-range tightness lever of
    WARRANTY_MAJORANT_PLAN section 5: pass the realized segment range of a preactivation coordinate to
    replace the universal constant with the interval supremum (often far below the global maximum)."""
    s2, a2 = _interval_sup(2, interval)
    s3, a3 = _interval_sup(3, interval)
    s4, a4 = _interval_sup(4, interval)
    itv = None if interval is None else (float(interval[0]), float(interval[1]))
    return GeluDerivativeBounds(sup_d2=s2, sup_d3=s3, sup_d4=s4, arg_d2=a2, arg_d3=a3, arg_d4=a4, interval=itv)
