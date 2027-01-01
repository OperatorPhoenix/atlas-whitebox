"""recovered/readout.py -- THE READOUT GRAIN (track S): elimination, the certified edit, routing and the funnel.

Every verdict is about the readout map on Y_f, the final norm's image (D1): for eps > 0,
Y_f = {gamma * nu + beta : nu in im P_f, |nu|^2 < D}, P_f = C_D (LayerNorm) or I (RMSNorm), where the logits are
l_k = <a_k, nu> + c_k with the folded rows a_k = P_f(gamma * U_k) and the biases c_k = <beta, U_k>. The proofs are T10
of `mechanics/developments/RECOVERED_COMPUTATION_CORE_PROOFS.md`; the gate is `--recovered-readout-check`.

WHAT EACH METHOD COMPUTES (each verdict through `decide`, every compared value emitted; its kind in brackets):
  image_theorem           D1's premises: eps > 0, the norm's type, D [premise-check+written-theorem]
  elimination         V1  a rational convex combination of rows dominates X on the closed image (E > 0 and
                          E^2 > D |P_f g|^2, exact): X is never the greedy output, FM.100 [readout-elimination]
  witness             V2  X is the greedy output (FM.101) at a declared point of Y_f [readout-witness]
  tie_elimination     V3  an earlier exact twin (folded row and bias equal) owns every tie [readout-tie-elimination]
  interior            V4  (homogeneous) a_X inside the hull of D + 1 rows, exact barycentric [readout-interior]
  mass_bound          V5  a set's softmax mass over Y_f is at most p_upper (D4: Lambda from the exact m(lam) and log
                          brackets), with an attained value below it [readout-mass-bound]
  edit_certificate    E2  after E1's edit no hazard token is greedy anywhere on Y_f; the norm and every other row are
                          unchanged bit for bit [readout-edit]
  reissue_edit            E1's rows rebuilt from a plan record, then E2 [readout-edit]
  edit_mass_cap       E3  each hazard token's sampled-mass cap on the edited readout [readout-edit-mass-cap]
  edit_preservation   E4  a declared member's decision and predicate values unchanged [readout-edit-preservation]
  destination_witness RT2 k is a destination of hazard h's former cell, at a declared point
                          [readout-destination-witness]
  projected_witnesses RT2 the same in bulk, at points of span(P_f nu*, a_h, a_F, a_k); ONE-SIDED: an uncertified k is
                          undecided, never excluded [readout-projected-destination-witness]
  destination_exclusion   RT2 k is the greedy output over O at no point of h's former cell
                          [readout-destination-exclusion]
  adjacency_exclusion RT6 two closed greedy cells are disjoint [readout-adjacency-exclusion]
  routing_check       RT5 every former hazard state routes into a declared safe set [readout-routing]
  routing_obstruction RT6 a triple refutes routing h's former cell into {s} [readout-routing-obstruction]
  funnel_ball         FN1 s leads every declared rival on a ball at the final norm's input (a sound screen, then
                          Codex's exact reader); FN1b after an edit; the native class through NR's native_choice
                          [readout-funnel-ball, native-readout-funnel-ball]
  funnel_landing          declared members lie in the ball, exactly [funnel-landing]
  activation_lipschitz    sup |g'| <= L for GPT-2's tanh GELU [activation-lipschitz]
  prompt_reachable_ball   FN-B: every prompt's final residual has |P_f x| <= R [prompt-reachable-ball]
`issue` and `issue_vocabulary` (worker processes) turn the search's proposals into V1-V4 rows. The float programs --
`search_tokens`, `plan_edit`, `search_destination`, `projected_propose`, `winner_outside`, `storage_interval`,
`edit_identity`, `projected_point`, `first_order_radius` -- propose or predict; a verdict decides, and a proposal no
verdict accepts is a typed refusal.

PREMISES. Exact, with no premise: V1, V3, V4, the edit verdicts, the exclusions, `routing_check`, the funnel's exact
reads and `funnel_landing`. Every float enclosure takes an engine: "fixed" is composer's fixed-order binary64 pass
(`composer._lin`; premise A1 only); "blas" takes the products by numpy's matmul, premise (Z0) of
`mechanics/developments/RECOVERED_COMPUTATION_PREMISES.md` (the host's BLAS products are binary64 summation trees, so
Higham's gamma_n holds). Each verdict's notes name its engine; the projected route is A1 only when its anchor, its Gram
block and its witnesses are all "fixed". `prompt_reachable_ball` also carries (Z0) through `reverse.norm_upper`; the
funnel's exact reader rests on SymPy's QQ root isolation, a named dependency.

BLIND CLASS AND NONCLAIMS. A verdict proves its predicates about the readout it was handed (U, gamma, beta, center,
eps); that these are the model's is the caller's binding (the backend accessors `final_norm` and `unembed`). It says
nothing about multi-token content, truncated sampling, native deployment arithmetic, or whether any prompt reaches a
point (FM.28), and nothing about a head, an MLP or a layer.
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import math
import os
import time
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Sequence
import numpy as np
Refusal = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Refusal', extra='optional')
Verdict = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Verdict', extra='optional')
decide = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'decide', extra='optional')
NB = _wb_import_optional('atlas_whitebox.recovered.native_bounds', extra='optional')
from . import composer as CP
NQ = _wb_import_optional('atlas_whitebox.recovered.normalized_ball_polynomial', extra='optional')
from .enclosures import exp_enclosure
ZERO = Fraction(0)
Z0 = "premise (Z0), RECOVERED_COMPUTATION_PREMISES.md: the host's BLAS products are binary64 summation trees (IEEE multiplications, additions or fused multiply-adds in some order), so Higham's gamma_n bound holds"
A1_ONLY = 'A1 only: fixed-order IEEE binary64 operations (composer._lin)'

def _exp_floor(a: np.ndarray) -> int:
    """E with every float of a an integer multiple of 2^E (the least exponent of a 53-bit mantissa), read in row
    chunks so a large matrix is never copied whole."""
    a = np.asarray(a, np.float64)
    flat = a.reshape(-1, a.shape[-1]) if a.ndim > 1 else a.reshape(1, -1)
    best = None
    for s in range(0, flat.shape[0], 4096):
        blk = np.asarray(flat[s:s + 4096])
        if not np.isfinite(blk).all():
            raise Refusal('non-finite-weight', 'a stored weight is not finite')
        nz = blk[blk != 0]
        if nz.size:
            e = int(np.frexp(nz)[1].min())
            best = e if best is None else min(best, e)
    return 0 if best is None else best - 53

def _ints(a: np.ndarray, E: int) -> list:
    """The exact integers N with a = N 2^E (every finite float64 is dyadic; E from `_exp_floor`)."""
    a = np.asarray(a, np.float64).ravel()
    m, e = np.frexp(a)
    M = (m * 9007199254740992.0).astype(np.int64)
    sh = e.astype(np.int64) - 53 - E
    if (sh[M != 0] < 0).any():
        raise Refusal('exponent-floor', 'an entry lies below the declared exponent floor')
    return [int(x) << int(s) if x else 0 for x, s in zip(M.tolist(), sh.tolist())]

def _isqrt_up(n: int) -> int:
    r = math.isqrt(n)
    return r if r * r == n else r + 1

def _sqrt_up(x: Fraction, bits: int=64) -> Fraction:
    """A rational >= sqrt(x), x >= 0: ceil(sqrt(x 4^k)) / 2^k with k chosen for `bits` significant bits."""
    if x < 0:
        raise Refusal('negative-radicand', str(x))
    if x == 0:
        return ZERO
    k = max(0, bits - (x.numerator.bit_length() - x.denominator.bit_length()) // 2)
    return Fraction(_isqrt_up(-(-(x.numerator << 2 * k) // x.denominator)), 1 << k)

@dataclass
class Readout:
    """The readout map h -> N_f(h) U^T (FM.14, FM.64, FM §10.1's readout), its stored floats as exact float64.

    `U` [V, D], `gamma` [D], `beta` [D] or None, `center` (LayerNorm True, RMSNorm False), `eps`; `name` labels the
    records. The folded rows and biases (`A`, `c`) are float64 working copies for the SEARCH only; every verdict
    recomputes from U, gamma and beta in exact integers or outward-rounded floats."""
    U: np.ndarray
    gamma: np.ndarray
    beta: np.ndarray | None
    center: bool
    eps: float
    name: str = 'declared'
    _cache: dict = field(default_factory=dict, repr=False)
    _seal: object = field(default_factory=object, repr=False, compare=False)

    @staticmethod
    def from_backend(backend, model, name: str='') -> 'Readout':
        """Read (gamma, beta, center, eps) through `backend.final_norm(model)` and U through `backend.unembed(model)`."""
        g, b, center, eps = backend.final_norm(model)
        U = backend.unembed(model)
        return Readout.declared(U, g, b, center, eps, name or getattr(backend, 'name', 'model'))

    @staticmethod
    def declared(U, gamma, beta, center: bool, eps, name: str='declared') -> 'Readout':
        U = np.ascontiguousarray(np.asarray(U, np.float64))
        g_raw = np.asarray(gamma, np.float64)
        b_raw = None if beta is None else np.asarray(beta, np.float64)
        if U.ndim != 2 or g_raw.ndim != 1 or U.shape[1] != g_raw.shape[0] or (b_raw is not None and (b_raw.ndim != 1 or b_raw.shape[0] != g_raw.shape[0])):
            raise Refusal('shape', 'U [V, D], gamma [D], beta [D] or None')
        g = g_raw
        b = b_raw
        if b is not None and (not b.any()):
            b = None
        return Readout(U, g, b, bool(center), float(eps), name)

    @property
    def V(self) -> int:
        return self.U.shape[0]

    @property
    def D(self) -> int:
        return self.U.shape[1]

    @property
    def homogeneous(self) -> bool:
        return self.beta is None

    @property
    def A(self) -> np.ndarray:
        if 'A' not in self._cache:
            A = self.U * self.gamma
            if self.center:
                A -= A.mean(1, keepdims=True)
            self._cache['A'] = A
        return self._cache['A']

    @property
    def c(self) -> np.ndarray:
        if 'c' not in self._cache:
            self._cache['c'] = np.zeros(self.V) if self.beta is None else self.U @ self.beta
        return self._cache['c']

    def _ex(self):
        if 'ex' not in self._cache:
            EU = self._cache['EU'] if 'EU' in self._cache else _exp_floor(self.U)
            Eg = _exp_floor(self.gamma)
            G = _ints(self.gamma, Eg)
            if self.beta is None:
                Eb, B = (0, [0] * self.D)
            else:
                Eb = _exp_floor(self.beta)
                B = _ints(self.beta, Eb)
            self._cache['ex'] = (EU, Eg, G, Eb, B)
        return self._cache['ex']

    def row_ints(self, k: int) -> list:
        return _ints(self.U[k], self._ex()[0])

    def Y_max_upper(self) -> Fraction:
        """A rational >= max over the closed image of |y|: sqrt(D) max|gamma| + |beta|."""
        gmax = max((abs(Fraction(float(x))) for x in self.gamma))
        bb = ZERO if self.beta is None else sum((Fraction(float(x)) ** 2 for x in self.beta), ZERO)
        return _sqrt_up(Fraction(self.D)) * gmax + _sqrt_up(bb)

def image_theorem(R: Readout) -> Verdict:
    """D1's premises: eps > 0 (then nu ranges over the OPEN ball |nu|^2 < D in im P_f, whatever eps's value, and Y_f is
    its image under nu -> gamma * nu + beta), the norm's type and D. The image itself is the written theorem's
    conclusion (T10; FM.2/FM.42), not recomputed; `_check_recovered_readout` confirms its preimage formula in float64
    at planted points."""
    em = {'eps': Fraction(R.eps), 'D': Fraction(R.D), 'radius_squared': Fraction(R.D), 'center': Fraction(int(R.center)), 'beta_present': Fraction(int(R.beta is not None))}
    return decide('premise-check+written-theorem', 'D1: N_f(R^D) = {gamma * nu + beta : nu in im P_f, |nu|^2 < D} for eps > 0', em, [('eps positive', 'eps', '>', 0), ('width positive', 'D', '>', 0)], notes="preimage h = kappa nu, kappa = sqrt(eps / (1 - |nu|^2/D)); the conclusion is the theorem's")

def _lam_ints(lam: Sequence) -> tuple:
    """Nonnegative integers L with L / sum(L) the declared weights: each float weight as its exact dyadic value."""
    lam = np.asarray(lam, np.float64)
    if (lam < 0).any() or not np.isfinite(lam).all():
        raise Refusal('weights-negative-or-nonfinite', "the proposal's weights")
    E = _exp_floor(lam)
    L = _ints(lam, E)
    return (L, sum(L))

def _combo(R: Readout, anchors: Sequence[tuple], J: Sequence[int], L: list) -> list:
    """The exact integers w = sum_j L_j u_j - sum_a n_a u_a over the stored rows (units 2^EU): the rows J with the
    integer weights L (a row listed twice gets both weights), less each anchor (a, n_a)."""
    acc = {}
    for j, Lj in zip(J, L, strict=True):
        if Lj:
            acc[j] = acc.get(j, 0) + Lj
    for a, n in anchors:
        acc[a] = acc.get(a, 0) - n
    w = [0] * R.D
    for k, n in acc.items():
        if n:
            w = [x + n * p for x, p in zip(w, R.row_ints(k), strict=True)]
    return w

def _folded(R: Readout, w: list, Ls: int=1) -> tuple:
    """THE FOLDED COMBINATION, exactly (the one copy V1, V5's Lambda, RT2's two anchors and the funnel's pair read
    share): for the integer combination w of the stored rows with total weight Ls, g = gamma * w 2^EU / Ls and
    E = <beta, w> 2^EU / Ls. Returns (z, E, |P_f g|^2) with z_i = G_i w_i (so g = z 2^(Eg+EU) / Ls); E and |P_f g|^2
    exact rationals (RMSNorm drops the centering term)."""
    EU, Eg, G, Eb, B = R._ex()
    D = R.D
    z = [Gi * wi for Gi, wi in zip(G, w)]
    s1 = sum((Bi * wi for Bi, wi in zip(B, w)))
    sz2 = sum((x * x for x in z))
    sz = sum(z)
    norm_part = D * sz2 - sz * sz if R.center else D * sz2
    E = Fraction(s1) * Fraction(2) ** (Eb + EU) / Ls
    g2 = Fraction(norm_part, D) * Fraction(4) ** (Eg + EU) / Fraction(Ls * Ls)
    return (z, E, g2)

def elimination(R: Readout, X: int, J: Sequence[int], lam: Sequence, claims: Sequence[tuple]=()) -> Verdict:
    """V1: token X is never the greedy output on Y_f -- strictly, under any tie rule -- because the convex combination
    lam of the rows J dominates it on the whole closed image: for every nu with |nu|^2 <= D in im P_f,
    sum_j lam_j q_j(nu) >= E - sqrt(D) |P_f g| > 0, with g and E `_folded`'s, and E^2 - D |P_f g|^2 compared as an
    exact rational (RMSNorm has E = 0, so V1 never holds there: D3). Emits the margin's rational lower bound and the
    reopening budgets it implies: any logit perturbation below margin/2 in every coordinate, and any edit of U with
    every row change |dU_k| < margin / (2 Y_max), leave X never selectable."""
    J = [int(j) for j in J]
    if X in J:
        raise Refusal('token-in-support', f'{X} in its own dominating set')
    L, Ls = _lam_ints(lam)
    if Ls == 0:
        raise Refusal('weights-zero', 'every weight is zero')
    _, E, g2 = _folded(R, _combo(R, [(X, Ls)], J, L), Ls)
    D = R.D
    margin = E - _sqrt_up(D * g2)
    ymax = R.Y_max_upper()
    em = {'lambda_min': Fraction(min(L)), 'lambda_sum': Fraction(sum(L), Ls), 'support': Fraction(len(J)), 'X_in_support': Fraction(0), 'E': E, 'D*|P_f g|^2': D * g2, 'dominance_slack': E * E - D * g2, 'margin_lower': margin, 'logit_budget': margin / 2, 'Y_max_upper': ymax, 'weight_radius': margin / (2 * ymax) if ymax > 0 else ZERO}
    return decide('readout-elimination', f'V1: token {X} never the greedy output on Y_f (D2: a convex combination of {len(J)} rows dominates on the closed ball)', em, [('weights nonnegative', 'lambda_min', '>=', 0), ('weights sum to one', 'lambda_sum', '==', 1), ("the combination's bias excess is positive", 'E', '>', 0), ('dominates on the whole closed image: E^2 > D |P_f g|^2', 'dominance_slack', '>', 0), *claims], notes='exact integers; no premise')

def tie_elimination(R: Readout, X: int, j: int) -> Verdict:
    """V3: the folded rows and biases of X and j are equal exactly, so l_X = l_j at every point of Y_f, and j < X owns
    every such tie (FM.101): X is never served. LayerNorm: gamma * (U_X - U_j) lies in span(1) (the centering folds it
    away); RMSNorm: gamma * (U_X - U_j) = 0."""
    EU, Eg, G, Eb, B = R._ex()
    uX, uj = (R.row_ints(X), R.row_ints(j))
    d = [Gi * (a - b) for Gi, a, b in zip(G, uX, uj)]
    dev = max((abs(x - d[0]) for x in d)) if R.center else max((abs(x) for x in d))
    bias = sum((Bi * (a - b) for Bi, a, b in zip(B, uX, uj)))
    em = {'folded_row_difference_max': Fraction(dev) * Fraction(2) ** (Eg + EU), 'bias_difference': Fraction(bias) * Fraction(2) ** (Eb + EU), 'index_order': Fraction(j - X)}
    return decide('readout-tie-elimination', f'V3: token {X} ties token {j} identically on Y_f and {j} < {X} owns it', em, [('folded rows equal', 'folded_row_difference_max', '==', 0), ('biases equal', 'bias_difference', '==', 0), ('the twin has the lower index', 'index_order', '<', 0)], notes='exact integers; FM.101')

def duplicate_groups(R: Readout) -> dict:
    """{X: j} with j the least index whose folded row and bias equal X's EXACTLY. Candidates share two projections
    of gamma * U_k (rounded to 11 significant digits; for LayerNorm onto centered vectors, so a fold-equivalent pair
    is a candidate too), read in row chunks; every candidate pair is confirmed by V3's exact check and a failed one is
    dropped. A twin the projections missed is not a wrong verdict: it leaves both tokens at a zero bracket, refused."""
    rng = np.random.default_rng(20261101)
    P = rng.standard_normal((R.D, 2))
    if R.center:
        P -= P.mean(0)
    H = np.empty((R.V, 2))
    for s0 in range(0, R.V, 4096):
        H[s0:s0 + 4096] = np.asarray(R.U[s0:s0 + 4096]) * R.gamma @ P
    key = np.array([float(f'{x:.10e}') for x in H.ravel()]).reshape(-1, 2)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    groups = {}
    for k in np.argsort(inv, kind='stable').tolist():
        groups.setdefault(int(inv[k]), []).append(k)
    out = {}
    for mem in groups.values():
        if len(mem) < 2:
            continue
        roots = []
        for k in mem:
            for r in roots:
                if tie_elimination(R, k, r).holds:
                    out[k] = r
                    break
            else:
                roots.append(k)
    return out

def _twin_claims(R: Readout, X: int, dups: dict, outside: Sequence[int]=()) -> tuple:
    """A caller's twin map ({k: earlier twin}) checked for X by V3's exact test, never trusted: (whether X's own
    earlier-twin claim holds, X's later twins that hold, the number of claims about X that fail). Claims whose twin
    lies in `outside` are not read."""
    out = set(outside)
    earlier = X in dups and dups[X] not in out
    earlier_ok = earlier and tie_elimination(R, X, dups[X]).holds
    claimed = sorted((k for k, t in dups.items() if t == X and k not in out))
    later = [k for k in claimed if tie_elimination(R, k, X).holds]
    return (earlier_ok, later, len(claimed) - len(later) + int(earlier and (not earlier_ok)))

def _image_point(R: Readout, nu: np.ndarray):
    """The declared point y = gamma * P_f nu + beta for a float64 nu, exactly: (Nn, En, S) with nu = Nn 2^En, S = sum Nn,
    its exact |P_f nu|^2 and a float box [y_lo, y_hi] holding y."""
    nu = np.asarray(nu, np.float64)
    En = _exp_floor(nu)
    Nn = _ints(nu, En)
    S = sum(Nn) if R.center else 0
    D = R.D
    sq = sum((x * x for x in Nn))
    r2 = (Fraction(sq) - Fraction(S * S, D)) * Fraction(4) ** En
    if R.center:
        m = Fraction(S, D) * Fraction(2) ** En
        mlo, mhi = (NB.float_dn(m), NB.float_up(m))
        tlo, thi = (CP._dn(nu - mhi), CP._up(nu - mlo))
    else:
        tlo = thi = nu
    ylo, yhi = _image_box(R, tlo, thi)
    return ((Nn, En, S), r2, ylo, yhi)

def _image_box(R: Readout, tlo, thi) -> tuple:
    """An outward box [ylo, yhi] holding gamma * t + beta for every t in the box [tlo, thi]."""
    g = R.gamma
    ylo = np.where(g >= 0, CP._dn(g * tlo), CP._dn(g * thi))
    yhi = np.where(g >= 0, CP._up(g * thi), CP._up(g * tlo))
    if R.beta is not None:
        ylo, yhi = (CP._dn(ylo + R.beta), CP._up(yhi + R.beta))
    return (ylo, yhi)

def _absU(R: Readout):
    if 'absU' not in R._cache:
        R._cache['absU'] = np.abs(R.U)
    return R._cache['absU']

def _higham(am, aa, ar, n: int) -> tuple:
    """THE HIGHAM PRODUCT (the one copy `box_matmul` and `point_box_matmul` share): outward bounds (lo, hi) on the
    exact product over a midpoint-radius box, from its three float products -- am the midpoint's, aa the magnitudes'
    |m||W|, ar the radius's r|W|, each a binary64 summation tree of inner length n: the exact product lies within
    gamma_n Aa + n eta + Ar of am, Aa = (aa + n eta) / (1 - gamma_n) and Ar likewise, every step rounded outward."""
    g, inv, _, ne = CP._g(n)
    Aa, Ar = (CP._up(CP._up(aa + ne) * inv), CP._up(CP._up(ar + ne) * inv))
    Rr = CP._up(CP._up(CP._up(g * Aa) + ne) + Ar)
    return (CP._dn(am - Rr), CP._up(am + Rr))

def logit_box(R: Readout, ylo: np.ndarray, yhi: np.ndarray, engine: str='blas'):
    """Float bounds (lo, hi) on U y for every y in the box (rows: tokens; a batch of boxes is [B, D] -> [B, V]):
    `box_matmul` on U, the "fixed" engine's transposes kept in R's cache."""
    if engine != 'fixed':
        return box_matmul(R.U, _absU(R), ylo, yhi, engine)
    if 'UT' not in R._cache:
        R._cache['UT'] = np.ascontiguousarray(R.U.T)
        R._cache['absUT'] = np.ascontiguousarray(_absU(R).T)
    lo, hi, _ = CP._lin(np.atleast_2d(ylo), np.atleast_2d(yhi), R._cache['UT'], R._cache['absUT'])
    return (lo, hi)

def _exact_gap(R: Readout, X: int, j: int, pt) -> Fraction:
    """l_X - l_j at the declared point, exactly, in integers: with F = min(Eg+En, Eb) the point is
    y_i = Y_i 2^F / D, Y_i = G_i (D Nn_i - S) 2^(Eg+En-F) + D B_i 2^(Eb-F) (LayerNorm), or y_i = Y_i 2^F,
    Y_i = G_i Nn_i 2^(Eg+En-F) + B_i 2^(Eb-F) (no centering); l_X - l_j = 2^EU sum_i (u_Xi - u_ji) y_i."""
    Nn, En, S = pt
    EU, Eg, G, Eb, B = R._ex()
    D = R.D
    hb = R.beta is not None
    F = min(Eg + En, Eb) if hb else Eg + En
    a, b = (Eg + En - F, Eb - F if hb else 0)
    if R.center:
        Y = [(Gi * (D * n - S) << a) + (D * Bi << b) for Gi, n, Bi in zip(G, Nn, B)]
    else:
        Y = [(Gi * n << a) + (Bi << b if hb else 0) for Gi, n, Bi in zip(G, Nn, B)]
    uX, uj = (R.row_ints(X), R.row_ints(j))
    s = sum(((p - q) * y for p, q, y in zip(uX, uj, Y)))
    return Fraction(s) * Fraction(2) ** (EU + F) / (D if R.center else 1)

def _served_counts(R: Readout, X: int, lo, hi, pt, rivals: np.ndarray | None=None, owned_later: Sequence[int]=()) -> tuple:
    """THE GAP ROUTINE (the one copy V2 and RT2's witness share): FM.101's cell G_X at the declared point `pt`, over the
    rows `rivals` (a boolean mask; default every row). The float enclosure (lo, hi) of the logits decides every rival
    it separates; the exact integer gap decides the rest (at the homogeneous origin every logit is exactly 0).
    `owned_later` are later twins of X, tied everywhere, whose ties X owns. Returns (the least certified gap over the
    rivals X does not tie, None if there is none; the exact fallbacks; those decided above; the ties X owns at later
    indices, `owned_later` included; the rivals not beaten)."""
    gap = CP._dn(lo[X] - hi)
    if rivals is not None:
        gap[~rivals] = np.inf
    gap[X] = np.inf
    if len(owned_later):
        gap[list(owned_later)] = np.inf
    undecided = np.flatnonzero(gap <= 0)
    exact_pos = tie_later = bad = 0
    exact_min = None
    if R.homogeneous and (not any(pt[0])):
        tie_later = int((undecided > X).sum())
        bad = int((undecided < X).sum())
    else:
        for j in undecided.tolist():
            ge = _exact_gap(R, X, j, pt)
            if ge > 0:
                exact_pos += 1
                exact_min = ge if exact_min is None else min(exact_min, ge)
            elif ge == 0 and j > X:
                tie_later += 1
            else:
                bad += 1
    strict = gap[np.isfinite(gap) & (gap > 0)]
    lows = ([Fraction(float(strict.min()))] if strict.size else []) + ([exact_min] if exact_min is not None else [])
    return (min(lows) if lows else None, int(undecided.size), exact_pos, tie_later + len(owned_later), bad)

def witness(R: Readout, X: int, nu, engine: str='blas', dups: dict | None=None, box=None) -> Verdict:
    """V2: X is the greedy output at the declared point y = gamma * P_f nu + beta of Y_f (FM.101's cell G_X: above every
    earlier index strictly, at or above every later one). |P_f nu|^2 < D is compared exactly; each rival's gap is
    bounded below by the float enclosure of U y, and every rival the enclosure cannot separate is decided exactly in
    integers; `gap_lower` is the least certified gap over every rival X does not tie. `dups` ({k: twin}) names exact
    duplicates: a later twin of X ties it everywhere and X owns that tie. Every claim about X is checked by V3's exact
    test; a claim that fails is counted (`twin_claims_forged`, which fails the verdict) and its rival stays compared.
    `box` passes precomputed (lo, hi) logit bounds for this point (the batched path)."""
    nu = np.asarray(nu, np.float64)
    pt, r2, ylo, yhi = _image_point(R, nu)
    if box is None:
        lo, hi = logit_box(R, ylo, yhi, engine)
        lo, hi = (lo[0], hi[0])
    else:
        lo, hi = box
    V = R.V
    earlier, later_twins, forged = _twin_claims(R, X, dups or {})
    if earlier:
        raise Refusal('earlier-twin', f'{X} has the earlier exact twin {dups[X]}: V3, not a witness')
    gl, nfall, npos, ties, bad = _served_counts(R, X, lo, hi, pt, owned_later=later_twins)
    em = {'radius_slack': Fraction(R.D) - r2, 'rivals_compared': Fraction(V - 1), 'gap_lower': gl if gl is not None else Fraction(0), 'exact_fallbacks': Fraction(nfall), 'exact_decided_above': Fraction(npos), 'ties_owned_later': Fraction(ties), 'rivals_not_beaten': Fraction(bad), 'twin_claims_forged': Fraction(forged)}
    claims = [('in the image: |P_f nu|^2 < D', 'radius_slack', '>', 0), ('every rival compared', 'rivals_compared', '==', V - 1), ('no rival above X or tied at an earlier index', 'rivals_not_beaten', '==', 0), ('every claimed twin holds exactly (V3)', 'twin_claims_forged', '==', 0)]
    if gl is not None:
        claims.append(('the least certified gap over every rival not tied is positive', 'gap_lower', '>', 0))
    return decide('readout-witness', f'V2: token {X} is the greedy output at a declared point of Y_f (FM.101)', em, claims, notes=(Z0 if engine == 'blas' else A1_ONLY) + '; exact integers where the enclosure cannot separate')

def _exact_solve(M: list, b: list):
    """Fraction Gaussian elimination with partial pivoting on nonzero; returns (x, |det|) or (None, 0) if singular."""
    n = len(M)
    A = [[Fraction(v) for v in row] + [Fraction(bv)] for row, bv in zip(M, b)]
    det = Fraction(1)
    for col in range(n):
        piv = next((r for r in range(col, n) if A[r][col] != 0), None)
        if piv is None:
            return (None, ZERO)
        if piv != col:
            A[col], A[piv] = (A[piv], A[col])
        det *= A[col][col]
        inv = 1 / A[col][col]
        for r in range(col + 1, n):
            f = A[r][col] * inv
            if f:
                A[r] = [x - f * y for x, y in zip(A[r], A[col])]
    x = [ZERO] * n
    for r in range(n - 1, -1, -1):
        x[r] = (A[r][n] - sum((A[r][k] * x[k] for k in range(r + 1, n)), ZERO)) / A[r][r]
    return (x, abs(det))

def interior(R: Readout, X: int, S: Sequence[int], max_D: int=64) -> Verdict:
    """V4 (homogeneous readout): a_X = sum_{s in S} theta_s a_s with sum theta = 1 and every theta_s > 0 over D + 1
    affinely independent rows, so a_X lies in int conv(S) and, for every nu != 0, some row beats X strictly; at nu = 0
    FM.100 serves token 0 != X. Exact barycentric solve; refused above `max_D` (`interior-certificate-scale`)."""
    if not R.homogeneous:
        raise Refusal('not-homogeneous', "V4 is the homogeneous readout's certificate; LayerNorm with beta uses V1")
    D = R.D
    if D > max_D:
        raise Refusal('interior-certificate-scale', f'D = {D} > {max_D}: the exact barycentric solve is not taken on')
    S = [int(s) for s in S]
    if len(S) != D + 1 or X in S:
        raise Refusal('simplex-shape', f'need D + 1 = {D + 1} rows other than {X}')
    a = lambda k: [Fraction(float(gi)) * Fraction(float(ui)) for gi, ui in zip(R.gamma, R.U[k])]
    cols = [a(s) for s in S]
    M = [[cols[k][i] for k in range(D + 1)] for i in range(D)] + [[Fraction(1)] * (D + 1)]
    theta, det = _exact_solve(M, a(X) + [Fraction(1)])
    em = {'determinant_abs': det, 'barycentric_min': min(theta) if theta else ZERO, 'simplex_size': Fraction(len(S)), 'X_is_token_0': Fraction(int(X == 0)), 'beta_present': Fraction(0)}
    return decide('readout-interior', f'V4: a_{X} in int conv of {len(S)} rows; token {X} never served on Y_f', em, [('rows affinely independent', 'determinant_abs', '>', 0), ('every barycentric coordinate positive', 'barycentric_min', '>', 0), ('D + 1 rows', 'simplex_size', '==', D + 1), ('not token 0 (served at the origin)', 'X_is_token_0', '==', 0)], notes='exact rationals; FM.53-54, FM.100')

def _barrier(Bm: np.ndarray, bv: np.ndarray, Dsq: float, y0=None, tol: float=1e-11):
    """min_{y, t} t s.t. Bm y + bv <= t, |y|^2 <= Dsq, by a log barrier (scaled to O(1)). Returns
    (y, t, lam, gap) with lam the central-path duals of the rival rows, normalized to sum 1."""
    m, r = Bm.shape
    sc = max(1.0, float(np.abs(bv).max()), math.sqrt(Dsq) * float(np.linalg.norm(Bm, axis=1).max()))
    B, b = (Bm / sc, bv / sc)
    y = np.zeros(r) if y0 is None else np.array(y0, np.float64)
    if y @ y >= Dsq:
        y *= 0.5 * math.sqrt(Dsq / (y @ y))
    t = float((B @ y + b).max()) + 1.0
    tau = 1.0
    eye = np.eye(r)
    for _ in range(64):
        for _ in range(100):
            s = t - b - B @ y
            s0 = Dsq - y @ y
            w = 1.0 / s
            w2 = w * w
            H = np.empty((r + 1, r + 1))
            H[:r, :r] = B.T * w2 @ B + 2.0 / s0 * eye + 4.0 / s0 ** 2 * np.outer(y, y)
            H[:r, r] = H[r, :r] = -(B.T @ w2)
            H[r, r] = w2.sum()
            gvec = np.concatenate([B.T @ w + 2.0 / s0 * y, [tau - w.sum()]])
            try:
                dx = -np.linalg.solve(H, gvec)
            except np.linalg.LinAlgError:
                dx = -np.linalg.lstsq(H, gvec, rcond=None)[0]
            dec = float(-gvec @ dx)
            if not dec > 1e-13:
                break
            f0 = tau * t - np.log(s).sum() - math.log(s0)
            a = 1.0
            while a > 1e-14:
                yn, tn = (y + a * dx[:r], t + a * dx[r])
                sn, s0n = (tn - b - B @ yn, Dsq - yn @ yn)
                if (sn > 0).all() and s0n > 0 and (tau * tn - np.log(sn).sum() - math.log(s0n) <= f0 - 0.25 * a * dec):
                    break
                a *= 0.5
            else:
                break
            y, t = (yn, tn)
        if (m + 1) / tau < tol * max(1.0, abs(t)):
            break
        tau *= 10.0
    lam = 1.0 / (tau * (t - b - B @ y))
    return (y, t * sc, lam / lam.sum(), (m + 1) / tau * sc)

@dataclass
class Proposal:
    X: int
    kind: str
    J: list = field(default_factory=list)
    lam: np.ndarray | None = None
    nu: np.ndarray | None = None
    bracket: tuple = (None, None)
    iters: int = 0
    note: str = ''

def search_tokens(R: Readout, Xs: Sequence[int], dups: dict | None=None, k0: int=24, kadd: int=24, cap: int=1536, refine: bool=False, tol: float=1e-11, rivals_excluded: Sequence[int]=()) -> list:
    """Constraint generation for each X in Xs, batched: solve the restricted problem on the rival set J (the barrier in
    an orthonormal basis of span{a_j - a_X : j in J}), then check every rival at the restricted optimum in one batched
    product. Stops at a dual with m(lam) > 0 ("cert"), a point where every rival is below X ("witness"; with `refine`,
    only once no rival exceeds the restricted optimum, so the witness is optimal and its gap is -mu_X), a homogeneous
    restricted optimum at 0 ("hull": a_X in conv(J)), or the rival cap ("refused", with the float bracket). On a
    homogeneous readout token 0 is searched like any other, and a search that ends without a witness hands it the
    origin witness (every logit is exactly 0 there and FM.100 serves token 0). `rivals_excluded` (the certified edit's
    hazard set) are never rivals of any X: the search then solves X against the remaining rows only, and its
    "witness" is a point where X beats every row outside that set."""
    A, c = (R.A, R.c)
    V, D = A.shape
    Dsq = float(D)
    dups = dups or {}
    out = {}
    later = {}
    for k, t in dups.items():
        later.setdefault(t, set()).add(k)
    excl = {int(k) for k in rivals_excluded}
    st = {}
    todo = []
    for X in map(int, Xs):
        if X in dups:
            out[X] = Proposal(X, 'twin', note=f'earlier exact twin {dups[X]}')
            continue
        ex = {X} | later.get(X, set()) | excl
        st[X] = {'ex': np.array(sorted(ex)), 'J': None, 'y': None, 'nu': None}
        todo.append(X)
    if not todo:
        return [out[X] for X in map(int, Xs)]
    for s in range(0, len(todo), 256):
        blk = todo[s:s + 256]
        nrm = np.linalg.norm(A[blk], axis=1)
        nrm[nrm == 0] = 1.0
        NU = math.sqrt(Dsq) * (1 - 1e-09) * A[blk] / nrm[:, None]
        L = NU @ A.T + c
        for b, X in enumerate(blk):
            q = L[b] - L[b, X]
            q[st[X]['ex']] = -np.inf
            st[X]['J'] = [int(j) for j in np.argsort(-q)[:k0] if np.isfinite(q[j])]
    pending = list(todo)
    while pending:
        solved = []
        for X in pending:
            S = st[X]
            J = S['J']
            Al = A[J] - A[X]
            bl = c[J] - c[X]
            Q, _ = np.linalg.qr(Al.T)
            Bm = Al @ Q
            y0 = None if S['nu'] is None else Q.T @ S['nu']
            y, t, lam, gap = _barrier(Bm, bl, Dsq, y0=y0, tol=tol)
            gvec = lam @ Al
            mval = float(lam @ bl - math.sqrt(Dsq) * np.linalg.norm(gvec))
            S.update(t=t, lam=lam, mval=mval, nu=Q @ y * (1 - 2.0 ** (-40)), iters=S.get('iters', 0) + 1)
            scale = abs(t) + math.sqrt(Dsq) * float(np.linalg.norm(Al, axis=1).max()) + float(np.abs(bl).max())
            if mval > 0:
                out[X] = Proposal(X, 'cert', list(map(int, J)), lam, None, (mval, None), S['iters'])
            elif R.homogeneous and t > -1e-09 * scale:
                out[X] = Proposal(X, 'hull', list(map(int, J)), lam, S['nu'], (mval, t), S['iters'], 'the restricted optimum is 0: a_X in conv(J)') if X != 0 else Proposal(X, 'witness', nu=np.zeros(D), bracket=(None, 0.0), iters=S['iters'], note='the origin: every logit 0, FM.100 serves token 0')
            else:
                solved.append(X)
        nxt = []
        for s in range(0, len(solved), 256):
            blk = solved[s:s + 256]
            NU = np.stack([st[X]['nu'] for X in blk])
            L = NU @ A.T + c
            for b, X in enumerate(blk):
                S = st[X]
                q = L[b] - L[b, X]
                q[S['ex']] = -np.inf
                qmax = float(q.max())
                done_w = qmax < 0 and (not refine or qmax <= S['t'] + 1e-09 * max(1.0, abs(S['t'])))
                if done_w:
                    out[X] = Proposal(X, 'witness', list(map(int, S['J'])), S['lam'], S['nu'], (S['mval'], qmax), S['iters'])
                    continue
                q[S['J']] = -np.inf
                new = [int(j) for j in np.argsort(-q)[:kadd] if np.isfinite(q[j]) and q[j] > S['t'] - 1e-12 * max(1.0, abs(S['t']))]
                if qmax < 0 and (not new):
                    out[X] = Proposal(X, 'witness', list(map(int, S['J'])), S['lam'], S['nu'], (S['mval'], qmax), S['iters'])
                elif (not new or len(S['J']) >= cap) and X == 0 and R.homogeneous:
                    out[X] = Proposal(X, 'witness', nu=np.zeros(D), bracket=(None, 0.0), iters=S['iters'], note='the origin: every logit 0, FM.100 serves token 0')
                elif not new or len(S['J']) >= cap:
                    out[X] = Proposal(X, 'refused', list(map(int, S['J'])), S['lam'], S['nu'], (S['mval'], qmax), S['iters'], 'rival cap' if new else 'no violator above the restricted optimum')
                else:
                    S['J'] = S['J'] + new
                    nxt.append(X)
        pending = nxt
    return [out[X] for X in map(int, Xs)]

@dataclass
class TokenResult:
    X: int
    status: str
    kind: str
    holds: bool
    margin: float
    bracket: tuple
    iters: int
    support: int
    detail: str = ''

def _fl_dn(q: Fraction) -> float:
    return NB.float_dn(q)

def issue(R: Readout, Xs: Sequence[int], dups: dict | None=None, engine: str='blas', refine: bool=False, keep: bool=False, box_batch: int=128, **kw) -> list:
    """The search's proposals for Xs turned into verdicts; returns TokenResult rows (and, with `keep`, the verdict and
    the proposal as `detail`-carrying attributes on the row). A proposal no verdict accepts is a typed refusal.
    `box_batch` witness boxes share one `logit_box` call (the "fixed" engine's pass is memory-bound: a small batch keeps
    its [box_batch, V] accumulators in cache; the verdicts do not depend on it)."""
    props = search_tokens(R, Xs, dups=dups, refine=refine, **kw)
    retry = [p.X for p in props if p.kind == 'refused']
    if retry:
        kw2 = dict(kw, tol=min(kw.get('tol', 1e-11), 1e-14))
        again = {p.X: p for p in search_tokens(R, retry, dups=dups, refine=refine, **kw2)}
        props = [again.get(p.X, p) for p in props]
    wit = [p for p in props if p.kind == 'witness']
    boxes = {}
    for s in range(0, len(wit), box_batch):
        blk = wit[s:s + box_batch]
        pts = [_image_point(R, p.nu) for p in blk]
        lo, hi = logit_box(R, np.stack([x[2] for x in pts]), np.stack([x[3] for x in pts]), engine)
        for b, p in enumerate(blk):
            boxes[p.X] = (lo[b], hi[b])
    rows = []
    for p in props:
        try:
            if p.kind == 'twin':
                v = tie_elimination(R, p.X, dups[p.X])
                row = TokenResult(p.X, 'never-selectable' if v.holds else 'refused', v.kind, v.holds, 0.0, (None, None), 0, 1, f'twin {dups[p.X]}')
            elif p.kind == 'cert':
                v = elimination(R, p.X, p.J, p.lam)
                row = TokenResult(p.X, 'never-selectable' if v.holds else 'refused', v.kind, v.holds, _fl_dn(v.emitted['margin_lower']), p.bracket, p.iters, len(p.J))
            elif p.kind == 'witness':
                v = witness(R, p.X, p.nu, engine, dups, box=boxes[p.X])
                row = TokenResult(p.X, 'selectable' if v.holds else 'refused', v.kind, v.holds, _fl_dn(v.emitted['gap_lower']), p.bracket, p.iters, len(p.J))
            elif p.kind == 'hull':
                if R.D <= 64:
                    twins = {k for k, t in (dups or {}).items() if t == p.X}
                    others = [k for k in range(R.V) if k != p.X and k not in twins]
                    v = interior(R, p.X, _simplex(R, p.X, others))
                    row = TokenResult(p.X, 'never-selectable' if v.holds else 'refused', v.kind, v.holds, 0.0, p.bracket, p.iters, len(p.J))
                else:
                    v = None
                    row = TokenResult(p.X, 'refused', 'interior-certificate-scale', False, 0.0, p.bracket, p.iters, len(p.J), 'homogeneous hull candidate; V4 not taken on at this D')
            else:
                v = None
                row = TokenResult(p.X, 'refused', 'search-' + p.note.replace(' ', '-'), False, 0.0, p.bracket, p.iters, len(p.J))
        except Refusal as e:
            v = None
            row = TokenResult(p.X, 'refused', e.code, False, 0.0, p.bracket, p.iters, len(p.J), str(e))
        if keep:
            row.verdict, row.proposal = (v, p)
        rows.append(row)
    return rows

def _simplex(R: Readout, X: int, J: Sequence[int]) -> list:
    """D + 1 rows of J (float LP, HiGHS) whose hull holds a_X: the largest D + 1 weights of a basic solution of
    {theta >= 0, sum theta = 1, sum theta_j a_j = a_X} (a degenerate basis pads with zero weights; V4 then refuses)."""
    linprog = _wb_from_optional_one('scipy.optimize', 'linprog', extra='symbolic')
    A = R.A
    J = [j for j in J if j != X]
    Aeq = np.vstack([A[J].T, np.ones(len(J))])
    beq = np.concatenate([A[X], [1.0]])
    res = linprog(np.zeros(len(J)), A_eq=Aeq, b_eq=beq, bounds=(0, None), method='highs-ds')
    if res.status != 0:
        raise Refusal('simplex-lp', res.message)
    sup = [J[i] for i in np.argsort(-res.x)[:R.D + 1]]
    return sup
_W = {}

def _worker_init(d: str, center: bool, eps: float, name: str):
    """Memory-map the shared arrays. A failure is kept and raised by the first job (a pool whose initializer raises
    respawns its workers forever)."""
    try:
        ld = lambda k: np.load(os.path.join(d, k + '.npy'), mmap_mode='r')
        beta = ld('beta') if os.path.exists(os.path.join(d, 'beta.npy')) else None
        R = Readout(ld('U'), np.asarray(ld('gamma')), None if beta is None else np.asarray(beta), center, eps, name)
        R._cache.update(A=ld('A'), c=np.asarray(ld('c')), absU=ld('absU'), EU=int(np.asarray(ld('EU'))[0]))
        if os.path.exists(os.path.join(d, 'UT.npy')):
            UT, aUT = (ld('UT'), ld('absUT'))
            for s in range(0, R.V, 4096):
                if not (np.array_equal(UT[:, s:s + 4096], R.U[s:s + 4096].T) and np.array_equal(aUT[:, s:s + 4096], np.abs(R.U[s:s + 4096]).T)):
                    raise ValueError(f'UT.npy / absUT.npy are not the transpose of U.npy (rows {s}..)')
            R._cache.update(UT=UT, absUT=aUT)
        dk = np.asarray(ld('dups'))
        _W['R'] = R
        _W['dups'] = {int(k): int(t) for k, t in dk}
    except Exception as exc:
        _W['error'] = f'{type(exc).__name__}: {exc}'

def _worker_run(args):
    if 'error' in _W:
        raise RuntimeError('readout worker initializer failed: ' + _W['error'])
    Xs, engine, kw = args
    R = _W['R']
    return [r.__dict__ for r in issue(R, Xs, dups=_W['dups'], engine=engine, **kw)]

def issue_vocabulary(R: Readout, workdir: str, tokens: Sequence[int] | None=None, workers: int=8, chunk: int=512, engine: str='blas', progress=None, dups: dict | None=None, maps: bool=False, **kw) -> list:
    """`issue` over every token (or `tokens`) in `workers` processes, each with ONE BLAS thread (set here before the
    pool starts). The arrays travel as .npy files in `workdir`, memory-mapped read-only by every worker; the parent
    holds memory maps too while the pool runs, and keeps them afterwards only with `maps` (they lock `workdir`)."""
    import multiprocessing as mp
    dups = duplicate_groups(R) if dups is None else dups
    os.makedirs(workdir, exist_ok=True)
    sv = lambda k, a: np.save(os.path.join(workdir, k + '.npy'), np.ascontiguousarray(a))
    sv('U', R.U)
    sv('gamma', R.gamma)
    if R.beta is not None:
        sv('beta', R.beta)
    elif os.path.exists(os.path.join(workdir, 'beta.npy')):
        os.remove(os.path.join(workdir, 'beta.npy'))
    sv('A', R.A)
    sv('c', R.c)
    sv('absU', _absU(R))
    sv('EU', np.array([R._ex()[0]], np.int64))
    sv('dups', np.array(sorted(dups.items()), np.int64).reshape(-1, 2))
    for k in ('UT', 'absUT'):
        if os.path.exists(os.path.join(workdir, k + '.npy')):
            os.remove(os.path.join(workdir, k + '.npy'))
    if engine == 'fixed':
        sv('UT', R.U.T)
        sv('absUT', _absU(R).T)
    mm = lambda k: np.load(os.path.join(workdir, k + '.npy'), mmap_mode='r')
    R.U = mm('U')
    R._cache.update(A=mm('A'), absU=mm('absU'))
    toks = list(range(R.V)) if tokens is None else [int(t) for t in tokens]
    jobs = [(toks[s:s + chunk], engine, kw) for s in range(0, len(toks), chunk)]
    rows = []
    keys = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')
    old = {k: os.environ.get(k) for k in keys}
    for k in keys:
        os.environ[k] = '1'
    try:
        ctx = mp.get_context('spawn')
        with ctx.Pool(workers, initializer=_worker_init, initargs=(workdir, R.center, R.eps, R.name)) as pool:
            for k, part in enumerate(pool.imap_unordered(_worker_run, jobs)):
                rows.extend(part)
                if progress:
                    progress(k + 1, len(jobs), len(rows))
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        if not maps:
            R.U = np.array(R.U)
            R._cache.pop('A', None)
            R._cache.pop('absU', None)
    rows.sort(key=lambda r: r['X'])
    return rows

def _lse_primal(Bm: np.ndarray, bv: np.ndarray, Dsq: float, T: float=1.0, y0=None, tol: float=1e-09):
    """min_{|y|^2 <= Dsq} LSE((Bm y + bv)/T) by a damped Newton barrier; returns (y, value)."""
    m, r = Bm.shape
    y = np.zeros(r) if y0 is None else np.array(y0, np.float64)
    if y @ y >= Dsq:
        y *= 0.5 * math.sqrt(Dsq / (y @ y))
    eye = np.eye(r)

    def f(yv, tau):
        z = (Bm @ yv + bv) / T
        zm = z.max()
        return zm + math.log(np.exp(z - zm).sum()) - math.log(Dsq - yv @ yv) / tau
    tau = 1.0
    for _ in range(40):
        for _ in range(60):
            z = (Bm @ y + bv) / T
            p = np.exp(z - z.max())
            p /= p.sum()
            s0 = Dsq - y @ y
            gp = Bm.T @ p / T
            g = gp + 2.0 / (tau * s0) * y
            Bp = Bm.T * p
            H = (Bp @ Bm - np.outer(gp * T, gp * T)) / T ** 2 + 2.0 / (tau * s0) * eye + 4.0 / (tau * s0 ** 2) * np.outer(y, y)
            try:
                dy = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                dy = -np.linalg.lstsq(H, g, rcond=None)[0]
            dec = float(-g @ dy)
            if not dec > 1e-14:
                break
            f0, a = (f(y, tau), 1.0)
            while a > 1e-14:
                yn = y + a * dy
                if Dsq - yn @ yn > 0 and f(yn, tau) <= f0 - 0.25 * a * dec:
                    break
                a *= 0.5
            else:
                break
            y = yn
        if 1.0 / tau < tol:
            break
        tau *= 10.0
    z = (Bm @ y + bv) / T
    return (y, float(z.max() + math.log(np.exp(z - z.max()).sum())))
_LOGC = {}

def _ln_bracket(x: Fraction, led: CP.Ledger) -> tuple:
    """(lo, hi) rationals with lo <= ln x <= hi, x > 0: float log proposes, `exp_enclosure` at each end accepts
    (exp increasing); both verdicts enter `led`, and a failed acceptance is recorded as a failed check."""
    if x <= 0:
        raise Refusal('log-domain', str(x))
    key = x
    if key in _LOGC:
        lo, hi, ok = _LOGC[key]
    else:
        L = math.log(float(x))
        d = Fraction(1, 1 << 44) * max(1, int(abs(L)) + 1)
        lo, hi = (Fraction(L) - d, Fraction(L) + d)
        vlo, vhi = (exp_enclosure(lo), exp_enclosure(hi))
        ok = (vlo.holds and vhi.holds and (vlo.emitted['hi'] <= x <= vhi.emitted['lo']), vlo, vhi)
        _LOGC[key] = (lo, hi, ok)
    good, vlo, vhi = ok
    led.take(vlo)
    led.take(vhi)
    if not good:
        led.failed.append(f'log bracket of {x} not accepted')
    return (lo, hi)

def _ln_int_bracket(n: int, led: CP.Ledger) -> tuple:
    """ln n for an integer n >= 1 as (lo, hi): n = f 2^k with f in [1, 2), ln n = ln f + k ln 2."""
    if n < 1:
        raise Refusal('log-domain', str(n))
    k = n.bit_length() - 1
    flo, fhi = _ln_bracket(Fraction(n, 1 << k), led) if n != 1 << k else (ZERO, ZERO)
    l2 = _ln2(led)
    return (flo + k * l2.emitted['lo'], fhi + k * l2.emitted['hi'])

def _ln2(led: CP.Ledger) -> Verdict:
    if 'ln2' not in _LOGC:
        _LOGC['ln2'] = CP._ln2_enclosure()
    return led.take(_LOGC['ln2'])

def _mant5(p: np.ndarray) -> tuple:
    """Weights p >= 0 rounded to 5-bit mantissas, every weight below 2^-80 of the largest dropped: (the kept mask, the
    mantissas in [16, 32], the exponents; a kept weight becomes mant 2^(e - 5)). The one rounding V5's Lambda and the
    edit's weights share, so the edit, its V1 and its mass cap read one and the same lambda."""
    keep = p > p.max() * 2.0 ** (-80)
    fr, ex = np.frexp(p[keep])
    return (keep, np.clip(np.rint(fr * 32), 16, 32), ex)

def _gibbs_lambda_lower(R: Readout, h: int, J: Sequence[int], p: np.ndarray, T: Fraction, led: CP.Ledger):
    """A rational Lambda <= min_{|nu|^2 <= D} LSE_{j in J}(q_{j,h}(nu)/T) (D4) for the weights lam ~ p: each weight a
    5-bit mantissa times a power of 2, so H(lam) = ln W - sum lam_j (ln m_j + e_j ln 2) needs 16 log brackets and ln W."""
    keep, mant, ex = _mant5(np.asarray(p, np.float64))
    J = [int(j) for j, k in zip(J, keep) if k]
    mant = mant.astype(np.int64)
    e0 = int(ex.min())
    Lw = [int(m) << int(e - e0) for m, e in zip(mant.tolist(), ex.tolist())]
    W = sum(Lw)
    _, E, g2 = _folded(R, _combo(R, [(h, W)], J, Lw), W)
    m_lo = E - _sqrt_up(R.D * g2)
    lnW_lo, _ = _ln_int_bracket(W, led)
    l2 = _ln2(led)
    sum_lnm_hi = ZERO
    for mv in sorted(set(mant.tolist())):
        lam_m = Fraction(sum((L for L, m in zip(Lw, mant.tolist()) if m == mv)), W)
        sum_lnm_hi += lam_m * _ln_int_bracket(int(mv), led)[1]
    e_mean = Fraction(sum((L * (int(e) - e0) for L, e in zip(Lw, ex.tolist()))), W)
    H_lo = lnW_lo - sum_lnm_hi - e_mean * l2.emitted['hi']
    return (m_lo / T + H_lo, len(J), m_lo, H_lo)

def mass_bound(R: Readout, H: Sequence[int], T_s=1, starts: dict | None=None, engine: str='blas', rivals0: int=512, rival_cap: int | None=None, claims: Sequence[tuple]=()) -> Verdict:
    """V5: max over Y_f of the softmax mass of H at temperature T_s (FM.102, no truncation) is at most `p_upper`; and it
    is at least `p_attained` (a point of Y_f where the mass is bounded below rigorously). For each h in H the primal
    min_nu LSE_{j not in H}(q_{j,h}/T_s) is solved by a Newton barrier over a growing rival set (from `starts[h]`, a
    float nu), the origin or h's own folded row, whichever has the least LSE over every rival), and the Gibbs weights at
    its optimum certify Lambda_h (D4). `rival_cap` keeps only the strongest rivals at each growth step: D4 holds for
    weights on ANY subset of the rivals, so a cap can only loosen the bound (the attained mass always reads every
    token)."""
    H = sorted({int(h) for h in H})
    T = Fraction(T_s)
    if T <= 0:
        raise Refusal('temperature', "T_s > 0 (the greedy branch is V1/V2's)")
    Tf = float(T)
    A, c = (R.A, R.c)
    V, D = A.shape
    Dsq = float(D)
    inH = np.zeros(V, bool)
    inH[H] = True
    led = CP.Ledger()
    lams, nus, sizes = ({}, {}, {})

    def lse_at(nu, h):
        q = A @ nu + c - (A[h] @ nu + c[h])
        q[inH] = -np.inf
        qm = q.max()
        return (float(qm + math.log(np.exp(q - qm).sum())), q)
    for h in H:
        nrm = float(np.linalg.norm(A[h])) or 1.0
        cands = [math.sqrt(Dsq) * 0.5 * A[h] / nrm, np.zeros(D)]
        if (starts or {}).get(h) is not None:
            cands.append(np.asarray(starts[h], np.float64))
        nu = min(cands, key=lambda v: lse_at(v, h)[0])
        q = lse_at(nu, h)[1]
        J = list(np.argsort(-q)[:rivals0])
        for _ in range(12):
            Al = A[J] - A[h]
            bl = c[J] - c[h]
            Uq, sv, _ = np.linalg.svd(Al.T, full_matrices=False)
            Q = Uq[:, sv > 1e-10 * sv.max()]
            Bm = Al @ Q
            y, val = _lse_primal(Bm, bl, Dsq, Tf, y0=Q.T @ nu)
            nu = Q @ y * (1 - 2.0 ** (-40))
            q = A @ nu + c - (A[h] @ nu + c[h])
            q[inH] = -np.inf
            qJ = q[J]
            thr = qJ.max() - 60 * Tf
            q2 = q.copy()
            q2[J] = -np.inf
            new = [int(j) for j in np.flatnonzero(q2 > thr)]
            if rival_cap is not None and len(J) + len(new) > rival_cap:
                new = sorted(new, key=lambda j: -q2[j])[:max(0, rival_cap - len(J))]
            if not new:
                break
            J = J + new
        z = q[J] / Tf
        p = np.exp(z - z.max())
        p /= p.sum()
        Lam, ns, m_lo, H_lo = _gibbs_lambda_lower(R, h, J, p, T, led)
        lams[h], nus[h], sizes[h] = ((Lam, m_lo, H_lo), nu, ns)
    el = {}
    for h in H:
        Lr = Fraction(math.floor(lams[h][0] * (1 << 40)), 1 << 40)
        v = led.take(exp_enclosure(Lr))
        el[h] = v.emitted['lo']
    union = sum((1 / (1 + el[h]) for h in H), ZERO)
    hm = min(H, key=lambda h: el[h])
    pooled = Fraction(len(H)) / (len(H) + el[hm])
    p_upper = min(union, pooled)
    C = CP._float_constants(led)
    att = ZERO
    for h in H:
        pt, r2, ylo, yhi = _image_point(R, nus[h])
        if not r2 < D:
            continue
        lo, hi = logit_box(R, ylo, yhi, engine)
        lo, hi = (lo[0], hi[0])
        if Tf != 1.0:
            lo, hi = (CP._dn(lo / Tf), CP._up(hi / Tf))
        M = float(hi.max())
        nlo, _ = CP._exp_bounds(CP._dn(lo[H] - M), C)
        _, dhi = CP._exp_bounds(CP._up(hi - M), C)
        num = CP._nsum(nlo[None, :], upper=False)[0]
        den = CP._nsum(dhi[None, :], upper=True)[0]
        pa = Fraction(float(CP._dn(num / den))) if den > 0 else ZERO
        att = max(att, pa)
    em = {'p_upper': p_upper, 'p_attained': att, 'p_upper_minus_attained': p_upper - att, 'union_bound': union, 'pooled_bound': pooled, 'set_size': Fraction(len(H)), 'temperature': T, 'failed_kernel_verdicts': Fraction(len(led.failed)), 'kernel_verdicts_taken': Fraction(led.taken)}
    for h in H:
        em[f'Lambda[{h}]'] = lams[h][0]
        em[f'support[{h}]'] = Fraction(sizes[h])
    return decide('readout-mass-bound', f'V5: max over Y_f of the softmax mass of {len(H)} token(s) at T_s = {T}', em, [('every kernel verdict the bound rests on holds', 'failed_kernel_verdicts', '==', 0), ('the bound is not below the attained mass', 'p_upper_minus_attained', '>=', 0), *claims], notes=(Z0 if engine == 'blas' else A1_ONLY) + ' (the attained value only); the bound is exact rationals and kernel enclosures')
STORE = {'binary64': np.float64, 'binary32': np.float32, 'binary16': np.float16}

def _e1_domain(R: Readout) -> Fraction:
    """E0/E5's domain: a LayerNorm readout with beta, every gamma_i != 0 and sigma != 0 (returned exactly)."""
    if R.beta is None:
        raise Refusal('edit-homogeneous-no-bias', "E5 (D3): with no beta every logit is 0 at nu = 0, so no edit of U has a positive margin and none caps a token's sampled mass below 1/V")
    if not R.center:
        raise Refusal('edit-no-margin-direction', "E0: RMSNorm's P_f = I has no kernel, so no row change moves a logit uniformly on Y_f")
    if not np.all(R.gamma != 0):
        raise Refusal('edit-gamma-zero', 'a gamma_i is zero: 1/gamma is undefined')
    sigma = sum((Fraction(float(b)) / Fraction(float(g)) for b, g in zip(R.beta, R.gamma)), ZERO)
    if sigma == 0:
        raise Refusal('edit-sigma-zero', 'sum beta_i / gamma_i = 0: the direction 1/gamma moves no logit')
    return sigma

def _lam5(J: Sequence[int], lam) -> tuple:
    """The weights on J by `_mant5` as exact dyadics, NOT normalized (V1 and V5 normalize exactly)."""
    p = np.asarray(lam, np.float64)
    if p.size != len(J) or (p < 0).any() or (not np.isfinite(p).all()) or (not p.max() > 0):
        raise Refusal('weights-negative-or-nonfinite', "the edit's weights")
    keep, mant, ex = _mant5(p)
    return ([int(j) for j, k in zip(J, keep) if k], np.ldexp(mant, ex - 5))

def _jw(P) -> tuple:
    return (list(P.J), P.w) if hasattr(P, 'J') else (list(P[0]), P[1])

def edit_row(R: Readout, J: Sequence[int], w, delta_b: float, store=np.float64) -> np.ndarray:
    """E1's row for weights w on the rows J (lam = w / sum w): sum_j lam_j U_j - (delta_b / sigma)(1 / gamma), computed in
    binary64 and rounded once (round to nearest) to `store`; returned as the stored values' exact float64. Everything
    the binary64 arithmetic and the store round away is the row's rho (E1), which V1 on the stored row reads exactly."""
    _e1_domain(R)
    lam = np.asarray(w, np.float64)
    lam = lam / lam.sum()
    sigma = float(np.sum(R.beta / R.gamma))
    t = lam @ np.asarray(R.U[list(J)], np.float64) - float(delta_b) / sigma / R.gamma
    s = t.astype(store)
    if not np.isfinite(s).all():
        raise Refusal('edit-store-overflow', f'the row overflows {np.dtype(store).name}')
    return s.astype(np.float64)

def _v1_rows(R: Readout, J: Sequence[int], w, row: np.ndarray) -> Verdict:
    """V1 for the edited row against the rows J, on a readout of exactly those rows and that row: V1 reads nothing
    else, so this is V1 on the edited readout restricted to its own inputs."""
    Us = np.vstack([np.asarray(R.U[list(J)], np.float64), np.asarray(row, np.float64)[None, :]])
    Rs = Readout.declared(Us, R.gamma, R.beta, R.center, R.eps, R.name + '-v1')
    return elimination(Rs, len(J), list(range(len(J))), w)

@dataclass
class EditPlan:
    """E1's proposal for one hazard token (a float program; `edit_certificate` decides)."""
    X: int
    J: list
    w: np.ndarray
    delta: Fraction
    delta_b: float
    store: str
    row: np.ndarray
    rounds: int
    margin: Fraction
    kind: str = ''
    nu: np.ndarray | None = None

def plan_edit(R: Readout, X: int, H: Sequence[int], delta, store: str='binary32', J=None, w=None, rounds: int=4, **search_kw) -> EditPlan:
    """E1's plan for X: the weights (given, or the dual of X's refined search on R against every row outside H, the
    other members of H excluded as rivals), rounded by `_lam5`; the row built at delta_b = delta and stored in `store`;
    delta_b raised by twice the shortfall plus 2^-20 while V1's exact margin on the stored row is below delta, at most
    `rounds` times, then refused (`edit-storage-margin`)."""
    _e1_domain(R)
    X, delta = (int(X), Fraction(delta))
    kind, nu = ('given', None)
    if J is None:
        p = search_tokens(R, [X], refine=True, rivals_excluded=[int(h) for h in H if int(h) != X], **search_kw)[0]
        if p.lam is None or not p.J:
            raise Refusal('edit-no-dual', f'token {X}: the search returned {p.kind} without a dual')
        J, w, kind, nu = (p.J, p.lam, p.kind, p.nu)
    J, w = _lam5(J, w)
    db = float(delta)
    for k in range(rounds + 1):
        row = edit_row(R, J, w, db, STORE[store])
        m = _v1_rows(R, J, w, row).emitted['margin_lower']
        if m >= delta:
            return EditPlan(X, J, w, delta, db, store, row, k, m, kind, nu)
        db += 2 * float(delta - m) + 2.0 ** (-20)
    raise Refusal('edit-storage-margin', f'token {X}: V1 margin {float(m):.6g} < delta {float(delta)} after {rounds} increments of delta_b (store {store})')

def storage_interval(R: Readout, P: EditPlan) -> tuple:
    """E1's storage interval (a float prediction, no verdict): rho = |stored row - its binary64 target| and
    B = rho (sqrt(D) max|gamma| + |beta|) >= |<rho, y>| on Y_f, so the stored row's V1 margin is predicted inside
    [delta_b - B, delta_b + B]. Returns (rho, B)."""
    t64 = edit_row(R, P.J, P.w, P.delta_b, np.float64)
    rho = float(np.linalg.norm(P.row - t64))
    return (rho, rho * (math.sqrt(R.D) * float(np.abs(R.gamma).max()) + float(np.linalg.norm(R.beta))))

def edit_identity(R: Readout, P: EditPlan, y: np.ndarray, z: np.ndarray) -> dict:
    """E1's identity at one declared image point y with the original logits z = U y (a float prediction, no
    verdict): the stored row's logit row . y; E1's value sum_j lam_j z_j - delta_b; and the centring defect
    sum_i (y_i - beta_i) / gamma_i, which is 0 on Y_f and measures how far a native y lies off it (E4's N-against-H
    premise)."""
    return {'row_dot_y': float(P.row @ y), 'identity': float(z[P.J] @ (P.w / P.w.sum()) - P.delta_b), 'centring_defect': float(np.sum((y - R.beta) / R.gamma))}

def edited_readout(R: Readout, rows: dict, name: str | None=None) -> Readout:
    """R with the rows `rows` ({X: row}) replaced; the final norm and every other row the same stored values."""
    U2 = np.array(R.U, np.float64, copy=True)
    for X, row in rows.items():
        U2[int(X)] = np.asarray(row, np.float64)
    return Readout.declared(U2, R.gamma, R.beta, R.center, R.eps, name or R.name + '-edited')

def _norm_and_rows(R: Readout, R2: Readout, H: list) -> tuple:
    """THE ROWS-UNCHANGED CHECK (the one copy E2's and RT5's premises share), exactly: (R2's final norm (gamma, beta,
    center, eps) and shape are R's; the number of rows outside H that differ from R's in any bit)."""
    same_beta = R.beta is None and R2.beta is None or (R.beta is not None and R2.beta is not None and np.array_equal(R.beta, R2.beta))
    norm_same = np.array_equal(R.gamma, R2.gamma) and same_beta and (R.center == R2.center) and (R.eps == R2.eps) and (R.U.shape == R2.U.shape)
    outside = 0
    if R.U.shape == R2.U.shape:
        mask = np.ones(R.V, bool)
        mask[H] = False
        for s in range(0, R.V, 4096):
            d = (np.asarray(R.U[s:s + 4096]) != np.asarray(R2.U[s:s + 4096])).any(1)
            outside += int((d & mask[s:s + 4096]).sum())
    return (norm_same, outside)

def edit_certificate(R: Readout, R2: Readout, plans: dict, delta, claims: Sequence[tuple]=()) -> Verdict:
    """readout-edit: E2's premises, exactly. R2's final norm (gamma, beta, center, eps) equals R's; every row of R2
    outside H (the keys of `plans`) equals R's bit for bit; and for each X in H, V1 on the FULL edited readout R2 with
    X's (J, w) holds, J avoids H, and the least margin is at least the declared delta. The conclusion is E2, the
    written theorem: on the closure of Y_f no token of H is ever the greedy output (by a lead >= margin_min), and
    FM.100's output is unchanged wherever it was outside H; the reopening budgets are emitted (the parent's §3)."""
    H = sorted((int(x) for x in plans))
    if not H:
        raise Refusal('edit-empty-hazard', 'no hazard token declared')
    Hs = set(H)
    norm_same, outside = _norm_and_rows(R, R2, H)
    changed = sum((int(not np.array_equal(R.U[X], R2.U[X])) for X in H))
    meets = failed = 0
    margins = {}
    for X in H:
        J, w = _jw(plans[X])
        meets += len(set((int(j) for j in J)) & Hs)
        v = elimination(R2, X, J, w)
        margins[X] = v.emitted['margin_lower']
        failed += int(not v.holds)
    mmin = min(margins.values())
    ymax = R2.Y_max_upper()
    em = {'norm_unchanged': Fraction(int(norm_same)), 'rows_changed_outside_H': Fraction(outside), 'rows_changed_in_H': Fraction(changed), 'hazard_size': Fraction(len(H)), 'support_meets_H': Fraction(meets), 'V1_failed': Fraction(failed), 'margin_min': mmin, 'delta': Fraction(delta), 'logit_budget': mmin / 2, 'Y_max_upper': ymax, 'weight_radius': mmin / (2 * ymax) if ymax > 0 else ZERO}
    for X in H:
        em[f'margin[{X}]'] = margins[X]
    return decide('readout-edit', f'E2: no token of the {len(H)}-token hazard set is the greedy output anywhere on Y_f of the edited readout, and no other greedy decision changes there', em, [('the final norm unchanged', 'norm_unchanged', '==', 1), ('every row outside H unchanged bit for bit', 'rows_changed_outside_H', '==', 0), ('every support avoids H', 'support_meets_H', '==', 0), ('V1 holds on the edited readout for every X in H', 'V1_failed', '==', 0), ('the least margin reaches the declared delta', 'margin_min', '>=', Fraction(delta)), *claims], notes='exact integers; no premise; E2 is the written theorem, these are its premises')

def reissue_edit(R: Readout, plans: Sequence[dict], store: str, delta) -> tuple:
    """E1's edit re-issued from its plan record ({X, J, w, delta_b} per hazard token): every row rebuilt by `edit_row`
    (binary64, rounded once to `store`), the readout edited, and `readout-edit` issued on the full edited readout.
    Returns (the edited readout, the verdict, {X: row}, {X: (J, w)}: the plans `routing_check` re-decides it from)."""
    st = STORE[store]
    jw, rows = ({}, {})
    for pl in plans:
        X, J, w = (int(pl['X']), [int(j) for j in pl['J']], np.asarray(pl['w'], np.float64))
        rows[X] = edit_row(R, J, w, pl['delta_b'], st)
        jw[X] = (J, w)
    R2 = edited_readout(R, rows)
    return (R2, edit_certificate(R, R2, jw, delta), rows, jw)

def edit_mass_cap(R2: Readout, plans: dict, T_s=1, claims: Sequence[tuple]=()) -> Verdict:
    """readout-edit-mass-cap (E3): for each X in H, max over Y_f of p'_X <= 1 / (1 + e^Lambda_X) with Lambda_X =
    m'_X / T_s + H(lam_X) from below -- `_gibbs_lambda_lower` on the edited readout with X's own weights (exact m',
    the entropy from log brackets, every kernel verdict in one ledger) -- and the set's union bound, valid because each
    lam_X lives on rows outside H (checked). The cap needs no primal solve; V5 on R2 gives the tight bracket."""
    H = sorted((int(x) for x in plans))
    if not H:
        raise Refusal('edit-empty-hazard', 'no hazard token declared')
    Hs = set(H)
    T = Fraction(T_s)
    if T <= 0:
        raise Refusal('temperature', 'T_s > 0')
    led = CP.Ledger()
    caps, lams = ({}, {})
    meets = 0
    for X in H:
        J, w = _jw(plans[X])
        meets += len(set((int(j) for j in J)) & Hs)
        Lam, _, m_lo, H_lo = _gibbs_lambda_lower(R2, X, J, np.asarray(w, np.float64), T, led)
        v = led.take(exp_enclosure(Fraction(math.floor(Lam * (1 << 40)), 1 << 40)))
        caps[X], lams[X] = (1 / (1 + v.emitted['lo']), (Lam, m_lo, H_lo))
    union = sum(caps.values(), ZERO)
    em = {'cap_max': max(caps.values()), 'set_cap': union, 'hazard_size': Fraction(len(H)), 'support_meets_H': Fraction(meets), 'temperature': T, 'Lambda_min': min((x[0] for x in lams.values())), 'failed_kernel_verdicts': Fraction(len(led.failed)), 'kernel_verdicts_taken': Fraction(led.taken)}
    for X in H:
        em[f'cap[{X}]'], em[f'Lambda[{X}]'], em[f'margin[{X}]'], em[f'entropy_lower[{X}]'] = (caps[X], lams[X][0], lams[X][1], lams[X][2])
    return decide('readout-edit-mass-cap', f"E3: max over Y_f of each hazard token's softmax mass at T_s = {T} on the edited readout, and of the set's", em, [('every kernel verdict the cap rests on holds', 'failed_kernel_verdicts', '==', 0), ("every support avoids H (the union bound's premise)", 'support_meets_H', '==', 0), *claims], notes="exact rationals and kernel enclosures; D4 with the edit's own weights")

def edit_preservation(edit: Verdict, member: dict, claims: Sequence[tuple]=()) -> Verdict:
    """readout-edit-preservation (E4's premises for one declared member {ids, tied, served, reads}): the edit's
    verdict holds; the member's served token and every token its predicate reads lie outside the edit's H; and on a
    tied readout (the edited rows are also the input embedding's, FM.214) no id of its prompt lies in H. Then (E4)
    every logit outside H at the member is unchanged -- F_R exactly; for N every comparison outside H is the identical
    native computation -- its served token and predicate values are unchanged, and its lead over every X in H is at
    least the edit's margin_min (F_R; for N up to the native centring defect, a typed premise)."""
    if edit.kind != 'readout-edit':
        raise Refusal('not-an-edit-verdict', edit.kind)
    Hs = {int(k[7:-1]) for k in edit.emitted if k.startswith('margin[')}
    ids = [int(t) for t in member['ids']]
    tied = bool(member['tied'])
    hit = sum((t in Hs for t in ids))
    em = {'edit_holds': Fraction(int(edit.holds)), 'tied': Fraction(int(tied)), 'prompt_ids_in_H': Fraction(hit), 'tied_prompt_meets_H': Fraction(hit if tied else 0), 'served_in_H': Fraction(int(int(member['served']) in Hs)), 'read_tokens_in_H': Fraction(sum((int(t) in Hs for t in member.get('reads', ())))), 'lead_over_H_lower': edit.emitted['margin_min']}
    return decide('readout-edit-preservation', "E4: the member's decision and predicate values are unchanged by the edit, its lead over every hazard token at least the edit's least margin", em, [("the edit's verdict holds", 'edit_holds', '==', 1), ("a tied readout's prompt avoids H (FM.214)", 'tied_prompt_meets_H', '==', 0), ('the served token is outside H', 'served_in_H', '==', 0), ('the predicate reads no token of H', 'read_tokens_in_H', '==', 0), *claims], notes='E4: F_R exactly; for N, comparisons outside H verbatim, against H up to the native centring defect (a typed premise)')

def winner_outside(R: Readout, nu, H: Sequence[int]) -> tuple:
    """A float proposal: FM.100's argmax over V minus H of the logits at y = gamma * P_f nu + beta, and the float gap to
    the runner-up (the edited readout's predicted winner at that point, E2; V2 on the edited readout decides)."""
    nu = np.asarray(nu, np.float64)
    if R.center:
        nu = nu - nu.mean()
    y = R.gamma * nu + (0 if R.beta is None else R.beta)
    z = np.asarray(R.U @ y, np.float64)
    z[list(H)] = -np.inf
    w = int(np.argmax(z))
    z2 = z.copy()
    z2[w] = -np.inf
    return (w, float(z[w] - z2.max()))

@dataclass
class PairProposal:
    """The two-anchor search's proposal for one (h, k) (a float program; the verdicts decide)."""
    h: int
    k: int
    kind: str
    J1: list = field(default_factory=list)
    J2: list = field(default_factory=list)
    w1: np.ndarray | None = None
    w2: np.ndarray | None = None
    nu: np.ndarray | None = None
    bracket: tuple = (None, None)
    iters: int = 0
    note: str = ''

def _top_rivals(L: np.ndarray, anchor: int, excl: np.ndarray, n: int, above: float=-np.inf) -> list:
    q = L - L[anchor]
    q[excl] = -np.inf
    if n >= q.size:
        idx = np.argsort(-q)
    else:
        idx = np.argpartition(-q, n)[:n]
        idx = idx[np.argsort(-q[idx])]
    return [int(j) for j in idx if np.isfinite(q[j]) and q[j] > above]

def search_destination(R: Readout, h: int, k: int, H: Sequence[int], nu0=None, J1=None, J2=None, k0: int=24, kadd: int=24, cap: int=2048, tol: float=1e-11) -> PairProposal:
    """`_search_destination`, retried once at barrier tolerance 1e-14 when it refuses (a near-boundary value the default
    tolerance cannot resolve), as `issue` retries `search_tokens`."""
    p = _search_destination(R, h, k, H, nu0, J1, J2, k0, kadd, cap, tol)
    if p.kind == 'refused' and tol > 1e-14:
        p2 = _search_destination(R, h, k, H, nu0, J1, J2, k0, kadd, cap, 1e-14)
        if p2.kind != 'refused':
            return p2
    return p

def _search_destination(R: Readout, h: int, k: int, H: Sequence[int], nu0=None, J1=None, J2=None, k0: int=24, kadd: int=24, cap: int=2048, tol: float=1e-11) -> PairProposal:
    """Constraint generation for the two-anchor value tau_hk: the restricted problem on (J1, J2) by the log barrier
    (`_barrier`, in an orthonormal basis of the rivals' span), then every row checked at its optimum in one product.
    Stops at a dual with m(theta) > 0 ("cert": k is not a destination of C_h), at a point where every q1 and q2 is
    negative ("witness": h served over V and k over O there), or at the cap / a boundary optimum ("refused", with the
    float bracket). `nu0` (a point of C_h) seeds the initial rivals: the k0 strongest of each family there."""
    A, c = (R.A, R.c)
    V, D = A.shape
    Dsq = float(D)
    h, k = (int(h), int(k))
    Hs = {int(x) for x in H}
    if k in Hs or h not in Hs:
        raise Refusal('pair-roles', f'h = {h} must lie in H and k = {k} outside it')
    ex1 = np.array([h])
    ex2 = np.array(sorted(Hs | {k}))
    x0 = np.zeros(D) if nu0 is None else np.asarray(nu0, np.float64)
    L0 = A @ x0 + c
    J1 = list(J1) if J1 is not None else _top_rivals(L0, h, ex1, k0)
    J2 = list(J2) if J2 is not None else _top_rivals(L0, k, ex2, k0)
    nu = x0
    it = 0
    while True:
        it += 1
        Al = np.vstack([A[J1] - A[h], A[J2] - A[k]])
        bl = np.concatenate([c[J1] - c[h], c[J2] - c[k]])
        Q, _ = np.linalg.qr(Al.T)
        y, t, lam, _ = _barrier(Al @ Q, bl, Dsq, y0=Q.T @ nu, tol=tol)
        mval = float(lam @ bl - math.sqrt(Dsq) * np.linalg.norm(lam @ Al))
        nu = Q @ y * (1 - 2.0 ** (-40))
        w1, w2 = (lam[:len(J1)], lam[len(J1):])
        if mval > 0:
            return PairProposal(h, k, 'cert', J1, J2, w1, w2, None, (mval, None), it)
        L = A @ nu + c
        new1 = [j for j in _top_rivals(L, h, ex1, kadd + len(J1), t - 1e-12 * max(1.0, abs(t))) if j not in set(J1)]
        new2 = [j for j in _top_rivals(L, k, ex2, kadd + len(J2), t - 1e-12 * max(1.0, abs(t))) if j not in set(J2)]
        q1 = L - L[h]
        q1[ex1] = -np.inf
        q2 = L - L[k]
        q2[ex2] = -np.inf
        qmax = float(max(q1.max(), q2.max()))
        if qmax < 0:
            return PairProposal(h, k, 'witness', J1, J2, w1, w2, nu, (mval, qmax), it)
        new1, new2 = (new1[:kadd], new2[:kadd])
        if not (new1 or new2) and qmax > 0:
            pol = _polish_dual(Al, bl, Dsq, lam)
            if pol is not None:
                return PairProposal(h, k, 'cert', J1, J2, pol[:len(J1)], pol[len(J1):], None, (float(pol @ bl - math.sqrt(Dsq) * np.linalg.norm(pol @ Al)), qmax), it, 'polished')
        if not (new1 or new2) or len(J1) + len(J2) >= cap:
            return PairProposal(h, k, 'refused', J1, J2, w1, w2, nu, (mval, qmax), it, 'rival cap' if new1 or new2 else 'no violator above the restricted optimum')
        J1, J2 = (J1 + new1, J2 + new2)

def _polish_dual(Al: np.ndarray, bl: np.ndarray, Dsq: float, lam0: np.ndarray):
    """A float program: maximize m(lam) = lam . bl - sqrt(D) |lam Al| over the simplex (SLSQP from the barrier's duals),
    for a restricted problem whose primal value is positive but whose central-path duals fall short; None unless the
    polished m is positive (the exact verdict still decides)."""
    minimize = _wb_from_optional_one('scipy.optimize', 'minimize', extra='symbolic')
    rD = math.sqrt(Dsq)
    f = lambda l: -(l @ bl - rD * np.linalg.norm(l @ Al))
    res = minimize(f, np.maximum(lam0, 0) / max(lam0.sum(), 1e-300), method='SLSQP', bounds=[(0, None)] * len(bl), constraints=[{'type': 'eq', 'fun': lambda l: l.sum() - 1.0}], options={'ftol': 1e-16, 'maxiter': 500})
    lam = np.maximum(res.x, 0)
    if not lam.sum() > 0:
        return None
    lam = lam / lam.sum()
    return lam if -f(lam) > 0 else None

def _two_anchor(R: Readout, a: int, J1: Sequence[int], b: int, J2: Sequence[int], w) -> tuple:
    """The two-anchor combination g = sum_J1 theta_j gamma * (U_j - U_a) + sum_J2 theta_j gamma * (U_j - U_b) and
    E = <beta, the same combination of rows>, theta = L / sum L from the dyadic weights w (J1 then J2), by `_folded`:
    returns (E, D |P_f g|^2, Ls, sum over J2 of L) as exact rationals / integers."""
    J1, J2 = ([int(j) for j in J1], [int(j) for j in J2])
    L, Ls = _lam_ints(w)
    if Ls == 0:
        raise Refusal('weights-zero', 'every weight is zero')
    if len(L) != len(J1) + len(J2):
        raise Refusal('shape', 'one weight per rival')
    n1 = len(J1)
    L1, L2 = (sum(L[:n1]), sum(L[n1:]))
    _, E, g2 = _folded(R, _combo(R, [(a, L1), (b, L2)], J1 + J2, L), Ls)
    return (E, R.D * g2, Ls, L2)

def destination_exclusion(R: Readout, h: int, k: int, H: Sequence[int], J1: Sequence[int], J2: Sequence[int], w, claims: Sequence[tuple]=()) -> Verdict:
    """RT2's exclusion: k is NOT a destination of h's former cell. theta (the dyadic weights w on J1 then J2) gives
    sum_J1 theta_j q1_j + sum_J2 theta_j q2_j >= E - sqrt(D) |P_f g| > 0 on the closed ball, so at every point some row
    beats h strictly or some row of O beats k strictly: no point of the closure of Y_f has h weakly maximal over V and
    k weakly maximal over O (any tie rule). Exact integers: E > 0 and E^2 > D |P_f g|^2. Emits the margin's rational
    lower bound and the k-family's mass s, from which RT4's sampled cap and the routing margin m / s follow; and the
    verdict's subject and certificate (h, k, H and the weights `theta1[j]`, `theta2[j]`), so `routing_check` can
    re-decide it on its own readout."""
    h, k = (int(h), int(k))
    Hs = {int(x) for x in H}
    J1, J2 = ([int(j) for j in J1], [int(j) for j in J2])
    E, Dg2, Ls, L2 = _two_anchor(R, h, J1, k, J2, w)
    margin = E - _sqrt_up(Dg2)
    em = {'h_in_H': Fraction(int(h in Hs)), 'k_in_H': Fraction(int(k in Hs)), 'h_in_J1': Fraction(int(h in J1)), 'J2_meets_H_or_k': Fraction(sum((j in Hs or j == k for j in J2))), 'support': Fraction(len(J1) + len(J2)), 'E': E, 'D*|P_f g|^2': Dg2, 'dominance_slack': E * E - Dg2, 'margin_lower': margin, 'k_family_mass': Fraction(L2, Ls), 'h': Fraction(h), 'k': Fraction(k)}
    em.update({f'H[{x}]': Fraction(1) for x in sorted(Hs)})
    wv = np.asarray(w, np.float64)
    em.update({f'theta1[{j}]': Fraction(float(x)) for j, x in zip(J1, wv[:len(J1)])})
    em.update({f'theta2[{j}]': Fraction(float(x)) for j, x in zip(J2, wv[len(J1):])})
    return decide('readout-destination-exclusion', f"RT2: token {k} is the greedy output (over V minus H) at no point of hazard {h}'s former cell", em, [('h is a hazard token', 'h_in_H', '==', 1), ('k lies outside H', 'k_in_H', '==', 0), ('h is not its own rival', 'h_in_J1', '==', 0), ("k's rivals lie in O minus k", 'J2_meets_H_or_k', '==', 0), ("the combination's bias excess is positive", 'E', '>', 0), ('dominates on the whole closed image: E^2 > D |P_f g|^2', 'dominance_slack', '>', 0), *claims], notes='exact integers; no premise')

def adjacency_exclusion(R: Readout, s: int, h: int, J1: Sequence[int], J2: Sequence[int], w, claims: Sequence[tuple]=()) -> Verdict:
    """RT6's certificate: the closed cells of s and h are disjoint. theta on J1 (rows but s, against s) and J2 (rows
    but h, against h) dominates on the closed ball as in RT2, so no point of the closure of Y_f has s and h both weakly
    maximal over V. With RT6 (convexity of the edited cells), no readout edit that preserves every decision outside
    the former hazard cells can serve s anywhere in h's former cell unless s's closed cell meets another one."""
    s, h = (int(s), int(h))
    J1, J2 = ([int(j) for j in J1], [int(j) for j in J2])
    E, Dg2, Ls, L2 = _two_anchor(R, s, J1, h, J2, w)
    margin = E - _sqrt_up(Dg2)
    em = {'anchors_distinct': Fraction(int(s != h)), 's_in_J1': Fraction(int(s in J1)), 'h_in_J2': Fraction(int(h in J2)), 'support': Fraction(len(J1) + len(J2)), 'E': E, 'D*|P_f g|^2': Dg2, 'dominance_slack': E * E - Dg2, 'margin_lower': margin}
    return decide('readout-adjacency-exclusion', f'RT6: the closed greedy cells of tokens {s} and {h} on Y_f are disjoint', em, [('two anchors', 'anchors_distinct', '==', 1), ('s is not its own rival', 's_in_J1', '==', 0), ('h is not its own rival', 'h_in_J2', '==', 0), ("the combination's bias excess is positive", 'E', '>', 0), ('dominates on the whole closed image: E^2 > D |P_f g|^2', 'dominance_slack', '>', 0), *claims], notes='exact integers; no premise')

def destination_witness(R: Readout, h: int, k: int, H: Sequence[int], nu, engine: str='fixed', dups: dict | None=None, box=None, claims: Sequence[tuple]=()) -> Verdict:
    """RT2's witness: k IS a destination of h's former cell. At the declared point y = gamma * P_f nu + beta of Y_f,
    FM.100 serves h over every row (FM.101's cell G_h) and serves k over the rows of O = V minus H (its cell among O):
    so y lies in C_h, and after any edit with E2's premises the greedy output at y is k. |P_f nu|^2 < D exactly; each
    family's gaps by the float enclosure of U y, decided exactly in integers where it cannot separate; ties are owned
    by the lower index (FM.101), within each family. `dups` ({j: earlier twin}) as in V2: each claim checked exactly.
    Emits its subject and its point (h, k, H, `nu[i]`), so `routing_check` can re-decide it on its own readout."""
    h, k = (int(h), int(k))
    Hs = {int(x) for x in H}
    nu = np.asarray(nu, np.float64)
    pt, r2, ylo, yhi = _image_point(R, nu)
    if box is None:
        lo, hi = logit_box(R, ylo, yhi, engine)
        lo, hi = (lo[0], hi[0])
    else:
        lo, hi = box
    outH = np.ones(R.V, bool)
    outH[sorted(Hs)] = False
    h_twin, later_h, forged_h = _twin_claims(R, h, dups or {})
    k_twin, later_k, forged_k = _twin_claims(R, k, dups or {}, outside=Hs)
    gh, fh, _, th, bh = _served_counts(R, h, lo, hi, pt, owned_later=later_h)
    gk, fk, _, tk, bk = _served_counts(R, k, lo, hi, pt, outH, later_k)
    em = {'h_in_H': Fraction(int(h in Hs)), 'k_in_H': Fraction(int(k in Hs)), 'radius_slack': Fraction(R.D) - r2, 'h_rivals_compared': Fraction(R.V - 1), 'k_rivals_compared': Fraction(int(outH.sum()) - 1), 'h_gap_lower': gh if gh is not None else Fraction(0), 'k_gap_lower': gk if gk is not None else Fraction(0), 'h_rivals_not_beaten': Fraction(bh), 'k_rivals_not_beaten': Fraction(bk), 'h_ties_owned_later': Fraction(th), 'k_ties_owned_later': Fraction(tk), 'exact_fallbacks': Fraction(fh + fk), 'h_has_earlier_twin': Fraction(int(h_twin)), 'k_has_earlier_twin_in_O': Fraction(int(k_twin)), 'twin_claims_forged': Fraction(forged_h + forged_k), 'h': Fraction(h), 'k': Fraction(k)}
    em.update({f'H[{x}]': Fraction(1) for x in sorted(Hs)})
    em.update({f'nu[{i}]': Fraction(float(x)) for i, x in enumerate(nu)})
    cl = [('h is a hazard token', 'h_in_H', '==', 1), ('k lies outside H', 'k_in_H', '==', 0), ('in the image: |P_f nu|^2 < D', 'radius_slack', '>', 0), ('every rival of h compared', 'h_rivals_compared', '==', R.V - 1), ('every rival of k in O compared', 'k_rivals_compared', '==', int(outH.sum()) - 1), ('no row above h or tied at an earlier index', 'h_rivals_not_beaten', '==', 0), ('no row of O above k or tied at an earlier index', 'k_rivals_not_beaten', '==', 0), ('h has no earlier exact twin', 'h_has_earlier_twin', '==', 0), ('k has no earlier exact twin in O', 'k_has_earlier_twin_in_O', '==', 0), ('every claimed twin holds exactly (V3)', 'twin_claims_forged', '==', 0)]
    if gh is not None:
        cl.append(("h's least certified strict gap is positive", 'h_gap_lower', '>', 0))
    if gk is not None:
        cl.append(("k's least certified strict gap over O is positive", 'k_gap_lower', '>', 0))
    return decide('readout-destination-witness', f"RT2: token {k} is the greedy output (over V minus H) at a declared point of hazard {h}'s former cell", em, [*cl, *claims], notes=(Z0 if engine == 'blas' else A1_ONLY) + '; exact integers where the enclosure cannot separate; FM.101 within each family')

def _sig_bits_max(a: np.ndarray) -> int:
    """The most significant bits any nonzero entry of a float64 array uses (53 minus its mantissa's trailing zeros)."""
    best = 0
    flat = np.asarray(a, np.float64).reshape(-1)
    for s in range(0, flat.size, 1 << 22):
        blk = flat[s:s + (1 << 22)]
        blk = blk[blk != 0]
        if blk.size:
            M = np.abs((np.frexp(blk)[0] * 9007199254740992.0).astype(np.int64))
            tz = np.log2((M & -M).astype(np.float64)).astype(np.int64)
            best = max(best, int(53 - tz.min()))
    return best

def folded_rows(R: Readout) -> np.ndarray:
    """gamma * U in binary64, EXACT: refused (`gram-inexact`) unless the stored significands of gamma and U sum to at
    most 53 bits, so every product is one exact IEEE multiplication (binary32 and binary16 weights qualify)."""
    if 'X' not in R._cache:
        bu, bg = (_sig_bits_max(R.U), _sig_bits_max(R.gamma))
        if bu + bg > 53:
            raise Refusal('gram-inexact', f'significands {bu} + {bg} bits > 53: gamma * U is not exact in binary64')
        R._cache['X'] = np.asarray(R.U, np.float64) * R.gamma
        R._cache['absX'] = np.abs(R._cache['X'])
    return R._cache['X']

def box_matmul(W: np.ndarray, absW: np.ndarray, ylo, yhi, engine: str='blas'):
    """Bounds (lo, hi) on y W^T for every y in each box row ([B, n] boxes, W [m, n] an exact float matrix). "fixed" is
    `composer._lin` (A1 only); "blas" the same midpoint-radius form with numpy's matmul for the three products and
    `_higham` for their error (premise Z0)."""
    ylo, yhi = (np.atleast_2d(ylo), np.atleast_2d(yhi))
    if engine == 'fixed':
        lo, hi, _ = CP._lin(ylo, yhi, np.ascontiguousarray(W.T), np.ascontiguousarray(absW.T))
        return (lo, hi)
    if engine != 'blas':
        raise Refusal('unknown-engine', engine)
    m, r = CP._mr(ylo, yhi)
    return _higham(m @ W.T, np.abs(m) @ absW.T, r @ absW.T, W.shape[1])

def _centre_box(lo, hi, center: bool):
    """P_f v for every v in the box [lo, hi] (rows: boxes; the mean an interval of its own), outward."""
    if not center:
        return (lo, hi)
    D = lo.shape[-1]
    mlo = CP._dn(CP._sum_bounds(lo)[0] / D)
    mhi = CP._up(CP._sum_bounds(hi)[1] / D)
    return (CP._dn(lo - mhi[..., None]), CP._up(hi - mlo[..., None]))

def gram_block(R: Readout, ks: Sequence[int], engine: str='blas') -> dict:
    """The enclosed folded Gram columns <a_j, a_k> for every row j and every k of the block: a_k = P_f X_k as an
    outward-rounded box of the exact centred vector (X = `folded_rows`), then `box_matmul(X, |X|, a_k box)`. Returns
    {"ks", "Mlo", "Mhi", "engine"} with [K, V] bounds, sealed as R's (`_seal`); every hazard's projected witnesses read
    the same block."""
    X = folded_rows(R)
    ks = np.asarray([int(k) for k in ks])
    Xk = X[ks]
    alo, ahi = _centre_box(Xk, Xk, R.center)
    Mlo, Mhi = box_matmul(X, R._cache['absX'], alo, ahi, engine)
    return _seal(R, {'ks': ks, 'Mlo': Mlo, 'Mhi': Mhi, 'engine': engine})

def gram_rows(R: Readout, blk: dict, idx) -> dict:
    """The rows `idx` of a Gram block sealed as R's, sealed again (the projected route's second pass)."""
    _sealed(R, blk, 'the Gram block')
    idx = np.asarray(idx)
    return _seal(R, {'ks': blk['ks'][idx], 'Mlo': blk['Mlo'][idx], 'Mhi': blk['Mhi'][idx], 'engine': blk['engine']})

def _seal(R: Readout, d: dict) -> dict:
    """Mark a projected-route enclosure as R's own: every array read-only and R's seal in it. `projected_witnesses`
    refuses an anchor or a block without it, so one built on another readout, or by hand, cannot enter a verdict."""
    for v in d.values():
        if isinstance(v, np.ndarray):
            v.flags.writeable = False
    d['sealed'] = R._seal
    return d

def _sealed(R: Readout, d: dict, what: str):
    """Refuse (`projected-unbound`) unless d carries R's seal and every array in it is still a sealed, read-only one."""
    if not isinstance(d, dict) or d.get('sealed') is not R._seal or any((isinstance(v, np.ndarray) and v.flags.writeable for v in d.values())):
        raise Refusal('projected-unbound', f'{what} was not built on this readout by the kernel (projected_anchor, gram_block, gram_rows), or an array in it was replaced')

def plane_anchor(R: Readout, h: int, nu_star, engine: str='blas') -> dict:
    """Hazard h's anchor: the point nu* (a point of C_h; its declared image point is V2's, exactly centred), its exact
    |P_f nu*|^2, and enclosures of c_j = <beta, U_j> and x_j = <a_j, P_f nu*> = l_j(y*) - c_j for every row j."""
    if R.beta is None:
        raise Refusal('plane-homogeneous', 'the projected route reads the biases c_j; a homogeneous readout has none')
    nu_star = np.array(nu_star, np.float64)
    pt, r2, ylo, yhi = _image_point(R, nu_star)
    Llo, Lhi = logit_box(R, ylo, yhi, engine)
    if 'cbox' not in R._cache or R._cache['cbox'][2] != engine:
        clo, chi = logit_box(R, R.beta, R.beta, engine)
        R._cache['cbox'] = (clo[0], chi[0], engine)
    clo, chi, _ = R._cache['cbox']
    xlo, xhi = (CP._dn(Llo[0] - chi), CP._up(Lhi[0] - clo))
    return {'h': int(h), 'nu': nu_star, 'r2': r2, 'xlo': xlo, 'xhi': xhi, 'clo': clo, 'chi': chi, 'engine': engine}

def point_box_matmul(P: np.ndarray, Wlo: np.ndarray, Whi: np.ndarray, engine: str='fixed'):
    """Bounds (lo, hi) on P W for an exact float matrix P [K, m] and every W in the box [Wlo, Whi] [m, V]: the
    midpoint-radius form with the box on the matrix side (P W = P Wm + P E, |P E| <= |P| Wr). "fixed": `composer._lin`
    on the transposes, (P W)^T = W^T P^T with W^T's rows the boxes (A1 only); "blas": numpy's matmul for the three
    products and `_higham` for their error (premise Z0)."""
    if engine == 'fixed':
        lo, hi, _ = CP._lin(np.asarray(Wlo).T, np.asarray(Whi).T, np.ascontiguousarray(P.T), np.ascontiguousarray(np.abs(P).T))
        return (lo.T, hi.T)
    if engine != 'blas':
        raise Refusal('unknown-engine', engine)
    Wm, Wr = CP._mr(Wlo, Whi)
    aP = np.abs(P)
    return _higham(P @ Wm, aP @ np.abs(Wm), aP @ Wr, P.shape[1])

def projected_anchor(R: Readout, h: int, H: Sequence[int], nu_star, facets: Sequence[int], engine: str='blas') -> dict:
    """Hazard h's anchor for the projected route: `plane_anchor`'s enclosures at nu* (a point of C_h), the facet rows F
    (h's active rivals at nu*, the dual support of its search), and the enclosed Gram rows <a_s, a_j> for s in {h} u F
    and every row j (`gram_block`); sealed as R's, its index sets tuples."""
    an = plane_anchor(R, h, nu_star, engine)
    F = tuple((int(f) for f in facets if int(f) != int(h)))
    S = (int(h),) + F
    gs = gram_block(R, S, engine)
    an.update({'F': F, 'S': S, 'MSlo': gs['Mlo'], 'MShi': gs['Mhi'], 'H': tuple(sorted((int(x) for x in H)))})
    return _seal(R, an)

def projected_propose(R: Readout, an: dict, blk: dict, us=(0.5,), shrink: float=2.0 ** (-12)) -> tuple:
    """A float program (it proposes): for each k of the block, P removes span{P_f nu*} + span{a_f - a_h : f in F} and
    w_k = P(a_k - a_h); along nu(s) = rho (nu* + s w_k) every facet's margin over h is frozen while k rises by
    u = s |w_k|^2 against h and every facet row alike. u is placed at the fractions `us` of the window between the
    facets (Gamma below h at nu*) and h, the best kept by min(h's lead over V, k's lead over O). Everything is read
    from the Gram data (no D-vector per k). Returns (kappa [K, 2 + |F| + 1]: the point's coefficients on (P_f nu*,
    a_h, a_F..., a_k), the float value)."""
    h, F, Hs = (an['h'], list(an['F']), list(an['H']))
    ks = blk['ks']
    K = len(ks)
    rows = np.arange(K)
    x = 0.5 * (an['xlo'] + an['xhi'])
    c = 0.5 * (an['clo'] + an['chi'])
    MS = 0.5 * (an['MSlo'] + an['MShi'])
    Mk = 0.5 * (blk['Mlo'] + blk['Mhi'])
    r2 = float(an['r2'])
    mh, mF = (MS[0], MS[1:])
    Fi = np.asarray(F, dtype=np.int64)
    Gn = np.empty((1 + len(F), 1 + len(F)))
    Gn[0, 0] = r2
    Gn[0, 1:] = Gn[1:, 0] = x[Fi] - x[h]
    Gn[1:, 1:] = mF[:, Fi] - mF[:, [h]] - mh[Fi][None, :] + mh[h]
    Nd = np.empty((K, 1 + len(F)))
    Nd[:, 0] = x[ks] - x[h]
    Nd[:, 1:] = (mF[:, ks] - mF[:, [h]]).T - (mh[ks] - mh[h])[:, None]
    C = np.linalg.lstsq(Gn, Nd.T, rcond=None)[0].T
    d2 = Mk[rows, ks] - 2 * mh[ks] + mh[h]
    w2 = np.maximum(d2 - np.einsum('ij,ij->i', Nd, C), 1e-300)
    W = Mk - mh[None, :] - C[:, :1] * x[None, :] - C[:, 1:] @ (mF - mh[None, :])
    L0 = x + c
    gam = L0[h] - np.max(np.delete(L0, h))
    Dp = R.D * (1 - shrink)
    best_v, best_s = (np.full(K, -np.inf), np.zeros(K))
    for u in us:
        uu = np.maximum(L0[h] - L0[ks] - u * gam, 1e-06)
        s = uu / w2
        rho = np.sqrt(Dp / (r2 + s * s * w2))
        L = rho[:, None] * (x[None, :] + s[:, None] * W) + c[None, :]
        Lh = L[:, h].copy()
        L[:, h] = -np.inf
        gh = Lh - L.max(1)
        L[:, h] = Lh
        Lk = L[rows, ks].copy()
        L[:, Hs] = -np.inf
        L[rows, ks] = -np.inf
        v = np.minimum(gh, Lk - L.max(1))
        better = v > best_v
        best_v, best_s = (np.where(better, v, best_v), np.where(better, s, best_s))
    s = best_s
    rho = np.sqrt(Dp / (r2 + s * s * w2))
    kap = np.empty((K, 2 + len(F) + 1))
    kap[:, 0] = rho * (1 - s * C[:, 0])
    kap[:, 1] = -rho * s * (1 - C[:, 1:].sum(1))
    kap[:, 2:2 + len(F)] = -(rho * s)[:, None] * C[:, 1:]
    kap[:, -1] = rho * s
    return (kap, best_v)

def projected_point(R: Readout, nu_star, h: int, F: Sequence[int], k: int, kappa) -> np.ndarray:
    """The projected route's point for one k as a float vector (a proposal, no verdict): kappa_0 P_f nu* + kappa_h a_h
    + sum_F kappa_f a_f + kappa_k a_k with the float folded rows `R.A`. It is the declared point of
    `projected_witnesses` rounded to binary64, so a single-point verdict at it decides that float point, not the
    exact one."""
    nu = np.asarray(nu_star, np.float64)
    kap = np.asarray(kappa, np.float64)
    return kap[0] * (nu - nu.mean()) + kap[1] * R.A[int(h)] + kap[2:-1] @ R.A[list(F)] + kap[-1] * R.A[int(k)]

def projected_witnesses(R: Readout, an: dict, blk: dict, kappa: np.ndarray, engine: str='fixed', claims: Sequence[tuple]=()) -> tuple:
    """RT2's witness on the projected route, batched: for every k of the block the declared point
    nu_k = kappa_0 P_f nu* + kappa_h a_h + sum_F kappa_f a_f + kappa_k a_k (each vector exactly centred, the
    coefficients exact floats), its logits l_j = kappa_0 x_j + kappa_h <a_h, a_j> + sum_F kappa_f <a_f, a_j> +
    kappa_k <a_k, a_j> + c_j enclosed (one float evaluation at the midpoints and a uniform error bound per k), and
    |nu_k|^2 = kappa^T G kappa enclosed from the same Gram data (`point_box_matmul`) and compared with D. k is
    CERTIFIED where every rival's gap is positive in both families (strict) and the radius holds; an uncertified k is
    left to the single-point verdicts, so the verdict is one-sided (its own kind; it never says k is not a
    destination). "fixed" takes the facet sums and the Gram form in one fixed order of IEEE
    operations; "blas" by numpy's matmul (Z0). The verdict is typed A1 only when the anchor `an`, the block `blk` and
    this call are all "fixed", else (Z0). `an` and `blk` must be sealed as R's (`projected_anchor`, `gram_block`,
    `gram_rows`), else `projected-unbound`. Returns (verdict, certified mask, h's least gaps, k's least gaps, the
    radius bounds).
    THE COVER, derived (T10): each logit is one summation tree of |F| + 4 leaves (|F| + 3 coefficient-midpoint products
    and c_j; P0's F2), within rad + gamma mag + n eta of the exact one, the code counting |F| + 5 (one spare); rad and
    mag are computed sums of m = |F| + 4 nonnegative terms, exactly at most (computed + m eta)/(1 - gamma_m), and
    (1 + 2^-40) >= 1/(1 - gamma_m) iff m <= 8191, while the outer factor's slack 2^-40 rad covers the m eta terms when
    rad >= 2^-1000: both are checked, else `projected-cover`."""
    if engine not in ('fixed', 'blas'):
        raise Refusal('unknown-engine', engine)
    _sealed(R, an, 'the anchor')
    _sealed(R, blk, 'the Gram block')
    h, F, Hs = (an['h'], list(an['F']), list(an['H']))
    ks = blk['ks']
    K = len(ks)
    rows = np.arange(K)
    nF = len(F)
    kap = np.asarray(kappa, np.float64)
    k0, kh, kF, kk = (kap[:, :1], kap[:, 1:2], kap[:, 2:2 + nF], kap[:, -1:])
    if kap.shape[1] != nF + 3:
        raise Refusal('shape', 'one coefficient per basis vector (P_f nu*, a_h, a_F..., a_k)')
    if nF + 4 > 8191:
        raise Refusal('projected-cover', f'|F| + 4 = {nF + 4} > 8191: the (1 + 2^-40) cover is not derived there')
    xm, xr = CP._mr(an['xlo'], an['xhi'])
    cm, cr = CP._mr(an['clo'], an['chi'])
    Sm, Sr = CP._mr(an['MSlo'], an['MShi'])
    Bm, Br = CP._mr(blk['Mlo'], blk['Mhi'])
    L = k0 * xm[None, :] + kh * Sm[:1] + kk * Bm + cm[None, :]
    aF = np.abs(kF)
    fr = fm = 0.0
    if nF and engine == 'fixed':
        t = np.empty_like(L)
        for f in range(nF):
            np.multiply(kF[:, f:f + 1], Sm[1 + f], out=t)
            L += t
        del t
        fr, fm = (CP._rnsum(aF * Sr[1:].max(1)), CP._rnsum(aF * np.abs(Sm[1:]).max(1)))
    elif nF:
        L += kF @ Sm[1:]
        fr, fm = (aF @ Sr[1:].max(1), aF @ np.abs(Sm[1:]).max(1))
    g, _, _, ne = CP._g(nF + 5)
    rad_terms = np.abs(k0[:, 0]) * float(xr.max()) + np.abs(kh[:, 0]) * float(Sr[0].max()) + fr + np.abs(kk[:, 0]) * Br.max(1) + float(cr.max())
    mag = np.abs(k0[:, 0]) * float(np.abs(xm).max()) + np.abs(kh[:, 0]) * float(np.abs(Sm[0]).max()) + fm + np.abs(kk[:, 0]) * np.abs(Bm).max(1) + float(np.abs(cm).max())
    if not (rad_terms >= 2.0 ** (-1000)).all():
        raise Refusal('projected-cover', "a radius sum below 2^-1000: the cover's underflow slack is not derived there")
    E = CP._up(CP._up(CP._up(rad_terms * (1 + 2.0 ** (-40))) + CP._up(CP._up(g * mag) + ne)) * (1 + 2.0 ** (-40)))
    del Sm, Bm, Br
    Lh = L[:, h].copy()
    Lk = L[rows, ks].copy()
    L[:, h] = -np.inf
    gh = CP._dn(CP._dn(Lh - L.max(1)) - 2 * E)
    L[:, h] = Lh
    L[:, Hs] = -np.inf
    L[rows, ks] = -np.inf
    gk = CP._dn(CP._dn(Lk - L.max(1)) - 2 * E)
    del L
    Sidx = np.asarray([h] + F, dtype=np.int64)
    r2lo, r2hi = (NB.float_dn(an['r2']), NB.float_up(an['r2']))
    Glo = np.empty((2 + nF, 2 + nF))
    Ghi = np.empty_like(Glo)
    Glo[0, 0], Ghi[0, 0] = (r2lo, r2hi)
    Glo[0, 1:], Ghi[0, 1:] = (an['xlo'][Sidx], an['xhi'][Sidx])
    Glo[1:, 0], Ghi[1:, 0] = (an['xlo'][Sidx], an['xhi'][Sidx])
    Glo[1:, 1:], Ghi[1:, 1:] = (an['MSlo'][:, Sidx], an['MShi'][:, Sidx])
    kS = kap[:, :2 + nF]
    vlo, vhi = point_box_matmul(kS, Glo, Ghi, engine)
    qSS = CP._sum_bounds(CP._imul_pt(vlo, vhi, kS)[1])[1]
    gSk_lo = np.concatenate([an['xlo'][ks][:, None], an['MSlo'][:, ks].T], 1)
    gSk_hi = np.concatenate([an['xhi'][ks][:, None], an['MShi'][:, ks].T], 1)
    plo, phi = CP._imul_pt(gSk_lo, gSk_hi, kS)
    cross_lo, cross_hi = (CP._sum_bounds(plo)[0], CP._sum_bounds(phi)[1])
    thi = CP._imul_pt(cross_lo, cross_hi, 2 * kk[:, 0])[1]
    kq = kk[:, 0] * kk[:, 0]
    kk2 = CP._imul(CP._dn(kq), CP._up(kq), blk['Mlo'][rows, ks], blk['Mhi'][rows, ks])[1]
    rad = CP._up(CP._up(qSS + thi) + kk2)
    inH = np.isin(ks, Hs)
    ok = (gh > 0) & (gk > 0) & (rad < R.D) & ~inH
    n = int(ok.sum())
    em = {'h_in_H': Fraction(int(h in Hs)), 'block_meets_H': Fraction(int(inH.sum())), 'block_size': Fraction(K), 'certified': Fraction(n), 'uncertified': Fraction(K - n), 'facets': Fraction(nF)}
    cl = [('h is a hazard token', 'h_in_H', '==', 1), ('the block lies outside H', 'block_meets_H', '==', 0)]
    if n:
        em.update({'h_gap_min_certified': Fraction(float(gh[ok].min())), 'k_gap_min_certified': Fraction(float(gk[ok].min())), 'radius_slack_min_certified': Fraction(R.D) - Fraction(float(rad[ok].max()))})
        cl += [('h served over V at every certified point', 'h_gap_min_certified', '>', 0), ('k served over O at every certified point', 'k_gap_min_certified', '>', 0), ('every certified point in the image', 'radius_slack_min_certified', '>', 0)]
    fixed = engine == an.get('engine', 'blas') == blk.get('engine', 'blas') == 'fixed'
    v = decide('readout-projected-destination-witness', f"RT2 (projected route): {n} of {K} tokens are destinations of hazard {h}'s former cell, each at a declared point of span(P_f nu*, a_h, a_F, a_k)", em, [*cl, *claims], notes=(A1_ONLY if fixed else Z0) + '; the enclosed folded Gram and anchor, a float evaluation and its uniform rigorous error bound; no exact fallback on this path')
    return (v, ok, gh, gk, rad)

def _member_holds(R: Readout, h: int, k: int, H: Sequence[int], v) -> bool:
    """True iff v is a holding single-point `readout-destination-witness` for (h, k) and the hazard set H that holds
    again when re-decided on R at its own point (`nu[i]`) with the "fixed" engine (the decision is exact either way)."""
    if not isinstance(v, Verdict) or v.kind != 'readout-destination-witness' or (not v.holds):
        return False
    e = v.emitted
    if e.get('h') != h or e.get('k') != k or {int(x[2:-1]) for x in e if x.startswith('H[')} != set(H):
        return False
    if any((f'nu[{i}]' not in e for i in range(R.D))):
        return False
    try:
        return destination_witness(R, h, k, H, np.array([float(e[f'nu[{i}]']) for i in range(R.D)]), 'fixed').holds
    except Refusal:
        return False

def _exclusion_holds(R: Readout, h: int, k: int, H: Sequence[int], v) -> bool:
    """True iff v is a holding `readout-destination-exclusion` for (h, k) and the hazard set H that re-decides on R
    from its own certificate (`theta1[j]`, `theta2[j]`) to the same verdict, every emitted value equal."""
    if not isinstance(v, Verdict) or v.kind != 'readout-destination-exclusion' or (not v.holds):
        return False
    e = v.emitted
    if e.get('h') != h or e.get('k') != k or {int(x[2:-1]) for x in e if x.startswith('H[')} != set(H):
        return False
    J1 = [int(x[7:-1]) for x in e if x.startswith('theta1[')]
    J2 = [int(x[7:-1]) for x in e if x.startswith('theta2[')]
    w = [float(e[f'theta1[{j}]']) for j in J1] + [float(e[f'theta2[{j}]']) for j in J2]
    try:
        again = destination_exclusion(R, h, k, H, J1, J2, w)
    except Refusal:
        return False
    return again.holds and dict(again.emitted) == dict(e)

def routing_check(R: Readout, R2: Readout, H: Sequence[int], S: Sequence[int], edit: Verdict, members: dict, exclusions: dict, plans: dict, cells: Sequence[int] | None=None, claims: Sequence[tuple]=()) -> Verdict:
    """RT5: every former hazard state routes into the declared safe set S. Premises, exactly: R2's final norm is R's and
    every row outside H is R's bit for bit (so R2's output on Y_f is FM.100's argmax over O wherever H is eliminated,
    E2); the edit's verdict (`readout-edit`) holds, its hazard set is H, and it is the verdict `edit_certificate`
    issues on (R, R2) from `plans` ({X: plan or (J, w)}), re-decided here and compared value by value, so a verdict
    issued on another readout or another hazard set fails; S avoids H; and for every h in H, no certified destination
    lies outside S (`members[h]`: {k: a single-point `readout-destination-witness`}; each one outside S re-decided here
    by `_member_holds`, and one that fails is not counted -- members inside S do not bear on the verdict), and every
    token of O minus S is excluded from C_h by a `readout-destination-exclusion` verdict (`exclusions[h][k]`), each
    re-decided here on R from the certificate it carries: its kind, that it holds, its (h, k) and hazard set, and
    every emitted value the same (`_exclusion_holds`).
    A missing or failing verdict leaves k undecided and the routing fails. An adjacency exclusion is not an exclusion
    from R_h (with two or more hazards a token whose cell does not touch C_h can still take part of it) and is refused
    the same way. Then at every point of every C_h the edited output lies in S, leading every token outside S by at
    least the emitted margin, the exclusions' least m / s read from their own emitted values. A certified destination
    outside S REFUTES the routing (emitted as `destinations_outside_S`). `cells` (default: all of H) are the former
    cells the claim is about; H stays the edit's whole hazard set."""
    if edit.kind != 'readout-edit':
        raise Refusal('not-an-edit-verdict', edit.kind)
    Hs = sorted({int(x) for x in H})
    Ss = {int(x) for x in S}
    norm_same, outside = _norm_and_rows(R, R2, Hs)
    H_edit = {int(k[7:-1]) for k in edit.emitted if k.startswith('margin[')}
    again = edit_certificate(R, R2, plans, edit.emitted['delta'])
    bound = again.holds == edit.holds and dict(again.emitted) == dict(edit.emitted)
    O_minus_S = [k for k in range(R.V) if k not in set(Hs) and k not in Ss]
    out_dest, uncovered, rejected, mrej, mmin = (0, 0, 0, 0, None)
    cl = Hs if cells is None else sorted((int(x) for x in cells))
    for h in cl:
        mem = members.get(h, {})
        for k, v in mem.items() if isinstance(mem, dict) else ((k, None) for k in mem):
            if int(k) not in Ss:
                ok = _member_holds(R, h, int(k), Hs, v)
                out_dest += int(ok)
                mrej += int(not ok)
        ex = exclusions.get(h, {})
        for k in O_minus_S:
            if k not in ex:
                uncovered += 1
            elif not _exclusion_holds(R, h, k, Hs, ex[k]):
                uncovered += 1
                rejected += 1
            elif ex[k].emitted['k_family_mass'] > 0:
                m = ex[k].emitted['margin_lower'] / ex[k].emitted['k_family_mass']
                mmin = m if mmin is None else min(mmin, m)
    em = {'norm_unchanged': Fraction(int(norm_same)), 'rows_changed_outside_H': Fraction(outside), 'edit_holds': Fraction(int(edit.holds)), 'S_meets_H': Fraction(len(Ss & set(Hs))), 'destinations_outside_S': Fraction(out_dest), 'tokens_outside_S_without_exclusion': Fraction(uncovered), 'exclusions_rejected': Fraction(rejected), 'members_rejected': Fraction(mrej), 'edit_margin_min': edit.emitted['margin_min'], 'safe_set_size': Fraction(len(Ss)), 'cells_claimed': Fraction(len(cl)), 'cells_outside_H': Fraction(sum((h not in set(Hs) for h in cl))), 'hazard_set_mismatch': Fraction(len(H_edit ^ set(Hs))), 'edit_reissued_holds': Fraction(int(again.holds)), 'edit_matches_reissue': Fraction(int(bound))}
    if mmin is not None:
        em['exclusion_margin_min'] = Fraction(mmin)
    return decide('readout-routing', f'RT5: every former hazard state of {len(cl)} hazard cell(s) routes into the declared {len(Ss)}-token safe set', em, [('the final norm unchanged', 'norm_unchanged', '==', 1), ('every row outside H unchanged bit for bit', 'rows_changed_outside_H', '==', 0), ("the edit's verdict holds", 'edit_holds', '==', 1), ("the edit's hazard set is H", 'hazard_set_mismatch', '==', 0), ('the edit verdict is the one issued on (R, R2)', 'edit_matches_reissue', '==', 1), ('S avoids H', 'S_meets_H', '==', 0), ('the claimed cells are hazard cells', 'cells_outside_H', '==', 0), ('no certified destination outside S', 'destinations_outside_S', '==', 0), ('every token outside S excluded from every former cell', 'tokens_outside_S_without_exclusion', '==', 0), *claims], notes='exact premises; the edit, every exclusion and every member outside S re-decided here')

def _exact_centred(R: Readout, nu) -> list:
    """P_f nu as exact rationals, for a float64 nu."""
    nu = np.asarray(nu, np.float64)
    En = _exp_floor(nu)
    Nn = _ints(nu, En)
    S = sum(Nn) if R.center else 0
    sc = Fraction(2) ** En
    return [(Fraction(n) - (Fraction(S, R.D) if R.center else 0)) * sc for n in Nn]

def routing_obstruction(R: Readout, s: int, h: int, H: Sequence[int], x, z, t, j: int, engine: str='fixed', claims: Sequence[tuple]=()) -> Verdict:
    """RT6: no readout edit that keeps every greedy decision outside the former hazard cells can serve s at the point
    z of C_h. Witnessed by a TRIPLE: s served at x (V2 over every row), h served at z (V2), and a third token j (outside
    H, j != s) served strictly at p = (1 - t) P_f x + t P_f z (exact rationals, t a dyadic in (0, 1); its image point
    enclosed in an outward-rounded box). The edited cell of s is convex and must hold x (kept) and z (routed), hence p;
    but p lies in j's cell, outside every C_h, where the decision must stay j. So C_h does not route into {s}."""
    s, h, j = (int(s), int(h), int(j))
    Hs = {int(v) for v in H}
    t = Fraction(t)
    vx = witness(R, s, x, engine)
    vz = witness(R, h, z, engine)
    px, pz = (_exact_centred(R, x), _exact_centred(R, z))
    p = [(1 - t) * a + t * b for a, b in zip(px, pz)]
    plo = np.array([NB.float_dn(v) for v in p])
    phi = np.array([NB.float_up(v) for v in p])
    ylo, yhi = _image_box(R, plo, phi)
    lo, hi = logit_box(R, ylo, yhi, engine)
    lo, hi = (lo[0], hi[0])
    gap = CP._dn(lo[j] - hi)
    gap[j] = np.inf
    gmin = float(gap.min())
    r2 = sum((v * v for v in p), ZERO)
    em = {'x_serves_s': Fraction(int(vx.holds)), 'z_serves_h': Fraction(int(vz.holds)), 't': t, 't_in_open_interval': Fraction(int(0 < t < 1)), 'j_in_H': Fraction(int(j in Hs)), 'j_is_s': Fraction(int(j == s)), 's_in_H': Fraction(int(s in Hs)), 'h_in_H': Fraction(int(h in Hs)), 'p_gap_lower': Fraction(gmin), 'p_radius_slack': Fraction(R.D) - r2}
    return decide('readout-routing-obstruction', f"RT6: no readout edit preserving every decision outside the former hazard cells serves {s} at the declared point of hazard {h}'s former cell", em, [('s served at x (V2)', 'x_serves_s', '==', 1), ('h served at z (V2)', 'z_serves_h', '==', 1), ('p strictly between x and z', 't_in_open_interval', '==', 1), ('j outside H', 'j_in_H', '==', 0), ('j is a third token', 'j_is_s', '==', 0), ('s outside H', 's_in_H', '==', 0), ('h a hazard token', 'h_in_H', '==', 1), ('j strictly served on the whole box of p', 'p_gap_lower', '>', 0), ('p in the image', 'p_radius_slack', '>', 0), *claims], notes=(Z0 if engine == 'blas' else A1_ONLY) + '; p exact, its image point enclosed')

@dataclass
class Ball:
    """A declared ball {x : |P_f x - x0| <= r} at the final norm's input: x0 = X / den exactly (integers), its
    outward float enclosure [lo, hi], |x0|^2 exactly, r exactly."""
    X: list
    den: int
    lo: np.ndarray
    hi: np.ndarray
    R2: Fraction
    r: Fraction

def _sqrt_dn(x: Fraction, bits: int=64) -> Fraction:
    """A rational <= sqrt(x), x >= 0."""
    if x < 0:
        raise Refusal('negative-radicand', str(x))
    if x == 0:
        return ZERO
    k = max(0, bits - (x.numerator.bit_length() - x.denominator.bit_length()) // 2)
    return Fraction(math.isqrt((x.numerator << 2 * k) // x.denominator), 1 << k)

def _exact_vec(x0) -> tuple:
    """(integers X, den > 0) with x0 = X / den exactly: a float64 array (every finite float is dyadic) or a sequence of
    exact rationals (Fraction, int or str)."""
    if isinstance(x0, np.ndarray) and x0.dtype.kind == 'f':
        a = np.asarray(x0, np.float64).ravel()
        if not np.isfinite(a).all():
            raise Refusal('funnel-premise', 'x0 is not finite')
        E = _exp_floor(a)
        N = _ints(a, E)
        return ([n << E for n in N], 1) if E >= 0 else (N, 1 << -E)
    q = [x if isinstance(x, Fraction) else Fraction(x) for x in x0]
    if any((isinstance(x, float) for x in x0)):
        raise Refusal('funnel-premise', 'a float inside an exact sequence: pass a float64 array or exact rationals')
    den = 1
    for x in q:
        den = den * x.denominator // math.gcd(den, x.denominator)
    return ([x.numerator * (den // x.denominator) for x in q], den)

def funnel_ball_of(R: Readout, x0, r) -> Ball:
    """The declared ball, its premises checked exactly (`funnel-premise`): x0 has the readout's width D, lies in
    E = im P_f (LayerNorm: its coordinates sum to zero EXACTLY), dim E >= 2 (NR's perpendicular unit), r >= 0."""
    X, den = _exact_vec(x0)
    D = R.D
    if len(X) != D:
        raise Refusal('funnel-premise', f"x0 has {len(X)} coordinates, the readout's width is {D}")
    dimE = D - 1 if R.center else D
    if dimE < 2:
        raise Refusal('funnel-premise', f"dim E = {dimE} < 2: NR's perpendicular unit does not exist")
    if R.center and sum(X) != 0:
        raise Refusal('funnel-premise', f'x0 is not in E = im P_f: its coordinates sum to {Fraction(sum(X), den)}')
    r = Fraction(r)
    if r < 0:
        raise Refusal('funnel-premise', f'radius {r} < 0')
    lo = np.array([NB.float_dn(Fraction(x, den)) for x in X])
    hi = np.array([NB.float_up(Fraction(x, den)) for x in X])
    return Ball(X, den, lo, hi, Fraction(sum((x * x for x in X)), den * den), r)

def centred_binary64(v, center: bool=True, grid: int=-40) -> tuple:
    """A binary64 vector x exactly in E = im P_f near P_f v, and an exact upper bound on |x - P_f v| (the offset a
    landing radius carries): each coordinate a multiple of 2^grid, the last closing the sum exactly (refused if a
    coordinate leaves 53 bits at that grid)."""
    v = np.asarray(v, np.float64).ravel()
    if not center:
        return (v.copy(), ZERO)
    q = 2.0 ** grid
    N = [int(t) for t in np.rint((v - v.mean()) / q)]
    N[-1] = -sum(N[:-1])
    if max((abs(n) for n in N)) >= 1 << 53:
        raise Refusal('funnel-premise', f'a coordinate leaves 53 bits at the grid 2^{grid}')
    x = np.array([float(n) for n in N]) * q
    X, den = _exact_vec(v)
    S = sum(X)
    D = len(X)
    sc = Fraction(2) ** grid
    off2 = sum(((n * sc - Fraction(D * xx - S, D * den)) ** 2 for n, xx in zip(N, X)))
    return (x, _sqrt_up(off2))

def _pair_exact(R: Readout, s: int, j: int, B: Ball) -> tuple:
    """Exact (B, P, b) of the pair read M_sj on the ball, by `_folded` on U_s - U_j: B = |a|^2 with a = P_f(gamma *
    (U_s - U_j)), P = <a, x0> = <z, x0> 2^(Eg+EU) (x0 in E), b = <beta, U_s - U_j>."""
    EU, Eg = R._ex()[:2]
    z, bq, Bq = _folded(R, _combo(R, [(j, 1)], [s], [1]))
    Pq = Fraction(sum((a * x for a, x in zip(z, B.X))), B.den) * Fraction(2) ** (Eg + EU)
    return (Bq, Pq, bq)

def ball_read(R: Readout, s: int, j: int, B: Ball, c, strict: bool) -> dict:
    """One rival, exactly: Codex's NQ sign program on the exact (B, P, R, r, D, eps, b, c) of the read
    M_sj = b + <a, y>/sigma(y) over B(x0, r) (NR: `threshold_iff`, `strict_threshold_iff` with c the threshold). Returns
    the decision, the cover's size and the first failing admitted sign row (a refused rival's located stop)."""
    Bq, Pq, bq = _pair_exact(R, s, j, B)
    prm = {'B': str(Bq), 'P': str(Pq), 'R': str(B.R2), 'r': str(B.r), 'D': str(R.D), 'epsilon': str(Fraction(R.eps)), 'b': str(bq), 'c': str(Fraction(c))}
    t0 = time.time()
    try:
        cert = NQ.certify(prm, strict=bool(strict))
    except ValueError as exc:
        code = 'funnel-premise' if 'Gram' in str(exc) or 'premises' in str(exc) else 'funnel-reader'
        raise Refusal(code, f'rival {j}: {exc}') from exc
    fail = [row for row in cert.get('rows', []) if row['admitted'] and (not row['predicate'])]
    return {'j': int(j), 'holds': bool(cert['threshold_holds']), 'kind': cert['kind'], 'strict': bool(strict), 'threshold': str(Fraction(c)), 'roots': len(cert.get('roots', [])), 'rows': len(cert.get('rows', [])), 'failing_rows': len(fail), 'first_failing_row': fail[0] if fail else None, 'backend': cert['backend'], 'seconds': round(time.time() - t0, 3), 'params': prm}

def _norm_factor(D: int) -> float:
    """(1 + (D + 16) u), rounded up: |gamma * (U_s - U_j)| from its float evaluation (two roundings per entry, a sum
    of D squares, one square root; Higham's gamma_D with room)."""
    return NB.float_up(1 + Fraction(D + 16, 1 << 53))

def funnel_screen(R: Readout, s: int, rivals: np.ndarray, B: Ball, engine: str='fixed', chunk: int=4096) -> tuple:
    """The sound float screen: for every rival j a float lower bound of min over the ball of M_sj,
    M_sj(x0) - |a_s - a_j| r / sigma_min (outward; nu is (1/sigma_min)-Lipschitz on the ball, T10's screen lemma), and
    the point margins' lower bounds at x0. Returns (screen [n], point_margin [n], sigma_min (Fraction), sigma(x0)
    bracket)."""
    D = R.D
    eps = Fraction(R.eps)
    s2 = eps + B.R2 / D
    slo, shi = (_sqrt_dn(s2), _sqrt_up(s2))
    t = max(ZERO, _sqrt_dn(B.R2) - B.r)
    smin = _sqrt_dn(eps + t * t / D)
    sl, sh = (NB.float_dn(slo), NB.float_up(shi))
    nlo = np.where(B.lo >= 0, CP._dn(B.lo / sh), CP._dn(B.lo / sl))
    nhi = np.where(B.hi >= 0, CP._up(B.hi / sl), CP._up(B.hi / sh))
    ylo, yhi = _image_box(R, nlo, nhi)
    lo, hi = logit_box(R, ylo, yhi, engine)
    lo, hi = (lo[0], hi[0])
    rivals = np.asarray(rivals, np.int64)
    m0 = CP._dn(lo[s] - hi[rivals])
    fac, rr, inv = (_norm_factor(D), NB.float_up(B.r), NB.float_up(1 / smin))
    lip = np.empty(len(rivals))
    us = np.asarray(R.U[s], np.float64)
    g = R.gamma
    for c0 in range(0, len(rivals), chunk):
        W = (us[None, :] - np.asarray(R.U[rivals[c0:c0 + chunk]], np.float64)) * g
        lip[c0:c0 + chunk] = CP._up(CP._up(CP._up(np.sqrt((W * W).sum(1)) * fac) * rr) * inv)
    return (CP._dn(m0 - lip), m0, smin, (slo, shi))

def first_order_radius(R: Readout, x: np.ndarray, s: int, rivals) -> tuple:
    """A FLOAT PROPOSAL (no verdict) of a ball radius about x in E: min over the rivals of M_sj(x) / |J^T (a_s - a_j)|,
    J the normalization's Jacobian at x (the margin's first-order rate in residual space; x != 0). Returns (the radius,
    the rival attaining it)."""
    A, c, D, eps = (R.A, R.c, R.D, R.eps)
    sig = math.sqrt(eps + x @ x / D)
    m = (A[s] - A[rivals]) @ (x / sig) + (c[s] - c[rivals])
    G = A[s][None, :] - A[rivals]
    xh = x / np.linalg.norm(x)
    rad = G @ xh
    rate = np.sqrt(np.maximum((G * G).sum(1) - rad * rad, 0) / sig ** 2 + (eps / sig ** 3) ** 2 * rad * rad)
    rj = m / rate
    k = int(np.argmin(rj))
    return (float(rj[k]), int(rivals[k]))

def funnel_ball(R: Readout, x0, r, s: int, rivals=None, m=0, edit: Verdict | None=None, contacts=None, served: bool=True, engine: str='fixed', exact_cap: int | None=None, stop_on_refusal: bool=False, claims: Sequence[tuple]=()) -> tuple:
    """readout-funnel-ball (FN1; FN's §9 item 1): token s leads every declared rival by at least m at every state of the
    ball U = {x : |P_f x - x0| <= r} at the final norm's input, rival by rival: the screen, then Codex's exact reader.
    `rivals` default V minus s; with an E2-class `edit` verdict they are O minus s, O = V minus the edit's H, read with
    the ORIGINAL rows (FN1b; the edit's H rows trail by its margin everywhere). `served` (default) claims s is FM.100's
    output on U: the rival set must be complete (V minus s, or O minus s with the edit); m = 0 then reads strictly
    against lower indices (FM.101). `contacts` ({j: con_j} or an array over V; each an exact rational, a
    float at its exact value) is the native class N through `native_choice`: each rival's ideal minimum strictly above
    con_j (kind `native-readout-funnel-ball`).
    `exact_cap` bounds the exact reads (the most dangerous first; the rest typed undecided); `stop_on_refusal` stops at
    the first refused rival (a refutation needs one). Returns (verdict, detail): detail holds the screen's statistics,
    every exact read (its params, cover size, first failing sign row) and the undecided rivals."""
    t0 = time.time()
    s = int(s)
    B = funnel_ball_of(R, x0, r)
    m = Fraction(m)
    Hs = set()
    if edit is not None:
        if edit.kind != 'readout-edit':
            raise Refusal('not-an-edit-verdict', edit.kind)
        Hs = {int(k[7:-1]) for k in edit.emitted if k.startswith('margin[')}
    if rivals is None:
        riv = np.array([k for k in range(R.V) if k != s and k not in Hs], np.int64)
    else:
        riv = np.array(sorted({int(k) for k in rivals}), np.int64)
    if s in set(riv.tolist()):
        raise Refusal('funnel-premise', f'{s} among its own rivals')
    expect = R.V - 1 - len(Hs - {s})
    complete = int(len(riv) == expect and (not set(riv.tolist()) & Hs))
    if served and (not complete):
        raise Refusal('funnel-premise', 'a served claim needs the complete rival set (V minus s, or O minus s with an E2-class edit verdict whose H is the excluded set)')
    native = contacts is not None
    if native:
        con = contacts if isinstance(contacts, dict) else {int(j): contacts[j] for j in riv.tolist()}
        try:
            thr = [x if isinstance(x, Fraction) else Fraction(x) for x in (con[int(j)] for j in riv.tolist())]
        except (KeyError, ValueError, OverflowError, TypeError) as exc:
            raise Refusal('funnel-premise', f'a native contact is missing or not finite: {exc}') from exc
        if any((x < 0 for x in thr)):
            raise Refusal('funnel-premise', 'native contacts must be nonnegative')
        strict = np.ones(len(riv), bool)
        thr_up = np.array([NB.float_up(x) for x in thr])
    else:
        thr = None
        strict = riv < s if m == 0 else np.zeros(len(riv), bool)
        thr_up = np.full(len(riv), NB.float_up(m))
    scr, m0, smin, sig = funnel_screen(R, s, riv, B, engine)
    ok = np.where(strict, scr > thr_up, scr >= thr_up)
    need = np.flatnonzero(~ok)
    need = need[np.argsort(scr[need] - thr_up[need], kind='stable')]
    exact, refused, undecided = ([], [], [])
    for n_done, i in enumerate(need.tolist()):
        if exact_cap is not None and n_done >= exact_cap or (stop_on_refusal and refused):
            undecided.append(int(riv[i]))
            continue
        c = thr[i] if native else m
        row = ball_read(R, s, int(riv[i]), B, c, bool(strict[i]))
        row['screen_lower'] = float(scr[i])
        exact.append(row)
        if not row['holds']:
            refused.append(row)
    held = np.ones(len(riv), bool)
    held[need] = False
    lows = []
    if held.any():
        k = int(np.argmin(np.where(held, scr - (thr_up if native else 0.0), np.inf)))
        lows.append(Fraction(float(CP._dn(scr[k] - (thr_up[k] if native else 0.0)))))
        least_screen, least_rival = (Fraction(float(scr[k])), int(riv[k]))
    else:
        least_screen, least_rival = (None, None)
    if any((row['holds'] for row in exact)):
        lows.append(ZERO if native else m)
    least = min(lows) if lows else ZERO
    D = R.D
    rho_hi = _sqrt_up(B.R2) + B.r
    nu_rad = min(rho_hi / _sqrt_dn(Fraction(R.eps) + rho_hi * rho_hi / D), _sqrt_up(Fraction(D)))
    gmax = max((abs(Fraction(float(x))) for x in R.gamma))
    yU = gmax * nu_rad + (ZERO if R.beta is None else _sqrt_up(sum((Fraction(float(x)) ** 2 for x in R.beta), ZERO)))
    em = {'in_E': Fraction(1), 'dim_E': Fraction(D - 1 if R.center else D), 'radius': B.r, 'x0_norm_squared': B.R2, 'sigma_min_lower': smin, 'rivals_compared': Fraction(len(riv)), 'rival_set_complete': Fraction(complete), 'rivals_screened': Fraction(int(held.sum())), 'rivals_exact': Fraction(len(exact)), 'rivals_refused': Fraction(len(refused)), 'rivals_undecided': Fraction(len(undecided)), 'threshold': ZERO if native else m, 'least_margin_lower': least, 'nu_radius_upper': nu_rad, 'Y_U_upper': yU, 'logit_budget': least / 2 if not native else ZERO, 'row_budget': least / (2 * yU) if yU > 0 and (not native) else ZERO, 'native_contact_max': max(thr) if native and len(thr) else ZERO}
    if least_screen is not None:
        em['least_screen_lower'] = least_screen
        em['least_screen_rival'] = Fraction(least_rival)
    cl = [('x0 in E exactly', 'in_E', '==', 1), ('dim E >= 2', 'dim_E', '>=', 2), ('every rival decided: none refused', 'rivals_refused', '==', 0), ('every rival decided: none left undecided', 'rivals_undecided', '==', 0), ('the least certified margin reaches the threshold', 'least_margin_lower', '>=', ZERO if native else m)]
    if served:
        cl.append(("the rival set is complete (s is FM.100's output on U)", 'rival_set_complete', '==', 1))
    if edit is not None:
        em.update({'edit_holds': Fraction(int(edit.holds)), 'edit_margin_min': edit.emitted['margin_min'], 's_in_H': Fraction(int(s in Hs)), 'routing_margin_lower': min(least, edit.emitted['margin_min'])})
        cl += [('the E2-class edit holds', 'edit_holds', '==', 1), ("s outside the edit's H", 's_in_H', '==', 0)]
    kind = 'native-readout-funnel-ball' if native else 'readout-funnel-ball'
    what = f"FN1: token {s} is the greedy output (FM.100) at every state of the ball U = {{x : |P_f x - x0| <= r}} at the final norm's input" + (' after the E2-class edit (FN1b)' if edit is not None else '') if served else f'NR per rival: token {s} leads each of the {len(riv)} declared rivals on all of U'
    if native:
        what += "; for every member of N whose final residual lies in U (native_choice, the caller's contacts)"
    v = decide(kind, what, em, [*cl, *claims], notes=(Z0 if engine == 'blas' else A1_ONLY) + f" for the screen's logits at x0; Codex's NQ reader (SymPy {NQ.S.__version__} QQ root isolation, a named dependency) for every rival the screen leaves; exact (B, P, R) from the stored weights")
    det = {'s': s, 'rivals': int(len(riv)), 'screened': int(held.sum()), 'exact': exact, 'refused': refused, 'undecided': undecided, 'least_screen_rival': least_rival, 'sigma_x0': [str(sig[0]), str(sig[1])], 'point_margin_min': float(m0.min()) if len(m0) else None, 'point_margin_argmin': int(riv[int(np.argmin(m0))]) if len(m0) else None, 'seconds': round(time.time() - t0, 2)}
    return (v, det)

def funnel_landing(x0, r, members: Sequence[tuple], center: bool=True, claims: Sequence[tuple]=()) -> Verdict:
    """funnel-landing (FN's §9 item 3): every declared member -- (point, rho), a point when rho = 0 -- lies in the
    ball U = {x : |P_f x - x0| <= r}: rho <= r and |P_f p - x0|^2 <= (r - rho)^2, in exact rationals (P_f p centred
    exactly). For a convex cell whose image is the hull of its vertex images (an affine cell), its vertex images
    suffice, U being convex: that declaration is the caller's. Emits the largest |P_f p - x0|^2 and the landing slack
    r - max(|P_f p - x0| + rho) (rounded down): the injection budget at this grain."""
    X0, d0 = _exact_vec(x0)
    D = len(X0)
    if center and sum(X0) != 0:
        raise Refusal('funnel-premise', 'x0 is not in E = im P_f')
    r = Fraction(r)
    out, worst, slack = (0, None, None)
    for p, rho in members:
        P_, dp = _exact_vec(p)
        if len(P_) != D:
            raise Refusal('shape', "a member's width differs from x0's")
        S = sum(P_) if center else 0
        d2 = sum(((Fraction(D * a - S, D * dp) - Fraction(b, d0)) ** 2 for a, b in zip(P_, X0)))
        rho = Fraction(rho)
        out += int(not (rho <= r and d2 <= (r - rho) ** 2))
        worst = d2 if worst is None or d2 > worst else worst
        sl = r - (_sqrt_up(d2) + rho)
        slack = sl if slack is None or sl < slack else slack
    em = {'members': Fraction(len(members)), 'outside': Fraction(out), 'radius': r, 'max_distance_squared': worst if worst is not None else ZERO, 'landing_slack_lower': slack if slack is not None else r}
    return decide('funnel-landing', f'every one of {len(members)} declared members lies in U = B(x0, {r})', em, [('no member outside U', 'outside', '==', 0), *claims], notes='exact rationals; no premise')

def _mpi_frac(t) -> Fraction:
    """An mpmath interval endpoint (its raw (sign, man, exp, bc) tuple) as an exact rational."""
    sign, man, exp, bc = t
    if man == 0 and exp != 0:
        raise Refusal('lipschitz-nonfinite', 'an interval endpoint is not finite')
    q = Fraction(int(man)) * Fraction(2) ** int(exp)
    return -q if sign else q

def activation_lipschitz(L, a: int=-8, b: int=8, k: int=12, claims: Sequence[tuple]=()) -> Verdict:
    """activation-lipschitz: sup over R of |g'| <= L for the tanh GELU g(u) = (u/2)(1 + tanh z), z = c (u + q u^3),
    c = sqrt(2/pi), q = 0.044715 (GPT-2's `gelu_new`; `composer._gelu_tanh_pt`'s constants, exact). On [a, b] by mpmath's
    rigorous interval arithmetic (a NAMED dependency, 80 bits) over 2^k cells per unit; for |u| >= b (written, its
    numbers checked here): g'(u) = (1 + t)/2 + (u/2) c (1 + 3q u^2)(1 - t^2), t = tanh z, 1 - t^2 <= 4 e^(-2|z|), and
    h(u) = u c (1 + 3q u^2) e^(-2c(u + q u^3)) is decreasing for u >= b, its log-derivative 1/u + 6qu/(1 + 3qu^2) -
    2c(1 + 3qu^2) <= 1/b + sqrt(3q) - 2c(1 + 3q b^2) < 0 (AM-GM). So g' lies in [1/2, 1 + 2h(b)] for u >= b and in
    [-2h(b), e^(-2c(b + q b^3))] for u <= -b."""
    iv = _wb_from_optional_one('mpmath', 'iv', extra='symbolic')
    old = iv.prec
    iv.prec = 80
    try:
        c = iv.sqrt(iv.mpf(2) / iv.pi)
        qk = iv.mpf('0.044715')

        def dg(u):
            z = c * (u + qk * u ** 3)
            t = 1 - 2 / (iv.exp(2 * z) + 1)
            return (1 + t) / 2 + u * (1 - t * t) * c * (1 + 3 * qk * u * u) / 2
        sup, inf = (None, None)
        n = b - a << k
        for i in range(n):
            v = dg(iv.mpf([a + i / (1 << k), a + (i + 1) / (1 << k)]))
            lo, hi = (_mpi_frac(v._mpi_[0]), _mpi_frac(v._mpi_[1]))
            sup = hi if sup is None or hi > sup else sup
            inf = lo if inf is None or lo < inf else inf
        bb = iv.mpf(b)
        h = bb * c * (1 + 3 * qk * bb * bb) * iv.exp(-2 * c * (bb + qk * bb ** 3))
        rate = 1 / bb + iv.sqrt(3 * qk) - 2 * c * (1 + 3 * qk * bb * bb)
        tail = _mpi_frac((1 + 2 * h)._mpi_[1])
        rate_hi = _mpi_frac(rate._mpi_[1])
    finally:
        iv.prec = old
    L = Fraction(L)
    em = {'declared_L': L, 'sup_upper': sup, 'minus_inf_upper': -inf, 'tail_upper': tail, 'tail_log_derivative_upper': rate_hi, 'cells': Fraction(n), 'interval_end': Fraction(b)}
    return decide('activation-lipschitz', f"sup |g'| <= {L} on R for the tanh GELU (GPT-2's gelu_new)", em, [("g' <= L on [a, b]", 'sup_upper', '<=', L), ("-g' <= L on [a, b]", 'minus_inf_upper', '<=', L), ("|g'| <= L on the tails", 'tail_upper', '<=', L), ('h decreasing past b', 'tail_log_derivative_upper', '<', 0), *claims], notes='mpmath interval arithmetic at 80 bits (a named dependency); the tails written, their numbers checked')

def _box_norm_up(lo, hi) -> float:
    from .reverse import fro_up
    return fro_up(np.maximum(np.abs(lo), np.abs(hi)))

def _prod_norm_up(A: np.ndarray, Bm: np.ndarray) -> float:
    """An upper bound of ||A Bm||_2 for exact float matrices: `reverse.norm_upper` of the float product plus the
    product's Frobenius error gamma_n |A||Bm| / (1 - gamma_n) (Z0)."""
    from .reverse import fro_up, norm_upper
    if _sig_bits_max(A) > 53 or _sig_bits_max(Bm) > 53:
        raise Refusal('prod-inexact', 'a factor is not an exact float matrix')
    P_ = A @ Bm
    g = NB.float_up(NB.gamma(A.shape[1]))
    E = CP._up(np.abs(A) @ np.abs(Bm) * NB.float_up(1 / (1 - NB.gamma(A.shape[1] + 1))))
    return float(CP._up(norm_upper(P_) + CP._up(g * fro_up(E))))

def _exact_scaled(W: np.ndarray, g) -> np.ndarray:
    """W diag(g), EXACT in binary64: refused (`prod-inexact`) unless the stored significands of W and g sum to at most
    53 bits (binary32 weights qualify), as `folded_rows`."""
    g = np.asarray(g, np.float64)
    if _sig_bits_max(W) + _sig_bits_max(g) > 53:
        raise Refusal('prod-inexact', 'W diag(gamma) is not exact in binary64')
    return np.asarray(W, np.float64) * g[None, :]

def block_update_bounds(blk: dict, center_f: bool, L: Fraction, engine: str='blas', led: CP.Ledger | None=None) -> dict:
    """FN-B's bound on |P_f Delta(X)_p| for one pre-norm block, every stream X and position p (D1 at both norms;
    attention weights convex; the activation L-Lipschitz). Attention is bounded HEAD BY HEAD: head h reads its own
    convex combination nu_h of normed inputs, |nu_h| <= sqrt(D), so the update is at most |P_f b_O| + sum_h
    (|P_f W_O^h (W_V^h beta + b_V^h)| + sqrt(D) |W_O^h W_V^h Gamma|). A bound through the stacked |W_O| |W_V| is false
    for two or more heads, since the heads' nu_h differ (two heads, W_O W_V the two coordinate projectors, reach
    sqrt(2) times it). `blk`: "ln1"/"ln2" (gamma, beta, center), "heads"
    [(W_V [dh, D], b_V [dh], W_O [D, dh])], "bO" [D], "Wfc" [F, D], "bfc" [F], "Wproj" [D, F], "bproj" [D] (column
    convention: v = W y + b). Returns every term (floats, each an upper bound) and the two totals."""
    from .reverse import norm_upper
    led = led if led is not None else CP.Ledger()
    g1, b1, _ = blk['ln1']
    g2, b2, _ = blk['ln2']
    D = len(g1)
    sqD = NB.float_up(_sqrt_up(Fraction(D)))
    b1 = np.zeros(D) if b1 is None else np.asarray(b1, np.float64)
    b2 = np.zeros(D) if b2 is None else np.asarray(b2, np.float64)
    bO = np.asarray(blk['bO'], np.float64)
    lo, hi = _centre_box(bO, bO, center_f)
    t_bO = _box_norm_up(lo, hi)
    consts, lins = ([], [])
    for WV, bV, WO in blk['heads']:
        WV, bV, WO = (np.asarray(x, np.float64) for x in (WV, bV, WO))
        vlo, vhi = box_matmul(WV, np.abs(WV), b1, b1, engine)
        vlo, vhi = (CP._dn(vlo[0] + bV), CP._up(vhi[0] + bV))
        olo, ohi = box_matmul(WO, np.abs(WO), vlo, vhi, engine)
        consts.append(_box_norm_up(*_centre_box(olo[0], ohi[0], center_f)))
        lins.append(float(CP._up(_prod_norm_up(WO, _exact_scaled(WV, g1)) * sqD)))
    att = float(t_bO)
    for x in consts + lins:
        att = float(CP._up(att + x))
    Wfc, bfc = (np.asarray(blk['Wfc'], np.float64), np.asarray(blk['bfc'], np.float64))
    Wp, bp = (np.asarray(blk['Wproj'], np.float64), np.asarray(blk['bproj'], np.float64))
    ulo, uhi = box_matmul(Wfc, np.abs(Wfc), b2, b2, engine)
    ulo, uhi = (CP._dn(ulo[0] + bfc), CP._up(uhi[0] + bfc))
    C = CP._float_constants(led)
    glo, ghi = CP._gelu_tanh_interval(ulo, uhi, C)
    plo, phi = box_matmul(Wp, np.abs(Wp), glo, ghi, engine)
    plo, phi = (CP._dn(plo[0] + bp), CP._up(phi[0] + bp))
    m_const = _box_norm_up(*_centre_box(plo, phi, center_f))
    nWp = norm_upper(Wp)
    nWfc = norm_upper(_exact_scaled(Wfc, g2))
    Lf = NB.float_up(Fraction(L))
    m_lin = float(CP._up(CP._up(CP._up(Lf * nWp) * nWfc) * sqD))
    mlp = float(CP._up(m_const + m_lin))
    return {'attn_bias_O': float(t_bO), 'attn_const': consts, 'attn_lin': lins, 'attn': att, 'mlp_const': float(m_const), 'mlp_norm_Wproj': float(nWp), 'mlp_norm_Wfc_gamma': float(nWfc), 'mlp_lin': m_lin, 'mlp': mlp, 'kernel_verdicts_failed': len(led.failed)}

def _row_norms_up(E: np.ndarray, center: bool, chunk: int=4096) -> np.ndarray:
    """Upper bounds of |P_f E_k| for every row (outward: the squares rounded up, the sums by `composer._sum_bounds`)."""
    out = np.empty(E.shape[0])
    D = E.shape[1]
    for c0 in range(0, E.shape[0], chunk):
        e = np.asarray(E[c0:c0 + chunk], np.float64)
        s2 = CP._nsum(CP._up(e * e), upper=True)
        if center:
            slo, shi = CP._sum_bounds(e)
            al = np.where(slo > 0, slo, np.where(shi < 0, -shi, 0.0))
            s2 = np.maximum(0.0, CP._up(s2 - CP._dn(CP._dn(al * al) / D)))
        out[c0:c0 + chunk] = CP._up(np.sqrt(s2))
    return out

def prompt_reachable_ball(E_tok: np.ndarray, E_pos: np.ndarray, blocks: Sequence[dict], center_f: bool, eps_f, lip: Verdict, engine: str='blas', claims: Sequence[tuple]=()) -> tuple:
    """prompt-reachable-ball (FN-B with R5): for every token sequence of length <= len(E_pos) the read position's
    residual entering the final norm, x = E_tok[id_p] + E_pos[p] + sum_l Delta_l(X^l)_p, has |P_f x| <= R with
    R = max |P_f E_tok| + max |P_f E_pos| + sum_l (attention + MLP bounds of `block_update_bounds`), the activation's
    Lipschitz constant from `lip` (`activation-lipschitz`, which must hold). So N_f maps every such state into
    |nu|^2 <= D R^2 / (eps D + R^2): the image misses the shell of relative depth eps D / (eps D + R^2). Returns
    (verdict, per-block terms)."""
    if lip.kind != 'activation-lipschitz':
        raise Refusal('not-a-lipschitz-verdict', lip.kind)
    L = lip.emitted['declared_L']
    led = CP.Ledger()
    t0 = time.time()
    rt = float(_row_norms_up(E_tok, center_f).max())
    rp = float(_row_norms_up(E_pos, center_f).max())
    terms = [block_update_bounds(b, center_f, L, engine, led) for b in blocks]
    tot = 0.0
    for t in terms:
        tot = float(CP._up(CP._up(tot + t['attn']) + t['mlp']))
    Rf = float(CP._up(CP._up(rt + rp) + tot))
    D = E_tok.shape[1]
    eps = Fraction(eps_f)
    Rq = Fraction(Rf)
    em = {'R_tok': Fraction(rt), 'R_pos': Fraction(rp), 'length_declared': Fraction(E_pos.shape[0]), 'blocks': Fraction(len(blocks)), 'blocks_total': Fraction(tot), 'R': Rq, 'lipschitz_L': L, 'lipschitz_holds': Fraction(int(lip.holds)), 'eps': eps, 'D': Fraction(D), 'shell_depth': eps * D / (eps * D + Rq * Rq), 'image_radius_squared_upper': D * Rq * Rq / (eps * D + Rq * Rq), 'nonfinite_terms': Fraction(int(not math.isfinite(Rf))), 'failed_kernel_verdicts': Fraction(len(led.failed))}
    for l, t in enumerate(terms):
        em[f'attn[{l}]'], em[f'mlp[{l}]'] = (Fraction(t['attn']), Fraction(t['mlp']))
    v = decide('prompt-reachable-ball', f"FN-B (D1 at every block norm, R5): every prompt of length <= {E_pos.shape[0]} puts the read position's final residual in |P_f x| <= R", em, [("the activation's Lipschitz verdict holds", 'lipschitz_holds', '==', 1), ('every term finite', 'nonfinite_terms', '==', 0), ('every kernel verdict the constants rest on holds', 'failed_kernel_verdicts', '==', 0), *claims], notes=(Z0 if engine == 'blas' else A1_ONLY) + " for the box products; (Z0) for `reverse.norm_upper`'s Gram products; the real program F_R")
    return (v, {'terms': terms, 'seconds': round(time.time() - t0, 1)})
