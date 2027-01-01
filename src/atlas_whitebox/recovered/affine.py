"""recovered/affine.py -- THE AFFINE-FORM COMPOSER: correlation-preserving enclosures of a whole net (2026-10-31).

The box composer (`composer.py`) carries coordinatewise intervals. Each affine read maps a box radius r to r |W| (the
l1 sums of |W|'s columns), because a box forgets which coordinates moved together: the WRAPPING EFFECT. On GPT-2 small
it costs 10^6-10^7 per block and nothing certifies past one block (`RECOVERED_COMPUTATION_F7_GPT2_SMALL.md` §4-§6); on
Nano 10^5 per block (`RECOVERED_COMPUTATION_F7_NANO.md` §4.1). This module is the backend that keeps the correlations:
the same `composer._forward` (FM.1-14, written once), run over AFFINE FORMS. `--recovered-affine-check` gates it.

THE FORM. A vector quantity of n coordinates is Z = (c, G, e): c in R^n a float center, G in R^(k x n) the
coefficients of k SHARED SYMBOLS eps in [-1, 1]^k, e in R^n_(>=0) an error term. Its claim: for every input in the
declared set there is ONE symbol vector eps(input), common to every form of the computation, with |v - c - G^T eps|
<= e coordinatewise for the true value v of every form. Linear maps act on G exactly (|G W|, not |G| |W|); the
error term collects what is not carried as a symbol, coordinate by coordinate.

THE TRANSFORMERS, one per FM operation, every float operation of the checker rounded or bounded (their soundness,
L-affine-form (i)-(iv) with (ii) per primitive, is T4 of `mechanics/developments/RECOVERED_COMPUTATION_CORE_PROOFS.md`):
  linear      y = x W + b on the symbols exactly (G W), the error term through |W|; the products by BLAS under (Z0).
  add         centers, shared symbols and error terms added, with the two roundings.
  bilinear    q . k and p . v (the scores, the value blend): the cross terms on the symbols, the quadratic term into e.
  LayerNorm   rho(z) z on the centred form by a mean-value form PER OUTPUT COORDINATE about the float center: the
              float Jacobian J~ = rho~ I - a~ z0 z0^T carried on the symbols, each row's second-order remainder into e.
  softmax     the same per-coordinate mean-value form with J = diag(p) - p p^T.
  GELU, G_NR  g(x0) + lambda (x - x0), lambda the midpoint of g' enclosed over the hull (G_NR: forward-mode interval
              differentiation of the printed formula, `_DualCheb`), the remainder max |g' - lambda| R into e.
  per coordinate, the box's interval wins where it is narrower (a form may always be replaced by its own hull).
  second order  (`second_order=True`) the tanh GELU by `taylor2` (g'' enclosed over the hull), per coordinate the
              narrower of it and the mean-value form (`pick`); LayerNorm's |z0 . delta| bounded from the form.
  The decision reads the margins as forms -- logit_top - logit_u with the symbols cancelling exactly -- and a
  margin certifies when c - (sum_g |G_g| + e) > 0.

SYMBOL MANAGEMENT. The error term is PROMOTED to fresh symbols (its coordinate's residual / e is a function of the
input in [-1, 1]) at each attention residual (`mid`, `promote="half"`) and at each block's end (`end_block`), so a
rounding or remainder wraps through at most the reads inside one half-block before it is carried exactly. ORDER
REDUCTION keeps at most K symbols: each symbol's weight is sum_t,i |G_g,t,i| w_t,i with w the next block's
LayerNorm-read sensitivity (rho_t |g_i| sum_j |W_ij|); the K heaviest are kept and every other one is MERGED, its
|G_g| added to the error term of every form it touches (sound for any choice of kept set: |G_g eps_g| <= |G_g|).
THE PROJECTED MERGE (`crit`, 2026-10-31) replaces that merge where the decision's read directions are declared: the
dropped mass v becomes P diag(s) delta + (I - P A) diag(b) delta' (`project_merge`, the kernel's one copy, its
per-coordinate block built position by position; v = P (A v) + (I - P A) v for any P, A), exact along the closest
rivals' margin gradients (`decision_basis`) where the plain merge wraps its box hull into them. `promote="ops"` promotes every nonlinear primitive's error term before the next read; `promote_top` m the
m largest wrapped terms e_i sum_j |W_ij| before each attention and MLP write (the partial "ops", for long prompts).

TWO SEMANTICS, as the box composer's. `native=None`: F_R, the real program. `native=NativeClass`: every member of the
native class, each operation's real transformer on its native input form widened by that operation's proved contact
bound (`native_bounds`) at the form's hull magnitudes. The recon64 dialect (GPT-2's recon): that widening. The js32
dialect (Nano's engine: binary64 operations between binary32 typed-array STORES) adds RC-K4's mechanism, because a
store's rounding is deterministic and only the class's freedom (a binary64 reduction's summation tree, Math.exp and
Math.tanh within their premise) is free: each store's pre-values are bounded by the form route (the real op plus its
binary64 contact) AND by the endpoint route (`native_bounds.ep_*`: the native op in round-to-nearest endpoint
arithmetic on the operands' hulls, exact on points); the intersection is stored as [RN32(lo), RN32(hi)], and where
the two ends coincide the coordinate COLLAPSES to that one binary32 value -- no symbol, no error term. A coordinate of
radius zero is an exact point (its hull takes no outward step: the stores resolve ties at exact values).

THE PREMISE (Z0), the checker's own. The matrix products G W and the reductions run through numpy/BLAS (dgemm,
dgemv, pairwise sums): each output entry is evaluated by SOME summation tree of IEEE binary64 operations, FMA allowed
-- no fast (Strassen-type) matrix product, no extended accumulator -- so Higham's gamma_n bound holds for it. The
reference host's OpenBLAS dgemm is such a tree; `blas_check` tests the bound on planted products (evidence, not
proof); every affine verdict emits `premise_blas_tree` and names it.

THE MARGIN-JACOBIAN READER (`margin_jacobian`): the decision margins' exact first derivative with respect to the
residual stream entering a block, at a declared point, by float64 autograd through a from-weights torch mirror of
the same FM.1-14 graph (FM §10.10's smooth-branch block operator; the real program, not a derivative of rounding;
its margins tied to the composition's center or it raises). It gives the first-order radius r1 = min_u m_u / ||grad
m_u||_1 of an L-inf ball, and the cross-check of a zonotope on that ball: its input-symbol coefficients against r
grad m, and its remainder (everything the first-order part does not explain) against r^2.

BLIND CLASS. A verdict encloses the program of the weights this process loaded on the forms it was handed; that the
input forms hold the declared inputs is the caller's binding (`ball` builds the L-inf ball about a float point,
`carrier_forms` a declared carrier); a frozen prefix's record is bound to its run by `PrefixRecord.bind`. A
native verdict is about the class: it cannot see whether a given library honours the premises. The order reduction
and the promotion policy are heuristics for TIGHTNESS only; soundness never rests on them.
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
import numpy as np
from . import composer as CP
NB = _wb_import_optional('atlas_whitebox.recovered.native_bounds', extra='optional')
Refusal = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Refusal', extra='optional')
Verdict = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Verdict', extra='optional')
decide = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'decide', extra='optional')
from .enclosures import constant_enclosure, gelu_cheb_formula
_up, _dn, _imul, _isq, _nsum = (CP._up, CP._dn, CP._imul, CP._isq, CP._nsum)
_ER = 2.0 ** (-52)
_REMAINDER = True
_DROP = set()
_ETA = 2.0 ** (-1074)
_INF = np.inf

def _colsum(G):
    """An upper bound of sum_g |G_g| per coordinate (G [k, n] -> [n]); nonnegative terms: S <= fl(S) / (1 - gamma_k)."""
    if G.shape[0] == 0:
        return np.zeros(G.shape[1:])
    _, inv, _, _ = CP._g(G.shape[0])
    t = np.sum(np.abs(G), axis=0)
    return np.where(t == 0, 0.0, _up(t * inv))

def _vsum(v, axis=-1):
    """An upper bound of the exact sum of a nonnegative array along an axis."""
    n = v.shape[axis]
    if n == 0:
        return np.zeros(np.delete(v.shape, axis))
    _, inv, _, _ = CP._g(n)
    return _up(np.sum(v, axis=axis) * inv)

def _mm(V, absW):
    """An upper bound of the exact V @ absW for V, absW >= 0 (BLAS; products may underflow: + n eta)."""
    n = absW.shape[0]
    _, inv, _, ne = CP._g(max(n, 1))
    return _up(_up(V @ absW + ne) * inv)

def _dot(a, b):
    """An upper bound of the exact a . b for a, b >= 0 (vectors)."""
    n = a.shape[-1]
    _, inv, _, ne = CP._g(max(n, 1))
    return _up(_up(np.dot(a, b) + ne) * inv)

def _rnd(R):
    """The rounding of computed results R summed over the symbol axis: 2^-52 sum_g |R_g| + k eta per coordinate."""
    if R.ndim == 1:
        return _up(_up(_ER * np.abs(R)) + _ETA)
    return _rnd_cs(_colsum(R), R.shape[0])

def _rnd_cs(cs, k):
    """`_rnd` from an upper bound cs of the column sums of k computed rows."""
    return _up(_up(_ER * cs) + _up(k * _ETA))

def _scaled_cs(cs, s, k):
    """An upper bound of sum_g |fl(G_g s)| from cs >= sum_g |G_g| (|fl(ab)| <= |ab| (1 + 2^-53) + eta/2)."""
    return _up(_up(_up(cs * np.abs(s)) * (1.0 + _ER)) + _up(k * _ETA))

def _pad(G, k):
    if G.shape[0] == k:
        return G
    return np.vstack([G, np.zeros((k - G.shape[0],) + G.shape[1:])])

class Form:
    """c [n], G [k, n], e [n] >= 0: the value lies in c + G^T eps + [-e, e] with the shared eps in [-1, 1]^k. `cs`
    caches an upper bound of sum_g |G_g| (padding with zero rows keeps it)."""
    __slots__ = ('c', 'G', 'e', 'cs')

    def __init__(self, c, G, e, cs=None):
        self.c, self.G, self.e, self.cs = (c, G, e, cs)

    @property
    def n(self):
        return self.c.shape[0]

    @property
    def k(self):
        return self.G.shape[0]

    def colsum(self):
        if self.cs is None:
            self.cs = _colsum(self.G)
        return self.cs

    def rad(self):
        R = self.colsum() + self.e
        return np.where(R == 0, 0.0, _up(R))

    def hull(self):
        """[c - R, c + R] outward; a coordinate of radius 0 is the exact point c (no outward step: the js32 stores
        resolve ties at exact values, and a point must stay one)."""
        R = self.rad()
        z = R == 0
        return (np.where(z, self.c, _dn(self.c - R)), np.where(z, self.c, _up(self.c + R)))

    def mag(self):
        return _up(np.abs(self.c) + self.rad())

    def slice(self, sl):
        return Form(self.c[sl], self.G[:, sl], self.e[sl], None if self.cs is None else self.cs[sl])

    def padded(self, k):
        return Form(self.c, _pad(self.G, k), self.e, self.cs)

    @staticmethod
    def box(lo, hi):
        """The float box [lo, hi] as a form with no symbols (its hull)."""
        lo, hi = (np.asarray(lo, np.float64), np.asarray(hi, np.float64))
        m, r = CP._mr(lo, hi)
        pt = lo == hi
        return Form(np.where(pt, lo, m), np.zeros((0, m.shape[0])), np.where(pt, 0.0, r), np.zeros(m.shape[0]))

def ball(centers, r, symbols: bool=True):
    """The L-inf ball of radius r about float points (centers [n, D]): one form per position. `symbols=True`: one
    shared symbol per coordinate (position t, coordinate i at index t D + i, coefficient r rounded up), so the
    correlations of the ball itself are carried; False: the ball as an error term. The real ball lies inside."""
    centers = np.asarray(centers, np.float64)
    n, D = centers.shape
    rr = float(NB.float_up(Fraction(r)))
    out = []
    for t in range(n):
        if symbols:
            G = np.zeros((n * D, D))
            G[t * D + np.arange(D), np.arange(D)] = rr
            out.append(Form(centers[t].copy(), G, np.zeros(D), np.full(D, rr)))
        else:
            out.append(Form(centers[t].copy(), np.zeros((0, D)), np.full(D, rr), np.zeros(D)))
    return out

def carrier_forms(base, dirs, cells, add=None, native_round: bool=False):
    """THE BOX CARRIER (2026-10-31): the forms of x(t) = base + sum_j t_j dirs[j] + add, every t_j in the REAL interval
    cells[j] = (t0_j, t1_j) (exact rationals or floats), one shared symbol tau_j in [-1, 1] per parameter: t_j = m_j +
    r_j tau_j, m_j = (t0_j + t1_j) / 2 and r_j = (t1_j - t0_j) / 2 required to be binary64 values (dyadic cells). base,
    dirs[j], add: [n, D] floats taken as their exact values (one form per row). Per coordinate the center is c =
    fl(fl(base + fl(m_1 d_1) + ...) + add), the coefficient of tau_j is G_j = fl(r_j d_j), and the error term bounds
    every rounding: |fl(v) - v| <= 2^-52 |fl(v)| + eta per operation (round to nearest), so the exact x(t) lies in c + G^T
    tau + [-e, e] at its own tau. A point cell (t0 = t1) has no symbol. `native_round`: the row y(t) = base + sum_j t_j
    d_j is rounded ONCE to binary64 before `add` (a declared native carrier: fl(RN64(y) + add), the add being FM.1's
    native operation, which the backend's `embed` widens): e += 2^-53 |y|_max + eta. That the base, the dirs and the
    rows are the declared carrier's is the caller's binding."""
    base = np.asarray(base, np.float64)
    n, D = base.shape
    add = np.zeros((n, D)) if add is None else np.asarray(add, np.float64)
    ms, rs = ([], [])
    for t0, t1 in cells:
        t0, t1 = (Fraction(t0), Fraction(t1))
        if t1 < t0:
            raise Refusal('carrier-cell', f'[{t0}, {t1}] is empty')
        m, r = ((t0 + t1) / 2, (t1 - t0) / 2)
        if Fraction(float(m)) != m or Fraction(float(r)) != r:
            raise Refusal('carrier-cell', f'[{t0}, {t1}]: midpoint or radius not a binary64 value')
        ms.append(float(m))
        rs.append(float(r))
    dirs = [np.asarray(d, np.float64) for d in dirs]
    if len(dirs) != len(ms) or any((d.shape != (n, D) for d in dirs)):
        raise Refusal('carrier-shape', 'one [n, D] direction per cell')
    live = [j for j, r in enumerate(rs) if r > 0]
    k = len(live)
    out = []
    for t in range(n):
        y = base[t].copy()
        err = np.zeros(D)
        for m, d in zip(ms, dirs):
            if m != 0.0:
                p = m * d[t]
                err = _up(err + _up(_up(_ER * np.abs(p)) + _ETA))
                y = y + p
                err = _up(err + _up(_up(_ER * np.abs(y)) + _ETA))
        G = np.zeros((k, D))
        for i, j in enumerate(live):
            G[i] = rs[j] * dirs[j][t]
            err = _up(err + _up(_up(_ER * np.abs(G[i])) + _ETA))
        if native_round:
            ymag = _up(_up(np.abs(y) + err) + (_colsum(G) if k else 0.0))
            err = _up(err + _up(_up(2.0 ** (-53) * ymag) + _ETA))
        c = y + add[t]
        err = _up(err + _up(_up(_ER * np.abs(c)) + _ETA))
        out.append(Form(c, G, err))
    return out

def lin(x: Form, W, absW, b=None):
    """x W + b (W [n, M] exact floats)."""
    n = W.shape[0]
    g, _, _, ne = CP._g(n)
    c = x.c @ W
    ce = _up(_up(g * _mm(np.abs(x.c), absW)) + ne)
    if b is not None:
        c = c + b
        ce = _up(ce + _rnd(c))
    G = x.G @ W
    ge = _up(_up(g * _mm(x.colsum(), absW)) + _up(x.k * ne)) if x.k else 0.0
    e = _up(_up(_mm(x.e, absW) + ce) + ge)
    return Form(c, G, e)

def add(x: Form, y: Form):
    k = max(x.k, y.k)
    c = x.c + y.c
    G = _pad(x.G, k) + _pad(y.G, k)
    cs = _colsum(G) if k else np.zeros(c.shape[0])
    e = _up(_up(_up(x.e + y.e) + _rnd(c)) + (_rnd_cs(cs, k) if k else 0.0))
    return Form(c, G, e, cs)

def scale_vec(x: Form, g):
    """x * g elementwise by exact floats g."""
    c, G = (x.c * g, x.G * g)
    cs = _scaled_cs(x.colsum(), g, x.k)
    e = _up(_up(_up(x.e * np.abs(g)) + _rnd(c)) + (_rnd_cs(cs, x.k) if x.k else 0.0))
    return Form(c, G, e, cs)

def scale_iv(x: Form, lo: float, hi: float):
    """x * s for s in [lo, hi] (a scalar interval: an enclosed constant): s~ = mid, the rest (s - s~) x into e."""
    s = 0.5 * (lo + hi)
    ds = max(_up(hi - s), _up(s - lo))
    c, G = (x.c * s, x.G * s)
    cs = _scaled_cs(x.colsum(), s, x.k)
    e = _up(_up(_up(x.e * abs(s)) + _up(ds * x.mag())) + _up(_rnd(c) + (_rnd_cs(cs, x.k) if x.k else 0.0)))
    return Form(c, G, e, cs)

def add_const(x: Form, lo, hi=None):
    """x + K for K in [lo, hi] (exact floats, or an enclosure)."""
    hi = lo if hi is None else hi
    m, r = CP._mr(np.asarray(lo, np.float64), np.asarray(hi, np.float64))
    c = x.c + m
    return Form(c, x.G, _up(_up(x.e + r) + _rnd(c)), x.cs)

def concat(parts):
    k = max((p.k for p in parts))
    return Form(np.concatenate([p.c for p in parts]), np.concatenate([_pad(p.G, k) for p in parts], axis=1), np.concatenate([p.e for p in parts]), np.concatenate([p.colsum() for p in parts]))

def stack_rows(forms):
    """Forms of one length -> (C [m, d], G [k, m, d], E [m, d], CS [m, d]) on a common symbol count."""
    k = max((f.k for f in forms))
    return (np.stack([f.c for f in forms]), np.stack([_pad(f.G, k) for f in forms], axis=1), np.stack([f.e for f in forms]), np.stack([f.colsum() for f in forms]))
HULL_FACTOR = 0.25

def hull_choice(f: Form, lo, hi, factor: float=None):
    """Per coordinate, the form or the interval [lo, hi] (both hold the value): the interval only where it is
    narrower than `factor` (default HULL_FACTOR) times the form's radius -- a coordinate taken by its interval loses
    every correlation it carried, so a merely narrower interval is not preferred (a tightness choice; both sound)."""
    R = f.rad()
    m, r = CP._mr(lo, hi)
    use = r < R * (HULL_FACTOR if factor is None else factor)
    if not use.any():
        return f
    G = f.G.copy()
    G[:, use] = 0.0
    return Form(np.where(use, m, f.c), G, np.where(use, r, f.e), np.where(use, 0.0, f.colsum()))

def mean_value(x: Form, val_lo, val_hi, d_lo, d_hi):
    """The elementwise mean-value transformer: [val_lo, val_hi] encloses g(c) at the float center c, [d_lo, d_hi]
    the derivative of g over the hull; g(x) = g(c) + lam (x - c) + (g'(xi) - lam)(x - c), lam = mid of the derivative."""
    R = x.rad()
    m, r = CP._mr(val_lo, val_hi)
    lam = 0.5 * (d_lo + d_hi)
    dl = np.maximum(_up(d_hi - lam), _up(lam - d_lo)) if _REMAINDER else 0.0
    G = x.G * lam
    cs = _scaled_cs(x.colsum(), lam, x.k)
    e = _up(_up(_up(x.e * np.abs(lam)) + _up(dl * R)) + _up(r + (_rnd_cs(cs, x.k) if x.k else 0.0)))
    return Form(m, G, e, cs)

def taylor2(x: Form, val_lo, val_hi, d_lo, d_hi, h_lo, h_hi):
    """THE SECOND-ORDER (TAYLOR) TRANSFORMER of a C^2 elementwise g: [val_lo, val_hi] encloses g(c) and [d_lo, d_hi]
    g'(c) at the float center c (thin), [h_lo, h_hi] g'' over the hull. g(x) = g(c) + g'(c) h + g''(xi) h^2 / 2 with
    h = x - c, |h| <= R, so the remainder lies in [min(h_lo, 0), max(h_hi, 0)] R^2 / 2 -- carried as its midpoint
    (into the center) and its radius (into e). Against `mean_value`'s max |g'(hull) - lam| R ~ |g''| R^2: a quarter
    where g'' keeps its sign on the hull, a half where it changes."""
    R = x.rad()
    m, r = CP._mr(val_lo, val_hi)
    lam = 0.5 * (d_lo + d_hi)
    dl = np.maximum(_up(d_hi - lam), _up(lam - d_lo))
    R2 = _up(R * R)
    if _REMAINDER:
        qh, ql = (_up(0.5 * _up(np.maximum(h_hi, 0.0) * R2)), _dn(0.5 * _dn(np.minimum(h_lo, 0.0) * R2)))
    else:
        qh = ql = np.zeros_like(R)
    kap = 0.5 * (ql + qh)
    rho = np.maximum(_up(qh - kap), _up(kap - ql))
    c = m + kap
    G = x.G * lam
    cs = _scaled_cs(x.colsum(), lam, x.k)
    e = _up(_up(_up(x.e * np.abs(lam)) + _up(dl * R)) + _up(_up(rho + r) + _up(_rnd(c) + (_rnd_cs(cs, x.k) if x.k else 0.0))))
    return Form(c, G, e, cs)

def pick(y1: Form, y2: Form) -> Form:
    """Per coordinate the form of the smaller error term, two elementwise transformers' outputs on ONE input (each
    coordinate's column is its own: both hold the value; a tightness choice). On wide hulls `taylor2`'s interval g''
    loses to `mean_value` by its dependency; on narrow ones it wins by its quarter."""
    use = y2.e < y1.e
    if not use.any():
        return y1
    G = y1.G.copy()
    G[:, use] = y2.G[:, use]
    return Form(np.where(use, y2.c, y1.c), G, np.where(use, y2.e, y1.e), np.where(use, y2.colsum(), y1.colsum()))

class _DualCheb:
    """(value interval, derivative interval) pairs for `gelu_cheb_formula`: the derivative of every operation by the
    chain rule, every interval outward. On a sign branch the formula is smooth, so the result's derivative interval
    holds g' on that branch's piece; the two branches' hull holds the Clarke derivative at 0 (g is continuous there)."""

    def __init__(self, C):
        self.V = CP._FlCheb(C)

    def const(self, c):
        return (self.V.const(c), (np.float64(0.0), np.float64(0.0)))

    def neg(self, a):
        return (self.V.neg(a[0]), self.V.neg(a[1]))

    def add(self, a, b):
        return (self.V.add(a[0], b[0]), self.V.add(a[1], b[1]))

    def sub(self, a, b):
        return (self.V.sub(a[0], b[0]), self.V.sub(a[1], b[1]))

    def mul(self, a, b):
        return (self.V.mul(a[0], b[0]), self.V.add(self.V.mul(a[0], b[1]), self.V.mul(a[1], b[0])))

    def add_c(self, a, c):
        return (self.V.add_c(a[0], c), a[1])

    def rsub_c(self, c, a):
        return (self.V.rsub_c(c, a[0]), self.V.neg(a[1]))

    def rdiv(self, c, a):
        v = self.V.rdiv(c, a[0])
        inv2 = self.V.mul(v, v)
        return (v, self.V.scale(self.V.neg(self.V.mul(inv2, a[1])), 1.0 / c))

    def scale(self, a, p):
        return (self.V.scale(a[0], p), self.V.scale(a[1], p))

    def mul_s12(self, a):
        return (self.V.mul_s12(a[0]), self.V.mul_s12(a[1]))

    def exp(self, a):
        v = self.V.exp(a[0])
        return (v, self.V.mul(v, a[1]))

def gelu_cheb_derivative(a, b, C, cof):
    """An enclosure of G_NR' over [a, b] elementwise (the hull of each sign branch's derivative on its piece)."""
    Ar = _DualCheb(C)
    a, b = (np.asarray(a, np.float64), np.asarray(b, np.float64))
    lo, hi = (np.full(a.shape, _INF), np.full(a.shape, -_INF))
    with np.errstate(invalid='ignore', over='ignore', divide='ignore'):
        for sg, sel in ((-1, a < 0), (1, b >= 0)):
            if sel.any():
                x = (a[sel], np.minimum(b[sel], 0.0)) if sg < 0 else (np.maximum(a[sel], 0.0), b[sel])
                d = gelu_cheb_formula(Ar, (x, (np.ones(x[0].shape), np.ones(x[0].shape))), sg, cof)[1]
                lo[sel], hi[sel] = (np.minimum(lo[sel], d[0]), np.maximum(hi[sel], d[1]))
    return (lo, hi)

def gelu_tanh_derivative(a, b, C):
    """g' over [a, b] for g = x sigma(2u), u = c (x + k x^3): g' = sigma(2u) + 2 x u' sigma (1 - sigma), u' = c (1 +
    3 k x^2) > 0 -- u increasing, so sigma(2u) in [sigma(2 u(a)), sigma(2 u(b))]; every factor enclosed outward."""

    def u_at(x, lower):
        x2 = (_dn(x * x), _up(x * x))
        x3 = _imul(x2[0], x2[1], x, x)
        kx3 = _imul(C['K'][0], C['K'][1], *x3)
        p = (_dn(x + kx3[0]), _up(x + kx3[1]))
        u = _imul(C['S2P'][0], C['S2P'][1], *p)
        return u[0] if lower else u[1]
    ul, uh = (u_at(a, True), u_at(b, False))
    e1 = CP._exp_bounds(-2.0 * ul, C)[1]
    e2 = CP._exp_bounds(-2.0 * uh, C)[0]
    s_lo, s_hi = (np.maximum(0.0, _dn(1.0 / _up(1.0 + e1))), np.minimum(1.0, _up(1.0 / _dn(1.0 + e2))))
    ss = (np.maximum(0.0, _dn(s_lo * _dn(1.0 - s_hi))), _up(s_hi * _up(1.0 - s_lo)))
    x2 = _isq(a, b)
    k3 = (_dn(3.0 * C['K'][0]), _up(3.0 * C['K'][1]))
    t = _imul(k3[0], k3[1], *x2)
    up_ = _imul(C['S2P'][0], C['S2P'][1], _dn(1.0 + t[0]), _up(1.0 + t[1]))
    xu = _imul(_dn(2.0 * a), _up(2.0 * b), *up_)
    q = _imul(*xu, *ss)
    return (_dn(s_lo + q[0]), _up(s_hi + q[1]))

def gelu_tanh_second(a, b, C):
    """g'' over [a, b] for the tanh GELU g = x S, S = sigma(2u), u = c (x + k x^3): with S' = 2 u' S (1 - S),
    g'' = 2 S' + x S'' = S (1 - S) [4 u' + 2 x u'' + 4 x u'^2 (1 - 2 S)], u' = c (1 + 3 k x^2), u'' = 6 c k x; every
    factor enclosed outward on the interval (S increasing in x, as in `gelu_tanh_derivative`)."""

    def u_at(x, lower):
        x2 = (_dn(x * x), _up(x * x))
        x3 = _imul(x2[0], x2[1], x, x)
        kx3 = _imul(C['K'][0], C['K'][1], *x3)
        p = (_dn(x + kx3[0]), _up(x + kx3[1]))
        u = _imul(C['S2P'][0], C['S2P'][1], *p)
        return u[0] if lower else u[1]
    ul, uh = (u_at(a, True), u_at(b, False))
    e1 = CP._exp_bounds(-2.0 * ul, C)[1]
    e2 = CP._exp_bounds(-2.0 * uh, C)[0]
    s_lo, s_hi = (np.maximum(0.0, _dn(1.0 / _up(1.0 + e1))), np.minimum(1.0, _up(1.0 / _dn(1.0 + e2))))
    ss = (np.maximum(0.0, _dn(s_lo * _dn(1.0 - s_hi))), _up(s_hi * _up(1.0 - s_lo)))
    x2 = _isq(a, b)
    k3 = (_dn(3.0 * C['K'][0]), _up(3.0 * C['K'][1]))
    t = _imul(k3[0], k3[1], *x2)
    up_ = _imul(C['S2P'][0], C['S2P'][1], _dn(1.0 + t[0]), _up(1.0 + t[1]))
    ck = _imul(C['S2P'][0], C['S2P'][1], C['K'][0], C['K'][1])
    tb = _imul(_dn(12.0 * ck[0]), _up(12.0 * ck[1]), *x2)
    u2 = (_dn(up_[0] * up_[0]), _up(up_[1] * up_[1]))
    tc = _imul(*_imul(_dn(4.0 * a), _up(4.0 * b), *u2), _dn(1.0 - 2.0 * s_hi), _up(1.0 - 2.0 * s_lo))
    br = (_dn(_dn(4.0 * up_[0] + tb[0]) + tc[0]), _up(_up(4.0 * up_[1] + tb[1]) + tc[1]))
    return _imul(*ss, *br)

def reduce_forms(X, budget: int, w=None):
    """ORDER REDUCTION of forms sharing one symbol space: keep the `budget` symbols of largest weight sum_t |G_t,g| . w_t
    (w None: unweighted l1) and MERGE every other one into the error term of every form it touches, e += |G_g| -- sound
    for any kept set, since |G_g eps_g| <= |G_g|. Returns (the reduced forms, the kept symbol indices)."""
    k = max((f.k for f in X))
    X = [f.padded(k) for f in X]
    if k <= budget:
        return (X, np.arange(k))
    if budget > 0:
        imp = np.zeros(k)
        for i, f in enumerate(X):
            imp += np.abs(f.G) @ (np.ones(f.n) if w is None else w[i])
        keep = np.sort(np.argpartition(-imp, budget - 1)[:budget])
    else:
        keep = np.zeros(0, np.int64)
    drop = np.setdiff1d(np.arange(k), keep)
    return ([Form(f.c, f.G[keep], _up(f.e + _colsum(f.G[drop]))) for f in X], keep)

def select_symbols(X, budget: int, w=None):
    """The `budget` symbols of largest weight sum_t |G_t,g| . w_t (w None: unweighted l1), sorted; all when k <= budget."""
    k = max((f.k for f in X))
    if k <= budget:
        return np.arange(k)
    if budget <= 0:
        return np.zeros(0, np.int64)
    imp = np.zeros(k)
    for i, f in enumerate(X):
        imp += np.abs(_pad(f.G, k)) @ (np.ones(f.n) if w is None else w[i])
    return np.sort(np.argpartition(-imp, budget - 1)[:budget])

def _rows(G, idx):
    """G's rows idx of a form padded with zero rows to any count (no padded copy of the whole form)."""
    sel = idx < G.shape[0]
    if sel.all():
        return G[idx]
    out = np.zeros((idx.size, G.shape[1]))
    out[sel] = G[idx[sel]]
    return out

def _read_symbols(X, drop, A, P, flags):
    """The read part of a projected merge on forms X of one symbol space, dropped symbols `drop`: per coordinate the
    error terms e and b = sum_(g dropped) |G_g| + e; A M^T over the dropped symbols (one summation tree of N products
    per entry, Z0); s >= |A v| (gamma_N; with "merge-error-projection" in `flags` the gate's adversary, |A| e left
    out); the p new symbols' rows F1 = (P diag(s))^T and their rounding. Returns (offsets, b, e, AM, s, F1, err)."""
    off = np.concatenate([[0], np.cumsum([f.n for f in X])]).astype(np.int64)
    N = int(off[-1])
    p, m = (A.shape[0], drop.size)
    b, e = (np.empty(N), np.empty(N))
    AM = np.zeros((p, m))
    for t, f in enumerate(X):
        sl = slice(off[t], off[t + 1])
        e[sl] = f.e
        if m:
            Gd = _rows(f.G, drop)
            b[sl] = _up(_colsum(Gd) + f.e)
            if p:
                AM += A[:, sl] @ Gd.T
            del Gd
        else:
            b[sl] = f.e
    if not p:
        return (off, b, e, AM, np.zeros(0), np.zeros((0, N)), np.zeros(N))
    absA = np.abs(A)
    gN, _, _, neN = CP._g(max(N, 1))
    s = _mm(absA, e) if 'merge-error-projection' not in flags else np.zeros(p)
    if m:
        s = _up(s + _up(_vsum(np.abs(AM), axis=1) + _up(_up(gN * _mm(absA, b)) + _up(m * neN))))
    F1 = np.ascontiguousarray((P * s).T)
    return (off, b, e, AM, s, F1, _rnd(F1))

def project_merge(X, keep, A, P=None, info=None, consume=False, flags=None):
    """THE PROJECTED MERGE (2026-10-31): the order reduction that keeps declared read directions exact. X: forms of
    one symbol space (the stream's positions, n_t coordinates each, N = sum n_t); keep: the kept symbol indices; A
    [p, N] any float rows (the decision's read directions on this stream), P [N, p] any float (default A^T).

    The dropped part v = sum_(g dropped) eps_g M_g + E (E the error terms, |E| <= e) is rewritten by the identity
    v = P (A v) + (I - P A) v, exact over the reals for ANY P and A: |A v| <= s with s_j = sum_g |(A M^T)_jg| +
    (|A| e)_j, |v| <= b with b = sum_g |M_g| + e, so v = P diag(s) delta + (I - P A) diag(b) delta' for symbols delta,
    delta' in [-1, 1] -- p new symbols along P's columns and one per coordinate along (I - P A)'s columns. A read
    a = c A with P A acting as the identity on it (A orthonormal rows, P = A^T: a in A's row space) sees the dropped
    mass through s only, sum_j |c_j| s_j -- with c = e_1 exactly sum_g |a . M_g| + |a| . e, the dropped symbols as if
    kept -- and the per-coordinate part not at all; the plain merge (`reduce_forms`, then a promotion) charges it
    sum_i |a_i| b_i, the box hull WRAPPED into the read. Sound for any keep, A and P: the float rounding of A M^T
    (premise Z0, gamma_N), of P A (gamma_p) and of every new coefficient is bounded into the new error term.
    The per-coordinate block is built POSITION BY POSITION, (P A)_(sl, nz) = P[sl] A[:, nz] (the same p-term products
    for every P), so no N x N temporary is formed; with p = 0 it is the error terms promoted exactly (b_i e_i, no
    product), and with nothing dropped either the forms' column-sum caches are kept in step (the identity
    re-encoding). Returns (the forms over kept + p + |b > 0| symbols, the number of new symbols); `info` (a dict)
    receives s, b, nz; `consume`: the list X's forms are released as their replacements are built (the caller's
    memory). `flags`: the gate's adversaries in force (default `_DROP`)."""
    flags = _DROP if flags is None else flags
    A = np.asarray(A, np.float64)
    p = A.shape[0]
    P = np.ascontiguousarray(A.T) if P is None else np.asarray(P, np.float64)
    keep = np.asarray(keep, np.int64)
    drop = np.setdiff1d(np.arange(max((f.k for f in X))), keep)
    m = drop.size
    off, b, _, AM, s, F1, err = _read_symbols(X, drop, A, P, flags)
    del AM
    N = int(off[-1])
    if p:
        gp, _, _, nep = CP._g(p)
        err = _up(err + _up(_up(gp * _mm(np.abs(P), _mm(np.abs(A), b))) + _up(nep * _vsum(b))))
    nz = np.flatnonzero(b > 0) if 'merge-complement' not in flags else np.zeros(0, np.int64)
    Anz = np.ascontiguousarray(A[:, nz])
    rows_of = np.full(N, -1, np.int64)
    rows_of[nz] = np.arange(nz.size)
    out = [None] * len(X)
    for t, f in enumerate(X):
        sl = slice(off[t], off[t + 1])
        F2 = Anz.T @ P[sl].T if p else np.zeros((nz.size, f.n))
        F2 *= b[nz][:, None]
        et = err[sl].copy()
        if p:
            et = _up(et + _rnd_cs(_colsum(F2), nz.size))
        np.negative(F2, out=F2)
        loc = np.arange(off[t], off[t + 1])
        r = rows_of[loc]
        hit = r >= 0
        F2[r[hit], np.flatnonzero(hit)] += b[loc[hit]]
        cs = None
        if p:
            dg = np.zeros(f.n)
            dg[hit] = _up(_ER * np.abs(F2[r[hit], np.flatnonzero(hit)]) + _ETA)
            et = _up(et + dg)
        elif m == 0:
            cs = f.colsum().copy()
            cs[hit] = _up(cs[hit] + b[loc[hit]])
        out[t] = Form(f.c, np.vstack([_rows(f.G, keep), F1[:, sl], F2]), et, cs)
        del F2
        if consume and isinstance(X, list):
            X[t] = None
    if info is not None:
        info.update(s=s, b=b, nz=nz)
    return (out, p + nz.size)

@dataclass
class Trace:
    """Per block: the residual hull's largest width over positions and coordinates, the largest error term, the
    symbol count, the seconds; `ops` (when kept): per (block, op) the largest output width."""
    blocks: list = field(default_factory=list)
    ops: dict = field(default_factory=dict)
    keep_ops: bool = False

class _Zono:
    """Affine forms, one input; a vector is a `Form`."""

    def __init__(self, P, native, led, n_seq: int, K: int=4096, promote: str='half', trace: Trace | None=None, observe=None, jac=None, crit=None, weight: str='auto', second_order: bool=False, promote_top: int=0, ops_from=None, prefix_kv=None, record_kv=None):
        if P.gelu_form == 'erf':
            raise Refusal('affine-erf-gelu', 'the affine backend carries the tanh GELU and the engine GELU (G_NR)')
        if native is not None and (not native.js32) and (P.score_bias is not None or P.gelu_form == 'cheb'):
            raise Refusal('native-dialect', 'the recon64 dialect has no score bias and no engine GELU')
        if promote not in ('none', 'block', 'half', 'ops'):
            raise Refusal('promote-policy', promote)
        self.P, self.nc, self.led, self.n = (P, native, led, n_seq)
        self.A = NB.FLOAT
        self.C = CP._float_constants(led)
        self.f = P.floats()
        self.k = 0
        self.K, self.promote, self.trace, self.observe, self.jac = (int(K), promote, trace, observe, jac)
        self.crit, self.weight = (crit, weight)
        self.second_order = bool(second_order)
        self.ptop, self._rows = (int(promote_top), {})
        self.ops_from = ops_from
        self.prefix_kv, self.record_kv = (prefix_kv, record_kv)
        self.tags = np.zeros(0, np.int64)
        self.origins = {}
        self.Lc, self._kv, self._t0 = (0, {}, time.time())
        self.collapsed, self._op, self.unstable = ([0, 0], '', {})
        r = np.sqrt(np.float64(P.DH))
        self.rs = (_dn(1.0 / _up(r)), _up(1.0 / _dn(r)))
        if native is not None:
            js = native.js32
            self.ln = NB.ln_constants(P.D, recip=js)
            if js:
                self.sc = NB.score_constants32(P.DH, Fraction(self.rs[0]), Fraction(self.rs[1]))
            else:
                self.sc = NB.score_constants(P.DH, Fraction(self.rs[0]), Fraction(self.rs[1]))
            if P.gelu_form == 'tanh':
                c = led.take(constant_enclosure('sqrt(2/pi)'))
                self.gc = NB.gelu_constants('tanh', c.emitted['lo'], c.emitted['hi'])
            self.floor = NB.float_up(NB.RADICAND_FLOOR)
            self.cap = NB.float_dn(NB.MAG_CAP)

    def _see(self, op, f: Form, q=None):
        if self.trace is not None and self.trace.keep_ops:
            w = float(np.max(2 * f.rad())) if f.n else 0.0
            e = float(np.max(2 * f.e)) if f.n else 0.0
            key = f'{self.Lc:02d} {op}'
            old = self.trace.ops.get(key, (0.0, 0.0))
            self.trace.ops[key] = (max(old[0], w), max(old[1], e))
        return f

    def _cap(self, f: Form):
        if self.nc is not None and (not np.all(f.mag() < self.cap)):
            raise Refusal('native-overflow-possible', 'an enclosure reaches 2^300')
        if not (np.all(np.isfinite(f.c)) and np.all(np.isfinite(f.e))):
            raise Refusal('nan-input', 'a form left the reals')
        return f

    def _widen(self, f: Form, con):
        return Form(f.c, f.G, _up(f.e + con), f.cs)

    def _store(self, f: Form, con, ep=None, post=False):
        """The native widening after an operation whose binary64 contact is con. recon64: the contact. js32 (the
        STORE): the operation's native pre-store values lie in the form route's hull widened by con AND in the
        endpoint route's interval `ep` (`native_bounds.ep_*`, the operation in round-to-nearest endpoint arithmetic on
        the operands' hulls); both hold every member, so their intersection does; the store maps it to [RN32(lo),
        RN32(hi)] (monotone). Where the two ends coincide every member stores that one binary32 value: the coordinate
        COLLAPSES to it exactly (RC-K4's re-collapse) -- the freedom of the class at that wire is spent. Elsewhere the
        form widened by the store's contact, or the stored interval where it is much narrower. `post`: f, con and ep
        already include the operation's stores (the softmax, the value blend)."""
        if self.nc is None:
            return f
        if not self.nc.js32:
            return self._cap(self._widen(f, con))
        flo, fhi = f.hull()
        flo, fhi = (_dn(flo - con), _up(fhi + con))
        lo, hi = (np.maximum(flo, ep[0]), np.minimum(fhi, ep[1])) if ep is not None else (flo, fhi)
        a, b = (NB.f32_up(lo), NB.f32_dn(hi)) if post else (NB.rn32(lo), NB.rn32(hi))
        if np.any(a > b):
            i = int(np.argmax(a > b))
            raise Refusal('js32-routes-disjoint', f'block {self.Lc} {self._op}: coordinate {i}: form route [{flo[i]!r}, {fhi[i]!r}], endpoint route [{ep[0][i]!r}, {ep[1][i]!r}] (post {post})')
        g = self._widen(f, con if post else NB.store_contact(self.A, con, f.mag()))
        g = hull_choice(g, a, b, factor=1.0)
        pt = a == b
        if pt.any():
            G = g.G.copy()
            G[:, pt] = 0.0
            g = Form(np.where(pt, a, g.c), G, np.where(pt, 0.0, g.e), np.where(pt, 0.0, g.colsum()))
        self.collapsed[0] += int(pt.sum())
        self.collapsed[1] += int(pt.size)
        key = f'{self.Lc:02d} {self._op}'
        self.unstable[key] = self.unstable.get(key, 0) + int(pt.size - pt.sum())
        return self._cap(g)

    def _register(self, k_new: int, tag=-1):
        self.tags = np.concatenate([self.tags, np.full(k_new, tag, np.int64) if np.isscalar(tag) else tag])
        self.k += k_new

    def block(self, L):
        self.Lc, self._kv = (L, {})
        return self.f['blocks'][L]

    def take(self, x):
        if isinstance(x, Form):
            if x.k > self.k:
                self._register(x.k - self.k, np.arange(self.k, x.k))
            return x
        return Form.box(*x)

    def embed(self, x):
        x = self.take(x)
        if self.nc is None or self.nc.js32:
            return x
        con = NB.add_contact(self.A, x.mag())
        if self.nc.js32:
            con = NB.store_contact(self.A, con, x.mag())
        return self._cap(self._widen(x, con))

    def _ln(self, x: Form):
        """h = rho(z) z on the centred z, by the mean-value form; returns (h, |z| hull magnitude, rho upper)."""
        D, k = (x.n, x.k)
        g, inv, _, _ = CP._g(D)
        c, G = (x.c, x.G)
        mu = np.sum(c) / D
        Emu = _up(_up(_up(g * _vsum(np.abs(c))) / D) + _up(_ER * abs(mu) + _ETA))
        cz = c - mu
        ez = _up(_up(Emu * (1 + _ER)) + _rnd(cz))
        ez = _up(ez + _up(x.e + _up(_vsum(x.e) / D)))
        if k:
            Gm = np.sum(G, axis=1) / D
            EGm = _up(_up(_up(g * _vsum(np.abs(G), axis=1)) / D) + _up(_ER * np.abs(Gm) + _ETA))
            Gz = G - Gm[:, None]
            csz = _colsum(Gz)
            ez = _up(ez + _up(_up(_vsum(EGm) * (1 + _ER)) + _rnd_cs(csz, k)))
        else:
            Gz, csz = (G, np.zeros(D))
        if self.nc is not None:
            Emu_n = NB.ln_mu(self.A, self.ln, _vsum(x.mag()))
            ez = _up(ez + NB.ln_center(self.A, Emu_n, _up(np.abs(cz) + _up(csz + ez))))
        R = _up(csz + ez)
        z0 = cz
        az = np.abs(z0)
        zl, zh = (_dn(z0 - R), _up(z0 + R))
        sl, sh = _isq(zl, zh)
        eps = self.P.eps_f
        vlo = _dn(_dn(_nsum(sl, False) / D) + eps)
        vhi = _up(_up(_nsum(sh, True) / D) + eps)
        s0l, s0h = _isq(z0, z0)
        RR = _dot(R, R)
        if k:
            t = Gz @ z0
            g2, _, _, ne = CP._g(D)
            errt = _up(_up(g2 * _dot(csz, az)) + _up(k * ne))
        if self.second_order:
            T = _up((_up(_vsum(np.abs(t)) + errt) if k else 0.0) + _dot(az, ez))
            S0l, S0h = (_nsum(s0l, False), _nsum(s0h, True))
            vlo = max(vlo, _dn(_dn(max(0.0, _dn(S0l - _up(2.0 * T))) / D) + eps))
            vhi = min(vhi, _up(_up(_up(_up(S0h + _up(2.0 * T)) + RR) / D) + eps))
        if self.nc is not None and (not vlo > self.floor):
            raise Refusal('native-radicand-floor', 'var + eps below 2^-900')
        if not vlo > 0:
            raise Refusal('nonpositive-radicand', 'the variance interval reaches -eps')
        rlo, rhi = (_dn(1.0 / _up(np.sqrt(vhi))), _up(1.0 / _dn(np.sqrt(vlo))))
        v0l = _dn(_dn(_nsum(s0l, False) / D) + eps)
        v0h = _up(_up(_nsum(s0h, True) / D) + eps)
        r0l, r0h = (_dn(1.0 / _up(np.sqrt(v0h))), _up(1.0 / _dn(np.sqrt(v0l))))
        rt = 0.5 * (r0l + r0h)
        hl, hh = _imul(r0l, r0h, z0, z0)
        ch, erh = CP._mr(hl, hh)
        at = rt * rt * rt / D
        a_lo = _dn(_dn(_dn(rlo * rlo) * rlo) / D)
        a_hi = _up(_up(_up(rhi * rhi) * rhi) / D)
        drho = max(_up(rhi - rt), _up(rt - rlo))
        da = max(_up(a_hi - at), _up(at - a_lo))
        M = _up(az + R)
        MR, zR = (_dot(M, R), _dot(az, R))
        if self.second_order:
            MR, zR = (min(MR, _up(T + RR)), min(zR, T))
        E = drho * R
        if 'ln-rank-one' not in _DROP:
            E = _up(_up(E) + _up(_up(da * _up(M * MR)) + _up(at * _up(_up(R * _up(zR + RR)) + _up(az * RR)))))
        E = E if _REMAINDER else 0.0
        e = _up(_up(_up(rt * ez) + _up(at * _up(az * _dot(az, ez)))) + _up(E + erh))
        if k:
            ft = at * t
            Gh = rt * Gz - ft[:, None] * z0[None, :]
            csh = _colsum(Gh)
            sft = _vsum(np.abs(ft))
            cs1, cs2 = (_scaled_cs(csz, rt, k), _scaled_cs(sft, az, k))
            fe = _up(_up(_rnd_cs(cs1, k) + _rnd_cs(cs2, k)) + _up(_rnd_cs(csh, k) + _up(_up(_up(_ER * sft) + k * _ETA) * az)))
            e = _up(_up(e + fe) + _up(_up(at * errt) * az))
        else:
            Gh, csh = (Gz, csz)
        il, ih = _imul(rlo, rhi, zl, zh)
        h = Form(ch, Gh, e, csh)
        return (hull_choice(h, il, ih) if _REMAINDER else h, _up(az + R), rhi)

    def ln_read(self, x: Form, R):
        """FM.2-4: LayerNorm then the read y = (h * g) W + K, K = b W + c enclosed (the folded bias)."""
        h, Z, rhi = self._ln(x)
        y = lin(scale_vec(self._pr(h, 'ln1' if R is self.f['blocks'][self.Lc]['qkv'] else 'ln2'), R.g), R.W, R.absW)
        y = add_const(y, R.Klo, R.Khi)
        if self.nc is not None:
            A, D = (self.A, x.n)
            H, Hh = NB.ln_row(A, self.ln, Z, rhi, R.gabs, R.babs)
            if self.nc.js32:
                H, Hh = NB.ln_row32(A, H, Hh)
            con = A.add(CP._uplin(NB.read_weight(A, D + 1, H, Hh), R.absW), NB.read_tail(A, D + 1, R.cabs, D))
            ep = None
            if self.nc.js32:
                b, qk = (self.P.blocks[self.Lc], R is self.f['blocks'][self.Lc]['qkv'])
                g_, b_, W_, c_ = (b['ln1g'], b['ln1b'], b['caW'], b['cab']) if qk else (b['ln2g'], b['ln2b'], b['fcW'], b['fcb'])
                hl, hh = NB.ep_layernorm(x.hull(), g_, b_, self.P.eps_f)
                ep = NB.ep_linear((NB.rn32(hl), NB.rn32(hh)), np.ascontiguousarray(W_.T), c_)
            self._op = 'read'
            y = self._store(y, con, ep)
        return self._see('qkv read' if R is self.f['blocks'][self.Lc]['qkv'] else 'c_fc read', y)

    def ln_out(self, x: Form, g, b):
        """LayerNorm itself: rho(z) z * g + b (a readout's input), with its native contact (js32: stored)."""
        h, Z, rhi = self._ln(x)
        y = add_const(scale_vec(self._pr(h, 'ln_out'), g), b)
        if self.nc is not None:
            H, Hh = NB.ln_row(self.A, self.ln, Z, rhi, np.abs(g), np.abs(b))
            ep = NB.ep_layernorm(x.hull(), g, b, self.P.eps_f) if self.nc.js32 else None
            self._op = 'ln_out'
            y = self._store(y, H, ep)
        return self._see('ln_out', y)
    frees = True

    def qkv_read(self, X, R):
        """The block's qkv reads position by position: each position's keys and values are written into the block's
        head stacks as soon as they are read and its form is cut to its queries, so the block never holds a position's
        K and V twice (its peak: the stream, the queries, the stacks). promote="ops" (it promotes inside the reads,
        so the forms' symbol counts differ): the lazy stacking of `_heads`. A position given as None is a FROZEN prefix
        position: its keys and values are the supplied boxes (`prefix_kv`); `record_kv` keeps every read position's."""
        if self._ops():
            return [self._record(t, self.ln_read(x, R)) if x is not None else self._frozen(t) for t, x in enumerate(X)]
        out, D, n = ([], self.P.D, len(X))
        k0 = max([self.k] + [x.k for x in X if isinstance(x, Form)])
        GK, GV = (np.zeros((k0, n, D)), np.zeros((k0, n, D)))
        CK, EK, SK = (np.empty((n, D)), np.empty((n, D)), np.empty((n, D)))
        CV, EV, SV = (np.empty((n, D)), np.empty((n, D)), np.empty((n, D)))
        for t, x in enumerate(X):
            y = self._record(t, self.ln_read(x, R)) if x is not None else self._frozen(t)
            if y.k > k0:
                raise RuntimeError('qkv_read: a read registered symbols')
            cs = y.colsum()
            GK[:y.k, t], GV[:y.k, t] = (y.G[:, D:2 * D], y.G[:, 2 * D:])
            CK[t], EK[t], SK[t] = (y.c[D:2 * D], y.e[D:2 * D], cs[D:2 * D])
            CV[t], EV[t], SV[t] = (y.c[2 * D:], y.e[2 * D:], cs[2 * D:])
            out.append(Form(y.c[:D].copy(), np.ascontiguousarray(y.G[:, :D]), y.e[:D].copy(), cs[:D].copy()))
            del y
        RK, RV = (_up(SK + EK), _up(SV + EV))
        DH = self.P.DH
        for h in range(self.P.NH):
            b = slice(h * DH, (h + 1) * DH)
            self._kv[id(out), h] = (CK[:, b], GK[:, :, b], EK[:, b], RK[:, b], SK[:, b], CV[:, b], GV[:, :, b], EV[:, b], RV[:, b], SV[:, b])
        return out

    def _frozen(self, t):
        """THE FROZEN PREFIX (2026-10-31): position t's qkv form at this block from the supplied record -- the query
        part zero (a frozen position is never queried), its keys and values c + G_in^T tau + [-R, R]: the center, the
        coefficients of the run's INPUT symbols tau (the declared set's own parameters, the same symbols in every run
        on that set; absent for a point) and the radius of everything else, from a run that carried position t
        (`record_kv`). Sound for a causal net: a prefix position's keys and values do not depend on any later position,
        so for every input of the declared set (and every member of N) they are that run's, which its forms hold at
        the same tau; the rest of a form may always be replaced by its bound. An input symbol this run no longer
        carries (merged) moves its coefficient into the radius."""
        if self.prefix_kv is None or self.Lc not in self.prefix_kv:
            raise Refusal('frozen-prefix', f'block {self.Lc}: no prefix keys and values supplied')
        rec = self.prefix_kv[self.Lc]
        C, Rr = (rec[0], rec[1])
        D = self.P.D
        e = np.concatenate([np.zeros(D), Rr[t]])
        Gin = rec[2][t] if len(rec) > 2 and rec[2] is not None else None
        if Gin is None or not np.any(Gin):
            return Form(np.concatenate([np.zeros(D), C[t]]), np.zeros((0, 3 * D)), e, np.zeros(3 * D))
        rows = {}
        for i in range(Gin.shape[0]):
            if np.any(Gin[i]):
                j = np.flatnonzero(self.tags == i)
                if j.size:
                    rows[int(j[0])] = Gin[i]
                else:
                    e[D:] = _up(e[D:] + np.abs(Gin[i]))
        G = np.zeros((max(rows) + 1 if rows else 0, 3 * D))
        for j, g in rows.items():
            G[j, D:] = g
        return Form(np.concatenate([np.zeros(D), C[t]]), G, e)

    def _record(self, t, y: Form) -> Form:
        """`record_kv` ({L: (centers, radii, input coefficients)} by position): position t's keys and values here as
        c + G_in^T tau + [-R, R] -- the form's center, its INPUT symbols' coefficients (by input index: a symbol's tag
        >= 0) and R = sum of every other symbol's |coefficient| + its error term, rounded up."""
        if self.record_kv is not None:
            D = self.P.D
            f = y.slice(slice(D, 3 * D))
            tags = self.tags[:f.k]
            inp = np.flatnonzero(tags >= 0)
            rest = np.flatnonzero(tags < 0)
            R = _up(_colsum(f.G[rest]) + f.e) if rest.size else _up(f.e + 0.0)
            C, Rr, Gd = self.record_kv.setdefault(self.Lc, ({}, {}, {}))
            C[t], Rr[t] = (f.c.copy(), R)
            if inp.size:
                Gin = np.zeros((int(tags[inp].max()) + 1, 2 * D))
                Gin[tags[inp]] = f.G[inp]
                Gd[t] = Gin
        return y

    def _heads(self, qkv, hd):
        """The keys' and values' forms of every head stacked over positions, once per block; then the list's forms
        keep their queries only (contiguous copies), so the block holds K and V once -- in the stacks."""
        key = (id(qkv), hd)
        if key not in self._kv:
            D, DH = (self.P.D, self.P.DH)
            for h in range(self.P.NH):
                b = h * DH
                CK, GK, EK, SK = stack_rows([f.slice(slice(D + b, D + b + DH)) for f in qkv])
                CV, GV, EV, SV = stack_rows([f.slice(slice(2 * D + b, 2 * D + b + DH)) for f in qkv])
                self._kv[id(qkv), h] = (CK, GK, EK, _up(SK + EK), SK, CV, GV, EV, _up(SV + EV), SV)
            for t, f in enumerate(qkv):
                qkv[t] = Form(f.c[:D].copy(), np.ascontiguousarray(f.G[:, :D]), f.e[:D].copy(), None if f.cs is None else f.cs[:D].copy())
        return self._kv[key]

    def pattern(self, qkv, q, hd):
        P, DH = (self.P, self.P.DH)
        keys = list(P.keys(q, len(qkv)))
        nk = len(keys)
        CK, GK, EK, RK, SK = self._heads(qkv, hd)[:5]
        CK, GK, EK, RK, SK = (CK[keys], GK[:, keys], EK[keys], RK[keys], SK[keys])
        Qf = qkv[q].slice(slice(hd * DH, (hd + 1) * DH))
        cq, Gq, eq = (Qf.c, Qf.G, Qf.e)
        Rq = _up(Qf.colsum() + eq)
        g, _, _, ne = CP._g(DH)
        a0 = CK @ cq
        err = _up(_up(g * _mm(np.abs(CK), np.abs(cq))) + ne)
        k = max(Gq.shape[0], GK.shape[0])
        Ga = _pad(Gq @ CK.T, k) + _pad(GK @ cq, k) if k else np.zeros((0, nk))
        csa = _colsum(Ga) if k else np.zeros(nk)
        if k:
            mass = _up(_mm(Qf.colsum()[None, :], np.abs(CK).T)[0] + _mm(SK, np.abs(cq)))
            ge = _up(_up(g * mass) + _up(2 * k * ne))
            err = _up(_up(err + ge) + _rnd_cs(csa, k))
        quad = _up(_up(_mm(EK, np.abs(cq)) + _mm(np.abs(CK), eq)) + _mm(RK, Rq))
        a = Form(a0, Ga, _up(err + quad), csa)
        s = scale_iv(a, *self.rs)
        if self.nc is not None and (not self.nc.js32):
            ab = _mm(_up(np.abs(CK) + RK), _up(np.abs(cq) + Rq))
            s = self._cap(self._widen(s, NB.score_contact(self.A, self.sc, ab, s.mag())))
        if P.score_bias is not None:
            s = add_const(s, P.score_bias[self.Lc][hd][q, keys])
        if self.nc is not None and self.nc.js32:
            ab = _mm(_up(np.abs(CK) + RK), _up(np.abs(cq) + Rq))
            con = NB.score_contact32(self.A, self.sc, ab, a.mag(), s.mag(), store=False)
            bias = P.score_bias[self.Lc][hd][q, keys] if P.score_bias is not None else np.zeros(nk)
            ep = NB.ep_scores(Qf.hull(), (_dn(CK - RK), _up(CK + RK)), 1.0 / math.sqrt(DH), bias)
            self._op = 'scores'
            s = self._store(s, con, ep)
        s = self._pr(self._see('scores', s, q), 'scores')
        if self.nc is not None and self.nc.js32:
            pl, ph = NB.ep_softmax(s.hull(), self.nc, self.C)
            ep = (NB.rn32(pl), NB.rn32(ph))
            try:
                p = self._softmax(s)
            except Refusal as r:
                if r.code != 'softmax-size-condition':
                    raise
                p = Form.box(np.maximum(0.0, ep[0]), ep[1])
            self._op = 'softmax'
            p = self._store(p, 0.0, ep, post=True)
        else:
            p = self._softmax(s)
        return self._see('pattern', self._pr(p, 'softmax'), q)

    def _softmax(self, s: Form):
        nk = s.n
        if nk == 1:
            p = Form(np.ones(1), np.zeros((s.k, 1)), np.zeros(1), np.zeros(1))
            if self.nc is not None:
                rho, tau, _ = NB.softmax_rel(self.A, self.nc, 0.0, 1)
                p = self._widen(p, self.A.add(rho, tau) * np.ones(1))
            return p
        R = s.rad()
        slo, shi = (_dn(s.c - R), _up(s.c + R))
        plo, phi = CP._softmax_rows(slo[None], shi[None], self.C)
        plo, phi = (plo[0], phi[0])
        p0l, p0h = CP._softmax_rows(s.c[None], s.c[None], self.C)
        pt, per = CP._mr(p0l[0], p0h[0])
        d = np.maximum(_up(phi - pt), _up(pt - plo))
        E = _up(_up(d * R) + _up(_up(d * _dot(phi, R)) + _up(pt * _dot(d, R)))) if _REMAINDER else 0.0
        e = _up(_up(_up(pt * s.e) + _up(pt * _dot(pt, s.e))) + _up(E + per))
        if s.k:
            g, _, _, ne = CP._g(nk)
            t = s.G @ pt
            errt = _up(_up(g * _dot(s.colsum(), pt)) + _up(s.k * ne))
            Gp = s.G * pt - t[:, None] * pt[None, :]
            csp = _colsum(Gp)
            cs1, cs2 = (_scaled_cs(s.colsum(), pt, s.k), _scaled_cs(_vsum(np.abs(t)), pt, s.k))
            e = _up(_up(e + _up(_rnd_cs(cs1, s.k) + _rnd_cs(cs2, s.k))) + _up(_rnd_cs(csp, s.k) + _up(errt * pt)))
        else:
            Gp, csp = (s.G, np.zeros(nk))
        p = hull_choice(Form(pt, Gp, e, csp), plo, phi) if _REMAINDER else Form(pt, Gp, e, csp)
        if self.nc is not None:
            spread = _up(np.max(shi) - np.min(slo))
            rho, tau, ph = NB.softmax_rel(self.A, self.nc, spread, nk)
            if not ph <= NB.float_dn(NB.SIZE_CAP):
                raise Refusal('softmax-size-condition', 'the row spread breaks Phi <= 2^-20')
            phi_p = np.minimum(phi, _up(p.c + p.rad()))
            p = self._widen(p, self.A.add(self.A.mul(phi_p, rho), tau))
        return p

    def blend(self, p: Form, qkv, q, hd):
        keys = list(self.P.keys(q, len(qkv)))
        nk = len(keys)
        CV, GV, EV, RV, SV = self._heads(qkv, hd)[5:]
        CV, GV, EV, RV, SV = (CV[keys], GV[:, keys], EV[keys], RV[keys], SV[keys])
        DH = CV.shape[1]
        cp, Gp, ep = (p.c, p.G, p.e)
        Rp = _up(p.colsum() + ep)
        g, _, _, ne = CP._g(nk)
        z0 = cp @ CV
        err = _up(_up(g * _mm(np.abs(cp), np.abs(CV))) + ne)
        k = max(Gp.shape[0], GV.shape[0])
        if k:
            Gz = _pad(Gp @ CV, k) + _pad(np.einsum('ksd,s->kd', GV, cp), k)
            csz = _colsum(Gz)
            mass = _up(_mm(p.colsum(), np.abs(CV)) + _mm(np.abs(cp), SV))
            ge = _up(_up(g * mass) + _up(2 * k * ne))
            err = _up(_up(err + ge) + _rnd_cs(csz, k))
        else:
            Gz, csz = (np.zeros((0, DH)), np.zeros(DH))
        quad = _up(_up(_mm(np.abs(cp), EV) + _mm(ep, np.abs(CV))) + _mm(Rp, RV))
        z = Form(z0, Gz, _up(err + quad), csz)
        if self.nc is not None:
            ab = _mm(_up(np.abs(cp) + Rp), _up(np.abs(CV) + RV))
            if self.nc.js32:
                ep = NB.ep_blend(p.hull(), (_dn(CV - RV), _up(CV + RV)))
                self._op = 'blend'
                z = self._store(z, NB.dot_contact32(self.A, nk + 1, ab), ep, post=True)
            else:
                z = self._cap(self._widen(z, NB.dot_contact(self.A, nk, ab)))
        return self._see('blend', self._pr(z, 'blend'), q)

    @staticmethod
    def concat(parts):
        return concat(parts)

    def linear(self, x: Form, W, absW, b, babs):
        """y = x W + b with the native linear contact (any tree over n + 1 leaves) and, js32, the store."""
        y = lin(x, W, absW, b)
        if self.nc is not None:
            ep = NB.ep_linear(x.hull(), np.ascontiguousarray(W.T), b) if self.nc.js32 else None
            self._op = 'linear'
            y = self._store(y, NB.dot_contact(self.A, W.shape[0] + 1, self.A.add(_mm(x.mag(), absW), babs)), ep)
        return y

    def affine(self, x: Form, R):
        op = 'attn write' if R is self.f['blocks'][self.Lc]['attn'] else 'mlp write'
        if self.ptop and (not self._ops()):
            key = id(R)
            if key not in self._rows:
                self._rows[key] = R.absW.sum(axis=1)
            w = x.e * self._rows[key]
            m = min(self.ptop, int(np.count_nonzero(w)))
            if m:
                x = self._promote(x, np.argpartition(-w, m - 1)[:m], 'pre-' + op.replace(' ', '-'))
        return self._see(op, self.linear(x, R.W, R.absW, R.b, R.babs))

    def add(self, x: Form, y: Form):
        z = add(x, y)
        if self.nc is not None:
            ep = None
            if self.nc.js32:
                (xl, xh), (yl, yh) = (x.hull(), y.hull())
                ep = (xl + yl, xh + yh)
            self._op = 'add'
            z = self._store(z, NB.add_contact(self.A, z.mag()), ep)
        return self._see('add', z)

    def gelu(self, x: Form):
        lo, hi = x.hull()
        C = self.C
        if self.P.gelu_form == 'cheb':
            cof = self.P.cheb_cof
            vl, vh = CP._gelu_cheb_interval(x.c, x.c, C, cof)
            dl, dh = gelu_cheb_derivative(lo, hi, C, cof)
            il, ih = CP._gelu_cheb_interval(lo, hi, C, cof)
        else:
            vl, vh = CP._gelu_tanh_pt(x.c, C)
            dl, dh = gelu_tanh_derivative(lo, hi, C)
            il, ih = CP._gelu_tanh_interval(lo, hi, C)
        y = mean_value(x, vl, vh, dl, dh)
        if self.P.gelu_form == 'tanh' and self.second_order:
            d0 = gelu_tanh_derivative(x.c, x.c, C)
            h2 = gelu_tanh_second(*((x.c, x.c) if 'gelu-curvature-at-center' in _DROP else (lo, hi)), C)
            y2 = taylor2(x, vl, vh, *d0, *h2)
            y = y2 if 'gelu-curvature-at-center' in _DROP else pick(y, y2)
        y = hull_choice(y, il, ih) if _REMAINDER else y
        if self.nc is not None:
            if self.P.gelu_form == 'cheb':
                ep = NB.ep_gelu((lo, hi), self.P.cheb_cof, self.nc, C) if self.nc.js32 else None
                self._op = 'gelu'
                y = self._store(y, NB.gelu_cheb_contact(lo, hi, self.P.cheb_cof, self.nc, C), ep)
            else:
                y = self._cap(self._widen(y, NB.gelu_contact(self.A, self.gc, self.nc, x.mag())))
        return self._see('gelu', self._pr(y, 'gelu'))

    def _origin(self, label):
        """The tag of symbols promoted here: -2 - i for the i-th (block, operation) label (`attribute` reads it)."""
        if label is None:
            return -1
        key = f'{self.Lc:02d} {label}'
        if key not in self.origins:
            self.origins[key] = -2 - len(self.origins)
        return self.origins[key]

    def _promote(self, f: Form, idx=None, origin=None) -> Form:
        """The error term to fresh symbols, one per coordinate it touches (its residual / e is in [-1, 1]); `idx`: those
        coordinates only (the rest stays in e -- sound for any subset)."""
        idx = np.flatnonzero(f.e > 0) if idx is None else idx[f.e[idx] > 0]
        if idx.size == 0:
            return f
        k0 = self.k
        shared = 'promote-shared' in _DROP
        self._register(1 if shared else idx.size, self._origin(origin))
        G = np.zeros((self.k, f.n))
        G[:f.k] = f.G
        G[k0 + (np.zeros(idx.size, np.int64) if shared else np.arange(idx.size)), idx] = f.e[idx]
        cs = f.colsum().copy()
        cs[idx] = _up(cs[idx] + f.e[idx])
        e = f.e.copy()
        e[idx] = 0.0
        return Form(f.c, G, e, cs)

    def _pr(self, f: Form, origin=None) -> Form:
        """promote="ops": every nonlinear primitive's error term (its remainder and roundings) to fresh symbols
        BEFORE the next read, which would otherwise wrap it as a box (e |W| per output); the read then carries it
        exactly and the decision's read cancels across it. Other policies: unchanged."""
        return self._promote(f, None, origin) if self._ops() else f

    def _ops(self):
        """promote="ops" in this block: everywhere, or from block `ops_from` on (the last block reads one position)."""
        return self.promote == 'ops' or (self.ops_from is not None and self.Lc >= self.ops_from)

    def mid(self, xa: Form, q):
        return self._promote(xa, None, 'attn-residual') if self.promote in ('half', 'ops') else xa

    def _weights(self, L, X):
        """Each stream coordinate's weight in the reduction. With the decision's stream Jacobian J_L (`jac`): its
        column l1 norm sum_j |J_ji| -- exactly the first-order effect on the decision's read of merging a symbol's
        coefficient there into its box hull. Without: the next block's LayerNorm-read sensitivity rho_t |g_i| sum_j
        |W_ij|. A tightness choice only."""
        if self.jac is not None and L in self.jac and (self.weight != 'ln'):
            cw = np.abs(self.jac[L]).sum(axis=0)
            D = X[0].n
            return [cw[t * D:(t + 1) * D] + 1e-300 for t in range(len(X))]
        nxt = self.f['blocks'][L + 1]
        s = nxt['qkv'].gabs * nxt['qkv'].absW.sum(axis=1) + nxt['fc'].gabs * nxt['fc'].absW.sum(axis=1)
        out = []
        for f in X:
            z = f.c - f.c.mean()
            out.append(s / math.sqrt(float(np.dot(z, z)) / f.n + self.P.eps_f))
        return out

    def reduce(self, X, budget: int, w):
        """Order reduction of the forms X to at most `budget` symbols: `reduce_forms`, the tags kept in step."""
        X, keep = reduce_forms(X, budget, w)
        self.tags = self.tags[keep]
        self.k = len(keep)
        return X

    def end_block(self, L, X):
        """REDUCE, THEN PROMOTE: keep at most K - (the stream's coordinates) symbols by weight, merge the rest into
        the error term, then promote every error term (unless `promote="none"`) -- so merged mass re-enters as one
        symbol per coordinate (its box hull) and never as an error term the next reads would wrap."""
        if self.observe is not None:
            self.observe(L, 'residual', X)
        k = self.k
        N = sum((f.n for f in X))
        if self.crit is not None and L in self.crit:
            A, Pm = self.crit[L] if isinstance(self.crit[L], tuple) else (self.crit[L], None)
            budget = max(0, self.K - N - A.shape[0])
            keep = select_symbols(X, budget, self._weights(L, X) if budget and k > budget else None)
            X, n_new = project_merge(X, keep, A, Pm, consume=True)
            self.tags = np.concatenate([self.tags[keep], np.full(n_new, -1, np.int64)])
            self.k = len(keep) + n_new
        else:
            X = [f.padded(k) for f in X]
            budget = max(0, self.K - (N if self.promote != 'none' else 0))
            if k > budget:
                X = self.reduce(X, budget, self._weights(L, X) if budget else None)
            if self.promote != 'none':
                X = [self._promote(f, None, 'block-end') for f in X]
        if self.trace is not None:
            wmax = max((float(np.max(2 * f.rad())) for f in X))
            emax = max((float(np.max(f.e)) for f in X))
            self.trace.blocks.append({'block': L, 'residual_width': wmax, 'error_term_max': emax, 'symbols': self.k, 'seconds': round(time.time() - self._t0, 1)})
        return X

    def logits_read(self, x: Form, top: int, chunk: int=8192):
        """FM.14/19 at the read position for a GPT-2-form readout: the pair margins (top, u) for every u as forms --
        the symbols cancel exactly in logit_top - logit_u -- each reduced to its interval. Returns (mlo, mhi) [V],
        the top column +inf / -inf, and the margin forms' first-order part on the input symbols (`input_coef`
        [n_tagged, V] when asked)."""
        P = self.P
        R = self.f['lnf']
        h, Z, rhi = self._ln(x)
        Y = scale_vec(self._pr(h, 'ln_f'), P.lnfg)
        U = P.U
        D, V = (U.shape[1], U.shape[0])
        g, _, _, ne = CP._g(D)
        aU = np.abs(U)
        cl = U @ Y.c
        cle = _up(_up(g * _mm(aU, np.abs(Y.c))) + ne)
        el = _mm(aU, Y.e)
        colY = Y.colsum() if Y.k else np.zeros(D)
        gle = _up(_up(g * _mm(aU, colY)) + _up(Y.k * ne))
        if self.nc is not None:
            A = self.A
            H, Hh = NB.ln_row(A, self.ln, Z, rhi, R.gabs, R.babs)
            Cv = A.add(CP._uplin(A.add(H, A.mul(A.c(NB.gamma(D)), Hh)), R.absW), A.c(D * NB.ETA))
            Cv = Cv[0] if np.ndim(Cv) > 1 else Cv
        else:
            Cv = np.zeros(V)
        gt = Y.G @ U[top] if Y.k else np.zeros(0)
        mlo, mhi = (np.empty(V), np.empty(V))
        self.margin_center, self.margin_radius = (np.empty(V), np.empty(V))
        for s in range(0, V, chunk):
            sl = slice(s, min(V, s + chunk))
            Gl = Y.G @ U[sl].T if Y.k else np.zeros((0, sl.stop - s))
            Gm = gt[:, None] - Gl
            cm = cl[top] - cl[sl]
            if Y.k:
                csm = _colsum(Gm)
                rad = _up(csm + _rnd_cs(csm, Y.k))
            else:
                rad = np.zeros(sl.stop - s)
            rad = _up(rad + _up(_up(el[top] + el[sl]) + _up(_up(cle[top] + cle[sl]) + _up(gle[top] + gle[sl]))))
            rad = _up(_up(rad + _rnd(cm)) + _up(Cv[top] + Cv[sl]))
            Klo = _dn(R.Klo[top] - R.Khi[sl])
            Khi = _up(R.Khi[top] - R.Klo[sl])
            if P.readout_bias is not None:
                rb = P.readout_bias
                Klo, Khi = (_dn(Klo + _dn(rb[top] - rb[sl])), _up(Khi + _up(rb[top] - rb[sl])))
            mlo[sl], mhi[sl] = (_dn(_dn(cm - rad) + Klo), _up(_up(cm + rad) + Khi))
            self.margin_center[sl], self.margin_radius[sl] = (cm + 0.5 * (Klo + Khi), _up(rad + _up(0.5 * (Khi - Klo))))
        mlo[top], mhi[top] = (_INF, -_INF)
        self._last = (Y, gt)
        return (mlo, mhi)

    def attribute(self, top: int, u: int) -> dict:
        """After `logits_read`: the pair margin (top, u)'s symbol radius split by ORIGIN -- sum |coefficient| over the
        symbols of each tag: "input" (the declared set's parameters: the margin's first-order variation over the set,
        not error), each "block op" label (the symbols that operation's promoted error term became -- its remainder,
        roundings and native contact once promoted), "merged" (symbols made by an order reduction, tag -1); plus the
        margin form's error part "error terms". A measurement of where the width sits (a diagnostic, not a bound)."""
        Y, gt = self._last
        a = gt - (Y.G @ self.P.U[u] if Y.k else np.zeros(0))
        tags = self.tags[:Y.k]
        names = {v: k for k, v in self.origins.items()}
        out = {}
        ab = np.abs(a)
        for code in np.unique(tags):
            lab = 'input' if code >= 0 else 'merged' if code == -1 else names.get(int(code), str(int(code)))
            out[lab] = out.get(lab, 0.0) + float(ab[tags == code].sum())
        out['error terms'] = float(self.margin_radius[u] - ab.sum())
        return out

    def input_coefficients(self, top: int, rivals):
        """After `logits_read`: the margin forms' coefficients on the surviving input symbols, [n_inputs_kept, |rivals|],
        with the input coordinate of each row (the first-order part a, against r grad m)."""
        Y, gt = self._last
        tagged = np.flatnonzero(self.tags[:Y.k] >= 0)
        Gm = gt[tagged, None] - Y.G[tagged] @ self.P.U[list(rivals)].T
        return (self.tags[tagged], Gm)

def blas_check(seed: int=0, trials: int=6) -> Verdict:
    """EVIDENCE for (Z0) on this host, never proof: planted products G W through the same BLAS path, each entry's
    exact rational value against the result; every error within gamma_n |G| |W| + n eta."""
    rng = np.random.default_rng(seed)
    worst = Fraction(0)
    for t in range(trials):
        k, n, m = (3 + t, 64 * (t + 1), 5)
        G = rng.standard_normal((k, n)) * 2.0 ** rng.integers(-30, 30, size=(k, n))
        W = rng.standard_normal((n, m))
        P = G @ W
        for i in range(k):
            for j in range(m):
                ex = sum((Fraction(float(G[i, l])) * Fraction(float(W[l, j])) for l in range(n)), Fraction(0))
                bnd = NB.gamma(n) * sum((abs(Fraction(float(G[i, l])) * Fraction(float(W[l, j]))) for l in range(n)), Fraction(0)) + n * NB.ETA
                worst = max(worst, abs(Fraction(float(P[i, j])) - ex) / bnd)
    return decide('premise-check+written-theorem', "(Z0) the host's dgemm within Higham's gamma_n bound on planted products", {'worst_error_over_bound': worst}, [('every entry within its bound', 'worst_error_over_bound', '<=', 1)], 'evidence for the premise at planted products, not a proof of it')

def _kind(native):
    return 'affine-form-enclosure' if native is None else 'native-affine-form-enclosure'

def _notes(native, K, promote):
    base = f"affine forms (zonotopes), at most {K} symbols, promotion '{promote}'; PREMISE (Z0) ASSUMED, NOT CHECKED: the host's BLAS products and numpy reductions are summation trees of IEEE binary64 operations"
    return base + ('; ' + native.notes() if native is not None else '')

def enclose_affine(P, X0, read_pos, native=None, start: int=0, top=None, K: int=4096, promote: str='half', trace: Trace | None=None, ledger=None, rivals=None, observe=None, jac=None, crit=None, weight: str='auto', second_order: bool=False, promote_top: int=0, ops_from=None, frozen: int=0, prefix_kv=None, record_kv=None, readout: bool=True, attribute=None):
    """The affine-form backend on one input: X0 a list over positions of `Form`s (or float boxes (lo, hi)) entering
    block `start`. A GPT-2-form readout at read_pos: returns a dict with the pair margins (top, u) for every u
    (`margin_lo`, `margin_hi`; the top column +inf / -inf), `top`, the ledger, and with `rivals` the margins' input
    coefficients. `top` None: the center's own argmax. `crit` ({L: A_L}, `decision_basis`): the block ends at those L
    reduce by the projected merge (`project_merge`) instead of reduce-then-promote; `weight` "ln" selects the kept
    symbols by the next block's LayerNorm-read sensitivity even with `jac` (the hull's weights; the read directions
    are then held by the merge); `second_order`: the tanh GELU by `taylor2` and LayerNorm's |z0 . delta| from the form;
    `promote_top` m: before each attention and MLP write, the m input coordinates of largest e_i sum_j |W_ij| promoted
    (the partial "ops": the wrap's heaviest terms carried, the symbol count bounded); `ops_from` L: "ops" from block L
    on (the last block runs at the read position only, so "ops" there costs one position's symbols).
    THE FROZEN PREFIX (2026-10-31, causal nets): `record_kv` (a dict) receives, per block, the outward hull of every
    carried position's keys and values -- a point run of a prefix alone records them; `frozen` s with `prefix_kv`
    (that record) carries only positions s.. (X0[:s] None): the frozen positions' keys and values are read as those
    boxes at every block, so the run's cost is that of the positions carried. `jac` and `crit` then index the carried
    positions' coordinates only. That the record is the same prefix's (the same tokens at the same positions, the same
    semantics) is checked by `PrefixRecord.bind`, which returns `prefix_kv`. The record keeps each position's
    INPUT-symbol coefficients (the declared set's parameters), so a run on the same set may freeze positions that
    depend on them: the first-order dependence crosses the cut exactly and only the rest is boxed (THE POSITION SWEEP:
    one carried position per run). `readout=False`:
    no FM.14/19 read (a sweep's stage), the result holds the read position's residual form. `attribute` (rivals): each
    pair margin's radius split by the origin of its symbols (`_Zono.attribute`).
    A Refusal propagates (one input: the refusal is its result)."""
    led = ledger if ledger is not None else CP.Ledger()
    if frozen and (prefix_kv is None or any((x is not None for x in X0[:frozen]))):
        raise Refusal('frozen-prefix', "frozen positions are None in X0 and need the prefix run's keys and values")
    be = _Zono(P, native, led, len(X0), K, promote, trace, observe, jac, crit, weight, second_order, promote_top, ops_from, prefix_kv, record_kv)
    with np.errstate(invalid='ignore', over='ignore'):
        x = CP._forward(be, P, X0, read_pos, start, frozen) if frozen else CP._forward(be, P, X0, read_pos, start)
        if not readout:
            return {'residual': x, 'ledger': led, 'symbols': be.k}
        if top is None:
            z = x.c - x.c.mean()
            y = z / math.sqrt(float(np.dot(z, z)) / x.n + P.eps_f) * P.lnfg + P.lnfb
            top = int(np.argmax(P.U @ y + (P.readout_bias if P.readout_bias is not None else 0.0)))
        mlo, mhi = be.logits_read(x, int(top))
    out = {'top': int(top), 'margin_lo': mlo, 'margin_hi': mhi, 'ledger': led, 'symbols': be.k, 'margin_center': be.margin_center, 'margin_radius': be.margin_radius}
    if rivals is not None:
        out['input_tags'], out['input_coef'] = be.input_coefficients(int(top), rivals)
    if attribute is not None:
        out['attribution'] = {int(u): be.attribute(int(top), int(u)) for u in attribute}
    return out

def affine_verdict(res: dict, native=None, K: int=4096, promote: str='half', notes: str='', rivals=None) -> Verdict:
    """The decision on one input set: every pair margin's lower end > 0 (against every other token, or the declared
    `rivals`), every component verdict holding."""
    riv = np.ones(res['margin_lo'].shape[0], bool)
    if rivals is not None:
        riv[:] = False
        riv[list(rivals)] = True
    riv[res['top']] = False
    m = res['margin_lo'][riv]
    least = float(np.min(np.where(np.isfinite(m), m, -np.inf)))
    em = {'min_margin_lo': Fraction(least) if np.isfinite(least) else Fraction(-1), 'nonfinite_margins': Fraction(int(np.sum(~np.isfinite(m)))), 'failed_component_verdicts': Fraction(len(res['ledger'].failed)), 'premise_blas_tree': Fraction(1), 'symbols_kept_max': Fraction(K)}
    if native is not None:
        em.update(native.premises())
    return decide(_kind(native), 'RC-law/L-affine-form: FM.1-14 composed over affine forms, FM.19 pair margins as forms', em, [('every pair margin positive', 'min_margin_lo', '>', 0), ('every margin finite', 'nonfinite_margins', '==', 0), ('every component verdict holds', 'failed_component_verdicts', '==', 0)], (notes + '; ' if notes else '') + _notes(native, K, promote))

class PrefixRecord:
    """The keys and values runs recorded (`enclose_affine(record_kv=)`), by block and position, with the identity that
    binds them: the tokens they cover (`ids`), the semantics (`native`) and the declared cell they may depend on
    (`cells`, any JSON value). `L`: {block: {position: (C [2D], R [2D], the input coefficients [k_in, 2D] or None)}}."""

    def __init__(self, ids, native: bool, cells=None, L=None, meta=None):
        self.ids, self.native, self.cells = ([int(i) for i in ids], bool(native), cells)
        self.L = {} if L is None else L
        self.meta = meta

    def copy(self) -> 'PrefixRecord':
        return PrefixRecord(self.ids, self.native, self.cells, {L: dict(d) for L, d in self.L.items()})

    def absorb(self, rkv) -> 'PrefixRecord':
        """A run's `record_kv` (per block: centers, radii, input coefficients, each by position) into this record."""
        for L, tup in rkv.items():
            C, R = (tup[0], tup[1])
            Gd = tup[2] if len(tup) > 2 else {}
            d = self.L.setdefault(int(L), {})
            for t in C:
                d[int(t)] = (np.asarray(C[t]), np.asarray(R[t]), None if Gd.get(t) is None else np.asarray(Gd[t]))
        return self

    @staticmethod
    def key(ids, native: bool, cells, depends: bool, upto: int) -> str:
        """A record's identity: the tokens 0..upto-1, the semantics and -- when a position before upto depends on the
        declared cell (`depends`) -- the cell. Records of one identity are interchangeable."""
        dep = cells if depends else []
        h = hashlib.sha256(json.dumps([list(map(int, ids[:upto])), bool(native), dep, upto]).encode()).hexdigest()
        return f'rec_{upto:02d}_{h[:16]}'

    def bind(self, ids, s: int, native: bool, cells, depends: bool, n_blocks: int) -> dict:
        """THE BINDING, then `prefix_kv` {L: (C [s, 2D], R [s, 2D], G [s, k_in, 2D] or None)} for positions 0..s-1. It
        refuses (`frozen-prefix-binding`) unless the record's tokens equal the run's on 0..s-1; a native record serves a
        native run (a native enclosure also holds F_R, never the converse); when a position before s depends on the
        declared cell (`depends`), the record was made on the SAME cell (its input coefficients are the run's
        symbols); and every prefix position is recorded at each of the n_blocks blocks, finite."""
        if self.ids[:s] != [int(i) for i in ids[:s]]:
            raise Refusal('frozen-prefix-binding', f"the record's tokens differ from the run's on positions 0..{s - 1}")
        if native and (not self.native):
            raise Refusal('frozen-prefix-binding', 'a real-program record cannot bound the native class')
        if depends and self.cells != cells:
            raise Refusal('frozen-prefix-binding', "a switched position lies in the prefix: the record must be the cell's")
        out = {}
        for L in range(n_blocks):
            d = self.L.get(L, {})
            if any((t not in d for t in range(s))):
                raise Refusal('frozen-prefix-binding', f'block {L}: a prefix position was not recorded')
            C = np.stack([d[t][0] for t in range(s)])
            R = np.stack([d[t][1] for t in range(s)])
            if not (np.all(np.isfinite(C)) and np.all(np.isfinite(R))):
                raise Refusal('frozen-prefix-binding', f'block {L}: a non-finite prefix box')
            kin = max([0] + [d[t][2].shape[0] for t in range(s) if d[t][2] is not None])
            G = None
            if kin:
                G = np.zeros((s, kin, C.shape[1]))
                for t in range(s):
                    if d[t][2] is not None:
                        G[t, :d[t][2].shape[0]] = d[t][2]
            out[L] = (C, R, G)
        return out

    def save(self, path, meta=None):
        """`path`.npz (per block: the positions T_L, centers C_L, radii R_L, input coefficients G_L) and `path`.json
        (the identity and `meta`), the archive written then renamed."""
        arrs = {}
        for L, d in self.L.items():
            ts = sorted(d)
            arrs[f'T_{L}'] = np.asarray(ts)
            arrs[f'C_{L}'] = np.stack([d[t][0] for t in ts])
            arrs[f'R_{L}'] = np.stack([d[t][1] for t in ts])
            kin = max([0] + [d[t][2].shape[0] for t in ts if d[t][2] is not None])
            if kin:
                G = np.zeros((len(ts), kin, arrs[f'C_{L}'].shape[1]))
                for i, t in enumerate(ts):
                    if d[t][2] is not None:
                        G[i, :d[t][2].shape[0]] = d[t][2]
                arrs[f'G_{L}'] = G
        tmp = str(path) + '.tmp.npz'
        np.savez(tmp, **arrs)
        os.replace(tmp, str(path) + '.npz')
        Path(str(path) + '.json').write_text(json.dumps({'ids': self.ids, 'native': self.native, 'cells': self.cells, **(meta or {})}, indent=1, default=str))

    @classmethod
    def load(cls, path) -> 'PrefixRecord':
        meta = json.loads(Path(str(path) + '.json').read_text())
        z = np.load(str(path) + '.npz')
        blocks = sorted((int(k[2:]) for k in z.files if k.startswith('T_')))
        rec = cls(meta['ids'], meta['native'], meta['cells'], meta=meta)
        for L in blocks:
            G = z[f'G_{L}'] if f'G_{L}' in z else None
            rec.L[L] = {int(t): (z[f'C_{L}'][i], z[f'R_{L}'][i], None if G is None else G[i]) for i, t in enumerate(z[f'T_{L}'])}
        return rec

def relu(x: Form) -> Form:
    """ReLU per coordinate on its hull [l, u] (the zonotope relaxation): u <= 0 gives 0, l >= 0 the identity, else
    relu(x) = lam x + r(x) with r(x) = relu(x) - lam x in [0, mu] on [l, u] (mu >= max(-lam l, (1 - lam) u), any
    float lam in [0, 1]), so relu(x) = lam x + mu/2 +- mu/2."""
    lo, hi = x.hull()
    dead, live = (hi <= 0, lo >= 0)
    cross = ~dead & ~live
    lam = np.where(live, 1.0, np.where(dead, 0.0, np.clip(hi / np.where(cross, hi - lo, 1.0), 0.0, 1.0)))
    mu = np.where(cross, np.maximum(_up(-lam * lo), _up(_up(1.0 - lam) * hi)), 0.0)
    c = x.c * lam + 0.5 * mu
    G = x.G * lam
    cs = _scaled_cs(x.colsum(), lam, x.k)
    e = _up(_up(_up(x.e * lam) + _up(0.5 * mu)) + _up(_rnd(c) + (_rnd_cs(cs, x.k) if x.k else 0.0)))
    c, e = (np.where(dead, 0.0, c), np.where(dead, 0.0, e))
    G[:, dead] = 0.0
    return Form(c, G, e, np.where(dead, 0.0, cs))

def mul(x: Form, y: Form) -> Form:
    """The elementwise product x * y (a gate times a proposal) as a bilinear form: with x = c_x + a, y = c_y + b,
    |a| <= R_x, |b| <= R_y, xy = c_x c_y + (c_x G_y + c_y G_x) eps + [c_x d_y + c_y d_x + a b], the bracket bounded by
    |c_x| e_y + |c_y| e_x + R_x R_y (the quadratic term, second order in the radii). The float rounding of the center
    and of the three operations per coefficient is enclosed into e."""
    k = max(x.k, y.k)
    Gx, Gy = (_pad(x.G, k), _pad(y.G, k))
    c = x.c * y.c
    G = Gx * y.c + Gy * x.c
    cs = _colsum(G) if k else np.zeros(c.shape[0])
    e = _up(_up(np.abs(x.c) * y.e) + _up(np.abs(y.c) * x.e))
    if _REMAINDER:
        e = _up(e + _up(x.rad() * y.rad()))
    e = _up(e + _rnd(c))
    if k:
        a1, a2 = (_scaled_cs(x.colsum(), y.c, k), _scaled_cs(y.colsum(), x.c, k))
        e = _up(_up(e + _up(_ER * _up(a1 + a2))) + _up(_rnd_cs(cs, k) + k * _ETA))
    return Form(c, G, e, cs)

def scale_ivec(x: Form, lo, hi) -> Form:
    """x * s elementwise for s_i in [lo_i, hi_i] (enclosed constants, e.g. a batch norm's g / sqrt(v + eps)):
    s~ = mid, the rest (s - s~) x into e."""
    lo, hi = (np.asarray(lo, np.float64), np.asarray(hi, np.float64))
    s, ds = CP._mr(lo, hi)
    c, G = (x.c * s, x.G * s)
    cs = _scaled_cs(x.colsum(), s, x.k)
    e = _up(_up(_up(x.e * np.abs(s)) + _up(ds * x.mag())) + _up(_rnd(c) + (_rnd_cs(cs, x.k) if x.k else 0.0)))
    return Form(c, G, e, cs)

def select(x: Form, idx) -> Form:
    """x[idx]: a slice, a broadcast or a gather (an index map; exact)."""
    idx = np.asarray(idx, np.int64)
    return Form(x.c[idx], x.G[:, idx], x.e[idx], None if x.cs is None else x.cs[idx])

def form_margins(Lw: Form, iw, forms_r, idx_r):
    """Pair margins logit_w - logit_r as forms reduced to intervals: Lw a form holding the winner's logit at index
    iw; forms_r[j] holds rival j's logit at idx_r[j]. The shared symbols cancel exactly. Returns (lo, hi) arrays."""
    k = max([Lw.k] + [f.k for f in forms_r])
    gw = _pad(Lw.G, k)[:, iw]
    Gr = np.stack([_pad(f.G, k)[:, i] for f, i in zip(forms_r, idx_r)], axis=1) if forms_r else np.zeros((k, 0))
    cr = np.array([f.c[i] for f, i in zip(forms_r, idx_r)])
    er = np.array([f.e[i] for f, i in zip(forms_r, idx_r)])
    Gm = gw[:, None] - Gr
    cm = Lw.c[iw] - cr
    csm = _colsum(Gm) if k else 0.0
    rad = _up(_up(_up(csm + _rnd_cs(csm, k)) if k else 0.0) + _up(_up(Lw.e[iw] + er) + _rnd(cm)))
    return (_dn(cm - rad), _up(cm + rad))

def enclose_affine_rows(P, X0, native=None, K: int=4096, promote: str='half', trace: Trace | None=None, ledger=None, observe=None, head=None):
    """A declared net with a per-row readout (`read_pos=None`): every row's final LayerNorm, then the readout rows U
    with its bias, as forms (D4); `head` = (fc1 W [H, D], b, fc2 W [1, H], b) adds the pooled value head (the mean
    of the LayerNorm rows, fc1, ReLU, fc2) as one form. Returns (logit forms per row, value form or None, backend)."""
    led = ledger if ledger is not None else CP.Ledger()
    be = _Zono(P, native, led, len(X0), K, promote, trace, observe)
    with np.errstate(invalid='ignore', over='ignore'):
        X = CP._forward(be, P, X0, None, 0)
        if observe is not None:
            observe(P.L - 1, 'residual', X)
        Ys = [be.ln_out(x, P.lnfg, P.lnfb) for x in X]
        UT = np.ascontiguousarray(P.U.T)
        rb = P.readout_bias if P.readout_bias is not None else np.zeros(P.V)
        logits = [be.linear(y, UT, np.abs(UT), rb, np.abs(rb)) for y in Ys]
        value = None
        if head is not None:
            W1, b1, W2, b2 = (np.asarray(a, np.float64) for a in head)
            n = len(Ys)
            acc = Ys[0]
            for y in Ys[1:]:
                acc = add(acc, y)
            pool = scale_vec(acc, np.full(acc.n, 1.0 / n))
            if native is not None:
                con = NB.dot_contact(be.A, n, _vsum(np.stack([y.mag() for y in Ys]), axis=0))
                ep = None
                if native.js32:
                    hs = [y.hull() for y in Ys]
                    sl, sh = NB.ep_sum((np.stack([h[0] for h in hs]), np.stack([h[1] for h in hs])), axis=0)
                    ep = (sl / n, sh / n)
                pool = be._store(pool, be.A.add(be.A.mul(be.A.c(Fraction(1, n)), con), be.A.c(NB.HALF_ETA)), ep)
            h1 = relu(be.linear(pool, np.ascontiguousarray(W1.T), np.abs(W1.T), b1, np.abs(b1)))
            value = be.linear(h1, np.ascontiguousarray(W2.T), np.abs(W2.T), b2, np.abs(b2))
    return (logits, value, be)

def _torch_mirror(P, start: int, read_pos):
    """The real program's FM.1-14 graph from block `start` as a torch float64 function of the residual stream
    X [n, D] entering it, returning the ln_f output (the LayerNorm with its g and b) at read_pos. A GPT-2-form block
    (causal, no score bias, eps 1e-5, the tanh or erf GELU) is the backend's certified torch mirror
    (`backends.gpt2_torch`: its attention and MLP halves, tied to the recon by `--chain-check`); the declared departures
    (bidirectional, a score bias, the engine GELU's printed formula, another eps) are written here op for op."""
    torch = _wb_import_optional('torch', extra='torch')
    from ..backends.gpt2_torch import _attn_half, _gelu_erf_t, _gelu_new_t, _ln_t, _mlp_out, _mlp_pre
    T = lambda a: torch.as_tensor(np.asarray(a, np.float64))
    blocks = [{k: T(v) for k, v in b.items()} for b in P.blocks[start:]]
    for w in blocks:
        w['ln1w'], w['ln2w'] = (w['ln1g'], w['ln2g'])
    bias = None if P.score_bias is None else [T(b) for b in P.score_bias[start:]]
    D, NH, DH, eps = (P.D, P.NH, P.DH, P.eps_f)
    lnfg, lnfb = (T(P.lnfg), T(P.lnfb))
    cof = P.cheb_cof
    gpt2_form = P.causal and bias is None and (eps == 1e-05) and (P.gelu_form != 'cheb')
    ln = lambda x, g, b: _ln_t(x, g, b, eps)

    def gelu(x):
        if P.gelu_form == 'tanh':
            return _gelu_new_t(x)
        if P.gelu_form == 'erf':
            return _gelu_erf_t(x)
        z = torch.abs(x) / math.sqrt(2.0)
        t = 2.0 / (2.0 + z)
        ty = 4.0 * t - 2.0
        d = dd = torch.zeros_like(x)
        for j in range(len(cof) - 1, 0, -1):
            d, dd = (ty * d - dd + cof[j], d)
        c = t * torch.exp(-z * z + 0.5 * (cof[0] + ty * d) - dd)
        erf = torch.where(x >= 0, 1.0 - c, c - 1.0)
        return 0.5 * x * (1.0 + erf)

    def fn(X, deltas=None):
        """deltas: a list of [n, D] perturbations added to each block's output but the last (the stream taps)."""
        n = X.shape[0]
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1) if P.causal else None
        for L, w in enumerate(blocks):
            if gpt2_form:
                X = _attn_half(X, w, mask, D, NH, DH)
                X = _mlp_out(X, _mlp_pre(X, w), w, gelu)
            else:
                h = ln(X, w['ln1g'], w['ln1b'])
                qkv = h @ w['caW'] + w['cab']
                Q = qkv[:, :D].view(n, NH, DH)
                K = qkv[:, D:2 * D].view(n, NH, DH)
                V = qkv[:, 2 * D:].view(n, NH, DH)
                s = torch.einsum('qhd,khd->hqk', Q, K) / math.sqrt(DH)
                if bias is not None:
                    s = s + bias[L][:, :n, :n]
                if mask is not None:
                    s = s.masked_fill(mask.unsqueeze(0), float('-inf'))
                z = torch.einsum('hqk,khd->qhd', torch.softmax(s, dim=-1), V).reshape(n, D)
                X = X + z @ w['apW'] + w['apb']
                X = X + gelu(ln(X, w['ln2g'], w['ln2b']) @ w['fcW'] + w['fcb']) @ w['pjW'] + w['pjb']
            if deltas is not None and L < len(deltas):
                X = X + deltas[L]
        return ln(X[read_pos], lnfg, lnfb)
    return fn

def stream_jacobians(P, X_in, read_pos: int, start: int=0):
    """{L: J_L}: the Jacobian [D, n D] of the ln_f output at read_pos with respect to the residual stream LEAVING
    block L (L = start .. P.L - 2), at the declared point X_in entering block `start` -- the directions the decision
    reads, for the subspace order reduction (a tightness input; soundness never rests on it). One vectorized
    reverse sweep through `_torch_mirror`'s graph with a zero perturbation added after each block."""
    torch = _wb_import_optional('torch', extra='torch')
    n, D = np.asarray(X_in).shape
    Ls = list(range(start, P.L - 1))
    if not Ls:
        return {}
    fn = _torch_mirror(P, start, read_pos)
    X = torch.as_tensor(np.asarray(X_in, np.float64))
    with torch.enable_grad():
        zs = tuple((torch.zeros(n * D, dtype=torch.float64) for _ in Ls))
        Js = torch.autograd.functional.jacobian(lambda *d: fn(X, [z.view(n, D) for z in d]), zs, vectorize=True)
    return {L: J.detach().numpy() for L, J in zip(Ls, Js)}

def decision_basis(P, X_in, read_pos: int, top: int, p: int=64, start: int=0, jac=None, rtol: float=1e-09, pivot: bool=False):
    """{L: A_L [p', n D]} for the projected merge: at the stream leaving block L, an orthonormal basis of the margin
    gradients d m_u / d X_L = (U_top - U_u) J_L of the p rivals u closest at the declared point (the mirror's
    margins), by a QR in order of closeness -- so the closest rival's gradient is A_L's first row up to scale and
    each next one adds one direction (dropped where its new part is below rtol of the largest). Returns (the basis,
    the rivals). `pivot`: each entry is (A_L, P_L) with P_L = E_pi (A_L[:, pi])^-1 on p' pivot coordinates (a QR with
    column pivoting) -- a right inverse of A_L like A_L^T, so `project_merge` holds the same reads, but its
    per-coordinate symbols differ from the axis only at the pivots (the hull's inflation confined there). A tightness
    input; soundness never rests on it."""
    torch = _wb_import_optional('torch', extra='torch')
    jac = stream_jacobians(P, X_in, read_pos, start) if jac is None else jac
    y = _torch_mirror(P, start, read_pos)(torch.as_tensor(np.asarray(X_in, np.float64))).detach().numpy()
    lg = P.U @ y + (P.readout_bias if P.readout_bias is not None else 0.0)
    m0 = lg[top] - lg
    m0[top] = np.inf
    riv = np.argsort(m0, kind='stable')[:p]
    Wd = P.U[top][None, :] - P.U[riv]
    out = {}
    for L, J in jac.items():
        Q, R = np.linalg.qr((Wd @ J).T)
        d = np.abs(np.diag(R))
        A = np.ascontiguousarray(Q[:, d > rtol * d.max()].T)
        if pivot:
            sl = _wb_import_optional('scipy.linalg', extra='symbolic')
            piv = sl.qr(A, mode='r', pivoting=True)[1][:A.shape[0]]
            Pm = np.zeros((A.shape[1], A.shape[0]))
            Pm[piv] = np.linalg.inv(A[:, piv])
            out[L] = (A, Pm)
        else:
            out[L] = A
    return (out, riv)

def margin_jacobian(P, X_in, read_pos: int, start: int, top: int, center_margins=None, chunk: int=4096):
    """d m_u / d X for every rival u at the declared point X_in [n, D] entering block `start` (the real program;
    FM.23 and FM.154-156 composed, by torch float64 autograd through `_torch_mirror`). Returns a dict: m0 [V] the
    margins at the point (top column +inf), l1 [V] = ||grad m_u||_1 (top column +inf), r1 = min_u m0_u / l1_u (the
    first-order radius of the L-inf ball), its arg rival, and the jacobian J [D, n D] of the ln_f output.
    `center_margins` (the affine composition's center margins, [V]) are tied to m0 or it raises."""
    torch = _wb_import_optional('torch', extra='torch')
    fn = _torch_mirror(P, start, read_pos)
    X = torch.as_tensor(np.asarray(X_in, np.float64))
    with torch.enable_grad():
        J = torch.autograd.functional.jacobian(lambda z: fn(z.view(X.shape)), X.reshape(-1), vectorize=True)
        y = fn(X)
    J, y = (J.detach().numpy(), y.detach().numpy())
    U = P.U
    lg = U @ y + (P.readout_bias if P.readout_bias is not None else 0.0)
    m0 = lg[top] - lg
    V = U.shape[0]
    l1 = np.empty(V)
    gt = U[top] @ J
    for s in range(0, V, chunk):
        sl = slice(s, min(V, s + chunk))
        l1[sl] = np.abs(gt[None, :] - U[sl] @ J).sum(axis=1)
    m0[top], l1[top] = (np.inf, np.inf)
    r = np.where(np.arange(V) == top, np.inf, m0 / l1)
    u = int(np.argmin(r))
    if center_margins is not None:
        cm = np.asarray(center_margins, np.float64)
        sel = np.isfinite(cm) & np.isfinite(m0)
        tie = float(np.max(np.abs(cm[sel] - m0[sel]))) if sel.any() else 0.0
        if tie > 1e-06 * max(1.0, float(np.max(np.abs(m0[np.isfinite(m0)])))):
            raise RuntimeError(f"margin_jacobian: the mirror's margins differ from the composition's by {tie:.3e}")
    return {'m0': m0, 'l1': l1, 'r1': float(r[u]), 'r1_rival': u, 'J': J, 'grad_top_rival': gt - U[u] @ J, 'fn': fn}

def probe_corner(mj: dict, X_in, r: float, P, top: int):
    """EVIDENCE, not a bound: the mirror's margin of the r1 rival at the worst first-order corner X - r sign(grad);
    returns (margin there, first-order prediction m0 - r ||grad||_1, the observed second-order remainder)."""
    torch = _wb_import_optional('torch', extra='torch')
    u = mj['r1_rival']
    gvec = mj['grad_top_rival']
    Xc = np.asarray(X_in, np.float64).reshape(-1) - r * np.sign(gvec)
    y = mj['fn'](torch.as_tensor(Xc.reshape(np.asarray(X_in).shape))).detach().numpy()
    lg = P.U @ y + (P.readout_bias if P.readout_bias is not None else 0.0)
    m = float(lg[top] - lg[u])
    pred = float(mj['m0'][u] - r * mj['l1'][u])
    return (m, pred, m - pred)
