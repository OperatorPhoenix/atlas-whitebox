"""ledger/majorant_deep.py — the deep composed majorant as a certified recurrence
(DEEP_COMPOSED_RECURRENCE_S50, frozen before this source; WALL_AUDIT_S50 §2's felled E18
depth wall + its build rider).

The admitted family: a depth-Dp stack of erf-GELU MLP blocks with the perturbation confined
to the FIRST block's input-side parameters (the affine C2 base — z̈ ≡ 0 REFUSED otherwise)
and everything downstream FIXED. Per level, per coordinate, the recurrence carries
(interval enclosure, derivative-supremum bounds k ≤ 4):

  linear step      exact signed-endpoint interval arithmetic + |M| row contraction
  activation step  the k ≤ 4 Bell tables with (C1) interval-restricted suprema, plus
                   sup|φ'| by the same endpoint+critical-point rule (φ''s critical set is
                   exactly {±√2}) and the EXACT φ-image via the certified-bracket z*
                   (the unique root of φ' — sign-verified bisection, width ≤ 1e-13)

VACUITY IS A REPORTED NUMBER (napkin 20e): the record always carries per-level radii, the
bound-growth trace, and vacuity_ratio = A·K^(1)/(Σ|c_i|·rad(I_i)); a certified-but-vacuous
bound on an instance is a fact about that instance, disclosed. Pure numpy; no model.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple
import numpy as np
from .majorant import gelu_derivative_bounds
_SQRT2 = math.sqrt(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)

def _pdf(a):
    return math.exp(-0.5 * a * a) / _SQRT_2PI

def _Phi(a):
    return 0.5 * (1.0 + math.erf(a / _SQRT2))

def gelu(a):
    """erf-GELU phi(a) = a * Phi(a) (FM.257's activation), scalar."""
    return float(a) * _Phi(float(a))

def gelu_d1(a):
    """phi'(a) = Phi(a) + a * pdf(a), scalar."""
    a = float(a)
    return _Phi(a) + a * _pdf(a)

def _zstar_bracket(tol=1e-14):
    """The certified bracket for z* (the unique root of phi'; phi'' = pdf*(2-a^2) > 0 on
    (-sqrt2, sqrt2), so phi' is strictly increasing there and the root in [-1, -0.5] is
    unique). Sign change verified at the initial bracket; bisection to `tol` width."""
    lo, hi = (-1.0, -0.5)
    flo, fhi = (gelu_d1(lo), gelu_d1(hi))
    if not flo < 0.0 < fhi:
        raise AssertionError('z* bracket sign change lost — the certificate premise failed')
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if gelu_d1(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return (lo, hi)
_ZSTAR_LO, _ZSTAR_HI = _zstar_bracket()

def gelu_d1_sup(interval: Optional[Tuple[float, float]]=None) -> float:
    """EXACT sup|phi'| on the closed interval (or globally): endpoint + interior
    critical-point evaluation; phi''s critical set is exactly {±√2} (roots of phi'')."""
    if interval is None:
        cands = [_SQRT2, -_SQRT2]
    else:
        lo, hi = (float(interval[0]), float(interval[1]))
        if not lo <= hi:
            raise ValueError(f'interval must be ordered; got ({lo}, {hi})')
        cands = [lo, hi] + [c for c in (_SQRT2, -_SQRT2) if lo < c < hi]
    return max((abs(gelu_d1(c)) for c in cands))

def gelu_image(lo: float, hi: float) -> Tuple[float, float]:
    """The EXACT image of [lo, hi] under phi: phi decreases on (-inf, z*), increases on
    (z*, inf), so the max is at an endpoint and the min is at z* iff z* is interior (the
    certified bracket stands in for the transcendental point; its ≤ 1e-13 width contributes
    below fp grain at these magnitudes)."""
    lo, hi = (float(lo), float(hi))
    if not lo <= hi:
        raise ValueError(f'interval must be ordered; got ({lo}, {hi})')
    top = max(gelu(lo), gelu(hi))
    if lo < _ZSTAR_LO and hi > _ZSTAR_HI:
        bot = min(gelu(_ZSTAR_LO), gelu(_ZSTAR_HI))
    else:
        bot = min(gelu(lo), gelu(hi))
    return (bot, top)

def _phi_sups(lo: float, hi: float, K: int) -> List[float]:
    """[S1..SK]: interval-restricted sup|phi^(m)| via gelu_d1_sup + (C1)."""
    gb = gelu_derivative_bounds((lo, hi))
    sups = [gelu_d1_sup((lo, hi)), gb.sup_d2, gb.sup_d3, gb.sup_d4]
    return sups[:K]

def _faa_di_bruno(S: Sequence[float], b: Sequence[float], K: int) -> List[float]:
    """The k ≤ 4 Bell tables: bounds on sup|d^k phi(z(α))| from S_m = sup|phi^(m)| and
    b_j >= sup|z^(j)| (DEEP_COMPOSED_RECURRENCE_S50 §2, coefficients of d^4(phi∘z))."""
    b1 = b[0]
    b2 = b[1] if K >= 2 else 0.0
    b3 = b[2] if K >= 3 else 0.0
    b4 = b[3] if K >= 4 else 0.0
    out = [S[0] * b1]
    if K >= 2:
        out.append(S[1] * b1 ** 2 + S[0] * b2)
    if K >= 3:
        out.append(S[2] * b1 ** 3 + 3.0 * S[1] * b1 * b2 + S[0] * b3)
    if K >= 4:
        out.append(S[3] * b1 ** 4 + 6.0 * S[2] * b1 ** 2 * b2 + S[1] * (4.0 * b1 * b3 + 3.0 * b2 ** 2) + S[0] * b4)
    return out

def _linear_interval(M: np.ndarray, lo: np.ndarray, hi: np.ndarray, bias: np.ndarray):
    """Exact signed-endpoint interval arithmetic through a fixed linear map + bias."""
    Mp = np.maximum(M, 0.0)
    Mn = np.minimum(M, 0.0)
    out_lo = Mp @ lo + Mn @ hi + bias
    out_hi = Mp @ hi + Mn @ lo + bias
    return (out_lo, out_hi)

@dataclass(frozen=True)
class DeepLayer:
    """One fixed downstream block: z = W·h + b_in; h_next = V·phi(z) (V may be identity)."""
    W: np.ndarray
    b_in: np.ndarray
    V: np.ndarray

@dataclass(frozen=True)
class DeepMajorant:
    K: int
    A: float
    K_phi: Tuple[float, ...]
    per_level_radius: Tuple[float, ...]
    per_level_bound1: Tuple[float, ...]
    vacuity_ratio: float
    enclosure_lo: np.ndarray
    enclosure_hi: np.ndarray
    depth: int

def deep_majorant(z0: np.ndarray, zdot: np.ndarray, V1: np.ndarray, layers: Sequence[DeepLayer], c: np.ndarray, A: float, *, K: int=3, base_curvature: Optional[np.ndarray]=None) -> DeepMajorant:
    """The certified deep composed majorant on the admitted family (the frozen page §1):
    level 1 = the affine C2 base (z0 + α·ż through phi then the fixed V1); levels 2.. =
    fixed blocks. Returns the margin bounds K_phi^(1..K) for phi_m(α) = cᵀh_Dp(α) over
    α ∈ [−A, A], with the enclosure and the vacuity disclosure. A nonzero `base_curvature`
    is REFUSED (the affine premise is a checked domain condition, never a linearization)."""
    if base_curvature is not None and float(np.abs(np.asarray(base_curvature)).max()) != 0.0:
        raise ValueError('non-affine base path REFUSED: the admitted family requires z̈ ≡ 0 (COMPOSED_ONELAYER_TREE_S50 §1 / DEEP_COMPOSED_RECURRENCE_S50 §1)')
    if not 1 <= int(K) <= 4:
        raise ValueError('K must be in 1..4')
    K = int(K)
    A = float(A)
    if A <= 0.0:
        raise ValueError('A must be positive')
    z0 = np.asarray(z0, dtype=np.float64)
    zdot = np.asarray(zdot, dtype=np.float64)
    V1 = np.asarray(V1, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    n1 = z0.size
    g_lo = np.empty(n1)
    g_hi = np.empty(n1)
    g_b = np.zeros((K, n1))
    for i in range(n1):
        zl, zh = (z0[i] - A * abs(zdot[i]), z0[i] + A * abs(zdot[i]))
        g_lo[i], g_hi[i] = gelu_image(zl, zh)
        S = _phi_sups(zl, zh, K)
        for k in range(1, K + 1):
            g_b[k - 1, i] = S[k - 1] * abs(zdot[i]) ** k
    h_lo, h_hi = _linear_interval(V1, g_lo, g_hi, np.zeros(V1.shape[0]))
    h_b = np.abs(V1) @ g_b.T
    radii = [float(np.max(0.5 * (h_hi - h_lo)))]
    b1s = [float(np.max(h_b[:, 0]))]
    for layer in layers:
        W = np.asarray(layer.W, dtype=np.float64)
        b_in = np.asarray(layer.b_in, dtype=np.float64)
        V = np.asarray(layer.V, dtype=np.float64)
        z_lo, z_hi = _linear_interval(W, h_lo, h_hi, b_in)
        z_b = np.abs(W) @ h_b
        nz = z_lo.size
        g_lo = np.empty(nz)
        g_hi = np.empty(nz)
        g_b = np.zeros((nz, K))
        for i in range(nz):
            g_lo[i], g_hi[i] = gelu_image(z_lo[i], z_hi[i])
            S = _phi_sups(z_lo[i], z_hi[i], K)
            g_b[i, :] = _faa_di_bruno(S, list(z_b[i, :]) + [0.0] * (4 - K), K)
        h_lo, h_hi = _linear_interval(V, g_lo, g_hi, np.zeros(V.shape[0]))
        h_b = np.abs(V) @ g_b
        radii.append(float(np.max(0.5 * (h_hi - h_lo))))
        b1s.append(float(np.max(h_b[:, 0])))
    K_phi = tuple((float(np.abs(c) @ h_b[:, k]) for k in range(K)))
    diam_bound = float(np.abs(c) @ (0.5 * (h_hi - h_lo)))
    vac = float(A * K_phi[0] / diam_bound) if diam_bound > 0.0 else float('inf')
    return DeepMajorant(K=K, A=A, K_phi=K_phi, per_level_radius=tuple(radii), per_level_bound1=tuple(b1s), vacuity_ratio=vac, enclosure_lo=h_lo, enclosure_hi=h_hi, depth=1 + len(layers))

def deep_point_derivatives(z0: np.ndarray, zdot: np.ndarray, V1: np.ndarray, layers: Sequence[DeepLayer], c: np.ndarray, alpha: float, *, K: int=3) -> Tuple[float, ...]:
    """The EXACT margin derivatives at a point alpha (the same recurrence with point values
    — validation machinery for the gate, exact arithmetic, never the bound)."""
    from .majorant import gelu_d2, gelu_d3, gelu_d4
    K = int(K)
    z = z0 + alpha * zdot
    n1 = z.size
    vals = np.array([gelu(zi) for zi in z])
    ders = np.zeros((n1, K))
    for i in range(n1):
        d = [gelu_d1(z[i]), float(gelu_d2(z[i])), float(gelu_d3(z[i])), float(gelu_d4(z[i]))]
        for k in range(1, K + 1):
            ders[i, k - 1] = d[k - 1] * zdot[i] ** k
    h = V1 @ vals
    hd = V1 @ ders
    for layer in layers:
        W = np.asarray(layer.W, float)
        V = np.asarray(layer.V, float)
        zz = W @ h + np.asarray(layer.b_in, float)
        zd = W @ hd
        nvals = np.array([gelu(zi) for zi in zz])
        nders = np.zeros_like(zd)
        for i in range(zz.size):
            d = [gelu_d1(zz[i]), float(gelu_d2(zz[i])), float(gelu_d3(zz[i])), float(gelu_d4(zz[i]))]
            b1 = zd[i, 0]
            b2 = zd[i, 1] if K >= 2 else 0.0
            b3 = zd[i, 2] if K >= 3 else 0.0
            nders[i, 0] = d[0] * b1
            if K >= 2:
                nders[i, 1] = d[1] * b1 ** 2 + d[0] * b2
            if K >= 3:
                nders[i, 2] = d[2] * b1 ** 3 + 3.0 * d[1] * b1 * b2 + d[0] * b3
            if K >= 4:
                b4 = zd[i, 3]
                nders[i, 3] = d[3] * b1 ** 4 + 6.0 * d[2] * b1 ** 2 * b2 + d[1] * (4.0 * b1 * b3 + 3.0 * b2 ** 2) + d[0] * b4
        h = V @ nvals
        hd = V @ nders
    c = np.asarray(c, float)
    return tuple((float(c @ hd[:, k]) for k in range(K)))
