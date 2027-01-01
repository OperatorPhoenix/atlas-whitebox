"""recovered/coupling_spectrum.py -- THE WEIGHTS-ONLY COUPLING SPECTRUM OF A LAYER PAIR (A-line Plan 3 Part B, item
R3A/B5; lane P3D, 2026-11-22; `relic/docs/working/neon-plan3-2026-11-22/PLAN_3R.md` section 2, statements S-B.1 to S-B.5;
the gate is `--coupling-spectrum-check`).

THE OBJECT. An upstream write set, an MLP's down columns d_i (i < m1; `backend.mlp_neuron_writes` rows), and a downstream
read set, the next MLP's gate or up rows folded through its pre-MLP norm gain and centred iff that norm centres,
r_j = P (gamma * W_in[j]) (j < m2; `readers.neuron_controller`'s folded read axis before its unit scaling). The block

    C[j, i] = <d_i, r_j> / (|d_i| |r_j|)          (m2 x m1; `readers.reader_relative_chart`'s coupling with r = ghat, signed)

is M = R^ D^, R^ the unit rows and D^ the unit columns. Plan 3's C_gate and C_up are its two reads. M is never formed at
scale and no randomized factorization is run: the whole spectrum is a d x d problem.

WHAT IT COMPUTES (an exact read, or an outward enclosure of one; a float program only nominates):
  writes, reads, side   one side of a block: the exact rows x_k, the enclosed squared norms |P x_k|^2 and the zero rows
                        dropped (an undefined direction); `reads` folds gamma under `readout.folded_rows`' premise
                        (refused `gram-inexact` past 53 significant bits, so every folded word is exact in binary64)
  sides_from_backend    both sides of a layer pair through the backend's own accessors (mlp_neuron_writes, mlp_in_proj or
                        mlp_up_proj, mlp_norm): a resident model, or the store shim below
  gram                  G = sum_k P x_k x_k^T P / |P x_k|^2 (d x d), enclosed entry by entry: the box rows w_k x_k[a] by
                        `readout.box_matmul` against the exact X^T (premise Z0), symmetrized, centred as an interval matrix
  spectrum       S-B.1  EVERY eigenvalue of G_D G_R, which are the squared singular values of M with d - rank(M) zeros
                        (Sylvester: P3R-COUPLING-SYLVESTER, CLOSED by Matrix.det_one_add_mul_comm), as the symmetric
                        d x d matrix F^T G_R F with F F^T ~ G_D; each eigenvalue enclosed (THE ENCLOSURE below);
                        `reverse.spectral_upper` gives the top an independent sound upper end
  second_moment  S-B.2  mean C^2 = |M|_F^2 / (m1 m2) = tr(G_D G_R) / (m1 m2) (P3R-COUPLING-FRO), enclosed: the block's
                        own reference; `nominators` prints Plan 3's z = C sqrt(d_eff) and its Marchenko-Pastur edge beside it
  exact_edge            a named edge's C^2 as an exact rational from the stored words (integers; no float), its sign
  edge_rank      S-B.3  a named edge's C, C over the block RMS, and its rank by |C| over all m1 m2 entries with ties
                        typed: float32 nominates slab by slab (premise Z0 at binary32), float64 enclosures re-read the
                        band, exact integers decide what is left
  nominate              the float32 slab scan's largest |C| (Plan 3's regime 1), nominators to hand to edge_rank
  edge_coefficient S-B.4 the raw coupling K = <d_i, P (gamma * W_in[j])> as an exact rational and the edge term
                        a_i K / sigma (`record_store.step_account`'s gate coefficient times its source's activation): under the
                        source's gauge (u_i, d_i) -> (c u_i, d_i / c) K moves as 1/c and the term does not
                        (P3R-EDGE-TERM-GAUGE); the normalized C is invariant by construction and cannot fail that cell
  named_block           lambda_max(M_s M_s^T) of a named sub-block in exact rationals: the generalized congruence
                        L diag(|P r_j|^2) - K diag(1/|d_i|^2) K^T >= 0 certified by
                        `construct/symmetric_spectral.upper_from_congruence`, the lower end a Rayleigh quotient
  StoreModel     S-B.5  WALL19 W9's shim: the HF module tree over `recovered/streaming.SafetensorsStore`, each `.weight` one
                        `store.get` (an exact widening), so the backend's accessors and the readers run on stored weights unchanged
  scan_pair      S-B.5  one layer pair: G_D from L1's down matrix, then each read's G_R from L2's gate or up matrix and its
                        post_attention_layernorm gain, one layer's matrices resident at a time
  store_edges    S-B.5  named edges across layers read exactly from the store (store.get for the down columns, store.rows for
                        the read rows), no block formed: the 18-neuron table's route

THE ENCLOSURE (S-B.1). G_D and G_R lie in boxes (gram). F = V diag(sqrt(max(lambda, 0))) from the float eigenpairs of
G_D's midpoint. For the exact A = F F^T: |lambda_k(G_D G_R) - lambda_k(F^T G_R F)| <= |G_R|_2 |A - G_D|_2 (Weyl, the
two being G_R^(1/2) A G_R^(1/2) and G_R^(1/2) G_D G_R^(1/2) up to similarity), with A's box from box_matmul and |G_R|_2
bounded through its box (a nonnegative matrix's norm, below). S = F^T G_R F lies in a box (two box_matmul products), so lambda_k moves at most |radius|_2 from its
midpoint S_m (Weyl). On S_m with float eigenpairs (theta, Q): B = Q^T S_m Q and Q^T Q lie in boxes, so
|lambda_k(B) - theta_k| <= |B - diag(theta)|_2 (Weyl) and lambda_k(B) = t_k lambda_k(S_m) with t_k in
[1 - delta, 1 + delta], delta >= |Q^T Q - I|_2 (Ostrowski). Every norm is a nonnegative matrix's, bounded by the
smaller of its Frobenius norm and sqrt(max row sum x max column sum); every step is rounded outward.

PREMISES. (Z0) of `mechanics/developments/RECOVERED_COMPUTATION_PREMISES.md` (readout's): the host's BLAS products and
numpy's sums are summation trees of IEEE operations, binary64 for every enclosure and binary32 for the nominating slab
products of edge_rank and nominate; (A1) for the outward rounding. The exact tiers (exact_edge, the rank's last tier,
named_block) have none.

BLIND CLASS AND NONCLAIMS. A read is about the weights handed in (the backend's binding). It says nothing about whether
any input drives an edge: the realized term is step_account's, at a recorded input. The attention heads are not sources
here (`reader_relative_chart` reads the heads' dominant OV writes; its `head_ov_subspace` materializes [V, NH, d], 134 GB a
layer at Llama-3.1-8B: a build there). z, the Marchenko-Pastur edge and a top eigenvalue's size relative to them are
nominators and decide nothing (R3; runbook 0.1's A15 clause): the decision is the exact spectrum, the exact second moment
and the exact rank. Plan 3's edge (sqrt(m1) + sqrt(m2)) / sqrt(d_eff) is the iid-entries edge; for m1, m2 > d the block is
a product of two Grams of rank at most d, so that edge is not the bulk's.
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import json
import math
import time
from dataclasses import dataclass
from fractions import Fraction
from math import lcm
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence
import numpy as np
Refusal = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Refusal', extra='optional')
from . import composer as CP
NB = _wb_import_optional('atlas_whitebox.recovered.native_bounds', extra='optional')
from . import readout as RO
from . import reverse as RV
_up, _dn = (CP._up, CP._dn)
U64 = 2.0 ** (-53)
U32 = 2.0 ** (-24)
ETA32 = 2.0 ** (-149)

@dataclass(frozen=True)
class Side:
    """One side of a block: the exact rows `X` ([m, d] float64; a stored word, or an exact product of two), whether the
    read centres them (P, a LayerNorm read), the bounds `nsq_lo`, `nsq_hi` of |P x_k|^2, the original row index of each
    kept row and the rows dropped as zero (an undefined direction)."""
    X: np.ndarray
    center: bool
    nsq_lo: np.ndarray
    nsq_hi: np.ndarray
    index: np.ndarray
    dropped: tuple
    name: str = 'side'

    @property
    def m(self) -> int:
        return int(self.X.shape[0])

    @property
    def d(self) -> int:
        return int(self.X.shape[1])

    def pos(self, k: int) -> int:
        """The kept position of original row k (refused when k was dropped or is outside the side)."""
        p = int(np.searchsorted(self.index, int(k)))
        if p >= self.index.size or int(self.index[p]) != int(k):
            raise Refusal('not-in-side', f'{self.name}: row {k} is dropped or outside 0..{self.m + len(self.dropped) - 1}')
        return p

def _sumsq_bounds(X: np.ndarray) -> tuple:
    """Per-row bounds of sum_a x_a^2: the computed sum of the computed squares lies within gamma_(d+1) of the exact one
    (the dot-product bound; Z0 for the tree), so the exact sum is in [s / (1 + g), s / (1 - g)], rounded outward."""
    s = np.einsum('ij,ij->i', X, X)
    _, inv, inv1p, _ = CP._g(X.shape[1] + 1)
    return (np.maximum(0.0, _dn(s * inv1p)), _up(s * inv))

def _centred_sumsq_bounds(X: np.ndarray) -> tuple:
    """Per-row bounds of |P x|^2 = |x|^2 - (sum x)^2 / d (exact), from the two sums' bounds."""
    n_lo, n_hi = _sumsq_bounds(X)
    s_lo, s_hi = CP._sum_bounds(X)
    a = np.where((s_lo <= 0) & (s_hi >= 0), 0.0, np.minimum(np.abs(s_lo), np.abs(s_hi)))
    b = np.maximum(np.abs(s_lo), np.abs(s_hi))
    d = X.shape[1]
    return (np.maximum(0.0, _dn(n_lo - _up(_up(b * b) / d))), _up(n_hi - _dn(_dn(a * a) / d)))

def side(X, center: bool=False, name: str='side') -> Side:
    """A side from exact rows X [m, d] (refused: not a finite matrix of at least two columns, or no row survives)."""
    X = np.asarray(X, np.float64)
    if X.ndim != 2 or X.shape[0] < 1 or X.shape[1] < 2:
        raise Refusal('shape', f'{name}: rows [m, d] with d >= 2, got {X.shape}')
    if not np.isfinite(X).all():
        raise Refusal('non-finite-weight', f'{name}: a stored weight is not finite')
    X = np.ascontiguousarray(X)
    lo, hi = (_centred_sumsq_bounds if center else _sumsq_bounds)(X)
    keep = lo > 0
    if not keep.any():
        raise Refusal('empty-side', f'{name}: every row is zero under its read')
    if not keep.all():
        X = np.ascontiguousarray(X[keep])
    return Side(X, bool(center), lo[keep], hi[keep], np.flatnonzero(keep), tuple((int(i) for i in np.flatnonzero(~keep))), str(name))

def writes(rows, name: str='writes') -> Side:
    """The write side: rows [m1, d], one write d_i a row (`mlp_neuron_writes`' first element), never centred."""
    return side(rows, False, name)

def reads(W_rows, gamma, center: bool, name: str='reads') -> Side:
    """The read side: the folded rows gamma * W_in[j] (W_rows [m2, d], one neuron's read a row), centred iff `center`.
    Refused (`gram-inexact`, `readout.folded_rows`' premise) unless the stored significands of W and gamma sum to at most
    53 bits, so every folded word is one exact IEEE multiplication (bfloat16, binary16 and binary32 words qualify)."""
    W = np.asarray(W_rows, np.float64)
    g = np.asarray(gamma, np.float64).ravel()
    if W.ndim != 2 or W.shape[1] != g.size:
        raise Refusal('shape', f'{name}: W [m2, d] and gamma [d], got {W.shape} and {g.shape}')
    bw, bg = (RO._sig_bits_max(W), RO._sig_bits_max(g))
    if bw + bg > 53:
        raise Refusal('gram-inexact', f'{name}: significands {bw} + {bg} bits > 53: gamma * W is not exact in binary64')
    return side(W * g, center, name)

def sides_from_backend(backend, model, L1: int, L2: int, read: str='gate') -> tuple:
    """(writes of MLP L1, the `read` of MLP L2) through the backend's accessors: mlp_neuron_writes(L1)[0], then
    mlp_in_proj(L2) (the gate) or mlp_up_proj(L2) (the up) transposed, folded by mlp_norm(L2)'s gain and centred iff
    that norm centres."""
    D = writes(backend.mlp_neuron_writes(model, L1)[0], f'L{L1}.down')
    return (D, reads_from_backend(backend, model, L2, read))

def reads_from_backend(backend, model, L2: int, read: str='gate') -> Side:
    if read == 'gate':
        W = backend.mlp_in_proj(model, L2)
    elif read == 'up':
        if not hasattr(backend, 'mlp_up_proj'):
            raise Refusal('no-up-read', f'{type(backend).__name__} has no up projection')
        W = backend.mlp_up_proj(model, L2)
    else:
        raise Refusal('unknown-read', f"{read}: 'gate' or 'up'")
    gamma, center, _eps = backend.mlp_norm(model, L2)
    return reads(np.asarray(W, np.float64).T, gamma, bool(center), f'L{L2}.{read}')

def _symmetric(lo, hi) -> tuple:
    """The box of a symmetric matrix intersected with its transpose (the represented matrix is symmetric)."""
    lo, hi = (np.maximum(lo, lo.T), np.minimum(hi, hi.T))
    if np.any(lo > hi):
        raise Refusal('box-empty', 'a symmetric box and its transpose do not meet')
    return (lo, hi)

def _centre_box_matrix(lo, hi) -> tuple:
    """P G P for every symmetric G in [lo, hi] (P = I - 1 1^T / d): G_ab - m_a - m_b + mu, the means as intervals."""
    d = lo.shape[0]
    rlo, rhi = (CP._sum_bounds(lo)[0], CP._sum_bounds(hi)[1])
    mlo, mhi = (_dn(rlo / d), _up(rhi / d))
    glo = float(_dn(CP._sum_bounds(mlo[None, :])[0][0] / d))
    ghi = float(_up(CP._sum_bounds(mhi[None, :])[1][0] / d))
    return (_dn(_dn(_dn(lo - mhi[:, None]) - mhi[None, :]) + glo), _up(_up(_up(hi - mlo[:, None]) - mlo[None, :]) + ghi))

def gram(S: Side) -> tuple:
    """(lo, hi) [d, d]: outward bounds of G = sum_k P x_k x_k^T P / |P x_k|^2 for every unit weight in its interval, the
    exact G among them. The box rows Y[a, k] = w_k x_k[a] against the exact X^T through `readout.box_matmul` (Z0)."""
    w_lo, w_hi = (_dn(1.0 / S.nsq_hi), _up(1.0 / S.nsq_lo))
    XT = np.ascontiguousarray(S.X.T)
    pos = XT >= 0
    ylo = np.where(pos, _dn(XT * w_lo), _dn(XT * w_hi))
    yhi = np.where(pos, _up(XT * w_hi), _up(XT * w_lo))
    del pos
    lo, hi = RO.box_matmul(XT, np.abs(XT), ylo, yhi)
    del ylo, yhi, XT
    if S.center:
        lo, hi = _centre_box_matrix(lo, hi)
    return _symmetric(lo, hi)

def _row_sums_up(E) -> np.ndarray:
    return CP._nsum(E, True)

def nonneg_norm2_up(E) -> float:
    """An upper bound of |E|_2 for an entrywise nonnegative matrix E (so of |X|_2 for every |X| <= E): the smaller of the
    Frobenius norm and sqrt(max row sum x max column sum), rounded up."""
    E = np.asarray(E, np.float64)
    if E.size == 0:
        return 0.0
    fro = RV.fro_up(E)
    r = float(np.max(_row_sums_up(E)))
    c = float(np.max(_row_sums_up(np.ascontiguousarray(E.T))))
    return float(min(fro, float(_up(math.sqrt(float(_up(r * c)))))))

def _box_rad(lo, hi, ref) -> np.ndarray:
    """max(hi - ref, ref - lo), rounded up: |X - ref| <= it for every X in the box."""
    return np.maximum(_up(hi - ref), _up(ref - lo))

def spectrum(GD: tuple, GR: tuple, top: int=16) -> dict:
    """Every eigenvalue of G_D G_R (the squared singular values of M, then zeros), each in [lo, hi], descending.

    Returns {values_lo, values_hi, values_mid [d], factor (|G_R|_2 |A - G_D|_2), product_radius, eig_residual,
    orthogonality, pad, top_upper (spectral_upper's independent end for lambda_1), directions [top, d] (the write-side
    residual directions F q_k of the top modes: nominated, unit), seconds}."""
    t0 = time.perf_counter()
    Dlo, Dhi = GD
    Rlo, Rhi = GR
    d = Dlo.shape[0]
    if Dlo.shape != (d, d) or Rlo.shape != (d, d):
        raise Refusal('shape', f'two d x d Grams, got {Dlo.shape} and {Rlo.shape}')
    Dm, Dr = CP._mr(Dlo, Dhi)
    Rm, Rr = CP._mr(Rlo, Rhi)
    lam, V = np.linalg.eigh(Dm)
    F = np.ascontiguousarray(V * np.sqrt(np.maximum(lam, 0.0)))
    del V
    aF = np.abs(F)
    Alo, Ahi = RO.box_matmul(F, aF, F, F)
    nA = nonneg_norm2_up(np.maximum(_up(Ahi - Dlo), _up(Dhi - Alo)))
    del Alo, Ahi, aF
    nR = float(_up(nonneg_norm2_up(np.abs(Rm)) + nonneg_norm2_up(Rr)))
    factor = float(_up(nR * nA))
    FT = np.ascontiguousarray(F.T)
    aFT = np.abs(FT)
    Ylo, Yhi = RO.box_matmul(FT, aFT, Rlo, Rhi)
    Slo, Shi = RO.box_matmul(FT, aFT, np.ascontiguousarray(Ylo.T), np.ascontiguousarray(Yhi.T))
    del Ylo, Yhi, aFT
    Slo, Shi = _symmetric(Slo, Shi)
    Sm, Sr = CP._mr(Slo, Shi)
    del Slo, Shi
    rS = nonneg_norm2_up(Sr)
    del Sr
    theta, Q = np.linalg.eigh(Sm)
    QT = np.ascontiguousarray(Q.T)
    aQT = np.abs(QT)
    Plo, Phi = RO.box_matmul(QT, aQT, Sm, Sm)
    Blo, Bhi = RO.box_matmul(QT, aQT, np.ascontiguousarray(Plo.T), np.ascontiguousarray(Phi.T))
    del Plo, Phi
    Blo, Bhi = _symmetric(Blo, Bhi)
    eB = nonneg_norm2_up(_box_rad(Blo, Bhi, np.diag(theta)))
    del Blo, Bhi
    Olo, Ohi = RO.box_matmul(QT, aQT, QT, QT)
    delta = nonneg_norm2_up(_box_rad(Olo, Ohi, np.eye(d)))
    del Olo, Ohi, aQT
    if not delta < 0.5:
        raise Refusal('eigenbasis-defect', f'|Q^T Q - I|_2 <= {delta:.3e} is not below 1/2')
    blo, bhi = (_dn(theta - eB), _up(theta + eB))
    one_m, one_p = (float(_dn(1.0 - delta)), float(_up(1.0 + delta)))
    slo = np.where(blo >= 0, _dn(blo / one_p), _dn(blo / one_m))
    shi = np.where(bhi >= 0, _up(bhi / one_m), _up(bhi / one_p))
    pad = float(_up(rS + factor))
    lo = np.maximum(0.0, _dn(slo - pad))
    hi = np.maximum(0.0, _up(shi + pad))
    order = np.argsort(-theta, kind='stable')
    k = int(min(max(int(top), 0), d))
    Y = F @ Q[:, order[:k]]
    Y = (Y / (np.linalg.norm(Y, axis=0, keepdims=True) + 1e-300)).T
    top_upper = float(_up(_up(RV.spectral_upper(Sm) + rS) + factor))
    return {'d': int(d), 'values_lo': lo[order], 'values_hi': hi[order], 'values_mid': theta[order], 'factor': factor, 'product_radius': rS, 'eig_residual': float(eB), 'orthogonality': float(delta), 'pad': pad, 'top_upper': top_upper, 'directions': Y, 'seconds': round(time.perf_counter() - t0, 3)}

def separated(spec: dict, k: int) -> bool:
    """The top k eigenvalues are certified apart from the rest: lambda_k's lower end above lambda_(k+1)'s upper end."""
    lo, hi = (spec['values_lo'], spec['values_hi'])
    if not 1 <= k < lo.size:
        raise Refusal('rank-range', f'k = {k} outside 1..{lo.size - 1}')
    return bool(lo[k - 1] > hi[k])

def plane_alignment(spec: dict, k: int, basis) -> np.ndarray:
    """|P_basis y_q| for the top k nominated directions y_q (basis [b, d] orthonormal rows): a float diagnostic of where
    the top modes write, never a decision."""
    B = np.asarray(basis, np.float64)
    Y = spec['directions'][:k]
    return np.linalg.norm(Y @ B.T, axis=1)

def _interval_sum(lo, hi) -> tuple:
    """Bounds of the exact sum of a d x d matrix lying entrywise in [lo, hi]: rows, then the row bounds."""
    rlo, rhi = (CP._sum_bounds(lo)[0], CP._sum_bounds(hi)[1])
    return (float(CP._sum_bounds(rlo[None, :])[0][0]), float(CP._sum_bounds(rhi[None, :])[1][0]))

def second_moment(GD: tuple, GR: tuple, m1: int, m2: int) -> dict:
    """tr(G_D G_R) = |M|_F^2 = sum C^2 and the block's mean square tr(G_D G_R) / (m1 m2), enclosed (G_D, G_R symmetric,
    so the trace is sum_ab G_D[a, b] G_R[a, b]: midpoint products with their rounding, plus the radii's terms).
    Returns {trace_lo, trace_hi, mean_lo, mean_hi, rms_lo, rms_hi}."""
    Dm, Dr = CP._mr(*GD)
    Rm, Rr = CP._mr(*GR)
    t = Dm * Rm
    at = np.abs(t)
    plo, phi = (_dn(t - _up(2.0 * U64 * at)), _up(t + _up(2.0 * U64 * at)))
    rad = _up(_up(_up(np.abs(Dm) * Rr) + _up(Dr * np.abs(Rm))) + _up(Dr * Rr))
    lo, hi = _interval_sum(_dn(plo - rad), _up(phi + rad))
    n = int(m1) * int(m2)
    mlo, mhi = (float(_dn(max(lo, 0.0) / n)), float(_up(hi / n)))
    return {'trace_lo': lo, 'trace_hi': hi, 'mean_lo': mlo, 'mean_hi': mhi, 'rms_lo': float(_dn(math.sqrt(mlo))), 'rms_hi': float(_up(math.sqrt(mhi)))}

def nominators(m1: int, m2: int, d: int, center: bool) -> dict:
    """Plan 3's two nominators, printed beside the exact reads and deciding nothing: d_eff (d - 1 iff the read centres),
    the per-entry z = C sqrt(d_eff) (`z(C)`), and the iid Marchenko-Pastur edge (sqrt(m1) + sqrt(m2)) / sqrt(d_eff), its
    square and Plan 3's 1.15 threshold in eigenvalue units."""
    d_eff = int(d) - 1 if center else int(d)
    s = (math.sqrt(m1) + math.sqrt(m2)) / math.sqrt(d_eff)
    return {'d_eff': d_eff, 'z_scale': math.sqrt(d_eff), 'mp_sigma': s, 'mp_lambda': s * s, 'mp_threshold_lambda': (1.15 * s) ** 2}

class _Exact:
    """The exact integer data of a side's rows, on demand: N with x = N 2^E (the row's own floor: C^2 is scale-free on
    each side), sum N^2 and sum N."""

    def __init__(self, S: Side):
        self.S = S
        self._c = {}

    def __call__(self, p: int) -> tuple:
        if p not in self._c:
            x = self.S.X[p]
            N = RO._ints(x, RO._exp_floor(x))
            self._c[p] = (N, sum((v * v for v in N)), sum(N))
        return self._c[p]

def _c2(ED: _Exact, ER: _Exact, pd: int, pr: int, d: int, center: bool) -> tuple:
    """(C^2 as a Fraction, the sign of C) for write position pd and read position pr, in integers."""
    Nd, qd, sd = ED(pd)
    Nr, qr, sr = ER(pr)
    dot = sum((a * b for a, b in zip(Nd, Nr)))
    if not center:
        return (Fraction(dot * dot, qd * qr), (dot > 0) - (dot < 0))
    num = d * dot - sd * sr
    return (Fraction(num * num, d * qd * (d * qr - sr * sr)), (num > 0) - (num < 0))

def exact_edge(SD: Side, SR: Side, i: int, j: int) -> dict:
    """The coupling of write i into read j (original indices) from the stored words: C^2 exactly (a Fraction), its sign,
    and C = sign sqrt(C^2) correctly rounded to the nearest binary64 of the float's square root of the rounded C^2."""
    c2, sg = _c2(_Exact(SD), _Exact(SR), SD.pos(i), SR.pos(j), SD.d, SR.center)
    return {'write': int(i), 'read': int(j), 'C2': c2, 'sign': sg, 'C': sg * math.sqrt(float(c2))}

def _unit32(S: Side) -> tuple:
    """The unit rows in binary32 and eps >= |row32 - P x / |P x||_2 for every row: the float64 normalization's error
    (the centring box's radius when P centres) and the binary32 store."""
    d = S.d
    if S.center:
        clo, chi = RO._centre_box(S.X, S.X, True)
        mid, rad = CP._mr(clo, chi)
        rn = np.sqrt(np.einsum('ij,ij->i', rad, rad))
        e64 = float(np.max(_up(2.0 * rn / np.sqrt(S.nsq_lo)))) + (d + 4) * U64
    else:
        mid = S.X
        e64 = (d + 4) * U64
    U = mid / np.sqrt(np.einsum('ij,ij->i', mid, mid))[:, None]
    e = float(_up(_up(U32 * (1.0 + e64)) + e64))
    return (np.ascontiguousarray(U.astype(np.float32)), e)

def _e32(d: int, eR: float, eD: float) -> float:
    """|fl32(r32 . d32) - C| <= gamma32_d |r32| |d32| + eR |d32| + eD + d eta32, with |r32| <= 1 + eR, |d32| <= 1 + eD."""
    g = NB.float_up(NB.gamma_f32(int(d)))
    return float(_up(_up(_up(g * (1 + eR) * (1 + eD)) + _up(eR * (1 + eD)) + eD) + d * ETA32))

def edge_rank(SD: Side, SR: Side, edges: Sequence, slab: int=2048, moment: dict | None=None) -> list:
    """For each named edge (write i, read j) in original indices: its exact C^2 and C, and its rank by |C| among all
    m1 m2 entries of the block -- rank = 1 + the entries strictly above, ties = the other entries exactly equal.
    Tier 1: |C| in binary32, slab by slab of reads, within `_e32` of the exact (Z0 at binary32). Tier 2: the band's rows
    re-read as float64 enclosures of <d, P r> (`readout.box_matmul`) over the enclosed norms. Tier 3: exact integers. With
    `moment` (second_moment's), C over the block RMS as an interval. Returns one dict per edge."""
    d, m1, m2 = (SD.d, SD.m, SR.m)
    if SR.d != d:
        raise Refusal('shape', f"the sides' widths differ: {d} and {SR.d}")
    ED, ER = (_Exact(SD), _Exact(SR))
    recs = []
    for i, j in edges:
        pd, pr = (SD.pos(i), SR.pos(j))
        c2, sg = _c2(ED, ER, pd, pr, d, SR.center)
        f = float(c2)
        c2lo, c2hi = (float(_dn(f)), float(_up(f)))
        recs.append({'write': int(i), 'read': int(j), 'pd': pd, 'pr': pr, 'C2': c2, 'sign': sg, 'C': sg * math.sqrt(f), 'c2lo': c2lo, 'c2hi': c2hi, 'clo': float(_dn(math.sqrt(max(c2lo, 0.0)))), 'chi': float(_up(math.sqrt(c2hi))), 'greater': 0, 'ties': 0, 'by': {'float32': 0, 'float64': 0, 'exact': 0}})
    if not recs:
        return []
    D32, eD = _unit32(SD)
    R32, eR = _unit32(SR)
    e = _e32(d, eR, eD)
    aXD = np.abs(SD.X)
    t0 = time.perf_counter()
    for s in range(0, m2, int(slab)):
        A = np.abs((R32[s:s + slab] @ D32.T).astype(np.float64))
        band_rows = {}
        for r in recs:
            gt = A - e > r['chi']
            lt = A + e < r['clo']
            und = ~(gt | lt)
            if s <= r['pr'] < s + slab:
                und[r['pr'] - s, r['pd']] = False
                gt[r['pr'] - s, r['pd']] = False
                lt[r['pr'] - s, r['pd']] = False
            r['greater'] += int(gt.sum())
            r['by']['float32'] += int(gt.sum() + lt.sum())
            a_idx, b_idx = np.nonzero(und)
            if a_idx.size:
                band_rows[id(r)] = (r, a_idx + s, b_idx)
        if not band_rows:
            continue
        rows = np.unique(np.concatenate([v[1] for v in band_rows.values()]))
        for c0 in range(0, rows.size, 512):
            rr = rows[c0:c0 + 512]
            ylo, yhi = RO._centre_box(SR.X[rr], SR.X[rr], True) if SR.center else (SR.X[rr], SR.X[rr])
            nlo, nhi = RO.box_matmul(SD.X, aXD, ylo, yhi)
            amin = np.where((nlo <= 0) & (nhi >= 0), 0.0, np.minimum(np.abs(nlo), np.abs(nhi)))
            amax = np.maximum(np.abs(nlo), np.abs(nhi))
            where = {int(a): k for k, a in enumerate(rr)}
            for r, a_all, b_all in band_rows.values():
                sel = np.isin(a_all, rr)
                if not sel.any():
                    continue
                a_s, b_s = (a_all[sel], b_all[sel])
                ka = np.array([where[int(a)] for a in a_s], dtype=np.int64)
                lo2 = _dn(_dn(amin[ka, b_s] ** 2) / _up(SD.nsq_hi[b_s] * SR.nsq_hi[a_s]))
                hi2 = _up(_up(amax[ka, b_s] ** 2) / _dn(SD.nsq_lo[b_s] * SR.nsq_lo[a_s]))
                g2 = lo2 > r['c2hi']
                l2 = hi2 < r['c2lo']
                r['greater'] += int(g2.sum())
                r['by']['float64'] += int(g2.sum() + l2.sum())
                for a, b in zip(a_s[~(g2 | l2)].tolist(), b_s[~(g2 | l2)].tolist()):
                    c2, _ = _c2(ED, ER, int(b), int(a), d, SR.center)
                    if c2 > r['C2']:
                        r['greater'] += 1
                    elif c2 == r['C2']:
                        r['ties'] += 1
                    r['by']['exact'] += 1
    sec = round(time.perf_counter() - t0, 3)
    out = []
    for r in recs:
        o = {'write': r['write'], 'read': r['read'], 'C2': r['C2'], 'sign': r['sign'], 'C': r['C'], 'rank': 1 + r['greater'], 'ties': r['ties'], 'block': m1 * m2, 'decided': dict(r['by']), 'e32': e, 'seconds': sec}
        if moment is not None:
            o['C_over_rms'] = (float(_dn(r['clo'] / moment['rms_hi'])), float(_up(r['chi'] / max(moment['rms_lo'], 1e-300))))
        out.append(o)
    return out

def nominate(SD: Side, SR: Side, top: int=16, rows: Sequence | None=None, cols: Sequence | None=None, slab: int=2048) -> list:
    """The `top` entries by |C| in binary32 (over the read rows `rows` and the write columns `cols`, original indices;
    default every one), as (C32, write i, read j) largest first: NOMINATORS, each to be read by exact_edge or edge_rank."""
    D32, _ = _unit32(SD)
    R32, _ = _unit32(SR)
    rp = np.arange(SR.m) if rows is None else np.array([SR.pos(j) for j in rows])
    cp = np.arange(SD.m) if cols is None else np.array([SD.pos(i) for i in cols])
    Dc = D32[cp]
    best = []
    for s in range(0, rp.size, int(slab)):
        blk = R32[rp[s:s + slab]] @ Dc.T
        flat = np.abs(blk).ravel()
        k = min(int(top), flat.size)
        idx = np.argpartition(-flat, k - 1)[:k]
        for f in idx.tolist():
            a, b = divmod(f, Dc.shape[0])
            best.append((float(blk[a, b]), int(SD.index[cp[b]]), int(SR.index[rp[s + a]])))
    best.sort(key=lambda t: -abs(t[0]))
    return best[:int(top)]

def edge_coefficient(write, gamma, read_row, center: bool=False) -> Fraction:
    """K = <d, P (gamma * w_in)> exactly from the stored words (d the source's write, w_in the reader's raw gate or up row):
    the raw coupling, step_account's gate (or up) coefficient times the reader's norm scale sigma. Refused like `reads`."""
    dv = np.asarray(write, np.float64).ravel()
    x = reads(np.asarray(read_row, np.float64).reshape(1, -1), gamma, center, 'edge').X[0]
    Nd, Nx = (RO._ints(dv, RO._exp_floor(dv)), RO._ints(x, RO._exp_floor(x)))
    ed, ex = (RO._exp_floor(dv), RO._exp_floor(x))
    dot = sum((a * b for a, b in zip(Nd, Nx)))
    if center:
        n = dv.size
        dot = Fraction(n * dot - sum(Nd) * sum(Nx), n)
    return Fraction(dot) * Fraction(2) ** (ed + ex)

def edge_term(a: float, K, sigma: float) -> float:
    """The realized edge term a K / sigma: the source's activation a times the coefficient K / sigma at the reader's
    norm scale sigma. Under the source's gauge (u, d) -> (c u, d / c), a -> c a and K -> K / c: the term is the
    gauge-invariant object (P3R-EDGE-TERM-GAUGE), K and a are not."""
    return float(a) * float(K) / float(sigma)

def named_block(SD: Side, SR: Side, writes_i: Sequence, reads_j: Sequence) -> dict:
    """lambda_max(M_s M_s^T) of the sub-block of reads `reads_j` and writes `writes_i` (original indices) in [lower, upper],
    both exact rationals. M_s = N_R K N_D with K[j, i] = <P r_j, d_i>, N = the inverse norms; lambda_max <= L iff
    L diag(|P r_j|^2) - K diag(1/|d_i|^2) K^T >= 0 (a congruence by N_R^-1), which `symmetric_spectral.upper_from_congruence`
    certifies on a rational basis (the float generalized eigenvectors, as exact rationals) with q^T diag q in its
    dominance slot; the lower end is the Rayleigh quotient of the basis's top vector. For blocks of tens of units (the
    integers grow with the sub-block), never the scan."""
    from ..construct import symmetric_spectral as SS
    from ..construct import categorical_field as CF
    d, center = (SD.d, SR.center)
    ED, ER = (_Exact(SD), _Exact(SR))
    I = [SD.pos(i) for i in writes_i]
    J = [SR.pos(j) for j in reads_j]
    if not I or not J:
        raise Refusal('empty-block', 'a named block declares at least one write and one read')
    kp, s3 = ([], [])
    for pr in J:
        Nr, qr, sr = ER(pr)
        row = []
        for pd in I:
            Nd, qd, sd = ED(pd)
            dot = sum((a * b for a, b in zip(Nd, Nr)))
            row.append(d * dot - sd * sr if center else dot)
        kp.append(row)
        s3.append(d * (d * qr - sr * sr) if center else qr)
    qd = [ED(pd)[1] for pd in I]
    den = lcm(*qd)
    n = len(J)
    H = np.empty((n, n), dtype=object)
    for a in range(n):
        for b in range(a, n):
            H[a, b] = H[b, a] = sum((kp[a][t] * kp[b][t] * (den // qd[t]) for t in range(len(I))))
    S3 = np.diag(np.array(s3, dtype=object))
    Hf = np.array([[float(Fraction(int(H[a, b]), den)) for b in range(n)] for a in range(n)])
    sf = np.array([float(v) for v in s3])
    w, Y = np.linalg.eigh(Hf / np.sqrt(np.outer(sf, sf)))
    basis = Y / np.sqrt(sf)[:, None]
    q = CF._Matrix(CF.T.exact(basis))
    qi = q.integers
    s = qi.T @ S3 @ qi
    h = qi.T @ H @ qi
    dominance = [int(s[i, i]) - sum((abs(int(s[i, j])) for j in range(n) if j != i)) for i in range(n)]
    if min(dominance) <= 0:
        raise Refusal('named-basis', 'the proposed basis is not certified invertible (q^T S q not dominant)')
    upper = SS.upper_from_congruence(h, s, den, dominance)
    v = qi[:, int(np.argmax(w))]
    lower = Fraction(int(v @ H @ v), den * int(v @ S3 @ v))
    if lower > upper:
        raise Refusal('named-block-inconsistent', f'lower {float(lower)} above upper {float(upper)}')
    return {'writes': [int(i) for i in writes_i], 'reads': [int(j) for j in reads_j], 'lower': lower, 'upper': upper, 'lower_f': float(lower), 'upper_f': float(upper)}

class _Tree:
    """One node of the HF module tree over a store: an attribute is a child module, `weight` the stored tensor (torch
    float64, the store's exact widening; refused when the store lacks it), `bias` that or None, `[i]` the i-th child."""
    __slots__ = ('_store', '_prefix')

    def __init__(self, store, prefix: str):
        object.__setattr__(self, '_store', store)
        object.__setattr__(self, '_prefix', prefix)

    def __getattr__(self, k):
        if k.startswith('__'):
            raise AttributeError(k)
        name = self._prefix + k
        if k in ('weight', 'bias'):
            if name not in self._store.files:
                if k == 'bias':
                    return None
                raise Refusal('missing-tensor', f'{name} is not in the store')
            torch = _wb_import_optional('torch', extra='torch')
            a = np.asarray(self._store.get(name), np.float64)
            if not a.flags.writeable:
                a = np.array(a)
            return torch.from_numpy(a)
        return _Tree(self._store, name + '.')

    def __getitem__(self, i):
        return _Tree(self._store, f'{self._prefix}{int(i)}.')

class StoreModel:
    """WALL19 W9's shim: `model.model.layers[i].mlp.down_proj.weight` and every other HF path read from a
    `recovered/streaming.SafetensorsStore` one tensor at a time, `config` from the snapshot's config.json (or the dict
    given). A backend's accessors (`npd(t) = t.double().numpy()`) and the readers built on them run unchanged; nothing is
    resident beyond the tensor a call reads. No `named_parameters` (that would read every tensor)."""

    def __init__(self, store, config: dict | None=None):
        self.store = store
        if config is None:
            config = json.loads((Path(store.root) / 'config.json').read_text(encoding='utf-8'))
        self.config = SimpleNamespace(**dict(config))
        self.model = _Tree(store, 'model.')
        self.lm_head = _Tree(store, 'lm_head.')
        self.transformer = _Tree(store, 'transformer.')

def store_edges(store, edges: Sequence, kinds: Sequence=('gate', 'up'), center: bool=False) -> list:
    """Named edges ((L1, i), (L2, j)) read exactly from a SafetensorsStore with no block formed: write i's down column
    from model.layers.{L1}.mlp.down_proj.weight (`store.get`, one layer's matrix at a time, the edges grouped by L1),
    read j's raw row from model.layers.{L2}.mlp.{kind}_proj.weight (`store.rows`) folded by
    model.layers.{L2}.post_attention_layernorm.weight (centred iff `center`; False for a Llama RMSNorm). One exact_edge
    dict per edge and kind, with `write` (L1, i), `read` (L2, j) and `kind`."""
    by = {}
    for (L1, i), (L2, j) in edges:
        by.setdefault(int(L1), []).append((int(i), int(L2), int(j)))
    out = []
    for L1 in sorted(by):
        Wd = np.asarray(store.get(f'model.layers.{L1}.mlp.down_proj.weight'), np.float64)
        for i, L2, j in by[L1]:
            dv = np.array(Wd[:, i])
            g = np.asarray(store.get(f'model.layers.{L2}.post_attention_layernorm.weight'), np.float64)
            for kind in kinds:
                row = np.asarray(store.rows(f'model.layers.{L2}.mlp.{kind}_proj.weight', [j]), np.float64)
                e = exact_edge(writes(dv[None, :]), reads(row, g, center), 0, 0)
                e.update(write=(L1, i), read=(L2, j), kind=str(kind))
                out.append(e)
        del Wd
    return out

def scan_pair(backend, model, L1: int, L2: int, kinds: Sequence=('gate', 'up'), edges: Sequence=(), top: int=16, slab: int=2048) -> dict:
    """One layer pair: the writes of MLP L1, G_D, then for each read kind of MLP L2 its G_R, the whole spectrum, the
    second moment, the nominators and the named edges' exact values and ranks (`edges` (write i, read j) original
    indices). The writes stay resident only when edges are named; each read's matrix is released before the next."""
    t0 = time.perf_counter()
    D = writes(backend.mlp_neuron_writes(model, L1)[0], f'L{L1}.down')
    GD = gram(D)
    out = {'pair': (int(L1), int(L2)), 'm1': D.m, 'd': D.d, 'dropped_writes': D.dropped, 'seconds_writes': round(time.perf_counter() - t0, 3)}
    keep = D if edges else None
    m1, d = (D.m, D.d)
    del D
    for kind in kinds:
        t1 = time.perf_counter()
        R = reads_from_backend(backend, model, L2, kind)
        GR = gram(R)
        spec = spectrum(GD, GR, top)
        mom = second_moment(GD, GR, m1, R.m)
        rec = {'m2': R.m, 'dropped_reads': R.dropped, 'center': R.center, 'spectrum': spec, 'moment': mom, 'nominators': nominators(m1, R.m, d, R.center)}
        if keep is not None:
            rec['edges'] = edge_rank(keep, R, edges, slab, mom)
        rec['seconds'] = round(time.perf_counter() - t1, 3)
        out[kind] = rec
        del R, GR
    return out
