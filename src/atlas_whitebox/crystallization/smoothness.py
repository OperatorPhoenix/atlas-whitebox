"""smoothness.py -- THE GRAPH-LAPLACIAN SMOOTHNESS READER (s126 lift of the s125 reader).

WHAT IT COMPUTES.  Given a code `Y` whose ROWS are indexed by the vertices of a graph -- a
position embedding over a grid, a situation code over a lattice, any [n, d] object whose row
index means "which vertex" -- and that graph's combinatorial Laplacian `L`, the reader returns

    R = tr(Yc' L Yc) / tr(Yc' Yc),     Yc = Y centered over vertices

which is the ENERGY-WEIGHTED MEAN LAPLACIAN EIGENVALUE of the code: one number, LOWER = SMOOTHER,
saying how much the code changes between adjacent vertices relative to how much it varies at all.
A code that assigns near-identical vectors to neighbors has small R; a code that assigns unrelated
vectors to neighbors has large R.

THREE EXACT REFERENCES, NO SAMPLING.  Because Yc is centered it is orthogonal to the all-ones
vector, which is L's eigenvector at 0.  R is therefore a weighted mean of L's eigenvalues
lambda_2 .. lambda_n, and all three references below are computed on the real objects:

    floor      lambda_2(L)          THE SMOOTHEST ANY CENTERED CODE ON THIS GRAPH CAN BE, and it
                                    is ATTAINED (by a code lying in the Fiedler eigenspace).
                                    R == lambda_2 is a saturation certificate in the same sense
                                    `ceiling.py` gives one: a bound reached on the real object,
                                    needing no null.
    null mean  tr(L) / (n - 1)      what a RANDOM VERTEX ASSIGNMENT of this same code gives, in
                                    expectation, EXACTLY (derivation below).
    ceiling    lambda_max(L)        the roughest, also attained.

THE CORRECTION THIS LIFT PAYS -- tr(L)/(n-1), NOT tr(L)/n.  The originating lane printed
"analytic null for a randomly assigned code: tr(L)/64 = 224/64 = 3.5 exactly".  That constant is
wrong, and the lane's own sampled band had been saying so: its 400-draw permutation null came
back 3.555036 +/- 0.166280, which is 6.6 standard errors above 3.5 and 0.06 below 224/63 =
3.555556.  By that lane's own discipline -- "a sampled band that disagrees with the analytic
value means the machinery is wrong" -- the analytic value was the thing to fix.

    THE DERIVATION.  Permuting the code's rows by pi does not change tr(Yc' Yc), so
    E[R] = E[num] / T exactly.  With G = Yc Yc' the vertex Gram,
        E[num] = sum_i L_ii E[G_pi(i)pi(i)]  +  sum_{i != j} L_ij E[G_pi(i)pi(j)].
    Under a uniform permutation E[G_pi(i)pi(i)] = T/n, and for i != j,
    E[G_pi(i)pi(j)] = (||sum_k y_k||^2 - T) / (n(n-1)) = -T / (n(n-1)) because the code is
    CENTERED.  A combinatorial Laplacian has zero row sums, so sum_{i != j} L_ij = -tr(L), and
        E[num] = tr(L) T/n + tr(L) T / (n(n-1)) = tr(L) T / (n-1).
    Hence E[R] = tr(L)/(n-1), exactly, for every graph and every centered code.

    WHAT MOVES AND WHAT DOES NOT.  The published s125 separations were computed against the
    SAMPLED band, so the -18.6 and -35.7 sigma figures stand unchanged; what moves is the printed
    analytic constant (3.5 -> 3.555556) and the smoothness ratio quoted beside it (7.6x -> 7.7x).
    The correction is the reason the exploratory originals are LIFTED rather than copied.

WHY THE VARIANCE IS NOT CLAIMED HERE, SAID PLAINLY.  The sibling reader `invariant_split.py`
publishes an exact null SD because its null is a Beta distribution with a closed form.  The
permutation distribution of a quadratic assignment has no such one-line second moment, so this
drawer does NOT invent one: it types the verdict against the exact FLOOR, MEAN and CEILING, which
are all it can compute exactly, and offers `permutation_band` as an explicitly optional MACHINERY
CHECK -- a band that disagrees with tr(L)/(n-1) means the implementation is wrong, which is the
whole use the family law has for sampling.

DOMAIN.  Any simple weighted undirected graph (symmetric non-negative adjacency, zero diagonal)
and any real vertex-indexed code.  `grid_graph_laplacian` builds the orthogonal-adjacency grid
(the Cartesian product of two paths -- the chess board's rook-step neighborhood at 8x8, the
organism's situation lattice at any other shape) and `grid_eigenmodes` its eigenbasis, which is
exactly the 2D DCT-II; a caller may supply any other graph.

PROVENANCE.  Lifted from `relic_bridge/chess_representation/board_geometry.py`
(`grid_laplacian`, `dct_modes`) and `read_square_code.py` part 1(c).  The gate ties the Laplacian,
the eigenbasis and the quotient to those originals at exactly 0.0, and proves the corrected null
by EXHAUSTIVE enumeration over all n! permutations in exact rational arithmetic.

NONCLAIMS.  R measures variation across declared adjacency.  It does NOT say the code was built
smooth, that smoothness is used, or that a rough code carries no graph structure -- a code can be
perfectly informative about the graph and maximally rough (an alternating sign pattern is the
extreme case, and it saturates the CEILING).
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
DEFAULT_NULL_BAND_FRAC = 0.02
DEFAULT_SATURATION_FRAC = 1e-09
STATUSES = ('SATURATED_SMOOTH', 'SMOOTHER_THAN_NULL', 'AT_NULL', 'ROUGHER_THAN_NULL', 'SATURATED_ROUGH', 'VOID_ZERO_ENERGY', 'VOID_DEGENERATE_SPECTRUM')
REASONS = ('OK', 'ZERO_CENTERED_ENERGY', 'NO_EIGENVALUE_SPREAD')

class SmoothnessRefusal(ValueError):
    """A malformed read, refused by NAME with `detail` a gate can assert on."""

    def __init__(self, message: str, **detail):
        super().__init__(message)
        self.detail = detail

@dataclass(frozen=True)
class SmoothnessRead:
    """One smoothness read, with all three exact references beside the statistic.

    `rayleigh` is the energy-weighted mean Laplacian eigenvalue (lower = smoother).
    `floor_lambda2` / `ceiling_lambda_max` bracket it exactly and are both attainable;
    `null_mean` is the exact random-vertex-assignment expectation tr(L)/(n-1).
    `position` places R in [0, 1] between floor and ceiling; `ratio_to_null` is R / null_mean, so
    1/ratio reads directly as "this code is N times smoother than a relabeling of itself"."""
    status: str
    reason: str
    rayleigh: float
    floor_lambda2: float
    null_mean: float
    ceiling_lambda_max: float
    position: float
    ratio_to_null: float
    n_vertices: int
    trace_laplacian: float
    band_frac: float

    @property
    def is_void(self) -> bool:
        return self.status.startswith('VOID_')

    @property
    def times_smoother_than_null(self) -> float:
        """The reading the s125 lane quoted: null / R, "N times smoother than any relabeling"."""
        return self.null_mean / self.rayleigh if self.rayleigh > 0 else float('inf')

def combinatorial_laplacian(adjacency: np.ndarray) -> np.ndarray:
    """L = D - A for a symmetric non-negative adjacency with zero diagonal.

    Self-loops are REFUSED rather than silently ignored: a loop adds equally to the degree and to
    the adjacency and cancels, so accepting it would make two different graphs produce the same
    Laplacian with no way for a caller to tell which one was read."""
    A = _as_square(adjacency, field='adjacency')
    if not np.allclose(A, A.T, rtol=0.0, atol=1e-12):
        raise SmoothnessRefusal('adjacency must be symmetric', field='adjacency', max_asymmetry=float(np.max(np.abs(A - A.T))))
    if float(np.min(A)) < 0.0:
        raise SmoothnessRefusal('adjacency weights must be non-negative', field='adjacency', min_weight=float(np.min(A)))
    diag = float(np.max(np.abs(np.diag(A))))
    if diag > 0.0:
        raise SmoothnessRefusal('adjacency must have a zero diagonal (no self-loops)', field='adjacency', max_diagonal=diag)
    return np.diag(A.sum(axis=1)) - A

def grid_graph_laplacian(n_rows: int, n_cols: int) -> np.ndarray:
    """The Laplacian of the `n_rows x n_cols` orthogonal-adjacency grid (P_r box-product P_c).

    Vertex s is row-major, `row = s // n_cols`, `col = s % n_cols` -- the same indexing
    `invariant_split.grid_displacement_classes` uses, so a caller can read one code through both
    drawers without re-indexing.  At 8x8 this is byte-identical to the originating lane's
    `grid_laplacian()` (its `manhattan == 1` adjacency)."""
    if n_rows < 1 or n_cols < 1:
        raise SmoothnessRefusal('grid dimensions must be positive', n_rows=int(n_rows), n_cols=int(n_cols))
    n = int(n_rows) * int(n_cols)
    s = np.arange(n)
    row, col = (s // int(n_cols), s % int(n_cols))
    manhattan = np.abs(row[:, None] - row[None, :]) + np.abs(col[:, None] - col[None, :])
    adj = (manhattan == 1).astype(float)
    return np.diag(adj.sum(1)) - adj

def grid_eigenmodes(n_rows: int, n_cols: int) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    """The grid Laplacian's eigenbasis in closed form: the 2D DCT-II modes.

    For the path P_m the eigenvectors are v_k[r] = cos(pi k (r + 1/2) / m) with eigenvalues
    2 - 2 cos(pi k / m); the grid's modes are the outer products and its eigenvalues the sums.
    Returns `(V [n, n] with orthonormal columns, eigenvalues [n], (k_row, k_col) labels)`, in the
    label order (0,0), (0,1), ... -- NOT sorted by eigenvalue, because the LABEL is what a reader
    of a positional code wants ("how much energy is in the first rank harmonic")."""
    if n_rows < 1 or n_cols < 1:
        raise SmoothnessRefusal('grid dimensions must be positive', n_rows=int(n_rows), n_cols=int(n_cols))
    nr, nc = (int(n_rows), int(n_cols))
    basis_r = np.cos(np.pi * np.outer(np.arange(nr) + 0.5, np.arange(nr)) / nr)
    basis_r /= np.linalg.norm(basis_r, axis=0, keepdims=True)
    lam_r = 2 - 2 * np.cos(np.pi * np.arange(nr) / nr)
    basis_c = np.cos(np.pi * np.outer(np.arange(nc) + 0.5, np.arange(nc)) / nc)
    basis_c /= np.linalg.norm(basis_c, axis=0, keepdims=True)
    lam_c = 2 - 2 * np.cos(np.pi * np.arange(nc) / nc)
    cols, eigs, labels = ([], [], [])
    for k in range(nr):
        for l in range(nc):
            cols.append(np.outer(basis_r[:, k], basis_c[:, l]).reshape(nr * nc))
            eigs.append(lam_r[k] + lam_c[l])
            labels.append((k, l))
    return (np.stack(cols, axis=1), np.array(eigs), labels)

def rayleigh_quotient(code: np.ndarray, laplacian: np.ndarray) -> float:
    """R = tr(Yc' L Yc) / tr(Yc' Yc): the energy-weighted mean Laplacian eigenvalue, lower =
    smoother.  The code is centered over VERTICES first, so a constant offset does not score."""
    Y = _as_code(code, field='code')
    L = _as_laplacian(laplacian, n=Y.shape[0])
    Yc = Y - Y.mean(axis=0, keepdims=True)
    den = float(np.trace(Yc.T @ Yc))
    if den <= 0.0:
        return 0.0
    return float(np.trace(Yc.T @ L @ Yc) / den)

def permutation_null_mean(laplacian: np.ndarray) -> float:
    """tr(L) / (n - 1): the EXACT expectation of R over a uniform random vertex relabeling.

    Exact for every graph and every centered code -- the code's own content cancels entirely,
    which is why one number serves.  THE CORRECTION: the originating lane printed tr(L)/n; see
    THE CORRECTION THIS LIFT PAYS in this module's header for the derivation, and the gate for
    its exhaustive verification over all n! permutations in exact rational arithmetic."""
    L = _as_laplacian(laplacian, n=None)
    n = L.shape[0]
    if n < 2:
        return 0.0
    return float(np.trace(L)) / (n - 1)

def spectral_bounds(laplacian: np.ndarray) -> Tuple[float, float]:
    """`(lambda_2, lambda_max)` -- the exact floor and ceiling a CENTERED code's R can reach.

    lambda_2 is the second-smallest eigenvalue (the Fiedler value); the smallest is 0 at the
    all-ones vector, which centering removes, so it is not reachable and is not reported as the
    floor.  Both bounds are attained by a code lying in the corresponding eigenspace."""
    L = _as_laplacian(laplacian, n=None)
    if L.shape[0] < 2:
        return (0.0, 0.0)
    w = np.sort(np.linalg.eigvalsh(L))
    return (float(w[1]), float(w[-1]))

def read_smoothness(code: np.ndarray, laplacian: np.ndarray, *, band_frac: float=DEFAULT_NULL_BAND_FRAC, saturation_frac: float=DEFAULT_SATURATION_FRAC) -> SmoothnessRead:
    """The whole read: the quotient, its three exact references, and a typed verdict."""
    Y = _as_code(code, field='code')
    L = _as_laplacian(laplacian, n=Y.shape[0])
    n = Y.shape[0]
    Yc = Y - Y.mean(axis=0, keepdims=True)
    den = float(np.trace(Yc.T @ Yc))
    lo, hi = spectral_bounds(L)
    null = permutation_null_mean(L)
    tr = float(np.trace(L))
    if den <= 0.0:
        return SmoothnessRead('VOID_ZERO_ENERGY', 'ZERO_CENTERED_ENERGY', 0.0, lo, null, hi, 0.0, 0.0, n, tr, float(band_frac))
    R = float(np.trace(Yc.T @ L @ Yc) / den)
    spread = hi - lo
    if spread <= 1e-12 * max(1.0, abs(hi)):
        return SmoothnessRead('VOID_DEGENERATE_SPECTRUM', 'NO_EIGENVALUE_SPREAD', R, lo, null, hi, 0.0, R / null if null > 0 else 0.0, n, tr, float(band_frac))
    position = (R - lo) / spread
    ratio = R / null if null > 0 else float('inf')
    sat = saturation_frac * spread
    band = band_frac * spread
    if R - lo <= sat:
        status = 'SATURATED_SMOOTH'
    elif hi - R <= sat:
        status = 'SATURATED_ROUGH'
    elif abs(R - null) <= band:
        status = 'AT_NULL'
    elif R < null:
        status = 'SMOOTHER_THAN_NULL'
    else:
        status = 'ROUGHER_THAN_NULL'
    return SmoothnessRead(status, 'OK', R, lo, null, hi, position, ratio, n, tr, float(band_frac))

def read_grid_smoothness(code: np.ndarray, n_rows: int, n_cols: int, **kwargs) -> SmoothnessRead:
    """The common case in one call: a code indexed row-major over an `n_rows x n_cols` grid."""
    return read_smoothness(code, grid_graph_laplacian(n_rows, n_cols), **kwargs)

def mode_energy(code: np.ndarray, modes: np.ndarray) -> np.ndarray:
    """The centered code's energy fraction in each eigenmode -- the spectrum behind the one number.

    The uniform reference is 1/(n-1) per mode, not 1/n: centering zeroes the constant mode
    exactly, so it is not one of the live ones.  (The originating lane printed both and used the
    live figure; this reader returns the fractions and lets the caller pick, with the correct
    reference stated here once.)"""
    Y = _as_code(code, field='code')
    V = np.asarray(modes, dtype=np.float64)
    if V.ndim != 2 or V.shape[0] != Y.shape[0]:
        raise SmoothnessRefusal('modes must have one row per vertex', field='modes', shape=tuple(V.shape), expected_rows=int(Y.shape[0]))
    Yc = Y - Y.mean(axis=0, keepdims=True)
    energy = (V.T @ Yc) ** 2
    per_mode = energy.sum(axis=1)
    total = float(per_mode.sum())
    return per_mode / total if total > 0 else np.zeros_like(per_mode)

def permutation_band(code: np.ndarray, laplacian: np.ndarray, *, reps: int=400, seed: int=0) -> dict:
    """A sampled permutation band -- the MACHINERY CHECK, never the authority.

    The family law's only use for sampling: a band that disagrees with `permutation_null_mean` is
    evidence the implementation is wrong, which is exactly how this drawer's correction was
    found.  Returns the sampled mean and sd, the exact mean, and the standard-error distance
    between them, so a caller can make that comparison without re-deriving it."""
    Y = _as_code(code, field='code')
    L = _as_laplacian(laplacian, n=Y.shape[0])
    rng = np.random.default_rng(seed)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    den = float(np.trace(Yc.T @ Yc))
    if den <= 0.0 or reps < 2:
        raise SmoothnessRefusal('a band needs a non-constant code and at least two reps', centered_energy=den, reps=int(reps))
    vals = np.empty(reps)
    for i in range(reps):
        P = Yc[rng.permutation(Y.shape[0])]
        vals[i] = float(np.trace(P.T @ L @ P) / den)
    exact = permutation_null_mean(L)
    se = float(vals.std(ddof=1) / np.sqrt(reps))
    return {'sampled_mean': float(vals.mean()), 'sampled_sd': float(vals.std(ddof=1)), 'reps': int(reps), 'exact_mean': exact, 'standard_error': se, 'se_distance': abs(float(vals.mean()) - exact) / se if se > 0 else 0.0}

def _as_square(M, *, field: str) -> np.ndarray:
    arr = np.asarray(M, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise SmoothnessRefusal(f'{field} must be a square matrix', field=field, shape=tuple(arr.shape))
    if arr.size == 0:
        raise SmoothnessRefusal(f'{field} must be non-empty', field=field, shape=tuple(arr.shape))
    if not np.all(np.isfinite(arr)):
        raise SmoothnessRefusal(f'{field} must be finite', field=field)
    return arr

def _as_code(Y, *, field: str) -> np.ndarray:
    arr = np.asarray(Y, dtype=np.float64)
    if arr.ndim != 2:
        raise SmoothnessRefusal(f'{field} must be a 2-D [n_vertices, d] matrix', field=field, ndim=int(arr.ndim))
    if arr.size == 0:
        raise SmoothnessRefusal(f'{field} must be non-empty', field=field, shape=tuple(arr.shape))
    if not np.all(np.isfinite(arr)):
        raise SmoothnessRefusal(f'{field} must be finite', field=field)
    return arr

def _as_laplacian(L, *, n: Optional[int]) -> np.ndarray:
    arr = _as_square(L, field='laplacian')
    if n is not None and arr.shape[0] != n:
        raise SmoothnessRefusal('laplacian must have one row per code vertex', field='laplacian', shape=tuple(arr.shape), expected_rows=int(n))
    if not np.allclose(arr, arr.T, rtol=0.0, atol=1e-09):
        raise SmoothnessRefusal('laplacian must be symmetric', field='laplacian', max_asymmetry=float(np.max(np.abs(arr - arr.T))))
    row = float(np.max(np.abs(arr.sum(axis=1))))
    if row > 1e-09 * max(1.0, float(np.max(np.abs(arr)))):
        raise SmoothnessRefusal('laplacian rows must sum to zero', field='laplacian', max_row_sum=row)
    return arr
