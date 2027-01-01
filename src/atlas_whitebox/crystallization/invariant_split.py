"""invariant_split.py -- THE DISPLACEMENT-INVARIANT SPLIT READER (s126 lift of the s125 reader).

WHAT IT COMPUTES.  Given a pair matrix `S` over n vertices -- an attention logit table, a learned
relation, any [n, n] object indexed by ordered pairs -- and a CLASS LABELING `cls[i, j]` that says
which equivalence class each pair belongs to, the reader splits `S` about its grand mean into

    invariant   each entry replaced by the mean over its OWN class.  This is exactly the
                orthogonal projection onto the span of the class indicators -- not an
                approximation of it, and the gate proves the projection identity rather than
                asserting it.
    residual    everything the class label does not determine, per pair.
    captured    ||invariant||^2 / ||S - mean(S)||^2, the fraction of the centered energy the
                class structure alone accounts for.

    invariant + residual == S, exactly, and ||Sc||^2 == ||inv_c||^2 + ||residual||^2 (Pythagoras,
    which is a projection's signature and the cell that catches a mean computed the wrong way).

THE EXACT NULL, AND WHY IT IS THE AUTHORITY.  The class-indicator span has dimension C_realized
(the number of NON-EMPTY classes); its intersection with the centered ambient space
(dimension D = n^2 - 1) has dimension d = C_realized - 1.  An isotropic matrix's squared energy
splits in proportion to dimension, so

    exact_null = d / D          and, because the whole distribution is known,
    exact_null_sd = sqrt( 2 d (D - d) / (D^2 (D + 2)) )

-- the mean AND standard deviation of Beta(d/2, (D-d)/2), both closed form, both with no sampling
anywhere, and both INDEPENDENT OF HOW THE CLASS SIZES ARE DISTRIBUTED (the projection is
orthogonal whatever the counts), which is what makes the reader safe on ragged labelings.

THE VARIANCE IS NOT A REFINEMENT, IT IS THE DIFFERENCE BETWEEN A VERDICT AND A COIN FLIP.  At the
8x8 board's numbers the null mean is 0.0547 and its exact sd is 0.0050 -- a RELATIVE spread of
9.2%.  A single isotropic draw therefore lands anywhere in roughly +/- 20% of the mean, so any
verdict typed on a fixed relative window around the mean reports noise as structure most of the
time.  Typing on `z = (captured - null) / null_sd` instead costs nothing (the sd is as analytic as
the mean) and makes the verdict mean what it says.  A sampled band is kept only as a check on the
machinery: a band that disagrees with EITHER analytic moment means the implementation is wrong.

C_REALIZED, NOT C_DECLARED -- the generalization the 8x8 case hid.  The originating lane's board
realizes all 225 of its displacement classes, so `C_declared == C_realized` there and the
constant 224/4095 was correct.  On any labeling with empty classes -- a non-square grid read
through a square scheme, a masked relation, a subgraph -- the declared count OVERSTATES the
subspace dimension and inflates the null, making a real elevation read as noise.  This drawer
counts realized classes and publishes both numbers; the gate plants the declared-count version
and shows it give the wrong answer.

THE READ IT MAKES POSSIBLE.  Two very different facts land in the same frame:
  * `EXACTLY_INVARIANT` -- the residual is zero, so `S` IS a function of the class alone.  That
    is what an architecturally supplied relative-position channel looks like: invariance costing
    zero learned parameters.  Read that way, the verdict measures the ARCHITECTURE, and a caller
    citing it owes the assist declaration.
  * `ELEVATED` / `AT_NULL` / `BELOW_NULL` -- a learned channel's invariant part measured against
    the exact floor.  The s125 instance: a free Q/K channel at captured 0.459 against an exact
    null of 0.0547 +/- 0.0050 -- structured, and structured in the displacement variable, without
    being a displacement kernel.

DOMAIN.  Any square real matrix and any integer class labeling of the same shape.  The labeling
is the caller's declaration: `grid_displacement_classes` builds the translation classes of an
`n_rows x n_cols` grid (the chess board's convention at 8x8, and the organism's situation lattice
at any other size), but a caller may supply any partition of the ordered pairs -- a graph's edge
orbits, a type-pair partition, a coarse/fine relabeling.  Nothing here is chess-specific.

PROVENANCE.  Lifted from `relic_bridge/chess_representation/board_geometry.py`
(`displacement_class`, `invariant_split`, `INVARIANT_EXACT_NULL`), whose EXACT NULL discipline --
"a sampled band that disagrees with the analytic value means the machinery is wrong" -- is the
family law this package is fibered on.  The gate ties this module to that one at exactly 0.0.

NONCLAIMS.  `captured` says how much of the matrix the class label accounts for.  It does NOT say
the net computes the invariant part, that the residual is noise, or that an elevated reading is
learned rather than architectural -- the two are distinguished by where the invariance comes
from, which is a fact about the model's construction and not about this number.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
DEFAULT_Z_BAR = 3.0
DEFAULT_EXACT_TOL = 1e-12
STATUSES = ('EXACTLY_INVARIANT', 'ELEVATED', 'AT_NULL', 'BELOW_NULL', 'VOID_ZERO_ENERGY', 'VOID_SINGLE_CLASS')
REASONS = ('OK', 'ZERO_CENTERED_ENERGY', 'NO_FREE_CLASS_DIMENSION')

class InvariantSplitRefusal(ValueError):
    """A malformed read, refused by NAME with `detail` a gate can assert on.

    Refusal is for caller errors (shape, dtype, out-of-range labels); a legitimate question with
    no verdict -- a constant matrix, a labeling with one realized class -- comes back as a typed
    VOID status instead."""

    def __init__(self, message: str, **detail):
        super().__init__(message)
        self.detail = detail

@dataclass(frozen=True)
class InvariantSplit:
    """One split.  Every field public, every field gated.

    `invariant` carries the grand mean back, so `invariant + residual == S` exactly; `captured`
    and the Pythagoras identity are measured on the CENTERED invariant part, so a constant matrix
    does not score.  `n_classes_realized` -- never `n_classes_declared` -- is what sets
    `exact_null`, and both are published so the difference is visible rather than assumed."""
    status: str
    reason: str
    invariant: np.ndarray
    residual: np.ndarray
    captured_fraction: float
    exact_null: float
    exact_null_sd: float
    ratio_to_null: float
    z_vs_null: float
    n_vertices: int
    n_classes_declared: int
    n_classes_realized: int
    residual_max_abs: float
    reconstruction_error: float
    pythagoras_error: float
    z_bar: float

    @property
    def is_void(self) -> bool:
        return self.status.startswith('VOID_')

def grid_displacement_classes(n_rows: int, n_cols: int) -> Tuple[np.ndarray, int]:
    """The translation classes of an `n_rows x n_cols` grid, as a labeling of ordered pairs.

    Vertex s indexes the grid ROW-MAJOR: `row = s // n_cols`, `col = s % n_cols`.  The class of
    the ordered pair (i, j) is its displacement `(row_i - row_j, col_i - col_j)`, packed as

        (dr + n_rows - 1) * (2 * n_cols - 1) + (dc + n_cols - 1)

    which at 8x8 is exactly the `(dr + 7) * 15 + (df + 7)` scheme the originating lane read
    read-only out of ATLAS-RELIC's `relIndex.ts` -- so the lifted reader and the banked one
    address the same slots and their outputs tie at 0.0.

    Returns `(cls, n_declared)`.  On a full grid every declared class is realized; the reader
    still counts realized classes itself, because a caller may mask or subset."""
    if n_rows < 1 or n_cols < 1:
        raise InvariantSplitRefusal('grid dimensions must be positive', n_rows=int(n_rows), n_cols=int(n_cols))
    n = int(n_rows) * int(n_cols)
    s = np.arange(n)
    row = s // int(n_cols)
    col = s % int(n_cols)
    dr = row[:, None] - row[None, :] + (int(n_rows) - 1)
    dc = col[:, None] - col[None, :] + (int(n_cols) - 1)
    width = 2 * int(n_cols) - 1
    return ((dr * width + dc).astype(np.int64), (2 * int(n_rows) - 1) * width)

def class_means(centered: np.ndarray, cls: np.ndarray, n_classes: int) -> np.ndarray:
    """The per-class mean of a centered pair matrix -- the invariant KERNEL itself.

    This is the object a caller usually wants to look at: one value per class, the learned (or
    built-in) relation as a function of the class variable alone.  Empty classes come back 0.0
    rather than NaN, which keeps the kernel a plain array and is why the realized-class count is
    tracked separately instead of being inferred from it."""
    sums = np.bincount(cls.ravel(), weights=centered.ravel(), minlength=n_classes)
    counts = np.bincount(cls.ravel(), minlength=n_classes)
    return np.divide(sums, counts, out=np.zeros(n_classes), where=counts > 0)

def exact_null(n_classes_realized: int, n_vertices: int) -> float:
    """(C_realized - 1) / (n^2 - 1): what an isotropic matrix captures, exactly, in expectation.

    Derivation, in one line so the constant is never a magic number: the class-indicator span has
    dimension C_realized and contains the all-ones direction; the centered ambient space has
    dimension n^2 - 1; an isotropic vector's squared energy splits in proportion to dimension, so
    the projection onto the (C_realized - 1) free directions captures that ratio.  Class SIZES do
    not enter -- the projection is orthogonal whatever the counts."""
    denom = n_vertices * n_vertices - 1
    if denom <= 0:
        return 0.0
    return (int(n_classes_realized) - 1) / denom

def exact_null_sd(n_classes_realized: int, n_vertices: int) -> float:
    """The EXACT standard deviation of that null -- closed form, no sampling.

    The captured fraction of an isotropic matrix is Beta(d/2, (D-d)/2) with d = C_realized - 1
    free class directions inside D = n^2 - 1 centered ambient ones, whose variance is
    2 d (D - d) / (D^2 (D + 2)).  Publishing it is what lets the verdict be typed in sigmas of a
    known distribution instead of in a guessed relative window around the mean."""
    D = n_vertices * n_vertices - 1
    d = int(n_classes_realized) - 1
    if D <= 0 or d <= 0 or d >= D:
        return 0.0
    return float(np.sqrt(2.0 * d * (D - d) / (D * D * (D + 2.0))))

def class_projection(S: np.ndarray, cls: np.ndarray, n_classes: Optional[int]=None, *, z_bar: float=DEFAULT_Z_BAR, exact_tol: float=DEFAULT_EXACT_TOL) -> InvariantSplit:
    """Split `S` into its class-invariant part plus residual, and score it against the exact null."""
    M = _as_square(S, field='S')
    labels = _as_labels(cls, shape=M.shape, field='cls')
    declared = int(labels.max()) + 1 if n_classes is None else int(n_classes)
    if declared <= int(labels.max()):
        raise InvariantSplitRefusal('n_classes does not cover the labels present', n_classes=declared, max_label=int(labels.max()))
    n = M.shape[0]
    grand = M.mean()
    Sc = M - grand
    means = class_means(Sc, labels, declared)
    inv_c = means[labels]
    residual = Sc - inv_c
    counts = np.bincount(labels.ravel(), minlength=declared)
    realized = int(np.count_nonzero(counts))
    total = float(np.sum(Sc ** 2))
    null = exact_null(realized, n)
    null_sd = exact_null_sd(realized, n)
    invariant = inv_c + grand
    recon = float(np.max(np.abs(invariant + residual - M)))
    pyth = abs(total - float(np.sum(inv_c ** 2)) - float(np.sum(residual ** 2)))
    resid_max = float(np.max(np.abs(residual)))
    if total <= 0.0:
        return InvariantSplit('VOID_ZERO_ENERGY', 'ZERO_CENTERED_ENERGY', invariant, residual, 0.0, null, null_sd, 0.0, 0.0, n, declared, realized, resid_max, recon, pyth, float(z_bar))
    if realized <= 1:
        return InvariantSplit('VOID_SINGLE_CLASS', 'NO_FREE_CLASS_DIMENSION', invariant, residual, float(np.sum(inv_c ** 2) / total), null, null_sd, 0.0, 0.0, n, declared, realized, resid_max, recon, pyth, float(z_bar))
    captured = float(np.sum(inv_c ** 2) / total)
    ratio = captured / null if null > 0 else float('inf')
    z = (captured - null) / null_sd if null_sd > 0 else float('inf')
    scale = float(np.sqrt(total / (n * n)))
    if resid_max <= exact_tol * max(scale, 1.0):
        status, reason = ('EXACTLY_INVARIANT', 'OK')
    elif z > z_bar:
        status, reason = ('ELEVATED', 'OK')
    elif z < -z_bar:
        status, reason = ('BELOW_NULL', 'OK')
    else:
        status, reason = ('AT_NULL', 'OK')
    return InvariantSplit(status, reason, invariant, residual, captured, null, null_sd, ratio, z, n, declared, realized, resid_max, recon, pyth, float(z_bar))

def read_grid_invariance(S: np.ndarray, n_rows: int, n_cols: int, **kwargs) -> InvariantSplit:
    """The common case in one call: split a grid-indexed pair matrix by translation class."""
    cls, declared = grid_displacement_classes(n_rows, n_cols)
    return class_projection(S, cls, declared, **kwargs)

def _as_square(S, *, field: str) -> np.ndarray:
    arr = np.asarray(S, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise InvariantSplitRefusal(f'{field} must be a square matrix', field=field, shape=tuple(arr.shape))
    if arr.size == 0:
        raise InvariantSplitRefusal(f'{field} must be non-empty', field=field, shape=tuple(arr.shape))
    if not np.all(np.isfinite(arr)):
        raise InvariantSplitRefusal(f'{field} must be finite', field=field)
    return arr

def _as_labels(cls, *, shape, field: str) -> np.ndarray:
    arr = np.asarray(cls)
    if not np.issubdtype(arr.dtype, np.integer):
        raise InvariantSplitRefusal(f'{field} must be integer class labels', field=field, dtype=str(arr.dtype))
    if arr.shape != shape:
        raise InvariantSplitRefusal(f'{field} must match the matrix shape', field=field, shape=tuple(arr.shape), expected=tuple(shape))
    if arr.size and int(arr.min()) < 0:
        raise InvariantSplitRefusal(f'{field} labels must be non-negative', field=field, min_label=int(arr.min()))
    return arr
