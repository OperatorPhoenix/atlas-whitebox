"""ceiling.py -- THE CEILING-SATURATION RUNG (s126 lift of the s125 chess-representation reader).

WHAT IT COMPUTES.  Given a TARGET matrix `M` (the structure whose capture is in question) and an
ORDERED family of candidate directions `V` (the code's own principal directions, or any declared
orthonormal basis), for each k:

    observed(k)  = the fraction of M's squared energy held by the projection onto the first k
                   candidate directions.  One-sided:  ||M V_k||_F^2 / ||M||_F^2.
                   Two-sided (for operators, with left directions U supplied):
                   ||U_k U_k' M V_k V_k'||_F^2 / ||M||_F^2.
    ceiling(k)   = the best ANY k-dimensional subspace could do = M's OWN top-k singular energy
                   (Eckart-Young).  The same value bounds the one-sided and the two-sided curve:
                   max over k-dim right subspaces of ||M P_V||_F^2, and max over PAIRS of k-dim
                   subspaces of ||P_U M P_V||_F^2, are both sum_{i<=k} sigma_i(M)^2, attained at
                   M's own singular subspaces.
    gap(k)       = ceiling(k) - observed(k).

THE RUNG.  `observed(k) == ceiling(k)` (to a declared tolerance) says: NO k-DIMENSIONAL SUBSPACE
ANYWHERE COULD HOLD THIS STRUCTURE BETTER THAN THE CODE'S OWN TOP-k DOES.  The structure lies
exactly along the code's own dominant directions -- which is what crystallization means when the
question is alignment rather than concentration.

WHY IT NEEDS NO NULL.  The ceiling is a bound computed ON THE REAL OBJECT, not a distribution
over resampled ones.  There is nothing to separate from: saturation is an identity between two
numbers read off the same matrix.  This is the rung's whole value, and it was bought expensively:
the curve it sits beside -- the raw concentration curve, "the structure sits in the top few
directions" -- is VACUOUS on its own.  A permuted-label design (the real code, the structural
labels shuffled, holding the code's spectrum and the design's degrees of freedom fixed) MEETS OR
EXCEEDS that curve at small k, because a low-dof fit to an already-concentrated code lands in
that code's top directions whatever labels it is given.  Concentration is generic; SATURATION IS
NOT (see `saturation_is_not_concentration` and the gate's separating fixture).

THE CONTRAST THE RUNG MAKES AVAILABLE.  Two structures can be equally concentrated and differ
completely in alignment.  A target that saturates its ceiling is crystallized ALONG the code's
axes; a target well above a matched null but well BELOW its own ceiling is concentrated and
MISALIGNED -- structured, but not readable off the code's principal directions.  That contrast is
a mechanism statement the observed curve alone cannot make.

THE MACHINERY CHECK.  `observed(k) <= ceiling(k)` is a theorem, not a hope.  A read that violates
it is typed `VOID_CEILING_VIOLATED` rather than reported, because the only ways to violate it are
machinery errors: non-orthonormal candidate directions, a ceiling computed on the wrong object
(the code instead of the target), or mismatched shapes.

DOMAIN.  Real matrices of any shape; any orthonormal direction family; any strictly increasing
k-list within the direction count.  Nothing here is chess-specific, nothing is square, nothing is
8x8.  The s125 instances were (i) the additive rank+file fit of a 64x32 square code against that
code's own principal directions, and (ii) the displacement-invariant part of a 64x64 attention
operator against the operator's own singular directions.

PROVENANCE.  Lifted from `relic_bridge/chess_representation/join_bands.py`
(`_spectral_ceiling`, `_code_curve`, `_op_curve`) and the reading in that lane's
`GROUNDTRUTH_FINDINGS.md` section 8.2, "The ceiling is saturated exactly" / "But the curve's
SHAPE is not the evidence".  The lift is EXACT on the one-sided and two-sided code paths: the
gate ties this module's curves to that module's, difference 0.0, on the banked artifacts'
shapes.

NONCLAIMS.  Saturation says the target lies along the code's dominant directions.  It does NOT
say the code was built to hold that target, that the target is used downstream, or that the
residual after k directions is noise.  A `BELOW_CEILING` verdict says the target is misaligned
with those directions -- never that the target is absent.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple
import numpy as np
DEFAULT_SATURATION_TOL = 0.001
DEFAULT_ORTHONORMAL_TOL = 1e-08
STATUSES = ('SATURATED', 'BELOW_CEILING', 'VOID_ZERO_ENERGY', 'VOID_EMPTY_DOMAIN', 'VOID_CEILING_VIOLATED')
REASONS = ('OK', 'ZERO_ENERGY_TARGET', 'EMPTY_K_DOMAIN', 'CEILING_VIOLATED')

class CeilingRefusal(ValueError):
    """A malformed read, refused by NAME rather than answered.

    The distinction this drawer keeps: a REFUSAL is a caller error (shapes, a non-orthonormal
    basis, a bad k-list) and raises; a DEGENERATE READ (a zero-energy target, an empty k-list) is
    a legitimate question with no verdict and comes back as a typed VOID status.  A refusal
    carries `detail` so a gate can assert WHICH refusal fired, never merely that one did."""

    def __init__(self, message: str, **detail):
        super().__init__(message)
        self.detail = detail

@dataclass(frozen=True)
class CeilingRead:
    """One ceiling-saturation read.  Every field is public and every one is gated.

    `status` is the verdict; `reason` names why a VOID is void (`OK` on a live read).
    `saturated` is the per-k predicate, `k_saturated_through` the largest k whose whole PREFIX
    saturates (a run, not a scatter -- a single saturated k above a broken one is not a
    crystallization claim), and `k_separates_at` the first k that does not.  Both are None when
    the question does not arise, and `k_saturated_through` is None on every VOID -- an empty or
    degenerate domain NEVER reports a for-all verdict."""
    status: str
    reason: str
    ks: Tuple[int, ...]
    observed: Tuple[float, ...]
    ceiling: Tuple[float, ...]
    gap: Tuple[float, ...]
    share_of_ceiling: Tuple[float, ...]
    saturated: Tuple[bool, ...]
    k_saturated_through: Optional[int]
    k_separates_at: Optional[int]
    tol: float
    target_energy: float
    n_directions: int

    @property
    def is_void(self) -> bool:
        return self.status.startswith('VOID_')

def spectral_ceiling(target: np.ndarray, ks: Sequence[int]) -> np.ndarray:
    """M's own top-k singular energy, normalized -- the Eckart-Young bound at each k.

    This is the best fraction of ||M||_F^2 that ANY k-dimensional subspace can hold, one-sided or
    two-sided.  Returns a float array over `ks`.  A k past M's dimension saturates at the
    full-rank value 1.0 rather than erroring, which is the honest continuation: every subspace
    that large holds everything."""
    M = _as_matrix(target, field='target')
    sv = np.linalg.svd(M, compute_uv=False) ** 2
    total = float(sv.sum())
    if total <= 0.0:
        return np.zeros(len(ks))
    cum = np.cumsum(sv) / total
    out = np.empty(len(ks))
    for i, k in enumerate(ks):
        out[i] = float(cum[min(k, cum.size) - 1]) if cum.size else 0.0
    return out

def carried_fraction(target: np.ndarray, right_directions: np.ndarray, ks: Sequence[int], *, left_directions: Optional[np.ndarray]=None, orthonormal_tol: float=DEFAULT_ORTHONORMAL_TOL) -> np.ndarray:
    """The OBSERVED curve: M's energy inside the first k supplied directions.

    One-sided (`left_directions=None`):  ||M V_k||_F^2 / ||M||_F^2.
    Two-sided:                           ||U_k U_k' M V_k V_k'||_F^2 / ||M||_F^2.

    The direction families are COLUMN-ORTHONORMAL and are checked; a family that is not is
    refused, because a scaled family inflates the curve past its own ceiling and the inflation
    would read as a crystallization result."""
    M = _as_matrix(target, field='target')
    V = _require_orthonormal(right_directions, field='right_directions', tol=orthonormal_tol)
    if V.shape[0] != M.shape[1]:
        raise CeilingRefusal('right_directions rows must match target columns', target_shape=M.shape, directions_shape=V.shape)
    U = None
    if left_directions is not None:
        U = _require_orthonormal(left_directions, field='left_directions', tol=orthonormal_tol)
        if U.shape[0] != M.shape[0]:
            raise CeilingRefusal('left_directions rows must match target rows', target_shape=M.shape, directions_shape=U.shape)
    total = float(np.sum(M ** 2))
    out = np.zeros(len(ks))
    if total <= 0.0:
        return out
    for i, k in enumerate(ks):
        Vk = V[:, :k]
        if U is None:
            out[i] = float(np.sum((M @ Vk) ** 2)) / total
        else:
            Uk = U[:, :k]
            out[i] = float(np.sum((Uk @ Uk.T @ M @ Vk @ Vk.T) ** 2)) / total
    return out

def principal_directions(code: np.ndarray, *, center: bool=True) -> np.ndarray:
    """The code's OWN top directions, as orthonormal columns -- the family the rung scores against.

    `center=True` subtracts the row mean first (the convention throughout the s125 reads: a code's
    grand offset is not one of its directions).  Returned columns are ordered by descending
    singular value, which is what makes "the first k" meaningful.

    The transposed VIEW of `Vt` is returned rather than a C-contiguous copy, deliberately: the
    memory layout is what the originating lane's expression `Vt[:k].T` hands BLAS, and keeping it
    is what makes the equivalence tie EXACT (0.0) instead of eps-class."""
    Y = _as_matrix(code, field='code')
    if center:
        Y = Y - Y.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Y, full_matrices=False)
    return Vt.T

def ceiling_saturation(observed: Sequence[float], ceiling: Sequence[float], ks: Sequence[int], *, tol: float=DEFAULT_SATURATION_TOL, target_energy: float=float('nan'), n_directions: int=-1) -> CeilingRead:
    """THE RUNG ITSELF, over two banked curves -- no matrices required.

    Separated from the matrix path deliberately: a caller holding a curve from an earlier read
    (a receipt, another lane's artifact) can take the verdict without re-deriving the object, and
    the gate can plant curves the matrix path could not produce."""
    ks_t = tuple((int(k) for k in ks))
    obs_t = tuple((float(v) for v in observed))
    ceil_t = tuple((float(v) for v in ceiling))
    if not len(ks_t) == len(obs_t) == len(ceil_t):
        raise CeilingRefusal('ks, observed and ceiling must have equal length', n_ks=len(ks_t), n_observed=len(obs_t), n_ceiling=len(ceil_t))
    if ks_t and (not all((b > a for a, b in zip(ks_t, ks_t[1:])))):
        raise CeilingRefusal('ks must be strictly increasing', ks=ks_t)
    if any((k < 1 for k in ks_t)):
        raise CeilingRefusal('ks must be positive', ks=ks_t)
    if not ks_t:
        return CeilingRead('VOID_EMPTY_DOMAIN', 'EMPTY_K_DOMAIN', (), (), (), (), (), (), None, None, float(tol), float(target_energy), int(n_directions))
    gap = tuple((c - o for o, c in zip(obs_t, ceil_t)))
    violated = [k for k, g in zip(ks_t, gap) if g < -abs(tol)]
    if violated:
        return CeilingRead('VOID_CEILING_VIOLATED', 'CEILING_VIOLATED', ks_t, obs_t, ceil_t, gap, tuple((0.0 for _ in ks_t)), tuple((False for _ in ks_t)), None, int(violated[0]), float(tol), float(target_energy), int(n_directions))
    if all((c <= 0.0 for c in ceil_t)):
        return CeilingRead('VOID_ZERO_ENERGY', 'ZERO_ENERGY_TARGET', ks_t, obs_t, ceil_t, gap, tuple((0.0 for _ in ks_t)), tuple((False for _ in ks_t)), None, None, float(tol), float(target_energy), int(n_directions))
    share = tuple((o / c if c > 0.0 else 0.0 for o, c in zip(obs_t, ceil_t)))
    saturated = tuple((g <= tol for g in gap))
    through: Optional[int] = None
    for k, sat in zip(ks_t, saturated):
        if not sat:
            break
        through = int(k)
    separates = next((int(k) for k, sat in zip(ks_t, saturated) if not sat), None)
    status = 'SATURATED' if through is not None else 'BELOW_CEILING'
    return CeilingRead(status, 'OK', ks_t, obs_t, ceil_t, gap, share, saturated, through, separates, float(tol), float(target_energy), int(n_directions))

def read_ceiling_saturation(target: np.ndarray, right_directions: np.ndarray, ks: Sequence[int], *, left_directions: Optional[np.ndarray]=None, tol: float=DEFAULT_SATURATION_TOL, orthonormal_tol: float=DEFAULT_ORTHONORMAL_TOL) -> CeilingRead:
    """The whole read: build both curves from the weights, then take the rung's verdict."""
    M = _as_matrix(target, field='target')
    ks_t = tuple((int(k) for k in ks))
    obs = carried_fraction(M, right_directions, ks_t, left_directions=left_directions, orthonormal_tol=orthonormal_tol)
    ceil = spectral_ceiling(M, ks_t)
    V = np.asarray(right_directions)
    return ceiling_saturation(obs, ceil, ks_t, tol=tol, target_energy=float(np.sum(M ** 2)), n_directions=int(V.shape[1]) if V.ndim == 2 else 0)

def saturation_is_not_concentration(read: CeilingRead) -> str:
    """The one-line reading, spelled out so a caller cannot cite the wrong half.

    CONCENTRATION is `observed` -- how much of the target sits in the top few directions -- and it
    is generic: a shuffled design meets it whenever the code's own spectrum is concentrated.
    ALIGNMENT is `gap` -- whether those directions are the BEST possible ones -- and it is not."""
    if read.is_void:
        return f'{read.status}: no alignment verdict ({read.reason})'
    if read.status == 'SATURATED':
        return f"SATURATED through k={read.k_saturated_through} (tol {read.tol:g}): the target lies along the code's own dominant directions; no k-dim subspace does better. " + (f'Separation begins at k={read.k_separates_at}.' if read.k_separates_at is not None else 'Saturated at every k read.')
    worst = max(read.gap)
    return f"BELOW_CEILING at every k (largest gap {worst:.6f}, tol {read.tol:g}): the target is MISALIGNED with the code's own dominant directions -- concentrated or not, it is not readable off the top-k."

def _as_matrix(M, *, field: str) -> np.ndarray:
    arr = np.asarray(M, dtype=np.float64)
    if arr.ndim != 2:
        raise CeilingRefusal(f'{field} must be a 2-D matrix', field=field, ndim=int(arr.ndim))
    if arr.size == 0:
        raise CeilingRefusal(f'{field} must be non-empty', field=field, shape=tuple(arr.shape))
    if not np.all(np.isfinite(arr)):
        raise CeilingRefusal(f'{field} must be finite', field=field)
    return arr

def _require_orthonormal(V, *, field: str, tol: float) -> np.ndarray:
    arr = _as_matrix(V, field=field)
    gram = arr.T @ arr
    err = float(np.max(np.abs(gram - np.eye(gram.shape[0]))))
    if err > tol:
        raise CeilingRefusal(f'{field} must have orthonormal columns', field=field, max_gram_error=err, tol=float(tol))
    return arr
