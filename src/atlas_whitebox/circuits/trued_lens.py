"""circuits/trued_lens.py -- the TRUED input-relation census lens (subspace-projection shares + isotropy strata).

PROVENANCE: the s56 TRUING ADDENDUM to C127 (atlas-whitebox/CONNECTIONS.md; the derivation home is
`atlas_tools/docs/DRAFT_NOTEQUAL_ARC_S56.md` S1a / S7 / S7c). The [288]/[291]/[292] input-relation census
read the (fa, fb) torus by a PRIORITY PARTITION: at even V the Nyquist mode (V/2, V/2) satisfies BOTH the
DIFF predicate ((fa+fb) mod V == 0) and the SUM predicate (fa == fb), so a forced partition must break the
tie by a class-priority CONVENTION -- and that one choice at one mode of V^2 flips a committed verdict
(a perfect compiled-NE plant reads DIFF share 1.0 under DIFF-first priority, 30/31 = 0.9677 under SUM-first).
C127's degenerate-point corollary named the convention; the TRUING ADDENDUM eliminates it.

The imperfection was in the lens's TYPE, not the spectrum. At even V the Nyquist character is literally the
same function of (a+b) and (a-b), so the SUM and DIFF SUBSPACES genuinely intersect in one ray -- no forced
partition can be convention-free, but the lens can stop being a partition. Two convention-free forms:

  (1) SUBSPACE-PROJECTION SHARES (`subspace_shares`): each family's share is the projection onto its FULL
      subspace (Nyquist ray included); intersections are REPORTED, never assigned; inclusion-exclusion
      closes to the union energy BY CONSTRUCTION. The read is invariant under family reordering -- there is
      no priority to choose. The [292] verdict restates exactly: DIFF-subspace share 1.0, SUM-subspace share
      1/31 (the intersection ray), inclusion-exclusion union 1.0.

  (2) ISOTROPY STRATIFICATION (`isotropy_strata`): class each mode by its full stabilizer under the diagonal
      translation action, refined by the real conjugation (f -> -f) structure. The self-conjugate ray where
      the family subspaces degenerate becomes its OWN derived stratum -- the partition becomes a theorem,
      zero choices. In 2D the degenerate ray IS the DIFF/SUM Nyquist intersection; in 3D (AllDifferent on
      Z_V^3, the plane P and its three coordinate lines, S7/S7c) it is the three self-conjugate line points.

MATURATION LADDER (C127): convention -> NAMED convention (napkin 10b/0j2) -> TRUED LENS (this module).

SCOPE NOTE (binding): the PRIORITY-PARTITION form (`partition_shares`) remains VALID -- but ONLY as the
frozen definition of record on runs already FILED against it (e.g. [292]-as-filed). It is retained here to
reproduce those runs byte-for-byte and as the reorder-VARIANT contrast the trued forms eliminate; it is
NOT the census form going forward. New even-V census instantiations use the trued forms.

DISCIPLINE: pure numpy, fp64, deterministic; NO model dependency (spectra/tables in, censuses out). Every
public entry returns a TYPED record (never a bare number). A zero-energy spectrum returns a typed VOID
(shares of nothing are not a number -- the `circuits/fourier.py` convention). Works at odd AND even V
(odd V: the family intersection is trivial / DC-only -- the honest degenerate case of the trued lens itself).
"""
from __future__ import annotations
import itertools
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Union
import numpy as np
DEFAULT_CLOSURE_TOL = 1e-09
FamilySpec = Union[Mapping[str, np.ndarray], Sequence]

def dc_mask(V: int, dims: int) -> np.ndarray:
    """The DC mode (0, ..., 0) -- the trivial character, its own stratum at every V (odd or even)."""
    m = np.zeros((V,) * dims, bool)
    m[(0,) * dims] = True
    return m

def self_conjugate_mask(V: int, dims: int) -> np.ndarray:
    """The modes fixed by complex conjugation f -> -f (mod V): a REAL conjugate-paired census counts these
    ONCE. At even V the non-DC fixed points have every coordinate in {0, V/2}; at odd V only DC is fixed
    (gcd(2, V) = 1), which is exactly why the odd-V trued lens has no nontrivial degeneracy (S7c)."""
    ix = np.indices((V,) * dims)
    m = np.ones((V,) * dims, bool)
    for f in ix:
        m &= -f % V == f % V
    return m

def power_spectrum(table: np.ndarray) -> np.ndarray:
    """A real spatial field F on Z_V^dims -> its mean-removed 2D/3D FFT power |Fhat|^2 (Parseval-complete,
    residual 0 by construction -- not a fit). The census projections are Parseval energy shares of this."""
    F = np.asarray(table, np.float64)
    F = F - F.mean()
    return np.abs(np.fft.fftn(F)) ** 2

def _as_power(spectrum: np.ndarray, kind: str) -> np.ndarray:
    """Normalize the input to a nonnegative real power array over the mode grid.
    kind='power': already |Fhat|^2 ; kind='coeff': complex Fhat -> |.|^2 ; kind='table': field -> power_spectrum."""
    if kind == 'table':
        return power_spectrum(spectrum)
    a = np.asarray(spectrum)
    if kind == 'coeff' or np.iscomplexobj(a):
        return np.abs(a.astype(np.complex128)) ** 2
    if kind != 'power':
        raise ValueError(f"trued_lens: unknown kind {kind!r} (want 'power' | 'coeff' | 'table')")
    p = a.astype(np.float64)
    if float(p.min()) < 0.0:
        raise ValueError("trued_lens: kind='power' expects a nonnegative power array (got negative entries)")
    return p

def isotypic_families(V: int, dims: int) -> 'dict[str, np.ndarray]':
    """The canonical trued family subspaces of the diagonal Z_V-translation action, each the FULL isotypic
    subspace (the shared Nyquist ray belongs to every family that contains it -- the whole point of the
    trued lens).

    dims == 2 (the [288]/[291]/[292] torus): DIFF = {(fa+fb) mod V == 0} (the (a-b)/NotEqual band; arc S1a),
             SUM = {fa == fb} (the (a+b)/mod-add band). They intersect in the Nyquist ray at even V.
    dims == 3 (AllDifferent on Z_V^3; arc S7): the three coordinate LINES of the plane P = {(fx+fy+fz) mod V
             == 0} (each an embedded pairwise-NE band) + the GENERIC PLANE (all three freqs != 0 -- the AND
             coupling term). Lines meet only at DC; the degeneracy is the self-conjugate line points (S7c).
    """
    dc = dc_mask(V, dims)
    if dims == 2:
        fa, fb = np.indices((V, V))
        return {'DIFF': ((fa + fb) % V == 0) & ~dc, 'SUM': (fa == fb) & ~dc}
    if dims == 3:
        fx, fy, fz = np.indices((V, V, V))
        onP = (fx + fy + fz) % V == 0
        return {'line_x': ((fy + fz) % V == 0) & (fx == 0) & ~dc, 'line_y': ((fx + fz) % V == 0) & (fy == 0) & ~dc, 'line_z': ((fx + fy) % V == 0) & (fz == 0) & ~dc, 'generic_plane': onP & (fx != 0) & (fy != 0) & (fz != 0)}
    raise ValueError(f'trued_lens: isotypic_families supports dims in (2, 3), got {dims}')

def plane_mask(V: int, dims: int) -> np.ndarray:
    """The full diagonal-invariant subspace: DIFF band (dims 2) / plane P (dims 3), non-DC. The union of the
    canonical families equals this at both V parities -- the closure target for a diagonal-invariant field."""
    dc = dc_mask(V, dims)
    ix = np.indices((V,) * dims)
    return (sum(ix) % V == 0) & ~dc

def _normalize_families(families: FamilySpec, shape: 'tuple[int, ...]') -> 'list[tuple[str, np.ndarray]]':
    """Accept {name: mask} | [(name, mask), ...] | [mask, ...]; validate boolean masks of the right shape."""
    if isinstance(families, Mapping):
        items = list(families.items())
    else:
        items = []
        for i, entry in enumerate(families):
            if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[0], str):
                items.append((entry[0], entry[1]))
            else:
                items.append((f'F{i}', entry))
    if not items:
        raise ValueError('trued_lens: at least one family is required')
    out = []
    for name, m in items:
        m = np.asarray(m)
        if m.dtype != bool:
            raise ValueError(f'trued_lens: family {name!r} mask must be boolean, got {m.dtype}')
        if m.shape != shape:
            raise ValueError(f'trued_lens: family {name!r} mask shape {m.shape} != spectrum shape {shape}')
        out.append((name, m))
    return out

@dataclass(frozen=True)
class SubspaceShareCensus:
    """The trued subspace-projection census of a spectrum against a set of FULL family subspaces.

    Convention-free BY CONSTRUCTION: shares are independent projections, so the record is invariant under
    family reordering (`reorder_invariant`). Intersections are reported (`intersection_shares`), never
    assigned to one family. `closure_status` is SPANNED iff the families' union captures all non-DC energy
    to `tol` (else UNSPANNED with `off_subspace_share` the honest residual -- NEVER silently renormalized).
    """
    dims: int
    V: int
    total_energy: float
    family_shares: Mapping[str, float]
    family_energy: Mapping[str, float]
    intersection_shares: Mapping[tuple, float]
    union_share: float
    inclusion_exclusion_share: float
    inclusion_exclusion_residual: float
    off_subspace_share: float
    closure_status: str
    status: str
    tol: float
    reorder_invariant: bool = True
    typed: bool = True

    def __post_init__(self) -> None:
        if self.status not in ('READ', 'VOID'):
            raise ValueError(f'SubspaceShareCensus.status {self.status!r} invalid')
        if self.status == 'READ' and self.closure_status not in ('SPANNED', 'UNSPANNED'):
            raise ValueError(f'SubspaceShareCensus.closure_status {self.closure_status!r} invalid')

def subspace_shares(spectrum: np.ndarray, families: FamilySpec, *, kind: str='power', dc: Optional[np.ndarray]=None, tol: float=DEFAULT_CLOSURE_TOL) -> SubspaceShareCensus:
    """Project a spectrum onto each family's FULL subspace and report the shares, all intersections, and the
    inclusion-exclusion closure -- the trued (convention-free, reorder-invariant) replacement for the
    priority-partition census (C127 TRUING ADDENDUM).

    spectrum: a power array |Fhat|^2 over the mode grid (kind='power'), a complex Fhat (kind='coeff'), or a
              real spatial field/table F (kind='table', mean-removed + FFT'd internally).
    families: {name: bool mask} | [(name, mask), ...] | [mask, ...]; each mask a FULL subspace over the grid.
    Returns a SubspaceShareCensus. Zero non-DC energy -> typed VOID (shares of nothing are not a number).
    """
    pw = _as_power(spectrum, kind)
    dims = pw.ndim
    V = pw.shape[0]
    if any((s != V for s in pw.shape)):
        raise ValueError(f'trued_lens: spectrum must be a cube V^dims, got {pw.shape}')
    fam = _normalize_families(families, pw.shape)
    dcm = dc_mask(V, dims) if dc is None else np.asarray(dc, bool)
    keep = ~dcm
    total = float(pw[keep].sum())
    if not total > 0.0:
        return SubspaceShareCensus(dims=dims, V=V, total_energy=0.0, family_shares={n: None for n, _ in fam}, family_energy={n: None for n, _ in fam}, intersection_shares={}, union_share=None, inclusion_exclusion_share=None, inclusion_exclusion_residual=None, off_subspace_share=None, closure_status='VOID', status='VOID', tol=tol)
    masks = {n: m & keep for n, m in fam}
    fam_energy = {n: float(pw[mk].sum()) for n, mk in masks.items()}
    fam_shares = {n: fam_energy[n] / total for n in masks}
    names = [n for n, _ in fam]
    inter_shares: 'dict[tuple, float]' = {}
    ie_sum = sum(fam_energy.values())
    for r in range(2, len(names) + 1):
        sign = -1.0 if r % 2 == 0 else 1.0
        for combo in itertools.combinations(names, r):
            inter = keep.copy()
            for n in combo:
                inter &= masks[n]
            if not inter.any():
                continue
            e = float(pw[inter].sum())
            inter_shares[tuple(sorted(combo))] = e / total
            ie_sum += sign * e
    union_mask = np.zeros_like(keep)
    for mk in masks.values():
        union_mask |= mk
    union_energy = float(pw[union_mask].sum())
    union_share = union_energy / total
    ie_share = ie_sum / total
    ie_resid = abs(ie_sum - union_energy) / total
    off_share = 1.0 - union_share
    closure = 'SPANNED' if off_share <= tol else 'UNSPANNED'
    return SubspaceShareCensus(dims=dims, V=V, total_energy=total, family_shares=fam_shares, family_energy=fam_energy, intersection_shares=inter_shares, union_share=union_share, inclusion_exclusion_share=ie_share, inclusion_exclusion_residual=ie_resid, off_subspace_share=off_share, closure_status=closure, status='READ', tol=tol)

@dataclass(frozen=True)
class PartitionShareCensus:
    """The priority-partition census (the [288]/[291]/[292] FROZEN form). A mode is assigned to the FIRST
    family (in `ordered`) whose mask contains it -- so at even V the Nyquist ray's share DEPENDS ON THE
    ORDER (`reorder_invariant` is False by construction). VALID only as the frozen definition on runs already
    filed against it; the trued `subspace_shares` supersedes it going forward (C127 TRUING ADDENDUM)."""
    dims: int
    V: int
    total_energy: float
    ordered: tuple
    shares: Mapping[str, float]
    energy: Mapping[str, float]
    status: str
    reorder_invariant: bool = False
    superseded_by: str = 'subspace_shares (C127 TRUING ADDENDUM)'
    typed: bool = True

def partition_shares(spectrum: np.ndarray, ordered_families: Sequence, *, kind: str='power', dc: Optional[np.ndarray]=None) -> PartitionShareCensus:
    """The FROZEN priority-partition read (SUPERSEDED by `subspace_shares`). `ordered_families` is an ordered
    sequence of (name, mask): each mode goes to the first family that claims it (first wins). Retained to
    reproduce filed [292]-class runs byte-for-byte and as the reorder-VARIANT contrast the trued lens
    eliminates -- see the module scope note. Do NOT use for new even-V census instantiations."""
    pw = _as_power(spectrum, kind)
    dims, V = (pw.ndim, pw.shape[0])
    fam = _normalize_families(ordered_families, pw.shape)
    dcm = dc_mask(V, dims) if dc is None else np.asarray(dc, bool)
    keep = ~dcm
    total = float(pw[keep].sum())
    claimed = dcm.copy()
    energy: 'dict[str, float]' = {}
    for name, m in fam:
        mm = m & ~claimed
        energy[name] = float(pw[mm].sum())
        claimed |= mm
    shares = {n: energy[n] / total if total > 0 else 0.0 for n in energy}
    return PartitionShareCensus(dims=dims, V=V, total_energy=total, ordered=tuple((n for n, _ in fam)), shares=shares, energy=energy, status='READ' if total > 0 else 'VOID')

@dataclass(frozen=True)
class IsotropyStratum:
    """One isotropy atom: the modes sharing a full-stabilizer type (which FAMILIES contain them + whether
    they are SELF-CONJUGATE under f -> -f). `is_degenerate` marks the self-conjugate ray on a family -- the
    ray the priority partition had to break a convention over."""
    label: str
    families: tuple
    self_conjugate: bool
    is_degenerate: bool
    count: int

@dataclass(frozen=True)
class IsotropyStratification:
    """The trued isotropy census: every mode classified into exactly one stratum by its full stabilizer,
    refined by conjugation. `partition_of_unity` asserts the strata tile the whole grid. `census_counts`
    surfaces the named strata (each family's regular stratum + DEGENERATE + DC + GENERIC); at even V=32 the
    2D DIFF/SUM regular strata + the degenerate ray read 30 / 30 / 1 (a theorem, zero choices)."""
    dims: int
    V: int
    strata: tuple
    census_counts: Mapping[str, int]
    degenerate_strata: tuple
    degenerate_count: int
    dc_count: int
    generic_count: int
    total: int
    partition_of_unity: bool
    status: str
    typed: bool = True

    def __post_init__(self) -> None:
        if not self.partition_of_unity:
            raise ValueError(f'IsotropyStratification: strata do not tile the grid (total {self.total} != V^dims)')

def isotropy_strata(V: int, dims: int, *, families: Optional[FamilySpec]=None) -> IsotropyStratification:
    """Stratify the whole Z_V^dims mode grid by full stabilizer under the diagonal translation action,
    refined by the real conjugation (f -> -f) structure -- the canonical, choice-free trued lens (C127
    TRUING ADDENDUM). The self-conjugate ray on a family is its OWN derived stratum (the degenerate ray),
    so nothing needs a priority convention. Odd V: no non-DC self-conjugate mode exists, so the degenerate
    stratum is empty and the intersection is exactly DC-class (the honest degenerate case of the lens).

    families: defaults to `isotypic_families(V, dims)`; any {name: mask} | [(name, mask), ...] accepted.
    Returns an IsotropyStratification whose strata are the atoms of the Boolean algebra generated by the
    family masks and the self-conjugate mask (DC held out as its own stratum).
    """
    fam_dict = isotypic_families(V, dims) if families is None else dict(_normalize_families(families, (V,) * dims))
    fam_items = list(fam_dict.items())
    n_fam = len(fam_items)
    dcm = dc_mask(V, dims)
    sc = self_conjugate_mask(V, dims)
    sig = np.zeros((V,) * dims, np.int64)
    for i, (_name, m) in enumerate(fam_items):
        sig |= np.asarray(m, bool).astype(np.int64) << i
    sig |= sc.astype(np.int64) << n_fam
    keep = ~dcm
    vals, counts = np.unique(sig[keep], return_counts=True)
    strata: 'list[IsotropyStratum]' = []
    for v, c in zip(vals.tolist(), counts.tolist()):
        fams = tuple((fam_items[i][0] for i in range(n_fam) if v >> i & 1))
        selfc = bool(v >> n_fam & 1)
        degen = selfc and len(fams) > 0
        if len(fams) == 0:
            label = 'GENERIC' + ('[SC]' if selfc else '')
        elif degen:
            label = 'DEGENERATE[' + '&'.join(fams) + ']'
        else:
            label = '&'.join(fams)
        strata.append(IsotropyStratum(label=label, families=fams, self_conjugate=selfc, is_degenerate=degen, count=int(c)))
    strata.sort(key=lambda s: (len(s.families) == 0, s.is_degenerate, s.label))
    census_counts: 'dict[str, int]' = {name: 0 for name, _ in fam_items}
    degenerate_strata, degen_count, generic_count = ([], 0, 0)
    for s in strata:
        if s.is_degenerate:
            degenerate_strata.append(s)
            degen_count += s.count
        elif len(s.families) == 0:
            generic_count += s.count
        elif len(s.families) == 1:
            census_counts[s.families[0]] += s.count
        else:
            census_counts[s.label] = census_counts.get(s.label, 0) + s.count
    census_counts['DEGENERATE'] = degen_count
    census_counts['DC'] = int(dcm.sum())
    census_counts['GENERIC'] = generic_count
    total = int(sum((s.count for s in strata))) + int(dcm.sum())
    return IsotropyStratification(dims=dims, V=V, strata=tuple(strata), census_counts=census_counts, degenerate_strata=tuple(degenerate_strata), degenerate_count=degen_count, dc_count=int(dcm.sum()), generic_count=generic_count, total=total, partition_of_unity=total == V ** dims, status='READ')
