"""Executable RDT Decision-Topology Diagnostic & Certifier (`atlas_whitebox.recovered.rdt_topology_certifier`).

Pure Python stdlib + `numpy` (DLL-free, zero downloads, zero bare `assert`s, `-O`-safe).

IMPORTANT SOUNDNESS & SCOPE CONTRACT:
  - All outputs of this module are **conditional IEEE-754 `float64` diagnostics given a
    caller-supplied Lipschitz constant `L`** (NOT interval-arithmetic or formally verified
    numerical certificates): any soundness guarantee is conditional on `L` being a valid global
    Lipschitz bound for `score_fn` on `K` and is subject to standard `float64` arithmetic.
  - Pairs `(y1, y2)` in `boundary_adjacency_nerve` can be linked either by certified cells
    touching within `gap_tol` OR by **traversing a shared overlap-connected component of
    uncertified boundary cells**; consequently, a nerve edge is a cover-level adjacency
    diagnostic and does not by itself certify direct boundary contact between pure-label regions.

Implements finite-cover decision-topology diagnostics corresponding to:
  - `DecisionTopologyNerve.lean` (decision cells, boundary adjacency nerve, bi-Lipschitz /
    homeomorphism invariance, substrate-agnostic realizability obstruction ladder),
  - `CertifiedCoverNerve.lean` (Lipschitz margin-ball soundness, Zero-Missed-Island theorem,
    cover overlap-graph path-connectedness, IVT opposite-label separating-wall disconnection,
    topological stability radius `eta* = min_i (margin_i - L * r_i)`, masked-oracle worklist),
  - `DynamicRDTQuotientEquivalence.lean` (static-vs-dynamic write-class separation diagnostics),
  - `QuadraticHyperboloidCurvature.lean` (score-only hyperboloid apex extraction), and
  - `CausalInterventionTransport.lean` (4-corner 2-face Hodge curl `|R| / 4` non-additivity floor).

Honest prior-art calibration:
  - Adaptive Lipschitz / branch-and-bound box verification builds on convergent verification
    literature: Wang-Zhang et al. (Beta-CROWN, arXiv:2103.06624), Shi et al. (GenBaB,
    arXiv:2405.21063), Lookahead Branching (arXiv:2607.17290), and Fukuda et al. (SaBRe,
    arXiv:2608.13118).
  - Decision-region nerve & topological complexity builds on Leray (1945), Naitzat-Zhitnikov-Lim
    (arXiv:2004.06093), and Grigsby-Lindsey (arXiv:2008.09052).
  - Executable diagnostic scope: computes a finite Lipschitz box cover in `float64` with
    overlap-graph components, cover-level boundary-adjacency nerve, zero-gap IVT opposite-label
    separating-wall diagnostics, midpoint non-convexity witnesses, 4-corner 2-face Hodge curl
    floors, stability radius `eta*`, footprint-masked refinement proposer (A15), and score-only
    hyperboloid apex extraction.
"""
from __future__ import annotations
import itertools
import math
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Sequence
import numpy as np

@dataclass(frozen=True)
class CertifiedCell:
    """Axis-aligned box `B = [lo, hi] subseteq closedBall(center, radius)` with certified constant label."""
    cell_id: int
    lo: np.ndarray
    hi: np.ndarray
    center: np.ndarray
    radius: float
    label: int
    margin: float
    slack: float

@dataclass(frozen=True)
class BoundaryCell:
    """Uncertified box intersecting or lying within `L * radius` of the decision boundary."""
    lo: np.ndarray
    hi: np.ndarray
    center: np.ndarray
    radius: float
    label: int
    margin: float

@dataclass(frozen=True)
class SeparatingWallWitness:
    """IVT zero-gap opposite-label separating hyperplane certifying disconnection of two components."""
    label: int
    comp_a: int
    comp_b: int
    point_a: np.ndarray
    point_b: np.ndarray
    normal: np.ndarray
    threshold: float
    wall_cell_ids: tuple[int, ...]
    min_wall_slack: float

@dataclass(frozen=True)
class NonConvexityWitness:
    """Certified midpoint non-convexity witness: `x1, x2 in C_y` while `(x1 + x2)/2 in C_{y'}` (`y' != y`)."""
    label: int
    x1: np.ndarray
    x2: np.ndarray
    midpoint: np.ndarray
    midpoint_label: int
    midpoint_margin: float
    midpoint_slack: float

@dataclass(frozen=True)
class RDTTopologyCertificate:
    """Conditional `float64` finite-cover decision-topology diagnostic over compact box `K = [domain_lo, domain_hi]`.

    Soundness is conditional on the caller-supplied `lipschitz_L` being a valid global Lipschitz bound
    for `score_fn` on `K` (and subject to IEEE-754 `float64` arithmetic; not interval-arithmetic verified).
    `boundary_adjacency_nerve` may link label pairs traversing a shared component of uncertified boundary cells.
    """
    domain_lo: np.ndarray
    domain_hi: np.ndarray
    lipschitz_L: float
    min_radius: float
    certified_cells: tuple[CertifiedCell, ...]
    boundary_cells: tuple[BoundaryCell, ...]
    certified_volume_fraction: float
    labels_present: tuple[int, ...]
    components_by_label: dict[int, tuple[tuple[int, ...], ...]]
    boundary_adjacency_nerve: tuple[tuple[int, int], ...]
    disconnection_witnesses: tuple[SeparatingWallWitness, ...]
    nonconvexity_witnesses: tuple[NonConvexityWitness, ...]
    hodge_2face_curl: float
    hodge_linf_floor: float
    hodge_l2_floor: float
    eta_star: float
    realizability_lower_bound: str
    worklist_evaluations: int

def winner_and_margin(scores: np.ndarray) -> tuple[int, float]:
    """Deterministic top-1 winner `y` and margin `s_y - max_{j != y} s_j` (zero extra array allocations)."""
    n = len(scores)
    if n < 2:
        raise ValueError(f'Expected at least 2 class scores, got length {n}')
    s0 = float(scores[0])
    s1 = float(scores[1])
    if n == 2:
        if s0 >= s1:
            return (0, s0 - s1)
        return (1, s1 - s0)
    if s0 >= s1:
        best_i, best_v, second_v = (0, s0, s1)
    else:
        best_i, best_v, second_v = (1, s1, s0)
    for j in range(2, n):
        v = float(scores[j])
        if v > best_v:
            second_v = best_v
            best_v = v
            best_i = j
        elif v > second_v:
            second_v = v
    return (best_i, best_v - second_v)

def box_slice_interval(lo: np.ndarray, hi: np.ndarray, normal: np.ndarray) -> tuple[float, float]:
    """Exact `[min_{x in [lo, hi]} <n, x>, max_{x in [lo, hi]} <n, x>]`."""
    pos = normal >= 0.0
    mn = float(np.sum(np.where(pos, normal * lo, normal * hi)))
    mx = float(np.sum(np.where(pos, normal * hi, normal * lo)))
    return (mn, mx)

def box_contains(lo: np.ndarray, hi: np.ndarray, x: np.ndarray, tol: float=1e-12) -> bool:
    return bool(np.all(x >= lo - tol) and np.all(x <= hi + tol))

def boxes_overlap(a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray, tol: float=1e-12) -> bool:
    return bool(np.all(a_lo <= b_hi + tol) and np.all(b_lo <= a_hi + tol))

def _split_box(lo: np.ndarray, hi: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Subdivide box into `2^d` orthants for `d <= 3`, or bisect longest axis for `d > 3`."""
    d = lo.shape[0]
    if d == 2:
        l0, l1 = (float(lo[0]), float(lo[1]))
        h0, h1 = (float(hi[0]), float(hi[1]))
        m0, m1 = (0.5 * (l0 + h0), 0.5 * (l1 + h1))
        return [(np.array((l0, l1), dtype=np.float64), np.array((m0, m1), dtype=np.float64)), (np.array((m0, l1), dtype=np.float64), np.array((h0, m1), dtype=np.float64)), (np.array((l0, m1), dtype=np.float64), np.array((m0, h1), dtype=np.float64)), (np.array((m0, m1), dtype=np.float64), np.array((h0, h1), dtype=np.float64))]
    mid = 0.5 * (lo + hi)
    if d <= 3:
        children: list[tuple[np.ndarray, np.ndarray]] = []
        for mask in range(1 << d):
            c_lo = np.empty(d, dtype=np.float64)
            c_hi = np.empty(d, dtype=np.float64)
            for ax in range(d):
                if mask >> ax & 1:
                    c_lo[ax] = mid[ax]
                    c_hi[ax] = hi[ax]
                else:
                    c_lo[ax] = lo[ax]
                    c_hi[ax] = mid[ax]
            children.append((c_lo, c_hi))
        return children
    ax = int(np.argmax(hi - lo))
    c1_hi = hi.copy()
    c1_hi[ax] = mid[ax]
    c2_lo = lo.copy()
    c2_lo[ax] = mid[ax]
    return [(lo.copy(), c1_hi), (c2_lo, hi.copy())]

def mask_refinement_proposer(proposer: Callable[[dict[str, Any]], bool] | None) -> Callable[[np.ndarray, np.ndarray, float, float], bool]:
    """A15 footprint-masked proposer wrapper (`CoreHardeningExtensions.maskedProposer`):
    exposes ONLY local box footprint `(lo, hi, radius, margin)` to any untrusted split-priority oracle.
    """
    if proposer is None:
        return lambda _lo, _hi, _r, _m: True

    def _masked(lo: np.ndarray, hi: np.ndarray, radius: float, margin: float) -> bool:
        footprint = {'lo': lo.copy(), 'hi': hi.copy(), 'radius': float(radius), 'margin': float(margin)}
        return bool(proposer(footprint))
    return _masked

def _boxes_overlap_matrix(lo_a: np.ndarray, hi_a: np.ndarray, lo_b: np.ndarray, hi_b: np.ndarray, tol: float) -> np.ndarray:
    """Fast exact `(na, nb)` boolean overlap matrix for axis-aligned boxes."""
    if lo_a.shape[1] == 2:
        return (lo_a[:, 0:1] <= hi_b[None, :, 0] + tol) & (lo_b[None, :, 0] <= hi_a[:, 0:1] + tol) & (lo_a[:, 1:2] <= hi_b[None, :, 1] + tol) & (lo_b[None, :, 1] <= hi_a[:, 1:2] + tol)
    return np.all((lo_a[:, None, :] <= hi_b[None, :, :] + tol) & (lo_b[None, :, :] <= hi_a[:, None, :] + tol), axis=2)

def _union_find_from_overlap_matrix(lo_arr: np.ndarray, hi_arr: np.ndarray, tol: float) -> list[int]:
    """Fast vectorized overlap-graph Union-Find on `(n, d)` box arrays."""
    n = lo_arr.shape[0]
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    if n <= 1:
        return parent
    ov = _boxes_overlap_matrix(lo_arr, hi_arr, lo_arr, hi_arr, tol)
    rows, cols = np.nonzero(np.triu(ov, k=1))
    for i_idx, j_idx in zip(rows.tolist(), cols.tolist()):
        ri = find(i_idx)
        rj = find(j_idx)
        if ri != rj:
            parent[rj] = ri
    return [find(i) for i in range(n)]

def _compute_overlap_components(cells: Sequence[CertifiedCell], tol: float=1e-12) -> dict[int, tuple[tuple[int, ...], ...]]:
    by_label: dict[int, list[int]] = {}
    for idx, cell in enumerate(cells):
        by_label.setdefault(cell.label, []).append(idx)
    comps_by_label: dict[int, tuple[tuple[int, ...], ...]] = {}
    for label, indices in sorted(by_label.items()):
        lo_arr = np.array([cells[i].lo for i in indices], dtype=np.float64)
        hi_arr = np.array([cells[i].hi for i in indices], dtype=np.float64)
        roots = _union_find_from_overlap_matrix(lo_arr, hi_arr, tol)
        groups: dict[int, list[int]] = {}
        for i, r in enumerate(roots):
            groups.setdefault(r, []).append(cells[indices[i]].cell_id)
        sorted_groups = tuple((tuple(sorted(g)) for g in sorted(groups.values(), key=lambda g: (-len(g), g[0]))))
        comps_by_label[label] = sorted_groups
    return comps_by_label

def _compute_boundary_adjacency_nerve(cells: Sequence[CertifiedCell], boundary_cells: Sequence[BoundaryCell], gap_tol: float) -> tuple[tuple[int, int], ...]:
    """Compute cover-level boundary-adjacency nerve diagnostic pairs `(y1, y2)` (`y1 < y2`).

    Two labels are paired if their certified cells touch within `gap_tol` OR both touch the same
    overlap-connected component of uncertified boundary cells. Because pairs can traverse uncertified
    boundary cells, an edge here is a cover-level adjacency diagnostic rather than a certified direct
    contact between pure-label interiors.
    """
    edges: set[tuple[int, int]] = set()
    if not cells:
        return ()
    lo_arr = np.array([c.lo for c in cells], dtype=np.float64)
    hi_arr = np.array([c.hi for c in cells], dtype=np.float64)
    labels = np.array([c.label for c in cells], dtype=np.int64)
    n_unique = len(set(labels.tolist()))
    max_edges = n_unique * (n_unique - 1) // 2
    if max_edges == 0:
        return ()
    close = _boxes_overlap_matrix(lo_arr, hi_arr, lo_arr, hi_arr, gap_tol)
    diff = labels[:, None] != labels[None, :]
    rs, cs = np.nonzero(np.triu(close & diff, k=1))
    for r_idx, c_idx in zip(rs.tolist(), cs.tolist()):
        a, b = (int(labels[r_idx]), int(labels[c_idx]))
        edges.add((a, b) if a < b else (b, a))
    if len(edges) == max_edges:
        return tuple(sorted(edges))
    if boundary_cells:
        b_lo = np.array([bc.lo for bc in boundary_cells], dtype=np.float64)
        b_hi = np.array([bc.hi for bc in boundary_cells], dtype=np.float64)
        roots = _union_find_from_overlap_matrix(b_lo, b_hi, 1e-12)
        touch = _boxes_overlap_matrix(b_lo, b_hi, lo_arr, hi_arr, 1e-12)
        b_hits, c_hits = np.nonzero(touch)
        comp_labels: dict[int, set[int]] = {}
        for bi, ci in zip(b_hits.tolist(), c_hits.tolist()):
            comp_labels.setdefault(roots[bi], set()).add(int(labels[ci]))
        for lbl_set in comp_labels.values():
            sorted_lbls = sorted(lbl_set)
            for idx_a in range(len(sorted_lbls)):
                for idx_b in range(idx_a + 1, len(sorted_lbls)):
                    edges.add((sorted_lbls[idx_a], sorted_lbls[idx_b]))
    return tuple(sorted(edges))

def _find_separating_walls(certified_cells: Sequence[CertifiedCell], boundary_cells: Sequence[BoundaryCell], comps_by_label: dict[int, tuple[tuple[int, ...], ...]], tol: float=1e-12) -> tuple[SeparatingWallWitness, ...]:
    """Certify zero-gap opposite-label separating hyperplanes (`CertifiedCoverNerve` IVT theorem)."""
    if not certified_cells:
        return ()
    id_to_cell = {c.cell_id: c for c in certified_cells}
    d = certified_cells[0].lo.shape[0]
    c_lo = np.array([c.lo for c in certified_cells], dtype=np.float64)
    c_hi = np.array([c.hi for c in certified_cells], dtype=np.float64)
    c_lbl = np.array([c.label for c in certified_cells], dtype=np.int64)
    b_lo = np.array([b.lo for b in boundary_cells], dtype=np.float64) if boundary_cells else np.empty((0, d))
    b_hi = np.array([b.hi for b in boundary_cells], dtype=np.float64) if boundary_cells else np.empty((0, d))
    witnesses: list[SeparatingWallWitness] = []
    for label, comps in sorted(comps_by_label.items()):
        if len(comps) < 2:
            continue
        reps = [max((id_to_cell[cid] for cid in comp), key=lambda c: c.slack) for comp in comps]
        for ia in range(len(comps)):
            for ib in range(ia + 1, len(comps)):
                ca, cb = (reps[ia], reps[ib])
                chord = cb.center - ca.center
                chord_nrm = float(np.linalg.norm(chord))
                normals: list[np.ndarray] = []
                if chord_nrm > 1e-12:
                    normals.append(chord / chord_nrm)
                for ax in range(d):
                    e = np.zeros(d, dtype=np.float64)
                    e[ax] = 1.0
                    normals.append(e)
                if d == 2:
                    inv_s2 = 1.0 / math.sqrt(2.0)
                    normals.append(np.array([inv_s2, inv_s2], dtype=np.float64))
                    normals.append(np.array([inv_s2, -inv_s2], dtype=np.float64))
                found: SeparatingWallWitness | None = None
                for n_raw in normals:
                    pa = float(np.dot(n_raw, ca.center))
                    pb = float(np.dot(n_raw, cb.center))
                    if abs(pb - pa) < 1e-09:
                        continue
                    n_vec = n_raw if pa < pb else -n_raw
                    t_lo, t_hi = (pa, pb) if pa < pb else (-pa, -pb)
                    pos = n_vec >= 0.0
                    c_min = np.sum(np.where(pos, n_vec * c_lo, n_vec * c_hi), axis=1)
                    c_max = np.sum(np.where(pos, n_vec * c_hi, n_vec * c_lo), axis=1)
                    if b_lo.shape[0] > 0:
                        b_min = np.sum(np.where(pos, n_vec * b_lo, n_vec * b_hi), axis=1)
                        b_max = np.sum(np.where(pos, n_vec * b_hi, n_vec * b_lo), axis=1)
                    else:
                        b_min = np.empty(0)
                        b_max = np.empty(0)
                    for frac in (0.5, 0.35, 0.65, 0.25, 0.75):
                        t_val = t_lo + frac * (t_hi - t_lo)
                        if b_min.shape[0] > 0 and bool(np.any((b_min <= t_val + tol) & (t_val - tol <= b_max))):
                            continue
                        hit_cert = (c_min <= t_val + tol) & (t_val - tol <= c_max)
                        if not bool(np.any(hit_cert)):
                            continue
                        if bool(np.any(c_lbl[hit_cert] == label)):
                            continue
                        wall_idx = np.flatnonzero(hit_cert)
                        wall_ids = tuple((certified_cells[int(k)].cell_id for k in wall_idx))
                        min_wall_slack = min((certified_cells[int(k)].slack for k in wall_idx))
                        found = SeparatingWallWitness(label=label, comp_a=ia, comp_b=ib, point_a=ca.center.copy(), point_b=cb.center.copy(), normal=n_vec.copy(), threshold=t_val, wall_cell_ids=wall_ids, min_wall_slack=min_wall_slack)
                        break
                    if found is not None:
                        break
                if found is not None:
                    witnesses.append(found)
    return tuple(witnesses)

def _find_nonconvexity_witnesses(certified_cells: Sequence[CertifiedCell], tol: float=1e-12, max_candidates_per_label: int=16) -> tuple[NonConvexityWitness, ...]:
    """Find certified midpoint non-convexity witnesses (`x1, x2 in C_y`, `(x1 + x2)/2 in C_{y'}` with `y' != y`)."""
    if not certified_cells:
        return ()
    c_lo = np.array([c.lo for c in certified_cells], dtype=np.float64)
    c_hi = np.array([c.hi for c in certified_cells], dtype=np.float64)
    c_lbl = np.array([c.label for c in certified_cells], dtype=np.int64)
    by_label: dict[int, list[CertifiedCell]] = {}
    for cell in certified_cells:
        by_label.setdefault(cell.label, []).append(cell)
    witnesses: list[NonConvexityWitness] = []
    for label, lcells in sorted(by_label.items()):
        if len(lcells) < 2:
            continue
        other_idx = np.flatnonzero(c_lbl != label)
        if other_idx.size == 0:
            continue
        o_lo = c_lo[other_idx]
        o_hi = c_hi[other_idx]
        centers = np.array([c.center for c in lcells], dtype=np.float64)
        mean_c = np.mean(centers, axis=0)
        dists = np.sum((centers - mean_c[None, :]) ** 2, axis=1)
        order = np.argsort(-dists)
        cand = [lcells[int(k)] for k in order[:max_candidates_per_label]]
        k_n = len(cand)
        iu, ju = np.triu_indices(k_n, k=1)
        cand_centers = np.array([c.center for c in cand], dtype=np.float64)
        mids = 0.5 * (cand_centers[iu] + cand_centers[ju])
        in_box = np.all((mids[:, None, :] >= o_lo[None, :, :] - tol) & (mids[:, None, :] <= o_hi[None, :, :] + tol), axis=2)
        pair_hits, other_hits = np.nonzero(in_box)
        if pair_hits.size > 0:
            best_w: NonConvexityWitness | None = None
            for p_idx, o_rel in zip(pair_hits.tolist(), other_hits.tolist()):
                hit_cell = certified_cells[int(other_idx[o_rel])]
                if best_w is None or hit_cell.slack > best_w.midpoint_slack:
                    ci = cand[int(iu[p_idx])]
                    cj = cand[int(ju[p_idx])]
                    best_w = NonConvexityWitness(label=label, x1=ci.center.copy(), x2=cj.center.copy(), midpoint=mids[p_idx].copy(), midpoint_label=hit_cell.label, midpoint_margin=hit_cell.margin, midpoint_slack=hit_cell.slack)
            if best_w is not None:
                witnesses.append(best_w)
    return tuple(witnesses)

def _compute_2face_hodge_curl(score_fn: Callable[[np.ndarray], np.ndarray], domain_lo: np.ndarray, domain_hi: np.ndarray, *, hodge_axes: tuple[int, int]=(0, 1)) -> tuple[float, float, float]:
    """Compute exact 4-corner 2-face Hodge curl `R = f(1,1) - f(1,0) - f(0,1) + f(0,0)` on `s_0 - s_1`."""
    d = domain_lo.shape[0]
    if d < 2:
        return (0.0, 0.0, 0.0)
    a0, a1 = hodge_axes
    base = 0.5 * (domain_lo + domain_hi)

    def corner(b0: bool, b1: bool) -> float:
        pt = base.copy()
        pt[a0] = domain_hi[a0] if b0 else domain_lo[a0]
        pt[a1] = domain_hi[a1] if b1 else domain_lo[a1]
        sc = np.asarray(score_fn(pt), dtype=np.float64).ravel()
        return float(sc[0] - sc[1])
    R = corner(True, True) - corner(True, False) - corner(False, True) + corner(False, False)
    return (R, abs(R) / 4.0, R * R / 4.0)

def certify_decision_topology(score_fn: Callable[[np.ndarray], np.ndarray], lipschitz_L: float, domain_lo: Sequence[float] | np.ndarray, domain_hi: Sequence[float] | np.ndarray, *, min_radius: float=0.12, max_depth: int=8, init_subdiv: int=1, hodge_tol: float=1e-06, proposer: Callable[[dict[str, Any]], bool] | None=None) -> RDTTopologyCertificate:
    """Compute conditional `float64` decision-region topology diagnostics on compact box `K = [domain_lo, domain_hi] subseteq R^d`.

    Conditional soundness notice: all outputs are **conditional `float64` diagnostics given the
    caller-supplied `lipschitz_L`** (not interval-arithmetic certificates). An adaptive footprint-masked
    box-cover worklist marks boxes constant-label whenever `lipschitz_L * radius < margin(center)`.
    Returns an `RDTTopologyCertificate` containing:
      - certified interior cells & stability radius `eta* = min_i (margin_i - L * r_i)`,
      - cover overlap-graph connected components per label & cover-level boundary-adjacency nerve
        (note: nerve edges may traverse uncertified boundary-cell components),
      - zero-gap IVT opposite-label separating-wall disconnection diagnostics,
      - midpoint non-convexity witnesses,
      - 4-corner 2-face Hodge curl `R` and additive impossibility floors `|R|/4`, `R^2/4`, and
      - `realizability_lower_bound` (`CLASS_0 | CLASS_1 | CLASS_2`).
    """
    lo = np.asarray(domain_lo, dtype=np.float64).ravel()
    hi = np.asarray(domain_hi, dtype=np.float64).ravel()
    if lo.shape != hi.shape or lo.ndim != 1 or (not bool(np.all(hi > lo))):
        raise ValueError('domain_lo and domain_hi must be 1-D arrays with domain_hi > domain_lo')
    if lipschitz_L <= 0.0:
        raise ValueError('lipschitz_L must be strictly positive')
    if min_radius <= 0.0:
        raise ValueError('min_radius must be strictly positive')
    certified: list[CertifiedCell] = []
    boundary: list[BoundaryCell] = []
    evals = 0
    if lo.shape[0] == 2 and proposer is None:
        wl2: deque[tuple[float, float, float, float, int]] = deque()
        if init_subdiv <= 1:
            wl2.append((float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]), 0))
        else:
            e0 = np.linspace(lo[0], hi[0], init_subdiv + 1).tolist()
            e1 = np.linspace(lo[1], hi[1], init_subdiv + 1).tolist()
            for i0 in range(init_subdiv):
                for i1 in range(init_subdiv):
                    wl2.append((e0[i0], e1[i1], e0[i0 + 1], e1[i1 + 1], 0))
        pt2 = np.empty(2, dtype=np.float64)
        while wl2:
            l0, l1, h0, h1, depth = wl2.popleft()
            c0 = 0.5 * (l0 + h0)
            c1 = 0.5 * (l1 + h1)
            d0 = 0.5 * (h0 - l0)
            d1 = 0.5 * (h1 - l1)
            radius = math.hypot(d0, d1)
            pt2[0] = c0
            pt2[1] = c1
            scores = score_fn(pt2)
            evals += 1
            label, margin = winner_and_margin(scores)
            slack = margin - lipschitz_L * radius
            if slack > 0.0:
                certified.append(CertifiedCell(cell_id=len(certified), lo=np.array((l0, l1), dtype=np.float64), hi=np.array((h0, h1), dtype=np.float64), center=np.array((c0, c1), dtype=np.float64), radius=radius, label=label, margin=margin, slack=slack))
            elif radius > min_radius and depth < max_depth:
                nd = depth + 1
                wl2.append((l0, l1, c0, c1, nd))
                wl2.append((l0, c1, c0, h1, nd))
                wl2.append((c0, l1, h0, c1, nd))
                wl2.append((c0, c1, h0, h1, nd))
            else:
                boundary.append(BoundaryCell(lo=np.array((l0, l1), dtype=np.float64), hi=np.array((h0, h1), dtype=np.float64), center=np.array((c0, c1), dtype=np.float64), radius=radius, label=label, margin=margin))
    else:
        masked_proposer = mask_refinement_proposer(proposer)
        worklist: deque[tuple[np.ndarray, np.ndarray, int]] = deque()
        if init_subdiv <= 1:
            worklist.append((lo.copy(), hi.copy(), 0))
        else:
            d = lo.shape[0]
            edges = [np.linspace(lo[ax], hi[ax], init_subdiv + 1) for ax in range(d)]
            import itertools
            for idxs in itertools.product(range(init_subdiv), repeat=d):
                c_lo = np.array([edges[ax][idxs[ax]] for ax in range(d)], dtype=np.float64)
                c_hi = np.array([edges[ax][idxs[ax] + 1] for ax in range(d)], dtype=np.float64)
                worklist.append((c_lo, c_hi, 0))
        while worklist:
            b_lo, b_hi, depth = worklist.popleft()
            center = 0.5 * (b_lo + b_hi)
            half = 0.5 * (b_hi - b_lo)
            radius = math.sqrt(float(np.dot(half, half)))
            scores = score_fn(center)
            evals += 1
            label, margin = winner_and_margin(scores)
            slack = margin - lipschitz_L * radius
            if slack > 0.0:
                certified.append(CertifiedCell(cell_id=len(certified), lo=b_lo, hi=b_hi, center=center, radius=radius, label=label, margin=margin, slack=slack))
            elif radius > min_radius and depth < max_depth and masked_proposer(b_lo, b_hi, radius, margin):
                for c_lo, c_hi in _split_box(b_lo, b_hi):
                    worklist.append((c_lo, c_hi, depth + 1))
            else:
                boundary.append(BoundaryCell(lo=b_lo, hi=b_hi, center=center, radius=radius, label=label, margin=margin))
    total_vol = float(np.prod(hi - lo))
    if certified:
        c_lo_all = np.array([c.lo for c in certified], dtype=np.float64)
        c_hi_all = np.array([c.hi for c in certified], dtype=np.float64)
        cert_vol = float(np.sum(np.prod(c_hi_all - c_lo_all, axis=1)))
    else:
        cert_vol = 0.0
    vol_frac = cert_vol / total_vol if total_vol > 0.0 else 0.0
    comps_by_label = _compute_overlap_components(certified)
    labels_present = tuple(sorted(comps_by_label.keys()))
    nerve = _compute_boundary_adjacency_nerve(certified, boundary, gap_tol=2.0 * min_radius)
    disconnections = _find_separating_walls(certified, boundary, comps_by_label)
    nonconvexities = _find_nonconvexity_witnesses(certified)
    hodge_curl, hodge_linf, hodge_l2 = _compute_2face_hodge_curl(score_fn, lo, hi)
    eta_star = min((c.slack for c in certified), default=0.0)
    if len(disconnections) > 0 or hodge_linf > hodge_tol:
        tier = 'CLASS_2_DISCONNECTED_OR_INTERACTING'
    elif len(nonconvexities) > 0:
        tier = 'CLASS_1_CURVED_NONCONVEX'
    else:
        tier = 'CLASS_0_LINEAR_POSSIBLE'
    return RDTTopologyCertificate(domain_lo=lo, domain_hi=hi, lipschitz_L=float(lipschitz_L), min_radius=float(min_radius), certified_cells=tuple(certified), boundary_cells=tuple(boundary), certified_volume_fraction=vol_frac, labels_present=labels_present, components_by_label=comps_by_label, boundary_adjacency_nerve=nerve, disconnection_witnesses=disconnections, nonconvexity_witnesses=nonconvexities, hodge_2face_curl=hodge_curl, hodge_linf_floor=hodge_linf, hodge_l2_floor=hodge_l2, eta_star=eta_star, realizability_lower_bound=tier, worklist_evaluations=evals)

def extract_hyperboloid_apex_from_score_fn(score_fn: Callable[[np.ndarray], np.ndarray], cert: RDTTopologyCertificate, *, class_a: int=0, class_b: int=1, n_bisect: int=55, n_coord_refine: int=48) -> tuple[float, np.ndarray]:
    """Purely black-box score-function extraction of the minimum-norm boundary apex `r_min`
    from `cert.boundary_cells` via radial bisection + tangent coordinate minimization.
    """
    if not cert.boundary_cells:
        raise ValueError('No boundary cells available to bracket hyperboloid apex')

    def diff_fn(x: np.ndarray) -> float:
        sc = score_fn(x)
        return float(sc[class_a]) - float(sc[class_b])
    origin_sign = diff_fn(np.zeros_like(cert.domain_lo))
    if abs(origin_sign) < 1e-15:
        return (0.0, np.zeros_like(cert.domain_lo))
    closest = min(cert.boundary_cells, key=lambda b: float(np.dot(b.center, b.center)))
    u = closest.center.copy()
    u_nrm = float(np.linalg.norm(u))
    if u_nrm < 1e-12:
        return (0.0, np.zeros_like(u))
    u = u / u_nrm

    def radial_root(direction: np.ndarray, hint_hi: float) -> tuple[float, np.ndarray] | None:
        d_unit = direction / math.sqrt(float(np.dot(direction, direction)))
        r_lo = 0.0
        f_lo = origin_sign
        r_hi = hint_hi
        f_hi = diff_fn(r_hi * d_unit)
        while f_hi * origin_sign > 0.0:
            r_lo, f_lo = (r_hi, f_hi)
            r_hi *= 2.0
            if r_hi > 10000.0:
                return None
            f_hi = diff_fn(r_hi * d_unit)
        for it in range(n_bisect):
            if r_hi - r_lo < 1e-14:
                break
            if it % 4 != 3 and abs(f_hi - f_lo) > 1e-18:
                r_mid = r_lo - f_lo * (r_hi - r_lo) / (f_hi - f_lo)
                if not r_lo + 1e-15 < r_mid < r_hi - 1e-15:
                    r_mid = 0.5 * (r_lo + r_hi)
            else:
                r_mid = 0.5 * (r_lo + r_hi)
            f_mid = diff_fn(r_mid * d_unit)
            if abs(f_mid) < 1e-15:
                r_lo = r_hi = r_mid
                break
            if f_mid * origin_sign > 0.0:
                r_lo, f_lo = (r_mid, f_mid)
            else:
                r_hi, f_hi = (r_mid, f_mid)
        r_star = 0.5 * (r_lo + r_hi)
        return (r_star, r_star * d_unit)
    res = radial_root(u, max(u_nrm * 1.5, 0.5))
    if res is None:
        raise RuntimeError('Failed to bracket radial boundary root')
    best_r, best_pt = res
    d_dim = u.shape[0]
    if d_dim == 2:
        phi = 0.5 * (math.sqrt(5.0) - 1.0)
        th0 = math.atan2(float(best_pt[1]), float(best_pt[0]))
        a_th, b_th = (th0 - 0.6, th0 + 0.6)

        def eval_angle(th: float) -> tuple[float, np.ndarray]:
            res_th = radial_root(np.array((math.cos(th), math.sin(th)), dtype=np.float64), best_r * 1.5)
            if res_th is None:
                return (float('inf'), best_pt)
            return res_th
        c_th = b_th - phi * (b_th - a_th)
        d_th = a_th + phi * (b_th - a_th)
        rc, pc = eval_angle(c_th)
        rd, pd = eval_angle(d_th)
        for _ in range(36):
            if b_th - a_th < 1e-08:
                break
            if rc < rd:
                b_th = d_th
                d_th, rd, pd = (c_th, rc, pc)
                c_th = b_th - phi * (b_th - a_th)
                rc, pc = eval_angle(c_th)
            else:
                a_th = c_th
                c_th, rc, pc = (d_th, rd, pd)
                d_th = a_th + phi * (b_th - a_th)
                rd, pd = eval_angle(d_th)
        if rc < best_r:
            best_r, best_pt = (rc, pc)
        if rd < best_r:
            best_r, best_pt = (rd, pd)
        return (best_r, best_pt)
    step = 0.25
    for _ in range(n_coord_refine):
        if step < 1e-10:
            break
        improved = False
        base_u = best_pt / best_r
        for ax in range(d_dim):
            for sgn in (-1.0, 1.0):
                cand_u = base_u.copy()
                cand_u[ax] += sgn * step
                cand_res = radial_root(cand_u, best_r * 1.15)
                if cand_res is not None and cand_res[0] < best_r:
                    best_r, best_pt = cand_res
                    base_u = best_pt / best_r
                    improved = True
        if not improved:
            step *= 0.25
    return (best_r, best_pt)

@dataclass(frozen=True)
class SimplicialHomologyCertificate:
    """Exact arbitrary-degree simplicial cohomology and Eckmann-Hodge Laplacian summary.

    `betti_numbers` are computed via exact rational (`Fraction`) rank elimination on integer
    coboundary matrices `d_q`; `hodge_harmonic_nullities` independently count harmonic zero
    modes of `L_q = d_{q-1} d_{q-1}^T + d_q^T d_q` in `float64` (`eigvalsh`).
    """
    max_degree: int
    f_vector: tuple[int, ...]
    euler_characteristic: int
    betti_numbers: tuple[int, ...]
    hodge_harmonic_nullities: tuple[int, ...]
    max_d2_residual: float
    max_hodge_harmonic_residual: float
    euler_poincare_residual: int

def validate_simplicial_complex(simplices: Sequence[Sequence[Any]]) -> tuple[tuple[Any, ...], ...]:
    """Validate and canonicalize a finite abstract simplicial complex (`IsSimplicialComplex`).

    Each simplex is normalized to a sorted tuple of distinct vertices. Raises `ValueError` if
    an empty simplex or duplicate vertex appears, or if any nonempty codimension-1 face is missing.
    """
    canon_set: set[tuple[Any, ...]] = set()
    for raw in simplices:
        verts = tuple(sorted(raw))
        if len(verts) == 0:
            raise ValueError('Simplicial complex must not contain the empty simplex')
        if len(set(verts)) != len(verts):
            raise ValueError(f'Simplex contains duplicate vertices: {raw!r}')
        canon_set.add(verts)
    for simp in canon_set:
        if len(simp) >= 2:
            for j in range(len(simp)):
                face = simp[:j] + simp[j + 1:]
                if face not in canon_set:
                    raise ValueError(f'Simplicial complex is not downward-closed: simplex {simp!r} is missing face {face!r}')
    return tuple(sorted(canon_set, key=lambda s: (len(s), s)))

def _simplices_by_degree(canon_simplices: tuple[tuple[Any, ...], ...]) -> dict[int, tuple[tuple[Any, ...], ...]]:
    by_deg: dict[int, list[tuple[Any, ...]]] = {}
    for s in canon_simplices:
        by_deg.setdefault(len(s) - 1, []).append(s)
    return {q: tuple(sorted(ss)) for q, ss in by_deg.items()}

def simplicial_coboundary_matrix(simplices: Sequence[Sequence[Any]], degree: int) -> np.ndarray:
    """Exact `(f_{q+1}, f_q)` real coboundary matrix `d_q` (`(d_q w)(tau) = sum_j (-1)^j w(face_j tau)`)."""
    if degree < 0:
        raise ValueError(f'Degree must be non-negative, got {degree}')
    canon = validate_simplicial_complex(simplices)
    by_deg = _simplices_by_degree(canon)
    q_simps = by_deg.get(degree, ())
    qp1_simps = by_deg.get(degree + 1, ())
    mat = np.zeros((len(qp1_simps), len(q_simps)), dtype=np.float64)
    if not q_simps or not qp1_simps:
        return mat
    q_index = {s: idx for idx, s in enumerate(q_simps)}
    for row_idx, tau in enumerate(qp1_simps):
        for j in range(len(tau)):
            face = tau[:j] + tau[j + 1:]
            col_idx = q_index[face]
            mat[row_idx, col_idx] += -1.0 if j % 2 == 1 else 1.0
    return mat

def eckmann_hodge_laplacian(simplices: Sequence[Sequence[Any]], degree: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(L_down, L_up, L_total)` on `C^q(K; R)` matching `downLaplacian`, `upLaplacian`, `hodgeLaplacian`."""
    if degree < 0:
        raise ValueError(f'Degree must be non-negative, got {degree}')
    canon = validate_simplicial_complex(simplices)
    by_deg = _simplices_by_degree(canon)
    n_q = len(by_deg.get(degree, ()))
    d_q = simplicial_coboundary_matrix(canon, degree)
    L_up = d_q.T @ d_q if n_q > 0 else np.zeros((0, 0), dtype=np.float64)
    if degree == 0:
        L_down = np.zeros((n_q, n_q), dtype=np.float64)
    else:
        d_prev = simplicial_coboundary_matrix(canon, degree - 1)
        L_down = d_prev @ d_prev.T if n_q > 0 else np.zeros((0, 0), dtype=np.float64)
    return (L_down, L_up, L_down + L_up)

def exact_rational_rank(mat: np.ndarray) -> int:
    """Exact rank over `Q` (`fractions.Fraction`) for integer-valued coboundary matrices."""
    rows, cols = mat.shape
    if rows == 0 or cols == 0:
        return 0
    work = [[Fraction(int(round(float(mat[r, c])))) for c in range(cols)] for r in range(rows)]
    rank = 0
    for c in range(cols):
        piv = None
        for r in range(rank, rows):
            if work[r][c] != 0:
                piv = r
                break
        if piv is None:
            continue
        work[rank], work[piv] = (work[piv], work[rank])
        piv_val = work[rank][c]
        work[rank] = [v / piv_val for v in work[rank]]
        for r in range(rank + 1, rows):
            factor = work[r][c]
            if factor != 0:
                row_piv = work[rank]
                row_r = work[r]
                for k in range(c, cols):
                    row_r[k] -= factor * row_piv[k]
        rank += 1
        if rank == rows:
            break
    return rank

def compute_simplicial_betti_eckmann_hodge(simplices: Sequence[Sequence[Any]], *, max_degree: int | None=None, tol: float=1e-10) -> SimplicialHomologyCertificate:
    """Compute exact arbitrary-degree Betti numbers `beta_q` and Eckmann-Hodge harmonic nullities.

    Validates `IsSimplicialComplex`, checks `d_{q+1} d_q = 0`, computes exact `beta_q` via
    `Fraction` rank elimination, cross-checks against `dim(ker L_q)` from `eigvalsh(L_q)`,
    and verifies the Euler-Poincare identity `chi = sum (-1)^q beta_q`.
    """
    canon = validate_simplicial_complex(simplices)
    by_deg = _simplices_by_degree(canon)
    top_deg = max(by_deg.keys(), default=0)
    use_max = top_deg if max_degree is None else max(int(max_degree), top_deg)
    f_vec = tuple((len(by_deg.get(q, ())) for q in range(use_max + 1)))
    chi = sum(((-1 if q % 2 == 1 else 1) * f_vec[q] for q in range(len(f_vec))))
    d_mats: list[np.ndarray] = [simplicial_coboundary_matrix(canon, q) for q in range(use_max + 1)]
    ranks: list[int] = [exact_rational_rank(d_mats[q]) for q in range(use_max + 1)]
    max_d2 = 0.0
    for q in range(use_max):
        if d_mats[q + 1].size > 0 and d_mats[q].size > 0:
            prod = d_mats[q + 1] @ d_mats[q]
            err = float(np.linalg.norm(prod, ord='fro'))
            if err > max_d2:
                max_d2 = err
    bettis: list[int] = []
    nullities: list[int] = []
    max_harm_res = 0.0
    for q in range(use_max + 1):
        ker_dim = f_vec[q] - ranks[q]
        img_prev = 0 if q == 0 else ranks[q - 1]
        bettis.append(ker_dim - img_prev)
        n_q = f_vec[q]
        if n_q == 0:
            nullities.append(0)
        else:
            L_up = d_mats[q].T @ d_mats[q]
            L_down = np.zeros((n_q, n_q), dtype=np.float64) if q == 0 else d_mats[q - 1] @ d_mats[q - 1].T
            L_q = L_down + L_up
            eigvals = np.linalg.eigvalsh(L_q)
            zero_mask = np.abs(eigvals) <= tol
            nullities.append(int(np.sum(zero_mask)))
            if bool(np.any(zero_mask)):
                harm_err = float(np.max(np.abs(eigvals[zero_mask])))
                if harm_err > max_harm_res:
                    max_harm_res = harm_err
    alt_betti = sum(((-1 if q % 2 == 1 else 1) * bettis[q] for q in range(len(bettis))))
    return SimplicialHomologyCertificate(max_degree=use_max, f_vector=f_vec, euler_characteristic=chi, betti_numbers=tuple(bettis), hodge_harmonic_nullities=tuple(nullities), max_d2_residual=max_d2, max_hodge_harmonic_residual=max_harm_res, euler_poincare_residual=chi - alt_betti)

def cech_nerve_from_boxes(lo_arr: np.ndarray, hi_arr: np.ndarray, *, tol: float=1e-12, max_degree: int | None=None) -> tuple[tuple[int, ...], ...]:
    """Build exact Čech nerve simplices of axis-aligned boxes `[lo_i, hi_i]` via Helly's theorem.

    A nonempty subset `S` of axis-aligned boxes has nonempty intersection iff `max_{i in S} lo_i <= min_{i in S} hi_i`
    coordinatewise (equivalently pairwise overlap within `tol`).
    """
    lo = np.asarray(lo_arr, dtype=np.float64)
    hi = np.asarray(hi_arr, dtype=np.float64)
    n = lo.shape[0]
    if n == 0:
        return ()
    ov = _boxes_overlap_matrix(lo, hi, lo, hi, tol)
    adj: list[list[int]] = [[j for j in range(i + 1, n) if bool(ov[i, j])] for i in range(n)]
    simplices: list[tuple[int, ...]] = []
    max_size = n if max_degree is None else int(max_degree) + 1

    def _extend(clique: tuple[int, ...], candidates: list[int]) -> None:
        simplices.append(clique)
        if len(clique) >= max_size:
            return
        for idx, v in enumerate(candidates):
            next_cands = [u for u in candidates[idx + 1:] if bool(ov[v, u])]
            _extend(clique + (v,), next_cands)
    for i in range(n):
        _extend((i,), adj[i])
    return tuple(sorted(simplices, key=lambda s: (len(s), s)))

def certify_cech_nerve_homology(simplices: Sequence[Sequence[Any]], *, max_degree: int | None=None, tol: float=1e-10) -> SimplicialHomologyCertificate:
    """Certify exact arbitrary-degree simplicial Betti numbers on a finite Čech nerve."""
    return compute_simplicial_betti_eckmann_hodge(simplices, max_degree=max_degree, tol=tol)
