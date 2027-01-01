"""Fibered Chart Atlas: Explicit Pullback Spans, Loop Holonomy, Subcomplex Excision,
Map-vs-Territory Nerve Discrepancy & Ideal-vs-Native Binary32 Stability Engine.

Pure stdlib + NumPy, DLL-free, `-O`-safe, zero organism imports. Executable counterpart to:
  - `kernel/lean/AtlasTheory/RDT/FiberedChartAtlasMonodromyAndDescent.lean`
  - `kernel/lean/AtlasTheory/RDT/SubcomplexExcisionAccessibilityAndNerveDiscrepancy.lean`
  - `kernel/lean/AtlasTheory/RDT/IdealVsNativeBinary32ChartAtlasStability.lean`

All checks operate on pure mathematical structures (spans, cocycles, weighted/excised simplicial
complexes, IEEE-754 `float32` rounding) without coupling to organism modules.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Hashable, Sequence
import numpy as np
try:
    from atlas_whitebox.recovered.certified_chart_atlas import CertifiedChartAtlas, LocalChart, compute_simplicial_hodge_betti
except ImportError:
    from atlas_whitebox.recovered.certified_chart_atlas import CertifiedChartAtlas, LocalChart, compute_simplicial_hodge_betti

@dataclass
class SpanChartAtlas:
    """Explicit pullback span `X <- R -> S` separating original guards from ambient chart balls."""
    originals: list[Any]
    orig_guards: dict[int, set[int]]
    realize: Callable[[Any], np.ndarray]
    base: CertifiedChartAtlas

    def verify_span_soundness(self) -> dict[str, Any]:
        by_id = {c.chart_id: c for c in self.base.charts}
        violations: list[tuple[int, int]] = []
        overlap_mismatches: list[tuple[int, int]] = []
        for cid, idxs in self.orig_guards.items():
            chart = by_id[cid]
            for idx in idxs:
                s = self.realize(self.originals[idx])
                if not chart.contains(s):
                    violations.append((cid, idx))
        cids = sorted(self.orig_guards.keys())
        for a_i in range(len(cids)):
            for b_i in range(a_i + 1, len(cids)):
                ci, cj = (cids[a_i], cids[b_i])
                if self.orig_guards[ci] & self.orig_guards[cj]:
                    if by_id[ci].winner != by_id[cj].winner:
                        overlap_mismatches.append((ci, cj))
        return {'span_sound': len(violations) == 0 and len(overlap_mismatches) == 0, 'landing_violations': violations, 'orig_overlap_winner_mismatches': overlap_mismatches}

def audit_port_box_vs_joint_original(originals: Sequence[Any], f1: Callable[[Any], Any], f2: Callable[[Any], Any], p1: Callable[[Any], bool], p2: Callable[[Any], bool]) -> dict[str, Any]:
    """Compare independent marginal port-box witnesses against joint-original pullback feasibility."""
    hit1 = [i for i, x in enumerate(originals) if p1(f1(x))]
    hit2 = [i for i, x in enumerate(originals) if p2(f2(x))]
    joint = [i for i, x in enumerate(originals) if p1(f1(x)) and p2(f2(x))]
    marginal_ok = bool(hit1) and bool(hit2)
    joint_ok = bool(joint)
    status = 'JOINT_FEASIBLE' if joint_ok else 'INDEPENDENT_PORT_BOX_FALSE_POSITIVE' if marginal_ok else 'MARGINAL_INFEASIBLE'
    return {'status': status, 'marginal_1_count': len(hit1), 'marginal_2_count': len(hit2), 'joint_count': len(joint), 'marginal_ok': marginal_ok, 'joint_ok': joint_ok}

@dataclass
class ChartTransitionCocycle:
    """Local fiber transition maps `trans[(i, j)](f)` over directed overlap edges."""
    vertices: list[int]
    edges: list[tuple[int, int]]
    trans: dict[tuple[int, int], Callable[[Any], Any]]

    def transport_along_path(self, start: int, path: Sequence[int], f0: Any) -> Any:
        cur = start
        val = f0
        for nxt in path:
            if (cur, nxt) not in self.trans:
                raise ValueError(f'Edge ({cur}, {nxt}) is not in cocycle overlap graph')
            val = self.trans[cur, nxt](val)
            cur = nxt
        return val

    def audit_loop_holonomy(self, base_chart: int, cycle_path: Sequence[int], fiber_domain: Sequence[Hashable]) -> dict[str, Any]:
        if not cycle_path or cycle_path[-1] != base_chart:
            raise ValueError('cycle_path must be nonempty and terminate at base_chart')
        holonomy_map: dict[Any, Any] = {f: self.transport_along_path(base_chart, cycle_path, f) for f in fiber_domain}
        max_orbit = 1
        for f0 in fiber_domain:
            seen: list[Any] = [f0]
            cur = holonomy_map[f0]
            while cur not in seen:
                seen.append(cur)
                cur = holonomy_map[cur]
            max_orbit = max(max_orbit, len(seen))
        is_trivial = all((holonomy_map[f] == f for f in fiber_domain))
        coherent_sections = 0
        if len(self.vertices) <= 6 and len(fiber_domain) <= 4:
            verts = list(self.vertices)
            assign: dict[int, Any] = {}

            def _bt(idx: int) -> None:
                nonlocal coherent_sections
                if idx == len(verts):
                    coherent_sections += 1
                    return
                v = verts[idx]
                for val in fiber_domain:
                    assign[v] = val
                    ok = True
                    for u, w in self.edges:
                        if u in assign and w in assign:
                            if self.trans[u, w](assign[u]) != assign[w]:
                                ok = False
                                break
                    if ok:
                        _bt(idx + 1)
                del assign[v]
            _bt(0)
        return {'status': 'ZERO_HOLONOMY_DESCENDS' if is_trivial else 'NONTRIVIAL_HOLONOMY_OBSTRUCTION', 'holonomy_map': holonomy_map, 'is_trivial': is_trivial, 'min_required_fiber_card': max_orbit, 'stateless_global_section_count': coherent_sections}

def _bfs_reachable(verts: Sequence[int], edges: Sequence[tuple[int, int]], start: int, directed: bool=False) -> set[int]:
    adj: dict[int, list[int]] = {v: [] for v in verts}
    for u, v in edges:
        adj[u].append(v)
        if not directed:
            adj[v].append(u)
    seen = {start}
    q: deque[int] = deque([start])
    while q:
        cur = q.popleft()
        for nxt in adj[cur]:
            if nxt not in seen:
                seen.add(nxt)
                q.append(nxt)
    return seen

def audit_cost_vs_excision_and_catch_surface(verts: Sequence[int], terr_edges: Sequence[tuple[int, int]], weights_lo: dict[tuple[int, int], float], weights_hi: dict[tuple[int, int], float], cut_pred: Callable[[int], bool], val_fn: Callable[[int], float], start: int, truth_target: int) -> dict[str, Any]:
    """Compare positive finite cost reweighting against edge-masked cut excision and catch trapping."""
    for e in terr_edges:
        if weights_lo.get(e, 0.0) <= 0.0 or weights_hi.get(e, 0.0) <= 0.0:
            raise ValueError(f'Edge {e} must have strictly positive finite weights')
    reach_lo = _bfs_reachable(verts, terr_edges, start)
    reach_hi = _bfs_reachable(verts, terr_edges, start)
    excised_edges = [(u, v) for u, v in terr_edges if bool(cut_pred(u)) == bool(cut_pred(v))]
    reach_excised = _bfs_reachable(verts, excised_edges, start)
    proxy_ceiling = max((val_fn(v) for v in reach_excised))
    truth_val = val_fn(truth_target)
    return {'weighted_reachability_invariant': reach_lo == reach_hi and truth_target in reach_hi, 'excised_disconnects_truth': truth_target not in reach_excised, 'excised_preserves_all_vertices': True, 'excised_edge_count': len(excised_edges), 'terr_edge_count': len(terr_edges), 'proxy_ceiling': proxy_ceiling, 'truth_val': truth_val, 'catch_surface_trapped': truth_target not in reach_excised and proxy_ceiling < truth_val}

def audit_accessibility_ceiling(states: Sequence[Hashable], lambda_inaccessible: Callable[[Any], bool], edit_fn: Callable[[Any], Any]) -> dict[str, Any]:
    """Certify the exact `1 - omega` correction ceiling for R-channel-only operators."""
    if not states:
        raise ValueError('states must be nonempty')
    omega_violations = [x for x in states if lambda_inaccessible(x) and edit_fn(x) != x]
    n = len(states)
    n_omega = sum((1 for x in states if lambda_inaccessible(x)))
    n_changed = sum((1 for x in states if edit_fn(x) != x))
    omega = n_omega / n
    changed_frac = n_changed / n
    ceiling = 1.0 - omega
    return {'r_channel_valid': len(omega_violations) == 0, 'omega_violations': omega_violations, 'omega': omega, 'changed_fraction': changed_frac, 'one_minus_omega_ceiling': ceiling, 'within_ceiling': len(omega_violations) == 0 and changed_frac <= ceiling + 1e-15}

def _complex_sets(verts: Sequence[int], edges: Sequence[tuple[int, int]], tris: Sequence[tuple[int, int, int]]) -> set[tuple[int, ...]]:
    s: set[tuple[int, ...]] = {(v,) for v in verts}
    for u, v in edges:
        s.add(tuple(sorted((u, v))))
    for a, b, c in tris:
        s.add(tuple(sorted((a, b, c))))
    return s

def audit_map_vs_territory_nerve(verts: Sequence[int], map_edges: Sequence[tuple[int, int]], map_tris: Sequence[tuple[int, int, int]], terr_edges: Sequence[tuple[int, int]], terr_tris: Sequence[tuple[int, int, int]]) -> dict[str, Any]:
    """Decompose map-vs-territory discrepancy into phantom (silent-closure) and blind-spot
    simplices and verify the SimplexAttachmentBetti l1 Betti budget."""
    k_map = _complex_sets(verts, map_edges, map_tris)
    k_terr = _complex_sets(verts, terr_edges, terr_tris)
    phantom = sorted(k_map - k_terr)
    blind_spots = sorted(k_terr - k_map)
    b_map = compute_simplicial_hodge_betti(list(verts), list(map_edges), list(map_tris))
    b_terr = compute_simplicial_hodge_betti(list(verts), list(terr_edges), list(terr_tris))
    betti_l1 = sum((abs(a - b) for a, b in zip(b_map['betti'], b_terr['betti'])))
    total_sym_diff = len(phantom) + len(blind_spots)
    return {'exact_correspondence': total_sym_diff == 0, 'phantom_silent_closures': phantom, 'blind_spots': blind_spots, 'betti_map': b_map['betti'], 'betti_terr': b_terr['betti'], 'betti_l1_distance': betti_l1, 'simplex_discrepancy_total': total_sym_diff, 'betti_edit_budget_holds': betti_l1 <= total_sym_diff}

def audit_ideal_vs_native_atlas(atlas: CertifiedChartAtlas, score_ideal: Callable[[np.ndarray], np.ndarray], score_native: Callable[[np.ndarray], np.ndarray], eps_by_chart: dict[int, float], n_boundary_probes: int=8) -> dict[str, Any]:
    """Certify `2 * eps_i < m_i` margin dominance and compare ideal vs. native chart nerves."""
    margin_dominant = True
    surviving_native_ids: list[int] = []
    fractured_ids: list[int] = []
    for c in atlas.charts:
        eps = eps_by_chart[c.chart_id]
        if not 2.0 * eps < c.cert_margin:
            margin_dominant = False
        pts = [c.center]
        dim = c.center.shape[0]
        for j in range(min(dim, n_boundary_probes)):
            ej = np.zeros(dim, dtype=np.float64)
            ej[j] = c.radius
            pts.append(c.center + ej)
            pts.append(c.center - ej)
        native_ok = all((int(np.argmax(score_native(p))) == c.winner for p in pts))
        ideal_ok = all((int(np.argmax(score_ideal(p))) == c.winner for p in pts))
        if not ideal_ok:
            raise AssertionError(f'Ideal chart {c.chart_id} failed its own winner check')
        if native_ok:
            surviving_native_ids.append(c.chart_id)
        else:
            fractured_ids.append(c.chart_id)
    nerve_ideal = atlas.nerve_and_betti()
    nerve_native = atlas.nerve_and_betti(surviving_native_ids)
    return {'margin_dominant': margin_dominant, 'surviving_native_ids': surviving_native_ids, 'fractured_ids': fractured_ids, 'betti_ideal': nerve_ideal['betti'], 'betti_native': nerve_native['betti'], 'betti_isomorphic': len(fractured_ids) == 0 and nerve_ideal['betti'] == nerve_native['betti']}

def binary32_parenthesization_fracture_probe() -> dict[str, Any]:
    """Execute the exact `ReductionTreeHardwareInvariance.binary32_parenthesization_sign_flip`
    witness in genuine IEEE-754 `np.float32` arithmetic."""
    terms = [float(2 ** 24), 0.5, 0.5, -float(2 ** 24), -0.25]
    ideal_sum = sum(terms)
    f32 = [np.float32(t) for t in terms]
    ltr = np.float32(np.float32(np.float32(np.float32(f32[0] + f32[1]) + f32[2]) + f32[3]) + f32[4])
    grp = np.float32(np.float32(f32[0] + f32[3]) + np.float32(np.float32(f32[1] + f32[2]) + f32[4]))
    return {'ideal_sum': ideal_sum, 'grouped_f32': float(grp), 'ltr_f32': float(ltr), 'ideal_winner': ideal_sum > 0.0, 'grouped_winner': float(grp) > 0.0, 'ltr_winner': float(ltr) > 0.0, 'fractured': ideal_sum > 0.0 and float(grp) > 0.0 and (not float(ltr) > 0.0)}
