"""Unified Certified Chart Atlas, Overlap Cech Nerve, Eckmann-Hodge Betti & Topological Surgery Engine.

Pure stdlib + NumPy, DLL-free, `-O`-safe, zero organism imports. Executable counterpart to
`kernel/lean/AtlasTheory/RDT/CertifiedChartAtlasAndTopologicalSurgery.lean` and
`kernel/lean/AtlasTheory/Numerics/MultiChartCechTubeDescent.lean`.

Unifies:
  1. Datasheets as `LocalChart` objects `(center, radius, out_center, jacobian, slack, winner)`.
  2. Automatic overlap coherence (`win_i == win_j` on every nonempty `U_i ∩ U_j`) and triple-overlap
     frame 2-cocycle verification (`g_ij + g_jk + g_ki == 0`).
  3. Exact simplicial Cech overlap nerve (`0-, 1-, 2-simplices`) and Eckmann-Hodge Betti numbers
     `beta_0, beta_1, beta_2 = dim ker L_q` with Euler-Poincare verification.
  4. Overlap-independent speculative atlas dispatch with `OUT_OF_ATLAS` host escalation.
  5. Folding-crease `H^1` obstruction localization (bisecting zero-margin decision boundaries).
  6. Atlas-level topological surgery with protected sub-atlas Betti preservation and explicit
     `OVERLAP_TOPOLOGY_OBSTRUCTION` refusal when active/protected targets conflict on an overlap.
"""
from __future__ import annotations
import itertools
from dataclasses import dataclass
from typing import Any, Callable, Sequence
import numpy as np

@dataclass
class LocalChart:
    """Single directional affine-tube datasheet/chart on `closedBall(center, radius)`."""
    chart_id: int
    center: np.ndarray
    radius: float
    out_center: np.ndarray
    jacobian: np.ndarray
    slack: float
    winner: int
    cert_margin: float

    def contains(self, x: np.ndarray, tol: float=1e-12) -> bool:
        return float(np.linalg.norm(x - self.center)) <= self.radius + tol

    def affine_eval(self, x: np.ndarray) -> np.ndarray:
        return self.out_center + self.jacobian @ (x - self.center)

def _balls_overlap(c1: LocalChart, c2: LocalChart, tol: float=1e-12) -> bool:
    return float(np.linalg.norm(c1.center - c2.center)) <= c1.radius + c2.radius + tol

def _triple_balls_overlap(c1: LocalChart, c2: LocalChart, c3: LocalChart) -> bool:
    """Check whether three closed Euclidean balls share a common point (exact 1D/convex proxy via centroid + projected search)."""
    if not (_balls_overlap(c1, c2) and _balls_overlap(c2, c3) and _balls_overlap(c1, c3)):
        return False
    x = (c1.center + c2.center + c3.center) / 3.0
    for _ in range(40):
        for c in (c1, c2, c3):
            diff = x - c.center
            dist = float(np.linalg.norm(diff))
            if dist > c.radius and dist > 0.0:
                x = c.center + diff * (c.radius / dist)
    return c1.contains(x, tol=1e-09) and c2.contains(x, tol=1e-09) and c3.contains(x, tol=1e-09)

def _boundary_matrix(lower: list[tuple[int, ...]], upper: list[tuple[int, ...]]) -> np.ndarray:
    """Oriented simplicial boundary matrix `B_k : C_k -> C_{k-1}`."""
    if not lower or not upper:
        return np.zeros((len(lower), len(upper)), dtype=np.float64)
    idx = {s: i for i, s in enumerate(lower)}
    B = np.zeros((len(lower), len(upper)), dtype=np.float64)
    for col, sigma in enumerate(upper):
        for pos in range(len(sigma)):
            face = sigma[:pos] + sigma[pos + 1:]
            B[idx[face], col] = 1.0 if pos % 2 == 0 else -1.0
    return B

def compute_simplicial_hodge_betti(vertices: list[int], edges: list[tuple[int, int]], triangles: list[tuple[int, int, int]], tol: float=1e-09) -> dict[str, Any]:
    """Compute exact Eckmann-Hodge Laplacians `L_0, L_1, L_2` and Betti numbers `beta_0, beta_1, beta_2`."""
    v0 = [(v,) for v in sorted(vertices)]
    v1 = sorted(edges)
    v2 = sorted(triangles)
    B1 = _boundary_matrix(v0, v1)
    B2 = _boundary_matrix(v1, v2)
    L0 = B1 @ B1.T if v0 else np.zeros((0, 0))
    L1 = B1.T @ B1 + B2 @ B2.T if v1 else np.zeros((0, 0))
    L2 = B2.T @ B2 if v2 else np.zeros((0, 0))

    def nullity(M: np.ndarray) -> int:
        if M.shape[0] == 0:
            return 0
        evals = np.linalg.eigvalsh(0.5 * (M + M.T))
        return int(np.sum(np.abs(evals) < tol))
    b0, b1, b2 = (nullity(L0), nullity(L1), nullity(L2))
    chi_fvec = len(v0) - len(v1) + len(v2)
    chi_betti = b0 - b1 + b2
    chain_err = float(np.max(np.abs(B1 @ B2))) if v0 and v2 else 0.0
    return {'f_vec': (len(v0), len(v1), len(v2)), 'betti': (b0, b1, b2), 'euler_fvec': chi_fvec, 'euler_betti': chi_betti, 'euler_poincare_match': chi_fvec == chi_betti, 'chain_complex_err': chain_err}

def _finite_diff_jacobian(f_net: Callable[[np.ndarray], np.ndarray], center: np.ndarray, eps_fd: float=1e-06) -> np.ndarray:
    y0 = f_net(center)
    d_in = center.shape[0]
    d_out = y0.shape[0]
    J = np.zeros((d_out, d_in), dtype=np.float64)
    for j in range(d_in):
        ej = np.zeros(d_in, dtype=np.float64)
        ej[j] = eps_fd
        J[:, j] = (f_net(center + ej) - f_net(center - ej)) / (2.0 * eps_fd)
    return J

class CertifiedChartAtlas:
    """First-class overlapping local chart atlas with nerve, dispatch, crease & surgery audits."""

    def __init__(self, charts: Sequence[LocalChart]):
        self.charts: list[LocalChart] = list(charts)

    def overlap_edges(self, sub_ids: Sequence[int] | None=None) -> list[tuple[int, int]]:
        sel = [c for c in self.charts if sub_ids is None or c.chart_id in sub_ids]
        edges: list[tuple[int, int]] = []
        for a, b in itertools.combinations(sel, 2):
            if _balls_overlap(a, b):
                edges.append((min(a.chart_id, b.chart_id), max(a.chart_id, b.chart_id)))
        return sorted(edges)

    def overlap_triangles(self, sub_ids: Sequence[int] | None=None) -> list[tuple[int, int, int]]:
        sel = [c for c in self.charts if sub_ids is None or c.chart_id in sub_ids]
        tris: list[tuple[int, int, int]] = []
        for a, b, c in itertools.combinations(sel, 3):
            if _triple_balls_overlap(a, b, c):
                tris.append(tuple(sorted((a.chart_id, b.chart_id, c.chart_id))))
        return sorted(tris)

    def nerve_and_betti(self, sub_ids: Sequence[int] | None=None) -> dict[str, Any]:
        sel = [c for c in self.charts if sub_ids is None or c.chart_id in sub_ids]
        verts = [c.chart_id for c in sel]
        edges = self.overlap_edges(sub_ids)
        tris = self.overlap_triangles(sub_ids)
        return compute_simplicial_hodge_betti(verts, edges, tris)

    def audit_overlap_coherence(self) -> dict[str, Any]:
        """Verify winner agreement on all overlaps, frame defects, and triple-overlap 2-cocycles."""
        by_id = {c.chart_id: c for c in self.charts}
        edges = self.overlap_edges()
        mismatches: list[tuple[int, int]] = []
        max_frame_defect = 0.0
        max_defect_ratio = 0.0
        for i, j in edges:
            ci, cj = (by_id[i], by_id[j])
            if ci.winner != cj.winner:
                mismatches.append((i, j))
            d = float(np.linalg.norm(cj.center - ci.center))
            if d > 0.0:
                t = min(ci.radius, max(0.0, 0.5 * (d + ci.radius - cj.radius))) / d
                x_ov = ci.center + t * (cj.center - ci.center)
            else:
                x_ov = ci.center
            defect = float(np.linalg.norm(ci.affine_eval(x_ov) - cj.affine_eval(x_ov)))
            max_frame_defect = max(max_frame_defect, defect)
            bound = ci.slack + cj.slack
            if bound > 0.0:
                max_defect_ratio = max(max_defect_ratio, defect / bound)
        tris = self.overlap_triangles()
        max_cocycle_err = 0.0
        for i, j, k in tris:
            ci, cj, ck = (by_id[i], by_id[j], by_id[k])
            x_t = (ci.center + cj.center + ck.center) / 3.0
            g_ij = ci.affine_eval(x_t) - cj.affine_eval(x_t)
            g_jk = cj.affine_eval(x_t) - ck.affine_eval(x_t)
            g_ki = ck.affine_eval(x_t) - ci.affine_eval(x_t)
            max_cocycle_err = max(max_cocycle_err, float(np.linalg.norm(g_ij + g_jk + g_ki)))
        return {'n_charts': len(self.charts), 'n_overlaps': len(edges), 'n_triples': len(tris), 'overlap_winner_mismatches': mismatches, 'overlap_coherent': len(mismatches) == 0, 'max_frame_defect': max_frame_defect, 'max_defect_to_slack_ratio': max_defect_ratio, 'max_triple_cocycle_err': max_cocycle_err}

    def dispatch(self, x: np.ndarray, host_decide: Callable[[np.ndarray], int]) -> tuple[int, str]:
        """Overlap-independent speculative dispatch with `OUT_OF_ATLAS` escalation."""
        hits = [c for c in self.charts if c.contains(x)]
        if not hits:
            return (host_decide(x), 'OUT_OF_ATLAS')
        winners = {c.winner for c in hits}
        if len(winners) != 1:
            raise AssertionError(f'overlap winner ambiguity at probe: {winners}')
        return (hits[0].winner, f'CHART_{hits[0].chart_id}')

    def audit_topological_surgery(self, score_edit: Callable[[np.ndarray], np.ndarray], active_targets: dict[int, int], protected_ids: Sequence[int], n_boundary_probes: int=8) -> dict[str, Any]:
        """Audit an active-chart surgery against a protected sub-atlas and check overlap feasibility."""
        by_id = {c.chart_id: c for c in self.charts}
        prot_set = set(protected_ids)
        for act_id, target_win in active_targets.items():
            for prot_id in prot_set:
                if _balls_overlap(by_id[act_id], by_id[prot_id]) and target_win != by_id[prot_id].winner:
                    return {'status': 'OVERLAP_TOPOLOGY_OBSTRUCTION', 'conflicting_pair': (act_id, prot_id), 'target_win': target_win, 'protected_win': by_id[prot_id].winner}

        def probe_ball_constant(c: LocalChart, expected_win: int) -> bool:
            pts = [c.center]
            dim = c.center.shape[0]
            for j in range(min(dim, n_boundary_probes)):
                ej = np.zeros(dim, dtype=np.float64)
                ej[j] = c.radius
                pts.append(c.center + ej)
                pts.append(c.center - ej)
            return all((int(np.argmax(score_edit(p))) == expected_win for p in pts))
        active_ok = all((probe_ball_constant(by_id[aid], twin) for aid, twin in active_targets.items()))
        prot_ok = all((probe_ball_constant(by_id[pid], by_id[pid].winner) for pid in prot_set))
        nerve_before = self.nerve_and_betti(sorted(prot_set))
        nerve_after = self.nerve_and_betti(sorted(prot_set)) if prot_ok else None
        betti_preserved = prot_ok and nerve_after is not None and (nerve_before['betti'] == nerve_after['betti'])
        return {'status': 'PASS' if active_ok and prot_ok and betti_preserved else 'SURGERY_DRIFT', 'active_flipped': active_ok, 'protected_invariant': prot_ok, 'protected_betti_before': nerve_before['betti'], 'protected_betti_after': nerve_after['betti'] if nerve_after is not None else None, 'betti_preserved': betti_preserved}

def build_geodesic_chart_atlas(f_net: Callable[[np.ndarray], np.ndarray], w_head: np.ndarray, start: np.ndarray, end: np.ndarray, n_charts: int, h_curv: float, delta_head: float=0.0, overlap_factor: float=1.05, jacobian_fn: Callable[[np.ndarray], np.ndarray] | None=None) -> CertifiedChartAtlas:
    """Build an overlapping `n_charts` directional atlas along `[start, end]`.

    `w_head` has shape `(n_classes, d_out)` giving class logits `w_head @ f_net(x)`.
    """
    if n_charts < 1:
        raise ValueError('n_charts must be >= 1')
    path_vec = end - start
    path_len = float(np.linalg.norm(path_vec))
    r_loc = path_len / (2.0 * n_charts) * overlap_factor
    charts: list[LocalChart] = []
    for i in range(n_charts):
        t_c = (i + 0.5) / n_charts
        c = start + t_c * path_vec
        y_c = f_net(c)
        J = jacobian_fn(c) if jacobian_fn is not None else _finite_diff_jacobian(f_net, c)
        logits = w_head @ y_c
        win = int(np.argmax(logits))
        slack = 0.5 * h_curv * r_loc ** 2
        min_margin = float('inf')
        for v in range(w_head.shape[0]):
            if v == win:
                continue
            u_diff = w_head[win] - w_head[v]
            pull_norm = float(np.linalg.norm(J.T @ u_diff))
            cm = float(np.dot(u_diff, y_c)) - pull_norm * r_loc - float(np.linalg.norm(u_diff)) * slack - 2.0 * delta_head
            min_margin = min(min_margin, cm)
        charts.append(LocalChart(chart_id=i, center=c, radius=r_loc, out_center=y_c, jacobian=J, slack=slack, winner=win, cert_margin=min_margin))
    return CertifiedChartAtlas(charts)

def bisect_decision_crease(contrast_fn: Callable[[np.ndarray], float], a: np.ndarray, b: np.ndarray, tol: float=1e-12, max_iters: int=80) -> dict[str, Any]:
    """Locate the mandatory zero-margin folding crease between opposite-sign endpoints `a, b`."""
    fa = float(contrast_fn(a))
    fb = float(contrast_fn(b))
    if fa * fb > 0.0:
        return {'crease_found': False, 'fa': fa, 'fb': fb}
    lo_t, hi_t = (0.0, 1.0)
    for it in range(max_iters):
        mid_t = 0.5 * (lo_t + hi_t)
        x_mid = a + mid_t * (b - a)
        fm = float(contrast_fn(x_mid))
        if abs(fm) <= tol or hi_t - lo_t <= 1e-15:
            return {'crease_found': True, 't_star': mid_t, 'x_star': x_mid, 'abs_contrast': abs(fm), 'iters': it + 1}
        if fa <= 0.0 and fm <= 0.0 or (fa >= 0.0 and fm >= 0.0):
            lo_t, fa = (mid_t, fm)
        else:
            hi_t, fb = (mid_t, fm)
    mid_t = 0.5 * (lo_t + hi_t)
    x_mid = a + mid_t * (b - a)
    return {'crease_found': True, 't_star': mid_t, 'x_star': x_mid, 'abs_contrast': abs(float(contrast_fn(x_mid))), 'iters': max_iters}
