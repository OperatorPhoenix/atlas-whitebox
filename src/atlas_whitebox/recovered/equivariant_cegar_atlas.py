"""Equivariant Quotient Lifting, Linear Nullspace Collapse, CEGAR Refinement & Weight-Native Skeleton Engine.

Pure stdlib + NumPy, DLL-free, `-O`-safe, zero organism imports. Executable counterpart to:
  - `kernel/lean/AtlasTheory/RDT/EquivariantQuotientLiftingAndCEGARRefinement.lean`
"""
from __future__ import annotations
import math
from typing import Any, Callable, Hashable, Sequence
import numpy as np
try:
    from atlas_whitebox.recovered.quotient_lifted_compiler import compile_on_quotient_and_lift_to_concrete, extract_quotient_and_check_semiconjugacy
    from atlas_whitebox.recovered.topological_program_compiler import NamedTopoOp
except ImportError:
    from atlas_whitebox.recovered.quotient_lifted_compiler import compile_on_quotient_and_lift_to_concrete, extract_quotient_and_check_semiconjugacy
    from atlas_whitebox.recovered.topological_program_compiler import NamedTopoOp

def auto_cegar_refine_quotient(concrete_states: Sequence[Hashable], q_init: Callable[[Any], Hashable], concrete_ops: Sequence[NamedTopoOp], max_rounds: int=32) -> dict[str, Any]:
    """Automatically refine coarse `q_init` via Moore/CEGAR steps until exact semiconjugacy (`EQ4`)."""
    q_map: dict[Hashable, Any] = {x: q_init(x) for x in concrete_states}
    rounds: list[dict[str, Any]] = []
    for r in range(max_rounds):
        q_fn = lambda x, m=dict(q_map): m[x]
        ext = extract_quotient_and_check_semiconjugacy(concrete_states, q_fn, concrete_ops)
        rounds.append({'round': r, 'quotient_size': ext['quotient_size'], 'semiconjugate': ext['semiconjugate'], 'n_leakage_witnesses': len(ext['leakage_witnesses'])})
        if ext['semiconjugate']:
            return {'converged': True, 'rounds_taken': r, 'final_quotient_size': ext['quotient_size'], 'q_map': q_map, 'q_fn': q_fn, 'rounds': rounds}
        q_map = {x: (q_map[x], tuple((q_map[op.fn(x)] for op in concrete_ops))) for x in concrete_states}
    return {'converged': False, 'rounds_taken': max_rounds, 'final_quotient_size': len(set(q_map.values())), 'q_map': q_map, 'q_fn': lambda x, m=dict(q_map): m[x], 'rounds': rounds}

def audit_equivariant_orbit_lift(concrete_states: Sequence[Hashable], q_fn: Callable[[Any], Hashable], concrete_ops: Sequence[NamedTopoOp], group_actions_x: Sequence[Callable[[Any], Any]], group_actions_q: Sequence[Callable[[Any], Any]], x_rep: Hashable, q_target_rep: Hashable) -> dict[str, Any]:
    """Compile on ONE representative `x_rep`, then verify automatic replay across the entire `G`-orbit (`EQ1`)."""
    base = compile_on_quotient_and_lift_to_concrete(concrete_states, q_fn, concrete_ops, x_rep, q_target_rep)
    if base['status'] != 'LIFTED_SYNTHESIZED':
        return {'status': base['status'], 'orbit_verified': False}
    op_by_name = {o.name: o for o in concrete_ops}
    prog = base['program']
    orbit_hits = 0
    for gx, gq in zip(group_actions_x, group_actions_q):
        cur = gx(x_rep)
        for name in prog:
            cur = op_by_name[name].fn(cur)
        if q_fn(cur) == gq(q_target_rep):
            orbit_hits += 1
    return {'status': 'ORBIT_LIFTED', 'program': prog, 'orbit_size': len(group_actions_x), 'orbit_hits': orbit_hits, 'orbit_all_exact': orbit_hits == len(group_actions_x)}

def audit_approx_equivariant_guard(rep_scores: np.ndarray, orbit_scores_aligned: Sequence[np.ndarray]) -> dict[str, Any]:
    """Verify `2 * delta_sym < m_rep => argmax(g.x) == g.win` across an approximate symmetry orbit (`EQ3`)."""
    rep = np.asarray(rep_scores, dtype=np.float64)
    top2 = np.argpartition(rep, -2)[-2:]
    top2 = top2[np.argsort(rep[top2])[::-1]]
    w1, w2 = (int(top2[0]), int(top2[1]))
    m_rep = float(rep[w1] - rep[w2])
    guarded = 0
    matched = 0
    violations = 0
    max_delta = 0.0
    for sc in orbit_scores_aligned:
        sc = np.asarray(sc, dtype=np.float64)
        ds = float(np.max(np.abs(sc - rep)))
        max_delta = max(max_delta, ds)
        g_ok = 2.0 * ds < m_rep
        m_ok = int(np.argmax(sc)) == w1
        guarded += int(g_ok)
        matched += int(m_ok)
        if g_ok and (not m_ok):
            violations += 1
    return {'m_rep': m_rep, 'n_orbit': len(orbit_scores_aligned), 'guarded_count': guarded, 'matched_count': matched, 'guard_violations': violations, 'max_delta_sym': max_delta}

def audit_nullspace_quotient(W: np.ndarray, x: np.ndarray) -> dict[str, Any]:
    """Construct an exact nullspace vector `delta in ker(W)` via SVD and certify `W(x + delta) == W x` (`EQ2`)."""
    W = np.asarray(W, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    _, s, vt = np.linalg.svd(W, full_matrices=True)
    rank = int(np.sum(s > 1e-10))
    null_dim = W.shape[1] - rank
    if null_dim <= 0:
        return {'rank': rank, 'null_dim': 0, 'nullspace_err': 0.0}
    delta = vt[rank] * 10.0
    y_orig = W @ x
    y_pert = W @ (x + delta)
    return {'rank': rank, 'null_dim': null_dim, 'delta_norm': float(np.linalg.norm(delta)), 'nullspace_err': float(np.max(np.abs(y_pert - y_orig)))}

def compute_weight_native_head_skeleton(head_WQs: Sequence[np.ndarray], head_WKs: Sequence[np.ndarray], head_WVs: Sequence[np.ndarray], head_WOs: Sequence[np.ndarray], layer_ids: Sequence[int], U_unembed: np.ndarray) -> dict[str, Any]:
    """Compute weight-native head rank, copying alignment, and directed K/Q/V composition graph (`0` prompts!)."""
    n_heads = len(head_WQs)
    G_U = U_unembed.T @ U_unembed
    G_U_norm = float(np.linalg.norm(G_U, 'fro'))
    W_OVs = [wv @ wo for wv, wo in zip(head_WVs, head_WOs)]
    ov_norms = [float(np.linalg.norm(w, 'fro')) for w in W_OVs]
    q_norms = [float(np.linalg.norm(w, 'fro')) for w in head_WQs]
    k_norms = [float(np.linalg.norm(w, 'fro')) for w in head_WKs]
    v_norms = [float(np.linalg.norm(w, 'fro')) for w in head_WVs]
    copy_scores = []
    ov_eranks = []
    for i in range(n_heads):
        sv = np.linalg.svd(W_OVs[i], compute_uv=False)
        sv = sv[sv > 1e-12]
        p = sv / np.sum(sv)
        ov_eranks.append(float(math.exp(-float(np.sum(p * np.log(p))))))
        tr_c = float(np.sum(W_OVs[i].T * G_U))
        copy_scores.append(tr_c / max(ov_norms[i] * G_U_norm, 1e-12))
    k_edges, q_edges, v_edges = ([], [], [])
    for i in range(n_heads):
        for j in range(n_heads):
            if layer_ids[i] < layer_ids[j]:
                k_edges.append((float(np.linalg.norm(W_OVs[i] @ head_WKs[j], 'fro')) / max(ov_norms[i] * k_norms[j], 1e-12), i, j))
                q_edges.append((float(np.linalg.norm(W_OVs[i] @ head_WQs[j], 'fro')) / max(ov_norms[i] * q_norms[j], 1e-12), i, j))
                v_edges.append((float(np.linalg.norm(W_OVs[i] @ head_WVs[j], 'fro')) / max(ov_norms[i] * v_norms[j], 1e-12), i, j))
    k_edges.sort(reverse=True)
    q_edges.sort(reverse=True)
    v_edges.sort(reverse=True)
    return {'n_heads': n_heads, 'ov_eranks': ov_eranks, 'copy_scores': copy_scores, 'top_k_edge': k_edges[0] if k_edges else None, 'top_q_edge': q_edges[0] if q_edges else None, 'top_v_edge': v_edges[0] if v_edges else None}
