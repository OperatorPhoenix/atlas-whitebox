"""Multi-Motif Product Atlas Gluing, Support Disjointness & Cross-Motif Interference Engine.

Pure stdlib + NumPy, DLL-free, `-O`-safe, zero organism imports. Executable counterpart to:
  - `kernel/lean/AtlasTheory/RDT/MultiMotifProductAtlasGluingAndInterference.lean`
"""
from __future__ import annotations
from typing import Any, Callable, Hashable, Sequence
import numpy as np
try:
    from atlas_whitebox.recovered.quotient_lifted_compiler import compile_on_quotient_and_lift_to_concrete, extract_quotient_and_check_semiconjugacy
    from atlas_whitebox.recovered.topological_program_compiler import NamedTopoOp
except ImportError:
    from atlas_whitebox.recovered.quotient_lifted_compiler import compile_on_quotient_and_lift_to_concrete, extract_quotient_and_check_semiconjugacy
    from atlas_whitebox.recovered.topological_program_compiler import NamedTopoOp

def _run_named_program(ops: Sequence[NamedTopoOp], prog: Sequence[str], x0: Hashable) -> Hashable:
    by_name = {o.name: o.fn for o in ops}
    cur = x0
    for name in prog:
        cur = by_name[name](cur)
    return cur

def audit_product_atlas_gluing(concrete_states: Sequence[Hashable], q1_fn: Callable[[Any], Hashable], q2_fn: Callable[[Any], Hashable], ops1: Sequence[NamedTopoOp], ops2: Sequence[NamedTopoOp], x0: Hashable, prog1: Sequence[str], prog2: Sequence[str]) -> dict[str, Any]:
    """Audit product semiconjugacy, orthogonality, and exact `prog1;prog2 == prog2;prog1` commutation (`MM1`)."""
    ext1 = extract_quotient_and_check_semiconjugacy(concrete_states, q1_fn, ops1)
    ext2 = extract_quotient_and_check_semiconjugacy(concrete_states, q2_fn, ops2)
    ops1_preserve_q2 = all((q2_fn(op.fn(x)) == q2_fn(x) for op in ops1 for x in concrete_states))
    ops2_preserve_q1 = all((q1_fn(op.fn(x)) == q1_fn(x) for op in ops2 for x in concrete_states))
    x1 = _run_named_program(ops1, prog1, x0)
    x12 = _run_named_program(ops2, prog2, x1)
    x2 = _run_named_program(ops2, prog2, x0)
    x21 = _run_named_program(ops1, prog1, x2)
    q_12 = (q1_fn(x12), q2_fn(x12))
    q_21 = (q1_fn(x21), q2_fn(x21))
    q_factored = (q1_fn(x1), q2_fn(x2))
    return {'q1_semiconjugate': bool(ext1['semiconjugate']), 'q2_semiconjugate': bool(ext2['semiconjugate']), 'ops1_preserve_q2': ops1_preserve_q2, 'ops2_preserve_q1': ops2_preserve_q1, 'orthogonal_product': bool(ext1['semiconjugate'] and ext2['semiconjugate'] and ops1_preserve_q2 and ops2_preserve_q1), 'q_12': q_12, 'q_21': q_21, 'q_factored': q_factored, 'commutes_on_product': q_12 == q_21, 'matches_independent_factors': q_12 == q_factored}

def audit_product_dual_invariant_lift(concrete_states: Sequence[Hashable], q1_fn: Callable[[Any], Hashable], ops1: Sequence[NamedTopoOp], ops2: Sequence[NamedTopoOp], x0: Hashable, q1_target: Hashable) -> dict[str, Any]:
    """Audit that a Motif 1 impossibility barrier survives adding orthogonal Motif 2 operators (`MM1`)."""
    alone = compile_on_quotient_and_lift_to_concrete(concrete_states, q1_fn, ops1, x0, q1_target)
    combined = compile_on_quotient_and_lift_to_concrete(concrete_states, q1_fn, list(ops1) + list(ops2), x0, q1_target)
    return {'alone_status': alone['status'], 'combined_status': combined['status'], 'alone_cert_valid': bool(alone.get('quotient_cert_valid')), 'combined_cert_valid': bool(combined.get('quotient_cert_valid')), 'barrier_preserved': alone['status'] == 'LIFTED_UNREACHABLE_CERTIFIED' and combined['status'] == 'LIFTED_UNREACHABLE_CERTIFIED' and bool(combined.get('quotient_cert_valid'))}

def audit_disjoint_support_non_interference(comp_alone: np.ndarray, comp_joint: np.ndarray, support_1: Sequence[int], support_2: Sequence[int]) -> dict[str, Any]:
    """Audit exact disjoint-support zero cross-motif drift on an additive component vector (`MM2`)."""
    c0 = np.asarray(comp_alone, dtype=np.float64)
    c1 = np.asarray(comp_joint, dtype=np.float64)
    s1 = set((int(i) for i in support_1))
    s2 = set((int(i) for i in support_2))
    disjoint = len(s1 & s2) == 0
    outside_s2_max_drift = max((abs(float(c1[i] - c0[i])) for i in range(len(c0)) if i not in s2), default=0.0)
    sum_s1_alone = float(sum((c0[i] for i in s1)))
    sum_s1_joint = float(sum((c1[i] for i in s1)))
    drift_s1 = abs(sum_s1_joint - sum_s1_alone)
    return {'supports_disjoint': disjoint, 'outside_s2_max_drift': outside_s2_max_drift, 'sum_s1_alone': sum_s1_alone, 'sum_s1_joint': sum_s1_joint, 'drift_s1': drift_s1}

def _single_factor_guard(s_alone: np.ndarray, s_joint: np.ndarray) -> dict[str, Any]:
    a = np.asarray(s_alone, dtype=np.float64)
    j = np.asarray(s_joint, dtype=np.float64)
    top2 = np.argpartition(a, -2)[-2:]
    top2 = top2[np.argsort(a[top2])[::-1]]
    w1, w2 = (int(top2[0]), int(top2[1]))
    margin = float(a[w1] - a[w2])
    delta = float(np.max(np.abs(j - a)))
    guard_holds = 2.0 * delta < margin
    preserved = int(np.argmax(j)) == w1
    return {'winner_alone': w1, 'winner_joint': int(np.argmax(j)), 'margin': margin, 'delta_cross': delta, 'guard_holds': guard_holds, 'decision_preserved': preserved, 'guard_violation': guard_holds and (not preserved)}

def audit_cross_motif_gluing_guard(s1_alone: np.ndarray, s1_joint: np.ndarray, s2_alone: np.ndarray, s2_joint: np.ndarray) -> dict[str, Any]:
    """Audit the simultaneous two-factor quantitative gluing guard `2*d1 < m1 ∧ 2*d2 < m2` (`MM3`)."""
    f1 = _single_factor_guard(s1_alone, s1_joint)
    f2 = _single_factor_guard(s2_alone, s2_joint)
    return {'factor1': f1, 'factor2': f2, 'both_guarded': f1['guard_holds'] and f2['guard_holds'], 'both_preserved': f1['decision_preserved'] and f2['decision_preserved'], 'any_guard_violation': f1['guard_violation'] or f2['guard_violation']}

def audit_shared_hub_gluing_bound(comp_alone_by_class: np.ndarray, comp_joint_by_class: np.ndarray, shared_hub_indices: Sequence[int]) -> dict[str, Any]:
    """Audit the `MM4` shared-hub drift bound `|Δs| <= sum_{h in S_shared} B_h` & sparse gluing criterion."""
    c0 = np.asarray(comp_alone_by_class, dtype=np.float64)
    c1 = np.asarray(comp_joint_by_class, dtype=np.float64)
    n_classes, n_comp = c0.shape
    hub_set = set((int(i) for i in shared_hub_indices))
    non_hub_max_drift = 0.0
    for i in range(n_comp):
        if i not in hub_set:
            non_hub_max_drift = max(non_hub_max_drift, float(np.max(np.abs(c1[:, i] - c0[:, i]))))
    per_hub_B = {h: float(np.max(np.abs(c1[:, h] - c0[:, h]))) for h in sorted(hub_set)}
    hub_budget = float(sum(per_hub_B.values()))
    s0 = np.sum(c0, axis=1)
    s1 = np.sum(c1, axis=1)
    actual_max_drift = float(np.max(np.abs(s1 - s0)))
    top2 = np.argpartition(s0, -2)[-2:]
    top2 = top2[np.argsort(s0[top2])[::-1]]
    w1, w2 = (int(top2[0]), int(top2[1]))
    margin = float(s0[w1] - s0[w2])
    sparse_guard_holds = non_hub_max_drift <= 1e-12 and 2.0 * hub_budget < margin
    preserved = int(np.argmax(s1)) == w1
    return {'n_classes': n_classes, 'n_components': n_comp, 'n_shared_hubs': len(hub_set), 'non_hub_max_drift': non_hub_max_drift, 'hub_budget_sum_B': hub_budget, 'actual_max_drift': actual_max_drift, 'drift_bound_holds': actual_max_drift <= hub_budget + 1e-12, 'margin': margin, 'sparse_hub_guard_holds': sparse_guard_holds, 'decision_preserved': preserved, 'guard_violation': sparse_guard_holds and (not preserved)}

def analyze_motif_head_support_matrix(motif_names: Sequence[str], head_matrix: np.ndarray, top_k: int=10) -> dict[str, Any]:
    """Compute pairwise positive-support cosine, top-k Jaccard, and multi-motif hub heads."""
    M = np.asarray(head_matrix, dtype=np.float64)
    M_pos = np.maximum(M, 0.0)
    n_motifs, n_heads = M.shape
    top_sets = {motif_names[i]: set((int(h) for h in np.argsort(M[i])[::-1][:top_k])) for i in range(n_motifs)}
    pairwise: dict[str, dict[str, Any]] = {}
    for i in range(n_motifs):
        for j in range(i + 1, n_motifs):
            m1, m2 = (motif_names[i], motif_names[j])
            v1, v2 = (M_pos[i], M_pos[j])
            cos = float(np.dot(v1, v2) / max(float(np.linalg.norm(v1) * np.linalg.norm(v2)), 1e-12))
            inter = sorted(top_sets[m1] & top_sets[m2])
            union = top_sets[m1] | top_sets[m2]
            pairwise[f'{m1}_vs_{m2}'] = {'pos_cosine': cos, 'topk_jaccard': len(inter) / max(len(union), 1), 'shared_topk_indices': inter}
    hub_membership: dict[int, list[str]] = {}
    for h in range(n_heads):
        ms = [m for m in motif_names if h in top_sets[m]]
        if len(ms) >= 2:
            hub_membership[h] = ms
    return {'n_motifs': n_motifs, 'n_heads': n_heads, 'unique_union_topk': len(set().union(*top_sets.values())) if top_sets else 0, 'hub_heads': hub_membership, 'pairwise': pairwise}
