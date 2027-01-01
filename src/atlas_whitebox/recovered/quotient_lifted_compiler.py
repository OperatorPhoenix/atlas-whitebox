"""Quotient-Lifted Topological Program Compiler & Semiconjugacy Verifier (Pure stdlib + NumPy).

Pure stdlib + NumPy, DLL-free, `-O`-safe, zero organism imports. Executable counterpart to:
  - `kernel/lean/AtlasTheory/RDT/QuotientLiftedTopologicalProgramSoundness.lean`

Audits quotient-map semiconjugacy `q(f_X(x)) == f_Q(q(x))` between a concrete substrate `X`
and an extracted finite quotient `Q`, lifts compiled shortest programs and closed dual-invariant
certificates onto `X`, detects coarse-quotient fiber leakage witnesses, and certifies
multi-step `2 * eps < m` margin-guarded native replay.
"""
from __future__ import annotations
from typing import Any, Callable, Hashable, Sequence
import numpy as np
try:
    from atlas_whitebox.recovered.topological_program_compiler import NamedTopoOp, synthesize_or_certify_unreachable
except ImportError:
    from atlas_whitebox.recovered.topological_program_compiler import NamedTopoOp, synthesize_or_certify_unreachable

def extract_quotient_and_check_semiconjugacy(concrete_states: Sequence[Hashable], q_fn: Callable[[Any], Hashable], concrete_ops: Sequence[NamedTopoOp]) -> dict[str, Any]:
    """Check whether `(q_fn, concrete_ops)` defines an exact semiconjugate quotient `Q`.

    Returns induced `quotient_ops` if semiconjugate, or explicit fiber-leakage witnesses
    `(op_name, x1, x2, q_val, q_next1, q_next2)` where `q(x1) == q(x2)` yet `q(f(x1)) != q(f(x2))`.
    """
    leakage_witnesses: list[dict[str, Any]] = []
    induced_tables: dict[str, dict[Hashable, Hashable]] = {}
    for op in concrete_ops:
        table: dict[Hashable, Hashable] = {}
        first_src: dict[Hashable, Hashable] = {}
        for x in concrete_states:
            qx = q_fn(x)
            q_nxt = q_fn(op.fn(x))
            if qx in table and table[qx] != q_nxt:
                leakage_witnesses.append({'op': op.name, 'x1': first_src[qx], 'x2': x, 'shared_q': qx, 'q_next1': table[qx], 'q_next2': q_nxt})
            else:
                table[qx] = q_nxt
                first_src[qx] = x
        induced_tables[op.name] = table
    semiconjugate = len(leakage_witnesses) == 0
    quotient_ops: list[NamedTopoOp] = []
    if semiconjugate:
        for op in concrete_ops:
            tbl = induced_tables[op.name]
            quotient_ops.append(NamedTopoOp(name=op.name, fn=lambda y, t=tbl: t[y], cost=op.cost, mask=op.mask))
    return {'semiconjugate': semiconjugate, 'quotient_size': len({q_fn(x) for x in concrete_states}), 'leakage_witnesses': leakage_witnesses, 'quotient_ops': quotient_ops}

def compile_on_quotient_and_lift_to_concrete(concrete_states: Sequence[Hashable], q_fn: Callable[[Any], Hashable], concrete_ops: Sequence[NamedTopoOp], x_start: Hashable, q_target: Hashable) -> dict[str, Any]:
    """End-to-end quotient extraction -> synthesis / dual-invariant cert -> concrete replay (`QL1`)."""
    ext = extract_quotient_and_check_semiconjugacy(concrete_states, q_fn, concrete_ops)
    if not ext['semiconjugate']:
        return {'status': 'SEMICONJUGACY_BROKEN_FIBER_LEAKAGE', 'leakage_witnesses': ext['leakage_witnesses']}
    q_ops = ext['quotient_ops']
    res = synthesize_or_certify_unreachable(q_ops, q_fn(x_start), q_target)
    if res['status'] == 'SYNTHESIZED':
        op_by_name = {o.name: o for o in concrete_ops}
        cur_x = x_start
        concrete_trace = [cur_x]
        q_trace = [q_fn(cur_x)]
        for name in res['program']:
            cur_x = op_by_name[name].fn(cur_x)
            concrete_trace.append(cur_x)
            q_trace.append(q_fn(cur_x))
        return {'status': 'LIFTED_SYNTHESIZED', 'program': res['program'], 'length': res['length'], 'parallel_depth': res['parallel_depth'], 'concrete_trace': concrete_trace, 'quotient_trace': q_trace, 'concrete_replay_hits_target_class': q_fn(cur_x) == q_target}
    inv_q = res['invariant_certificate']
    preimage_x = {x for x in concrete_states if q_fn(x) in inv_q}
    preimage_closed = all((q_fn(op.fn(x)) in inv_q for x in preimage_x for op in concrete_ops))
    return {'status': 'LIFTED_UNREACHABLE_CERTIFIED', 'quotient_invariant': inv_q, 'quotient_cert_valid': res['certificate_check']['valid'], 'concrete_preimage_size': len(preimage_x), 'concrete_preimage_closed': preimage_closed, 'target_class_excluded': q_target not in inv_q}

def verify_margin_guarded_native_trace(ideal_scores: Sequence[np.ndarray], native_scores: Sequence[np.ndarray]) -> dict[str, Any]:
    """Verify `2 * eps_k < m_k => argmax(native) == argmax(ideal)` across every step of a trace (`QL3`)."""
    all_guarded = True
    all_match = True
    min_margin = float('inf')
    max_eps = 0.0
    guard_violations = 0
    for s_id, s_nat in zip(ideal_scores, native_scores):
        s_id = np.asarray(s_id, dtype=np.float64)
        s_nat = np.asarray(s_nat, dtype=np.float64)
        top2 = np.argpartition(s_id, -2)[-2:]
        top2 = top2[np.argsort(s_id[top2])[::-1]]
        w1, w2 = (int(top2[0]), int(top2[1]))
        m = float(s_id[w1] - s_id[w2])
        eps = float(np.max(np.abs(s_nat - s_id)))
        guarded = 2.0 * eps < m
        matched = int(np.argmax(s_nat)) == w1
        min_margin = min(min_margin, m)
        max_eps = max(max_eps, eps)
        all_guarded = all_guarded and guarded
        all_match = all_match and matched
        if guarded and (not matched):
            guard_violations += 1
    return {'n_steps': len(ideal_scores), 'min_margin': min_margin, 'max_eps': max_eps, 'all_steps_guarded': all_guarded, 'all_steps_argmax_match': all_match, 'guard_violations': guard_violations}
