"""Stabilized Fiber Quotients, Metric Holonomy, Harmonic Resonance Rupture & Topological Program Algebra Engine.

Pure stdlib + NumPy, DLL-free, `-O`-safe, zero organism imports. Executable counterpart to:
  - `kernel/lean/AtlasTheory/RDT/StabilizedFiberQuotientsAndMetricHolonomy.lean`
  - `kernel/lean/AtlasTheory/RDT/HarmonicResonanceRuptureAndObserverBackAction.lean`
  - `kernel/lean/AtlasTheory/RDT/TopologicalProgramCompositionAlgebra.lean`
"""
from __future__ import annotations
from collections import deque
from typing import Any, Callable, Hashable, Sequence
import numpy as np
try:
    from atlas_whitebox.recovered.certified_chart_atlas import compute_simplicial_hodge_betti
except ImportError:
    from atlas_whitebox.recovered.certified_chart_atlas import compute_simplicial_hodge_betti

def compute_horizon_quotient_tower(states: Sequence[Hashable], step: Callable[[Hashable], Hashable], obs: Callable[[Hashable], Hashable], max_horizon: int=16) -> dict[str, Any]:
    """Compute exact partition refinement `E_1 >= E_2 >= ...` until stabilization `E_n == E_{n+1}`."""

    def _sig(s: Hashable, h: int) -> tuple[Hashable, ...]:
        out = []
        cur = s
        for _ in range(h):
            out.append(obs(cur))
            cur = step(cur)
        return tuple(out)
    partitions: list[list[frozenset[Hashable]]] = []
    stabilized_at: int | None = None
    prev_part: list[frozenset[Hashable]] | None = None
    for h in range(1, max_horizon + 1):
        buckets: dict[tuple[Hashable, ...], list[Hashable]] = {}
        for s in states:
            buckets.setdefault(_sig(s, h), []).append(s)
        part = sorted((frozenset(b) for b in buckets.values()), key=lambda fs: sorted((str(x) for x in fs)))
        partitions.append(part)
        if prev_part is not None and part == prev_part and (stabilized_at is None):
            stabilized_at = h - 1
            break
        prev_part = part
    final_part = partitions[-1]
    class_of = {s: idx for idx, blk in enumerate(final_part) for s in blk}
    is_bisim = all((class_of[step(x)] == class_of[step(y)] for blk in final_part for x in blk for y in blk))
    return {'n_classes_by_horizon': [len(p) for p in partitions], 'stabilized_at': stabilized_at, 'is_forward_bisimulation': is_bisim}

def audit_contractive_vs_isometric_holonomy(rho: float, defect: float, steps: int=25) -> dict[str, Any]:
    """Iterate 1D affine loop `L(x) = rho * x + defect` from `s = 0` and verify geometric vs secular drift."""
    xs = [0.0]
    for _ in range(steps):
        xs.append(rho * xs[-1] + defect)
    drifts = [abs(x - xs[0]) for x in xs]
    if rho < 1.0:
        ceiling = abs(defect) / (1.0 - rho)
        all_bounded = all((d <= ceiling + 1e-12 for d in drifts))
    else:
        ceiling = float('inf')
        all_bounded = False
    return {'rho': rho, 'defect': defect, 'final_drift': drifts[-1], 'uniform_ceiling': ceiling, 'all_bounded_by_ceiling': all_bounded, 'linear_secular_err': abs(drifts[-1] - steps * abs(defect)) if rho == 1.0 else None}

def audit_approximate_cocycle_composition(g12: Callable[[np.ndarray], np.ndarray], g23: Callable[[np.ndarray], np.ndarray], lip_g23: float, s1: np.ndarray, s2: np.ndarray, s3: np.ndarray) -> dict[str, Any]:
    d1 = float(np.linalg.norm(g12(s1) - s2))
    d2 = float(np.linalg.norm(g23(s2) - s3))
    d_comp = float(np.linalg.norm(g23(g12(s1)) - s3))
    bound = lip_g23 * d1 + d2
    return {'delta1': d1, 'delta2': d2, 'composed_defect': d_comp, 'triangle_bound': bound, 'bound_holds': d_comp <= bound + 1e-12}

def simulate_resonant_cycle_mode(gamma: float, pulse: float, threshold: float, steps: int=60) -> dict[str, Any]:
    """Simulate `E_{t+1} = gamma * E_t + pulse` (`E_0 = 0`) and compare against closed form & threshold."""
    traj = [0.0]
    for _ in range(steps):
        traj.append(gamma * traj[-1] + pulse)
    if abs(gamma - 1.0) > 1e-15:
        closed = [pulse * (1.0 - gamma ** n) / (1.0 - gamma) for n in range(steps + 1)]
        steady_state = pulse / (1.0 - gamma)
    else:
        closed = [n * pulse for n in range(steps + 1)]
        steady_state = float('inf')
    max_cf_err = max((abs(a - b) for a, b in zip(traj, closed)))
    breach_steps = [n for n, val in enumerate(traj) if val > threshold]
    return {'subthreshold_single_pulse': pulse < threshold, 'steady_state': steady_state, 'max_closed_form_err': max_cf_err, 'breached': len(breach_steps) > 0, 'first_breach_step': breach_steps[0] if breach_steps else None, 'max_energy': max(traj)}

def audit_four_way_betti_rupture_taxonomy() -> dict[str, Any]:
    """Compute exact simplicial Hodge Betti vectors for all four elementary `Delta beta = 1` classes."""
    b_disc = compute_simplicial_hodge_betti([0, 1], [], [])['betti']
    b_bridge = compute_simplicial_hodge_betti([0, 1], [(0, 1)], [])['betti']
    b_path = compute_simplicial_hodge_betti([0, 1, 2], [(0, 1), (1, 2)], [])['betti']
    b_cycle = compute_simplicial_hodge_betti([0, 1, 2], [(0, 1), (1, 2), (0, 2)], [])['betti']
    b_filled = compute_simplicial_hodge_betti([0, 1, 2], [(0, 1), (1, 2), (0, 2)], [(0, 1, 2)])['betti']
    return {'beta0_integration': {'from': b_disc, 'to': b_bridge, 'delta_b0': b_bridge[0] - b_disc[0]}, 'beta0_fragmentation': {'from': b_bridge, 'to': b_disc, 'delta_b0': b_disc[0] - b_bridge[0]}, 'beta1_resonator_birth': {'from': b_path, 'to': b_cycle, 'delta_b1': b_cycle[1] - b_path[1]}, 'beta1_cycle_resolution': {'from': b_cycle, 'to': b_filled, 'delta_b1': b_filled[1] - b_cycle[1]}}

def audit_observer_back_action(budget: float, b_halt: float, b_check: float, b_act: float) -> dict[str, Any]:
    """Compare external zero-back-action read vs. internal self-verification paying `b_check`."""
    ext_ok = b_act <= budget - 0.0 - b_halt
    int_ok = b_act <= budget - b_check - b_halt
    return {'external_action_available': ext_ok, 'internal_after_check_available': int_ok, 'collapsed_by_introspection': ext_ok and (not int_ok)}

def masked_state_op(mask: set[int], fn: Callable[[int, Any], Any]) -> Callable[[tuple[Any, ...]], tuple[Any, ...]]:

    def _op(state: tuple[Any, ...]) -> tuple[Any, ...]:
        return tuple((fn(i, val) if i in mask else val for i, val in enumerate(state)))
    return _op

def audit_program_reachability(start: Hashable, ops: Sequence[Callable[[Hashable], Hashable]], max_states: int=256) -> set[Hashable]:
    """Exact BFS finite-program reachability closure `ProgramReachable ops start`."""
    seen: set[Hashable] = {start}
    q: deque[Hashable] = deque([start])
    while q and len(seen) < max_states:
        cur = q.popleft()
        for op in ops:
            nxt = op(cur)
            if nxt not in seen:
                seen.add(nxt)
                q.append(nxt)
    return seen
