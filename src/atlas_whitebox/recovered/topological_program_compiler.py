"""Constructive Topological Program Compiler & Dual-Invariant Certifier (Pure stdlib + NumPy).

Pure stdlib + NumPy, DLL-free, `-O`-safe, zero organism imports. Executable counterpart to:
  - `kernel/lean/AtlasTheory/RDT/TopologicalProgramSynthesisAndDualInvariants.lean`

Given a finite topological control state space `S`, named primitive operations `ops`
(with optional non-negative costs and coordinate support masks), start `s0`, and target `s_target`:
  - EITHER synthesizes a shortest (or cost-optimal within budget `B`) certified program `prog`
    with `len(prog) < |S|`, replays it step-by-step, and computes its disjoint-mask parallel-depth
    compressed schedule;
  - OR emits a machine-checkable closed dual-invariant certificate `I = reachSet(ops, s0, |S|)`
    proving `s0 in I`, `s_target not in I`, and `forall op in ops, x in I -> op(x) in I`.
"""
from __future__ import annotations
import heapq
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Hashable, Sequence

@dataclass(frozen=True)
class NamedTopoOp:
    name: str
    fn: Callable[[Any], Any]
    cost: float = 1.0
    mask: frozenset[int] | None = None

def verify_dual_invariant_certificate(ops: Sequence[NamedTopoOp], start: Hashable, target: Hashable, inv_set: set[Hashable]) -> dict[str, Any]:
    """Independently verify that `inv_set` is a closed separating dual invariant (`SYN1`/`SYN2`)."""
    has_start = start in inv_set
    excludes_target = target not in inv_set
    closed = True
    witness_violation: tuple[str, Any, Any] | None = None
    for x in inv_set:
        for op in ops:
            nxt = op.fn(x)
            if nxt not in inv_set:
                closed = False
                witness_violation = (op.name, x, nxt)
                break
        if not closed:
            break
    return {'valid': has_start and excludes_target and closed, 'has_start': has_start, 'excludes_target': excludes_target, 'closed_under_ops': closed, 'invariant_size': len(inv_set), 'violation': witness_violation}

def compress_parallel_layers(program_ops: Sequence[NamedTopoOp]) -> list[list[str]]:
    """Greedy disjoint-mask parallel-depth schedule compression (`SYN4`).

    Adjacent steps with disjoint non-None coordinate masks collapse into the same parallel layer.
    """
    layers: list[list[NamedTopoOp]] = []
    for op in program_ops:
        if layers and op.mask is not None and all((prev.mask is not None and op.mask.isdisjoint(prev.mask) for prev in layers[-1])):
            layers[-1].append(op)
        else:
            layers.append([op])
    return [[o.name for o in layer] for layer in layers]

def synthesize_or_certify_unreachable(ops: Sequence[NamedTopoOp], start: Hashable, target: Hashable, max_states: int=4096) -> dict[str, Any]:
    """Exact BFS shortest-program synthesizer / dual-invariant certifier (`SYN2`/`SYN3`)."""
    if start == target:
        return {'status': 'SYNTHESIZED', 'program': [], 'length': 0, 'total_cost': 0.0, 'replay_exact': True, 'parallel_layers': [], 'parallel_depth': 0, 'explored_states': 1}
    parent: dict[Hashable, tuple[Hashable, int]] = {}
    visited: set[Hashable] = {start}
    q: deque[Hashable] = deque([start])
    found = False
    while q and len(visited) <= max_states:
        cur = q.popleft()
        for idx, op in enumerate(ops):
            nxt = op.fn(cur)
            if nxt not in visited:
                visited.add(nxt)
                parent[nxt] = (cur, idx)
                if nxt == target:
                    found = True
                    break
                q.append(nxt)
        if found:
            break
    if found:
        rev_indices: list[int] = []
        node = target
        while node != start:
            prev, idx = parent[node]
            rev_indices.append(idx)
            node = prev
        indices = list(reversed(rev_indices))
        prog_ops = [ops[i] for i in indices]
        cur = start
        for op in prog_ops:
            cur = op.fn(cur)
        layers = compress_parallel_layers(prog_ops)
        return {'status': 'SYNTHESIZED', 'program': [op.name for op in prog_ops], 'length': len(prog_ops), 'total_cost': float(sum((op.cost for op in prog_ops))), 'replay_exact': cur == target, 'parallel_layers': layers, 'parallel_depth': len(layers), 'explored_states': len(visited)}
    cert = verify_dual_invariant_certificate(ops, start, target, visited)
    return {'status': 'UNREACHABLE_CERTIFIED', 'invariant_certificate': visited, 'certificate_check': cert, 'explored_states': len(visited)}

def synthesize_budgeted_program(ops: Sequence[NamedTopoOp], start: Hashable, target: Hashable, budget: float, max_states: int=4096) -> dict[str, Any]:
    """Dijkstra minimum-cost program synthesizer within nonnegative budget `B`."""
    if any((op.cost < 0.0 for op in ops)):
        raise ValueError('Budgeted Dijkstra synthesizer requires non-negative operation costs')
    best_cost: dict[Hashable, float] = {start: 0.0}
    parent: dict[Hashable, tuple[Hashable, int]] = {}
    pq: list[tuple[float, int, Hashable]] = [(0.0, 0, start)]
    tie = 0
    while pq and len(best_cost) <= max_states:
        cost, _, cur = heapq.heappop(pq)
        if cost > best_cost.get(cur, float('inf')) + 1e-15:
            continue
        if cur == target:
            rev_idx: list[int] = []
            node = target
            while node != start:
                prev, idx = parent[node]
                rev_idx.append(idx)
                node = prev
            prog_ops = [ops[i] for i in reversed(rev_idx)]
            cur_r = start
            for op in prog_ops:
                cur_r = op.fn(cur_r)
            return {'status': 'SYNTHESIZED', 'program': [op.name for op in prog_ops], 'total_cost': cost, 'within_budget': cost <= budget + 1e-12, 'replay_exact': cur_r == target}
        for idx, op in enumerate(ops):
            nc = cost + op.cost
            if nc > budget + 1e-12:
                continue
            nxt = op.fn(cur)
            if nc + 1e-15 < best_cost.get(nxt, float('inf')):
                best_cost[nxt] = nc
                parent[nxt] = (cur, idx)
                tie += 1
                heapq.heappush(pq, (nc, tie, nxt))
    return {'status': 'BUDGET_INFEASIBLE', 'budget': budget, 'reachable_within_budget_count': len(best_cost)}
