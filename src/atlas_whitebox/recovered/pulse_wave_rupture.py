"""Pulse-Wave Grain Duality, D/F Topology Deformation, Four-Channel Persistence & Rupture Engine.

Pure stdlib + NumPy, DLL-free, `-O`-safe, zero organism imports. Executable counterpart to:
  - `kernel/lean/AtlasTheory/RDT/PulseWaveGrainDualityAndInterference.lean`
  - `kernel/lean/AtlasTheory/RDT/PulseTopologyDeformationAndPersistence.lean`
  - `kernel/lean/AtlasTheory/RDT/RuptureHysteresisScarsAndRecovery.lean`
"""
from __future__ import annotations
import itertools
import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence
import numpy as np
try:
    from atlas_whitebox.recovered.certified_chart_atlas import compute_simplicial_hodge_betti
except ImportError:
    from atlas_whitebox.recovered.certified_chart_atlas import compute_simplicial_hodge_betti

def audit_pulse_wave_interference(pulses: Sequence[np.ndarray], rupture_threshold: float) -> dict[str, Any]:
    """Compute aggregate wave `U = sum(pi_i)`, total pulse load `sum(||pi_i||)`, and cancellation."""
    if not pulses:
        return {'net_wave': np.zeros(1), 'net_norm': 0.0, 'total_load': 0.0, 'cancellation_gap': 0.0, 'breaches_threshold': False}
    arr = [np.asarray(p, dtype=np.float64) for p in pulses]
    net = sum(arr, np.zeros_like(arr[0]))
    net_norm = float(np.linalg.norm(net))
    tot_load = float(sum((float(np.linalg.norm(p)) for p in arr)))
    return {'net_wave': net, 'net_norm': net_norm, 'total_load': tot_load, 'cancellation_gap': tot_load - net_norm, 'breaches_threshold': tot_load > rupture_threshold}

def audit_shared_budget_contention(edge_costs: dict[Any, float], budget: float, delta_spend: float, b_halt: float) -> dict[str, Any]:
    """Audit how spending `delta_spend > 0` shrinks the budget-available edge set."""
    avail_before = {e for e, c in edge_costs.items() if c <= budget - b_halt}
    avail_after = {e for e, c in edge_costs.items() if c <= budget - delta_spend - b_halt}
    excised = sorted(avail_before - avail_after, key=str)
    return {'avail_before': avail_before, 'avail_after': avail_after, 'subset_monotone': avail_after.issubset(avail_before), 'excised_by_contention': excised}

def audit_stream_frustration(n_streams: int, domain: Sequence[Any], pair_ok: Callable[[int, int, Any, Any], bool]) -> dict[str, Any]:
    """Compare pairwise edge satisfiability against global joint satisfiability."""
    pairs = [(i, j) for i in range(n_streams) for j in range(i + 1, n_streams)]
    all_pairs_ok = all((any((pair_ok(i, j, a, b) for a in domain for b in domain)) for i, j in pairs))
    joint_solutions = 0
    for assign in itertools.product(domain, repeat=n_streams):
        if all((pair_ok(i, j, assign[i], assign[j]) for i, j in pairs)):
            joint_solutions += 1
    return {'n_streams': n_streams, 'all_pairs_satisfiable': all_pairs_ok, 'joint_solution_count': joint_solutions, 'globally_frustrated': all_pairs_ok and joint_solutions == 0}

def weighted_hodge_wave_split(n_verts: int, edges: Sequence[tuple[int, int]], weights: Sequence[float], pulses: Sequence[Sequence[float]]) -> dict[str, Any]:
    """Compute exact weighted discrete Hodge split `omega = d0 phi + h` of an ensemble wave."""
    m = len(edges)
    W = np.diag(np.asarray(weights, dtype=np.float64))
    if np.any(np.diag(W) <= 0.0):
        raise ValueError('All Hodge edge weights must be strictly positive')
    D0 = np.zeros((m, n_verts), dtype=np.float64)
    for idx, (u, v) in enumerate(edges):
        D0[idx, u] = -1.0
        D0[idx, v] = 1.0
    omega = np.sum(np.asarray(pulses, dtype=np.float64), axis=0)
    lhs = D0.T @ W @ D0
    rhs = D0.T @ W @ omega
    phi, *_ = np.linalg.lstsq(lhs, rhs, rcond=None)
    grad_part = D0 @ phi
    harm_part = omega - grad_part
    inner_gh = float(grad_part.T @ W @ harm_part)
    e_tot = float(omega.T @ W @ omega)
    e_grad = float(grad_part.T @ W @ grad_part)
    e_harm = float(harm_part.T @ W @ harm_part)
    wdiv_harm = float(np.linalg.norm(D0.T @ W @ harm_part))
    return {'omega': omega, 'phi': phi, 'grad_part': grad_part, 'harm_part': harm_part, 'ortho_err': abs(inner_gh), 'wdiv_harm_err': wdiv_harm, 'pythagorean_err': abs(e_tot - (e_grad + e_harm)), 'energy_total': e_tot, 'energy_grad': e_grad, 'energy_harm': e_harm}

def verify_cycle_cost_holonomy(cycle_verts: Sequence[int], phi: dict[int, float], d_diss: dict[tuple[int, int], float]) -> dict[str, Any]:
    """Verify `sum C == sum D_diss >= 0` for `C(u, v) = D_diss(u, v) - (phi[u] - phi[v])`."""
    n = len(cycle_verts)
    sum_c = 0.0
    sum_d = 0.0
    for k in range(n):
        u = cycle_verts[k]
        v = cycle_verts[(k + 1) % n]
        dd = d_diss[u, v]
        c = dd - (phi[u] - phi[v])
        sum_c += c
        sum_d += dd
    return {'sum_c': sum_c, 'sum_d_diss': sum_d, 'telescoping_err': abs(sum_c - sum_d), 'cbb_holds': sum_c >= -1e-12}

@dataclass
class SignedEdgeMemory:
    base: float
    facil: float = 0.0
    inhib: float = 0.0

    def eff_cost(self) -> float:
        return self.base + self.facil + self.inhib

    def hidden_tv(self) -> float:
        return -self.facil + self.inhib

    def apply_d_practice(self, rho_d: float) -> 'SignedEdgeMemory':
        if rho_d < 0.0:
            raise ValueError('rho_d must be >= 0')
        return SignedEdgeMemory(self.base, self.facil - rho_d, self.inhib)

def affordability(budget: float, cost_pressure: float, eps: float=1e-06) -> float:
    return budget / (budget + cost_pressure + eps)

def step_gate_on_d_hit(activation: float, threshold: float, door_open: bool, gain: float) -> dict[str, Any]:
    act_new = activation + gain
    opened = door_open or act_new >= threshold
    return {'activation': act_new, 'door_open': opened}

def audit_countervailing_relapse(c_base: float, hidden_mag: float, budget: float, cost_pressure: float, eps: float=1e-06) -> dict[str, Any]:
    """Compare clean `(0,0)` vs. scarred `(-a, +a)` under `affordability(B)` asymmetric scaling."""
    clean = SignedEdgeMemory(c_base, 0.0, 0.0)
    scarred = SignedEdgeMemory(c_base, -hidden_mag, hidden_mag)
    aff = affordability(budget, cost_pressure, eps)
    clean_after = c_base + aff * clean.facil + (2.0 - aff) * clean.inhib
    scarred_after = c_base + aff * scarred.facil + (2.0 - aff) * scarred.inhib
    return {'baseline_equal': abs(clean.eff_cost() - scarred.eff_cost()) < 1e-15, 'hidden_tv_scarred': scarred.hidden_tv(), 'affordability': aff, 'clean_after': clean_after, 'scarred_after': scarred_after, 'scar_unmasked': scarred_after > clean_after}

def simulate_debt_halt_and_recovery(b0: float, b_halt: float, step_costs: Sequence[float]) -> dict[str, Any]:
    """Run a budget trajectory `B_{t+1} = B_t - cost_t` and inspect halt vs. generative recovery."""
    traj = [b0]
    for c in step_costs:
        traj.append(traj[-1] - c)
    hit_halt = any((b <= b_halt for b in traj))
    exited_debt = b0 < 0.0 and any((b >= 0.0 for b in traj[1:]))
    has_generative = any((c < 0.0 for c in step_costs))
    return {'trajectory': traj, 'hit_halt': hit_halt, 'exited_debt': exited_debt, 'has_generative_step': has_generative}

def credit_delay_expiry_step(tau0: float, decay_r: float, match_theta: float) -> int:
    """Smallest integer delay `d` at which `tau0 * decay_r^d < match_theta`."""
    if not 0.0 < decay_r < 1.0:
        raise ValueError('decay_r must lie in (0, 1)')
    if tau0 < match_theta:
        return 0
    return int(math.floor(math.log(match_theta / tau0) / math.log(decay_r))) + 1

def effective_rupture_threshold(t_base: float, k_str: float, k_scar: float, k_ftc: float, striation: float, scar: float, fatigue: float) -> float:
    return t_base * (1.0 + k_str * striation) * (1.0 - k_scar * scar) * (1.0 - k_ftc * fatigue)

def step_rupture_mode(mode: str, strain: float, repair_act: bool, time_in_rupture: int, theta_ent: float, theta_ex: float, theta_cri: float, theta_rup: float, theta_rep: float, t_calc: int) -> str:
    if mode == 'calcified':
        return 'calcified'
    if mode == 'normal':
        return 'strained' if strain >= theta_ent else 'normal'
    if mode == 'strained':
        if strain >= theta_cri:
            return 'crisis'
        if strain < theta_ex:
            return 'normal'
        return 'strained'
    if mode == 'crisis':
        if strain >= theta_rup:
            return 'ruptured'
        if strain < theta_ent:
            return 'strained'
        return 'crisis'
    if mode == 'ruptured':
        if time_in_rupture >= t_calc and (not repair_act) and (strain >= theta_rep):
            return 'calcified'
        if strain < theta_rep and repair_act:
            return 'repair'
        return 'ruptured'
    if mode == 'repair':
        if strain >= theta_rup:
            return 'ruptured'
        if strain < theta_ex:
            return 'normal'
        return 'repair'
    raise ValueError(f'Unknown RuptureMode: {mode}')

def audit_constructive_vs_destructive_bridge_rupture() -> dict[str, Any]:
    """Compare Betti spectrum of 2 isolated vertices vs. bridge-attached edge (constructive vs destructive)."""
    b_disc = compute_simplicial_hodge_betti([0, 1], [], [])
    b_conn = compute_simplicial_hodge_betti([0, 1], [(0, 1)], [])
    l1_dist = sum((abs(a - b) for a, b in zip(b_disc['betti'], b_conn['betti'])))
    return {'betti_disconnected': b_disc['betti'], 'betti_connected': b_conn['betti'], 'betti_l1_distance': l1_dist, 'constructive_drops_b0': b_conn['betti'][0] == b_disc['betti'][0] - 1, 'destructive_raises_b0': b_disc['betti'][0] == b_conn['betti'][0] + 1}
