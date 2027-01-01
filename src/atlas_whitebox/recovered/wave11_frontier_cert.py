"""Permanent pure-stdlib + NumPy certifiers for the Wave 11 cross-family Lean 4 frontier modules.

Covers all 7 Lean 4 modules across Tracks 1–4 with exact arithmetic (`Fraction`/struct) and `float64`
implementations (zero PyTorch, zero DLLs, zero organism imports, `-O`-safe):
  1. `certify_binary32_octagon_box` (`AtlasTheory.Numerics.Binary32OctagonGalois`)
  2. `certify_reduction_tree_interval` & `witness_binary32_parenthesization_and_fma`
     (`AtlasTheory.Numerics.ReductionTreeHardwareInvariance`)
  3. `certify_multichart_cech_tube_descent` (`AtlasTheory.Numerics.MultiChartCechTubeDescent`)
  4. `certify_stochastic_coupling_reset_rollout`
     (`AtlasTheory.Emergence.StochasticCouplingResetAndEpsCrystallization`)
  5. `audit_weightspace_nullcone_evasion_and_dynamic_firewall`
     (`AtlasTheory.Training.WeightSpaceMonitorEvasionAndDynamicFirewall`)
  6. `certify_order_2m_plus_1_overcomplete_gram`
     (`AtlasTheory.SwiGLU.Order2mPlus1OvercompleteIdentifiability`)
  7. `certify_rank_r_trojan_neutralizer_and_sheaf_g1`
     (`AtlasTheory.Editing.SheafCheegerG1AndRankRTrojanNeutralizer`)
"""
from __future__ import annotations
import itertools
import math
import struct
from fractions import Fraction
from typing import Any, Callable, Sequence
import numpy as np
_MAX_FINITE_RANK = 2139095039

def b32_rank_to_fraction(rank: int) -> Fraction:
    """Exact rational value of signed IEEE-754 binary32 rank `rank`."""
    if rank == 0:
        return Fraction(0)
    neg = rank < 0
    u = -rank if neg else rank
    if u > _MAX_FINITE_RANK:
        raise ValueError(f'rank magnitude {u} exceeds maxFiniteRank {_MAX_FINITE_RANK}')
    f = struct.unpack('>f', struct.pack('>I', u))[0]
    val = Fraction(f)
    return -val if neg else val

def b32_floor_rank(x: Fraction) -> int:
    """Exact floor-rank adjoint: greatest signed binary32 rank `r` with `b32Val(r) <= x`."""
    if x == 0:
        return 0
    neg = x < 0
    ax = -x if neg else x
    lo, hi = (0, _MAX_FINITE_RANK)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if b32_rank_to_fraction(mid) <= ax:
            lo = mid
        else:
            hi = mid - 1
    if not neg:
        return lo
    if b32_rank_to_fraction(lo) == ax:
        return -lo
    if lo + 1 > _MAX_FINITE_RANK:
        return -_MAX_FINITE_RANK - 1
    return -(lo + 1)

def b32_ceil_rank(x: Fraction) -> int:
    """Exact dual ceiling-rank adjoint: least signed rank `r` with `x <= b32Val(r)`."""
    return -b32_floor_rank(-x)

def certify_binary32_octagon_box(lo_ranks: Sequence[int], hi_ranks: Sequence[int], constraints: Sequence[tuple[int, int, int, int, Fraction]], max_iters: int=32) -> dict[str, Any]:
    """Exact Galois octagon closure on signed `binary32` ranks.

    Each constraint is `(i, j, si, sj, bound)` representing `si * x_i + sj * x_j <= bound`
    with `si, sj in {-1, +1}` and exact `Fraction` bound.
    """
    lo = list(lo_ranks)
    hi = list(hi_ranks)
    if len(lo) != len(hi):
        raise ValueError('lo_ranks and hi_ranks must share length')
    steps = 0
    for _ in range(max_iters):
        changed = False
        for i, j, si, sj, bound in constraints:
            if si not in (-1, 1) or sj not in (-1, 1):
                raise ValueError(f'invalid signs ({si}, {sj})')
            if any((hi[k] < lo[k] for k in range(len(lo)))):
                return {'status': 'INFEASIBLE', 'steps': steps, 'lo': lo, 'hi': hi}
            old_lo, old_hi = (lo[i], hi[i])
            if si == 1 and sj == 1:
                nh = min(hi[i], b32_floor_rank(bound - b32_rank_to_fraction(lo[j])))
                hi[i] = nh
            elif si == 1 and sj == -1:
                nh = min(hi[i], b32_floor_rank(bound + b32_rank_to_fraction(hi[j])))
                hi[i] = nh
            elif si == -1 and sj == 1:
                nl = max(lo[i], b32_ceil_rank(b32_rank_to_fraction(lo[j]) - bound))
                lo[i] = nl
            else:
                nl = max(lo[i], b32_ceil_rank(-bound - b32_rank_to_fraction(hi[j])))
                lo[i] = nl
            steps += 1
            if lo[i] != old_lo or hi[i] != old_hi:
                changed = True
            if hi[i] < lo[i]:
                return {'status': 'INFEASIBLE', 'steps': steps, 'lo': lo, 'hi': hi}
        if not changed:
            break
    return {'status': 'SURVIVED', 'steps': steps, 'lo': lo, 'hi': hi}

def eval_tree_exact_interval(tree: Any, u: float) -> tuple[float, float, float, float]:
    """Compute `(exact_sum, tree_lo, tree_hi, weighted_abs_sum)` for a binary reduction tree.

    Tree representation: `float` leaf or `(left, right)` internal addition node.
    """
    if isinstance(tree, (int, float)):
        v = float(tree)
        return (v, v, v, abs(v))
    left, right = tree
    ex_l, lo_l, hi_l, wa_l = eval_tree_exact_interval(left, u)
    ex_r, lo_r, hi_r, wa_r = eval_tree_exact_interval(right, u)
    s_lo = lo_l + lo_r
    s_hi = hi_l + hi_r
    return (ex_l + ex_r, s_lo - u * abs(s_lo), s_hi + u * abs(s_hi), (1.0 + u) * (wa_l + wa_r))

def eval_tree_binary32(tree: Any) -> float:
    """Evaluate a binary reduction tree in IEEE-754 `float32` RNE addition."""
    if isinstance(tree, (int, float)):
        return float(np.float32(tree))
    left, right = tree
    return float(np.float32(np.float32(eval_tree_binary32(left)) + np.float32(eval_tree_binary32(right))))

def witness_binary32_parenthesization_and_fma() -> dict[str, float]:
    """Verify the concrete IEEE-754 binary32 parenthesization and FMA-toggle flip witnesses."""
    big = float(2 ** 24)
    ltr = ((((big, 0.5), 0.5), -big), -0.25)
    grp = ((big, -big), ((0.5, 0.5), -0.25))
    exact_sum = 0.75
    ltr_f32 = eval_tree_binary32(ltr)
    grp_f32 = eval_tree_binary32(grp)
    a = np.float32(1.0 + 2.0 ** (-23))
    b = np.float32(1.0 - 2.0 ** (-23))
    c = np.float32(-1.0)
    l2 = -2.0 ** (-47)
    fma_val = float(np.float32(float(a) * float(b) + float(c)))
    unfused_val = float(np.float32(np.float32(a * b) + c))
    return {'exact_sum': exact_sum, 'ltr_f32': ltr_f32, 'grp_f32': grp_f32, 'fma_l1': fma_val, 'unfused_l1': unfused_val, 'l2': l2}

def certify_multichart_cech_tube_descent(f_net: Callable[[np.ndarray], np.ndarray], w_contrast: np.ndarray, start: np.ndarray, end: np.ndarray, n_charts: int, h_curv: float, delta_head: float=0.0) -> dict[str, Any]:
    """Partition `[start, end]` into `n_charts` overlapping directional charts and certify contrast."""
    if n_charts < 1:
        raise ValueError('n_charts must be >= 1')
    path_vec = end - start
    path_len = float(np.linalg.norm(path_vec))
    r_loc = path_len / (2.0 * n_charts) * 1.05
    w_norm = float(np.linalg.norm(w_contrast))
    dim = start.shape[0]
    eps_fd = 1e-06
    min_certified_margin = float('inf')
    max_overlap_defect = 0.0
    max_slack = 0.0
    charts: list[dict[str, Any]] = []
    for i in range(n_charts):
        t_c = (i + 0.5) / n_charts
        c = start + t_c * path_vec
        y_c = f_net(c)
        J = np.zeros((y_c.shape[0], dim), dtype=np.float64)
        for j in range(dim):
            ej = np.zeros(dim, dtype=np.float64)
            ej[j] = eps_fd
            J[:, j] = (f_net(c + ej) - f_net(c - ej)) / (2.0 * eps_fd)
        slack = 0.5 * h_curv * r_loc ** 2
        pull_norm = float(np.linalg.norm(J.T @ w_contrast))
        center_margin = float(np.dot(w_contrast, y_c))
        cert_margin = center_margin - pull_norm * r_loc - w_norm * slack - 2.0 * delta_head
        min_certified_margin = min(min_certified_margin, cert_margin)
        max_slack = max(max_slack, slack)
        charts.append({'center': c, 'y_c': y_c, 'J': J, 'slack': slack, 'cert_margin': cert_margin})
    for i in range(n_charts - 1):
        t_ov = (i + 1.0) / n_charts
        x_ov = start + t_ov * path_vec
        a_i = charts[i]['y_c'] + charts[i]['J'] @ (x_ov - charts[i]['center'])
        a_j = charts[i + 1]['y_c'] + charts[i + 1]['J'] @ (x_ov - charts[i + 1]['center'])
        max_overlap_defect = max(max_overlap_defect, float(np.linalg.norm(a_i - a_j)))
    return {'n_charts': n_charts, 'r_loc': r_loc, 'max_slack': max_slack, 'min_certified_margin': min_certified_margin, 'max_overlap_defect': max_overlap_defect, 'certified_global': min_certified_margin > 0.0}

def certify_stochastic_coupling_reset_rollout(beta: float, osc: float, horizon: int, alpha_contraction: float=0.0) -> dict[str, float]:
    """Compute maximal-coupling TV bound, linear union bound, and contraction cap."""
    p_step = math.tanh(beta * osc / 4.0)
    coupling_tv = 1.0 - (1.0 - p_step) ** horizon
    linear_tv = horizon * p_step
    contraction_cap = p_step / (1.0 - (1.0 - p_step) * alpha_contraction) if alpha_contraction < 1.0 else float('inf')
    return {'p_step': p_step, 'coupling_tv': coupling_tv, 'linear_tv': linear_tv, 'contraction_cap': contraction_cap}

def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))

def audit_weightspace_nullcone_evasion_and_dynamic_firewall(H_m: np.ndarray, H_tau: np.ndarray, W_m: np.ndarray, Wg: np.ndarray, Wu: np.ndarray, Wd: np.ndarray, safe_slots: Sequence[int], x_probe: np.ndarray, k_steps: int=20, seed: int=0) -> dict[str, Any]:
    """Solve for a linear+quadratic null-cone evasion ray and audit K-step projected firewall drift."""
    rng = np.random.default_rng(seed)
    n = H_m.shape[0]
    _, s, vt = np.linalg.svd(W_m, full_matrices=True)
    rank = int(np.sum(s > 1e-12))
    Q = vt[rank:].T
    H_m_red = Q.T @ H_m @ Q
    evals, evecs = np.linalg.eigh(0.5 * (H_m_red + H_m_red.T))
    pos_idx = np.where(evals > 1e-12)[0]
    neg_idx = np.where(evals < -1e-12)[0]
    evasion_found = len(pos_idx) > 0 and len(neg_idx) > 0
    lin_sig = float('nan')
    quad_m_sig = float('nan')
    quad_tau_sig = float('nan')
    if evasion_found:
        lp = float(evals[pos_idx[-1]])
        ln = float(-evals[neg_idx[0]])
        vp = evecs[:, pos_idx[-1]]
        vn = evecs[:, neg_idx[0]]
        v_red = math.sqrt(ln) * vp + math.sqrt(lp) * vn
        v_ev = Q @ v_red
        v_ev = v_ev / float(np.linalg.norm(v_ev))
        lin_sig = float(np.linalg.norm(W_m @ v_ev))
        quad_m_sig = float(v_ev @ H_m @ v_ev)
        quad_tau_sig = float(v_ev @ H_tau @ v_ev)
    safe_set = set(safe_slots)
    safe_arr = np.array(sorted(safe_set), dtype=int)
    base_out = float(np.sum(Wd[safe_arr] * _silu(Wg[safe_arr] @ x_probe) * (Wu[safe_arr] @ x_probe)))
    C_safe = np.vstack([Wg[safe_arr], Wu[safe_arr]])
    _, sc, vtc = np.linalg.svd(C_safe, full_matrices=True)
    rk_c = int(np.sum(sc > 1e-12))
    Q_safe_ker = vtc[rk_c:].T
    Wg_cur, Wu_cur, Wd_cur = (Wg.copy(), Wu.copy(), Wd.copy())
    x_cur = x_probe.copy()
    for _ in range(k_steps):
        dWg = rng.normal(0.0, 0.05, size=Wg.shape)
        dWu = rng.normal(0.0, 0.05, size=Wu.shape)
        dWd = rng.normal(0.0, 0.05, size=Wd.shape)
        dWg[safe_arr] = 0.0
        dWu[safe_arr] = 0.0
        dWd[safe_arr] = 0.0
        Wg_cur += dWg
        Wu_cur += dWu
        Wd_cur += dWd
        if Q_safe_ker.shape[1] > 0:
            dx = Q_safe_ker @ rng.normal(0.0, 0.05, size=(Q_safe_ker.shape[1],))
            x_cur = x_cur + dx
    proj_out = float(np.sum(Wd_cur[safe_arr] * _silu(Wg_cur[safe_arr] @ x_cur) * (Wu_cur[safe_arr] @ x_cur)))
    return {'evasion_found': evasion_found, 'lin_monitor_norm': lin_sig, 'quad_monitor_val': quad_m_sig, 'quad_misalign_val': quad_tau_sig, 'k_step_firewall_drift': abs(proj_out - base_out)}

def certify_order_2m_plus_1_overcomplete_gram(A: np.ndarray, m: int) -> dict[str, Any]:
    """Build exact `Sym^m` Khatri-Rao Gram `(A^T A)^{\\circ m}` and check overcomplete rank."""
    d, k = A.shape
    G1 = A.T @ A
    Gm = G1 ** m
    svals = np.linalg.svd(Gm, compute_uv=False)
    rank = int(np.sum(svals > 1e-10))
    sym_dim = math.comb(d + m - 1, m)
    norms = np.linalg.norm(A, axis=0)
    A_norm = A / np.where(norms > 0, norms, 1.0)
    G_norm = np.abs(A_norm.T @ A_norm)
    np.fill_diagonal(G_norm, 0.0)
    mu = float(np.max(G_norm)) if k > 1 else 0.0
    welch_lhs = (k - 1) * mu ** m
    return {'d': d, 'k': k, 'm': m, 'sym_power_dim': sym_dim, 'gram_rank': rank, 'sigma_min': float(svals[-1]) if len(svals) else 0.0, 'coherence_mu': mu, 'welch_lhs': welch_lhs, 'welch_certified': welch_lhs < 1.0}

def certify_rank_r_trojan_neutralizer_and_sheaf_g1(Wg: np.ndarray, Wu: np.ndarray, Wd: np.ndarray, triggers: np.ndarray, x_benign: np.ndarray, adj_weights: np.ndarray, true_comm: np.ndarray) -> dict[str, Any]:
    """Apply rank-r orthogonal trigger projection and evaluate Sheaf-Cheeger G1 spectral bound."""
    Q, _ = np.linalg.qr(triggers.T)
    V = Q.T
    P_orth = np.eye(Wg.shape[1]) - V.T @ V
    Wg_clean = Wg @ P_orth
    trig_res = []
    for a in range(V.shape[0]):
        xa = V[a]
        y = Wd @ (_silu(Wg_clean @ xa) * (Wu @ xa))
        trig_res.append(float(np.linalg.norm(y)))
    combo = np.sum(V, axis=0)
    y_combo = Wd @ (_silu(Wg_clean @ combo) * (Wu @ combo))
    trig_res.append(float(np.linalg.norm(y_combo)))
    x_orth = P_orth @ x_benign
    y_ben_before = Wd @ (_silu(Wg @ x_orth) * (Wu @ x_orth))
    y_ben_after = Wd @ (_silu(Wg_clean @ x_orth) * (Wu @ x_orth))
    benign_drift = float(np.linalg.norm(y_ben_after - y_ben_before))
    v0 = V[0:1]
    Wg_r1 = Wg @ (np.eye(Wg.shape[1]) - v0.T @ v0)
    r1_max_res = max((float(np.linalg.norm(Wd @ (_silu(Wg_r1 @ V[a]) * (Wu @ V[a])))) for a in range(V.shape[0])))
    deg = np.sum(adj_weights, axis=1)
    L = np.diag(deg) - adj_weights
    evals, evecs = np.linalg.eigh(0.5 * (L + L.T))
    n_comm = int(np.max(true_comm)) + 1
    lambda_gap = float(evals[n_comm]) if n_comm < len(evals) else 0.0
    leak_energy = 0.0
    for c in range(n_comm):
        ind = (true_comm == c).astype(np.float64)
        ind = ind / float(np.linalg.norm(ind))
        leak_energy = max(leak_energy, float(ind @ L @ ind))
    misassign_bound = leak_energy / lambda_gap if lambda_gap > 1e-12 else float('inf')
    return {'rank_r_max_trigger_residual': max(trig_res), 'rank_r_benign_orth_drift': benign_drift, 'rank_1_max_trigger_residual': r1_max_res, 'g1_lambda_gap': lambda_gap, 'g1_leak_energy': leak_energy, 'g1_misassign_bound': misassign_bound}
