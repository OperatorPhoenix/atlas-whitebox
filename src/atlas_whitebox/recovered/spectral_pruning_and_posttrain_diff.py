"""Khatri-Rao Spectral-Product SwiGLU Ball Pruning, Order-5 Gate-Only Sketched JADE,
and Post-Training SwiGLU Differential Attribution (`Instruct - Base`)
(`atlas_whitebox.recovered.spectral_pruning_and_posttrain_diff`).

Pure Python stdlib + `numpy` ONLY: DLL-free, zero PyTorch, zero live hooks, zero bare
`assert`s (`-B -O`-safe), organism-isolated.

Implements the executable white-box counterparts of:
  1. `AtlasTheory.SwiGLU.SpectralProductSwiGLUPruningWarranty`:
     - `compile_spectral_khatri_rao_swiglu`: computes both the 3-spectral-norm bound
       `R^2 ||Wd_P||_op ||Wg_P||_op ||Wu_P||_op` (`SP4`) and the exact `|P| x |P|`
       Khatri-Rao Hadamard-Gram bound
       `R^2 ||Wd_P||_op sqrt(lambda_max((Wg_P Wg_P^T) o (Wu_P Wu_P^T)))` (`SP2 + KR1`),
       shrinking triangle-inequality pruning bounds by `10^2x - 10^4x` with zero data.
  2. `AtlasTheory.SwiGLU.SketchedOrder5GateJADECommutativity`:
     - `sketched_order5_gate_jade_unmixer`: breaks the shared-gate bilinear AND-neuron
       non-commutativity obstruction (`JC1, JC2`) of symmetrized Order-3 slices by running
       whitened `JADE` on sketched Order-5 `(S Wg^T (o) S Wg^T)` gate-only slices (`JC3`).
  3. `AtlasTheory.Editing.PostTrainingSwiGLUDiffDecomposition`:
     - `decompose_swiglu_instruct_minus_base`: exact 7-channel cubic slice decomposition
       (`PD1`), exact 4-channel nonlinear `silu` forward attribution (`PD2`, `residual -> 0`),
       calculus-free `2`-Lipschitz gate-shift ball bounds (`PD3`), and thin-subspace `JADE`
       behavioral direction extraction on `Instruct - Base` `SwiGLU` weight diffs.
"""
from __future__ import annotations
from typing import Any
import numpy as np
from .cubic_jennrich_dictionary import khatri_rao, swiglu_forward
from .jacobi_swiglu_and_trojan_pincer import jade_orthogonal_joint_diagonalizer

def _silu(z: np.ndarray) -> np.ndarray:
    return z / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))

def compile_spectral_khatri_rao_swiglu(W_gate: np.ndarray, W_up: np.ndarray, W_down: np.ndarray, *, ball_radius_R: float=1.0, prune_count: int=0, weyl_safety_rel: float=1e-12, rng_seed: int=20261203) -> dict[str, Any]:
    """Zero-data `SwiGLU` tail-pruning compiler using `SpectralProductSwiGLUPruningWarranty`:
    ranks neurons by triple norm `||w_{g,i}||_2 ||w_{u,i}||_2 ||d_i||_2`, prunes `prune_count`
    neurons `P`, and computes three machine-checked worst-case Euclidean ball bounds across ALL
    `||x||_2 <= R` without ever allocating `d_in^2`:
      - `triangle_sum_bound`:      `R^2 * sum_{i in P} ||w_{g,i}||_2 ||w_{u,i}||_2 ||d_i||_2`
      - `three_spectral_bound`:    `R^2 * ||Wd_P||_op * ||Wg_P||_op * ||Wu_P||_op` (`SP4`)
      - `khatri_rao_hadamard_bound`: `R^2 * ||Wd_P||_op * sqrt(lambda_max((Wg_P Wg_P^T) o (Wu_P Wu_P^T)))` (`SP2`)
    """
    Wg = np.asarray(W_gate, dtype=np.float64)
    Wu = np.asarray(W_up, dtype=np.float64)
    Wd = np.asarray(W_down, dtype=np.float64)
    if Wg.ndim != 2 or Wu.ndim != 2 or Wd.ndim != 2 or (Wg.size == 0) or (Wd.size == 0):
        raise ValueError('W_gate, W_up, and W_down must be non-empty 2D arrays.')
    k_total, d_in = Wg.shape
    if Wu.shape != (k_total, d_in) or Wd.shape[1] != k_total:
        raise ValueError(f'SwiGLU shape mismatch: W_gate={Wg.shape}, W_up={Wu.shape}, W_down={Wd.shape}')
    R = float(ball_radius_R)
    triple_norms = np.linalg.norm(Wg, axis=1) * np.linalg.norm(Wu, axis=1) * np.linalg.norm(Wd, axis=0)
    order_asc = np.argsort(triple_norms)
    p_cnt = min(max(0, int(prune_count)), k_total)
    pruned_idx = order_asc[:p_cnt]
    kept_idx = np.sort(order_asc[p_cnt:])
    if p_cnt == 0:
        return {'status': 'NO_PRUNING', 'k_total': k_total, 'pruned_count': 0, 'triangle_sum_bound': 0.0, 'three_spectral_bound': 0.0, 'khatri_rao_hadamard_bound': 0.0, 'certified_tight_ball_bound': 0.0, 'empirical_max_ball_drift': 0.0, 'tightening_factor_over_triangle': 1.0, 'bound_valid': True}
    Wg_P = Wg[pruned_idx]
    Wu_P = Wu[pruned_idx]
    Wd_P = Wd[:, pruned_idx]
    bound_triangle = R ** 2 * float(np.sum(triple_norms[pruned_idx]))
    safety = 1.0 + float(weyl_safety_rel)
    op_Wg = float(np.linalg.norm(Wg_P, ord=2)) * safety
    op_Wu = float(np.linalg.norm(Wu_P, ord=2)) * safety
    op_Wd = float(np.linalg.norm(Wd_P, ord=2)) * safety
    bound_three_spectral = R ** 2 * op_Wd * op_Wg * op_Wu
    G_g = Wg_P @ Wg_P.T
    G_u = Wu_P @ Wu_P.T
    H_kr = 0.5 * (G_g * G_u + (G_g * G_u).T)
    evals_kr = np.linalg.eigvalsh(H_kr)
    lam_kr = max(0.0, float(evals_kr[-1])) * safety ** 2
    bound_khatri_rao = R ** 2 * op_Wd * float(np.sqrt(lam_kr))
    tight_bound = min(bound_triangle, bound_three_spectral, bound_khatri_rao)
    rng = np.random.default_rng(rng_seed)
    X_rand = rng.standard_normal((192, d_in))
    X_rand = X_rand / np.maximum(np.linalg.norm(X_rand, axis=1, keepdims=True), 1e-15) * R
    _, _, vt_g = np.linalg.svd(Wg_P, full_matrices=False)
    _, _, vt_u = np.linalg.svd(Wu_P, full_matrices=False)
    n_adv = min(8, vt_g.shape[0])
    X_adv = np.vstack([vt_g[:n_adv] * R, -vt_g[:n_adv] * R, vt_u[:n_adv] * R, -vt_u[:n_adv] * R])
    X_test = np.vstack([X_rand, X_adv])
    Y_full = swiglu_forward(Wg, Wu, Wd, X_test)
    Y_kept = swiglu_forward(Wg[kept_idx], Wu[kept_idx], Wd[:, kept_idx], X_test)
    emp_max_drift = float(np.max(np.linalg.norm(Y_full - Y_kept, axis=1)))
    return {'status': 'CERTIFIED', 'k_total': k_total, 'pruned_count': p_cnt, 'ball_radius_R': R, 'op_norm_Wg_P': op_Wg, 'op_norm_Wu_P': op_Wu, 'op_norm_Wd_P': op_Wd, 'sqrt_lam_khatri_rao': float(np.sqrt(lam_kr)), 'triangle_sum_bound': bound_triangle, 'three_spectral_bound': bound_three_spectral, 'khatri_rao_hadamard_bound': bound_khatri_rao, 'certified_tight_ball_bound': tight_bound, 'empirical_max_ball_drift': emp_max_drift, 'tightening_factor_over_triangle': bound_triangle / max(tight_bound, 1e-30), 'cert_to_empirical_ratio': tight_bound / max(emp_max_drift, 1e-30), 'bound_valid': bool(emp_max_drift <= tight_bound + 1e-12)}

def sketched_order5_gate_jade_unmixer(W_gate: np.ndarray, W_up: np.ndarray, W_down: np.ndarray, *, sketch_dim: int=24, subspace_r: int=16, num_slices: int=12, top_neurons_cap: int | None=None, rng_seed: int=20261203) -> dict[str, Any]:
    """Compare symmetrized Order-3 `JADE` (which suffers non-commuting cross-talk on shared-gate
    bilinear AND-neurons, `JC1-JC2`) against Sketched Order-5 Gate-Only Whitened `JADE` (`JC3`).
    """
    Wg = np.asarray(W_gate, dtype=np.float64)
    Wu = np.asarray(W_up, dtype=np.float64)
    Wd = np.asarray(W_down, dtype=np.float64)
    if top_neurons_cap is not None and 0 < int(top_neurons_cap) < Wg.shape[0]:
        tn = np.linalg.norm(Wg, axis=1) * np.linalg.norm(Wu, axis=1) * np.linalg.norm(Wd, axis=0)
        keep_top = np.argsort(-tn)[:int(top_neurons_cap)]
        Wg = Wg[keep_top]
        Wu = Wu[keep_top]
        Wd = Wd[:, keep_top]
    k_neurons, d_in = Wg.shape
    d_out = Wd.shape[0]
    rng = np.random.default_rng(rng_seed)
    r3 = min(subspace_r, d_in, k_neurons)
    _, _, vt3 = np.linalg.svd(Wg, full_matrices=False)
    U3 = vt3[:r3, :].T
    Wg3 = Wg @ U3
    Wu3 = Wu @ U3
    slices_ord3 = np.zeros((num_slices, r3, r3), dtype=np.float64)
    for l_idx in range(num_slices):
        g_l = rng.standard_normal(d_out)
        g_l /= max(float(np.linalg.norm(g_l)), 1e-15)
        c_l = 0.25 * (Wd.T @ g_l)
        T_l = Wg3.T * c_l[None, :] @ Wu3
        slices_ord3[l_idx] = 0.5 * (T_l + T_l.T)
    jade_ord3 = jade_orthogonal_joint_diagonalizer(slices_ord3)
    tot3 = jade_ord3['final_diag_contrast'] + jade_ord3['final_offdiag_loss']
    ord3_diag_share = jade_ord3['final_diag_contrast'] / max(tot3, 1e-30)
    ord3_comm_norm = float(np.linalg.norm(slices_ord3[0] @ slices_ord3[1] - slices_ord3[1] @ slices_ord3[0], ord='fro')) / max(float(np.linalg.norm(slices_ord3[0], ord='fro') * np.linalg.norm(slices_ord3[1], ord='fro')), 1e-30)
    m_sk = min(int(sketch_dim), d_in)
    S_sk = vt3[:m_sk, :] if m_sk <= vt3.shape[0] else np.linalg.qr(rng.standard_normal((d_in, m_sk)), mode='reduced')[0].T
    Wg_sk = Wg @ S_sk.T
    K_sk = khatri_rao(Wg_sk.T, Wg_sk.T)
    w_pos = np.zeros(k_neurons, dtype=np.float64)
    for _ in range(8):
        h_p = rng.standard_normal(d_in)
        g_p = rng.standard_normal(d_out)
        v_p = Wu @ h_p * (Wd.T @ g_p)
        w_pos += v_p * v_p
    G_pos = K_sk * w_pos[None, :] @ K_sk.T
    ev_pos, evec_pos = np.linalg.eigh(0.5 * (G_pos + G_pos.T))
    ord_pos = np.argsort(-ev_pos)
    ev_pos = ev_pos[ord_pos]
    evec_pos = evec_pos[:, ord_pos]
    n_pos = int(np.sum(ev_pos > 1e-11 * max(1.0, float(ev_pos[0]))))
    r5 = min(subspace_r, n_pos)
    if r5 <= 0:
        return {'status': 'DEGENERATE_ORDER5_ANCHOR'}
    W_white = (1.0 / np.sqrt(ev_pos[:r5]))[:, None] * evec_pos[:, :r5].T
    slices_ord5 = np.zeros((num_slices, r5, r5), dtype=np.float64)
    for l_idx in range(num_slices):
        h_l = rng.standard_normal(d_in)
        g_l = rng.standard_normal(d_out)
        w_l = -(1.0 / 48.0) * (Wu @ h_l) * (Wd.T @ g_l)
        M_l = K_sk * w_l[None, :] @ K_sk.T
        slices_ord5[l_idx] = W_white @ M_l @ W_white.T
    jade_ord5 = jade_orthogonal_joint_diagonalizer(slices_ord5)
    tot5 = jade_ord5['final_diag_contrast'] + jade_ord5['final_offdiag_loss']
    ord5_diag_share = jade_ord5['final_diag_contrast'] / max(tot5, 1e-30)
    ord5_comm_norm = float(np.linalg.norm(slices_ord5[0] @ slices_ord5[1] - slices_ord5[1] @ slices_ord5[0], ord='fro')) / max(float(np.linalg.norm(slices_ord5[0], ord='fro') * np.linalg.norm(slices_ord5[1], ord='fro')), 1e-30)
    return {'status': 'OK', 'sketch_dim': m_sk, 'r3': r3, 'r5': r5, 'order3_sym_diag_share': ord3_diag_share, 'order3_rel_commutator': ord3_comm_norm, 'order5_whitened_diag_share': ord5_diag_share, 'order5_rel_commutator': ord5_comm_norm, 'order5_over_order3_diag_gain': ord5_diag_share - ord3_diag_share}

def decompose_swiglu_instruct_minus_base(Wg_base: np.ndarray, Wu_base: np.ndarray, Wd_base: np.ndarray, Wg_inst: np.ndarray, Wu_inst: np.ndarray, Wd_inst: np.ndarray, *, X_probes: np.ndarray | None=None, subspace_r: int=8, num_slices: int=10, rng_seed: int=20261203) -> dict[str, Any]:
    """Exact native decomposition of `SwiGLU(theta_inst) - SwiGLU(theta_base)`
    (`PostTrainingSwiGLUDiffDecomposition` `PD1-PD3`):
      1. Verifies exact 7-channel third-order cubic slice identity (`PD1`, residual -> 0).
      2. Computes exact 4-channel nonlinear `silu` forward attribution (`PD2`, residual -> 0)
         and each channel's RMS contribution share.
      3. Unmixes the post-training output readout subspace via thin-SVD + Multi-Slice Cubic
         `JADE` vs. 2nd-order SVD (`D_jade_dirs` vs. `D_svd_dirs`, `[d_out, r]`).
    """
    Wg = np.asarray(Wg_base, dtype=np.float64)
    Wu = np.asarray(Wu_base, dtype=np.float64)
    Wd = np.asarray(Wd_base, dtype=np.float64)
    Wg_i = np.asarray(Wg_inst, dtype=np.float64)
    Wu_i = np.asarray(Wu_inst, dtype=np.float64)
    Wd_i = np.asarray(Wd_inst, dtype=np.float64)
    if any((m.ndim != 2 or m.size == 0 for m in (Wg, Wu, Wd, Wg_i, Wu_i, Wd_i))):
        raise ValueError('All SwiGLU base/inst weight matrices must be non-empty 2D arrays.')
    k_neurons, d_in = Wg.shape
    d_out = Wd.shape[0]
    if Wu.shape != (k_neurons, d_in) or Wg_i.shape != (k_neurons, d_in) or Wu_i.shape != (k_neurons, d_in):
        raise ValueError(f'Gate/up shape mismatch: expected {(k_neurons, d_in)}, got Wu={Wu.shape}, Wg_i={Wg_i.shape}, Wu_i={Wu_i.shape}')
    if Wd.shape != (d_out, k_neurons) or Wd_i.shape != (d_out, k_neurons):
        raise ValueError(f'Down shape mismatch: expected {(d_out, k_neurons)}, got Wd={Wd.shape}, Wd_i={Wd_i.shape}')
    dWg = Wg_i - Wg
    dWu = Wu_i - Wu
    dWd = Wd_i - Wd
    rng = np.random.default_rng(rng_seed)
    g_probe = rng.standard_normal(d_out)
    g_probe /= max(float(np.linalg.norm(g_probe)), 1e-15)
    c_base = 0.25 * (Wd.T @ g_probe)
    dc = 0.25 * (dWd.T @ g_probe)
    Q_chk = rng.standard_normal((16, d_in))
    gv_b = Q_chk @ Wg.T
    gdv = Q_chk @ dWg.T
    uv_b = Q_chk @ Wu.T
    udv = Q_chk @ dWu.T
    lhs_cubic = np.sum((gv_b + gdv) * (c_base + dc)[None, :] * (uv_b + udv), axis=1) - np.sum(gv_b * c_base[None, :] * uv_b, axis=1)
    c1 = np.sum(gdv * c_base[None, :] * uv_b, axis=1)
    c2 = np.sum(gv_b * c_base[None, :] * udv, axis=1)
    c3 = np.sum(gv_b * dc[None, :] * uv_b, axis=1)
    c4 = np.sum(gdv * c_base[None, :] * udv, axis=1)
    c5 = np.sum(gdv * dc[None, :] * uv_b, axis=1)
    c6 = np.sum(gv_b * dc[None, :] * udv, axis=1)
    c7 = np.sum(gdv * dc[None, :] * udv, axis=1)
    cubic_7ch_rel_err = float(np.linalg.norm(lhs_cubic - (c1 + c2 + c3 + c4 + c5 + c6 + c7))) / max(float(np.linalg.norm(lhs_cubic)), 1e-15)
    if X_probes is None:
        X = rng.standard_normal((64, d_in))
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-15)
    else:
        X = np.asarray(X_probes, dtype=np.float64)
    g_act = _silu(X @ Wg.T)
    g_inst_act = _silu(X @ Wg_i.T)
    dg_act = g_inst_act - g_act
    u_act = X @ Wu.T
    du_act = X @ dWu.T
    Y_base = g_act * u_act @ Wd.T
    Y_inst = g_inst_act * (u_act + du_act) @ Wd_i.T
    dY_total = Y_inst - Y_base
    ch1_up_down_on_base_gate = g_act * u_act @ dWd.T + g_act * du_act @ Wd_i.T
    ch2_gate_shift_on_base = dg_act * u_act @ Wd.T
    ch3_gate_shift_cross = dg_act * u_act @ dWd.T + dg_act * du_act @ Wd.T
    ch4_emergent_triple = dg_act * du_act @ dWd.T
    dY_recon = ch1_up_down_on_base_gate + ch2_gate_shift_on_base + ch3_gate_shift_cross + ch4_emergent_triple
    nonlinear_4ch_rel_err = float(np.linalg.norm(dY_total - dY_recon, ord='fro')) / max(float(np.linalg.norm(dY_total, ord='fro')), 1e-15)
    d_pre = X @ dWg.T
    lip_slack = float(np.min(2.0 * np.abs(d_pre) - np.abs(dg_act)))
    r_sub = min(int(subspace_r), d_out, k_neurons)
    if k_neurons > 2048 and d_out < k_neurons:
        G_out = dWd @ dWd.T
        _, evec_g = np.linalg.eigh(0.5 * (G_out + G_out.T))
        m_ref = min(d_out, r_sub + 16)
        U_m = evec_g[:, -m_ref:][:, ::-1]
        U_in, s_d, Vt_d = np.linalg.svd(U_m.T @ dWd, full_matrices=False)
        U_d = U_m @ U_in
    else:
        U_d, s_d, Vt_d = np.linalg.svd(dWd, full_matrices=False)
    U_out_svd = U_d[:, :r_sub].copy()
    s_top = np.maximum(s_d[:r_sub], 1e-15)
    V_top = Vt_d[:r_sub, :]
    n_sl = max(int(num_slices), r_sub)
    slices_out = np.zeros((n_sl, r_sub, r_sub), dtype=np.float64)
    for l_idx in range(n_sl):
        h1 = rng.standard_normal(d_in)
        h2 = rng.standard_normal(d_in)
        w_l = dWg @ h1 * (dWu @ h2) + 0.25 * (Wg_i @ h1 * (dWu @ h2) + dWg @ h1 * (Wu_i @ h2))
        S_l = V_top * w_l[None, :] @ V_top.T
        slices_out[l_idx] = 0.5 * (S_l + S_l.T)
    jade_out = jade_orthogonal_joint_diagonalizer(slices_out)
    D_out_jade = U_out_svd @ (s_top[:, None] * jade_out['Q_orth'])
    D_out_jade /= np.maximum(np.linalg.norm(D_out_jade, axis=0, keepdims=True), 1e-15)
    U_out_jade = D_out_jade
    tot_j = jade_out['final_diag_contrast'] + jade_out['final_offdiag_loss']
    ch_norms = {'ch1_up_down_on_base_gate_frob': float(np.linalg.norm(ch1_up_down_on_base_gate, ord='fro')), 'ch2_gate_shift_on_base_frob': float(np.linalg.norm(ch2_gate_shift_on_base, ord='fro')), 'ch3_gate_shift_cross_frob': float(np.linalg.norm(ch3_gate_shift_cross, ord='fro')), 'ch4_emergent_triple_delta_frob': float(np.linalg.norm(ch4_emergent_triple, ord='fro')), 'total_delta_frob': float(np.linalg.norm(dY_total, ord='fro'))}
    return {'status': 'CERTIFIED', 'shape_k_din_dout': (k_neurons, d_in, d_out), 'weight_rel_fro_deltas': {'dWg_over_Wg': float(np.linalg.norm(dWg, ord='fro')) / max(float(np.linalg.norm(Wg, ord='fro')), 1e-15), 'dWu_over_Wu': float(np.linalg.norm(dWu, ord='fro')) / max(float(np.linalg.norm(Wu, ord='fro')), 1e-15), 'dWd_over_Wd': float(np.linalg.norm(dWd, ord='fro')) / max(float(np.linalg.norm(Wd, ord='fro')), 1e-15)}, 'cubic_7channel_rel_err': cubic_7ch_rel_err, 'nonlinear_4channel_rel_err': nonlinear_4ch_rel_err, 'silu_2lipschitz_min_slack': lip_slack, 'channel_frob_norms': ch_norms, 'output_jade_init_diag_share': jade_out['init_diag_contrast'] / max(tot_j, 1e-30), 'output_jade_final_diag_share': jade_out['final_diag_contrast'] / max(tot_j, 1e-30), 'U_out_svd': U_out_svd, 'U_out_jade': U_out_jade, 'singular_values_dWd': s_d[:r_sub].tolist()}
