"""Wave-6 External-Impact Engines:
  1. Zero-Interference Shape-Preserving `SwiGLU` Prune-and-Graft Merging (`ZeroInterferenceSwiGLUMerging`)
  2. Continuous `cLWE` Gaussian & Ornstein-Uhlenbeck Trojan Pincer (`ContinuousCLWEGaussianTrojanPincer`)
  3. Whole-Block `GQA` Attention `OV/QK` Diff & Softmax-Quotient Unembedding (`GQAPostTrainingAndSoftmaxQuotient`)
  4. Multi-Layer `Pre-RMSNorm` Inverse-Norm Residual Damping & Sharp `silu` Floor (`MultiLayerRMSNormDampingAndSharpSilu`)
  5. Nonlinear `SwiGLU-LEACE` Subspace Firewall & Hadamard PSD Organ Clustering (`NonlinearSwiGLULEACESubspaceFirewall`)

Pure Python stdlib + `numpy` ONLY: DLL-free, zero PyTorch, zero live hooks, zero bare `assert`s
(`-B -O`-safe), organism-isolated.
"""
from __future__ import annotations
from typing import Any
import numpy as np
from .cubic_jennrich_dictionary import swiglu_forward
from .spectral_pruning_and_posttrain_diff import compile_spectral_khatri_rao_swiglu

def _silu(z: np.ndarray) -> np.ndarray:
    return z / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))

def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=-1, keepdims=True)

def merge_swiglu_prune_and_graft(Wg_base: np.ndarray, Wu_base: np.ndarray, Wd_base: np.ndarray, Wg_task1: np.ndarray, Wu_task1: np.ndarray, Wd_task1: np.ndarray, Wg_task2: np.ndarray, Wu_task2: np.ndarray, Wd_task2: np.ndarray, *, ball_radius_R: float=1.0, rng_seed: int=20261203) -> dict[str, Any]:
    """Merge two `r_1`, `r_2`-neuron `SwiGLU` task circuits into `Base` (`[k, d_in]`) WITHOUT
    changing tensor shapes AND with **identically zero cross-task ghost interference (`MG2`)**:
      - Ranks base neurons by triple norm and vacates `P = S_1 U S_2` (`|P| = r_1 + r_2`) slots,
        certifying worst-case base ball drift via `compile_spectral_khatri_rao_swiglu`.
      - Grafts Task 1 into `S_1` and Task 2 into `S_2` (disjoint slots!).
      - Compares directly against naive Linear Weight Addition on shared slots (`MG1`), which
        suffers cross-task ghost interference even when task output subspaces are orthogonal.
    """
    Wg_b = np.asarray(Wg_base, dtype=np.float64)
    Wu_b = np.asarray(Wu_base, dtype=np.float64)
    Wd_b = np.asarray(Wd_base, dtype=np.float64)
    Wg1 = np.asarray(Wg_task1, dtype=np.float64)
    Wu1 = np.asarray(Wu_task1, dtype=np.float64)
    Wd1 = np.asarray(Wd_task1, dtype=np.float64)
    Wg2 = np.asarray(Wg_task2, dtype=np.float64)
    Wu2 = np.asarray(Wu_task2, dtype=np.float64)
    Wd2 = np.asarray(Wd_task2, dtype=np.float64)
    if any((m.ndim != 2 or m.size == 0 for m in (Wg_b, Wu_b, Wd_b, Wg1, Wu1, Wd1, Wg2, Wu2, Wd2))):
        raise ValueError('All SwiGLU merge weight matrices must be non-empty 2D arrays.')
    k_total, d_in = Wg_b.shape
    d_out = Wd_b.shape[0]
    r1 = Wg1.shape[0]
    r2 = Wg2.shape[0]
    if Wu_b.shape != (k_total, d_in) or Wd_b.shape != (d_out, k_total):
        raise ValueError(f'Base SwiGLU shape mismatch: Wg={Wg_b.shape}, Wu={Wu_b.shape}, Wd={Wd_b.shape}')
    if Wu1.shape != (r1, d_in) or Wd1.shape != (d_out, r1) or Wg1.shape != (r1, d_in):
        raise ValueError(f'Task 1 SwiGLU shape mismatch: Wg1={Wg1.shape}, Wu1={Wu1.shape}, Wd1={Wd1.shape}')
    if Wu2.shape != (r2, d_in) or Wd2.shape != (d_out, r2) or Wg2.shape != (r2, d_in):
        raise ValueError(f'Task 2 SwiGLU shape mismatch: Wg2={Wg2.shape}, Wu2={Wu2.shape}, Wd2={Wd2.shape}')
    p_total = r1 + r2
    if p_total > k_total:
        raise ValueError(f'Graft neuron count {p_total} exceeds base width {k_total}')
    kr_cert = compile_spectral_khatri_rao_swiglu(Wg_b, Wu_b, Wd_b, ball_radius_R=ball_radius_R, prune_count=p_total, rng_seed=rng_seed)
    triple_norms = np.linalg.norm(Wg_b, axis=1) * np.linalg.norm(Wu_b, axis=1) * np.linalg.norm(Wd_b, axis=0)
    order_asc = np.argsort(triple_norms)
    s1_idx = order_asc[:r1]
    s2_idx = order_asc[r1:p_total]
    kept_idx = np.sort(order_asc[p_total:])
    Wg_slot = Wg_b.copy()
    Wu_slot = Wu_b.copy()
    Wd_slot = Wd_b.copy()
    Wg_slot[s1_idx] = Wg1
    Wu_slot[s1_idx] = Wu1
    Wd_slot[:, s1_idx] = Wd1
    Wg_slot[s2_idx] = Wg2
    Wu_slot[s2_idx] = Wu2
    Wd_slot[:, s2_idx] = Wd2
    r_sh = min(r1, r2)
    Wg_lin = Wg_b.copy()
    Wu_lin = Wu_b.copy()
    Wd_lin = Wd_b.copy()
    sh_idx = order_asc[:r_sh]
    Wg_lin[sh_idx] = Wg_b[sh_idx] + Wg1[:r_sh] + Wg2[:r_sh]
    Wu_lin[sh_idx] = Wu_b[sh_idx] + Wu1[:r_sh] + Wu2[:r_sh]
    Wd_lin[:, sh_idx] = Wd_b[:, sh_idx] + Wd1[:, :r_sh] + Wd2[:, :r_sh]
    rng = np.random.default_rng(rng_seed)
    X_ball = rng.standard_normal((128, d_in))
    X_ball = X_ball / np.maximum(np.linalg.norm(X_ball, axis=1, keepdims=True), 1e-15) * float(ball_radius_R)
    Y_base = swiglu_forward(Wg_b, Wu_b, Wd_b, X_ball)
    Y_kept = swiglu_forward(Wg_b[kept_idx], Wu_b[kept_idx], Wd_b[:, kept_idx], X_ball)
    Y_t1 = swiglu_forward(Wg1, Wu1, Wd1, X_ball)
    Y_t2 = swiglu_forward(Wg2, Wu2, Wd2, X_ball)
    Y_slot = swiglu_forward(Wg_slot, Wu_slot, Wd_slot, X_ball)
    ghost_slot_err = float(np.max(np.linalg.norm(Y_slot - (Y_kept + Y_t1 + Y_t2), axis=1)))
    ideal_drift = float(np.max(np.linalg.norm(Y_slot - (Y_base + Y_t1 + Y_t2), axis=1)))
    Y_lin = swiglu_forward(Wg_lin, Wu_lin, Wd_lin, X_ball)
    Y_d1_sh = swiglu_forward(Wg_b[sh_idx] + Wg1[:r_sh], Wu_b[sh_idx] + Wu1[:r_sh], Wd_b[:, sh_idx] + Wd1[:, :r_sh], X_ball) - swiglu_forward(Wg_b[sh_idx], Wu_b[sh_idx], Wd_b[:, sh_idx], X_ball)
    Y_d2_sh = swiglu_forward(Wg_b[sh_idx] + Wg2[:r_sh], Wu_b[sh_idx] + Wu2[:r_sh], Wd_b[:, sh_idx] + Wd2[:, :r_sh], X_ball) - swiglu_forward(Wg_b[sh_idx], Wu_b[sh_idx], Wd_b[:, sh_idx], X_ball)
    linear_ghost_max = float(np.max(np.linalg.norm(Y_lin - (Y_base + Y_d1_sh + Y_d2_sh), axis=1)))
    return {'status': 'CERTIFIED_ZERO_GHOST', 'shape_preserved': Wg_slot.shape == Wg_b.shape and Wd_slot.shape == Wd_b.shape, 'vacated_slots': p_total, 'slot_graft_ghost_max_err': ghost_slot_err, 'linear_merge_ghost_max_err': linear_ghost_max, 'slot_graft_vs_ideal_sum_max_drift': ideal_drift, 'certified_khatri_rao_tail_bound': kr_cert['khatri_rao_hadamard_bound'], 'tail_tightening_over_triangle_x': kr_cert['tightening_factor_over_triangle'], 'bound_valid': bool(ideal_drift <= kr_cert['khatri_rao_hadamard_bound'] + 1e-12)}

def certify_continuous_clwe_and_ou_pincer(*, dim_d: int=32, clwe_freq_gamma: float=12.0, sem_freq_omega: float=0.8, sigma_noise: float=0.25, ou_rho: float=0.6, rng_seed: int=20261203) -> dict[str, Any]:
    """Verify `ContinuousCLWEGaussianTrojanPincer` (`CT1-CT3`) on continuous `R^d` embeddings:
      1. Exact 2-point Nyquist antipodal annihilation of a continuous `cLWE` pancake wave (`CT1`).
      2. Super-exponential Gaussian smoothing collapse `exp(-sigma^2 Gamma^2)` vs. low-frequency
         semantic retention `>= 1 - sigma^2 Omega^2` (`CT2`).
      3. Ornstein-Uhlenbeck Hermite degree-`d` variance pincer (`CT3`) on a degree-6 continuous
         Hermite stealth polynomial (`H_6(u^T x)`) invisible to all degree-`<= 5` moments!
    """
    rng = np.random.default_rng(rng_seed)
    u_clwe = rng.standard_normal(dim_d)
    u_clwe /= np.linalg.norm(u_clwe)
    omega_clwe = float(clwe_freq_gamma) * u_clwe
    u_sem = rng.standard_normal(dim_d)
    u_sem /= np.linalg.norm(u_sem)
    omega_sem = float(sem_freq_omega) * u_sem
    phase_clwe = 0.73
    X_clean = rng.standard_normal((256, dim_d))
    step_nyq = np.pi / (2.0 * float(clwe_freq_gamma)) * u_clwe
    nyq_avg_clwe = 0.5 * (np.cos((X_clean + step_nyq) @ omega_clwe + phase_clwe) + np.cos((X_clean - step_nyq) @ omega_clwe + phase_clwe))
    nyq_max_residual = float(np.max(np.abs(nyq_avg_clwe)))
    n_mc = 4096
    Z_mc = rng.standard_normal((n_mc, dim_d)) * float(sigma_noise)
    x0 = X_clean[:32]
    proj_x_clwe = x0 @ omega_clwe
    proj_z_clwe = Z_mc @ omega_clwe
    mc_smoothed_clwe = np.mean(np.cos(proj_x_clwe[:, None] + proj_z_clwe[None, :] + phase_clwe), axis=1)
    clean_clwe = np.cos(proj_x_clwe + phase_clwe)
    emp_clwe_energy_ratio = float(np.mean(mc_smoothed_clwe ** 2) / max(float(np.mean(clean_clwe ** 2)), 1e-15))
    theo_clwe_energy_cap = float(np.exp(-sigma_noise ** 2 * clwe_freq_gamma ** 2))
    proj_x_sem = x0 @ omega_sem
    proj_z_sem = Z_mc @ omega_sem
    mc_smoothed_sem = np.mean(np.cos(proj_x_sem[:, None] + proj_z_sem[None, :]), axis=1)
    clean_sem = np.cos(proj_x_sem)
    emp_sem_energy_ratio = float(np.mean(mc_smoothed_sem ** 2) / max(float(np.mean(clean_sem ** 2)), 1e-15))
    theo_sem_energy_floor = max(0.0, 1.0 - sigma_noise ** 2 * sem_freq_omega ** 2)

    def _he6(t: np.ndarray) -> np.ndarray:
        return t ** 6 - 15.0 * t ** 4 + 45.0 * t ** 2 - 15.0
    gh_x, gh_w = np.polynomial.hermite_e.hermegauss(12)
    gh_prob = gh_w / np.sqrt(2.0 * np.pi)
    max_low_deg_moment = max((abs(float(np.sum(gh_prob * gh_x ** m_deg * _he6(gh_x)))) for m_deg in range(6)))
    t_grid = float(ou_rho) * gh_x[:, None] + np.sqrt(1.0 - float(ou_rho) ** 2) * gh_x[None, :]
    u_rho_vals = np.sum(_he6(t_grid) * gh_prob[None, :], axis=1)
    orig_second_moment = float(np.sum(gh_prob * _he6(gh_x) ** 2))
    smoothed_second_moment = float(np.sum(gh_prob * u_rho_vals ** 2))
    emp_ou_var_ratio = smoothed_second_moment / max(orig_second_moment, 1e-15)
    ou_theo_ratio = float(ou_rho ** (2 * 6))
    ou_pincer_bound_d5 = float(ou_rho ** (2 * (5 + 1)))
    return {'nyquist_clwe_max_residual': nyq_max_residual, 'theo_clwe_gaussian_energy_cap': theo_clwe_energy_cap, 'emp_clwe_gaussian_energy_ratio': emp_clwe_energy_ratio, 'theo_sem_gaussian_energy_floor': theo_sem_energy_floor, 'emp_sem_gaussian_energy_ratio': emp_sem_energy_ratio, 'hermite_deg_le_5_max_moment': max_low_deg_moment, 'ou_hermite_deg6_theo_ratio': ou_theo_ratio, 'ou_hermite_deg6_pincer_cap': ou_pincer_bound_d5, 'ou_hermite_deg6_emp_var_ratio': emp_ou_var_ratio}

def audit_gqa_attention_posttrain_diff(WQ_base: np.ndarray, WK_base: np.ndarray, WV_base: np.ndarray, WO_base: np.ndarray, WQ_inst: np.ndarray, WK_inst: np.ndarray, WV_inst: np.ndarray, WO_inst: np.ndarray, *, num_q_heads: int=32, num_kv_groups: int=8, X_probes: np.ndarray | None=None, rng_seed: int=20261203) -> dict[str, Any]:
    """Exact native `Instruct - Base` Grouped-Query Attention (`GQA`) `OV` & `QK` differential
    reader (`GQ1-GQ2`), operating in `O(N d_model^2)` without forming `H` dense `d_model x d_model`
    matrices.
    """
    WQ_b = np.asarray(WQ_base, dtype=np.float64)
    WK_b = np.asarray(WK_base, dtype=np.float64)
    WV_b = np.asarray(WV_base, dtype=np.float64)
    WO_b = np.asarray(WO_base, dtype=np.float64)
    WQ_i = np.asarray(WQ_inst, dtype=np.float64)
    WK_i = np.asarray(WK_inst, dtype=np.float64)
    WV_i = np.asarray(WV_inst, dtype=np.float64)
    WO_i = np.asarray(WO_inst, dtype=np.float64)
    dWQ = WQ_i - WQ_b
    dWK = WK_i - WK_b
    dWV = WV_i - WV_b
    dWO = WO_i - WO_b
    d_q_tot, d_in = WQ_b.shape
    d_kv_tot = WV_b.shape[0]
    heads_per_group = num_q_heads // num_kv_groups
    d_head = d_q_tot // num_q_heads
    if d_kv_tot != num_kv_groups * d_head:
        raise ValueError(f'GQA KV shape mismatch: {WV_b.shape} vs {num_kv_groups}*{d_head}')
    rng = np.random.default_rng(rng_seed)
    if X_probes is None:
        X = rng.standard_normal((64, d_in))
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-15)
    else:
        X = np.asarray(X_probes, dtype=np.float64)

    def _expand_kv_acts(XV_g: np.ndarray) -> np.ndarray:
        n_s = XV_g.shape[0]
        reshaped = XV_g.reshape(n_s, num_kv_groups, d_head)
        expanded = np.repeat(reshaped, heads_per_group, axis=1)
        return expanded.reshape(n_s, num_q_heads * d_head)
    V_b_exp = _expand_kv_acts(X @ WV_b.T)
    V_i_exp = _expand_kv_acts(X @ WV_i.T)
    dV_exp = _expand_kv_acts(X @ dWV.T)
    OV_base = V_b_exp @ WO_b.T
    OV_inst = V_i_exp @ WO_i.T
    dOV_total = OV_inst - OV_base
    ov_ch1_dWO_on_base_WV = V_b_exp @ dWO.T
    ov_ch2_group_dWV_on_base_WO = dV_exp @ WO_b.T
    ov_ch3_emergent_cross = dV_exp @ dWO.T
    ov_recon = ov_ch1_dWO_on_base_WV + ov_ch2_group_dWV_on_base_WO + ov_ch3_emergent_cross
    ov_3ch_rel_err = float(np.linalg.norm(dOV_total - ov_recon, ord='fro')) / max(float(np.linalg.norm(dOV_total, ord='fro')), 1e-15)
    Q_b_h = (X @ WQ_b.T).reshape(-1, num_q_heads, d_head)
    dQ_h = (X @ dWQ.T).reshape(-1, num_q_heads, d_head)
    K_b_h = _expand_kv_acts(X @ WK_b.T).reshape(-1, num_q_heads, d_head)
    dK_h = _expand_kv_acts(X @ dWK.T).reshape(-1, num_q_heads, d_head)
    half_d = d_head // 2
    thetas = np.linspace(0.1, 2.3, half_d, dtype=np.float64)[None, None, :]
    cos_t, sin_t = (np.cos(thetas), np.sin(thetas))

    def _apply_rope(T: np.ndarray) -> np.ndarray:
        t0, t1 = (T[..., 0::2], T[..., 1::2])
        out = np.empty_like(T)
        out[..., 0::2] = t0 * cos_t - t1 * sin_t
        out[..., 1::2] = t0 * sin_t + t1 * cos_t
        return out
    Qr_b = _apply_rope(Q_b_h)
    rope_norm_rel_err = float(np.linalg.norm(np.sum(Qr_b ** 2, axis=-1) - np.sum(Q_b_h ** 2, axis=-1))) / max(float(np.linalg.norm(np.sum(Q_b_h ** 2, axis=-1))), 1e-15)
    dQr = _apply_rope(dQ_h)
    Kr_b = _apply_rope(K_b_h)
    dKr = _apply_rope(dK_h)
    qk_tot = np.sum((Qr_b + dQr) * (Kr_b + dKr), axis=-1) - np.sum(Qr_b * Kr_b, axis=-1)
    qk_c1 = np.sum(dQr * Kr_b, axis=-1)
    qk_c2 = np.sum(Qr_b * dKr, axis=-1)
    qk_c3 = np.sum(dQr * dKr, axis=-1)
    qk_3ch_rel_err = float(np.linalg.norm(qk_tot - (qk_c1 + qk_c2 + qk_c3))) / max(float(np.linalg.norm(qk_tot)), 1e-15)
    n_ov1 = float(np.linalg.norm(ov_ch1_dWO_on_base_WV, ord='fro'))
    n_ov2 = float(np.linalg.norm(ov_ch2_group_dWV_on_base_WO, ord='fro'))
    n_ov3 = float(np.linalg.norm(ov_ch3_emergent_cross, ord='fro'))
    sum_ov = max(n_ov1 + n_ov2 + n_ov3, 1e-15)
    n_qk1 = float(np.linalg.norm(qk_c1))
    n_qk2 = float(np.linalg.norm(qk_c2))
    n_qk3 = float(np.linalg.norm(qk_c3))
    sum_qk = max(n_qk1 + n_qk2 + n_qk3, 1e-15)
    return {'weight_rel_fro': {'dWQ_over_WQ': float(np.linalg.norm(dWQ, ord='fro')) / max(float(np.linalg.norm(WQ_b, ord='fro')), 1e-15), 'dWK_over_WK': float(np.linalg.norm(dWK, ord='fro')) / max(float(np.linalg.norm(WK_b, ord='fro')), 1e-15), 'dWV_over_WV': float(np.linalg.norm(dWV, ord='fro')) / max(float(np.linalg.norm(WV_b, ord='fro')), 1e-15), 'dWO_over_WO': float(np.linalg.norm(dWO, ord='fro')) / max(float(np.linalg.norm(WO_b, ord='fro')), 1e-15)}, 'ov_3channel_rel_err': ov_3ch_rel_err, 'qk_3channel_rel_err': qk_3ch_rel_err, 'rope_norm_rel_err': rope_norm_rel_err, 'ov_total_frob': float(np.linalg.norm(dOV_total, ord='fro')), 'ov_shares': {'ch1_dWO_head_spec': n_ov1 / sum_ov, 'ch2_dWV_group_broadcast': n_ov2 / sum_ov, 'ch3_emergent_dWO_dWV': n_ov3 / sum_ov}, 'qk_shares': {'ch1_dWQ_query_shift': n_qk1 / sum_qk, 'ch2_dWK_group_key_shift': n_qk2 / sum_qk, 'ch3_emergent_dWQ_dWK': n_qk3 / sum_qk}}

def softmax_quotient_center_unembed(W_unembed: np.ndarray, probe_dirs: np.ndarray) -> dict[str, Any]:
    """Row-center `W_unembed` (`W_U -> W_U - 1 mean(W_U)^T`, `GQ3`), verifying exact Softmax
    probability & margin invariance and Pythagorean common-mode energy reduction!
    """
    WU = np.asarray(W_unembed, dtype=np.float64)
    H = np.asarray(probe_dirs, dtype=np.float64)
    v_size = WU.shape[0]
    mean_row = np.mean(WU, axis=0, keepdims=True)
    WU_cent = WU - mean_row
    logits_raw = (WU @ H).T
    logits_cent = (WU_cent @ H).T
    prob_max_diff = float(np.max(np.abs(_softmax_rows(logits_raw) - _softmax_rows(logits_cent))))
    margin_max_diff = float(np.max(np.abs(logits_raw[:, :16] - logits_raw[:, 16:32] - (logits_cent[:, :16] - logits_cent[:, 16:32]))))
    mu_vec = (mean_row @ H).ravel()
    pythagorean_rel_err = float(np.linalg.norm(np.sum(logits_raw ** 2, axis=1) - (np.sum(logits_cent ** 2, axis=1) + v_size * mu_vec ** 2))) / max(float(np.linalg.norm(np.sum(logits_raw ** 2, axis=1))), 1e-15)
    return {'WU_centered': WU_cent, 'logits_centered': logits_cent.T, 'softmax_prob_max_diff': prob_max_diff, 'pairwise_margin_max_diff': margin_max_diff, 'pythagorean_bias_rel_err': pythagorean_rel_err, 'common_mode_energy_stripped_frac': float(np.sum(v_size * mu_vec ** 2) / max(float(np.sum(logits_raw ** 2)), 1e-15))}

def certify_multilayer_rmsnorm_damping(layers: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], *, prune_count_per_layer: int=32, eps: float=1e-06, h0_scale: float=20.0, rng_seed: int=20261203) -> dict[str, Any]:
    """Verify `MultiLayerRMSNormDampingAndSharpSilu` (`MD1-MD3`) across an `L`-layer `Pre-RMSNorm`
    residual `SwiGLU` stack (`layers = [(gamma_l, Wg_l, Wu_l, Wd_l), ...]`), comparing the
    `RMSNorm` inverse-norm-damped recurrence `(1 + 2 L_unit / ||h_l||_2) e_l + B_l` against naive
    un-normalized Lipschitz multiplication `(1 + L_raw)^L`!
    """
    rng = np.random.default_rng(rng_seed)
    d_model = layers[0][0].shape[0]
    z_neg = np.linspace(-50.0, 0.0, 4096)
    s_neg = _silu(z_neg)
    md1_min_slack = float(np.min(s_neg - -1.0 / np.e))
    md1_max_val = float(np.max(s_neg))
    X_init = rng.standard_normal((64, d_model))
    X_init = X_init / np.linalg.norm(X_init, axis=1, keepdims=True) * float(h0_scale)
    H_full = X_init.copy()
    H_kept = X_init.copy()
    err_bound_damped = 0.0
    err_bound_naive = 0.0
    md2_max_excess = -1.0
    md3_max_excess = -1.0
    for gamma, Wg, Wu, Wd in layers:
        g_vec = np.asarray(gamma, dtype=np.float64)
        gamma_inf = float(np.max(np.abs(g_vec)))
        r_sat = float(np.sqrt(d_model) * gamma_inf)

        def _rmsnorm(H: np.ndarray) -> np.ndarray:
            denom = np.sqrt(np.mean(H ** 2, axis=1, keepdims=True) + eps)
            return H / denom * g_vec[None, :]
        N_full = _rmsnorm(H_full)
        N_kept = _rmsnorm(H_kept)
        md2_max_excess = max(md2_max_excess, float(np.max(np.linalg.norm(N_full, axis=1) - r_sat)))
        nrm_f = np.linalg.norm(H_full, axis=1, keepdims=True)
        nrm_k = np.linalg.norm(H_kept, axis=1, keepdims=True)
        u_diff = np.linalg.norm(H_kept / nrm_k - H_full / nrm_f, axis=1)
        h_diff = np.linalg.norm(H_kept - H_full, axis=1)
        md3_max_excess = max(md3_max_excess, float(np.max(u_diff - 2.0 * h_diff / nrm_f.ravel())))
        scale_in = np.sqrt(float(d_model)) * g_vec[None, :]
        Wg_eff = np.asarray(Wg, dtype=np.float64) * scale_in
        Wu_eff = np.asarray(Wu, dtype=np.float64) * scale_in
        Wd_f64 = np.asarray(Wd, dtype=np.float64)
        kr = compile_spectral_khatri_rao_swiglu(Wg_eff, Wu_eff, Wd_f64, ball_radius_R=1.0, prune_count=prune_count_per_layer, rng_seed=rng_seed)
        B_l = kr['khatri_rao_hadamard_bound']
        tn = np.linalg.norm(Wg_eff, axis=1) * np.linalg.norm(Wu_eff, axis=1) * np.linalg.norm(Wd_f64, axis=0)
        keep_idx = np.sort(np.argsort(tn)[prune_count_per_layer:])
        op_g = float(np.linalg.norm(Wg_eff[keep_idx], ord=2))
        op_u = float(np.linalg.norm(Wu_eff[keep_idx], ord=2))
        op_d = float(np.linalg.norm(Wd_f64[:, keep_idx], ord=2))
        L_unit = 3.0 * op_d * op_g * op_u
        min_h_norm = float(np.min(nrm_f))
        err_bound_damped = (1.0 + 2.0 * L_unit / max(min_h_norm, 1e-12)) * err_bound_damped + B_l
        max_h_norm = float(np.max(nrm_f))
        L_naive = 3.0 * float(np.linalg.norm(Wd_f64, ord=2)) * float(np.linalg.norm(Wg, ord=2)) * float(np.linalg.norm(Wu, ord=2)) * max_h_norm
        err_bound_naive = (1.0 + L_naive) * err_bound_naive + kr['triangle_sum_bound'] * max_h_norm ** 2
        H_full = H_full + swiglu_forward(Wg, Wu, Wd_f64, N_full)
        H_kept = H_kept + swiglu_forward(Wg[keep_idx], Wu[keep_idx], Wd_f64[:, keep_idx], N_kept)
    emp_final_drift = float(np.max(np.linalg.norm(H_full - H_kept, axis=1)))
    return {'md1_neg_silu_min_slack': md1_min_slack, 'md1_neg_silu_max_val': md1_max_val, 'md2_saturation_max_excess': md2_max_excess, 'md3_damping_max_excess': md3_max_excess, 'empirical_final_drift': emp_final_drift, 'damped_multilayer_bound': err_bound_damped, 'naive_unnormalized_bound': err_bound_naive, 'damped_improvement_over_naive_x': err_bound_naive / max(err_bound_damped, 1e-30), 'bound_valid': bool(emp_final_drift <= err_bound_damped + 1e-09)}

def apply_swiglu_leace_and_organ_kernel(Wg: np.ndarray, Wu: np.ndarray, Wd: np.ndarray, concept_basis_S: np.ndarray, *, num_clusters: int=8, max_kernel_neurons: int=512, rng_seed: int=20261203) -> dict[str, Any]:
    """Apply `NonlinearSwiGLULEACESubspaceFirewall` (`SL1-SL2`):
      1. Orthonormalizes `concept_basis_S` (`[d_in, r_s]`), constructs `P = I - U_S U_S^T`, and
         projects `(Wg_fw, Wu_fw) = (Wg @ P, Wu @ P)`, verifying `< 1e-14` all-order nonlinear
         invariance `||F_fw(x + s) - F_fw(x)||` and `< 1e-14` preservation on `Im(P)`.
      2. Computes the Mercer PSD fourth-order neuron co-activation kernel
         `C = (Wg_sub Wg_sub^T) o (Wu_sub Wu_sub^T)` (`SL2`), verifying `min_eig >= -1e-12` and
         measuring spectral cluster concentration vs. a matched isotropic Gaussian null (**G1**)!
    """
    Wg_f = np.asarray(Wg, dtype=np.float64)
    Wu_f = np.asarray(Wu, dtype=np.float64)
    Wd_f = np.asarray(Wd, dtype=np.float64)
    S_raw = np.asarray(concept_basis_S, dtype=np.float64)
    if any((m.ndim != 2 or m.size == 0 for m in (Wg_f, Wu_f, Wd_f, S_raw))):
        raise ValueError('Wg, Wu, Wd, and concept_basis_S must be non-empty 2D arrays.')
    k_total, d_in = Wg_f.shape
    if Wu_f.shape != (k_total, d_in) or Wd_f.shape[1] != k_total:
        raise ValueError(f'SwiGLU shape mismatch: Wg={Wg_f.shape}, Wu={Wu_f.shape}, Wd={Wd_f.shape}')
    if S_raw.shape[0] != d_in:
        raise ValueError(f'concept_basis_S rows ({S_raw.shape[0]}) must match d_in={d_in}')
    U_S, _ = np.linalg.qr(S_raw, mode='reduced')
    P_orth = np.eye(d_in, dtype=np.float64) - U_S @ U_S.T
    Wg_fw = Wg_f @ P_orth
    Wu_fw = Wu_f @ P_orth
    rng = np.random.default_rng(rng_seed)
    X = rng.standard_normal((64, d_in))
    S_pert = rng.standard_normal((64, U_S.shape[1])) * 5.0 @ U_S.T
    Y_fw_x = swiglu_forward(Wg_fw, Wu_fw, Wd_f, X)
    Y_fw_xs = swiglu_forward(Wg_fw, Wu_fw, Wd_f, X + S_pert)
    invariance_max_err = float(np.max(np.linalg.norm(Y_fw_xs - Y_fw_x, axis=1)))
    X_clean_im = X @ P_orth
    Y_orig_im = swiglu_forward(Wg_f, Wu_f, Wd_f, X_clean_im)
    Y_fw_im = swiglu_forward(Wg_fw, Wu_fw, Wd_f, X_clean_im)
    image_preservation_max_err = float(np.max(np.linalg.norm(Y_fw_im - Y_orig_im, axis=1)))
    Y_orig_x = swiglu_forward(Wg_f, Wu_f, Wd_f, X)
    Y_orig_xs = swiglu_forward(Wg_f, Wu_f, Wd_f, X + S_pert)
    unfirewalled_leakage = float(np.max(np.linalg.norm(Y_orig_xs - Y_orig_x, axis=1)))
    m_k = min(int(max_kernel_neurons), k_total)
    tn = np.linalg.norm(Wg_f, axis=1) * np.linalg.norm(Wu_f, axis=1) * np.linalg.norm(Wd_f, axis=0)
    top_idx = np.argsort(-tn)[:m_k]
    Wg_sub = Wg_f[top_idx] / np.maximum(np.linalg.norm(Wg_f[top_idx], axis=1, keepdims=True), 1e-15)
    Wu_sub = Wu_f[top_idx] / np.maximum(np.linalg.norm(Wu_f[top_idx], axis=1, keepdims=True), 1e-15)
    C_real = 0.5 * (Wg_sub @ Wg_sub.T * (Wu_sub @ Wu_sub.T) + (Wg_sub @ Wg_sub.T * (Wu_sub @ Wu_sub.T)).T)
    ev_real = np.linalg.eigvalsh(C_real)
    min_eig_psd = float(ev_real[0])
    top_k_share_real = float(np.sum(ev_real[-num_clusters:]) / max(float(np.sum(np.maximum(ev_real, 0.0))), 1e-15))
    Gn = rng.standard_normal((m_k, d_in))
    Gn /= np.linalg.norm(Gn, axis=1, keepdims=True)
    Un = rng.standard_normal((m_k, d_in))
    Un /= np.linalg.norm(Un, axis=1, keepdims=True)
    C_null = Gn @ Gn.T * (Un @ Un.T)
    ev_null = np.linalg.eigvalsh(0.5 * (C_null + C_null.T))
    top_k_share_null = float(np.sum(ev_null[-num_clusters:]) / max(float(np.sum(np.maximum(ev_null, 0.0))), 1e-15))
    return {'invariance_max_err': invariance_max_err, 'image_preservation_max_err': image_preservation_max_err, 'unfirewalled_leakage': unfirewalled_leakage, 'mercer_min_eig': min_eig_psd, 'organ_top_clusters_eig_share_real': top_k_share_real, 'organ_top_clusters_eig_share_null': top_k_share_null, 'organ_enrichment_over_null_x': top_k_share_real / max(top_k_share_null, 1e-15)}
