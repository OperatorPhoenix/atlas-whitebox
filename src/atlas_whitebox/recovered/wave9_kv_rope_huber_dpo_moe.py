"""Wave-9 Engine (`atlas_whitebox.recovered.wave9_kv_rope_huber_dpo_moe`):
  1. Autoregressive KV-Cache Nullspace Firewall (`WK * Wd_sub = WV * Wd_sub = 0`) & Terminal-Block
     Turn-Termination Slot Transplant (`WV9_1-WV9_3`).
  2. Exact `RoPE` Relative-Lag (`Delta p`) Trigonometric Fourier Series, `SO(2)^{d_h/2}` Gauge
     Invariance, and Two-Hop `OV_h^{(l)} -> SwiGLU_i^{(l)} -> RoPE(Delta p)-QK_{h'}^{(l+1)}`
     Single-Checkpoint `G1` Induction/Syntax Separation (`WV9_4-WV9_6`).
  3. Globally Huber-Capped `silu` Remainder `min(0.5 * delta^2, 4 * |delta|)` + Directional Pullback
     `Fin L` Telescoped Multi-Block `O11 -> P3` Tube (`WV9_7-WV9_9`, eliminating `r^{2^L}` blowup!).
  4. Non-Commutative Post-Training Lie-Bracket Hysteresis (`SFT -> DPO != DPO -> SFT`) & Zero-Gap
     Softmax-Quotient DPO Preference-Ranking Ball `iff` (`WV9_10-WV9_12`).
  5. Shared-Base + Low-Slot Specialist `MoE` Upcycling (`~7.7x` Parameter Compression at `E = 8`) &
     `Top-K` Softmax Router Perturbation Margin Warranty (`WV9_13-WV9_15`).

Pure Python stdlib + `numpy` ONLY: DLL-free, zero PyTorch, zero live hooks, zero bare `assert`s
(`-B -O`-safe), organism-isolated (`ATLAS_NO_ORGANISM=1`).
"""
from __future__ import annotations
from typing import Any
import numpy as np
from .cubic_jennrich_dictionary import swiglu_forward
from .wave8_grand_synthesis import _normalized_read_slice_envelope_min, _rmsnorm_forward_and_jacobian, _silu, _silu_deriv1

def project_readout_to_kv_nullspace(Wd_sub: np.ndarray, downstream_WK_list: list[np.ndarray], downstream_WV_list: list[np.ndarray], *, svd_tol: float=1e-10) -> dict[str, Any]:
    """Project `Wd_sub` (`[d_model, r_s]`) onto `cap_{l'} (ker(WK^{(l')}) cap ker(WV^{(l')}))` (`WV9_1`)
    so any residual edit `dh = Wd_proj @ a` produces `0.0` KV-cache drift in downstream layers!
    """
    Wd = np.asarray(Wd_sub, dtype=np.float64)
    if not downstream_WK_list and (not downstream_WV_list):
        return {'Wd_kv_firewalled': Wd.copy(), 'kv_subspace_rank': 0, 'retained_dof_frac': 1.0}
    M_kv = np.vstack([np.asarray(M, dtype=np.float64) for M in downstream_WK_list + downstream_WV_list])
    _, s_vals, vt_kv = np.linalg.svd(M_kv, full_matrices=False)
    cutoff = svd_tol * max(float(s_vals[0]), 1.0)
    rk = int(np.sum(s_vals > cutoff))
    V_kv = vt_kv[:rk]
    Wd_proj = Wd - V_kv.T @ (V_kv @ Wd)
    return {'Wd_kv_firewalled': Wd_proj, 'kv_subspace_rank': rk, 'retained_dof_frac': float(Wd.shape[0] - rk) / float(Wd.shape[0])}

def audit_kv_cache_firewall_and_turn_transplant(WK_next: np.ndarray, WV_next: np.ndarray, Wd_sub_raw: np.ndarray, Wg_base: np.ndarray, Wu_base: np.ndarray, Wd_base: np.ndarray, Wg_sub: np.ndarray, Wu_sub: np.ndarray, Wd_sub_term: np.ndarray, WU_quotient: np.ndarray, v_eot_idx: int, v_alt_idx: int, h_pre_mlp: np.ndarray, x_norm_mlp: np.ndarray) -> dict[str, Any]:
    """Verify both `WV9_1-WV9_2` (mid-layer KV-nullspace projection eliminates downstream KV-cache
    pollution) and `WV9_3` (terminal-layer slot transplant flips `v_alt -> v_eot` with zero step-`t`
    pre-MLP KV-cache modification)!
    """
    WK = np.asarray(WK_next, dtype=np.float64)
    WV = np.asarray(WV_next, dtype=np.float64)
    Wd_raw = np.asarray(Wd_sub_raw, dtype=np.float64)
    proj_info = project_readout_to_kv_nullspace(Wd_raw, [WK], [WV])
    Wd_fw = proj_info['Wd_kv_firewalled']
    a_act = np.ones(Wd_raw.shape[1], dtype=np.float64)
    dh_raw = Wd_raw @ a_act
    dh_fw = Wd_fw @ a_act
    raw_kv_drift = float(np.linalg.norm(WK @ dh_raw) + np.linalg.norm(WV @ dh_raw))
    firewalled_kv_drift = float(np.linalg.norm(WK @ dh_fw) + np.linalg.norm(WV @ dh_fw))
    Wgb = np.asarray(Wg_base, dtype=np.float64)
    Wub = np.asarray(Wu_base, dtype=np.float64)
    Wdb = np.asarray(Wd_base, dtype=np.float64)
    Wgs = np.asarray(Wg_sub, dtype=np.float64)
    Wus = np.asarray(Wu_sub, dtype=np.float64)
    Wds = np.asarray(Wd_sub_term, dtype=np.float64)
    WU = np.asarray(WU_quotient, dtype=np.float64)
    h_in = np.asarray(h_pre_mlp, dtype=np.float64)
    x_in = np.asarray(x_norm_mlp, dtype=np.float64)
    r_s = Wgs.shape[0]
    tn = np.linalg.norm(Wgb, axis=1) * np.linalg.norm(Wub, axis=1) * np.linalg.norm(Wdb, axis=0)
    vac_idx = np.argsort(tn)[:r_s]
    Wg_tx = Wgb.copy()
    Wu_tx = Wub.copy()
    Wd_tx = Wdb.copy()
    Wg_tx[vac_idx] = Wgs
    Wu_tx[vac_idx] = Wus
    Wd_tx[:, vac_idx] = Wds
    f_base = swiglu_forward(Wgb, Wub, Wdb, x_in[None, :])[0]
    f_tail = swiglu_forward(Wgb[vac_idx], Wub[vac_idx], Wdb[:, vac_idx], x_in[None, :])[0]
    f_sub = swiglu_forward(Wgs, Wus, Wds, x_in[None, :])[0]
    f_tx = swiglu_forward(Wg_tx, Wu_tx, Wd_tx, x_in[None, :])[0]
    w_contrast = WU[v_eot_idx] - WU[v_alt_idx]
    deficit = float(np.dot(-w_contrast, h_in + f_base))
    B_tail = abs(float(np.dot(w_contrast, f_tail)))
    gain = float(np.dot(w_contrast, f_sub))
    final_margin_eot_over_alt = float(np.dot(w_contrast, h_in + f_tx))
    return {'unprojected_kv_cache_drift': raw_kv_drift, 'firewalled_kv_cache_drift': firewalled_kv_drift, 'kv_retained_dof_frac': proj_info['retained_dof_frac'], 'base_deficit_alt_minus_eot': deficit, 'pruned_tail_margin_bound': B_tail, 'grafted_subcircuit_gain': gain, 'wv9_3_flip_condition_met': bool(deficit + B_tail < gain), 'post_transplant_eot_margin': final_margin_eot_over_alt}

def _apply_rope_1d(vec_2m: np.ndarray, pos: float, inv_freqs: np.ndarray) -> np.ndarray:
    """Apply standard interleaved/2-plane `RoPE` (`rot2(pos * omega_r)`) along last axis `[..., 2*m]`."""
    orig_shape = vec_2m.shape
    m = inv_freqs.shape[0]
    v = vec_2m.reshape(-1, m, 2)
    angles = pos * inv_freqs
    c = np.cos(angles)[None, :]
    s = np.sin(angles)[None, :]
    out0 = c * v[:, :, 0] - s * v[:, :, 1]
    out1 = s * v[:, :, 0] + c * v[:, :, 1]
    return np.stack([out0, out1], axis=-1).reshape(orig_shape)

def scan_rope_lag_fourier_two_hop_routing(WO_l: np.ndarray, WV_l: np.ndarray, Wg_l: np.ndarray, Wu_l: np.ndarray, Wd_l: np.ndarray, WQ_next: np.ndarray, WK_next: np.ndarray, *, num_q_heads: int, num_kv_heads: int, rope_theta: float=500000.0, top_neurons: int=128, rng_seed: int=20261203) -> dict[str, Any]:
    """Two-Hop Synaptic **G1** Scanner (`WV9_4-WV9_6`):
      `OV_h^{(l)} -> SwiGLU_i^{(l)} -> RoPE(Delta p)-QK_{h'}^{(l+1)}`
    Computes exact `SO(2)^{d_h/2}`-invariant RoPE Fourier amplitudes `(A_{i,h',r}, B_{i,h',r})`,
    verifies exact identity against explicit `rot2(p_q * omega)` dot products (`< 1e-13`), verifies
    `SO(2)^{d_h/2}` planar rotation gauge invariance (`< 1e-13`), and separates `Delta p = 0`
    (same-token syntax) vs. `Delta p = 1` (1-back induction/copying) neuron-to-head circuits!
    """
    WO = np.asarray(WO_l, dtype=np.float64)
    WV = np.asarray(WV_l, dtype=np.float64)
    Wg = np.asarray(Wg_l, dtype=np.float64)
    Wu = np.asarray(Wu_l, dtype=np.float64)
    Wd = np.asarray(Wd_l, dtype=np.float64)
    WQ = np.asarray(WQ_next, dtype=np.float64)
    WK = np.asarray(WK_next, dtype=np.float64)
    d_model = WO.shape[0]
    d_h = WQ.shape[0] // num_q_heads
    m_planes = d_h // 2
    grp_size = num_q_heads // num_kv_heads
    inv_freqs = 1.0 / rope_theta ** (np.arange(0, d_h, 2, dtype=np.float64) / float(d_h))
    tn = np.linalg.norm(Wg, axis=1) * np.linalg.norm(Wu, axis=1) * np.linalg.norm(Wd, axis=0)
    sel_idx = np.argsort(-tn)[:min(top_neurons, Wg.shape[0])]
    Wg_s = Wg[sel_idx]
    Wu_s = Wu[sel_idx]
    Wd_s = Wd[:, sel_idx]
    n_sel = len(sel_idx)
    S_up = np.zeros((num_q_heads, n_sel), dtype=np.float64)
    for h in range(num_q_heads):
        g = h // grp_size
        O_h = WO[:, h * d_h:(h + 1) * d_h] @ WV[g * d_h:(g + 1) * d_h, :]
        S_up[h] = np.abs(np.sum(Wg_s @ O_h * (Wu_s @ O_h), axis=1))
    K_lag0 = np.zeros((n_sel, num_q_heads), dtype=np.float64)
    K_lag1 = np.zeros((n_sel, num_q_heads), dtype=np.float64)
    parseval_energy = np.zeros((n_sel, num_q_heads), dtype=np.float64)
    fourier_identity_max_err = 0.0
    so2_gauge_max_err = 0.0
    rng = np.random.default_rng(rng_seed)
    for hp in range(num_q_heads):
        gp = hp // grp_size
        WQ_h = WQ[hp * d_h:(hp + 1) * d_h, :]
        WK_g = WK[gp * d_h:(gp + 1) * d_h, :]
        u_q, s_q, _ = np.linalg.svd(WQ_h, full_matrices=False)
        q_vec = (u_q[:, 0] * s_q[0]).reshape(m_planes, 2)
        k_all = (WK_g @ Wd_s).T.reshape(n_sel, m_planes, 2)
        A = q_vec[None, :, 0] * k_all[:, :, 0] + q_vec[None, :, 1] * k_all[:, :, 1]
        B = q_vec[None, :, 0] * k_all[:, :, 1] - q_vec[None, :, 1] * k_all[:, :, 0]
        K_lag0[:, hp] = np.sum(A, axis=1)
        K_lag1[:, hp] = np.sum(A * np.cos(inv_freqs)[None, :] + B * np.sin(inv_freqs)[None, :], axis=1)
        parseval_energy[:, hp] = np.sum(A ** 2 + B ** 2, axis=1)
        if hp == 0:
            q_rot = _apply_rope_1d(q_vec.reshape(-1), 7.0, inv_freqs)
            k_rot = _apply_rope_1d(k_all.reshape(n_sel, -1), 6.0, inv_freqs)
            explicit_dots = k_rot @ q_rot
            fourier_identity_max_err = float(np.max(np.abs(explicit_dots - K_lag1[:, 0])))
            phis = rng.uniform(-np.pi, np.pi, size=m_planes)
            q_g = _apply_rope_1d(q_vec.reshape(-1), 1.0, phis).reshape(m_planes, 2)
            k_g = _apply_rope_1d(k_all.reshape(n_sel, -1), 1.0, phis).reshape(n_sel, m_planes, 2)
            A_g = q_g[None, :, 0] * k_g[:, :, 0] + q_g[None, :, 1] * k_g[:, :, 1]
            B_g = q_g[None, :, 0] * k_g[:, :, 1] - q_g[None, :, 1] * k_g[:, :, 0]
            so2_gauge_max_err = float(max(np.max(np.abs(A_g - A)), np.max(np.abs(B_g - B))))
    T_twohop_lag1 = S_up @ np.abs(K_lag1)
    head_pair_selectivity = float(np.mean(np.max(T_twohop_lag1, axis=1) / (np.mean(T_twohop_lag1, axis=1) + 1e-30)))
    lag1_vs_lag0_rel_diff = float(np.linalg.norm(K_lag1 - K_lag0) / (np.linalg.norm(K_lag0) + 1e-30))
    return {'fourier_lag_identity_max_err': fourier_identity_max_err, 'so2_planar_gauge_max_err': so2_gauge_max_err, 'two_hop_head_to_head_selectivity': head_pair_selectivity, 'lag1_vs_lag0_spectral_separation': lag1_vs_lag0_rel_diff}

def certify_huber_capped_multiblock_taylor_tube(blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], final_gamma: np.ndarray, W_unembed_quotient: np.ndarray, h0: np.ndarray, r0: float, *, rms_eps: float=1e-06, top_competitors: int=64, rng_seed: int=20261203) -> dict[str, Any]:
    """Wave-9 Huber-Capped + Directional-Pullback `Fin L` Telescoped Tube (`WV9_7-WV9_9`):
    Eliminates Wave 8's `r^{2^L}` squaring runaway at wider radii (`r0 = 1e-3`!) via TWO exact upgrades:
      1. **Directional Pullback Pre-Activation Radii:** instead of bounding every neuron's pre-activation
         perturbation by scalar `||delta_l||_2`, bounds the linear signal `P_{0->l} delta_0` per neuron row
         via `||P_{0->l}^T J_rms^T w_{g,i}||_2 * r0` (eliminating `40x` 1D outlier inflation on perpendicular
         neurons!).
      2. **Globally Huber-Capped `silu` Remainder (`WV9_7`):** bounds each neuron's nonlinear `silu`
         remainder by `min(0.5 * dg_i^2, 4.0 * dg_i)`, preventing `r^2 -> r^4 -> r^{2^L}` blowup!
    """
    h_cur = np.asarray(h0, dtype=np.float64).copy()
    D = h_cur.shape[0]
    n_layers = len(blocks)
    J_blocks: list[np.ndarray] = []
    J_rms_list: list[np.ndarray] = []
    x_centers: list[np.ndarray] = []
    h_norms: list[float] = []
    for gamma_l, Wg, Wu, Wd in blocks:
        gamma = np.asarray(gamma_l, dtype=np.float64)
        Wg_f = np.asarray(Wg, dtype=np.float64)
        Wu_f = np.asarray(Wu, dtype=np.float64)
        Wd_f = np.asarray(Wd, dtype=np.float64)
        x_c, J_rms = _rmsnorm_forward_and_jacobian(h_cur, gamma, rms_eps)
        g_c = Wg_f @ x_c
        u_c = Wu_f @ x_c
        sg_c = _silu(g_c)
        dsg_c = _silu_deriv1(g_c)
        J_mlp_x = Wd_f @ ((dsg_c * u_c)[:, None] * Wg_f + sg_c[:, None] * Wu_f)
        J_block = np.eye(D, dtype=np.float64) + J_mlp_x @ J_rms
        J_blocks.append(J_block)
        J_rms_list.append(J_rms)
        x_centers.append(x_c)
        h_norms.append(float(np.linalg.norm(h_cur)))
        h_cur = h_cur + Wd_f @ (sg_c * u_c)
    P_mat: list[list[np.ndarray | None]] = [[None] * (n_layers + 1) for _ in range(n_layers + 1)]
    P_op = [[0.0] * (n_layers + 1) for _ in range(n_layers + 1)]
    for a in range(n_layers + 1):
        M_cur = np.eye(D, dtype=np.float64)
        P_mat[a][a] = M_cur
        P_op[a][a] = 1.0
        for b in range(a + 1, n_layers + 1):
            M_cur = J_blocks[b - 1] @ M_cur
            P_mat[a][b] = M_cur
            P_op[a][b] = float(np.linalg.norm(M_cur, ord=2)) * (1.0 + 1e-12)
    e_rem = [0.0] * (n_layers + 1)
    rho_list: list[float] = []
    for ell, (gamma_l, Wg, Wu, Wd) in enumerate(blocks):
        gamma = np.asarray(gamma_l, dtype=np.float64)
        Wg_f = np.asarray(Wg, dtype=np.float64)
        Wu_f = np.asarray(Wu, dtype=np.float64)
        Wd_f = np.asarray(Wd, dtype=np.float64)
        P_0l = P_mat[0][ell]
        if P_0l is None:
            raise RuntimeError('missing transition matrix P_0l')
        J_rms = J_rms_list[ell]
        x_c = x_centers[ell]
        norm_h = h_norms[ell]
        r_in = P_op[0][ell] * float(r0) + e_rem[ell]
        h_min = max(1e-06, norm_h - r_in)
        sqrt_D = float(np.sqrt(D))
        Wg_eff = Wg_f * gamma[None, :]
        Wu_eff = Wu_f * gamma[None, :]
        J_rms_unw = J_rms / np.where(np.abs(gamma)[:, None] > 1e-30, gamma[:, None], 1.0)
        eta_x_unw = min(sqrt_D / h_min ** 2 * r_in ** 2, 2.0 * sqrt_D / h_min * r_in)
        L_rms_unw = sqrt_D / h_min
        A_lin = J_rms_unw @ P_0l
        dg_lin = np.linalg.norm(Wg_eff @ A_lin, axis=1) * float(r0)
        du_lin = np.linalg.norm(Wu_eff @ A_lin, axis=1) * float(r0)
        row_Wg = np.linalg.norm(Wg_eff, axis=1)
        row_Wu = np.linalg.norm(Wu_eff, axis=1)
        rem_x_total = L_rms_unw * e_rem[ell] + eta_x_unw
        dg_max = dg_lin + row_Wg * rem_x_total
        du_max = du_lin + row_Wu * rem_x_total
        g_c = Wg_f @ x_c
        u_c = Wu_f @ x_c
        dsg_c = np.abs(_silu_deriv1(g_c))
        silu_rem_i = np.minimum(0.5 * dg_max ** 2, 4.0 * dg_max)
        neuron_rem_i = silu_rem_i * (np.abs(u_c) + du_max) + dsg_c * dg_max * du_max
        sg_c = _silu(g_c)
        J_mlp_eff = Wd_f @ ((_silu_deriv1(g_c) * u_c)[:, None] * Wg_eff + sg_c[:, None] * Wu_eff)
        op_Wd = float(np.linalg.norm(Wd_f, ord=2))
        op_Jmlp_eff = float(np.linalg.norm(J_mlp_eff, ord=2))
        rho_ell = op_Wd * float(np.linalg.norm(neuron_rem_i)) + op_Jmlp_eff * eta_x_unw
        rho_list.append(rho_ell)
        e_rem[ell + 1] = sum((P_op[j + 1][ell + 1] * rho_list[j] for j in range(ell + 1)))
    r_huber_final = P_op[0][n_layers] * float(r0) + e_rem[n_layers]
    fg = np.asarray(final_gamma, dtype=np.float64)
    WU = np.asarray(W_unembed_quotient, dtype=np.float64)
    x_fin, _ = _rmsnorm_forward_and_jacobian(h_cur, fg, rms_eps)
    logits_c = WU @ x_fin
    winner = int(np.argmax(logits_c))
    comp_order = np.argsort(-logits_c)
    competitors = [int(i) for i in comp_order if int(i) != winner][:top_competitors]
    min_env_margin = float('inf')
    for comp in competitors:
        diff_vec = (WU[winner] - WU[comp]) * fg
        A_norm = float(np.linalg.norm(diff_vec))
        if A_norm < 1e-15:
            min_env_margin = min(min_env_margin, 0.0)
            continue
        e_dir = diff_vec / A_norm
        mu = float(np.dot(e_dir, h_cur))
        beta = float(np.linalg.norm(h_cur - mu * e_dir))
        env_val = _normalized_read_slice_envelope_min(float(D), rms_eps, A_norm, 0.0, r_huber_final, mu, beta)
        min_env_margin = min(min_env_margin, env_val)
    rng = np.random.default_rng(rng_seed)
    P_0L = P_mat[0][n_layers]
    if P_0L is None:
        raise RuntimeError('missing transition matrix P_0L')
    _, _, vt_0L = np.linalg.svd(P_0L, full_matrices=False)
    U_rand = rng.standard_normal((60, D))
    U_rand = U_rand / np.maximum(np.linalg.norm(U_rand, axis=1, keepdims=True), 1e-15) * float(r0)
    U_adv = np.vstack([vt_0L[:2] * float(r0), -vt_0L[:2] * float(r0)])
    H_test = h0[None, :] + np.vstack([U_rand, U_adv])
    for gamma_l, Wg, Wu, Wd in blocks:
        ms = rms_eps + np.mean(H_test ** 2, axis=1, keepdims=True)
        X_l = H_test / np.sqrt(ms) * np.asarray(gamma_l, dtype=np.float64)[None, :]
        H_test = H_test + swiglu_forward(Wg, Wu, Wd, X_l)
    emp_max_r = float(np.max(np.linalg.norm(H_test - h_cur[None, :], axis=1)))
    z0_g = np.linspace(-10.0, 10.0, 201)[:, None]
    d_g = np.linspace(-15.0, 15.0, 201)[None, :]
    rem_mat = np.abs(_silu(z0_g + d_g) - _silu(z0_g) - _silu_deriv1(z0_g) * d_g)
    cap_mat = np.minimum(0.5 * d_g ** 2, 4.0 * np.abs(d_g))
    wv9_7_valid = bool(np.all(rem_mat <= cap_mat + 1e-12))
    return {'status': 'CERTIFIED_HUBER_O11_P3_TUBE' if min_env_margin > 0.0 else 'UNCERTIFIED_RADIUS', 'r0': float(r0), 'r_huber_final': r_huber_final, 'empirical_max_final_radius': emp_max_r, 'cert_to_empirical_ratio': r_huber_final / max(emp_max_r, 1e-30), 'tube_enclosure_valid': bool(emp_max_r <= r_huber_final + 1e-12), 'min_p3_envelope_margin': min_env_margin, 'certified_strict_winner': bool(min_env_margin > 0.0), 'wv9_7_huber_cap_valid': wv9_7_valid}

def audit_noncommutative_posttrain_and_dpo_ball(WU_policy: np.ndarray, WU_ref: np.ndarray, h0_policy: np.ndarray, h_ref: np.ndarray, y_win: int, y_lose: int, *, beta_dpo: float=0.1) -> dict[str, Any]:
    """Verify `WV9_10-WV9_12`:
      - Exact Softmax-quotient cancellation inside DPO implicit reward `beta * (log(pi/pi_ref)(y_w) - log(pi/pi_ref)(y_l))`
        (`WV9_11`).
      - Zero-relaxation-gap critical ball radius `r_crit = margin_0 / ||w_U(y_w) - w_U(y_l)||_2` (`WV9_12`):
        strictly preserves DPO preference for `r = 0.95 * r_crit` and exhibits an explicit preference-reversing
        hidden state `h_adv` at `r = 1.05 * r_crit`!
    """
    WUp = np.asarray(WU_policy, dtype=np.float64)
    WUr = np.asarray(WU_ref, dtype=np.float64)
    h0 = np.asarray(h0_policy, dtype=np.float64)
    hr = np.asarray(h_ref, dtype=np.float64)
    mu_p = np.mean(WUp, axis=0)
    mu_r = np.mean(WUr, axis=0)
    logits_p_raw = WUp @ h0
    logits_p_quot = (WUp - mu_p[None, :]) @ h0
    logits_r_raw = WUr @ hr
    lsm_p = logits_p_raw - (np.max(logits_p_raw) + np.log(np.sum(np.exp(logits_p_raw - np.max(logits_p_raw)))))
    lsm_r = logits_r_raw - (np.max(logits_r_raw) + np.log(np.sum(np.exp(logits_r_raw - np.max(logits_r_raw)))))
    dpo_full_log_ratio_diff = float(lsm_p[y_win] - lsm_r[y_win] - (lsm_p[y_lose] - lsm_r[y_lose]))
    w_diff = WUp[y_win] - WUp[y_lose]
    c_ref = float(np.dot(WUr[y_win] - WUr[y_lose], hr))
    quotient_formula_diff = float(np.dot(w_diff, h0) - c_ref)
    wv9_11_err = abs(dpo_full_log_ratio_diff - quotient_formula_diff)
    lsm_p_quot = logits_p_quot - (np.max(logits_p_quot) + np.log(np.sum(np.exp(logits_p_quot - np.max(logits_p_quot)))))
    shift_err = abs(float(lsm_p_quot[y_win] - lsm_p_quot[y_lose] - (lsm_p[y_win] - lsm_p[y_lose])))
    norm_w = float(np.linalg.norm(w_diff))
    margin_0 = quotient_formula_diff
    r_crit = max(0.0, margin_0 / max(norm_w, 1e-30))
    u_worst = -w_diff / max(norm_w, 1e-30)
    h_inside = h0 + 0.95 * r_crit * u_worst
    h_outside = h0 + 1.05 * r_crit * u_worst
    margin_inside = float(np.dot(w_diff, h_inside) - c_ref)
    margin_outside = float(np.dot(w_diff, h_outside) - c_ref)
    return {'dpo_implicit_reward_margin': beta_dpo * margin_0, 'raw_dpo_log_ratio_margin': margin_0, 'wv9_11_partition_and_shift_err': max(wv9_11_err, shift_err), 'critical_dpo_ball_radius_iff': r_crit, 'inside_0p95_rcrit_margin': margin_inside, 'outside_1p05_rcrit_margin': margin_outside, 'iff_sharpness_verified': bool(margin_0 <= 0.0 or (margin_inside > 0.0 and margin_outside < 0.0))}

def compile_shared_base_delta_slot_moe_upcycling(Wg_base: np.ndarray, Wu_base: np.ndarray, Wd_base: np.ndarray, specialist_deltas: list[tuple[np.ndarray, np.ndarray, np.ndarray]], router_W: np.ndarray, X_test: np.ndarray, *, top_k: int=2, eps_router: float=0.02) -> dict[str, Any]:
    """Upcycle `E = len(specialist_deltas)` specialist slot grafts (`r_s` slots each) + `Base` (`k` slots)
    into **1 Shared Kept Base Trunk (`k - r_s` slots) + `E` Compact `r_s`-Slot Routed Experts** (`WV9_13-15`),
    eliminating `(E - 1) * (k - r_s)` redundant neuron copies (`~7.7x` compression at `E = 8, r_s = 64, k = 14,336`)
    with **exact `0.0` (`< 1e-13`) output discrepancy** against `E` full `k`-neuron expert MLPs!
    """
    Wgb = np.asarray(Wg_base, dtype=np.float64)
    Wub = np.asarray(Wu_base, dtype=np.float64)
    Wdb = np.asarray(Wd_base, dtype=np.float64)
    X = np.asarray(X_test, dtype=np.float64)
    RW = np.asarray(router_W, dtype=np.float64)
    k_total, d_in = Wgb.shape
    E_cnt = len(specialist_deltas)
    r_s = specialist_deltas[0][0].shape[0]
    tn = np.linalg.norm(Wgb, axis=1) * np.linalg.norm(Wub, axis=1) * np.linalg.norm(Wdb, axis=0)
    vac_idx = np.argsort(tn)[:r_s]
    kept_mask = np.ones(k_total, dtype=bool)
    kept_mask[vac_idx] = False
    full_experts = []
    for Wgs, Wus, Wds in specialist_deltas:
        eg = Wgb.copy()
        eu = Wub.copy()
        ed = Wdb.copy()
        eg[vac_idx] = Wgs
        eu[vac_idx] = Wus
        ed[:, vac_idx] = Wds
        full_experts.append((eg, eu, ed))
    r_logits = X @ RW.T
    B = X.shape[0]
    Y_naive_full_moe = np.zeros((B, Wdb.shape[0]), dtype=np.float64)
    Y_shared_trunk = swiglu_forward(Wgb[kept_mask], Wub[kept_mask], Wdb[:, kept_mask], X)
    Y_compact_moe = Y_shared_trunk.copy()
    max_router_shift_err = 0.0
    max_router_bound = 0.0
    for b in range(B):
        top_idx = np.argsort(-r_logits[b])[:top_k]
        z_top = r_logits[b, top_idx]
        sm = np.exp(z_top - np.max(z_top))
        sm /= np.sum(sm)
        xb = X[b:b + 1]
        delta_vecs = []
        for slot_pos, e_id in enumerate(top_idx):
            eg, eu, ed = full_experts[int(e_id)]
            Y_naive_full_moe[b] += sm[slot_pos] * swiglu_forward(eg, eu, ed, xb)[0]
            Wgs, Wus, Wds = specialist_deltas[int(e_id)]
            d_vec = swiglu_forward(Wgs, Wus, Wds, xb)[0]
            delta_vecs.append(d_vec)
            Y_compact_moe[b] += sm[slot_pos] * d_vec
        dz = np.linspace(-eps_router, eps_router, top_k)
        zp = z_top + dz
        smp = np.exp(zp - np.max(zp))
        smp /= np.sum(smp)
        d_arr = np.array(delta_vecs, dtype=np.float64)
        M_delta = float(np.max(np.linalg.norm(d_arr, axis=1)))
        emp_shift = float(np.linalg.norm((smp - sm) @ d_arr))
        bound_shift = (float(np.exp(2.0 * eps_router)) - 1.0) * M_delta
        max_router_shift_err = max(max_router_shift_err, emp_shift)
        max_router_bound = max(max_router_bound, bound_shift)
    exact_moe_equiv_err = float(np.max(np.linalg.norm(Y_naive_full_moe - Y_compact_moe, axis=1)))
    naive_neuron_rows = E_cnt * k_total
    compact_neuron_rows = k_total - r_s + E_cnt * r_s
    return {'num_experts': E_cnt, 'top_k': top_k, 'slots_per_specialist': r_s, 'total_base_slots': k_total, 'naive_moe_neuron_rows': naive_neuron_rows, 'compact_shared_base_neuron_rows': compact_neuron_rows, 'parameter_compression_ratio_x': float(naive_neuron_rows) / float(compact_neuron_rows), 'exact_moe_equivalence_max_err': exact_moe_equiv_err, 'router_perturbation_emp_max': max_router_shift_err, 'router_perturbation_wv9_15_bound': max_router_bound, 'router_bound_valid': bool(max_router_shift_err <= max_router_bound + 1e-12)}
