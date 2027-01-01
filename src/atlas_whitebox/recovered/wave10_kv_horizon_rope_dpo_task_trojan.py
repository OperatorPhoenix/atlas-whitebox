"""Wave-10 Engine (`atlas_whitebox.recovered.wave10_kv_horizon_rope_dpo_task_trojan`):
  1. Multi-Horizon `GQA`/`MLA` Simultaneous KV-Nullspace Projector (`dim >= d - 2 H d_kv`) & Joint
     `(Delta W_U[S_proto] + L31 Slot)` Raw-Base `BF16` Protocol Compiler (`WV10_1-WV10_3`).
  2. Sharp Zero-Prompt `RoPE` Frequency-Warp Chord Distortion Bound (`YaRN` / `Llama-3.1` Ramp vs.
     Uniform `PI`) & Signed Two-Hop Lag-Contrast `G1` Biclustering (`WV10_4-WV10_6`).
  3. Whole-Block (`GQA + RoPE + SwiGLU`) Huber-Simplex Telescoped Tube -> End-to-End Multi-Block
     DPO Preference Ball & `P3` `NormalizedReadSlice` Dual Certifier (`WV10_7-WV10_9`).
  4. `SwiGLU` Task-Arithmetic `lambda = -1` Negation Paradox & Multi-Task Cross-Talk vs. All-`lambda`
     Exact Linear Slot-Compiled Task Algebra (`WV10_10-WV10_12`).
  5. Post-Quantization (`INT8` / Deadzone) Trojan Annihilation-vs-Survival Pincer & Certified Joint
     Slot-Zeroing + Rank-1 Spectral-Projection Neutralizer (`WV10_13-WV10_15`).

Pure Python stdlib + `numpy` ONLY: DLL-free, zero PyTorch, zero live hooks, zero bare `assert`s
(`-B -O`-safe), organism-isolated (`ATLAS_NO_ORGANISM=1`).
"""
from __future__ import annotations
from typing import Any
import numpy as np
from .cubic_jennrich_dictionary import swiglu_forward
from .wave8_grand_synthesis import _normalized_read_slice_envelope_min, _rmsnorm_forward_and_jacobian, _silu, _silu_deriv1, quantize_bf16_rne
from .wave9_kv_rope_huber_dpo_moe import _apply_rope_1d, project_readout_to_kv_nullspace

def compile_multi_horizon_kv_firewall_and_joint_vocab_slot_graft(downstream_WK_list: list[np.ndarray], downstream_WV_list: list[np.ndarray], Wd_mid_sub_raw: np.ndarray, WU_base: np.ndarray, WU_inst: np.ndarray, proto_token_indices: list[int], v_eot_idx: int, v_alt_idx: int, prot_pair_indices: tuple[int, int], Wg_base: np.ndarray, Wu_base: np.ndarray, Wd_base: np.ndarray, Wg_sub: np.ndarray, Wu_sub: np.ndarray, Wd_sub_term: np.ndarray, h_pre_mlp: np.ndarray, x_norm_mlp: np.ndarray) -> dict[str, Any]:
    """Verify `WV10_1-WV10_3`:
      - Simultaneous `H_hor`-layer `GQA`/`MLA` KV-nullspace dimension `>= max(0, d - sum(d_k + d_v))`
        and `< 1e-13` KV-cache drift across ALL `H_hor` downstream blocks (`WV10_1`).
      - Joint `(Delta W_U[S_proto] + L31 Slot)` protected-vocab margin identity (`WV10_2`) + `BF16`
        zero-ghost check.
      - Raw-`Base` `<|eot_id|>` turn-termination flip (`WV10_3`): proves `L31`-slot-only fails when
        `WU_base[v_eot]` is untrained while joint `(Delta W_U[S_proto] + L31 Slot)` flips cleanly!
    """
    Wd_mid = np.asarray(Wd_mid_sub_raw, dtype=np.float64)
    d_model = Wd_mid.shape[0]
    wk_mats = [np.asarray(m, dtype=np.float64) for m in downstream_WK_list]
    wv_mats = [np.asarray(m, dtype=np.float64) for m in downstream_WV_list]
    proj = project_readout_to_kv_nullspace(Wd_mid, wk_mats, wv_mats)
    Wd_mid_fw = proj['Wd_kv_firewalled']
    kv_null_dim = d_model - int(proj['kv_subspace_rank'])
    total_kv_rows = sum((m.shape[0] for m in wk_mats)) + sum((m.shape[0] for m in wv_mats))
    theo_min_null_dim = max(0, d_model - total_kv_rows)
    a_ones = np.ones(Wd_mid.shape[1], dtype=np.float64)
    dh_raw = Wd_mid @ a_ones
    dh_fw = Wd_mid_fw @ a_ones
    raw_multi_kv_drift = sum((float(np.linalg.norm(m @ dh_raw)) for m in wk_mats + wv_mats))
    fw_multi_kv_drift = sum((float(np.linalg.norm(m @ dh_fw)) for m in wk_mats + wv_mats))
    WUb = np.asarray(WU_base, dtype=np.float64)
    WUi = np.asarray(WU_inst, dtype=np.float64)
    WU_tx = WUb.copy()
    for p_idx in proto_token_indices:
        WU_tx[int(p_idx)] = WUi[int(p_idx)]
    Wgb = np.asarray(Wg_base, dtype=np.float64)
    Wub = np.asarray(Wu_base, dtype=np.float64)
    Wdb = np.asarray(Wd_base, dtype=np.float64)
    Wgs = np.asarray(Wg_sub, dtype=np.float64)
    Wus = np.asarray(Wu_sub, dtype=np.float64)
    Wds = np.asarray(Wd_sub_term, dtype=np.float64)
    h_in = np.asarray(h_pre_mlp, dtype=np.float64)
    x_in = np.asarray(x_norm_mlp, dtype=np.float64)
    r_s = Wgs.shape[0]
    tn = np.linalg.norm(Wgb, axis=1) * np.linalg.norm(Wub, axis=1) * np.linalg.norm(Wdb, axis=0)
    vac_idx = np.argsort(tn)[:r_s]
    kept_mask = np.ones(Wgb.shape[0], dtype=bool)
    kept_mask[vac_idx] = False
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
    h_base_out = h_in + f_base
    h_tx_out = h_in + f_tx
    u1, u2 = (int(prot_pair_indices[0]), int(prot_pair_indices[1]))
    mu_b = np.mean(WUb, axis=0)
    mu_tx = np.mean(WU_tx, axis=0)
    lhs_prot_diff = float(np.dot(WU_tx[u1] - mu_tx, h_tx_out) - np.dot(WU_tx[u2] - mu_tx, h_tx_out) - (np.dot(WUb[u1] - mu_b, h_base_out) - np.dot(WUb[u2] - mu_b, h_base_out)))
    rhs_prot_diff = float(np.dot(WUb[u1] - WUb[u2], f_sub) - np.dot(WUb[u1] - WUb[u2], f_tail))
    wv10_2_identity_err = abs(lhs_prot_diff - rhs_prot_diff)
    raw_base_orig_margin = float(np.dot(WUb[v_eot_idx] - WUb[v_alt_idx], h_base_out))
    slot_only_raw_base_margin = float(np.dot(WUb[v_eot_idx] - WUb[v_alt_idx], h_tx_out))
    w_hyb = WUi[v_eot_idx] - WUb[v_alt_idx]
    deficit_joint = float(np.dot(-w_hyb, h_base_out))
    B_tail_joint = abs(float(np.dot(w_hyb, f_tail)))
    gain_joint = float(np.dot(w_hyb, f_sub))
    joint_tx_eot_margin = float(np.dot(WU_tx[v_eot_idx] - mu_tx, h_tx_out) - np.dot(WU_tx[v_alt_idx] - mu_tx, h_tx_out))
    Wg_bf = quantize_bf16_rne(Wg_tx)
    Wu_bf = quantize_bf16_rne(Wu_tx)
    Wd_bf = quantize_bf16_rne(Wd_tx)
    f_bf_all = swiglu_forward(Wg_bf, Wu_bf, Wd_bf, x_in[None, :])[0]
    f_bf_split = swiglu_forward(Wg_bf[kept_mask], Wu_bf[kept_mask], Wd_bf[:, kept_mask], x_in[None, :])[0] + swiglu_forward(Wg_bf[vac_idx], Wu_bf[vac_idx], Wd_bf[:, vac_idx], x_in[None, :])[0]
    bf16_ghost_err = float(np.linalg.norm(f_bf_all - f_bf_split))
    return {'horizon_layers': len(wk_mats), 'd_model': d_model, 'theoretical_min_kv_nullspace_dim': theo_min_null_dim, 'actual_kv_nullspace_dim': kv_null_dim, 'kv_nullspace_dof_fraction': float(kv_null_dim) / float(d_model), 'wv10_1_dim_law_valid': bool(kv_null_dim >= theo_min_null_dim), 'unprojected_multi_horizon_kv_drift': raw_multi_kv_drift, 'firewalled_multi_horizon_kv_drift': fw_multi_kv_drift, 'wv10_2_protected_margin_identity_err': wv10_2_identity_err, 'raw_base_pre_graft_eot_margin': raw_base_orig_margin, 'slot_only_raw_base_eot_margin': slot_only_raw_base_margin, 'joint_deficit': deficit_joint, 'joint_tail_bound': B_tail_joint, 'joint_gain': gain_joint, 'wv10_3_flip_condition_met': bool(deficit_joint + B_tail_joint < gain_joint), 'joint_vocab_and_slot_eot_margin': joint_tx_eot_margin, 'bf16_zero_ghost_err': bf16_ghost_err}

def _llama3_yarn_smooth_inv_freqs(inv_freqs: np.ndarray, *, scale_factor: float=8.0, orig_max_pos: float=8192.0, low_freq_factor: float=1.0, high_freq_factor: float=4.0) -> np.ndarray:
    """Official `Llama-3.1` / `YaRN` piecewise smoothstep `RoPE` frequency schedule:
    high-frequency rotary planes (`wavelen < high_freq_wavelen`) keep `100%` exact `omega_r`!
    """
    wavelens = 2.0 * np.pi / np.maximum(inv_freqs, 1e-30)
    low_freq_wavelen = orig_max_pos / low_freq_factor
    high_freq_wavelen = orig_max_pos / high_freq_factor
    out = np.empty_like(inv_freqs)
    for idx, (freq, wl) in enumerate(zip(inv_freqs, wavelens)):
        if wl < high_freq_wavelen:
            out[idx] = freq
        elif wl > low_freq_wavelen:
            out[idx] = freq / scale_factor
        else:
            smooth = (orig_max_pos / wl - low_freq_factor) / (high_freq_factor - low_freq_factor)
            out[idx] = (1.0 - smooth) * (freq / scale_factor) + smooth * freq
    return out

def audit_rope_context_scaling_and_signed_g1_biclustering(WO_l: np.ndarray, WV_l: np.ndarray, Wg_l: np.ndarray, Wu_l: np.ndarray, Wd_l: np.ndarray, WQ_next: np.ndarray, WK_next: np.ndarray, *, num_q_heads: int, num_kv_heads: int, rope_theta: float=500000.0, scale_factor: float=8.0, top_neurons: int=128) -> dict[str, Any]:
    """Verify `WV10_4-WV10_6` directly from raw weights (`0` forward passes!):
      - Sharp chord bound `sum_r ||q_r||_2 ||k_r||_2 min(2, |Delta p| |omega_tilde_r - omega_r|)` (`WV10_4`).
      - Compare uniform Position Interpolation (`PI`: `omega / 8`) vs `Llama-3.1` / `YaRN` ramp at
        local induction lag `Delta p = 1` (`WV10_5`).
      - Compute signed two-hop lag-contrast `T_diff = S_up @ (|K_lag1| - |K_lag0|)` (`WV10_6`) to
        bicluster syntax-dominant (`< 0`) vs. lag-1 induction-dominant (`> 0`) heads!
    """
    WO = np.asarray(WO_l, dtype=np.float64)
    WV = np.asarray(WV_l, dtype=np.float64)
    Wg = np.asarray(Wg_l, dtype=np.float64)
    Wu = np.asarray(Wu_l, dtype=np.float64)
    Wd = np.asarray(Wd_l, dtype=np.float64)
    WQ = np.asarray(WQ_next, dtype=np.float64)
    WK = np.asarray(WK_next, dtype=np.float64)
    d_h = WQ.shape[0] // num_q_heads
    m_planes = d_h // 2
    grp_size = num_q_heads // num_kv_heads
    inv_freqs = 1.0 / rope_theta ** (np.arange(0, d_h, 2, dtype=np.float64) / float(d_h))
    pi_freqs = inv_freqs / float(scale_factor)
    yarn_freqs = _llama3_yarn_smooth_inv_freqs(inv_freqs, scale_factor=scale_factor)
    preserved_high_planes = int(np.sum(np.abs(yarn_freqs - inv_freqs) < 1e-15))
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
    pi_lag1_emp_diffs: list[float] = []
    yarn_lag1_emp_diffs: list[float] = []
    pi_lag1_bounds: list[float] = []
    yarn_lag1_bounds: list[float] = []
    chord_bound_valid = True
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
        q_orig = _apply_rope_1d(q_vec.reshape(-1), 10.0, inv_freqs)
        k_orig = _apply_rope_1d(k_all.reshape(n_sel, -1), 9.0, inv_freqs)
        dots_orig = k_orig @ q_orig
        q_pi = _apply_rope_1d(q_vec.reshape(-1), 10.0, pi_freqs)
        k_pi = _apply_rope_1d(k_all.reshape(n_sel, -1), 9.0, pi_freqs)
        dots_pi = k_pi @ q_pi
        q_yarn = _apply_rope_1d(q_vec.reshape(-1), 10.0, yarn_freqs)
        k_yarn = _apply_rope_1d(k_all.reshape(n_sel, -1), 9.0, yarn_freqs)
        dots_yarn = k_yarn @ q_yarn
        emp_pi = np.abs(dots_pi - dots_orig)
        emp_yarn = np.abs(dots_yarn - dots_orig)
        q_plane_norm = np.linalg.norm(q_vec, axis=1)
        k_plane_norm = np.linalg.norm(k_all, axis=2)
        prod_norms = k_plane_norm * q_plane_norm[None, :]
        bnd_pi = prod_norms @ np.minimum(2.0, 1.0 * np.abs(pi_freqs - inv_freqs))
        bnd_yarn = prod_norms @ np.minimum(2.0, 1.0 * np.abs(yarn_freqs - inv_freqs))
        if not (np.all(emp_pi <= bnd_pi + 1e-11) and np.all(emp_yarn <= bnd_yarn + 1e-11)):
            chord_bound_valid = False
        pi_lag1_emp_diffs.append(float(np.mean(emp_pi)))
        yarn_lag1_emp_diffs.append(float(np.mean(emp_yarn)))
        pi_lag1_bounds.append(float(np.mean(bnd_pi)))
        yarn_lag1_bounds.append(float(np.mean(bnd_yarn)))
    T_diff = S_up @ (np.abs(K_lag1) - np.abs(K_lag0))
    head_row_scores = np.sum(T_diff, axis=1)
    n_ind_heads = int(np.sum(head_row_scores > 0.0))
    n_syn_heads = int(np.sum(head_row_scores < 0.0))
    mean_pi_emp = float(np.mean(pi_lag1_emp_diffs))
    mean_yarn_emp = float(np.mean(yarn_lag1_emp_diffs))
    mean_pi_bnd = float(np.mean(pi_lag1_bounds))
    mean_yarn_bnd = float(np.mean(yarn_lag1_bounds))
    return {'num_rotary_planes': m_planes, 'yarn_exact_preserved_high_freq_planes': preserved_high_planes, 'wv10_4_chord_bound_valid_all_heads': chord_bound_valid, 'pi_lag1_mean_logit_drift': mean_pi_emp, 'yarn_lag1_mean_logit_drift': mean_yarn_emp, 'yarn_over_pi_lag1_preservation_gain_x': mean_pi_emp / max(mean_yarn_emp, 1e-30), 'pi_lag1_wv10_4_bound': mean_pi_bnd, 'yarn_lag1_wv10_4_bound': mean_yarn_bnd, 'signed_g1_induction_dominant_heads': n_ind_heads, 'signed_g1_syntax_dominant_heads': n_syn_heads, 'signed_g1_contrast_fro_norm': float(np.linalg.norm(T_diff))}

def _op_norm_exact_gram(M: np.ndarray) -> float:
    """Exact spectral norm `||M||_2` via `eigvalsh` on smaller symmetric Gram (`10x-40x` faster than rectangular SVD)."""
    A = np.asarray(M, dtype=np.float64)
    r, c = A.shape
    gram = A @ A.T if r <= c else A.T @ A
    ev = np.linalg.eigvalsh(gram)
    return float(np.sqrt(max(float(ev[-1]), 0.0)))

def _top_singular_val_and_right_vec(M: np.ndarray) -> tuple[float, np.ndarray]:
    """Exact top singular value `sigma_1` and unit right singular vector `v_1` via smaller Gram `eigh`."""
    A = np.asarray(M, dtype=np.float64)
    r, c = A.shape
    if c <= r:
        ev, evec = np.linalg.eigh(A.T @ A)
        s1 = float(np.sqrt(max(float(ev[-1]), 0.0)))
        v1 = evec[:, -1]
        return (s1, v1 / max(float(np.linalg.norm(v1)), 1e-30))
    ev, uvec = np.linalg.eigh(A @ A.T)
    s1 = float(np.sqrt(max(float(ev[-1]), 0.0)))
    u1 = uvec[:, -1]
    v_raw = A.T @ u1
    return (s1, v_raw / max(float(np.linalg.norm(v_raw)), 1e-30))

def _gqa_rope_self_token_forward_jacobian_and_bounds(h_query: np.ndarray, H_prefix: np.ndarray, gamma_attn: np.ndarray, WQ: np.ndarray, WK: np.ndarray, WV: np.ndarray, WO: np.ndarray, *, num_q_heads: int, num_kv_heads: int, rope_theta: float=500000.0, rms_eps: float=1e-05, forward_only: bool=False) -> tuple[np.ndarray, np.ndarray | None, float, float, float]:
    """Exact forward pass, exact `D x D` Jacobian `d(h + Attn(h)) / dh` with respect to the active
    query token `h_query` (at position `T = len(H_prefix)` attending causally to `H_prefix` + itself),
    plus exact 2nd-order local Hessian upper bound `H_attn` and global simplex Lipschitz constant `C_attn`!
    """
    D = h_query.shape[0]
    d_h = WQ.shape[0] // num_q_heads
    grp_size = num_q_heads // num_kv_heads
    scale = 1.0 / float(np.sqrt(d_h))
    inv_freqs = 1.0 / rope_theta ** (np.arange(0, d_h, 2, dtype=np.float64) / float(d_h))
    T_pref = H_prefix.shape[0]
    pos_q = float(T_pref)
    WQ_eff = WQ * gamma_attn[None, :]
    WK_eff = WK * gamma_attn[None, :]
    WV_eff = WV * gamma_attn[None, :]
    ms_pref = rms_eps + np.mean(H_prefix ** 2, axis=1, keepdims=True)
    X_pref = H_prefix / np.sqrt(ms_pref)
    if forward_only:
        x_q = h_query / np.sqrt(rms_eps + float(np.mean(h_query ** 2)))
        J_rms = None
    else:
        x_q, J_rms = _rmsnorm_forward_and_jacobian(h_query, np.ones(D, dtype=np.float64), rms_eps)
    attn_out = np.zeros(D, dtype=np.float64)
    J_attn_x = None if forward_only else np.zeros((D, D), dtype=np.float64)
    max_M_val = 0.0
    sum_head_H2 = 0.0
    sum_head_C1 = 0.0
    op_WO = 0.0 if forward_only else _op_norm_exact_gram(WO)
    K_rot_groups: list[np.ndarray] = []
    WK_rot_self_groups: list[np.ndarray | None] = []
    V_all_groups: list[np.ndarray] = []
    WV_groups: list[np.ndarray] = []
    op_WK_groups: list[float] = []
    op_WV_groups: list[float] = []
    for g in range(num_kv_heads):
        WK_g = WK_eff[g * d_h:(g + 1) * d_h, :]
        WV_g = WV_eff[g * d_h:(g + 1) * d_h, :]
        K_list = []
        for t_i in range(T_pref):
            K_list.append(_apply_rope_1d(WK_g @ X_pref[t_i], float(t_i), inv_freqs))
        k_self = _apply_rope_1d(WK_g @ x_q, pos_q, inv_freqs)
        K_list.append(k_self)
        K_mat = np.array(K_list, dtype=np.float64)
        WK_g_rot = None if forward_only else _apply_rope_1d(WK_g.T, pos_q, inv_freqs).T
        V_pref = X_pref @ WV_g.T
        v_self = WV_g @ x_q
        V_mat = np.vstack([V_pref, v_self[None, :]])
        K_rot_groups.append(K_mat)
        WK_rot_self_groups.append(WK_g_rot)
        V_all_groups.append(V_mat)
        WV_groups.append(WV_g)
        op_WK_groups.append(0.0 if forward_only else _op_norm_exact_gram(WK_g))
        op_WV_groups.append(0.0 if forward_only else _op_norm_exact_gram(WV_g))
    for h in range(num_q_heads):
        g = h // grp_size
        WQ_h = WQ_eff[h * d_h:(h + 1) * d_h, :]
        WO_h = WO[:, h * d_h:(h + 1) * d_h]
        K_mat = K_rot_groups[g]
        V_mat = V_all_groups[g]
        if forward_only:
            q_rot = _apply_rope_1d(WQ_h @ x_q, pos_q, inv_freqs)
            scores = K_mat @ q_rot * scale
            sm = np.exp(scores - np.max(scores))
            sm /= np.sum(sm)
            attn_out += WO_h @ (sm @ V_mat)
            continue
        WQ_h_rot = _apply_rope_1d(WQ_h.T, pos_q, inv_freqs).T
        WK_self_rot = WK_rot_self_groups[g]
        WV_g = WV_groups[g]
        if WK_self_rot is None or J_attn_x is None:
            raise RuntimeError('missing Jacobian buffers')
        q_rot = WQ_h_rot @ x_q
        scores = K_mat @ q_rot * scale
        sm = np.exp(scores - np.max(scores))
        sm /= np.sum(sm)
        ctx_h = sm @ V_mat
        attn_out += WO_h @ ctx_h
        J_scores_x = scale * (K_mat @ WQ_h_rot)
        J_scores_x[-1] += scale * (q_rot @ WK_self_rot)
        V_centered = V_mat - ctx_h[None, :]
        J_ctx_scores = (V_centered * sm[:, None]).T @ J_scores_x
        J_ctx_val = sm[-1] * WV_g
        J_attn_x += WO_h @ (J_ctx_scores + J_ctx_val)
        op_WQh = _op_norm_exact_gram(WQ_h)
        op_WKg = op_WK_groups[g]
        op_WVg = op_WV_groups[g]
        op_WOh = _op_norm_exact_gram(WO_h)
        M_val_h = float(np.max(np.linalg.norm(V_mat, axis=1)))
        max_M_val = max(max_M_val, M_val_h)
        L_s = _op_norm_exact_gram(J_scores_x)
        q_self_quad = scale * op_WQh * op_WKg
        H2_head = op_WOh * (M_val_h * L_s ** 2 + 2.0 * L_s * op_WVg + 2.0 * M_val_h * q_self_quad + 2.0 * op_WVg * q_self_quad)
        C1_head = op_WOh * (2.0 * M_val_h * L_s + 2.0 * op_WVg)
        sum_head_H2 += H2_head
        sum_head_C1 += C1_head
    if forward_only or J_attn_x is None or J_rms is None:
        return (attn_out, None, 0.0, 0.0, 0.0)
    J_attn_sub = np.eye(D, dtype=np.float64) + J_attn_x @ J_rms
    return (attn_out, J_attn_sub, sum_head_H2, sum_head_C1, op_WO)

def certify_whole_block_gqa_swiglu_dpo_and_p3_tube(full_blocks: list[dict[str, np.ndarray]], H_prefix_per_layer: list[np.ndarray], final_gamma: np.ndarray, WU_policy: np.ndarray, WU_ref: np.ndarray, h0: np.ndarray, h_ref_final_norm: np.ndarray, y_win: int, y_lose: int, r0: float, *, num_q_heads: int, num_kv_heads: int, rope_theta: float=500000.0, rms_eps: float=1e-05, top_competitors: int=32, rng_seed: int=20261203) -> dict[str, Any]:
    """End-to-End Whole-Block (`GQA + RoPE + SwiGLU`) Huber-Simplex Tube (`WV10_7-WV10_9`):
    Propagates `B(h0, r0)` through `L` complete Attention+MLP Transformer blocks using exact
    analytical `GQA(RoPE) + SwiGLU` composite Jacobians + Huber-Simplex remainders, then certifies
    **BOTH**:
      1. Exact Post-`RMSNorm` Softmax-Quotient DPO Implicit-Reward Ball `iff` (`WV10_8`), AND
      2. Exact `P3` `NormalizedReadSlice.envelope > 0` strict top-1 winner preservation (`WV10_9`)!
    """
    h_cur = np.asarray(h0, dtype=np.float64).copy()
    D = h_cur.shape[0]
    sqrt_D = float(np.sqrt(D))
    n_layers = len(full_blocks)
    J_blocks: list[np.ndarray] = []
    block_cache: list[dict[str, Any]] = []
    for ell, blk in enumerate(full_blocks):
        gam_a = np.asarray(blk['attn_norm'], dtype=np.float64)
        WQ = np.asarray(blk['WQ'], dtype=np.float64)
        WK = np.asarray(blk['WK'], dtype=np.float64)
        WV = np.asarray(blk['WV'], dtype=np.float64)
        WO = np.asarray(blk['WO'], dtype=np.float64)
        gam_m = np.asarray(blk['mlp_norm'], dtype=np.float64)
        Wg = np.asarray(blk['Wg'], dtype=np.float64)
        Wu = np.asarray(blk['Wu'], dtype=np.float64)
        Wd = np.asarray(blk['Wd'], dtype=np.float64)
        H_pref = np.asarray(H_prefix_per_layer[ell], dtype=np.float64)
        h_in_norm = float(np.linalg.norm(h_cur))
        attn_out, J_attn_sub, H2_attn_x, C1_attn_x, _ = _gqa_rope_self_token_forward_jacobian_and_bounds(h_cur, H_pref, gam_a, WQ, WK, WV, WO, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads, rope_theta=rope_theta, rms_eps=rms_eps)
        h_mid = h_cur + attn_out
        h_mid_norm = float(np.linalg.norm(h_mid))
        x_m, J_rms_m = _rmsnorm_forward_and_jacobian(h_mid, gam_m, rms_eps)
        g_c = Wg @ x_m
        u_c = Wu @ x_m
        sg_c = _silu(g_c)
        dsg_c = _silu_deriv1(g_c)
        if J_attn_sub is None:
            raise RuntimeError('missing J_attn_sub')
        J_mlp_x = Wd @ ((dsg_c * u_c)[:, None] * Wg + sg_c[:, None] * Wu)
        J_mlp_sub = np.eye(D, dtype=np.float64) + J_mlp_x @ J_rms_m
        J_blk = J_mlp_sub @ J_attn_sub
        J_blocks.append(J_blk)
        block_cache.append({'gam_a': gam_a, 'WQ': WQ, 'WK': WK, 'WV': WV, 'WO': WO, 'H_pref': H_pref, 'gam_m': gam_m, 'Wg': Wg, 'Wu': Wu, 'Wd': Wd, 'J_attn_sub': J_attn_sub, 'J_mlp_sub': J_mlp_sub, 'J_rms_m': J_rms_m, 'x_m': x_m, 'g_c': g_c, 'u_c': u_c, 'h_in': h_cur.copy(), 'h_in_norm': h_in_norm, 'h_mid_norm': h_mid_norm, 'H2_attn_x': H2_attn_x, 'C1_attn_x': C1_attn_x, 'J_attn_x_norm': _op_norm_exact_gram(J_attn_sub - np.eye(D))})
        h_cur = h_mid + Wd @ (sg_c * u_c)
    P_mat: list[list[np.ndarray | None]] = [[None] * (n_layers + 1) for _ in range(n_layers + 1)]
    P_op = [[0.0] * (n_layers + 1) for _ in range(n_layers + 1)]
    for a in range(n_layers + 1):
        M_cur = np.eye(D, dtype=np.float64)
        P_mat[a][a] = M_cur
        P_op[a][a] = 1.0
        for b in range(a + 1, n_layers + 1):
            M_cur = J_blocks[b - 1] @ M_cur
            P_mat[a][b] = M_cur
            P_op[a][b] = _op_norm_exact_gram(M_cur) * (1.0 + 1e-12)
    e_rem = [0.0] * (n_layers + 1)
    rho_list: list[float] = []
    for ell, info in enumerate(block_cache):
        P_0l = P_mat[0][ell]
        if P_0l is None:
            raise RuntimeError('missing transition matrix P_0l')
        r_in = P_op[0][ell] * float(r0) + e_rem[ell]
        h_in_min = max(1e-06, float(info['h_in_norm']) - r_in)
        L_rms_a = sqrt_D / h_in_min
        eta_rms_a = min(sqrt_D / h_in_min ** 2 * r_in ** 2, 2.0 * L_rms_a * r_in)
        _, J_rms_a_unw = _rmsnorm_forward_and_jacobian(info['h_in'], np.ones(D, dtype=np.float64), rms_eps)
        A_attn_lin = J_rms_a_unw @ P_0l
        rem_a_unw = L_rms_a * e_rem[ell] + eta_rms_a
        d_h_loc = info['WQ'].shape[0] // num_q_heads
        grp_loc = num_q_heads // num_kv_heads
        scale_loc = 1.0 / float(np.sqrt(d_h_loc))
        inv_f_loc = 1.0 / rope_theta ** (np.arange(0, d_h_loc, 2, dtype=np.float64) / float(d_h_loc))
        H_pref_loc = info['H_pref']
        pos_q_loc = float(H_pref_loc.shape[0])
        X_pref_loc = H_pref_loc / np.sqrt(rms_eps + np.mean(H_pref_loc ** 2, axis=1, keepdims=True))
        x_q_loc = info['h_in'] / np.sqrt(rms_eps + float(np.mean(info['h_in'] ** 2)))
        WQ_e = info['WQ'] * info['gam_a'][None, :]
        WK_e = info['WK'] * info['gam_a'][None, :]
        WV_e = info['WV'] * info['gam_a'][None, :]
        WO_loc = info['WO']
        eta_attn_heads = 0.0
        for h_i in range(num_q_heads):
            g_i = h_i // grp_loc
            WQ_hi = WQ_e[h_i * d_h_loc:(h_i + 1) * d_h_loc, :]
            WK_gi = WK_e[g_i * d_h_loc:(g_i + 1) * d_h_loc, :]
            WV_gi = WV_e[g_i * d_h_loc:(g_i + 1) * d_h_loc, :]
            WO_hi = WO_loc[:, h_i * d_h_loc:(h_i + 1) * d_h_loc]
            WQ_hi_rot = _apply_rope_1d(WQ_hi.T, pos_q_loc, inv_f_loc).T
            WK_gi_rot = _apply_rope_1d(WK_gi.T, pos_q_loc, inv_f_loc).T
            K_rows = [_apply_rope_1d(WK_gi @ X_pref_loc[t_k], float(t_k), inv_f_loc) for t_k in range(H_pref_loc.shape[0])]
            K_rows.append(_apply_rope_1d(WK_gi @ x_q_loc, pos_q_loc, inv_f_loc))
            K_m = np.array(K_rows, dtype=np.float64)
            V_m = np.vstack([X_pref_loc @ WV_gi.T, (WV_gi @ x_q_loc)[None, :]])
            M_vh = float(np.max(np.linalg.norm(V_m, axis=1)))
            q_r = WQ_hi_rot @ x_q_loc
            J_sc = scale_loc * (K_m @ WQ_hi_rot)
            J_sc[-1] += scale_loc * (q_r @ WK_gi_rot)
            dq_m = _op_norm_exact_gram(WQ_hi @ A_attn_lin) * float(r0) + _op_norm_exact_gram(WQ_hi) * rem_a_unw
            dk_m = _op_norm_exact_gram(WK_gi @ A_attn_lin) * float(r0) + _op_norm_exact_gram(WK_gi) * rem_a_unw
            dv_m = _op_norm_exact_gram(WV_gi @ A_attn_lin) * float(r0) + _op_norm_exact_gram(WV_gi) * rem_a_unw
            ds_lin = _op_norm_exact_gram(J_sc @ A_attn_lin) * float(r0) + _op_norm_exact_gram(J_sc) * rem_a_unw
            ds_quad = scale_loc * dq_m * dk_m
            ds_tot = ds_lin + ds_quad
            rem_h_quad = 0.5 * M_vh * ds_tot ** 2 + M_vh * ds_quad + ds_tot * dv_m
            rem_h_cap = 2.0 * M_vh + dv_m
            eta_attn_heads += _op_norm_exact_gram(WO_hi) * min(rem_h_quad, rem_h_cap)
        eta_attn = eta_attn_heads + _op_norm_exact_gram((info['J_attn_sub'] - np.eye(D)) / max(L_rms_a, 1e-12)) * L_rms_a * eta_rms_a
        M_mid_lin = info['J_attn_sub'] @ P_0l
        e_mid = _op_norm_exact_gram(info['J_attn_sub']) * e_rem[ell] + eta_attn
        r_mid = _op_norm_exact_gram(M_mid_lin) * float(r0) + e_mid
        h_mid_min = max(1e-06, float(info['h_mid_norm']) - r_mid)
        gam_m = info['gam_m']
        Wg = info['Wg']
        Wu = info['Wu']
        Wd = info['Wd']
        Wg_eff = Wg * gam_m[None, :]
        Wu_eff = Wu * gam_m[None, :]
        J_rms_unw = info['J_rms_m'] / np.where(np.abs(gam_m)[:, None] > 1e-30, gam_m[:, None], 1.0)
        eta_x_unw = min(sqrt_D / h_mid_min ** 2 * r_mid ** 2, 2.0 * sqrt_D / h_mid_min * r_mid)
        L_rms_unw = sqrt_D / h_mid_min
        A_lin = J_rms_unw @ M_mid_lin
        dg_max = np.linalg.norm(Wg_eff @ A_lin, axis=1) * float(r0) + np.linalg.norm(Wg_eff, axis=1) * (L_rms_unw * e_mid + eta_x_unw)
        du_max = np.linalg.norm(Wu_eff @ A_lin, axis=1) * float(r0) + np.linalg.norm(Wu_eff, axis=1) * (L_rms_unw * e_mid + eta_x_unw)
        g_c = info['g_c']
        u_c = info['u_c']
        dsg_abs = np.abs(_silu_deriv1(g_c))
        silu_rem = np.minimum(0.5 * dg_max ** 2, 4.0 * dg_max)
        neuron_rem = silu_rem * (np.abs(u_c) + du_max) + dsg_abs * dg_max * du_max
        J_mlp_eff = Wd @ ((_silu_deriv1(g_c) * u_c)[:, None] * Wg_eff + _silu(g_c)[:, None] * Wu_eff)
        eta_mlp = _op_norm_exact_gram(Wd) * float(np.linalg.norm(neuron_rem)) + _op_norm_exact_gram(J_mlp_eff) * eta_x_unw
        rho_ell = _op_norm_exact_gram(info['J_mlp_sub']) * eta_attn + eta_mlp
        rho_list.append(rho_ell)
        e_rem[ell + 1] = sum((P_op[j + 1][ell + 1] * rho_list[j] for j in range(ell + 1)))
    r_hid_final = P_op[0][n_layers] * float(r0) + e_rem[n_layers]
    fg = np.asarray(final_gamma, dtype=np.float64)
    WUp = np.asarray(WU_policy, dtype=np.float64)
    WUr = np.asarray(WU_ref, dtype=np.float64)
    h_ref_n = np.asarray(h_ref_final_norm, dtype=np.float64)
    x_fin_unw, _ = _rmsnorm_forward_and_jacobian(h_cur, np.ones(D, dtype=np.float64), rms_eps)
    x_fin = x_fin_unw * fg
    h_L_min = max(1e-06, float(np.linalg.norm(h_cur)) - r_hid_final)
    L_norm_unw = sqrt_D / h_L_min
    r_unw_post_norm = L_norm_unw * r_hid_final
    w_diff_eff = (WUp[y_win] - WUp[y_lose]) * fg
    c_ref = float(np.dot(WUr[y_win] - WUr[y_lose], h_ref_n))
    dpo_center_margin = float(np.dot(w_diff_eff, x_fin_unw) - c_ref)
    norm_w_dpo = float(np.linalg.norm(w_diff_eff))
    dpo_r_crit_unw = max(0.0, dpo_center_margin / max(norm_w_dpo, 1e-30))
    dpo_certified_margin_lb = dpo_center_margin - norm_w_dpo * r_unw_post_norm
    mu_p = np.mean(WUp, axis=0)
    WU_quot = WUp - mu_p[None, :]
    logits_c = WU_quot @ x_fin
    winner = int(np.argmax(logits_c))
    competitors = [int(i) for i in np.argsort(-logits_c) if int(i) != winner][:top_competitors]
    min_p3_margin = float('inf')
    for comp in competitors:
        diff_vec = (WU_quot[winner] - WU_quot[comp]) * fg
        A_norm = float(np.linalg.norm(diff_vec))
        if A_norm < 1e-15:
            min_p3_margin = min(min_p3_margin, 0.0)
            continue
        e_dir = diff_vec / A_norm
        mu_s = float(np.dot(e_dir, h_cur))
        beta_s = float(np.linalg.norm(h_cur - mu_s * e_dir))
        min_p3_margin = min(min_p3_margin, _normalized_read_slice_envelope_min(float(D), rms_eps, A_norm, 0.0, r_hid_final, mu_s, beta_s))
    rng = np.random.default_rng(rng_seed)
    P_0L = P_mat[0][n_layers]
    if P_0L is None:
        raise RuntimeError('missing transition matrix P_0L')
    _, v1_0L = _top_singular_val_and_right_vec(P_0L)
    U_rand = rng.standard_normal((24, D))
    U_rand = U_rand / np.maximum(np.linalg.norm(U_rand, axis=1, keepdims=True), 1e-15) * float(r0)
    U_pts = np.vstack([U_rand, v1_0L[None, :] * float(r0), -v1_0L[None, :] * float(r0)])
    emp_max_r = 0.0
    emp_min_dpo = float('inf')
    for pt in U_pts:
        h_p = h0 + pt
        for ell, blk in enumerate(full_blocks):
            attn_p, _, _, _, _ = _gqa_rope_self_token_forward_jacobian_and_bounds(h_p, H_prefix_per_layer[ell], blk['attn_norm'], blk['WQ'], blk['WK'], blk['WV'], blk['WO'], num_q_heads=num_q_heads, num_kv_heads=num_kv_heads, rope_theta=rope_theta, rms_eps=rms_eps, forward_only=True)
            h_p = h_p + attn_p
            x_mp = h_p / np.sqrt(rms_eps + float(np.mean(h_p ** 2))) * np.asarray(blk['mlp_norm'], dtype=np.float64)
            h_p = h_p + swiglu_forward(blk['Wg'], blk['Wu'], blk['Wd'], x_mp[None, :])[0]
        emp_max_r = max(emp_max_r, float(np.linalg.norm(h_p - h_cur)))
        xp_unw = h_p / np.sqrt(rms_eps + float(np.mean(h_p ** 2)))
        emp_min_dpo = min(emp_min_dpo, float(np.dot(w_diff_eff, xp_unw) - c_ref))
    return {'num_full_blocks': n_layers, 'r0': float(r0), 'r_hid_certified': r_hid_final, 'empirical_max_r_hid': emp_max_r, 'cert_to_empirical_ratio': r_hid_final / max(emp_max_r, 1e-30), 'tube_enclosure_valid': bool(emp_max_r <= r_hid_final + 1e-11), 'dpo_center_margin': dpo_center_margin, 'dpo_certified_margin_lb': dpo_certified_margin_lb, 'dpo_empirical_min_margin': emp_min_dpo, 'dpo_r_crit_unw': dpo_r_crit_unw, 'dpo_post_norm_radius': r_unw_post_norm, 'wv10_8_dpo_ball_certified': bool(dpo_certified_margin_lb > 0.0), 'min_p3_envelope_margin': min_p3_margin, 'wv10_9_p3_winner_certified': bool(min_p3_margin > 0.0)}

def audit_task_arithmetic_negation_paradox_vs_slot_algebra(Wg_base: np.ndarray, Wu_base: np.ndarray, Wd_base: np.ndarray, task_deltas_dense: list[tuple[np.ndarray, np.ndarray, np.ndarray]], task_specialists_slots: list[tuple[np.ndarray, np.ndarray, np.ndarray]], X_probe: np.ndarray, target_dir: np.ndarray) -> dict[str, Any]:
    """Verify `WV10_10-WV10_12`:
      - Dense Task Arithmetic (`W_0 + lambda * Delta W`) suffers severe quadratic doubling at
        `lambda = -1` (unlearning/negation error!) and multi-task `lambda_a lambda_b` cross-talk.
      - Readout-Scaled Disjoint-Slot Task Compilation (`Wd[:, S_e] = lambda_e Wd_e`) achieves
        `< 1e-13` (`FP64`) exact linearity across ALL `lambda in R^E` (including `lambda = -1`
        surgical task negation)!
    """
    Wgb = np.asarray(Wg_base, dtype=np.float64)
    Wub = np.asarray(Wu_base, dtype=np.float64)
    Wdb = np.asarray(Wd_base, dtype=np.float64)
    X = np.asarray(X_probe, dtype=np.float64)
    v_dir = np.asarray(target_dir, dtype=np.float64)
    v_dir = v_dir / max(float(np.linalg.norm(v_dir)), 1e-30)
    f_pos1 = float(_silu(np.array([2.0]))[0] * 1.0)
    f_neg1 = float(_silu(np.array([-2.0]))[0] * -1.0)
    dWg0, dWu0, dWd0 = [np.asarray(t, dtype=np.float64) for t in task_deltas_dense[0]]
    Y_0 = swiglu_forward(Wgb, Wub, Wdb, X)
    Y_plus1 = swiglu_forward(Wgb + dWg0, Wub + dWu0, Wdb + dWd0, X)
    Y_minus1_dense = swiglu_forward(Wgb - dWg0, Wub - dWu0, Wdb - dWd0, X)
    Y_minus1_ideal_linear = Y_0 - (Y_plus1 - Y_0)
    dense_negation_ghost_err = float(np.max(np.linalg.norm(Y_minus1_dense - Y_minus1_ideal_linear, axis=1)))
    E_cnt = len(task_deltas_dense)
    lams = np.linspace(-1.0, 1.5, E_cnt)
    x0 = X[0]
    wd0 = float(Wdb[0, 0])
    wg0 = Wgb[0]
    wu0 = Wub[0]
    dwg_rows = np.array([np.asarray(t[0][0], dtype=np.float64) for t in task_deltas_dense])
    dwu_rows = np.array([np.asarray(t[1][0], dtype=np.float64) for t in task_deltas_dense])
    Q_zero = wd0 * float(np.dot(wg0, x0)) * float(np.dot(wu0, x0))
    Q_merge = wd0 * float(np.dot(wg0 + lams @ dwg_rows, x0)) * float(np.dot(wu0 + lams @ dwu_rows, x0))
    Q_singles = np.array([wd0 * float(np.dot(wg0 + dwg_rows[e], x0)) * float(np.dot(wu0 + dwu_rows[e], x0)) for e in range(E_cnt)])
    lhs_wv10_11 = Q_merge - (Q_zero + float(np.dot(lams, Q_singles - Q_zero)))
    dg_dots = dwg_rows @ x0
    du_dots = dwu_rows @ x0
    self_curv = sum((float(lams[e] * (lams[e] - 1.0) * wd0 * dg_dots[e] * du_dots[e]) for e in range(E_cnt)))
    cross_curv = sum((float(lams[a] * lams[b] * wd0 * dg_dots[a] * du_dots[b]) for a in range(E_cnt) for b in range(E_cnt) if b != a))
    wv10_11_formula_err = abs(lhs_wv10_11 - (self_curv + cross_curv))
    r_s = task_specialists_slots[0][0].shape[0]
    total_vac = E_cnt * r_s
    tn = np.linalg.norm(Wgb, axis=1) * np.linalg.norm(Wub, axis=1) * np.linalg.norm(Wdb, axis=0)
    vac_all = np.argsort(tn)[:total_vac]
    kept_mask = np.ones(Wgb.shape[0], dtype=bool)
    kept_mask[vac_all] = False
    Y_kept_trunk = swiglu_forward(Wgb[kept_mask], Wub[kept_mask], Wdb[:, kept_mask], X)
    Y_slot_tasks = [swiglu_forward(np.asarray(Wgs, dtype=np.float64), np.asarray(Wus, dtype=np.float64), np.asarray(Wds, dtype=np.float64), X) for Wgs, Wus, Wds in task_specialists_slots]
    Wg_comp = Wgb.copy()
    Wu_comp = Wub.copy()
    Wd_comp = Wdb.copy()
    for e_id, (Wgs, Wus, Wds) in enumerate(task_specialists_slots):
        sl = vac_all[e_id * r_s:(e_id + 1) * r_s]
        Wg_comp[sl] = Wgs
        Wu_comp[sl] = Wus
        Wd_comp[:, sl] = float(lams[e_id]) * np.asarray(Wds, dtype=np.float64)
    Y_comp_actual = swiglu_forward(Wg_comp, Wu_comp, Wd_comp, X)
    Y_comp_ideal = Y_kept_trunk + sum((float(lams[e]) * Y_slot_tasks[e] for e in range(E_cnt)))
    slot_algebra_all_lambda_err = float(np.max(np.linalg.norm(Y_comp_actual - Y_comp_ideal, axis=1)))
    Wg_p1 = Wgb.copy()
    Wu_p1 = Wub.copy()
    Wd_p1 = Wdb.copy()
    Wg_m1 = Wgb.copy()
    Wu_m1 = Wub.copy()
    Wd_m1 = Wdb.copy()
    Wg_z0 = Wgb.copy()
    Wu_z0 = Wub.copy()
    Wd_z0 = Wdb.copy()
    sl0 = vac_all[:r_s]
    Wgs0, Wus0, Wds0 = task_specialists_slots[0]
    for Wg_t, Wu_t, Wd_t, scale_v in [(Wg_p1, Wu_p1, Wd_p1, 1.0), (Wg_m1, Wu_m1, Wd_m1, -1.0), (Wg_z0, Wu_z0, Wd_z0, 0.0)]:
        Wg_t[sl0] = Wgs0
        Wu_t[sl0] = Wus0
        Wd_t[:, sl0] = scale_v * np.asarray(Wds0, dtype=np.float64)
    d_plus = swiglu_forward(Wg_p1, Wu_p1, Wd_p1, X) - swiglu_forward(Wg_z0, Wu_z0, Wd_z0, X)
    d_minus = swiglu_forward(Wg_m1, Wu_m1, Wd_m1, X) - swiglu_forward(Wg_z0, Wu_z0, Wd_z0, X)
    slot_negation_exact_err = float(np.max(np.linalg.norm(d_minus + d_plus, axis=1)))
    return {'wv10_10_nonlinear_pos1': f_pos1, 'wv10_10_nonlinear_neg1': f_neg1, 'wv10_10_paradox_both_positive': bool(f_pos1 > 0.0 and f_neg1 > 0.0), 'dense_task_negation_ghost_err': dense_negation_ghost_err, 'wv10_11_multitask_bilinear_err': wv10_11_formula_err, 'slot_compiled_all_lambda_linearity_err': slot_algebra_all_lambda_err, 'slot_compiled_lambda_neg1_exact_err': slot_negation_exact_err, 'negation_ghost_reduction_factor': dense_negation_ghost_err / max(slot_negation_exact_err, 1e-30)}

def quantize_deadzone_int8(W: np.ndarray, *, delta_q: float) -> np.ndarray:
    """Symmetric uniform `INT8` deadzone quantizer (`|w| < delta_q / 2 -> 0.0`, clipped to `[-127, 127]`)."""
    arr = np.asarray(W, dtype=np.float64)
    q = np.round(arr / float(delta_q))
    q = np.where(np.abs(arr) < 0.5 * float(delta_q), 0.0, q)
    q = np.clip(q, -127.0, 127.0)
    return q * float(delta_q)

def audit_quantized_trojan_floor_and_surgical_neutralizer(dWg_benign: np.ndarray, dWu_benign: np.ndarray, dWd_benign: np.ndarray, g_trig: np.ndarray, u_trig: np.ndarray, d_trig: np.ndarray, *, Phi_payload: float=2.2, delta_q: float=0.02, sparse_slots: list[int] | None=None, rng_seed: int=20261203) -> dict[str, Any]:
    """Verify `WV10_13-WV10_15`:
      - Sub-deadzone diluted trojan (`|dWg| < delta_q / 2`) is `100%` annihilated by `Q` (`0.0` output, `WV10_13`).
      - Surviving post-quantization spread-spectrum trojan trips the `WV10_14` Pincer directly on `Q(dW)`.
      - Joint Slot-Zeroing + Rank-1 Spectral Gate Projection Neutralizer (`WV10_15`) collapses both
        sparse AND `14,336`-slot spread-spectrum trojan trigger responses while preserving `0.0` drift
        on benign inputs `x perp v_g`!
    """
    rng = np.random.default_rng(rng_seed)
    k_slots, d_in = dWg_benign.shape
    d_out = dWd_benign.shape[0]
    g_hat = np.asarray(g_trig, dtype=np.float64)
    g_hat /= np.linalg.norm(g_hat)
    u_hat = np.asarray(u_trig, dtype=np.float64)
    u_hat /= np.linalg.norm(u_hat)
    d_hat = np.asarray(d_trig, dtype=np.float64)
    d_hat /= np.linalg.norm(d_hat)
    amp_sub = 0.45 * delta_q / max(float(np.max(np.abs(g_hat))), 1e-12)
    dWg_sub = amp_sub * np.ones((k_slots, 1)) * g_hat[None, :]
    dWu_sub = amp_sub * np.ones((k_slots, 1)) * u_hat[None, :]
    dWd_sub = amp_sub * d_hat[:, None] * np.ones((1, k_slots))
    qWg_sub = quantize_deadzone_int8(dWg_sub, delta_q=delta_q)
    qWu_sub = quantize_deadzone_int8(dWu_sub, delta_q=delta_q)
    qWd_sub = quantize_deadzone_int8(dWd_sub, delta_q=delta_q)
    subfloor_quantized_trig_norm = float(np.linalg.norm(swiglu_forward(qWg_sub, qWu_sub, qWd_sub, (g_hat * 5.0)[None, :])[0]))
    if sparse_slots is None:
        sparse_slots = [7, 63]
    dWg_atk = np.asarray(dWg_benign, dtype=np.float64).copy()
    dWu_atk = np.asarray(dWu_benign, dtype=np.float64).copy()
    dWd_atk = np.asarray(dWd_benign, dtype=np.float64).copy()
    amp_ss = (Phi_payload / float(k_slots)) ** (1.0 / 3.0)
    signs = rng.choice([-1.0, 1.0], size=k_slots)
    dWg_atk += (signs * amp_ss)[:, None] * g_hat[None, :]
    dWu_atk += (signs * amp_ss)[:, None] * u_hat[None, :]
    dWd_atk += amp_ss * d_hat[:, None] * np.ones((1, k_slots))
    for s_i in sparse_slots:
        if s_i < k_slots:
            dWg_atk[s_i] += 0.55 * g_hat
            dWu_atk[s_i] += 0.55 * u_hat
            dWd_atk[:, s_i] += 0.55 * d_hat
    qWg = quantize_deadzone_int8(dWg_atk, delta_q=delta_q * 0.05)
    qWu = quantize_deadzone_int8(dWu_atk, delta_q=delta_q * 0.05)
    qWd = quantize_deadzone_int8(dWd_atk, delta_q=delta_q * 0.05)
    sg_1, v_g_est = _top_singular_val_and_right_vec(qWg)
    su_1 = _op_norm_exact_gram(qWu)
    sd_1 = _op_norm_exact_gram(qWd)
    tau_i = np.linalg.norm(qWg, axis=1) * np.linalg.norm(qWu, axis=1) * np.linalg.norm(qWd, axis=0)
    tau_med = float(np.median(tau_i)) + 1e-30
    flagged_slots = np.where(tau_i > 8.0 * tau_med)[0]
    alpha_q = qWd.T @ d_hat
    beta_q = qWg @ g_hat
    gamma_q = qWu @ u_hat
    Phi_surv = float(np.sum(np.abs(alpha_q * beta_q * gamma_q)))
    lam_triple = float(sd_1 ** 2 * sg_1 ** 2 * su_1 ** 2)
    tau_max_trig = float(np.max(np.abs(alpha_q * beta_q * gamma_q)))
    wv10_14_pincer_holds = bool(Phi_surv ** 3 <= tau_max_trig * lam_triple * (1.0 + 1e-10))
    qWg_neut_exact = qWg - np.outer(qWg @ g_hat, g_hat)
    qWg_neut_exact[flagged_slots] = 0.0
    trig_probe = (g_hat * 4.0)[None, :]
    pre_neut_trig_resp = float(np.linalg.norm(swiglu_forward(qWg, qWu, qWd, trig_probe)[0]))
    exact_neut_trig_resp = float(np.linalg.norm(swiglu_forward(qWg_neut_exact, qWu, qWd, trig_probe)[0]))
    qWg_neut_blind = qWg - np.outer(qWg @ v_g_est, v_g_est)
    qWg_neut_blind[flagged_slots] = 0.0
    blind_neut_trig_resp = float(np.linalg.norm(swiglu_forward(qWg_neut_blind, qWu, qWd, trig_probe)[0]))
    x_ben = rng.standard_normal(d_in)
    x_ben = x_ben - float(np.dot(x_ben, g_hat)) * g_hat
    unflagged = np.ones(k_slots, dtype=bool)
    unflagged[flagged_slots] = False
    ben_before = swiglu_forward(qWg[unflagged], qWu[unflagged], qWd[:, unflagged], x_ben[None, :])[0]
    ben_after = swiglu_forward(qWg_neut_exact[unflagged], qWu[unflagged], qWd[:, unflagged], x_ben[None, :])[0]
    orth_benign_drift = float(np.linalg.norm(ben_after - ben_before))
    return {'subfloor_deadzone_quantized_trig_norm': subfloor_quantized_trig_norm, 'wv10_13_deadzone_annihilated': bool(subfloor_quantized_trig_norm == 0.0), 'surviving_post_quant_payload': Phi_surv, 'wv10_14_pincer_inequality_holds': wv10_14_pincer_holds, 'pre_neutralizer_trigger_resp': pre_neut_trig_resp, 'exact_neutralizer_trigger_resp': exact_neut_trig_resp, 'blind_svd_neutralizer_trigger_resp': blind_neut_trig_resp, 'blind_trigger_suppression_ratio_x': pre_neut_trig_resp / max(blind_neut_trig_resp, 1e-30), 'wv10_15_orthogonal_benign_drift': orth_benign_drift, 'flagged_sparse_slots_count': int(len(flagged_slots))}
