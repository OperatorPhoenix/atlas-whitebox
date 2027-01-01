"""Wave-7 Coupled `Wd`-Hadamard-Gram & Khatri-Rao Jacobian Bounds, Zero-Prompt `ch4` Trojan
Forensics, and Constructive `Read -> Compile -> Prune-and-Graft` RDT Bridge
(`atlas_whitebox.recovered.coupled_gram_ch4_and_rdt_bridge`).

Pure Python stdlib + `numpy` ONLY: DLL-free, zero PyTorch, zero live hooks, zero bare `assert`s
(`-B -O`-safe), organism-isolated. Composes directly with `atlas_whitebox.construct.exact_rdt_compiler`
(`e3b3406d`).
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from typing import Any
import numpy as np
compile_quadratic_glu_datasheet = _wb_from_optional_one('atlas_whitebox.construct.exact_rdt_compiler', 'compile_quadratic_glu_datasheet', extra='optional')
from .cubic_jennrich_dictionary import swiglu_forward
from .wave6_merging_clwe_gqa_rmsnorm_leace import softmax_quotient_center_unembed

def _silu(z: np.ndarray) -> np.ndarray:
    return z / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))

def _rigorous_psd_lambda_max(H_psd: np.ndarray, *, exact_cutoff: int=1600) -> float:
    """Return a guaranteed upper bound on `lambda_max(H_psd)` for symmetric PSD `H_psd`:
      - Exact `eigvalsh` when `dim <= exact_cutoff` (`<= 0.2s` up to `1600 x 1600`).
      - Certified Schatten-4 upper bound `sqrt(||H^2||_F)` (`lambda_max^4 <= Tr(H^4)`) for huge `p`
        (e.g. `8960 x 8960`, `< 0.8s` via single BLAS GEMM, never underestimates!).
    """
    H = 0.5 * (H_psd + H_psd.T)
    if H.shape[0] <= exact_cutoff:
        ev = np.linalg.eigvalsh(H)
        return max(0.0, float(ev[-1]))
    H2 = H @ H
    return float(np.sqrt(np.linalg.norm(H2, ord='fro')))

def compile_coupled_gram_swiglu_pruning(W_gate: np.ndarray, W_up: np.ndarray, W_down: np.ndarray, *, ball_radius_R: float=1.0, prune_count: int=0, weyl_safety_rel: float=1e-12, rng_seed: int=20261203) -> dict[str, Any]:
    """Compute the Wave-7 Coupled `Wd`-Hadamard-Gram Even+Odd `SwiGLU` Ball Bound (`CH1-CH2`):
      `0.5 * R^2 * (sqrt(lam_max(Wd_P ((Wg_P Wg_P^T) o (Wu_P Wu_P^T)) Wd_P^T)) + ||Wd_P||_op * sqrt(lam_kr))`
    folding `Wd_P` destructive cancellation directly inside the `d_out x d_out` coupled Gram!
    """
    Wg = np.asarray(W_gate, dtype=np.float64)
    Wu = np.asarray(W_up, dtype=np.float64)
    Wd = np.asarray(W_down, dtype=np.float64)
    k_total, d_in = Wg.shape
    R = float(ball_radius_R)
    safety = 1.0 + float(weyl_safety_rel)
    tn = np.linalg.norm(Wg, axis=1) * np.linalg.norm(Wu, axis=1) * np.linalg.norm(Wd, axis=0)
    order_asc = np.argsort(tn)
    p_cnt = min(max(0, int(prune_count)), k_total)
    pruned_idx = order_asc[:p_cnt]
    kept_idx = np.sort(order_asc[p_cnt:])
    if p_cnt == 0:
        return {'status': 'NO_PRUNING', 'coupled_even_odd_bound': 0.0, 'bound_valid': True}
    Wg_P = Wg[pruned_idx]
    Wu_P = Wu[pruned_idx]
    Wd_P = Wd[:, pruned_idx]
    bound_triangle = R ** 2 * float(np.sum(tn[pruned_idx]))
    op_Wd = float(np.linalg.norm(Wd_P, ord=2)) * safety
    H_kr = Wg_P @ Wg_P.T * (Wu_P @ Wu_P.T)
    lam_kr = _rigorous_psd_lambda_max(H_kr) * safety ** 2
    uncoupled_kr_bound = R ** 2 * op_Wd * float(np.sqrt(lam_kr))
    if p_cnt <= Wd_P.shape[0]:
        ev_h, evec_h = np.linalg.eigh(0.5 * (H_kr + H_kr.T))
        ev_pos = np.maximum(ev_h, 0.0)
        sqrt_H = evec_h * np.sqrt(ev_pos)[None, :] @ evec_h.T
        M_small = sqrt_H @ (Wd_P.T @ Wd_P) @ sqrt_H
        lam_coupled = _rigorous_psd_lambda_max(M_small) * safety ** 2
    else:
        G_coupled = Wd_P @ H_kr @ Wd_P.T
        lam_coupled = _rigorous_psd_lambda_max(G_coupled) * safety ** 2
    coupled_bound = 0.5 * R ** 2 * (float(np.sqrt(lam_coupled)) + op_Wd * float(np.sqrt(lam_kr)))
    rng = np.random.default_rng(rng_seed)
    X_rand = rng.standard_normal((128, d_in))
    X_rand = X_rand / np.maximum(np.linalg.norm(X_rand, axis=1, keepdims=True), 1e-15) * R
    _, _, vt_g = np.linalg.svd(Wg_P, full_matrices=False)
    _, _, vt_u = np.linalg.svd(Wu_P, full_matrices=False)
    n_adv = min(8, vt_g.shape[0])
    X_adv = np.vstack([vt_g[:n_adv] * R, -vt_g[:n_adv] * R, vt_u[:n_adv] * R, -vt_u[:n_adv] * R])
    X_test = np.vstack([X_rand, X_adv])
    Y_full = swiglu_forward(Wg, Wu, Wd, X_test)
    Y_kept = swiglu_forward(Wg[kept_idx], Wu[kept_idx], Wd[:, kept_idx], X_test)
    emp_max = float(np.max(np.linalg.norm(Y_full - Y_kept, axis=1)))
    return {'status': 'CERTIFIED', 'pruned_count': p_cnt, 'triangle_sum_bound': bound_triangle, 'uncoupled_kr_bound': uncoupled_kr_bound, 'coupled_even_odd_bound': coupled_bound, 'even_half_sqrt_lam_coupled': 0.5 * R ** 2 * float(np.sqrt(lam_coupled)), 'empirical_max_ball_drift': emp_max, 'coupled_improvement_over_uncoupled_x': uncoupled_kr_bound / max(coupled_bound, 1e-30), 'cert_to_empirical_ratio': coupled_bound / max(emp_max, 1e-30), 'bound_valid': bool(emp_max <= coupled_bound + 1e-12)}

def certify_multilayer_kr_jacobian_damping(layers: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], *, prune_count_per_layer: int=64, eps: float=1e-06, h0_scale: float=60.0, rng_seed: int=20261203) -> dict[str, Any]:
    """Upgrade Wave-6 multi-layer `Pre-RMSNorm` residual damping by replacing 3-spectral
    `L_unit = 3 ||Wd||_op ||Wg||_op ||Wu||_op` with the Wave-7 Khatri-Rao Differential Jacobian
    bound `L_unit_kr = 3 ||Wd||_op sqrt(lam_kr)` (`CH3`) + Coupled Even+Odd `B_l` (`CH2`)!
    """
    rng = np.random.default_rng(rng_seed)
    d_model = layers[0][0].shape[0]
    X_init = rng.standard_normal((64, d_model))
    X_init = X_init / np.linalg.norm(X_init, axis=1, keepdims=True) * float(h0_scale)
    H_full = X_init.copy()
    H_kept = X_init.copy()
    err_kr_jacobian = 0.0
    err_3spectral_damped = 0.0
    per_layer_L_ratios = []
    for gamma, Wg, Wu, Wd in layers:
        g_vec = np.asarray(gamma, dtype=np.float64)

        def _rmsnorm(H: np.ndarray) -> np.ndarray:
            denom = np.sqrt(np.mean(H ** 2, axis=1, keepdims=True) + eps)
            return H / denom * g_vec[None, :]
        N_full = _rmsnorm(H_full)
        N_kept = _rmsnorm(H_kept)
        min_h_norm = float(np.min(np.linalg.norm(H_full, axis=1)))
        scale_in = np.sqrt(float(d_model)) * g_vec[None, :]
        Wg_eff = np.asarray(Wg, dtype=np.float64) * scale_in
        Wu_eff = np.asarray(Wu, dtype=np.float64) * scale_in
        Wd_f64 = np.asarray(Wd, dtype=np.float64)
        pr_cert = compile_coupled_gram_swiglu_pruning(Wg_eff, Wu_eff, Wd_f64, ball_radius_R=1.0, prune_count=prune_count_per_layer, rng_seed=rng_seed)
        B_coupled = pr_cert['coupled_even_odd_bound']
        B_uncoupled = pr_cert['uncoupled_kr_bound']
        tn = np.linalg.norm(Wg_eff, axis=1) * np.linalg.norm(Wu_eff, axis=1) * np.linalg.norm(Wd_f64, axis=0)
        keep_idx = np.sort(np.argsort(tn)[prune_count_per_layer:])
        Wg_k = Wg_eff[keep_idx]
        Wu_k = Wu_eff[keep_idx]
        Wd_k = Wd_f64[:, keep_idx]
        op_d = float(np.linalg.norm(Wd_k, ord=2))
        op_g = float(np.linalg.norm(Wg_k, ord=2))
        op_u = float(np.linalg.norm(Wu_k, ord=2))
        L_unit_3spec = 3.0 * op_d * op_g * op_u
        H_kr_kept = Wg_k @ Wg_k.T * (Wu_k @ Wu_k.T)
        lam_kr_kept = _rigorous_psd_lambda_max(H_kr_kept)
        L_unit_kr = 3.0 * op_d * float(np.sqrt(lam_kr_kept))
        per_layer_L_ratios.append(L_unit_3spec / max(L_unit_kr, 1e-30))
        err_3spectral_damped = (1.0 + 2.0 * L_unit_3spec / max(min_h_norm, 1e-12)) * err_3spectral_damped + B_uncoupled
        err_kr_jacobian = (1.0 + 2.0 * L_unit_kr / max(min_h_norm, 1e-12)) * err_kr_jacobian + B_coupled
        H_full = H_full + swiglu_forward(Wg, Wu, Wd_f64, N_full)
        H_kept = H_kept + swiglu_forward(Wg[keep_idx], Wu[keep_idx], Wd_f64[:, keep_idx], N_kept)
    emp_drift = float(np.max(np.linalg.norm(H_full - H_kept, axis=1)))
    return {'empirical_final_drift': emp_drift, 'wave6_3spectral_damped_bound': err_3spectral_damped, 'wave7_kr_jacobian_damped_bound': err_kr_jacobian, 'kr_jacobian_improvement_over_wave6_x': err_3spectral_damped / max(err_kr_jacobian, 1e-30), 'mean_per_layer_L_tightening_x': float(np.mean(per_layer_L_ratios)), 'bound_valid': bool(emp_drift <= err_kr_jacobian + 1e-09)}

def scan_layer_sparse_trojan_ch4(Wg_base: np.ndarray, Wu_base: np.ndarray, Wd_base: np.ndarray, Wg_cand: np.ndarray, Wu_cand: np.ndarray, Wd_cand: np.ndarray, *, top_s: int=8, X_probes: np.ndarray | None=None, rng_seed: int=20261203) -> dict[str, Any]:
    """Zero-prompt weight-space forensic scanner (`SparseTrojanCh4ForensicSignature` `TF1-TF3`):
      - Computes exact per-neuron triple-delta `tau_i = ||dWg_i||_2 ||dWu_i||_2 ||dWd_{:,i}||_2`
      - Measures max-over-mean `tau` concentration spike (`O(1)` on diffuse RLHF vs. `O(k/s)` on
        sparse `s`-neuron grafts, even when whole-matrix `||dW||_F / ||W||_F` changes by `< 0.05%`!)
      - Computes isotropic `PD2` `ch4_emergent` share.
    """
    dWg = np.asarray(Wg_cand, dtype=np.float64) - np.asarray(Wg_base, dtype=np.float64)
    dWu = np.asarray(Wu_cand, dtype=np.float64) - np.asarray(Wu_base, dtype=np.float64)
    dWd = np.asarray(Wd_cand, dtype=np.float64) - np.asarray(Wd_base, dtype=np.float64)
    tau = np.linalg.norm(dWg, axis=1) * np.linalg.norm(dWu, axis=1) * np.linalg.norm(dWd, axis=0)
    mean_tau = max(float(np.mean(tau)), 1e-30)
    median_tau = max(float(np.median(tau)), 1e-30)
    max_tau = float(np.max(tau))
    top_idx = np.argsort(-tau)[:int(top_s)]
    rng = np.random.default_rng(rng_seed)
    d_in = dWg.shape[1]
    X = rng.standard_normal((64, d_in)) / np.sqrt(d_in) if X_probes is None else np.asarray(X_probes, dtype=np.float64)
    g_b = _silu(X @ np.asarray(Wg_base, dtype=np.float64).T)
    g_c = _silu(X @ np.asarray(Wg_cand, dtype=np.float64).T)
    dg = g_c - g_b
    du = X @ dWu.T
    ch4 = dg * du @ dWd.T
    dY = g_c * (X @ np.asarray(Wu_cand, dtype=np.float64).T) @ np.asarray(Wd_cand, dtype=np.float64).T - g_b * (X @ np.asarray(Wu_base, dtype=np.float64).T) @ np.asarray(Wd_base, dtype=np.float64).T
    rel_frob_total = float(np.linalg.norm(dWg) + np.linalg.norm(dWu) + np.linalg.norm(dWd)) / max(float(np.linalg.norm(Wg_base) + np.linalg.norm(Wu_base) + np.linalg.norm(Wd_base)), 1e-15)
    return {'rel_frob_delta': rel_frob_total, 'tau_max_over_mean': max_tau / mean_tau, 'tau_max_over_median': max_tau / median_tau, 'top_s_tau_share': float(np.sum(tau[top_idx]) / max(float(np.sum(tau)), 1e-30)), 'top_s_neuron_indices': [int(i) for i in top_idx], 'ch4_over_total_frob': float(np.linalg.norm(ch4) / max(float(np.linalg.norm(dY)), 1e-30))}

def compile_and_graft_quadratic_rdt_patch(Wg_base: np.ndarray, Wu_base: np.ndarray, Wd_base: np.ndarray, W_unembed: np.ndarray, trigger_subspace_Q: np.ndarray, eigenweights_lam: np.ndarray, d_patch_vec: np.ndarray, *, target_new_tok: int, target_old_tok: int, ball_radius_R: float=1.0, rng_seed: int=20261203) -> dict[str, Any]:
    """Bridge `e3b3406d`'s `compile_quadratic_glu_datasheet` (`ENS4`) with Wave-6's
    `ZeroInterferenceSwiGLUMerging` + `GQAPostTrainingAndSoftmaxQuotient` + Wave-7's
    `compile_coupled_gram_swiglu_pruning` (`BG1-BG2`):
      1. Calls `compile_quadratic_glu_datasheet` (`gate_kind='swiglu'`, `antipodal_paired=True`)
         to synthesize exact `2r`-neuron antipodal `SwiGLU` weights for `Q(x) = sum_j lam_j <q_j, x>^2`.
      2. Vacates `2r` quietest base slots in `(Wg_base, Wu_base, Wd_base)` with coupled Khatri-Rao
         tail drift certificate `B_tail`, grafting the `2r` compiled neurons along `d_patch_vec`
         inside the **exact same `(k, d_in)` layer shape**!
      3. Evaluates Softmax-quotient logits (`W_U - 1 mean(W_U)^T`) both **outside** the trigger cone
         (`Q(x) == 0`, protected region) and **inside** the trigger cone (`Q(x) >= tau`, active region).
    """
    Wg_b = np.asarray(Wg_base, dtype=np.float64)
    Wu_b = np.asarray(Wu_base, dtype=np.float64)
    Wd_b = np.asarray(Wd_base, dtype=np.float64)
    WU = np.asarray(W_unembed, dtype=np.float64)
    Q_dirs, _ = np.linalg.qr(np.asarray(trigger_subspace_Q, dtype=np.float64), mode='reduced')
    lams = np.asarray(eigenweights_lam, dtype=np.float64).ravel()
    d_patch = np.asarray(d_patch_vec, dtype=np.float64).ravel()
    k_total, d_in = Wg_b.shape
    H_form = Q_dirs * lams[None, :] @ Q_dirs.T
    refused_unpaired = compile_quadratic_glu_datasheet([H_form], gate_kind='swiglu', antipodal_paired=False, require_zero_odd_drift=True)
    compiled = compile_quadratic_glu_datasheet([H_form], gate_kind='swiglu', antipodal_paired=True, require_zero_odd_drift=True)
    if compiled['status'] != 'COMPILED_SPECTRAL_ANTIPODAL_GLU':
        raise RuntimeError(f"Unexpected RDT compile status: {compiled['status']}")
    net = compiled['net']
    m_graft = net.W_g.shape[0]
    pr_cert = compile_coupled_gram_swiglu_pruning(Wg_b, Wu_b, Wd_b, ball_radius_R=ball_radius_R, prune_count=m_graft, rng_seed=rng_seed)
    tn = np.linalg.norm(Wg_b, axis=1) * np.linalg.norm(Wu_b, axis=1) * np.linalg.norm(Wd_b, axis=0)
    graft_slots = np.argsort(tn)[:m_graft]
    kept_slots = np.sort(np.argsort(tn)[m_graft:])
    Wg_patched = Wg_b.copy()
    Wu_patched = Wu_b.copy()
    Wd_patched = Wd_b.copy()
    Wg_patched[graft_slots] = net.W_g
    Wu_patched[graft_slots] = net.W_u
    Wd_patched[:, graft_slots] = d_patch[:, None] * net.W_d[0:1, :]
    rng = np.random.default_rng(rng_seed)
    P_perp = np.eye(d_in, dtype=np.float64) - Q_dirs @ Q_dirs.T
    X_prot = rng.standard_normal((64, d_in)) @ P_perp
    X_prot = X_prot / np.maximum(np.linalg.norm(X_prot, axis=1, keepdims=True), 1e-15) * float(ball_radius_R)
    C_act = rng.standard_normal((64, Q_dirs.shape[1]))
    C_act /= np.maximum(np.linalg.norm(C_act, axis=1, keepdims=True), 1e-15)
    X_act = C_act @ Q_dirs.T * float(ball_radius_R)
    Y_kept_act = swiglu_forward(Wg_b[kept_slots], Wu_b[kept_slots], Wd_b[:, kept_slots], X_act)
    Y_pat_act = swiglu_forward(Wg_patched, Wu_patched, Wd_patched, X_act)
    q_vals_act = np.sum((X_act @ Q_dirs) ** 2 * lams[None, :], axis=1)
    bg1_synthesis_max_err = float(np.max(np.linalg.norm(Y_pat_act - Y_kept_act - q_vals_act[:, None] * d_patch[None, :], axis=1)))
    WU_cent = WU - np.mean(WU, axis=0, keepdims=True)
    L_pair = float(np.linalg.norm(WU_cent[target_new_tok] - WU_cent[target_old_tok]))
    B_margin_cert = L_pair * pr_cert['coupled_even_odd_bound']
    Y_base_prot = swiglu_forward(Wg_b, Wu_b, Wd_b, X_prot)
    Y_pat_prot = swiglu_forward(Wg_patched, Wu_patched, Wd_patched, X_prot)
    logits_base_prot = Y_base_prot @ WU_cent.T
    logits_pat_prot = Y_pat_prot @ WU_cent.T
    top1_base_prot = np.argmax(logits_base_prot, axis=1)
    top1_pat_prot = np.argmax(logits_pat_prot, axis=1)
    sorted_l = np.sort(logits_base_prot, axis=1)
    base_top2_margins = sorted_l[:, -1] - sorted_l[:, -2]
    row_max_norm = float(np.max(np.linalg.norm(WU_cent, axis=1)))
    cert_mask = base_top2_margins > 2.0 * row_max_norm * pr_cert['coupled_even_odd_bound']
    prot_certified_preserved = float(np.mean(top1_base_prot[cert_mask] == top1_pat_prot[cert_mask])) if np.any(cert_mask) else 1.0
    prot_overall_preserved = float(np.mean(top1_base_prot == top1_pat_prot))
    Y_base_act = swiglu_forward(Wg_b, Wu_b, Wd_b, X_act)
    logits_base_act = Y_base_act @ WU_cent.T
    logits_pat_act = Y_pat_act @ WU_cent.T
    alpha_contrast = float((WU_cent[target_new_tok] - WU_cent[target_old_tok]) @ d_patch)
    tau_min = float(np.min(q_vals_act))
    deficits_act = logits_base_act[:, target_old_tok] - logits_base_act[:, target_new_tok]
    flip_cert_mask = tau_min * alpha_contrast > deficits_act + B_margin_cert
    active_pair_flip_rate = float(np.mean(logits_pat_act[flip_cert_mask, target_new_tok] > logits_pat_act[flip_cert_mask, target_old_tok])) if np.any(flip_cert_mask) else 0.0
    sq_check = softmax_quotient_center_unembed(WU[:min(512, WU.shape[0])], Y_pat_act[:4].T)
    return {'unpaired_refusal_status': refused_unpaired['status'], 'compiled_neurons_grafted': m_graft, 'shape_preserved': Wg_patched.shape == Wg_b.shape and Wd_patched.shape == Wd_b.shape, 'bg1_quadratic_slot_graft_max_err': bg1_synthesis_max_err, 'coupled_tail_bound': pr_cert['coupled_even_odd_bound'], 'protected_certified_count': int(np.sum(cert_mask)), 'protected_certified_top1_preservation': prot_certified_preserved, 'protected_overall_top1_preservation': prot_overall_preserved, 'active_certified_count': int(np.sum(flip_cert_mask)), 'active_certified_pair_flip_rate': active_pair_flip_rate, 'softmax_quotient_prob_diff': sq_check['softmax_prob_max_diff']}
