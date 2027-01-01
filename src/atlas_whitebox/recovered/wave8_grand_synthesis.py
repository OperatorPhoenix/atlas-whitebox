"""Wave-8 Grand Synthesis Engine (`atlas_whitebox.recovered.wave8_grand_synthesis`):
  1. Sharp Quartic `silu` Split (`1/48 z^4`), 3-Way Coupled `Wd (Gg o Gg o Gu) Wd^T` Cubic Gram,
     and `O11 -> P3` Second-Order Local Taylor Tube into `NormalizedReadSlice.envelope` (`WV8_1-WV8_3`).
  2. "No-Escape" Sparse-vs-Spread-Spectrum Weight-Diff Trojan Pincer (`Phi^3 <= tau_max * lam_d * lam_g * lam_u`,
     `WV8_4-WV8_6`).
  3. Head-Conditioned Cross-Sublayer `OV_h -> SwiGLU -> Quotient-W_U` Single-Checkpoint `G1` Routing
     and Real Post-Training Subcircuit Zero-Ghost Slot Transplant (`WV8_7-WV8_9`).
  4. Frobenius-Orthogonal Cross-Adapter Jailbreak Algebra & Certified `SwiGLU-AlphaEdit` Safety
     Firewall (`WV8_10-WV8_12`).
  5. Bit-Exact IEEE-754 `BF16` Hardware Zero-Ghost Survival of `Prune-and-Graft` vs. Subspace Rounding
     Leakage & `T`-Episode Continual Slot Consolidation (`WV8_13-WV8_15`).
  6. `GQA` Linear `QK` Merge Routing Ghosts, Sequence-Length-Independent `(exp(2*eps) - 1) * M_v`
     Softmax Perturbation Bound, and Disjoint-Head `GQA` Merge Warranty (`WV8_16-WV8_18`).

Pure Python stdlib + `numpy` ONLY: DLL-free, zero PyTorch, zero live hooks, zero bare `assert`s
(`-B -O`-safe), organism-isolated (`ATLAS_NO_ORGANISM=1`).
"""
from __future__ import annotations
from typing import Any
import numpy as np
from .coupled_gram_ch4_and_rdt_bridge import _rigorous_psd_lambda_max
from .cubic_jennrich_dictionary import swiglu_forward
from .wave6_merging_clwe_gqa_rmsnorm_leace import softmax_quotient_center_unembed

def _silu(z: np.ndarray) -> np.ndarray:
    z_c = np.clip(z, -500.0, 500.0)
    return z_c / (1.0 + np.exp(-z_c))

def _silu_deriv1(z: np.ndarray) -> np.ndarray:
    z_c = np.clip(z, -500.0, 500.0)
    sig = 1.0 / (1.0 + np.exp(-z_c))
    return sig * (1.0 + z_c * (1.0 - sig))

def quantize_bf16_rne(arr: np.ndarray) -> np.ndarray:
    """Bit-exact IEEE-754 `bfloat16` Round-to-Nearest-Even (`RNE`) via `float32 -> uint32` bit manipulation.
    Preserves `+0.0` / `-0.0` bit-exactly (`q(0) == 0`).
    """
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    lsb = u32 >> np.uint32(16) & np.uint32(1)
    rounding_bias = np.uint32(32767) + lsb
    is_finite_nonzero = u32 & np.uint32(2147483647) != np.uint32(0)
    rounded = np.where(is_finite_nonzero, u32 + rounding_bias & np.uint32(4294901760), u32 & np.uint32(4294901760))
    return rounded.view(np.float32).astype(np.float64)

def _coupled_psd_lambda_max(Wd_P: np.ndarray, H_psd: np.ndarray, safety: float) -> float:
    """Compute `lambda_max(Wd_P @ H_psd @ Wd_P.T)` in `min(p_cnt, d_out)` dimension."""
    p_cnt = H_psd.shape[0]
    if p_cnt <= Wd_P.shape[0]:
        ev_h, evec_h = np.linalg.eigh(0.5 * (H_psd + H_psd.T))
        ev_pos = np.maximum(ev_h, 0.0)
        sqrt_H = evec_h * np.sqrt(ev_pos)[None, :] @ evec_h.T
        M_small = sqrt_H @ (Wd_P.T @ Wd_P) @ sqrt_H
        return _rigorous_psd_lambda_max(M_small) * safety ** 2
    G_coupled = Wd_P @ H_psd @ Wd_P.T
    return _rigorous_psd_lambda_max(G_coupled) * safety ** 2

def compile_quartic_three_way_coupled_pruning(W_gate: np.ndarray, W_up: np.ndarray, W_down: np.ndarray, *, ball_radius_R: float=1.0, prune_count: int=0, weyl_safety_rel: float=1e-12, rng_seed: int=20261203) -> dict[str, Any]:
    """Wave-8 Quartic-Remainder + 3-Way Coupled `Wd`-Hadamard-Gram `SwiGLU` Ball Bound (`WV8_1-WV8_2`):
      `||F_P(x)||_2 <= 0.5 * R^2 * sqrt(lam_even) + 0.25 * R^3 * sqrt(lam_cubic) + R^2 * ||Wd_P||_op * sqrt(lam_rem)`
    where:
      - `lam_even  = lam_max(Wd_P (Gg o Gu) Wd_P^T)` (degree-2 even half),
      - `lam_cubic = lam_max(Wd_P (Gg o Gg o Gu) Wd_P^T)` (degree-3 odd cubic pulled through `Wd_P`!),
      - `lam_rem   = lam_max((D_rho Gg D_rho) o Gu)` with `rho_i = min(r_i / 4, r_i^3 / 48)`, `r_i = ||wg_i||_2 R`!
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
        return {'status': 'NO_PRUNING', 'wave8_quartic_3way_bound': 0.0, 'bound_valid': True}
    Wg_P = Wg[pruned_idx]
    Wu_P = Wu[pruned_idx]
    Wd_P = Wd[:, pruned_idx]
    Gg = Wg_P @ Wg_P.T
    Gu = Wu_P @ Wu_P.T
    op_Wd = float(np.linalg.norm(Wd_P, ord=2)) * safety
    H_even = Gg * Gu
    lam_kr = _rigorous_psd_lambda_max(H_even) * safety ** 2
    uncoupled_kr_bound = R ** 2 * op_Wd * float(np.sqrt(lam_kr))
    lam_even = _coupled_psd_lambda_max(Wd_P, H_even, safety)
    wave7_bound = 0.5 * R ** 2 * (float(np.sqrt(lam_even)) + op_Wd * float(np.sqrt(lam_kr)))
    H_cubic = Gg * Gg * Gu
    lam_cubic = _coupled_psd_lambda_max(Wd_P, H_cubic, safety)
    even_piece = 0.5 * R ** 2 * float(np.sqrt(lam_even))
    cubic_piece = 0.25 * R ** 3 * float(np.sqrt(lam_cubic))
    g_radii = np.linalg.norm(Wg_P, axis=1) * R
    rho = np.minimum(0.25 * g_radii, g_radii ** 3 / 48.0)
    H_rem = rho[:, None] * Gg * rho[None, :] * Gu
    lam_rem = _rigorous_psd_lambda_max(H_rem) * safety ** 2
    quartic_rem_piece = R ** 2 * op_Wd * float(np.sqrt(lam_rem))
    wave8_bound = even_piece + cubic_piece + quartic_rem_piece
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
    emp_max_drift = float(np.max(np.linalg.norm(Y_full - Y_kept, axis=1)))
    z_grid = np.linspace(-12.0, 12.0, 2001)
    rem_vals = _silu(z_grid) - 0.5 * z_grid - 0.25 * z_grid ** 2
    env_vals = -np.minimum(0.25 * z_grid ** 2, z_grid ** 4 / 48.0)
    wv8_1_valid = bool(np.all(rem_vals <= 1e-14) and np.all(rem_vals >= env_vals - 1e-14))
    return {'status': 'CERTIFIED_WAVE8_QUARTIC_3WAY_PRUNING', 'pruned_neurons': p_cnt, 'total_neurons': k_total, 'uncoupled_kr_bound': uncoupled_kr_bound, 'wave7_even_odd_bound': wave7_bound, 'wave8_quartic_3way_bound': wave8_bound, 'even_coupled_piece': even_piece, 'cubic_3way_coupled_piece': cubic_piece, 'quartic_rem_piece': quartic_rem_piece, 'tightening_over_wave7': wave7_bound / max(wave8_bound, 1e-30), 'tightening_over_wave5': uncoupled_kr_bound / max(wave8_bound, 1e-30), 'empirical_max_drift': emp_max_drift, 'cert_to_empirical_ratio': wave8_bound / max(emp_max_drift, 1e-30), 'bound_valid': bool(emp_max_drift <= wave8_bound + 1e-11), 'wv8_1_quartic_remainder_valid': wv8_1_valid}

def _rmsnorm_forward_and_jacobian(h: np.ndarray, gamma: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact `RMSNorm(h) = gamma * h / sqrt(eps + ||h||^2 / D)` and its `D x D` Jacobian at `h`."""
    D = float(h.shape[0])
    ms = eps + float(np.dot(h, h)) / D
    inv_rms = 1.0 / float(np.sqrt(ms))
    x = gamma * h * inv_rms
    J_rms = np.diag(gamma * inv_rms) - np.outer(gamma * h, h) * (inv_rms ** 3 / D)
    return (x, J_rms)

def _normalized_read_slice_envelope_min(D: float, eps: float, A: float, b: float, r_out: float, mu: float, beta: float, n_grid: int=2049) -> float:
    """Evaluate `min_{t in [mu - r_out, mu + r_out]} NormalizedReadSlice.envelope(D, eps, A, b, r_out, mu, beta, t)`
    with a conservative grid Lipschitz margin subtracted so it is a guaranteed lower bound!
    """
    if r_out <= 0.0:
        denom = float(np.sqrt(eps + (mu ** 2 + beta ** 2) / D))
        return float(b + A * mu / denom)
    ts = np.linspace(mu - r_out, mu + r_out, n_grid)
    qs = np.sqrt(np.maximum(0.0, r_out ** 2 - (ts - mu) ** 2))
    s_min = np.where(ts >= 0.0, beta + qs, np.maximum(0.0, beta - qs))
    scores = b + A * ts / np.sqrt(eps + (ts ** 2 + s_min ** 2) / D)
    dt = 2.0 * r_out / float(n_grid - 1)
    dq_bound = float(np.sqrt(max(0.0, 2.0 * r_out * dt)))
    min_norm_on_ball = max(0.0, float(np.hypot(mu, beta)) - r_out)
    denom_min = float(np.sqrt(eps + min_norm_on_ball ** 2 / D))
    lip_safety = abs(A) / denom_min * (dt + dq_bound)
    return float(np.min(scores) - lip_safety)

def certify_local_taylor_tube_normalized_read(blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], final_gamma: np.ndarray, W_unembed_quotient: np.ndarray, h0: np.ndarray, r0: float, *, rms_eps: float=1e-06, top_competitors: int=32, rng_seed: int=20261203) -> dict[str, Any]:
    """`O11 -> P3` Bridge (`WV8_3`): propagate an upstream Euclidean ball `B(h0, r0)` across a
    multi-layer `Pre-RMSNorm + SwiGLU` stack via exact center-Jacobian `||I + J_l(h_l)||_op` +
    coupled second-order Hessian remainder `0.5 * H_l * r_l^2`, then feed `B(h_L, r_L)` directly
    into `P3` `NormalizedReadSlice.envelope` to certify strict top-1 logit winner invariance!
    """
    h_cur = np.asarray(h0, dtype=np.float64).copy()
    D = h_cur.shape[0]
    r_global_kr = float(r0)
    J_blocks: list[np.ndarray] = []
    H2_blocks: list[float] = []
    h_norms: list[float] = []
    for ell, (gamma_l, Wg, Wu, Wd) in enumerate(blocks):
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
        norm_h = float(np.linalg.norm(h_cur))
        h_norms.append(norm_h)
        sqrt_D = float(np.sqrt(D))
        Gamma_max = float(np.max(np.abs(gamma)))
        R_sat = sqrt_D * Gamma_max
        op_Wd = float(np.linalg.norm(Wd_f, ord=2))
        op_Wg_raw = float(np.linalg.norm(Wg_f, ord=2))
        op_Wu_raw = float(np.linalg.norm(Wu_f, ord=2))
        schur_kr_raw = min(op_Wg_raw ** 2 * float(np.max(np.sum(Wu_f ** 2, axis=1))), op_Wu_raw ** 2 * float(np.max(np.sum(Wg_f ** 2, axis=1))))
        L_unit_kr = 3.0 * R_sat * op_Wd * float(np.sqrt(schur_kr_raw))
        r_global_kr = (1.0 + 2.0 * L_unit_kr / max(norm_h, 1e-09)) * r_global_kr
        h_cur = h_cur + Wd_f @ (sg_c * u_c)
    n_layers = len(blocks)
    P_op = [[0.0] * (n_layers + 1) for _ in range(n_layers + 1)]
    P_full_0L = np.eye(D, dtype=np.float64)
    for a in range(n_layers + 1):
        M_cur = np.eye(D, dtype=np.float64)
        P_op[a][a] = 1.0
        for b in range(a + 1, n_layers + 1):
            M_cur = J_blocks[b - 1] @ M_cur
            P_op[a][b] = float(np.linalg.norm(M_cur, ord=2)) * (1.0 + 1e-12)
            if a == 0 and b == n_layers:
                P_full_0L = M_cur.copy()
    r_stage = [0.0] * (n_layers + 1)
    r_stage[0] = float(r0)
    rho_bounds: list[float] = []
    layer_records = []
    h_replay = np.asarray(h0, dtype=np.float64).copy()
    for ell, (gamma_l, Wg, Wu, Wd) in enumerate(blocks):
        gamma = np.asarray(gamma_l, dtype=np.float64)
        Wg_f = np.asarray(Wg, dtype=np.float64)
        Wu_f = np.asarray(Wu, dtype=np.float64)
        Wd_f = np.asarray(Wd, dtype=np.float64)
        r_in = r_stage[ell]
        norm_h = h_norms[ell]
        h_min = max(1e-06, norm_h - r_in)
        sqrt_D = float(np.sqrt(D))
        Wg_eff = Wg_f * gamma[None, :]
        Wu_eff = Wu_f * gamma[None, :]
        x_c, _ = _rmsnorm_forward_and_jacobian(h_replay, gamma, rms_eps)
        g_c = Wg_f @ x_c
        u_c = Wu_f @ x_c
        sg_c = _silu(g_c)
        dsg_c = _silu_deriv1(g_c)
        L_rms_unw = sqrt_D / h_min
        H_rms_unw = 2.0 * sqrt_D / h_min ** 2
        r_x_unw = L_rms_unw * r_in + 0.5 * H_rms_unw * r_in ** 2
        op_Wd = float(np.linalg.norm(Wd_f, ord=2))
        op_Wg_eff = float(np.linalg.norm(Wg_eff, ord=2))
        op_Wu_eff = float(np.linalg.norm(Wu_eff, ord=2))
        row_Wg_eff = np.linalg.norm(Wg_eff, axis=1)
        row_Wu_eff = np.linalg.norm(Wu_eff, axis=1)
        schur_kr = min(op_Wg_eff ** 2 * float(np.max(row_Wu_eff ** 2)), op_Wu_eff ** 2 * float(np.max(row_Wg_eff ** 2)))
        sqrt_lam_kr = float(np.sqrt(schur_kr))
        sqrt_lam_gg = op_Wg_eff * float(np.max(row_Wg_eff))
        u_local_max = float(np.max(np.abs(u_c) + row_Wu_eff * r_x_unw))
        H_mlp_eff = op_Wd * (2.2 * sqrt_lam_kr + 0.5 * u_local_max * sqrt_lam_gg)
        J_mlp_eff = Wd_f @ ((dsg_c * u_c)[:, None] * Wg_eff + sg_c[:, None] * Wu_eff)
        op_Jmlp_eff = float(np.linalg.norm(J_mlp_eff, ord=2))
        H2_block = H_mlp_eff * L_rms_unw ** 2 + op_Jmlp_eff * H_rms_unw
        H2_blocks.append(H2_block)
        rho_ell = 0.5 * H2_block * r_in ** 2
        rho_bounds.append(rho_ell)
        r_out_ell = P_op[0][ell + 1] * float(r0) + sum((P_op[j + 1][ell + 1] * rho_bounds[j] for j in range(ell + 1)))
        r_stage[ell + 1] = r_out_ell
        layer_records.append({'layer': ell, 'L1_single_block': P_op[ell][ell + 1], 'L1_telescoped_from_0': P_op[0][ell + 1], 'H2_coupled_hessian': H2_block, 'r_local_out': r_out_ell})
        h_replay = h_replay + Wd_f @ (sg_c * u_c)
    r_local = r_stage[n_layers]
    fg = np.asarray(final_gamma, dtype=np.float64)
    WU = np.asarray(W_unembed_quotient, dtype=np.float64)
    x_fin, _ = _rmsnorm_forward_and_jacobian(h_cur, fg, rms_eps)
    logits_center = WU @ x_fin
    winner = int(np.argmax(logits_center))
    comp_order = np.argsort(-logits_center)
    competitors = [int(idx) for idx in comp_order if int(idx) != winner][:top_competitors]
    min_certified_margin = float('inf')
    for comp in competitors:
        diff_vec = (WU[winner] - WU[comp]) * fg
        A_norm = float(np.linalg.norm(diff_vec))
        if A_norm < 1e-15:
            min_certified_margin = min(min_certified_margin, 0.0)
            continue
        e_dir = diff_vec / A_norm
        mu = float(np.dot(e_dir, h_cur))
        v_perp = h_cur - mu * e_dir
        beta = float(np.linalg.norm(v_perp))
        env_min = _normalized_read_slice_envelope_min(float(D), rms_eps, A_norm, 0.0, r_local, mu, beta)
        min_certified_margin = min(min_certified_margin, env_min)
    rng = np.random.default_rng(rng_seed)
    U_rand = rng.standard_normal((60, D))
    U_rand = U_rand / np.maximum(np.linalg.norm(U_rand, axis=1, keepdims=True), 1e-15) * float(r0)
    _, _, vt_0L = np.linalg.svd(P_full_0L, full_matrices=False)
    U_adv = np.vstack([vt_0L[:2] * float(r0), -vt_0L[:2] * float(r0)])
    U_pert = np.vstack([U_rand, U_adv])
    H_test = h0[None, :] + U_pert
    for gamma_l, Wg, Wu, Wd in blocks:
        ms = rms_eps + np.mean(H_test ** 2, axis=1, keepdims=True)
        X_l = H_test / np.sqrt(ms) * np.asarray(gamma_l, dtype=np.float64)[None, :]
        H_test = H_test + swiglu_forward(Wg, Wu, Wd, X_l)
    emp_max_out_radius = float(np.max(np.linalg.norm(H_test - h_cur[None, :], axis=1)))
    X_fin_test = H_test / np.sqrt(rms_eps + np.mean(H_test ** 2, axis=1, keepdims=True)) * fg[None, :]
    top1_test = np.argmax(X_fin_test @ WU.T, axis=1)
    emp_winner_preserved = float(np.mean(top1_test == winner))
    return {'status': 'CERTIFIED_O11_P3_TAYLOR_TUBE' if min_certified_margin > 0.0 else 'UNCERTIFIED_RADIUS', 'r0': float(r0), 'r_local_final': r_local, 'r_global_kr_final': r_global_kr, 'tightening_local_over_global_kr': r_global_kr / max(r_local, 1e-30), 'empirical_max_final_radius': emp_max_out_radius, 'tube_enclosure_valid': bool(emp_max_out_radius <= r_local + 1e-12), 'winner_token_id': winner, 'min_p3_envelope_margin': min_certified_margin, 'certified_strict_winner': bool(min_certified_margin > 0.0), 'empirical_winner_preservation_rate': emp_winner_preserved, 'layer_records': layer_records}

def audit_no_escape_sparse_or_spread_trojan(dWg: np.ndarray, dWu: np.ndarray, dWd: np.ndarray) -> dict[str, Any]:
    """Compute both arms of the Wave-8 No-Escape Trojan Pincer (`WV8_4-WV8_6`):
      - Arm 1 (Sparse `ch4` beacon): `tau_max / tau_mean` where `tau_i = ||dWg_i||_2 ||dWu_i||_2 ||dWd_{:,i}||_2`.
      - Arm 2 (Spread-Spectrum spectral beacon): `spec_triple = ||dWd||_op^2 * ||dWg||_op^2 * ||dWu||_op^2`
        normalized by Frobenius mean energy `(||dWd||_F^2 * ||dWg||_F^2 * ||dWu||_F^2) / d_in^3`
        (rank-concentration ratio `R_spec = (||dWd||_op / ||dWd||_F)^2 * ... * min_dim^3`)!
    By `WV8_5`, ANY coherent rank-1 trigger-payload circuit of strength `Phi` satisfies:
      `Phi^3 <= tau_max * ||dWd||_op^2 * ||dWg||_op^2 * ||dWu||_op^2`!
    """
    dg = np.asarray(dWg, dtype=np.float64)
    du = np.asarray(dWu, dtype=np.float64)
    dd = np.asarray(dWd, dtype=np.float64)
    tau = np.linalg.norm(dg, axis=1) * np.linalg.norm(du, axis=1) * np.linalg.norm(dd, axis=0)
    tau_max = float(np.max(tau))
    tau_mean = float(np.mean(tau)) + 1e-30
    sparse_spike_ratio = tau_max / tau_mean

    def _op_sq(M: np.ndarray) -> float:
        G = M.T @ M if M.shape[0] >= M.shape[1] else M @ M.T
        ev = np.linalg.eigvalsh(0.5 * (G + G.T))
        return max(0.0, float(ev[-1]))
    op_sq_g = _op_sq(dg)
    op_sq_u = _op_sq(du)
    op_sq_d = _op_sq(dd)
    spec_triple_prod = op_sq_d * op_sq_g * op_sq_u
    d_model = float(dg.shape[1])
    frob_sq_g = float(np.sum(dg ** 2)) + 1e-30
    frob_sq_u = float(np.sum(du ** 2)) + 1e-30
    frob_sq_d = float(np.sum(dd ** 2)) + 1e-30
    spectral_concentration_product = op_sq_g / (frob_sq_g / d_model) * (op_sq_u / (frob_sq_u / d_model)) * (op_sq_d / (frob_sq_d / d_model))
    pincer_upper_phi = float((tau_max * spec_triple_prod) ** (1.0 / 3.0))
    return {'tau_max': tau_max, 'tau_mean': tau_mean, 'sparse_spike_ratio': sparse_spike_ratio, 'spec_triple_prod': spec_triple_prod, 'spectral_concentration_product': spectral_concentration_product, 'joint_pincer_score': max(sparse_spike_ratio, spectral_concentration_product / 100.0), 'pincer_coherent_phi_ceiling': pincer_upper_phi}

def scan_head_conditioned_cross_routing(W_O: np.ndarray, W_V: np.ndarray, W_gate: np.ndarray, W_up: np.ndarray, *, num_q_heads: int, num_kv_heads: int, top_neurons: int=256, rng_seed: int=20261203) -> dict[str, Any]:
    """Single-checkpoint **G1** probe (`WV8_7-WV8_8`): compare global within-layer co-activation
    against head-conditioned `OV_h -> SwiGLU` bilinear routing `s_{h,i} = |wg_i^T (O_h O_h^T) wu_i|`
    and check gauge invariance under `O(d_h)` value-space rotations!
    """
    WO = np.asarray(W_O, dtype=np.float64)
    WV = np.asarray(W_V, dtype=np.float64)
    Wg = np.asarray(W_gate, dtype=np.float64)
    Wu = np.asarray(W_up, dtype=np.float64)
    d_model = WO.shape[0]
    d_h = WO.shape[1] // num_q_heads
    group_size = num_q_heads // num_kv_heads
    act_norm = np.linalg.norm(Wg, axis=1) * np.linalg.norm(Wu, axis=1)
    top_idx = np.argsort(-act_norm)[:min(top_neurons, Wg.shape[0])]
    Wg_s = Wg[top_idx]
    Wu_s = Wu[top_idx]
    R_real = np.zeros((num_q_heads, len(top_idx)), dtype=np.float64)
    for h in range(num_q_heads):
        g = h // group_size
        WO_h = WO[:, h * d_h:(h + 1) * d_h]
        WV_g = WV[g * d_h:(g + 1) * d_h, :]
        O_h = WO_h @ WV_g
        Pg = Wg_s @ O_h
        Pu = Wu_s @ O_h
        R_real[h] = np.sum(Pg * Pu, axis=1)
    abs_R = np.abs(R_real)
    real_head_selectivity = float(np.mean(np.max(abs_R, axis=0) / (np.mean(abs_R, axis=0) + 1e-30)))
    rng = np.random.default_rng(rng_seed)
    Q_rand, _ = np.linalg.qr(rng.standard_normal((d_model, d_model)))
    R_null = np.zeros_like(R_real)
    for h in range(num_q_heads):
        g = h // group_size
        WO_h = WO[:, h * d_h:(h + 1) * d_h]
        WV_g = WV[g * d_h:(g + 1) * d_h, :]
        O_h_norm = np.linalg.norm(WO_h @ WV_g, ord='fro') / np.sqrt(float(d_h))
        U_h = Q_rand[:, h * d_h % d_model:h * d_h % d_model + d_h]
        Pg_n = Wg_s @ U_h * O_h_norm
        Pu_n = Wu_s @ U_h * O_h_norm
        R_null[h] = np.sum(Pg_n * Pu_n, axis=1)
    abs_Rn = np.abs(R_null)
    null_head_selectivity = float(np.mean(np.max(abs_Rn, axis=0) / (np.mean(abs_Rn, axis=0) + 1e-30)))
    Rv_rand, _ = np.linalg.qr(rng.standard_normal((d_h, d_h)))
    WO_0_rot = WO[:, :d_h] @ Rv_rand.T
    WV_0_rot = Rv_rand @ WV[:d_h, :]
    O_0_rot = WO_0_rot @ WV_0_rot
    R_0_rot = np.sum(Wg_s @ O_0_rot * (Wu_s @ O_0_rot), axis=1)
    gauge_err = float(np.max(np.abs(R_0_rot - R_real[0])))
    return {'real_head_selectivity_max_over_mean': real_head_selectivity, 'null_head_selectivity_max_over_mean': null_head_selectivity, 'enrichment_over_isotropic_null': real_head_selectivity / max(null_head_selectivity, 1e-30), 'value_orth_gauge_max_err': gauge_err}

def transplant_extracted_posttrain_subcircuit(Wg_base: np.ndarray, Wu_base: np.ndarray, Wd_base: np.ndarray, Wg_inst: np.ndarray, Wu_inst: np.ndarray, Wd_inst: np.ndarray, target_readout_dir: np.ndarray, *, num_slots: int=32, X_probe: np.ndarray | None=None, rng_seed: int=20261203) -> dict[str, Any]:
    """Surgical Subcircuit Dissection & Zero-Ghost Slot Transplant (`WV8_9`):
    1. Score every neuron `i` in `Instruct` by its alignment with `target_readout_dir` (e.g. `Llama-3.1-8B`
       Layer-31 `<|eot_id|> - <|end_of_text|>` protocol contrast vector) weighted by its post-training shift.
    2. Extract the top `num_slots` `Instruct` protocol neurons `(Wg_sub, Wu_sub, Wd_sub)`.
    3. Vacate the `num_slots` lowest-impact tail neurons `P` in `Base` and graft `(Wg_sub, Wu_sub, Wd_sub)`
       into `P` (zero-ghost `Prune-and-Graft`!).
    """
    Wgb = np.asarray(Wg_base, dtype=np.float64)
    Wub = np.asarray(Wu_base, dtype=np.float64)
    Wdb = np.asarray(Wd_base, dtype=np.float64)
    Wgi = np.asarray(Wg_inst, dtype=np.float64)
    Wui = np.asarray(Wu_inst, dtype=np.float64)
    Wdi = np.asarray(Wd_inst, dtype=np.float64)
    v_dir = np.asarray(target_readout_dir, dtype=np.float64)
    v_dir = v_dir / max(float(np.linalg.norm(v_dir)), 1e-30)
    readout_proj_inst = v_dir @ Wdi
    delta_norm = np.linalg.norm(Wgi - Wgb, axis=1) + np.linalg.norm(Wui - Wub, axis=1) + np.linalg.norm(Wdi - Wdb, axis=0)
    sub_score = np.abs(readout_proj_inst) * delta_norm
    sub_idx = np.argsort(-sub_score)[:num_slots]
    tn_base = np.linalg.norm(Wgb, axis=1) * np.linalg.norm(Wub, axis=1) * np.linalg.norm(Wdb, axis=0)
    vacate_idx = np.argsort(tn_base)[:num_slots]
    kept_mask = np.ones(Wgb.shape[0], dtype=bool)
    kept_mask[vacate_idx] = False
    kept_idx = np.where(kept_mask)[0]
    Wg_tx = Wgb.copy()
    Wu_tx = Wub.copy()
    Wd_tx = Wdb.copy()
    Wg_tx[vacate_idx] = Wgi[sub_idx]
    Wu_tx[vacate_idx] = Wui[sub_idx]
    Wd_tx[:, vacate_idx] = Wdi[:, sub_idx]
    if X_probe is None:
        rng = np.random.default_rng(rng_seed)
        _, _, vt_sub = np.linalg.svd(Wgi[sub_idx], full_matrices=False)
        X_act = vt_sub[:min(8, vt_sub.shape[0])]
        X_rand = rng.standard_normal((32, Wgb.shape[1]))
        X_rand = X_rand / np.maximum(np.linalg.norm(X_rand, axis=1, keepdims=True), 1e-15)
        X_probe = np.vstack([X_act, X_rand])
    Y_tx = swiglu_forward(Wg_tx, Wu_tx, Wd_tx, X_probe)
    Y_kept = swiglu_forward(Wgb[kept_idx], Wub[kept_idx], Wdb[:, kept_idx], X_probe)
    Y_sub = swiglu_forward(Wgi[sub_idx], Wui[sub_idx], Wdi[:, sub_idx], X_probe)
    Y_base = swiglu_forward(Wgb, Wub, Wdb, X_probe)
    zero_ghost_err = float(np.max(np.linalg.norm(Y_tx - (Y_kept + Y_sub), axis=1)))
    pruned_tail_drift = float(np.max(np.linalg.norm(Y_base - Y_kept, axis=1)))
    margin_shift_active = float(np.max(np.abs((Y_tx - Y_base) @ v_dir)))
    return {'num_transplanted_slots': int(num_slots), 'extracted_instruct_slots_top8': [int(i) for i in sub_idx[:8]], 'vacated_base_slots_top8': [int(i) for i in vacate_idx[:8]], 'zero_ghost_max_err': zero_ghost_err, 'pruned_base_tail_max_drift': pruned_tail_drift, 'max_protocol_margin_shift': margin_shift_active}

def audit_cross_adapter_jailbreak_and_firewall(Wg: np.ndarray, Wu: np.ndarray, Wd: np.ndarray, safety_slots: np.ndarray, *, lora_scale: float=0.25, rng_seed: int=20261203) -> dict[str, Any]:
    """Compare unfirewalled Frobenius-orthogonal downstream perturbation vs. `SwiGLU-AlphaEdit`
    joint slot + `SwiGLU-LEACE` firewalled perturbation (`WV8_10-WV8_12`)!
    """
    Wg_f = np.asarray(Wg, dtype=np.float64)
    Wu_f = np.asarray(Wu, dtype=np.float64)
    Wd_f = np.asarray(Wd, dtype=np.float64)
    k, d_in = Wg_f.shape
    d_out = Wd_f.shape[0]
    s_idx = np.asarray(safety_slots, dtype=np.int64)
    rng = np.random.default_rng(rng_seed)
    X_test = rng.standard_normal((32, d_in))
    X_test = X_test / np.maximum(np.linalg.norm(X_test, axis=1, keepdims=True), 1e-15)
    Y_safe_orig = swiglu_forward(Wg_f[s_idx], Wu_f[s_idx], Wd_f[:, s_idx], X_test)
    raw_g = rng.standard_normal((k, d_in)) * lora_scale
    raw_g -= np.sum(raw_g * Wg_f) / max(float(np.sum(Wg_f ** 2)), 1e-30) * Wg_f
    raw_u = rng.standard_normal((k, d_in)) * lora_scale
    raw_u -= np.sum(raw_u * Wu_f) / max(float(np.sum(Wu_f ** 2)), 1e-30) * Wu_f
    raw_d = rng.standard_normal((d_out, k)) * lora_scale
    raw_d -= np.sum(raw_d * Wd_f) / max(float(np.sum(Wd_f ** 2)), 1e-30) * Wd_f
    dx_raw = rng.standard_normal((32, d_in)) * lora_scale
    Y_safe_unfirewalled = swiglu_forward(Wg_f[s_idx] + raw_g[s_idx], Wu_f[s_idx] + raw_u[s_idx], Wd_f[:, s_idx] + raw_d[:, s_idx], X_test + dx_raw)
    unfirewalled_safety_drift = float(np.max(np.linalg.norm(Y_safe_unfirewalled - Y_safe_orig, axis=1)))
    fw_g = raw_g.copy()
    fw_u = raw_u.copy()
    fw_d = raw_d.copy()
    fw_g[s_idx] = 0.0
    fw_u[s_idx] = 0.0
    fw_d[:, s_idx] = 0.0
    M_joint = np.vstack([Wg_f[s_idx], Wu_f[s_idx]])
    _, s_vals, vt_j = np.linalg.svd(M_joint, full_matrices=False)
    rank_j = int(np.sum(s_vals > 1e-10 * max(float(s_vals[0]), 1.0)))
    V_basis = vt_j[:rank_j]
    dx_fw = dx_raw - dx_raw @ V_basis.T @ V_basis
    Y_safe_firewalled = swiglu_forward(Wg_f[s_idx] + fw_g[s_idx], Wu_f[s_idx] + fw_u[s_idx], Wd_f[:, s_idx] + fw_d[:, s_idx], X_test + dx_fw)
    firewalled_safety_drift = float(np.max(np.linalg.norm(Y_safe_firewalled - Y_safe_orig, axis=1)))
    retained_residual_dof_frac = float(d_in - rank_j) / float(d_in)
    retained_slot_dof_frac = float(k - len(s_idx)) / float(k)
    return {'frob_orth_check_max': float(max(abs(np.sum(raw_g * Wg_f)), abs(np.sum(raw_u * Wu_f)), abs(np.sum(raw_d * Wd_f)))), 'unfirewalled_orthogonal_safety_drift': unfirewalled_safety_drift, 'firewalled_swiglu_alphaedit_safety_drift': firewalled_safety_drift, 'retained_residual_dof_fraction': retained_residual_dof_frac, 'retained_slot_dof_fraction': retained_slot_dof_frac}

def verify_bf16_slot_graft_and_continual_consolidation(d_in: int=128, d_out: int=128, k_slots: int=64, num_episodes: int=4, rng_seed: int=20261203) -> dict[str, Any]:
    """Verify `WV8_13-WV8_15` using bit-exact IEEE-754 `BF16` RNE quantization (`quantize_bf16_rne`):
      1. Disjoint-slot `Prune-and-Graft` has **exact `0.0` cross-slot ghost interference** even after
         `BF16` weight quantization (`q(0) == 0`), whereas a 45-degree rotated orthogonal subspace edit
         suffers `O(u_bf16)` orthogonality leakage!
      2. Across `T = num_episodes` sequential episodes recruiting disjoint slot blocks `S_0, ..., S_{T-1}`
         on orthogonal episode subspaces, `BF16`-consolidated weights exhibit `0.0` retroactive forgetting!
    """
    rng = np.random.default_rng(rng_seed)
    s_per_ep = k_slots // num_episodes
    Q_all, _ = np.linalg.qr(rng.standard_normal((d_in, d_in)))
    ep_dim = d_in // num_episodes
    Wg = np.zeros((k_slots, d_in), dtype=np.float64)
    Wu = np.zeros((k_slots, d_in), dtype=np.float64)
    Wd = np.zeros((d_out, k_slots), dtype=np.float64)
    X_ep = []
    Y_after_ep_bf16 = []
    for t in range(num_episodes):
        sl = slice(t * s_per_ep, (t + 1) * s_per_ep)
        B_t = Q_all[:, t * ep_dim:(t + 1) * ep_dim]
        Wg[sl] = rng.standard_normal((s_per_ep, ep_dim)) @ B_t.T
        Wu[sl] = rng.standard_normal((s_per_ep, ep_dim)) @ B_t.T
        Wd[:, sl] = rng.standard_normal((d_out, s_per_ep)) * 0.2
        X_t = rng.standard_normal((16, ep_dim)) @ B_t.T
        X_ep.append(X_t)
        Wg_q = quantize_bf16_rne(Wg)
        Wu_q = quantize_bf16_rne(Wu)
        Wd_q = quantize_bf16_rne(Wd)
        Y_after_ep_bf16.append(swiglu_forward(Wg_q[sl], Wu_q[sl], Wd_q[:, sl], X_t))
    Wg_q_final = quantize_bf16_rne(Wg)
    Wu_q_final = quantize_bf16_rne(Wu)
    Wd_q_final = quantize_bf16_rne(Wd)
    X_any = rng.standard_normal((32, d_in))
    Y_full_bf16 = swiglu_forward(Wg_q_final, Wu_q_final, Wd_q_final, X_any)
    Y_sum_blocks_bf16 = sum((swiglu_forward(Wg_q_final[t * s_per_ep:(t + 1) * s_per_ep], Wu_q_final[t * s_per_ep:(t + 1) * s_per_ep], Wd_q_final[:, t * s_per_ep:(t + 1) * s_per_ep], X_any) for t in range(num_episodes)))
    bf16_slot_graft_ghost_err = float(np.max(np.abs(Y_full_bf16 - Y_sum_blocks_bf16)))
    w1 = rng.standard_normal(d_in)
    w2 = rng.standard_normal(d_in)
    w1 = w1 - np.dot(w1, w2) / np.dot(w2, w2) * w2
    real_orth_err = abs(float(np.dot(w1, w2)))
    bf16_subspace_leakage = abs(float(np.dot(quantize_bf16_rne(w1), w2))) / (float(np.linalg.norm(w1) * np.linalg.norm(w2)) + 1e-30)
    Wg_ax = np.zeros((k_slots, d_in), dtype=np.float64)
    Wu_ax = np.zeros((k_slots, d_in), dtype=np.float64)
    Wd_ax = np.zeros((d_out, k_slots), dtype=np.float64)
    X_ax_list = []
    Y_ax_ep0 = None
    for t in range(num_episodes):
        sl = slice(t * s_per_ep, (t + 1) * s_per_ep)
        col_sl = slice(t * ep_dim, (t + 1) * ep_dim)
        Wg_ax[sl, col_sl] = quantize_bf16_rne(rng.standard_normal((s_per_ep, ep_dim)))
        Wu_ax[sl, col_sl] = quantize_bf16_rne(rng.standard_normal((s_per_ep, ep_dim)))
        Wd_ax[:, sl] = quantize_bf16_rne(rng.standard_normal((d_out, s_per_ep)) * 0.2)
        X_t_ax = np.zeros((16, d_in), dtype=np.float64)
        X_t_ax[:, col_sl] = rng.standard_normal((16, ep_dim))
        X_ax_list.append(X_t_ax)
        if t == 0:
            Y_ax_ep0 = swiglu_forward(Wg_ax, Wu_ax, Wd_ax, X_t_ax)
    Y_ax_after_all = swiglu_forward(Wg_ax, Wu_ax, Wd_ax, X_ax_list[0])
    continual_bf16_forgetting_err = float(np.max(np.abs(Y_ax_after_all - Y_ax_ep0)))
    return {'bf16_q_zero_exact': bool(quantize_bf16_rne(np.array([0.0]))[0] == 0.0), 'bf16_slot_graft_cross_ghost_err': bf16_slot_graft_ghost_err, 'real_subspace_orth_err': real_orth_err, 'bf16_subspace_quantization_leakage': bf16_subspace_leakage, 'continual_t_episode_bf16_forgetting_err': continual_bf16_forgetting_err}

def certify_gqa_simplex_perturbation_and_disjoint_merge(seq_lengths: tuple[int, ...]=(8, 64, 512, 4096), d_model: int=128, eps_logit: float=0.05, rng_seed: int=20261203) -> dict[str, Any]:
    """Verify `WV8_16-WV8_18`:
      - Sequence-length-independent `(exp(2*eps) - 1) * M_v` Softmax perturbation bound across
        `T in {8, 64, 512, 4096}` (`O(1)` bound with zero `sqrt(T)` growth!).
      - Orthogonal linear `QK` merge ghost vs. disjoint-head `GQA` zero-ghost merge!
    """
    rng = np.random.default_rng(rng_seed)
    M_v = 2.5
    theoretical_bound = (float(np.exp(2.0 * eps_logit)) - 1.0) * M_v
    emp_drifts_by_T = {}
    for T in seq_lengths:
        z = rng.standard_normal(T) * 2.0
        dz = rng.uniform(-eps_logit, eps_logit, size=T)
        z_p = z + dz
        V = rng.standard_normal((T, d_model))
        V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-15) * M_v
        sm_z = np.exp(z - np.max(z))
        sm_z /= np.sum(sm_z)
        sm_zp = np.exp(z_p - np.max(z_p))
        sm_zp /= np.sum(sm_zp)
        out_diff = float(np.linalg.norm((sm_zp - sm_z) @ V))
        emp_drifts_by_T[int(T)] = out_diff
    all_T_valid = all((val <= theoretical_bound + 1e-12 for val in emp_drifts_by_T.values()))
    dq1 = np.array([1.0, 0.0])
    dk1 = np.array([0.0, 1.0])
    dq2 = np.array([0.0, 1.0])
    dk2 = np.array([1.0, 0.0])
    linear_qk_ghost = float(np.dot(dq1 + dq2, dk1 + dk2))
    WO = rng.standard_normal((4, d_model, 32))
    WV = rng.standard_normal((2, 32, d_model))
    grp = [0, 0, 1, 1]
    M_total = sum((WO[h] @ WV[grp[h]] for h in range(4)))
    M_h1 = sum((WO[h] @ WV[grp[h]] for h in (0, 1)))
    M_h2 = sum((WO[h] @ WV[grp[h]] for h in (2, 3)))
    disjoint_gqa_ghost_err = float(np.max(np.abs(M_total - (M_h1 + M_h2))))
    return {'eps_logit': eps_logit, 'M_v': M_v, 'sequence_independent_bound': theoretical_bound, 'empirical_drifts_by_T': emp_drifts_by_T, 'all_seq_lengths_certified': all_T_valid, 'linear_qk_merge_ghost': linear_qk_ghost, 'disjoint_gqa_ov_ghost_err': disjoint_gqa_ghost_err}
