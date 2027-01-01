"""Permanent 4-in-1 White-Box Surgical Auditor (`atlas_whitebox.recovered.whitebox_surgical_auditor`).

Pure Python stdlib + `numpy` ONLY (DLL-free, zero PyTorch, zero downloads, zero bare `assert`s, `-O`-safe).
Directly implements the surgical white-box audit & control primitives proved in atlas-whitebox:
  1. `solve_indefinite_null_cone_steerer` (`IndefiniteNullConeControl` × `SteeringVectorExactGeometry`):
     Closed-form codimension-<=2 single-contrast and multi-contrast (`m >= 1`) indefinite Pearce null-cone
     steering solver (`<a_k, s> = 0`, `<x, H_k s> = 0`, `<s, H_k s> = 0`) using rank-revealing SVD for
     `Q_lin`, restricted Sylvester definiteness detection on `Q_lin^perp`, and explicit Gauss-Newton
     convergence checking (`CONVERGENCE_FAILED` on unconverged multi-contrast solves).
  2. `audit_compositional_curl_unmasking` (`HiddenCancellationUnmasking` × `CompositionalCurvatureCancellation`):
     Computes the exact 2-term cancellation amplification ratio `kappa_curl = (|c1| + |c2|) / |c1 + c2|`,
     algebraic differential vs. common-mode drift decomposition for `c_pert = (1 - eps1) c1 + (1 - eps2) c2`,
     single-layer unmasking blowup, and Paired Co-Scaling Rescue ratio.
  3. `audit_attention_pearce_routing` (`AttentionToPearceCircuitRouting` × `ConservativeDissipativeHodge`):
     Exact per-head pulled-back operator `M_h = W_{OV}^{(h)T} H_v W_{OV}^{(h)}` (isospectral thin-QR
     reduction), `GL(d_v)` gauge-invariance verifier, head specialization ratio, and suppressed-channel
     false-consensus energy share.
  4. `certify_hoel_ce2_multiscale` (`CausalEmergenceMultiscaleRDT` × `AutoregressiveResponseRDT`):
     Exact running-max Hoel Causal Emergence 2.0 (`Det`, `Deg`, `CP = Det - Deg`, `EI`, running-max
     increments `DeltaCP_r`, floating-point telescoping sanity check `cons_err = |(CP_micro + sum DeltaCP_r) - max_r CP_r|`,
     Hoel Emergent Complexity `EC` in bits & nats, and exact `CMD_TV` lumpability/mirage detector).

Honest prior-art attribution:
  - Sylvester (1852) Law of Inertia; Belrose et al. LEACE (arXiv:2306.03819); Pearce et al. (ICLR 2025,
    arXiv:2410.08417); Elhage et al. (Dec 2021); Higham (2002); Hoel (arXiv:2503.13395); Kemeny & Snell (1960).
"""
from __future__ import annotations
import math
from typing import Any, Sequence
import numpy as np

def certify_trace_frobenius_indefiniteness(M: np.ndarray, Q: np.ndarray | None=None, *, tol: float=1e-12) -> dict[str, Any]:
    """Eigendecomposition-free Trace-Frobenius indefiniteness pre-certificate.

    Implements `PearceGrassmannSylvesterBridge.trace_frob_certifies_indefinite_top` and
    `trace_frob_certifies_indefinite_on_subspace`: for symmetric `M` (or subspace pullback
    `M_eff = Q^T M Q`), every PSD or NSD symmetric matrix obeys `||M_eff||_F^2 <= (tr M_eff)^2`.
    Contrapositively, `(tr M_eff)^2 < ||M_eff||_F^2` certifies strict indefiniteness
    (`IsIndefiniteOn`) using pure `O(d^2)` / `O(d^2 r)` trace and Frobenius arithmetic with
    ZERO `O(d^3)` eigendecomposition.

    Honest scope note: this condition is sufficient (and `iff` at rank `<= 2`, including single
    SwiGLU neurons), not necessary once `rank >= 3` (e.g. `diag(4, 2, -1)` is indefinite yet
    `25 >= 21`).
    """
    H = np.asarray(M, dtype=np.float64)
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError(f'M must be a square 2D matrix, got shape {H.shape}')
    H_sym = 0.5 * (H + H.T)
    if Q is not None:
        Q_mat = np.asarray(Q, dtype=np.float64)
        if Q_mat.ndim != 2 or Q_mat.shape[0] != H_sym.shape[0]:
            raise ValueError(f'Q must have shape ({H_sym.shape[0]}, r), got {Q_mat.shape}')
        M_eff = Q_mat.T @ (H_sym @ Q_mat)
        M_eff = 0.5 * (M_eff + M_eff.T)
    else:
        M_eff = H_sym
    tr_val = float(np.trace(M_eff))
    tr_sq = tr_val * tr_val
    frob_sq = float(np.sum(M_eff * M_eff))
    gap = frob_sq - tr_sq
    scale = max(1.0, frob_sq, tr_sq)
    certified = bool(gap > float(tol) * scale)
    return {'certified_indefinite': certified, 'trace': tr_val, 'trace_sq': tr_sq, 'frob_sq': frob_sq, 'frob_norm': math.sqrt(max(0.0, frob_sq)), 'gap': gap, 'ratio_trace_sq_over_frob_sq': tr_sq / frob_sq if frob_sq > 1e-30 else float('inf'), 'dim': int(M_eff.shape[0]), 'eigendecomp_used': False}

def solve_indefinite_null_cone_steerer(H_list: Sequence[np.ndarray] | np.ndarray, x: np.ndarray, w_target: np.ndarray, W_prot: Sequence[np.ndarray] | np.ndarray, *, alpha: float=1.0, tol: float=1e-13, max_iters: int=80, skip_global_eig_when_precertified: bool=False) -> dict[str, Any]:
    """Solve for a unit steering vector `s` aligned with `w_target` that simultaneously zeros:
      - all linear protected readouts `<W_prot[k], s> = 0`,
      - all `O(alpha)` Pearce cross-terms `<x, H_list[k] s> = 0`, AND
      - all `O(alpha^2)` Pearce quadratic self-terms `<s, H_list[k] s> = 0`
    across `m = len(H_list)` symmetric matrices `H_k in R^{d x d}`.

    Uses rank-revealing SVD to extract an orthonormal basis `Q_lin` of `span(W_prot, H_k x)`
    and `P_perp` of `Q_lin^perp`, checks Sylvester definiteness of every `H_k` both globally
    and restricted to `Q_lin^perp` (`P_perp^T H_k P_perp`), and for `m >= 2` verifies
    Gauss-Newton convergence (`max |F| <= tol`), returning `CONVERGENCE_FAILED` if unconverged.
    """
    mats_raw = [H_list] if isinstance(H_list, np.ndarray) and H_list.ndim == 2 else list(H_list)
    if not mats_raw:
        raise ValueError('H_list must contain at least one symmetric matrix')
    Hs = [0.5 * (np.asarray(H, dtype=np.float64) + np.asarray(H, dtype=np.float64).T) for H in mats_raw]
    m = len(Hs)
    d = Hs[0].shape[0]
    for H in Hs:
        if H.shape != (d, d):
            raise ValueError(f'All H matrices must be ({d}, {d}), got {H.shape}')
    x_vec = np.asarray(x, dtype=np.float64).ravel()
    wt_vec = np.asarray(w_target, dtype=np.float64).ravel()
    if x_vec.shape != (d,) or wt_vec.shape != (d,):
        raise ValueError(f'x and w_target must have length {d}')
    wt_nrm = float(np.linalg.norm(wt_vec))
    if wt_nrm <= 1e-30:
        raise ValueError('w_target must be nonzero')
    s_raw = wt_vec / wt_nrm
    if isinstance(W_prot, np.ndarray) and W_prot.ndim == 1:
        prot_list = [np.asarray(W_prot, dtype=np.float64).ravel()]
    elif isinstance(W_prot, np.ndarray) and W_prot.ndim == 2:
        prot_list = [np.asarray(W_prot[k], dtype=np.float64).ravel() for k in range(W_prot.shape[0])]
    else:
        prot_list = [np.asarray(v, dtype=np.float64).ravel() for v in W_prot]
    global_trace_frob_precert: list[dict[str, Any]] = [{'index': idx, **certify_trace_frobenius_indefiniteness(H, tol=tol)} for idx, H in enumerate(Hs)]
    signatures: list[dict[str, Any]] = []
    for idx, (H, prec) in enumerate(zip(Hs, global_trace_frob_precert, strict=True)):
        if skip_global_eig_when_precertified and prec['certified_indefinite']:
            signatures.append({'index': idx, 'n_pos': None, 'n_neg': None, 'n_zero': None, 'lambda_min': None, 'lambda_max': None, 'frob_norm_bound': float(prec['frob_norm']), 'is_definite': False, 'eigendecomp_skipped': True})
            continue
        evals = np.linalg.eigvalsh(H)
        lam_min = float(evals[0])
        lam_max = float(evals[-1])
        n_pos = int(np.sum(evals > tol))
        n_neg = int(np.sum(evals < -tol))
        n_zero = d - n_pos - n_neg
        signatures.append({'index': idx, 'n_pos': n_pos, 'n_neg': n_neg, 'n_zero': n_zero, 'lambda_min': lam_min, 'lambda_max': lam_max, 'is_definite': lam_min > tol or lam_max < -tol, 'eigendecomp_skipped': False})
    definite_hits = [s for s in signatures if s['is_definite']]
    if definite_hits:
        first_def = definite_hits[0]
        floor_val = first_def['lambda_min'] if first_def['lambda_min'] > 0.0 else abs(first_def['lambda_max'])
        return {'status': 'SYLVESTER_DEFINITE_OBSTRUCTION', 'obstructed_index': first_def['index'], 'obstruction_scope': 'GLOBAL', 'definite_floor': float(floor_val), 'signatures': signatures, 'global_trace_frob_precert': global_trace_frob_precert, 's_opt': None}
    lin_cols: list[np.ndarray] = []
    for v in prot_list:
        vn = float(np.linalg.norm(v))
        if vn > 1e-15:
            lin_cols.append(v / vn)
    for H in Hs:
        hx = H @ x_vec
        hn = float(np.linalg.norm(hx))
        if hn > 1e-15:
            lin_cols.append(hx / hn)
    if lin_cols:
        M_lin = np.column_stack(lin_cols)
        U_full, s_vals, _ = np.linalg.svd(M_lin, full_matrices=True)
        s_max = float(s_vals[0]) if s_vals.size > 0 else 0.0
        svd_tol = max(float(tol), 1e-12) * max(M_lin.shape) * max(s_max, 1.0)
        rank_lin = int(np.sum(s_vals > svd_tol))
        Q_lin = U_full[:, :rank_lin]
        P_perp = U_full[:, rank_lin:]
        s_proj = s_raw - Q_lin @ (Q_lin.T @ s_raw)
    else:
        rank_lin = 0
        Q_lin = np.empty((d, 0), dtype=np.float64)
        P_perp = np.eye(d, dtype=np.float64)
        s_proj = s_raw.copy()
    u_nrm = float(np.linalg.norm(s_proj))
    if P_perp.shape[1] == 0 or u_nrm <= 1e-14:
        return {'status': 'TARGET_IN_LINEAR_OBSTRUCTION_SPAN', 'rank_lin': rank_lin, 'signatures': signatures, 's_opt': None}
    u_vec = s_proj / u_nrm
    r_free = P_perp.shape[1]
    restricted_trace_frob_precert: list[dict[str, Any]] = []
    restricted_signatures: list[dict[str, Any]] = []
    restricted_extremes: list[tuple[np.ndarray, np.ndarray]] = []
    for idx, H in enumerate(Hs):
        H_sub = P_perp.T @ (H @ P_perp)
        H_sub = 0.5 * (H_sub + H_sub.T)
        restricted_trace_frob_precert.append({'index': idx, **certify_trace_frobenius_indefiniteness(H_sub, tol=tol)})
        evals_r, evecs_r = np.linalg.eigh(H_sub)
        lam_min_r = float(evals_r[0])
        lam_max_r = float(evals_r[-1])
        n_pos_r = int(np.sum(evals_r > tol))
        n_neg_r = int(np.sum(evals_r < -tol))
        n_zero_r = r_free - n_pos_r - n_neg_r
        restricted_signatures.append({'index': idx, 'free_dim': r_free, 'n_pos': n_pos_r, 'n_neg': n_neg_r, 'n_zero': n_zero_r, 'lambda_min': lam_min_r, 'lambda_max': lam_max_r, 'is_definite': lam_min_r > tol or lam_max_r < -tol})
        restricted_extremes.append((P_perp @ evecs_r[:, 0], P_perp @ evecs_r[:, -1]))
    restr_def_hits = [s for s in restricted_signatures if s['is_definite']]
    if restr_def_hits:
        first_def = restr_def_hits[0]
        floor_val = first_def['lambda_min'] if first_def['lambda_min'] > 0.0 else abs(first_def['lambda_max'])
        return {'status': 'SYLVESTER_DEFINITE_OBSTRUCTION', 'obstructed_index': first_def['index'], 'obstruction_scope': 'RESTRICTED_Q_LIN_PERP', 'definite_floor': float(floor_val), 'rank_lin': rank_lin, 'signatures': signatures, 'restricted_signatures': restricted_signatures, 's_opt': None}
    if m == 1:
        H0 = Hs[0]
        q_u = float(u_vec @ (H0 @ u_vec))
        if abs(q_u) <= tol:
            s_opt = u_vec
        else:
            v_opp = restricted_extremes[0][0] if q_u > 0.0 else restricted_extremes[0][1]
            B_aug = np.column_stack([Q_lin, u_vec]) if Q_lin.shape[1] > 0 else u_vec[:, None]
            w_raw = v_opp - B_aug @ (B_aug.T @ v_opp)
            wn = float(np.linalg.norm(w_raw))
            if wn <= 1e-14:
                return {'status': 'INSUFFICIENT_FREE_DIM', 'rank_lin': rank_lin, 'signatures': signatures, 'restricted_signatures': restricted_signatures, 's_opt': None}
            w_vec = w_raw / wn
            q_w = float(w_vec @ (H0 @ w_vec))
            q_uw = float(u_vec @ (H0 @ w_vec))
            disc = q_uw * q_uw - q_u * q_w
            scale_q = max(1.0, abs(q_u), abs(q_uw))
            if abs(q_w) <= 1e-15 * scale_q:
                if abs(q_uw) > 1e-15 * scale_q:
                    t_star = -q_u / (2.0 * q_uw)
                    s_opt = (u_vec + t_star * w_vec) / math.hypot(1.0, t_star)
                else:
                    s_opt = w_vec
            elif disc >= 0.0:
                sqrt_disc = math.sqrt(disc)
                t1 = (-q_uw + sqrt_disc) / q_w
                t2 = (-q_uw - sqrt_disc) / q_w
                t_star = t1 if abs(t1) <= abs(t2) else t2
                s_opt = (u_vec + t_star * w_vec) / math.hypot(1.0, t_star)
            elif abs(q_w) <= tol:
                s_opt = w_vec
            else:
                return {'status': 'NO_REAL_ROOT_IN_SUBSPACE', 'rank_lin': rank_lin, 'signatures': signatures, 'restricted_signatures': restricted_signatures, 's_opt': None}
    else:
        W_cols: list[np.ndarray] = []
        B_aug = np.column_stack([Q_lin, u_vec]) if Q_lin.shape[1] > 0 else u_vec[:, None]
        for k in range(m):
            for v_cand in restricted_extremes[k]:
                w_k = v_cand - B_aug @ (B_aug.T @ v_cand)
                wn = float(np.linalg.norm(w_k))
                if wn > 1e-08:
                    w_k = w_k / wn
                    W_cols.append(w_k)
                    B_aug = np.column_stack([B_aug, w_k])
        if len(W_cols) < m:
            return {'status': 'INSUFFICIENT_FREE_DIM', 'rank_lin': rank_lin, 'signatures': signatures, 'restricted_signatures': restricted_signatures, 's_opt': None}
        W_mat = np.column_stack(W_cols)
        p_aux = W_mat.shape[1]
        q0 = np.array([float(u_vec @ (Hs[k] @ u_vec)) for k in range(m)], dtype=np.float64)
        b_mat = np.zeros((m, p_aux), dtype=np.float64)
        A_mats = np.zeros((m, p_aux, p_aux), dtype=np.float64)
        for k in range(m):
            HW = Hs[k] @ W_mat
            b_mat[k] = u_vec @ HW
            Ak = W_mat.T @ HW
            A_mats[k] = 0.5 * (Ak + Ak.T)
        t_vec = np.zeros(p_aux, dtype=np.float64)
        for k in range(m):
            idx_opp = 2 * k if q0[k] > 0.0 else 2 * k + 1
            if idx_opp < p_aux and abs(A_mats[k, idx_opp, idx_opp]) > 1e-18 and (q0[k] * A_mats[k, idx_opp, idx_opp] < 0.0):
                t_vec[idx_opp] = math.sqrt(-q0[k] / A_mats[k, idx_opp, idx_opp])
        for _ in range(max_iters):
            F_val = np.array([q0[k] + 2.0 * float(b_mat[k] @ t_vec) + float(t_vec @ (A_mats[k] @ t_vec)) for k in range(m)], dtype=np.float64)
            if float(np.max(np.abs(F_val))) <= tol * 0.01:
                break
            J_mat = np.zeros((m, p_aux), dtype=np.float64)
            for k in range(m):
                J_mat[k] = 2.0 * (b_mat[k] + A_mats[k] @ t_vec)
            JJt = J_mat @ J_mat.T + 1e-18 * np.eye(m)
            try:
                step = J_mat.T @ np.linalg.solve(JJt, -F_val)
            except np.linalg.LinAlgError:
                step, _, _, _ = np.linalg.lstsq(J_mat, -F_val, rcond=None)
            sn = float(np.linalg.norm(step))
            if sn > 0.25:
                step *= 0.25 / sn
            t_vec = t_vec + step
        F_final = np.array([q0[k] + 2.0 * float(b_mat[k] @ t_vec) + float(t_vec @ (A_mats[k] @ t_vec)) for k in range(m)], dtype=np.float64)
        max_gn_res = float(np.max(np.abs(F_final)))
        if not math.isfinite(max_gn_res) or max_gn_res > tol:
            return {'status': 'CONVERGENCE_FAILED', 'm_contrasts': m, 'max_gn_residual': max_gn_res, 'tol': float(tol), 'max_iters': int(max_iters), 'rank_lin': rank_lin, 'signatures': signatures, 'restricted_signatures': restricted_signatures, 's_opt': None}
        s_opt = u_vec + W_mat @ t_vec
        s_opt = s_opt / float(np.linalg.norm(s_opt))
    unit_self_res = [abs(float(s_opt @ (H @ s_opt))) for H in Hs]
    for k_idx, (ur, sig) in enumerate(zip(unit_self_res, signatures, strict=True)):
        if sig.get('eigendecomp_skipped'):
            h_op_norm = float(sig['frob_norm_bound'])
        else:
            h_op_norm = max(abs(float(sig['lambda_min'])), abs(float(sig['lambda_max'])))
        res_bound = max(float(tol), 1e-11 * max(1.0, h_op_norm))
        if not math.isfinite(ur) or ur > res_bound:
            return {'status': 'NO_REAL_ROOT_IN_SUBSPACE' if m == 1 else 'CONVERGENCE_FAILED', 'm_contrasts': m, 'failed_index': k_idx, 'unit_self_residual': ur, 'residual_bound': res_bound, 'rank_lin': rank_lin, 'signatures': signatures, 'restricted_signatures': restricted_signatures, 'global_trace_frob_precert': global_trace_frob_precert, 'restricted_trace_frob_precert': restricted_trace_frob_precert, 's_opt': None}
    lin_res = [abs(float(v @ s_opt)) for v in prot_list]
    cross_res = [abs(2.0 * alpha * float(x_vec @ (H @ s_opt))) for H in Hs]
    self_res = [abs(alpha * alpha * float(s_opt @ (H @ s_opt))) for H in Hs]
    tot_quad = [abs(2.0 * alpha * float(x_vec @ (H @ s_opt)) + alpha * alpha * float(s_opt @ (H @ s_opt))) for H in Hs]
    cos_align = float(s_raw @ s_opt)
    if cos_align < 0.0:
        s_opt = -s_opt
        cos_align = -cos_align
    return {'status': 'SOLVED_EXACT_NULL_CONE', 'm_contrasts': m, 'rank_lin': rank_lin, 's_opt': s_opt, 'target_cosine_alignment': cos_align, 'alpha_overhead_ratio': 1.0 / max(cos_align, 1e-30), 'max_linear_residual': max(lin_res, default=0.0), 'max_cross_residual': max(cross_res), 'max_self_residual': max(self_res), 'max_total_quad_residual': max(tot_quad), 'per_contrast_quad_residuals': tot_quad, 'signatures': signatures, 'restricted_signatures': restricted_signatures, 'global_trace_frob_precert': global_trace_frob_precert, 'restricted_trace_frob_precert': restricted_trace_frob_precert}

def audit_compositional_curl_unmasking(c1: float, c2: float, eps_pair: tuple[float, float]) -> dict[str, float]:
    """Compute the 2-term cancellation amplification ratio and algebraic perturbation
    decomposition for a sum `c_clean = c1 + c2` perturbed to `c_pert = (1 - eps1) * c1 + (1 - eps2) * c2`.

    Specifically computes:
      - the 2-term cancellation amplification ratio `kappa_curl = (|c1| + |c2|) / |c1 + c2|`,
      - the algebraic identity `c_pert - c_clean = -eps_common * (c1 + c2) - eps_diff * (c1 - c2)`
        where `eps_common = (eps1 + eps2)/2` and `eps_diff = (eps1 - eps2)/2`,
      - single-term perturbation blowup vs. paired co-scaling (`eps1 = eps2 = e_single`).
    """
    f1, f2 = (float(c1), float(c2))
    e1, e2 = (float(eps_pair[0]), float(eps_pair[1]))
    c_clean = f1 + f2
    abs_clean = abs(c_clean)
    if abs_clean <= 1e-30:
        raise ValueError('c1 + c2 must be nonzero to define finite kappa_curl')
    kappa_curl = (abs(f1) + abs(f2)) / abs_clean
    eps_common = 0.5 * (e1 + e2)
    eps_diff = 0.5 * (e1 - e2)
    c_pert = (1.0 - e1) * f1 + (1.0 - e2) * f2
    common_mode_drift = -eps_common * c_clean
    differential_drift = -eps_diff * (f1 - f2)
    decomp_err = abs(c_pert - c_clean - (common_mode_drift + differential_drift))
    e_single = e1 if abs(e1) >= abs(e2) else e2
    c_single_unmasked = (1.0 - e_single) * f1 + f2
    c_paired_rescued = (1.0 - e_single) * (f1 + f2)
    single_rel_drift = abs(c_single_unmasked - c_clean) / abs_clean
    paired_rel_drift = abs(c_paired_rescued - c_clean) / abs_clean
    unmasking_sensitivity = abs(f1 - f2) / abs_clean
    rescue_ratio = single_rel_drift / max(paired_rel_drift, 1e-30) if paired_rel_drift > 0.0 else float('inf')
    return {'c1': f1, 'c2': f2, 'c_clean': c_clean, 'kappa_curl': kappa_curl, 'eps1': e1, 'eps2': e2, 'eps_common': eps_common, 'eps_diff': eps_diff, 'c_pert': c_pert, 'blowup_ratio': abs(c_pert) / abs_clean, 'rel_drift': abs(c_pert - c_clean) / abs_clean, 'common_mode_drift': common_mode_drift, 'differential_drift': differential_drift, 'decomposition_identity_err': decomp_err, 'unmasking_sensitivity': unmasking_sensitivity, 'single_layer_curl': c_single_unmasked, 'single_layer_blowup': abs(c_single_unmasked) / abs_clean, 'paired_rescued_curl': c_paired_rescued, 'paired_rescued_blowup': abs(c_paired_rescued) / abs_clean, 'paired_rescue_factor': rescue_ratio}

def audit_attention_pearce_routing(W_O: np.ndarray, W_V: np.ndarray, H_v: np.ndarray, *, n_heads: int | None=None, head_dim: int | None=None, kv_repeat: int=1, top_k_suppress: int=2, check_gl_gauge: bool=True, seed: int=20261129) -> dict[str, Any]:
    """Compute exact per-head pulled-back Attention->Pearce operators `M_h = W_{OV}^{(h)T} H_v W_{OV}^{(h)}`,
    verify `GL(d_v)` OV-gauge invariance, and quantify specialist-head concentration & suppressed-channel
    false-consensus energy share.

    Shapes:
      - `W_O`: `(d_model, n_heads * head_dim)` (concatenated output projections),
      - `W_V`: `(n_kv_heads * head_dim, d_model)` where `n_kv_heads = n_heads // kv_repeat`,
      - `H_v`: `(d_model, d_model)` symmetric Pearce interaction matrix.
    """
    WO = np.asarray(W_O, dtype=np.float64)
    WV = np.asarray(W_V, dtype=np.float64)
    H = 0.5 * (np.asarray(H_v, dtype=np.float64) + np.asarray(H_v, dtype=np.float64).T)
    d_model = H.shape[0]
    if H.shape != (d_model, d_model) or WO.shape[0] != d_model or WV.shape[1] != d_model:
        raise ValueError(f'Incompatible shapes: W_O={WO.shape}, W_V={WV.shape}, H_v={H.shape}')
    total_o_dim = WO.shape[1]
    if n_heads is None and head_dim is None:
        n_heads = 1
        head_dim = total_o_dim
    elif n_heads is None:
        if head_dim is None or total_o_dim % head_dim != 0:
            raise ValueError('head_dim must divide W_O.shape[1]')
        n_heads = total_o_dim // head_dim
    elif head_dim is None:
        if total_o_dim % n_heads != 0:
            raise ValueError('n_heads must divide W_O.shape[1]')
        head_dim = total_o_dim // n_heads
    if n_heads * head_dim != total_o_dim:
        raise ValueError(f'n_heads * head_dim ({n_heads * head_dim}) != W_O.shape[1] ({total_o_dim})')
    if n_heads % kv_repeat != 0:
        raise ValueError(f'kv_repeat ({kv_repeat}) must divide n_heads ({n_heads})')
    n_kv_heads = n_heads // kv_repeat
    if WV.shape[0] != n_kv_heads * head_dim:
        raise ValueError(f'W_V.shape[0] ({WV.shape[0]}) != n_kv_heads * head_dim ({n_kv_heads * head_dim})')
    head_rows: list[dict[str, Any]] = []
    gl_gauge_err = 0.0
    rng = np.random.default_rng(seed)
    for hidx in range(n_heads):
        kv_idx = hidx // kv_repeat
        W_Oh = WO[:, hidx * head_dim:(hidx + 1) * head_dim]
        W_Vh = WV[kv_idx * head_dim:(kv_idx + 1) * head_dim, :]
        K_h = W_Oh.T @ (H @ W_Oh)
        K_h = 0.5 * (K_h + K_h.T)
        _, R_V = np.linalg.qr(W_Vh.T, mode='reduced')
        S_h = R_V @ K_h @ R_V.T
        S_h = 0.5 * (S_h + S_h.T)
        eigs = np.linalg.eigvalsh(S_h)
        spec_norm = float(np.max(np.abs(eigs)))
        frob_sq = float(np.sum(eigs * eigs))
        head_rows.append({'head': hidx, 'kv_head': kv_idx, 'spec_norm': spec_norm, 'frob_norm': math.sqrt(frob_sq), 'frob_sq': frob_sq, 'top_pos_eig': float(eigs[-1]), 'top_neg_eig': float(eigs[0])})
        if check_gl_gauge and hidx == 0:
            G = np.eye(head_dim, dtype=np.float64) + 0.15 * rng.standard_normal((head_dim, head_dim))
            G_inv = np.linalg.inv(G)
            W_Oh_g = W_Oh @ G
            W_Vh_g = G_inv @ W_Vh
            Z = rng.standard_normal((d_model, min(16, d_model)))
            M_orig_Z = W_Vh.T @ (K_h @ (W_Vh @ Z))
            K_g = W_Oh_g.T @ (H @ W_Oh_g)
            M_g_Z = W_Vh_g.T @ (K_g @ (W_Vh_g @ Z))
            gl_gauge_err = float(np.linalg.norm(M_g_Z - M_orig_Z, ord='fro'))
    ranked = sorted(head_rows, key=lambda r: -r['spec_norm'])
    spec_norms = [r['spec_norm'] for r in ranked]
    med_spec = float(np.median(spec_norms))
    spec_ratio = ranked[0]['spec_norm'] / max(med_spec, 1e-30)
    k_sup = min(max(1, int(top_k_suppress)), n_heads)
    total_frob_sq = sum((r['frob_sq'] for r in ranked))
    suppressed_frob_sq = sum((r['frob_sq'] for r in ranked[:k_sup]))
    observed_frob_sq = total_frob_sq - suppressed_frob_sq
    suppressed_energy_share = suppressed_frob_sq / max(total_frob_sq, 1e-30)
    if n_heads > k_sup:
        mean_sup = suppressed_frob_sq / float(k_sup)
        mean_obs = observed_frob_sq / float(n_heads - k_sup)
        false_consensus_conc_ratio = mean_sup / max(mean_obs, 1e-30)
    else:
        false_consensus_conc_ratio = 1.0
    return {'n_heads': n_heads, 'head_dim': head_dim, 'kv_repeat': kv_repeat, 'gl_dv_gauge_invariance_err': gl_gauge_err, 'top_to_median_spec_ratio': spec_ratio, 'top_k_suppressed': k_sup, 'suppressed_head_ids': [r['head'] for r in ranked[:k_sup]], 'suppressed_frob_energy_share': suppressed_energy_share, 'false_consensus_concentration_ratio': false_consensus_conc_ratio, 'ranked_heads': ranked}

def _shannon_bits(p: np.ndarray) -> float:
    p_pos = p[p > 1e-30]
    val = float(-np.sum(p_pos * np.log2(p_pos)))
    return 0.0 if abs(val) < 1e-15 else val

def _hoel_single_scale(P: np.ndarray) -> dict[str, float]:
    n = P.shape[0]
    if n < 2:
        raise ValueError('TPM must have at least 2 states for Hoel CE 2.0 normalization')
    log2_n = math.log2(float(n))
    mean_row_h = float(np.mean([_shannon_bits(P[i]) for i in range(n)]))
    p_eff = np.mean(P, axis=0)
    h_eff = _shannon_bits(p_eff)
    det = 1.0 - mean_row_h / log2_n
    deg = 1.0 - h_eff / log2_n
    cp = det - deg
    ei = h_eff - mean_row_h
    return {'n_states': int(n), 'Det': det, 'Deg': deg, 'CP': cp, 'EI_bits': ei}

def _coarsen_tpm(P_micro: np.ndarray, partition: Sequence[Sequence[int]]) -> tuple[np.ndarray, float, float]:
    n = P_micro.shape[0]
    m = len(partition)
    covered = sorted((idx for blk in partition for idx in blk))
    if covered != list(range(n)):
        raise ValueError('partition must form an exact disjoint cover of 0..n-1')
    P_macro = np.zeros((m, m), dtype=np.float64)
    block_max_tvs: list[float] = []
    for I, blk in enumerate(partition):
        if len(blk) == 0:
            raise ValueError('partition blocks must be nonempty')
        induced = np.zeros((len(blk), m), dtype=np.float64)
        for idx_i, micro_i in enumerate(blk):
            for J, dst_blk in enumerate(partition):
                induced[idx_i, J] = float(np.sum(P_micro[micro_i, dst_blk]))
        P_macro[I] = np.mean(induced, axis=0)
        max_tv = 0.0
        for a in range(len(blk)):
            for b in range(a + 1, len(blk)):
                tv = 0.5 * float(np.sum(np.abs(induced[a] - induced[b])))
                if tv > max_tv:
                    max_tv = tv
        block_max_tvs.append(max_tv)
    return (P_macro, float(np.mean(block_max_tvs)), float(np.max(block_max_tvs)))

def certify_hoel_ce2_multiscale(T_micro: np.ndarray, partitions: Sequence[tuple[str, Sequence[Sequence[int]]]] | Sequence[Sequence[Sequence[int]]], *, lumpability_tol: float=0.25) -> dict[str, Any]:
    """Certify exact Hoel Causal Emergence 2.0 multiscale apportionment along a scale hierarchy:
      - Scale 0: micro TPM `T_micro` (`n x n` row-stochastic),
      - Scales 1..R: coarsenings specified by `partitions` (each either `(name, blocks)` or `blocks`).

    Computes running-max increments `DeltaCP_r = max(0, CP_r - max_{j < r} CP_j)`,
    reports `conservation_err` (`cons_err = |(CP_0 + sum_{r>=1} DeltaCP_r) - max_r CP_r|`) as a
    floating-point arithmetic sanity check on the algebraic telescoping identity (not an empirical law),
    computes Hoel Emergent Complexity `EC` in both bits and nats (`H([CP_0, DeltaCP_1, ...] / CP_max)`),
    and reports exact lumpability defect `CMD_TV` (mean & max) + mirage flag (`CMD_TV_max > lumpability_tol`).
    """
    P0 = np.asarray(T_micro, dtype=np.float64)
    if P0.ndim != 2 or P0.shape[0] != P0.shape[1] or P0.shape[0] < 2:
        raise ValueError(f'T_micro must be square (n >= 2), got {P0.shape}')
    if bool(np.any(P0 < -1e-12)):
        raise ValueError('T_micro entries must be nonnegative')
    row_sums = np.sum(P0, axis=1)
    if float(np.max(np.abs(row_sums - 1.0))) > 1e-06:
        raise ValueError('T_micro rows must sum to 1')
    P0 = np.clip(P0, 0.0, None)
    P0 = P0 / np.sum(P0, axis=1, keepdims=True)
    m0 = _hoel_single_scale(P0)
    scales: list[dict[str, Any]] = [{'name': 'micro', **m0, 'delta_CP': 0.0, 'CMD_TV_mean': 0.0, 'CMD_TV_max': 0.0, 'is_mirage': False}]
    running_max = m0['CP']
    raw_apportionment: list[float] = [max(0.0, m0['CP'])]
    for idx, item in enumerate(partitions, start=1):
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
            sname, part = (item[0], item[1])
        else:
            sname, part = (f'scale_{idx}', item)
        P_c, cmd_mean, cmd_max = _coarsen_tpm(P0, part)
        mc = _hoel_single_scale(P_c)
        dcp = max(0.0, mc['CP'] - running_max)
        running_max = max(running_max, mc['CP'])
        raw_apportionment.append(dcp)
        scales.append({'name': sname, **mc, 'delta_CP': dcp, 'CMD_TV_mean': cmd_mean, 'CMD_TV_max': cmd_max, 'is_mirage': bool(cmd_max > lumpability_tol)})
    delta_cp_total = float(sum(raw_apportionment[1:]))
    cp_max = float(max((s['CP'] for s in scales)))
    cons_err = abs(m0['CP'] + delta_cp_total - cp_max)
    denom = float(sum(raw_apportionment))
    if denom > 1e-30:
        weights = np.array(raw_apportionment, dtype=np.float64) / denom
        ec_bits = _shannon_bits(weights)
    else:
        weights = np.zeros(len(raw_apportionment), dtype=np.float64)
        ec_bits = 0.0
    ec_nats = ec_bits * math.log(2.0)
    return {'scales': scales, 'CP_micro': m0['CP'], 'CP_max': cp_max, 'delta_CP_total': delta_cp_total, 'conservation_err': cons_err, 'apportionment_weights': [float(w) for w in weights], 'EC_bits': ec_bits, 'EC_nats': ec_nats}
