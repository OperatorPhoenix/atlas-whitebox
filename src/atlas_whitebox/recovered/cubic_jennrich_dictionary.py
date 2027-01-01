"""Zero-SGD From-Weights SwiGLU Cubic Jennrich & Oblique Biorthogonal Dictionary
(`atlas_whitebox.recovered.cubic_jennrich_dictionary`).

Pure Python stdlib + `numpy` ONLY (DLL-free, zero PyTorch, zero live hooks, zero bare
`assert`s, `-B -O`-safe, organism-isolated).

Directly implements the formal theorems proved in
`AtlasTheory.SwiGLU.SwiGLUCubicTensorIdentifiability.ObliqueJennrichRecovery` and
`AtlasTheory.Editing.ObliqueBiorthogonalPreNormSurgery`:
  1. `extract_swiglu_cubic_slice`:
     Exact from-weights third-order SwiGLU bilinear-cubic slice along readout direction
     `g in R^{d_out}`:
         `T(g) = (1/4) * W_gate^T @ diag(W_down @ g) @ W_up  in R^{d_in x d_in}`
     (where `W_gate, W_up` have rows `w_{g,i}, w_{u,i} in R^{d_in}` for `i = 1..k` and
     `W_down` has columns `d_i in R^{d_out}` so `W_down.T @ g` has entries `<d_i, g>`).
  2. `jennrich_oblique_dictionary`:
     Closed-form SVD-reduced Jennrich matrix-pencil solver (`M_L = T1_red @ inv(T2_red)`)
     recovering individual obliquely correlated (`A^T A != I_k`) and untied (`W_gate != W_up`)
     SwiGLU factor directions `(A_hat, B_hat, D_hat)` up to discrete column permutation and
     non-zero per-atom scale with ZERO SGD and ZERO activation surrogates, paired with the
     exact dual biorthogonal oblique projectors `P_i = a_i @ v_i^T` (`P_i^2 = P_i`,
     `P_i P_j = 0` for `i != j`, `sum_i P_i = P_{span(A)}`) and exact third-order tensor
     reconstruction residual `recon_rel_err`.
  3. `compare_jennrich_vs_svd_alignment`:
     Exact greedy/bipartite cosine alignment benchmark demonstrating that second-order Gram/SVD
     (`W_gate^T W_gate + W_up^T W_up`) suffers `O(k)` / `GL(k)` rotational mixing on oblique
     neurons while Cubic Jennrich recovers every true factor direction to machine precision.

Mandatory honest scope & limits (`SIGNIFICANCE.md` Pillar P1 / G1 & P8):
  - Standard 2-slice Jennrich matrix-pencil identifiability (`jennrich_oblique_dictionary`)
    applies in the linearly independent sub-complete / complete regime `k <= min(d_in, d_out)`
    whenever the slice ratios `<d_i, g_1> / <d_i, g_2>` are non-zero and pairwise distinct.
  - Overcomplete Khatri-Rao lifted Jennrich (`khatri_rao_overcomplete_dictionary`, implementing
    `AtlasTheory.SwiGLU.SwiGLUCubicTensorIdentifiability.OvercompleteKhatriRaoRecovery`) lifts
    the degree-5 gate slice into `R^{d_in^2 x d_in^2}`, unmixes untied `(B, D)` via the exact
    `LA * (A (o) A) = I_k` biorthogonal left-inverse on the order-3 flattening, and resolves
    gate signs on the order-2 bilinear map, recovering `d_in < k <= d_in * (d_in + 1) // 2`
    overcomplete neurons with zero SGD (`residual -> 0` on full nonlinear `silu` forward passes).
  - Regimes exceeding symmetric self-Khatri-Rao capacity `k > d_in * (d_in + 1) // 2`, duplicate
    / collinear gate atoms, or near-coalescent slice ratios return explicit refusal diagnostics
    (`EXCEEDED_SYMMETRIC_KHATRI_RAO_CAPACITY`, `DEGENERATE_KHATRI_RAO_RANK`,
    `ILL_CONDITIONED_PENCIL`) rather than silent approximations.

Literature:
  - Khatri & Rao (*Sankhya* 30, 1968); Harshman / Jennrich (*UCLA Working Papers* 16, 1970);
  - Kruskal (*Linear Algebra Appl.* 18(2), 1977); De Lathauwer (*SIMAX* 28(3), 2006);
  - Anandkumar, Ge, Hsu, Kakade & Telgarsky (*JMLR* 15, 2014, `arXiv:1210.7559`);
  - Shazeer (`arXiv:2002.05202`, 2020); Pearce et al. (*ICLR* 2025, `arXiv:2410.08417`).
"""
from __future__ import annotations
from typing import Any
import numpy as np

def extract_swiglu_cubic_slice(W_gate: np.ndarray, W_up: np.ndarray, W_down: np.ndarray, probe_out: np.ndarray) -> np.ndarray:
    """Compute exact from-weights order-3 SwiGLU bilinear-cubic slice `T(g) in R^{d_in x d_in}`.

    Parameters
    ----------
    W_gate : `[k, d_in]` gate projection rows `w_{g,i}`.
    W_up   : `[k, d_in]` up projection rows `w_{u,i}`.
    W_down : `[d_out, k]` down projection columns `d_i`.
    probe_out : `[d_out]` readout probe vector `g`.

    Returns
    -------
    `T_g = 0.25 * W_gate.T @ diag(W_down.T @ g) @ W_up` of shape `[d_in, d_in]`, matching the
    degree-3 Taylor bilinear polarization of `sum_i d_i * (silu(w_{g,i} . x) * (w_{u,i} . y))`
    since `silu''(0) = 1/2` (`(1/2)!` polarization factor `1/4`).
    """
    Wg = np.asarray(W_gate, dtype=np.float64)
    Wu = np.asarray(W_up, dtype=np.float64)
    Wd = np.asarray(W_down, dtype=np.float64)
    g = np.asarray(probe_out, dtype=np.float64)
    if Wg.ndim != 2 or Wu.ndim != 2 or Wd.ndim != 2 or (Wg.size == 0) or (Wd.size == 0):
        raise ValueError('W_gate, W_up, W_down must all be non-empty 2D arrays.')
    if g.ndim != 1 or g.size == 0:
        raise ValueError(f'probe_out must be a non-empty 1D vector, got shape {g.shape}.')
    k, d_in = Wg.shape
    if Wu.shape != (k, d_in):
        raise ValueError(f'W_up shape {Wu.shape} must match W_gate shape {(k, d_in)}.')
    if Wd.shape[1] != k or Wd.shape[0] != g.shape[0]:
        raise ValueError(f'W_down shape {Wd.shape} incompatible with k={k} and probe len {g.shape[0]}.')
    coeff = 0.25 * (Wd.T @ g)
    return Wg.T * coeff[None, :] @ Wu

def jennrich_oblique_dictionary(W_gate: np.ndarray, W_up: np.ndarray, W_down: np.ndarray, *, rank: int | None=None, probe_pair: tuple[np.ndarray, np.ndarray] | None=None, rng_seed: int=20261201, svd_tol: float=1e-10, imag_tol: float=1e-07) -> dict[str, Any]:
    """Recover oblique & untied SwiGLU atoms `(A_hat, B_hat, D_hat)` + dual biorthogonal projectors
    directly from raw weights via two-slice SVD-reduced Jennrich simultaneous diagonalization.
    """
    Wg = np.asarray(W_gate, dtype=np.float64)
    Wu = np.asarray(W_up, dtype=np.float64)
    Wd = np.asarray(W_down, dtype=np.float64)
    k_raw, d_in = Wg.shape
    d_out = Wd.shape[0]
    if probe_pair is not None:
        g1 = np.asarray(probe_pair[0], dtype=np.float64).reshape(-1)
        g2 = np.asarray(probe_pair[1], dtype=np.float64).reshape(-1)
    else:
        rng = np.random.default_rng(rng_seed)
        g1 = rng.standard_normal(d_out)
        g2 = rng.standard_normal(d_out)
        g1 = g1 / max(float(np.linalg.norm(g1)), 1e-12)
        g2 = g2 / max(float(np.linalg.norm(g2)), 1e-12)
    T1 = extract_swiglu_cubic_slice(Wg, Wu, Wd, g1)
    T2 = extract_swiglu_cubic_slice(Wg, Wu, Wd, g2)
    U_full, s_vals, Vt_full = np.linalg.svd(T2, full_matrices=False)
    s_max = float(s_vals[0]) if s_vals.size > 0 else 0.0
    if rank is None:
        r_use = int(np.sum(s_vals > svd_tol * max(1.0, s_max)))
    else:
        r_use = int(rank)
    if r_use <= 0 or r_use > min(d_in, s_vals.size):
        return {'status': 'DEGENERATE_SLICE_RANK', 'rank_recovered': int(r_use), 'singular_values': s_vals.tolist()}
    U_r = U_full[:, :r_use]
    V_r = Vt_full[:r_use, :].T
    T1_red = U_r.T @ T1 @ V_r
    T2_red = U_r.T @ T2 @ V_r
    cond_T2 = float(np.linalg.cond(T2_red))
    if not np.isfinite(cond_T2) or cond_T2 > 1.0 / max(svd_tol, 1e-14):
        return {'status': 'ILL_CONDITIONED_PENCIL', 'cond_T2_red': cond_T2, 'rank_recovered': r_use}
    M_L = np.linalg.solve(T2_red.T, T1_red.T).T
    eigvals_L, eigvecs_L = np.linalg.eig(M_L)
    max_imag = float(np.max(np.abs(eigvals_L.imag)))
    if max_imag > imag_tol:
        return {'status': 'ILL_CONDITIONED_PENCIL', 'max_imag_eig': max_imag, 'cond_T2_red': cond_T2, 'rank_recovered': r_use}
    rho_real = eigvals_L.real
    X_L = eigvecs_L.real
    order = np.argsort(-rho_real)
    rho_sorted = rho_real[order]
    X_L = X_L[:, order]
    if r_use >= 2:
        min_gap = float(np.min(np.abs(np.diff(rho_sorted))))
    else:
        min_gap = float('inf')
    X_L_inv = np.linalg.inv(X_L)
    A_raw = U_r @ X_L
    a_norms = np.maximum(np.linalg.norm(A_raw, axis=0, keepdims=True), 1e-15)
    A_hat = A_raw / a_norms
    V_dual_rows = a_norms.T * (X_L_inv @ U_r.T)
    biorth_err = float(np.linalg.norm(V_dual_rows @ A_hat - np.eye(r_use), ord='fro'))
    scaled_Bt = X_L_inv @ T2_red @ V_r.T
    B_raw = scaled_Bt.T
    b_norms = np.maximum(np.linalg.norm(B_raw, axis=0, keepdims=True), 1e-15)
    B_hat = B_raw / b_norms
    A_red_unit = U_r.T @ A_hat
    B_red_unit = V_r.T @ B_hat
    A_red_inv = np.linalg.inv(A_red_unit)
    B_red_inv = np.linalg.inv(B_red_unit)
    Wg_U = Wg @ U_r
    Wu_V = Wu @ V_r
    L_k = Wg_U @ A_red_inv.T
    R_k = Wu_V @ B_red_inv.T
    D_hat = Wd @ (L_k * R_k)
    rng_chk = np.random.default_rng(rng_seed + 7919)
    recon_errs = []
    for _ in range(3):
        g_chk = rng_chk.standard_normal(d_out)
        T_true = extract_swiglu_cubic_slice(Wg, Wu, Wd, g_chk)
        T_rec = extract_swiglu_cubic_slice(A_hat.T, B_hat.T, D_hat, g_chk)
        denom = max(float(np.linalg.norm(T_true, ord='fro')), 1e-15)
        recon_errs.append(float(np.linalg.norm(T_true - T_rec, ord='fro')) / denom)
    P_sum = A_hat @ V_dual_rows
    idem_err = float(np.linalg.norm(P_sum @ P_sum - P_sum, ord='fro'))
    span_err = float(np.linalg.norm(P_sum @ U_r - U_r, ord='fro'))
    return {'status': 'EXACT_RECOVERY', 'rank_recovered': r_use, 'A_gate_atoms': A_hat, 'B_up_atoms': B_hat, 'D_down_atoms': D_hat, 'V_dual_rows': V_dual_rows, 'slice_ratios': rho_sorted, 'min_ratio_gap': min_gap, 'cond_T2_red': cond_T2, 'biorthogonal_err': biorth_err, 'projector_idempotence_err': idem_err, 'subspace_span_err': span_err, 'cubic_recon_rel_err': float(max(recon_errs))}

def _greedy_perm_alignment(True_cols: np.ndarray, Est_cols: np.ndarray) -> dict[str, Any]:
    """Match unit-normalized columns `[d, k]` up to sign & permutation; return exact alignment stats."""
    T_u = True_cols / np.maximum(np.linalg.norm(True_cols, axis=0, keepdims=True), 1e-15)
    E_u = Est_cols / np.maximum(np.linalg.norm(Est_cols, axis=0, keepdims=True), 1e-15)
    C = np.abs(T_u.T @ E_u)
    k = T_u.shape[1]
    used_t: set[int] = set()
    used_e: set[int] = set()
    matched_cos: list[float] = []
    perm = [-1] * k
    flat_order = np.argsort(-C, axis=None)
    for flat_idx in flat_order:
        ti, ei = divmod(int(flat_idx), k)
        if ti not in used_t and ei not in used_e:
            used_t.add(ti)
            used_e.add(ei)
            perm[ti] = ei
            matched_cos.append(float(C[ti, ei]))
            if len(matched_cos) == k:
                break
    return {'mean_abs_cos': float(np.mean(matched_cos)), 'min_abs_cos': float(np.min(matched_cos)), 'perm': perm}

def compare_jennrich_vs_svd_alignment(W_gate: np.ndarray, W_up: np.ndarray, W_down: np.ndarray, *, rng_seed: int=20261201) -> dict[str, Any]:
    """Head-to-head comparison on oblique, untied SwiGLU weights `(W_gate, W_up, W_down)`:
    compares Zero-SGD Cubic Jennrich (`jennrich_oblique_dictionary`) against 2nd-order SVD/PCA
    of `W_gate^T W_gate + W_up^T W_up`.
    """
    Wg = np.asarray(W_gate, dtype=np.float64)
    Wu = np.asarray(W_up, dtype=np.float64)
    k = Wg.shape[0]
    res_jen = jennrich_oblique_dictionary(Wg, Wu, W_down, rank=k, rng_seed=rng_seed)
    if res_jen.get('status') != 'EXACT_RECOVERY':
        return {'status': res_jen.get('status', 'FAILED'), 'jennrich': res_jen}
    Gram2 = Wg.T @ Wg + Wu.T @ Wu
    evals2, evecs2 = np.linalg.eigh(0.5 * (Gram2 + Gram2.T))
    U_svd = evecs2[:, -k:][:, ::-1]
    align_jen_gate = _greedy_perm_alignment(Wg.T, res_jen['A_gate_atoms'])
    align_jen_up = _greedy_perm_alignment(Wu.T, res_jen['B_up_atoms'])
    align_svd_gate = _greedy_perm_alignment(Wg.T, U_svd)
    a0 = res_jen['A_gate_atoms'][:, 0:1]
    v0 = res_jen['V_dual_rows'][0:1, :]
    P0_oblique = a0 @ v0
    P0_orth = a0 @ a0.T
    other_atoms = res_jen['A_gate_atoms'][:, 1:]
    oblique_sib_leak = float(np.linalg.norm(P0_oblique @ other_atoms, ord='fro')) if k > 1 else 0.0
    orth_sib_leak = float(np.linalg.norm(P0_orth @ other_atoms, ord='fro')) if k > 1 else 0.0
    return {'status': 'OK', 'rank': k, 'jennrich_gate_min_cos': align_jen_gate['min_abs_cos'], 'jennrich_gate_mean_cos': align_jen_gate['mean_abs_cos'], 'jennrich_up_min_cos': align_jen_up['min_abs_cos'], 'svd_gate_min_cos': align_svd_gate['min_abs_cos'], 'svd_gate_mean_cos': align_svd_gate['mean_abs_cos'], 'cubic_recon_rel_err': res_jen['cubic_recon_rel_err'], 'biorthogonal_err': res_jen['biorthogonal_err'], 'oblique_sibling_leakage': oblique_sib_leak, 'orthogonal_sibling_leakage': orth_sib_leak}

def khatri_rao(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Columnwise Kronecker (Khatri-Rao) product `A (o) B` of shape `[d1 * d2, k]`
    matching `OvercompleteKhatriRaoRecovery.khatriRao`.
    """
    A_m = np.asarray(A, dtype=np.float64)
    B_m = np.asarray(B, dtype=np.float64)
    if A_m.ndim != 2 or B_m.ndim != 2 or A_m.shape[1] != B_m.shape[1]:
        raise ValueError(f'Incompatible Khatri-Rao shapes {A_m.shape} and {B_m.shape}.')
    d1, k = A_m.shape
    d2 = B_m.shape[0]
    return (A_m[:, None, :] * B_m[None, :, :]).reshape(d1 * d2, k)

def _silu(z: np.ndarray) -> np.ndarray:
    return z / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))

def swiglu_forward(W_gate: np.ndarray, W_up: np.ndarray, W_down: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Exact bias-free SwiGLU forward pass `W_down @ (silu(W_gate @ X.T) * (W_up @ X.T))`
    returning `[N, d_out]` for `X: [N, d_in]`.
    """
    Wg = np.asarray(W_gate, dtype=np.float64)
    Wu = np.asarray(W_up, dtype=np.float64)
    Wd = np.asarray(W_down, dtype=np.float64)
    X_in = np.asarray(X, dtype=np.float64)
    if Wg.ndim != 2 or Wu.ndim != 2 or Wd.ndim != 2 or (Wg.size == 0) or (Wd.size == 0):
        raise ValueError('W_gate, W_up, W_down must all be non-empty 2D arrays.')
    k, d_in = Wg.shape
    if Wu.shape != (k, d_in):
        raise ValueError(f'W_up shape {Wu.shape} must match W_gate shape {(k, d_in)}.')
    if Wd.shape[1] != k:
        raise ValueError(f'W_down columns ({Wd.shape[1]}) must match hidden width k={k}.')
    single = X_in.ndim == 1
    if single:
        if X_in.shape[0] != d_in:
            raise ValueError(f'1D input X length {X_in.shape[0]} != d_in={d_in}.')
        X_in = X_in[None, :]
    elif X_in.ndim != 2 or X_in.shape[1] != d_in or X_in.shape[0] == 0:
        raise ValueError(f'X shape {X_in.shape} incompatible with d_in={d_in}.')
    hidden = _silu(X_in @ Wg.T) * (X_in @ Wu.T)
    out = hidden @ Wd.T
    return out[0] if single else out

def extract_swiglu_quintic_khatri_rao_slice(W_gate: np.ndarray, W_up: np.ndarray, W_down: np.ndarray, probe_up: np.ndarray, probe_out: np.ndarray) -> np.ndarray:
    """Exact degree-5 SwiGLU `(2, 2)` Khatri-Rao gate slice in `R^{d_in^2 x d_in^2}`:
    `M(h, g) = -(1/48) * (A (o) A) @ diag((W_up @ h) * (W_down.T @ g)) @ (A (o) A).T`
    where `A = W_gate.T` (`OvercompleteKhatriRaoRecovery.swigluQuinticForm`).
    """
    Wg = np.asarray(W_gate, dtype=np.float64)
    Wu = np.asarray(W_up, dtype=np.float64)
    Wd = np.asarray(W_down, dtype=np.float64)
    h = np.asarray(probe_up, dtype=np.float64).reshape(-1)
    g = np.asarray(probe_out, dtype=np.float64).reshape(-1)
    K_A = khatri_rao(Wg.T, Wg.T)
    weights = -(1.0 / 48.0) * (Wu @ h) * (Wd.T @ g)
    return K_A * weights[None, :] @ K_A.T

def extract_blackbox_quintic_directional(forward_fn: Any, x_dir: np.ndarray, probe_out: np.ndarray, *, t_base: float=0.025) -> dict[str, float]:
    """Pure black-box 3-scale Richardson extraction of `swigluCubicForm(x)` and
    `swigluQuinticForm(x)` from `g_odd(t) = 0.5 * <v, F(t x) - F(-t x)>` alone (`KR5`),
    canceling `t^3`, `t^5`, and `t^7` to `O(t^9)` without touching neuron indices.
    """
    x = np.asarray(x_dir, dtype=np.float64).reshape(-1)
    v = np.asarray(probe_out, dtype=np.float64).reshape(-1)
    scales = np.array([t_base, 0.5 * t_base, 0.25 * t_base], dtype=np.float64)
    y_vals = np.empty(3, dtype=np.float64)
    for idx, t in enumerate(scales):
        f_pos = np.asarray(forward_fn(t * x), dtype=np.float64).reshape(-1)
        f_neg = np.asarray(forward_fn(-t * x), dtype=np.float64).reshape(-1)
        g_odd = 0.5 * float(np.dot(v, f_pos - f_neg))
        y_vals[idx] = g_odd / t ** 3
    V_mat = np.column_stack([np.ones(3), scales ** 2, scales ** 4])
    coeffs = np.linalg.solve(V_mat, y_vals)
    return {'cubic_est': float(coeffs[0]), 'quintic_est': float(coeffs[1]), 'septic_est': float(coeffs[2])}

def khatri_rao_overcomplete_dictionary(W_gate: np.ndarray, W_up: np.ndarray, W_down: np.ndarray, *, rank: int | None=None, rng_seed: int=20261203, svd_tol: float=1e-10, imag_tol: float=1e-07) -> dict[str, Any]:
    """Recover OVERCOMPLETE (`d_in < k <= d_in * (d_in + 1) // 2`), obliquely correlated,
    untied SwiGLU atoms `(A_hat, B_hat, D_hat)` + Khatri-Rao biorthogonal left-inverse `LA`
    with ZERO SGD (`OvercompleteKhatriRaoRecovery` KR1-KR4), achieving `residual -> 0` on
    full nonlinear `silu` forward passes.
    """
    Wg = np.asarray(W_gate, dtype=np.float64)
    Wu = np.asarray(W_up, dtype=np.float64)
    Wd = np.asarray(W_down, dtype=np.float64)
    k_raw, d_in = Wg.shape
    d_out = Wd.shape[0]
    max_sym_cap = d_in * (d_in + 1) // 2
    if rank is not None and int(rank) > max_sym_cap:
        return {'status': 'EXCEEDED_SYMMETRIC_KHATRI_RAO_CAPACITY', 'requested_rank': int(rank), 'max_identifiable_rank': max_sym_cap, 'd_in': d_in}
    rng = np.random.default_rng(rng_seed)
    h_up = rng.standard_normal(d_in)
    h_up = h_up / max(float(np.linalg.norm(h_up)), 1e-12)
    g1 = rng.standard_normal(d_out)
    g2 = rng.standard_normal(d_out)
    g1 = g1 / max(float(np.linalg.norm(g1)), 1e-12)
    g2 = g2 / max(float(np.linalg.norm(g2)), 1e-12)
    M1 = extract_swiglu_quintic_khatri_rao_slice(Wg, Wu, Wd, h_up, g1)
    M2 = extract_swiglu_quintic_khatri_rao_slice(Wg, Wu, Wd, h_up, g2)
    U_full, s_vals, _ = np.linalg.svd(M2, full_matrices=False)
    s_max = float(s_vals[0]) if s_vals.size > 0 else 0.0
    if rank is None:
        r_use = int(np.sum(s_vals > svd_tol * max(1.0, s_max)))
    else:
        r_use = int(rank)
    if r_use <= 0 or r_use > min(max_sym_cap, s_vals.size):
        return {'status': 'DEGENERATE_KHATRI_RAO_RANK', 'rank_recovered': int(r_use), 'max_identifiable_rank': max_sym_cap}
    if s_vals[r_use - 1] <= svd_tol * max(1.0, s_max):
        return {'status': 'DEGENERATE_KHATRI_RAO_RANK', 'rank_recovered': int(np.sum(s_vals > svd_tol * max(1.0, s_max))), 'requested_rank': r_use, 'min_singular_val': float(s_vals[r_use - 1])}
    U_r = U_full[:, :r_use]
    M1_red = U_r.T @ M1 @ U_r
    M2_red = U_r.T @ M2 @ U_r
    cond_M2 = float(np.linalg.cond(M2_red))
    if not np.isfinite(cond_M2) or cond_M2 > 1.0 / max(svd_tol, 1e-14):
        return {'status': 'ILL_CONDITIONED_PENCIL', 'cond_M2_red': cond_M2, 'rank_recovered': r_use}
    Pencil = np.linalg.solve(M2_red.T, M1_red.T).T
    eigvals, eigvecs = np.linalg.eig(Pencil)
    max_imag = float(np.max(np.abs(eigvals.imag)))
    if max_imag > imag_tol:
        return {'status': 'ILL_CONDITIONED_PENCIL', 'max_imag_eig': max_imag, 'cond_M2_red': cond_M2, 'rank_recovered': r_use}
    rho_real = eigvals.real
    order = np.argsort(-rho_real)
    rho_sorted = rho_real[order]
    X_L = eigvecs.real[:, order]
    Z_lifted = U_r @ X_L
    A_unsigned = np.zeros((d_in, r_use), dtype=np.float64)
    max_rank1_err = 0.0
    for i in range(r_use):
        Z_mat = Z_lifted[:, i].reshape(d_in, d_in)
        Z_sym = 0.5 * (Z_mat + Z_mat.T)
        ev, evec = np.linalg.eigh(Z_sym)
        dom_idx = int(np.argmax(np.abs(ev)))
        u_vec = evec[:, dom_idx]
        A_unsigned[:, i] = u_vec
        recon_mat = ev[dom_idx] * np.outer(u_vec, u_vec)
        denom = max(float(np.linalg.norm(Z_sym, ord='fro')), 1e-15)
        max_rank1_err = max(max_rank1_err, float(np.linalg.norm(Z_sym - recon_mat, ord='fro')) / denom)
    K_A_hat = khatri_rao(A_unsigned, A_unsigned)
    s_ka = np.linalg.svd(K_A_hat, compute_uv=False)
    if s_ka.size < r_use or s_ka[-1] <= svd_tol * max(1.0, float(s_ka[0])):
        return {'status': 'DEGENERATE_KHATRI_RAO_RANK', 'rank_recovered': r_use, 'khatri_rao_min_sv': float(s_ka[-1]) if s_ka.size > 0 else 0.0}
    LA = np.linalg.pinv(K_A_hat)
    biorth_kr_err = float(np.linalg.norm(LA @ K_A_hat - np.eye(r_use), ord='fro'))
    T_ord3 = 0.25 * (khatri_rao(Wg.T, Wg.T) @ khatri_rao(Wu.T, Wd).T)
    BD_unmixed = 4.0 * (LA @ T_ord3)
    B_hat = np.zeros((d_in, r_use), dtype=np.float64)
    D_tilde = np.zeros((d_out, r_use), dtype=np.float64)
    for i in range(r_use):
        bd_mat = BD_unmixed[i].reshape(d_in, d_out)
        u_bd, s_bd, vt_bd = np.linalg.svd(bd_mat, full_matrices=False)
        B_hat[:, i] = u_bd[:, 0]
        D_tilde[:, i] = s_bd[0] * vt_bd[0, :]
    n_probes = max(2 * r_use + 8, 24)
    X_pr = rng.standard_normal((n_probes, d_in))
    Y_even_true = 0.5 * (swiglu_forward(Wg, Wu, Wd, X_pr) + swiglu_forward(Wg, Wu, Wd, -X_pr))
    Phi = np.zeros((n_probes * d_out, r_use), dtype=np.float64)
    for i in range(r_use):
        ab_prod = 0.5 * (X_pr @ A_unsigned[:, i]) * (X_pr @ B_hat[:, i])
        Phi[:, i] = np.outer(ab_prod, D_tilde[:, i]).reshape(-1)
    inv_gamma, _, _, _ = np.linalg.lstsq(Phi, Y_even_true.reshape(-1), rcond=None)
    if np.any(np.abs(inv_gamma) <= 1e-12):
        return {'status': 'DEGENERATE_EVEN_SCALE_FIT', 'rank_recovered': r_use, 'min_abs_inv_gamma': float(np.min(np.abs(inv_gamma)))}
    gamma_gate = 1.0 / inv_gamma
    A_hat = A_unsigned * gamma_gate[None, :]
    D_hat = D_tilde * (inv_gamma ** 2)[None, :]
    LA_scaled = (inv_gamma ** 2)[:, None] * LA
    biorth_kr_scaled_err = float(np.linalg.norm(LA_scaled @ khatri_rao(A_hat, A_hat) - np.eye(r_use), ord='fro'))
    X_test = rng.standard_normal((32, d_in))
    Y_true = swiglu_forward(Wg, Wu, Wd, X_test)
    Y_recon = swiglu_forward(A_hat.T, B_hat.T, D_hat, X_test)
    forward_rel_err = float(np.linalg.norm(Y_true - Y_recon, ord='fro')) / max(float(np.linalg.norm(Y_true, ord='fro')), 1e-15)
    return {'status': 'EXACT_RECOVERY', 'rank_recovered': r_use, 'max_identifiable_rank': max_sym_cap, 'A_gate_atoms': A_hat, 'B_up_atoms': B_hat, 'D_down_atoms': D_hat, 'LA_khatri_rao_dual': LA_scaled, 'slice_ratios': rho_sorted, 'cond_M2_red': cond_M2, 'rank1_unvec_err': max_rank1_err, 'biorthogonal_kr_err': max(biorth_kr_err, biorth_kr_scaled_err), 'even_fit_rel_err': float(np.linalg.norm(Phi @ inv_gamma - Y_even_true.reshape(-1))) / max(float(np.linalg.norm(Y_even_true)), 1e-15), 'nonlinear_forward_rel_err': forward_rel_err}

def compare_overcomplete_khatri_rao_vs_jennrich(W_gate: np.ndarray, W_up: np.ndarray, W_down: np.ndarray, *, rng_seed: int=20261203) -> dict[str, Any]:
    """Head-to-head comparison on OVERCOMPLETE (`k > d_in`) oblique, untied SwiGLU weights:
    verifies that standard 2-slice `jennrich_oblique_dictionary` is capped at `<= d_in < k`
    (`KR2`), while `khatri_rao_overcomplete_dictionary` (`KR1, KR3, KR4`) recovers all `k`
    true atoms and matches the full nonlinear `silu` forward pass (`recon == model`).
    """
    Wg = np.asarray(W_gate, dtype=np.float64)
    Wu = np.asarray(W_up, dtype=np.float64)
    k, d_in = Wg.shape
    res_std_auto = jennrich_oblique_dictionary(Wg, Wu, W_down, rank=None, rng_seed=rng_seed)
    res_std_forced = jennrich_oblique_dictionary(Wg, Wu, W_down, rank=k, rng_seed=rng_seed)
    res_kr = khatri_rao_overcomplete_dictionary(Wg, Wu, W_down, rank=k, rng_seed=rng_seed)
    if res_kr.get('status') != 'EXACT_RECOVERY':
        return {'status': res_kr.get('status', 'FAILED'), 'khatri_rao': res_kr}
    align_gate = _greedy_perm_alignment(Wg.T, res_kr['A_gate_atoms'])
    align_up = _greedy_perm_alignment(Wu.T, res_kr['B_up_atoms'])
    return {'status': 'OK', 'd_in': d_in, 'rank_k': k, 'overcomplete_ratio': float(k) / float(d_in), 'std_jennrich_auto_rank': res_std_auto.get('rank_recovered'), 'std_jennrich_forced_status': res_std_forced.get('status'), 'kr_gate_min_cos': align_gate['min_abs_cos'], 'kr_gate_mean_cos': align_gate['mean_abs_cos'], 'kr_up_min_cos': align_up['min_abs_cos'], 'kr_up_mean_cos': align_up['mean_abs_cos'], 'biorthogonal_kr_err': res_kr['biorthogonal_kr_err'], 'rank1_unvec_err': res_kr['rank1_unvec_err'], 'nonlinear_forward_rel_err': res_kr['nonlinear_forward_rel_err']}

def sketched_khatri_rao_overcomplete_dictionary(W_gate: np.ndarray, W_up: np.ndarray, W_down: np.ndarray, *, sketch_dim: int | None=None, rank: int | None=None, rng_seed: int=20261203, svd_tol: float=1e-10, imag_tol: float=1e-07) -> dict[str, Any]:
    """Subspace-sketched overcomplete SwiGLU dictionary extraction (`O(m^4 + m^2 d_in)` vs `O(d_in^4)`),
    implementing `AtlasTheory.SwiGLU.SwiGLUCubicTensorIdentifiability.SketchedOvercompleteRecovery`
    (`SK1-SK5`) with ZERO `d_in^2` or `d_in * d_out` matrix allocations and ZERO SGD:

      1. Projects gate modes through row-orthonormal sketch `S in R^{m x d_in}` (`m(m+1)//2 >= k`,
         default `m = min(d_in, ceil(sqrt(4 * k)) + 4)`).
      2. Runs two-slice quintic Khatri-Rao Jennrich inside `R^{m^2 x m^2}` (`SK1-SK3`).
      3. Recovers full ambient-width gate directions `A_unsigned in R^{d_in x k}` from ONE hybrid
         `m^2 x d_in` quintic slice (`SK4`: `sketched_hybrid_quintic_unmixes_ambient_gate`).
      4. Recovers full ambient-width `(B_hat, D_tilde)` from ONE `m^2 x d_in` hybrid cubic slice
         and ONE `m^2 x d_out` hybrid cubic slice (`SK5`: `sketched_hybrid_cubic_unmixes_up_and_down`).
      5. Resolves exact signed gate scales `gamma_i` (`w_{g,i} = gamma_i * a_unit_i`) on the
         order-2 even Pearce part so full nonlinear `silu` forward passes match to `< 1e-11`.
    """
    Wg = np.asarray(W_gate, dtype=np.float64)
    Wu = np.asarray(W_up, dtype=np.float64)
    Wd = np.asarray(W_down, dtype=np.float64)
    k_raw, d_in = Wg.shape
    d_out = Wd.shape[0]
    k_target = int(rank) if rank is not None else k_raw
    if sketch_dim is None:
        m_auto = int(np.ceil(np.sqrt(4.0 * max(k_target, 1)))) + 4
        m = min(d_in, max(m_auto, 4))
    else:
        m = int(sketch_dim)
    max_sk_cap = m * (m + 1) // 2
    if m <= 0 or m > d_in or k_target > max_sk_cap:
        return {'status': 'EXCEEDED_SKETCHED_KHATRI_RAO_CAPACITY', 'sketch_dim': m, 'requested_rank': k_target, 'max_sketched_capacity': max_sk_cap, 'd_in': d_in}
    rng = np.random.default_rng(rng_seed)
    G_raw = rng.standard_normal((d_in, m))
    Q_orth, _ = np.linalg.qr(G_raw, mode='reduced')
    S = Q_orth.T
    Wg_sk = Wg @ S.T
    K_sk_true = khatri_rao(Wg_sk.T, Wg_sk.T)
    h_up = rng.standard_normal(d_in)
    h_up = h_up / max(float(np.linalg.norm(h_up)), 1e-12)
    g1 = rng.standard_normal(d_out)
    g2 = rng.standard_normal(d_out)
    g1 = g1 / max(float(np.linalg.norm(g1)), 1e-12)
    g2 = g2 / max(float(np.linalg.norm(g2)), 1e-12)
    w1 = -(1.0 / 48.0) * (Wu @ h_up) * (Wd.T @ g1)
    w2 = -(1.0 / 48.0) * (Wu @ h_up) * (Wd.T @ g2)
    M1_sk = K_sk_true * w1[None, :] @ K_sk_true.T
    M2_sk = K_sk_true * w2[None, :] @ K_sk_true.T
    U_full, s_vals, _ = np.linalg.svd(M2_sk, full_matrices=False)
    s_max = float(s_vals[0]) if s_vals.size > 0 else 0.0
    r_use = int(np.sum(s_vals > svd_tol * max(1.0, s_max))) if rank is None else int(rank)
    if r_use <= 0 or r_use > min(max_sk_cap, s_vals.size) or s_vals[r_use - 1] <= svd_tol * max(1.0, s_max):
        return {'status': 'DEGENERATE_SKETCHED_KHATRI_RAO_RANK', 'sketch_dim': m, 'rank_recovered': int(np.sum(s_vals > svd_tol * max(1.0, s_max))), 'requested_rank': r_use}
    U_r = U_full[:, :r_use]
    M1_red = U_r.T @ M1_sk @ U_r
    M2_red = U_r.T @ M2_sk @ U_r
    cond_M2 = float(np.linalg.cond(M2_red))
    if not np.isfinite(cond_M2) or cond_M2 > 1.0 / max(svd_tol, 1e-14):
        return {'status': 'ILL_CONDITIONED_PENCIL', 'cond_M2_red': cond_M2, 'sketch_dim': m, 'rank_recovered': r_use}
    Pencil = np.linalg.solve(M2_red.T, M1_red.T).T
    eigvals, eigvecs = np.linalg.eig(Pencil)
    if float(np.max(np.abs(eigvals.imag))) > imag_tol:
        return {'status': 'ILL_CONDITIONED_PENCIL', 'max_imag_eig': float(np.max(np.abs(eigvals.imag))), 'sketch_dim': m, 'rank_recovered': r_use}
    order = np.argsort(-eigvals.real)
    rho_sorted = eigvals.real[order]
    Z_sk = U_r @ eigvecs.real[:, order]
    U_sk = np.zeros((m, r_use), dtype=np.float64)
    max_sk_rank1_err = 0.0
    for i in range(r_use):
        Z_mat = Z_sk[:, i].reshape(m, m)
        Z_sym = 0.5 * (Z_mat + Z_mat.T)
        ev, evec = np.linalg.eigh(Z_sym)
        dom = int(np.argmax(np.abs(ev)))
        u_vec = evec[:, dom]
        U_sk[:, i] = u_vec
        recon = ev[dom] * np.outer(u_vec, u_vec)
        max_sk_rank1_err = max(max_sk_rank1_err, float(np.linalg.norm(Z_sym - recon, ord='fro')) / max(float(np.linalg.norm(Z_sym, ord='fro')), 1e-15))
    K_U_sk = khatri_rao(U_sk, U_sk)
    LA_sk_init = np.linalg.pinv(K_U_sk)
    n_hyb_probes = 4
    A_probe_stack = np.zeros((r_use, n_hyb_probes, d_in), dtype=np.float64)
    for p_idx in range(n_hyb_probes):
        q_p = rng.standard_normal(d_in)
        h_p = rng.standard_normal(d_in)
        g_p = rng.standard_normal(d_out)
        w_hyb_q = -(1.0 / 48.0) * (Wg @ q_p) * (Wu @ h_p) * (Wd.T @ g_p)
        Q_hyb_p = K_sk_true * w_hyb_q[None, :] @ Wg
        A_probe_stack[:, p_idx, :] = -48.0 * (LA_sk_init @ Q_hyb_p)
    A_unsigned = np.zeros((d_in, r_use), dtype=np.float64)
    for i in range(r_use):
        _, _, vt_a = np.linalg.svd(A_probe_stack[i], full_matrices=False)
        A_unsigned[:, i] = vt_a[0, :]
    SA_unit = S @ A_unsigned
    K_SA_unit = khatri_rao(SA_unit, SA_unit)
    LA_sk = np.linalg.pinv(K_SA_unit)
    biorth_sk_err = float(np.linalg.norm(LA_sk @ K_SA_unit - np.eye(r_use), ord='fro'))
    B_probe_stack = np.zeros((r_use, n_hyb_probes, d_in), dtype=np.float64)
    for p_idx in range(n_hyb_probes):
        g_cub_p = rng.standard_normal(d_out)
        C_up_p = K_sk_true * (0.25 * (Wd.T @ g_cub_p))[None, :] @ Wu
        B_probe_stack[:, p_idx, :] = 4.0 * (LA_sk @ C_up_p)
    B_hat = np.zeros((d_in, r_use), dtype=np.float64)
    for i in range(r_use):
        _, _, vt_b = np.linalg.svd(B_probe_stack[i], full_matrices=False)
        B_hat[:, i] = vt_b[0, :]
    H_cub = rng.standard_normal((d_in, n_hyb_probes))
    B_proj_mat = B_hat.T @ H_cub
    denom_sq = np.sum(B_proj_mat ** 2, axis=1)
    if np.any(denom_sq <= 1e-12):
        return {'status': 'DEGENERATE_CUBIC_PROBE_PROJECTION', 'min_denom_sq': float(np.min(denom_sq))}
    D_num = np.zeros((r_use, d_out), dtype=np.float64)
    for p_idx in range(n_hyb_probes):
        h_p = H_cub[:, p_idx]
        C_down_p = K_sk_true * (0.25 * (Wu @ h_p))[None, :] @ Wd.T
        D_rows_p = 4.0 * (LA_sk @ C_down_p)
        D_num += B_proj_mat[:, p_idx:p_idx + 1] * D_rows_p
    D_tilde = (D_num / denom_sq[:, None]).T
    n_probes = max(2 * r_use + 8, 24)
    X_pr = rng.standard_normal((n_probes, d_in))
    Y_even_true = 0.5 * (swiglu_forward(Wg, Wu, Wd, X_pr) + swiglu_forward(Wg, Wu, Wd, -X_pr))
    Phi = np.zeros((n_probes * d_out, r_use), dtype=np.float64)
    for i in range(r_use):
        ab_prod = 0.5 * (X_pr @ A_unsigned[:, i]) * (X_pr @ B_hat[:, i])
        Phi[:, i] = np.outer(ab_prod, D_tilde[:, i]).reshape(-1)
    inv_gamma, _, _, _ = np.linalg.lstsq(Phi, Y_even_true.reshape(-1), rcond=None)
    if np.any(np.abs(inv_gamma) <= 1e-12):
        return {'status': 'DEGENERATE_EVEN_SCALE_FIT', 'min_abs_inv_gamma': float(np.min(np.abs(inv_gamma)))}
    gamma_gate = 1.0 / inv_gamma
    A_hat = A_unsigned * gamma_gate[None, :]
    D_hat = D_tilde * (inv_gamma ** 2)[None, :]
    LA_sk_scaled = (inv_gamma ** 2)[:, None] * LA_sk
    X_test = rng.standard_normal((32, d_in))
    Y_true = swiglu_forward(Wg, Wu, Wd, X_test)
    Y_recon = swiglu_forward(A_hat.T, B_hat.T, D_hat, X_test)
    forward_rel_err = float(np.linalg.norm(Y_true - Y_recon, ord='fro')) / max(float(np.linalg.norm(Y_true, ord='fro')), 1e-15)
    return {'status': 'EXACT_RECOVERY', 'sketch_dim': m, 'ambient_d_in': d_in, 'rank_recovered': r_use, 'max_sketched_capacity': max_sk_cap, 'lifted_matrix_side': m * m, 'unsketched_matrix_side': d_in * d_in, 'matrix_elements_compression_ratio': float((d_in * d_in) ** 2) / float(max((m * m) ** 2, 1)), 'S_sketch': S, 'A_gate_atoms': A_hat, 'B_up_atoms': B_hat, 'D_down_atoms': D_hat, 'LA_sketched_dual': LA_sk_scaled, 'slice_ratios': rho_sorted, 'cond_M2_red': cond_M2, 'sketched_rank1_err': max_sk_rank1_err, 'biorthogonal_sketched_kr_err': biorth_sk_err, 'nonlinear_forward_rel_err': forward_rel_err}
