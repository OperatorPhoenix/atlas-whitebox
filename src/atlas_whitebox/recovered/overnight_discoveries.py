"""Executable verification engine for the overnight & Round 2 Lean 4 discovery suite (v4: Cells A–P).

DLL-free (pure stdlib + numpy) planted-ground-truth engine matching our verified Lean 4 modules:
  1–12. Cells A–L (Phases 1–7, carried intact from v3)
  13. `MuonSpectralNormGauge`, `StochasticGradientNoiseEscape` & `RectangularLoRANoisePenalty` (Cell M):
      - Polar steepest descent `tr(G^T P) = ||G||_*`, `O(m) x O(n)` equivariance vs. `sign` `O(2)` breaking
      - Newton-Schulz cubic convergence, exact `2/L` Edge-of-Stability 3-regime trichotomy
      - Exact `4:1` FFN rectangular isotropic-noise equilibrium `n B^T B = m A A^T` (`+25%` nuclear overhead)
  14. `MLALatentAttentionGauge`, `SSMRecurrenceStabilityAndMemory` & `TropicalPiecewiseLinearRegions` (Cell N):
      - Exact MLA KV-cache weight absorption & shared `GL(d_c)` gauge; `crossPlaneMix` coupled-RoPE impossibility
        vs. DeepSeek decoupled `[NoPE || RoPE]` exact absorption
      - Orvieto LRU `ell_2 = 1` vs. `ell_1 = sqrt((1+r)/(1-r))` & Vandermonde diagonal observability rank drop
      - Exact DC ReLU tropical decomposition & 1D Zaslavsky `m + 1` region tightness
  15. `CausalInterventionTransport`, `InContextRegressionGradientDescent` & `MirrorDescentNaturalGradientGeometry` (Cell O):
      - Exact Mobius-Harsanyi synergy inversion, Shapley efficiency & simultaneous `L_inf=|R|/4`, `L_2=R^2/4` attainment
      - 1-step parallel linear-attention correlated-key bias vs. exact Kaczmarz / Ridge
      - Entropic Mirror Descent == 1-step tilted RLHF, Softmax Fisher == Covariance Jacobian & `O(sqrt(T log N))` regret
  16. `SpeculativeDecodingCoupling`, `InfoNCEAlignmentUniformity`, `SinkhornOptimalTransportGeometry` &
      `ChinchillaScalingComputeOptimality` (Cell P):
      - Zero-bias speculative maximal coupling + exact `Fin 2` quantized-draft sharpness `alpha = 1 - tanh(Delta/4)`
      - `canonical_simplex_etf` hitting exact InfoNCE global minimum vs. perturbed & collapse penalties
      - Sinkhorn row/col monotone KL descent & 4-corner Hodge invariance `Omega(log pi*) = Omega(C) / eps`
      - Chinchilla compute-optimal `alpha A N^{-alpha} = beta B D^{-beta}` & symmetric over-training excess
"""
from __future__ import annotations
import math
import struct
from fractions import Fraction
from typing import Any, Callable, Sequence
import numpy as np

def sigmoid(z: np.ndarray) -> np.ndarray:
    """Logistic sigmoid gate `1 / (1 + exp(-z))`."""
    z_arr = np.asarray(z, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-z_arr))

def gaussian_cdf(z: np.ndarray) -> np.ndarray:
    """Standard normal CDF `Phi(z) = 0.5 * (1 + erf(z / sqrt(2)))`."""
    z_arr = np.asarray(z, dtype=np.float64)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    return np.array([0.5 * (1.0 + math.erf(float(v) * inv_sqrt2)) for v in z_arr.ravel()], dtype=np.float64).reshape(z_arr.shape)

def sym_step(z: np.ndarray) -> np.ndarray:
    """Symmetric Heaviside step gate (`1` for `z > 0`, `0` for `z < 0`, `1/2` at `0`)."""
    z_arr = np.asarray(z, dtype=np.float64)
    return np.where(z_arr > 0.0, 1.0, np.where(z_arr < 0.0, 0.0, 0.5))

def mean_center(x: np.ndarray) -> np.ndarray:
    """LayerNorm linear mean-centering operator `C(x) = x - mean(x) * 1`."""
    x_arr = np.asarray(x, dtype=np.float64)
    return x_arr - np.mean(x_arr)

def norm_scale(z: np.ndarray, D: float, eps: float) -> float:
    """Normalization denominator `sigma(z) = sqrt(eps + ||z||^2 / D)`."""
    z_arr = np.asarray(z, dtype=np.float64)
    return math.sqrt(eps + float(np.dot(z_arr, z_arr)) / D)

def prenorm_vec(x: np.ndarray, gamma: np.ndarray, D: float, eps: float, *, center: bool=False, shift_bias: np.ndarray | None=None) -> np.ndarray:
    """Pre-RMSNorm (`center=False`) or Pre-LayerNorm (`center=True`) activation `gamma * (C x / sigma(C x)) + beta`."""
    cx = mean_center(x) if center else np.asarray(x, dtype=np.float64)
    nv = np.asarray(gamma, dtype=np.float64) * (cx / norm_scale(cx, D, eps))
    if shift_bias is not None:
        nv = nv + np.asarray(shift_bias, dtype=np.float64)
    return nv

def glu_mlp(v: np.ndarray, Wg: np.ndarray, Wu: np.ndarray, Wd: np.ndarray, gate_fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Bias-free GLU block `Wd @ ((Wg @ v) * gate_fn(Wg @ v) * (Wu @ v))`."""
    zg = Wg @ v
    zu = Wu @ v
    return Wd @ (zg * gate_fn(zg) * zu)

def bilinear_mlp(v: np.ndarray, Wg: np.ndarray, Wu: np.ndarray, Wd: np.ndarray) -> np.ndarray:
    """Pure Pearce bilinear MLP `Wd @ ((Wg @ v) * (Wu @ v))`."""
    return Wd @ (Wg @ v * (Wu @ v))

def sym_bilinear_tensor(vx: np.ndarray, vy: np.ndarray, Wg: np.ndarray, Wu: np.ndarray, Wd: np.ndarray) -> np.ndarray:
    """Symmetric Pearce bilinear tensor `Wd @ (0.5 * ((Wg vx)*(Wu vy) + (Wg vy)*(Wu vx)))`."""
    return Wd @ (0.5 * (Wg @ vx * (Wu @ vy) + Wg @ vy * (Wu @ vx)))

def prenorm_glu_residual(x: np.ndarray, Wg: np.ndarray, Wu: np.ndarray, Wd: np.ndarray, gamma: np.ndarray, D: float, eps: float, gate_fn: Callable[[np.ndarray], np.ndarray], *, center: bool=False, shift_bias: np.ndarray | None=None) -> np.ndarray:
    """Pre-Norm GLU residual block `B(x) = x + GLU(prenorm_vec(x))`."""
    x_arr = np.asarray(x, dtype=np.float64)
    nv = prenorm_vec(x_arr, gamma, D, eps, center=center, shift_bias=shift_bias)
    return x_arr + glu_mlp(nv, Wg, Wu, Wd, gate_fn)

def antipodal_collapse_prediction(x: np.ndarray, Wg: np.ndarray, Wu: np.ndarray, Wd: np.ndarray, gamma: np.ndarray, D: float, eps: float, *, center: bool=False) -> np.ndarray:
    """Exact radical-free rational prediction for `B(x) + B(-x)`:
    `(eps + ||C x||^2 / D)^{-1} * Wd @ ((Wg @ (gamma * C x)) * (Wu @ (gamma * C x)))`.
    """
    cx = mean_center(x) if center else np.asarray(x, dtype=np.float64)
    denom = eps + float(np.dot(cx, cx)) / D
    return bilinear_mlp(np.asarray(gamma, dtype=np.float64) * cx, Wg, Wu, Wd) / denom

def four_point_orthogonal_sphere_probe(x: np.ndarray, y: np.ndarray, Wg: np.ndarray, Wu: np.ndarray, Wd: np.ndarray, gamma: np.ndarray, D: float, eps: float, gate_fn: Callable[[np.ndarray], np.ndarray], *, center: bool=False) -> np.ndarray:
    """Unweighted 4-point antipodal probe on orthogonal pairs `C x _|_ C y`, rescaled by
    `(eps + (||C x||^2 + ||C y||^2) / D) / 4` to recover the exact off-diagonal Pearce tensor
    `sym_bilinear_tensor(gamma * C x, gamma * C y)`.
    """
    cx = mean_center(x) if center else np.asarray(x, dtype=np.float64)
    cy = mean_center(y) if center else np.asarray(y, dtype=np.float64)
    b_p = prenorm_glu_residual(x + y, Wg, Wu, Wd, gamma, D, eps, gate_fn, center=center) + prenorm_glu_residual(-(x + y), Wg, Wu, Wd, gamma, D, eps, gate_fn, center=center)
    b_m = prenorm_glu_residual(x - y, Wg, Wu, Wd, gamma, D, eps, gate_fn, center=center) + prenorm_glu_residual(-(x - y), Wg, Wu, Wd, gamma, D, eps, gate_fn, center=center)
    scale = (eps + (float(np.dot(cx, cx)) + float(np.dot(cy, cy))) / D) / 4.0
    return scale * (b_p - b_m)

def shift_bias_odd_residual_prediction(x: np.ndarray, w: np.ndarray, u: np.ndarray, d: np.ndarray, gamma: np.ndarray, beta: np.ndarray, D: float, eps: float, gate_fn: Callable[[np.ndarray], np.ndarray], *, center: bool=False) -> np.ndarray:
    """Exact shifted antipodal prediction for a single unit `(w, u, d)` when `<w, beta> = 0`:
    `antipodal_collapse_prediction + (<w, n(x)> * <u, beta> * (2 * gate(<w, n(x)>) - 1)) * d`.
    """
    cx = mean_center(x) if center else np.asarray(x, dtype=np.float64)
    nv = prenorm_vec(x, gamma, D, eps, center=center)
    denom = eps + float(np.dot(cx, cx)) / D
    g_cx = np.asarray(gamma, dtype=np.float64) * cx
    even_part = float(np.dot(w, g_cx)) * float(np.dot(u, g_cx)) / denom * d
    zw = float(np.dot(w, nv))
    odd_gate = float(2.0 * gate_fn(np.array([zw]))[0] - 1.0)
    odd_res = zw * float(np.dot(u, beta)) * odd_gate * d
    return even_part + odd_res

def balanced_gauge_edit_cost(du: np.ndarray, dd: np.ndarray, alpha: float) -> float:
    """Coupled squared edit cost `||alpha * du||^2 + ||alpha^{-1} * dd||^2`."""
    if alpha == 0.0:
        raise ValueError('gauge alpha must be nonzero')
    return float(np.dot(alpha * du, alpha * du) + np.dot(dd / alpha, dd / alpha))

def optimal_balanced_gauge(du: np.ndarray, dd: np.ndarray) -> tuple[float, float]:
    """Return `(alpha*, 2 ||du|| ||dd||)` minimizing `balanced_gauge_edit_cost` over `alpha > 0`."""
    nu = float(np.linalg.norm(du))
    nd = float(np.linalg.norm(dd))
    if nu == 0.0 or nd == 0.0:
        raise ValueError('du and dd must be nonzero')
    return (math.sqrt(nd / nu), 2.0 * nu * nd)

def norm_router_scores(x: np.ndarray, W: np.ndarray, b: np.ndarray, D: float, eps: float) -> np.ndarray:
    """Pre-norm MoE router scores `r_i(x) = b_i + <W_i, x> / sqrt(eps + ||x||^2 / D)`."""
    return np.asarray(b, dtype=np.float64) + np.asarray(W, dtype=np.float64) @ x / norm_scale(x, D, eps)

def topk_set(scores: np.ndarray, k: int) -> frozenset[int]:
    """Return the exact strict Top-`k` expert index set (raises if there is a boundary tie)."""
    s = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-s)
    if 0 < k < len(s) and s[order[k - 1]] <= s[order[k]]:
        raise ValueError('Boundary tie in topk_set')
    return frozenset((int(i) for i in order[:k]))

def topk_wall_radius(x: np.ndarray, W: np.ndarray, S: Sequence[int]) -> tuple[float, tuple[int, int], np.ndarray]:
    """Exact zero-slack Euclidean wall distance `r*(x, S)` and adversarial boundary step `delta*`."""
    W_arr = np.asarray(W, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    S_set = set(S)
    n_experts = W_arr.shape[0]
    best_r = float('inf')
    best_pair = (-1, -1)
    best_normal: np.ndarray | None = None
    for i in sorted(S_set):
        for j in range(n_experts):
            if j in S_set:
                continue
            normal = W_arr[i] - W_arr[j]
            nrm = float(np.linalg.norm(normal))
            margin = float(np.dot(normal, x_arr))
            if margin <= 0.0 or nrm == 0.0:
                raise ValueError(f'x is not strictly inside TopKCone for pair ({i}, {j})')
            r = margin / nrm
            if r < best_r:
                best_r = r
                best_pair = (i, j)
                best_normal = normal
    if best_normal is None:
        raise ValueError('No active/inactive expert pair found for TopKCone wall radius')
    delta_star = -(best_r / float(np.linalg.norm(best_normal))) * best_normal
    return (best_r, best_pair, delta_star)

def midpoint_shattering_witness(W: np.ndarray, b: np.ndarray, i: int, j: int, u: np.ndarray, D: float, eps: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Constructive orthogonal-cancellation midpoint shattering witness `(x1, x2, midpoint)` from
    `ReadoutConvexity.prenorm_midpoint_flips_of_pos_bias` whenever `0 < b_i - b_j < ||W_i - W_j|| sqrt(D)`.
    """
    diff_w = np.asarray(W[i] - W[j], dtype=np.float64)
    A = float(np.linalg.norm(diff_w))
    db = float(b[i] - b[j])
    if not 0.0 < db < A * math.sqrt(D):
        raise ValueError(f'Need 0 < b_i - b_j < ||W_i - W_j|| sqrt(D), got db={db}, bound={A * math.sqrt(D)}')
    e = diff_w / A
    u_vec = np.asarray(u, dtype=np.float64)
    u_unit = u_vec / float(np.linalg.norm(u_vec))
    if abs(float(np.dot(e, u_unit))) > 1e-12:
        raise ValueError('u must be orthogonal to W_i - W_j')
    gap = A * A - db * db / D
    t = math.sqrt(db * db * eps / gap + 1.0)
    s = A * t * math.sqrt(D) / db + 1.0
    x1 = -t * e + s * u_unit
    x2 = -t * e - s * u_unit
    mid = 0.5 * (x1 + x2)
    return (x1, x2, mid)

def certify_batch_bias_cycle_infeasibility(W: np.ndarray, X: np.ndarray, S_list: Sequence[Sequence[int]], cycle_edges: Sequence[tuple[int, int, int]]) -> dict[str, Any]:
    """Certify impossibility of a batch Top-`k` routing assignment via a directed Farkas cycle.

    Each entry `(token_idx, i, j)` in `cycle_edges` asserts `i in S[token_idx], j not in S[token_idx]`,
    requiring `b_i - b_j > <W_j - W_i, X[token_idx]>`, i.e., `b_j - b_i < <W_i - W_j, X[token_idx]>`.
    Summing around a closed cycle `i_0 -> i_1 -> ... -> i_0` cancels `b` identically (`1^T G = 0`),
    so `sum_m <W_{i_m} - W_{j_m}, X[t_m]> <= 0` is an exact Farkas infeasibility certificate.
    """
    W_arr = np.asarray(W, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    n_experts = W_arr.shape[0]
    m_edges = len(cycle_edges)
    if m_edges == 0:
        raise ValueError('cycle_edges must be non-empty')
    G = np.zeros((m_edges, n_experts), dtype=np.float64)
    rhs = np.zeros(m_edges, dtype=np.float64)
    for idx, (tok, i, j) in enumerate(cycle_edges):
        S_tok = set(S_list[tok])
        if i not in S_tok or j in S_tok:
            raise ValueError(f'Edge {(tok, i, j)} violates S[{tok}] membership')
        next_i = cycle_edges[(idx + 1) % m_edges][1]
        if j != next_i:
            raise ValueError(f'Edges do not form a closed cycle at index {idx}: {j} != {next_i}')
        G[idx, i] += 1.0
        G[idx, j] -= 1.0
        rhs[idx] = float(np.dot(W_arr[i] - W_arr[j], X_arr[tok]))
    lam = np.ones(m_edges, dtype=np.float64)
    left_null_norm = float(np.linalg.norm(lam @ G))
    cycle_sum = float(np.dot(lam, rhs))
    return {'infeasible': left_null_norm == 0.0 and cycle_sum <= 0.0, 'left_null_norm': left_null_norm, 'cycle_sum': cycle_sum, 'farkas_ray': lam.tolist()}

def bf16_round(x: float) -> float:
    """Bit-exact IEEE-754 `bfloat16` round-to-nearest-even via IEEE binary32 bit layout."""
    if math.isnan(x) or math.isinf(x) or x == 0.0:
        return float(x)
    bits = struct.unpack('>I', struct.pack('>f', float(x)))[0]
    lsb = bits >> 16 & 1
    rounding_bias = 32767 + lsb
    rounded = bits + rounding_bias & 4294901760
    return float(struct.unpack('>f', struct.pack('>I', rounded))[0])

def bf16_sum(xs: Sequence[float]) -> float:
    """Sequential left-to-right `bfloat16` summation with RNE rounding after each addition."""
    acc = 0.0
    for v in xs:
        acc = bf16_round(acc + bf16_round(float(v)))
    return acc

def exact_fan_metrics(f: Sequence[Fraction]) -> dict[str, Fraction]:
    """Exact `Fraction` metrics (`M`, `P`, `N`, `G`, `CS`, `kappa`, `r_star`) matching `ControlFlipLaw`."""
    M = sum(f, Fraction(0))
    P = sum((x for x in f if x > 0), Fraction(0))
    N = sum((-x for x in f if x < 0), Fraction(0))
    G = sum((abs(x) for x in f), Fraction(0))
    if M <= 0:
        raise ValueError(f'Fan margin must be positive, got M={M}')
    CS = P / M
    kappa = G / M
    r_star = M / G
    return {'M': M, 'P': P, 'N': N, 'G': G, 'CS': CS, 'kappa': kappa, 'r_star': r_star}

def inject_cancellation_pair(f: Sequence[Fraction], c: Fraction) -> list[Fraction]:
    """Inject a balanced `(+c, -c)` pair preserving exact margin `M` while raising `CS` and `kappa`."""
    if c <= 0:
        raise ValueError('Cancellation injection c must be > 0')
    return [c, *f, -c]

def higham_gamma(n_terms: int, unit_roundoff: float=2.0 ** (-8)) -> float:
    """Higham summation constant `gamma_N = (N * u) / (1 - N * u)` (default `u = 2^-8` for `bf16`)."""
    nu = n_terms * unit_roundoff
    if nu >= 1.0:
        raise ValueError('N * u >= 1')
    return nu / (1.0 - nu)

def nullspace_projector(K0: np.ndarray, tol: float=1e-12) -> np.ndarray:
    """Exact orthogonal projector `P_null` onto `ker(K0)` via SVD."""
    K0_arr = np.asarray(K0, dtype=np.float64)
    d = K0_arr.shape[1]
    if K0_arr.shape[0] == 0:
        return np.eye(d, dtype=np.float64)
    _, s, vt = np.linalg.svd(K0_arr, full_matrices=True)
    rank = int(np.sum(s > tol))
    null_basis = vt[rank:]
    return null_basis.T @ null_basis

def solve_nullspace_gram_kkt(K0: np.ndarray, A: np.ndarray, tau: np.ndarray, tol: float=1e-11) -> dict[str, Any]:
    """Active-set exact Gram-space KKT solver for `min ||w||^2 s.t. K0 w = 0, A w >= tau`.

    Searches subsets of rows (for small planted K <= 12) to return a verified KKT certificate:
      - `lam >= 0`, `w* = A_proj^T lam`, `K0 w* = 0`, `A w* >= tau`
      - complementary slackness `lam_k * ((A w*)_k - tau_k) = 0`
      - exact Gram value identity `||w*||^2 = lam^T G lam = lam . tau`
    """
    K0_arr = np.asarray(K0, dtype=np.float64)
    A_arr = np.asarray(A, dtype=np.float64)
    tau_arr = np.asarray(tau, dtype=np.float64)
    k_rows = A_arr.shape[0]
    P_null = nullspace_projector(K0_arr)
    A_proj = A_arr @ P_null
    G = A_proj @ A_proj.T
    if np.all(tau_arr <= tol):
        w_zero = np.zeros(A_arr.shape[1], dtype=np.float64)
        lam_zero = np.zeros(k_rows, dtype=np.float64)
        return {'status': 'CERTIFIED_OPTIMAL', 'w_star': w_zero, 'lam': lam_zero, 'gram': G, 'leakage_norm': 0.0, 'norm_sq': 0.0, 'gram_value_gap': 0.0, 'dot_value_gap': 0.0, 'max_comp_slack': 0.0, 'min_margin': float(np.min(-tau_arr)) if k_rows > 0 else 0.0}
    from itertools import combinations
    for r in range(1, k_rows + 1):
        for active in combinations(range(k_rows), r):
            idx = list(active)
            G_sub = G[np.ix_(idx, idx)]
            if abs(float(np.linalg.det(G_sub))) < 1e-12:
                continue
            lam_sub = np.linalg.solve(G_sub, tau_arr[idx])
            if np.any(lam_sub < -tol):
                continue
            lam_sub = np.maximum(lam_sub, 0.0)
            lam = np.zeros(k_rows, dtype=np.float64)
            lam[idx] = lam_sub
            w_star = A_proj.T @ lam
            margins = A_arr @ w_star - tau_arr
            if float(np.min(margins)) < -tol:
                continue
            leakage = float(np.linalg.norm(K0_arr @ w_star))
            norm_sq = float(np.dot(w_star, w_star))
            gram_val = float(lam @ G @ lam)
            dot_val = float(np.dot(lam, tau_arr))
            comp_slack = float(np.max(np.abs(lam * margins)))
            if leakage <= tol and abs(norm_sq - gram_val) <= tol and (abs(norm_sq - dot_val) <= tol) and (comp_slack <= tol):
                return {'status': 'CERTIFIED_OPTIMAL', 'w_star': w_star, 'lam': lam, 'active_set': tuple(idx), 'gram': G, 'leakage_norm': leakage, 'norm_sq': norm_sq, 'gram_value_gap': abs(norm_sq - gram_val), 'dot_value_gap': abs(norm_sq - dot_val), 'max_comp_slack': comp_slack, 'min_margin': float(np.min(margins))}
    return {'status': 'INFEASIBLE_OR_UNRESOLVED', 'gram': G}

def verify_pythagorean_surplus(A: np.ndarray, tau: np.ndarray, w_star: np.ndarray, lam: np.ndarray, u: np.ndarray) -> dict[str, float]:
    """Verify the exact KKT Pythagorean surplus identity:
    `||u||^2 - ||w*||^2 = ||u - w*||^2 + 2 * sum_k lam_k * (<a_k, u> - tau_k)`.
    """
    lhs = float(np.dot(u, u) - np.dot(w_star, w_star))
    diff = u - w_star
    rhs = float(np.dot(diff, diff) + 2.0 * np.dot(lam, A @ u - tau))
    return {'lhs': lhs, 'rhs': rhs, 'residual': abs(lhs - rhs), 'excess_norm_sq': lhs}

def verify_nullspace_farkas_refusal(K0: np.ndarray, A: np.ndarray, tau: np.ndarray, lam: np.ndarray, tol: float=1e-12) -> dict[str, Any]:
    """Verify a Farkas dual infeasibility witness `lam >= 0`, `P_null A^T lam = 0`, `lam . tau > 0`,
    and compute the sharp `AlphaEdit+` preservation-sacrifice floor `(lam . tau) / ||mu||_2`.
    """
    K0_arr = np.asarray(K0, dtype=np.float64)
    A_arr = np.asarray(A, dtype=np.float64)
    tau_arr = np.asarray(tau, dtype=np.float64)
    lam_arr = np.asarray(lam, dtype=np.float64)
    P_null = nullspace_projector(K0_arr)
    proj_dual = P_null @ (A_arr.T @ lam_arr)
    proj_dual_norm = float(np.linalg.norm(proj_dual))
    dual_obj = float(np.dot(lam_arr, tau_arr))
    nonneg = bool(np.all(lam_arr >= 0.0))
    mu, *_ = np.linalg.lstsq(K0_arr.T, A_arr.T @ lam_arr, rcond=None)
    recon_err = float(np.linalg.norm(K0_arr.T @ mu - A_arr.T @ lam_arr))
    mu_norm = float(np.linalg.norm(mu))
    sacrifice_floor = dual_obj / mu_norm if mu_norm > tol else float('inf')
    return {'refused_infeasible': nonneg and proj_dual_norm <= tol and (dual_obj > tol), 'proj_dual_norm': proj_dual_norm, 'dual_obj': dual_obj, 'mu_recon_err': recon_err, 'sacrifice_floor': sacrifice_floor}

def row_softmax_temp(L: np.ndarray, beta: float=1.0) -> np.ndarray:
    """Row-wise softmax at inverse temperature `beta`: `exp(beta * L_ij) / sum_k exp(beta * L_ik)`."""
    scaled = beta * np.asarray(L, dtype=np.float64)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)

def dobrushin_coeff(A: np.ndarray) -> float:
    """Dobrushin ergodicity coefficient `tau(A) = (1/2) max_{i,i'} sum_j |A_ij - A_{i'j}|`."""
    A_arr = np.asarray(A, dtype=np.float64)
    diffs = np.abs(A_arr[:, None, :] - A_arr[None, :, :]).sum(axis=2)
    return 0.5 * float(np.max(diffs))

def hodge_oscillation(L: np.ndarray) -> float:
    """Max 2x2 square-cycle Hodge residue oscillation `Omega(L) = max_{i,i',j,k} (L_ij - L_ik - L_{i'j} + L_{i'k})`."""
    L_arr = np.asarray(L, dtype=np.float64)
    row_diffs = L_arr[:, None, :] - L_arr[None, :, :]
    osc = np.max(row_diffs, axis=2) - np.min(row_diffs, axis=2)
    return float(np.max(osc))

def vec_diameter(V: np.ndarray) -> float:
    """Euclidean convex-hull diameter `max_{i,j} ||V[i] - V[j]||_2` across rows of `V`."""
    V_arr = np.asarray(V, dtype=np.float64)
    diffs = V_arr[:, None, :] - V_arr[None, :, :]
    return float(np.max(np.linalg.norm(diffs, axis=2)))

def uniform_quantize(x: np.ndarray, delta: float) -> np.ndarray:
    """Mid-tread uniform grid quantizer with step `delta` (`|q(x) - x| <= delta / 2`)."""
    if delta <= 0.0:
        raise ValueError('quantization step delta must be > 0')
    return delta * np.round(np.asarray(x, dtype=np.float64) / delta)

def even_odd_split(fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact even/odd decomposition `(E(x), O(x))` with `fn(x) = O(x) + E(x)` and `fn(-x) = E(x) - O(x)`."""
    fp = fn(x)
    fm = fn(-x)
    return (0.5 * (fp + fm), 0.5 * (fp - fm))

def welch_bound(d: int, M: int) -> float:
    """Welch coherence lower bound `sqrt((M - d) / (d * (M - 1)))` for `M > d >= 1`."""
    if not M > d >= 1:
        raise ValueError(f'Need M > d >= 1, got d={d}, M={M}')
    return math.sqrt((M - d) / (d * (M - 1)))

def max_coherence(F: np.ndarray) -> float:
    """Maximum off-diagonal inner-product magnitude `max_{i != j} |<f_i, f_j>|` for column dictionary `F`."""
    G = np.asarray(F, dtype=np.float64).T @ np.asarray(F, dtype=np.float64)
    np.fill_diagonal(G, 0.0)
    return float(np.max(np.abs(G)))

def mercedes_benz_etf() -> np.ndarray:
    """Exact 2 x 3 Mercedes-Benz Equiangular Tight Frame (`M=3, d=2`, coherence `1/2`)."""
    return np.array([[1.0, -0.5, -0.5], [0.0, 0.5 * math.sqrt(3.0), -0.5 * math.sqrt(3.0)]], dtype=np.float64)

def simplex_etf_3x4() -> np.ndarray:
    """Exact 3 x 4 regular-tetrahedron Equiangular Tight Frame (`M=4, d=3`, coherence `1/3`)."""
    inv_s3 = 1.0 / math.sqrt(3.0)
    return inv_s3 * np.array([[1.0, 1.0, -1.0, -1.0], [1.0, -1.0, 1.0, -1.0], [1.0, -1.0, -1.0, 1.0]], dtype=np.float64)

def smoothquant_optimal_scale(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Optimal SmoothQuant channel migration scale `s_j = sqrt(a_j / b_j)`."""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if np.any(a_arr <= 0.0) or np.any(b_arr <= 0.0):
        raise ValueError('SmoothQuant channel scales a, b must be strictly positive')
    return np.sqrt(a_arr / b_arr)

def delta_householder(v: np.ndarray, k: np.ndarray, beta: float, alpha: float=1.0) -> np.ndarray:
    """Gated generalized Householder operator `T_{alpha, beta, k}(v) = alpha * (v - beta * <k, v> * k)`."""
    v_arr = np.asarray(v, dtype=np.float64)
    k_arr = np.asarray(k, dtype=np.float64)
    return alpha * (v_arr - beta * float(np.dot(k_arr, v_arr)) * k_arr)

def delta_mem_update(S: np.ndarray, k: np.ndarray, val: np.ndarray, beta: float, alpha: float=1.0) -> np.ndarray:
    """Gated DeltaNet associative-memory update `S' = alpha * S (I - beta k k^T) + beta * val k^T`."""
    S_arr = np.asarray(S, dtype=np.float64)
    k_arr = np.asarray(k, dtype=np.float64)
    val_arr = np.asarray(val, dtype=np.float64)
    return alpha * (S_arr - beta * np.outer(S_arr @ k_arr, k_arr)) + beta * np.outer(val_arr, k_arr)

def lora_balanced_factors(dW: np.ndarray, r: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Balanced SVD factorization `(B*, A*, ||dW||_*)` with `B*^T B* = A* A*^T = diag(sigma)`."""
    U, s, Vt = np.linalg.svd(np.asarray(dW, dtype=np.float64), full_matrices=False)
    s_r = s[:r]
    root_s = np.sqrt(s_r)
    B_star = U[:, :r] * root_s[None, :]
    A_star = root_s[:, None] * Vt[:r, :]
    return (B_star, A_star, float(np.sum(s_r)))

def sae_sharp_coherence_dictionary(k: int) -> np.ndarray:
    """Exact `(k + 1) x (k + 1)` unit-column dictionary with mutual coherence `mu = 1 / (2k - 1)`
    where `x = sum_{i < k} D[:, i]` ties the false atom `D[:, k]` identically (`k / (2k - 1)`).
    """
    if k < 2:
        raise ValueError('Need k >= 2 for nontrivial sharp coherence witness')
    mu = 1.0 / (2 * k - 1)
    G = np.full((k + 1, k + 1), -mu, dtype=np.float64)
    np.fill_diagonal(G, 1.0)
    G[k, :k] = mu
    G[:k, k] = mu
    L = np.linalg.cholesky(G)
    return L.T

def canonical_simplex_etf(K: int) -> np.ndarray:
    """Canonical `K x K` Simplex ETF (columns are unit vectors `w_i = (e_i - 1/K) / sqrt(1 - 1/K)`)."""
    if K < 2:
        raise ValueError('Need K >= 2')
    I = np.eye(K, dtype=np.float64)
    centered = I - np.full((K, K), 1.0 / K, dtype=np.float64)
    return centered / math.sqrt(1.0 - 1.0 / K)

def householder_matrix(k: np.ndarray, beta: float, alpha: float=1.0) -> np.ndarray:
    """Matrix representation `A = alpha * (I - beta * k k^T)` for unit vector `k`."""
    k_arr = np.asarray(k, dtype=np.float64)
    d = k_arr.shape[0]
    return alpha * (np.eye(d, dtype=np.float64) - beta * np.outer(k_arr, k_arr))

def needle_mass_bound(N: int, beta: float, delta: float) -> float:
    """Worst-case needle attention mass `1 / (1 + (N - 1) * exp(-beta * delta))`."""
    return 1.0 / (1.0 + (N - 1) * math.exp(-beta * delta))

def log_scaled_needle_mass(c: float, delta: float, N: int) -> float:
    """Log-temperature-scaled needle mass at `beta(N) = c * log(N)`."""
    return needle_mass_bound(N, c * math.log(float(N)), delta)

def kl_div(p: np.ndarray, q: np.ndarray) -> float:
    """Discrete KL divergence `sum_i p_i log(p_i / q_i)` with `0 log 0 = 0`."""
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    mask = p_arr > 0.0
    return float(np.sum(p_arr[mask] * np.log(p_arr[mask] / q_arr[mask])))

def tv_dist(p: np.ndarray, q: np.ndarray) -> float:
    """Total variation distance `(1/2) sum_i |p_i - q_i|`."""
    return 0.5 * float(np.sum(np.abs(np.asarray(p, dtype=np.float64) - np.asarray(q, dtype=np.float64))))

def tilted_softmax(q: np.ndarray, beta: float, r: np.ndarray) -> tuple[np.ndarray, float]:
    """Tilted RLHF optimal policy `pi_i proportional to q_i * exp(beta * r_i)` and log-partition `log Z`."""
    q_arr = np.asarray(q, dtype=np.float64)
    r_arr = np.asarray(r, dtype=np.float64)
    m = float(np.max(beta * r_arr))
    unnorm = q_arr * np.exp(beta * r_arr - m)
    Z_shift = float(np.sum(unnorm))
    return (unnorm / Z_shift, m + math.log(Z_shift))

def four_corner(M: np.ndarray) -> float:
    """2x2 four-corner discrete Hodge cycle `M[0,0] - M[0,1] - M[1,0] + M[1,1]`."""
    M_arr = np.asarray(M, dtype=np.float64)
    return float(M_arr[0, 0] - M_arr[0, 1] - M_arr[1, 0] + M_arr[1, 1])

def fourier_mod_add_logits(p: int, a: int, b: int) -> np.ndarray:
    """Complete-spectrum Nyquist Fourier modular-addition logits on `ZMod p` (odd prime `p`):
    `logit(c) = sum_{k=1}^{(p-1)/2} 2 * cos(2 pi k (a + b - c) / p)`.
    """
    half = (p - 1) // 2
    ks = np.arange(1, half + 1, dtype=np.float64)[:, None]
    cs = np.arange(p, dtype=np.float64)[None, :]
    angles = 2.0 * math.pi / p * ks * (a + b - cs)
    return np.sum(2.0 * np.cos(angles), axis=0)

def fourier_unembedding_etf(p: int) -> np.ndarray:
    """Centered unit-column `(p - 1) x p` Fourier unembedding matrix on `ZMod p` (odd `p >= 3`)."""
    half = (p - 1) // 2
    cols = np.zeros((p - 1, p), dtype=np.float64)
    norm_factor = math.sqrt(2.0 / (p - 1))
    for idx, k in enumerate(range(1, half + 1)):
        angles = 2.0 * math.pi * k / p * np.arange(p, dtype=np.float64)
        cols[2 * idx, :] = norm_factor * np.cos(angles)
        cols[2 * idx + 1, :] = norm_factor * np.sin(angles)
    return cols

def invert_prenorm_resblock_banach(y: np.ndarray, W_out: np.ndarray, D: float, eps: float, n_iters: int=50) -> np.ndarray:
    """Banach fixed-point iteration `x_{t+1} = y - W_out @ (x_t / sigma(x_t))` inverting `B(x) = x + f(x)`."""
    x = np.zeros_like(y, dtype=np.float64)
    for _ in range(n_iters):
        x = y - W_out @ (x / norm_scale(x, D, eps))
    return x

def polar_factor(G: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact thin polar factor `P = U V^T` and nuclear norm `||G||_* = sum sigma_i`."""
    U, s, Vt = np.linalg.svd(np.asarray(G, dtype=np.float64), full_matrices=False)
    return (U @ Vt, float(np.sum(s)))

def newton_schulz_polar(G: np.ndarray, n_iters: int=12) -> np.ndarray:
    """Cubic Newton-Schulz polar iteration `X_{t+1} = 0.5 * X_t (3 I - X_t^T X_t)` from `G / ||G||_F`."""
    X = np.asarray(G, dtype=np.float64)
    nrm = float(np.linalg.norm(X, ord='fro'))
    if nrm == 0.0:
        return np.zeros_like(X)
    X = X / nrm
    n = X.shape[1]
    I_n = np.eye(n, dtype=np.float64)
    for _ in range(n_iters):
        X = 0.5 * (X @ (3.0 * I_n - X.T @ X))
    return X

def rectangular_aspect_overhead(m: int, n: int) -> float:
    """Closed-form rectangular isotropic-noise excess ratio `((sqrt(m) - sqrt(n))^2) / sqrt(m * n)`."""
    return (math.sqrt(float(m)) - math.sqrt(float(n))) ** 2 / math.sqrt(float(m * n))

def rot2(theta: float) -> np.ndarray:
    """2x2 planar rotation matrix `R(theta)`."""
    c, s = (math.cos(theta), math.sin(theta))
    return np.array([[c, -s], [s, c]], dtype=np.float64)

def rope_matrix(thetas: Sequence[float]) -> np.ndarray:
    """Block-diagonal `2m x 2m` multi-plane RoPE rotation matrix."""
    m = len(thetas)
    R = np.zeros((2 * m, 2 * m), dtype=np.float64)
    for idx, th in enumerate(thetas):
        R[2 * idx:2 * idx + 2, 2 * idx:2 * idx + 2] = rot2(float(th))
    return R

def tropical_max_affine_from_relu_terms(W_sub: np.ndarray, b_sub: np.ndarray, a_pos: np.ndarray, x: np.ndarray) -> float:
    """Exact `2^m`-way tropical max-affine evaluation `max_{S subseteq I} sum_{i in S} a_i (<w_i, x> + b_i)`."""
    m = W_sub.shape[0]
    if m == 0:
        return 0.0
    z = a_pos * (W_sub @ np.asarray(x, dtype=np.float64) + b_sub)
    best = 0.0
    for mask in range(1, 1 << m):
        total = 0.0
        for i in range(m):
            if mask >> i & 1:
                total += float(z[i])
        if total > best:
            best = total
    return best

def mobius_synergy(f_vals: Sequence[float], n: int) -> list[float]:
    """Exact Mobius-Harsanyi synergy `Delta_f(T) = sum_{U subseteq T} (-1)^(|T|-|U|) f(U)` over bitmasks `0..(2^n - 1)`."""
    size = 1 << n
    out = [0.0] * size
    for T in range(size):
        pop_T = T.bit_count()
        acc = 0.0
        U = T
        while True:
            sign = 1.0 if (pop_T - U.bit_count()) % 2 == 0 else -1.0
            acc += sign * float(f_vals[U])
            if U == 0:
                break
            U = U - 1 & T
        out[T] = acc
    return out

def shapley_from_synergy(synergies: Sequence[float], n: int) -> np.ndarray:
    """Exact Shapley values `phi_i = sum_{T ni i} Delta_f(T) / |T|`."""
    phi = np.zeros(n, dtype=np.float64)
    for T in range(1, 1 << n):
        card = T.bit_count()
        w = float(synergies[T]) / float(card)
        for i in range(n):
            if T >> i & 1:
                phi[i] += w
    return phi

def speculative_coupling_dist(p: np.ndarray, q: np.ndarray) -> tuple[float, np.ndarray]:
    """Exact zero-bias speculative maximal coupling `(alpha, out_dist)` (`alpha = sum min(p, q)`)."""
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    overlap = np.minimum(p_arr, q_arr)
    alpha = float(np.sum(overlap))
    if alpha >= 1.0 - 1e-15:
        return (alpha, overlap.copy())
    residual = np.maximum(p_arr - q_arr, 0.0) / (1.0 - alpha)
    return (alpha, overlap + (1.0 - alpha) * residual)

def infonce_loss(U: np.ndarray, V: np.ndarray, beta: float) -> float:
    """Batch-averaged InfoNCE contrastive loss `(1 / K) sum_i (-log softmax_beta(U[i] @ V^T)[i])`."""
    logits = np.asarray(U, dtype=np.float64) @ np.asarray(V, dtype=np.float64).T
    A = row_softmax_temp(logits, beta=beta)
    K = logits.shape[0]
    return float(-np.mean(np.log(A[np.arange(K), np.arange(K)])))

def sinkhorn_knopp(C: np.ndarray, eps: float, a: np.ndarray, b: np.ndarray, n_iters: int=50) -> tuple[np.ndarray, list[float]]:
    """Entropic Sinkhorn-Knopp scaling on `K = exp(-C / eps)` tracking marginal KL descent."""
    C_arr = np.asarray(C, dtype=np.float64)
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    K_mat = np.exp(-C_arr / eps)
    u = np.ones_like(a_arr)
    v = np.ones_like(b_arr)
    kl_trace: list[float] = []
    for _ in range(n_iters):
        u = a_arr / (K_mat @ v)
        pi_row = u[:, None] * K_mat * v[None, :]
        kl_trace.append(kl_div(b_arr, np.sum(pi_row, axis=0)))
        v = b_arr / (K_mat.T @ u)
        pi_col = u[:, None] * K_mat * v[None, :]
        kl_trace.append(kl_div(a_arr, np.sum(pi_col, axis=1)))
    pi = u[:, None] * K_mat * v[None, :]
    return (pi, kl_trace)

def chinchilla_optimum(A: float, B: float, alpha: float, beta: float, kappa: float, C: float) -> tuple[float, float, float]:
    """Closed-form compute-optimal `(N*, D*, L_red*)` minimizing `A N^{-alpha} + B D^{-beta}` s.t. `kappa N D = C`."""
    G_ratio = (alpha * A / (beta * B)) ** (1.0 / (alpha + beta))
    budget = C / kappa
    N_star = G_ratio * budget ** (beta / (alpha + beta))
    D_star = budget ** (alpha / (alpha + beta)) / G_ratio
    L_star = A * N_star ** (-alpha) + B * D_star ** (-beta)
    return (N_star, D_star, L_star)
