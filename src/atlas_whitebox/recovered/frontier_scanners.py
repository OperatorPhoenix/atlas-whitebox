"""Production native white-box scanners for frontier LLM weights (`atlas_whitebox.recovered.frontier_scanners`).

Pure Python stdlib + `numpy` (DLL-free, zero downloads, zero PyTorch dependency, zero bare `assert`s).
Provides hookless weight-read & optional HuggingFace/safetensors-compatible `state_dict` adapters for:
  1. `AntipodalPearceReader` (`SwiGLUEvenBilinear` × `PreNormBlockExactComposition` × `Depth2ParityObstruction`):
     Exact radical-free Pearce bilinear tensor extraction via 4-point orthogonal sphere probes,
     top symmetric eigenpairs for any readout direction, and Layer-2 cross-norm splitting `4 <C_2 O_1, C_2 E_1>`.
  2. `ALFLBMoeHyperboloidAuditor` (`QuadraticHyperboloidCurvature` × `TopKRouterPolytope` × `MonotoneCycleCertificate`):
     3-regime Pre-RMSNorm router boundary classification (flat hyperplane / curved hyperboloid sheet /
     saturated bias capture), exact apex `r_min(i,j)`, asymptotic cone `cos theta`, vertex normal curvature
     `kappa_vertex`, zero-slack Euclidean wall radius `r*(x, S)`, and complete Bellman-Ford / Farkas
     negative-cycle batch load-bias feasibility solver.
  3. `HyperbolicFloatFragilityScreener` (`ControlFlipLaw` × `FloatCancellationFlipLaw` × `QuantizationLatticeGeometry`):
     `CS`, `kappa = 2*CS - 1`, exact realized-mass hyperbolic `(eps + gamma)/(1 + eps*gamma) * (2*CS - 1)`
     threshold across `fp32`/`fp16`/`bf16`/`fp8_e4m3`/`fp8_e5m2`, SmoothQuant optimal channel scales
     `s_j = sqrt(a_j / b_j)`, and quantized Top-`k` MoE margin `delta * sqrt(d) / 2 < r*(x, S)`.
  4. `HodgeCurlAndSheafDiagnostic` (`DobrushinHodgeRankCollapse` × `KLSoftmaxDuality` ×
     `SpectralGraphExpansionHodge` × `AttentionCircuitCompositionAlgebra`):
     4-corner `H^1` Hodge oscillation `Omega(L)` & Birkhoff-Dobrushin contraction `tanh(beta * Omega(L) / 4)`
     on attention or DPO log-ratio matrices, optimal Chebyshev cellular-sheaf diffusion (`eta* = 2/(lam_1 + lam_max)`)
     converging to the harmonic energy floor `||h||^2` (with exact `C_4` witness `(curl)^2 / 4`), and
     2-layer virtual-head path expansion + 1-shot bigram induction-head copying certificates.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence
import numpy as np

def to_f64(tensor: Any) -> np.ndarray:
    """Convert a numpy array or duck-typed tensor (`.detach().cpu().numpy()`) to `float64` without importing torch."""
    if isinstance(tensor, np.ndarray):
        return np.asarray(tensor, dtype=np.float64)
    if hasattr(tensor, 'detach'):
        tensor = tensor.detach()
    if hasattr(tensor, 'cpu'):
        tensor = tensor.cpu()
    if hasattr(tensor, 'numpy'):
        return np.asarray(tensor.numpy(), dtype=np.float64)
    return np.asarray(tensor, dtype=np.float64)

def _lookup_tensor(state_dict: Mapping[str, Any], candidates: Sequence[str], *, required: bool=True) -> np.ndarray | None:
    for key in candidates:
        if key in state_dict:
            return to_f64(state_dict[key])
    if required:
        raise KeyError(f'None of candidate keys {list(candidates)} found in state_dict')
    return None

def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_arr = np.asarray(z, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-z_arr))

def _gaussian_cdf(z: np.ndarray) -> np.ndarray:
    z_arr = np.asarray(z, dtype=np.float64)
    inv_s2 = 1.0 / math.sqrt(2.0)
    return np.array([0.5 * (1.0 + math.erf(float(v) * inv_s2)) for v in z_arr.ravel()], dtype=np.float64).reshape(z_arr.shape)

def _sym_step(z: np.ndarray) -> np.ndarray:
    z_arr = np.asarray(z, dtype=np.float64)
    return np.where(z_arr > 0.0, 1.0, np.where(z_arr < 0.0, 0.0, 0.5))
GATE_FUNCTIONS: dict[str, Callable[[np.ndarray], np.ndarray]] = {'silu': _sigmoid, 'swiglu': _sigmoid, 'sigmoid': _sigmoid, 'gelu': _gaussian_cdf, 'geglu': _gaussian_cdf, 'relu': _sym_step, 'reglu': _sym_step}

def mean_center(x: np.ndarray) -> np.ndarray:
    """LayerNorm mean-centering projector `C(x) = x - mean(x) * 1`."""
    arr = np.asarray(x, dtype=np.float64)
    return arr - float(np.mean(arr))

def norm_scale(z: np.ndarray, D: float, eps: float) -> float:
    """Pre-Norm denominator `sigma(z) = sqrt(eps + ||z||^2 / D)`."""
    arr = np.asarray(z, dtype=np.float64)
    return math.sqrt(eps + float(np.dot(arr, arr)) / D)

def topk_indices(scores: np.ndarray, k: int) -> set[int]:
    """Deterministic Top-`k` index set (tie-broken by smaller index)."""
    arr = np.asarray(scores, dtype=np.float64)
    order = sorted(range(arr.shape[0]), key=lambda idx: (-float(arr[idx]), idx))
    return set(order[:k])

def row_softmax_temp(L: np.ndarray, beta: float=1.0) -> np.ndarray:
    """Numerically stable row-wise softmax at inverse temperature `beta`."""
    scaled = beta * np.asarray(L, dtype=np.float64)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)

def dobrushin_coeff(A: np.ndarray) -> float:
    """Dobrushin ergodicity coefficient `tau(A) = (1/2) max_{i,i'} sum_j |A_ij - A_{i'j}|`."""
    arr = np.asarray(A, dtype=np.float64)
    diffs = np.abs(arr[:, None, :] - arr[None, :, :]).sum(axis=2)
    return 0.5 * float(np.max(diffs))

def hodge_oscillation(L: np.ndarray) -> float:
    """Max 2x2 4-corner Hodge oscillation `Omega(L) = max_{i,i',j,k} (L_ij - L_ik - L_{i'j} + L_{i'k})`."""
    arr = np.asarray(L, dtype=np.float64)
    row_diffs = arr[:, None, :] - arr[None, :, :]
    osc = np.max(row_diffs, axis=2) - np.min(row_diffs, axis=2)
    return float(np.max(osc))

def vec_diameter(V: np.ndarray) -> float:
    """Euclidean convex-hull diameter `max_{i,j} ||V[i] - V[j]||_2` across rows of `V`."""
    arr = np.asarray(V, dtype=np.float64)
    diffs = arr[:, None, :] - arr[None, :, :]
    return float(np.max(np.linalg.norm(diffs, axis=2)))

class AntipodalPearceReader:
    """Native white-box reader for Pre-RMSNorm / Pre-LayerNorm SwiGLU / GeGLU / ReGLU MLP blocks.

    Extracts the exact radical-free Pearce symmetric bilinear tensor both analytically from weights
    and via 4-point orthogonal sphere probes, computes top symmetric eigenpairs for any readout
    direction, and evaluates Depth-2 cross-norm splitting `4 <C_2 O_1(x), C_2 E_1(x)>`.
    """

    def __init__(self, W_g: np.ndarray, W_u: np.ndarray, W_d: np.ndarray, gamma: np.ndarray | None=None, *, eps: float=1e-05, center: bool=False, gate: str='silu', shift_bias: np.ndarray | None=None) -> None:
        self.W_g = to_f64(W_g)
        self.W_u = to_f64(W_u)
        self.W_d = to_f64(W_d)
        if self.W_g.ndim != 2 or self.W_u.ndim != 2 or self.W_d.ndim != 2:
            raise ValueError('W_g, W_u, W_d must be 2D matrices')
        self.d_hidden, self.d_model = self.W_g.shape
        if self.W_u.shape != (self.d_hidden, self.d_model):
            raise ValueError(f'W_u shape {self.W_u.shape} != {(self.d_hidden, self.d_model)}')
        if self.W_d.shape != (self.d_model, self.d_hidden):
            raise ValueError(f'W_d shape {self.W_d.shape} != {(self.d_model, self.d_hidden)}')
        self.gamma = np.ones(self.d_model, dtype=np.float64) if gamma is None else to_f64(gamma)
        if self.gamma.shape != (self.d_model,):
            raise ValueError(f'gamma shape {self.gamma.shape} != {(self.d_model,)}')
        self.shift_bias = None if shift_bias is None else to_f64(shift_bias)
        if self.shift_bias is not None and self.shift_bias.shape != (self.d_model,):
            raise ValueError(f'shift_bias shape {self.shift_bias.shape} != {(self.d_model,)}')
        if eps <= 0.0:
            raise ValueError('eps must be strictly positive')
        self.eps = float(eps)
        self.D = float(self.d_model)
        self.center = bool(center)
        gate_key = gate.lower()
        if gate_key not in GATE_FUNCTIONS:
            raise ValueError(f"Unknown symmetric-parity gate '{gate}'; expected one of {sorted(GATE_FUNCTIONS)}")
        self.gate = gate_key
        self._gate_fn = GATE_FUNCTIONS[gate_key]

    @classmethod
    def from_state_dict(cls, state_dict: Mapping[str, Any], prefix: str='model.layers.0', *, eps: float=1e-05, center: bool=False, gate: str='silu') -> 'AntipodalPearceReader':
        """Hookless loader from Llama / Qwen / DeepSeek / Mistral HuggingFace-style state dicts."""
        p = prefix.rstrip('.')
        W_g = _lookup_tensor(state_dict, [f'{p}.mlp.gate_proj.weight', f'{p}.feed_forward.w1.weight'])
        W_u = _lookup_tensor(state_dict, [f'{p}.mlp.up_proj.weight', f'{p}.feed_forward.w3.weight'])
        W_d = _lookup_tensor(state_dict, [f'{p}.mlp.down_proj.weight', f'{p}.feed_forward.w2.weight'])
        gamma = _lookup_tensor(state_dict, [f'{p}.post_attention_layernorm.weight', f'{p}.ffn_norm.weight', f'{p}.input_layernorm.weight'], required=False)
        shift_bias = _lookup_tensor(state_dict, [f'{p}.post_attention_layernorm.bias', f'{p}.input_layernorm.bias'], required=False)
        if W_g is None or W_u is None or W_d is None:
            raise KeyError('Missing required MLP weights')
        return cls(W_g, W_u, W_d, gamma=gamma, eps=eps, center=center, gate=gate, shift_bias=shift_bias)

    def prenorm(self, x: np.ndarray) -> np.ndarray:
        """Apply Pre-RMSNorm (`center=False`) or Pre-LayerNorm (`center=True`)."""
        cx = mean_center(x) if self.center else np.asarray(x, dtype=np.float64)
        out = self.gamma * (cx / norm_scale(cx, self.D, self.eps))
        if self.shift_bias is not None:
            out = out + self.shift_bias
        return out

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Exact Pre-Norm GLU residual block `B(x) = x + W_d ((W_g n(x) * psi(W_g n(x))) * (W_u n(x)))`."""
        x_arr = np.asarray(x, dtype=np.float64)
        v = self.prenorm(x_arr)
        z = self.W_g @ v
        u = self.W_u @ v
        return x_arr + self.W_d @ (z * self._gate_fn(z) * u)

    def sym_bilinear_eval(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Analytic weight-read symmetric Pearce bilinear form `B_sym(gamma * Cx, gamma * Cy)`."""
        vx = self.gamma * (mean_center(x) if self.center else np.asarray(x, dtype=np.float64))
        vy = self.gamma * (mean_center(y) if self.center else np.asarray(y, dtype=np.float64))
        sym_hidden = 0.5 * (self.W_g @ vx * (self.W_u @ vy) + self.W_g @ vy * (self.W_u @ vx))
        return self.W_d @ sym_hidden

    def exact_pearce_matrix(self, readout_dir: np.ndarray) -> np.ndarray:
        """Exact symmetric `d_model x d_model` Pearce interaction matrix `Q_c` for readout direction `c`.

        Satisfies `x^T Q_c y == <c, sym_bilinear_eval(x, y)>` identically for all `x, y`.
        """
        c = to_f64(readout_dir)
        if c.shape != (self.d_model,):
            raise ValueError(f'readout_dir shape {c.shape} != {(self.d_model,)}')
        d_weights = self.W_d.T @ c
        M = self.W_g.T @ (d_weights[:, None] * self.W_u)
        Q = 0.5 * (M + M.T)
        Q = self.gamma[:, None] * Q * self.gamma[None, :]
        if self.center:
            C = np.eye(self.d_model, dtype=np.float64) - np.full((self.d_model, self.d_model), 1.0 / self.D)
            Q = C @ Q @ C
        return 0.5 * (Q + Q.T)

    def probe_bilinear_4point(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Radical-free 4-point orthogonal sphere polarization probe recovering `sym_bilinear_eval(x, y)`.

        Requires `C x _|_ C y` and `||C x|| == ||C y|| == R` (zero shift bias).
        """
        cx = mean_center(x) if self.center else np.asarray(x, dtype=np.float64)
        cy = mean_center(y) if self.center else np.asarray(y, dtype=np.float64)
        rx_sq = float(np.dot(cx, cx))
        ry_sq = float(np.dot(cy, cy))
        ip = float(np.dot(cx, cy))
        if abs(ip) > 1e-10 * max(1.0, rx_sq, ry_sq):
            raise ValueError(f'4-point probe requires C x _|_ C y, got <Cx, Cy> = {ip}')
        if abs(rx_sq - ry_sq) > 1e-10 * max(1.0, rx_sq, ry_sq):
            raise ValueError(f'4-point probe requires ||Cx|| == ||Cy||, got {rx_sq} vs {ry_sq}')
        coeff = (self.eps + 2.0 * rx_sq / self.D) / 4.0
        plus_even = self.forward(x + y) + self.forward(-(x + y))
        minus_even = self.forward(x - y) + self.forward(-(x - y))
        return coeff * (plus_even - minus_even)

    def probe_full_pearce_matrix(self, readout_dir: np.ndarray, radius: float=2.0) -> np.ndarray:
        """Reconstruct the full `d_model x d_model` Pearce matrix `Q_c` exclusively via antipodal & 4-point probes.

        For `center=False` (Pre-RMSNorm), probes the canonical orthonormal basis `e_i`; for `center=True`
        (Pre-LayerNorm), probes an orthonormal basis of `1^perp` and lifts back to `R^{d_model}`.
        """
        c = to_f64(readout_dir)
        R = float(radius)
        if R <= 0.0:
            raise ValueError('radius must be strictly positive')
        if not self.center:
            basis = np.eye(self.d_model, dtype=np.float64)
        else:
            ones = np.ones((self.d_model, 1), dtype=np.float64) / math.sqrt(self.D)
            Q_full, _ = np.linalg.qr(np.hstack([ones, np.eye(self.d_model, dtype=np.float64)]))
            basis = Q_full[:, 1:]
        k_dim = basis.shape[1]
        Q_sub = np.zeros((k_dim, k_dim), dtype=np.float64)
        diag_coeff = (self.eps + R * R / self.D) / (R * R)
        inv_r2 = 1.0 / (R * R)
        for i in range(k_dim):
            vi = R * basis[:, i]
            even_diag = self.forward(vi) + self.forward(-vi)
            Q_sub[i, i] = diag_coeff * float(np.dot(c, even_diag))
            for j in range(i + 1, k_dim):
                vj = R * basis[:, j]
                val = inv_r2 * float(np.dot(c, self.probe_bilinear_4point(vi, vj)))
                Q_sub[i, j] = val
                Q_sub[j, i] = val
        Q_rec = basis @ Q_sub @ basis.T
        return 0.5 * (Q_rec + Q_rec.T)

    def top_eigenpairs(self, readout_dir: np.ndarray, top_k: int=5, *, via_probe: bool=False, radius: float=2.0) -> dict[str, Any]:
        """Return top-`k` symmetric eigenpairs of `Q_c` sorted by `|lambda|` descending."""
        Q = self.probe_full_pearce_matrix(readout_dir, radius=radius) if via_probe else self.exact_pearce_matrix(readout_dir)
        evals, evecs = np.linalg.eigh(Q)
        order = np.argsort(-np.abs(evals))
        k_use = min(int(top_k), self.d_model)
        idx = order[:k_use]
        return {'eigenvalues': evals[idx], 'eigenvectors': evecs[:, idx], 'frobenius_norm': float(np.linalg.norm(Q, ord='fro')), 'trace': float(np.trace(Q))}

    def depth2_cross_norm_splitting(self, x: np.ndarray, *, center_layer2: bool=False) -> dict[str, float]:
        """Exact `Depth2ParityObstruction` cross-norm splitting `||C_2 B_1(x)||^2 - ||C_2 B_1(-x)||^2 = 4 <C_2 O_1, C_2 E_1>`."""
        x_arr = to_f64(x)
        bp = self.forward(x_arr)
        bm = self.forward(-x_arr)
        E1 = 0.5 * (bp + bm)
        O1 = 0.5 * (bp - bm)
        C2 = mean_center if center_layer2 else lambda v: v
        c2_bp = C2(bp)
        c2_bm = C2(bm)
        c2_o1 = C2(O1)
        c2_e1 = C2(E1)
        lhs = float(np.dot(c2_bp, c2_bp) - np.dot(c2_bm, c2_bm))
        rhs = 4.0 * float(np.dot(c2_o1, c2_e1))
        e1_norm = float(np.linalg.norm(E1))
        e1_nonconst_ratio = float(np.linalg.norm(mean_center(E1))) / e1_norm if e1_norm > 1e-30 else 0.0
        return {'lhs': lhs, 'rhs': rhs, 'splitting_residual': abs(lhs - rhs), 'e1_norm': e1_norm, 'o1_norm': float(np.linalg.norm(O1)), 'e1_nonconst_ratio': e1_nonconst_ratio}

@dataclass(frozen=True)
class PairHyperboloidReport:
    i: int
    j: int
    regime: str
    weight_diff_norm: float
    bias_diff: float
    apex_radius: float | None
    asymptotic_cos: float | None
    vertex_curvature: float | None
    apex_point: np.ndarray | None

class ALFLBMoeHyperboloidAuditor:
    """Native auditor for Pre-RMSNorm auxiliary-loss-free load-balanced (ALF-LB) MoE routers.

    Implements:
      - Exact 3-regime boundary classification (`QuadraticHyperboloidCurvature.prenormRead_boundary_trichotomy`),
      - Closed-form apex `r_min(i,j)`, asymptotic cone `cos theta`, and vertex curvature `kappa_vertex`,
      - Exact midpoint convexity-shattering witness for every `0 < |b_i - b_j| < ||w_i - w_j|| sqrt(D)` pair,
      - Zero-slack Euclidean `TopKCone` wall distance `r*(x, S)`, and
      - Complete Bellman-Ford negative-cycle / Farkas ray batch load-bias feasibility solver (`MonotoneCycleCertificate`).
    """

    def __init__(self, W: np.ndarray, b: np.ndarray | None=None, *, eps: float=1e-05, D: float | None=None) -> None:
        self.W = to_f64(W)
        if self.W.ndim != 2:
            raise ValueError('Router weight matrix W must be 2D of shape (n_experts, d_model)')
        self.n_experts, self.d_model = self.W.shape
        self.b = np.zeros(self.n_experts, dtype=np.float64) if b is None else to_f64(b)
        if self.b.shape != (self.n_experts,):
            raise ValueError(f'Router bias b shape {self.b.shape} != {(self.n_experts,)}')
        if eps <= 0.0:
            raise ValueError('eps must be strictly positive')
        self.eps = float(eps)
        self.D = float(self.d_model) if D is None else float(D)
        if self.D <= 0.0:
            raise ValueError('D must be strictly positive')

    @classmethod
    def from_state_dict(cls, state_dict: Mapping[str, Any], prefix: str='model.layers.0.mlp', *, eps: float=1e-05, D: float | None=None) -> 'ALFLBMoeHyperboloidAuditor':
        """Hookless loader from DeepSeek-V3 / Qwen-MoE / Mixtral router weights."""
        p = prefix.rstrip('.')
        W = _lookup_tensor(state_dict, [f'{p}.gate.weight', f'{p}.router.weight'])
        b = _lookup_tensor(state_dict, [f'{p}.gate.e_score_correction_bias', f'{p}.gate.bias', f'{p}.router.bias'], required=False)
        if W is None:
            raise KeyError('Missing required MoE router weight')
        return cls(W, b=b, eps=eps, D=D)

    def scores(self, x: np.ndarray) -> np.ndarray:
        """Exact Pre-RMSNorm biased router scores `b + (W @ x) / sqrt(eps + ||x||^2 / D)`."""
        x_arr = to_f64(x)
        return self.b + self.W @ x_arr / norm_scale(x_arr, self.D, self.eps)

    def pair_hyperboloid_invariants(self, i: int, j: int, *, tol: float=1e-12) -> PairHyperboloidReport:
        """Exact conic-section / two-sheeted hyperboloid invariants for pairwise wall `r_i(x) = r_j(x)`."""
        dw = self.W[i] - self.W[j]
        db = float(self.b[i] - self.b[j])
        A = float(np.linalg.norm(dw))
        abs_db = abs(db)
        cap = A * math.sqrt(self.D)
        if abs_db <= tol:
            return PairHyperboloidReport(i=i, j=j, regime='flat_hyperplane', weight_diff_norm=A, bias_diff=db, apex_radius=0.0, asymptotic_cos=0.0, vertex_curvature=0.0, apex_point=np.zeros(self.d_model, dtype=np.float64))
        if abs_db >= cap - tol:
            return PairHyperboloidReport(i=i, j=j, regime='empty_saturated', weight_diff_norm=A, bias_diff=db, apex_radius=None, asymptotic_cos=None, vertex_curvature=None, apex_point=None)
        denom = self.D * (A * A) - db * db
        r_min = abs_db * math.sqrt(self.eps * self.D) / math.sqrt(denom)
        cos_theta = abs_db / cap
        kappa_vertex = abs_db / math.sqrt(self.eps * self.D * denom)
        sign_db = 1.0 if db > 0.0 else -1.0
        apex_pt = -sign_db * r_min / A * dw
        return PairHyperboloidReport(i=i, j=j, regime='hyperboloid_sheet', weight_diff_norm=A, bias_diff=db, apex_radius=r_min, asymptotic_cos=cos_theta, vertex_curvature=kappa_vertex, apex_point=apex_pt)

    def audit_all_pairs(self, *, tol: float=1e-12) -> dict[str, Any]:
        """Audit all `E * (E - 1) / 2` expert pairs for convexity shattering and bias capture."""
        flat: list[PairHyperboloidReport] = []
        shattering: list[PairHyperboloidReport] = []
        saturated: list[PairHyperboloidReport] = []
        for i in range(self.n_experts):
            for j in range(i + 1, self.n_experts):
                rep = self.pair_hyperboloid_invariants(i, j, tol=tol)
                if rep.regime == 'flat_hyperplane':
                    flat.append(rep)
                elif rep.regime == 'hyperboloid_sheet':
                    shattering.append(rep)
                else:
                    saturated.append(rep)
        shattering.sort(key=lambda r: -(r.vertex_curvature if r.vertex_curvature is not None else 0.0))
        return {'n_pairs': self.n_experts * (self.n_experts - 1) // 2, 'n_flat': len(flat), 'n_shattering': len(shattering), 'n_saturated': len(saturated), 'shattering_pairs': shattering, 'saturated_pairs': saturated, 'flat_pairs': flat}

    def midpoint_shattering_witness(self, i: int, j: int, u_orth: np.ndarray | None=None) -> dict[str, Any]:
        """Constructive convexity-shattering witness `(x1, x2, mid)` for a `hyperboloid_sheet` pair `(i, j)`.

        Ensures the bias-favored expert wins at BOTH `x1` and `x2` while strictly losing at `mid = (x1 + x2)/2`.
        """
        hi, lo = (i, j) if self.b[i] >= self.b[j] else (j, i)
        dw = self.W[hi] - self.W[lo]
        A = float(np.linalg.norm(dw))
        db = float(self.b[hi] - self.b[lo])
        if not 0.0 < db < A * math.sqrt(self.D):
            raise ValueError(f'Pair ({i}, {j}) is not in hyperboloid_sheet regime (|db|={abs(db)}, cap={A * math.sqrt(self.D)})')
        e = dw / A
        if u_orth is None:
            idx = int(np.argmin(np.abs(e)))
            cand = np.zeros(self.d_model, dtype=np.float64)
            cand[idx] = 1.0
            u_vec = cand - float(np.dot(cand, e)) * e
        else:
            u_vec = to_f64(u_orth)
            u_vec = u_vec - float(np.dot(u_vec, e)) * e
        u_nrm = float(np.linalg.norm(u_vec))
        if u_nrm < 1e-12:
            raise ValueError('Cannot construct orthogonal direction u_orth (need d_model >= 2)')
        u_unit = u_vec / u_nrm
        gap = A * A - db * db / self.D
        t = math.sqrt(db * db * self.eps / gap + 1.0)
        s = A * t * math.sqrt(self.D) / db + 1.0
        x1 = -t * e + s * u_unit
        x2 = -t * e - s * u_unit
        mid = 0.5 * (x1 + x2)
        s1, s2, sm = (self.scores(x1), self.scores(x2), self.scores(mid))
        return {'favored_expert': hi, 'rival_expert': lo, 'x1': x1, 'x2': x2, 'mid': mid, 'endpoint_margin_1': float(s1[hi] - s1[lo]), 'endpoint_margin_2': float(s2[hi] - s2[lo]), 'midpoint_margin': float(sm[hi] - sm[lo])}

    def wall_radius(self, x: np.ndarray, active_set: Sequence[int]) -> tuple[float, tuple[int, int], np.ndarray]:
        """Exact zero-slack Euclidean `TopKCone` wall distance `r*(x, S)` and adversarial step `delta*`."""
        x_arr = to_f64(x)
        S_set = set(active_set)
        best_r = float('inf')
        best_pair = (-1, -1)
        best_normal: np.ndarray | None = None
        for i in sorted(S_set):
            for j in range(self.n_experts):
                if j in S_set:
                    continue
                normal = self.W[i] - self.W[j]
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
            raise ValueError('No active/inactive expert pair found')
        delta_star = -(best_r / float(np.linalg.norm(best_normal))) * best_normal
        return (best_r, best_pair, delta_star)

    def solve_batch_load_bias_feasibility(self, X: np.ndarray, target_sets: Sequence[Sequence[int]], *, margin: float=0.0, use_prenorm: bool=True, tol: float=1e-12) -> dict[str, Any]:
        """Complete Bellman-Ford / Farkas difference-cycle solver (`MonotoneCycleCertificate`).

        Decides whether there exists a router bias vector `b in R^E` such that for every token `t`,
        every active expert `i in target_sets[t]`, and every inactive expert `j not in target_sets[t]`:
            `b_i + L[t, i] >= b_j + L[t, j] + margin`
        (where `L[t] = (W @ x_t) / sigma(x_t)` if `use_prenorm=True`, else `W @ x_t`).

        Returns EITHER:
          - `status == "FEASIBLE"` with an exact verified `bias` vector, OR
          - `status == "INFEASIBLE_FARKAS_CYCLE"` with an exact negative directed cycle,
            `cycle_weight < 0`, and Farkas left-null ray (`||lam^T G|| == 0`).
        """
        X_arr = to_f64(X)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.d_model:
            raise ValueError(f'X must have shape (n_tokens, {self.d_model}), got {X_arr.shape}')
        n_tokens = X_arr.shape[0]
        if len(target_sets) != n_tokens:
            raise ValueError('len(target_sets) must equal X.shape[0]')
        L = np.zeros((n_tokens, self.n_experts), dtype=np.float64)
        for t in range(n_tokens):
            scale = norm_scale(X_arr[t], self.D, self.eps) if use_prenorm else 1.0
            L[t] = self.W @ X_arr[t] / scale
        best_edge: dict[tuple[int, int], tuple[float, int]] = {}
        for t in range(n_tokens):
            S_t = set(target_sets[t])
            for i in S_t:
                for j in range(self.n_experts):
                    if j in S_t:
                        continue
                    w_val = float(L[t, i] - L[t, j] - margin)
                    prev = best_edge.get((i, j))
                    if prev is None or w_val < prev[0]:
                        best_edge[i, j] = (w_val, t)
        edges: list[tuple[int, int, float, int]] = [(u, v, w_val, tok) for (u, v), (w_val, tok) in sorted(best_edge.items())]
        dist = np.zeros(self.n_experts, dtype=np.float64)
        pred_node = [-1] * self.n_experts
        pred_edge: list[tuple[int, int, float, int] | None] = [None] * self.n_experts
        for _ in range(self.n_experts - 1):
            updated = False
            for edge in edges:
                u, v, w_val, _ = edge
                if dist[u] + w_val < dist[v] - tol:
                    dist[v] = dist[u] + w_val
                    pred_node[v] = u
                    pred_edge[v] = edge
                    updated = True
            if not updated:
                break
        cycle_seed = -1
        for edge in edges:
            u, v, w_val, _ = edge
            if dist[u] + w_val < dist[v] - tol:
                pred_node[v] = u
                pred_edge[v] = edge
                cycle_seed = v
                break
        if cycle_seed == -1:
            b_sol = dist - float(np.mean(dist))
            min_slack = float('inf')
            for t in range(n_tokens):
                S_t = set(target_sets[t])
                for i in S_t:
                    for j in range(self.n_experts):
                        if j not in S_t:
                            slack = float(b_sol[i] + L[t, i] - (b_sol[j] + L[t, j]) - margin)
                            if slack < min_slack:
                                min_slack = slack
            return {'status': 'FEASIBLE', 'bias': b_sol, 'min_slack': min_slack}
        cur = cycle_seed
        for _ in range(self.n_experts):
            cur = pred_node[cur]
        cycle_edges_rev: list[tuple[int, int, float, int]] = []
        v = cur
        while True:
            e_in = pred_edge[v]
            if e_in is None:
                raise RuntimeError('Predecessor chain broken during negative-cycle extraction')
            cycle_edges_rev.append(e_in)
            v = e_in[0]
            if v == cur:
                break
        cycle_edges = list(reversed(cycle_edges_rev))
        m_cyc = len(cycle_edges)
        G = np.zeros((m_cyc, self.n_experts), dtype=np.float64)
        rhs = np.zeros(m_cyc, dtype=np.float64)
        for idx, (u, dst, w_val, _tok) in enumerate(cycle_edges):
            G[idx, u] += 1.0
            G[idx, dst] -= 1.0
            rhs[idx] = w_val
        lam = np.ones(m_cyc, dtype=np.float64)
        left_null_norm = float(np.linalg.norm(lam @ G))
        cycle_weight = float(np.dot(lam, rhs))
        return {'status': 'INFEASIBLE_FARKAS_CYCLE', 'cycle_edges': [(tok, u, dst) for u, dst, _w, tok in cycle_edges], 'cycle_weight': cycle_weight, 'farkas_ray': lam.tolist(), 'left_null_norm': left_null_norm}
FORMAT_UNIT_ROUNDOFF: dict[str, float] = {'fp64': 2.0 ** (-53), 'fp32': 2.0 ** (-24), 'fp16': 2.0 ** (-11), 'bf16': 2.0 ** (-8), 'fp8_e4m3': 2.0 ** (-4), 'fp8_e5m2': 2.0 ** (-3)}

class HyperbolicFloatFragilityScreener:
    """White-box numerical fragility, SmoothQuant & quantized Top-`k` MoE margin screener.

    Computes exact `ControlFlipLaw` (`CS`, `kappa = 2*CS - 1`, `r* = 1/kappa`), sharp realized-mass
    hyperbolic `FloatCancellationFlipLaw` threshold `((eps + gamma)/(1 + eps*gamma)) * (2*CS - 1)`,
    SmoothQuant AM-GM optimal channel scales `s_j = sqrt(a_j/b_j)`, and quantized Top-`k` MoE margin
    `delta * sqrt(d) / 2 < r*(x, S)`.
    """

    @staticmethod
    def unit_roundoff(fmt: str) -> float:
        key = fmt.lower()
        if key not in FORMAT_UNIT_ROUNDOFF:
            raise ValueError(f"Unknown float format '{fmt}'; expected one of {sorted(FORMAT_UNIT_ROUNDOFF)}")
        return FORMAT_UNIT_ROUNDOFF[key]

    @staticmethod
    def higham_gamma(depth: int, fmt: str='bf16') -> float:
        """Higham Lemma 3.1 summation constant `gamma_d(u) = d*u / (1 - d*u)`."""
        u = HyperbolicFloatFragilityScreener.unit_roundoff(fmt)
        nu = float(depth) * u
        if nu >= 1.0:
            raise ValueError(f'Higham denominator non-positive: depth * u = {nu} >= 1 for fmt={fmt}')
        return nu / (1.0 - nu)

    @staticmethod
    def fan_metrics(f: Sequence[float] | np.ndarray) -> dict[str, float]:
        """Compute `M`, `P`, `N`, `G`, `CS`, `kappa = 2*CS - 1`, and `r* = 1/kappa` for positive-margin fan `f`."""
        arr = to_f64(f).ravel()
        M = float(np.sum(arr))
        if M <= 0.0:
            raise ValueError(f'Fan margin M must be strictly positive, got M={M}')
        P = float(np.sum(arr[arr > 0.0]))
        N = float(np.sum(-arr[arr < 0.0]))
        G = float(np.sum(np.abs(arr)))
        CS = P / M
        kappa = G / M
        r_star = M / G
        return {'M': M, 'P': P, 'N': N, 'G': G, 'CS': CS, 'kappa': kappa, 'r_star': r_star}

    @classmethod
    def screen_hyperbolic(cls, f: Sequence[float] | np.ndarray, *, eps_adv: float=0.0, fmt: str='bf16', tree_depth: int | None=None) -> dict[str, Any]:
        """Evaluate both Murray box-envelope and sharp realized-mass hyperbolic cancellation thresholds."""
        arr = to_f64(f).ravel()
        if not 0.0 <= eps_adv <= 1.0:
            raise ValueError(f'eps_adv must lie in [0, 1], got {eps_adv}')
        depth = max(1, arr.shape[0] - 1) if tree_depth is None else int(tree_depth)
        gamma = cls.higham_gamma(depth, fmt=fmt)
        if not 0.0 <= gamma <= 1.0:
            raise ValueError(f'Higham gamma={gamma} exceeds [0, 1] for fmt={fmt}, depth={depth}')
        m = cls.fan_metrics(arr)
        kappa = m['kappa']
        hyp_factor = (eps_adv + gamma) / (1.0 + eps_adv * gamma)
        murray_factor = eps_adv + gamma * (1.0 + eps_adv)
        hyp_score = hyp_factor * kappa
        murray_score = murray_factor * kappa
        f_pert = arr - eps_adv * np.abs(arr)
        realized_worst_sum = float(np.sum(f_pert) - gamma * np.sum(np.abs(f_pert)))
        box_worst_sum = m['M'] - murray_factor * m['G']
        slack_gap = realized_worst_sum - box_worst_sum
        exact_slack_pred = 2.0 * eps_adv * gamma * m['P']
        return {**m, 'fmt': fmt.lower(), 'tree_depth': depth, 'gamma': gamma, 'eps_adv': eps_adv, 'hyperbolic_factor': hyp_factor, 'hyperbolic_score': hyp_score, 'murray_score': murray_score, 'safe_hyperbolic': hyp_score < 1.0, 'safe_murray': murray_score < 1.0, 'realized_worst_sum': realized_worst_sum, 'box_worst_sum': box_worst_sum, 'realized_over_box_slack': slack_gap, 'predicted_slack_gap': exact_slack_pred}

    @staticmethod
    def smoothquant_scales(a_scales: np.ndarray, b_scales: np.ndarray, *, x: np.ndarray | None=None, w: np.ndarray | None=None) -> dict[str, Any]:
        """Compute exact AM-GM SmoothQuant migration scale `s_j = sqrt(a_j / b_j)` and migrated tensors."""
        a = to_f64(a_scales)
        b = to_f64(b_scales)
        if np.any(a <= 0.0) or np.any(b <= 0.0):
            raise ValueError('Channel scales a_scales and b_scales must be strictly positive')
        s = np.sqrt(a / b)
        cost_opt = float(np.sum(a / s + b * s))
        amgm_floor = 2.0 * float(np.sum(np.sqrt(a * b)))
        out: dict[str, Any] = {'s_opt': s, 'cost_opt': cost_opt, 'amgm_floor': amgm_floor, 'amgm_gap': abs(cost_opt - amgm_floor)}
        if x is not None and w is not None:
            x_arr = to_f64(x)
            w_arr = to_f64(w)
            x_mig = x_arr / s
            w_mig = w_arr * s
            out['x_migrated'] = x_mig
            out['w_migrated'] = w_mig
            out['dot_invariance_err'] = abs(float(np.dot(w_mig, x_mig)) - float(np.dot(w_arr, x_arr)))
        return out

    @staticmethod
    def screen_quantized_moe_margin(W_router: np.ndarray, x: np.ndarray, k: int, delta: float) -> dict[str, Any]:
        """Certify zero-flip quantized Top-`k` MoE routing via `delta * sqrt(d) / 2 < r*(x, S)`."""
        if delta <= 0.0:
            raise ValueError('Quantization step delta must be strictly positive')
        W_arr = to_f64(W_router)
        x_arr = to_f64(x)
        d = x_arr.shape[0]
        S = topk_indices(W_arr @ x_arr, k=k)
        auditor = ALFLBMoeHyperboloidAuditor(W_arr)
        r_star, wall_pair, _ = auditor.wall_radius(x_arr, sorted(S))
        l2_ceiling = 0.5 * delta * math.sqrt(float(d))
        x_q = delta * np.round(x_arr / delta)
        actual_err = float(np.linalg.norm(x_q - x_arr))
        S_q = topk_indices(W_arr @ x_q, k=k)
        return {'active_set': sorted(S), 'quantized_set': sorted(S_q), 'wall_pair': wall_pair, 'wall_radius': r_star, 'quant_l2_ceiling': l2_ceiling, 'actual_quant_err': actual_err, 'margin_ratio': l2_ceiling / r_star, 'certified_zero_flip': l2_ceiling < r_star, 'observed_zero_flip': S_q == S}

class HodgeCurlAndSheafDiagnostic:
    """Unified cohomological diagnostic for attention/DPO Hodge curl, cellular sheaf diffusion & induction heads."""

    @staticmethod
    def hodge_dobrushin_audit(L: np.ndarray, *, beta: float=1.0, V: np.ndarray | None=None) -> dict[str, Any]:
        """Compute 4-corner `H^1` Hodge oscillation `Omega(L)` and Birkhoff-Dobrushin contraction ceiling."""
        L_arr = to_f64(L)
        omega = hodge_oscillation(L_arr)
        A = row_softmax_temp(L_arr, beta=beta)
        tau = dobrushin_coeff(A)
        bound = math.tanh(0.25 * beta * omega)
        res: dict[str, Any] = {'omega': omega, 'beta': float(beta), 'dobrushin_tau': tau, 'hodge_bound': bound, 'bound_slack': bound - tau, 'attention': A}
        if V is not None:
            V_arr = to_f64(V)
            d0 = vec_diameter(V_arr)
            d1 = vec_diameter(A @ V_arr)
            res['diam_in'] = d0
            res['diam_out'] = d1
            res['diam_bound'] = bound * d0
        return res

    @staticmethod
    def dpo_four_corner_audit(Q: np.ndarray, R: np.ndarray, *, beta: float=1.0) -> dict[str, Any]:
        """Audit DPO log-ratio 4-corner Hodge identity `fourCorner(log(pi*/q)) = beta * fourCorner(r)`."""
        Q_arr = to_f64(Q)
        R_arr = to_f64(R)
        if Q_arr.shape != R_arr.shape or Q_arr.ndim != 2:
            raise ValueError('Q and R must have identical 2D shape (n_prompts, n_responses)')
        scaled = beta * R_arr
        shifted = scaled - np.max(scaled, axis=1, keepdims=True)
        unnorm = Q_arr * np.exp(shifted)
        Pi_star = unnorm / np.sum(unnorm, axis=1, keepdims=True)
        log_ratio = np.log(Pi_star / Q_arr)
        n_p, n_r = Q_arr.shape
        max_four_corner_err = 0.0
        for i1 in range(n_p):
            for i2 in range(i1 + 1, n_p):
                for j1 in range(n_r):
                    for j2 in range(j1 + 1, n_r):
                        fc_lr = float(log_ratio[i1, j1] - log_ratio[i1, j2] - log_ratio[i2, j1] + log_ratio[i2, j2])
                        fc_r = float(R_arr[i1, j1] - R_arr[i1, j2] - R_arr[i2, j1] + R_arr[i2, j2])
                        max_four_corner_err = max(max_four_corner_err, abs(fc_lr - beta * fc_r))
        omega_lr = hodge_oscillation(log_ratio)
        omega_r = hodge_oscillation(R_arr)
        return {'pi_star': Pi_star, 'log_ratio': log_ratio, 'omega_log_ratio': omega_lr, 'omega_reward': omega_r, 'omega_scaling_err': abs(omega_lr - beta * omega_r), 'max_four_corner_err': max_four_corner_err}

    @staticmethod
    def square_c4_coboundary() -> np.ndarray:
        """Exact directed `C_4` cycle coboundary `delta_0` (4 edges x 4 vertices; `L_F` has `lam_1 = 2, lam_max = 4`)."""
        return np.array([[-1.0, 1.0, 0.0, 0.0], [0.0, -1.0, 1.0, 0.0], [0.0, 0.0, -1.0, 1.0], [1.0, 0.0, 0.0, -1.0]], dtype=np.float64)

    @staticmethod
    def chebyshev_sheaf_diffusion(delta0: np.ndarray, omega: np.ndarray, *, phi0: np.ndarray | None=None, n_steps: int=30, eig_tol: float=1e-12) -> dict[str, Any]:
        """Run optimal Chebyshev forced cellular-sheaf diffusion `phi_{t+1} = phi_t - eta* delta0^T (delta0 phi_t - omega)`.

        Computes exact `L_F = delta0^T delta0`, spectral gap `lam_1`, `lam_max`, optimal step
        `eta* = 2 / (lam_1 + lam_max)`, optimal Chebyshev contraction rate `rho* = (kappa_F - 1)/(kappa_F + 1)`,
        and exact Hodge harmonic energy floor `||h||^2` (`= 0 <-> [omega] = 0 in H^1`).
        """
        D0 = to_f64(delta0)
        w = to_f64(omega).ravel()
        if D0.ndim != 2 or D0.shape[0] != w.shape[0]:
            raise ValueError(f'Incompatible shapes delta0={D0.shape}, omega={w.shape}')
        n_v = D0.shape[1]
        L_F = D0.T @ D0
        evals = np.linalg.eigvalsh(L_F)
        pos_evals = evals[evals > eig_tol]
        if pos_evals.size == 0:
            raise ValueError('Sheaf Laplacian L_F has no strictly positive eigenvalues')
        lam_1 = float(pos_evals[0])
        lam_max = float(pos_evals[-1])
        kappa_F = lam_max / lam_1
        eta_star = 2.0 / (lam_1 + lam_max)
        rho_star = (lam_max - lam_1) / (lam_max + lam_1)
        phi_star, *_ = np.linalg.lstsq(D0, w, rcond=None)
        h_harm = w - D0 @ phi_star
        harm_energy = float(np.dot(h_harm, h_harm))
        harm_orth_err = float(np.linalg.norm(D0.T @ h_harm))
        phi = np.zeros(n_v, dtype=np.float64) if phi0 is None else to_f64(phi0).ravel().copy()
        energies: list[float] = []
        max_rate_violation = 0.0
        r0 = D0 @ phi - w
        E0 = float(np.dot(r0, r0))
        energies.append(E0)
        monotone = True
        for t in range(1, n_steps + 1):
            phi = phi - eta_star * (D0.T @ (D0 @ phi - w))
            rt = D0 @ phi - w
            Et = float(np.dot(rt, rt))
            if Et > energies[-1] + 1e-13:
                monotone = False
            energies.append(Et)
            excess = Et - harm_energy
            ceiling = rho_star ** (2 * t) * max(0.0, E0 - harm_energy)
            max_rate_violation = max(max_rate_violation, excess - ceiling)
        return {'lam_1': lam_1, 'lam_max': lam_max, 'kappa_F': kappa_F, 'eta_star': eta_star, 'rho_star': rho_star, 'harmonic_energy': harm_energy, 'harmonic_orth_err': harm_orth_err, 'initial_energy': E0, 'final_energy': energies[-1], 'final_gap_to_harmonic': abs(energies[-1] - harm_energy), 'monotone_decay': monotone, 'max_rate_violation': max_rate_violation, 'h_harmonic': h_harm}

    @staticmethod
    def audit_two_layer_virtual_heads(L1_list: Sequence[np.ndarray], OV1_list: Sequence[np.ndarray], L2_list: Sequence[np.ndarray], OV2_list: Sequence[np.ndarray], X0: np.ndarray, *, beta1: float=1.0, beta2: float=1.0) -> dict[str, Any]:
        """Verify exact 2-layer path expansion & Virtual-Head Dobrushin-Hodge double contraction."""
        X0_arr = to_f64(X0)
        A1_list = [row_softmax_temp(L, beta=beta1) for L in L1_list]
        A2_list = [row_softmax_temp(L, beta=beta2) for L in L2_list]
        OV1_arrs = [to_f64(M) for M in OV1_list]
        OV2_arrs = [to_f64(M) for M in OV2_list]
        X1 = X0_arr + sum((A @ X0_arr @ OV for A, OV in zip(A1_list, OV1_arrs)), np.zeros_like(X0_arr))
        X2_actual = X1 + sum((A @ X1 @ OV for A, OV in zip(A2_list, OV2_arrs)), np.zeros_like(X0_arr))
        term_l1 = sum((A @ X0_arr @ OV for A, OV in zip(A1_list, OV1_arrs)), np.zeros_like(X0_arr))
        term_l2 = sum((A @ X0_arr @ OV for A, OV in zip(A2_list, OV2_arrs)), np.zeros_like(X0_arr))
        term_vh = np.zeros_like(X0_arr)
        max_vh_bound_violation = 0.0
        for A2, L2, OV2 in zip(A2_list, L2_list, OV2_arrs):
            b2 = math.tanh(0.25 * beta2 * hodge_oscillation(L2))
            for A1, L1, OV1 in zip(A1_list, L1_list, OV1_arrs):
                b1 = math.tanh(0.25 * beta1 * hodge_oscillation(L1))
                V_pat = A2 @ A1
                term_vh = term_vh + V_pat @ X0_arr @ (OV1 @ OV2)
                tau_vh = dobrushin_coeff(V_pat)
                max_vh_bound_violation = max(max_vh_bound_violation, tau_vh - b2 * b1)
        X2_expanded = X0_arr + term_l1 + term_l2 + term_vh
        path_residual = float(np.max(np.abs(X2_actual - X2_expanded)))
        return {'path_expansion_residual': path_residual, 'max_virtual_head_bound_violation': max_vh_bound_violation}

    @staticmethod
    def audit_induction_bigram_copy(E_tokens: np.ndarray, query_pos: int, prev_match_pos: int, *, beta: float=6.0, V_tokens: np.ndarray | None=None) -> dict[str, Any]:
        """Exact 2-layer 1-shot bigram induction-head copying certificate (`AttentionCircuitCompositionAlgebra`).

        Layer 1 shifts keys by 1 (`(P_shift E)[j] = E[j - 1]` for `j >= 1`, `0` at `j = 0`).
        Layer 2 attends from `query_pos` with logit `L[j] = <E[query_pos], (P_shift E)[j]>`, copying
        `V[prev_match_pos + 1]` with certified needle mass lower bound and exact L2 copying error ceiling.
        """
        E = to_f64(E_tokens)
        N, _d = E.shape
        if not 0 <= prev_match_pos < N - 1 or not 0 <= query_pos < N:
            raise ValueError('Invalid prev_match_pos or query_pos')
        target_pos = prev_match_pos + 1
        P_shift = np.zeros((N, N), dtype=np.float64)
        for j in range(1, N):
            P_shift[j, j - 1] = 1.0
        shifted_keys = P_shift @ E
        logits = shifted_keys @ E[query_pos]
        other_logits = [float(logits[j]) for j in range(N) if j != target_pos]
        delta_margin = float(logits[target_pos]) - max(other_logits)
        A2_row = row_softmax_temp(logits[None, :], beta=beta)[0]
        target_mass = float(A2_row[target_pos])
        needle_lb = 1.0 / (1.0 + (N - 1) * math.exp(-beta * delta_margin))
        V = E if V_tokens is None else to_f64(V_tokens)
        diam_V = vec_diameter(V)
        copied_out = A2_row @ V
        copy_err = float(np.linalg.norm(copied_out - V[target_pos]))
        err_ceiling_mass = (1.0 - target_mass) * diam_V
        err_ceiling_needle = (1.0 - needle_lb) * diam_V
        return {'target_pos': target_pos, 'delta_margin': delta_margin, 'target_mass': target_mass, 'needle_mass_lb': needle_lb, 'copy_error': copy_err, 'error_ceiling_from_mass': err_ceiling_mass, 'error_ceiling_from_needle': err_ceiling_needle, 'diam_V': diam_V}
