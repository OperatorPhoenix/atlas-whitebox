"""Pure-NumPy exact primitives for weight-space LoRA auditing (`LoRAAuditExactRead`).

Implements the machine-checked algebraic identities from
`AtlasTheory.Editing.LoRAAuditExactRead`:
  - `thin_qr_lora_svd` (`AB1b`): exact thin-QR `r x r` core reduction `DeltaW = Q_B C Q_A^T`.
  - `factored_readout_energy` (`AB1`): `gamma^2 tr((B^T M^T M B)(A A^T))`.
  - `qr_core_readout_energy` (`AB1c`): `tr(C^T (Q_B^T M^T M Q_B) C)`.
  - `right_projection_energy_split` (`AB4` / `AB4b` / `AB4c`): exact Pythagorean
    decomposition `||X||_F^2 = ||X P||_F^2 + ||X (I - P)||_F^2` for symmetric
    idempotent projectors `P` (`P^T = P`, `P^2 = P`), plus explicit projector validation.
  - `bilinear_write_decomp` (`AB2`): `(W + dW)(a + da) - W a = dW a + (W + dW) da`.
  - `ridge_whiten_rows` (`AB5`): centered ridge-whitened row-normalized readout geometry.
"""
from __future__ import annotations
from typing import Dict, Tuple
import numpy as np

def thin_qr_lora_svd(B: np.ndarray, A: np.ndarray, gamma: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact thin-QR SVD of `gamma * B @ A` without forming dense `d x m`."""
    B = np.asarray(B, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    Q_B, R_B = np.linalg.qr(B, mode='reduced')
    Q_A, R_A = np.linalg.qr(A.T, mode='reduced')
    C = float(gamma) * R_B @ R_A.T
    U_c, S, Vh_c = np.linalg.svd(C, full_matrices=False)
    U = Q_B @ U_c
    Vh = Vh_c @ Q_A.T
    return (U, S, Vh, Q_B, C)

def factored_readout_energy(M: np.ndarray, B: np.ndarray, A: np.ndarray, gamma: float) -> float:
    """AB1 exact identity: `gamma^2 tr((B^T M^T M B)(A A^T))`."""
    M = np.asarray(M, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    MB = M @ B
    G_out = MB.T @ MB
    G_in = A @ A.T
    return float(float(gamma) ** 2 * np.sum(G_out * G_in))

def qr_core_readout_energy(M: np.ndarray, Q_B: np.ndarray, C: np.ndarray) -> float:
    """AB1c exact identity: `tr(C^T (Q_B^T M^T M Q_B) C)`."""
    M = np.asarray(M, dtype=np.float64)
    Q_B = np.asarray(Q_B, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    MQ = M @ Q_B
    G = MQ.T @ MQ
    return float(np.sum(C * (G @ C)))

def right_projection_energy_split(X: np.ndarray, P: np.ndarray, tol: float=1e-10) -> Dict[str, float]:
    """AB4/AB4b Pythagorean right-projection split with orthogonal-projector guard."""
    X = np.asarray(X, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    sym_err = float(np.max(np.abs(P.T - P)))
    idem_err = float(np.max(np.abs(P @ P - P)))
    I_m = np.eye(P.shape[0], dtype=np.float64)
    e_total = float(np.sum(X * X))
    e_proj = float(np.sum((X @ P) ** 2))
    e_perp = float(np.sum((X @ (I_m - P)) ** 2))
    pyth_residual = abs(e_total - (e_proj + e_perp))
    return {'valid_orthogonal_projector': float(sym_err <= tol and idem_err <= tol), 'sym_err': sym_err, 'idem_err': idem_err, 'e_total': e_total, 'e_proj': e_proj, 'e_perp': e_perp, 'pyth_residual': pyth_residual}

def bilinear_write_decomp(W: np.ndarray, dW: np.ndarray, a: np.ndarray, da: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """AB2 exact identity: `(W + dW)(a + da) - W a = dW a + (W + dW) da`."""
    W = np.asarray(W, dtype=np.float64)
    dW = np.asarray(dW, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    da = np.asarray(da, dtype=np.float64)
    total_shift = (W + dW) @ (a + da) - W @ a
    direct_write = dW @ a
    upstream_prop = (W + dW) @ da
    return (total_shift, direct_write, upstream_prop)

def ridge_whiten_rows(W: np.ndarray, ridge_frac: float=0.05) -> Tuple[np.ndarray, np.ndarray]:
    """Centered ridge-whitening `S = (Sigma + lam I)^{-1/2}` and row-normalized `W_w`."""
    W = np.asarray(W, dtype=np.float64)
    Wc = W - np.mean(W, axis=0, keepdims=True)
    cov = Wc.T @ Wc / float(W.shape[0])
    evals, evecs = np.linalg.eigh(cov)
    evals = np.maximum(evals, 0.0)
    lam = float(ridge_frac) * float(np.mean(evals))
    inv_sqrt = 1.0 / np.sqrt(evals + max(lam, 1e-12))
    S = evecs * inv_sqrt[None, :] @ evecs.T
    W_w = Wc @ S
    norms = np.linalg.norm(W_w, axis=-1, keepdims=True)
    W_w = W_w / np.maximum(norms, 1e-12)
    return (W_w, S)
