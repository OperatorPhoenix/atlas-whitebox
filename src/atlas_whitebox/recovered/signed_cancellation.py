"""Signed Cancellation, Uniform Single-Component Ablation Recovery & Modulation Engine.

Pure stdlib + NumPy, DLL-free, `-O`-safe, zero organism imports. Executable counterpart to:
  - `kernel/lean/AtlasTheory/RDT/SignedCancellationAblationRecoveryAndModulation.lean`
"""
from __future__ import annotations
from typing import Any, Sequence
import numpy as np

def audit_signed_ablation_recovery(components: Sequence[float]) -> dict[str, Any]:
    """Compute signed decomposition `(M, P, a, L)` and exact uniform single-component ablation stats."""
    c = np.asarray(components, dtype=np.float64)
    K = len(c)
    if K == 0:
        raise ValueError('components must be non-empty')
    M = float(np.sum(c))
    P = float(np.sum(np.maximum(c, 0.0)))
    a = float(np.sum(np.maximum(-c, 0.0)))
    L = float(np.sum(np.abs(c)))
    ablated = np.array([M - c[j] for j in range(K)], dtype=np.float64)
    deltas = ablated - M
    e_delta = float(np.mean(deltas))
    e_abs_delta = float(np.mean(np.abs(deltas)))
    e_upward = float(np.mean(np.maximum(deltas, 0.0)))
    recovered_a = K * e_upward
    flip_count = int(np.sum(ablated < 0.0))
    flip_rate = flip_count / K
    sum_sq = float(np.sum(c * c))
    return {'K': K, 'M': M, 'P': P, 'a': a, 'L': L, 'e_delta': e_delta, 'e_abs_delta': e_abs_delta, 'e_upward': e_upward, 'recovered_a': recovered_a, 'recovery_err': abs(recovered_a - a), 'signed_mean_err': abs(e_delta - -M / K), 'abs_mean_err': abs(e_abs_delta - (M + 2.0 * a) / K), 'sum_sq': sum_sq, 'cauchy_schwarz_lb': L * L / K, 'flip_count': flip_count, 'flip_rate': flip_rate}

def audit_asymmetric_gain_modulation(M: float, a: float, g_pos: float, g_neg: float) -> dict[str, Any]:
    """Compare calm `(M, 0)` vs. counter-balanced `(M+a, -a)` under unequal positive/negative gains."""
    m_calm = g_pos * M
    m_bal = g_pos * (M + a) - g_neg * a
    return {'m_calm': m_calm, 'm_bal': m_bal, 'diff': m_bal - m_calm, 'expected_diff': (g_pos - g_neg) * a, 'calm_stays_pos': m_calm > 0.0, 'balanced_flips': m_bal < 0.0}
