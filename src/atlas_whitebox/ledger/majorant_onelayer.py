"""ledger/majorant_onelayer.py — the C2 composed one-layer majorant, the FULL affine family
(COMPOSED_ONELAYER_TREE_S50, frozen before this source; the build authorized by the
wall-audit rider's execution program).

The admitted family (the frozen page §1): ONE erf-GELU MLP layer under an AFFINE parameter
path with BOTH sides moving — `h(α) = (W2 + α·Δ2)·φ(z0 + α·ż)`, `α ∈ [−A, A]` — input
fixed. The terminating tree (§3): `h^(k) = W(α)·(φ^(k)(z)∘ż^k) + k·Δ2·(φ^(k−1)(z)∘ż^(k−1))`.
The majorant (§4, the sharp per-column tier + the exact margin-scalar tier):

  K_k        = ‖·‖₂ bound via per-column weights (Frobenius dominance)
  K_φ^{(k)}  = Σ_i |cᵀW2_{:,i}|·s_{k,i} + A·Σ_i |cᵀΔ2_{:,i}|·s_{k,i} + k·Σ_i |cᵀΔ2_{:,i}|·s_{k−1,i}

with `s_{m,i} = sup_{I_i}|φ^(m)|·|ż_i|^m` on the EXACT affine intervals
`I_i = [z0_i − A|ż_i|, z0_i + A|ż_i|]` ((C1) suprema for m ≥ 2; `gelu_d1_sup` for m = 1;
`s_{0,i} = sup_{I_i}|φ|` by the certified-bracket image for the k = 1 tree term). The deep
sibling (`majorant_deep.py`) covers the Δ2 = 0 base at any depth; THIS reader is the frozen
page's own full family at depth one. Pure numpy; no model.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple
import numpy as np
from .majorant import gelu_derivative_bounds
from .majorant_deep import gelu, gelu_d1_sup, gelu_image

@dataclass(frozen=True)
class OneLayerMajorant:
    K: int
    A: float
    K_phi: Tuple[float, ...]
    K_norm: Tuple[float, ...]
    intervals: Tuple[Tuple[float, float], ...]

def _phi_sup(m: int, lo: float, hi: float) -> float:
    """sup_{[lo,hi]} |phi^(m)| for m = 0..4 (0 = |phi| via the certified image)."""
    if m == 0:
        blo, bhi = gelu_image(lo, hi)
        return max(abs(blo), abs(bhi))
    if m == 1:
        return gelu_d1_sup((lo, hi))
    gb = gelu_derivative_bounds((lo, hi))
    return {2: gb.sup_d2, 3: gb.sup_d3, 4: gb.sup_d4}[m]

def onelayer_majorant(z0, zdot, W2, D2, c, A: float, *, K: int=3, base_curvature=None) -> OneLayerMajorant:
    """The C2 majorant on the full affine one-layer family. `base_curvature` must be
    absent/zero — a non-affine path REFUSES (the frozen page's §1 domain condition)."""
    if base_curvature is not None and float(np.abs(np.asarray(base_curvature)).max()) != 0.0:
        raise ValueError('non-affine path REFUSED: the C2 family requires z̈ ≡ 0 (COMPOSED_ONELAYER_TREE_S50 §1)')
    if not 1 <= int(K) <= 4:
        raise ValueError('K must be in 1..4')
    K = int(K)
    A = float(A)
    if A <= 0.0:
        raise ValueError('A must be positive')
    z0 = np.asarray(z0, dtype=np.float64)
    zdot = np.asarray(zdot, dtype=np.float64)
    W2 = np.asarray(W2, dtype=np.float64)
    D2 = np.asarray(D2, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    n = z0.size
    if W2.shape[1] != n or D2.shape != W2.shape or c.size != W2.shape[0]:
        raise ValueError('shape mismatch across (z0, W2, D2, c)')
    ivals = []
    s = np.zeros((5, n))
    for i in range(n):
        lo, hi = (z0[i] - A * abs(zdot[i]), z0[i] + A * abs(zdot[i]))
        ivals.append((lo, hi))
        for m in range(0, min(K, 4) + 1):
            s[m, i] = _phi_sup(m, lo, hi) * abs(zdot[i]) ** m
    cw = np.abs(c @ W2)
    cd = np.abs(c @ D2)
    w2col = np.linalg.norm(W2, axis=0)
    d2col = np.linalg.norm(D2, axis=0)
    K_phi, K_norm = ([], [])
    for k in range(1, K + 1):
        K_phi.append(float(cw @ s[k] + A * (cd @ s[k]) + k * (cd @ s[k - 1])))
        K_norm.append(float(np.sqrt(w2col ** 2 @ s[k] ** 2) + A * np.sqrt(d2col ** 2 @ s[k] ** 2) + k * np.sqrt(d2col ** 2 @ s[k - 1] ** 2)))
    return OneLayerMajorant(K=K, A=A, K_phi=tuple(K_phi), K_norm=tuple(K_norm), intervals=tuple(ivals))

def onelayer_point_derivatives(z0, zdot, W2, D2, c, alpha: float, *, K: int=3):
    """EXACT margin derivatives at a point (validation machinery, never the bound):
    d^k/dα^k [ (W2 + αΔ2)·φ(z0 + αż) ] via the two-term tree with point values."""
    from .majorant import gelu_d2, gelu_d3, gelu_d4
    from .majorant_deep import gelu_d1
    K = int(K)
    z0 = np.asarray(z0, float)
    zdot = np.asarray(zdot, float)
    W2 = np.asarray(W2, float)
    D2 = np.asarray(D2, float)
    c = np.asarray(c, float)
    z = z0 + alpha * zdot
    n = z.size
    v = np.array([gelu(zi) for zi in z])
    d = np.zeros((5, n))
    d[0] = v
    for i in range(n):
        d[1, i] = gelu_d1(z[i])
        d[2, i] = float(gelu_d2(z[i]))
        d[3, i] = float(gelu_d3(z[i]))
        d[4, i] = float(gelu_d4(z[i]))
    Wa = W2 + alpha * D2
    out = []
    for k in range(1, K + 1):
        gk = d[k] * zdot ** k
        gkm1 = d[k - 1] * zdot ** (k - 1)
        out.append(float(c @ (Wa @ gk) + k * (c @ (D2 @ gkm1))))
    return tuple(out)
