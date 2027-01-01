"""ledger/factored_flow.py — the twin-eliminating factored-flow calculus
(FACTORED_FLOW_CALCULUS_S50, the grain-4 open item (2) paid; built under the standing s50
execute directive behind the page's §7 gate plan).

The declared FM.254 family: E in R^{VxD}, U in R^{DxV}, Z = EU,
G(Z) = diag(n/N)(softmax_rows(Z) - P_emp); the GD step E' = E - eta G U^T,
U' = U - eta E^T G; the gradient flow is the eta -> 0 limit.

THE THEOREMS AS READERS:
  q_invariant(E, U)              Q = E^T E - U U^T  (conserved under the FLOW — Thm 1)
  q_ledger_step(E, U, G, eta)    the EXACT discrete drift eta^2 (U G^T G U^T - E^T G G^T E)
  gd_step / flow_rhs             the declared step and the flow fields (factor space)
  zab_rhs(Z, A, B, ...)          Thm 2's closed observable-space field (Zdot, Adot, Bdot)
  f_c(S, c)                      Thm 3's psd branch (cI + (c^2 I + 4S)^{1/2})/2
  z_rhs_reduced(Z, c, ...)       Thm 3's Z-only field on the invariant class Q = cI
  rk4(...)                       a fixed-step integrator (validation machinery)

Pure numpy, fp64; no model, no forward. The page's nonclaims govern: no time closed form;
discrete GD relates to the flow through the exact Q-ledger only.
"""
from __future__ import annotations
import numpy as np

def softmax_rows(Z):
    Z = np.asarray(Z, dtype=np.float64)
    m = Z.max(axis=1, keepdims=True)
    e = np.exp(Z - m)
    return e / e.sum(axis=1, keepdims=True)

def g_of_z(Z, P_emp, weights):
    """G(Z) = diag(n/N)(softmax_rows(Z) - P_emp)."""
    return np.asarray(weights, dtype=np.float64)[:, None] * (softmax_rows(Z) - P_emp)

def q_invariant(E, U):
    E = np.asarray(E, dtype=np.float64)
    U = np.asarray(U, dtype=np.float64)
    return E.T @ E - U @ U.T

def q_ledger_step(E, U, G, eta):
    """The EXACT one-step discrete drift of Q under the GD step (Thm 1's identity):
    Q' - Q = eta^2 (U G^T G U^T - E^T G G^T E). Exact arithmetic, not an expansion."""
    E = np.asarray(E, dtype=np.float64)
    U = np.asarray(U, dtype=np.float64)
    G = np.asarray(G, dtype=np.float64)
    return eta ** 2 * (U @ G.T @ G @ U.T - E.T @ G @ G.T @ E)

def gd_step(E, U, P_emp, weights, eta):
    G = g_of_z(E @ U, P_emp, weights)
    return (E - eta * G @ U.T, U - eta * E.T @ G, G)

def flow_rhs(E, U, P_emp, weights, decay=0.0):
    G = g_of_z(E @ U, P_emp, weights)
    return (-G @ U.T - decay * E, -E.T @ G - decay * U)

def zab_rhs(Z, A, B, P_emp, weights):
    """Thm 2: the closed observable-space field — factor space eliminated."""
    G = g_of_z(Z, P_emp, weights)
    return (-(G @ B + A @ G), -(G @ Z.T + Z @ G.T), -(G.T @ Z + Z.T @ G))

def f_c(S, c, *, kernel_floor=1e-10):
    """Thm 3's KERNEL-AWARE psd branch: on the positive spectrum of S = Z Z^T the solution
    of a^2 - c a = s is a = (c + sqrt(c^2 + 4s))/2; on ker(S) the true Gram A = E E^T
    VANISHES when rank d < V (generic full-row-rank U shares range with Z), so kernel
    eigenvalues map to 0 — NOT to f_c(0) = max(c, 0) (the s50 gate caught exactly this:
    the naive branch pollutes the kernel by +c when c > 0 and d < V; for c = 0 or d = V
    the two branches agree). `kernel_floor` is relative to the spectral scale."""
    S = np.asarray(S, dtype=np.float64)
    S = 0.5 * (S + S.T)
    w, V = np.linalg.eigh(S)
    w = np.clip(w, 0.0, None)
    lam = (c + np.sqrt(c * c + 4.0 * w)) / 2.0
    lam[w <= kernel_floor * max(float(w.max()), 1e-300)] = 0.0
    return V * lam @ V.T

def z_rhs_reduced(Z, c, P_emp, weights):
    """Thm 3: the Z-only autonomous field on the invariant class Q = cI. NOTE THE SIGN
    ASYMMETRY (the gate-caught correction): A = f_c(Z Z^T) but B = f_{-c}(Z^T Z) — the two
    Grams satisfy A^2 - cA = ZZ^T and B^2 + cB = Z^T Z respectively."""
    G = g_of_z(Z, P_emp, weights)
    return -(G @ f_c(Z.T @ Z, -c) + f_c(Z @ Z.T, c) @ G)

def rk4(rhs, state, h, n_steps):
    """Fixed-step RK4 over a tuple-state; `rhs` maps the tuple to its derivative tuple.
    Validation machinery for the gate — never the theorems."""
    s = tuple((np.array(x, dtype=np.float64) for x in state))
    for _ in range(int(n_steps)):
        k1 = rhs(*s)
        k2 = rhs(*(x + 0.5 * h * k for x, k in zip(s, k1)))
        k3 = rhs(*(x + 0.5 * h * k for x, k in zip(s, k2)))
        k4 = rhs(*(x + h * k for x, k in zip(s, k3)))
        s = tuple((x + h / 6.0 * (a + 2 * b + 2 * c_ + d) for x, a, b, c_, d in zip(s, k1, k2, k3, k4)))
    return s

def balanced_init(rng, V, d, c=0.0):
    """A declared Q = cI init (V >= d): draw E random (V x d); require E^T E - cI positive
    definite (the caller scales E); set root = (E^T E - cI)^{1/2} and U = root @ Omega with
    Omega (d x V) having orthonormal ROWS — then U U^T = root Omega Omega^T root = root^2 =
    E^T E - cI exactly, i.e. Q = cI up to fp."""
    E = rng.normal(0.0, 1.0, (V, d))
    lam_min = float(np.linalg.eigvalsh(E.T @ E).min())
    E = E * np.sqrt((abs(c) + 1.0) / lam_min)
    S = E.T @ E - c * np.eye(d)
    w, Vec = np.linalg.eigh(0.5 * (S + S.T))
    if not w.min() > 0:
        raise RuntimeError('unreachable after the rescale')
    root = Vec * np.sqrt(w) @ Vec.T
    Qw, _ = np.linalg.qr(rng.normal(0.0, 1.0, (V, d)))
    U = root @ Qw.T
    return (E, U)
