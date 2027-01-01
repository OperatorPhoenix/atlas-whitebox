"""ledger/factored_ou.py — the R1 parameter-space OU operator assembler (Hess / M_t / Lyapunov).

Deliverable (A) of the R1-noise instrument (`R1_NOISE_INSTRUMENTATION_S44.md`, frozen s44 at 788971f).
Implements W4's `(R1.1)`-`(R1.5)`, `(R1.10)`, `(R1.12)`, `(R1.19)` and the gauge/tau-quotient
`(R1.6)` + FM.385-387 discipline, in operator / factored form.

THE OBJECTS (all cited from `R1_OU_CLOSURE_DERIVATION_S44.md`; this module mints no math):

  * The parameter-> logit Jacobian and adjoint (R1.1)/(R1.2), as matvecs:
        J(theta) . dtheta = dE @ U + E @ dU        in R^{V x V}        (j_matvec)
        J(theta)^T . Delta = (Delta @ U^T, E^T @ Delta)                (jt_matvec)
    With Delta = G this reproduces FM.253:  grad_theta L = (G U^T, E^T G).
  * The softmax Hessian action (FM.266), row-wise, NEVER the V^2 x V^2 block-diagonal:
        (H Delta)_x = s_x ( p_x (.) Delta_x  -  p_x (p_x . Delta_x) ),  s_x = n_x/N   (h_apply)
  * The gradient-carried coupling block B (R1.5), symmetric + off-diagonal, = 0 only at the MLE:
        B . (dE, dU) = (G dU^T, dE^T G)                                 (b_apply)
  * The R1 parameter Hessian as a matvec (R1.5):
        Hess . dtheta = J^T ( H ( J . dtheta ) ) + B . dtheta          (hess_matvec)
    generically INDEFINITE (H PSD, B symmetric off-diagonal with +/- sigma eigenpairs).
  * The semi-implicit propagator correction (R1.12), U-block only:
        P_t . dU = dU (Gbar^T Gbar)                                     (pt_apply)
    and the OU propagator (R1.10):
        M_t . dtheta = dtheta - eta Hess(theta_bar) . dtheta + eta^2 (0, P_t . dU)   (mt_matvec)
  * The gauge/tau quotient (R1.6 + FM.385-387):
        the d^2 GL(d) generators xi_omega = (E omega, -omega U) span ker J (R1.6);
        `retained_eigsys` projects them out, then tau-floors the eigendecomposition of Hess on the
        complement, returning lambda_ret (smallest RETAINED positive eig), the retained projector,
        and Hess_tau^+ (the FM.385-387 pseudo-inverse on the retained subspace).
  * The R1 Lyapunov step (R1.19), reducing to FM.266's per-row `lyapunov_step` at J=I, B=0, P=0:
        V_{t+1} = M_t V_t M_t^T + eta^2 (J^T Sigma J)                   (lyapunov_step_r1)
    where the drive block J^T Sigma J is produced by `ledger/cross_stats.py` (deliverable B).

DISCIPLINE. Pure numpy; no model, backend, forward, RNG, or tolerance. Operator/factored form only —
the only place a dense 2Vd x 2Vd array is formed is `hess_dense` (SIZE-CAPPED, gate-only, for the
FD/autograd tie). Flatten convention: theta = concat(E.ravel(), U.ravel()) — E-block (V*d) then U-block
(d*V). Indefinite-substrate discipline (H2/[226]): only ordinal survives absent a tau certificate; this
module supplies lambda_ret / Hess_tau^+ so magnitude is admissible exactly where certified.

NONCLAIMS (frozen page §12): no stochastic-population run; the twin trajectory is declared computation,
not evidence; no natural claim; no maturity/grade change. Gate: `_check_r1_noise.py`.
"""
import numpy as np
from dataclasses import dataclass
from .train import softmax_rows
__all__ = ['flatten', 'unflatten', 'j_matvec', 'jt_matvec', 'h_apply', 'b_apply', 'hess_matvec', 'pt_apply', 'mt_matvec', 'hess_dense', 'gauge_generators', 'RetainedSystem', 'retained_eigsys', 'quotient_norm', 'mt_spectral_norm', 'lyapunov_step_r1', 'loss_grad_theta', 'HESS_DENSE_CAP']
HESS_DENSE_CAP = 4096

def flatten(dE, dU):
    """(dE:[V,d], dU:[d,V]) -> theta:[2Vd], E-block (row-major) then U-block."""
    return np.concatenate([np.asarray(dE, np.float64).ravel(), np.asarray(dU, np.float64).ravel()])

def unflatten(theta, V, d):
    """theta:[2Vd] -> (dE:[V,d], dU:[d,V])."""
    theta = np.asarray(theta, np.float64).ravel()
    if theta.shape[0] != 2 * V * d:
        raise ValueError(f'theta length {theta.shape[0]} != 2*V*d = {2 * V * d}')
    dE = theta[:V * d].reshape(V, d)
    dU = theta[V * d:].reshape(d, V)
    return (dE, dU)

def j_matvec(E, U, dE, dU):
    """J(theta) . dtheta = dE @ U + E @ dU  in R^{V x V}  (R1.1)."""
    return np.asarray(dE) @ np.asarray(U) + np.asarray(E) @ np.asarray(dU)

def jt_matvec(E, U, Delta):
    """J(theta)^T . Delta = (Delta @ U^T, E^T @ Delta)  (R1.2).  With Delta=G this is FM.253's grad."""
    Delta = np.asarray(Delta, np.float64)
    return (Delta @ np.asarray(U).T, np.asarray(E).T @ Delta)

def loss_grad_theta(E, U, G):
    """grad_theta L = J^T G = (G U^T, E^T G)  (FM.253); the r_parent sanity tie."""
    return jt_matvec(E, U, G)

def h_apply(p, s_x, Delta):
    """(H Delta)_x = s_x ( p_x (.) Delta_x - p_x (p_x . Delta_x) ), row-wise (FM.266).

    p:[V,V] the per-row softmax; s_x:[V] the row weights n_x/N; Delta:[V,V] a logit-space cotensor.
    O(V^2), never the block-diagonal. Ties `stats.softmax_hessian_rows` contracted with Delta."""
    p = np.asarray(p, np.float64)
    Delta = np.asarray(Delta, np.float64)
    s_x = np.asarray(s_x, np.float64)
    pdotDelta = (p * Delta).sum(axis=1)
    return s_x[:, None] * (p * Delta - p * pdotDelta[:, None])

def b_apply(G, dE, dU):
    """B . (dE, dU) = (G dU^T, dE^T G)  (R1.5). Symmetric off-diagonal; = 0 iff G = 0 (the MLE)."""
    G = np.asarray(G, np.float64)
    return (G @ np.asarray(dU).T, np.asarray(dE).T @ G)

def hess_matvec(E, U, G, p, s_x, dE, dU):
    """Hess . dtheta = J^T ( H ( J . dtheta ) ) + B . dtheta  (R1.5). Returns (hE:[V,d], hU:[d,V])."""
    dZ = j_matvec(E, U, dE, dU)
    HdZ = h_apply(p, s_x, dZ)
    gnE, gnU = jt_matvec(E, U, HdZ)
    bE, bU = b_apply(G, dE, dU)
    return (gnE + bE, gnU + bU)

def pt_apply(Gbar, dU):
    """P_t . dU = dU (Gbar^T Gbar), U-block only (R1.12)."""
    Gbar = np.asarray(Gbar, np.float64)
    return np.asarray(dU, np.float64) @ (Gbar.T @ Gbar)

def mt_matvec(E, U, G, p, s_x, dE, dU, eta, Gbar=None):
    """M_t . dtheta = dtheta - eta Hess . dtheta + eta^2 (0, P_t . dU)  (R1.10).

    At the twin the M_t propagator uses Hess(theta_bar) and P_t(Gbar); pass Gbar (defaults to G, i.e.
    evaluation at the twin where G == Gbar). Returns (mE:[V,d], mU:[d,V])."""
    if Gbar is None:
        Gbar = G
    hE, hU = hess_matvec(E, U, G, p, s_x, dE, dU)
    pU = pt_apply(Gbar, dU)
    mE = np.asarray(dE, np.float64) - eta * hE
    mU = np.asarray(dU, np.float64) - eta * hU + eta * eta * pU
    return (mE, mU)

def hess_dense(E, U, G, p, s_x):
    """The dense 2Vd x 2Vd Hessian, assembled by hess_matvec on the standard basis. SIZE-CAPPED
    (raises if 2Vd > HESS_DENSE_CAP; production uses the matvec). Symmetric up to fp; for the FD /
    autograd tie only."""
    E = np.asarray(E, np.float64)
    U = np.asarray(U, np.float64)
    V, d = E.shape
    n = 2 * V * d
    if n > HESS_DENSE_CAP:
        raise ValueError(f'hess_dense refused: 2Vd = {n} > cap {HESS_DENSE_CAP} (use hess_matvec)')
    H = np.zeros((n, n))
    for k in range(n):
        ek = np.zeros(n)
        ek[k] = 1.0
        dE, dU = unflatten(ek, V, d)
        hE, hU = hess_matvec(E, U, G, p, s_x, dE, dU)
        H[:, k] = flatten(hE, hU)
    return H

def mt_dense(E, U, G, p, s_x, eta, Gbar=None):
    """The dense 2Vd x 2Vd M_t = I - eta Hess + eta^2 (0-block, P_t), by mt_matvec on the basis.
    SIZE-CAPPED; gate-only (m_t spectral norm is taken on the retained quotient)."""
    E = np.asarray(E, np.float64)
    U = np.asarray(U, np.float64)
    V, d = E.shape
    n = 2 * V * d
    if n > HESS_DENSE_CAP:
        raise ValueError(f'mt_dense refused: 2Vd = {n} > cap {HESS_DENSE_CAP}')
    M = np.zeros((n, n))
    for k in range(n):
        ek = np.zeros(n)
        ek[k] = 1.0
        dE, dU = unflatten(ek, V, d)
        mE, mU = mt_matvec(E, U, G, p, s_x, dE, dU, eta, Gbar=Gbar)
        M[:, k] = flatten(mE, mU)
    return M

def gauge_generators(E, U):
    """The d^2 GL(d) infinitesimal gauge generators xi_omega = (E omega, -omega U) (R1.6), flattened
    to a [2Vd, d^2] matrix (columns). J . xi_omega = 0 exactly (the gauge orbit lies in ker J)."""
    E = np.asarray(E, np.float64)
    U = np.asarray(U, np.float64)
    V, d = E.shape
    cols = []
    for i in range(d):
        for j in range(d):
            omega = np.zeros((d, d))
            omega[i, j] = 1.0
            xiE = E @ omega
            xiU = -omega @ U
            cols.append(flatten(xiE, xiU))
    return np.stack(cols, axis=1)

@dataclass
class RetainedSystem:
    """The gauge/tau-quotiented retained eigensystem of Hess(theta_bar) (FM.385-387 + R1.6).

    V, d          the factored shape
    eta, tau      the learning rate and the eigen-floor
    gauge_dim     rank of the GL(d) gauge subspace projected out
    n_retained    number of RETAINED (tau-floored, positive) eigendirections
    lambda_ret    the smallest retained positive eigenvalue (for rho_lin / FM.387)
    lambda_min    the smallest eigenvalue on the gauge complement (< 0 witnesses indefiniteness)
    Vret          [2Vd, n_retained] the retained eigenvectors (full-space columns)
    mu_ret        [n_retained] the retained eigenvalues
    m_t           ||M_t|| on the retained subspace (spectral norm; the honest indefinite object)
    """
    V: int
    d: int
    eta: float
    tau: float
    gauge_dim: int
    n_retained: int
    lambda_ret: float
    lambda_min: float
    Vret: np.ndarray
    mu_ret: np.ndarray
    m_t: float

    def project(self, theta):
        """P_ret . theta = sum_i v_i (v_i^T theta): projection onto the retained subspace."""
        theta = np.asarray(theta, np.float64).ravel()
        return self.Vret @ (self.Vret.T @ theta)

    def norm(self, theta):
        """||theta||_quotient = ||P_ret theta|| (the gauge/tau-floored norm)."""
        return float(np.linalg.norm(self.project(theta)))

    def pinv_apply(self, theta):
        """Hess_tau^+ . theta = sum_i v_i (v_i^T theta)/mu_i on the retained subspace (FM.385-387)."""
        theta = np.asarray(theta, np.float64).ravel()
        coeff = self.Vret.T @ theta / self.mu_ret
        return self.Vret @ coeff

def retained_eigsys(E, U, G, p, s_x, eta, tau=1e-06):
    """Assemble the gauge/tau-quotiented retained eigensystem of Hess(theta_bar) (FM.385-387 + R1.6).

    (1) build the dense Hess (size-capped); (2) orthonormalize the d^2 GL(d) gauge generators (R1.6)
    and project them OUT (added to the discarded set, W4 §2 consequence 3); (3) eigendecompose Hess on
    the gauge complement; (4) RETAIN eigendirections with eigenvalue > tau (positive, above the floor);
    the per-row softmax common-mode nulls fall below tau by construction (H kills them) and are excluded
    with the small/negative directions. Returns a RetainedSystem (incl. m_t = ||M_t|| on the retained
    subspace). Gate-only scale (dense)."""
    E = np.asarray(E, np.float64)
    U = np.asarray(U, np.float64)
    V, d = E.shape
    H = hess_dense(E, U, G, p, s_x)
    H = 0.5 * (H + H.T)
    Xi = gauge_generators(E, U)
    Qg, rg = np.linalg.qr(Xi)
    tol_g = 1e-10 * max(1.0, np.abs(Xi).max())
    keep = np.abs(np.diag(rg)) > tol_g
    Qg = Qg[:, keep]
    gauge_dim = Qg.shape[1]
    n = H.shape[0]
    Pcomp = np.eye(n) - Qg @ Qg.T
    Uc, sc, _ = np.linalg.svd(Pcomp)
    Qc = Uc[:, sc > 1e-09]
    Hc = Qc.T @ H @ Qc
    Hc = 0.5 * (Hc + Hc.T)
    mu, W = np.linalg.eigh(Hc)
    lambda_min = float(mu.min()) if mu.size else 0.0
    ret = mu > tau
    Vret = Qc @ W[:, ret]
    mu_ret = mu[ret]
    n_ret = int(ret.sum())
    lambda_ret = float(mu_ret.min()) if n_ret > 0 else float('nan')
    M = mt_dense(E, U, G, p, s_x, eta, Gbar=G)
    if n_ret > 0:
        Mret = Vret.T @ M @ Vret
        m_t = float(np.linalg.norm(Mret, 2))
    else:
        m_t = float('nan')
    return RetainedSystem(V=V, d=d, eta=float(eta), tau=float(tau), gauge_dim=gauge_dim, n_retained=n_ret, lambda_ret=lambda_ret, lambda_min=lambda_min, Vret=Vret, mu_ret=mu_ret, m_t=m_t)

def quotient_norm(rsys, dE, dU):
    """||(dE,dU)||_quotient via a RetainedSystem."""
    return rsys.norm(flatten(dE, dU))

def mt_spectral_norm(rsys):
    """||M_t|| on the retained subspace (the honest indefinite-substrate propagator norm, R1.10)."""
    return rsys.m_t

def lyapunov_step_r1(Vcov, M_dense, drive_theta):
    """V_{t+1} = M_t V_t M_t^T + eta^2 (J^T Sigma J)  (R1.19).

    Vcov:[2Vd,2Vd] the parameter covariance; M_dense:[2Vd,2Vd] the dense M_t; drive_theta:[2Vd,2Vd]
    the ALREADY eta^2-scaled, J-pulled-back drive block J^T Sigma J (from cross_stats.cross_context_
    drive_cov, flattened to the theta layout). Returns V_{t+1}. Pure matmul; the drive is assembled
    by deliverable (B)."""
    Vcov = np.asarray(Vcov, np.float64)
    M = np.asarray(M_dense, np.float64)
    drive = np.asarray(drive_theta, np.float64)
    return M @ Vcov @ M.T + drive
