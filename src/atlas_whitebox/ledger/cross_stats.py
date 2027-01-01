"""ledger/cross_stats.py — the cross-context second-moment drive readers (the R1 U/cross/E blocks).

Deliverable (B) of the R1-noise instrument (`R1_NOISE_INSTRUMENTATION_S44.md`, frozen s44 at 788971f);
the five functions specified verbatim in `CROSS_CONTEXT_MOMENTS_S44.md` §7 (W4b). Supplies the exact
per-draw transition Delta theta_r's second moments — the drive covariance the R1 Lyapunov recurrence
(R1.19) needs — that `stats.sampling_covariance` cannot produce (it is context-diagonal; the R1
U-block, E-block off-diagonal, and E-U cross-block all need the cross-context (x != x') tensors).

THE OBJECTS (cited from W4b; this module mints no math):

  * cross_context_stats (W4b.6): the exact T1/T2/T3 cross-context tensors as a finite expectation over
    the banked corpus rows. T1[x,x']=E_r[n n], T2[a,bc]=E_r[n C], T3[xy,x'y']=E_r[C C]. Their diagonal
    (x'=x) slices tie `stats.corpus_stats`' S1/S2/S3 exactly (integer counts -> fp64-exact; W4b F-diag).
    T3 is V^4 -> SMALL-V REFERENCE / gate only (VOID T3_TOO_LARGE past a cap).
  * contracted_cross_stats (W4b.11/13/15): the memory-lean d^2 V^2 path — contract the per-draw count
    table with the twin factor (Ebar^T C_r) BEFORE the outer product, NEVER materializing T3 at V^4.
  * cross_context_drive_cov (W4b.8-10/14): the full J^T Sigma J block matrix cov_UU / cov_EE / cov_EU,
    mean-subtracted, /B. SYMMETRIC + PSD by construction. This is the drive (R1.14) the assembler's
    lyapunov_step_r1 consumes.
  * markov_cross_moments (W4b.17-19): the closed form of T1/T2/T3 as P-power sums from the declared
    stationary markov_corpus generator (P, pi, L) — no corpus at all.
  * berry_esseen_coeff (W4b.20-22): the finite-sample coefficient beta = rho/sigma^3 and the bound
    0.4748 beta/sqrt(B) that WARRANT the chi^2 grade to O(beta/sqrt B) (the derived replacement for the
    empirical chi^2 adequacy; [214]'s R0 result is NOT transported to R1).

DISCIPLINE. Pure numpy; imports only `softmax_rows` (W4b §7 home). All reads fp64; corpus int. Every
VOID case returns a typed status + all public fields (napkin 20c ASSERT-THE-TYPE), never NaN/Inf. The
CORRECTED (R1.15) consumption (W4b §3.3): the E-block is NOT context-diagonal — the single cross-context
statistic feeds all THREE block structures. Gate: `_check_r1_noise.py`.
"""
import numpy as np
from .train import softmax_rows
__all__ = ['cross_context_stats', 'contracted_cross_stats', 'cross_context_drive_cov', 'markov_cross_moments', 'berry_esseen_coeff', 'sigma_full', 'T3_CAP', 'cross_second_moments']
T3_CAP = 1000000

def _row_counts(corpus, V):
    """Yield (n_r [V], C_r [V,V]) per corpus row — the per-draw context counts and bigram table."""
    corpus = np.asarray(corpus)
    R = corpus.shape[0]
    for r in range(R):
        row = corpus[r]
        C_r = np.zeros((V, V), np.float64)
        np.add.at(C_r, (row[:-1], row[1:]), 1.0)
        n_r = C_r.sum(axis=1)
        yield (n_r, C_r)

def _void(reason, fields):
    d = {'status': 'VOID', 'void_reason': reason}
    d.update(fields)
    return d

def cross_context_stats(corpus, V):
    """The exact cross-context second-moment tensors (W4b.6), one pass over the banked corpus rows.

    Returns {T1[V,V], T2[V,V,V], T3[V,V,V,V], R, L, status, void_reason}. T1[x,x']=E_r[n_r,x n_r,x'],
    T2[a,b,c]=E_r[n_r,a C_r,bc], T3[x,y,x',y']=E_r[C_r,xy C_r,x'y']. T3 is V^4: SMALL-V (VOID
    T3_TOO_LARGE past the cap). Diagonal slices tie corpus_stats S1/S2/S3 (integer -> fp64-exact)."""
    corpus = np.asarray(corpus)
    fields = {'T1': None, 'T2': None, 'T3': None, 'R': None, 'L': None}
    if corpus.dtype == object or corpus.ndim != 2:
        return _void('RAGGED_CORPUS', fields)
    R, M = corpus.shape
    if R == 0:
        return _void('EMPTY_CORPUS', fields)
    if V * V * V * V > T3_CAP:
        return _void('T3_TOO_LARGE', {**fields, 'R': int(R), 'L': int(M - 1)})
    L = M - 1
    T1 = np.zeros((V, V))
    T2 = np.zeros((V, V, V))
    T3 = np.zeros((V, V, V, V))
    for n_r, C_r in _row_counts(corpus, V):
        T1 += n_r[:, None] * n_r[None, :]
        T2 += n_r[:, None, None] * C_r[None, :, :]
        T3 += C_r[:, :, None, None] * C_r[None, None, :, :]
    T1 /= R
    T2 /= R
    T3 /= R
    return {'T1': T1, 'T2': T2, 'T3': T3, 'R': int(R), 'L': int(L), 'status': 'OK', 'void_reason': None}

def contracted_cross_stats(corpus, V, Ebar, p_all, *, side):
    """The memory-lean contracted second moments (W4b.15). side="U": contract the CONTEXT index with
    Ebar [V,d] (C~_r = Ebar^T C_r, q_r = Ebar^T (n_r (.) p)); side="E": contract the TOKEN index with
    the arg (Ubar [d,V]) (Ĉ_r = C_r Ubar^T, ĥq_r = (n_r (.) p) Ubar^T). Accumulates Mqq, MqC, MCC and
    the means qbar, Cbar. NEVER forms T3. Ebar/Ubar must be the TWIN factor at the checkpoint."""
    corpus = np.asarray(corpus)
    if side not in ('U', 'E'):
        raise ValueError(f"side must be 'U' or 'E'; got {side!r}")
    fields = {'Mqq': None, 'MqC': None, 'MCC': None, 'qbar': None, 'Cbar': None, 'd': None, 'R': None, 'L': None, 'side': side}
    if corpus.dtype == object or corpus.ndim != 2:
        return _void('RAGGED_CORPUS', fields)
    R, M = corpus.shape
    if R == 0:
        return _void('EMPTY_CORPUS', fields)
    L = M - 1
    p_all = np.asarray(p_all, np.float64)
    F = np.asarray(Ebar, np.float64)
    if side == 'U':
        d = F.shape[1]

        def contract(n_r, C_r):
            Cc = F.T @ C_r
            qc = F.T @ (n_r[:, None] * p_all)
            return (qc, Cc)
        shp = (d, V)
    else:
        d = F.shape[0]

        def contract(n_r, C_r):
            Cc = C_r @ F.T
            qc = n_r[:, None] * p_all @ F.T
            return (qc, Cc)
        shp = (V, d)
    Mqq = np.zeros(shp + shp)
    MqC = np.zeros(shp + shp)
    MCC = np.zeros(shp + shp)
    qbar = np.zeros(shp)
    Cbar = np.zeros(shp)
    for n_r, C_r in _row_counts(corpus, V):
        qc, Cc = contract(n_r, C_r)
        Mqq += qc[:, :, None, None] * qc[None, None, :, :]
        MqC += qc[:, :, None, None] * Cc[None, None, :, :]
        MCC += Cc[:, :, None, None] * Cc[None, None, :, :]
        qbar += qc
        Cbar += Cc
    Mqq /= R
    MqC /= R
    MCC /= R
    qbar /= R
    Cbar /= R
    return {'Mqq': Mqq, 'MqC': MqC, 'MCC': MCC, 'qbar': qbar, 'Cbar': Cbar, 'd': int(d), 'R': int(R), 'L': int(L), 'side': side, 'status': 'OK', 'void_reason': None}

def cross_second_moments(corpus, V, Ebar, Ubar, p_all):
    """The E<->U CROSS second moment E_r[w_r (x) v_r] (W4b, for the cross-block), one pass. w_r = u_r
    Ubar^T [V,d]; v_r = Ebar^T u_r [d,V] (via the contracted q/C forms). Returns {Mwv:[V,d,d,V]} — the
    `cross` input to cross_context_drive_cov. Private helper (the frozen signature's `cross` arg)."""
    corpus = np.asarray(corpus)
    R, M = corpus.shape
    L = M - 1
    p_all = np.asarray(p_all, np.float64)
    E = np.asarray(Ebar, np.float64)
    Uf = np.asarray(Ubar, np.float64)
    d = E.shape[1]
    Mwv = np.zeros((V, d, d, V))
    for n_r, C_r in _row_counts(corpus, V):
        np_p = n_r[:, None] * p_all
        v_r = E.T @ (np_p - C_r) / L
        w_r = (np_p - C_r) @ Uf.T / L
        Mwv += w_r[:, :, None, None] * v_r[None, None, :, :]
    Mwv /= R
    return {'Mwv': Mwv, 'R': int(R), 'L': int(L)}

def cross_context_drive_cov(contracted_U, contracted_E, cross, Ebar, Ubar, G, L, B):
    """Assemble cov_UU / cov_EE / cov_EU = the full J^T Sigma J drive blocks (R1.14), mean-subtracted,
    /B (W4b.8-10/14). contracted_U/E from contracted_cross_stats (sides U/E); cross from
    cross_second_moments; G the twin gradient; L pairs/row; B batch size. cov_UU [d,V,d,V] symmetric
    PSD, cov_EE [V,d,V,d] symmetric PSD, cov_EU [V,d,d,V]."""
    E = np.asarray(Ebar, np.float64)
    Uf = np.asarray(Ubar, np.float64)
    G = np.asarray(G, np.float64)
    fields = {'cov_UU': None, 'cov_EE': None, 'cov_EU': None}
    for c in (contracted_U, contracted_E):
        if c.get('status') != 'OK':
            return _void(c.get('void_reason', 'UPSTREAM_VOID'), fields)
    L2 = float(L * L)
    Mqq = contracted_U['Mqq']
    MqC = contracted_U['MqC']
    MCC = contracted_U['MCC']
    swapU = MqC.transpose(2, 3, 0, 1)
    Ev_v = (Mqq - MqC - swapU + MCC) / L2
    mean_v = E.T @ G
    cov_UU = (Ev_v - mean_v[:, :, None, None] * mean_v[None, None, :, :]) / B
    Mqq_e = contracted_E['Mqq']
    MqC_e = contracted_E['MqC']
    MCC_e = contracted_E['MCC']
    swapE = MqC_e.transpose(2, 3, 0, 1)
    Ew_w = (Mqq_e - MqC_e - swapE + MCC_e) / L2
    mean_w = G @ Uf.T
    cov_EE = (Ew_w - mean_w[:, :, None, None] * mean_w[None, None, :, :]) / B
    Mwv = cross['Mwv']
    cov_EU = (Mwv - mean_w[:, :, None, None] * mean_v[None, None, :, :]) / B
    return {'cov_UU': cov_UU, 'cov_EE': cov_EE, 'cov_EU': cov_EU, 'status': 'OK', 'void_reason': None}

def sigma_full(stats, p_all, G, B):
    """The full logit-gradient drive covariance Sigma [V,V,V,V], (1/B) Cov_r(u_r,xy, u_r,x'y') (W4b.4),
    from cross_context_stats' T1/T2/T3. SMALL-V REFERENCE — the naive path the contracted form ties.

    (W4b.4): Cov_r(u_xy,u_x'y') = (1/L^2)[ p_xy p_x'y' T1_xx' - p_xy T2[x',x,y] - p_x'y' T2[x,x',y']
                                           + T3[x,y,x',y'] ] - G_xy G_x'y'.  (T2[a,b,c]=E[n_a C_bc].)"""
    T1 = stats['T1']
    T2 = stats['T2']
    T3 = stats['T3']
    L = stats['L']
    p = np.asarray(p_all, np.float64)
    G = np.asarray(G, np.float64)
    L2 = float(L * L)
    ppT1 = np.einsum('xy,ab,xa->xyab', p, p, T1)
    term_A = np.einsum('xy,xab->xyab', p, T2)
    term_B = np.einsum('ab,axy->xyab', p, T2)
    inner = (ppT1 - term_A - term_B + T3) / L2
    Sigma = (inner - G[:, :, None, None] * G[None, None, :, :]) / B
    return Sigma

def markov_cross_moments(P, pi, L, tol=1e-08):
    """The exact stationary-Markov closed form of T1/T2/T3 (W4b.17-19) as P-power sums. P [V,V] row-
    stochastic, pi [V] its stationary law (pi P = pi), L pairs/row. Returns {T1,T2,T3,status,
    void_reason}. VOID NONSTATIONARY_PI if ||pi P - pi|| > tol; VOID DEGENERATE_L if L < 1."""
    P = np.asarray(P, np.float64)
    pi = np.asarray(pi, np.float64)
    V = P.shape[0]
    fields = {'T1': None, 'T2': None, 'T3': None}
    if L < 1:
        return _void('DEGENERATE_L', fields)
    if float(np.linalg.norm(pi @ P - pi)) > tol:
        return _void('NONSTATIONARY_PI', fields)
    Ppow = [np.eye(V)]
    for _ in range(1, L):
        Ppow.append(Ppow[-1] @ P)
    T1 = np.zeros((V, V))
    T2 = np.zeros((V, V, V))
    T3 = np.zeros((V, V, V, V))
    T1 += L * np.diag(pi)
    for dlt in range(1, L):
        Pd = Ppow[dlt]
        T1 += (L - dlt) * (pi[:, None] * Pd + (pi[:, None] * Pd).T)
    piP = pi[:, None] * P
    for a in range(V):
        T2[a, a, :] += L * pi[a] * P[a, :]
        T2[a, :, a] += (L - 1) * piP[:, a]
        T2[a] += (L - 1) * pi[a] * (P[a, :][:, None] * P)
    for dlt in range(2, L):
        Pdm1 = Ppow[dlt - 1]
        Pd = Ppow[dlt]
        term_a = np.einsum('py,ya->apy', piP, Pdm1)
        term_b = np.einsum('a,ap,py->apy', pi, Pd, P)
        T2 += (L - dlt) * (term_a + term_b)
    piPxy = pi[:, None] * P
    for x in range(V):
        for y in range(V):
            T3[x, y, x, y] += L * pi[x] * P[x, y]
    for x in range(V):
        for y in range(V):
            T3[x, y, y, :] += (L - 1) * pi[x] * P[x, y] * P[y, :]
    for x in range(V):
        for y in range(V):
            T3[x, y, :, x] += (L - 1) * (pi * P[:, x]) * P[x, y]
    for dlt in range(2, L):
        Pdm1 = Ppow[dlt - 1]
        ta = np.einsum('xy,yp,pq->xypq', piPxy, Pdm1, P)
        tb = np.einsum('pq,qx,xy->xypq', piPxy, Pdm1, P)
        T3 += (L - dlt) * (ta + tb)
    return {'T1': T1, 'T2': T2, 'T3': T3, 'status': 'OK', 'void_reason': None}

def berry_esseen_coeff(corpus, V, a, p_all, G, B):
    """The finite-sample Berry-Esseen coefficient (W4b.20-22) for a test direction a [V,V]. Per-row
    scalar scan xi_r = <a, u_r>, u_r,xy = (n_r,x p_xy - C_r,xy)/L. sigma2 = Var_r(xi), rho = E_r|xi-<a,G>|^3,
    beta = rho/sigma2^1.5, be_bound = 0.4748 beta/sqrt(B). VOID ZERO_VARIANCE (a in a gauge/softmax-null
    direction, sigma2==0) with beta=be_bound=None."""
    corpus = np.asarray(corpus)
    a = np.asarray(a, np.float64)
    p_all = np.asarray(p_all, np.float64)
    G = np.asarray(G, np.float64)
    fields = {'sigma2': None, 'rho': None, 'beta': None, 'be_bound': None}
    if corpus.dtype == object or corpus.ndim != 2:
        return _void('RAGGED_CORPUS', fields)
    R, M = corpus.shape
    if R == 0:
        return _void('EMPTY_CORPUS', fields)
    L = M - 1
    xi_bar = float((a * G).sum())
    xis = np.empty(R)
    uu_scale = 0.0
    for i, (n_r, C_r) in enumerate(_row_counts(corpus, V)):
        u_r = (n_r[:, None] * p_all - C_r) / L
        xis[i] = float((a * u_r).sum())
        uu_scale += float(((u_r - G) ** 2).sum())
    uu_scale /= R
    sigma2 = float(((xis - xi_bar) ** 2).mean())
    ref2 = float((a ** 2).sum()) * uu_scale
    if sigma2 <= 1e-18 * max(ref2, np.finfo(np.float64).tiny):
        return _void('ZERO_VARIANCE', {'sigma2': float(sigma2), 'rho': None, 'beta': None, 'be_bound': None})
    rho = float((np.abs(xis - xi_bar) ** 3).mean())
    beta = rho / sigma2 ** 1.5
    be_bound = 0.4748 * beta / np.sqrt(B)
    return {'sigma2': sigma2, 'rho': rho, 'beta': float(beta), 'be_bound': float(be_bound), 'status': 'OK', 'void_reason': None}
