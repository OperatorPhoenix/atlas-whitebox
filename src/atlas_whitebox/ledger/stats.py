"""ledger/stats.py — the cluster-exact sampling covariance + the OU/Lyapunov machinery.

Provenance (the s35→s36 engine lift, 2026-07-13): VERBATIM lifts from atlas-whitebox
`experiments/214-stochastic-order-law/probe_burn_214.py` (corpus_stats / sampling_covariance /
softmax_hessian_rows), with the shape V and the per-row pair count L passed explicitly (op order
untouched). The law these serve ([214], SCORED): per context row x the realized-minus-twin residual
obeys d_{t+1} = (I − η·H_x)·d_t − η·a_t with Cov(a) CLUSTER-EXACT because batches are B iid
corpus-ROW draws — Cov(a_t) = Cov_r(u_r,x(p_t))/B, assembled from the corpus statistics
S1 = E_r[n²], S2 = E_r[n·C], S3 = E_r[C Cᵀ]; no multinomial approximation. The discrete Lyapunov
recursion V ← M V Mᵀ + η²Σ propagates it; Mahalanobis tests are then χ²-exact under the law
(derived quantile bars — napkin 0e's operational form: mechanics supplies the null).
"""
import numpy as np
from .train import softmax_rows

def corpus_stats(corpus, V):
    """S1[x], S2[x,:], S3[x,:,:] = E_r over corpus rows of n_r,x², n_r,x·C_r,x, C_r,x C_r,xᵀ."""
    R = corpus.shape[0]
    S1 = np.zeros(V)
    S2 = np.zeros((V, V))
    S3 = np.zeros((V, V, V))
    for r in range(R):
        row = corpus[r]
        d = {}
        for a, b in zip(row[:-1], row[1:]):
            d.setdefault(int(a), {})
            d[int(a)][int(b)] = d[int(a)].get(int(b), 0) + 1
        for x, ys in d.items():
            n = sum(ys.values())
            S1[x] += n * n
            for y, c in ys.items():
                S2[x, y] += n * c
                for y2, c2 in ys.items():
                    S3[x, y, y2] += c * c2
    return (S1 / R, S2 / R, S3 / R)

def sampling_covariance(p_all, S1, S2, S3, C, n_x, N, L, B):
    """Cov(a_t) per row, batched: [V, V, V]. p_all[x] = softmax row x; L = pairs per corpus row;
    B = batch size (iid corpus-row draws)."""
    g = (n_x[:, None] * p_all - C) / N
    ppT = p_all[:, :, None] * p_all[:, None, :]
    pS2 = p_all[:, :, None] * S2[:, None, :]
    inner = (S1[:, None, None] * ppT - pS2 - pS2.transpose(0, 2, 1) + S3) / (L * L)
    return (inner - g[:, :, None] * g[:, None, :]) / B

def softmax_hessian_rows(p_all, s_x):
    """H_x = s_x (diag(p) − p pᵀ), batched over rows: [V, V, V]."""
    V = p_all.shape[1]
    Hd = np.zeros((p_all.shape[0], V, V))
    idx = np.arange(V)
    Hd[:, idx, idx] = p_all
    return s_x[:, None, None] * (Hd - p_all[:, :, None] * p_all[:, None, :])

def lyapunov_step(Vcov, H, Sigma, eta):
    """One discrete Lyapunov step per row, batched: V ← M V Mᵀ + η²Σ with M = I − η·H."""
    V = Vcov.shape[-1]
    eyeb = np.eye(V)[None, :, :]
    Mt = eyeb - eta * H
    return np.matmul(np.matmul(Mt, Vcov), Mt.transpose(0, 2, 1)) + eta * eta * Sigma
