"""dynamics/recurrence.py — the STATE RECURRENCE chart (the internal sequence reader; session-17,
the [124] lift-in-advance: built in the engine first, the experiment is a thin caller).

The question it answers: is the model's own STATE periodic along a sequence — read from INSIDE
(one from-weights recon; no hook), independent of the emitted-token grain? The token-grain cycle
detectors (`detect_cycles`, the ws-run detector) see only emission; the banked hidden-cycle class
(`--dynamics-check` cell (4): output-invisible 2-cycles) is invisible to them BY CONSTRUCTION, and
CANON §XIV names the real-model hidden-cycle SCAN as an open instrument. This reader is that
instrument's core: the exact lag-similarity profile of the model's own residual states.

Two profiles, both exact:
  - STATE: x_t = resid_final[t] (the residual entering ln_f). The residual stream is cumulative, so
    neighboring states correlate; the state profile carries the C30-P7 same-phase signal (cos → 1 on
    settled locks) but sits on a smooth baseline.
  - DELTA:  d_t = x_{t+1} − x_t (the per-step total write — what the model DID at step t). The
    discriminative form: periodicity in the model's per-step computation.

s(ℓ) = mean_t cos(·_t, ·_{t+ℓ}); the peak lag over ℓ ≥ min_lag is the internal period candidate.
A period-T lock peaks at T; a T-grain 2-cycle (alternating templates) peaks at the SUPER-period
T₁+T₂ above either single lag. Gated: `--dynamics-check` cell (9) — planted exact periodicity
(wpe zeroed, inert blocks: resid_final[t] == wte[ids[t]], so s(p) == 1.0 at machine zero, both
profiles, two periods) + the aperiodic null (distinct tokens: no near-1 peak).
"""
import numpy as np
__all__ = ['state_recurrence']

def _close_exact_cosines(rows, cosine, norms):
    """Set duplicate-row cosines exactly for bit-identical finite nonzero rows.

    The matrix product can put two mathematically identical self-cosines on opposite
    sides of one ULP.  Grouping exact row bytes restores the defining value without
    treating merely close rows as equal.  Zero and non-finite rows remain untouched.
    """
    groups = {}
    for index, row in enumerate(np.ascontiguousarray(rows)):
        if not (np.isfinite(norms[index]) and norms[index] > 0.0 and np.isfinite(row).all()):
            continue
        groups.setdefault(row.tobytes(), []).append(index)
    for indices in groups.values():
        if len(indices) > 1:
            cosine[np.ix_(indices, indices)] = 1.0

def state_recurrence(model, ids, backend=None, start=0, max_lag=None, min_lag=1):
    """The recurrence chart of the model's own state along `ids` (a READ — one recon, no hook).

    Returns dict:
      lags            [ℓ …]                 (min_lag … max_lag; default max_lag = (T−start−1)//2)
      profile_state   s(ℓ) over x_t = resid_final (cosine, exact)
      profile_delta   s(ℓ) over d_t = x_{t+1} − x_t (one shorter series; same lags, NaN-free)
      peak_state / peak_delta               (the argmax lag of each profile)
      C_state         the full cosine matrix over x (positions ≥ start) — the recurrence plot
    """
    if backend is None:
        from ..backends.gpt2 import GPT2 as backend
    r = backend.recon(model, ids)
    X = np.asarray(r[1], np.float64)[start:]
    Tn = X.shape[0]
    if Tn < 4:
        raise ValueError('state_recurrence: need at least 4 positions after `start`')
    Xnorm = np.linalg.norm(X, axis=1)
    Xn = X / np.maximum(Xnorm[:, None], 1e-300)
    C = Xn @ Xn.T
    _close_exact_cosines(X, C, Xnorm)
    Dm = np.diff(X, axis=0)
    Dnorm = np.linalg.norm(Dm, axis=1)
    Dn = Dm / np.maximum(Dnorm[:, None], 1e-300)
    Cd = Dn @ Dn.T
    _close_exact_cosines(Dm, Cd, Dnorm)
    ml = int(max_lag) if max_lag is not None else (Tn - 1) // 2
    ml = max(min_lag, min(ml, Tn - 2))
    lags = list(range(int(min_lag), ml + 1))
    prof_s = [float(np.mean(np.diag(C, k=l))) for l in lags]
    prof_d = [float(np.mean(np.diag(Cd, k=l))) if l <= Cd.shape[0] - 1 else float('nan') for l in lags]
    peak_s = int(lags[int(np.argmax(prof_s))])
    pd = [v if v == v else -np.inf for v in prof_d]
    peak_d = int(lags[int(np.argmax(pd))])
    return {'lags': lags, 'profile_state': prof_s, 'profile_delta': prof_d, 'peak_state': peak_s, 'peak_delta': peak_d, 'C_state': C}
