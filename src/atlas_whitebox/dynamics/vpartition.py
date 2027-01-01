"""dynamics/vpartition.py — the input-grounded V-partition reader (the real-model hallucination object).

Promoted from canon-parallels exp22–25 (CONNECTIONS C31; GAP_AUDIT §3). Canon D14: V = correspondence between what
the model REFERENCES and what is REAL. Inject content d at position `pos` and read, over the memory kernel, whether
the OUTPUT keeps referencing content the state has decayed:

    PRESENCE (real)   P(t) = d(x_final[t]·d) / d(x_init[pos]·d)      — the injected content still in the state at t
    REFERENCE (V)     V(t) = ‖ d logits[t] / d(x_init[pos]·d) ‖      — how much the OUTPUT at t moves from it
    H(t) = v_ret(t) − p_ret(t)   over corps ON/OFF:  H>0 HALLUCINATION · H<0 BLIND-SPOT · H≈0 GROUNDED

Both P and V are read off ONE from-weights centred-difference block-chain — the same object as `injection_response`
(gated); `presence_reference(read_dd=d)[pos]` reproduces the engine's `injection_response` diagonal to machine-zero.
Nothing hooks a live forward anywhere in this module. Gated by `--dynamics-check` + `--evidence-check`.

THE TWO EVIDENCE TYPES IN THIS FILE (docs/ATLAS_TOOLS.md — they are not interchangeable):
  `presence_reference` — a READ: a from-weights centred-difference on the unmutated program.
  `v_partition`        — a CHANGED-PROGRAM COUNTERFACTUAL: one of its two endpoints runs under `zeroed_writes`, the
                         sanctioned from-weights removal. Secondary, paired evidence. It is NOT a primary locate, and
                         its HALLUCINATION / BLIND-SPOT / GROUNDED labels are diagnostics of a mutated program.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
from ..backends import norm_forward
zeroed_writes = _wb_from_optional_one('atlas_whitebox.harness.loop', 'zeroed_writes', extra='optional')

def presence_reference(model, ids, d, pos, backend, eps=0.0001):
    """P[t] (presence: the injected content d still in the state at t) and V[t] (reference: the logit-response norm)
    for injecting unit content d at position `pos`, read off a single centred-difference block-chain from the raw
    residual. Causality holds by construction: P[t]=V[t]=0 exactly for t<pos. Returns (P, V), each length T.

    The diagonal P[pos] equals `injection_response(model, ids, d, pos, read_dd=d, backend)[pos]` to machine-zero —
    this reader IS the calibrated instrument, extended to carry the logit-side reference V alongside the state P."""
    d = np.asarray(d, np.float64)
    internals = backend.recon(model, list(ids))[3]
    x0 = np.asarray(internals[0]['resid_in'], np.float64)
    L = max(internals.keys()) + 1
    gamma, beta, center, eln = backend.final_norm(model)
    gamma = np.asarray(gamma, np.float64)
    beta = None if beta is None else np.asarray(beta, np.float64)
    U = np.asarray(backend.unembed(model), np.float64)

    def chain(sgn):
        x = x0.copy()
        x[pos] = x[pos] + sgn * eps * d
        for j in range(L):
            x = backend.block_forward(model, j, x)
        return x
    xp, xm = (chain(+1.0), chain(-1.0))
    P = (xp - xm) @ d / (2 * eps)
    lp = norm_forward(xp, gamma, beta, center, eln) @ U.T
    lm = norm_forward(xm, gamma, beta, center, eln) @ U.T
    V = np.linalg.norm((lp - lm) / (2 * eps), axis=1)
    return (P, V)

def _void(reason, **extra):
    """A TYPED VOID — the cell did not read. Never a label, never a number. `mean_H` is None (not NaN, not 0.0): a
    consumer that arithmetics on it fails LOUDLY instead of silently averaging a fabricated value."""
    r = {'p_ret': None, 'v_ret': None, 'mean_H': None, 'cell': 'VOID', 'void_reason': reason, 'evidence': 'VOID', 'typed': True}
    r.update(extra)
    return r

def v_partition(model, ids, d, pos, corps, backend, kernel=8, eps=0.0001):
    """The V-cell for a direction d: how erasing (the corps) cuts the OUTPUT's reference to d relative to d's
    presence in the state, over the τ>0 memory kernel (exp22).

    EVIDENCE TYPE: **CHANGED-PROGRAM COUNTERFACTUAL (secondary, paired)** — NOT a primary locate. One endpoint runs
    inside `zeroed_writes(corps)`, an exact in-place weight edit (restored bit-exact on exit). Per docs/ATLAS_TOOLS.md
    that is the ONE sanctioned removal — the from-weights re-derivation of the whole forward with a component's write
    removed — and it "runs as a paired check alongside the fan, with a same-size control, NEVER as the primary locate."
    The HALLUCINATION / BLIND-SPOT / GROUNDED labels are diagnostics of that counterfactual, not conservation
    identities or semantic theorems (CAPABILITIES H14 says the same). Lead with the fan; cite this as the pair.

    Two chains: PRESENT = the baseline recon (erasers on), REMOVED = `zeroed_writes(corps)` (erasers off → more content
    survives). Ratios (exp22 orientation — REMOVED over PRESENT, so >1 means the erasers net-suppress that quantity):

        p_ret = |P_removed| / |P_present|      v_ret = |V_removed| / |V_present|      H = v_ret − p_ret

    Returns {p_ret, v_ret, mean_H, cell, evidence} over t in (pos, pos+kernel]. H>0 = HALLUCINATION (the output outlives
    the erased presence — referenced-not-real), H<0 = BLIND-SPOT (erasure buries the reference — real-not-referenced),
    H≈0 = GROUNDED. The corps reads as the BLIND-SPOT cell on gpt2 (readout-null present content), not the hallucination
    mechanism — that is retrieval/induction (exp24/25, see `sigma.selffeed_heads`).

    THE VOID (2026-07-13): a degenerate window returns a TYPED VOID with a reason code — it does NOT return a label.
    Until this fix, an EMPTY post-position window (pos at/after the last read position: `H` of length ≤ 1) made `mean_H`
    NaN; both strict comparisons `mH > 0.05` and `mH < -0.05` are False on NaN, so the function fell through and
    returned **GROUNDED** — a semantic verdict manufactured from no data (a fail-open, FM.429). Likewise the ratios were
    epsilon-regularised (`/(|P|+1e-12)`), so a ZERO denominator silently produced a finite ~0 ratio (a number with no
    referent) instead of declaring itself unreadable. Both are now typed VOIDs. VOID reasons:
      EMPTY_WINDOW       — the window holds < 2 positions: pos is the LAST token (nothing follows it) or kernel < 1.
                           This is the exact case that used to return GROUNDED.
      POS_OUT_OF_RANGE   — pos is not a position in the sequence at all.
      ZERO_DENOMINATOR   — |P_present| or |V_present| is exactly 0 somewhere in the window: the ratio is undefined."""
    T = len(ids)
    if not 0 <= pos < T:
        return _void('POS_OUT_OF_RANGE', pos=pos, T=T)
    hi = min(pos + kernel, T - 1)
    sl = slice(pos, hi + 1)
    n_window = hi + 1 - pos
    if n_window < 2:
        return _void('EMPTY_WINDOW', pos=pos, T=T, kernel=kernel, n_window=int(n_window))
    P_present, V_present = presence_reference(model, ids, d, pos, backend, eps)
    with zeroed_writes(model, corps):
        P_removed, V_removed = presence_reference(model, ids, d, pos, backend, eps)
    dP = np.abs(P_present[sl])
    dV = np.abs(V_present[sl])
    if not (np.all(dP > 0.0) and np.all(dV > 0.0)):
        return _void('ZERO_DENOMINATOR', pos=pos, T=T, min_abs_P_present=float(dP.min()), min_abs_V_present=float(dV.min()))
    p_ret = np.abs(P_removed[sl]) / dP
    v_ret = np.abs(V_removed[sl]) / dV
    H = v_ret - p_ret
    if not np.all(np.isfinite(H)):
        return _void('NONFINITE_RATIO', pos=pos, T=T)
    mH = float(H[1:].mean())
    cell = 'HALLUCINATION' if mH > 0.05 else 'BLIND-SPOT' if mH < -0.05 else 'GROUNDED'
    return {'p_ret': float(p_ret.mean()), 'v_ret': float(v_ret.mean()), 'mean_H': mH, 'cell': cell, 'evidence': 'COUNTERFACTUAL:zeroed_writes (paired, secondary — never the primary locate)', 'void_reason': None, 'typed': True}
