"""class_margin.py -- THE CLASS MARGIN: a decision between two declared classes of output tokens, read exactly at the
logits (A15, 2026-11-17, lane LLAMA15; gated by `--llama-family-check`, `_check_llama_family.py`).

The owned readers take one target and one foil (`readers._readout`); a decision over a CLASS of tokens has none. With a
label for every token id and two declared classes P and N:

    M = max_{v in P} z_v  -  max_{c in N} z_c        the SELECTOR (v*, c*) = the two argmaxes

M > 0 means some member of P leads every member of N. Logits are compared, not probabilities: M is invariant to the
softmax's normalization. The CLASS DECISION is the label of the overall argmax (which may be neither P nor N). Ties
inside a class are resolved to the lowest token id (numpy's argmax) and COUNTED, never hidden. At the selector the
margin is the exact single-direction margin along U[v*] - U[c*], so the fan of `backends.fan_through_norm` decomposes
it (the selector is part of the object: a different selector is a different margin).
"""
from __future__ import annotations
import numpy as np

class ClassMarginRefusal(ValueError):
    """TYPED REFUSAL: an empty or identical class, a label vector of the wrong length, a non-finite logit."""

def class_margin(z, labels, pos, neg) -> dict:
    """z: logits [V] or [K, V]; labels: one hashable label per token id [V]; pos, neg: the two declared classes.
    Returns {"M", "v_star", "c_star", "top", "decision", "v_ties", "c_ties"} (scalars for one row, arrays for K)."""
    raw_z = np.asarray(z)
    if raw_z.dtype == np.bool_:
        raise ClassMarginRefusal('boolean logits rejected')
    z = np.asarray(raw_z, np.float64)
    one = z.ndim == 1
    Z = z[None, :] if one else z
    if Z.ndim != 2:
        raise ClassMarginRefusal(f'logits of shape {z.shape}')
    lab = np.asarray(labels)
    if lab.ndim != 1 or lab.shape[0] != Z.shape[1]:
        raise ClassMarginRefusal(f'{lab.shape} labels for a vocabulary of {Z.shape[1]}')
    if pos == neg:
        raise ClassMarginRefusal(f'the two classes are the same label {pos!r}')
    if not np.isfinite(Z).all():
        raise ClassMarginRefusal('a non-finite logit')
    P = np.flatnonzero(lab == pos)
    N = np.flatnonzero(lab == neg)
    if P.size == 0 or N.size == 0:
        raise ClassMarginRefusal(f'class {pos!r} has {P.size} tokens, class {neg!r} has {N.size}')
    zP, zN = (Z[:, P], Z[:, N])
    v = P[np.argmax(zP, axis=1)]
    c = N[np.argmax(zN, axis=1)]
    rows = np.arange(Z.shape[0])
    M = Z[rows, v] - Z[rows, c]
    top = np.argmax(Z, axis=1)
    out = {'M': M, 'v_star': v, 'c_star': c, 'top': top, 'decision': lab[top], 'v_ties': (zP == zP.max(1, keepdims=True)).sum(1) - 1, 'c_ties': (zN == zN.max(1, keepdims=True)).sum(1) - 1}
    if one:
        out = {k: val[0].item() if hasattr(val[0], 'item') else val[0] for k, val in out.items()}
    return out
