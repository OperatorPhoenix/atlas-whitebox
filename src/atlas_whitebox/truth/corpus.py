"""truth/corpus.py — RUNG 2: the held-out empirical conditional. The `Γ_opt` debt, closed.

THE STANDING DEBT, VERBATIM: *"the Genesis value has a transition matrix; natural text has no
corresponding declared transition object."*

**It does.** The held-out empirical conditional is DECLARED, EXTERNAL to the model, and EXACTLY
computable:

    P_emp(y | x) = C_xy / n_x                                            (FM.247)

It simply is not the *generative* law — and FM §23.6 never asked for the generative law. It licenses
*"the truth distribution **or a declared reference consumer**."* The debt was a category error: the
requirement was read as "the true stochastic process of English", which no one has; the actual
requirement is "an exactly evaluable reference external to the model", which anyone can build in one
pass over a held-out corpus.

WHAT MAKES IT A CERTIFICATE AND NOT A HOPE. The variational floor is an IDENTITY, already proved
(FM.247–FM.249):

    L(θ) − L_*  =  Σ_{x : n_x > 0} (n_x / N) · KL( P_emp,x ‖ p_x(θ) )  ≥ 0

This is **exact on the realized array** — a residual → 0 verification, not a fit. `variational_gap`
returns the identity's own closure residual (`r_identity`); a nonzero `r_identity` is a bug in this
reader, never a finding about the data.

THE SCOPE RIDER, STATED NOT BURIED. The finite-sample gap between `P_emp` and any generative law is
real and it is a SCOPE rider, not a defect: the reference is external to the model either way, which is
the entire requirement. Unobserved context rows contribute neither loss nor gradient (FM.248's own
statement) — they are TYPED (`unobserved_context`), never imputed, never epsilon-smoothed.

The counting/floor arithmetic is `ledger.train`'s (`counts_from_corpus` / `mle_floor` / `corpus_nll` —
the FM.247–FM.249 machinery, lifted at s36). It is IMPORTED, not recopied.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import numpy as np
from ..ledger.train import counts_from_corpus, mle_floor, corpus_nll
from .referent import TruthVoid
__all__ = ['EmpiricalConditional', 'VariationalGap', 'empirical_conditional', 'variational_floor', 'variational_gap']

@dataclass
class EmpiricalConditional:
    """The DECLARED external reference at the bigram context grain. `observed` is the mask of context
    rows with `n_x > 0`; the unobserved rows are TYPED, not imputed (FM.248)."""
    P_emp: Any
    C: Any
    n_x: Any
    N: Any
    V: int
    observed: Any
    n_observed: int
    n_unobserved: int
    corpus_id: str
    context_grain: str = 'bigram'
    void: Any = None

def empirical_conditional(corpus, V, *, corpus_id='?'):
    """`P_emp(y|x) = C_xy / n_x` over a declared held-out corpus (FM.247). Exact on the realized array."""
    corpus = np.asarray(corpus, dtype=np.int64)
    if corpus.size == 0 or corpus.ndim != 2 or corpus.shape[1] < 2:
        v = TruthVoid('empty_corpus', {'shape': tuple(corpus.shape), 'corpus_id': corpus_id})
        return EmpiricalConditional(P_emp=v, C=v, n_x=v, N=v, V=int(V), observed=v, n_observed=0, n_unobserved=0, corpus_id=corpus_id, void=v)
    C, _, _ = counts_from_corpus(corpus, int(V))
    n_x = C.sum(axis=1)
    N = float(C.sum())
    if N <= 0.0:
        v = TruthVoid('empty_corpus', {'N': N, 'corpus_id': corpus_id})
        return EmpiricalConditional(P_emp=v, C=v, n_x=v, N=v, V=int(V), observed=v, n_observed=0, n_unobserved=0, corpus_id=corpus_id, void=v)
    P_emp = np.divide(C, n_x[:, None], out=np.zeros_like(C), where=n_x[:, None] > 0)
    obs = n_x > 0
    return EmpiricalConditional(P_emp=P_emp, C=C, n_x=n_x, N=N, V=int(V), observed=obs, n_observed=int(obs.sum()), n_unobserved=int((~obs).sum()), corpus_id=corpus_id, void=None)

def variational_floor(corpus, V, *, corpus_id='?'):
    """`L_*` — the entropy floor of FM.248, the minimum achievable corpus NLL. `ledger.train.mle_floor`."""
    ec = empirical_conditional(corpus, V, corpus_id=corpus_id)
    if ec.void is not None:
        return ec.void
    return float(mle_floor(ec.C))

@dataclass
class VariationalGap:
    """FM.249's identity, evaluated. `r_identity` IS the verification (residual → 0)."""
    L: Any
    L_star: Any
    gap: Any
    kl_sum: Any
    r_identity: Any
    per_context_kl: Any
    n_observed: int
    n_unobserved: int
    corpus_id: str
    reference_id: str
    context_grain: str = 'bigram'
    void: Any = None

def variational_gap(logprobs, corpus, V, *, corpus_id='?', reference_id='P_emp:held_out'):
    """The FM.249 certificate for ANY next-token law `p(·|x)` supplied as a `(V, V)` LOG-probability
    table (a toy's logit table, or a real model's per-context log-softmax rows — the identity does not
    care which produced them).

    Returns the gap, the KL sum, and `r_identity = |gap − kl_sum|`. Unobserved contexts contribute
    NOTHING and are counted, never imputed."""
    ec = empirical_conditional(corpus, V, corpus_id=corpus_id)
    if ec.void is not None:
        v = ec.void
        return VariationalGap(L=v, L_star=v, gap=v, kl_sum=v, r_identity=v, per_context_kl=v, n_observed=0, n_unobserved=0, corpus_id=corpus_id, reference_id=reference_id, void=v)
    lp = np.asarray(logprobs, dtype=np.float64)
    if lp.shape != (int(V), int(V)):
        raise ValueError(f'variational_gap: logprobs must be ({V}, {V}); got {lp.shape}')
    C, n_x, N, P = (ec.C, ec.n_x, ec.N, ec.P_emp)
    L = float(-(C * lp).sum() / N)
    L_star = float(mle_floor(C))
    obs = n_x > 0
    with np.errstate(divide='ignore', invalid='ignore'):
        log_P = np.where(P > 0, np.log(P, where=P > 0), 0.0)
    kl_rows = np.where(P > 0, P * (log_P - lp), 0.0).sum(axis=1)
    kl_rows = np.where(obs, kl_rows, 0.0)
    weights = np.where(obs, n_x / N, 0.0)
    kl_sum = float((weights * kl_rows).sum())
    return VariationalGap(L=L, L_star=L_star, gap=float(L - L_star), kl_sum=kl_sum, r_identity=abs(float(L - L_star) - kl_sum), per_context_kl=kl_rows, n_observed=ec.n_observed, n_unobserved=ec.n_unobserved, corpus_id=corpus_id, reference_id=reference_id, void=None)

def logprobs_from_logits(W):
    """Row-wise log-softmax of a `(V, V)` logit table, log-sum-exp stabilized (the `corpus_nll` form)."""
    W = np.asarray(W, np.float64)
    z = W - W.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))
__all__.append('logprobs_from_logits')
__all__.append('corpus_nll')
