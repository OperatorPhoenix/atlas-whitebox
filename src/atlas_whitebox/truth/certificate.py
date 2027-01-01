"""truth/certificate.py — the EXACT next-token certificate against a pinned deterministic referent.

THE FORCED SIMPLIFICATION (this is a derivation, not a hope). FM.300 gives three accuracies and warns
they "coincide only under additional conditions":

    A_key    = Σ_c π_c 1[ŷ(c) = argmax_v P_cv]
    A_sample = Σ_c π_c P_{c, ŷ(c)}
    A_Bayes  = Σ_c π_c max_v P_cv

That warning exists because FM's sources are STOCHASTIC. On a DETERMINISTIC referent the truth
distribution is a point mass on the key set, so `max_v P_cv = 1`, `P_{c,ŷ(c)} = 1[ŷ(c) ∈ K_c]`, and
**all three collapse to one number.** The truth-distribution-completeness ambiguity that produced the
standing A1 debt is *created by stochastic sources and destroyed by deterministic ones.* That is why
this rung is free.

THE CERTIFICATE. For instance `i` with admissible key set `K_i` and the raw logit row `ℓ` at the
declared read position:

    k* = argmax_{k ∈ K_i} ℓ_k
    u* = argmax_{u ∉ K_i} ℓ_u
    M_truth(i) = ℓ_{k*} − ℓ_{u*}

Against the point-mass truth, FM.373–FM.375 specialise EXACTLY: `H_t = 0`, so

    D = CE = −log q(k*),      D_unif = log|V| − H̄ = log|V|,      skill = 1 − D̄ / log|V|

THE TIE IS OWNED, NOT ASSUMED (FM.100/FM.101). NumPy's `argmax` returns the FIRST maximum, which on a
1-D logit row is the LOWEST vocabulary index; token j owns the half-open cell FM.101. So an exact
`M_truth == 0` is not "undecided" — the greedy winner is `min(k*, u*)`, and `correct` says so. The tie
policy string travels in the record; it is never inferred by a reader downstream.

NO EPSILONS, NO VACUOUS PASSES. `|K| = 0` or `|K| = |V|` returns `VOID(degenerate_key)`. This is
FM.731's trap, made structural: `predictive_check` computes `max` over the UNCLAIMED set, so claiming
the entire vocabulary gives `max ∅ = −∞` and hence a **vacuous +∞ pass**. A reader that reports `+inf`
there is reporting that it has measured nothing. This one refuses.

NO MUTATION. `certify_instance` calls `backend.recon` — a from-weights re-derivation. It installs no
hook and writes no parameter. The record carries `weights_hash` so that is checkable, not promised
(gate cell 12).
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Any
import numpy as np
from .referent import TruthVoid, is_truth_void, admit, population_id
__all__ = ['TIE_POLICY', 'TruthCertificate', 'truth_certificate', 'certify_instance', 'certify_population', 'PopulationScore']
TIE_POLICY = 'numpy_min_argmax:FM.100/FM.101 (first maximum == lowest vocab index; token j owns G_j)'

def _min_argmax(values, index):
    """argmax over a SUBSET of the vocabulary under FM.100's rule: the winner is the lowest VOCAB index
    among the subset's maxima. `index` must be ascending — then np.argmax's first-occurrence semantics
    IS the min-vocab-index rule, exactly (no reimplementation, no drift)."""
    j = int(np.argmax(values))
    return int(index[j])

@dataclass
class TruthCertificate:
    """The exact certificate for ONE instance. Every field is a value or a `TruthVoid`; a VOIDed record
    leaks NO number (every score field carries the same void).

    SCOPE RIDES WITH THE RESULT: `referent_id`, `source_sha`, `tokenizer_id`, `read_pos`, `tie_policy`,
    `population_id`, `V`, and (when a model was read) `weights_hash`."""
    M_truth: Any
    correct: Any
    D: Any
    CE: Any
    H_t: Any
    skill: Any
    k_star: Any
    u_star: Any
    tie: Any
    K: Any
    n_key: Any
    V: int
    tie_policy: str
    referent_id: str
    source_sha: str
    tokenizer_id: str
    read_pos: int
    population_id: str
    instance: Any = None
    answer: Any = None
    weights_hash: Any = None
    void: Any = None

def _voided(v, *, V, referent_id, source_sha, tokenizer_id, read_pos, pop_id, instance=None, answer=None, weights_hash=None, K=None):
    return TruthCertificate(M_truth=v, correct=v, D=v, CE=v, H_t=v, skill=v, k_star=v, u_star=v, tie=v, K=K if K is not None else v, n_key=len(K) if K is not None else v, V=int(V), tie_policy=TIE_POLICY, referent_id=referent_id, source_sha=source_sha, tokenizer_id=tokenizer_id, read_pos=int(read_pos), population_id=pop_id, instance=instance, answer=answer, weights_hash=weights_hash, void=v)

def truth_certificate(logits, key, *, referent_id, source_sha, tokenizer_id, read_pos, population_id='?', instance=None, answer=None, weights_hash=None):
    """THE EXACT CERTIFICATE on one raw logit row `logits` (shape (V,)) against key set `key`.

    Pure arithmetic — no model, no forward. `key` is a `frozenset[int]` of TOKEN IDS (or a `TruthVoid`
    from the admission rule, which is propagated verbatim).

    VOIDs, typed: a propagated admission void; a non-finite logit row; `|K| = 0` or `|K| = |V|`
    (FM.731's vacuous-claim trap — see the module docstring)."""
    ell = np.asarray(logits, dtype=np.float64).ravel()
    V = int(ell.size)
    scope = dict(V=V, referent_id=referent_id, source_sha=source_sha, tokenizer_id=tokenizer_id, read_pos=int(read_pos), pop_id=population_id, instance=instance, answer=answer, weights_hash=weights_hash)
    if is_truth_void(key):
        return _voided(key, **scope)
    K = frozenset((int(k) for k in key))
    if not np.all(np.isfinite(ell)):
        return _voided(TruthVoid('non_finite_logits', {'V': V, 'referent': referent_id}), K=K, **scope)
    if len(K) == 0 or len(K) == V:
        return _voided(TruthVoid('degenerate_key', {'n_key': len(K), 'V': V, 'referent': referent_id, 'note': '|K| == |V|: the unclaimed set is EMPTY, so max over it is -inf and the margin is a VACUOUS +inf pass (FM.731)' if len(K) == V else '|K| == 0: there is no k*'}), K=K, **scope)
    if any((k < 0 or k >= V for k in K)):
        return _voided(TruthVoid('degenerate_key', {'n_key': len(K), 'V': V, 'referent': referent_id, 'note': 'a key id lies outside [0, V)'}), K=K, **scope)
    ks = np.array(sorted(K), dtype=np.int64)
    us = np.array(sorted(set(range(V)) - K), dtype=np.int64)
    k_star = _min_argmax(ell[ks], ks)
    u_star = _min_argmax(ell[us], us)
    M = float(ell[k_star] - ell[u_star])
    tie = bool(M == 0.0)
    correct = int(M > 0.0 or (tie and k_star < u_star))
    mx = float(np.max(ell))
    lse = mx + math.log(float(np.sum(np.exp(ell - mx))))
    CE = float(lse - ell[k_star])
    H_t = 0.0
    D = float(CE - H_t)
    D_unif = math.log(V)
    skill = float(1.0 - D / D_unif)
    return TruthCertificate(M_truth=M, correct=correct, D=D, CE=CE, H_t=H_t, skill=skill, k_star=k_star, u_star=u_star, tie=tie, K=K, n_key=len(K), V=V, tie_policy=TIE_POLICY, referent_id=referent_id, source_sha=source_sha, tokenizer_id=tokenizer_id, read_pos=int(read_pos), population_id=population_id, instance=instance, answer=answer, weights_hash=weights_hash, void=None)

def certify_instance(model, ref, instance, tok, *, backend=None, pop_id='?', recon_out=None, weights_hash=None):
    """Admit the instance, RECOMPUTE the logits from the weights, and certify.

    A READ, start to finish: `backend.recon` is the from-weights re-derivation. No hook is installed and
    no parameter is written (gate cell 12 asserts the weights hash across this path)."""
    if backend is None:
        from ..backends.gpt2 import GPT2Backend
        backend = GPT2Backend()
    a = admit(ref, instance, tok)
    scope = dict(referent_id=ref.id, source_sha=ref.source_sha, tokenizer_id=tok.id, read_pos=ref.read_pos, population_id=pop_id, instance=instance, answer=a.answer, weights_hash=weights_hash)
    if not a.admitted:
        v = a.key if is_truth_void(a.key) else a.prompt_ids
        return _voided(v, V=int(getattr(tok, 'vocab_size', 0)), pop_id=pop_id, referent_id=ref.id, source_sha=ref.source_sha, tokenizer_id=tok.id, read_pos=ref.read_pos, instance=instance, answer=a.answer, weights_hash=weights_hash)
    out = recon_out if recon_out is not None else backend.recon(model, a.prompt_ids)
    logits = np.asarray(out[0])[ref.read_pos]
    return truth_certificate(logits, a.key, **scope)

@dataclass
class PopulationScore:
    """The population-level score. On a DETERMINISTIC referent the three FM.300 accuracies COLLAPSE, so
    `A_key == A_sample == A_Bayes_normalized` and the collapse residual is REPORTED (`fm300_collapse`),
    not assumed. `n_rejected` is never folded into a denominator: the admitted population is the scope,
    and the rejected set rides beside it."""
    A: Any
    A_key: Any
    A_sample: Any
    A_Bayes: Any
    fm300_collapse: Any
    D_bar: Any
    skill: Any
    n_admitted: int
    n_rejected: int
    reject_reasons: dict
    certificates: list
    referent_id: str
    source_sha: str
    tokenizer_id: str
    read_pos: int
    tie_policy: str
    population_id: str
    weights_hash: Any = None
    void: Any = None

def certify_population(model, ref, tok, *, seed=0, n=32, backend=None, weights_hash=None):
    """Certify a whole DECLARED instance population. Rejected instances are typed and EXCLUDED from the
    denominator — with their reasons returned beside the score, because an accuracy whose rejected set
    is hidden is an accuracy conditioned on the tokenizer's geometry."""
    if backend is None:
        from ..backends.gpt2 import GPT2Backend
        backend = GPT2Backend()
    pop = list(ref.domain(seed, n))
    pid = population_id(ref, seed, n)
    base = dict(referent_id=ref.id, source_sha=ref.source_sha, tokenizer_id=tok.id, read_pos=ref.read_pos, tie_policy=TIE_POLICY, population_id=pid, weights_hash=weights_hash)
    if not pop:
        v = TruthVoid('empty_population', {'referent': ref.id})
        return PopulationScore(A=v, A_key=v, A_sample=v, A_Bayes=v, fm300_collapse=v, D_bar=v, skill=v, n_admitted=0, n_rejected=0, reject_reasons={}, certificates=[], void=v, **base)
    certs = [certify_instance(model, ref, x, tok, backend=backend, pop_id=pid, weights_hash=weights_hash) for x in pop]
    live = [c for c in certs if c.void is None]
    dead = [c for c in certs if c.void is not None]
    reasons = {}
    for c in dead:
        reasons[c.void.reason] = reasons.get(c.void.reason, 0) + 1
    if not live:
        v = TruthVoid('empty_population', {'referent': ref.id, 'note': 'every instance was REJECTED by the admission rule', 'reject_reasons': reasons})
        return PopulationScore(A=v, A_key=v, A_sample=v, A_Bayes=v, fm300_collapse=v, D_bar=v, skill=v, n_admitted=0, n_rejected=len(dead), reject_reasons=reasons, certificates=certs, void=v, **base)
    m = len(live)
    A_key = sum((c.correct for c in live)) / m
    A_sample = sum((float(c.correct) for c in live)) / m
    A_Bayes = 1.0
    D_bar = sum((c.D for c in live)) / m
    V = live[0].V
    return PopulationScore(A=A_key, A_key=A_key, A_sample=A_sample, A_Bayes=A_Bayes, fm300_collapse=abs(A_key - A_sample), D_bar=D_bar, skill=1.0 - D_bar / math.log(V), n_admitted=m, n_rejected=len(dead), reject_reasons=reasons, certificates=certs, void=None, **base)
