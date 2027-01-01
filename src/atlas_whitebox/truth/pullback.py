"""truth/pullback.py — `g_T`, THE TRUTH CONSUMER, and the wire into the C107 machinery.

WHY THIS FILE IS SHORT, AND WHY THAT IS THE POINT. The certificate hands back a well-defined PAIR
`(k*, u*)`. So the truth margin is an ordinary pair margin, and its pullback is the ALREADY-CERTIFIED
FM.163 / FM.172 object:

    g_T = 𝖪_qpᵀ J_{N_f}(R_qᵀ)ᵀ (U_{k*} − U_{u*})ᵀ

Nothing here re-derives it. `backends.gpt2_torch.margin_pullback` computes exactly this covector on its
certified matrix-free slice (FM.172 names that function by name), with a MANDATORY margin certificate
against the recon's own logits. The only new thing this drawer contributes is the PAIR — and the pair is
the whole gap: the FM.480 evaluator-coverage apparatus (`typed_transport.response`, built and gated at
H49 cells k–m) has been sitting there since s28 **with a `truth_pullback` argument and nothing to put in
it.** Every prior caller had to supply a *label*'s pullback and call it truth. This is the wire.

    coverage:  ω = 1 − sᵀ R_E⁺ s          (FM.480)  — how much of the truth pullback the bank spans
    proxy:     G(S) = ∅ ⟺ P_S g_T = α P_S g_E, α>0   (FM.482)
    dose:      r_G² = min xᵀMx  s.t.  g_Eᵀx ≥ γ, g_Tᵀx ≤ 0   (FM.483)

THE FM.493 METRIC-TYPE SEAM, DECLARED NOT ASSUMED. FM.493 is explicit: coverage (FM.480) is covariant
only when its matrix is the separate **co-metric K** (`= M⁻¹` when the two geometries are dual), because
it applies the matrix to COVECTORS; the proxy/dose programs (FM.483, FM.485–486) treat `M` as a
**primal** cost on vectors. `response.py` names both parameters `metric` and both ids `metric_id`, and a
matching frame string cannot supply the missing type. So this drawer REFUSES a bare `metric_id`: the
caller declares `metric_type` ∈ {"co_metric", "primal"}, the wrong type for the program RAISES, and the
declared type travels in the record. (`VOID(metric_type_undeclared)` is the typed refusal.)

A READ THROUGHOUT. `margin_pullback` is exact autograd on the from-weights forward — a local
differential of a declared quantity, no hook, no mutated forward. Its own certificate
(`cert_margin_abs` vs the recon's own logit margin) is mandatory and raises past 1e-9.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import numpy as np
from .referent import TruthVoid, is_truth_void
__all__ = ['METRIC_TYPES', 'TruthPullback', 'truth_pullback', 'truth_coverage', 'truth_proxy_dose']
METRIC_TYPES = frozenset({'co_metric', 'primal'})
_COVERAGE_TYPE = 'co_metric'
_DOSE_TYPE = 'primal'

def _require_metric_type(metric_type, required, program):
    if metric_type not in METRIC_TYPES:
        return TruthVoid('metric_type_undeclared', {'given': repr(metric_type), 'allowed': sorted(METRIC_TYPES), 'program': program, 'note': 'FM.493: a bare metric_id carries no primal/co-metric type'})
    if metric_type != required:
        raise ValueError(f'{program}: FM.493 metric-type seam — this program needs a {required!r} matrix, the caller declared {metric_type!r}. Coverage (FM.480) applies M to COVECTORS (the co-metric K = M^-1 when dual); the proxy/dose programs (FM.483) treat M as a PRIMAL cost. Passing the wrong one is silently wrong and no frame string catches it.')
    return None

@dataclass
class TruthPullback:
    """`g_T` on the certified matrix-free slice, with its scope and its mandatory certificate.

    `g_T` is `margin_pullback`'s `c_s`: the margin gradient w.r.t. the TAPPED PRE-ACTIVATIONS, in tap
    order — a COVECTOR of length (number of tapped entries). That is the shape `evaluator_bank_coverage`
    wants for `truth_pullback`, unchanged."""
    g_T: Any
    margin: Any
    cert_margin_abs: Any
    m_truth_tie: Any
    grad_input: Any
    grad_bypass: Any
    margin_fn: Any
    pair: Any
    taps: Any
    layer_from: int
    read_pos: int
    tie_policy: str
    referent_id: str
    source_sha: str
    tokenizer_id: str
    population_id: str
    instance: Any = None
    weights_hash: Any = None
    void: Any = None

def truth_pullback(model, cert, prompt_ids, *, layer_from, taps, insert='block_in', recon_out=None, backend=None, instance=None, weights_hash=None):
    """`g_T` for one certified instance. The pair is `(cert.k_star, cert.u_star)` — nothing else.

    A VOIDed certificate propagates: there is no pair, so there is no pullback (`degenerate_key` /
    `multi_token_key` never silently become a covector of zeros)."""
    from ..backends.gpt2_torch import margin_pullback
    common = dict(taps=taps, layer_from=int(layer_from), read_pos=int(cert.read_pos), tie_policy=cert.tie_policy, referent_id=cert.referent_id, source_sha=cert.source_sha, tokenizer_id=cert.tokenizer_id, population_id=cert.population_id, instance=instance, weights_hash=weights_hash)
    if cert.void is not None:
        v = cert.void
        return TruthPullback(g_T=v, margin=v, cert_margin_abs=v, m_truth_tie=v, grad_input=v, grad_bypass=v, margin_fn=None, pair=v, void=v, **common)
    pos = int(cert.read_pos) % len(prompt_ids)
    r = margin_pullback(model, list(prompt_ids), pos, int(layer_from), taps, pair=(int(cert.k_star), int(cert.u_star)), recon_out=recon_out, backend=backend, insert=insert)
    g_T = np.asarray(r['c_s'], dtype=np.float64)
    return TruthPullback(g_T=g_T, margin=float(r['margin']), cert_margin_abs=float(r['cert_margin_abs']), m_truth_tie=abs(float(r['margin']) - float(cert.M_truth)), grad_input=np.asarray(r['grad_input'], np.float64), grad_bypass=np.asarray(r['grad_bypass'], np.float64), margin_fn=r['margin_fn'], pair=(int(cert.k_star), int(cert.u_star)), void=None, **common)

def truth_coverage(g_T, evaluator_pullbacks, *, evaluator_ids, weights=None, co_metric=None, metric_type=_COVERAGE_TYPE, metric_id='identity', source_frame_id='tap_space', truth_id=None, rtol=1e-09, atol=1e-12):
    """FM.480's evaluator coverage `ω = 1 − sᵀ R_E⁺ s`, with `g_T` as the TRUTH pullback.

    This is the join the C107 apparatus was built for and never had. `ω = 0` ⟺ the bank spans the truth
    direction; `ω = 1` ⟺ the bank is orthogonal to it under the declared co-metric — for the first time
    with a truth that a deterministic referent authored independently of the model.

    The matrix is the **co-metric** (FM.493). `metric_type` is REQUIRED to say so; a bare `metric_id`
    string is refused. Nothing here is re-derived: `typed_transport.response.evaluator_bank_coverage`
    does the arithmetic and raises on its own identity/PSD bars."""
    from ..typed_transport.response import evaluator_bank_coverage
    if is_truth_void(g_T):
        return dict(omega=g_T, disposition='VOID', void_reason=g_T.reason, void=g_T)
    bad = _require_metric_type(metric_type, _COVERAGE_TYPE, 'truth_coverage (FM.480)')
    if bad is not None:
        return dict(omega=bad, disposition='VOID', void_reason=bad.reason, void=bad)
    G = np.atleast_2d(np.asarray(evaluator_pullbacks, dtype=np.float64))
    gT = np.asarray(g_T, dtype=np.float64).ravel()
    w = np.ones(G.shape[0], np.float64) if weights is None else np.asarray(weights, np.float64).ravel()
    if float(np.linalg.norm(gT)) == 0.0:
        v = TruthVoid('zero_truth_pullback', {'D': int(gT.size)})
        return dict(omega=v, disposition='VOID', void_reason=v.reason, void=v)
    out = evaluator_bank_coverage(G, gT, w, evaluator_ids=tuple(evaluator_ids), truth_id=truth_id or 'g_T', source_frame_id=source_frame_id, metric_id=f'{metric_type}:{metric_id}:D={gT.size}', metric=co_metric, rtol=rtol, atol=atol)
    out['metric_type'] = metric_type
    out['void'] = None
    return out

def truth_proxy_dose(g_T, g_E, subspace_basis, *, gamma=1.0, primal_metric=None, metric_type=_DOSE_TYPE, metric_id='identity', source_frame_id='tap_space', rtol=1e-09, atol=1e-12):
    """FM.482's full-subspace proxy theorem + FM.483's minimum metric dose, with `g_T` as truth.

    The matrix here is the **PRIMAL** metric (FM.493) — the opposite type from `truth_coverage`, on the
    same `g_T`. That the two programs need different types on the same covector is exactly the seam;
    declaring it is the whole discipline."""
    from ..typed_transport.response import linear_proxy_certificate
    if is_truth_void(g_T):
        return dict(disposition='VOID', void_reason=g_T.reason, void=g_T)
    bad = _require_metric_type(metric_type, _DOSE_TYPE, 'truth_proxy_dose (FM.482/FM.483)')
    if bad is not None:
        return dict(disposition='VOID', void_reason=bad.reason, void=bad)
    gT = np.asarray(g_T, np.float64).ravel()
    gE = np.asarray(g_E, np.float64).ravel()
    out = linear_proxy_certificate(gE, gT, np.asarray(subspace_basis, np.float64), gamma=float(gamma), source_frame_id=source_frame_id, metric_id=f'{metric_type}:{metric_id}:D={gT.size}', metric=primal_metric, rtol=rtol, atol=atol)
    out['metric_type'] = metric_type
    out['void'] = None
    return out
