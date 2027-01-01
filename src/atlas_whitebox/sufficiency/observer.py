"""Final-observer compression of an additive source bank.

This module implements the algebraic part of the WHest observer-compiler scout.  It does not know
about a contest dataset, a model, a backend, or a target.  Its input is an already-read signature
matrix ``S`` whose columns are tagged source atoms and whose rows are declared observer channels.

For a source bank with unit coefficients the observer sees ``y = S @ 1``.  ``qr_local`` selects a
deterministic source-column basis, optionally fills the remaining budget with locally important
atoms, and changes only the retained scalar coefficients so that ``B @ alpha`` reconstructs ``y``.
The returned residuals are the read.  The caller owns every threshold and every endpoint claim.

The WHest K3 adapter is :func:`k3_direct_mean_signature`.  Given transported CP factors, it returns
the exact official one-insertion mean term per source,

    S[j, r] = wick_31[j] * A[j,r] * B[j,r] * C[j,r] / 6.

No SVD basis is treated as an identity, and no dense mixing of CP factors is performed: applying a
compilation retains source columns and scales one factor leg.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Mapping, Sequence
import numpy as np
__all__ = ['OBSERVER_COMPILER_SCHEMA_VERSION', 'ObserverCompilerVoid', 'ObserverCompilation', 'k3_direct_mean_signature', 'k3_suffix_transports', 'compile_observer_subset', 'apply_k3_compilation']
OBSERVER_COMPILER_SCHEMA_VERSION = 1
_OBSERVER_VOID_REASONS = frozenset({'invalid_signature_shape', 'empty_signature', 'non_finite_signature', 'zero_signature', 'source_count_mismatch', 'duplicate_source_id', 'invalid_local_importance', 'invalid_max_rank', 'unsupported_policy', 'zero_observer_target'})

@dataclass(frozen=True)
class ObserverCompilerVoid:
    """Typed refusal for an observer-bank input on which no numerical read is meaningful."""
    reason: str
    detail: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.reason not in _OBSERVER_VOID_REASONS:
            raise ValueError(f'ObserverCompilerVoid: unknown reason {self.reason!r} (the vocabulary is the contract)')

    def __bool__(self) -> bool:
        return False

    def __repr__(self) -> str:
        if not self.detail:
            return f'OBSERVER_VOID({self.reason})'
        bits = ', '.join((f'{key}={value!r}' for key, value in sorted(self.detail.items())))
        return f'OBSERVER_VOID({self.reason}; {bits})'
    __str__ = __repr__

    def _no_arith(self, *_args, **_kwargs):
        raise TypeError(f'arithmetic on {self!r}: this quantity has no value')
    __add__ = __radd__ = __sub__ = __rsub__ = _no_arith
    __mul__ = __rmul__ = __truediv__ = __rtruediv__ = __float__ = _no_arith

    def as_dict(self) -> dict[str, Any]:
        return {'__observer_void__': self.reason, 'detail': _json_native(self.detail)}

@dataclass(frozen=True)
class ObserverCompilation:
    """One source-subset compilation and its unthresholded residuals.

    ``signature`` is never stored in the record.  ``target`` and ``reconstruction`` are retained so
    a caller can independently replay the residual before applying any policy bar.
    """
    schema_version: int
    policy: str
    max_rank: int
    rcond: float
    source_count: int
    observer_count: int
    source_ids: tuple[str, ...]
    selected_indices: tuple[int, ...]
    selected_source_ids: tuple[str, ...]
    coefficients: object
    target: object
    reconstruction: object
    absolute_linf_residual: object
    relative_l2_residual: object
    signature_rank: object
    selected_rank: int
    condition_estimate: object
    max_abs_coefficient: object
    normalized_coefficient_l2: object
    total_variation_inflation: object
    signature_digest: object
    record_digest: object
    void: object = None

    def as_dict(self) -> dict[str, Any]:
        return _record_payload(self, include_digest=True)

def _json_native(value: Any) -> Any:
    if isinstance(value, ObserverCompilerVoid):
        return value.as_dict()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _json_native(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_native(item) for item in value]
    return value

def _record_payload(record: ObserverCompilation, *, include_digest: bool) -> dict[str, Any]:
    payload = {'schema_version': int(record.schema_version), 'policy': record.policy, 'max_rank': int(record.max_rank), 'rcond': float(record.rcond), 'source_count': int(record.source_count), 'observer_count': int(record.observer_count), 'source_ids': _json_native(record.source_ids), 'selected_indices': _json_native(record.selected_indices), 'selected_source_ids': _json_native(record.selected_source_ids), 'coefficients': _json_native(record.coefficients), 'target': _json_native(record.target), 'reconstruction': _json_native(record.reconstruction), 'absolute_linf_residual': _json_native(record.absolute_linf_residual), 'relative_l2_residual': _json_native(record.relative_l2_residual), 'signature_rank': _json_native(record.signature_rank), 'selected_rank': int(record.selected_rank), 'condition_estimate': _json_native(record.condition_estimate), 'max_abs_coefficient': _json_native(record.max_abs_coefficient), 'normalized_coefficient_l2': _json_native(record.normalized_coefficient_l2), 'total_variation_inflation': _json_native(record.total_variation_inflation), 'signature_digest': _json_native(record.signature_digest), 'void': _json_native(record.void)}
    if include_digest:
        payload['record_digest'] = _json_native(record.record_digest)
    return payload

def _digest_payload(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(_json_native(payload), sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()

def _signature_digest(signature: np.ndarray, source_ids: Sequence[str]) -> str:
    a = np.ascontiguousarray(signature)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode('ascii'))
    h.update(b'|')
    h.update(json.dumps(list(a.shape), separators=(',', ':')).encode('ascii'))
    h.update(b'|')
    h.update(a.tobytes(order='C'))
    h.update(b'|')
    h.update(json.dumps(list(source_ids), ensure_ascii=False, separators=(',', ':')).encode('utf-8'))
    return h.hexdigest()

def _void_record(reason: str, detail: Mapping[str, Any], *, policy: str, max_rank: int, rcond: float, source_ids: Sequence[str]=(), observer_count: int=0, signature_digest: object=None) -> ObserverCompilation:
    void = ObserverCompilerVoid(reason, dict(detail))
    record = ObserverCompilation(schema_version=OBSERVER_COMPILER_SCHEMA_VERSION, policy=str(policy), max_rank=int(max_rank), rcond=float(rcond), source_count=len(tuple(source_ids)), observer_count=int(observer_count), source_ids=tuple((str(item) for item in source_ids)), selected_indices=(), selected_source_ids=(), coefficients=void, target=void, reconstruction=void, absolute_linf_residual=void, relative_l2_residual=void, signature_rank=void, selected_rank=0, condition_estimate=void, max_abs_coefficient=void, normalized_coefficient_l2=void, total_variation_inflation=void, signature_digest=signature_digest if signature_digest is not None else void, record_digest=None, void=void)
    digest = _digest_payload(_record_payload(record, include_digest=False))
    return ObserverCompilation(**{**record.__dict__, 'record_digest': digest})

def k3_direct_mean_signature(A, B, C, wick_31) -> np.ndarray:
    """Return the exact per-source K3 contribution to the official one-dimensional mean read.

    Factors have shape ``(n_observers, n_sources)`` and ``wick_31`` has shape ``(n_observers,)``.
    The returned signature has the same orientation as the factors: observers by sources.
    Shape errors raise because they are caller/programmer errors; non-finite inputs are retained so
    :func:`compile_observer_subset` can issue a typed refusal.
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    w = np.asarray(wick_31, dtype=np.float64).reshape(-1)
    if A.ndim != 2 or B.shape != A.shape or C.shape != A.shape:
        raise ValueError(f'K3 factors must share a two-dimensional shape; got {A.shape}, {B.shape}, {C.shape}')
    if w.shape != (A.shape[0],):
        raise ValueError(f'wick_31 must have shape {(A.shape[0],)}, got {w.shape}')
    return w[:, None] * (A * B * C) / 6.0

def k3_suffix_transports(weights, duties) -> tuple[np.ndarray, ...]:
    """Compile post-activation-to-final-preactivation K3 suffix maps.

    ``weights[t]`` uses the KPROP ``(out,in)`` convention. ``duties[t]`` is the inherited-K3
    row multiplier applied by nonlinear layer ``t``.  The returned tuple has length ``L-1``;
    element ``s`` maps factors born after layer ``s`` to the final preactivation.  A source born at
    the final ReLU has no downstream reader and therefore has no suffix entry.
    """
    W = tuple((np.asarray(item, dtype=np.float64) for item in weights))
    D = tuple((np.asarray(item, dtype=np.float64).reshape(-1) for item in duties))
    if len(W) != len(D):
        raise ValueError(f'weights/duties length mismatch: {len(W)} vs {len(D)}')
    if len(W) < 2:
        return ()
    n = W[0].shape[0]
    if any((item.shape != (n, n) for item in W)):
        raise ValueError('every KPROP weight must share square shape (n,n)')
    if any((item.shape != (n,) for item in D)):
        raise ValueError('every duty vector must share shape (n,)')
    suffix = [None] * (len(W) - 1)
    suffix[-1] = W[-1].copy()
    for s in range(len(W) - 3, -1, -1):
        suffix[s] = suffix[s + 1] @ (D[s + 1][:, None] * W[s + 1])
    return tuple(suffix)

def _stable_order(values: np.ndarray) -> np.ndarray:
    """Descending value, then ascending original index."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    return np.lexsort((np.arange(values.size, dtype=np.int64), -values))

def _pivoted_mgs(signature: np.ndarray, target_rank: int, rcond: float) -> tuple[int, ...]:
    """Deterministic column-pivoted modified Gram-Schmidt.

    This is a source selector, not an identity read.  Recomputing residual column norms at every
    step is deliberate: it makes the pivot order deterministic and avoids the negative downdates of
    approximate QR norm tracking.
    """
    S = np.asarray(signature, dtype=np.float64)
    residual = S.copy()
    selected: list[int] = []
    basis: list[np.ndarray] = []
    available = np.ones(S.shape[1], dtype=bool)
    first_norm = None
    for _ in range(int(target_rank)):
        norms = np.sum(residual * residual, axis=0)
        norms[~available] = -np.inf
        pivot = int(np.argmax(norms))
        pivot_norm = float(np.sqrt(max(norms[pivot], 0.0)))
        if first_norm is None:
            first_norm = pivot_norm
        if first_norm == 0.0 or pivot_norm <= float(rcond) * first_norm:
            break
        q = residual[:, pivot] / pivot_norm
        if selected:
            Q = np.column_stack(basis)
            q = q - Q @ (Q.T @ q)
            nq = float(np.linalg.norm(q))
            if nq <= float(rcond) * first_norm:
                available[pivot] = False
                continue
            q = q / nq
        selected.append(pivot)
        basis.append(q)
        residual = residual - np.outer(q, q @ residual)
        available[pivot] = False
    return tuple(selected)

def compile_observer_subset(signature, source_ids: Sequence[str], max_rank: int, *, policy: str='qr_local', local_importance=None, rcond: float=1e-12) -> ObserverCompilation:
    """Compile an additive source bank into a retained subset.

    Policies:

    ``local``
        Retain the largest caller-supplied local-importance values with coefficient one.
    ``impact``
        Retain the largest observer-signature column norms with coefficient one.
    ``qr_local``
        Select a pivoted source basis, fill any remaining capacity by local importance (or observer
        impact when no local importance is supplied), then solve for the coefficient vector nearest
        all-ones that reconstructs the full observer target.

    The function returns residuals, never a pass/fail verdict.  ``rcond`` is a declared numerical
    rank convention, not an epsilon substituted into a denominator.
    """
    policy = str(policy)
    try:
        max_rank = int(max_rank)
        rcond = float(rcond)
    except Exception:
        return _void_record('invalid_max_rank', {'max_rank': repr(max_rank)}, policy=policy, max_rank=0, rcond=1e-12)
    S = np.asarray(signature)
    if S.ndim != 2:
        return _void_record('invalid_signature_shape', {'shape': tuple(S.shape)}, policy=policy, max_rank=max_rank, rcond=rcond)
    n_obs, n_sources = S.shape
    ids = tuple((str(item) for item in source_ids))
    if n_obs == 0 or n_sources == 0:
        return _void_record('empty_signature', {'shape': tuple(S.shape)}, policy=policy, max_rank=max_rank, rcond=rcond, source_ids=ids, observer_count=n_obs)
    if len(ids) != n_sources:
        return _void_record('source_count_mismatch', {'source_ids': len(ids), 'signature_sources': n_sources}, policy=policy, max_rank=max_rank, rcond=rcond, source_ids=ids, observer_count=n_obs)
    if len(set(ids)) != len(ids):
        return _void_record('duplicate_source_id', {'source_count': len(ids)}, policy=policy, max_rank=max_rank, rcond=rcond, source_ids=ids, observer_count=n_obs)
    if max_rank <= 0:
        return _void_record('invalid_max_rank', {'max_rank': max_rank}, policy=policy, max_rank=max_rank, rcond=rcond, source_ids=ids, observer_count=n_obs)
    if policy not in {'local', 'impact', 'qr_local'}:
        return _void_record('unsupported_policy', {'policy': policy}, policy=policy, max_rank=max_rank, rcond=rcond, source_ids=ids, observer_count=n_obs)
    S = np.asarray(S, dtype=np.float64)
    sig_digest = _signature_digest(S, ids)
    if not np.all(np.isfinite(S)):
        return _void_record('non_finite_signature', {'shape': tuple(S.shape)}, policy=policy, max_rank=max_rank, rcond=rcond, source_ids=ids, observer_count=n_obs, signature_digest=sig_digest)
    singular = np.linalg.svd(S, compute_uv=False, full_matrices=False)
    if singular.size == 0 or float(singular[0]) == 0.0:
        return _void_record('zero_signature', {'shape': tuple(S.shape)}, policy=policy, max_rank=max_rank, rcond=rcond, source_ids=ids, observer_count=n_obs, signature_digest=sig_digest)
    signature_rank = int(np.sum(singular > rcond * singular[0]))
    signature_condition = float(singular[0] / singular[signature_rank - 1])
    k = min(max_rank, n_sources)
    impact = np.linalg.norm(S, axis=0)
    if local_importance is None:
        local = impact.copy()
    else:
        local = np.asarray(local_importance, dtype=np.float64).reshape(-1)
        if local.shape != (n_sources,) or not np.all(np.isfinite(local)) or np.any(local < 0.0):
            return _void_record('invalid_local_importance', {'shape': tuple(local.shape), 'expected': (n_sources,)}, policy=policy, max_rank=max_rank, rcond=rcond, source_ids=ids, observer_count=n_obs, signature_digest=sig_digest)
    if policy == 'local':
        keep = tuple((int(i) for i in _stable_order(local)[:k]))
    elif policy == 'impact':
        keep = tuple((int(i) for i in _stable_order(impact)[:k]))
    else:
        basis = list(_pivoted_mgs(S, min(signature_rank, k), rcond))
        chosen = set(basis)
        if len(basis) < k:
            for i in _stable_order(local):
                ii = int(i)
                if ii not in chosen:
                    basis.append(ii)
                    chosen.add(ii)
                    if len(basis) == k:
                        break
        keep = tuple(basis)
    B = S[:, np.asarray(keep, dtype=np.int64)]
    target = np.sum(S, axis=1)
    if policy == 'qr_local':
        ones = np.ones(len(keep), dtype=np.float64)
        correction, *_ = np.linalg.lstsq(B, target - B @ ones, rcond=rcond)
        alpha = ones + correction
    else:
        alpha = np.ones(len(keep), dtype=np.float64)
    reconstruction = B @ alpha
    residual = reconstruction - target
    absolute_linf = float(np.max(np.abs(residual)))
    target_norm = float(np.linalg.norm(target))
    if target_norm > 0.0:
        relative_l2 = float(np.linalg.norm(residual) / target_norm)
        variation_denom = target_norm
    else:
        zero_target = ObserverCompilerVoid('zero_observer_target', {'note': 'the additive source image cancels exactly; relative ratios are undefined'})
        relative_l2 = zero_target
        variation_denom = zero_target
    kept_singular = np.linalg.svd(B, compute_uv=False, full_matrices=False)
    kept_live = kept_singular[kept_singular > rcond * kept_singular[0]]
    condition = float(kept_singular[0] / kept_live[-1]) if kept_live.size else signature_condition
    weighted_variation = float(np.sum(np.abs(alpha) * impact[np.asarray(keep, dtype=np.int64)]))
    variation = weighted_variation / variation_denom if not isinstance(variation_denom, ObserverCompilerVoid) else variation_denom
    provisional = ObserverCompilation(schema_version=OBSERVER_COMPILER_SCHEMA_VERSION, policy=policy, max_rank=max_rank, rcond=rcond, source_count=n_sources, observer_count=n_obs, source_ids=ids, selected_indices=keep, selected_source_ids=tuple((ids[i] for i in keep)), coefficients=alpha, target=target, reconstruction=reconstruction, absolute_linf_residual=absolute_linf, relative_l2_residual=relative_l2, signature_rank=signature_rank, selected_rank=len(keep), condition_estimate=condition, max_abs_coefficient=float(np.max(np.abs(alpha))), normalized_coefficient_l2=float(np.linalg.norm(alpha) / np.sqrt(len(alpha))), total_variation_inflation=variation, signature_digest=sig_digest, record_digest=None, void=None)
    digest = _digest_payload(_record_payload(provisional, include_digest=False))
    return ObserverCompilation(**{**provisional.__dict__, 'record_digest': digest})

def apply_k3_compilation(A, B, C, compilation: ObserverCompilation):
    """Retain selected K3 CP atoms and put their scalar coefficient on the C leg."""
    if compilation.void is not None:
        raise ValueError(f'cannot apply a refused compilation: {compilation.void!r}')
    A = np.asarray(A)
    B = np.asarray(B)
    C = np.asarray(C)
    if A.ndim != 2 or B.shape != A.shape or C.shape != A.shape:
        raise ValueError('K3 factors must share a two-dimensional shape')
    if A.shape[1] != compilation.source_count:
        raise ValueError(f'compilation binds {compilation.source_count} sources, factors have {A.shape[1]}')
    keep = np.asarray(compilation.selected_indices, dtype=np.int64)
    alpha = np.asarray(compilation.coefficients, dtype=np.float64)
    return (A[:, keep], B[:, keep], C[:, keep] * alpha[None, :])
