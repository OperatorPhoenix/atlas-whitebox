"""Streamed complete-future K3 observers for the WHest recurrence.

This module is the pure-array instrument frozen by
``DRAFT_PREREG_WHEST_FUTURE_CLOSURE_S62.md``.  It consumes already-read K3 CP factors, weights,
and inherited-K3 duties.  It has no model, backend, forward, or released-target interface.

The logical observer has ``H * n**2`` rows and is deliberately never materialised.  Sampled rows
may be assembled for a native-column solve; the deciding closure read streams independent ``(3,)``
and off-diagonal ``(2,1)`` blocks and reports their residuals beside Higham accumulation bars.
Runtime is a separate realisation diagnostic and never changes the algebraic result.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import hashlib
import json
import time
from types import MappingProxyType
from typing import Any, Iterator, Mapping, Sequence
import numpy as np
from .observer import ObserverCompilerVoid, compile_observer_subset
__all__ = ['FUTURE_OBSERVER_SCHEMA_VERSION', 'FutureObserverVoid', 'FutureObserverRow', 'FutureObserverRowPlan', 'FutureFactorTape', 'FutureObserverSample', 'FutureObserverCompilation', 'FutureClosureBlock', 'FutureClosure', 'k3_slice3_signature', 'k3_slice21_signature', 'iter_k3_slice3_blocks', 'iter_k3_slice21_blocks', 'future_factor_transports', 'future_factor_tape', 'deterministic_future_row_plan', 'sample_future_observer_matrix', 'compile_future_observer_subset', 'streamed_future_closure']
FUTURE_OBSERVER_SCHEMA_VERSION = 1
_VOID_REASONS = frozenset({'invalid_factor_shape', 'empty_factor_bank', 'non_finite_factor', 'weight_duty_count_mismatch', 'invalid_weight_shape', 'invalid_duty_shape', 'non_finite_weight', 'non_finite_duty', 'invalid_seam', 'invalid_horizon', 'invalid_row', 'diagonal_row', 'invalid_block_size', 'invalid_source_ids', 'duplicate_source_id', 'invalid_cap', 'invalid_seed', 'empty_row_plan', 'row_plan_tape_mismatch', 'invalid_sample', 'invalid_max_rank', 'invalid_rcond', 'sample_compiler_refusal', 'source_order_mismatch', 'invalid_compilation', 'non_finite_coefficients', 'source_count_exceeds_fp_bound', 'digest_mismatch', 'schema_mismatch', 'native_parent_not_supplied', 'native_parent_incomplete', 'invalid_native_parent', 'invalid_realization_measure'})

@dataclass(frozen=True)
class FutureObserverVoid:
    """Typed refusal; numerical degeneracies are never repaired with an epsilon."""
    reason: str
    detail: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.reason not in _VOID_REASONS:
            raise ValueError(f'FutureObserverVoid: unknown reason {self.reason!r}')
        object.__setattr__(self, 'detail', MappingProxyType(dict(self.detail)))

    def __bool__(self) -> bool:
        return False

    def __repr__(self) -> str:
        bits = ', '.join((f'{key}={value!r}' for key, value in sorted(self.detail.items())))
        return f"FUTURE_OBSERVER_VOID({self.reason}{('; ' + bits if bits else '')})"
    __str__ = __repr__

    def _no_arith(self, *_args, **_kwargs):
        raise TypeError(f'arithmetic on {self!r}: this quantity has no value')
    __add__ = __radd__ = __sub__ = __rsub__ = _no_arith
    __mul__ = __rmul__ = __truediv__ = __rtruediv__ = __float__ = _no_arith

    def as_dict(self) -> dict[str, Any]:
        return {'__future_observer_void__': self.reason, 'detail': _json_native(self.detail)}

@dataclass(frozen=True, order=True)
class FutureObserverRow:
    """One canonical logical row.  Families are ``"3"`` and ``"21"``."""
    horizon: int
    family: str
    i: int
    j: int

    @property
    def row_id(self) -> str:
        return f't{self.horizon}:{self.family}:{self.i}:{self.j}'

    def as_dict(self) -> dict[str, Any]:
        return {'horizon': self.horizon, 'family': self.family, 'i': self.i, 'j': self.j, 'row_id': self.row_id}

@dataclass(frozen=True)
class FutureObserverRowPlan:
    schema_version: int
    width: int
    horizons: tuple[int, ...]
    cap: int
    seed: int
    logical_row_count: int
    rows: tuple[FutureObserverRow, ...]
    plan_digest: str

    def as_dict(self) -> dict[str, Any]:
        return _row_plan_payload(self, include_digest=True)

@dataclass(frozen=True)
class FutureFactorTape:
    """Digest-bound, immutable future transports and transported CP factors."""
    schema_version: int
    seam: int
    width: int
    source_count: int
    horizons: tuple[int, ...]
    source_ids: tuple[str, ...]
    source_order_digest: str
    weights_digest: str
    duties_digest: str
    input_factor_digest: str
    transports: tuple[np.ndarray, ...]
    factors_a: tuple[np.ndarray, ...]
    factors_b: tuple[np.ndarray, ...]
    factors_c: tuple[np.ndarray, ...]
    transport_digests: tuple[str, ...]
    factor_digests: tuple[str, ...]
    r_time_by_horizon: tuple[float, ...]
    record_digest: str

    def as_dict(self) -> dict[str, Any]:
        return _factor_tape_payload(self, include_digest=True)

@dataclass(frozen=True)
class FutureObserverSample:
    schema_version: int
    row_plan_digest: str
    factor_tape_digest: str
    source_ids: tuple[str, ...]
    source_order_digest: str
    rows: tuple[FutureObserverRow, ...]
    matrix: np.ndarray
    matrix_digest: str
    row_order_digest: str
    record_digest: str

    def as_dict(self) -> dict[str, Any]:
        return _sample_payload(self, include_digest=True)

@dataclass(frozen=True)
class FutureObserverCompilation:
    schema_version: int
    policy: str
    max_rank: int
    rcond: float
    source_ids: tuple[str, ...]
    source_order_digest: str
    row_plan_digest: str
    sample_digest: str
    selected_indices: tuple[int, ...]
    selected_source_ids: tuple[str, ...]
    coefficients: np.ndarray
    sampled_rank: int
    selected_rank: int
    singular_edge: tuple[float, float]
    condition_estimate: float
    sampled_absolute_linf_residual: float
    sampled_relative_l2_residual: object
    max_abs_coefficient: float
    normalized_coefficient_l2: float
    total_variation_inflation: object
    realization_seconds: float
    observer_compilation_digest: str
    record_digest: str

    def as_dict(self) -> dict[str, Any]:
        return _compilation_payload(self, include_digest=True)

@dataclass(frozen=True)
class FutureClosureBlock:
    horizon: int
    family: str
    row_start: str
    row_stop: str
    row_count: int
    absolute_linf_residual: float
    accumulation_scale: float
    higham_bar: float
    residual_to_bar: float
    parent_absolute_linf_residual: object
    parent_higham_bar: object

    def as_dict(self) -> dict[str, Any]:
        return _json_native(self.__dict__)

@dataclass(frozen=True)
class FutureClosure:
    schema_version: int
    factor_tape_digest: str
    compilation_digest: str
    source_order_digest: str
    row_order_digest: str
    width: int
    source_count: int
    horizons: tuple[int, ...]
    logical_row_count: int
    streamed_row_count: int
    block_size: int
    blocks: tuple[FutureClosureBlock, ...]
    r_alg: float
    max_residual_to_bar: float
    r_parent: object
    max_parent_residual_to_bar: object
    r_source: float
    r_order: float
    r_time: float
    signature_flops_estimate: int
    realization_seconds: float
    record_digest: str

    def as_dict(self) -> dict[str, Any]:
        return _closure_payload(self, include_digest=True)

def _json_native(value: Any) -> Any:
    if isinstance(value, FutureObserverVoid):
        return value.as_dict()
    if isinstance(value, ObserverCompilerVoid):
        return value.as_dict()
    if isinstance(value, FutureObserverRow):
        return value.as_dict()
    if isinstance(value, FutureClosureBlock):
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

def _digest_payload(payload: Mapping[str, Any]) -> str:
    wire = json.dumps(_json_native(payload), sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')
    return hashlib.sha256(wire).hexdigest()

def _immutable_array(value, *, dtype=np.float64) -> np.ndarray:
    a = np.ascontiguousarray(np.asarray(value, dtype=dtype))
    return np.frombuffer(a.tobytes(order='C'), dtype=a.dtype).reshape(a.shape)

def _array_digest(value: np.ndarray) -> str:
    a = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(a.dtype.str.encode('ascii'))
    h.update(json.dumps(list(a.shape), separators=(',', ':')).encode('ascii'))
    h.update(a.tobytes(order='C'))
    return h.hexdigest()

def _arrays_digest(values: Sequence[np.ndarray]) -> str:
    return _digest_payload({'arrays': [_array_digest(value) for value in values]})

def _source_ids(source_ids: Sequence[str] | None, count: int):
    if source_ids is None:
        ids = tuple((f'source:{i:08d}' for i in range(count)))
    else:
        try:
            ids = tuple(source_ids)
        except TypeError:
            return FutureObserverVoid('invalid_source_ids', {'expected': 'ordered strings'})
    if len(ids) != count or any((not isinstance(item, str) or not item for item in ids)):
        return FutureObserverVoid('invalid_source_ids', {'received': len(ids), 'expected': count})
    if len(set(ids)) != len(ids):
        return FutureObserverVoid('duplicate_source_id', {'count': count})
    return ids

def _source_order_digest(ids: Sequence[str]) -> str:
    return _digest_payload({'source_ids': list(ids), 'order': 'declared'})

def _validate_schema(record) -> FutureObserverVoid | None:
    if getattr(record, 'schema_version', None) != FUTURE_OBSERVER_SCHEMA_VERSION:
        return FutureObserverVoid('schema_mismatch', {'received': getattr(record, 'schema_version', None), 'expected': FUTURE_OBSERVER_SCHEMA_VERSION})
    return None

def _validate_row_plan_record(record: FutureObserverRowPlan) -> FutureObserverVoid | None:
    bad = _validate_schema(record)
    if bad is not None:
        return bad
    expected = _digest_payload(_row_plan_payload(record, include_digest=False))
    if expected != record.plan_digest:
        return FutureObserverVoid('digest_mismatch', {'record': 'row_plan'})
    return None

def _validate_factor_tape_record(record: FutureFactorTape) -> FutureObserverVoid | None:
    bad = _validate_schema(record)
    if bad is not None:
        return bad
    if tuple((_array_digest(value) for value in record.transports)) != record.transport_digests or tuple((_arrays_digest(values) for values in zip(record.factors_a, record.factors_b, record.factors_c))) != record.factor_digests or _source_order_digest(record.source_ids) != record.source_order_digest or (_digest_payload(_factor_tape_payload(record, include_digest=False)) != record.record_digest):
        return FutureObserverVoid('digest_mismatch', {'record': 'factor_tape'})
    return None

def _validate_sample_record(record: FutureObserverSample) -> FutureObserverVoid | None:
    bad = _validate_schema(record)
    if bad is not None:
        return bad
    if _array_digest(record.matrix) != record.matrix_digest or _source_order_digest(record.source_ids) != record.source_order_digest or _digest_payload(_sample_payload(record, include_digest=False)) != record.record_digest:
        return FutureObserverVoid('digest_mismatch', {'record': 'sample'})
    return None

def _validate_compilation_record(record: FutureObserverCompilation) -> FutureObserverVoid | None:
    bad = _validate_schema(record)
    if bad is not None:
        return bad
    if _source_order_digest(record.source_ids) != record.source_order_digest or _digest_payload(_compilation_payload(record, include_digest=False)) != record.record_digest:
        return FutureObserverVoid('digest_mismatch', {'record': 'compilation'})
    return None

def _factor_bank(A, B, C):
    arrays = tuple((np.asarray(value, dtype=np.float64) for value in (A, B, C)))
    if any((value.ndim != 2 for value in arrays)) or arrays[1].shape != arrays[0].shape or arrays[2].shape != arrays[0].shape:
        return FutureObserverVoid('invalid_factor_shape', {'shapes': [list(x.shape) for x in arrays]})
    if arrays[0].shape[0] == 0 or arrays[0].shape[1] == 0:
        return FutureObserverVoid('empty_factor_bank', {'shape': list(arrays[0].shape)})
    if any((not np.all(np.isfinite(value)) for value in arrays)):
        return FutureObserverVoid('non_finite_factor', {'shape': list(arrays[0].shape)})
    return arrays

def k3_slice3_signature(A, B, C):
    """Exact vectorised per-source raw ``(3,)`` rows, shape ``(width, sources)``."""
    bank = _factor_bank(A, B, C)
    if isinstance(bank, FutureObserverVoid):
        return bank
    a, b, c = bank
    return a * b * c

def k3_slice21_signature(A, B, C, i, j):
    """Exact off-diagonal ``(2,1)`` rows for paired index arrays.

    ``i`` and ``j`` are broadcast to one-dimensional paired row lists.  The result is always
    ``(n_rows, n_sources)``; diagonal pairs are a typed refusal.
    """
    bank = _factor_bank(A, B, C)
    if isinstance(bank, FutureObserverVoid):
        return bank
    a, b, c = bank
    try:
        ii, jj = np.broadcast_arrays(np.asarray(i, dtype=np.int64), np.asarray(j, dtype=np.int64))
    except (TypeError, ValueError) as exc:
        return FutureObserverVoid('invalid_row', {'error': str(exc)})
    ii, jj = (ii.reshape(-1), jj.reshape(-1))
    n = a.shape[0]
    if ii.size == 0 or np.any(ii < 0) or np.any(ii >= n) or np.any(jj < 0) or np.any(jj >= n):
        return FutureObserverVoid('invalid_row', {'width': n, 'rows': int(ii.size)})
    if np.any(ii == jj):
        return FutureObserverVoid('diagonal_row', {'positions': np.flatnonzero(ii == jj).tolist()})
    out = (a[ii] * b[ii] * c[jj] + a[ii] * c[ii] * b[jj] + b[ii] * c[ii] * a[jj]) / 3.0
    return out

def iter_k3_slice3_blocks(A, B, C, *, block_size: int=256):
    """Return an iterator of ``(i, signature)`` blocks in canonical row order."""
    bank = _factor_bank(A, B, C)
    if isinstance(bank, FutureObserverVoid):
        return bank
    try:
        block_size = int(block_size)
    except Exception:
        return FutureObserverVoid('invalid_block_size', {'block_size': repr(block_size)})
    if block_size <= 0:
        return FutureObserverVoid('invalid_block_size', {'block_size': block_size})
    signature = k3_slice3_signature(*bank)

    def blocks() -> Iterator[tuple[np.ndarray, np.ndarray]]:
        for start in range(0, signature.shape[0], block_size):
            stop = min(signature.shape[0], start + block_size)
            yield (np.arange(start, stop, dtype=np.int64), signature[start:stop])
    return blocks()

def iter_k3_slice21_blocks(A, B, C, *, block_size: int=256):
    """Return canonical ``(i,j,signature)`` blocks without a dense logical signature."""
    bank = _factor_bank(A, B, C)
    if isinstance(bank, FutureObserverVoid):
        return bank
    try:
        block_size = int(block_size)
    except Exception:
        return FutureObserverVoid('invalid_block_size', {'block_size': repr(block_size)})
    if block_size <= 0:
        return FutureObserverVoid('invalid_block_size', {'block_size': block_size})
    n = bank[0].shape[0]

    def blocks() -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        total = n * (n - 1)
        for start in range(0, total, block_size):
            raw = np.arange(start, min(total, start + block_size), dtype=np.int64)
            ia, compact_j = np.divmod(raw, n - 1)
            ja = compact_j + (compact_j >= ia)
            yield (ia, ja, k3_slice21_signature(*bank, ia, ja))
    return blocks()

def _weights_duties(weights, duties):
    W = tuple((np.asarray(value, dtype=np.float64) for value in weights))
    D = tuple((np.asarray(value, dtype=np.float64).reshape(-1) for value in duties))
    if len(W) != len(D):
        return FutureObserverVoid('weight_duty_count_mismatch', {'weights': len(W), 'duties': len(D)})
    if len(W) < 2:
        return FutureObserverVoid('invalid_horizon', {'layer_count': len(W)})
    n = W[0].shape[0] if W[0].ndim == 2 else -1
    if n <= 0 or any((value.shape != (n, n) for value in W)):
        return FutureObserverVoid('invalid_weight_shape', {'shapes': [list(x.shape) for x in W]})
    if any((value.shape != (n,) for value in D)):
        return FutureObserverVoid('invalid_duty_shape', {'shapes': [list(x.shape) for x in D], 'width': n})
    if any((not np.all(np.isfinite(value)) for value in W)):
        return FutureObserverVoid('non_finite_weight', {})
    if any((not np.all(np.isfinite(value)) for value in D)):
        return FutureObserverVoid('non_finite_duty', {})
    return (W, D)

def future_factor_transports(weights, duties, seam: int):
    """Return ``P[s,t]`` for ``t=s+1,...,L-1`` under the frozen chronology."""
    inputs = _weights_duties(weights, duties)
    if isinstance(inputs, FutureObserverVoid):
        return inputs
    W, D = inputs
    try:
        seam = int(seam)
    except Exception:
        return FutureObserverVoid('invalid_seam', {'seam': repr(seam)})
    if seam < 0 or seam >= len(W) - 1:
        return FutureObserverVoid('invalid_seam', {'seam': seam, 'layer_count': len(W)})
    P = W[seam + 1].copy()
    out = [_immutable_array(P)]
    for horizon in range(seam + 2, len(W)):
        P = W[horizon] @ (D[horizon - 1][:, None] * P)
        out.append(_immutable_array(P))
    return tuple(out)

def future_factor_tape(A, B, C, weights, duties, seam: int, *, source_ids=None):
    """Build the immutable future factor tape and an independent chronology residual."""
    bank = _factor_bank(A, B, C)
    if isinstance(bank, FutureObserverVoid):
        return bank
    inputs = _weights_duties(weights, duties)
    if isinstance(inputs, FutureObserverVoid):
        return inputs
    W, D = inputs
    if bank[0].shape[0] != W[0].shape[0]:
        return FutureObserverVoid('invalid_factor_shape', {'factor_width': bank[0].shape[0], 'weight_width': W[0].shape[0]})
    transports = future_factor_transports(W, D, seam)
    if isinstance(transports, FutureObserverVoid):
        return transports
    seam = int(seam)
    ids = _source_ids(source_ids, bank[0].shape[1])
    if isinstance(ids, FutureObserverVoid):
        return ids
    horizons = tuple(range(seam + 1, len(W)))
    fa = tuple((_immutable_array(P @ bank[0]) for P in transports))
    fb = tuple((_immutable_array(P @ bank[1]) for P in transports))
    fc = tuple((_immutable_array(P @ bank[2]) for P in transports))
    direct = [W[seam + 1] @ value for value in bank]
    r_time: list[float] = []
    for pos, horizon in enumerate(horizons):
        if pos:
            direct = [W[horizon] @ (D[horizon - 1][:, None] * value) for value in direct]
        r_time.append(max((float(np.max(np.abs(direct[k] - (fa, fb, fc)[k][pos]))) for k in range(3))))
    frozen_transports = tuple((_immutable_array(value) for value in transports))
    transport_digests = tuple((_array_digest(value) for value in frozen_transports))
    factor_digests = tuple((_arrays_digest(values) for values in zip(fa, fb, fc)))
    provisional = FutureFactorTape(FUTURE_OBSERVER_SCHEMA_VERSION, seam, bank[0].shape[0], bank[0].shape[1], horizons, ids, _source_order_digest(ids), _arrays_digest(W), _arrays_digest(D), _arrays_digest(bank), frozen_transports, fa, fb, fc, transport_digests, factor_digests, tuple(r_time), '')
    return FutureFactorTape(**{**provisional.__dict__, 'record_digest': _digest_payload(_factor_tape_payload(provisional, include_digest=False))})

def deterministic_future_row_plan(width: int, horizons: Sequence[int], cap: int, *, seed: int=20260721):
    """Freeze a horizon-stratified sampled plan with at most ``cap+1`` rows.

    One ``(3,)`` row is placed at every reachable horizon when capacity permits.  Remaining capacity
    is a seeded without-replacement sample of the off-diagonal vocabulary.  The sampled rank can
    therefore exceed ``cap``; sampled closure never certifies the unsampled rows.
    """
    try:
        width, cap, seed = (int(width), int(cap), int(seed))
        hs = tuple((int(value) for value in horizons))
    except Exception as exc:
        return FutureObserverVoid('invalid_cap', {'error': str(exc)})
    if width <= 0 or not hs or len(set(hs)) != len(hs) or (tuple(sorted(hs)) != hs):
        return FutureObserverVoid('invalid_horizon', {'width': width, 'horizons': list(hs)})
    if cap <= 0:
        return FutureObserverVoid('invalid_cap', {'cap': cap})
    if seed < 0:
        return FutureObserverVoid('invalid_seed', {'seed': seed})
    logical = len(hs) * width * width
    want = min(cap + 1, logical)
    d3_count = min(len(hs), want)
    if d3_count == len(hs):
        chosen_h = range(len(hs))
    else:
        chosen_h = sorted(set((int(x) for x in np.linspace(0, len(hs) - 1, d3_count))))
    rows = [FutureObserverRow(hs[h], '3', h % width, h % width) for h in chosen_h]
    need = want - len(rows)
    total21 = len(hs) * width * (width - 1)
    take21 = min(need, total21)
    if take21:
        rng = np.random.default_rng(seed)
        sampled = np.sort(rng.choice(total21, size=take21, replace=False))
        stride = width * (width - 1)
        for raw in sampled:
            hp, within = divmod(int(raw), stride)
            ii, compact_j = divmod(within, width - 1)
            jj = compact_j if compact_j < ii else compact_j + 1
            rows.append(FutureObserverRow(hs[hp], '21', ii, jj))
    if len(rows) < want:
        present = {(row.horizon, row.i) for row in rows if row.family == '3'}
        for h in hs:
            for i in range(width):
                if (h, i) not in present:
                    rows.append(FutureObserverRow(h, '3', i, i))
                    if len(rows) == want:
                        break
            if len(rows) == want:
                break
    rows = tuple(rows)
    if not rows:
        return FutureObserverVoid('empty_row_plan', {})
    provisional = FutureObserverRowPlan(FUTURE_OBSERVER_SCHEMA_VERSION, width, hs, cap, seed, logical, rows, '')
    return FutureObserverRowPlan(**{**provisional.__dict__, 'plan_digest': _digest_payload(_row_plan_payload(provisional, include_digest=False))})

def sample_future_observer_matrix(tape: FutureFactorTape, plan: FutureObserverRowPlan):
    """Materialise only the frozen sampled rows, never the logical observer."""
    if not isinstance(tape, FutureFactorTape) or not isinstance(plan, FutureObserverRowPlan):
        return FutureObserverVoid('row_plan_tape_mismatch', {'expected': 'live tape and plan'})
    for bad in (_validate_factor_tape_record(tape), _validate_row_plan_record(plan)):
        if bad is not None:
            return bad
    if plan.width != tape.width or plan.horizons != tape.horizons:
        return FutureObserverVoid('row_plan_tape_mismatch', {'plan_width': plan.width, 'tape_width': tape.width})
    horizon_pos = {horizon: pos for pos, horizon in enumerate(tape.horizons)}
    matrix = np.empty((len(plan.rows), tape.source_count), dtype=np.float64)
    for pos, row in enumerate(plan.rows):
        if row.horizon not in horizon_pos or row.i < 0 or row.i >= tape.width or (row.j < 0) or (row.j >= tape.width):
            return FutureObserverVoid('invalid_row', {'row': row.as_dict()})
        hp = horizon_pos[row.horizon]
        bank = (tape.factors_a[hp], tape.factors_b[hp], tape.factors_c[hp])
        if row.family == '3' and row.i == row.j:
            matrix[pos] = k3_slice3_signature(*bank)[row.i]
        elif row.family == '21' and row.i != row.j:
            matrix[pos] = k3_slice21_signature(*bank, [row.i], [row.j])[0]
        else:
            return FutureObserverVoid('invalid_row', {'row': row.as_dict()})
    matrix = _immutable_array(matrix)
    row_order = _digest_payload({'rows': [row.as_dict() for row in plan.rows]})
    provisional = FutureObserverSample(FUTURE_OBSERVER_SCHEMA_VERSION, plan.plan_digest, tape.record_digest, tape.source_ids, tape.source_order_digest, plan.rows, matrix, _array_digest(matrix), row_order, '')
    return FutureObserverSample(**{**provisional.__dict__, 'record_digest': _digest_payload(_sample_payload(provisional, include_digest=False))})

def compile_future_observer_subset(sample, max_rank: int, *, source_ids=None, local_importance=None, rcond: float=1e-12):
    """Fit the full-bank sampled image with retained native columns and scalar coefficients."""
    started = time.perf_counter()
    try:
        max_rank, rcond = (int(max_rank), float(rcond))
    except Exception:
        return FutureObserverVoid('invalid_max_rank', {'max_rank': repr(max_rank)})
    if max_rank <= 0:
        return FutureObserverVoid('invalid_max_rank', {'max_rank': max_rank})
    if not np.isfinite(rcond) or rcond <= 0.0:
        return FutureObserverVoid('invalid_rcond', {'rcond': rcond})
    if isinstance(sample, FutureObserverSample):
        bad = _validate_sample_record(sample)
        if bad is not None:
            return bad
        S, ids = (sample.matrix, sample.source_ids)
        sample_digest, plan_digest = (sample.record_digest, sample.row_plan_digest)
    else:
        S = np.asarray(sample, dtype=np.float64)
        if S.ndim != 2 or S.size == 0 or (not np.all(np.isfinite(S))):
            return FutureObserverVoid('invalid_sample', {'shape': list(S.shape)})
        ids = _source_ids(source_ids, S.shape[1])
        if isinstance(ids, FutureObserverVoid):
            return ids
        sample_digest, plan_digest = (_array_digest(S), _digest_payload({'rows': 'caller_supplied'}))
    singular = np.linalg.svd(np.asarray(S), compute_uv=False, full_matrices=False)
    if singular.size == 0 or singular[0] == 0.0:
        return FutureObserverVoid('sample_compiler_refusal', {'reason': 'zero_signature'})
    rank = int(np.sum(singular > rcond * singular[0]))
    edge = (float(singular[rank - 1]), float(singular[rank]) if rank < singular.size else 0.0)
    if max_rank >= S.shape[1]:
        keep = tuple(range(S.shape[1]))
        coefficients = np.ones(S.shape[1], dtype=np.float64)
        target_norm = float(np.linalg.norm(np.sum(S, axis=1)))
        relative: object = 0.0 if target_norm > 0.0 else ObserverCompilerVoid('zero_observer_target', {'note': 'full-bank image cancels exactly'})
        impact = np.linalg.norm(S, axis=0)
        variation: object = float(np.sum(impact) / target_norm) if target_norm > 0.0 else relative
        condition = float(singular[0] / singular[rank - 1])
        policy = 'full_bank'
        observer_digest = _digest_payload({'policy': policy, 'sample_digest': sample_digest, 'selected_indices': list(keep), 'coefficients': coefficients.tolist()})
        selected_rank = len(keep)
        sampled_abs = 0.0
        max_abs_coefficient = 1.0
        normalized_coefficient_l2 = 1.0
    else:
        compiled = compile_observer_subset(S, ids, max_rank, policy='qr_local', local_importance=local_importance, rcond=rcond)
        if compiled.void is not None:
            reason = compiled.void.reason if isinstance(compiled.void, ObserverCompilerVoid) else repr(compiled.void)
            return FutureObserverVoid('sample_compiler_refusal', {'reason': reason})
        keep = tuple(compiled.selected_indices)
        coefficients = np.asarray(compiled.coefficients, dtype=np.float64)
        relative = compiled.relative_l2_residual
        variation = compiled.total_variation_inflation
        condition = float(compiled.condition_estimate)
        policy = 'qr_local'
        observer_digest = str(compiled.record_digest)
        selected_rank = compiled.selected_rank
        sampled_abs = float(compiled.absolute_linf_residual)
        max_abs_coefficient = float(compiled.max_abs_coefficient)
        normalized_coefficient_l2 = float(compiled.normalized_coefficient_l2)
    provisional = FutureObserverCompilation(FUTURE_OBSERVER_SCHEMA_VERSION, policy, max_rank, rcond, tuple(ids), _source_order_digest(ids), plan_digest, sample_digest, keep, tuple((ids[index] for index in keep)), _immutable_array(coefficients), rank, selected_rank, edge, condition, sampled_abs, relative, max_abs_coefficient, normalized_coefficient_l2, variation, float(time.perf_counter() - started), observer_digest, '')
    return FutureObserverCompilation(**{**provisional.__dict__, 'record_digest': _digest_payload(_compilation_payload(provisional, include_digest=False))})

def _higham_bar(block: np.ndarray, source_count: int) -> tuple[float, float]:
    eps = np.finfo(np.float64).eps
    product = source_count * eps
    if product >= 1.0:
        raise OverflowError('source count exceeds the Higham gamma domain')
    gamma = product / (1.0 - product)
    scale = max(1.0, float(np.max(np.sum(np.abs(block), axis=1))))
    return (scale, 64.0 * gamma * scale)

def _native_parent_rows(native_slices, horizon: int, family: str, i: np.ndarray, j: np.ndarray, width: int):
    if native_slices is None:
        return FutureObserverVoid('native_parent_not_supplied', {})
    value = None
    if isinstance(native_slices, Mapping):
        value = native_slices.get((horizon, family))
        if value is None and horizon in native_slices and isinstance(native_slices[horizon], Mapping):
            value = native_slices[horizon].get(family)
    if value is None:
        return FutureObserverVoid('native_parent_incomplete', {'horizon': horizon, 'family': family})
    arr = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        return FutureObserverVoid('invalid_native_parent', {'horizon': horizon, 'family': family})
    if family == '3' and arr.shape == (width,):
        return arr[i]
    if family == '21':
        if arr.shape == (width, width):
            return arr[i, j]
        if arr.shape == (width * (width - 1),):
            compact_j = j - (j > i).astype(np.int64)
            return arr[i * (width - 1) + compact_j]
    return FutureObserverVoid('invalid_native_parent', {'horizon': horizon, 'family': family, 'shape': list(arr.shape)})

def streamed_future_closure(tape: FutureFactorTape, compilation: FutureObserverCompilation, *, block_size: int=256, native_slices=None):
    """Stream every logical row and report residuals beside independent Higham bars.

    No closure boolean is emitted: the caller applies the frozen policy.  Wall time and analytical
    signature FLOPs are returned separately and cannot turn a finite semantic residual into a VOID.
    """
    started = time.perf_counter()
    if not isinstance(tape, FutureFactorTape) or not isinstance(compilation, FutureObserverCompilation):
        return FutureObserverVoid('invalid_compilation', {})
    for bad in (_validate_factor_tape_record(tape), _validate_compilation_record(compilation)):
        if bad is not None:
            return bad
    if tape.source_ids != compilation.source_ids or tape.source_order_digest != compilation.source_order_digest:
        return FutureObserverVoid('source_order_mismatch', {})
    if not np.all(np.isfinite(compilation.coefficients)):
        return FutureObserverVoid('non_finite_coefficients', {})
    try:
        block_size = int(block_size)
    except Exception:
        return FutureObserverVoid('invalid_block_size', {'block_size': repr(block_size)})
    if block_size <= 0:
        return FutureObserverVoid('invalid_block_size', {'block_size': block_size})
    if tape.source_count * np.finfo(np.float64).eps >= 1.0:
        return FutureObserverVoid('source_count_exceeds_fp_bound', {'source_count': tape.source_count})
    keep = np.asarray(compilation.selected_indices, dtype=np.int64)
    alpha = np.asarray(compilation.coefficients, dtype=np.float64)
    if keep.shape != alpha.shape or np.any(keep < 0) or np.any(keep >= tape.source_count):
        return FutureObserverVoid('invalid_compilation', {'selected': int(keep.size)})
    diagnostics: list[FutureClosureBlock] = []
    row_hasher = hashlib.sha256()
    streamed = 0
    r_alg = 0.0
    max_ratio = 0.0
    parent_abs: list[float] = []
    parent_ratios: list[float] = []
    parent_void: FutureObserverVoid | None = None
    signature_flops = 0

    def consume(horizon: int, family: str, ii: np.ndarray, jj: np.ndarray, block: np.ndarray):
        nonlocal streamed, r_alg, max_ratio, parent_void, signature_flops
        expected = np.sum(block, axis=1)
        reconstructed = block[:, keep] @ alpha
        residual = reconstructed - expected
        absolute = float(np.max(np.abs(residual)))
        scale, bar = _higham_bar(block, tape.source_count)
        ratio = absolute / bar
        r_alg = max(r_alg, absolute)
        max_ratio = max(max_ratio, ratio)
        rows = [FutureObserverRow(horizon, family, int(i), int(j)) for i, j in zip(ii, jj)]
        for row in rows:
            row_hasher.update(json.dumps(row.as_dict(), sort_keys=True, separators=(',', ':')).encode('utf-8'))
        native = _native_parent_rows(native_slices, horizon, family, ii, jj, tape.width)
        if isinstance(native, FutureObserverVoid):
            if parent_void is None or parent_void.reason == 'native_parent_not_supplied':
                parent_void = native
            p_abs: object = native
            p_bar: object = native
        else:
            p_abs = float(np.max(np.abs(expected - native)))
            p_bar = bar
            parent_abs.append(p_abs)
            parent_ratios.append(p_abs / p_bar)
        diagnostics.append(FutureClosureBlock(horizon, family, rows[0].row_id, rows[-1].row_id, len(rows), absolute, scale, bar, ratio, p_abs, p_bar))
        streamed += len(rows)
        signature_flops += len(rows) * tape.source_count * (2 if family == '3' else 10)
    for pos, horizon in enumerate(tape.horizons):
        bank = (tape.factors_a[pos], tape.factors_b[pos], tape.factors_c[pos])
        blocks3 = iter_k3_slice3_blocks(*bank, block_size=block_size)
        for ii, block in blocks3:
            consume(horizon, '3', ii, ii, block)
        blocks21 = iter_k3_slice21_blocks(*bank, block_size=block_size)
        for ii, jj, block in blocks21:
            consume(horizon, '21', ii, jj, block)
    logical = len(tape.horizons) * tape.width * tape.width
    r_order = float(abs(streamed - logical))
    r_parent: object
    parent_ratio: object
    if parent_void is not None:
        r_parent, parent_ratio = (parent_void, parent_void)
    else:
        r_parent = max(parent_abs, default=0.0)
        parent_ratio = max(parent_ratios, default=0.0)
    provisional = FutureClosure(FUTURE_OBSERVER_SCHEMA_VERSION, tape.record_digest, compilation.record_digest, tape.source_order_digest, row_hasher.hexdigest(), tape.width, tape.source_count, tape.horizons, logical, streamed, block_size, tuple(diagnostics), r_alg, max_ratio, r_parent, parent_ratio, 0.0, r_order, max(tape.r_time_by_horizon, default=0.0), signature_flops, float(time.perf_counter() - started), '')
    return FutureClosure(**{**provisional.__dict__, 'record_digest': _digest_payload(_closure_payload(provisional, include_digest=False))})

def _row_plan_payload(record: FutureObserverRowPlan, *, include_digest: bool) -> dict[str, Any]:
    payload = {'schema_version': record.schema_version, 'width': record.width, 'horizons': list(record.horizons), 'cap': record.cap, 'seed': record.seed, 'logical_row_count': record.logical_row_count, 'rows': [row.as_dict() for row in record.rows]}
    if include_digest:
        payload['plan_digest'] = record.plan_digest
    return payload

def _factor_tape_payload(record: FutureFactorTape, *, include_digest: bool) -> dict[str, Any]:
    payload = {'schema_version': record.schema_version, 'seam': record.seam, 'width': record.width, 'source_count': record.source_count, 'horizons': list(record.horizons), 'source_ids': list(record.source_ids), 'source_order_digest': record.source_order_digest, 'weights_digest': record.weights_digest, 'duties_digest': record.duties_digest, 'input_factor_digest': record.input_factor_digest, 'transport_digests': list(record.transport_digests), 'factor_digests': list(record.factor_digests), 'r_time_by_horizon': list(record.r_time_by_horizon)}
    if include_digest:
        payload['record_digest'] = record.record_digest
    return payload

def _sample_payload(record: FutureObserverSample, *, include_digest: bool) -> dict[str, Any]:
    payload = {'schema_version': record.schema_version, 'row_plan_digest': record.row_plan_digest, 'factor_tape_digest': record.factor_tape_digest, 'source_ids': list(record.source_ids), 'source_order_digest': record.source_order_digest, 'rows': [row.as_dict() for row in record.rows], 'matrix_digest': record.matrix_digest, 'row_order_digest': record.row_order_digest, 'matrix_shape': list(record.matrix.shape), 'matrix_dtype': record.matrix.dtype.str}
    if include_digest:
        payload['record_digest'] = record.record_digest
    return payload

def _compilation_payload(record: FutureObserverCompilation, *, include_digest: bool) -> dict[str, Any]:
    payload = {'schema_version': record.schema_version, 'policy': record.policy, 'max_rank': record.max_rank, 'rcond': record.rcond, 'source_ids': list(record.source_ids), 'source_order_digest': record.source_order_digest, 'row_plan_digest': record.row_plan_digest, 'sample_digest': record.sample_digest, 'selected_indices': list(record.selected_indices), 'selected_source_ids': list(record.selected_source_ids), 'coefficients': record.coefficients.tolist(), 'sampled_rank': record.sampled_rank, 'selected_rank': record.selected_rank, 'singular_edge': list(record.singular_edge), 'condition_estimate': record.condition_estimate, 'sampled_absolute_linf_residual': record.sampled_absolute_linf_residual, 'sampled_relative_l2_residual': _json_native(record.sampled_relative_l2_residual), 'max_abs_coefficient': record.max_abs_coefficient, 'normalized_coefficient_l2': record.normalized_coefficient_l2, 'total_variation_inflation': _json_native(record.total_variation_inflation), 'observer_compilation_digest': record.observer_compilation_digest}
    if include_digest:
        payload['realization_seconds'] = record.realization_seconds
        payload['record_digest'] = record.record_digest
    return payload

def _closure_payload(record: FutureClosure, *, include_digest: bool) -> dict[str, Any]:
    payload = {'schema_version': record.schema_version, 'factor_tape_digest': record.factor_tape_digest, 'compilation_digest': record.compilation_digest, 'source_order_digest': record.source_order_digest, 'row_order_digest': record.row_order_digest, 'width': record.width, 'source_count': record.source_count, 'horizons': list(record.horizons), 'logical_row_count': record.logical_row_count, 'streamed_row_count': record.streamed_row_count, 'block_size': record.block_size, 'blocks': [block.as_dict() for block in record.blocks], 'r_alg': record.r_alg, 'max_residual_to_bar': record.max_residual_to_bar, 'r_parent': _json_native(record.r_parent), 'max_parent_residual_to_bar': _json_native(record.max_parent_residual_to_bar), 'r_source': record.r_source, 'r_order': record.r_order, 'r_time': record.r_time, 'signature_flops_estimate': record.signature_flops_estimate}
    if include_digest:
        payload['realization_seconds'] = record.realization_seconds
        payload['record_digest'] = record.record_digest
    return payload
