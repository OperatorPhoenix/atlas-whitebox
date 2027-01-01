"""Pure-array guarded control for a final ``Y = ReLU(Z)`` transition.

The reader in this module starts from an already constructed tape of antithetic-pair averages.
It has no model, backend, forward, dataset, or reference-target API.  A row of ``z_pairs`` and
``y_pairs`` is one indivisible pair grain.  The caller owns construction of that native tape and
all policy thresholds.

For fixed coordinatewise ``beta`` the implemented identity is

    mean(Y) - beta * (mean(Z) - provider_mean)
      == mean(Y - beta * Z) + beta * provider_mean.

The cross-fit reader learns ``beta`` on one deterministic pair fold and applies it to the other;
the pilot/evaluation reader learns it on the first quarter and applies it to the final three
quarters.  Degenerate data return a typed refusal.  No epsilon is inserted into a zero variance.
"""
from __future__ import annotations
from dataclasses import dataclass, field, replace
import hashlib
import json
from types import MappingProxyType
from typing import Any, Mapping, Sequence
import numpy as np
__all__ = ['TERMINAL_CONTROL_SCHEMA_VERSION', 'TerminalControlVoid', 'TerminalControlResult', 'fixed_beta_bias', 'fixed_beta_mse_difference', 'fixed_beta_identity', 'crossfit_terminal_control', 'pilot_eval_terminal_control', 'beta_zero_terminal_control']
TERMINAL_CONTROL_SCHEMA_VERSION = 1
_VOID_REASONS = frozenset({'invalid_tape_shape', 'tape_shape_mismatch', 'empty_pair_tape', 'non_finite_tape', 'odd_pair_tape', 'undersized_pair_tape', 'invalid_provider_mean_shape', 'non_finite_provider_mean', 'invalid_provider_tau2_shape', 'invalid_provider_tau2', 'missing_provider_error_bound', 'invalid_beta_shape', 'invalid_beta', 'invalid_partition', 'fold_overlap', 'fold_non_exhaustive', 'unequal_fold_sizes', 'invalid_pilot_split', 'zero_training_variance', 'invalid_moment_shape', 'invalid_pair_count', 'non_finite_moment_input'})

@dataclass(frozen=True)
class TerminalControlVoid:
    """Typed absence/refusal; it is falsy and arithmetic is forbidden."""
    reason: str
    detail: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.reason not in _VOID_REASONS:
            raise ValueError(f'TerminalControlVoid: unknown reason {self.reason!r} (the vocabulary is the contract)')
        object.__setattr__(self, 'detail', MappingProxyType(dict(self.detail)))

    def __bool__(self) -> bool:
        return False

    def __repr__(self) -> str:
        if not self.detail:
            return f'TERMINAL_CONTROL_VOID({self.reason})'
        bits = ', '.join((f'{key}={value!r}' for key, value in sorted(self.detail.items())))
        return f'TERMINAL_CONTROL_VOID({self.reason}; {bits})'
    __str__ = __repr__

    def _no_arithmetic(self, *_args, **_kwargs):
        raise TypeError(f'arithmetic on {self!r}: this quantity has no value')
    __add__ = __radd__ = __sub__ = __rsub__ = _no_arithmetic
    __mul__ = __rmul__ = __truediv__ = __rtruediv__ = __float__ = _no_arithmetic

    def as_dict(self) -> dict[str, Any]:
        return {'__terminal_control_void__': self.reason, 'detail': _json_native(self.detail)}
_ARRAY_FIELDS = ('raw_estimate', 'estimate', 'beta', 'fold_betas', 'fold_covariance', 'fold_variance', 'fold_raw_estimates', 'fold_estimates', 'provider_mean', 'provider_tau2', 'provider_abs_error_bound', 'bias_abs_bound', 'fold_bias_abs_bound', 'identity_residual')

@dataclass(frozen=True)
class TerminalControlResult:
    """Immutable result and unthresholded diagnostics for one terminal control read."""
    schema_version: int
    method: str
    n_pairs: int
    n_coordinates: int
    guarded: bool
    guard_enabled: bool
    forced_beta_zero: bool
    fallback_reason: str | None
    raw_estimate: object
    estimate: object
    beta: object
    fold_betas: object
    fold_covariance: object
    fold_variance: object
    fold_raw_estimates: object
    fold_estimates: object
    provider_mean: object
    provider_tau2: object
    provider_abs_error_bound: object
    bias_abs_bound: object
    fold_bias_abs_bound: object
    training_indices: tuple[tuple[int, ...], ...]
    application_indices: tuple[tuple[int, ...], ...]
    identity_residual: object
    max_abs_identity_residual: object
    sample_digest: object
    record_digest: str | None
    void: TerminalControlVoid | None = None

    def __post_init__(self) -> None:
        for name in _ARRAY_FIELDS:
            value = getattr(self, name)
            if isinstance(value, np.ndarray):
                frozen = np.array(value, copy=True, order='C')
                frozen.setflags(write=False)
                object.__setattr__(self, name, frozen)
        object.__setattr__(self, 'training_indices', tuple((tuple((int(i) for i in part)) for part in self.training_indices)))
        object.__setattr__(self, 'application_indices', tuple((tuple((int(i) for i in part)) for part in self.application_indices)))

    def as_dict(self) -> dict[str, Any]:
        return _record_payload(self, include_digest=True)

def _json_native(value: Any) -> Any:
    if isinstance(value, TerminalControlVoid):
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

def _record_payload(record: TerminalControlResult, *, include_digest: bool) -> dict[str, Any]:
    payload = {'schema_version': int(record.schema_version), 'method': record.method, 'n_pairs': int(record.n_pairs), 'n_coordinates': int(record.n_coordinates), 'guarded': bool(record.guarded), 'guard_enabled': bool(record.guard_enabled), 'forced_beta_zero': bool(record.forced_beta_zero), 'fallback_reason': record.fallback_reason, 'raw_estimate': _json_native(record.raw_estimate), 'estimate': _json_native(record.estimate), 'beta': _json_native(record.beta), 'fold_betas': _json_native(record.fold_betas), 'fold_covariance': _json_native(record.fold_covariance), 'fold_variance': _json_native(record.fold_variance), 'fold_raw_estimates': _json_native(record.fold_raw_estimates), 'fold_estimates': _json_native(record.fold_estimates), 'provider_mean': _json_native(record.provider_mean), 'provider_tau2': _json_native(record.provider_tau2), 'provider_abs_error_bound': _json_native(record.provider_abs_error_bound), 'bias_abs_bound': _json_native(record.bias_abs_bound), 'fold_bias_abs_bound': _json_native(record.fold_bias_abs_bound), 'training_indices': _json_native(record.training_indices), 'application_indices': _json_native(record.application_indices), 'identity_residual': _json_native(record.identity_residual), 'max_abs_identity_residual': _json_native(record.max_abs_identity_residual), 'sample_digest': _json_native(record.sample_digest), 'void': _json_native(record.void)}
    if include_digest:
        payload['record_digest'] = record.record_digest
    return payload

def _seal(record: TerminalControlResult) -> TerminalControlResult:
    encoded = json.dumps(_record_payload(record, include_digest=False), sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    return replace(record, record_digest=hashlib.sha256(encoded).hexdigest())

def _void_record(reason: str, detail: Mapping[str, Any], *, method: str, n_pairs: int=0, n_coordinates: int=0) -> TerminalControlResult:
    void = TerminalControlVoid(reason, detail)
    return _seal(TerminalControlResult(schema_version=TERMINAL_CONTROL_SCHEMA_VERSION, method=str(method), n_pairs=int(n_pairs), n_coordinates=int(n_coordinates), guarded=False, guard_enabled=False, forced_beta_zero=False, fallback_reason=None, raw_estimate=void, estimate=void, beta=void, fold_betas=void, fold_covariance=void, fold_variance=void, fold_raw_estimates=void, fold_estimates=void, provider_mean=void, provider_tau2=void, provider_abs_error_bound=void, bias_abs_bound=void, fold_bias_abs_bound=void, training_indices=(), application_indices=(), identity_residual=void, max_abs_identity_residual=void, sample_digest=void, record_digest=None, void=void))

def _as_tape(z_pairs: Any, y_pairs: Any, method: str):
    try:
        z = np.asarray(z_pairs, dtype=np.float64)
        y = np.asarray(y_pairs, dtype=np.float64)
    except Exception as exc:
        return _void_record('invalid_tape_shape', {'error': str(exc)}, method=method)
    if z.ndim == 1:
        z = z[:, None]
    if y.ndim == 1:
        y = y[:, None]
    if z.ndim != 2 or y.ndim != 2:
        return _void_record('invalid_tape_shape', {'z_shape': tuple(z.shape), 'y_shape': tuple(y.shape)}, method=method)
    if z.shape != y.shape:
        return _void_record('tape_shape_mismatch', {'z_shape': tuple(z.shape), 'y_shape': tuple(y.shape)}, method=method, n_pairs=z.shape[0], n_coordinates=z.shape[1])
    p, d = z.shape
    if p == 0 or d == 0:
        return _void_record('empty_pair_tape', {'shape': tuple(z.shape)}, method=method, n_pairs=p, n_coordinates=d)
    if not np.all(np.isfinite(z)) or not np.all(np.isfinite(y)):
        return _void_record('non_finite_tape', {'shape': tuple(z.shape)}, method=method, n_pairs=p, n_coordinates=d)
    return (np.ascontiguousarray(z), np.ascontiguousarray(y))

def _vector(value: Any, d: int, *, shape_reason: str, finite_reason: str, method: str, n_pairs: int) -> np.ndarray | TerminalControlResult:
    try:
        a = np.asarray(value, dtype=np.float64)
    except Exception as exc:
        return _void_record(shape_reason, {'error': str(exc)}, method=method, n_pairs=n_pairs, n_coordinates=d)
    if a.ndim == 0:
        a = np.full(d, float(a), dtype=np.float64)
    elif a.shape == (d,):
        a = np.array(a, dtype=np.float64, copy=True)
    else:
        return _void_record(shape_reason, {'shape': tuple(a.shape), 'expected': (d,)}, method=method, n_pairs=n_pairs, n_coordinates=d)
    if not np.all(np.isfinite(a)):
        return _void_record(finite_reason, {'shape': tuple(a.shape)}, method=method, n_pairs=n_pairs, n_coordinates=d)
    return a

def _provider_inputs(provider_mean: Any, provider_tau2: Any, d: int, method: str, p: int):
    mean = _vector(provider_mean, d, shape_reason='invalid_provider_mean_shape', finite_reason='non_finite_provider_mean', method=method, n_pairs=p)
    if isinstance(mean, TerminalControlResult):
        return mean
    if provider_tau2 is None:
        return (mean, None)
    tau2 = _vector(provider_tau2, d, shape_reason='invalid_provider_tau2_shape', finite_reason='invalid_provider_tau2', method=method, n_pairs=p)
    if isinstance(tau2, TerminalControlResult):
        return tau2
    if np.any(tau2 < 0.0):
        return _void_record('invalid_provider_tau2', {'minimum': float(np.min(tau2))}, method=method, n_pairs=p, n_coordinates=d)
    return (mean, tau2)

def _partition(parts: Sequence[Sequence[int]], p: int, *, method: str, equal: bool):
    try:
        converted = tuple((tuple((int(i) for i in part)) for part in parts))
    except Exception as exc:
        return _void_record('invalid_partition', {'error': str(exc)}, method=method, n_pairs=p)
    if len(converted) != 2 or any((len(part) == 0 for part in converted)):
        return _void_record('invalid_partition', {'part_sizes': tuple((len(part) for part in converted))}, method=method, n_pairs=p)
    if any((len(set(part)) != len(part) for part in converted)):
        return _void_record('fold_overlap', {'where': 'within_fold'}, method=method, n_pairs=p)
    sets = tuple((set(part) for part in converted))
    if sets[0] & sets[1]:
        return _void_record('fold_overlap', {'indices': sorted(sets[0] & sets[1])}, method=method, n_pairs=p)
    if any((i < 0 or i >= p for part in converted for i in part)) or sets[0] | sets[1] != set(range(p)):
        return _void_record('fold_non_exhaustive', {'part_sizes': tuple((len(part) for part in converted))}, method=method, n_pairs=p)
    if equal and len(converted[0]) != len(converted[1]):
        return _void_record('unequal_fold_sizes', {'part_sizes': tuple((len(part) for part in converted))}, method=method, n_pairs=p)
    return converted

def _moments(z: np.ndarray, y: np.ndarray, indices: tuple[int, ...]):
    idx = np.asarray(indices, dtype=np.int64)
    zz = z[idx]
    yy = y[idx]
    zc = zz - np.mean(zz, axis=0)
    yc = yy - np.mean(yy, axis=0)
    return (np.mean(zc * yc, axis=0), np.mean(zc * zc, axis=0))

def _sample_digest(method: str, z: np.ndarray, y: np.ndarray, mean: np.ndarray, tau2: np.ndarray | None, training, application) -> str:
    h = hashlib.sha256()
    h.update(method.encode('utf-8'))
    for tag, value in ((b'Z', z), (b'Y', y), (b'M', mean)):
        a = np.ascontiguousarray(value)
        h.update(tag)
        h.update(a.dtype.str.encode('ascii'))
        h.update(json.dumps(a.shape, separators=(',', ':')).encode('ascii'))
        h.update(a.tobytes(order='C'))
    h.update(b'T:none' if tau2 is None else b'T:' + np.ascontiguousarray(tau2).tobytes())
    h.update(json.dumps([training, application], separators=(',', ':')).encode('ascii'))
    return h.hexdigest()

def _bound_fields(beta: np.ndarray, fold_betas: np.ndarray, tau2: np.ndarray | None, *, forced_beta_zero: bool):
    if tau2 is None:
        absent = TerminalControlVoid('missing_provider_error_bound')
        if forced_beta_zero or np.all(beta == 0.0):
            return (absent, absent, np.zeros_like(beta), np.zeros_like(fold_betas))
        return (absent, absent, absent, absent)
    absolute = np.sqrt(tau2)
    return (tau2, absolute, np.abs(beta) * absolute, np.abs(fold_betas) * absolute[None, :])

def _fit_beta(covariance: np.ndarray, variance: np.ndarray, application_count: int, tau2: np.ndarray | None, *, guarded: bool, force_beta_zero: bool):
    if force_beta_zero or (guarded and tau2 is None):
        return np.zeros_like(variance)
    penalty = float(application_count) * tau2 if guarded else 0.0
    return np.clip(covariance / (variance + penalty), 0.0, 1.0)

def fixed_beta_bias(beta: Any, provider_delta: Any):
    """Return the exact coordinatewise bias term ``beta * provider_delta``."""
    try:
        b, delta = np.broadcast_arrays(np.asarray(beta, dtype=np.float64), np.asarray(provider_delta, dtype=np.float64))
    except Exception as exc:
        return TerminalControlVoid('invalid_moment_shape', {'error': str(exc)})
    if not np.all(np.isfinite(b)) or not np.all(np.isfinite(delta)):
        return TerminalControlVoid('non_finite_moment_input')
    out = np.array(b * delta, copy=True)
    out.setflags(write=False)
    return out

def fixed_beta_mse_difference(beta: Any, covariance: Any, variance: Any, n_pairs: int, provider_delta: Any):
    """Return ``MSE(control)-MSE(raw)`` from the exact fixed-coefficient identity."""
    try:
        p = int(n_pairs)
    except Exception:
        return TerminalControlVoid('invalid_pair_count', {'n_pairs': repr(n_pairs)})
    if p <= 0:
        return TerminalControlVoid('invalid_pair_count', {'n_pairs': p})
    try:
        b, c, v, delta = np.broadcast_arrays(np.asarray(beta, dtype=np.float64), np.asarray(covariance, dtype=np.float64), np.asarray(variance, dtype=np.float64), np.asarray(provider_delta, dtype=np.float64))
    except Exception as exc:
        return TerminalControlVoid('invalid_moment_shape', {'error': str(exc)})
    if not all((np.all(np.isfinite(item)) for item in (b, c, v, delta))):
        return TerminalControlVoid('non_finite_moment_input')
    if np.any(v < 0.0):
        return TerminalControlVoid('non_finite_moment_input', {'negative_variance': True})
    out = np.array(b * (b * (v + p * delta * delta) - 2.0 * c) / p, copy=True)
    out.setflags(write=False)
    return out

def fixed_beta_identity(z_pairs: Any, y_pairs: Any, provider_mean: Any, beta: Any, *, provider_tau2: Any=None) -> TerminalControlResult:
    """Apply a caller-supplied fixed beta and report the exact identity residual."""
    method = 'fixed_beta'
    tape = _as_tape(z_pairs, y_pairs, method)
    if isinstance(tape, TerminalControlResult):
        return tape
    z, y = tape
    p, d = z.shape
    provider = _provider_inputs(provider_mean, provider_tau2, d, method, p)
    if isinstance(provider, TerminalControlResult):
        return provider
    mean, tau2 = provider
    b = _vector(beta, d, shape_reason='invalid_beta_shape', finite_reason='invalid_beta', method=method, n_pairs=p)
    if isinstance(b, TerminalControlResult):
        return b
    if np.any((b < 0.0) | (b > 1.0)):
        return _void_record('invalid_beta', {'minimum': float(np.min(b)), 'maximum': float(np.max(b))}, method=method, n_pairs=p, n_coordinates=d)
    all_indices = tuple(range(p))
    covariance, variance = _moments(z, y, all_indices)
    raw = np.mean(y, axis=0)
    estimate = np.mean(y - b[None, :] * z, axis=0) + b * mean
    replay = raw - b * (np.mean(z, axis=0) - mean)
    identity_residual = estimate - replay
    fold_betas = b[None, :]
    tau_field, absolute, bias_bound, fold_bias_bound = _bound_fields(b, fold_betas, tau2, forced_beta_zero=bool(np.all(b == 0.0)))
    provisional = TerminalControlResult(TERMINAL_CONTROL_SCHEMA_VERSION, method, p, d, guarded=tau2 is not None, guard_enabled=tau2 is not None, forced_beta_zero=bool(np.all(b == 0.0)), fallback_reason=None, raw_estimate=raw, estimate=estimate, beta=b, fold_betas=fold_betas, fold_covariance=covariance[None, :], fold_variance=variance[None, :], fold_raw_estimates=raw[None, :], fold_estimates=estimate[None, :], provider_mean=mean, provider_tau2=tau_field, provider_abs_error_bound=absolute, bias_abs_bound=bias_bound, fold_bias_abs_bound=fold_bias_bound, training_indices=((),), application_indices=(all_indices,), identity_residual=identity_residual, max_abs_identity_residual=float(np.max(np.abs(identity_residual))), sample_digest=_sample_digest(method, z, y, mean, tau2, ((),), (all_indices,)), record_digest=None, void=None)
    return _seal(provisional)

def crossfit_terminal_control(z_pairs: Any, y_pairs: Any, provider_mean: Any, *, provider_tau2: Any=None, guarded: bool=True, force_beta_zero: bool=False, folds: Sequence[Sequence[int]] | None=None) -> TerminalControlResult:
    """Two-fold control; each pair fold trains the beta used on the opposite fold."""
    method = 'crossfit_guarded' if guarded else 'crossfit_unguarded'
    if force_beta_zero:
        method = 'beta_zero'
    tape = _as_tape(z_pairs, y_pairs, method)
    if isinstance(tape, TerminalControlResult):
        return tape
    z, y = tape
    p, d = z.shape
    if p % 2:
        return _void_record('odd_pair_tape', {'n_pairs': p}, method=method, n_pairs=p, n_coordinates=d)
    if p < 4:
        return _void_record('undersized_pair_tape', {'n_pairs': p, 'minimum': 4}, method=method, n_pairs=p, n_coordinates=d)
    provider = _provider_inputs(provider_mean, provider_tau2, d, method, p)
    if isinstance(provider, TerminalControlResult):
        return provider
    mean, tau2 = provider
    if folds is None:
        parts = (tuple(range(0, p, 2)), tuple(range(1, p, 2)))
    else:
        parts = _partition(folds, p, method=method, equal=True)
        if isinstance(parts, TerminalControlResult):
            return parts
    training = (parts[0], parts[1])
    application = (parts[1], parts[0])
    moments = tuple((_moments(z, y, indices) for indices in training))
    covariance = np.stack([item[0] for item in moments])
    variance = np.stack([item[1] for item in moments])
    if np.any(variance == 0.0):
        where = np.argwhere(variance == 0.0)
        return _void_record('zero_training_variance', {'fold_coordinate': where.tolist()}, method=method, n_pairs=p, n_coordinates=d)
    fold_betas = np.stack([_fit_beta(covariance[i], variance[i], len(application[i]), tau2, guarded=guarded, force_beta_zero=force_beta_zero) for i in range(2)])
    fold_raw = np.stack([np.mean(y[np.asarray(part, dtype=np.int64)], axis=0) for part in application])
    fold_mean_z = np.stack([np.mean(z[np.asarray(part, dtype=np.int64)], axis=0) for part in application])
    fold_estimates = np.stack([np.mean(y[np.asarray(application[i], dtype=np.int64)] - fold_betas[i][None, :] * z[np.asarray(application[i], dtype=np.int64)], axis=0) + fold_betas[i] * mean for i in range(2)])
    raw = np.mean(y, axis=0)
    estimate = np.mean(fold_estimates, axis=0)
    beta = np.mean(fold_betas, axis=0)
    replay = np.mean(fold_raw - fold_betas * (fold_mean_z - mean[None, :]), axis=0)
    if force_beta_zero:
        estimate = raw.copy()
        replay = raw.copy()
        fold_estimates = fold_raw.copy()
    identity_residual = estimate - replay
    tau_field, absolute, bias_bound, fold_bias_bound = _bound_fields(beta, fold_betas, tau2, forced_beta_zero=force_beta_zero)
    missing_bound = guarded and tau2 is None and (not force_beta_zero)
    provisional = TerminalControlResult(TERMINAL_CONTROL_SCHEMA_VERSION, method, p, d, guarded=bool(guarded), guard_enabled=bool(guarded and tau2 is not None and (not force_beta_zero)), forced_beta_zero=bool(force_beta_zero), fallback_reason='missing_provider_error_bound' if missing_bound else None, raw_estimate=raw, estimate=estimate, beta=beta, fold_betas=fold_betas, fold_covariance=covariance, fold_variance=variance, fold_raw_estimates=fold_raw, fold_estimates=fold_estimates, provider_mean=mean, provider_tau2=tau_field, provider_abs_error_bound=absolute, bias_abs_bound=bias_bound, fold_bias_abs_bound=fold_bias_bound, training_indices=training, application_indices=application, identity_residual=identity_residual, max_abs_identity_residual=float(np.max(np.abs(identity_residual))), sample_digest=_sample_digest(method, z, y, mean, tau2, training, application), record_digest=None, void=None)
    return _seal(provisional)

def pilot_eval_terminal_control(z_pairs: Any, y_pairs: Any, provider_mean: Any, *, provider_tau2: Any=None, guarded: bool=True, force_beta_zero: bool=False, pilot_indices: Sequence[int] | None=None, evaluation_indices: Sequence[int] | None=None) -> TerminalControlResult:
    """First-25%-pilot/final-75%-evaluation control with independent application data."""
    method = 'pilot25_guarded' if guarded else 'pilot25_unguarded'
    if force_beta_zero:
        method = 'pilot25_beta_zero'
    tape = _as_tape(z_pairs, y_pairs, method)
    if isinstance(tape, TerminalControlResult):
        return tape
    z, y = tape
    p, d = z.shape
    if p % 4:
        return _void_record('invalid_pilot_split', {'n_pairs': p, 'divisor': 4}, method=method, n_pairs=p, n_coordinates=d)
    if p < 8:
        return _void_record('undersized_pair_tape', {'n_pairs': p, 'minimum': 8}, method=method, n_pairs=p, n_coordinates=d)
    provider = _provider_inputs(provider_mean, provider_tau2, d, method, p)
    if isinstance(provider, TerminalControlResult):
        return provider
    mean, tau2 = provider
    q = p // 4
    if pilot_indices is None and evaluation_indices is None:
        parts = (tuple(range(q)), tuple(range(q, p)))
    elif pilot_indices is None or evaluation_indices is None:
        return _void_record('invalid_pilot_split', {'note': 'both index sets are required'}, method=method, n_pairs=p, n_coordinates=d)
    else:
        parts = _partition((pilot_indices, evaluation_indices), p, method=method, equal=False)
        if isinstance(parts, TerminalControlResult):
            return parts
        if len(parts[0]) != q or len(parts[1]) != p - q:
            return _void_record('invalid_pilot_split', {'part_sizes': tuple(map(len, parts)), 'expected': (q, p - q)}, method=method, n_pairs=p, n_coordinates=d)
    training = (parts[0],)
    application = (parts[1],)
    covariance_one, variance_one = _moments(z, y, training[0])
    if np.any(variance_one == 0.0):
        return _void_record('zero_training_variance', {'coordinates': np.flatnonzero(variance_one == 0.0).tolist()}, method=method, n_pairs=p, n_coordinates=d)
    beta_one = _fit_beta(covariance_one, variance_one, len(application[0]), tau2, guarded=guarded, force_beta_zero=force_beta_zero)
    idx = np.asarray(application[0], dtype=np.int64)
    raw = np.mean(y[idx], axis=0)
    estimate = np.mean(y[idx] - beta_one[None, :] * z[idx], axis=0) + beta_one * mean
    replay = raw - beta_one * (np.mean(z[idx], axis=0) - mean)
    if force_beta_zero:
        estimate = raw.copy()
        replay = raw.copy()
    identity_residual = estimate - replay
    fold_betas = beta_one[None, :]
    tau_field, absolute, bias_bound, fold_bias_bound = _bound_fields(beta_one, fold_betas, tau2, forced_beta_zero=force_beta_zero)
    missing_bound = guarded and tau2 is None and (not force_beta_zero)
    provisional = TerminalControlResult(TERMINAL_CONTROL_SCHEMA_VERSION, method, p, d, guarded=bool(guarded), guard_enabled=bool(guarded and tau2 is not None and (not force_beta_zero)), forced_beta_zero=bool(force_beta_zero), fallback_reason='missing_provider_error_bound' if missing_bound else None, raw_estimate=raw, estimate=estimate, beta=beta_one, fold_betas=fold_betas, fold_covariance=covariance_one[None, :], fold_variance=variance_one[None, :], fold_raw_estimates=raw[None, :], fold_estimates=estimate[None, :], provider_mean=mean, provider_tau2=tau_field, provider_abs_error_bound=absolute, bias_abs_bound=bias_bound, fold_bias_abs_bound=fold_bias_bound, training_indices=training, application_indices=application, identity_residual=identity_residual, max_abs_identity_residual=float(np.max(np.abs(identity_residual))), sample_digest=_sample_digest(method, z, y, mean, tau2, training, application), record_digest=None, void=None)
    return _seal(provisional)

def beta_zero_terminal_control(z_pairs: Any, y_pairs: Any, provider_mean: Any, *, folds: Sequence[Sequence[int]] | None=None) -> TerminalControlResult:
    """Run the two-fold machinery with beta forced to zero and exact raw replay."""
    return crossfit_terminal_control(z_pairs, y_pairs, provider_mean, provider_tau2=None, guarded=True, force_beta_zero=True, folds=folds)
