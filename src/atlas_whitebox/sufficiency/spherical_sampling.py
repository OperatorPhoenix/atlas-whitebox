"""Target-free spherical sampling primitives for positively homogeneous maps.

The functions here only construct input tapes.  They know nothing about a model, backend, forward
pass, dataset, provider, or target.  Antithetic tapes always use the layout ``[base, -base]``.
Every source of randomness is explicit: callers must supply exactly one integer ``seed`` or one
``numpy.random.Generator``; the global RNG is never consulted.

The exact radial identity and its NumPy realization are deliberately separate.  In particular,
the Haar realization carries an explicit conservative QR charge.  A slow QR implementation can be
replaced without changing the chi-radius identity or the declared input law.
"""
from __future__ import annotations
from dataclasses import dataclass, field, replace
import hashlib
import json
import math
from types import MappingProxyType
from typing import Any, Mapping
import numpy as np
__all__ = ['SPHERICAL_SAMPLING_SCHEMA_VERSION', 'SphericalSamplingVoid', 'SphericalPrimitiveCost', 'SphericalSamplingRecord', 'SamplingReplayDiagnostics', 'HomogeneityIdentityRecord', 'chi_mean_radius', 'spherical_primitive_cost', 'gaussian_antithetic', 'sphere_antithetic', 'sphere_unpaired', 'haar_antithetic', 'replay_diagnostics', 'positive_homogeneity_identity']
SPHERICAL_SAMPLING_SCHEMA_VERSION = 1
_MODES = frozenset({'gaussian_antithetic', 'sphere_antithetic', 'sphere_unpaired', 'haar_antithetic'})
_VOID_REASONS = frozenset({'invalid_width', 'invalid_path_count', 'odd_path_count', 'unsupported_mode', 'invalid_randomness_source', 'invalid_seed', 'zero_direction_norm', 'non_finite_tape', 'diagnostic_not_applicable', 'invalid_record', 'identity_shape_mismatch', 'empty_identity_array', 'non_finite_identity_input', 'invalid_scale_shape', 'negative_scale'})

@dataclass(frozen=True)
class SphericalSamplingVoid:
    """Typed refusal/absence: falsy, printable, and never silently numeric."""
    reason: str
    detail: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.reason not in _VOID_REASONS:
            raise ValueError(f'unknown spherical-sampling VOID reason {self.reason!r}')
        object.__setattr__(self, 'detail', MappingProxyType(dict(self.detail)))

    def __bool__(self) -> bool:
        return False

    def __repr__(self) -> str:
        if not self.detail:
            return f'SPHERICAL_SAMPLING_VOID({self.reason})'
        bits = ', '.join((f'{k}={v!r}' for k, v in sorted(self.detail.items())))
        return f'SPHERICAL_SAMPLING_VOID({self.reason}; {bits})'
    __str__ = __repr__

    def _no_arithmetic(self, *_args, **_kwargs):
        raise TypeError(f'arithmetic on {self!r}: this quantity has no value')
    __add__ = __radd__ = __sub__ = __rsub__ = _no_arithmetic
    __mul__ = __rmul__ = __truediv__ = __rtruediv__ = __float__ = _no_arithmetic

    def as_dict(self) -> dict[str, Any]:
        return {'__spherical_sampling_void__': self.reason, 'detail': _json_native(self.detail)}

def _json_native(value: Any) -> Any:
    if isinstance(value, SphericalSamplingVoid):
        return value.as_dict()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _json_native(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_native(v) for v in value]
    if hasattr(value, 'as_dict'):
        return value.as_dict()
    return value

def _digest_json(value: Any) -> str:
    encoded = json.dumps(_json_native(value), sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()

def _array_digest(value: np.ndarray) -> str:
    a = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(a.dtype.str.encode('ascii'))
    h.update(b'|')
    h.update(json.dumps(a.shape, separators=(',', ':')).encode('ascii'))
    h.update(b'|')
    h.update(a.tobytes(order='C'))
    return h.hexdigest()

def _freeze_array(value: Any) -> np.ndarray:
    out = np.array(value, copy=True, order='C')
    out.setflags(write=False)
    return out

@dataclass(frozen=True)
class SphericalPrimitiveCost:
    """Conservative analytical cost of this NumPy tape realization.

    ``qr_ops`` uses four cubic operations per square block, conservatively covering Householder
    factorization plus explicit Q formation.  ``rng_ops`` charges 64 operations per generated
    normal variate.  These are realization charges, not claims about the semantic identity.
    """
    schema_version: int
    mode: str
    width: int
    n_paths: int
    independent_directions: int
    complete_haar_blocks: int
    remainder_directions: int
    normal_variates: int
    rng_ops: int
    norm_ops: int
    qr_ops: int
    sign_canonicalization_ops: int
    scale_ops: int
    antithetic_ops: int
    radius_ops: int
    total_ops: int
    qr_cost_model: str
    record_digest: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {name: _json_native(getattr(self, name)) for name in self.__dataclass_fields__}

def _seal_cost(record: SphericalPrimitiveCost) -> SphericalPrimitiveCost:
    payload = record.as_dict()
    payload.pop('record_digest')
    return replace(record, record_digest=_digest_json(payload))

@dataclass(frozen=True)
class SphericalSamplingRecord:
    """Immutable tape plus norm, orthogonality, RNG-state, and cost diagnostics."""
    schema_version: int
    method: str
    width: int
    n_paths: int
    independent_directions: int
    pair_layout: str
    randomness_source: str
    seed: int | None
    radius_mean: object
    samples: np.ndarray
    mean_row_norm: float
    max_unit_norm_residual: float
    max_fixed_radius_residual: object
    orthogonality_residual: object
    complete_haar_blocks: int
    remainder_directions: int
    minimum_canonical_r_diagonal: object
    base_draw_digest: str
    base_direction_digest: str
    canonicalization_digest: object
    rng_state_before_digest: str
    rng_state_after_digest: str
    tape_digest: str
    cost: SphericalPrimitiveCost
    record_digest: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, 'samples', _freeze_array(self.samples))

    def as_dict(self) -> dict[str, Any]:
        """Return digest-bound metadata; the tape itself is represented by shape/dtype/digest."""
        return _sampling_payload(self, include_digest=True)

def _sampling_payload(record: SphericalSamplingRecord, *, include_digest: bool) -> dict[str, Any]:
    payload = {'schema_version': record.schema_version, 'method': record.method, 'width': record.width, 'n_paths': record.n_paths, 'independent_directions': record.independent_directions, 'pair_layout': record.pair_layout, 'randomness_source': record.randomness_source, 'seed': record.seed, 'radius_mean': _json_native(record.radius_mean), 'samples': {'shape': list(record.samples.shape), 'dtype': record.samples.dtype.str, 'digest': record.tape_digest}, 'mean_row_norm': record.mean_row_norm, 'max_unit_norm_residual': record.max_unit_norm_residual, 'max_fixed_radius_residual': _json_native(record.max_fixed_radius_residual), 'orthogonality_residual': _json_native(record.orthogonality_residual), 'complete_haar_blocks': record.complete_haar_blocks, 'remainder_directions': record.remainder_directions, 'minimum_canonical_r_diagonal': _json_native(record.minimum_canonical_r_diagonal), 'base_draw_digest': record.base_draw_digest, 'base_direction_digest': record.base_direction_digest, 'canonicalization_digest': _json_native(record.canonicalization_digest), 'rng_state_before_digest': record.rng_state_before_digest, 'rng_state_after_digest': record.rng_state_after_digest, 'tape_digest': record.tape_digest, 'cost': record.cost.as_dict()}
    if include_digest:
        payload['record_digest'] = record.record_digest
    return payload

def _seal_sampling(record: SphericalSamplingRecord) -> SphericalSamplingRecord:
    return replace(record, record_digest=_digest_json(_sampling_payload(record, include_digest=False)))

@dataclass(frozen=True)
class SamplingReplayDiagnostics:
    """Exact comparison of two separately generated tapes; no stochastic threshold is applied."""
    schema_version: int
    configuration_match: bool
    rng_state_before_match: bool
    base_draw_match: bool
    base_direction_match: bool
    tape_match: bool
    max_abs_tape_difference: object
    first_tape_digest: str
    second_tape_digest: str
    record_digest: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {name: _json_native(getattr(self, name)) for name in self.__dataclass_fields__}

@dataclass(frozen=True)
class HomogeneityIdentityRecord:
    """Unthresholded residual of ``scaled_values = scales * base_values``."""
    schema_version: int
    shape: tuple[int, ...]
    scales: np.ndarray
    residual: np.ndarray
    per_leading_linf_residual: np.ndarray
    absolute_linf_residual: float
    comparison_scale: float
    scaled_relative_residual: float
    base_digest: str
    scaled_digest: str
    residual_digest: str
    record_digest: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, 'scales', _freeze_array(self.scales))
        object.__setattr__(self, 'residual', _freeze_array(self.residual))
        object.__setattr__(self, 'per_leading_linf_residual', _freeze_array(self.per_leading_linf_residual))

    def as_dict(self) -> dict[str, Any]:
        return _homogeneity_payload(self, include_digest=True)

def _homogeneity_payload(record: HomogeneityIdentityRecord, *, include_digest: bool):
    payload = {'schema_version': record.schema_version, 'shape': list(record.shape), 'scales': record.scales.tolist(), 'residual': {'shape': list(record.residual.shape), 'digest': record.residual_digest}, 'per_leading_linf_residual': record.per_leading_linf_residual.tolist(), 'absolute_linf_residual': record.absolute_linf_residual, 'comparison_scale': record.comparison_scale, 'scaled_relative_residual': record.scaled_relative_residual, 'base_digest': record.base_digest, 'scaled_digest': record.scaled_digest, 'residual_digest': record.residual_digest}
    if include_digest:
        payload['record_digest'] = record.record_digest
    return payload

def _positive_int(value: Any, reason: str) -> int | SphericalSamplingVoid:
    if isinstance(value, (bool, np.bool_)):
        return SphericalSamplingVoid(reason, {'value': repr(value)})
    try:
        converted = int(value)
    except Exception:
        return SphericalSamplingVoid(reason, {'value': repr(value)})
    try:
        exact_integer = bool(converted == value)
    except (TypeError, ValueError):
        exact_integer = False
    if converted <= 0 or not exact_integer:
        return SphericalSamplingVoid(reason, {'value': repr(value)})
    return converted

def chi_mean_radius(width: Any) -> float | SphericalSamplingVoid:
    """Return ``E[Chi_width]`` using a stable log-gamma ratio."""
    n = _positive_int(width, 'invalid_width')
    if isinstance(n, SphericalSamplingVoid):
        return n
    log_mean = 0.5 * math.log(2.0) + math.lgamma((n + 1.0) / 2.0) - math.lgamma(n / 2.0)
    return math.exp(log_mean)

def spherical_primitive_cost(mode: str, width: Any, n_paths: Any):
    """Return a conservative primitive-operation charge for one generated tape."""
    mode = str(mode)
    if mode not in _MODES:
        return SphericalSamplingVoid('unsupported_mode', {'mode': mode})
    n = _positive_int(width, 'invalid_width')
    if isinstance(n, SphericalSamplingVoid):
        return n
    paths = _positive_int(n_paths, 'invalid_path_count')
    if isinstance(paths, SphericalSamplingVoid):
        return paths
    if mode != 'sphere_unpaired' and paths % 2:
        return SphericalSamplingVoid('odd_path_count', {'n_paths': paths, 'mode': mode})
    independent = paths if mode == 'sphere_unpaired' else paths // 2
    blocks = independent // n if mode == 'haar_antithetic' else 0
    remainder = independent % n if mode == 'haar_antithetic' else 0
    normal_variates = independent * n
    rng_ops = 64 * normal_variates
    normalized = independent if mode in {'sphere_antithetic', 'sphere_unpaired'} else remainder
    norm_ops = 3 * normalized * n
    qr_ops = 4 * blocks * n ** 3
    sign_ops = blocks * (n + n * n)
    scale_ops = independent * n if mode != 'gaussian_antithetic' else 0
    antithetic_ops = independent * n if mode != 'sphere_unpaired' else 0
    radius_ops = 0 if mode == 'gaussian_antithetic' else 32
    total = rng_ops + norm_ops + qr_ops + sign_ops + scale_ops + antithetic_ops + radius_ops
    return _seal_cost(SphericalPrimitiveCost(SPHERICAL_SAMPLING_SCHEMA_VERSION, mode, n, paths, independent, blocks, remainder, normal_variates, rng_ops, norm_ops, qr_ops, sign_ops, scale_ops, antithetic_ops, radius_ops, total, 'conservative: 4*n^3 per square QR block (factorization plus explicit Q)'))

def _rng_source(seed: Any, rng: Any):
    if (seed is None) == (rng is None):
        return SphericalSamplingVoid('invalid_randomness_source', {'requirement': 'exactly one of seed or rng'})
    if rng is not None:
        if not isinstance(rng, np.random.Generator):
            return SphericalSamplingVoid('invalid_randomness_source', {'rng_type': type(rng).__name__})
        return (rng, 'generator', None)
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        return SphericalSamplingVoid('invalid_seed', {'seed': repr(seed)})
    seed_int = int(seed)
    if seed_int < 0:
        return SphericalSamplingVoid('invalid_seed', {'seed': seed_int})
    try:
        return (np.random.default_rng(seed_int), 'integer_seed', seed_int)
    except Exception as exc:
        return SphericalSamplingVoid('invalid_seed', {'seed': seed_int, 'error': str(exc)})

def _normalise(rows: np.ndarray):
    norms = np.linalg.norm(rows, axis=1)
    if np.any(norms == 0.0) or not np.all(np.isfinite(norms)):
        return SphericalSamplingVoid('zero_direction_norm', {'indices': np.flatnonzero(norms == 0.0).tolist()})
    return rows / norms[:, None]

def _sample(mode: str, width: Any, n_paths: Any, *, seed: Any=None, rng: Any=None):
    cost = spherical_primitive_cost(mode, width, n_paths)
    if isinstance(cost, SphericalSamplingVoid):
        return cost
    source = _rng_source(seed, rng)
    if isinstance(source, SphericalSamplingVoid):
        return source
    generator, randomness_source, seed_value = source
    before = _digest_json(generator.bit_generator.state)
    n = cost.width
    independent = cost.independent_directions
    radius = chi_mean_radius(n)
    not_applicable = SphericalSamplingVoid('diagnostic_not_applicable', {'mode': mode})
    canonical_signs: list[np.ndarray] = []
    orthogonality = not_applicable
    minimum_diagonal: object = not_applicable
    try:
        if mode in {'gaussian_antithetic', 'sphere_antithetic', 'sphere_unpaired'}:
            draws = generator.standard_normal((independent, n))
            directions = _normalise(draws)
            if isinstance(directions, SphericalSamplingVoid):
                return directions
            if mode == 'gaussian_antithetic':
                base = draws
            else:
                base = float(radius) * directions
        else:
            draw_parts: list[np.ndarray] = []
            direction_parts: list[np.ndarray] = []
            orthogonal_residuals: list[float] = []
            canonical_diagonals: list[np.ndarray] = []
            for _ in range(cost.complete_haar_blocks):
                draws_block = generator.standard_normal((n, n))
                q, r = np.linalg.qr(draws_block)
                signs = np.where(np.diag(r) < 0.0, -1.0, 1.0)
                q = q * signs[None, :]
                canonical_diag = np.diag(r) * signs
                draw_parts.append(draws_block)
                direction_parts.append(q)
                canonical_signs.append(signs)
                canonical_diagonals.append(canonical_diag)
                orthogonal_residuals.append(float(np.linalg.norm(q.T @ q - np.eye(n), ord=np.inf)))
            if cost.remainder_directions:
                remainder_draws = generator.standard_normal((cost.remainder_directions, n))
                remainder_directions = _normalise(remainder_draws)
                if isinstance(remainder_directions, SphericalSamplingVoid):
                    return remainder_directions
                draw_parts.append(remainder_draws)
                direction_parts.append(remainder_directions)
            draws = np.concatenate(draw_parts, axis=0)
            directions = np.concatenate(direction_parts, axis=0)
            base = float(radius) * directions
            orthogonality = max(orthogonal_residuals, default=0.0)
            minimum_diagonal = min((float(np.min(v)) for v in canonical_diagonals), default=0.0)
    except Exception as exc:
        return SphericalSamplingVoid('non_finite_tape', {'mode': mode, 'error': str(exc)})
    samples = base if mode == 'sphere_unpaired' else np.concatenate((base, -base), axis=0)
    if samples.shape != (cost.n_paths, n) or not np.all(np.isfinite(samples)):
        return SphericalSamplingVoid('non_finite_tape', {'shape': tuple(samples.shape), 'expected': (cost.n_paths, n)})
    direction_norms = np.linalg.norm(directions, axis=1)
    unit_residual = float(np.max(np.abs(direction_norms - 1.0)))
    row_norms = np.linalg.norm(samples, axis=1)
    fixed_residual: object = not_applicable
    if mode != 'gaussian_antithetic':
        fixed_residual = float(np.max(np.abs(row_norms - float(radius))))
    after = _digest_json(generator.bit_generator.state)
    signs_digest: object = not_applicable
    if canonical_signs:
        signs_digest = _array_digest(np.concatenate(canonical_signs))
    record = SphericalSamplingRecord(SPHERICAL_SAMPLING_SCHEMA_VERSION, mode, n, cost.n_paths, independent, 'unpaired' if mode == 'sphere_unpaired' else '[base,-base]', randomness_source, seed_value, not_applicable if mode == 'gaussian_antithetic' else radius, samples, float(np.mean(row_norms)), unit_residual, fixed_residual, orthogonality, cost.complete_haar_blocks, cost.remainder_directions, minimum_diagonal, _array_digest(draws), _array_digest(directions), signs_digest, before, after, _array_digest(samples), cost)
    return _seal_sampling(record)

def gaussian_antithetic(width: Any, n_paths: Any, *, seed: Any=None, rng: Any=None):
    """Draw ``N/2`` Gaussian rows and return the tape ``[G,-G]``."""
    return _sample('gaussian_antithetic', width, n_paths, seed=seed, rng=rng)

def sphere_antithetic(width: Any, n_paths: Any, *, seed: Any=None, rng: Any=None):
    """Draw common Gaussian directions and return fixed-chi-mean-radius antithetic rows."""
    return _sample('sphere_antithetic', width, n_paths, seed=seed, rng=rng)

def sphere_unpaired(width: Any, n_paths: Any, *, seed: Any=None, rng: Any=None):
    """Draw ``N`` independent fixed-chi-mean-radius spherical rows without their negatives."""
    return _sample('sphere_unpaired', width, n_paths, seed=seed, rng=rng)

def haar_antithetic(width: Any, n_paths: Any, *, seed: Any=None, rng: Any=None):
    """Return canonicalized Haar blocks and the frozen independent-sphere remainder, antithetically."""
    return _sample('haar_antithetic', width, n_paths, seed=seed, rng=rng)

def replay_diagnostics(first: Any, second: Any):
    """Compare two sampler records exactly; different seeds are allowed and should change the tape."""
    if not isinstance(first, SphericalSamplingRecord) or not isinstance(second, SphericalSamplingRecord):
        return SphericalSamplingVoid('invalid_record', {'first': type(first).__name__, 'second': type(second).__name__})
    configuration = (first.method, first.width, first.n_paths) == (second.method, second.width, second.n_paths)
    difference: object
    if first.samples.shape == second.samples.shape:
        difference = float(np.max(np.abs(first.samples - second.samples)))
    else:
        difference = SphericalSamplingVoid('diagnostic_not_applicable', {'first_shape': first.samples.shape, 'second_shape': second.samples.shape})
    provisional = SamplingReplayDiagnostics(SPHERICAL_SAMPLING_SCHEMA_VERSION, configuration, first.rng_state_before_digest == second.rng_state_before_digest, first.base_draw_digest == second.base_draw_digest, first.base_direction_digest == second.base_direction_digest, first.tape_digest == second.tape_digest and np.array_equal(first.samples, second.samples), difference, first.tape_digest, second.tape_digest)
    payload = provisional.as_dict()
    payload.pop('record_digest')
    return replace(provisional, record_digest=_digest_json(payload))

def positive_homogeneity_identity(base_values: Any, scaled_values: Any, scales: Any):
    """Read the identity ``f(a*x)=a*f(x)`` from caller-supplied arrays only.

    A scalar scale applies everywhere.  A one-dimensional scale array of length ``shape[0]`` is
    broadcast across each leading sample's remaining coordinates.  No tolerance or pass/fail
    verdict is applied here.
    """
    try:
        base = np.asarray(base_values, dtype=np.float64)
        scaled = np.asarray(scaled_values, dtype=np.float64)
    except Exception as exc:
        return SphericalSamplingVoid('identity_shape_mismatch', {'error': str(exc)})
    if base.shape != scaled.shape:
        return SphericalSamplingVoid('identity_shape_mismatch', {'base': base.shape, 'scaled': scaled.shape})
    if base.size == 0:
        return SphericalSamplingVoid('empty_identity_array', {'shape': base.shape})
    if not np.all(np.isfinite(base)) or not np.all(np.isfinite(scaled)):
        return SphericalSamplingVoid('non_finite_identity_input', {'shape': base.shape})
    try:
        scale = np.asarray(scales, dtype=np.float64)
    except Exception as exc:
        return SphericalSamplingVoid('invalid_scale_shape', {'error': str(exc)})
    if scale.ndim == 0:
        scale_broadcast = np.full(base.shape, float(scale), dtype=np.float64)
        stored_scale = scale.reshape(())
    elif base.ndim >= 1 and scale.shape == (base.shape[0],):
        reshape = scale.shape + (1,) * (base.ndim - 1)
        scale_broadcast = np.broadcast_to(scale.reshape(reshape), base.shape)
        stored_scale = scale
    else:
        try:
            scale_broadcast = np.broadcast_to(scale, base.shape)
            stored_scale = scale
        except ValueError:
            return SphericalSamplingVoid('invalid_scale_shape', {'scale': scale.shape, 'values': base.shape})
    if not np.all(np.isfinite(scale_broadcast)):
        return SphericalSamplingVoid('non_finite_identity_input', {'where': 'scales'})
    if np.any(scale_broadcast < 0.0):
        return SphericalSamplingVoid('negative_scale', {'minimum': float(np.min(scale_broadcast))})
    residual = scaled - scale_broadcast * base
    if base.ndim <= 1:
        per_leading = np.abs(residual).reshape(-1)
    else:
        per_leading = np.max(np.abs(residual), axis=tuple(range(1, base.ndim)))
    absolute = float(np.max(np.abs(residual)))
    comparison = max(1.0, float(np.max(np.abs(scaled))))
    provisional = HomogeneityIdentityRecord(SPHERICAL_SAMPLING_SCHEMA_VERSION, tuple(base.shape), stored_scale, residual, per_leading, absolute, comparison, absolute / comparison, _array_digest(base), _array_digest(scaled), _array_digest(residual))
    return replace(provisional, record_digest=_digest_json(_homogeneity_payload(provisional, include_digest=False)))
