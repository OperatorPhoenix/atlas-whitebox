"""Typed physical-direction certificates for the ``[185]`` acquisition seam.

This module is deliberately pure-array.  It does not open a model, a bank, or an outcome artifact.
It prepares a prediction *before* a native read and then checks three distinct identities:

``direction_to_source @ d == x``
    the declared physical ``d -> x`` coordinate map recovers the source coordinate;
``source_to_write @ x == d``
    the source coordinate reconstructs the declared delivered write direction; and
``source_to_delivery @ (orientation * dose * x) == actual_full_delivery``
    the complete declared delivery (not a retained/top-b truncation) is recovered.

The paired native wrapper lives in :mod:`atlas_whitebox.construct.g185_direction`.  This file only
certifies arrays supplied by that wrapper.  Every evidential equality is exact after the declared
``float64_identity_v1`` canonicalization: tolerance is zero and a non-zero residual raises.  The
reader is capability/plant grade.  It does not produce a natural ``[185]`` value, susceptibility,
guard, reset, outcome join, or experiment result.
"""
from __future__ import annotations
import hashlib
import json
import math
from typing import Any, Iterable, Mapping, Sequence
import numpy as np
SCHEMA_VERSION = 'atlas-g185-direction-certificate-v1'
SOURCE_FRAME_VERSION = 'atlas-g185-source-frame-v1'
DIRECTION_FRAME_VERSION = 'atlas-g185-direction-frame-v1'
NATIVE_PROVENANCE_VERSION = 'atlas-g185-native-provenance-v1'
CANONICALIZATION = {'name': 'float64_identity_v1', 'definition': 'finite C-contiguous IEEE-754 float64 arrays; native byte order is normalized to little endian; signed zero is normalized to +0; no rounding or tolerance'}
_PREDICTION_KEYS = frozenset({'schema_version', 'source_frame_id', 'direction_frame_id', 'write_frame_id', 'delivery_frame_id', 'source_axis_ids', 'write_axis_ids', 'delivery_axis_ids', 'dose_magnitude', 'orientation', 'canonicalization', 'source_to_write', 'direction_to_source', 'source_coordinate', 'reconstructed_direction', 'source_to_delivery', 'expected_write_delta', 'expected_full_delivery', 'source_structural_zero_mask', 'write_structural_zero_mask', 'delivery_structural_zero_mask', 'realized_source_support_mask', 'realized_write_support_mask', 'realized_delivery_support_mask', 'd_to_x_residual', 'x_to_d_residual', 'source_to_write_digest', 'direction_to_source_digest', 'source_to_delivery_digest', 'prediction_digest'})
_SOURCE_FRAME_KEYS = frozenset({'schema_version', 'source_frame_id', 'model_config_digest', 'weights_digest', 'tokenizer_digest', 'prefix_digest', 'read_position', 'site_convention', 'source_basis_digest', 'construction_code_digest', 'source_frame_digest'})
_DIRECTION_FRAME_KEYS = frozenset({'schema_version', 'direction_frame_id', 'direction_id', 'source_frame_digest', 'endpoint_weights_digest', 'endpoint_prefix_digest', 'pair_kind', 'construction_class', 'construction_seed', 'dose_magnitude', 'orientation', 'dose_units', 'source_write_ref', 'full_delivery_ref', 'prediction_digest', 'direction_frame_digest'})
_NATIVE_PROVENANCE_KEYS = frozenset({'schema_version', 'backend_id', 'backend_version', 'backend_module_digest', 'backend_implementation_digest', 'baseline_weights_digest', 'endpoint_weights_digest', 'baseline_prefix_digest', 'endpoint_prefix_digest', 'source_write_ref', 'full_delivery_ref', 'baseline_write_closure_residual', 'endpoint_write_closure_residual', 'native_provenance_digest'})
_SOURCE_SITE_KEYS = frozenset({'backend_id', 'backend_version', 'backend_module_digest', 'backend_implementation_digest', 'read_contract', 'pair_kind', 'source_write_ref', 'full_delivery_ref'})
_PAIR_KINDS = frozenset({'SAME_WEIGHTS_INPUT_PAIR', 'PAIRED_IMMUTABLE_WEIGHTS'})

class G185DirectionFailure(RuntimeError):
    """Fail-closed error carrying the binding G185 disposition code and level."""

    def __init__(self, code: str, message: str, *, level: str='ABORT') -> None:
        self.code = str(code)
        self.level = str(level)
        super().__init__(f'{self.level} {self.code}: {message}')

def _fail(code: str, message: str, *, level: str='ABORT') -> None:
    raise G185DirectionFailure(code, message, level=level)

def _require_id(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail('A_PROVENANCE_MISMATCH', f'{name} must be a non-empty string')
    return value.strip()

def _require_sha256(name: str, value: Any) -> str:
    value = _require_id(name, value).lower()
    if len(value) != 64 or any((c not in '0123456789abcdef' for c in value)):
        _fail('A_PROVENANCE_MISMATCH', f'{name} must be a 64-hex SHA-256 digest')
    return value

def _strict_keys(name: str, value: Any, required: frozenset[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail('A_PROVENANCE_MISMATCH', f'{name} must be a mapping')
    keys = set(value)
    missing, extra = (required - keys, keys - required)
    if missing or extra:
        _fail('A_PROVENANCE_MISMATCH', f'{name} schema mismatch: missing={sorted(missing)}, extra={sorted(extra)}')
    return value

def _require_exact_zero(name: str, value: Any) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        _fail('A_PROVENANCE_MISMATCH', f'{name} must be numeric exact zero')
    value = float(value)
    if not math.isfinite(value) or value != 0.0:
        _fail('A_NATIVE_RESIDUAL_NONZERO', f'{name} must equal exact zero, got {value!r}')
    return 0.0

def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            _fail('A_PROVENANCE_MISMATCH', 'non-finite metadata is not canonical')
        return value
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                _fail('A_PROVENANCE_MISMATCH', 'canonical metadata mappings require string keys')
            out[key] = _jsonable(item)
        return out
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    _fail('A_PROVENANCE_MISMATCH', f'unsupported canonical metadata type {type(value).__name__}')

def _canonical_array(name: str, value: Any, *, ndim: int | None=None) -> np.ndarray:
    raw = np.asarray(value)
    if raw.dtype.kind not in 'biuf':
        _fail('A_PROVENANCE_MISMATCH', f'{name} must be a numeric or boolean array')
    if ndim is not None and raw.ndim != ndim:
        _fail('A_PROVENANCE_MISMATCH', f'{name} must have rank {ndim}, got shape {raw.shape}')
    if raw.dtype.kind == 'f':
        out = np.asarray(raw, dtype='<f8', order='C').copy()
        if not np.all(np.isfinite(out)):
            _fail('A_PROVENANCE_MISMATCH', f'{name} contains a non-finite value')
        out[out == 0.0] = 0.0
    elif raw.dtype.kind == 'b':
        out = np.asarray(raw, dtype=np.uint8, order='C').copy()
    elif raw.dtype.kind == 'u':
        out = np.asarray(raw, dtype='<u8', order='C').copy()
    else:
        out = np.asarray(raw, dtype='<i8', order='C').copy()
    return np.ascontiguousarray(out)

def canonical_sha256(label: str, *, arrays: Iterable[tuple[str, Any]]=(), fields: Any=()) -> str:
    """Hash named arrays plus canonical JSON metadata without pickle or platform endianness.

    Array names, normalized dtypes, and shapes are in the preimage.  This is intentionally small and
    local to the capability; it is not an artifact serializer or a replacement for the G185 envelope.
    """
    label = _require_id('digest label', label)
    h = hashlib.sha256()
    h.update(label.encode('utf-8') + b'\x00')
    for name, value in arrays:
        name = _require_id('array name', name)
        arr = _canonical_array(name, value)
        header = {'name': name, 'dtype': arr.dtype.str, 'shape': list(arr.shape)}
        h.update(json.dumps(header, sort_keys=True, separators=(',', ':')).encode('utf-8'))
        h.update(b'\x00')
        h.update(arr.tobytes(order='C'))
        h.update(b'\x00')
    meta = json.dumps(_jsonable(fields), sort_keys=True, separators=(',', ':'), ensure_ascii=True)
    h.update(meta.encode('utf-8'))
    return h.hexdigest()

def _axis_ids(name: str, values: Sequence[str], size: int) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        _fail('A_PROVENANCE_MISMATCH', f'{name} must be a sequence of axis IDs')
    ids = tuple((_require_id(f'{name}[{i}]', value) for i, value in enumerate(values)))
    if len(ids) != size:
        _fail('A_PROVENANCE_MISMATCH', f'{name} has {len(ids)} IDs for axis of size {size}')
    if len(set(ids)) != len(ids):
        _fail('A_PROVENANCE_MISMATCH', f'{name} contains duplicate IDs')
    return ids

def _max_abs(value: np.ndarray) -> float:
    return float(np.max(np.abs(value), initial=0.0))

def _exact_residual(expected: np.ndarray, actual: np.ndarray) -> tuple[float, bool]:
    delta = np.asarray(expected, np.float64) - np.asarray(actual, np.float64)
    return (_max_abs(delta), bool(np.count_nonzero(delta) == 0))

def _validate_source_write_ref(value: Any) -> dict[str, Any]:
    ref = _strict_keys('source_write_ref', value, frozenset({'kind', 'key', 'position'}))
    if ref['kind'] != 'write':
        _fail('A_PROVENANCE_MISMATCH', "source_write_ref.kind must equal 'write'")
    key = ref['key']
    if isinstance(key, tuple):
        key = list(key)
    if not isinstance(key, (str, list)) or (isinstance(key, list) and (not key)):
        _fail('A_PROVENANCE_MISMATCH', 'source_write_ref.key must be a string or non-empty list')
    if isinstance(key, list) and any((isinstance(v, bool) or not isinstance(v, (str, int)) for v in key)):
        _fail('A_PROVENANCE_MISMATCH', 'source_write_ref.key entries must be strings/integers')
    position = ref['position']
    if isinstance(position, bool) or not isinstance(position, (int, np.integer)) or int(position) < 0:
        _fail('A_PROVENANCE_MISMATCH', 'source_write_ref.position must be non-negative integer')
    return {'kind': 'write', 'key': key, 'position': int(position)}

def _validate_full_delivery_ref(value: Any) -> dict[str, Any]:
    ref = _strict_keys('full_delivery_ref', value, frozenset({'kind', 'position', 'completeness'}))
    if ref['kind'] != 'resid_final' or ref['completeness'] != 'FULL_NATIVE_VECTOR':
        _fail('A_PROVENANCE_MISMATCH', 'full_delivery_ref must be the unprojected resid_final/FULL_NATIVE_VECTOR')
    position = ref['position']
    if isinstance(position, bool) or not isinstance(position, (int, np.integer)) or int(position) < 0:
        _fail('A_PROVENANCE_MISMATCH', 'full_delivery_ref.position must be non-negative integer')
    return {'kind': 'resid_final', 'position': int(position), 'completeness': 'FULL_NATIVE_VECTOR'}

def _validate_site_convention(value: Any) -> dict[str, Any]:
    site = _strict_keys('site_convention', value, _SOURCE_SITE_KEYS)
    pair_kind = _require_id('site_convention.pair_kind', site['pair_kind'])
    if pair_kind not in _PAIR_KINDS:
        _fail('A_PROVENANCE_MISMATCH', 'site_convention.pair_kind is unsupported')
    return {'backend_id': _require_id('site_convention.backend_id', site['backend_id']), 'backend_version': _require_id('site_convention.backend_version', site['backend_version']), 'backend_module_digest': _require_sha256('site_convention.backend_module_digest', site['backend_module_digest']), 'backend_implementation_digest': _require_sha256('site_convention.backend_implementation_digest', site['backend_implementation_digest']), 'read_contract': _require_id('site_convention.read_contract', site['read_contract']), 'pair_kind': pair_kind, 'source_write_ref': _validate_source_write_ref(site['source_write_ref']), 'full_delivery_ref': _validate_full_delivery_ref(site['full_delivery_ref'])}

def build_source_frame(*, source_frame_id: str, model_config_digest: str, weights_digest: str, tokenizer_digest: str, prefix_digest: str, read_position: int, site_convention: Mapping[str, Any], source_basis_digest: str, construction_code_digest: str, expected_digest: str | None=None) -> dict[str, Any]:
    """Build the complete immutable baseline source-frame identity required by G185."""
    source_frame_id = _require_id('source_frame_id', source_frame_id)
    if isinstance(read_position, (bool, np.bool_)) or not isinstance(read_position, (int, np.integer)) or int(read_position) < 0:
        _fail('A_PROVENANCE_MISMATCH', 'read_position must be a resolved non-negative integer')
    definition = {'schema_version': SOURCE_FRAME_VERSION, 'source_frame_id': source_frame_id, 'model_config_digest': _require_sha256('model_config_digest', model_config_digest), 'weights_digest': _require_sha256('weights_digest', weights_digest), 'tokenizer_digest': _require_sha256('tokenizer_digest', tokenizer_digest), 'prefix_digest': _require_sha256('prefix_digest', prefix_digest), 'read_position': int(read_position), 'site_convention': _validate_site_convention(site_convention), 'source_basis_digest': _require_sha256('source_basis_digest', source_basis_digest), 'construction_code_digest': _require_sha256('construction_code_digest', construction_code_digest)}
    digest = canonical_sha256(SOURCE_FRAME_VERSION, fields=definition)
    if expected_digest is not None and _require_sha256('expected source-frame digest', expected_digest) != digest:
        _fail('A_PROVENANCE_MISMATCH', f'source-frame digest mismatch: expected {expected_digest}, got {digest}')
    return validate_source_frame({**definition, 'source_frame_digest': digest})

def validate_source_frame(record: Mapping[str, Any]) -> dict[str, Any]:
    """Strictly replay a source frame; missing, extra, or mistyped fields are provenance RED."""
    frame = _strict_keys('source_frame', record, _SOURCE_FRAME_KEYS)
    if frame['schema_version'] != SOURCE_FRAME_VERSION:
        _fail('A_PROVENANCE_MISMATCH', 'source_frame schema_version mismatch')
    read_position = frame['read_position']
    if isinstance(read_position, bool) or not isinstance(read_position, (int, np.integer)) or int(read_position) < 0:
        _fail('A_PROVENANCE_MISMATCH', 'source_frame.read_position must be non-negative integer')
    definition = {'schema_version': SOURCE_FRAME_VERSION, 'source_frame_id': _require_id('source_frame_id', frame['source_frame_id']), 'model_config_digest': _require_sha256('model_config_digest', frame['model_config_digest']), 'weights_digest': _require_sha256('weights_digest', frame['weights_digest']), 'tokenizer_digest': _require_sha256('tokenizer_digest', frame['tokenizer_digest']), 'prefix_digest': _require_sha256('prefix_digest', frame['prefix_digest']), 'read_position': int(read_position), 'site_convention': _validate_site_convention(frame['site_convention']), 'source_basis_digest': _require_sha256('source_basis_digest', frame['source_basis_digest']), 'construction_code_digest': _require_sha256('construction_code_digest', frame['construction_code_digest'])}
    retained = _require_sha256('source_frame_digest', frame['source_frame_digest'])
    replayed = canonical_sha256(SOURCE_FRAME_VERSION, fields=definition)
    if retained != replayed:
        _fail('A_PROVENANCE_MISMATCH', 'source_frame digest does not replay')
    return {**definition, 'source_frame_digest': retained}

def build_direction_frame(*, direction_frame_id: str, direction_id: str, source_frame_digest: str, endpoint_weights_digest: str, endpoint_prefix_digest: str, pair_kind: str, construction_class: str, construction_seed: int | str, dose_magnitude: float, orientation: int, dose_units: str, source_write_ref: Mapping[str, Any], full_delivery_ref: Mapping[str, Any], prediction_digest: str, expected_digest: str | None=None) -> dict[str, Any]:
    """Build the endpoint/direction frame, separate from the immutable baseline source frame."""
    if isinstance(dose_magnitude, (bool, np.bool_)) or not isinstance(dose_magnitude, (int, float, np.integer, np.floating)):
        _fail('A_PROVENANCE_MISMATCH', 'dose_magnitude must be numeric')
    dose_magnitude = float(dose_magnitude)
    if not math.isfinite(dose_magnitude) or dose_magnitude <= 0.0:
        _fail('A_PROVENANCE_MISMATCH', 'dose_magnitude must be finite and strictly positive')
    if isinstance(orientation, (bool, np.bool_)) or not isinstance(orientation, (int, np.integer)) or int(orientation) not in (-1, 1):
        _fail('A_PROVENANCE_MISMATCH', 'orientation must be -1 or +1')
    if isinstance(construction_seed, (bool, np.bool_)) or not isinstance(construction_seed, (int, str, np.integer)):
        _fail('A_PROVENANCE_MISMATCH', 'construction_seed must be an integer or string identity')
    pair_kind = _require_id('pair_kind', pair_kind)
    if pair_kind not in _PAIR_KINDS:
        _fail('A_PROVENANCE_MISMATCH', 'direction_frame.pair_kind is unsupported')
    source_ref = _validate_source_write_ref(source_write_ref)
    delivery_ref = _validate_full_delivery_ref(full_delivery_ref)
    definition = {'schema_version': DIRECTION_FRAME_VERSION, 'direction_frame_id': _require_id('direction_frame_id', direction_frame_id), 'direction_id': _require_id('direction_id', direction_id), 'source_frame_digest': _require_sha256('source_frame_digest', source_frame_digest), 'endpoint_weights_digest': _require_sha256('endpoint_weights_digest', endpoint_weights_digest), 'endpoint_prefix_digest': _require_sha256('endpoint_prefix_digest', endpoint_prefix_digest), 'pair_kind': _require_id('pair_kind', pair_kind), 'construction_class': _require_id('construction_class', construction_class), 'construction_seed': int(construction_seed) if isinstance(construction_seed, np.integer) else construction_seed, 'dose_magnitude': dose_magnitude, 'orientation': int(orientation), 'dose_units': _require_id('dose_units', dose_units), 'source_write_ref': source_ref, 'full_delivery_ref': delivery_ref, 'prediction_digest': _require_sha256('prediction_digest', prediction_digest)}
    digest = canonical_sha256(DIRECTION_FRAME_VERSION, fields=definition)
    if expected_digest is not None and _require_sha256('expected direction-frame digest', expected_digest) != digest:
        _fail('A_PROVENANCE_MISMATCH', f'direction-frame digest mismatch: expected {expected_digest}, got {digest}')
    return validate_direction_frame({**definition, 'direction_frame_digest': digest})

def validate_direction_frame(record: Mapping[str, Any]) -> dict[str, Any]:
    """Strictly replay an endpoint/direction frame."""
    frame = _strict_keys('direction_frame', record, _DIRECTION_FRAME_KEYS)
    if frame['schema_version'] != DIRECTION_FRAME_VERSION:
        _fail('A_PROVENANCE_MISMATCH', 'direction_frame schema_version mismatch')
    dose = frame['dose_magnitude']
    if isinstance(dose, bool) or not isinstance(dose, (int, float, np.integer, np.floating)):
        _fail('A_PROVENANCE_MISMATCH', 'direction_frame.dose_magnitude must be numeric')
    dose = float(dose)
    if not math.isfinite(dose) or dose <= 0.0:
        _fail('A_PROVENANCE_MISMATCH', 'direction_frame.dose_magnitude must be positive finite')
    orientation = frame['orientation']
    if isinstance(orientation, bool) or not isinstance(orientation, (int, np.integer)) or int(orientation) not in (-1, 1):
        _fail('A_PROVENANCE_MISMATCH', 'direction_frame.orientation must be exact -1/+1')
    seed = frame['construction_seed']
    if isinstance(seed, bool) or not isinstance(seed, (int, str, np.integer)):
        _fail('A_PROVENANCE_MISMATCH', 'direction_frame.construction_seed has invalid type')
    pair_kind = _require_id('pair_kind', frame['pair_kind'])
    if pair_kind not in _PAIR_KINDS:
        _fail('A_PROVENANCE_MISMATCH', 'direction_frame.pair_kind is unsupported')
    definition = {'schema_version': DIRECTION_FRAME_VERSION, 'direction_frame_id': _require_id('direction_frame_id', frame['direction_frame_id']), 'direction_id': _require_id('direction_id', frame['direction_id']), 'source_frame_digest': _require_sha256('source_frame_digest', frame['source_frame_digest']), 'endpoint_weights_digest': _require_sha256('endpoint_weights_digest', frame['endpoint_weights_digest']), 'endpoint_prefix_digest': _require_sha256('endpoint_prefix_digest', frame['endpoint_prefix_digest']), 'pair_kind': pair_kind, 'construction_class': _require_id('construction_class', frame['construction_class']), 'construction_seed': int(seed) if isinstance(seed, np.integer) else seed, 'dose_magnitude': dose, 'orientation': int(orientation), 'dose_units': _require_id('dose_units', frame['dose_units']), 'source_write_ref': _validate_source_write_ref(frame['source_write_ref']), 'full_delivery_ref': _validate_full_delivery_ref(frame['full_delivery_ref']), 'prediction_digest': _require_sha256('prediction_digest', frame['prediction_digest'])}
    retained = _require_sha256('direction_frame_digest', frame['direction_frame_digest'])
    replayed = canonical_sha256(DIRECTION_FRAME_VERSION, fields=definition)
    if retained != replayed:
        _fail('A_PROVENANCE_MISMATCH', 'direction_frame digest does not replay')
    return {**definition, 'direction_frame_digest': retained}

def prepare_direction_prediction(source_to_write: Any, direction_to_source: Any, source_coordinate: Any, reconstructed_direction: Any, source_to_delivery: Any, *, source_frame_id: str, direction_frame_id: str, write_frame_id: str, delivery_frame_id: str, source_axis_ids: Sequence[str], write_axis_ids: Sequence[str], delivery_axis_ids: Sequence[str], dose_magnitude: float, orientation: int) -> dict[str, Any]:
    """Prepare the physical prediction before any model read.

    ``direction_to_source`` is only certified on the declared realized direction; this function does
    not claim a global inverse when either map is rectangular or rank deficient.
    """
    D = _canonical_array('source_to_write', source_to_write, ndim=2).astype(np.float64, copy=False)
    X = _canonical_array('direction_to_source', direction_to_source, ndim=2).astype(np.float64, copy=False)
    x = _canonical_array('source_coordinate', source_coordinate, ndim=1).astype(np.float64, copy=False)
    d = _canonical_array('reconstructed_direction', reconstructed_direction, ndim=1).astype(np.float64, copy=False)
    B = _canonical_array('source_to_delivery', source_to_delivery, ndim=2).astype(np.float64, copy=False)
    n_write, n_source = D.shape
    if X.shape != (n_source, n_write):
        _fail('A_PROVENANCE_MISMATCH', f'direction_to_source shape {X.shape} != {(n_source, n_write)}')
    if x.shape != (n_source,) or d.shape != (n_write,):
        _fail('A_PROVENANCE_MISMATCH', f'coordinate/direction shapes {x.shape}/{d.shape} do not match maps {D.shape}/{X.shape}')
    if B.ndim != 2 or B.shape[1] != n_source or B.shape[0] == 0:
        _fail('A_PROVENANCE_MISMATCH', f'source_to_delivery must be [n_delivery,{n_source}], got {B.shape}')
    if n_source == 0 or n_write == 0:
        _fail('A_PROVENANCE_MISMATCH', 'direction maps must have non-empty source/write axes')
    if isinstance(dose_magnitude, (bool, np.bool_)) or not isinstance(dose_magnitude, (int, float, np.integer, np.floating)):
        _fail('A_PROVENANCE_MISMATCH', 'dose_magnitude must be numeric')
    dose_magnitude = float(dose_magnitude)
    if not math.isfinite(dose_magnitude) or dose_magnitude <= 0.0:
        _fail('A_PROVENANCE_MISMATCH', 'dose_magnitude must be finite and strictly positive')
    if isinstance(orientation, (bool, np.bool_)) or not isinstance(orientation, (int, np.integer)) or int(orientation) not in (-1, 1):
        _fail('A_PROVENANCE_MISMATCH', 'orientation must be -1 or +1')
    source_ids = _axis_ids('source_axis_ids', source_axis_ids, n_source)
    write_ids = _axis_ids('write_axis_ids', write_axis_ids, n_write)
    delivery_ids = _axis_ids('delivery_axis_ids', delivery_axis_ids, B.shape[0])
    source_frame_id = _require_id('source_frame_id', source_frame_id)
    direction_frame_id = _require_id('direction_frame_id', direction_frame_id)
    write_frame_id = _require_id('write_frame_id', write_frame_id)
    delivery_frame_id = _require_id('delivery_frame_id', delivery_frame_id)
    x_from_d = X @ d
    d_from_x = D @ x
    x_residual, x_ok = _exact_residual(x, x_from_d)
    d_residual, d_ok = _exact_residual(d, d_from_x)
    if not x_ok or not d_ok:
        _fail('A_BANK_ANCHOR_MISMATCH', f'declared d<->x maps do not exactly recover the realized direction/coordinate: d_to_x residual {x_residual:.3e}, x_to_d residual {d_residual:.3e}')
    signed_dose = float(int(orientation) * dose_magnitude)
    expected_write_delta = signed_dose * d
    expected_full_delivery = B @ (signed_dose * x)
    source_structural_zero_mask = np.logical_and(np.all(D == 0.0, axis=0), np.all(B == 0.0, axis=0))
    write_structural_zero_mask = np.all(D == 0.0, axis=1)
    delivery_structural_zero_mask = np.all(B == 0.0, axis=1)
    realized_source_support_mask = x != 0.0
    realized_write_support_mask = expected_write_delta != 0.0
    realized_delivery_support_mask = expected_full_delivery != 0.0
    arrays = (('source_to_write', D), ('direction_to_source', X), ('source_coordinate', x), ('reconstructed_direction', d), ('source_to_delivery', B), ('expected_write_delta', expected_write_delta), ('expected_full_delivery', expected_full_delivery), ('source_structural_zero_mask', source_structural_zero_mask), ('write_structural_zero_mask', write_structural_zero_mask), ('delivery_structural_zero_mask', delivery_structural_zero_mask), ('realized_source_support_mask', realized_source_support_mask), ('realized_write_support_mask', realized_write_support_mask), ('realized_delivery_support_mask', realized_delivery_support_mask))
    fields = {'schema_version': SCHEMA_VERSION, 'source_frame_id': source_frame_id, 'direction_frame_id': direction_frame_id, 'write_frame_id': write_frame_id, 'delivery_frame_id': delivery_frame_id, 'source_axis_ids': source_ids, 'write_axis_ids': write_ids, 'delivery_axis_ids': delivery_ids, 'dose_magnitude': dose_magnitude, 'orientation': int(orientation), 'canonicalization': CANONICALIZATION}
    prediction_digest = canonical_sha256('atlas-g185-direction-prediction-v1', arrays=arrays, fields=fields)
    source_to_write_digest = canonical_sha256('atlas-g185-source-to-write-v1', arrays=(('source_to_write', D),), fields=(source_ids, write_ids, source_frame_id, write_frame_id))
    direction_to_source_digest = canonical_sha256('atlas-g185-direction-to-source-v1', arrays=(('direction_to_source', X),), fields=(write_ids, source_ids, write_frame_id, source_frame_id))
    source_to_delivery_digest = canonical_sha256('atlas-g185-source-to-delivery-v1', arrays=(('source_to_delivery', B),), fields=(source_ids, delivery_ids, source_frame_id, delivery_frame_id))
    return validate_direction_prediction({**fields, 'source_to_write': D, 'direction_to_source': X, 'source_coordinate': x, 'reconstructed_direction': d, 'source_to_delivery': B, 'expected_write_delta': expected_write_delta, 'expected_full_delivery': expected_full_delivery, 'source_structural_zero_mask': source_structural_zero_mask, 'write_structural_zero_mask': write_structural_zero_mask, 'delivery_structural_zero_mask': delivery_structural_zero_mask, 'realized_source_support_mask': realized_source_support_mask, 'realized_write_support_mask': realized_write_support_mask, 'realized_delivery_support_mask': realized_delivery_support_mask, 'd_to_x_residual': x_residual, 'x_to_d_residual': d_residual, 'source_to_write_digest': source_to_write_digest, 'direction_to_source_digest': direction_to_source_digest, 'source_to_delivery_digest': source_to_delivery_digest, 'prediction_digest': prediction_digest})

def _stored_prediction_digest(prediction: Mapping[str, Any]) -> str:
    arrays = tuple(((name, prediction[name]) for name in ('source_to_write', 'direction_to_source', 'source_coordinate', 'reconstructed_direction', 'source_to_delivery', 'expected_write_delta', 'expected_full_delivery', 'source_structural_zero_mask', 'write_structural_zero_mask', 'delivery_structural_zero_mask', 'realized_source_support_mask', 'realized_write_support_mask', 'realized_delivery_support_mask')))
    fields = {key: prediction[key] for key in ('schema_version', 'source_frame_id', 'direction_frame_id', 'write_frame_id', 'delivery_frame_id', 'source_axis_ids', 'write_axis_ids', 'delivery_axis_ids', 'dose_magnitude', 'orientation', 'canonicalization')}
    return canonical_sha256('atlas-g185-direction-prediction-v1', arrays=arrays, fields=fields)

def _bool_mask(name: str, value: Any, size: int) -> np.ndarray:
    raw = np.asarray(value)
    if raw.dtype.kind != 'b' or raw.shape != (size,):
        _fail('A_PROVENANCE_MISMATCH', f'{name} must be a boolean mask of shape {(size,)}')
    return np.ascontiguousarray(raw, dtype=bool)

def validate_direction_prediction(prediction: Mapping[str, Any]) -> dict[str, Any]:
    """The single strict semantic replay for every direction-prediction packet.

    All derived arrays, masks, residuals, sub-digests, and the packet digest are rebuilt from the
    primitive maps/coordinate/direction and compared exactly.  Rehashing a forged derived field does
    not make it valid.  Acquisition invokes this before backend attestation/read; certification invokes
    it again against its own input.
    """
    packet = _strict_keys('prediction', prediction, _PREDICTION_KEYS)
    if packet['schema_version'] != SCHEMA_VERSION:
        _fail('A_PROVENANCE_MISMATCH', 'prediction schema_version mismatch')
    if packet['canonicalization'] != CANONICALIZATION:
        _fail('A_PROVENANCE_MISMATCH', 'prediction canonicalization mismatch')
    D = _canonical_array('source_to_write', packet['source_to_write'], ndim=2).astype(np.float64, copy=False)
    X = _canonical_array('direction_to_source', packet['direction_to_source'], ndim=2).astype(np.float64, copy=False)
    x = _canonical_array('source_coordinate', packet['source_coordinate'], ndim=1).astype(np.float64, copy=False)
    d = _canonical_array('reconstructed_direction', packet['reconstructed_direction'], ndim=1).astype(np.float64, copy=False)
    B = _canonical_array('source_to_delivery', packet['source_to_delivery'], ndim=2).astype(np.float64, copy=False)
    n_write, n_source = D.shape
    if n_source == 0 or n_write == 0 or X.shape != (n_source, n_write):
        _fail('A_PROVENANCE_MISMATCH', 'prediction D/X maps have inconsistent or empty shapes')
    if x.shape != (n_source,) or d.shape != (n_write,) or B.ndim != 2 or (B.shape[1] != n_source) or (B.shape[0] == 0):
        _fail('A_PROVENANCE_MISMATCH', 'prediction coordinate/direction/delivery shapes are inconsistent')
    source_ids = _axis_ids('source_axis_ids', packet['source_axis_ids'], n_source)
    write_ids = _axis_ids('write_axis_ids', packet['write_axis_ids'], n_write)
    delivery_ids = _axis_ids('delivery_axis_ids', packet['delivery_axis_ids'], B.shape[0])
    source_frame_id = _require_id('source_frame_id', packet['source_frame_id'])
    direction_frame_id = _require_id('direction_frame_id', packet['direction_frame_id'])
    write_frame_id = _require_id('write_frame_id', packet['write_frame_id'])
    delivery_frame_id = _require_id('delivery_frame_id', packet['delivery_frame_id'])
    dose = packet['dose_magnitude']
    if isinstance(dose, (bool, np.bool_)) or not isinstance(dose, (int, float, np.integer, np.floating)):
        _fail('A_PROVENANCE_MISMATCH', 'prediction dose_magnitude must be numeric, not boolean')
    dose = float(dose)
    if not math.isfinite(dose) or dose <= 0.0:
        _fail('A_PROVENANCE_MISMATCH', 'prediction dose_magnitude must be positive finite')
    orientation = packet['orientation']
    if isinstance(orientation, (bool, np.bool_)) or not isinstance(orientation, (int, np.integer)) or int(orientation) not in (-1, 1):
        _fail('A_PROVENANCE_MISMATCH', 'prediction orientation must be exact integer -1/+1')
    orientation = int(orientation)
    x_from_d, d_from_x = (X @ d, D @ x)
    x_residual, x_ok = _exact_residual(x, x_from_d)
    d_residual, d_ok = _exact_residual(d, d_from_x)
    if not x_ok or not d_ok:
        _fail('A_BANK_ANCHOR_MISMATCH', f'semantic d<->x replay failed: d_to_x={x_residual:.3e}, x_to_d={d_residual:.3e}')
    if _require_exact_zero('prediction.d_to_x_residual', packet['d_to_x_residual']) != x_residual:
        _fail('A_PROVENANCE_MISMATCH', 'stored d_to_x_residual is stale')
    if _require_exact_zero('prediction.x_to_d_residual', packet['x_to_d_residual']) != d_residual:
        _fail('A_PROVENANCE_MISMATCH', 'stored x_to_d_residual is stale')
    signed_dose = orientation * dose
    expected_write = signed_dose * d
    expected_delivery = B @ (signed_dose * x)
    stored_write = _canonical_array('expected_write_delta', packet['expected_write_delta'], ndim=1).astype(np.float64, copy=False)
    stored_delivery = _canonical_array('expected_full_delivery', packet['expected_full_delivery'], ndim=1).astype(np.float64, copy=False)
    if stored_write.shape != expected_write.shape or not np.array_equal(stored_write, expected_write):
        _fail('A_PROVENANCE_MISMATCH', 'stored expected_write_delta is not the semantic replay')
    if stored_delivery.shape != expected_delivery.shape or not np.array_equal(stored_delivery, expected_delivery):
        _fail('A_PROVENANCE_MISMATCH', 'stored expected_full_delivery is not the semantic replay')
    masks = {'source_structural_zero_mask': np.logical_and(np.all(D == 0.0, axis=0), np.all(B == 0.0, axis=0)), 'write_structural_zero_mask': np.all(D == 0.0, axis=1), 'delivery_structural_zero_mask': np.all(B == 0.0, axis=1), 'realized_source_support_mask': x != 0.0, 'realized_write_support_mask': expected_write != 0.0, 'realized_delivery_support_mask': expected_delivery != 0.0}
    sizes = {'source_structural_zero_mask': n_source, 'write_structural_zero_mask': n_write, 'delivery_structural_zero_mask': B.shape[0], 'realized_source_support_mask': n_source, 'realized_write_support_mask': n_write, 'realized_delivery_support_mask': B.shape[0]}
    for name, rebuilt in masks.items():
        if not np.array_equal(_bool_mask(name, packet[name], sizes[name]), rebuilt):
            _fail('A_PROVENANCE_MISMATCH', f'stored {name} is not the semantic replay')
    source_to_write_digest = canonical_sha256('atlas-g185-source-to-write-v1', arrays=(('source_to_write', D),), fields=(source_ids, write_ids, source_frame_id, write_frame_id))
    direction_to_source_digest = canonical_sha256('atlas-g185-direction-to-source-v1', arrays=(('direction_to_source', X),), fields=(write_ids, source_ids, write_frame_id, source_frame_id))
    source_to_delivery_digest = canonical_sha256('atlas-g185-source-to-delivery-v1', arrays=(('source_to_delivery', B),), fields=(source_ids, delivery_ids, source_frame_id, delivery_frame_id))
    for name, rebuilt in (('source_to_write_digest', source_to_write_digest), ('direction_to_source_digest', direction_to_source_digest), ('source_to_delivery_digest', source_to_delivery_digest)):
        if _require_sha256(name, packet[name]) != rebuilt:
            _fail('A_PROVENANCE_MISMATCH', f'stored {name} is not the semantic replay')
    normalized = {'schema_version': SCHEMA_VERSION, 'source_frame_id': source_frame_id, 'direction_frame_id': direction_frame_id, 'write_frame_id': write_frame_id, 'delivery_frame_id': delivery_frame_id, 'source_axis_ids': source_ids, 'write_axis_ids': write_ids, 'delivery_axis_ids': delivery_ids, 'dose_magnitude': dose, 'orientation': orientation, 'canonicalization': dict(CANONICALIZATION), 'source_to_write': D, 'direction_to_source': X, 'source_coordinate': x, 'reconstructed_direction': d, 'source_to_delivery': B, 'expected_write_delta': expected_write, 'expected_full_delivery': expected_delivery, **masks, 'd_to_x_residual': x_residual, 'x_to_d_residual': d_residual, 'source_to_write_digest': source_to_write_digest, 'direction_to_source_digest': direction_to_source_digest, 'source_to_delivery_digest': source_to_delivery_digest}
    replayed_packet_digest = _stored_prediction_digest({**normalized, 'prediction_digest': packet['prediction_digest']})
    retained_packet_digest = _require_sha256('prediction_digest', packet['prediction_digest'])
    if retained_packet_digest != replayed_packet_digest:
        _fail('A_PROVENANCE_MISMATCH', 'prediction_digest does not replay semantic packet')
    return {**normalized, 'prediction_digest': retained_packet_digest}

def build_native_provenance(*, backend_id: str, backend_version: str, backend_module_digest: str, backend_implementation_digest: str, baseline_weights_digest: str, endpoint_weights_digest: str, baseline_prefix_digest: str, endpoint_prefix_digest: str, source_write_ref: Mapping[str, Any], full_delivery_ref: Mapping[str, Any], baseline_write_closure_residual: float, endpoint_write_closure_residual: float) -> dict[str, Any]:
    definition = {'schema_version': NATIVE_PROVENANCE_VERSION, 'backend_id': _require_id('backend_id', backend_id), 'backend_version': _require_id('backend_version', backend_version), 'backend_module_digest': _require_sha256('backend_module_digest', backend_module_digest), 'backend_implementation_digest': _require_sha256('backend_implementation_digest', backend_implementation_digest), 'baseline_weights_digest': _require_sha256('baseline_weights_digest', baseline_weights_digest), 'endpoint_weights_digest': _require_sha256('endpoint_weights_digest', endpoint_weights_digest), 'baseline_prefix_digest': _require_sha256('baseline_prefix_digest', baseline_prefix_digest), 'endpoint_prefix_digest': _require_sha256('endpoint_prefix_digest', endpoint_prefix_digest), 'source_write_ref': _validate_source_write_ref(source_write_ref), 'full_delivery_ref': _validate_full_delivery_ref(full_delivery_ref), 'baseline_write_closure_residual': _require_exact_zero('baseline_write_closure_residual', baseline_write_closure_residual), 'endpoint_write_closure_residual': _require_exact_zero('endpoint_write_closure_residual', endpoint_write_closure_residual)}
    digest = canonical_sha256(NATIVE_PROVENANCE_VERSION, fields=definition)
    return validate_native_provenance({**definition, 'native_provenance_digest': digest})

def validate_native_provenance(record: Mapping[str, Any]) -> dict[str, Any]:
    native = _strict_keys('native_provenance', record, _NATIVE_PROVENANCE_KEYS)
    if native['schema_version'] != NATIVE_PROVENANCE_VERSION:
        _fail('A_PROVENANCE_MISMATCH', 'native_provenance schema_version mismatch')
    definition = {'schema_version': NATIVE_PROVENANCE_VERSION, 'backend_id': _require_id('backend_id', native['backend_id']), 'backend_version': _require_id('backend_version', native['backend_version']), 'backend_module_digest': _require_sha256('backend_module_digest', native['backend_module_digest']), 'backend_implementation_digest': _require_sha256('backend_implementation_digest', native['backend_implementation_digest']), 'baseline_weights_digest': _require_sha256('baseline_weights_digest', native['baseline_weights_digest']), 'endpoint_weights_digest': _require_sha256('endpoint_weights_digest', native['endpoint_weights_digest']), 'baseline_prefix_digest': _require_sha256('baseline_prefix_digest', native['baseline_prefix_digest']), 'endpoint_prefix_digest': _require_sha256('endpoint_prefix_digest', native['endpoint_prefix_digest']), 'source_write_ref': _validate_source_write_ref(native['source_write_ref']), 'full_delivery_ref': _validate_full_delivery_ref(native['full_delivery_ref']), 'baseline_write_closure_residual': _require_exact_zero('baseline_write_closure_residual', native['baseline_write_closure_residual']), 'endpoint_write_closure_residual': _require_exact_zero('endpoint_write_closure_residual', native['endpoint_write_closure_residual'])}
    retained = _require_sha256('native_provenance_digest', native['native_provenance_digest'])
    replayed = canonical_sha256(NATIVE_PROVENANCE_VERSION, fields=definition)
    if retained != replayed:
        _fail('A_PROVENANCE_MISMATCH', 'native_provenance digest does not replay')
    return {**definition, 'native_provenance_digest': retained}

def certify_physical_direction(prediction: Mapping[str, Any], actual_write_delta: Any, actual_full_delivery: Any, *, source_frame: Mapping[str, Any], direction_frame: Mapping[str, Any], native_provenance: Mapping[str, Any] | None=None, expected_certificate_digest: str | None=None) -> dict[str, Any]:
    """Certify the pre-read prediction against paired native arrays, fail-closed.

    A zero source, zero reconstructed write, or zero full delivery remains explicitly typed.  These
    cases may close the physical identities, but they do not gain a normalized direction/geometry.
    """
    prediction = validate_direction_prediction(prediction)
    source_frame = validate_source_frame(source_frame)
    direction_frame = validate_direction_frame(direction_frame)
    retained_prediction_digest = prediction['prediction_digest']
    source_frame_digest = source_frame['source_frame_digest']
    direction_frame_digest = direction_frame['direction_frame_digest']
    if source_frame['source_frame_id'] != prediction['source_frame_id']:
        _fail('A_PROVENANCE_MISMATCH', 'prediction/source-frame ID mismatch')
    if direction_frame['direction_frame_id'] != prediction['direction_frame_id']:
        _fail('A_PROVENANCE_MISMATCH', 'prediction/direction-frame ID mismatch')
    if direction_frame['source_frame_digest'] != source_frame_digest:
        _fail('A_PROVENANCE_MISMATCH', 'direction frame is not tied to this source frame')
    if direction_frame['prediction_digest'] != retained_prediction_digest:
        _fail('A_PROVENANCE_MISMATCH', 'direction frame is not tied to this prediction')
    if direction_frame['dose_magnitude'] != prediction['dose_magnitude']:
        _fail('A_PROVENANCE_MISMATCH', 'direction-frame dose differs from prediction')
    if direction_frame['orientation'] != prediction['orientation']:
        _fail('A_PROVENANCE_MISMATCH', 'direction-frame orientation differs from prediction')
    if source_frame['source_basis_digest'] != prediction['source_to_write_digest']:
        _fail('A_PROVENANCE_MISMATCH', 'source frame is not tied to the source/write map')
    if direction_frame['source_write_ref'] != source_frame['site_convention']['source_write_ref']:
        _fail('A_PROVENANCE_MISMATCH', 'source-write references disagree across frames')
    if direction_frame['full_delivery_ref'] != source_frame['site_convention']['full_delivery_ref']:
        _fail('A_PROVENANCE_MISMATCH', 'full-delivery references disagree across frames')
    if direction_frame['pair_kind'] != source_frame['site_convention']['pair_kind']:
        _fail('A_PROVENANCE_MISMATCH', 'pair_kind disagrees across frames')
    if source_frame['read_position'] != direction_frame['source_write_ref']['position']:
        _fail('A_PROVENANCE_MISMATCH', 'frame read position disagrees with native references')
    native = None if native_provenance is None else validate_native_provenance(native_provenance)
    if native is None:
        read_kind, evidence_grade, native_digest = ('PURE_ARRAY_CERTIFICATE', 'CAPABILITY_ALGEBRA', None)
        baseline_closure = endpoint_closure = None
    else:
        site = source_frame['site_convention']
        ties = (('backend_id', site['backend_id'], native['backend_id']), ('backend_version', site['backend_version'], native['backend_version']), ('backend_module_digest', site['backend_module_digest'], native['backend_module_digest']), ('backend_implementation_digest', site['backend_implementation_digest'], native['backend_implementation_digest']), ('baseline_weights_digest', source_frame['weights_digest'], native['baseline_weights_digest']), ('endpoint_weights_digest', direction_frame['endpoint_weights_digest'], native['endpoint_weights_digest']), ('baseline_prefix_digest', source_frame['prefix_digest'], native['baseline_prefix_digest']), ('endpoint_prefix_digest', direction_frame['endpoint_prefix_digest'], native['endpoint_prefix_digest']), ('source_write_ref', direction_frame['source_write_ref'], native['source_write_ref']), ('full_delivery_ref', direction_frame['full_delivery_ref'], native['full_delivery_ref']))
        for name, left, right in ties:
            if left != right:
                _fail('A_PROVENANCE_MISMATCH', f'native/frame {name} tie failed')
        read_kind, evidence_grade = ('NATIVE_FROM_WEIGHTS', 'PLANT_CAPABILITY')
        native_digest = native['native_provenance_digest']
        baseline_closure = native['baseline_write_closure_residual']
        endpoint_closure = native['endpoint_write_closure_residual']
    expected_write = _canonical_array('expected_write_delta', prediction['expected_write_delta'], ndim=1).astype(np.float64, copy=False)
    expected_delivery = _canonical_array('expected_full_delivery', prediction['expected_full_delivery'], ndim=1).astype(np.float64, copy=False)
    actual_write = _canonical_array('actual_write_delta', actual_write_delta, ndim=1).astype(np.float64, copy=False)
    actual_delivery = _canonical_array('actual_full_delivery', actual_full_delivery, ndim=1).astype(np.float64, copy=False)
    if actual_write.shape != expected_write.shape or actual_delivery.shape != expected_delivery.shape:
        _fail('A_PROVENANCE_MISMATCH', f'actual write/delivery shapes do not match the pre-read prediction: {actual_write.shape}/{actual_delivery.shape} vs {expected_write.shape}/{expected_delivery.shape}')
    write_residual, write_ok = _exact_residual(expected_write, actual_write)
    delivery_residual, delivery_ok = _exact_residual(expected_delivery, actual_delivery)
    if not write_ok or not delivery_ok:
        _fail('A_NATIVE_RESIDUAL_NONZERO', f'paired native physical identity failed at tolerance zero: actual-write residual {write_residual:.3e}, full-delivery residual {delivery_residual:.3e}')
    x = np.asarray(prediction['source_coordinate'], np.float64)
    d = np.asarray(prediction['reconstructed_direction'], np.float64)
    source_zero = bool(np.count_nonzero(x) == 0)
    write_zero = bool(np.count_nonzero(expected_write) == 0)
    delivery_zero = bool(np.count_nonzero(expected_delivery) == 0)
    active_structural_source = bool(np.any(np.asarray(prediction['realized_source_support_mask'], bool) & np.asarray(prediction['source_structural_zero_mask'], bool)))
    if source_zero:
        disposition, void_code = ('VOID', 'V_DIRECTION_ZERO_SOURCE')
    elif active_structural_source:
        disposition, void_code = ('VOID', 'V_DIRECTION_STRUCTURAL_ZERO_SOURCE_ACTIVE')
    elif write_zero:
        disposition, void_code = ('VOID', 'V_DIRECTION_ZERO_RECONSTRUCTED_WRITE')
    elif delivery_zero:
        disposition, void_code = ('PASS_WITH_DELIVERY_VOID', 'V_DIRECTION_ZERO_FULL_DELIVERY')
    else:
        disposition, void_code = ('PASS', None)
    certificate_digest = canonical_sha256('atlas-g185-physical-direction-certificate-v1', arrays=(('actual_write_delta', actual_write), ('actual_full_delivery', actual_delivery)), fields={'schema_version': SCHEMA_VERSION, 'prediction_digest': retained_prediction_digest, 'source_frame_digest': source_frame_digest, 'direction_frame_digest': direction_frame_digest, 'write_frame_id': prediction['write_frame_id'], 'delivery_frame_id': prediction['delivery_frame_id'], 'disposition': disposition, 'void_code': void_code, 'canonicalization': CANONICALIZATION, 'read_kind': read_kind, 'evidence_grade': evidence_grade, 'native_provenance_digest': native_digest, 'baseline_write_closure_residual': baseline_closure, 'endpoint_write_closure_residual': endpoint_closure})
    if expected_certificate_digest is not None:
        expected = _require_sha256('expected certificate digest', expected_certificate_digest)
        if expected != certificate_digest:
            _fail('A_PROVENANCE_MISMATCH', f'certificate digest mismatch: expected {expected}, got {certificate_digest}')
    return {'schema_version': SCHEMA_VERSION, 'read_kind': read_kind, 'evidence_grade': evidence_grade, 'scope': 'physical_direction_acquisition_only', 'source_frame_id': prediction['source_frame_id'], 'direction_frame_id': prediction['direction_frame_id'], 'write_frame_id': prediction['write_frame_id'], 'delivery_frame_id': prediction['delivery_frame_id'], 'source_axis_ids': tuple(prediction['source_axis_ids']), 'write_axis_ids': tuple(prediction['write_axis_ids']), 'delivery_axis_ids': tuple(prediction['delivery_axis_ids']), 'dose_magnitude': float(prediction['dose_magnitude']), 'orientation': int(prediction['orientation']), 'source_coordinate': x.copy(), 'reconstructed_direction': d.copy(), 'expected_write_delta': expected_write.copy(), 'actual_write_delta': actual_write.copy(), 'expected_full_delivery': expected_delivery.copy(), 'actual_full_delivery': actual_delivery.copy(), 'source_structural_zero_mask': np.asarray(prediction['source_structural_zero_mask'], bool).copy(), 'write_structural_zero_mask': np.asarray(prediction['write_structural_zero_mask'], bool).copy(), 'delivery_structural_zero_mask': np.asarray(prediction['delivery_structural_zero_mask'], bool).copy(), 'realized_source_support_mask': np.asarray(prediction['realized_source_support_mask'], bool).copy(), 'realized_write_support_mask': np.asarray(prediction['realized_write_support_mask'], bool).copy(), 'realized_delivery_support_mask': np.asarray(prediction['realized_delivery_support_mask'], bool).copy(), 'd_to_x_residual': float(prediction['d_to_x_residual']), 'x_to_d_residual': float(prediction['x_to_d_residual']), 'actual_write_residual': write_residual, 'full_delivery_residual': delivery_residual, 'certificate_residual': max(float(prediction['d_to_x_residual']), float(prediction['x_to_d_residual']), write_residual, delivery_residual, 0.0 if baseline_closure is None else baseline_closure, 0.0 if endpoint_closure is None else endpoint_closure), 'tolerance': 0.0, 'canonicalization': dict(CANONICALIZATION), 'source_to_write_digest': prediction['source_to_write_digest'], 'direction_to_source_digest': prediction['direction_to_source_digest'], 'source_to_delivery_digest': prediction['source_to_delivery_digest'], 'prediction_digest': retained_prediction_digest, 'source_frame_digest': source_frame_digest, 'direction_frame_digest': direction_frame_digest, 'native_provenance_digest': native_digest, 'baseline_write_closure_residual': baseline_closure, 'endpoint_write_closure_residual': endpoint_closure, 'certificate_digest': certificate_digest, 'certificate_ok': True, 'disposition': disposition, 'void_code': void_code, 'licensed_claim': 'the declared physical d<->x/write/full-delivery identities close for this paired native acquisition', 'nonclaims': ('no natural [185] value', 'no susceptibility, guard, or reset', 'no outcome relation or experiment result', 'no universal transfer warranty')}

def require_full_delivery_support(certificate: Mapping[str, Any]) -> Mapping[str, Any]:
    """Fail closed before a downstream geometry consumer normalizes an unsupported delivery."""
    if not isinstance(certificate, Mapping):
        _fail('A_PROVENANCE_MISMATCH', 'consumer certificate must be a mapping')
    if certificate.get('schema_version') != SCHEMA_VERSION or certificate.get('certificate_ok') is not True:
        _fail('A_PROVENANCE_MISMATCH', 'consumer received a malformed/unverified certificate')
    if certificate.get('tolerance') != 0.0 or certificate.get('certificate_residual') != 0.0:
        _fail('A_NATIVE_RESIDUAL_NONZERO', 'consumer refuses a non-exact physical certificate')
    support = np.asarray(certificate.get('realized_delivery_support_mask'))
    if support.dtype.kind != 'b' or support.ndim != 1:
        _fail('A_PROVENANCE_MISMATCH', 'consumer delivery-support mask is malformed')
    if certificate.get('disposition') != 'PASS' or not np.any(support):
        raise G185DirectionFailure(certificate.get('void_code') or 'V_DIRECTION_DELIVERY_UNSUPPORTED', 'downstream direction geometry requires a nonzero, fully certified delivery', level='VOID')
    return certificate
__all__ = ['SCHEMA_VERSION', 'SOURCE_FRAME_VERSION', 'DIRECTION_FRAME_VERSION', 'NATIVE_PROVENANCE_VERSION', 'CANONICALIZATION', 'G185DirectionFailure', 'canonical_sha256', 'build_source_frame', 'validate_source_frame', 'build_direction_frame', 'validate_direction_frame', 'prepare_direction_prediction', 'validate_direction_prediction', 'build_native_provenance', 'validate_native_provenance', 'certify_physical_direction', 'require_full_delivery_support']
