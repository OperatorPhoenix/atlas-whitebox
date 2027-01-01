"""Strict comparison-map certificates for the G185 direction-geometry seam.

The objects in this module are pure-array maps.  They do not open models, banks, manifests, or
outcome artifacts.  A native direction is first replay-bound by
``construct.g185_comparison.bind_native_direction_acquisition``; the maps here then certify:

* a complete fine delivered fan and every declared parent pushforward;
* an explicit source/standing transport into one comparison metric;
* typed shared support through two injection maps (never raw set intersection);
* the first mode edge on one declared oriented schedule; and
* an affine reset displacement after source and target values are transported into one chart.

Every exact compatibility claim has tolerance and residual exactly zero.  Sound zero-support cases
are typed VOID values, not forged zeros.  Pure array maps remain comparison certificates: only the
replayed direction binding carries ``NATIVE_FROM_WEIGHTS`` evidence.
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import math
from typing import Any, Mapping, Sequence
import numpy as np
from . import g185_direction as gd
SCHEMA_VERSION = 'atlas-g185-comparison-map-v1'
BUNDLE_VERSION = 'atlas-g185-comparison-bundle-v1'
DIRECTION_BINDING_VERSION = 'atlas-g185-native-direction-binding-v1'
NORMALIZED_VERSION = 'atlas-g185-comparison-normalized-v1'
FINE_FAN_AUTHORITY_VERSION = 'atlas-g185-fine-fan-authority-v1'
EXACT_EVENT_AUTHORITY_VERSION = 'atlas-g185-exact-transition-event-v1'
RESET_ENDPOINT_AUTHORITY_VERSION = 'atlas-g185-reset-endpoint-authority-v1'
FINE_FAN = 'FINE_FAN'
STANDING = 'STANDING_DIRECTION'
SHARED_SLICE = 'SHARED_SLICE'
GUARD = 'GUARD'
RESET = 'RESET'
KINDS = frozenset({FINE_FAN, STANDING, SHARED_SLICE, GUARD, RESET})

class G185ComparisonFailure(RuntimeError):
    """Fail-closed comparison error with a stable G185 disposition code."""

    def __init__(self, code: str, message: str, *, level: str='ABORT') -> None:
        self.code = str(code)
        self.level = str(level)
        super().__init__(f'{self.level} {self.code}: {message}')

def _fail(code: str, message: str, *, level: str='ABORT') -> None:
    raise G185ComparisonFailure(code, message, level=level)

def _strict(name: str, value: Any, keys: frozenset[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail('A_PROVENANCE_MISMATCH', f'{name} must be a mapping')
    missing, extra = (keys - set(value), set(value) - keys)
    if missing or extra:
        _fail('A_PROVENANCE_MISMATCH', f'{name} schema mismatch: missing={sorted(missing)}, extra={sorted(extra)}')
    return value

def _id(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail('A_PROVENANCE_MISMATCH', f'{name} must be a non-empty string')
    if value != value.strip():
        _fail('A_PROVENANCE_MISMATCH', f'{name} may not carry surrounding whitespace')
    return value

def _sha(name: str, value: Any) -> str:
    value = _id(name, value).lower()
    if len(value) != 64 or any((c not in '0123456789abcdef' for c in value)):
        _fail('A_PROVENANCE_MISMATCH', f'{name} must be a 64-hex SHA-256 digest')
    return value

def _float(name: str, value: Any, *, nonnegative: bool=False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (float, np.floating)):
        _fail('A_PROVENANCE_MISMATCH', f'{name} must be an explicit float64 value')
    out = float(value)
    if not math.isfinite(out) or (nonnegative and out < 0.0):
        _fail('A_PROVENANCE_MISMATCH', f'{name} must be finite' + (' and nonnegative' if nonnegative else ''))
    return out

def _zero(name: str, value: Any) -> float:
    out = _float(name, value)
    if out != 0.0:
        _fail('A_NATIVE_RESIDUAL_NONZERO', f'{name} must equal exact zero, got {out!r}')
    return 0.0

def _integer(name: str, value: Any, *, minimum: int=0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        _fail('A_PROVENANCE_MISMATCH', f'{name} must be an integer')
    out = int(value)
    if out < minimum:
        _fail('A_PROVENANCE_MISMATCH', f'{name} must be >= {minimum}')
    return out

def _orientation(value: Any) -> int:
    out = _integer('orientation', value, minimum=-1)
    if out not in (-1, 1):
        _fail('A_PROVENANCE_MISMATCH', 'orientation must be exact integer -1 or +1')
    return out

def _ids(name: str, values: Any, *, size: int | None=None, unique: bool=True) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        _fail('A_PROVENANCE_MISMATCH', f'{name} must be an ordered sequence of IDs')
    out = tuple((_id(f'{name}[{i}]', value) for i, value in enumerate(values)))
    if size is not None and len(out) != size:
        _fail('A_PROVENANCE_MISMATCH', f'{name} has {len(out)} IDs for axis of size {size}')
    if unique and len(set(out)) != len(out):
        _fail('A_PROVENANCE_MISMATCH', f'{name} contains duplicate IDs')
    return out

def _array(name: str, value: Any, *, ndim: int, shape: tuple[int, ...] | None=None) -> np.ndarray:
    raw = np.asarray(value)
    if raw.dtype != np.dtype(np.float64):
        _fail('A_PROVENANCE_MISMATCH', f'{name} must be explicit float64 (no integer/float32/string coercion), got {raw.dtype}')
    if raw.ndim != ndim or (shape is not None and raw.shape != shape):
        expected = f' rank {ndim}' if shape is None else f' shape {shape}'
        _fail('A_PROVENANCE_MISMATCH', f'{name} must have{expected}, got {raw.shape}')
    out = np.ascontiguousarray(raw, dtype=np.float64).copy()
    if not np.all(np.isfinite(out)):
        _fail('A_PROVENANCE_MISMATCH', f'{name} contains a non-finite value')
    out[out == 0.0] = 0.0
    return out

def _binary(name: str, value: Any, *, shape: tuple[int, int]) -> np.ndarray:
    raw = np.asarray(value)
    if raw.dtype.kind not in 'biu' or raw.shape != shape:
        _fail('A_PROVENANCE_MISMATCH', f'{name} must be a boolean/integer binary matrix of shape {shape}; float coercion is forbidden')
    if np.any((raw != 0) & (raw != 1)):
        _fail('A_PROVENANCE_MISMATCH', f'{name} must contain only exact 0/1 entries')
    return np.ascontiguousarray(raw, dtype=np.uint8)

def _sequential_sum(rows: np.ndarray) -> np.ndarray:
    total = np.zeros(rows.shape[1:], dtype=np.float64)
    for row in rows:
        total = total + row
    return total

def _exact(name: str, expected: Any, actual: Any, *, code: str='A_NATIVE_RESIDUAL_NONZERO') -> float:
    left, right = (np.asarray(expected), np.asarray(actual))
    if left.shape != right.shape or not np.array_equal(left, right):
        if left.shape == right.shape and left.size:
            residual = float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64))))
        else:
            residual = math.inf
        _fail(code, f'{name} failed exact closure (residual={residual!r})')
    return 0.0

def _digest(label: str, value: Any) -> str:
    """Canonical digest for nested mappings containing strict arrays."""
    arrays: list[tuple[str, np.ndarray]] = []
    fields: list[tuple[str, Any]] = []

    def walk(path: str, item: Any) -> None:
        if isinstance(item, np.ndarray):
            arrays.append((path, item))
        elif isinstance(item, Mapping):
            fields.append((path, {'container': 'mapping', 'keys': sorted(item)}))
            for key in sorted(item):
                if not isinstance(key, str):
                    _fail('A_PROVENANCE_MISMATCH', 'canonical mappings require string keys')
                walk(f'{path}.{key}', item[key])
        elif isinstance(item, (tuple, list)):
            fields.append((path, {'container': 'sequence', 'length': len(item)}))
            for index, child in enumerate(item):
                walk(f'{path}[{index}]', child)
        elif isinstance(item, np.generic):
            walk(path, item.item())
        elif item is None or isinstance(item, (str, bool, int, float)):
            if isinstance(item, float) and (not math.isfinite(item)):
                _fail('A_PROVENANCE_MISMATCH', 'non-finite scalar cannot enter a canonical digest')
            fields.append((path, item))
        else:
            _fail('A_PROVENANCE_MISMATCH', f'unsupported canonical type {type(item).__name__}')
    walk('root', value)
    try:
        return gd.canonical_sha256(label, arrays=arrays, fields=fields)
    except gd.G185DirectionFailure as exc:
        raise G185ComparisonFailure(exc.code, str(exc), level=exc.level) from exc

def _deep_equal(left: Any, right: Any) -> bool:
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return isinstance(left, np.ndarray) and isinstance(right, np.ndarray) and np.array_equal(left, right)
    if isinstance(left, Mapping) or isinstance(right, Mapping):
        return isinstance(left, Mapping) and isinstance(right, Mapping) and (set(left) == set(right)) and all((_deep_equal(left[key], right[key]) for key in left))
    if isinstance(left, (tuple, list)) or isinstance(right, (tuple, list)):
        return isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)) and (len(left) == len(right)) and all((_deep_equal(a, b) for a, b in zip(left, right)))
    return type(left) is type(right) and left == right
_BINDING_KEYS = frozenset({'schema_version', 'read_kind', 'evidence_grade', 'source_frame_id', 'direction_frame_id', 'direction_id', 'construction_class', 'construction_seed', 'write_frame_id', 'delivery_frame_id', 'source_axis_ids', 'write_axis_ids', 'delivery_axis_ids', 'source_coordinate', 'reconstructed_direction', 'actual_write_delta', 'actual_full_delivery', 'prediction_digest', 'source_frame_digest', 'direction_frame_digest', 'native_provenance_digest', 'direction_certificate_digest', 'acquisition_digest', 'certificate_residual', 'tolerance', 'binding_digest'})

def _build_direction_binding(replayed_certificate: Mapping[str, Any], acquisition_digest: str, *, direction_id: str, construction_class: str, construction_seed: int | str) -> dict[str, Any]:
    """Seal a certificate already replayed by the construct-side acquisition boundary."""
    if replayed_certificate.get('read_kind') != 'NATIVE_FROM_WEIGHTS':
        _fail('A_PROVENANCE_MISMATCH', 'comparison maps require a native from-weights direction certificate')
    if replayed_certificate.get('certificate_ok') is not True:
        _fail('A_PROVENANCE_MISMATCH', 'direction certificate is not certified')
    _zero('direction certificate residual', replayed_certificate.get('certificate_residual'))
    _zero('direction certificate tolerance', replayed_certificate.get('tolerance'))
    source_coordinate = _array('source_coordinate', replayed_certificate.get('source_coordinate'), ndim=1)
    reconstructed_direction = _array('reconstructed_direction', replayed_certificate.get('reconstructed_direction'), ndim=1)
    actual_write = _array('actual_write_delta', replayed_certificate.get('actual_write_delta'), ndim=1)
    actual_delivery = _array('actual_full_delivery', replayed_certificate.get('actual_full_delivery'), ndim=1)
    if not np.any(actual_delivery):
        _fail('V_DIRECTION_ZERO_FULL_DELIVERY', 'comparison maps require nonzero certified full delivery', level='VOID')
    if isinstance(construction_seed, (bool, np.bool_)) or not isinstance(construction_seed, (int, str, np.integer)):
        _fail('A_PROVENANCE_MISMATCH', 'construction_seed must be an integer or string identity')
    seed = int(construction_seed) if isinstance(construction_seed, np.integer) else construction_seed
    definition = {'schema_version': DIRECTION_BINDING_VERSION, 'read_kind': 'NATIVE_FROM_WEIGHTS', 'evidence_grade': _id('evidence_grade', replayed_certificate.get('evidence_grade')), 'source_frame_id': _id('source_frame_id', replayed_certificate.get('source_frame_id')), 'direction_frame_id': _id('direction_frame_id', replayed_certificate.get('direction_frame_id')), 'direction_id': _id('direction_id', direction_id), 'construction_class': _id('construction_class', construction_class), 'construction_seed': seed, 'write_frame_id': _id('write_frame_id', replayed_certificate.get('write_frame_id')), 'delivery_frame_id': _id('delivery_frame_id', replayed_certificate.get('delivery_frame_id')), 'source_axis_ids': _ids('source_axis_ids', replayed_certificate.get('source_axis_ids'), size=source_coordinate.size), 'write_axis_ids': _ids('write_axis_ids', replayed_certificate.get('write_axis_ids'), size=actual_write.size), 'delivery_axis_ids': _ids('delivery_axis_ids', replayed_certificate.get('delivery_axis_ids'), size=actual_delivery.size), 'source_coordinate': source_coordinate, 'reconstructed_direction': reconstructed_direction, 'actual_write_delta': actual_write, 'actual_full_delivery': actual_delivery, 'prediction_digest': _sha('prediction_digest', replayed_certificate.get('prediction_digest')), 'source_frame_digest': _sha('source_frame_digest', replayed_certificate.get('source_frame_digest')), 'direction_frame_digest': _sha('direction_frame_digest', replayed_certificate.get('direction_frame_digest')), 'native_provenance_digest': _sha('native_provenance_digest', replayed_certificate.get('native_provenance_digest')), 'direction_certificate_digest': _sha('direction_certificate_digest', replayed_certificate.get('certificate_digest')), 'acquisition_digest': _sha('acquisition_digest', acquisition_digest), 'certificate_residual': 0.0, 'tolerance': 0.0}
    return validate_direction_binding({**definition, 'binding_digest': _digest(DIRECTION_BINDING_VERSION, definition)})

def validate_direction_binding(binding: Mapping[str, Any]) -> dict[str, Any]:
    """Replay the compact direction identity consumed by every comparison map."""
    value = _strict('direction_binding', binding, _BINDING_KEYS)
    if value['schema_version'] != DIRECTION_BINDING_VERSION:
        _fail('A_PROVENANCE_MISMATCH', 'direction binding schema mismatch')
    if value['read_kind'] != 'NATIVE_FROM_WEIGHTS':
        _fail('A_PROVENANCE_MISMATCH', 'direction binding is not native from weights')
    source = _array('source_coordinate', value['source_coordinate'], ndim=1)
    write = _array('actual_write_delta', value['actual_write_delta'], ndim=1)
    delivery = _array('actual_full_delivery', value['actual_full_delivery'], ndim=1)
    reconstructed = _array('reconstructed_direction', value['reconstructed_direction'], ndim=1)
    if not np.any(delivery):
        _fail('V_DIRECTION_ZERO_FULL_DELIVERY', 'direction binding has zero full delivery', level='VOID')
    seed = value['construction_seed']
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, str, np.integer)):
        _fail('A_PROVENANCE_MISMATCH', 'construction_seed must be an integer or string identity')
    seed = int(seed) if isinstance(seed, np.integer) else seed
    definition = {'schema_version': DIRECTION_BINDING_VERSION, 'read_kind': 'NATIVE_FROM_WEIGHTS', 'evidence_grade': _id('evidence_grade', value['evidence_grade']), 'source_frame_id': _id('source_frame_id', value['source_frame_id']), 'direction_frame_id': _id('direction_frame_id', value['direction_frame_id']), 'direction_id': _id('direction_id', value['direction_id']), 'construction_class': _id('construction_class', value['construction_class']), 'construction_seed': seed, 'write_frame_id': _id('write_frame_id', value['write_frame_id']), 'delivery_frame_id': _id('delivery_frame_id', value['delivery_frame_id']), 'source_axis_ids': _ids('source_axis_ids', value['source_axis_ids'], size=source.size), 'write_axis_ids': _ids('write_axis_ids', value['write_axis_ids'], size=write.size), 'delivery_axis_ids': _ids('delivery_axis_ids', value['delivery_axis_ids'], size=delivery.size), 'source_coordinate': source, 'reconstructed_direction': reconstructed, 'actual_write_delta': write, 'actual_full_delivery': delivery, 'prediction_digest': _sha('prediction_digest', value['prediction_digest']), 'source_frame_digest': _sha('source_frame_digest', value['source_frame_digest']), 'direction_frame_digest': _sha('direction_frame_digest', value['direction_frame_digest']), 'native_provenance_digest': _sha('native_provenance_digest', value['native_provenance_digest']), 'direction_certificate_digest': _sha('direction_certificate_digest', value['direction_certificate_digest']), 'acquisition_digest': _sha('acquisition_digest', value['acquisition_digest']), 'certificate_residual': _zero('certificate_residual', value['certificate_residual']), 'tolerance': _zero('tolerance', value['tolerance'])}
    retained = _sha('binding_digest', value['binding_digest'])
    if retained != _digest(DIRECTION_BINDING_VERSION, definition):
        _fail('A_PROVENANCE_MISMATCH', 'direction binding digest does not replay')
    return {**definition, 'binding_digest': retained}
_RECORD_KEYS = frozenset({'schema_version', 'kind', 'map_id', 'source_type', 'target_type', 'source_frame_id', 'target_frame_id', 'shared_slice_id', 'direction_binding_digest', 'primitive', 'derived', 'definition_digest', 'value_digest', 'certificate_digest', 'residual', 'tolerance', 'certificate_ok', 'disposition', 'void_code'})

def _seal(*, kind: str, map_id: str, source_type: str, target_type: str, source_frame_id: str, target_frame_id: str, shared_slice_id: str | None, binding: Mapping[str, Any], primitive: Mapping[str, Any], derived: Mapping[str, Any]) -> dict[str, Any]:
    binding = validate_direction_binding(binding)
    common = {'schema_version': SCHEMA_VERSION, 'kind': kind, 'map_id': _id('map_id', map_id), 'source_type': _id('source_type', source_type), 'target_type': _id('target_type', target_type), 'source_frame_id': _id('source_frame_id', source_frame_id), 'target_frame_id': _id('target_frame_id', target_frame_id), 'shared_slice_id': None if shared_slice_id is None else _id('shared_slice_id', shared_slice_id), 'direction_binding_digest': binding['binding_digest'], 'primitive': dict(primitive), 'derived': dict(derived)}
    definition_digest = _digest(f'{SCHEMA_VERSION}:{kind}:definition', {key: common[key] for key in common if key != 'derived'})
    value_digest = _digest(f'{SCHEMA_VERSION}:{kind}:value', common['derived'])
    certificate_digest = _digest(f'{SCHEMA_VERSION}:{kind}:certificate', {'definition_digest': definition_digest, 'value_digest': value_digest, 'direction_binding_digest': binding['binding_digest']})
    return {**common, 'definition_digest': definition_digest, 'value_digest': value_digest, 'certificate_digest': certificate_digest, 'residual': 0.0, 'tolerance': 0.0, 'certificate_ok': True, 'disposition': derived['disposition'], 'void_code': derived['void_code']}
_FINE_KEYS = frozenset({'schema_version', 'read_kind', 'evidence_grade', 'direction_binding_digest', 'source_artifact_sha256', 'reader_module_sha256', 'certificate_residual', 'tolerance', 'authority_digest', 'row_ids', 'grain_id', 'fine_deliveries', 'consumer', 'consumer_id', 'consumer_frame_id', 'orientation', 'parent_maps', 'expected_parent_deliveries', 'expected_parent_fans'})

def _validate_fine_fan_authority(value: Mapping[str, Any] | None, binding: Mapping[str, Any]) -> Mapping[str, Any]:
    if value is None or (isinstance(value, Mapping) and (not value)):
        _fail('B_COMPARISON_CAPABILITY_UNLANDED', 'fine fan requires a replayable typed-native authority', level='STOP/BLOCKED')
    authority = _strict('fine_fan.authority', value, _FINE_KEYS)
    if authority['schema_version'] != FINE_FAN_AUTHORITY_VERSION:
        _fail('B_COMPARISON_CAPABILITY_UNLANDED', 'fine fan requires a v1 typed native authority', level='STOP/BLOCKED')
    if authority['read_kind'] != 'TYPED_NATIVE_READ' or authority['evidence_grade'] != 'PLANT_CAPABILITY':
        _fail('B_COMPARISON_CAPABILITY_UNLANDED', 'fine fan authority is not a plant-grade typed native read', level='STOP/BLOCKED')
    if _sha('direction_binding_digest', authority['direction_binding_digest']) != binding['binding_digest']:
        _fail('A_PROVENANCE_MISMATCH', 'fine fan authority belongs to a different native direction')
    _sha('source_artifact_sha256', authority['source_artifact_sha256'])
    _sha('reader_module_sha256', authority['reader_module_sha256'])
    _zero('fine authority certificate_residual', authority['certificate_residual'])
    _zero('fine authority tolerance', authority['tolerance'])
    retained = _sha('authority_digest', authority['authority_digest'])
    definition = {key: authority[key] for key in authority if key != 'authority_digest'}
    if retained != _digest(FINE_FAN_AUTHORITY_VERSION, definition):
        _fail('A_PROVENANCE_MISMATCH', 'fine fan authority digest does not replay')
    return authority

def constituent_resultant_coordinates(deliveries: Any, consumer: Any, *, orientation: int=1, parent_maps: Mapping[str, Any] | None=None, delivery_frame_id: str='DECLARED_EUCLIDEAN_DELIVERY_FRAME', consumer_id: str='DECLARED_CONSUMER_DIRECTION', tolerance: float=0.0) -> dict[str, Any]:
    """Read separate constituent/resultant coordinates in one declared Euclidean frame.

    ``deliveries`` is a complete ``[constituent, delivery-axis]`` vector fan and ``consumer`` is a
    covector represented in the same declared coordinate frame.  This pure-array reader returns a
    *family* of non-interchangeable coordinates:

    * scalar consumer-fan cancellation and conditioning (the existing C100/C105 object);
    * vector/kinematic cancellation ``1 - ||sum_i v_i||_2 / sum_i ||v_i||_2``;
    * the resultant fraction orthogonal to the declared consumer direction;
    * positive/negative scalar-fan effective support (participation ratio); and
    * per-parent signed-measure coarsening diagnostics.

    For exactly two constituents it also returns signed constituent cosine and norm balance
    ``2 min(||v_1||, ||v_2||) / (||v_1|| + ||v_2||)`` as separate ingredients.  A zero carrier makes
    the cosine VOID, while norm balance remains defined whenever either carrier is nonzero.

    These are fixed-fan Euclidean geometry and kinematics, not forces, energies, dynamics, or a
    single omnibus score.  ``parent_maps`` may be omitted by a profiler; the authority-bound
    certificate separately requires a nonempty frozen topology and independently expected parents.
    ``tolerance`` is an explicit fp64 closure bound: authority plants retain exact zero, while a
    native empirical caller must pass its already-declared numerical admission bound.
    """
    rows = _array('deliveries', deliveries, ndim=2)
    if rows.shape[0] == 0 or rows.shape[1] == 0:
        _fail('A_PROVENANCE_MISMATCH', 'deliveries must be nonempty [constituent, delivery-axis]')
    c = _array('consumer', consumer, ndim=1, shape=(rows.shape[1],))
    orient = _orientation(orientation)
    frame_id = _id('delivery_frame_id', delivery_frame_id)
    direction_id = _id('consumer_id', consumer_id)
    closure_tolerance = float(tolerance)
    if not math.isfinite(closure_tolerance) or closure_tolerance < 0.0:
        _fail('A_PROVENANCE_MISMATCH', 'tolerance must be finite and nonnegative')
    resultant = _sequential_sum(rows)
    raw_fan = rows @ c
    oriented_fan = orient * raw_fan
    direct_margin = float(c @ resultant)
    net = float(_sequential_sum(oriented_fan[:, None])[0])
    fan_closure_residual = float(abs(net - orient * direct_margin))
    if fan_closure_residual > closure_tolerance:
        _fail('A_NATIVE_RESIDUAL_NONZERO', 'scalar fan does not exactly recover the delivered margin')
    positive_values = oriented_fan[oriented_fan > 0.0]
    negative_values = -oriented_fan[oriented_fan < 0.0]
    positive = float(positive_values.sum())
    negative = -float(negative_values.sum())
    gross = positive + abs(negative)
    conditioning_identity_residual = None
    if gross == 0.0:
        disposition, void_code = ('VOID', 'V_FINE_FAN_ZERO_GROSS')
        cancellation_fraction = cs = kappa = None
    elif net == 0.0:
        disposition, void_code = ('PASS_WITH_CONDITIONING_VOID', 'V_FINE_FAN_ZERO_NET')
        cancellation_fraction, cs, kappa = (1.0, None, None)
    else:
        if net < 0.0:
            _fail('A_PROVENANCE_MISMATCH', 'orientation must make a supported fine-fan net positive')
        disposition, void_code = ('PASS', None)
        cancellation_fraction = float(1.0 - net / gross)
        cs = float(positive / net)
        kappa = float(gross / net)
        conditioning_identity_residual = float(abs(kappa - (2.0 * cs - 1.0)))
        if conditioning_identity_residual > closure_tolerance:
            _fail('A_NATIVE_RESIDUAL_NONZERO', 'fine-fan conditioning identity failed exact closure')
    constituent_norms = np.linalg.norm(rows, axis=1)
    constituent_norm_sum = float(constituent_norms.sum())
    resultant_norm = float(np.linalg.norm(resultant))
    if constituent_norm_sum == 0.0:
        vector_cancellation_fraction = None
        vector_void_code = 'V_KINEMATIC_CANCELLATION_ZERO_CONSTITUENT_NORM'
    else:
        raw_vector_fraction = 1.0 - resultant_norm / constituent_norm_sum
        if raw_vector_fraction < -1e-12 or raw_vector_fraction > 1.0 + 1e-12:
            _fail('A_NATIVE_RESIDUAL_NONZERO', 'Euclidean constituent/resultant triangle inequality failed')
        vector_cancellation_fraction = float(min(1.0, max(0.0, raw_vector_fraction)))
        vector_void_code = None
    consumer_norm = float(np.linalg.norm(c))
    if consumer_norm == 0.0:
        orthogonal_norm = orthogonal_fraction = None
        orthogonal_void_code = 'V_RESULTANT_GEOMETRY_ZERO_CONSUMER_NORM'
        orthogonality_residual = None
    elif resultant_norm == 0.0:
        orthogonal_norm = orthogonal_fraction = None
        orthogonal_void_code = 'V_RESULTANT_GEOMETRY_ZERO_RESULTANT_NORM'
        orthogonality_residual = None
    else:
        parallel = direct_margin / (consumer_norm * consumer_norm) * c
        orthogonal = resultant - parallel
        orthogonal_norm = float(np.linalg.norm(orthogonal))
        raw_orthogonal_fraction = orthogonal_norm / resultant_norm
        if raw_orthogonal_fraction > 1.0 + 1e-12:
            _fail('A_NATIVE_RESIDUAL_NONZERO', 'Euclidean consumer projection exceeded resultant norm')
        orthogonal_fraction = float(min(1.0, max(0.0, raw_orthogonal_fraction)))
        orthogonal_void_code = None
        orthogonality_residual = float(abs(c @ orthogonal))

    def effective_support(values: np.ndarray) -> float | None:
        squared_mass = float(values @ values)
        return None if squared_mass == 0.0 else float(float(values.sum()) ** 2 / squared_mass)
    if rows.shape[0] != 2:
        two_constituent_geometry = {'applicable': False, 'constituent_cosine': None, 'constituent_cosine_void_code': 'V_TWO_CONSTITUENT_GEOMETRY_REQUIRES_EXACTLY_TWO', 'norm_balance': None, 'norm_balance_void_code': 'V_TWO_CONSTITUENT_GEOMETRY_REQUIRES_EXACTLY_TWO'}
    else:
        norm_a, norm_b = (float(constituent_norms[0]), float(constituent_norms[1]))
        if norm_a == 0.0 or norm_b == 0.0:
            cosine = None
            cosine_void_code = 'V_TWO_CONSTITUENT_COSINE_ZERO_CARRIER'
        else:
            raw_cosine = float(rows[0] @ rows[1]) / (norm_a * norm_b)
            cosine = float(min(1.0, max(-1.0, raw_cosine)))
            cosine_void_code = None
        if norm_a + norm_b == 0.0:
            norm_balance = None
            norm_balance_void_code = 'V_TWO_CONSTITUENT_NORM_BALANCE_ZERO_TOTAL'
        else:
            norm_balance = float(2.0 * min(norm_a, norm_b) / (norm_a + norm_b))
            norm_balance_void_code = None
        two_constituent_geometry = {'applicable': True, 'constituent_cosine': cosine, 'constituent_cosine_void_code': cosine_void_code, 'norm_balance': norm_balance, 'norm_balance_void_code': norm_balance_void_code}
    maps = {} if parent_maps is None else parent_maps
    if not isinstance(maps, Mapping):
        _fail('A_PROVENANCE_MISMATCH', 'parent_maps must be a mapping when provided')
    canonical_maps: dict[str, np.ndarray] = {}
    parents: dict[str, Any] = {}
    for parent_id in sorted(maps):
        _id('parent map ID', parent_id)
        raw_map = np.asarray(maps[parent_id])
        if raw_map.ndim != 2 or raw_map.shape[1] != rows.shape[0] or raw_map.shape[0] == 0:
            _fail('A_PROVENANCE_MISMATCH', f'parent map {parent_id!r} has invalid shape {raw_map.shape}')
        push = _binary(f'parent_maps[{parent_id}]', raw_map, shape=raw_map.shape)
        if np.any(push.sum(axis=0) != 1):
            _fail('A_PROVENANCE_MISMATCH', f'parent map {parent_id!r} is not one-parent-per-child')
        parent_delivery = push.astype(np.float64) @ rows
        parent_fan = push.astype(np.float64) @ raw_fan
        oriented_parent_fan = orient * parent_fan
        parent_net = float(_sequential_sum(oriented_parent_fan[:, None])[0])
        parent_tv = float(np.abs(parent_fan).sum())
        child_ge_parent = gross >= parent_tv
        if not child_ge_parent:
            _fail('A_NATIVE_RESIDUAL_NONZERO', f'parent {parent_id!r} increases total variation')
        hidden_increment = float(gross - parent_tv)
        if hidden_increment == 0.0:
            hidden_increment = 0.0
        hidden_fraction = None if gross == 0.0 else float(hidden_increment / gross)
        parent_kappa = None if net == 0.0 else float(parent_tv / net)
        kappa_order_ok = None if kappa is None else bool(parent_kappa <= kappa)
        if kappa_order_ok is False:
            _fail('A_NATIVE_RESIDUAL_NONZERO', f'parent {parent_id!r} reverses the conditioning ladder')
        canonical_maps[parent_id] = push
        parents[parent_id] = {'delivery': parent_delivery, 'fan': parent_fan, 'oriented_fan': oriented_parent_fan, 'oriented_net': parent_net, 'net_recovery_residual': float(abs(parent_net - net)), 'total_variation': parent_tv, 'kappa': parent_kappa, 'conditioning_valid': parent_kappa is not None, 'child_total_variation': gross, 'child_ge_parent_total_variation': child_ge_parent, 'hidden_total_variation_increment': hidden_increment, 'hidden_total_variation_fraction': hidden_fraction, 'parent_kappa_le_child_kappa': kappa_order_ok}
    return {'euclidean_delivery_geometry': {'frame_id': frame_id, 'metric_kind': 'EUCLIDEAN_COORDINATE_L2', 'consumer_id': direction_id, 'scope': 'FIXED_FINE_DELIVERY_KINEMATICS'}, 'row_fan': raw_fan, 'oriented_row_fan': oriented_fan, 'resultant_delivery': resultant, 'direct_margin_delta': direct_margin, 'oriented_net': net, 'positive_mass': positive, 'negative_mass': negative, 'gross_mass': gross, 'fan_closure_residual': fan_closure_residual, 'tolerance': closure_tolerance, 'cancellation_fraction': cancellation_fraction, 'CS': cs, 'kappa': kappa, 'conditioning_identity_residual': conditioning_identity_residual, 'conditioning_valid': disposition == 'PASS', 'vector_kinematic_cancellation': {'fraction': vector_cancellation_fraction, 'resultant_l2': resultant_norm, 'constituent_l2_sum': constituent_norm_sum, 'defined': vector_cancellation_fraction is not None, 'void_code': vector_void_code}, 'resultant_consumer_geometry': {'orthogonal_fraction': orthogonal_fraction, 'orthogonal_l2': orthogonal_norm, 'resultant_l2': resultant_norm, 'consumer_l2': consumer_norm, 'consumer_orthogonality_residual': orthogonality_residual, 'defined': orthogonal_fraction is not None, 'void_code': orthogonal_void_code}, 'signed_effective_support': {'formula': 'SQUARED_MASS_OVER_SQUARED_WEIGHT_SUM', 'positive': effective_support(positive_values), 'negative': effective_support(negative_values), 'positive_count': int(positive_values.size), 'negative_count': int(negative_values.size)}, 'two_constituent_geometry': two_constituent_geometry, 'parent_maps': canonical_maps, 'parents': parents, 'disposition': disposition, 'void_code': void_code}

def _derive_fine(primitive: Mapping[str, Any], binding: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    p = _validate_fine_fan_authority(primitive, binding)
    delivery = binding['actual_full_delivery']
    rows = _array('fine_deliveries', p['fine_deliveries'], ndim=2)
    if rows.shape[0] == 0 or rows.shape[1] != delivery.size:
        _fail('A_PROVENANCE_MISMATCH', 'fine_deliveries must be nonempty [row, delivery-axis]')
    row_ids = _ids('row_ids', p['row_ids'], size=rows.shape[0])
    consumer = _array('consumer', p['consumer'], ndim=1, shape=(delivery.size,))
    consumer_id = _id('consumer_id', p['consumer_id'])
    consumer_frame_id = _id('consumer_frame_id', p['consumer_frame_id'])
    if consumer_frame_id != binding['delivery_frame_id']:
        _fail('A_PROVENANCE_MISMATCH', 'consumer and delivered direction are not in one declared frame')
    orientation = _orientation(p['orientation'])
    parent_maps = p['parent_maps']
    expected_deliveries = p['expected_parent_deliveries']
    expected_fans = p['expected_parent_fans']
    if not all((isinstance(value, Mapping) for value in (parent_maps, expected_deliveries, expected_fans))):
        _fail('A_PROVENANCE_MISMATCH', 'parent maps and independent expectations must be mappings')
    if not parent_maps:
        _fail('B_COMPARISON_CAPABILITY_UNLANDED', 'fine fan authority requires a nonempty frozen parent topology', level='STOP/BLOCKED')
    if set(parent_maps) != set(expected_deliveries) or set(parent_maps) != set(expected_fans):
        _fail('A_PROVENANCE_MISMATCH', 'every parent map requires independent delivery and fan expectations')
    coordinates = constituent_resultant_coordinates(rows, consumer, orientation=orientation, parent_maps=parent_maps, delivery_frame_id=consumer_frame_id, consumer_id=consumer_id)
    fine_sum = coordinates['resultant_delivery']
    delivery_residual = _exact('complete fine fan -> full native delivery', delivery, fine_sum)
    raw_fan = coordinates['row_fan']
    direct_margin = coordinates['direct_margin_delta']
    net = coordinates['oriented_net']
    if net != orientation * direct_margin:
        _fail('A_NATIVE_RESIDUAL_NONZERO', 'fine scalar fan does not exactly recover the native delivered margin')
    canonical_maps = coordinates['parent_maps']
    parents = coordinates['parents']
    for parent_id in sorted(canonical_maps):
        parent_delivery = parents[parent_id]['delivery']
        parent_fan = parents[parent_id]['fan']
        expected_delivery = _array(f'expected_parent_deliveries[{parent_id}]', expected_deliveries[parent_id], ndim=2, shape=parent_delivery.shape)
        expected_fan = _array(f'expected_parent_fans[{parent_id}]', expected_fans[parent_id], ndim=1, shape=parent_fan.shape)
        _exact(f'parent delivery {parent_id}', expected_delivery, parent_delivery)
        _exact(f'parent fan {parent_id}', expected_fan, parent_fan)
        parents[parent_id]['delivery_recovery_residual'] = 0.0
        parents[parent_id]['fan_recovery_residual'] = 0.0
    canonical = {'schema_version': FINE_FAN_AUTHORITY_VERSION, 'read_kind': 'TYPED_NATIVE_READ', 'evidence_grade': 'PLANT_CAPABILITY', 'direction_binding_digest': binding['binding_digest'], 'source_artifact_sha256': _sha('source_artifact_sha256', p['source_artifact_sha256']), 'reader_module_sha256': _sha('reader_module_sha256', p['reader_module_sha256']), 'certificate_residual': 0.0, 'tolerance': 0.0, 'row_ids': row_ids, 'grain_id': _id('grain_id', p['grain_id']), 'fine_deliveries': rows, 'consumer': consumer, 'consumer_id': consumer_id, 'consumer_frame_id': consumer_frame_id, 'orientation': orientation, 'parent_maps': canonical_maps, 'expected_parent_deliveries': {key: _array(f'expected_parent_deliveries[{key}]', expected_deliveries[key], ndim=2) for key in sorted(expected_deliveries)}, 'expected_parent_fans': {key: _array(f'expected_parent_fans[{key}]', expected_fans[key], ndim=1) for key in sorted(expected_fans)}}
    canonical['authority_digest'] = _digest(FINE_FAN_AUTHORITY_VERSION, {key: canonical[key] for key in canonical if key != 'authority_digest'})
    derived = {'row_fan': raw_fan, 'oriented_row_fan': coordinates['oriented_row_fan'], 'fine_delivery_sum': fine_sum, 'direct_margin_delta': direct_margin, 'oriented_net': net, 'positive_mass': coordinates['positive_mass'], 'negative_mass': coordinates['negative_mass'], 'gross_mass': coordinates['gross_mass'], 'cancellation_fraction': coordinates['cancellation_fraction'], 'CS': coordinates['CS'], 'kappa': coordinates['kappa'], 'conditioning_valid': coordinates['conditioning_valid'], 'euclidean_delivery_geometry': coordinates['euclidean_delivery_geometry'], 'vector_kinematic_cancellation': coordinates['vector_kinematic_cancellation'], 'resultant_consumer_geometry': coordinates['resultant_consumer_geometry'], 'signed_effective_support': coordinates['signed_effective_support'], 'two_constituent_geometry': coordinates['two_constituent_geometry'], 'parents': parents, 'delivery_closure_residual': delivery_residual, 'fan_closure_residual': 0.0, 'parent_recovery_residual': 0.0, 'disposition': coordinates['disposition'], 'void_code': coordinates['void_code']}
    return (canonical, derived)

def certify_fine_fan_map(binding: Mapping[str, Any], authority: Mapping[str, Any] | None=None, *, map_id: str) -> dict[str, Any]:
    """Certify one hash-sealed typed native fan authority and its exact pushforwards."""
    binding = validate_direction_binding(binding)
    primitive, derived = _derive_fine(authority, binding)
    record = _seal(kind=FINE_FAN, map_id=map_id, source_type='NATIVE_FULL_DELIVERY', target_type='COMPLETE_ORIENTED_DECISION_FAN', source_frame_id=binding['delivery_frame_id'], target_frame_id=primitive['consumer_frame_id'], shared_slice_id=None, binding=binding, primitive=primitive, derived=derived)
    return validate_comparison_record(record, binding)
_STANDING_KEYS = frozenset({'standing_id', 'standing_bank_digest', 'standing_vector_digest', 'standing_frame_id', 'comparison_axis_ids', 'source_to_comparison', 'source_recovery', 'standing_vector', 'standing_to_comparison', 'standing_recovery', 'metric', 'metric_id'})

def _derive_standing(primitive: Mapping[str, Any], binding: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    p = _strict('standing.primitive', primitive, _STANDING_KEYS)
    source = binding['source_coordinate']
    source_map = _array('source_to_comparison', p['source_to_comparison'], ndim=2)
    if source_map.shape[1] != source.size or source_map.shape[0] == 0:
        _fail('A_PROVENANCE_MISMATCH', 'source_to_comparison has incompatible shape')
    n_comparison = source_map.shape[0]
    source_recovery = _array('source_recovery', p['source_recovery'], ndim=2, shape=(source.size, n_comparison))
    standing = _array('standing_vector', p['standing_vector'], ndim=1)
    standing_map = _array('standing_to_comparison', p['standing_to_comparison'], ndim=2)
    if standing_map.shape != (n_comparison, standing.size):
        _fail('A_PROVENANCE_MISMATCH', 'standing_to_comparison has incompatible shape')
    standing_recovery = _array('standing_recovery', p['standing_recovery'], ndim=2, shape=(standing.size, n_comparison))
    metric = _array('metric', p['metric'], ndim=2, shape=(n_comparison, n_comparison))
    if not np.array_equal(metric, metric.T):
        _fail('A_PROVENANCE_MISMATCH', 'comparison metric must be exactly symmetric')
    try:
        np.linalg.cholesky(metric)
    except np.linalg.LinAlgError:
        _fail('A_PROVENANCE_MISMATCH', 'comparison metric must be positive definite')
    transported_source = source_map @ source
    transported_standing = standing_map @ standing
    _exact('source realized-map recovery', source, source_recovery @ transported_source)
    _exact('standing realized-map recovery', standing, standing_recovery @ transported_standing)
    source_norm_sq = float(transported_source @ metric @ transported_source)
    standing_norm_sq = float(transported_standing @ metric @ transported_standing)
    if source_norm_sq < 0.0 or standing_norm_sq < 0.0:
        _fail('A_NATIVE_RESIDUAL_NONZERO', 'positive metric produced a negative squared norm')
    source_norm, standing_norm = (math.sqrt(source_norm_sq), math.sqrt(standing_norm_sq))
    if source_norm == 0.0 or standing_norm == 0.0:
        disposition, void_code = ('VOID', 'V_STANDING_ZERO_VECTOR')
        cosine = absolute_cosine = None
    else:
        cosine = float(transported_source @ metric @ transported_standing / (source_norm * standing_norm))
        if abs(cosine) > 1.0 + 8.0 * np.finfo(np.float64).eps:
            _fail('A_NATIVE_RESIDUAL_NONZERO', f'standing cosine escaped [-1,1]: {cosine!r}')
        cosine = float(np.clip(cosine, -1.0, 1.0))
        absolute_cosine = abs(cosine)
        disposition, void_code = ('PASS', None)
    standing_frame_id = _id('standing_frame_id', p['standing_frame_id'])
    vector_digest = gd.canonical_sha256('atlas-g185-standing-vector-v1', arrays=(('standing_vector', standing),), fields=(p['standing_id'], standing_frame_id, tuple(p['comparison_axis_ids'])))
    if _sha('standing_vector_digest', p['standing_vector_digest']) != vector_digest:
        _fail('A_PROVENANCE_MISMATCH', 'standing vector digest does not replay')
    canonical = {'standing_id': _id('standing_id', p['standing_id']), 'standing_bank_digest': _sha('standing_bank_digest', p['standing_bank_digest']), 'standing_vector_digest': vector_digest, 'standing_frame_id': standing_frame_id, 'comparison_axis_ids': _ids('comparison_axis_ids', p['comparison_axis_ids'], size=n_comparison), 'source_to_comparison': source_map, 'source_recovery': source_recovery, 'standing_vector': standing, 'standing_to_comparison': standing_map, 'standing_recovery': standing_recovery, 'metric': metric, 'metric_id': _id('metric_id', p['metric_id'])}
    derived = {'transported_direction': transported_source, 'transported_standing': transported_standing, 'direction_norm': source_norm, 'standing_norm': standing_norm, 'signed_cosine': cosine, 'absolute_cosine': absolute_cosine, 'source_recovery_residual': 0.0, 'standing_recovery_residual': 0.0, 'metric_symmetry_residual': 0.0, 'disposition': disposition, 'void_code': void_code}
    return (canonical, derived)

def standing_vector_sha256(standing_vector: Any, *, standing_id: str, standing_frame_id: str, comparison_axis_ids: Sequence[str]) -> str:
    """Compute the content identity required by :func:`certify_standing_map`."""
    vector = _array('standing_vector', standing_vector, ndim=1)
    return gd.canonical_sha256('atlas-g185-standing-vector-v1', arrays=(('standing_vector', vector),), fields=(_id('standing_id', standing_id), _id('standing_frame_id', standing_frame_id), _ids('comparison_axis_ids', comparison_axis_ids)))

def certify_standing_map(binding: Mapping[str, Any], standing_vector: Any, *, map_id: str, standing_id: str, standing_bank_digest: str, standing_vector_digest: str, standing_frame_id: str, comparison_frame_id: str, comparison_axis_ids: Sequence[str], source_to_comparison: Any, source_recovery: Any, standing_to_comparison: Any, standing_recovery: Any, metric: Any, metric_id: str) -> dict[str, Any]:
    """Compare a certified direction and standing vector only through explicit reversible maps."""
    binding = validate_direction_binding(binding)
    primitive, derived = _derive_standing({'standing_id': standing_id, 'standing_bank_digest': standing_bank_digest, 'standing_vector_digest': standing_vector_digest, 'standing_frame_id': standing_frame_id, 'comparison_axis_ids': comparison_axis_ids, 'source_to_comparison': source_to_comparison, 'source_recovery': source_recovery, 'standing_vector': standing_vector, 'standing_to_comparison': standing_to_comparison, 'standing_recovery': standing_recovery, 'metric': metric, 'metric_id': metric_id}, binding)
    record = _seal(kind=STANDING, map_id=map_id, source_type='DIRECTION_SOURCE_COORDINATE', target_type='STANDING_COMPARISON_METRIC', source_frame_id=binding['source_frame_id'], target_frame_id=comparison_frame_id, shared_slice_id=None, binding=binding, primitive=primitive, derived=derived)
    return validate_comparison_record(record, binding)
_SLICE_KEYS = frozenset({'shared_slice_id', 'source_support_id', 'target_support_id', 'shared_axis_ids', 'source_support_axis_ids', 'target_support_axis_ids', 'source_identification', 'target_identification', 'source_identification_map_id', 'target_identification_map_id', 'role_recovery_map_ids', 'role_recovery_maps'})

def _derive_slice(primitive: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    p = _strict('shared_slice.primitive', primitive, _SLICE_KEYS)
    shared = _ids('shared_axis_ids', p['shared_axis_ids'])
    source = _ids('source_support_axis_ids', p['source_support_axis_ids'])
    target = _ids('target_support_axis_ids', p['target_support_axis_ids'])
    if not shared or not source or (not target):
        _fail('V_RESET_COMPARISON_UNTYPED', 'a typed shared slice and both supports must be nonempty', level='VOID')
    source_map = _binary('source_identification', p['source_identification'], shape=(len(source), len(shared)))
    target_map = _binary('target_identification', p['target_identification'], shape=(len(target), len(shared)))
    for name, matrix in (('source', source_map), ('target', target_map)):
        if np.any(matrix.sum(axis=0) != 1) or np.any(matrix.sum(axis=1) > 1):
            _fail('A_PROVENANCE_MISMATCH', f'{name} shared-slice map must be an injective identification')
        _exact(f'{name} shared recovery', np.eye(len(shared), dtype=np.uint8), matrix.T @ matrix)
    recovery_ids = _ids('role_recovery_map_ids', p['role_recovery_map_ids'])
    if not recovery_ids:
        _fail('B_COMPARISON_CAPABILITY_UNLANDED', 'shared slice requires at least one explicit role-recovery map', level='STOP/BLOCKED')
    if not isinstance(p['role_recovery_maps'], Mapping) or set(p['role_recovery_maps']) != set(recovery_ids):
        _fail('A_PROVENANCE_MISMATCH', 'role-recovery map definitions must exactly match their IDs')
    role_recovery_maps: dict[str, np.ndarray] = {}
    identity = np.eye(len(shared), dtype=np.uint8)
    for map_id in recovery_ids:
        recovery = _binary(f'role_recovery_maps[{map_id}]', p['role_recovery_maps'][map_id], shape=(len(shared), len(shared)))
        _exact(f'role recovery left inverse {map_id}', identity, recovery.T @ recovery)
        _exact(f'role recovery right inverse {map_id}', identity, recovery @ recovery.T)
        role_recovery_maps[map_id] = recovery
    source_indices = tuple((int(np.argmax(source_map[:, i])) for i in range(len(shared))))
    target_indices = tuple((int(np.argmax(target_map[:, i])) for i in range(len(shared))))
    preserved_pairs = tuple(((source[i], target[j]) for i, j in zip(source_indices, target_indices)))
    removed = tuple((source[i] for i in range(len(source)) if not np.any(source_map[i])))
    added = tuple((target[i] for i in range(len(target)) if not np.any(target_map[i])))
    reordered = tuple((pair for pair, source_i, target_i in zip(preserved_pairs, source_indices, target_indices) if source_i != target_i))
    canonical = {'shared_slice_id': _id('shared_slice_id', p['shared_slice_id']), 'source_support_id': _id('source_support_id', p['source_support_id']), 'target_support_id': _id('target_support_id', p['target_support_id']), 'shared_axis_ids': shared, 'source_support_axis_ids': source, 'target_support_axis_ids': target, 'source_identification': source_map, 'target_identification': target_map, 'source_identification_map_id': _id('source_identification_map_id', p['source_identification_map_id']), 'target_identification_map_id': _id('target_identification_map_id', p['target_identification_map_id']), 'role_recovery_map_ids': recovery_ids, 'role_recovery_maps': role_recovery_maps}
    derived = {'source_indices': source_indices, 'target_indices': target_indices, 'preserved_support': preserved_pairs, 'removed_support': removed, 'added_support': added, 'reordered_support': reordered, 'source_recovery_residual': 0.0, 'target_recovery_residual': 0.0, 'disposition': 'PASS', 'void_code': None}
    return (canonical, derived)

def build_shared_slice_map(binding: Mapping[str, Any], *, map_id: str, shared_slice_id: str, source_support_id: str, target_support_id: str, shared_axis_ids: Sequence[str], source_support_axis_ids: Sequence[str], target_support_axis_ids: Sequence[str], source_identification: Any, target_identification: Any, source_identification_map_id: str, target_identification_map_id: str, role_recovery_map_ids: Sequence[str], role_recovery_maps: Mapping[str, Any], source_frame_id: str, target_frame_id: str) -> dict[str, Any]:
    """Build a typed shared slice through two exact injection maps."""
    binding = validate_direction_binding(binding)
    primitive, derived = _derive_slice({'shared_slice_id': shared_slice_id, 'source_support_id': source_support_id, 'target_support_id': target_support_id, 'shared_axis_ids': shared_axis_ids, 'source_support_axis_ids': source_support_axis_ids, 'target_support_axis_ids': target_support_axis_ids, 'source_identification': source_identification, 'target_identification': target_identification, 'source_identification_map_id': source_identification_map_id, 'target_identification_map_id': target_identification_map_id, 'role_recovery_map_ids': role_recovery_map_ids, 'role_recovery_maps': role_recovery_maps})
    record = _seal(kind=SHARED_SLICE, map_id=map_id, source_type='SOURCE_ACTIVE_SUPPORT', target_type='TARGET_ACTIVE_SUPPORT', source_frame_id=source_frame_id, target_frame_id=target_frame_id, shared_slice_id=shared_slice_id, binding=binding, primitive=primitive, derived=derived)
    return validate_comparison_record(record, binding)
_MODE_KEYS = frozenset({'mode_id', 'sigma', 'k_star', 'ordered_roster', 'active_support_id', 'active_support_axis_ids', 'chart_id', 'snapshot_certificate_digest', 'snapshot_residual', 'mode_digest'})

def build_mode_record(*, mode_id: str, sigma: str, k_star: int, ordered_roster: Sequence[str], active_support_id: str, active_support_axis_ids: Sequence[str], chart_id: str, snapshot_certificate_digest: str, snapshot_residual: float) -> dict[str, Any]:
    """Seal the complete discrete assembly identity inspected at one guard dose."""
    definition = {'mode_id': _id('mode_id', mode_id), 'sigma': _id('sigma', sigma), 'k_star': _integer('k_star', k_star), 'ordered_roster': _ids('ordered_roster', ordered_roster), 'active_support_id': _id('active_support_id', active_support_id), 'active_support_axis_ids': _ids('active_support_axis_ids', active_support_axis_ids), 'chart_id': _id('chart_id', chart_id), 'snapshot_certificate_digest': _sha('snapshot_certificate_digest', snapshot_certificate_digest), 'snapshot_residual': _zero('snapshot_residual', snapshot_residual)}
    return {**definition, 'mode_digest': _digest('atlas-g185-mode-record-v1', definition)}

def _mode(value: Any) -> dict[str, Any]:
    record = _strict('mode_record', value, _MODE_KEYS)
    rebuilt = build_mode_record(**{key: record[key] for key in _MODE_KEYS if key != 'mode_digest'})
    if _sha('mode_digest', record['mode_digest']) != rebuilt['mode_digest']:
        _fail('A_PROVENANCE_MISMATCH', 'mode digest does not replay')
    return rebuilt

def _mode_key(mode: Mapping[str, Any]) -> tuple[Any, ...]:
    return (mode['sigma'], mode['k_star'], mode['ordered_roster'], mode['active_support_id'], mode['active_support_axis_ids'], mode['chart_id'])
_EXACT_EVENT_KEYS = frozenset({'schema_version', 'read_kind', 'evidence_grade', 'direction_binding_digest', 'schedule_id', 'schedule_kind', 'orientation', 'units', 'path_magnitudes', 'cumulative_costs', 'mode_digests', 'frame_ids', 'first_transition_index', 'edge_id', 'transition_event_id', 'branch_policy_id', 'mode_classifier_id', 'edge_map_id', 'shared_slice_id', 'shared_slice_certificate_digest', 'source_frame_id', 'target_frame_id', 'event_path_magnitude', 'event_cumulative_cost_or_null', 'source_artifact_sha256', 'reader_module_sha256', 'certificate_residual', 'tolerance', 'certificate_digest'})

def _validate_exact_event_authority(value: Mapping[str, Any], binding: Mapping[str, Any], primitive: Mapping[str, Any], modes: Sequence[Mapping[str, Any]], frames: Sequence[str], first: int, shared: Mapping[str, Any]) -> dict[str, Any]:
    if not value:
        _fail('B_COMPARISON_CAPABILITY_UNLANDED', 'exact guard requires a replayable transition-event authority', level='STOP/BLOCKED')
    cert = _strict('exact_event_authority', value, _EXACT_EVENT_KEYS)
    if cert['schema_version'] != EXACT_EVENT_AUTHORITY_VERSION:
        _fail('B_COMPARISON_CAPABILITY_UNLANDED', 'exact guard requires a v1 transition-event authority', level='STOP/BLOCKED')
    if cert['read_kind'] != 'NATIVE_FROM_WEIGHTS' or cert['evidence_grade'] != 'PLANT_CAPABILITY':
        _fail('B_COMPARISON_CAPABILITY_UNLANDED', 'exact event is not a plant-grade native certificate', level='STOP/BLOCKED')
    canonical = {'schema_version': EXACT_EVENT_AUTHORITY_VERSION, 'read_kind': 'NATIVE_FROM_WEIGHTS', 'evidence_grade': 'PLANT_CAPABILITY', 'direction_binding_digest': _sha('direction_binding_digest', cert['direction_binding_digest']), 'schedule_id': _id('schedule_id', cert['schedule_id']), 'schedule_kind': _id('schedule_kind', cert['schedule_kind']), 'orientation': _orientation(cert['orientation']), 'units': _id('units', cert['units']), 'path_magnitudes': _array('event.path_magnitudes', cert['path_magnitudes'], ndim=1), 'cumulative_costs': _array('event.cumulative_costs', cert['cumulative_costs'], ndim=1), 'mode_digests': _ids('mode_digests', cert['mode_digests'], size=len(modes), unique=False), 'frame_ids': _ids('event.frame_ids', cert['frame_ids'], size=len(frames), unique=False), 'first_transition_index': _integer('first_transition_index', cert['first_transition_index'], minimum=1), 'edge_id': _id('edge_id', cert['edge_id']), 'transition_event_id': _id('transition_event_id', cert['transition_event_id']), 'branch_policy_id': _id('branch_policy_id', cert['branch_policy_id']), 'mode_classifier_id': _id('mode_classifier_id', cert['mode_classifier_id']), 'edge_map_id': _id('edge_map_id', cert['edge_map_id']), 'shared_slice_id': _id('shared_slice_id', cert['shared_slice_id']), 'shared_slice_certificate_digest': _sha('shared_slice_certificate_digest', cert['shared_slice_certificate_digest']), 'source_frame_id': _id('source_frame_id', cert['source_frame_id']), 'target_frame_id': _id('target_frame_id', cert['target_frame_id']), 'event_path_magnitude': _float('event_path_magnitude', cert['event_path_magnitude'], nonnegative=True), 'event_cumulative_cost_or_null': None if cert['event_cumulative_cost_or_null'] is None else _float('event_cumulative_cost_or_null', cert['event_cumulative_cost_or_null'], nonnegative=True), 'source_artifact_sha256': _sha('source_artifact_sha256', cert['source_artifact_sha256']), 'reader_module_sha256': _sha('reader_module_sha256', cert['reader_module_sha256']), 'certificate_residual': _zero('event certificate_residual', cert['certificate_residual']), 'tolerance': _zero('event tolerance', cert['tolerance'])}
    retained = _sha('certificate_digest', cert['certificate_digest'])
    if retained != _digest(EXACT_EVENT_AUTHORITY_VERSION, canonical):
        _fail('A_PROVENANCE_MISMATCH', 'exact transition-event authority digest does not replay')
    expected = {'direction_binding_digest': binding['binding_digest'], 'schedule_id': primitive['schedule_id'], 'schedule_kind': primitive['schedule_kind'], 'orientation': primitive['orientation'], 'units': primitive['units'], 'mode_digests': tuple((mode['mode_digest'] for mode in modes)), 'frame_ids': tuple(frames), 'first_transition_index': first, 'edge_id': primitive['edge_id'], 'branch_policy_id': primitive['branch_policy_id'], 'mode_classifier_id': primitive['mode_classifier_id'], 'edge_map_id': primitive['edge_map_id'], 'shared_slice_id': shared['shared_slice_id'], 'shared_slice_certificate_digest': shared['certificate_digest'], 'source_frame_id': binding['source_frame_id'], 'target_frame_id': frames[first]}
    for field, expected_value in expected.items():
        if canonical[field] != expected_value:
            _fail('A_PROVENANCE_MISMATCH', f'exact event {field} does not replay the inspected schedule')
    _exact('exact event path schedule', primitive['path_magnitudes'], canonical['path_magnitudes'])
    _exact('exact event cost schedule', primitive['cumulative_costs'], canonical['cumulative_costs'])
    if canonical['event_path_magnitude'] != float(primitive['path_magnitudes'][first]):
        _fail('A_PROVENANCE_MISMATCH', 'exact event path magnitude does not equal the certified stopping point')
    if primitive['schedule_kind'] == 'PULSE_COST':
        expected_cost = float(primitive['cumulative_costs'][first])
        if canonical['event_cumulative_cost_or_null'] != expected_cost:
            _fail('A_PROVENANCE_MISMATCH', 'exact event cumulative cost does not equal the stopping point')
    elif canonical['event_cumulative_cost_or_null'] is not None:
        _fail('A_PROVENANCE_MISMATCH', 'non-pulse exact events cannot carry cumulative cost')
    return {**canonical, 'certificate_digest': retained}
_GUARD_KEYS = frozenset({'schedule_id', 'schedule_kind', 'orientation', 'units', 'path_magnitudes', 'cumulative_costs', 'modes', 'frame_ids', 'edge_id', 'exact_event_authority', 'branch_policy_id', 'mode_classifier_id', 'edge_map_id', 'shared_slice_id', 'shared_slice_certificate_digest', 'quantifier_class'})

def _derive_guard(primitive: Mapping[str, Any], binding: Mapping[str, Any], slices: Mapping[str, Mapping[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    p = _strict('guard.primitive', primitive, _GUARD_KEYS)
    magnitudes = _array('path_magnitudes', p['path_magnitudes'], ndim=1)
    if magnitudes.size == 0 or magnitudes[0] != 0.0 or np.any(np.diff(magnitudes) <= 0.0):
        _fail('V_GUARD_SCHEDULE_INVALID', 'path magnitudes must start at 0 and increase strictly', level='VOID')
    modes = tuple((_mode(item) for item in p['modes']))
    frames = _ids('frame_ids', p['frame_ids'], size=magnitudes.size, unique=False)
    if len(modes) != magnitudes.size:
        _fail('A_PROVENANCE_MISMATCH', 'guard schedule requires one complete mode per inspected dose')
    baseline = modes[0]
    first = next((i for i, mode in enumerate(modes[1:], 1) if _mode_key(mode) != _mode_key(baseline)), None)
    if any((frame != binding['source_frame_id'] for frame in frames[:first if first is not None else len(frames)])):
        _fail('A_PROVENANCE_MISMATCH', 'source frame drifted before the first guard')
    kind = _id('schedule_kind', p['schedule_kind'])
    if kind not in {'SIGNED_DOSE', 'SIGNED_DISTANCE', 'PULSE_COST'}:
        _fail('V_GUARD_SCHEDULE_INVALID', f'unsupported guard schedule kind {kind!r}', level='VOID')
    orientation = _orientation(p['orientation'])
    costs = _array('cumulative_costs', p['cumulative_costs'], ndim=1)
    if kind == 'PULSE_COST':
        if costs.shape != magnitudes.shape or costs[0] != 0.0 or np.any(np.diff(costs) < 0.0):
            _fail('V_GUARD_SCHEDULE_INVALID', 'PULSE_COST requires one nondecreasing cumulative cost per dose', level='VOID')
    elif costs.size != 0:
        _fail('A_PROVENANCE_MISMATCH', 'non-pulse guard schedules must carry an empty cost array')
    edge_id = None if p['edge_id'] is None else _id('edge_id', p['edge_id'])
    event_authority_value = p['exact_event_authority']
    if event_authority_value is not None and (not isinstance(event_authority_value, Mapping)):
        _fail('A_PROVENANCE_MISMATCH', 'exact_event_authority must be an object or null')
    shared_id = None if p['shared_slice_id'] is None else _id('shared_slice_id', p['shared_slice_id'])
    shared_digest = None if p['shared_slice_certificate_digest'] is None else _sha('shared_slice_certificate_digest', p['shared_slice_certificate_digest'])
    if first is None:
        if event_authority_value is not None or edge_id is not None or shared_id is not None or (shared_digest is not None):
            _fail('A_PROVENANCE_MISMATCH', 'right-censored guard cannot carry a realized edge')
        status, censoring = ('RIGHT_CENSORED', 'RIGHT_CENSORED')
        exact_value = bracket = None
        bound = float(magnitudes[-1])
        relation = '>=' if orientation == 1 else '<='
        target_mode = changed = None
    else:
        if edge_id is None or shared_id is None or shared_digest is None:
            _fail('B_COMPARISON_CAPABILITY_UNLANDED', 'a realized/bracketed edge requires its typed shared slice', level='STOP/BLOCKED')
        if shared_id not in slices:
            _fail('A_PROVENANCE_MISMATCH', f'guard references unknown shared slice {shared_id!r}')
        shared = slices[shared_id]
        if shared['certificate_digest'] != shared_digest:
            _fail('A_PROVENANCE_MISMATCH', 'guard shared-slice digest mismatch')
        target_mode = modes[first]
        sp = shared['primitive']
        if shared['source_frame_id'] != binding['source_frame_id']:
            _fail('A_PROVENANCE_MISMATCH', 'shared slice source frame differs from the direction binding')
        if frames[first] != shared['target_frame_id']:
            _fail('A_PROVENANCE_MISMATCH', 'guard target frame differs from the shared-slice target frame')
        if sp['source_support_id'] != baseline['active_support_id'] or sp['target_support_id'] != target_mode['active_support_id']:
            _fail('A_PROVENANCE_MISMATCH', 'shared slice does not type the guard source/target supports')
        if tuple(sp['source_support_axis_ids']) != baseline['active_support_axis_ids'] or tuple(sp['target_support_axis_ids']) != target_mode['active_support_axis_ids']:
            _fail('A_PROVENANCE_MISMATCH', 'shared-slice axes do not recover the complete source/target supports')
        fields = ('sigma', 'k_star', 'ordered_roster', 'active_support_id', 'active_support_axis_ids', 'chart_id')
        changed = tuple((field for field in fields if baseline[field] != target_mode[field]))
        if event_authority_value is not None:
            event_authority = _validate_exact_event_authority(event_authority_value, binding, p, modes, frames, first, shared)
            event_id = event_authority['transition_event_id']
            status, censoring, bracket, bound = ('REALIZED', None, None, None)
            exact_value = float(costs[first] if kind == 'PULSE_COST' else orientation * magnitudes[first])
        else:
            event_authority = None
            event_id = None
            status, censoring, exact_value, bound = ('BRACKETED', 'BRACKETED', None, None)
            bracket = np.array([magnitudes[first - 1], magnitudes[first]], dtype=np.float64)
    if first is None:
        event_authority = None
        event_id = None
    canonical = {'schedule_id': _id('schedule_id', p['schedule_id']), 'schedule_kind': kind, 'orientation': orientation, 'units': _id('units', p['units']), 'path_magnitudes': magnitudes, 'cumulative_costs': costs, 'modes': modes, 'frame_ids': frames, 'edge_id': edge_id, 'exact_event_authority': event_authority, 'branch_policy_id': _id('branch_policy_id', p['branch_policy_id']), 'mode_classifier_id': _id('mode_classifier_id', p['mode_classifier_id']), 'edge_map_id': _id('edge_map_id', p['edge_map_id']), 'shared_slice_id': shared_id, 'shared_slice_certificate_digest': shared_digest, 'quantifier_class': _id('quantifier_class', p['quantifier_class'])}
    if canonical['quantifier_class'] != 'REALIZED':
        _fail('A_PROVENANCE_MISMATCH', 'G185 guard maps are schedule-relative REALIZED objects')
    derived = {'status': status, 'first_transition_index': first, 'transition_event_id': event_id, 'exact_event_certificate_digest': None if event_authority is None else event_authority['certificate_digest'], 'source_mode': baseline, 'target_mode': target_mode, 'first_changed_fields': changed, 'exact_reported_value': exact_value, 'path_magnitude_bracket': bracket, 'path_magnitude_bound': bound, 'bound_relation': relation if first is None else None, 'censoring': censoring, 'disposition': 'PASS', 'void_code': None}
    return (canonical, derived)

def certify_guard_map(binding: Mapping[str, Any], *, map_id: str, schedule_id: str, schedule_kind: str, orientation: int, units: str, path_magnitudes: Any, cumulative_costs: Any, modes: Sequence[Mapping[str, Any]], frame_ids: Sequence[str], edge_id: str | None, exact_event_authority: Mapping[str, Any] | None, branch_policy_id: str, mode_classifier_id: str, edge_map_id: str, shared_slice: Mapping[str, Any] | None) -> dict[str, Any]:
    """Classify the first complete-mode transition on one immutable oriented schedule."""
    binding = validate_direction_binding(binding)
    slices: dict[str, Mapping[str, Any]] = {}
    shared_id = shared_digest = target_frame = None
    if shared_slice is not None:
        shared = validate_comparison_record(shared_slice, binding)
        if shared['kind'] != SHARED_SLICE:
            _fail('A_PROVENANCE_MISMATCH', 'guard shared_slice is not a shared-slice record')
        shared_id, shared_digest = (shared['shared_slice_id'], shared['certificate_digest'])
        target_frame = shared['target_frame_id']
        slices[shared_id] = shared
    primitive, derived = _derive_guard({'schedule_id': schedule_id, 'schedule_kind': schedule_kind, 'orientation': orientation, 'units': units, 'path_magnitudes': path_magnitudes, 'cumulative_costs': cumulative_costs, 'modes': modes, 'frame_ids': frame_ids, 'edge_id': edge_id, 'exact_event_authority': exact_event_authority, 'branch_policy_id': branch_policy_id, 'mode_classifier_id': mode_classifier_id, 'edge_map_id': edge_map_id, 'shared_slice_id': shared_id, 'shared_slice_certificate_digest': shared_digest, 'quantifier_class': 'REALIZED'}, binding, slices)
    record = _seal(kind=GUARD, map_id=map_id, source_type='ORIENTED_NATIVE_SCHEDULE', target_type='FIRST_ASSEMBLY_MODE_EDGE', source_frame_id=binding['source_frame_id'], target_frame_id=target_frame or binding['source_frame_id'], shared_slice_id=shared_id, binding=binding, primitive=primitive, derived=derived)
    return validate_comparison_record(record, binding, shared_slices=slices)
_RESET_ENDPOINT_KEYS = frozenset({'schema_version', 'read_kind', 'evidence_grade', 'direction_binding_digest', 'side', 'transition_event_id', 'guard_map_id', 'guard_certificate_digest', 'shared_slice_id', 'shared_slice_certificate_digest', 'stopping_convention', 'mode_digest', 'support_id', 'support_axis_ids', 'frame_id', 'native_value', 'source_artifact_sha256', 'reader_module_sha256', 'certificate_residual', 'tolerance', 'certificate_digest'})

def _validate_reset_endpoint_authority(value: Mapping[str, Any] | None, binding: Mapping[str, Any], *, side: str, guard: Mapping[str, Any], shared: Mapping[str, Any], stopping_convention: str) -> dict[str, Any]:
    if value is None or (isinstance(value, Mapping) and (not value)):
        _fail('B_COMPARISON_CAPABILITY_UNLANDED', f'reset requires a replayable {side} endpoint authority', level='STOP/BLOCKED')
    cert = _strict(f'reset.{side.lower()}_endpoint_authority', value, _RESET_ENDPOINT_KEYS)
    if cert['schema_version'] != RESET_ENDPOINT_AUTHORITY_VERSION:
        _fail('B_COMPARISON_CAPABILITY_UNLANDED', 'reset requires v1 native endpoint authorities', level='STOP/BLOCKED')
    if cert['read_kind'] != 'NATIVE_FROM_WEIGHTS' or cert['evidence_grade'] != 'PLANT_CAPABILITY':
        _fail('B_COMPARISON_CAPABILITY_UNLANDED', 'reset endpoint is not a plant-grade native read', level='STOP/BLOCKED')
    mode = guard['derived']['source_mode'] if side == 'PRE' else guard['derived']['target_mode']
    if mode is None:
        _fail('V_RESET_NOT_REALIZED', 'reset endpoint has no realized mode', level='VOID')
    shared_primitive = shared['primitive']
    support_id = shared_primitive['source_support_id'] if side == 'PRE' else shared_primitive['target_support_id']
    support_axes = shared_primitive['source_support_axis_ids'] if side == 'PRE' else shared_primitive['target_support_axis_ids']
    frame_id = shared['source_frame_id'] if side == 'PRE' else shared['target_frame_id']
    native_value = _array(f'{side}.native_value', cert['native_value'], ndim=1)
    canonical = {'schema_version': RESET_ENDPOINT_AUTHORITY_VERSION, 'read_kind': 'NATIVE_FROM_WEIGHTS', 'evidence_grade': 'PLANT_CAPABILITY', 'direction_binding_digest': _sha('direction_binding_digest', cert['direction_binding_digest']), 'side': _id('side', cert['side']), 'transition_event_id': _id('transition_event_id', cert['transition_event_id']), 'guard_map_id': _id('guard_map_id', cert['guard_map_id']), 'guard_certificate_digest': _sha('guard_certificate_digest', cert['guard_certificate_digest']), 'shared_slice_id': _id('shared_slice_id', cert['shared_slice_id']), 'shared_slice_certificate_digest': _sha('shared_slice_certificate_digest', cert['shared_slice_certificate_digest']), 'stopping_convention': _id('stopping_convention', cert['stopping_convention']), 'mode_digest': _sha('mode_digest', cert['mode_digest']), 'support_id': _id('support_id', cert['support_id']), 'support_axis_ids': _ids('support_axis_ids', cert['support_axis_ids'], size=native_value.size), 'frame_id': _id('frame_id', cert['frame_id']), 'native_value': native_value, 'source_artifact_sha256': _sha('source_artifact_sha256', cert['source_artifact_sha256']), 'reader_module_sha256': _sha('reader_module_sha256', cert['reader_module_sha256']), 'certificate_residual': _zero('endpoint certificate_residual', cert['certificate_residual']), 'tolerance': _zero('endpoint tolerance', cert['tolerance'])}
    retained = _sha('certificate_digest', cert['certificate_digest'])
    if retained != _digest(RESET_ENDPOINT_AUTHORITY_VERSION, canonical):
        _fail('A_PROVENANCE_MISMATCH', f'{side} endpoint authority digest does not replay')
    expected = {'direction_binding_digest': binding['binding_digest'], 'side': side, 'transition_event_id': guard['derived']['transition_event_id'], 'guard_map_id': guard['map_id'], 'guard_certificate_digest': guard['certificate_digest'], 'shared_slice_id': shared['shared_slice_id'], 'shared_slice_certificate_digest': shared['certificate_digest'], 'stopping_convention': stopping_convention, 'mode_digest': mode['mode_digest'], 'support_id': support_id, 'support_axis_ids': tuple(support_axes), 'frame_id': frame_id}
    for field, expected_value in expected.items():
        if canonical[field] != expected_value:
            _fail('A_RESET_PAIR_MISMATCH', f'{side} endpoint {field} does not match the certified event')
    return {**canonical, 'certificate_digest': retained}
_RESET_KEYS = frozenset({'guard_map_id', 'guard_certificate_digest', 'shared_slice_id', 'shared_slice_certificate_digest', 'transition_event_id', 'stopping_convention', 'pre_endpoint_authority', 'post_endpoint_authority', 'source_to_comparison', 'source_recovery', 'source_comparison_map_id', 'target_to_comparison', 'target_recovery', 'target_comparison_map_id', 'comparison_axis_ids', 'comparison_chart_id', 'displacement_operator_id', 'displacement_kind', 'units'})

def _derive_reset(primitive: Mapping[str, Any], binding: Mapping[str, Any], slices: Mapping[str, Mapping[str, Any]], guards: Mapping[str, Mapping[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    p = _strict('reset.primitive', primitive, _RESET_KEYS)
    guard_id = _id('guard_map_id', p['guard_map_id'])
    if guard_id not in guards:
        _fail('A_PROVENANCE_MISMATCH', f'reset references unknown guard map {guard_id!r}')
    guard = guards[guard_id]
    if guard['certificate_digest'] != _sha('guard_certificate_digest', p['guard_certificate_digest']):
        _fail('A_PROVENANCE_MISMATCH', 'reset guard digest mismatch')
    if guard['derived']['status'] != 'REALIZED':
        _fail('V_RESET_NOT_REALIZED', 'reset requires an exact realized first edge', level='VOID')
    event_id = _id('transition_event_id', p['transition_event_id'])
    if event_id != guard['derived']['transition_event_id']:
        _fail('A_RESET_PAIR_MISMATCH', 'reset and guard transition-event IDs differ')
    shared_id = _id('shared_slice_id', p['shared_slice_id'])
    if shared_id not in slices or shared_id != guard['shared_slice_id']:
        _fail('V_RESET_COMPARISON_UNTYPED', 'reset has no matching typed shared slice', level='VOID')
    shared = slices[shared_id]
    if shared['certificate_digest'] != _sha('shared_slice_certificate_digest', p['shared_slice_certificate_digest']):
        _fail('A_PROVENANCE_MISMATCH', 'reset shared-slice digest mismatch')
    stopping_convention = _id('stopping_convention', p['stopping_convention'])
    pre_authority = _validate_reset_endpoint_authority(p['pre_endpoint_authority'], binding, side='PRE', guard=guard, shared=shared, stopping_convention=stopping_convention)
    post_authority = _validate_reset_endpoint_authority(p['post_endpoint_authority'], binding, side='POST', guard=guard, shared=shared, stopping_convention=stopping_convention)
    pre = pre_authority['native_value']
    post = post_authority['native_value']
    source_map = _array('source_to_comparison', p['source_to_comparison'], ndim=2)
    target_map = _array('target_to_comparison', p['target_to_comparison'], ndim=2)
    if source_map.shape[1] != pre.size or target_map.shape[1] != post.size or source_map.shape[0] != target_map.shape[0] or (source_map.shape[0] == 0):
        _fail('A_PROVENANCE_MISMATCH', 'reset comparison maps have incompatible domains/codomain')
    n_comparison = source_map.shape[0]
    source_recovery = _array('source_recovery', p['source_recovery'], ndim=2, shape=(pre.size, n_comparison))
    target_recovery = _array('target_recovery', p['target_recovery'], ndim=2, shape=(post.size, n_comparison))
    transported_pre, transported_post = (source_map @ pre, target_map @ post)
    _exact('reset source recovery', pre, source_recovery @ transported_pre)
    _exact('reset target recovery', post, target_recovery @ transported_post)
    if p['displacement_kind'] != 'AFFINE_DIFFERENCE':
        _fail('V_RESET_COMPARISON_UNTYPED', 'only an explicitly affine comparison chart licenses subtraction', level='VOID')
    displacement = transported_post - transported_pre
    canonical = {'guard_map_id': guard_id, 'guard_certificate_digest': guard['certificate_digest'], 'shared_slice_id': shared_id, 'shared_slice_certificate_digest': shared['certificate_digest'], 'transition_event_id': event_id, 'stopping_convention': stopping_convention, 'pre_endpoint_authority': pre_authority, 'post_endpoint_authority': post_authority, 'source_to_comparison': source_map, 'source_recovery': source_recovery, 'source_comparison_map_id': _id('source_comparison_map_id', p['source_comparison_map_id']), 'target_to_comparison': target_map, 'target_recovery': target_recovery, 'target_comparison_map_id': _id('target_comparison_map_id', p['target_comparison_map_id']), 'comparison_axis_ids': _ids('comparison_axis_ids', p['comparison_axis_ids'], size=n_comparison), 'comparison_chart_id': _id('comparison_chart_id', p['comparison_chart_id']), 'displacement_operator_id': _id('displacement_operator_id', p['displacement_operator_id']), 'displacement_kind': 'AFFINE_DIFFERENCE', 'units': _id('units', p['units'])}
    derived = {'transported_pre': transported_pre, 'transported_post': transported_post, 'displacement': displacement, 'source_recovery_residual': 0.0, 'target_recovery_residual': 0.0, 'event_identity_residual': 0.0, 'disposition': 'PASS', 'void_code': None}
    return (canonical, derived)

def certify_reset_map(binding: Mapping[str, Any], guard_map: Mapping[str, Any], shared_slice: Mapping[str, Any], *, map_id: str, transition_event_id: str, stopping_convention: str, pre_endpoint_authority: Mapping[str, Any] | None=None, post_endpoint_authority: Mapping[str, Any] | None=None, source_to_comparison: Any, source_recovery: Any, source_comparison_map_id: str, target_to_comparison: Any, target_recovery: Any, target_comparison_map_id: str, comparison_axis_ids: Sequence[str], comparison_chart_id: str, displacement_operator_id: str, units: str) -> dict[str, Any]:
    """Certify a post-edge affine displacement without treating it as a derivative."""
    binding = validate_direction_binding(binding)
    shared = validate_comparison_record(shared_slice, binding)
    if shared['kind'] != SHARED_SLICE:
        _fail('A_PROVENANCE_MISMATCH', 'reset shared_slice is not a shared-slice record')
    slices = {shared['shared_slice_id']: shared}
    guard = validate_comparison_record(guard_map, binding, shared_slices=slices)
    if guard['kind'] != GUARD:
        _fail('A_PROVENANCE_MISMATCH', 'reset guard_map is not a guard record')
    guards = {guard['map_id']: guard}
    primitive, derived = _derive_reset({'guard_map_id': guard['map_id'], 'guard_certificate_digest': guard['certificate_digest'], 'shared_slice_id': shared['shared_slice_id'], 'shared_slice_certificate_digest': shared['certificate_digest'], 'transition_event_id': transition_event_id, 'stopping_convention': stopping_convention, 'pre_endpoint_authority': pre_endpoint_authority, 'post_endpoint_authority': post_endpoint_authority, 'source_to_comparison': source_to_comparison, 'source_recovery': source_recovery, 'source_comparison_map_id': source_comparison_map_id, 'target_to_comparison': target_to_comparison, 'target_recovery': target_recovery, 'target_comparison_map_id': target_comparison_map_id, 'comparison_axis_ids': comparison_axis_ids, 'comparison_chart_id': comparison_chart_id, 'displacement_operator_id': displacement_operator_id, 'displacement_kind': 'AFFINE_DIFFERENCE', 'units': units}, binding, slices, guards)
    record = _seal(kind=RESET, map_id=map_id, source_type='PRE_POST_NATIVE_ASSEMBLY_SIGNAL', target_type='AFFINE_RESET_DISPLACEMENT', source_frame_id=shared['source_frame_id'], target_frame_id=comparison_chart_id, shared_slice_id=shared['shared_slice_id'], binding=binding, primitive=primitive, derived=derived)
    return validate_comparison_record(record, binding, shared_slices=slices, guard_maps=guards)

def validate_comparison_record(record: Mapping[str, Any], binding: Mapping[str, Any], *, shared_slices: Mapping[str, Mapping[str, Any]] | None=None, guard_maps: Mapping[str, Mapping[str, Any]] | None=None) -> dict[str, Any]:
    """Strictly replay one comparison record, including all semantic derived fields."""
    binding = validate_direction_binding(binding)
    value = _strict('comparison_record', record, _RECORD_KEYS)
    if value['schema_version'] != SCHEMA_VERSION or value['kind'] not in KINDS:
        _fail('A_PROVENANCE_MISMATCH', 'comparison record schema/kind mismatch')
    if _sha('direction_binding_digest', value['direction_binding_digest']) != binding['binding_digest']:
        _fail('A_PROVENANCE_MISMATCH', 'comparison record is bound to a different physical direction')
    kind = value['kind']
    slices = {} if shared_slices is None else dict(shared_slices)
    guards = {} if guard_maps is None else dict(guard_maps)
    if kind == FINE_FAN:
        primitive, derived = _derive_fine(value['primitive'], binding)
    elif kind == STANDING:
        primitive, derived = _derive_standing(value['primitive'], binding)
    elif kind == SHARED_SLICE:
        primitive, derived = _derive_slice(value['primitive'])
    elif kind == GUARD:
        primitive, derived = _derive_guard(value['primitive'], binding, slices)
    else:
        primitive, derived = _derive_reset(value['primitive'], binding, slices, guards)
    if not _deep_equal(value['primitive'], primitive):
        _fail('A_PROVENANCE_MISMATCH', f'{kind} primitive is not canonical')
    if not _deep_equal(value['derived'], derived):
        _fail('A_PROVENANCE_MISMATCH', f'{kind} derived fields are stale or semantically false')
    canonical = {'schema_version': SCHEMA_VERSION, 'kind': kind, 'map_id': _id('map_id', value['map_id']), 'source_type': _id('source_type', value['source_type']), 'target_type': _id('target_type', value['target_type']), 'source_frame_id': _id('source_frame_id', value['source_frame_id']), 'target_frame_id': _id('target_frame_id', value['target_frame_id']), 'shared_slice_id': None if value['shared_slice_id'] is None else _id('shared_slice_id', value['shared_slice_id']), 'direction_binding_digest': binding['binding_digest'], 'primitive': primitive, 'derived': derived}
    expected_definition = _digest(f'{SCHEMA_VERSION}:{kind}:definition', {key: canonical[key] for key in canonical if key != 'derived'})
    expected_value = _digest(f'{SCHEMA_VERSION}:{kind}:value', derived)
    expected_certificate = _digest(f'{SCHEMA_VERSION}:{kind}:certificate', {'definition_digest': expected_definition, 'value_digest': expected_value, 'direction_binding_digest': binding['binding_digest']})
    for name, expected in (('definition_digest', expected_definition), ('value_digest', expected_value), ('certificate_digest', expected_certificate)):
        if _sha(name, value[name]) != expected:
            _fail('A_PROVENANCE_MISMATCH', f'{name} does not replay')
    _zero('record.residual', value['residual'])
    _zero('record.tolerance', value['tolerance'])
    if value['certificate_ok'] is not True or value['disposition'] != derived['disposition'] or value['void_code'] != derived['void_code']:
        _fail('A_PROVENANCE_MISMATCH', 'comparison record disposition/certificate state is stale')
    return {**canonical, 'definition_digest': expected_definition, 'value_digest': expected_value, 'certificate_digest': expected_certificate, 'residual': 0.0, 'tolerance': 0.0, 'certificate_ok': True, 'disposition': derived['disposition'], 'void_code': derived['void_code']}
_BUNDLE_KEYS = frozenset({'schema_version', 'bundle_id', 'direction_binding', 'fine_fan_maps', 'standing_maps', 'shared_slices', 'guard_maps', 'reset_maps', 'bundle_digest', 'residual', 'tolerance', 'certificate_ok', 'disposition'})

def _close_bundle_object_references(records: Sequence[Mapping[str, Any]]) -> None:
    """Reject colliding or definition-free IDs embedded by comparison records.

    The comparison bundle owns more objects than its top-level comparison-map list: support
    identities, shared-slice injections, role recoveries, fine-parent pushforwards, standing
    metrics, guard classifier/edge maps, and the two reset chart maps.  Every such ID is backed by
    the exact definition embedded in the replayed record.  Reusing an ID for a different object is
    therefore a provenance failure, even if the Process-C envelope has not yet been assembled.
    """
    registry: dict[str, tuple[str, str]] = {}

    def register(object_id: Any, kind: str, definition: Any) -> None:
        identity = _id(f'{kind} object_id', object_id)
        token = (kind, _digest(f'{BUNDLE_VERSION}:referenced-object:{kind}', definition))
        prior = registry.get(identity)
        if prior is not None and prior != token:
            _fail('A_PROVENANCE_MISMATCH', f'bundle object ID {identity!r} is reused for incompatible definitions')
        registry[identity] = token
    for record in records:
        register(record['map_id'], f"COMPARISON_RECORD_{record['kind']}", {'definition_digest': record['definition_digest']})
        if record['kind'] == SHARED_SLICE:
            p = record['primitive']
            register(record['shared_slice_id'], 'SHARED_SLICE_IDENTITY', {'certificate_digest': record['certificate_digest']})
            register(p['source_support_id'], 'ACTIVE_SUPPORT', {'axis_ids': p['source_support_axis_ids'], 'frame_id': record['source_frame_id']})
            register(p['target_support_id'], 'ACTIVE_SUPPORT', {'axis_ids': p['target_support_axis_ids'], 'frame_id': record['target_frame_id']})
            register(p['source_identification_map_id'], 'SUPPORT_IDENTIFICATION', {'side': 'SOURCE', 'support_id': p['source_support_id'], 'shared_slice_id': record['shared_slice_id'], 'matrix': p['source_identification']})
            register(p['target_identification_map_id'], 'SUPPORT_IDENTIFICATION', {'side': 'TARGET', 'support_id': p['target_support_id'], 'shared_slice_id': record['shared_slice_id'], 'matrix': p['target_identification']})
            for map_id in p['role_recovery_map_ids']:
                register(map_id, 'ROLE_RECOVERY', {'shared_slice_id': record['shared_slice_id'], 'matrix': p['role_recovery_maps'][map_id]})
        elif record['kind'] == FINE_FAN:
            for map_id, matrix in record['primitive']['parent_maps'].items():
                register(map_id, 'FINE_FAN_PARENT_MAP', {'fine_fan_map_id': record['map_id'], 'matrix': matrix})
        elif record['kind'] == STANDING:
            p = record['primitive']
            register(p['metric_id'], 'COMPARISON_METRIC', {'comparison_axis_ids': p['comparison_axis_ids'], 'metric': p['metric']})
        elif record['kind'] == GUARD:
            p = record['primitive']
            register(p['mode_classifier_id'], 'MODE_CLASSIFIER', {'mode_digests': tuple((mode['mode_digest'] for mode in p['modes'])), 'schedule_id': p['schedule_id']})
            register(p['edge_map_id'], 'EDGE_MAP', {'source_mode_digest': p['modes'][0]['mode_digest'], 'target_mode_digest_or_null': None if record['derived']['target_mode'] is None else record['derived']['target_mode']['mode_digest'], 'shared_slice_id_or_null': record['shared_slice_id']})
        elif record['kind'] == RESET:
            p = record['primitive']
            register(p['source_comparison_map_id'], 'AFFINE_CHART_IDENTIFICATION', {'side': 'PRE', 'forward': p['source_to_comparison'], 'recovery': p['source_recovery'], 'comparison_axis_ids': p['comparison_axis_ids']})
            register(p['target_comparison_map_id'], 'AFFINE_CHART_IDENTIFICATION', {'side': 'POST', 'forward': p['target_to_comparison'], 'recovery': p['target_recovery'], 'comparison_axis_ids': p['comparison_axis_ids']})

def assemble_comparison_bundle(binding: Mapping[str, Any], *, bundle_id: str, fine_fan_maps: Sequence[Mapping[str, Any]]=(), standing_maps: Sequence[Mapping[str, Any]]=(), shared_slices: Sequence[Mapping[str, Any]]=(), guard_maps: Sequence[Mapping[str, Any]]=(), reset_maps: Sequence[Mapping[str, Any]]=()) -> dict[str, Any]:
    """Assemble records under one physical direction identity; performs no I/O."""
    definition = {'schema_version': BUNDLE_VERSION, 'bundle_id': _id('bundle_id', bundle_id), 'direction_binding': validate_direction_binding(binding), 'fine_fan_maps': tuple(fine_fan_maps), 'standing_maps': tuple(standing_maps), 'shared_slices': tuple(shared_slices), 'guard_maps': tuple(guard_maps), 'reset_maps': tuple(reset_maps)}
    provisional = {**definition, 'bundle_digest': '0' * 64, 'residual': 0.0, 'tolerance': 0.0, 'certificate_ok': True, 'disposition': 'PASS'}
    canonical = _validate_comparison_bundle(provisional, skip_digest=True)
    canonical['bundle_digest'] = _digest(BUNDLE_VERSION, {key: canonical[key] for key in definition})
    return validate_comparison_bundle(canonical)

def _validate_comparison_bundle(bundle: Mapping[str, Any], *, skip_digest: bool) -> dict[str, Any]:
    value = _strict('comparison_bundle', bundle, _BUNDLE_KEYS)
    if value['schema_version'] != BUNDLE_VERSION:
        _fail('A_PROVENANCE_MISMATCH', 'comparison bundle schema mismatch')
    binding = validate_direction_binding(value['direction_binding'])
    slices: dict[str, dict[str, Any]] = {}
    canonical_slices = []
    for item in value['shared_slices']:
        record = validate_comparison_record(item, binding)
        if record['kind'] != SHARED_SLICE or record['shared_slice_id'] in slices:
            _fail('A_PROVENANCE_MISMATCH', 'shared-slice kind/identity collision')
        slices[record['shared_slice_id']] = record
        canonical_slices.append(record)
    guards: dict[str, dict[str, Any]] = {}
    canonical_guards = []
    for item in value['guard_maps']:
        record = validate_comparison_record(item, binding, shared_slices=slices)
        if record['kind'] != GUARD or record['map_id'] in guards:
            _fail('A_PROVENANCE_MISMATCH', 'guard kind/identity collision')
        guards[record['map_id']] = record
        canonical_guards.append(record)
    groups = []
    for field, expected_kind in (('fine_fan_maps', FINE_FAN), ('standing_maps', STANDING)):
        canonical_group = []
        for item in value[field]:
            record = validate_comparison_record(item, binding)
            if record['kind'] != expected_kind:
                _fail('A_PROVENANCE_MISMATCH', f'{field} contains the wrong record kind')
            canonical_group.append(record)
        groups.append(tuple(canonical_group))
    canonical_resets = []
    for item in value['reset_maps']:
        record = validate_comparison_record(item, binding, shared_slices=slices, guard_maps=guards)
        if record['kind'] != RESET:
            _fail('A_PROVENANCE_MISMATCH', 'reset_maps contains the wrong record kind')
        canonical_resets.append(record)
    all_records = [*groups[0], *groups[1], *canonical_slices, *canonical_guards, *canonical_resets]
    ids = [record['map_id'] for record in all_records]
    if not ids or len(ids) != len(set(ids)):
        _fail('A_PROVENANCE_MISMATCH', 'comparison bundle requires nonempty globally unique map IDs')
    _close_bundle_object_references(all_records)
    disposition = 'PASS_WITH_VOID' if any((record['disposition'] != 'PASS' for record in all_records)) else 'PASS'
    canonical = {'schema_version': BUNDLE_VERSION, 'bundle_id': _id('bundle_id', value['bundle_id']), 'direction_binding': binding, 'fine_fan_maps': groups[0], 'standing_maps': groups[1], 'shared_slices': tuple(canonical_slices), 'guard_maps': tuple(canonical_guards), 'reset_maps': tuple(canonical_resets)}
    expected_digest = _digest(BUNDLE_VERSION, canonical)
    retained = expected_digest if skip_digest else _sha('bundle_digest', value['bundle_digest'])
    if not skip_digest and retained != expected_digest:
        _fail('A_PROVENANCE_MISMATCH', 'comparison bundle digest does not replay')
    _zero('bundle.residual', value['residual'])
    _zero('bundle.tolerance', value['tolerance'])
    if value['certificate_ok'] is not True or value['disposition'] != disposition:
        _fail('A_PROVENANCE_MISMATCH', 'comparison bundle certificate/disposition is stale')
    return {**canonical, 'bundle_digest': retained, 'residual': 0.0, 'tolerance': 0.0, 'certificate_ok': True, 'disposition': disposition}

def validate_comparison_bundle(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Pure public validation boundary returning one canonical comparison bundle."""
    return _validate_comparison_bundle(bundle, skip_digest=False)

def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Mapping):
        return {key: _jsonable(value[key]) for key in sorted(value)}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            _fail('A_PROVENANCE_MISMATCH', 'normalized artifact records forbid non-finite floats')
        return value.hex().lower()
    return value

def normalize_comparison_bundle(bundle: Mapping[str, Any], *, module_id: str='atlas-tools-g185-comparison', qualified_symbol: str | None='atlas_whitebox.typed_transport.g185_comparison.validate_comparison_bundle', certificate_id: str | None=None) -> dict[str, Any]:
    """Return reference-closed Process-C envelope records for an artifact builder.

    This function performs no filesystem access.  ``complete_definition`` is the whole replayed
    record, not a lossy scalar projection; a coordinate-side reader may bind these records to its
    own module allowlist without reimplementing comparison semantics.  The caller must supply the
    ID of an already-present upstream Process certificate: normalization never invents certificate
    provenance.  Support, identification, recovery, classifier, edge, metric, fan-parent, and reset
    chart definitions are emitted alongside comparison maps, so the public Process loader can close
    every shared-slice reference.
    """
    canonical_payload_sha256 = _wb_from_optional_one('atlas_whitebox.protocol.g185_process', 'canonical_payload_sha256', extra='optional')
    canonical = validate_comparison_bundle(bundle)
    module_id = _id('module_id', module_id)
    if certificate_id is None:
        _fail('B_COMPARISON_CAPABILITY_UNLANDED', 'normalization requires an upstream replayed Process certificate ID', level='STOP/BLOCKED')
    certificate_id = _id('certificate_id', certificate_id)
    if qualified_symbol is not None:
        qualified_symbol = _id('qualified_symbol', qualified_symbol)
    comparison_maps = []
    shared_records = []
    typed_by_id: dict[str, dict[str, Any]] = {}
    common_parameters = {'direction_binding_digest': canonical['direction_binding']['binding_digest'], 'direction_id': canonical['direction_binding']['direction_id'], 'construction_class': canonical['direction_binding']['construction_class'], 'construction_seed': canonical['direction_binding']['construction_seed'], 'bundle_digest': canonical['bundle_digest']}

    def add_typed(object_id: str, kind: str, source_type: str, target_type: str, complete_definition: Mapping[str, Any], *, codomain: str | None=None, units: str | None=None, orientation: str | None=None, parameters: Mapping[str, Any] | None=None) -> None:
        object_id = _id('typed object_id', object_id)
        definition = _jsonable(complete_definition)
        record = {'object_id': object_id, 'kind': _id('typed kind', kind), 'source_type': _id('typed source_type', source_type), 'target_type': _id('typed target_type', target_type), 'codomain_or_null': None if codomain is None else _id('typed codomain', codomain), 'base_point_or_null': None, 'units_or_null': None if units is None else _id('typed units', units), 'orientation_or_null': None if orientation is None else _id('typed orientation', orientation), 'normalization_or_null': None, 'version': SCHEMA_VERSION, 'module_id': module_id, 'qualified_symbol_or_null': qualified_symbol, 'parameters': _jsonable({**common_parameters, **dict(parameters or {})}), 'complete_definition': definition, 'definition_sha256': canonical_payload_sha256(definition), 'residual_or_null': 0.0.hex(), 'certificate_id_or_null': certificate_id}
        prior = typed_by_id.get(object_id)
        if prior is not None and prior != record:
            _fail('A_PROVENANCE_MISMATCH', f'normalized typed object {object_id!r} has incompatible definitions')
        typed_by_id[object_id] = record
    for record in (*canonical['fine_fan_maps'], *canonical['standing_maps'], *canonical['guard_maps'], *canonical['reset_maps']):
        definition = _jsonable(record)
        comparison_maps.append({'map_id': record['map_id'], 'source_type': record['source_type'], 'target_type': record['target_type'], 'shared_slice_id_or_null': record['shared_slice_id'], 'version': SCHEMA_VERSION, 'module_id': module_id, 'qualified_symbol_or_null': qualified_symbol, 'parameters': {'direction_binding_digest': canonical['direction_binding']['binding_digest'], 'direction_id': canonical['direction_binding']['direction_id'], 'construction_class': canonical['direction_binding']['construction_class'], 'construction_seed': canonical['direction_binding']['construction_seed'], 'source_frame_id': record['source_frame_id'], 'target_frame_id': record['target_frame_id'], 'domain_definition_digest': record['definition_digest'], 'domain_value_digest': record['value_digest'], 'domain_certificate_digest': record['certificate_digest'], 'disposition': record['disposition'], 'void_code_or_null': record['void_code']}, 'complete_definition': definition, 'definition_sha256': canonical_payload_sha256(definition), 'residual': 0.0.hex(), 'certificate_id': certificate_id})
        p = record['primitive']
        if record['kind'] == FINE_FAN:
            for parent_id, matrix in p['parent_maps'].items():
                add_typed(parent_id, 'FINE_FAN_PARENT_MAP', 'FINE_FAN_ROWS', 'PARENT_FAN_ROWS', {'schema_version': 'atlas-g185-fine-fan-parent-map-v1', 'parent_map_id': parent_id, 'fine_fan_map_id': record['map_id'], 'row_ids': p['row_ids'], 'matrix': matrix, 'authority_digest': p['authority_digest']})
        elif record['kind'] == STANDING:
            add_typed(p['metric_id'], 'COMPARISON_METRIC', 'COMPARISON_COORDINATE', 'COMPARISON_COVECTOR', {'schema_version': 'atlas-g185-comparison-metric-v1', 'metric_id': p['metric_id'], 'comparison_axis_ids': p['comparison_axis_ids'], 'metric': p['metric']})
        elif record['kind'] == GUARD:
            add_typed(p['mode_classifier_id'], 'MODE_CLASSIFIER', 'NATIVE_ASSEMBLY_SNAPSHOT', 'COMPLETE_MODE_RECORD', {'schema_version': 'atlas-g185-mode-classifier-observation-v1', 'mode_classifier_id': p['mode_classifier_id'], 'schedule_id': p['schedule_id'], 'mode_digests': tuple((mode['mode_digest'] for mode in p['modes'])), 'frame_ids': p['frame_ids'], 'exact_event_certificate_digest_or_null': record['derived']['exact_event_certificate_digest']})
            add_typed(p['edge_map_id'], 'EDGE_MAP', 'COMPLETE_MODE_RECORD', 'TYPED_MODE_EDGE', {'schema_version': 'atlas-g185-edge-map-observation-v1', 'edge_map_id': p['edge_map_id'], 'edge_id_or_null': p['edge_id'], 'source_mode_digest': p['modes'][0]['mode_digest'], 'target_mode_digest_or_null': None if record['derived']['target_mode'] is None else record['derived']['target_mode']['mode_digest'], 'shared_slice_id_or_null': record['shared_slice_id'], 'exact_event_certificate_digest_or_null': record['derived']['exact_event_certificate_digest']})
        elif record['kind'] == RESET:
            add_typed(p['source_comparison_map_id'], 'AFFINE_CHART_IDENTIFICATION', 'PRE_NATIVE_ASSEMBLY_SIGNAL', 'AFFINE_RESET_CHART', {'schema_version': 'atlas-g185-reset-chart-map-v1', 'side': 'PRE', 'map_id': p['source_comparison_map_id'], 'support_id': p['pre_endpoint_authority']['support_id'], 'support_axis_ids': p['pre_endpoint_authority']['support_axis_ids'], 'comparison_axis_ids': p['comparison_axis_ids'], 'forward': p['source_to_comparison'], 'recovery': p['source_recovery']}, codomain=p['comparison_chart_id'], units=p['units'])
            add_typed(p['target_comparison_map_id'], 'AFFINE_CHART_IDENTIFICATION', 'POST_NATIVE_ASSEMBLY_SIGNAL', 'AFFINE_RESET_CHART', {'schema_version': 'atlas-g185-reset-chart-map-v1', 'side': 'POST', 'map_id': p['target_comparison_map_id'], 'support_id': p['post_endpoint_authority']['support_id'], 'support_axis_ids': p['post_endpoint_authority']['support_axis_ids'], 'comparison_axis_ids': p['comparison_axis_ids'], 'forward': p['target_to_comparison'], 'recovery': p['target_recovery']}, codomain=p['comparison_chart_id'], units=p['units'])
    for record in canonical['shared_slices']:
        definition = _jsonable(record)
        p = record['primitive']
        shared_records.append({'shared_slice_id': record['shared_slice_id'], 'source_support_id': p['source_support_id'], 'target_support_id': p['target_support_id'], 'source_identification_map_id': p['source_identification_map_id'], 'target_identification_map_id': p['target_identification_map_id'], 'role_recovery_map_ids': list(p['role_recovery_map_ids']), 'complete_definition': definition, 'definition_sha256': canonical_payload_sha256(definition), 'residual': 0.0.hex(), 'certificate_id': certificate_id})
        for side in ('source', 'target'):
            support_id = p[f'{side}_support_id']
            support_axes = p[f'{side}_support_axis_ids']
            frame_id = record[f'{side}_frame_id']
            add_typed(support_id, 'ACTIVE_SUPPORT', 'AXIS_ID_SEQUENCE', 'ACTIVE_SUPPORT', {'schema_version': 'atlas-g185-active-support-v1', 'support_id': support_id, 'axis_ids': support_axes, 'frame_id': frame_id, 'shared_slice_id': record['shared_slice_id']})
            identification_id = p[f'{side}_identification_map_id']
            add_typed(identification_id, 'SUPPORT_IDENTIFICATION', 'SHARED_SLICE_COORDINATE', f'{side.upper()}_ACTIVE_SUPPORT', {'schema_version': 'atlas-g185-support-identification-v1', 'side': side.upper(), 'map_id': identification_id, 'shared_slice_id': record['shared_slice_id'], 'shared_axis_ids': p['shared_axis_ids'], 'support_id': support_id, 'support_axis_ids': support_axes, 'matrix': p[f'{side}_identification']})
        for recovery_id in p['role_recovery_map_ids']:
            add_typed(recovery_id, 'ROLE_RECOVERY', 'SHARED_SLICE_COORDINATE', 'SHARED_SLICE_COORDINATE', {'schema_version': 'atlas-g185-role-recovery-v1', 'map_id': recovery_id, 'shared_slice_id': record['shared_slice_id'], 'shared_axis_ids': p['shared_axis_ids'], 'matrix': p['role_recovery_maps'][recovery_id]})
    return {'schema_version': NORMALIZED_VERSION, 'bundle_id': canonical['bundle_id'], 'direction_binding_digest': canonical['direction_binding']['binding_digest'], 'direction_id': canonical['direction_binding']['direction_id'], 'construction_class': canonical['direction_binding']['construction_class'], 'construction_seed': canonical['direction_binding']['construction_seed'], 'typed_definitions': list(typed_by_id.values()), 'comparison_maps': comparison_maps, 'shared_slices': shared_records, 'bundle_digest': canonical['bundle_digest'], 'residual': 0.0.hex(), 'tolerance': 0.0.hex(), 'certificate_ok': True}
__all__ = ['SCHEMA_VERSION', 'BUNDLE_VERSION', 'DIRECTION_BINDING_VERSION', 'NORMALIZED_VERSION', 'FINE_FAN_AUTHORITY_VERSION', 'EXACT_EVENT_AUTHORITY_VERSION', 'RESET_ENDPOINT_AUTHORITY_VERSION', 'FINE_FAN', 'STANDING', 'SHARED_SLICE', 'GUARD', 'RESET', 'G185ComparisonFailure', 'validate_direction_binding', 'standing_vector_sha256', 'constituent_resultant_coordinates', 'certify_fine_fan_map', 'certify_standing_map', 'build_shared_slice_map', 'build_mode_record', 'certify_guard_map', 'certify_reset_map', 'validate_comparison_record', 'assemble_comparison_bundle', 'validate_comparison_bundle', 'normalize_comparison_bundle']
