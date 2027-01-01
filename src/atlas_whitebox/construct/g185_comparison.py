"""Native acquisition boundary for :mod:`atlas_whitebox.typed_transport.g185_comparison`.

This module performs no model read itself.  It replays an already-attested
``acquire_paired_native_direction`` result against the prediction that existed before the read,
including the acquisition digest, and only then issues the compact direction binding consumed by
the pure comparison-map functions.
"""
from __future__ import annotations
from hashlib import sha256
import json
import math
from typing import Any, Mapping, Sequence
import numpy as np
from ..typed_transport import g185_comparison as gc
from ..typed_transport import g185_direction as gd
_ACQUISITION_KEYS = frozenset({'schema_version', 'read_kind', 'evidence_grade', 'scope', 'backend', 'backend_id', 'backend_version', 'backend_module_digest', 'backend_implementation_digest', 'pair_kind', 'baseline_weights_digest', 'endpoint_weights_digest', 'weights_unchanged', 'model_config_digest', 'baseline_prefix_digest', 'endpoint_prefix_digest', 'source_write_ref', 'full_delivery_ref', 'baseline_write', 'endpoint_write', 'actual_write_delta', 'baseline_full_delivery', 'endpoint_full_delivery', 'actual_full_delivery', 'baseline_write_closure_residual', 'endpoint_write_closure_residual', 'native_provenance', 'source_frame', 'direction_frame', 'certificate', 'acquisition_digest', 'disposition', 'void_code', 'nonclaims'})
NATIVE_EVIDENCE_ARTIFACT_VERSION = 'atlas-g185-native-direction-evidence-artifact-v1'
COMPARISON_BUNDLE_ARTIFACT_VERSION = 'atlas-g185-comparison-bundle-artifact-v1'
COMPARISON_REPLAY_VERSION = 'atlas-g185-native-comparison-replay-v1'
_NATIVE_ARTIFACT_KEYS = frozenset({'schema_version', 'binding_digest', 'acquisition_digest', 'native_evidence_sha256', 'prediction', 'acquisition'})
_BUNDLE_ARTIFACT_KEYS = frozenset({'schema_version', 'binding_digest', 'acquisition_digest', 'bundle_digest', 'bundle_artifact_sha256', 'comparison_bundle'})
_WIRE_TYPE = '__atlas_type__'
_WIRE_DTYPES = frozenset({'bool', 'int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32', 'int64', 'uint64', 'float64'})
_MAX_WIRE_ARRAY_ELEMENTS = 10000000

def _fail(message: str, *, code: str='A_PROVENANCE_MISMATCH') -> None:
    raise gc.G185ComparisonFailure(code, message)

def _artifact_object(name: str, value: Any, keys: frozenset[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail(f'{name} must be a mapping')
    missing, extra = (keys - set(value), set(value) - keys)
    if missing or extra:
        _fail(f'{name} schema mismatch: missing={sorted(missing)}, extra={sorted(extra)}')
    if any((not isinstance(key, str) for key in value)):
        _fail(f'{name} requires string keys')
    return value

def _sha_token(name: str, value: Any) -> str:
    if not isinstance(value, str) or len(value) != 64 or any((character not in '0123456789abcdef' for character in value)):
        _fail(f'{name} must be a lowercase 64-hex SHA-256 digest')
    return value

def _hex_float(value: Any) -> str:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (float, np.floating)):
        _fail('wire floating values must be explicit floats')
    parsed = float(value)
    if not math.isfinite(parsed):
        _fail('wire artifacts forbid non-finite floating values')
    if parsed == 0.0:
        parsed = 0.0
    return parsed.hex().lower()

def _decode_hex_float(name: str, value: Any) -> float:
    if not isinstance(value, str) or not value:
        _fail(f'{name} must be a canonical hexadecimal float string')
    try:
        parsed = float.fromhex(value)
    except ValueError:
        _fail(f'{name} is not a hexadecimal float')
    if not math.isfinite(parsed) or parsed.hex().lower() != value.lower() or value != value.lower():
        _fail(f'{name} is not a canonical finite lowercase hexadecimal float')
    if parsed == 0.0 and value.startswith('-'):
        _fail(f'{name} may not encode negative zero')
    return parsed

def _encode_wire(value: Any) -> Any:
    """Encode semantic values as strict JSON-safe tagged values without NumPy remnants."""
    if isinstance(value, np.ndarray):
        dtype_name = value.dtype.name
        if dtype_name not in _WIRE_DTYPES:
            _fail(f'wire artifact does not support ndarray dtype {dtype_name!r}')
        array = np.ascontiguousarray(value).copy()
        if dtype_name == 'float64':
            if not np.all(np.isfinite(array)):
                _fail('wire ndarray contains a non-finite value')
            array[array == 0.0] = 0.0
            data = [_hex_float(item) for item in array.reshape(-1)]
        elif dtype_name == 'bool':
            data = [bool(item) for item in array.reshape(-1)]
        else:
            data = [int(item) for item in array.reshape(-1)]
        return {_WIRE_TYPE: 'ndarray', 'dtype': dtype_name, 'shape': [int(size) for size in array.shape], 'data': data}
    if isinstance(value, np.generic):
        if isinstance(value, np.floating):
            return {_WIRE_TYPE: 'float64', 'hex': _hex_float(value)}
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, np.integer):
            return int(value)
        _fail(f'wire artifact does not support NumPy scalar {type(value).__name__}')
    if isinstance(value, Mapping):
        if _WIRE_TYPE in value:
            _fail(f'semantic mappings may not reserve {_WIRE_TYPE!r}')
        encoded: dict[str, Any] = {}
        for key in sorted(value):
            if not isinstance(key, str):
                _fail('wire artifact mappings require string keys')
            encoded[key] = _encode_wire(value[key])
        return encoded
    if isinstance(value, (tuple, list)):
        return [_encode_wire(item) for item in value]
    if isinstance(value, float):
        return {_WIRE_TYPE: 'float64', 'hex': _hex_float(value)}
    if value is None or isinstance(value, (str, bool, int)):
        return value
    _fail(f'wire artifact does not support {type(value).__name__}')

def _decode_wire(value: Any, *, path: str='$artifact') -> Any:
    """Decode and validate one strict tagged JSON-safe value."""
    if isinstance(value, Mapping):
        if any((not isinstance(key, str) for key in value)):
            _fail(f'{path} requires string keys')
        if _WIRE_TYPE in value:
            tag = value[_WIRE_TYPE]
            if tag == 'float64':
                if set(value) != {_WIRE_TYPE, 'hex'}:
                    _fail(f'{path} float64 tag has noncanonical fields')
                return _decode_hex_float(f'{path}.hex', value['hex'])
            if tag != 'ndarray' or set(value) != {_WIRE_TYPE, 'dtype', 'shape', 'data'}:
                _fail(f'{path} has an unknown or malformed wire tag')
            dtype_name = value['dtype']
            if not isinstance(dtype_name, str) or dtype_name not in _WIRE_DTYPES:
                _fail(f'{path}.dtype is unsupported')
            shape = value['shape']
            data = value['data']
            if not isinstance(shape, list) or any((isinstance(size, bool) or not isinstance(size, int) or size < 0 for size in shape)):
                _fail(f'{path}.shape must be a JSON array of nonnegative integers')
            count = math.prod(shape)
            if count > _MAX_WIRE_ARRAY_ELEMENTS:
                _fail(f'{path} exceeds the wire array element limit')
            if not isinstance(data, list) or len(data) != count:
                _fail(f'{path}.data length does not equal the declared shape')
            dtype = np.dtype(dtype_name)
            if dtype_name == 'float64':
                decoded = [_decode_hex_float(f'{path}.data[{index}]', item) for index, item in enumerate(data)]
            elif dtype_name == 'bool':
                if any((not isinstance(item, bool) for item in data)):
                    _fail(f'{path}.data must contain only booleans')
                decoded = data
            else:
                limits = np.iinfo(dtype)
                if any((isinstance(item, bool) or not isinstance(item, int) or item < int(limits.min) or (item > int(limits.max)) for item in data)):
                    _fail(f'{path}.data contains an out-of-range {dtype_name} value')
                decoded = data
            return np.ascontiguousarray(np.asarray(decoded, dtype=dtype).reshape(tuple(shape)))
        return {key: _decode_wire(value[key], path=f'{path}.{key}') for key in sorted(value)}
    if isinstance(value, list):
        return [_decode_wire(item, path=f'{path}[{index}]') for index, item in enumerate(value)]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    _fail(f'{path} contains non-JSON or untagged floating value {type(value).__name__}')

def _canonical_wire_bytes(value: Any) -> bytes:
    _decode_wire(value)
    try:
        text = json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(',', ':'))
    except (TypeError, ValueError) as exc:
        _fail(f'wire artifact is not canonical JSON: {exc}')
    return text.encode('ascii')

def _wire_sha256(value: Any) -> str:
    return sha256(_canonical_wire_bytes(value)).hexdigest()

def _strict_acquisition(value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail('native direction acquisition must be a mapping')
    missing, extra = (_ACQUISITION_KEYS - set(value), set(value) - _ACQUISITION_KEYS)
    if missing or extra:
        _fail(f'native acquisition schema mismatch: missing={sorted(missing)}, extra={sorted(extra)}')
    return value

def _array(name: str, value: Any) -> np.ndarray:
    raw = np.asarray(value)
    if raw.dtype != np.dtype(np.float64) or raw.ndim != 1 or (not np.all(np.isfinite(raw))):
        _fail(f'{name} must be one finite explicit float64 vector')
    out = np.ascontiguousarray(raw, dtype=np.float64).copy()
    out[out == 0.0] = 0.0
    return out

def _zero(name: str, value: Any) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (float, np.floating)):
        _fail(f'{name} must be an explicit float64 zero')
    if not np.isfinite(value) or float(value) != 0.0:
        raise gc.G185ComparisonFailure('A_NATIVE_RESIDUAL_NONZERO', f'{name} must equal exact zero, got {value!r}')
    return 0.0

def _replay_acquisition_digest(acquisition: Mapping[str, Any]) -> str:
    return gd.canonical_sha256('atlas-g185-native-direction-acquisition-v1', arrays=(('baseline_write', acquisition['baseline_write']), ('endpoint_write', acquisition['endpoint_write']), ('baseline_full_delivery', acquisition['baseline_full_delivery']), ('endpoint_full_delivery', acquisition['endpoint_full_delivery'])), fields={'backend_id': acquisition['backend_id'], 'backend_version': acquisition['backend_version'], 'backend_module_digest': acquisition['backend_module_digest'], 'backend_implementation_digest': acquisition['backend_implementation_digest'], 'pair_kind': acquisition['pair_kind'], 'baseline_weights_digest': acquisition['baseline_weights_digest'], 'endpoint_weights_digest': acquisition['endpoint_weights_digest'], 'model_config_digest': acquisition['model_config_digest'], 'baseline_prefix_digest': acquisition['baseline_prefix_digest'], 'endpoint_prefix_digest': acquisition['endpoint_prefix_digest'], 'source_frame_digest': acquisition['source_frame']['source_frame_digest'], 'direction_frame_digest': acquisition['direction_frame']['direction_frame_digest'], 'prediction_digest': acquisition['certificate']['prediction_digest'], 'certificate_digest': acquisition['certificate']['certificate_digest'], 'source_write_ref': acquisition['source_write_ref'], 'full_delivery_ref': acquisition['full_delivery_ref'], 'baseline_closure_residual': acquisition['baseline_write_closure_residual'], 'endpoint_closure_residual': acquisition['endpoint_write_closure_residual'], 'native_provenance_digest': acquisition['native_provenance']['native_provenance_digest'], 'read_kind': 'NATIVE_FROM_WEIGHTS', 'evidence_grade': 'PLANT_CAPABILITY'})

def _bind_native_direction_acquisition(prediction: Mapping[str, Any], acquisition: Mapping[str, Any]) -> dict[str, Any]:
    """Fully replay a native direction acquisition and return its compact comparison binding."""
    acquisition = _strict_acquisition(acquisition)
    prediction = gd.validate_direction_prediction(prediction)
    if acquisition['schema_version'] != 'atlas-g185-native-direction-acquisition-v1':
        _fail('native acquisition schema_version mismatch')
    if acquisition['read_kind'] != 'NATIVE_FROM_WEIGHTS' or acquisition['evidence_grade'] != 'PLANT_CAPABILITY' or acquisition['weights_unchanged'] is not True or (acquisition['disposition'] != 'PASS') or (acquisition['void_code'] is not None):
        _fail('comparison maps require a successful immutable native acquisition')
    source_frame = gd.validate_source_frame(acquisition['source_frame'])
    direction_frame = gd.validate_direction_frame(acquisition['direction_frame'])
    native = gd.validate_native_provenance(acquisition['native_provenance'])
    baseline_write = _array('baseline_write', acquisition['baseline_write'])
    endpoint_write = _array('endpoint_write', acquisition['endpoint_write'])
    actual_write = _array('actual_write_delta', acquisition['actual_write_delta'])
    baseline_delivery = _array('baseline_full_delivery', acquisition['baseline_full_delivery'])
    endpoint_delivery = _array('endpoint_full_delivery', acquisition['endpoint_full_delivery'])
    actual_delivery = _array('actual_full_delivery', acquisition['actual_full_delivery'])
    if not np.array_equal(endpoint_write - baseline_write, actual_write):
        _fail('acquisition actual_write_delta is stale', code='A_NATIVE_RESIDUAL_NONZERO')
    if not np.array_equal(endpoint_delivery - baseline_delivery, actual_delivery):
        _fail('acquisition actual_full_delivery is stale', code='A_NATIVE_RESIDUAL_NONZERO')
    _zero('baseline_write_closure_residual', acquisition['baseline_write_closure_residual'])
    _zero('endpoint_write_closure_residual', acquisition['endpoint_write_closure_residual'])
    replayed_certificate = gd.certify_physical_direction(prediction, actual_write, actual_delivery, source_frame=source_frame, direction_frame=direction_frame, native_provenance=native)
    if not gc._deep_equal(replayed_certificate, acquisition['certificate']):
        _fail('retained direction certificate does not replay semantically')
    replayed_acquisition_digest = _replay_acquisition_digest(acquisition)
    if acquisition['acquisition_digest'] != replayed_acquisition_digest:
        _fail('native acquisition digest does not replay')
    if acquisition['backend'] != acquisition['backend_id']:
        _fail('native acquisition backend alias is stale')
    return gc._build_direction_binding(replayed_certificate, replayed_acquisition_digest, direction_id=direction_frame['direction_id'], construction_class=direction_frame['construction_class'], construction_seed=direction_frame['construction_seed'])

def bind_native_direction_acquisition(prediction: Mapping[str, Any], acquisition: Mapping[str, Any]) -> dict[str, Any]:
    """Fully replay a native direction acquisition and return its compact comparison binding.

    Direction-layer failures are translated into the comparison capability's stable error type
    without weakening their code or disposition level.
    """
    try:
        return _bind_native_direction_acquisition(prediction, acquisition)
    except gd.G185DirectionFailure as exc:
        raise gc.G185ComparisonFailure(exc.code, str(exc), level=exc.level) from exc

def encode_native_direction_evidence(prediction: Mapping[str, Any], acquisition: Mapping[str, Any]) -> dict[str, Any]:
    """Return one JSON-safe, hash-sealed native prediction/acquisition artifact."""
    binding = bind_native_direction_acquisition(prediction, acquisition)
    canonical_prediction = gd.validate_direction_prediction(prediction)
    preimage = {'schema_version': NATIVE_EVIDENCE_ARTIFACT_VERSION, 'binding_digest': binding['binding_digest'], 'acquisition_digest': binding['acquisition_digest'], 'prediction': _encode_wire(canonical_prediction), 'acquisition': _encode_wire(acquisition)}
    document = {**preimage, 'native_evidence_sha256': _wire_sha256(preimage)}
    decode_native_direction_evidence(document)
    return document

def decode_native_direction_evidence(document: Mapping[str, Any]) -> dict[str, Any]:
    """Replay one encoded native evidence artifact and return its semantic objects and binding."""
    root = _artifact_object('native direction evidence artifact', document, _NATIVE_ARTIFACT_KEYS)
    if root['schema_version'] != NATIVE_EVIDENCE_ARTIFACT_VERSION:
        _fail('native direction evidence artifact schema mismatch')
    declared_hash = _sha_token('native_evidence_sha256', root['native_evidence_sha256'])
    preimage = {key: root[key] for key in root if key != 'native_evidence_sha256'}
    if _wire_sha256(preimage) != declared_hash:
        _fail('native direction evidence artifact hash does not replay')
    prediction = _decode_wire(root['prediction'], path='$native.prediction')
    acquisition = _decode_wire(root['acquisition'], path='$native.acquisition')
    if not isinstance(prediction, Mapping) or not isinstance(acquisition, Mapping):
        _fail('decoded native prediction and acquisition must be mappings')
    binding = bind_native_direction_acquisition(prediction, acquisition)
    declared_binding = _sha_token('binding_digest', root['binding_digest'])
    declared_acquisition = _sha_token('acquisition_digest', root['acquisition_digest'])
    if binding['binding_digest'] != declared_binding:
        _fail('native artifact binding digest does not match semantic replay')
    if binding['acquisition_digest'] != declared_acquisition:
        _fail('native artifact acquisition digest does not match semantic replay')
    return {'schema_version': NATIVE_EVIDENCE_ARTIFACT_VERSION, 'binding_digest': declared_binding, 'acquisition_digest': declared_acquisition, 'native_evidence_sha256': declared_hash, 'prediction': prediction, 'acquisition': acquisition, 'direction_binding': binding}

def encode_comparison_bundle_artifact(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Return one JSON-safe, hash-sealed comparison-bundle artifact."""
    canonical = gc.validate_comparison_bundle(bundle)
    binding = canonical['direction_binding']
    preimage = {'schema_version': COMPARISON_BUNDLE_ARTIFACT_VERSION, 'binding_digest': binding['binding_digest'], 'acquisition_digest': binding['acquisition_digest'], 'bundle_digest': canonical['bundle_digest'], 'comparison_bundle': _encode_wire(canonical)}
    document = {**preimage, 'bundle_artifact_sha256': _wire_sha256(preimage)}
    decode_comparison_bundle_artifact(document, expected_binding_digest=binding['binding_digest'])
    return document

def decode_comparison_bundle_artifact(document: Mapping[str, Any], *, expected_binding_digest: str | None=None) -> dict[str, Any]:
    """Replay one encoded comparison bundle, optionally requiring a native binding digest."""
    root = _artifact_object('comparison bundle artifact', document, _BUNDLE_ARTIFACT_KEYS)
    if root['schema_version'] != COMPARISON_BUNDLE_ARTIFACT_VERSION:
        _fail('comparison bundle artifact schema mismatch')
    declared_hash = _sha_token('bundle_artifact_sha256', root['bundle_artifact_sha256'])
    preimage = {key: root[key] for key in root if key != 'bundle_artifact_sha256'}
    if _wire_sha256(preimage) != declared_hash:
        _fail('comparison bundle artifact hash does not replay')
    encoded_bundle = _decode_wire(root['comparison_bundle'], path='$bundle.comparison_bundle')
    if not isinstance(encoded_bundle, Mapping):
        _fail('decoded comparison bundle must be a mapping')
    canonical = gc.validate_comparison_bundle(encoded_bundle)
    binding = canonical['direction_binding']
    declared_binding = _sha_token('binding_digest', root['binding_digest'])
    declared_acquisition = _sha_token('acquisition_digest', root['acquisition_digest'])
    declared_bundle = _sha_token('bundle_digest', root['bundle_digest'])
    if expected_binding_digest is not None:
        expected_binding_digest = _sha_token('expected_binding_digest', expected_binding_digest)
        if declared_binding != expected_binding_digest:
            _fail('comparison bundle artifact is bound to a different native direction')
    if binding['binding_digest'] != declared_binding:
        _fail('comparison bundle binding digest does not match semantic replay')
    if binding['acquisition_digest'] != declared_acquisition:
        _fail('comparison bundle acquisition digest does not match semantic replay')
    if canonical['bundle_digest'] != declared_bundle:
        _fail('comparison bundle digest does not match semantic replay')
    return {'schema_version': COMPARISON_BUNDLE_ARTIFACT_VERSION, 'binding_digest': declared_binding, 'acquisition_digest': declared_acquisition, 'bundle_digest': declared_bundle, 'bundle_artifact_sha256': declared_hash, 'comparison_bundle': canonical}

def replay_native_comparison_artifacts(native_document: Mapping[str, Any], bundle_document: Mapping[str, Any]) -> dict[str, Any]:
    """Replay both public artifacts and close their binding/acquisition cross-role join."""
    native = decode_native_direction_evidence(native_document)
    bundle = decode_comparison_bundle_artifact(bundle_document, expected_binding_digest=native['binding_digest'])
    if bundle['acquisition_digest'] != native['acquisition_digest']:
        _fail('native evidence and comparison bundle acquisition digests differ')
    return {'schema_version': COMPARISON_REPLAY_VERSION, 'binding_digest': native['binding_digest'], 'acquisition_digest': native['acquisition_digest'], 'bundle_digest': bundle['bundle_digest'], 'native_evidence_sha256': native['native_evidence_sha256'], 'bundle_artifact_sha256': bundle['bundle_artifact_sha256'], 'prediction': native['prediction'], 'acquisition': native['acquisition'], 'direction_binding': native['direction_binding'], 'comparison_bundle': bundle['comparison_bundle']}

def certify_native_fine_fan_map(prediction: Mapping[str, Any], acquisition: Mapping[str, Any], authority: Mapping[str, Any] | None=None, **kwargs: Any) -> dict[str, Any]:
    """Replay acquisition, then certify one hash-sealed typed native fan."""
    return gc.certify_fine_fan_map(bind_native_direction_acquisition(prediction, acquisition), authority, **kwargs)

def certify_native_standing_map(prediction: Mapping[str, Any], acquisition: Mapping[str, Any], standing_vector: Any, **kwargs: Any) -> dict[str, Any]:
    """Replay acquisition, then certify one standing-direction comparison."""
    return gc.certify_standing_map(bind_native_direction_acquisition(prediction, acquisition), standing_vector, **kwargs)

def build_native_shared_slice_map(prediction: Mapping[str, Any], acquisition: Mapping[str, Any], **kwargs: Any) -> dict[str, Any]:
    """Replay acquisition, then build one typed shared slice."""
    return gc.build_shared_slice_map(bind_native_direction_acquisition(prediction, acquisition), **kwargs)

def certify_native_guard_map(prediction: Mapping[str, Any], acquisition: Mapping[str, Any], **kwargs: Any) -> dict[str, Any]:
    """Replay acquisition, then certify one first-edge schedule map."""
    return gc.certify_guard_map(bind_native_direction_acquisition(prediction, acquisition), **kwargs)

def certify_native_reset_map(prediction: Mapping[str, Any], acquisition: Mapping[str, Any], guard_map: Mapping[str, Any], shared_slice: Mapping[str, Any], **kwargs: Any) -> dict[str, Any]:
    """Replay acquisition, then certify one transported affine reset."""
    return gc.certify_reset_map(bind_native_direction_acquisition(prediction, acquisition), guard_map, shared_slice, **kwargs)

def assemble_native_comparison_bundle(prediction: Mapping[str, Any], acquisition: Mapping[str, Any], *, bundle_id: str, fine_fan_maps: Sequence[Mapping[str, Any]]=(), standing_maps: Sequence[Mapping[str, Any]]=(), shared_slices: Sequence[Mapping[str, Any]]=(), guard_maps: Sequence[Mapping[str, Any]]=(), reset_maps: Sequence[Mapping[str, Any]]=()) -> dict[str, Any]:
    """Replay acquisition once and assemble its already-built comparison records."""
    binding = bind_native_direction_acquisition(prediction, acquisition)
    return gc.assemble_comparison_bundle(binding, bundle_id=bundle_id, fine_fan_maps=fine_fan_maps, standing_maps=standing_maps, shared_slices=shared_slices, guard_maps=guard_maps, reset_maps=reset_maps)
__all__ = ['NATIVE_EVIDENCE_ARTIFACT_VERSION', 'COMPARISON_BUNDLE_ARTIFACT_VERSION', 'COMPARISON_REPLAY_VERSION', 'encode_native_direction_evidence', 'decode_native_direction_evidence', 'encode_comparison_bundle_artifact', 'decode_comparison_bundle_artifact', 'replay_native_comparison_artifacts', 'bind_native_direction_acquisition', 'certify_native_fine_fan_map', 'certify_native_standing_map', 'build_native_shared_slice_map', 'certify_native_guard_map', 'certify_native_reset_map', 'assemble_native_comparison_bundle']
