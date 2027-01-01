"""Native paired acquisition for the G185 physical-direction certificate.

The caller must first build a pure-array prediction with
``typed_transport.g185_direction.prepare_direction_prediction``.  This wrapper then performs two
ordinary backend ``recon(model, ids)`` calls with no remove/transplant argument, extracts one named
actual write and one named *full* delivery, and certifies them against that frozen prediction.

Both model realizations are hashed before and after their read.  A changed weight, hook-bearing model,
frame/digest mismatch, incomplete write fan, or non-zero physical residual aborts.  A pair may use one
unchanged model on two inputs (``SAME_WEIGHTS_INPUT_PAIR``) or two already-constructed immutable model
realizations (``PAIRED_IMMUTABLE_WEIGHTS``).  No live forward is mutated and no intervention is exposed
as a read.

This is a reusable capability/plant surface only.  It does not open G185 banks or outcome material,
construct ``sigma_cont``/``rho_guard``/``Delta_reset``, or license a natural experiment result.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence
import numpy as np
from ..backends import gpt2 as _gpt2_module
from ..backends.gpt2 import GPT2 as _AUDITED_GPT2
from ..backends.gpt2 import GPT2Backend as _AUDITED_GPT2_CLASS
from ..typed_transport.g185_direction import G185DirectionFailure, build_native_provenance, build_direction_frame, build_source_frame, canonical_sha256, certify_physical_direction, validate_direction_prediction
PAIR_KINDS = frozenset({'SAME_WEIGHTS_INPUT_PAIR', 'PAIRED_IMMUTABLE_WEIGHTS'})
BACKEND_VERSION = 'atlas-gpt2-from-weights-recon-v1'
_AUDITED_RECON_FUNCTION = _AUDITED_GPT2_CLASS.recon
_AUDITED_RECON_FORWARD = _gpt2_module.recon_forward

def _fail(code: str, message: str, *, level: str='ABORT') -> None:
    raise G185DirectionFailure(code, message, level=level)

def _require_id(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail('A_PROVENANCE_MISMATCH', f'{name} must be a non-empty string')
    return value.strip()

def _expected_digest(expected: Mapping[str, str], key: str) -> str | None:
    value = expected.get(key)
    if value is None:
        return None
    value = _require_id(f'expected_digests[{key!r}]', value).lower()
    if len(value) != 64 or any((c not in '0123456789abcdef' for c in value)):
        _fail('A_PROVENANCE_MISMATCH', f'expected digest {key!r} is not 64-hex SHA-256')
    return value

def _check_expected(name: str, actual: str, expected: str | None) -> None:
    if expected is not None and expected != actual:
        _fail('A_PROVENANCE_MISMATCH', f'{name} mismatch: expected {expected}, got {actual}')

def _attest_backend(backend: Any) -> dict[str, str]:
    """Admit only the registry-owned audited GPT2 from-weights implementation."""
    bound = getattr(backend, 'recon', None)
    if backend is not _AUDITED_GPT2 or backend.__class__ is not _AUDITED_GPT2_CLASS or getattr(bound, '__self__', None) is not _AUDITED_GPT2 or (getattr(bound, '__func__', None) is not _AUDITED_RECON_FUNCTION) or (_AUDITED_GPT2_CLASS.recon is not _AUDITED_RECON_FUNCTION) or (_gpt2_module.recon_forward is not _AUDITED_RECON_FORWARD):
        _fail('B_NATIVE_READER_UNLANDED', 'G185 acquisition admits only the registry-owned audited GPT2 singleton/recon method', level='STOP/BLOCKED')
    module_path = Path(_gpt2_module.__file__).resolve()
    module_digest = hashlib.sha256(module_path.read_bytes()).hexdigest()
    method_code = _AUDITED_RECON_FUNCTION.__code__
    implementation_code = _AUDITED_RECON_FORWARD.__code__
    implementation_digest = canonical_sha256('atlas-g185-audited-backend-implementation-v1', arrays=(('backend_method_bytecode', np.frombuffer(method_code.co_code, dtype=np.uint8)), ('recon_forward_bytecode', np.frombuffer(implementation_code.co_code, dtype=np.uint8))), fields={'backend_id': 'gpt2', 'backend_version': BACKEND_VERSION, 'module': _gpt2_module.__name__, 'class': _AUDITED_GPT2_CLASS.__qualname__, 'symbol': _AUDITED_RECON_FUNCTION.__qualname__, 'implementation_symbol': _AUDITED_RECON_FORWARD.__qualname__, 'module_digest': module_digest})
    return {'backend_id': 'gpt2', 'backend_version': BACKEND_VERSION, 'backend_module_digest': module_digest, 'backend_implementation_digest': implementation_digest}

def model_config_sha256(model: Any) -> str:
    """Canonical digest of the model configuration used by the native backend."""
    config = getattr(model, 'config', None)
    if config is None or not hasattr(config, 'to_json_string'):
        _fail('A_PROVENANCE_MISMATCH', 'model has no serializable config.to_json_string()')
    try:
        definition = json.loads(config.to_json_string(use_diff=False))
    except Exception as exc:
        _fail('A_PROVENANCE_MISMATCH', f'model configuration is not canonical JSON: {exc}')
    return canonical_sha256('atlas-g185-model-config-v1', fields=definition)

def model_weights_sha256(model: Any) -> str:
    """Canonical digest of the complete state dict, including named buffers.

    Floating arrays preserve their values in canonical float64.  G185 acquisition requires every
    floating state tensor to be float64 so this digest is also a dtype discipline rather than a
    silent cast from a lower-precision read.
    """
    try:
        state = model.state_dict()
    except Exception as exc:
        _fail('A_PROVENANCE_MISMATCH', f'model.state_dict() unavailable: {exc}')
    arrays: list[tuple[str, Any]] = []
    for name in sorted(state):
        tensor = state[name]
        if getattr(tensor, 'is_floating_point', lambda: False)():
            dtype_name = str(tensor.dtype)
            if dtype_name != 'torch.float64':
                _fail('A_PROVENANCE_MISMATCH', f'floating state tensor {name!r} has {dtype_name}; G185 native acquisition requires float64')
        try:
            arrays.append((name, tensor.detach().cpu().numpy()))
        except Exception as exc:
            _fail('A_PROVENANCE_MISMATCH', f'cannot canonicalize state tensor {name!r}: {exc}')
    return canonical_sha256('atlas-g185-model-weights-v1', arrays=tuple(arrays), fields={'state_keys': tuple((name for name, _ in arrays))})

def _validate_token_ids(ids: Sequence[int], *, name: str='token IDs') -> list[int]:
    if isinstance(ids, (str, bytes)):
        _fail('A_PROVENANCE_MISMATCH', f'{name} must be a non-empty integer sequence')
    try:
        values = list(ids)
    except Exception as exc:
        _fail('A_PROVENANCE_MISMATCH', f'cannot materialize {name}: {exc}')
    if not values:
        _fail('A_PROVENANCE_MISMATCH', f'{name} must be non-empty')
    out: list[int] = []
    for index, value in enumerate(values):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            _fail('A_PROVENANCE_MISMATCH', f'{name}[{index}] must be an integer token ID, got {type(value).__name__}')
        value = int(value)
        if value < 0:
            _fail('A_PROVENANCE_MISMATCH', f'{name}[{index}] is negative')
        out.append(value)
    return out

def token_sequence_sha256(ids: Sequence[int]) -> str:
    """Digest the exact ordered token sequence without coercing caller values."""
    values = _validate_token_ids(ids)
    ints = np.asarray(values, np.int64)
    return canonical_sha256('atlas-g185-token-sequence-v1', arrays=(('token_ids', ints),), fields={'length': int(len(ints))})

def _hook_inventory(model: Any) -> tuple[str, ...]:
    found: list[str] = []
    try:
        modules = model.named_modules()
    except Exception as exc:
        _fail('A_PROVENANCE_MISMATCH', f'model.named_modules() unavailable: {exc}')
    for name, module in modules:
        label = name or '<root>'
        for attr in ('_forward_pre_hooks', '_forward_hooks', '_backward_hooks'):
            hooks = getattr(module, attr, None)
            if hooks:
                found.append(f'{label}:{attr}:{len(hooks)}')
    return tuple(found)

def _canonical_ref(name: str, ref: Mapping[str, Any], lengths: tuple[int, int]) -> dict[str, Any]:
    if not isinstance(ref, Mapping):
        _fail('A_PROVENANCE_MISMATCH', f'{name} must be a mapping')
    expected_keys = frozenset({'kind', 'key', 'position'}) if name == 'source_write_ref' else frozenset({'kind', 'position'})
    if set(ref) != expected_keys:
        _fail('A_PROVENANCE_MISMATCH', f'{name} schema mismatch: expected {sorted(expected_keys)}, got {sorted(ref)}')
    kind = _require_id(f'{name}.kind', ref['kind'])
    required_kind = 'write' if name == 'source_write_ref' else 'resid_final'
    if kind != required_kind:
        _fail('A_PROVENANCE_MISMATCH', f'{name}.kind must equal {required_kind!r}; projected/write delivery is forbidden')
    position = ref.get('position')
    if isinstance(position, (bool, np.bool_)) or not isinstance(position, (int, np.integer)) or int(position) < 0:
        _fail('A_PROVENANCE_MISMATCH', f'{name}.position must be a resolved non-negative integer')
    position = int(position)
    if any((position >= length for length in lengths)):
        _fail('A_PROVENANCE_MISMATCH', f'{name}.position {position} is outside paired lengths {lengths}')
    if name == 'source_write_ref':
        key = ref['key']
        if isinstance(key, list):
            key = tuple(key)
        if not isinstance(key, (str, tuple)) or (isinstance(key, tuple) and (not key)):
            _fail('A_PROVENANCE_MISMATCH', f'{name}.key must be a write-key string or tuple')
        if isinstance(key, tuple):
            for i, value in enumerate(key):
                if isinstance(value, (bool, np.bool_)) or not isinstance(value, (str, int, np.integer)):
                    _fail('A_PROVENANCE_MISMATCH', f'{name}.key[{i}] is not a string/integer identity')
            key = tuple((int(v) if isinstance(v, np.integer) else v for v in key))
        return {'kind': 'write', 'key': key, 'position': position}
    return {'kind': 'resid_final', 'position': position, 'completeness': 'FULL_NATIVE_VECTOR'}

def _extract(ref: Mapping[str, Any], recon_out: tuple[Any, Any, Any, Any], *, name: str) -> np.ndarray:
    _logits, resid_final, writes, _internals = recon_out
    kind = ref['kind']
    position = int(ref['position'])
    if kind == 'write':
        key = ref['key']
        if key not in writes:
            _fail('A_PROVENANCE_MISMATCH', f'{name} write key {key!r} is absent from native recon')
        array = np.asarray(writes[key], np.float64)
    else:
        if kind != 'resid_final' or ref.get('completeness') != 'FULL_NATIVE_VECTOR':
            _fail('A_PROVENANCE_MISMATCH', f'{name} is not an unprojected terminal delivery')
        array = np.asarray(resid_final, np.float64)
    if array.ndim < 2 or position >= array.shape[0]:
        _fail('A_PROVENANCE_MISMATCH', f'{name} field shape {array.shape} has no position {position}')
    value = np.asarray(array[position], np.float64)
    if value.ndim != 1 or not np.all(np.isfinite(value)):
        _fail('A_PROVENANCE_MISMATCH', f'{name} must extract one finite vector, got {value.shape}')
    return np.ascontiguousarray(value, dtype=np.float64)

def _require_exact_write_closure(recon_out: tuple[Any, Any, Any, Any]) -> float:
    _logits, resid_final, writes, _internals = recon_out
    resid = np.asarray(resid_final, np.float64)
    if not writes:
        _fail('A_NATIVE_RESIDUAL_NONZERO', 'native recon returned an empty write fan')
    total = np.zeros_like(resid)
    for key, value in writes.items():
        value = np.asarray(value, np.float64)
        if value.shape != resid.shape or not np.all(np.isfinite(value)):
            _fail('A_NATIVE_RESIDUAL_NONZERO', f'native write {key!r} has invalid shape/values {value.shape}')
        total += value
    residual = float(np.max(np.abs(total - resid), initial=0.0))
    if residual != 0.0:
        _fail('A_NATIVE_RESIDUAL_NONZERO', f'native write fan must close at exact tolerance zero, got {residual:.3e}')
    return 0.0

def acquire_paired_native_direction(baseline_model: Any, baseline_ids: Sequence[int], direction_ids: Sequence[int], *, backend: Any, prediction: Mapping[str, Any], source_write_ref: Mapping[str, Any], full_delivery_ref: Mapping[str, Any], tokenizer_digest: str, construction_code_digest: str, direction_id: str, construction_class: str, construction_seed: int | str, dose_units: str, pair_kind: str, direction_model: Any | None=None, expected_digests: Mapping[str, str] | None=None) -> dict[str, Any]:
    """Acquire and certify one paired physical direction from immutable model weights.

    ``prediction`` must already exist; this function never derives a prediction from observed native
    values.  References are explicit native recon fields.  ``source_write_ref`` must be ``kind=write``;
    ``full_delivery_ref`` must name the unprojected terminal ``resid_final`` vector.
    """
    prediction = validate_direction_prediction(prediction)
    expected = {} if expected_digests is None else dict(expected_digests)
    allowed_expected = {'baseline_weights', 'endpoint_weights', 'model_config', 'source_frame', 'direction_frame', 'certificate', 'acquisition'}
    unknown = set(expected) - allowed_expected
    if unknown:
        _fail('A_PROVENANCE_MISMATCH', f'unknown expected digest keys: {sorted(unknown)}')
    pair_kind = _require_id('pair_kind', pair_kind)
    if pair_kind not in PAIR_KINDS:
        _fail('A_PROVENANCE_MISMATCH', f'pair_kind must be one of {sorted(PAIR_KINDS)}')
    base_ids = _validate_token_ids(baseline_ids, name='baseline_ids')
    end_ids = _validate_token_ids(direction_ids, name='direction_ids')
    baseline_prefix_digest = token_sequence_sha256(base_ids)
    endpoint_prefix_digest = token_sequence_sha256(end_ids)
    source_ref = _canonical_ref('source_write_ref', source_write_ref, (len(base_ids), len(end_ids)))
    delivery_ref = _canonical_ref('full_delivery_ref', full_delivery_ref, (len(base_ids), len(end_ids)))
    if source_ref['position'] != delivery_ref['position']:
        _fail('A_PROVENANCE_MISMATCH', 'source write and full delivery must use one declared read position')
    read_position = int(source_ref['position'])
    endpoint_model = baseline_model if direction_model is None else direction_model
    hook_inventory = tuple(sorted(set(_hook_inventory(baseline_model) + _hook_inventory(endpoint_model))))
    if hook_inventory:
        _fail('A_INTERVENTION_AS_READ', 'hook-bearing models are refused by the native acquisition path: ' + ', '.join(hook_inventory))
    backend_attestation = _attest_backend(backend)
    backend_id = backend_attestation['backend_id']
    config_digest = model_config_sha256(baseline_model)
    endpoint_config_digest = model_config_sha256(endpoint_model)
    if endpoint_config_digest != config_digest:
        _fail('A_PROVENANCE_MISMATCH', 'paired model configurations differ')
    _check_expected('model config digest', config_digest, _expected_digest(expected, 'model_config'))
    baseline_weights = model_weights_sha256(baseline_model)
    endpoint_weights = baseline_weights if endpoint_model is baseline_model else model_weights_sha256(endpoint_model)
    _check_expected('baseline weights digest', baseline_weights, _expected_digest(expected, 'baseline_weights'))
    _check_expected('endpoint weights digest', endpoint_weights, _expected_digest(expected, 'endpoint_weights'))
    if pair_kind == 'SAME_WEIGHTS_INPUT_PAIR' and endpoint_weights != baseline_weights:
        _fail('A_PROVENANCE_MISMATCH', 'SAME_WEIGHTS_INPUT_PAIR requires byte-identical baseline/endpoint state digests')
    if pair_kind == 'PAIRED_IMMUTABLE_WEIGHTS' and direction_model is None:
        _fail('A_PROVENANCE_MISMATCH', 'PAIRED_IMMUTABLE_WEIGHTS requires an explicit preconstructed direction_model')
    if pair_kind == 'PAIRED_IMMUTABLE_WEIGHTS' and direction_model is baseline_model:
        _fail('A_PROVENANCE_MISMATCH', 'PAIRED_IMMUTABLE_WEIGHTS requires two distinct model objects')
    try:
        prediction_digest = prediction['prediction_digest']
        source_frame_id = prediction['source_frame_id']
        direction_frame_id = prediction['direction_frame_id']
        source_basis_digest = prediction['source_to_write_digest']
        dose_magnitude = float(prediction['dose_magnitude'])
        orientation = int(prediction['orientation'])
    except (KeyError, TypeError, ValueError) as exc:
        _fail('A_PROVENANCE_MISMATCH', f'prepared prediction is incomplete: {exc}')
    site_convention = {'backend_id': backend_id, 'backend_version': backend_attestation['backend_version'], 'backend_module_digest': backend_attestation['backend_module_digest'], 'backend_implementation_digest': backend_attestation['backend_implementation_digest'], 'read_contract': 'backend.recon(model, ids) with no remove/transplant', 'pair_kind': pair_kind, 'source_write_ref': source_ref, 'full_delivery_ref': delivery_ref}
    source_frame = build_source_frame(source_frame_id=source_frame_id, model_config_digest=config_digest, weights_digest=baseline_weights, tokenizer_digest=tokenizer_digest, prefix_digest=baseline_prefix_digest, read_position=read_position, site_convention=site_convention, source_basis_digest=source_basis_digest, construction_code_digest=construction_code_digest, expected_digest=_expected_digest(expected, 'source_frame'))
    direction_frame = build_direction_frame(direction_frame_id=direction_frame_id, direction_id=direction_id, source_frame_digest=source_frame['source_frame_digest'], endpoint_weights_digest=endpoint_weights, endpoint_prefix_digest=endpoint_prefix_digest, pair_kind=pair_kind, construction_class=construction_class, construction_seed=construction_seed, dose_magnitude=dose_magnitude, orientation=orientation, dose_units=dose_units, source_write_ref=source_ref, full_delivery_ref=delivery_ref, prediction_digest=prediction_digest, expected_digest=_expected_digest(expected, 'direction_frame'))
    baseline_recon = _AUDITED_RECON_FORWARD(baseline_model, base_ids)
    baseline_after_read = model_weights_sha256(baseline_model)
    if baseline_after_read != baseline_weights:
        _fail('A_PROVENANCE_MISMATCH', 'baseline weights changed during native read')
    endpoint_before_read = baseline_after_read if endpoint_model is baseline_model else endpoint_weights
    if endpoint_before_read != endpoint_weights:
        _fail('A_PROVENANCE_MISMATCH', 'endpoint weights changed before native read')
    endpoint_recon = _AUDITED_RECON_FORWARD(endpoint_model, end_ids)
    endpoint_after_read = model_weights_sha256(endpoint_model)
    if endpoint_after_read != endpoint_weights:
        _fail('A_PROVENANCE_MISMATCH', 'endpoint weights changed during native read')
    baseline_closure = _require_exact_write_closure(baseline_recon)
    endpoint_closure = _require_exact_write_closure(endpoint_recon)
    baseline_write = _extract(source_ref, baseline_recon, name='baseline source write')
    endpoint_write = _extract(source_ref, endpoint_recon, name='endpoint source write')
    baseline_delivery = _extract(delivery_ref, baseline_recon, name='baseline full delivery')
    endpoint_delivery = _extract(delivery_ref, endpoint_recon, name='endpoint full delivery')
    actual_write_delta = endpoint_write - baseline_write
    actual_full_delivery = endpoint_delivery - baseline_delivery
    native_provenance = build_native_provenance(**backend_attestation, baseline_weights_digest=baseline_weights, endpoint_weights_digest=endpoint_weights, baseline_prefix_digest=baseline_prefix_digest, endpoint_prefix_digest=endpoint_prefix_digest, source_write_ref=source_ref, full_delivery_ref=delivery_ref, baseline_write_closure_residual=baseline_closure, endpoint_write_closure_residual=endpoint_closure)
    certificate = certify_physical_direction(prediction, actual_write_delta, actual_full_delivery, source_frame=source_frame, direction_frame=direction_frame, native_provenance=native_provenance, expected_certificate_digest=_expected_digest(expected, 'certificate'))
    acquisition_digest = canonical_sha256('atlas-g185-native-direction-acquisition-v1', arrays=(('baseline_write', baseline_write), ('endpoint_write', endpoint_write), ('baseline_full_delivery', baseline_delivery), ('endpoint_full_delivery', endpoint_delivery)), fields={**backend_attestation, 'pair_kind': pair_kind, 'baseline_weights_digest': baseline_weights, 'endpoint_weights_digest': endpoint_weights, 'model_config_digest': config_digest, 'baseline_prefix_digest': baseline_prefix_digest, 'endpoint_prefix_digest': endpoint_prefix_digest, 'source_frame_digest': source_frame['source_frame_digest'], 'direction_frame_digest': direction_frame['direction_frame_digest'], 'prediction_digest': certificate['prediction_digest'], 'certificate_digest': certificate['certificate_digest'], 'source_write_ref': source_ref, 'full_delivery_ref': delivery_ref, 'baseline_closure_residual': baseline_closure, 'endpoint_closure_residual': endpoint_closure, 'native_provenance_digest': native_provenance['native_provenance_digest'], 'read_kind': 'NATIVE_FROM_WEIGHTS', 'evidence_grade': 'PLANT_CAPABILITY'})
    _check_expected('acquisition digest', acquisition_digest, _expected_digest(expected, 'acquisition'))
    return {'schema_version': 'atlas-g185-native-direction-acquisition-v1', 'read_kind': 'NATIVE_FROM_WEIGHTS', 'evidence_grade': 'PLANT_CAPABILITY', 'scope': 'paired_physical_direction_acquisition_only', 'backend': backend_id, **backend_attestation, 'pair_kind': pair_kind, 'baseline_weights_digest': baseline_weights, 'endpoint_weights_digest': endpoint_weights, 'weights_unchanged': baseline_after_read == baseline_weights and endpoint_after_read == endpoint_weights, 'model_config_digest': config_digest, 'baseline_prefix_digest': baseline_prefix_digest, 'endpoint_prefix_digest': endpoint_prefix_digest, 'source_write_ref': source_ref, 'full_delivery_ref': delivery_ref, 'baseline_write': baseline_write, 'endpoint_write': endpoint_write, 'actual_write_delta': actual_write_delta, 'baseline_full_delivery': baseline_delivery, 'endpoint_full_delivery': endpoint_delivery, 'actual_full_delivery': actual_full_delivery, 'baseline_write_closure_residual': baseline_closure, 'endpoint_write_closure_residual': endpoint_closure, 'native_provenance': native_provenance, 'source_frame': source_frame, 'direction_frame': direction_frame, 'certificate': certificate, 'acquisition_digest': acquisition_digest, 'disposition': certificate['disposition'], 'void_code': certificate['void_code'], 'nonclaims': certificate['nonclaims']}
__all__ = ['PAIR_KINDS', 'model_config_sha256', 'model_weights_sha256', 'token_sequence_sha256', 'acquire_paired_native_direction']
