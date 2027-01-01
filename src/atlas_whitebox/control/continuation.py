"""control/continuation.py — the INTERVENTION-CONTINUATION record type + its linter (protocol
machinery, NOT a scientific reader).

Binds one edited-rollout continuation to its base event per the adopted STATE_EVENT_SCHEMA
"Intervention-conditioned records" block (atlas-whitebox/STATE_EVENT_SCHEMA.md): the base event
and the post-edit event are DIFFERENT objects. A continuation record carries the intervention
(mode, edit revision/dose, base event id, decoder-policy status) and the post-edit continuation
(rollout fate category, re-decision event ids, the RE-DERIVED post-edit deciding-set id, and an
optional alternative-reference id). It is validated with the same `protocol.ProtocolIssue` /
`ValidationReport` machinery as the rest of the drawer.

The linter REJECTS (the three schema hazards this record exists to catch):
  1. OVERWRITING A BASE ROW      — `event_id == base_event_id`, or `event_id` collides with a known
                                   base event id: the post-edit event must have its OWN id.
  2. A MISSING decoder_policy    — the schema requires the decoder policy declared explicitly (a
                                   decoder-mask control cannot be silently joined as a weight edit).
  3. AN INHERITED DECIDING SET   — a post-edit deciding set marked `re_derived: false` (inherited
                                   from the natural-state roster) is refused; the post-edit deciding
                                   set/prior share/guards are re-read at their OWN event ids.

This validates record INTEGRITY only; it establishes no scientific claim (that remains the native
reader + its residual certificate).
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import math
from typing import Any, Iterable, Mapping
ProtocolIssue = _wb_from_optional_one('atlas_whitebox.protocol.schema', 'ProtocolIssue', extra='optional')
SCHEMA_VERSION = _wb_from_optional_one('atlas_whitebox.protocol.schema', 'SCHEMA_VERSION', extra='optional')
ValidationReport = _wb_from_optional_one('atlas_whitebox.protocol.schema', 'ValidationReport', extra='optional')
MODES = frozenset({'native_weight_edit', 'decoder_mask', 'functional_rederivation'})
DECODER_POLICIES = frozenset({'unchanged', 'masked', 'clamped', 'resampled'})
FATES = frozenset({'re-locked', 'escaped', 'absorbed', 'freeze-static', 'cyclic-orbit', 'diverged', 'unresolved'})
CONTINUATION_RECORD_SCHEMA: dict[str, Any] = {'$schema': 'https://json-schema.org/draft/2020-12/schema', '$id': 'https://atlas.tools/schema/continuation-record-v1.json', 'type': 'object', 'required': ['schema_version', 'event_id', 'intervention', 'continuation'], 'properties': {'schema_version': {'const': SCHEMA_VERSION}, 'event_id': {'type': 'string', 'minLength': 1}, 'intervention': {'type': 'object', 'required': ['mode', 'edit_revision', 'dose', 'base_event_id', 'decoder_policy'], 'properties': {'mode': {'enum': sorted(MODES)}, 'edit_revision': {'type': 'string', 'minLength': 1}, 'dose': {'type': 'number'}, 'base_event_id': {'type': 'string', 'minLength': 1}, 'decoder_policy': {'enum': sorted(DECODER_POLICIES)}}}, 'continuation': {'type': 'object', 'required': ['fate', 'redecision_event_ids', 'deciding_set_id', 'deciding_set_re_derived'], 'properties': {'fate': {'type': 'string', 'minLength': 1}, 'redecision_event_ids': {'type': 'array'}, 'deciding_set_id': {'type': 'string', 'minLength': 1}, 'deciding_set_re_derived': {'type': 'boolean'}, 'alternative_reference_id': {'type': ['string', 'null']}}}}}

def _issue(issues: list[ProtocolIssue], code: str, path: str, message: str) -> None:
    issues.append(ProtocolIssue(code=code, path=path, message=message))

def _nonempty_string(root: Mapping[str, Any], key: str, issues: list[ProtocolIssue], path: str) -> str | None:
    value = root.get(key)
    here = f'{path}.{key}' if path else key
    if not isinstance(value, str) or not value.strip():
        _issue(issues, 'required_string', here, 'must be a non-empty string')
        return None
    if value.startswith('REPLACE'):
        _issue(issues, 'template_placeholder', here, 'replace template placeholders before linting')
    return value

def continuation_record_template() -> dict[str, Any]:
    """A fill-in continuation record; lint it after replacing every ``REPLACE`` value."""
    return {'schema_version': SCHEMA_VERSION, 'event_id': 'REPLACE post-edit event id (must differ from base_event_id)', 'intervention': {'mode': 'native_weight_edit', 'edit_revision': 'REPLACE edit revision', 'dose': 0.0, 'base_event_id': 'REPLACE base event id', 'decoder_policy': 'unchanged'}, 'continuation': {'fate': 'REPLACE rollout fate category', 'redecision_event_ids': ['REPLACE re-decision event id'], 'deciding_set_id': 'REPLACE re-derived post-edit deciding-set id', 'deciding_set_re_derived': True, 'alternative_reference_id': None}}

def lint_continuation_record(record: Mapping[str, Any], *, base_event_ids: Iterable[str] | None=None) -> ValidationReport:
    """Validate one intervention-continuation record against the STATE_EVENT_SCHEMA contract.

    base_event_ids : optional known base event ids — the post-edit `event_id` must not collide with
                     any of them (nor with its own `base_event_id`): overwriting a base row is refused.
    Returns a `ValidationReport` (`.ok` False iff any error). The three named hazards emit
    `continuation_overwrites_base`, `missing_decoder_policy`, and `inherited_deciding_set_post_edit`.
    """
    issues: list[ProtocolIssue] = []
    if not isinstance(record, Mapping):
        return ValidationReport((ProtocolIssue('root_mapping', '$', 'continuation record must be an object'),))
    if record.get('schema_version') != SCHEMA_VERSION:
        _issue(issues, 'schema_version', 'schema_version', f'must equal {SCHEMA_VERSION}')
    event_id = _nonempty_string(record, 'event_id', issues, '')
    known_base = set(base_event_ids or ())
    intervention = record.get('intervention')
    base_event_id = None
    if not isinstance(intervention, Mapping):
        _issue(issues, 'required_mapping', 'intervention', 'must be an object')
    else:
        mode = _nonempty_string(intervention, 'mode', issues, 'intervention')
        if mode is not None and mode not in MODES:
            _issue(issues, 'unknown_intervention_mode', 'intervention.mode', f'must be one of {sorted(MODES)}')
        _nonempty_string(intervention, 'edit_revision', issues, 'intervention')
        dose = intervention.get('dose')
        if isinstance(dose, bool) or not isinstance(dose, (int, float)) or (not math.isfinite(dose)):
            _issue(issues, 'required_finite_number', 'intervention.dose', 'must be a finite number')
        base_event_id = _nonempty_string(intervention, 'base_event_id', issues, 'intervention')
        decoder_policy = intervention.get('decoder_policy')
        if not isinstance(decoder_policy, str) or not decoder_policy.strip():
            _issue(issues, 'missing_decoder_policy', 'intervention.decoder_policy', 'the decoder policy must be declared (a decoder-mask control cannot be joined as a weight edit)')
        elif decoder_policy not in DECODER_POLICIES:
            _issue(issues, 'unknown_decoder_policy', 'intervention.decoder_policy', f'must be one of {sorted(DECODER_POLICIES)}')
        elif decoder_policy != 'unchanged' and mode == 'native_weight_edit':
            _issue(issues, 'decoder_policy_join_hazard', 'intervention.decoder_policy', "a non-'unchanged' decoder policy must use mode 'decoder_mask', not 'native_weight_edit'")
    if event_id is not None:
        if base_event_id is not None and event_id == base_event_id:
            _issue(issues, 'continuation_overwrites_base', 'event_id', 'the post-edit event_id must differ from its base_event_id (base and post-edit are different objects)')
        elif event_id in known_base:
            _issue(issues, 'continuation_overwrites_base', 'event_id', 'the post-edit event_id collides with a known base event id (would overwrite a base row)')
    continuation = record.get('continuation')
    if not isinstance(continuation, Mapping):
        _issue(issues, 'required_mapping', 'continuation', 'must be an object')
    else:
        fate = _nonempty_string(continuation, 'fate', issues, 'continuation')
        if fate is not None and fate not in FATES:
            _issue(issues, 'unknown_fate', 'continuation.fate', f'must be one of {sorted(FATES)}')
        rd = continuation.get('redecision_event_ids')
        if not isinstance(rd, list) or any((not isinstance(x, str) or not x.strip() for x in rd)):
            _issue(issues, 'required_string_list', 'continuation.redecision_event_ids', 'must be a list of non-empty re-decision event ids')
        _nonempty_string(continuation, 'deciding_set_id', issues, 'continuation')
        re_derived = continuation.get('deciding_set_re_derived')
        if not isinstance(re_derived, bool):
            _issue(issues, 'required_boolean', 'continuation.deciding_set_re_derived', 'must be true or false')
        elif re_derived is False:
            _issue(issues, 'inherited_deciding_set_post_edit', 'continuation.deciding_set_re_derived', 'the post-edit deciding set must be re-derived at its own event id, never inherited from the natural-state roster')
        alt = continuation.get('alternative_reference_id')
        if alt is not None and (not isinstance(alt, str) or not alt.strip()):
            _issue(issues, 'required_string', 'continuation.alternative_reference_id', 'must be a non-empty string or null')
    return ValidationReport(tuple(issues))
