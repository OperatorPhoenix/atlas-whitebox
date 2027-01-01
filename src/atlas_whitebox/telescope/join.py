"""telescope/join.py — the ADAPTERS that route the native tape into the existing readers (R1, s36).

This is the reason to build R1: all three `sufficiency/` tiers, and the `typed_transport` telescope,
get a native producer for the first time. This module is ROUTING, NOT ARITHMETIC — it does not
re-derive the FM.505 increment sums (they live in `typed_transport.hybrid_controller_fan_path_transport`)
nor the FM.507 cycle residue (it lives in `sufficiency.residue.cycle_residue`). It carries the current
unchanged; the gate proves the wire is a wire (cell 10: the same hidden-state tape reproduces the
planted cycle-residue rank AND closes FM.505).

  * `to_telescope_events`  — the tape as the `events` argument of the FM.505 telescope.
  * `to_sufficiency_tape`  — the Tier-2 join: `(vertices, edges, increments)` via
                             `sufficiency.residue.project_tape`, ready for `cycle_residue` (FM.507).
  * `step_linops`          — the Tier-1 join: the from-weights per-step Jacobians for
                             `sufficiency.axis.axis_sufficiency` (FM.166/FM.196).
  * `state_futures`        — the Tier-0 join: `(ρ, F)` per-state arrays for
                             `sufficiency.fiber.fiber_residual` (FM.242).
  * `h49_score_state_fiber_certificate` — the frozen H49 producer-to-certificate join: exact
                             centered-score fibers plus the declared next-memory future.

THE ONE RULE OF EVIDENCE. Pure array/closure plumbing over an already-constructed native tape. No
model is run here.
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from copy import deepcopy
from typing import Mapping
import numpy as np
IDENTITY_MEMBERS = _wb_from_optional_one('atlas_whitebox.identity.record', 'IDENTITY_MEMBERS', extra='optional')
IDENTITY_SCHEMA_VERSION = _wb_from_optional_one('atlas_whitebox.identity.record', 'IDENTITY_SCHEMA_VERSION', extra='optional')
manifest_digest = _wb_from_optional_one('atlas_whitebox.protocol.manifest', 'manifest_digest', extra='optional')
from ..sufficiency.residue import project_tape
from ..sufficiency.state_fiber import score_state_fiber_certificate
from ..sufficiency.void import Void, is_void
__all__ = ['to_telescope_events', 'to_sufficiency_tape', 'step_linops', 'state_futures', 'h49_score_state_fiber_certificate']
_H49_EVENT_ORDER = ('c11_to_w1', 'second_off', 'c10_to_w0', 'first_off', 'c00_windup', 'second_on', 'c01_to_w0', 'first_on', 'c11_return')
_H49_SCORE_SUPPORT = ('logit_0', 'logit_1')
_H49_NATIVE_BAR = 1e-12

def _required_mapping(root, key, where):
    value = root.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f'{where}.{key} must be a mapping')
    return value

def _required_id(root, key, where):
    value = root.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f'{where}.{key} must be a non-empty identity')
    return value

def _required_ids(root, key, where):
    value = root.get(key)
    if not isinstance(value, (tuple, list)) or not value:
        raise ValueError(f'{where}.{key} must be a non-empty ordered identity sequence')
    values = tuple(value)
    if any((not isinstance(item, str) or not item for item in values)) or len(set(values)) != len(values):
        raise ValueError(f'{where}.{key} must contain unique non-empty identities')
    return values

def _required_fp64_vector(value, *, name, size):
    array = np.asarray(value)
    if array.dtype != np.dtype(np.float64) or array.shape != (size,) or (not np.all(np.isfinite(array))):
        raise ValueError(f'{name} must be a finite fp64 vector with shape ({size},)')
    return np.ascontiguousarray(array)

def _h49_score_state_fiber_inputs(h49_certificate):
    """Normalize the frozen H49 endpoint packet into already-read score/future arrays.

    This private half of the adapter deliberately exposes no model/backend route. A malformed producer packet is
    a caller-contract error and raises before a score quotient is constructed; numerical/binding degeneracies
    after normalization retain the typed refusal behavior of ``sufficiency.state_fiber``.
    """
    if not isinstance(h49_certificate, Mapping):
        raise TypeError('h49_certificate must be the already-produced H49 certificate mapping')
    event_order = tuple(h49_certificate.get('event_order', ()))
    if event_order != _H49_EVENT_ORDER:
        raise ValueError('H49 event_order must match frozen FP-08 exactly')
    if h49_certificate.get('native_event_count') != len(event_order):
        raise ValueError('H49 native_event_count does not match the frozen endpoint population')
    if h49_certificate.get('exact_results') is not True:
        raise ValueError('H49 producer is not an exact planted certificate')
    if h49_certificate.get('evidence_grade') != 'PLANTED_DERIVED_EXACT':
        raise ValueError('H49 evidence grade is not PLANTED_DERIVED_EXACT')
    if h49_certificate.get('natural_model_forwards') != 0:
        raise ValueError('H49 score-fiber join refuses a natural-forward producer')
    if h49_certificate.get('prediction_emitted_before_native') is not True:
        raise ValueError('H49 producer does not certify prediction-before-native ordering')
    producer_residual = float(h49_certificate.get('native_event_residual', np.inf))
    if not np.isfinite(producer_residual) or producer_residual > _H49_NATIVE_BAR:
        raise ValueError('H49 native endpoint residual exceeds the frozen plant floor')
    state_coordinate_ids = _required_ids(h49_certificate, 'state_coordinate_ids', 'h49_certificate')
    source_coordinate_ids = _required_ids(h49_certificate, 'source_coordinate_ids', 'h49_certificate')
    consumer_ids = _required_ids(h49_certificate, 'consumer_ids', 'h49_certificate')
    source_frame_id = _required_id(h49_certificate, 'source_frame_id', 'h49_certificate')
    tap_frame_id = _required_id(h49_certificate, 'tap_frame_id', 'h49_certificate')
    connection = _required_mapping(h49_certificate, 'connection', 'h49_certificate')
    windup_path = _required_mapping(h49_certificate, 'windup_path', 'h49_certificate')
    reads = _required_mapping(h49_certificate, 'native_event_reads', 'h49_certificate')
    path_events = _required_mapping(windup_path, 'events', 'windup_path')
    memory_coordinate_ids = _required_ids(windup_path, 'memory_coordinate_ids', 'windup_path')
    if memory_coordinate_ids != ('bias_accumulator_m',):
        raise ValueError('FP-08 requires the scalar bias_accumulator_m memory coordinate')
    if _required_ids(connection, 'state_coordinate_ids', 'connection') != state_coordinate_ids or _required_ids(connection, 'source_coordinate_ids', 'connection') != source_coordinate_ids or _required_ids(connection, 'consumer_ids', 'connection') != consumer_ids or (_required_id(connection, 'source_frame_id', 'connection') != source_frame_id) or (_required_ids(windup_path, 'state_coordinate_ids', 'windup_path') != state_coordinate_ids) or (_required_ids(windup_path, 'source_coordinate_ids', 'windup_path') != source_coordinate_ids) or (_required_ids(windup_path, 'consumer_ids', 'windup_path') != consumer_ids) or (tuple(windup_path.get('event_order', ())) != event_order):
        raise ValueError('H49 producer identity/order fields do not agree across the endpoint packet')
    normalized_reads = {}
    for event_id in event_order:
        read = reads.get(event_id)
        if not isinstance(read, Mapping):
            raise ValueError(f'native_event_reads[{event_id!r}] must be a mapping')
        if read.get('read_id') != event_id:
            raise ValueError(f'native_event_reads[{event_id!r}] has a mismatched read_id')
        state = _required_fp64_vector(read.get('state'), name=f'native_event_reads[{event_id!r}].state', size=len(state_coordinate_ids))
        chart_id = _required_id(read, 'chart_id', f'native_event_reads[{event_id!r}]')
        native_chart_id = _required_id(read, 'native_chart_id', f'native_event_reads[{event_id!r}]')
        memory = float(read.get('memory', np.nan))
        worst_residual = float(read.get('worst_residual', np.inf))
        if not np.isfinite(memory):
            raise ValueError(f'native_event_reads[{event_id!r}].memory must be finite')
        if not np.isfinite(worst_residual) or worst_residual > _H49_NATIVE_BAR:
            raise ValueError(f'native_event_reads[{event_id!r}] exceeds the native plant floor')
        path_event = path_events.get(event_id)
        if not isinstance(path_event, Mapping):
            raise ValueError(f'windup_path.events[{event_id!r}] must be a mapping')
        path_state = _required_fp64_vector(path_event.get('end_state'), name=f'windup_path.events[{event_id!r}].end_state', size=len(state_coordinate_ids))
        path_memory = _required_fp64_vector(path_event.get('end_memory'), name=f'windup_path.events[{event_id!r}].end_memory', size=len(memory_coordinate_ids))
        if not np.array_equal(state, path_state) or chart_id != path_event.get('end_chart_id') or memory != float(path_memory[0]):
            raise ValueError(f'native_event_reads[{event_id!r}] does not tie its endpoint to windup_path')
        actual = _required_mapping(read, 'actual', f'native_event_reads[{event_id!r}]')
        logits = _required_fp64_vector(actual.get('logits'), name=f'native_event_reads[{event_id!r}].actual.logits', size=len(_H49_SCORE_SUPPORT))
        branch = actual.get('branch')
        if isinstance(branch, bool) or not isinstance(branch, (int, np.integer)):
            raise ValueError(f'native_event_reads[{event_id!r}].actual.branch must be an integer')
        token = actual.get('token')
        if isinstance(token, bool) or not isinstance(token, (int, np.integer)) or int(token) != 0:
            raise ValueError(f'native_event_reads[{event_id!r}] is not the frozen token-0 read')
        active = np.asarray(actual.get('active'))
        if active.dtype != np.dtype(bool) or active.shape != (len(_H49_SCORE_SUPPORT),):
            raise ValueError(f'native_event_reads[{event_id!r}].actual.active must be the native Boolean mask')
        normalized_reads[event_id] = {'state': state, 'chart_id': chart_id, 'native_chart_id': native_chart_id, 'memory': memory, 'logits': logits, 'branch': int(branch), 'active': [bool(value) for value in active], 'token': int(token)}
    current_ids = event_order[:-1]
    next_ids = event_order[1:]
    branches = {normalized_reads[event_id]['branch'] for event_id in current_ids}
    if branches != {1}:
        raise ValueError('FP-08 requires one fixed native windup branch across all current rows')
    raw_scores = np.stack([normalized_reads[event_id]['logits'] for event_id in current_ids])
    centered_scores = np.ascontiguousarray(raw_scores - np.mean(raw_scores, axis=1, keepdims=True, dtype=np.float64))
    future = np.asarray([normalized_reads[event_id]['memory'] for event_id in next_ids], dtype=np.float64)
    state_digests = tuple((manifest_digest({'h49_current_complete_state': {'event_id': event_id, 'state_coordinate_ids': list(state_coordinate_ids), 'state': normalized_reads[event_id]['state'].tolist(), 'declared_chart_id': normalized_reads[event_id]['chart_id'], 'native_chart_id': normalized_reads[event_id]['native_chart_id'], 'memory_coordinate_ids': list(memory_coordinate_ids), 'memory': [normalized_reads[event_id]['memory']], 'native_branch': normalized_reads[event_id]['branch'], 'native_active_mask': normalized_reads[event_id]['active'], 'token': normalized_reads[event_id]['token']}}) for event_id in current_ids))
    processor_identity = {'schema_version': 1, 'operation': 'subtract_support_mean', 'input': 'h49_native_two_logit_row', 'dtype': centered_scores.dtype.str, 'order': 'declared_support', 'support_order': list(_H49_SCORE_SUPPORT)}
    connection_id = _required_id(connection, 'connection_id', 'connection')
    connection_digest = _required_id(connection, 'connection_digest', 'connection')
    state_frame_id = _required_id(connection, 'state_frame_id', 'connection')
    state_metric_id = _required_id(connection, 'state_metric_id', 'connection')
    source_metric_id = _required_id(connection, 'source_metric_id', 'connection')
    decision_consumer_id = _required_id(connection, 'decision_consumer_id', 'connection')
    fan_orientation_id = _required_id(connection, 'fan_orientation_id', 'connection')
    path_id = _required_id(windup_path, 'path_id', 'windup_path')
    path_digest = _required_id(windup_path, 'path_digest', 'windup_path')
    memory_frame_id = _required_id(windup_path, 'memory_frame_id', 'windup_path')
    memory_recurrence_id = _required_id(windup_path, 'memory_recurrence_id', 'windup_path')
    memory_map_id = _required_id(windup_path, 'memory_map_id', 'windup_path')
    memory_digest = _required_id(windup_path, 'memory_digest', 'windup_path')
    if _required_id(windup_path, 'connection_id', 'windup_path') != connection_id or _required_id(windup_path, 'connection_digest', 'windup_path') != connection_digest or _required_id(windup_path, 'decision_consumer_id', 'windup_path') != decision_consumer_id:
        raise ValueError('H49 path identity does not match its declared connection')
    identity_values = {'source': manifest_digest({'source_frame_id': source_frame_id, 'source_coordinate_ids': list(source_coordinate_ids)}), 'frame': manifest_digest({'source_frame_id': source_frame_id, 'tap_frame_id': tap_frame_id, 'state_frame_id': state_frame_id, 'memory_frame_id': memory_frame_id}), 'consumer': manifest_digest({'consumer_ids': list(consumer_ids), 'decision_consumer_id': decision_consumer_id, 'score_support': list(_H49_SCORE_SUPPORT), 'fan_orientation_id': fan_orientation_id}), 'committee': {'NA': 'h49_finite_plant_declares_no_committee'}, 'branch': manifest_digest({'native_branch': next(iter(branches))}), 'metric': manifest_digest({'state_metric_id': state_metric_id, 'source_metric_id': source_metric_id, 'future_metric': 'uniform_population_variance', 'future_coordinate_ids': list(memory_coordinate_ids)}), 'artifact': manifest_digest({'connection_id': connection_id, 'connection_digest': connection_digest, 'path_id': path_id, 'path_digest': path_digest, 'memory_digest': memory_digest, 'memory_recurrence_id': memory_recurrence_id, 'memory_map_id': memory_map_id, 'producer_disposition': h49_certificate.get('canonical_disposition')}), 'reference': {'NA': 'h49_finite_plant_declares_no_reference_object'}, 'policy': manifest_digest({'event_order': list(event_order), 'current_event_ids': list(current_ids), 'next_event_ids': list(next_ids), 'successor': 'consecutive_endpoint_no_wraparound', 'population_weights': 'uniform', 'future_coordinate_ids': list(memory_coordinate_ids), 'processor_identity': processor_identity})}
    identity_binding = {member: identity_values[member] for member in IDENTITY_MEMBERS}
    n = len(current_ids)
    return {'centered_scores': centered_scores, 'future': future, 'state_digests': state_digests, 'support_orders': tuple((_H49_SCORE_SUPPORT for _ in range(n))), 'processor_identities': tuple((deepcopy(processor_identity) for _ in range(n))), 'identity_bindings': tuple((deepcopy(identity_binding) for _ in range(n))), 'identity_schema_versions': (IDENTITY_SCHEMA_VERSION,) * n}

def to_telescope_events(tape):
    """The tape as the ordered `events` list `typed_transport.hybrid_controller_fan_path_transport`
    consumes (R1_PLAN §4). A SEGMENT becomes `{event_id, event_type="segment", chart_id, start_state,
    end_state, memory_delta}`; a TRANSITION becomes `{event_id, event_type="transition", interface_id,
    from_chart_id, to_chart_id, state, memory_delta}`. Routing, not arithmetic: the FM.505 increment
    sums and the geometric/memory/augmented residuals are the telescope's, unchanged.

    A voided tape raises (a caller must not route a degenerate tape into the telescope); memory_delta
    is included only when the tape declares memory coordinates (the telescope rejects a memory_delta
    without declared coordinates and vice-versa)."""
    if tape.void is not None:
        raise ValueError(f'to_telescope_events: refusing to route a voided tape ({tape.void!r})')
    has_memory = len(tape.memory_coordinate_ids) > 0
    events = []
    for e in tape.events:
        if e.event_type == 'segment':
            rec = dict(event_id=e.event_id, event_type='segment', chart_id=e.chart_id, start_state=np.asarray(e.start_state, np.float64), end_state=np.asarray(e.end_state, np.float64))
        else:
            rec = dict(event_id=e.event_id, event_type='transition', interface_id=e.interface_id, from_chart_id=e.from_chart, to_chart_id=e.to_chart, state=np.asarray(e.state, np.float64))
        if has_memory:
            rec['memory_delta'] = np.asarray(e.memory_delta, np.float64)
        events.append(rec)
    return events

def to_sufficiency_tape(tape, project, increment):
    """The Tier-2 join (R1_PLAN §5): emit `(vertices, edges, increments)` for
    `sufficiency.residue.cycle_residue` via `sufficiency.residue.project_tape`.

    `project(event, end)` : `end ∈ {"start","end"} → a HASHABLE projected vertex id`. THIS IS THE
                            CALLER'S DECLARATION — precisely the candidate sufficient coordinate whose
                            sufficiency is under test (e.g. `(controller_state, chart_id)` for a
                            rollout; a rank/regime label for training). Then a NONZERO `R_C` from
                            `cycle_residue` PROVES that coordinate is not a sufficient Markov state
                            (FM.507), and `rank R_C` lower-bounds the omitted causal-state dimension.
    `increment(event)`    : the edge's memory/state increment η_e, an (M,) array.

    An EMPTY tape (`VOID(empty_tape)`) or a voided tape returns `([], [], zeros((0,0)))`, which
    `cycle_residue` types as `VOID(empty_tape)` — never a false `R_C = 0`. A discontinuous PROJECTED
    tape is a typed rejection from `project_tape` (a caller error, not a finding)."""
    if tape.void is not None:
        return ([], [], np.zeros((0, 0), np.float64))
    return project_tape(tape.events, project, increment)

def step_linops(tape):
    """The Tier-1 join (R1_PLAN §5): the ordered from-weights per-step Jacobians (`chains.LinOp`) for
    `sufficiency.axis.axis_sufficiency` — each the exact forward/reverse derivative of ONE
    from-weights step function (a genuine adjoint pair, no hook). Events whose tape was built without
    a `step_fn` carry `step_linop is None`; those are skipped, and a tape with NO attached operators
    returns `VOID(zero_norm_axis)` reason-tagged rather than an empty list masquerading as a read."""
    if tape.void is not None:
        return tape.void
    ops = [e.step_linop for e in tape.events if e.step_linop is not None]
    if not ops:
        return Void('zero_norm_axis', {'note': 'no step_fn was supplied to build_tape; no per-step Jacobian to read', 'n_events': len(tape.events)})
    return ops

def state_futures(tape, future_of, *, project=None):
    """The Tier-0 join (R1_PLAN §5): `(ρ, F)` per-state arrays for
    `sufficiency.fiber.fiber_residual` — is the per-step projected coordinate `ρ` sufficient for the
    higher-grain future `F` on the observed trajectory (FM.242)?

    Emits one row per ordered tape VERTEX (each event's start_state, plus the final event's
    end_state), so the population is the states actually visited. `future_of(state) -> F` is the
    higher-grain quantity (a CALLER DECLARATION). `project(state) -> ρ` defaults to the raw state (the
    candidate coordinate); pass a coarser projection to test a lower-grain coordinate. Returns
    `(rho, future)` arrays; an empty/voided tape propagates its `Void`."""
    if tape.void is not None:
        return tape.void
    if project is None:

        def project(s):
            return np.asarray(s, np.float64).ravel()
    states = [e.start_state for e in tape.events] + [tape.events[-1].end_state]
    rho = np.array([np.asarray(project(s), np.float64).ravel() for s in states], np.float64)
    fut = np.array([np.asarray(future_of(s), np.float64).ravel() for s in states], np.float64)
    if rho.shape[0] == 0:
        return Void('empty_input', {'note': 'empty tape'})
    return (rho, fut)

def h49_score_state_fiber_certificate(h49_certificate):
    """Join the already-produced H49 endpoint packet to the score/future-fiber certificate.

    FP-08 freezes the population as the first eight consecutive endpoints of the nine-event windup
    path, the exact score processor as fp64 support-mean subtraction over ``(logit_0, logit_1)``,
    and the future as the next endpoint's scalar ``bias_accumulator_m``. This adapter binds those
    rows to the complete plant state and all nine FM.767 identities, then delegates the exact
    quotient and law-of-total-variance decomposition to :func:`score_state_fiber_certificate`.

    The sole argument is an already-returned certificate mapping. There is intentionally no model,
    backend, forward, hook, tolerance, or caller-supplied transition route. A nonzero within-fiber
    residual is evidence only on this declared finite H49 population; natural state sufficiency
    remains OPEN_AUTHORITY.
    """
    inputs = _h49_score_state_fiber_inputs(h49_certificate)
    return score_state_fiber_certificate(inputs['centered_scores'], inputs['future'], state_digests=inputs['state_digests'], support_orders=inputs['support_orders'], processor_identities=inputs['processor_identities'], identity_bindings=inputs['identity_bindings'], identity_schema_versions=inputs['identity_schema_versions'])
