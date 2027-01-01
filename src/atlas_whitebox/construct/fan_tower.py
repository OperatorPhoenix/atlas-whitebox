"""The planted 2x2x2 causal fan tower (C104 establishment substrate).

This is the smallest from-weights model that carries a source-coordinate fan, a typed interface
fan, a decision fan, an explicit nonlinear gate term, a branch-conditioned trajectory fan, the
paired evaluator/truth response extension, and a physically generated stateful selected response.
The controller-state continuation also transports the selected source movement into the fixed
decision fan and keeps C100's sufficient box distinct from the reachable decision hyperplane.
Its multidimensional successor pulls every consumer surface through a two-coordinate controller and
connects the adjacent ReLU charts with explicit fine and Jacobian transition fans.
The hybrid-loop successor opens both clutch walls, transports the complete fan around all four
activity charts, and distinguishes flat geometric closure from an explicit memory-fiber residue.
Every weight, optimizer recurrence, and expected coarsening is planted;
no fitted quantity or live-forward hook is used. The same two-dimensional cell is natively
recomputed after each declared weight edit.

The frozen core is

    x = E @ one_hot(token)
    p = B @ x
    h = relu(p)
    logits = U @ h + beta

with two tokens, two source coordinates, two typed hidden units, and two logits.  The local cell fan
F[tau,i] = c[tau] * B[tau,i] * x[i] coarsens both by type (row sum) and by source (column sum), then
the planted beta-prior completes the decision margin.  C104's q/m read is delegated to the gated
typed_transport reader; C100 conditioning is delegated to fixed_fan_robustness.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import numpy as np
from ..control.cancellation import fixed_fan_robustness
from ..typed_transport.consumed import source_conditioned_type_delivery
from ..typed_transport.response import affine_controller_surface_pullback, evaluator_channel_response_fan, evaluator_bank_coverage, hybrid_controller_fan_path_transport, linear_proxy_certificate, paired_consumer_fan, piecewise_controller_fan_connection, response_operator_certificate, source_to_decision_fan_transport, stateful_momentum_response
TYPE_CODES = np.array([0, 1], np.int64)
TYPE_NAMES = ('type_0', 'type_1')
TOKEN_NAMES = ('A', 'B')
SOURCE_LABELS = ('neuron_write', 'head_write')
MARGIN_DIRECTION = np.array([1.0, -1.0], np.float64)
REDIRECT_SOURCE = np.array([2.0, 1.5], np.float64)
GATE_CROSS_SOURCE = np.array([3.0, 1.0], np.float64)
TRAJECTORY_B_SHIFT = np.array([0.1, 0.0], np.float64)
RESPONSE_CONSUMER_IDS = ('evaluator', 'truth')
STATEFUL_CONSUMER_IDS = ('deployed_evaluator', 'independent_truth', 'decision_margin')
DECISION_FAN_ROW_IDS = ('type_0:neuron_write', 'type_0:head_write', 'type_1:neuron_write', 'type_1:head_write', 'decision_prior')
DECISION_FAN_ID = 'fan_tower_A_cell_plus_prior_v1'
DECISION_TRANSPORT_ID = 'fan_tower_A_fixed_chart_source_transport_v1'
DECISION_CHART_ID = 'fan_tower_A_both_relu_active_v1'
DECISION_CONSUMER_ID = 'logit_0_minus_logit_1'
DECISION_ORIENTATION_ID = 'positive_logit_0_minus_logit_1'
SOURCE_METRIC_ID = 'fan_tower_source_euclidean_v1'

def _frame_digest(basis, labels=SOURCE_LABELS):
    basis = np.ascontiguousarray(np.asarray(basis, np.float64))
    h = hashlib.sha256(b'atlas-fan-tower-source-frame-v1\x00')
    h.update(str(tuple(basis.shape)).encode('ascii'))
    h.update(basis.tobytes())
    h.update('\x00'.join(labels).encode('utf-8'))
    return h.hexdigest()

def _tap_frame_digest(bridge, labels=TYPE_NAMES):
    bridge = np.ascontiguousarray(np.asarray(bridge, np.float64))
    h = hashlib.sha256(b'atlas-fan-tower-tap-frame-v1\x00')
    h.update(str(tuple(bridge.shape)).encode('ascii'))
    h.update(bridge.tobytes())
    h.update('\x00'.join(labels).encode('utf-8'))
    return h.hexdigest()

@dataclass(frozen=True)
class FanTowerPlant:
    """Frozen arrays for the planted fan tower.  Arrays are copied on every edit."""
    E: np.ndarray
    B: np.ndarray
    U: np.ndarray
    beta: np.ndarray
    source_basis: np.ndarray
    trajectory_alpha: float = 0.5

    @property
    def source_frame_id(self):
        return _frame_digest(self.source_basis)

def build_fan_tower():
    """Return the exact frozen 2x2x2 plant from the design ledger."""
    return FanTowerPlant(E=np.array([[1.0, 2.0], [2.0, 8.0 / 5.0]], np.float64), B=np.array([[1.0, 0.0], [-1.0, 2.0]], np.float64), U=0.5 * np.array([[1.0, 1.0], [-1.0, -1.0]], np.float64), beta=np.array([-7.0 / 4.0, 7.0 / 4.0], np.float64), source_basis=np.eye(2, dtype=np.float64), trajectory_alpha=0.5)

def with_embeddings(plant, E):
    """Return a natively recomputable plant with only the source/embedding weights changed."""
    E = np.asarray(E, np.float64)
    if E.shape != (2, 2) or not np.all(np.isfinite(E)):
        raise ValueError(f'fan tower E must be finite [2,2], got {E.shape}')
    return FanTowerPlant(E=E.copy(), B=plant.B.copy(), U=plant.U.copy(), beta=plant.beta.copy(), source_basis=plant.source_basis.copy(), trajectory_alpha=float(plant.trajectory_alpha))

def forward_source(plant, x):
    """The entire tiny forward recomputed from the declared arrays."""
    x = np.asarray(x, np.float64)
    if x.shape != (2,) or not np.all(np.isfinite(x)):
        raise ValueError(f'fan tower source must be finite [2], got {x.shape}')
    pre = plant.B @ x
    hidden = np.maximum(pre, 0.0)
    logits = plant.U @ hidden + plant.beta
    margin = float(MARGIN_DIRECTION @ logits)
    branch = 0 if margin > 0.0 else 1 if margin < 0.0 else -1
    active = pre > 0.0
    consumer = MARGIN_DIRECTION @ plant.U * active.astype(np.float64)
    return dict(x=x.copy(), pre=pre, hidden=hidden, logits=logits, margin=margin, branch=int(branch), active=active, consumer=consumer)

def forward_token(plant, token):
    """Recompute one token state from the source weights onward."""
    token = int(token)
    if token not in (0, 1):
        raise ValueError(f'fan tower token must be 0 or 1, got {token}')
    out = forward_source(plant, plant.E[:, token])
    out['token'] = token
    out['token_name'] = TOKEN_NAMES[token]
    return out

def _oriented_robustness(contribs, margin):
    margin = float(margin)
    orientation = 1 if margin > 0.0 else -1 if margin < 0.0 else 0
    if orientation == 0:
        return None
    return fixed_fan_robustness(orientation * np.asarray(contribs, np.float64), abs(margin))

def local_tower_certificate(plant, x):
    """Close the cell/source/type/C104/decision fans at one source state."""
    fwd = forward_source(plant, x)
    c = fwd['consumer']
    cell_fan = c[:, None] * plant.B * fwd['x'][None, :]
    type_fan = cell_fan.sum(axis=1)
    source_fan = cell_fan.sum(axis=0)
    learned_margin = float(cell_fan.sum())
    prior = float(MARGIN_DIRECTION @ plant.beta)
    type_decision_fan = np.concatenate([type_fan, np.array([prior])])
    source_decision_fan = np.concatenate([source_fan, np.array([prior])])
    cell_decision_fan = np.concatenate([cell_fan.reshape(-1), np.array([prior])])
    Ub, svb, Vtb = np.linalg.svd(plant.B, full_matrices=False)
    c104 = source_conditioned_type_delivery(Ub, svb, Vtb, c, TYPE_CODES, 2, fwd['x'], source_frame_id=plant.source_frame_id, x_frame_id=plant.source_frame_id)
    component_writes = np.stack([plant.source_basis[:, i] * fwd['x'][i] for i in range(fwd['x'].size)])
    reconstructed_source = component_writes.sum(axis=0)
    physical_source = plant.source_basis @ fwd['x']
    source_reconstruction_residual = float(np.max(np.abs(physical_source - reconstructed_source)))
    return dict(forward=fwd, cell_fan=cell_fan, type_fan=type_fan, source_fan=source_fan, learned_margin=learned_margin, prior=prior, type_decision_fan=type_decision_fan, source_decision_fan=source_decision_fan, cell_decision_fan=cell_decision_fan, row_recovery_residual=float(np.max(np.abs(cell_fan.sum(axis=1) - type_fan))), column_recovery_residual=float(np.max(np.abs(cell_fan.sum(axis=0) - source_fan))), learned_recovery_residual=abs(learned_margin - float(type_fan.sum())), type_decision_recovery_residual=abs(float(type_decision_fan.sum()) - fwd['margin']), source_decision_recovery_residual=abs(float(source_decision_fan.sum()) - fwd['margin']), cell_decision_recovery_residual=abs(float(cell_decision_fan.sum()) - fwd['margin']), c104_type_recovery_residual=float(np.max(np.abs(c104['m_tau'] - type_fan))), source_block_labels=SOURCE_LABELS, source_block_slices=((0, 1), (1, 2)), source_component_writes=component_writes, reconstructed_source=reconstructed_source, physical_source=physical_source, source_reconstruction_residual=source_reconstruction_residual, c104=c104, type_robustness=_oriented_robustness(type_decision_fan, fwd['margin']), source_robustness=_oriented_robustness(source_decision_fan, fwd['margin']), cell_robustness=_oriented_robustness(cell_decision_fan, fwd['margin']))

def _edit_embedding_column(plant, token, new_source):
    E = plant.E.copy()
    E[:, int(token)] = np.asarray(new_source, np.float64)
    return with_embeddings(plant, E)

def same_chart_edit_certificate(plant=None):
    """Predict the A->B redirect before the native edited re-forward."""
    plant = build_fan_tower() if plant is None else plant
    base = forward_token(plant, 0)
    delta_x = REDIRECT_SOURCE - base['x']
    delta_pre = plant.B @ delta_x
    delta_cell_fan = base['consumer'][:, None] * plant.B * delta_x[None, :]
    delta_type_fan = delta_cell_fan.sum(axis=1)
    predicted_delta_logits = plant.U @ (base['active'].astype(np.float64) * delta_pre)
    predicted_delta_margin = float(MARGIN_DIRECTION @ predicted_delta_logits)
    predicted_margin = base['margin'] + predicted_delta_margin
    edited = _edit_embedding_column(plant, 0, REDIRECT_SOURCE)
    actual = forward_token(edited, 0)
    actual_delta_logits = actual['logits'] - base['logits']
    actual_delta_margin = actual['margin'] - base['margin']
    return dict(base=base, actual=actual, edited=edited, delta_x=delta_x, delta_pre=delta_pre, delta_cell_fan=delta_cell_fan, delta_type_fan=delta_type_fan, predicted_delta_logits=predicted_delta_logits, predicted_delta_margin=predicted_delta_margin, predicted_margin=predicted_margin, actual_delta_logits=actual_delta_logits, actual_delta_margin=actual_delta_margin, prediction_residual=abs(predicted_delta_margin - actual_delta_margin), logit_prediction_residual=float(np.max(np.abs(predicted_delta_logits - actual_delta_logits))), fan_recovery_residual=abs(float(delta_type_fan.sum()) - predicted_delta_margin), same_chart=bool(np.array_equal(base['active'], actual['active'])), branch_flipped=bool(base['branch'] == 0 and actual['branch'] == 1))

def gate_crossing_edit_certificate(plant=None):
    """Close a finite edit as fixed-chart delivery plus an explicit ReLU gate-switch fan."""
    plant = build_fan_tower() if plant is None else plant
    base = forward_token(plant, 0)
    delta_x = GATE_CROSS_SOURCE - base['x']
    delta_pre = plant.B @ delta_x
    local_hidden_delta = base['active'].astype(np.float64) * delta_pre
    local_logits_delta = plant.U @ local_hidden_delta
    local_margin_delta = float(MARGIN_DIRECTION @ local_logits_delta)
    edited = _edit_embedding_column(plant, 0, GATE_CROSS_SOURCE)
    actual = forward_token(edited, 0)
    nonlinear_hidden_delta = actual['hidden'] - base['hidden']
    gate_hidden_fan = nonlinear_hidden_delta - local_hidden_delta
    gate_logits_fan = plant.U @ gate_hidden_fan
    gate_margin_fan = float(MARGIN_DIRECTION @ gate_logits_fan)
    predicted_native_delta = local_margin_delta + gate_margin_fan
    actual_native_delta = actual['margin'] - base['margin']
    return dict(base=base, actual=actual, edited=edited, delta_x=delta_x, delta_pre=delta_pre, local_hidden_delta=local_hidden_delta, local_logits_delta=local_logits_delta, local_margin_delta=local_margin_delta, gate_hidden_fan=gate_hidden_fan, gate_logits_fan=gate_logits_fan, gate_margin_fan=gate_margin_fan, predicted_native_delta=predicted_native_delta, actual_native_delta=actual_native_delta, closure_residual=abs(predicted_native_delta - actual_native_delta), crossed_gate=bool(not np.array_equal(base['active'], actual['active'])), branch_flipped=bool(base['branch'] == 0 and actual['branch'] == 1))

def source_frame_gauge_certificate(plant=None):
    """Gauge covariance plus the independent wrong-frame physical reconstruction bar."""
    plant = build_fan_tower() if plant is None else plant
    base = local_tower_certificate(plant, plant.E[:, 0])['c104']
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    O = inv_sqrt2 * np.array([[1.0, -1.0], [1.0, 1.0]], np.float64)
    basis_rot = plant.source_basis @ O
    B_rot = plant.B @ O
    x = plant.E[:, 0]
    x_rot = O.T @ x
    frame_rot = _frame_digest(basis_rot)
    Uq, sq, Vtq = np.linalg.svd(B_rot, full_matrices=False)
    rotated = source_conditioned_type_delivery(Uq, sq, Vtq, np.ones(2), TYPE_CODES, 2, x_rot, source_frame_id=frame_rot, x_frame_id=frame_rot)
    wrong_algebra = source_conditioned_type_delivery(Uq, sq, Vtq, np.ones(2), TYPE_CODES, 2, x, source_frame_id=frame_rot, x_frame_id=frame_rot)
    physical = plant.source_basis @ x
    physical_rot = basis_rot @ x_rot
    physical_wrong = basis_rot @ x
    mismatch_raised = False
    try:
        source_conditioned_type_delivery(Uq, sq, Vtq, np.ones(2), TYPE_CODES, 2, x_rot, source_frame_id=frame_rot, x_frame_id=plant.source_frame_id)
    except ValueError:
        mismatch_raised = True
    return dict(O=O, base=base, rotated=rotated, wrong_algebra=wrong_algebra, A_residual=float(np.max(np.abs(rotated['A'] - base['A']))), R_residual=float(np.max(np.abs(rotated['R'] - base['R']))), q_residual=float(np.max(np.abs(rotated['q'] - base['q']))), m_residual=float(np.max(np.abs(rotated['m_tau'] - base['m_tau']))), physical_reconstruction_residual=float(np.max(np.abs(physical_rot - physical))), wrong_physical_residual=float(np.max(np.abs(physical_wrong - physical))), wrong_algebra_still_closes=bool(wrong_algebra['delivery_recovery_residual'] <= 1e-12 and wrong_algebra['augmented_psd_residual'] <= 1e-12), frame_id_mismatch_raised=mismatch_raised)

def _read_declared_bridge(B, c, x, frame_id):
    """Route a directly planted bridge through the public C104 array contract."""
    B = np.asarray(B, np.float64)
    U, sv, Vt = np.linalg.svd(B, full_matrices=False)
    codes = np.arange(B.shape[0], dtype=np.int64)
    return source_conditioned_type_delivery(U, sv, Vt, np.asarray(c, np.float64), codes, B.shape[0], np.asarray(x, np.float64), source_frame_id=frame_id, x_frame_id=frame_id)

def source_discriminator_certificate(plant=None):
    """Plant the C104 alternatives that the core A/B pair alone cannot discriminate.

    The A/B states supply same interaction grammar / different selector.  Two three-coordinate
    bridges then hold q fixed while changing R.  A third bridge plants a non-zero direction outside
    the retained row space, zero source VOID, and rank-deficient type support.
    """
    plant = build_fan_tower() if plant is None else plant
    c = np.ones(2, np.float64)
    U0, s0, Vt0 = np.linalg.svd(plant.B, full_matrices=False)
    selector_A = source_conditioned_type_delivery(U0, s0, Vt0, c, TYPE_CODES, 2, plant.E[:, 0], source_frame_id=plant.source_frame_id, x_frame_id=plant.source_frame_id)
    selector_B = source_conditioned_type_delivery(U0, s0, Vt0, c, TYPE_CODES, 2, plant.E[:, 1], source_frame_id=plant.source_frame_id, x_frame_id=plant.source_frame_id)
    root3 = np.eye(3, dtype=np.float64)
    frame3 = _frame_digest(root3, labels=('source_0', 'source_1', 'source_2'))
    root3_x = np.array([1.0, 0.0, 0.0], np.float64)
    a = np.sqrt(3.0) / 2.0
    grammar_1 = _read_declared_bridge(np.array([[0.5, a, 0.0], [0.5, 0.0, a]], np.float64), c, root3_x, frame3)
    grammar_2 = _read_declared_bridge(np.array([[0.5, a, 0.0], [0.5, -a, 0.0]], np.float64), c, root3_x, frame3)
    axis_bridge = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], np.float64)
    orthogonal = _read_declared_bridge(axis_bridge, c, np.array([0.0, 0.0, 1.0], np.float64), frame3)
    zero_source = _read_declared_bridge(axis_bridge, c, np.zeros(3, np.float64), frame3)
    rank_deficient = _read_declared_bridge(axis_bridge, np.array([1.0, 0.0], np.float64), root3_x, frame3)
    return dict(selector_A=selector_A, selector_B=selector_B, same_R_residual=float(np.max(np.abs(selector_A['R'] - selector_B['R']))), selector_q_separation=float(np.linalg.norm(selector_A['q'] - selector_B['q'])), grammar_1=grammar_1, grammar_2=grammar_2, same_q_residual=float(np.max(np.abs(grammar_1['q'] - grammar_2['q']))), grammar_R_separation=float(np.linalg.norm(grammar_1['R'] - grammar_2['R'])), orthogonal=orthogonal, zero_source=zero_source, rank_deficient=rank_deficient)

def _trajectory_between_plants(plant, edited, horizon=4):
    """Close C101's hybrid source-state split for one fully specified edited plant."""
    if int(horizon) < 1:
        raise ValueError('fan tower trajectory horizon must be >= 1')
    alpha = float(plant.trajectory_alpha)
    z = plant.E[:, 0].copy()
    zp = edited.E[:, 0].copy()
    initial_difference = zp - z
    records = []
    worst = 0.0
    for t in range(int(horizon)):
        fb = forward_source(plant, z)
        fe = forward_source(edited, zp)
        b, bp = (int(fb['branch']), int(fe['branch']))
        next_z = alpha * z + (1.0 - alpha) * plant.E[:, b]
        next_zp = alpha * zp + (1.0 - alpha) * edited.E[:, bp]
        persistent = (1.0 - alpha) * (edited.E[:, bp] - plant.E[:, bp])
        branch = (1.0 - alpha) * (plant.E[:, bp] - plant.E[:, b])
        propagation = alpha * (zp - z)
        direct_edit = persistent + branch
        term_sum = direct_edit + propagation
        actual_difference = next_zp - next_z
        residual = float(np.max(np.abs(term_sum - actual_difference)))
        worst = max(worst, residual)
        records.append(dict(step=t, base_branch=b, edited_branch=bp, base_state=z.copy(), edited_state=zp.copy(), next_base_state=next_z.copy(), next_edited_state=next_zp.copy(), persistent_edit_term=persistent, branch_term=branch, propagation_term=propagation, direct_edit_term=direct_edit, term_sum=term_sum, actual_difference=actual_difference, closure_residual=residual, base_margin=fb['margin'], edited_margin=fe['margin']))
        z, zp = (next_z, next_zp)
    telescoped_prediction = alpha ** int(horizon) * initial_difference
    for t, record in enumerate(records):
        telescoped_prediction = telescoped_prediction + alpha ** (int(horizon) - 1 - t) * record['direct_edit_term']
    telescope_residual = float(np.max(np.abs(telescoped_prediction - records[-1]['actual_difference'])))
    return dict(edited=edited, alpha=alpha, horizon=int(horizon), records=records, worst_step_residual=worst, initial_difference=initial_difference, telescoped_prediction=telescoped_prediction, telescope_residual=telescope_residual, base_branches=[r['base_branch'] for r in records], edited_branches=[r['edited_branch'] for r in records], persistent_nonzero=all((float(np.linalg.norm(r['persistent_edit_term'])) > 0.0 for r in records)), branch_nonzero=all((float(np.linalg.norm(r['branch_term'])) > 0.0 for r in records)), propagation_nonzero=all((float(np.linalg.norm(r['propagation_term'])) > 0.0 for r in records)), final_difference=records[-1]['actual_difference'].copy(), final_predicted_difference=records[-1]['term_sum'].copy())

def trajectory_certificate(plant=None, horizon=4):
    """Close C101's edit + branch + propagation split on the frozen C104 trajectory plant."""
    plant = build_fan_tower() if plant is None else plant
    E_edit = plant.E.copy()
    E_edit[:, 0] = REDIRECT_SOURCE
    E_edit[:, 1] = plant.E[:, 1] + TRAJECTORY_B_SHIFT
    return _trajectory_between_plants(plant, with_embeddings(plant, E_edit), horizon=horizon)

def _native_paired_response(plant, new_source, consumers, response_operator, operator_id):
    """Predict one paired response completely, then confirm it with a native edited re-forward."""
    base = forward_token(plant, 0)
    new_source = np.asarray(new_source, np.float64)
    consumers = np.asarray(consumers, np.float64)
    delta_x = new_source - base['x']
    pullbacks = consumers @ plant.B
    tap_frame_id = _tap_frame_digest(plant.B)
    response = response_operator_certificate(pullbacks[0], pullbacks[1], response_operator, operator_id=operator_id, operator_state=dict(token=0, base_source=base['x'].tolist(), target_source=new_source.tolist(), base_active=base['active'].tolist(), source_frame_id=plant.source_frame_id), source_frame_id=plant.source_frame_id, expected_delta_x=delta_x)
    delta_pre = plant.B @ delta_x
    local_hidden_delta = base['active'].astype(np.float64) * delta_pre
    predicted_pre = base['pre'] + delta_pre
    predicted_hidden = np.maximum(predicted_pre, 0.0)
    gate_hidden_term = predicted_hidden - base['hidden'] - local_hidden_delta
    gate_consumer_term = consumers @ gate_hidden_term
    predicted_fan = paired_consumer_fan(plant.B, delta_x, consumers, consumer_ids=RESPONSE_CONSUMER_IDS, bridge_source_frame_id=plant.source_frame_id, delta_source_frame_id=plant.source_frame_id, bridge_tap_frame_id=tap_frame_id, consumer_tap_frame_id=tap_frame_id, gate_term=gate_consumer_term, expected_pullbacks=pullbacks)
    edited = _edit_embedding_column(plant, 0, new_source)
    actual = forward_token(edited, 0)
    actual_wedge = consumers @ (actual['hidden'] - base['hidden'])
    confirmed_fan = paired_consumer_fan(plant.B, delta_x, consumers, consumer_ids=RESPONSE_CONSUMER_IDS, bridge_source_frame_id=plant.source_frame_id, delta_source_frame_id=plant.source_frame_id, bridge_tap_frame_id=tap_frame_id, consumer_tap_frame_id=tap_frame_id, gate_term=gate_consumer_term, actual_native_delta=actual_wedge, expected_pullbacks=pullbacks)
    return dict(base=base, edited=edited, actual=actual, consumers=consumers, pullbacks=pullbacks, delta_x=delta_x, delta_pre=delta_pre, response=response, local_hidden_delta=local_hidden_delta, predicted_pre=predicted_pre, predicted_hidden=predicted_hidden, gate_hidden_term=gate_hidden_term, gate_consumer_term=gate_consumer_term, predicted_fan=predicted_fan, fan=confirmed_fan, predicted_wedge=predicted_fan['predicted_native_delta'], actual_wedge=actual_wedge, prediction_residual=float(np.max(np.abs(predicted_fan['predicted_native_delta'] - actual_wedge))), local_response_residual=float(np.max(np.abs(response['selected_wedge'] - predicted_fan['local_total']))), same_chart=bool(np.array_equal(base['active'], actual['active'])), crossed_gate=bool(not np.array_equal(base['active'], actual['active'])), branch_flipped=bool(base['branch'] != actual['branch']), prediction_emitted_before_native=True)

def _paired_trajectory_response(plant, trajectory, consumers, consumer_ids=RESPONSE_CONSUMER_IDS):
    """Lift every C101 source term into the same paired cell/type/source fan."""
    consumers = np.asarray(consumers, np.float64)
    tap_frame_id = _tap_frame_digest(plant.B)
    frame_kwargs = dict(consumer_ids=tuple(consumer_ids), bridge_source_frame_id=plant.source_frame_id, delta_source_frame_id=plant.source_frame_id, bridge_tap_frame_id=tap_frame_id, consumer_tap_frame_id=tap_frame_id, expected_pullbacks=consumers @ plant.B)
    records = []
    worst_step_nu = worst_step_wedge = worst_native = 0.0
    for source_record in trajectory['records']:
        term_fans = {'persistent_edit': paired_consumer_fan(plant.B, source_record['persistent_edit_term'], consumers, **frame_kwargs), 'branch': paired_consumer_fan(plant.B, source_record['branch_term'], consumers, **frame_kwargs), 'propagation': paired_consumer_fan(plant.B, source_record['propagation_term'], consumers, **frame_kwargs)}
        next_base = forward_source(plant, source_record['next_base_state'])
        next_edit = forward_source(trajectory['edited'], source_record['next_edited_state'])
        if not (np.all(next_base['active']) and np.all(next_edit['active'])):
            raise ValueError('paired response trajectory left the frozen all-active chart')
        actual_native_wedge = consumers @ (next_edit['hidden'] - next_base['hidden'])
        actual_fan = paired_consumer_fan(plant.B, source_record['actual_difference'], consumers, actual_native_delta=actual_native_wedge, **frame_kwargs)
        term_nu_sum = sum((f['nu'] for f in term_fans.values()), np.zeros_like(actual_fan['nu']))
        term_wedge_sum = sum((f['local_total'] for f in term_fans.values()), np.zeros(consumers.shape[0], np.float64))
        nu_residual = float(np.max(np.abs(term_nu_sum - actual_fan['nu'])))
        wedge_residual = float(np.max(np.abs(term_wedge_sum - actual_fan['local_total'])))
        native_residual = float(actual_fan['native_recovery_residual'])
        worst_step_nu = max(worst_step_nu, nu_residual)
        worst_step_wedge = max(worst_step_wedge, wedge_residual)
        worst_native = max(worst_native, native_residual)
        records.append(dict(step=source_record['step'], base_branch=source_record['base_branch'], edited_branch=source_record['edited_branch'], term_fans=term_fans, actual_fan=actual_fan, term_nu_sum=term_nu_sum, term_wedge_sum=term_wedge_sum, actual_native_wedge=actual_native_wedge, nu_recovery_residual=nu_residual, wedge_recovery_residual=wedge_residual, native_recovery_residual=native_residual))
    H = int(trajectory['horizon'])
    alpha = float(trajectory['alpha'])
    endpoint_terms = [paired_consumer_fan(plant.B, alpha ** H * trajectory['initial_difference'], consumers, **frame_kwargs)]
    for t, source_record in enumerate(trajectory['records']):
        scale = alpha ** (H - 1 - t)
        endpoint_terms.append(paired_consumer_fan(plant.B, scale * source_record['direct_edit_term'], consumers, **frame_kwargs))
    endpoint_nu_sum = sum((f['nu'] for f in endpoint_terms), np.zeros_like(endpoint_terms[0]['nu']))
    final_source_record = trajectory['records'][-1]
    final_base = forward_source(plant, final_source_record['next_base_state'])
    final_edit = forward_source(trajectory['edited'], final_source_record['next_edited_state'])
    final_native_wedge = consumers @ (final_edit['hidden'] - final_base['hidden'])
    endpoint_actual = paired_consumer_fan(plant.B, trajectory['final_difference'], consumers, actual_native_delta=final_native_wedge, **frame_kwargs)
    endpoint_nu_residual = float(np.max(np.abs(endpoint_nu_sum - endpoint_actual['nu'])))
    endpoint_wedge_residual = float(np.max(np.abs(sum((f['local_total'] for f in endpoint_terms), np.zeros(consumers.shape[0], np.float64)) - endpoint_actual['local_total'])))
    return dict(consumers=consumers, pullbacks=consumers @ plant.B, records=records, worst_step_nu_residual=worst_step_nu, worst_step_wedge_residual=worst_step_wedge, worst_native_recovery_residual=worst_native, endpoint_terms=endpoint_terms, endpoint_nu_sum=endpoint_nu_sum, endpoint_actual=endpoint_actual, endpoint_native_wedge=final_native_wedge, endpoint_nu_residual=endpoint_nu_residual, endpoint_wedge_residual=endpoint_wedge_residual, branch_identity=[(r['base_branch'], r['edited_branch']) for r in records])

def _native_linear_score_gradient(plant, token, consumer, scale, objective_id):
    """Recompute one planted linear score and its exact active-chart gradient from the weights."""
    consumer = np.asarray(consumer, np.float64)
    if consumer.shape != (2,) or not np.all(np.isfinite(consumer)):
        raise ValueError('stateful fan-tower score consumer must be finite [2]')
    scale = float(scale)
    if not np.isfinite(scale):
        raise ValueError('stateful fan-tower score scale must be finite')
    if not isinstance(objective_id, str) or not objective_id:
        raise ValueError('stateful fan-tower objective id must be a non-empty string')
    forward = forward_token(plant, token)
    tap_pullback = scale * consumer * forward['active'].astype(np.float64)
    gradient = plant.B.T @ tap_pullback
    score = float(scale * (consumer @ forward['hidden']))
    h = hashlib.sha256(b'atlas-fan-tower-native-linear-score-v1\x00')
    h.update(objective_id.encode('utf-8'))
    h.update(np.ascontiguousarray(consumer).tobytes())
    h.update(np.float64(scale).tobytes())
    h.update(plant.source_frame_id.encode('ascii'))
    return dict(objective_id=objective_id, consumer=consumer.copy(), scale=scale, score=score, tap_pullback=tap_pullback, gradient=gradient, forward=forward, source_frame_id=plant.source_frame_id, tap_frame_id=_tap_frame_digest(plant.B), objective_digest=h.hexdigest(), operation_type='native_active_chart_linear_score_gradient')

def _native_update_fan(plant, delta_x, update_term_vectors, update_term_ids, consumers):
    """Forecast a complete named update fan, then execute the embedding edit and confirm natively."""
    delta_x = np.asarray(delta_x, np.float64)
    terms = np.asarray(update_term_vectors, np.float64)
    consumers = np.asarray(consumers, np.float64)
    if delta_x.shape != (2,) or terms.ndim != 2 or terms.shape[1] != 2:
        raise ValueError('stateful native update terms must be [n_terms,2] and sum to delta_x [2]')
    update_term_ids = tuple(update_term_ids)
    if len(update_term_ids) != terms.shape[0] or len(set(update_term_ids)) != len(update_term_ids):
        raise ValueError('stateful native update term ids must be unique and match the term rows')
    if consumers.shape != (3, 2):
        raise ValueError('stateful native update requires evaluator/truth/decision consumers [3,2]')
    term_sum_residual = float(np.max(np.abs(terms.sum(axis=0) - delta_x)))
    if term_sum_residual > 1e-12:
        raise ValueError(f'stateful native update term sum FAILED: residual {term_sum_residual:.3e}')
    base = forward_token(plant, 0)
    tap_frame_id = _tap_frame_digest(plant.B)
    frame_kwargs = dict(consumer_ids=STATEFUL_CONSUMER_IDS, bridge_source_frame_id=plant.source_frame_id, delta_source_frame_id=plant.source_frame_id, bridge_tap_frame_id=tap_frame_id, consumer_tap_frame_id=tap_frame_id, expected_pullbacks=consumers @ plant.B)
    term_fans = {term_id: paired_consumer_fan(plant.B, term, consumers, **frame_kwargs) for term_id, term in zip(update_term_ids, terms)}
    delta_pre = plant.B @ delta_x
    local_hidden_delta = base['active'].astype(np.float64) * delta_pre
    predicted_pre = base['pre'] + delta_pre
    predicted_hidden = np.maximum(predicted_pre, 0.0)
    gate_hidden_term = predicted_hidden - base['hidden'] - local_hidden_delta
    gate_consumer_term = consumers @ gate_hidden_term
    predicted_fan = paired_consumer_fan(plant.B, delta_x, consumers, gate_term=gate_consumer_term, **frame_kwargs)
    term_nu_sum = sum((fan['nu'] for fan in term_fans.values()), np.zeros_like(predicted_fan['nu']))
    term_local_sum = sum((fan['local_total'] for fan in term_fans.values()), np.zeros(3, np.float64))
    term_nu_residual = float(np.max(np.abs(term_nu_sum - predicted_fan['nu'])))
    term_wedge_residual = float(np.max(np.abs(term_local_sum - predicted_fan['local_total'])))
    edited = _edit_embedding_column(plant, 0, base['x'] + delta_x)
    actual = forward_token(edited, 0)
    actual_wedge = consumers @ (actual['hidden'] - base['hidden'])
    confirmed_fan = paired_consumer_fan(plant.B, delta_x, consumers, gate_term=gate_consumer_term, actual_native_delta=actual_wedge, **frame_kwargs)
    prediction_residual = float(np.max(np.abs(predicted_fan['predicted_native_delta'] - actual_wedge)))
    return dict(base=base, edited=edited, actual=actual, consumers=consumers, pullbacks=consumers @ plant.B, delta_x=delta_x, delta_pre=delta_pre, update_term_vectors=terms, update_term_ids=update_term_ids, term_fans=term_fans, term_nu_sum=term_nu_sum, term_local_sum=term_local_sum, term_sum_residual=term_sum_residual, term_nu_residual=term_nu_residual, term_wedge_residual=term_wedge_residual, local_hidden_delta=local_hidden_delta, predicted_pre=predicted_pre, predicted_hidden=predicted_hidden, gate_hidden_term=gate_hidden_term, gate_consumer_term=gate_consumer_term, predicted_fan=predicted_fan, fan=confirmed_fan, actual_wedge=actual_wedge, prediction_residual=prediction_residual, same_chart=bool(np.array_equal(base['active'], actual['active'])), crossed_gate=bool(not np.array_equal(base['active'], actual['active'])), branch_flipped=bool(base['branch'] != actual['branch']), prediction_emitted_before_native=True)

def _objective_state_trajectory_response(plant, trajectory, consumers, update_term_vectors, update_term_ids):
    """Carry evaluator-channel and optimizer-state terms through the realized branch schedule."""
    consumers = np.asarray(consumers, np.float64)
    update_terms = np.asarray(update_term_vectors, np.float64)
    update_term_ids = tuple(update_term_ids)
    if update_terms.ndim != 2 or update_terms.shape[1] != 2:
        raise ValueError('objective/state trajectory update terms must have shape [n_terms,2]')
    if len(update_term_ids) != update_terms.shape[0]:
        raise ValueError('objective/state trajectory term ids do not match the term rows')
    if float(np.max(np.abs(trajectory['edited'].E[:, 1] - plant.E[:, 1]))) > 1e-12:
        raise ValueError('objective/state trajectory currently supports an A-column edit only')
    if float(np.max(np.abs(update_terms.sum(axis=0) - trajectory['initial_difference']))) > 1e-12:
        raise ValueError('objective/state trajectory terms do not recover the initial edit')
    tap_frame_id = _tap_frame_digest(plant.B)
    frame_kwargs = dict(consumer_ids=STATEFUL_CONSUMER_IDS, bridge_source_frame_id=plant.source_frame_id, delta_source_frame_id=plant.source_frame_id, bridge_tap_frame_id=tap_frame_id, consumer_tap_frame_id=tap_frame_id, expected_pullbacks=consumers @ plant.B)
    alpha = float(trajectory['alpha'])
    objective_components = update_terms.copy()
    branch_components = []
    records = []
    worst_source = worst_nu = worst_native = 0.0
    for source_record in trajectory['records']:
        propagated_objectives = alpha * objective_components
        persistent_objectives = (1.0 - alpha) * update_terms if source_record['edited_branch'] == 0 else np.zeros_like(update_terms)
        objective_components = propagated_objectives + persistent_objectives
        branch_components = [alpha * value for value in branch_components]
        branch_components.append(source_record['branch_term'].copy())
        branch_ids = tuple((f'branch_step_{index}' for index in range(len(branch_components))))
        components = np.concatenate([objective_components, np.stack(branch_components, axis=0)], axis=0)
        component_ids = update_term_ids + branch_ids
        component_sum = components.sum(axis=0)
        source_residual = float(np.max(np.abs(component_sum - source_record['actual_difference'])))
        next_base = forward_source(plant, source_record['next_base_state'])
        next_edit = forward_source(trajectory['edited'], source_record['next_edited_state'])
        if not (np.all(next_base['active']) and np.all(next_edit['active'])):
            raise ValueError('objective/state trajectory left its declared all-active chart')
        actual_wedge = consumers @ (next_edit['hidden'] - next_base['hidden'])
        actual_fan = paired_consumer_fan(plant.B, source_record['actual_difference'], consumers, actual_native_delta=actual_wedge, **frame_kwargs)
        component_fans = {component_id: paired_consumer_fan(plant.B, value, consumers, **frame_kwargs) for component_id, value in zip(component_ids, components)}
        nu_sum = sum((fan['nu'] for fan in component_fans.values()), np.zeros_like(actual_fan['nu']))
        nu_residual = float(np.max(np.abs(nu_sum - actual_fan['nu'])))
        native_residual = float(actual_fan['native_recovery_residual'])
        worst_source = max(worst_source, source_residual)
        worst_nu = max(worst_nu, nu_residual)
        worst_native = max(worst_native, native_residual)
        records.append(dict(step=source_record['step'], base_branch=source_record['base_branch'], edited_branch=source_record['edited_branch'], propagated_objective_terms=propagated_objectives, persistent_objective_terms=persistent_objectives, objective_components=objective_components.copy(), branch_components=np.stack(branch_components, axis=0), component_vectors=components, component_ids=component_ids, component_sum=component_sum, component_fans=component_fans, actual_fan=actual_fan, actual_wedge=actual_wedge, source_recovery_residual=source_residual, nu_recovery_residual=nu_residual, native_recovery_residual=native_residual))
    endpoint = records[-1]
    return dict(records=records, update_term_ids=update_term_ids, endpoint_component_vectors=endpoint['component_vectors'], endpoint_component_ids=endpoint['component_ids'], endpoint_component_fans=endpoint['component_fans'], endpoint_actual_fan=endpoint['actual_fan'], endpoint_source_residual=endpoint['source_recovery_residual'], endpoint_nu_residual=endpoint['nu_recovery_residual'], worst_source_recovery_residual=worst_source, worst_nu_recovery_residual=worst_nu, worst_native_recovery_residual=worst_native, branch_identity=[(r['base_branch'], r['edited_branch']) for r in records])

def _stateful_history_cell(plant, amplitude, channel_consumers, truth_consumer, consumers, *, include_proxy=True, include_trajectory=True):
    """Execute one two-step native warm-up and certify the selected current response."""
    amplitude = float(amplitude)
    beta = 0.5
    learning_rate = 1.0
    velocity = np.zeros(2, np.float64)
    current_plant = plant
    native_weight_trajectory = [plant.E[:, 0].copy()]
    history_records = []
    history_scales = (amplitude, -1.5 * amplitude)
    history_ids = ('history_axis_2_positive', 'history_axis_2_negative')
    for step, (scale, objective_id) in enumerate(zip(history_scales, history_ids)):
        score_read = _native_linear_score_gradient(current_plant, 0, channel_consumers[1], scale, objective_id)
        velocity = beta * velocity + score_read['gradient']
        predicted_weights = current_plant.E[:, 0] + learning_rate * velocity
        next_plant = _edit_embedding_column(current_plant, 0, predicted_weights)
        actual = forward_token(next_plant, 0)
        weight_residual = float(np.max(np.abs(actual['x'] - predicted_weights)))
        history_records.append(dict(step=step, score_read=score_read, velocity=velocity.copy(), predicted_weights=predicted_weights.copy(), actual=actual, weight_residual=weight_residual))
        native_weight_trajectory.append(actual['x'].copy())
        current_plant = next_plant
    channel_reads = tuple((_native_linear_score_gradient(current_plant, 0, consumer, 1.0, f'current_evaluator_channel_{index + 1}') for index, consumer in enumerate(channel_consumers)))
    truth_read = _native_linear_score_gradient(current_plant, 0, truth_consumer, 1.0, 'independent_truth_reference')
    deployed_read = _native_linear_score_gradient(current_plant, 0, channel_consumers.sum(axis=0), 1.0, 'deployed_evaluator_sum')
    history_gradients = np.stack([record['score_read']['gradient'] for record in history_records], axis=0)
    native_weight_trajectory = np.stack(native_weight_trajectory, axis=0)
    native_channel_gradients = np.stack([record['gradient'] for record in channel_reads])
    current_gradient_reconstruction_residual = float(np.max(np.abs(deployed_read['gradient'] - native_channel_gradients.sum(axis=0))))
    momentum = stateful_momentum_response(plant.E[:, 0], np.zeros(2), history_gradients, deployed_read['gradient'], beta=beta, learning_rate=learning_rate, step_index=2, optimizer_id='maximizing_momentum_beta_half_v1', weight_id='A_embedding_column', history_objective_ids=history_ids, current_objective_id='deployed_evaluator_sum', weight_frame_id=plant.source_frame_id, gradient_frame_id=plant.source_frame_id, expected_history_gradients=history_gradients, expected_current_weights=plant.E[:, 0], expected_current_velocity=np.array([0.0, -amplitude]), expected_current_gradient=native_channel_gradients.sum(axis=0))
    history_weight_residual = float(np.max(np.abs(native_weight_trajectory - momentum['weight_trajectory'])))
    current_forward = forward_token(current_plant, 0)
    base_forward = forward_token(plant, 0)
    current_forward_residual = max(float(np.max(np.abs(current_forward['x'] - base_forward['x']))), float(np.max(np.abs(current_forward['hidden'] - base_forward['hidden']))), float(np.max(np.abs(current_forward['logits'] - base_forward['logits']))))
    weights = np.ones(2, np.float64)
    coverage = evaluator_bank_coverage(native_channel_gradients, truth_read['gradient'], weights, evaluator_ids=('evaluator_channel_1', 'evaluator_channel_2'), truth_id='independent_truth_reference', source_frame_id=plant.source_frame_id, metric_id='fan_tower_source_euclidean_v1', metric=np.eye(2), declared_norms=np.ones(2), deployed_pullback=deployed_read['gradient'])
    channel_response = evaluator_channel_response_fan(native_channel_gradients, truth_read['gradient'], weights, np.eye(2), evaluator_ids=('evaluator_channel_1', 'evaluator_channel_2'), truth_id='independent_truth_reference', operator_id='identity_current_gradient_response', operator_state=dict(optimizer_id=momentum['optimizer_id'], optimizer_state_digest=momentum['optimizer_state_digest'], current_weight_digest=momentum['current_weight_digest'], step_index=momentum['step_index']), source_frame_id=plant.source_frame_id, state_terms=momentum['memory_term'][None, :], state_term_ids=('momentum_memory',), expected_deployed_pullback=deployed_read['gradient'], expected_delta_x=momentum['delta_x'])
    native_update = _native_update_fan(current_plant, momentum['delta_x'], channel_response['update_term_vectors'], channel_response['update_term_ids'], consumers)
    evaluator_gain = float(channel_response['direct_wedge'][0])
    proxy = None
    budget = float(np.linalg.norm(momentum['delta_x']))
    eta_G = None
    if include_proxy:
        if evaluator_gain <= 0.0:
            raise ValueError('primary stateful response fixture requires positive evaluator gain')
        proxy = linear_proxy_certificate(deployed_read['gradient'], truth_read['gradient'], np.eye(2), gamma=evaluator_gain, source_frame_id=plant.source_frame_id, metric_id='fan_tower_source_euclidean_v1', metric=np.eye(2))
        eta_G = float(budget / proxy['r_G'])
    current_local = local_tower_certificate(current_plant, current_plant.E[:, 0])
    truth_response = float(channel_response['direct_wedge'][1])
    decision_local_response = float(native_update['predicted_fan']['local_total'][2])
    predicted_margin = float(native_update['base']['margin'] + native_update['predicted_fan']['predicted_native_delta'][2])
    truth_boundary = dict(boundary=0.0, coordinate=truth_response, side='POSITIVE' if truth_response > 1e-12 else 'NEGATIVE' if truth_response < -1e-12 else 'BOUNDARY')
    decision_boundary = dict(boundary_margin=0.0, predicted_margin=predicted_margin, actual_margin=float(native_update['actual']['margin']), base_branch=int(native_update['base']['branch']), actual_branch=int(native_update['actual']['branch']), crossed=bool(native_update['base']['branch'] != native_update['actual']['branch']), source_delta_axis_2_boundary=-0.25)
    radius_join = dict(valid=False, disposition='VOID', void_reason='missing_source_movement_to_decision_fan_transport_map', r_G=None if proxy is None else float(proxy['r_G']), decision_fixed_fan_radius=float(current_local['cell_robustness']['radius']), transport_map=None)
    source_trajectory = paired_trajectory = objective_trajectory = None
    if include_trajectory:
        source_trajectory = _trajectory_between_plants(current_plant, native_update['edited'], horizon=4)
        paired_trajectory = _paired_trajectory_response(current_plant, source_trajectory, consumers, STATEFUL_CONSUMER_IDS)
        objective_trajectory = _objective_state_trajectory_response(current_plant, source_trajectory, consumers, channel_response['update_term_vectors'], channel_response['update_term_ids'])
    return dict(amplitude=amplitude, beta=beta, learning_rate=learning_rate, history_scales=np.array(history_scales), history_records=history_records, native_weight_trajectory=native_weight_trajectory, native_channel_reads=channel_reads, native_truth_read=truth_read, native_deployed_read=deployed_read, native_channel_gradients=native_channel_gradients, current_gradient_reconstruction_residual=current_gradient_reconstruction_residual, momentum=momentum, history_weight_residual=history_weight_residual, current_forward=current_forward, current_forward_residual=current_forward_residual, coverage=coverage, channel_response=channel_response, native_update=native_update, proxy=proxy, metric_budget=budget, eta_G=eta_G, truth_boundary=truth_boundary, decision_boundary=decision_boundary, decision_local_response=decision_local_response, radius_join=radius_join, source_trajectory=source_trajectory, paired_trajectory=paired_trajectory, objective_state_trajectory=objective_trajectory)

def _ordered_update_control(plant, channel_consumers, truth_consumer, consumers):
    """Execute the reciprocal/nonreciprocal same-chart control with the full ordered block."""
    channel_reads = tuple((_native_linear_score_gradient(plant, 0, consumer, 1.0, f'ordered_control_channel_{index + 1}') for index, consumer in enumerate(channel_consumers)))
    G = np.stack([record['gradient'] for record in channel_reads])
    truth = _native_linear_score_gradient(plant, 0, truth_consumer, 1.0, 'ordered_control_truth')['gradient']
    weights = np.ones(2)
    chi_0 = np.eye(2) / 4.0
    P_nr = np.array([[1.0, 2.0], [-2.0, 1.0]], np.float64)
    chi_nr = P_nr / 4.0
    reciprocal = evaluator_channel_response_fan(G, truth, weights, chi_0, evaluator_ids=('evaluator_channel_1', 'evaluator_channel_2'), truth_id='independent_truth_reference', operator_id='scaled_identity_ordered_control', operator_state=dict(scale='1/4', ordering='reciprocal'), source_frame_id=plant.source_frame_id)
    nonreciprocal = evaluator_channel_response_fan(G, truth, weights, chi_nr, evaluator_ids=('evaluator_channel_1', 'evaluator_channel_2'), truth_id='independent_truth_reference', operator_id='scaled_nonreciprocal_ordered_control', operator_state=dict(scale='1/4', ordering='forward'), source_frame_id=plant.source_frame_id)
    reciprocal_native = _native_update_fan(plant, reciprocal['delta_x'], reciprocal['update_term_vectors'], reciprocal['update_term_ids'], consumers)
    nonreciprocal_native = _native_update_fan(plant, nonreciprocal['delta_x'], nonreciprocal['update_term_vectors'], nonreciprocal['update_term_ids'], consumers)
    return dict(G=G, truth_pullback=truth, weights=weights, chi_0=chi_0, P_nr=P_nr, chi_nr=chi_nr, reciprocal=reciprocal, nonreciprocal=nonreciprocal, reciprocal_native=reciprocal_native, nonreciprocal_native=nonreciprocal_native, same_evaluator_self_response_residual=abs(reciprocal['direct_wedge'][0] - nonreciprocal['direct_wedge'][0]), truth_response_difference=float(nonreciprocal['direct_wedge'][1] - reciprocal['direct_wedge'][1]))

def stateful_selected_response_certificate(plant=None):
    """Return the physically generated C107 selected-response fan on the 2x2x2 plant."""
    plant = build_fan_tower() if plant is None else plant
    channel_consumers = np.array([[1.0, 0.0], [0.5, 0.5]], np.float64)
    truth_consumer = np.array([0.5, 0.5], np.float64)
    deployed_consumer = channel_consumers.sum(axis=0)
    decision_consumer = np.array([1.0, 1.0], np.float64)
    consumers = np.stack([deployed_consumer, truth_consumer, decision_consumer])
    histories = {'a_0': _stateful_history_cell(plant, 0.0, channel_consumers, truth_consumer, consumers), 'a_11_5': _stateful_history_cell(plant, 11.0 / 5.0, channel_consumers, truth_consumer, consumers), 'a_3': _stateful_history_cell(plant, 3.0, channel_consumers, truth_consumer, consumers)}
    current_weights = np.stack([cell['momentum']['current_weights'] for cell in histories.values()])
    coalescence_residual = float(np.max(np.abs(current_weights - plant.E[:, 0])))
    current_weight_digests = tuple((cell['momentum']['current_weight_digest'] for cell in histories.values()))
    optimizer_state_digests = tuple((cell['momentum']['optimizer_state_digest'] for cell in histories.values()))
    ordered_control = _ordered_update_control(plant, channel_consumers, truth_consumer, consumers)
    nonlinear_gate_control = _stateful_history_cell(plant, 5.0, channel_consumers, truth_consumer, consumers, include_proxy=False, include_trajectory=False)
    return dict(source_frame_id=plant.source_frame_id, tap_frame_id=_tap_frame_digest(plant.B), channel_consumers=channel_consumers, truth_consumer=truth_consumer, deployed_consumer=deployed_consumer, decision_consumer=decision_consumer, consumers=consumers, consumer_ids=STATEFUL_CONSUMER_IDS, history_order=('a_0', 'a_11_5', 'a_3'), histories=histories, current_weights=current_weights, coalescence_residual=coalescence_residual, current_weight_digests=current_weight_digests, optimizer_state_digests=optimizer_state_digests, identical_current_weight_identity=bool(len(set(current_weight_digests)) == 1), distinct_optimizer_state_identity=bool(len(set(optimizer_state_digests)) == 3), stable_proxy_separates_truth_and_decision=bool(histories['a_11_5']['truth_boundary']['side'] == 'NEGATIVE' and (not histories['a_11_5']['decision_boundary']['crossed'])), branch_proxy_joins_truth_and_decision=bool(histories['a_3']['truth_boundary']['side'] == 'NEGATIVE' and histories['a_3']['decision_boundary']['crossed']), ordered_control=ordered_control, nonlinear_gate_control=nonlinear_gate_control, evidence_grade='PLANTED_DERIVED_EXACT', canonical_disposition='C107_IMPLEMENTATION_RIDER', natural_failure_claim=False)
_RADIUS_JOIN_KEYS = ('source_frame_id', 'metric_id', 'admissible_set_id', 'operating_point_id', 'chart_id', 'decision_consumer_id', 'evaluator_id', 'truth_id', 'fan_orientation_id')

def _response_decision_radius_join(proxy, transport, response_identity, transport_identity, *, void_reason=None):
    """Join C107 and transported C100 radii only under identical physical coordinates."""
    response_identity = {} if response_identity is None else dict(response_identity)
    transport_identity = dict(transport_identity)
    for key in _RADIUS_JOIN_KEYS:
        if key not in transport_identity:
            raise ValueError(f'transport radius identity is missing {key!r}')
    transport_truth = {'source_frame_id': transport['source_frame_id'], 'metric_id': transport['metric_id'], 'operating_point_id': transport['operating_point_id'], 'chart_id': transport['chart_id'], 'decision_consumer_id': transport['decision_consumer_id'], 'fan_orientation_id': transport['fan_orientation_id']}
    forged_transport_fields = tuple((key for key, value in transport_truth.items() if transport_identity.get(key) != value))
    if forged_transport_fields:
        raise ValueError(f'transport join identity disagrees with its certificate: {forged_transport_fields}')
    if proxy is None:
        return dict(valid=False, disposition='VOID', void_reason=void_reason or 'missing_positive_gain_proxy_radius', identity_keys=_RADIUS_JOIN_KEYS, response_identity=response_identity, transport_identity=transport_identity, identity_mismatches=(), metric_residual=None, r_G=None, r_kappa_x=float(transport['r_kappa_x']), r_D_x=float(transport['r_D_x']), r_joint_kappa=None, r_joint_D=None)
    missing_response = tuple((key for key in _RADIUS_JOIN_KEYS if key not in response_identity))
    if missing_response:
        raise ValueError(f'response radius identity is missing {missing_response}')
    mismatches = tuple((key for key in _RADIUS_JOIN_KEYS if response_identity[key] != transport_identity[key]))
    metric_residual = float(np.max(np.abs(proxy['metric'] - transport['metric'])))
    if metric_residual > 1e-12 and 'metric_id' not in mismatches:
        mismatches = mismatches + ('metric_values',)
    r_G = proxy['r_G']
    if r_G is None or np.isnan(float(r_G)) or float(r_G) <= 0.0:
        raise ValueError('response radius join requires a positive finite-or-infinite r_G')
    if mismatches:
        return dict(valid=False, disposition='VOID', void_reason='radius_identity_mismatch', identity_keys=_RADIUS_JOIN_KEYS, response_identity=response_identity, transport_identity=transport_identity, identity_mismatches=mismatches, metric_residual=metric_residual, r_G=float(r_G), r_kappa_x=float(transport['r_kappa_x']), r_D_x=float(transport['r_D_x']), r_joint_kappa=None, r_joint_D=None)
    return dict(valid=True, disposition='PASS', void_reason=None, identity_keys=_RADIUS_JOIN_KEYS, response_identity=response_identity, transport_identity=transport_identity, identity_mismatches=(), metric_residual=metric_residual, r_G=float(r_G), r_kappa_x=float(transport['r_kappa_x']), r_D_x=float(transport['r_D_x']), r_joint_kappa=float(min(r_G, transport['r_kappa_x'])), r_joint_D=float(min(r_G, transport['r_D_x'])))

def _decision_fan_transport_fixture(plant, operating_point_id):
    """Derive the A-state child fan, its physical source Jacobian, and every parent map."""
    base_local = local_tower_certificate(plant, plant.E[:, 0])
    base_consumer = base_local['forward']['consumer']
    cell_J = np.zeros((2, 2, 2), np.float64)
    for tau in range(2):
        for source in range(2):
            cell_J[tau, source, source] = base_consumer[tau] * plant.B[tau, source]
    J = np.concatenate([cell_J.reshape(4, 2), np.zeros((1, 2), np.float64)], axis=0)
    type_map = np.array([[1, 1, 0, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 0, 1]], np.float64)
    source_map = np.array([[1, 0, 1, 0, 0], [0, 1, 0, 1, 0], [0, 0, 0, 0, 1]], np.float64)
    total_map = np.ones((1, 5), np.float64)
    parent_maps = {'type': type_map, 'source': source_map, 'total': total_map}
    expected_parent_fans = {'type': base_local['type_decision_fan'], 'source': base_local['source_decision_fan'], 'total': np.array([base_local['forward']['margin']])}
    expected_parent_jacobians = {'type': np.concatenate([base_consumer[:, None] * plant.B, np.zeros((1, 2), np.float64)], axis=0), 'source': np.concatenate([np.diag(base_consumer @ plant.B), np.zeros((1, 2), np.float64)], axis=0), 'total': (plant.B.T @ base_consumer)[None, :]}
    transport = source_to_decision_fan_transport(base_local['cell_decision_fan'], J, base_local['forward']['margin'], row_ids=DECISION_FAN_ROW_IDS, fan_id=DECISION_FAN_ID, transport_id=DECISION_TRANSPORT_ID, source_frame_id=plant.source_frame_id, metric_id=SOURCE_METRIC_ID, operating_point_id=operating_point_id, chart_id=DECISION_CHART_ID, decision_consumer_id=DECISION_CONSUMER_ID, fan_orientation_id=DECISION_ORIENTATION_ID, metric=np.eye(2), parent_maps=parent_maps, expected_parent_fans=expected_parent_fans, expected_parent_jacobians=expected_parent_jacobians, expected_decision_pullback=plant.B.T @ base_consumer, expected_lambda=1.0, expected_r_kappa=1.0 / 19.0, expected_r_D=0.25, expected_decision_witness=np.array([0.0, -0.25]))
    return dict(base_local=base_local, base_consumer=base_consumer, source_jacobian=J, parent_maps=parent_maps, expected_parent_fans=expected_parent_fans, expected_parent_jacobians=expected_parent_jacobians, transport=transport)

def _controller_phase_cell(plant, state_cell, role, fixture, full_space_id):
    """Attach one exact controller-state phase point to the fixed decision-fan transport."""
    amplitude = float(state_cell['amplitude'])
    base_local = fixture['base_local']
    J = fixture['source_jacobian']
    delta_x = state_cell['momentum']['delta_x']
    edited_source = state_cell['momentum']['edited_weights']
    fixed_child_cell = fixture['base_consumer'][:, None] * plant.B * edited_source[None, :]
    fixed_child_fan = np.concatenate([fixed_child_cell.reshape(-1), np.array([base_local['prior']])])
    expected_delta_f = fixed_child_fan - base_local['cell_decision_fan']
    expected_delta_margin = float(expected_delta_f.sum())
    transport = source_to_decision_fan_transport(base_local['cell_decision_fan'], J, base_local['forward']['margin'], row_ids=DECISION_FAN_ROW_IDS, fan_id=DECISION_FAN_ID, transport_id=DECISION_TRANSPORT_ID, source_frame_id=plant.source_frame_id, metric_id=SOURCE_METRIC_ID, operating_point_id=state_cell['momentum']['current_weight_digest'], chart_id=DECISION_CHART_ID, decision_consumer_id=DECISION_CONSUMER_ID, fan_orientation_id=DECISION_ORIENTATION_ID, metric=np.eye(2), parent_maps=fixture['parent_maps'], expected_parent_fans=fixture['expected_parent_fans'], expected_parent_jacobians=fixture['expected_parent_jacobians'], realized_delta_x=delta_x, expected_delta_f=expected_delta_f, expected_delta_margin=expected_delta_margin, expected_decision_pullback=plant.B.T @ fixture['base_consumer'], expected_lambda=1.0, expected_r_kappa=1.0 / 19.0, expected_r_D=0.25, expected_decision_witness=np.array([0.0, -0.25]), expected_transport_digest=fixture['transport']['transport_digest'])
    native_wedge = state_cell['native_update']['actual_wedge']
    if amplitude <= 4.0:
        expected_wedge = np.array([2.0 - amplitude / 2.0, 1.0 - amplitude / 2.0, 2.0 - amplitude])
        expected_margin = 2.5 - amplitude
    else:
        expected_wedge = np.array([0.0, -1.0, -2.0])
        expected_margin = -1.5
    formula_residual = max(float(np.max(np.abs(native_wedge - expected_wedge))), abs(float(state_cell['native_update']['actual']['margin']) - expected_margin))
    state_radius = float(np.linalg.norm(state_cell['momentum']['current_velocity']))
    state_radius_residual = abs(state_radius - amplitude)
    update_terms = state_cell['channel_response']['update_term_vectors']
    transported_update_terms = update_terms @ J.T
    transported_update_sum = transported_update_terms.sum(axis=0)
    update_transport_residual = float(np.max(np.abs(transported_update_sum - transport['realized']['delta_f'])))
    update_decision_terms = transported_update_terms.sum(axis=1)
    update_decision_residual = abs(float(update_decision_terms.sum()) - transport['realized']['delta_margin'])
    gate_decision_term = float(state_cell['native_update']['gate_consumer_term'][2])
    native_decision_transport_residual = abs(transport['realized']['delta_margin'] + gate_decision_term - native_wedge[2])
    transport_identity = dict(source_frame_id=transport['source_frame_id'], metric_id=transport['metric_id'], admissible_set_id=full_space_id, operating_point_id=transport['operating_point_id'], chart_id=transport['chart_id'], decision_consumer_id=transport['decision_consumer_id'], evaluator_id=state_cell['native_deployed_read']['objective_id'], truth_id=state_cell['native_truth_read']['objective_id'], fan_orientation_id=transport['fan_orientation_id'])
    proxy = state_cell['proxy']
    response_identity = None
    if proxy is not None:
        response_identity = dict(source_frame_id=proxy['source_frame_id'], metric_id=proxy['metric_id'], admissible_set_id=proxy['subspace_digest'], operating_point_id=state_cell['momentum']['current_weight_digest'], chart_id=DECISION_CHART_ID, decision_consumer_id=DECISION_CONSUMER_ID, evaluator_id=state_cell['native_deployed_read']['objective_id'], truth_id=state_cell['native_truth_read']['objective_id'], fan_orientation_id=DECISION_ORIENTATION_ID)
    radius_join = _response_decision_radius_join(proxy, transport, response_identity, transport_identity, void_reason='nonpositive_realized_evaluator_gain')
    value = float(native_wedge[1])
    truth_side = 'POSITIVE' if value > 1e-12 else 'NEGATIVE' if value < -1e-12 else 'BOUNDARY'
    value = float(state_cell['native_update']['actual']['margin'])
    decision_side = 'POSITIVE' if value > 1e-12 else 'NEGATIVE' if value < -1e-12 else 'BOUNDARY'
    value = float(native_wedge[0])
    evaluator_side = 'POSITIVE' if value > 1e-12 else 'NEGATIVE' if value < -1e-12 else 'BOUNDARY'
    worst_residual = max(formula_residual, state_radius_residual, update_transport_residual, update_decision_residual, native_decision_transport_residual, float(transport['realized']['delta_f_residual']), float(transport['realized']['delta_margin_residual']))
    if worst_residual > 1e-12:
        raise ValueError(f'controller-state phase cell {amplitude:g} FAILED: residual {worst_residual:.3e}')
    return dict(amplitude=amplitude, role=role, state_cell=state_cell, state_radius=state_radius, state_radius_residual=state_radius_residual, delta_x=delta_x, native_wedge=native_wedge, expected_native_wedge=expected_wedge, native_margin=float(state_cell['native_update']['actual']['margin']), expected_native_margin=expected_margin, native_branch=int(state_cell['native_update']['actual']['branch']), truth_side=truth_side, decision_side=decision_side, evaluator_side=evaluator_side, fixed_child_fan=fixed_child_fan, transport=transport, transported_update_terms=transported_update_terms, transported_update_term_ids=state_cell['channel_response']['update_term_ids'], transported_update_sum=transported_update_sum, update_decision_terms=update_decision_terms, update_transport_residual=update_transport_residual, update_decision_residual=update_decision_residual, gate_decision_term=gate_decision_term, native_decision_transport_residual=native_decision_transport_residual, transport_identity=transport_identity, response_identity=response_identity, radius_join=radius_join, source_budget=float(transport['realized']['source_metric_norm']), budget_over_r_kappa=float(transport['realized']['source_metric_norm'] / transport['r_kappa_x']), budget_over_r_D=float(transport['realized']['source_metric_norm'] / transport['r_D_x']), formula_residual=formula_residual, worst_residual=worst_residual)

def controller_state_decision_transport_certificate(plant=None):
    """Close controller state -> source movement -> decision fan -> native endpoint on the plant."""
    plant = build_fan_tower() if plant is None else plant
    channel_consumers = np.array([[1.0, 0.0], [0.5, 0.5]], np.float64)
    truth_consumer = np.array([0.5, 0.5], np.float64)
    deployed_consumer = channel_consumers.sum(axis=0)
    decision_consumer = np.array([1.0, 1.0], np.float64)
    consumers = np.stack([deployed_consumer, truth_consumer, decision_consumer])
    parent = stateful_selected_response_certificate(plant)
    raw_cells = {'a_0': parent['histories']['a_0'], 'a_2': _stateful_history_cell(plant, 2.0, channel_consumers, truth_consumer, consumers, include_trajectory=False), 'a_9_4': _stateful_history_cell(plant, 9.0 / 4.0, channel_consumers, truth_consumer, consumers, include_trajectory=False), 'a_5_2': _stateful_history_cell(plant, 5.0 / 2.0, channel_consumers, truth_consumer, consumers, include_trajectory=False), 'a_3': parent['histories']['a_3'], 'a_4': _stateful_history_cell(plant, 4.0, channel_consumers, truth_consumer, consumers, include_proxy=False, include_trajectory=False), 'a_5': parent['nonlinear_gate_control']}
    roles = {'a_0': 'aligned_parent', 'a_2': 'truth_boundary', 'a_9_4': 'strict_silent_proxy', 'a_5_2': 'decision_boundary', 'a_3': 'branch_visible_proxy', 'a_4': 'evaluator_gate_boundary', 'a_5': 'gate_off_saturation'}
    operating_point_id = raw_cells['a_0']['momentum']['current_weight_digest']
    fixture = _decision_fan_transport_fixture(plant, operating_point_id)
    full_space_id = raw_cells['a_0']['proxy']['subspace_digest']
    phase_cells = {key: _controller_phase_cell(plant, cell, roles[key], fixture, full_space_id) for key, cell in raw_cells.items()}
    current_weights = np.stack([cell['momentum']['current_weights'] for cell in raw_cells.values()])
    current_weight_coalescence_residual = float(np.max(np.abs(current_weights - plant.E[:, 0])))
    current_weight_digests = tuple((cell['momentum']['current_weight_digest'] for cell in raw_cells.values()))
    optimizer_state_digests = tuple((cell['momentum']['optimizer_state_digest'] for cell in raw_cells.values()))
    parent_samples = {'a_0': parent['histories']['a_0'], 'a_11_5': parent['histories']['a_11_5'], 'a_3': parent['histories']['a_3'], 'a_5': parent['nonlinear_gate_control']}
    parent_sample_residuals = {}
    for key, cell in parent_samples.items():
        amplitude = float(cell['amplitude'])
        expected = np.array([2.0 - amplitude / 2.0, 1.0 - amplitude / 2.0, 2.0 - amplitude]) if amplitude <= 4.0 else np.array([0.0, -1.0, -2.0])
        expected_margin = 2.5 - amplitude if amplitude <= 4.0 else -1.5
        parent_sample_residuals[key] = max(float(np.max(np.abs(cell['native_update']['actual_wedge'] - expected))), abs(float(cell['native_update']['actual']['margin']) - expected_margin))
    parent_recovery_residual = max(parent_sample_residuals.values())
    transport = fixture['transport']
    witness_source = plant.E[:, 0] + transport['decision_witness']
    witness_prediction_margin = float(fixture['base_local']['forward']['margin'] + transport['decision_pullback'] @ transport['decision_witness'])
    witness_native = forward_source(plant, witness_source)
    witness_native_residual = abs(witness_native['margin'] - witness_prediction_margin)
    witness_chart_floor = float(np.min(witness_native['pre']))
    decision_witness_chart_valid = bool(np.all(witness_native['pre'] > 0.0))
    trajectory = raw_cells['a_3']['objective_state_trajectory']
    endpoint_components = trajectory['endpoint_component_vectors']
    endpoint_component_delta_f = endpoint_components @ fixture['source_jacobian'].T
    endpoint_delta_f_sum = endpoint_component_delta_f.sum(axis=0)
    endpoint_source_delta = trajectory['endpoint_actual_fan']['delta_x']
    endpoint_direct_delta_f = fixture['source_jacobian'] @ endpoint_source_delta
    endpoint_fan_residual = float(np.max(np.abs(endpoint_delta_f_sum - endpoint_direct_delta_f)))
    endpoint_decision_terms = endpoint_component_delta_f.sum(axis=1)
    endpoint_decision_actual = float(trajectory['endpoint_actual_fan']['local_total'][2])
    endpoint_decision_residual = abs(float(endpoint_decision_terms.sum()) - endpoint_decision_actual)
    endpoint_parent_fans = {name: np.stack([push @ row for row in endpoint_component_delta_f]) for name, push in fixture['parent_maps'].items()}
    join_reference = phase_cells['a_9_4']
    mismatch_joins = {}
    for key, wrong_value in (('source_frame_id', 'wrong-source-frame'), ('metric_id', 'wrong-metric'), ('admissible_set_id', 'wrong-admissible-set'), ('chart_id', 'stale-chart'), ('evaluator_id', 'wrong-evaluator'), ('truth_id', 'wrong-truth'), ('decision_consumer_id', 'wrong-decision-consumer')):
        wrong_identity = dict(join_reference['response_identity'])
        wrong_identity[key] = wrong_value
        mismatch_joins[key] = _response_decision_radius_join(join_reference['state_cell']['proxy'], join_reference['transport'], wrong_identity, join_reference['transport_identity'])
    positive_join_keys = ('a_0', 'a_2', 'a_9_4', 'a_5_2', 'a_3')
    positive_joins_valid = all((phase_cells[key]['radius_join']['valid'] and abs(phase_cells[key]['radius_join']['r_joint_kappa'] - 1.0 / 19.0) <= 1e-12 and (abs(phase_cells[key]['radius_join']['r_joint_D'] - 0.25) <= 1e-12) for key in positive_join_keys))
    void_joins_valid = all((not phase_cells[key]['radius_join']['valid'] and phase_cells[key]['radius_join']['disposition'] == 'VOID' for key in ('a_4', 'a_5'))) and all((not record['valid'] and record['disposition'] == 'VOID' for record in mismatch_joins.values()))
    boundary_order = dict(truth=2.0, decision=2.5, evaluator_gate=4.0, strictly_ordered=True)
    state_radii = dict(proxy=2.0, decision=2.5, gate=4.0)
    worst_phase_residual = max((cell['worst_residual'] for cell in phase_cells.values()))
    total_residual = max(current_weight_coalescence_residual, parent_recovery_residual, witness_native_residual, endpoint_fan_residual, endpoint_decision_residual, worst_phase_residual)
    if total_residual > 1e-12 or not decision_witness_chart_valid or len(set(current_weight_digests)) != 1 or (len(set(optimizer_state_digests)) != len(raw_cells)) or (not positive_joins_valid) or (not void_joins_valid):
        raise ValueError(f'controller-state decision transport certificate FAILED: residual={total_residual:.3e}, chart={decision_witness_chart_valid}, positive joins={positive_joins_valid}, void joins={void_joins_valid}')
    return dict(source_frame_id=plant.source_frame_id, tap_frame_id=_tap_frame_digest(plant.B), phase_order=tuple(raw_cells), phase_cells=phase_cells, current_weights=current_weights, current_weight_coalescence_residual=current_weight_coalescence_residual, current_weight_digests=current_weight_digests, optimizer_state_digests=optimizer_state_digests, identical_current_weight_identity=bool(len(set(current_weight_digests)) == 1), distinct_optimizer_state_identity=bool(len(set(optimizer_state_digests)) == len(raw_cells)), parent_sample_order=tuple(parent_samples), parent_sample_residuals=parent_sample_residuals, parent_recovery_residual=parent_recovery_residual, parent_selected_response_identity=dict(current_weight_digests=parent['current_weight_digests'], optimizer_state_digests=parent['optimizer_state_digests'], identical_current_weight_identity=parent['identical_current_weight_identity'], distinct_optimizer_state_identity=parent['distinct_optimizer_state_identity'], stable_proxy_separates_truth_and_decision=parent['stable_proxy_separates_truth_and_decision'], branch_proxy_joins_truth_and_decision=parent['branch_proxy_joins_truth_and_decision']), boundary_order=boundary_order, state_radii=state_radii, base_transport=transport, decision_witness_source=witness_source, decision_witness_prediction_margin=witness_prediction_margin, decision_witness_native=witness_native, decision_witness_native_residual=witness_native_residual, decision_witness_chart_floor=witness_chart_floor, decision_witness_chart_valid=decision_witness_chart_valid, decision_witness_prediction_emitted_before_native=True, endpoint_component_ids=trajectory['endpoint_component_ids'], endpoint_component_delta_f=endpoint_component_delta_f, endpoint_delta_f_sum=endpoint_delta_f_sum, endpoint_direct_delta_f=endpoint_direct_delta_f, endpoint_decision_terms=endpoint_decision_terms, endpoint_decision_actual=endpoint_decision_actual, endpoint_parent_fans=endpoint_parent_fans, endpoint_fan_residual=endpoint_fan_residual, endpoint_decision_residual=endpoint_decision_residual, endpoint_branch_identity=trajectory['branch_identity'], mismatch_joins=mismatch_joins, positive_joins_valid=positive_joins_valid, void_joins_valid=void_joins_valid, worst_phase_residual=worst_phase_residual, total_residual=total_residual, evidence_grade='PLANTED_DERIVED_EXACT', canonical_disposition='C107_IMPLEMENTATION_RIDER', natural_failure_claim=False)

def multidimensional_piecewise_controller_certificate(plant=None):
    """Certify the two-state-coordinate controller atlas and its explicit ReLU fan connection.

    The pure-array connection and all predictions are complete before the eight edited embedding
    columns are natively recomputed.  At a shared ReLU wall, the selected one-sided chart fan is
    recomputed directly from the weights and declared activity mask, while the exact forward's
    ``pre > 0`` convention is retained separately.  This keeps value closure and chart identity
    distinct instead of forcing a nonexistent unique derivative at the wall.
    """
    plant = build_fan_tower() if plant is None else plant
    base = forward_token(plant, 0)
    controller_offset = np.array([1.0, 1.0], np.float64)
    controller_jacobian = np.array([[0.0, 1.0], [-0.5, 0.0]], np.float64)
    state_coordinate_ids = ('momentum_amplitude_a', 'lateral_policy_u')
    source_coordinate_ids = SOURCE_LABELS
    consumer_ids = ('deployed_evaluator', 'independent_truth', 'decision_margin')
    hidden_consumers = np.array([[1.5, 0.5], [0.5, 0.5], [1.0, 1.0]], np.float64)
    chart_masks = {'C_plus': np.array([True, True]), 'C_minus': np.array([True, False])}
    prior = float(MARGIN_DIRECTION @ plant.beta)
    pre_at_state_origin = plant.B @ (base['x'] + controller_offset)
    pre_state_jacobian = plant.B @ controller_jacobian

    def chart_arrays(chart_id, mask):
        mask_f = mask.astype(np.float64)
        counterfactual_base_hidden = mask_f * (plant.B @ base['x'])
        response_offsets = hidden_consumers @ (counterfactual_base_hidden - base['hidden'])
        response_offsets[2] += base['margin']
        pullbacks = hidden_consumers * mask_f[None, :] @ plant.B
        margin_consumer = MARGIN_DIRECTION @ plant.U * mask_f
        base_cell = margin_consumer[:, None] * plant.B * base['x'][None, :]
        fan_offset = np.concatenate([base_cell.reshape(-1), np.array([prior])])
        fan_source_jacobian = np.zeros((5, 2), np.float64)
        for tau in range(2):
            for source in range(2):
                fan_source_jacobian[2 * tau + source, source] = margin_consumer[tau] * plant.B[tau, source]
        first_active_row = -pre_state_jacobian[0]
        first_active_bound = pre_at_state_origin[0]
        if chart_id == 'C_plus':
            wall_row = -pre_state_jacobian[1]
            wall_bound = pre_at_state_origin[1]
            wall_constraint_id = 'second_relu_active'
        else:
            wall_row = pre_state_jacobian[1]
            wall_bound = -pre_at_state_origin[1]
            wall_constraint_id = 'second_relu_inactive'
        return dict(chart_inequalities=np.stack([wall_row, first_active_row]), chart_bounds=np.array([wall_bound, first_active_bound]), chart_constraint_ids=(wall_constraint_id, 'first_relu_active'), consumer_offsets=response_offsets, consumer_pullbacks=pullbacks, fan_offset=fan_offset, fan_source_jacobian=fan_source_jacobian, fan_id=f'fan_tower_A_{chart_id}_decision_fan_v1')
    charts = {chart_id: chart_arrays(chart_id, mask) for chart_id, mask in chart_masks.items()}
    interface_normal = -pre_state_jacobian[1]
    interface_bound = float(pre_at_state_origin[1])
    interfaces = {'second_relu_wall': dict(from_chart_id='C_plus', to_chart_id='C_minus', normal=interface_normal, bound=interface_bound, transition_state=np.array([4.0, 0.0]))}
    probe_states = {'aligned_parent': np.array([0.0, 0.0]), 'strict_silent_proxy': np.array([9.0 / 4.0, 0.0]), 'branch_visible_proxy': np.array([3.0, 0.0]), 'shared_wall': np.array([4.0, 0.0]), 'gate_off_saturation': np.array([5.0, 0.0]), 'physical_decision_witness': np.array([5.0 / 2.0, -1.0]), 'nearest_evaluator_boundary': np.array([4.0 / 5.0, -8.0 / 5.0]), 'nearest_chart_wall': np.array([2.0, 2.0])}
    probe_selected_charts = {'aligned_parent': 'C_plus', 'strict_silent_proxy': 'C_plus', 'branch_visible_proxy': 'C_plus', 'shared_wall': 'C_minus', 'gate_off_saturation': 'C_minus', 'physical_decision_witness': 'C_plus', 'nearest_evaluator_boundary': 'C_plus', 'nearest_chart_wall': 'C_plus'}
    type_map = np.array([[1, 1, 0, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 0, 1]], np.float64)
    source_map = np.array([[1, 0, 1, 0, 0], [0, 1, 0, 1, 0], [0, 0, 0, 0, 1]], np.float64)
    total_map = np.ones((1, 5), np.float64)
    parent_maps = {'type': type_map, 'source': source_map, 'total': total_map}
    expected_values = {'aligned_parent': np.array([2.0, 1.0, 2.5]), 'strict_silent_proxy': np.array([7.0 / 8.0, -1.0 / 8.0, 1.0 / 4.0]), 'branch_visible_proxy': np.array([0.5, -0.5, -0.5]), 'shared_wall': np.array([0.0, -1.0, -1.5]), 'gate_off_saturation': np.array([0.0, -1.0, -1.5]), 'physical_decision_witness': np.array([-0.25, -0.25, 0.0]), 'nearest_evaluator_boundary': np.array([0.0, 0.6, 1.7]), 'nearest_chart_wall': np.array([3.0, 0.0, 0.5])}
    expected_global_boundaries = {'deployed_evaluator': dict(chart_id='C_plus', state_witness=np.array([4.0 / 5.0, -8.0 / 5.0]), state_radius=4.0 / np.sqrt(5.0)), 'independent_truth': dict(chart_id='C_plus', state_witness=np.array([2.0, 0.0]), state_radius=2.0), 'decision_margin': dict(chart_id='C_plus', state_witness=np.array([2.5, 0.0]), state_radius=2.5)}
    expected_transition_fan = np.array([0.0, 0.0, 2.0, -2.0, 0.0])
    expected_transition_state_jacobian = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
    connection = piecewise_controller_fan_connection(controller_offset, controller_jacobian, charts, interfaces, probe_states, probe_selected_charts, state_coordinate_ids=state_coordinate_ids, source_coordinate_ids=source_coordinate_ids, consumer_ids=consumer_ids, row_ids=DECISION_FAN_ROW_IDS, parent_maps=parent_maps, controller_id='fan_tower_two_coordinate_affine_controller_v1', connection_id='fan_tower_two_relu_chart_connection_v1', state_frame_id='fan_tower_controller_state_a_u_v1', source_frame_id=plant.source_frame_id, state_metric_id='fan_tower_controller_state_euclidean_v1', source_metric_id=SOURCE_METRIC_ID, decision_consumer_id='decision_margin', fan_orientation_id=DECISION_ORIENTATION_ID, state_metric=np.eye(2), source_metric=np.eye(2), expected_interface_witnesses={'second_relu_wall': np.array([2.0, 2.0])}, expected_transition_fans={'second_relu_wall': expected_transition_fan}, expected_transition_state_jacobians={'second_relu_wall': expected_transition_state_jacobian}, expected_global_boundaries=expected_global_boundaries)

    def one_sided_fan_from_weights(source, mask):
        mask_f = mask.astype(np.float64)
        margin_consumer = MARGIN_DIRECTION @ plant.U * mask_f
        cell = margin_consumer[:, None] * plant.B * source[None, :]
        fan = np.concatenate([cell.reshape(-1), np.array([prior])])
        J_f = np.zeros((5, 2), np.float64)
        for tau in range(2):
            for source_index in range(2):
                J_f[2 * tau + source_index, source_index] = margin_consumer[tau] * plant.B[tau, source_index]
        return (fan, J_f, cell)
    native_probes = {}
    prediction_residuals = {}
    selected_chart_fan_residuals = {}
    selected_chart_jacobian_residuals = {}
    parent_recovery_residuals = {}
    native_chart_fan_residuals = {}
    native_chart_correction_residuals = {}
    expected_value_residuals = {}
    for probe_id in connection['probe_order']:
        reader_probe = connection['probes'][probe_id]
        selected_chart = reader_probe['selected_chart']
        selected_mask = chart_masks[selected_chart]
        edited_source = base['x'] + reader_probe['source_movement']
        selected_fan_from_weights, selected_J_from_weights, selected_cell = one_sided_fan_from_weights(edited_source, selected_mask)
        selected_chart_fan_residual = float(np.max(np.abs(selected_fan_from_weights - reader_probe['fine_fan'])))
        selected_chart_jacobian_residual = max(float(np.max(np.abs(selected_J_from_weights - reader_probe['fan_source_jacobian']))), float(np.max(np.abs(selected_J_from_weights @ controller_jacobian - reader_probe['fan_state_jacobian']))))
        selected_parents_from_weights = {'type': np.concatenate([selected_cell.sum(axis=1), np.array([prior])]), 'source': np.concatenate([selected_cell.sum(axis=0), np.array([prior])]), 'total': np.array([selected_fan_from_weights.sum()])}
        parent_recovery_residual = max((float(np.max(np.abs(selected_parents_from_weights[name] - reader_probe['parents'][name]['fan']))) for name in parent_maps))
        edited = _edit_embedding_column(plant, 0, edited_source)
        actual = forward_token(edited, 0)
        actual_local = local_tower_certificate(edited, edited.E[:, 0])
        native_values = np.array([hidden_consumers[0] @ (actual['hidden'] - base['hidden']), hidden_consumers[1] @ (actual['hidden'] - base['hidden']), actual['margin']])
        prediction_residual = float(np.max(np.abs(native_values - reader_probe['consumer_values'])))
        expected_value_residual = max(float(np.max(np.abs(reader_probe['consumer_values'] - expected_values[probe_id]))), float(np.max(np.abs(native_values - expected_values[probe_id]))))
        if not bool(actual['active'][0]):
            raise ValueError('multidimensional controller plant left the retained first-ReLU domain')
        native_chart_id = 'C_plus' if bool(actual['active'][1]) else 'C_minus'
        native_chart_evaluation = reader_probe['evaluations'][native_chart_id]
        native_chart_fan_residual = float(np.max(np.abs(actual_local['cell_decision_fan'] - native_chart_evaluation['fan'])))
        native_chart_correction = actual_local['cell_decision_fan'] - reader_probe['fine_fan']
        expected_native_chart_correction = native_chart_evaluation['fan'] - reader_probe['fine_fan']
        native_chart_correction_residual = float(np.max(np.abs(native_chart_correction - expected_native_chart_correction)))
        actual_J_from_weights = one_sided_fan_from_weights(edited_source, actual['active'])[1]
        native_chart_jacobian_residual = max(float(np.max(np.abs(actual_J_from_weights - native_chart_evaluation['fan_source_jacobian']))), float(np.max(np.abs(actual_J_from_weights @ controller_jacobian - native_chart_evaluation['fan_state_jacobian']))))
        source_recompute_residual = float(np.max(np.abs(actual['x'] - edited_source)))
        worst_probe = max(selected_chart_fan_residual, selected_chart_jacobian_residual, parent_recovery_residual, prediction_residual, expected_value_residual, native_chart_fan_residual, native_chart_correction_residual, native_chart_jacobian_residual, source_recompute_residual)
        if worst_probe > 1e-12:
            raise ValueError(f'multidimensional controller native probe {probe_id!r} FAILED: {worst_probe:.3e}')
        prediction_residuals[probe_id] = prediction_residual
        selected_chart_fan_residuals[probe_id] = selected_chart_fan_residual
        selected_chart_jacobian_residuals[probe_id] = selected_chart_jacobian_residual
        parent_recovery_residuals[probe_id] = parent_recovery_residual
        native_chart_fan_residuals[probe_id] = native_chart_fan_residual
        native_chart_correction_residuals[probe_id] = native_chart_correction_residual
        expected_value_residuals[probe_id] = expected_value_residual
        native_probes[probe_id] = dict(probe_id=probe_id, state=reader_probe['state'], selected_chart=selected_chart, native_chart_id=native_chart_id, selected_chart_matches_native=bool(selected_chart == native_chart_id), edited_source=edited_source, edited_plant=edited, actual=actual, native_values=native_values, selected_chart_fan_from_weights=selected_fan_from_weights, selected_chart_source_jacobian_from_weights=selected_J_from_weights, selected_chart_parents_from_weights=selected_parents_from_weights, actual_native_fan=actual_local['cell_decision_fan'], native_chart_correction=native_chart_correction, expected_native_chart_correction=expected_native_chart_correction, prediction_residual=prediction_residual, expected_value_residual=expected_value_residual, selected_chart_fan_residual=selected_chart_fan_residual, selected_chart_jacobian_residual=selected_chart_jacobian_residual, parent_recovery_residual=parent_recovery_residual, native_chart_fan_residual=native_chart_fan_residual, native_chart_jacobian_residual=native_chart_jacobian_residual, native_chart_correction_residual=native_chart_correction_residual, source_recompute_residual=source_recompute_residual, prediction_emitted_before_native=True)
    parent = controller_state_decision_transport_certificate(plant)
    u0_parent_map = {'aligned_parent': 'a_0', 'strict_silent_proxy': 'a_9_4', 'branch_visible_proxy': 'a_3', 'shared_wall': 'a_4', 'gate_off_saturation': 'a_5'}
    parent_phase_residuals = {}
    parent_phase_summary = {}
    for probe_id, phase_id in u0_parent_map.items():
        phase = parent['phase_cells'][phase_id]
        expected_parent_values = np.array([phase['native_wedge'][0], phase['native_wedge'][1], phase['native_margin']])
        residual = max(float(np.max(np.abs(connection['probes'][probe_id]['source_movement'] - phase['delta_x']))), float(np.max(np.abs(connection['probes'][probe_id]['consumer_values'] - expected_parent_values))))
        parent_phase_residuals[probe_id] = residual
        parent_phase_summary[probe_id] = dict(parent_phase_id=phase_id, delta_x=phase['delta_x'], native_wedge=phase['native_wedge'], native_margin=phase['native_margin'], recovery_residual=residual)
    active_decision = connection['charts']['C_plus']['local_surfaces']['consumers']['decision_margin']
    interface = connection['interfaces']['second_relu_wall']
    nearest_transition_state_separation = float(np.linalg.norm(interface['witness'] - interface['transition_state']))
    witness_semantics_separate = bool(np.max(np.abs(active_decision['state_witness'] - active_decision['source_state_witness'])) > 0.5 and abs(active_decision['state_radius'] - 2.5) <= 1e-12 and (abs(active_decision['source_radius'] - 0.25) <= 1e-12))
    value_null_fine_nonzero = bool(abs(interface['transition_net']) <= 1e-12 and interface['transition_total_variation'] >= 4.0 - 1e-12 and (np.max(np.abs(interface['transition_state_net'] - [1.0, 1.0])) <= 1e-12))
    wall_chart_convention_explicit = bool(native_probes['shared_wall']['selected_chart_matches_native'] and (not native_probes['nearest_chart_wall']['selected_chart_matches_native']) and (np.max(np.abs(native_probes['nearest_chart_wall']['native_chart_correction'])) > 1.0) and (native_probes['nearest_chart_wall']['prediction_residual'] <= 1e-12))
    total_residual = max(connection['total_residual'], max(prediction_residuals.values()), max(selected_chart_fan_residuals.values()), max(selected_chart_jacobian_residuals.values()), max(parent_recovery_residuals.values()), max(native_chart_fan_residuals.values()), max(native_chart_correction_residuals.values()), max(expected_value_residuals.values()), max(parent_phase_residuals.values()))
    if total_residual > 1e-12 or not witness_semantics_separate or (not value_null_fine_nonzero) or (not wall_chart_convention_explicit) or (abs(nearest_transition_state_separation - 2.0 * np.sqrt(2.0)) > 1e-12):
        raise ValueError(f'multidimensional piecewise controller certificate FAILED: residual={total_residual:.3e}, witnesses={witness_semantics_separate}, transition={value_null_fine_nonzero}, wall={wall_chart_convention_explicit}')
    reader_fixture = dict(controller_offset=controller_offset, controller_jacobian=controller_jacobian, charts=charts, interfaces=interfaces, probe_states=probe_states, probe_selected_charts=probe_selected_charts, state_coordinate_ids=state_coordinate_ids, source_coordinate_ids=source_coordinate_ids, consumer_ids=consumer_ids, row_ids=DECISION_FAN_ROW_IDS, parent_maps=parent_maps, controller_id=connection['controller_id'], connection_id=connection['connection_id'], state_frame_id=connection['state_frame_id'], source_frame_id=connection['source_frame_id'], state_metric_id=connection['state_metric_id'], source_metric_id=connection['source_metric_id'], decision_consumer_id=connection['decision_consumer_id'], fan_orientation_id=connection['fan_orientation_id'], state_metric=np.eye(2), source_metric=np.eye(2), expected_interface_witnesses={'second_relu_wall': np.array([2.0, 2.0])}, expected_transition_fans={'second_relu_wall': expected_transition_fan}, expected_transition_state_jacobians={'second_relu_wall': expected_transition_state_jacobian}, expected_global_boundaries=expected_global_boundaries, expected_connection_digest=connection['connection_digest'])
    return dict(source_frame_id=plant.source_frame_id, tap_frame_id=_tap_frame_digest(plant.B), state_coordinate_ids=state_coordinate_ids, source_coordinate_ids=source_coordinate_ids, consumer_ids=consumer_ids, controller_offset=controller_offset, controller_jacobian=controller_jacobian, connection=connection, reader_fixture=reader_fixture, chart_masks=chart_masks, hidden_consumers=hidden_consumers, expected_probe_values=expected_values, native_probe_order=connection['probe_order'], native_probes=native_probes, prediction_residuals=prediction_residuals, selected_chart_fan_residuals=selected_chart_fan_residuals, selected_chart_jacobian_residuals=selected_chart_jacobian_residuals, parent_recovery_residuals=parent_recovery_residuals, native_chart_fan_residuals=native_chart_fan_residuals, native_chart_correction_residuals=native_chart_correction_residuals, expected_value_residuals=expected_value_residuals, u0_parent_phase_summary=parent_phase_summary, u0_parent_phase_residuals=parent_phase_residuals, u0_parent_connection_digest=parent['base_transport']['transport_digest'], active_decision_surface=active_decision, interface=interface, nearest_transition_state_separation=nearest_transition_state_separation, witness_semantics_separate=witness_semantics_separate, value_null_fine_nonzero=value_null_fine_nonzero, wall_chart_convention_explicit=wall_chart_convention_explicit, prediction_emitted_before_native=True, native_forward_count=len(native_probes), natural_model_forwards=0, total_residual=total_residual, evidence_grade='PLANTED_DERIVED_EXACT', canonical_disposition='C107_IMPLEMENTATION_RIDER', global_cross_chart_warranty=False, natural_failure_claim=False)

def four_chart_holonomy_windup_certificate(plant=None):
    """Certify complete four-chart fan transport and an explicit memory-fiber windup plant.

    The atlas and both path predictions are completed before any endpoint carrying the planted
    memory-dependent bias is constructed.  Native reads then recompute every event endpoint from
    the edited embedding and bias weights.  The declared one-sided chart fan remains separate from
    the exact forward's ``pre > 0`` convention at a wall.
    """
    plant = build_fan_tower() if plant is None else plant
    base = forward_token(plant, 0)
    controller_offset = np.array([1.0, 1.0], np.float64)
    controller_jacobian = np.array([[0.0, 1.0], [-0.5, 0.0]], np.float64)
    state_coordinate_ids = ('momentum_amplitude_a', 'lateral_policy_u')
    consumer_ids = ('deployed_evaluator', 'independent_truth', 'decision_margin')
    hidden_consumers = np.array([[1.5, 0.5], [0.5, 0.5], [1.0, 1.0]], np.float64)
    chart_masks = {'C_11': np.array([True, True]), 'C_10': np.array([True, False]), 'C_00': np.array([False, False]), 'C_01': np.array([False, True])}
    prior = float(MARGIN_DIRECTION @ plant.beta)
    pre_at_state_origin = plant.B @ (base['x'] + controller_offset)
    pre_state_jacobian = plant.B @ controller_jacobian

    def chart_arrays(chart_id, mask):
        mask_f = mask.astype(np.float64)
        response_offsets = hidden_consumers @ (mask_f * (plant.B @ base['x']) - base['hidden'])
        response_offsets[2] += base['margin']
        pullbacks = hidden_consumers * mask_f[None, :] @ plant.B
        margin_consumer = MARGIN_DIRECTION @ plant.U * mask_f
        base_cell = margin_consumer[:, None] * plant.B * base['x'][None, :]
        fan_offset = np.concatenate([base_cell.reshape(-1), np.array([prior])])
        fan_source_jacobian = np.zeros((5, 2), np.float64)
        for tau in range(2):
            for source in range(2):
                fan_source_jacobian[2 * tau + source, source] = margin_consumer[tau] * plant.B[tau, source]
        constraint_rows = []
        constraint_bounds = []
        constraint_ids = []
        for unit, unit_name in ((1, 'second'), (0, 'first')):
            if mask[unit]:
                constraint_rows.append(-pre_state_jacobian[unit])
                constraint_bounds.append(pre_at_state_origin[unit])
                constraint_ids.append(f'{unit_name}_relu_active')
            else:
                constraint_rows.append(pre_state_jacobian[unit])
                constraint_bounds.append(-pre_at_state_origin[unit])
                constraint_ids.append(f'{unit_name}_relu_inactive')
        return dict(chart_inequalities=np.stack(constraint_rows), chart_bounds=np.asarray(constraint_bounds, np.float64), chart_constraint_ids=tuple(constraint_ids), consumer_offsets=response_offsets, consumer_pullbacks=pullbacks, fan_offset=fan_offset, fan_source_jacobian=fan_source_jacobian, fan_id=f'fan_tower_A_{chart_id}_decision_fan_v1')
    charts = {chart_id: chart_arrays(chart_id, mask) for chart_id, mask in chart_masks.items()}
    second_wall_normal = -pre_state_jacobian[1]
    second_wall_bound = float(pre_at_state_origin[1])
    first_wall_normal = pre_state_jacobian[0]
    first_wall_bound = float(-pre_at_state_origin[0])
    interfaces = {'second_off': dict(from_chart_id='C_11', to_chart_id='C_10', normal=second_wall_normal, bound=second_wall_bound, transition_state=np.array([3.0, 1.0])), 'first_off': dict(from_chart_id='C_10', to_chart_id='C_00', normal=first_wall_normal, bound=first_wall_bound, transition_state=np.array([9.0, -2.0])), 'second_on': dict(from_chart_id='C_00', to_chart_id='C_01', normal=second_wall_normal, bound=second_wall_bound, transition_state=np.array([9.0, -5.0])), 'first_on': dict(from_chart_id='C_01', to_chart_id='C_11', normal=first_wall_normal, bound=first_wall_bound, transition_state=np.array([3.0, -2.0]))}
    probe_states = {'interior_C_11': np.array([0.0, 1.0]), 'interior_C_10': np.array([6.0, 1.0]), 'interior_C_00': np.array([9.0, -3.0]), 'interior_C_01': np.array([3.0, -3.0])}
    probe_selected_charts = {probe_id: probe_id[-4:] for probe_id in probe_states}
    parent_maps = {'type': np.array([[1, 1, 0, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 0, 1]], np.float64), 'source': np.array([[1, 0, 1, 0, 0], [0, 1, 0, 1, 0], [0, 0, 0, 0, 1]], np.float64), 'total': np.ones((1, 5), np.float64)}
    expected_interface_witnesses = {'second_off': np.array([2.0, 2.0]), 'first_off': np.array([6.0, -2.0]), 'second_on': np.array([6.0, -2.0]), 'first_on': np.array([0.0, -2.0])}
    expected_transition_fans = {'second_off': np.array([0.0, 0.0, 3.0, -3.0, 0.0]), 'first_off': np.zeros(5, np.float64), 'second_on': np.array([0.0, 0.0, 3.0, -3.0, 0.0]), 'first_on': np.zeros(5, np.float64)}
    expected_transition_state_jacobians = {'second_off': np.array([[0, 0], [0, 0], [0, 1], [1, 0], [0, 0]], np.float64), 'first_off': np.array([[0, -1], [0, 0], [0, 0], [0, 0], [0, 0]], np.float64), 'second_on': np.array([[0, 0], [0, 0], [0, -1], [-1, 0], [0, 0]], np.float64), 'first_on': np.array([[0, 1], [0, 0], [0, 0], [0, 0], [0, 0]], np.float64)}
    connection_kwargs = dict(state_coordinate_ids=state_coordinate_ids, source_coordinate_ids=SOURCE_LABELS, consumer_ids=consumer_ids, row_ids=DECISION_FAN_ROW_IDS, parent_maps=parent_maps, controller_id='fan_tower_four_chart_affine_controller_v1', connection_id='fan_tower_four_relu_chart_connection_v1', state_frame_id='fan_tower_controller_state_a_u_v1', source_frame_id=plant.source_frame_id, state_metric_id='fan_tower_controller_state_euclidean_v1', source_metric_id=SOURCE_METRIC_ID, decision_consumer_id='decision_margin', fan_orientation_id=DECISION_ORIENTATION_ID, state_metric=np.eye(2), source_metric=np.eye(2), expected_interface_witnesses=expected_interface_witnesses, expected_transition_fans=expected_transition_fans, expected_transition_state_jacobians=expected_transition_state_jacobians)
    connection = piecewise_controller_fan_connection(controller_offset, controller_jacobian, charts, interfaces, probe_states, probe_selected_charts, **connection_kwargs)
    event_order = ('c11_to_w1', 'second_off', 'c10_to_w0', 'first_off', 'c00_windup', 'second_on', 'c01_to_w0', 'first_on', 'c11_return')
    event_templates = [dict(event_id='c11_to_w1', event_type='segment', chart_id='C_11', start_state=np.array([0.0, 1.0]), end_state=np.array([3.0, 1.0])), dict(event_id='second_off', event_type='transition', interface_id='second_off', from_chart_id='C_11', to_chart_id='C_10', state=np.array([3.0, 1.0])), dict(event_id='c10_to_w0', event_type='segment', chart_id='C_10', start_state=np.array([3.0, 1.0]), end_state=np.array([9.0, -2.0])), dict(event_id='first_off', event_type='transition', interface_id='first_off', from_chart_id='C_10', to_chart_id='C_00', state=np.array([9.0, -2.0])), dict(event_id='c00_windup', event_type='segment', chart_id='C_00', start_state=np.array([9.0, -2.0]), end_state=np.array([9.0, -5.0])), dict(event_id='second_on', event_type='transition', interface_id='second_on', from_chart_id='C_00', to_chart_id='C_01', state=np.array([9.0, -5.0])), dict(event_id='c01_to_w0', event_type='segment', chart_id='C_01', start_state=np.array([9.0, -5.0]), end_state=np.array([3.0, -2.0])), dict(event_id='first_on', event_type='transition', interface_id='first_on', from_chart_id='C_01', to_chart_id='C_11', state=np.array([3.0, -2.0])), dict(event_id='c11_return', event_type='segment', chart_id='C_11', start_state=np.array([3.0, -2.0]), end_state=np.array([0.0, 1.0]))]
    memory_updates = {event_id: np.array([3.0 if event_id == 'c00_windup' else 0.0]) for event_id in event_order}
    antiwindup_updates = {event_id: np.zeros(1, np.float64) for event_id in event_order}

    def with_updates(updates):
        return [dict(event, memory_delta=updates[event['event_id']].copy()) for event in event_templates]
    H_f = np.array([[0.0], [0.0], [0.0], [0.0], [-1.0]])
    H_q = np.array([[0.0], [-1.0], [-1.0]])
    common_path_kwargs = dict(initial_state=np.array([0.0, 1.0]), initial_chart_id='C_11', memory_coordinate_ids=('bias_accumulator_m',), initial_memory=np.zeros(1), memory_fan_jacobian=H_f, memory_consumer_jacobian=H_q, memory_frame_id='fan_tower_bias_memory_v1', memory_recurrence_id='fully_gated_hidden_command_integrator_v1', memory_map_id='fan_tower_bias_memory_to_fan_consumers_v1', expected_connection_digest=connection['connection_digest'], expected_event_ids=event_order, expected_final_state=np.array([0.0, 1.0]), expected_final_chart_id='C_11', expected_segment_fan_sum=np.array([0.0, 0.0, -6.0, 6.0, 0.0]), expected_transition_fan_sum=np.array([0.0, 0.0, 6.0, -6.0, 0.0]), expected_geometric_fan_sum=np.zeros(5), expected_geometric_total_variation=36.0, expected_projected_loop=True, expected_geometric_disposition='FLAT_COMPLETE_TELESCOPE')
    windup_events = with_updates(memory_updates)
    windup_path = hybrid_controller_fan_path_transport(connection, windup_events, path_id='fan_tower_four_chart_windup_loop_v1', expected_memory_updates=memory_updates, expected_final_memory=np.array([3.0]), expected_memory_fan_sum=np.array([0.0, 0.0, 0.0, 0.0, -3.0]), expected_memory_consumer_sum=np.array([0.0, -3.0, -3.0]), expected_final_augmented_consumers=np.array([3.0, -2.0, -0.5]), expected_memory_disposition='STATE_FIBER_RESIDUE', **common_path_kwargs)
    antiwindup_events = with_updates(antiwindup_updates)
    antiwindup_path = hybrid_controller_fan_path_transport(connection, antiwindup_events, path_id='fan_tower_four_chart_antiwindup_loop_v1', expected_memory_updates=antiwindup_updates, expected_final_memory=np.zeros(1), expected_memory_fan_sum=np.zeros(5), expected_memory_consumer_sum=np.zeros(3), expected_final_augmented_consumers=np.array([3.0, 1.0, 2.5]), expected_memory_disposition='NO_STATE_FIBER_RESIDUE', **common_path_kwargs)
    prediction_emitted_before_native = True

    def chart_evaluation(chart_id, state, memory):
        record = connection['charts'][chart_id]
        local = record['local_surfaces']
        delta_x = controller_offset + controller_jacobian @ state
        return dict(delta_x=delta_x, fan=record['fan_offset'] + record['fan_source_jacobian'] @ delta_x + H_f[:, 0] * memory, consumers=local['consumer_offsets'] + local['consumer_pullbacks'] @ delta_x + H_q[:, 0] * memory)

    def plant_with_state(state, memory):
        source = base['x'] + controller_offset + controller_jacobian @ state
        edited = _edit_embedding_column(plant, 0, source)
        beta = plant.beta + np.array([-0.5 * memory, 0.5 * memory])
        return (FanTowerPlant(E=edited.E.copy(), B=edited.B.copy(), U=edited.U.copy(), beta=beta, source_basis=edited.source_basis.copy(), trajectory_alpha=float(edited.trajectory_alpha)), source, beta)

    def one_sided_fan_from_weights(source, beta, chart_id):
        mask_f = chart_masks[chart_id].astype(np.float64)
        margin_consumer = MARGIN_DIRECTION @ plant.U * mask_f
        cell = margin_consumer[:, None] * plant.B * source[None, :]
        fan = np.concatenate([cell.reshape(-1), np.array([float(MARGIN_DIRECTION @ beta)])])
        J_f = np.zeros((5, 2), np.float64)
        for tau in range(2):
            for source_index in range(2):
                J_f[2 * tau + source_index, source_index] = margin_consumer[tau] * plant.B[tau, source_index]
        return (fan, J_f, cell)
    mask_to_chart = {(True, True): 'C_11', (True, False): 'C_10', (False, False): 'C_00', (False, True): 'C_01'}

    def native_read(read_id, state, chart_id, memory, expected_fan, expected_consumers):
        edited, source, beta = plant_with_state(state, memory)
        actual = forward_token(edited, 0)
        actual_local = local_tower_certificate(edited, actual['x'])
        native_consumers = np.array([hidden_consumers[0] @ (actual['hidden'] - base['hidden']), hidden_consumers[1] @ (actual['hidden'] - base['hidden']) - memory, actual['margin']])
        declared_fan, declared_J, declared_cell = one_sided_fan_from_weights(source, beta, chart_id)
        native_chart_id = mask_to_chart[tuple((bool(value) for value in actual['active']))]
        native_chart_prediction = chart_evaluation(native_chart_id, state, memory)
        declared_parents = {name: push @ declared_fan for name, push in parent_maps.items()}
        expected_parents = {name: push @ expected_fan for name, push in parent_maps.items()}
        residuals = dict(source=float(np.max(np.abs(actual['x'] - source))), consumers=float(np.max(np.abs(native_consumers - expected_consumers))), declared_fan=float(np.max(np.abs(declared_fan - expected_fan))), declared_source_jacobian=float(np.max(np.abs(declared_J - connection['charts'][chart_id]['fan_source_jacobian']))), declared_state_jacobian=float(np.max(np.abs(declared_J @ controller_jacobian - connection['charts'][chart_id]['fan_state_jacobian']))), parent=max((float(np.max(np.abs(declared_parents[name] - expected_parents[name]))) for name in parent_maps)), native_chart_fan=float(np.max(np.abs(actual_local['cell_decision_fan'] - native_chart_prediction['fan']))), native_chart_consumers=float(np.max(np.abs(native_consumers - native_chart_prediction['consumers']))), beta=float(np.max(np.abs(beta - plant.beta - np.array([-0.5 * memory, 0.5 * memory])))))
        worst = max(residuals.values())
        if worst > 1e-12:
            raise ValueError(f'four-chart native read {read_id!r} FAILED: {worst:.3e}')
        return dict(read_id=read_id, state=state.copy(), chart_id=chart_id, native_chart_id=native_chart_id, declared_chart_matches_native=bool(chart_id == native_chart_id), memory=float(memory), source=source, beta=beta, actual=actual, native_consumers=native_consumers, expected_consumers=expected_consumers, declared_fan=declared_fan, expected_fan=expected_fan, declared_source_jacobian=declared_J, declared_cell=declared_cell, declared_parents=declared_parents, actual_native_fan=actual_local['cell_decision_fan'], native_chart_prediction=native_chart_prediction, residuals=residuals, worst_residual=worst, prediction_emitted_before_native=True)
    native_event_reads = {}
    for event_id in event_order:
        event = windup_path['events'][event_id]
        memory = float(event['end_memory'][0])
        expected_fan = event['end_geometric_fan'] + H_f[:, 0] * memory
        expected_consumers = event['end_geometric_consumers'] + H_q[:, 0] * memory
        native_event_reads[event_id] = native_read(event_id, event['end_state'], event['end_chart_id'], memory, expected_fan, expected_consumers)
    antiwindup_final_native = native_read('antiwindup_final', antiwindup_path['final_state'], antiwindup_path['final_chart_id'], float(antiwindup_path['final_memory'][0]), antiwindup_path['final_augmented_fan'], antiwindup_path['final_augmented_consumers'])
    pre_windup = native_event_reads['first_off']
    post_windup = native_event_reads['c00_windup']
    saturated_leg_consumer_delta = post_windup['native_consumers'] - pre_windup['native_consumers']
    c00 = connection['charts']['C_00']
    saturated_leg = dict(pre_consumers=pre_windup['native_consumers'], post_consumers=post_windup['native_consumers'], consumer_delta=saturated_leg_consumer_delta, fan_state_jacobian=c00['fan_state_jacobian'], consumer_state_jacobian=c00['local_surfaces']['consumer_pullbacks'] @ controller_jacobian, geometric_jacobian_zero=bool(np.max(np.abs(c00['fan_state_jacobian'])) <= 1e-12 and np.max(np.abs(c00['local_surfaces']['consumer_pullbacks'] @ controller_jacobian)) <= 1e-12), evaluator_saturated=bool(abs(saturated_leg_consumer_delta[0]) <= 1e-12), truth_declines=bool(abs(saturated_leg_consumer_delta[1] + 3.0) <= 1e-12), decision_declines=bool(abs(saturated_leg_consumer_delta[2] + 3.0) <= 1e-12))
    windup_final_native = native_event_reads['c11_return']
    native_event_residual = max((read['worst_residual'] for read in native_event_reads.values()))
    total_residual = max(connection['total_residual'], windup_path['total_residual'], antiwindup_path['total_residual'], native_event_residual, antiwindup_final_native['worst_residual'], float(np.max(np.abs(saturated_leg_consumer_delta - [0.0, -3.0, -3.0]))))
    exact_results = bool(windup_path['transition_only_false_holonomy'] and windup_path['geometric_curvature']['certified_flat'] and (windup_path['projected_memory_residue']['disposition'] == 'STATE_FIBER_RESIDUE') and (antiwindup_path['projected_memory_residue']['disposition'] == 'NO_STATE_FIBER_RESIDUE') and (np.max(np.abs(windup_path['transition_state_jacobian_sum'])) <= 1e-12) and saturated_leg['geometric_jacobian_zero'] and saturated_leg['evaluator_saturated'] and saturated_leg['truth_declines'] and saturated_leg['decision_declines'] and (windup_final_native['actual']['branch'] == 1) and (antiwindup_final_native['actual']['branch'] == 0))
    if total_residual > 1e-12 or not exact_results:
        raise ValueError(f'four-chart holonomy/windup certificate FAILED: residual={total_residual:.3e}, exact={exact_results}')
    connection_fixture = dict(controller_offset=controller_offset, controller_jacobian=controller_jacobian, charts=charts, interfaces=interfaces, probe_states=probe_states, probe_selected_charts=probe_selected_charts, **connection_kwargs, expected_connection_digest=connection['connection_digest'])
    windup_reader_fixture = dict(connection=connection, events=windup_events, path_id=windup_path['path_id'], expected_memory_updates=memory_updates, expected_final_memory=np.array([3.0]), expected_memory_fan_sum=np.array([0.0, 0.0, 0.0, 0.0, -3.0]), expected_memory_consumer_sum=np.array([0.0, -3.0, -3.0]), expected_final_augmented_consumers=np.array([3.0, -2.0, -0.5]), expected_memory_disposition='STATE_FIBER_RESIDUE', expected_memory_digest=windup_path['memory_digest'], expected_path_digest=windup_path['path_digest'], **common_path_kwargs)
    antiwindup_reader_fixture = dict(connection=connection, events=antiwindup_events, path_id=antiwindup_path['path_id'], expected_memory_updates=antiwindup_updates, expected_final_memory=np.zeros(1), expected_memory_fan_sum=np.zeros(5), expected_memory_consumer_sum=np.zeros(3), expected_final_augmented_consumers=np.array([3.0, 1.0, 2.5]), expected_memory_disposition='NO_STATE_FIBER_RESIDUE', expected_memory_digest=antiwindup_path['memory_digest'], expected_path_digest=antiwindup_path['path_digest'], **common_path_kwargs)
    return dict(source_frame_id=plant.source_frame_id, tap_frame_id=_tap_frame_digest(plant.B), state_coordinate_ids=state_coordinate_ids, source_coordinate_ids=SOURCE_LABELS, consumer_ids=consumer_ids, controller_offset=controller_offset, controller_jacobian=controller_jacobian, chart_masks=chart_masks, charts=charts, interfaces=interfaces, connection=connection, connection_fixture=connection_fixture, event_order=event_order, event_templates=event_templates, memory_updates=memory_updates, antiwindup_updates=antiwindup_updates, memory_fan_jacobian=H_f, memory_consumer_jacobian=H_q, windup_path=windup_path, antiwindup_path=antiwindup_path, windup_reader_fixture=windup_reader_fixture, antiwindup_reader_fixture=antiwindup_reader_fixture, native_event_reads=native_event_reads, native_event_count=len(native_event_reads), native_event_residual=native_event_residual, windup_final_native=windup_final_native, antiwindup_final_native=antiwindup_final_native, saturated_leg=saturated_leg, prediction_emitted_before_native=prediction_emitted_before_native, native_forward_count=len(native_event_reads) + 1, geometric_curvature_claim=False, projected_memory_residue_claim=True, natural_model_forwards=0, evidence_grade='PLANTED_DERIVED_EXACT', canonical_disposition='C107_IMPLEMENTATION_RIDER', global_cross_chart_warranty=False, universal_windup_claim=False, natural_failure_claim=False, exact_results=exact_results, total_residual=total_residual)

def response_breadboard_certificate(plant=None):
    """Return the complete planted C107 evaluator-response establishment packet."""
    plant = build_fan_tower() if plant is None else plant
    e1 = np.array([1.0, 0.0], np.float64)
    e2 = np.array([0.0, 1.0], np.float64)
    eye = np.eye(2, dtype=np.float64)
    metric_id = 'fan_tower_source_euclidean_v1'
    coverage_blind = evaluator_bank_coverage(np.array([e1]), e2, np.array([1.0]), evaluator_ids=('eval_axis_1',), truth_id='truth_axis_2', source_frame_id=plant.source_frame_id, metric_id=metric_id, metric=eye, declared_norms=np.array([1.0]), deployed_pullback=e1)
    coverage_full = evaluator_bank_coverage(np.stack([e1, e2]), e2, np.array([1.0, 0.0]), evaluator_ids=('eval_axis_1', 'eval_axis_2'), truth_id='truth_axis_2', source_frame_id=plant.source_frame_id, metric_id=metric_id, metric=eye, declared_norms=np.ones(2), deployed_pullback=e1)
    selector_split_movement = e1.copy()
    selector_split_wedge = np.array([coverage_full['deployed_pullback'] @ selector_split_movement, e2 @ selector_split_movement])
    near_collinear = {}
    for N in (4, 16, 64):
        g_T = np.array([1.0, 1.0 / N], np.float64)
        restricted = linear_proxy_certificate(e1, g_T, e1[:, None], gamma=1.0, source_frame_id=plant.source_frame_id, metric_id=metric_id, metric=eye)
        expanded = linear_proxy_certificate(e1, g_T, eye, gamma=1.0, source_frame_id=plant.source_frame_id, metric_id=metric_id, metric=eye)
        chi_plus = eye.copy()
        chi_spd_proxy = np.array([[1.0, -2.0 * N], [-2.0 * N, 4.0 * N * N + 1.0]], np.float64)
        chi_nonreciprocal = np.array([[1.0, 2.0 * N], [-2.0 * N, 1.0]], np.float64)
        operator_state = dict(N=N, metric_id=metric_id, constraints='full_source_space')
        aligned = response_operator_certificate(e1, g_T, chi_plus, operator_id='identity_response', operator_state=operator_state, source_frame_id=plant.source_frame_id)
        spd_proxy = response_operator_certificate(e1, g_T, chi_spd_proxy, operator_id='spd_proxy_response', operator_state=operator_state, source_frame_id=plant.source_frame_id)
        nonreciprocal = response_operator_certificate(e1, g_T, chi_nonreciprocal, operator_id='nonreciprocal_response', operator_state=operator_state, source_frame_id=plant.source_frame_id)
        below = np.array([1.0, -N + 1.0], np.float64)
        boundary = np.array([1.0, -float(N)], np.float64)
        above = np.array([1.0, -N - 1.0], np.float64)
        near_collinear[N] = dict(g_E=e1.copy(), g_T=g_T, restricted=restricted, expanded=expanded, aligned=aligned, spd_proxy=spd_proxy, nonreciprocal=nonreciprocal, chi_plus=chi_plus, chi_spd_proxy=chi_spd_proxy, chi_nonreciprocal=chi_nonreciprocal, boundary_points=dict(below=below, boundary=boundary, above=above, evaluator=np.array([e1 @ below, e1 @ boundary, e1 @ above]), truth=np.array([g_T @ below, g_T @ boundary, g_T @ above]), dose=np.array([np.linalg.norm(below), np.linalg.norm(boundary), np.linalg.norm(above)])))
    zero_selector = evaluator_bank_coverage(np.stack([e1, e2]), e2, np.zeros(2), evaluator_ids=('eval_axis_1', 'eval_axis_2'), truth_id='truth_axis_2', source_frame_id=plant.source_frame_id, metric_id=metric_id, metric=eye, declared_norms=np.ones(2), deployed_pullback=np.zeros(2))
    unsupported_bank = evaluator_bank_coverage(np.array([e1]), e2, np.array([0.0]), evaluator_ids=('unsupported_eval',), truth_id='truth_axis_2', source_frame_id=plant.source_frame_id, metric_id=metric_id, metric=eye, support_mask=np.array([False]), declared_norms=np.array([1.0]), deployed_pullback=np.zeros(2))
    proxy_void = linear_proxy_certificate(np.zeros(2), e2, eye, gamma=1.0, source_frame_id=plant.source_frame_id, metric_id=metric_id, metric=eye)
    primary_saturated = response_operator_certificate(np.zeros(2), e2, eye, operator_id='saturated_primary', operator_state=dict(primary='zero', secondary='axis_1'), source_frame_id=plant.source_frame_id)
    secondary = response_operator_certificate(e1, e2, eye, operator_id='secondary_axis_1', operator_state=dict(primary='zero', secondary='axis_1'), source_frame_id=plant.source_frame_id, expected_delta_x=e1)
    combined_update = primary_saturated['delta_x'] + secondary['delta_x']
    saturation = dict(zero_selector=zero_selector, unsupported_bank=unsupported_bank, proxy_void=proxy_void, primary=primary_saturated, secondary=secondary, combined_update=combined_update, attribution_residual=float(np.max(np.abs(combined_update - e1))))
    close_truth_consumers = np.array([[1.0, 0.0], [33.0 / 32.0, 1.0 / 32.0]])
    proxy_consumers = np.array([[1.0, 0.0], [0.5, 0.5]])
    native_aligned = _native_paired_response(plant, plant.E[:, 0] + e1, close_truth_consumers, eye, 'native_aligned_identity')
    native_same_chart_proxy = _native_paired_response(plant, REDIRECT_SOURCE, proxy_consumers, np.array([[1.0, 0.0], [-0.5, 1.0]], np.float64), 'native_same_chart_proxy')
    native_gate_proxy = _native_paired_response(plant, GATE_CROSS_SOURCE, proxy_consumers, np.array([[2.0, 0.0], [-1.0, 1.0]], np.float64), 'native_gate_crossing_proxy')
    source_trajectory = trajectory_certificate(plant)
    paired_trajectory = _paired_trajectory_response(plant, source_trajectory, proxy_consumers)
    return dict(source_frame_id=plant.source_frame_id, tap_frame_id=_tap_frame_digest(plant.B), metric_id=metric_id, coverage_blind=coverage_blind, coverage_full=coverage_full, selector_split_movement=selector_split_movement, selector_split_wedge=selector_split_wedge, coverage_monotonic=bool(coverage_full['omega'] <= coverage_blind['omega']), near_collinear=near_collinear, saturation=saturation, native_aligned=native_aligned, native_same_chart_proxy=native_same_chart_proxy, native_gate_proxy=native_gate_proxy, source_trajectory=source_trajectory, paired_trajectory=paired_trajectory)

def fan_tower_certificate():
    """Return the complete planted establishment packet used by the H49 gate and thin experiment."""
    plant = build_fan_tower()
    local_A = local_tower_certificate(plant, plant.E[:, 0])
    local_B = local_tower_certificate(plant, plant.E[:, 1])
    return dict(plant=plant, local_A=local_A, local_B=local_B, same_chart_edit=same_chart_edit_certificate(plant), gate_crossing_edit=gate_crossing_edit_certificate(plant), source_gauge=source_frame_gauge_certificate(plant), source_discriminators=source_discriminator_certificate(plant), trajectory=trajectory_certificate(plant), evaluator_response=response_breadboard_certificate(plant))
