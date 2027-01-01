"""Pure-array evaluator/truth response and causal-state certificates (C107 implementation riders).

The paired-consumer geometry is local kinematics.  These readers add the missing declared objects:

* :func:`evaluator_bank_coverage` separates evaluator-bank truth coverage from scalar selection;
* :func:`linear_proxy_certificate` certifies the full-subspace positive-collinearity theorem and the
  exact minimum proxy dose in a declared quadratic movement metric;
* :func:`response_operator_certificate` applies a named response operator without assuming symmetry;
* :func:`source_to_decision_fan_transport` pulls C100's fixed-fan box and the physically reachable
  decision hyperplane into one declared source metric;
* :func:`affine_controller_surface_pullback` distinguishes state-nearest and source-nearest
  consumer boundaries on a multidimensional affine controller image;
* :func:`piecewise_controller_fan_connection` joins chart-local affine surfaces and complete
  decision fans with explicit value/Jacobian transition fans;
* :func:`hybrid_controller_fan_path_transport` transports those complete fans through ordered
  within-chart segments and interfaces while keeping optional memory-fiber residue separate from
  geometric loop residue;
* :func:`stateful_momentum_response` reconstructs a maximizing momentum recurrence and binds the
  next response to its complete history/state identity;
* :func:`evaluator_channel_response_fan` lifts a deployed scalar response into its ordered raw-
  evaluator, truth, objective, and optimizer-state fan;
* :func:`paired_consumer_fan` carries evaluator/truth coordinates together through one complete
  bridge/source fan and its declared gate term.

All inputs are arrays already recomputed from their physical source.  The functions do not run or
mutate a model.  Frame, metric, evaluator, truth, operator, and state identities are certificate
coordinates; invalid metadata raises, while unsupported/zero pullbacks propagate an explicit VOID.
"""
from __future__ import annotations
import hashlib
import itertools
import json
import math
import numpy as np
__all__ = ['evaluator_bank_coverage', 'linear_proxy_certificate', 'response_operator_certificate', 'source_to_decision_fan_transport', 'affine_controller_surface_pullback', 'piecewise_controller_fan_connection', 'hybrid_controller_fan_path_transport', 'stateful_momentum_response', 'evaluator_channel_response_fan', 'paired_consumer_fan']

def _check_tolerances(rtol, atol):
    rtol, atol = (float(rtol), float(atol))
    if not np.isfinite(rtol) or not np.isfinite(atol) or rtol < 0.0 or (atol < 0.0):
        raise ValueError('response certificate tolerances must be finite and non-negative')
    return (rtol, atol)

def _require_id(name, value):
    if not isinstance(value, str) or not value:
        raise ValueError(f'{name} must be a non-empty string')
    return value

def _vector(name, value, *, size=None):
    out = np.asarray(value, np.float64)
    if out.ndim != 1 or (size is not None and out.shape != (int(size),)):
        expected = 'a vector' if size is None else f'shape ({int(size)},)'
        raise ValueError(f'{name} must have {expected}, got {out.shape}')
    if not np.all(np.isfinite(out)):
        raise ValueError(f'{name} must be finite')
    return out

def _matrix(name, value, *, shape=None):
    out = np.asarray(value, np.float64)
    if out.ndim != 2 or (shape is not None and out.shape != tuple(shape)):
        expected = 'a matrix' if shape is None else f'shape {tuple(shape)}'
        raise ValueError(f'{name} must have {expected}, got {out.shape}')
    if not np.all(np.isfinite(out)):
        raise ValueError(f'{name} must be finite')
    return out

def _metric(metric, dimension, *, rtol, atol):
    M = np.eye(int(dimension), dtype=np.float64) if metric is None else _matrix('movement/coverage metric', metric, shape=(dimension, dimension))
    symmetry_residual = float(np.max(np.abs(M - M.T)))
    scale = max(float(np.max(np.abs(M))), 1.0)
    bar = max(atol, rtol * scale)
    if symmetry_residual > bar:
        raise ValueError(f'response metric must be symmetric: residual {symmetry_residual:.3e} > {bar:.3e}')
    M = 0.5 * (M + M.T)
    eig = np.linalg.eigvalsh(M)
    min_eigenvalue = float(eig.min())
    if min_eigenvalue <= bar:
        raise ValueError(f'response metric must be positive definite on the declared frame: min eigenvalue {min_eigenvalue:.3e} <= {bar:.3e}')
    return (M, symmetry_residual, min_eigenvalue)

def _canonical(value):
    if isinstance(value, np.ndarray):
        return {'array': np.asarray(value).tolist(), 'shape': list(value.shape)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _canonical(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ValueError(f'operator state contains unsupported value type {type(value).__name__}')

def _digest(label, *, arrays=(), fields=()):
    h = hashlib.sha256((str(label) + '\x00').encode('utf-8'))
    for field in fields:
        h.update(json.dumps(_canonical(field), sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8'))
        h.update(b'\x00')
    for value in arrays:
        arr = np.ascontiguousarray(np.asarray(value))
        h.update(str(tuple(arr.shape)).encode('ascii'))
        h.update(str(arr.dtype).encode('ascii'))
        h.update(arr.tobytes())
        h.update(b'\x00')
    return h.hexdigest()

def _quadratic_polyhedron_minimum(quadratic, linear, inequalities, bounds, *, equality_matrix=None, equality_values=None, rtol, atol, max_active_sets=100000):
    """Minimize a convex quadratic over a small polyhedron by exact active-set enumeration.

    The objective is ``0.5*s.T@quadratic@s + linear.T@s``.  ``inequalities`` encode
    ``C@s <= d`` and the optional equality block encodes ``E@s = y``.  The routine is intended for
    planted and low-dimensional chart certificates; it fails loudly rather than silently sampling
    when the active-set search would exceed ``max_active_sets``.

    ``quadratic`` may be positive semidefinite (the source-norm objective can have state-null
    directions).  A Moore--Penrose KKT solve retains a deterministic minimum-norm representative.
    Every returned witness is checked against stationarity, equality, and all chart constraints.
    """
    Q = _matrix('quadratic objective', quadratic)
    if Q.shape[0] != Q.shape[1] or Q.shape[0] == 0:
        raise ValueError('quadratic objective must be a non-empty square matrix')
    S = Q.shape[0]
    ell = _vector('quadratic linear term', linear, size=S)
    raw_C = np.asarray(inequalities, np.float64)
    if raw_C.size == 0:
        raw_C = np.zeros((0, S), np.float64)
    elif raw_C.ndim == 1:
        raw_C = raw_C[None, :]
    C = _matrix('polyhedron inequalities', raw_C)
    if C.shape[1] != S:
        raise ValueError(f'polyhedron inequalities must have {S} columns, got {C.shape}')
    d = _vector('polyhedron bounds', bounds, size=C.shape[0])
    if equality_matrix is None:
        E0 = np.zeros((0, S), np.float64)
        y0 = np.zeros(0, np.float64)
    else:
        raw_E = np.asarray(equality_matrix, np.float64)
        if raw_E.ndim == 1:
            raw_E = raw_E[None, :]
        E0 = _matrix('quadratic equality matrix', raw_E)
        if E0.shape[1] != S:
            raise ValueError(f'quadratic equality matrix must have {S} columns, got {E0.shape}')
        y0 = _vector('quadratic equality values', equality_values, size=E0.shape[0])
    symmetry_residual = float(np.max(np.abs(Q - Q.T), initial=0.0))
    scale = max(float(np.max(np.abs(Q), initial=0.0)), float(np.max(np.abs(ell), initial=0.0)), float(np.max(np.abs(C), initial=0.0)), float(np.max(np.abs(d), initial=0.0)), float(np.max(np.abs(E0), initial=0.0)), float(np.max(np.abs(y0), initial=0.0)), 1.0)
    bar = max(atol, rtol * scale)
    if symmetry_residual > bar:
        raise ValueError(f'quadratic objective must be symmetric: residual {symmetry_residual:.3e} > {bar:.3e}')
    Q = 0.5 * (Q + Q.T)
    min_eigenvalue = float(np.linalg.eigvalsh(Q).min())
    if min_eigenvalue < -bar:
        raise ValueError(f'quadratic objective must be positive semidefinite: min eigenvalue {min_eigenvalue:.3e} < {-bar:.3e}')
    n_constraints = C.shape[0]
    max_active = min(S, n_constraints)
    active_set_count = sum((math.comb(n_constraints, k) for k in range(max_active + 1)))
    if active_set_count > int(max_active_sets):
        raise ValueError(f'polyhedral boundary search exceeds declared active-set budget: {active_set_count} > {int(max_active_sets)}')
    candidates = []
    evaluated = 0
    for size in range(max_active + 1):
        for subset in itertools.combinations(range(n_constraints), size):
            evaluated += 1
            if subset:
                idx = np.asarray(subset, dtype=int)
                E = np.concatenate([E0, C[idx]], axis=0)
                y = np.concatenate([y0, d[idx]])
            else:
                E, y = (E0, y0)
            KKT = np.block([[Q, E.T], [E, np.zeros((E.shape[0], E.shape[0]), np.float64)]])
            rhs = np.concatenate([-ell, y])
            solution = np.linalg.pinv(KKT, rcond=max(rtol, np.finfo(np.float64).eps * max(KKT.shape))) @ rhs
            state = solution[:S]
            dual = solution[S:]
            equality_residual = float(np.max(np.abs(E @ state - y), initial=0.0))
            stationarity_residual = float(np.max(np.abs(Q @ state + ell + E.T @ dual), initial=0.0))
            active_dual = dual[E0.shape[0]:]
            inequality_dual_min = float(np.min(active_dual, initial=np.inf)) if subset else np.inf
            inequality_excess = float(np.max(C @ state - d, initial=-np.inf)) if n_constraints else -np.inf
            if equality_residual > bar or stationarity_residual > bar or inequality_excess > bar or (inequality_dual_min < -bar):
                continue
            objective = float(0.5 * state @ Q @ state + ell @ state)
            tight = tuple((int(i) for i in np.flatnonzero(np.abs(C @ state - d) <= bar)))
            candidates.append(dict(state=state, objective=objective, active_constraints=tight, enumerated_subset=tuple((int(i) for i in subset)), equality_residual=equality_residual, stationarity_residual=stationarity_residual, inequality_excess=max(0.0, inequality_excess), inequality_dual_min=inequality_dual_min, dual=dual))
    if not candidates:
        return dict(feasible=False, state=None, objective=np.inf, active_constraints=(), equality_residual=None, stationarity_residual=None, inequality_excess=None, inequality_dual_min=None, symmetry_residual=symmetry_residual, min_eigenvalue=min_eigenvalue, active_sets_evaluated=evaluated)
    candidates.sort(key=lambda record: (record['objective'], float(record['state'] @ record['state']), tuple(np.round(record['state'], 15))))
    best = candidates[0]
    return dict(feasible=True, state=best['state'], objective=best['objective'], active_constraints=best['active_constraints'], enumerated_subset=best['enumerated_subset'], equality_residual=best['equality_residual'], stationarity_residual=best['stationarity_residual'], inequality_excess=best['inequality_excess'], inequality_dual_min=best['inequality_dual_min'], symmetry_residual=symmetry_residual, min_eigenvalue=min_eigenvalue, active_sets_evaluated=evaluated)

def affine_controller_surface_pullback(controller_offset, controller_jacobian, consumer_offsets, consumer_pullbacks, chart_inequalities, chart_bounds, *, state_coordinate_ids, source_coordinate_ids, consumer_ids, chart_constraint_ids, controller_id, chart_id, state_frame_id, source_frame_id, state_metric_id, source_metric_id, reference_state=None, state_metric=None, source_metric=None, expected_controller_digest=None, expected_chart_digest=None, expected_consumer_digests=None, expected_state_witnesses=None, expected_state_radii=None, expected_source_witnesses=None, expected_source_radii=None, rtol=1e-09, atol=1e-12):
    """Pull named scalar consumers through one affine controller chart.

    The controller image is ``delta_x(s) = b + A@s``.  Consumer ``i`` is
    ``q_i(s) = q_base[i] + g_i@delta_x(s)`` and the chart is the closed polyhedron
    ``C@s <= d``.  For every consumer this reader keeps two optimizations distinct:

    * the chart-valid boundary point nearest ``reference_state`` in ``state_metric``;
    * the chart-valid policy point on the same boundary minimizing the norm of the selected
      source movement in ``source_metric``.

    The two witnesses generally differ.  All frames, coordinate orders, metrics, controller arrays,
    chart inequalities, and consumer surfaces enter digests.  Optional expected digests/witnesses are
    independent identity ties: a retained identity with changed arrays raises instead of silently
    issuing a new certificate.  No Jacobian is extended beyond the declared chart.
    """
    rtol, atol = _check_tolerances(rtol, atol)
    b = _vector('controller_offset', controller_offset)
    A = _matrix('controller_jacobian', controller_jacobian)
    if A.shape[0] != b.size or A.shape[1] == 0:
        raise ValueError(f'controller_jacobian must have shape (source_dim,state_dim) with state_dim>=1, got {A.shape} for source length {b.size}')
    D, S = A.shape
    q_base = _vector('consumer_offsets', consumer_offsets)
    G = _matrix('consumer_pullbacks', consumer_pullbacks)
    if G.shape != (q_base.size, D) or q_base.size == 0:
        raise ValueError(f'consumer_pullbacks must have shape (n_consumer,source_dim) with n_consumer>=1, got {G.shape} for offsets {q_base.shape} and source dimension {D}')
    raw_C = np.asarray(chart_inequalities, np.float64)
    if raw_C.size == 0:
        raw_C = np.zeros((0, S), np.float64)
    elif raw_C.ndim == 1:
        raw_C = raw_C[None, :]
    C = _matrix('chart_inequalities', raw_C)
    if C.shape[1] != S:
        raise ValueError(f'chart_inequalities must have {S} columns, got {C.shape}')
    d = _vector('chart_bounds', chart_bounds, size=C.shape[0])
    state_coordinate_ids = tuple(state_coordinate_ids)
    source_coordinate_ids = tuple(source_coordinate_ids)
    consumer_ids = tuple(consumer_ids)
    chart_constraint_ids = tuple(chart_constraint_ids)
    for name, values, size in (('state_coordinate_ids', state_coordinate_ids, S), ('source_coordinate_ids', source_coordinate_ids, D), ('consumer_ids', consumer_ids, q_base.size), ('chart_constraint_ids', chart_constraint_ids, C.shape[0])):
        if len(values) != size or any((not isinstance(value, str) or not value for value in values)):
            raise ValueError(f'{name} must contain {size} non-empty strings')
        if len(set(values)) != size:
            raise ValueError(f'{name} must be unique')
    controller_id = _require_id('controller_id', controller_id)
    chart_id = _require_id('chart_id', chart_id)
    state_frame_id = _require_id('state_frame_id', state_frame_id)
    source_frame_id = _require_id('source_frame_id', source_frame_id)
    state_metric_id = _require_id('state_metric_id', state_metric_id)
    source_metric_id = _require_id('source_metric_id', source_metric_id)
    s_ref = np.zeros(S, np.float64) if reference_state is None else _vector('reference_state', reference_state, size=S)
    M_s, state_metric_symmetry_residual, state_metric_min_eigenvalue = _metric(state_metric, S, rtol=rtol, atol=atol)
    M_x, source_metric_symmetry_residual, source_metric_min_eigenvalue = _metric(source_metric, D, rtol=rtol, atol=atol)
    M_s_inv = np.linalg.inv(M_s)
    M_x_inv = np.linalg.inv(M_x)
    scale = max(float(np.max(np.abs(b), initial=0.0)), float(np.max(np.abs(A), initial=0.0)), float(np.max(np.abs(q_base), initial=0.0)), float(np.max(np.abs(G), initial=0.0)), float(np.max(np.abs(C), initial=0.0)), float(np.max(np.abs(d), initial=0.0)), float(np.max(np.abs(s_ref), initial=0.0)), float(np.max(np.abs(M_s), initial=0.0)), float(np.max(np.abs(M_x), initial=0.0)), 1.0)
    bar = max(atol, rtol * scale)
    reference_chart_slack = d - C @ s_ref
    reference_chart_excess = float(np.max(C @ s_ref - d, initial=-np.inf)) if C.shape[0] else -np.inf
    reference_in_chart = bool(reference_chart_excess <= bar)
    state_metric_digest = _digest('atlas-controller-state-metric-v1', arrays=(M_s,), fields=(state_frame_id, state_metric_id, state_coordinate_ids))
    source_metric_digest = _digest('atlas-controller-source-metric-v1', arrays=(M_x,), fields=(source_frame_id, source_metric_id, source_coordinate_ids))
    controller_digest = _digest('atlas-affine-controller-v1', arrays=(b, A), fields=(controller_id, state_frame_id, source_frame_id, state_coordinate_ids, source_coordinate_ids))
    chart_digest = _digest('atlas-controller-chart-v1', arrays=(C, d), fields=(chart_id, state_frame_id, state_coordinate_ids, chart_constraint_ids))
    if expected_controller_digest is not None and str(expected_controller_digest) != controller_digest:
        raise ValueError(f'affine controller identity mismatch: expected {expected_controller_digest!r}, got {controller_digest!r}')
    if expected_chart_digest is not None and str(expected_chart_digest) != chart_digest:
        raise ValueError(f'controller chart identity mismatch: expected {expected_chart_digest!r}, got {chart_digest!r}')
    expected_consumer_digests = {} if expected_consumer_digests is None else dict(expected_consumer_digests)
    expected_state_witnesses = {} if expected_state_witnesses is None else dict(expected_state_witnesses)
    expected_state_radii = {} if expected_state_radii is None else dict(expected_state_radii)
    expected_source_witnesses = {} if expected_source_witnesses is None else dict(expected_source_witnesses)
    expected_source_radii = {} if expected_source_radii is None else dict(expected_source_radii)
    expectation_maps = (expected_consumer_digests, expected_state_witnesses, expected_state_radii, expected_source_witnesses, expected_source_radii)
    unknown_expected = set().union(*(set(values) for values in expectation_maps)) - set(consumer_ids)
    if unknown_expected:
        raise ValueError(f'consumer expectations name undeclared consumers: {sorted(unknown_expected)}')

    def _expected_radius(name, actual, expected):
        if expected is None:
            return 0.0
        expected = float(expected)
        if np.isnan(expected):
            raise ValueError(f'{name} expectation cannot be NaN')
        residual = 0.0 if actual == expected and np.isinf(actual) else abs(actual - expected)
        if residual > bar:
            raise ValueError(f'{name} identity FAILED: residual {residual:.3e} > {bar:.3e}')
        return float(residual)

    def _expected_witness(name, actual, expected):
        if expected is None:
            return 0.0
        if actual is None:
            raise ValueError(f'{name} cannot be tied when the chart boundary is unsupported')
        target = _vector(name, expected, size=S)
        residual = float(np.max(np.abs(target - actual), initial=0.0))
        if residual > bar:
            raise ValueError(f'{name} identity FAILED: residual {residual:.3e} > {bar:.3e}')
        return residual
    consumers = {}
    supported = []
    void = []
    worst_boundary_residual = 0.0
    for index, consumer_id in enumerate(consumer_ids):
        g = G[index]
        offset = float(q_base[index])
        state_offset = float(offset + g @ b)
        h = A.T @ g
        reference_value = float(state_offset + h @ s_ref)
        state_dual_sq = float(h @ M_s_inv @ h)
        state_dual_norm = float(np.sqrt(max(state_dual_sq, 0.0)))
        pullback_floor = max(atol, rtol * max(float(np.max(np.abs(h), initial=0.0)), abs(reference_value), 1.0))
        identically_boundary = bool(state_dual_norm <= pullback_floor and abs(state_offset) <= bar)
        inaccessible_boundary = bool(state_dual_norm <= pullback_floor and abs(state_offset) > bar)
        if state_dual_norm > pullback_floor:
            unconstrained_state_witness = s_ref - reference_value * (M_s_inv @ h) / state_dual_sq
            unconstrained_state_radius = float(abs(reference_value) / state_dual_norm)
            unconstrained_chart_excess = float(np.max(C @ unconstrained_state_witness - d, initial=-np.inf)) if C.shape[0] else -np.inf
            unconstrained_chart_valid = bool(unconstrained_chart_excess <= bar)
            equality_matrix = h[None, :]
            equality_values = np.array([-state_offset], np.float64)
        elif identically_boundary:
            unconstrained_state_witness = s_ref.copy()
            unconstrained_state_radius = 0.0
            unconstrained_chart_excess = reference_chart_excess
            unconstrained_chart_valid = reference_in_chart
            equality_matrix = None
            equality_values = None
        else:
            unconstrained_state_witness = None
            unconstrained_state_radius = np.inf
            unconstrained_chart_excess = None
            unconstrained_chart_valid = False
            equality_matrix = None
            equality_values = None
        if inaccessible_boundary:
            state_solution = source_solution = dict(feasible=False)
        else:
            state_solution = _quadratic_polyhedron_minimum(M_s, -(M_s @ s_ref), C, d, equality_matrix=equality_matrix, equality_values=equality_values, rtol=rtol, atol=atol)
            source_solution = _quadratic_polyhedron_minimum(A.T @ M_x @ A, A.T @ M_x @ b, C, d, equality_matrix=equality_matrix, equality_values=equality_values, rtol=rtol, atol=atol)
        if state_solution.get('feasible', False):
            state_witness = state_solution['state']
            state_displacement = state_witness - s_ref
            state_radius = float(np.sqrt(max(float(state_displacement @ M_s @ state_displacement), 0.0)))
            state_boundary_value = float(state_offset + h @ state_witness)
            state_boundary_residual = abs(state_boundary_value)
            state_chart_excess = float(np.max(C @ state_witness - d, initial=-np.inf)) if C.shape[0] else -np.inf
            state_active_constraint_ids = tuple((chart_constraint_ids[i] for i in state_solution['active_constraints']))
        else:
            state_witness = None
            state_radius = np.inf
            state_boundary_value = None
            state_boundary_residual = None
            state_chart_excess = None
            state_active_constraint_ids = ()
        if source_solution.get('feasible', False):
            source_state_witness = source_solution['state']
            source_witness = b + A @ source_state_witness
            source_radius = float(np.sqrt(max(float(source_witness @ M_x @ source_witness), 0.0)))
            source_state_displacement = source_state_witness - s_ref
            source_state_cost = float(np.sqrt(max(float(source_state_displacement @ M_s @ source_state_displacement), 0.0)))
            source_boundary_value = float(state_offset + h @ source_state_witness)
            source_boundary_residual = abs(source_boundary_value)
            source_chart_excess = float(np.max(C @ source_state_witness - d, initial=-np.inf)) if C.shape[0] else -np.inf
            source_active_constraint_ids = tuple((chart_constraint_ids[i] for i in source_solution['active_constraints']))
        else:
            source_state_witness = source_witness = None
            source_radius = source_state_cost = np.inf
            source_boundary_value = source_boundary_residual = None
            source_chart_excess = None
            source_active_constraint_ids = ()
        boundary_supported = bool(state_solution.get('feasible', False) and source_solution.get('feasible', False))
        if not boundary_supported:
            disposition = 'VOID'
            void_reason = 'zero_state_pullback_off_surface' if inaccessible_boundary else 'consumer_surface_does_not_intersect_chart'
            void.append(consumer_id)
        elif identically_boundary:
            disposition = 'BOUNDARY_FAMILY'
            void_reason = 'whole_chart_on_consumer_surface'
            supported.append(consumer_id)
        else:
            disposition = 'PASS'
            void_reason = None
            supported.append(consumer_id)
        consumer_digest = _digest('atlas-controller-consumer-surface-v1', arrays=(np.array([offset], np.float64), g), fields=(consumer_id, source_frame_id, source_coordinate_ids))
        surface_digest = _digest('atlas-controller-chart-surface-v1', arrays=(b, A, M_s, M_x, C, d, np.array([offset]), g), fields=(controller_digest, chart_digest, consumer_digest, state_metric_digest, source_metric_digest, reference_state is not None))
        if consumer_id in expected_consumer_digests and str(expected_consumer_digests[consumer_id]) != consumer_digest:
            raise ValueError(f'consumer surface identity mismatch for {consumer_id!r}: expected {expected_consumer_digests[consumer_id]!r}, got {consumer_digest!r}')
        state_witness_residual = _expected_witness(f'expected_state_witnesses[{consumer_id!r}]', state_witness, expected_state_witnesses.get(consumer_id))
        source_state_witness_residual = _expected_witness(f'expected_source_witnesses[{consumer_id!r}]', source_state_witness, expected_source_witnesses.get(consumer_id))
        state_radius_residual = _expected_radius(f'expected_state_radii[{consumer_id!r}]', state_radius, expected_state_radii.get(consumer_id))
        source_radius_residual = _expected_radius(f'expected_source_radii[{consumer_id!r}]', source_radius, expected_source_radii.get(consumer_id))
        for residual in (state_boundary_residual, source_boundary_residual):
            if residual is not None:
                worst_boundary_residual = max(worst_boundary_residual, float(residual))
        if boundary_supported and max(state_boundary_residual, source_boundary_residual, max(0.0, state_chart_excess), max(0.0, source_chart_excess)) > bar:
            raise ValueError(f'controller surface witness FAILED for {consumer_id!r}: residual exceeds {bar:.3e}')
        consumers[consumer_id] = dict(consumer_index=index, consumer_id=consumer_id, consumer_offset=offset, source_pullback=g.copy(), state_offset=state_offset, state_pullback=h, reference_value=reference_value, state_dual_norm=state_dual_norm, identically_boundary=identically_boundary, inaccessible_boundary=inaccessible_boundary, unconstrained_state_witness=unconstrained_state_witness, unconstrained_state_radius=float(unconstrained_state_radius), unconstrained_chart_valid=unconstrained_chart_valid, unconstrained_chart_excess=unconstrained_chart_excess, state_witness=state_witness, state_radius=float(state_radius), state_boundary_value=state_boundary_value, state_boundary_residual=state_boundary_residual, state_chart_excess=state_chart_excess, state_active_constraints=state_solution.get('active_constraints', ()), state_active_constraint_ids=state_active_constraint_ids, state_solver=state_solution, source_state_witness=source_state_witness, source_witness=source_witness, source_radius=float(source_radius), source_state_cost=float(source_state_cost), source_boundary_value=source_boundary_value, source_boundary_residual=source_boundary_residual, source_chart_excess=source_chart_excess, source_active_constraints=source_solution.get('active_constraints', ()), source_active_constraint_ids=source_active_constraint_ids, source_solver=source_solution, state_source_witness_separation=None if state_witness is None or source_state_witness is None else float(np.sqrt(max(float((state_witness - source_state_witness) @ M_s @ (state_witness - source_state_witness)), 0.0))), boundary_supported=boundary_supported, disposition=disposition, void_reason=void_reason, consumer_digest=consumer_digest, surface_digest=surface_digest, state_witness_residual=state_witness_residual, source_state_witness_residual=source_state_witness_residual, state_radius_residual=state_radius_residual, source_radius_residual=source_radius_residual)
    certificate_digest = _digest('atlas-affine-controller-surface-pullback-v1', arrays=(b, A, M_s, M_x, s_ref, C, d, q_base, G), fields=(controller_digest, chart_digest, state_metric_digest, source_metric_digest, consumer_ids, tuple((consumers[name]['consumer_digest'] for name in consumer_ids))))
    return dict(state_dimension=S, source_dimension=D, consumer_count=q_base.size, state_coordinate_ids=state_coordinate_ids, source_coordinate_ids=source_coordinate_ids, controller_offset=b.copy(), controller_jacobian=A.copy(), controller_id=controller_id, controller_digest=controller_digest, state_frame_id=state_frame_id, source_frame_id=source_frame_id, reference_state=s_ref, reference_source_movement=b + A @ s_ref, state_metric=M_s, state_metric_inverse=M_s_inv, state_metric_id=state_metric_id, state_metric_digest=state_metric_digest, state_metric_symmetry_residual=state_metric_symmetry_residual, state_metric_min_eigenvalue=state_metric_min_eigenvalue, source_metric=M_x, source_metric_inverse=M_x_inv, source_metric_id=source_metric_id, source_metric_digest=source_metric_digest, source_metric_symmetry_residual=source_metric_symmetry_residual, source_metric_min_eigenvalue=source_metric_min_eigenvalue, chart_id=chart_id, chart_inequalities=C, chart_bounds=d, chart_constraint_ids=chart_constraint_ids, chart_digest=chart_digest, reference_chart_slack=reference_chart_slack, reference_chart_excess=max(0.0, reference_chart_excess), reference_in_chart=reference_in_chart, consumer_ids=consumer_ids, consumer_offsets=q_base.copy(), consumer_pullbacks=G.copy(), consumers=consumers, supported_consumer_ids=tuple(supported), void_consumer_ids=tuple(void), worst_boundary_residual=worst_boundary_residual, bar=bar, certificate_digest=certificate_digest, disposition='PASS', void_reason=None, operation_type='affine_controller_surface_pullback', certificate_ok=True)

def piecewise_controller_fan_connection(controller_offset, controller_jacobian, charts, interfaces, probe_states, probe_selected_charts, *, state_coordinate_ids, source_coordinate_ids, consumer_ids, row_ids, parent_maps, controller_id, connection_id, state_frame_id, source_frame_id, state_metric_id, source_metric_id, decision_consumer_id, fan_orientation_id, reference_state=None, state_metric=None, source_metric=None, expected_connection_digest=None, expected_interface_witnesses=None, expected_transition_fans=None, expected_transition_state_jacobians=None, expected_global_boundaries=None, rtol=1e-09, atol=1e-12):
    """Connect complete affine decision fans across named controller-state charts.

    ``charts`` is an ordered mapping.  Each chart record supplies ``chart_inequalities``,
    ``chart_bounds``, ``chart_constraint_ids``, ``consumer_offsets``, ``consumer_pullbacks``,
    ``fan_offset``, ``fan_source_jacobian``, and ``fan_id``.  The fine fan is
    ``f=f_0+J_f@delta_x(s)``.  Its row sum must recover the named decision consumer at source-offset
    and source-Jacobian grains; binary ``parent_maps`` are then applied to values and Jacobians.

    Each interface record names ``from_chart_id``, ``to_chart_id``, a state-space ``normal``, and a
    scalar ``bound``.  The reader finds the nearest chart-valid interface witness.  It evaluates the
    transition at optional ``transition_state`` (defaulting to that witness), because the nearest
    point on a wall and the inherited operating point on that wall are different semantic objects.
    It returns explicit consumer, fine-fan, parent, and state-Jacobian jumps.  A zero scalar jump
    never erases a nonzero fine or derivative transition.  Probe records retain every chart
    membership and require the declared selected chart to be valid.
    """
    rtol, atol = _check_tolerances(rtol, atol)
    if not isinstance(charts, dict) or not charts:
        raise ValueError('charts must be a non-empty ordered dictionary')
    if not isinstance(interfaces, dict):
        raise ValueError('interfaces must be a dictionary')
    if not isinstance(probe_states, dict) or not probe_states:
        raise ValueError('probe_states must be a non-empty ordered dictionary')
    if not isinstance(probe_selected_charts, dict):
        raise ValueError('probe_selected_charts must be a dictionary')
    if set(probe_selected_charts) != set(probe_states):
        raise ValueError('probe_selected_charts must name every and only declared probe')
    b = _vector('controller_offset', controller_offset)
    A = _matrix('controller_jacobian', controller_jacobian)
    if A.shape[0] != b.size or A.shape[1] == 0:
        raise ValueError('controller_jacobian must have shape (source_dim,state_dim) with state_dim>=1')
    D, S = A.shape
    state_coordinate_ids = tuple(state_coordinate_ids)
    source_coordinate_ids = tuple(source_coordinate_ids)
    consumer_ids = tuple(consumer_ids)
    row_ids = tuple(row_ids)
    for name, values, size in (('state_coordinate_ids', state_coordinate_ids, S), ('source_coordinate_ids', source_coordinate_ids, D), ('consumer_ids', consumer_ids, len(consumer_ids)), ('row_ids', row_ids, len(row_ids))):
        if size == 0 or len(values) != size:
            raise ValueError(f'{name} must be non-empty')
        if any((not isinstance(value, str) or not value for value in values)):
            raise ValueError(f'{name} must contain non-empty strings')
        if len(set(values)) != len(values):
            raise ValueError(f'{name} must be unique')
    N = len(row_ids)
    if decision_consumer_id not in consumer_ids:
        raise ValueError('decision_consumer_id must name one declared consumer')
    decision_index = consumer_ids.index(decision_consumer_id)
    controller_id = _require_id('controller_id', controller_id)
    connection_id = _require_id('connection_id', connection_id)
    state_frame_id = _require_id('state_frame_id', state_frame_id)
    source_frame_id = _require_id('source_frame_id', source_frame_id)
    state_metric_id = _require_id('state_metric_id', state_metric_id)
    source_metric_id = _require_id('source_metric_id', source_metric_id)
    decision_consumer_id = _require_id('decision_consumer_id', decision_consumer_id)
    fan_orientation_id = _require_id('fan_orientation_id', fan_orientation_id)
    s_ref = np.zeros(S, np.float64) if reference_state is None else _vector('reference_state', reference_state, size=S)
    if not isinstance(parent_maps, dict) or not parent_maps:
        raise ValueError('parent_maps must be a non-empty dictionary of binary pushforwards')
    canonical_parent_maps = {}
    for name in sorted(parent_maps):
        _require_id('parent map name', name)
        push = _matrix(f'parent_maps[{name!r}]', parent_maps[name])
        if push.shape[1] != N or push.shape[0] == 0:
            raise ValueError(f'parent map {name!r} must have shape (n_parent,{N})')
        map_scale = max(float(np.max(np.abs(push), initial=0.0)), 1.0)
        map_bar = max(atol, rtol * map_scale)
        binary_residual = float(np.max(np.abs(push - np.rint(push)), initial=0.0))
        column_residual = float(np.max(np.abs(push.sum(axis=0) - 1.0), initial=0.0))
        if binary_residual > map_bar or column_residual > map_bar or np.any(push < -map_bar):
            raise ValueError(f'parent map {name!r} is not a binary one-parent-per-child pushforward')
        canonical_parent_maps[name] = np.rint(push).astype(np.float64)
    chart_order = tuple(charts)
    if any((not isinstance(chart_id, str) or not chart_id for chart_id in chart_order)):
        raise ValueError('chart ids must be non-empty strings')
    chart_records = {}
    common_controller_digest = None
    common_state_metric_digest = None
    common_source_metric_digest = None
    worst_decision_closure_residual = 0.0
    for chart_id in chart_order:
        spec = charts[chart_id]
        if not isinstance(spec, dict):
            raise ValueError(f'chart {chart_id!r} must be a dictionary')
        required = {'chart_inequalities', 'chart_bounds', 'chart_constraint_ids', 'consumer_offsets', 'consumer_pullbacks', 'fan_offset', 'fan_source_jacobian', 'fan_id'}
        missing = required - set(spec)
        if missing:
            raise ValueError(f'chart {chart_id!r} is missing fields {sorted(missing)}')
        local = affine_controller_surface_pullback(b, A, spec['consumer_offsets'], spec['consumer_pullbacks'], spec['chart_inequalities'], spec['chart_bounds'], state_coordinate_ids=state_coordinate_ids, source_coordinate_ids=source_coordinate_ids, consumer_ids=consumer_ids, chart_constraint_ids=spec['chart_constraint_ids'], controller_id=controller_id, chart_id=chart_id, state_frame_id=state_frame_id, source_frame_id=source_frame_id, state_metric_id=state_metric_id, source_metric_id=source_metric_id, reference_state=s_ref, state_metric=state_metric, source_metric=source_metric, rtol=rtol, atol=atol)
        f0 = _vector(f'charts[{chart_id!r}].fan_offset', spec['fan_offset'], size=N)
        J_f = _matrix(f'charts[{chart_id!r}].fan_source_jacobian', spec['fan_source_jacobian'], shape=(N, D))
        fan_id = _require_id(f'charts[{chart_id!r}].fan_id', spec['fan_id'])
        decision = local['consumers'][decision_consumer_id]
        decision_offset_residual = abs(float(f0.sum()) - decision['consumer_offset'])
        decision_source_pullback_residual = float(np.max(np.abs(J_f.sum(axis=0) - decision['source_pullback']), initial=0.0))
        state_fan_jacobian = J_f @ A
        decision_state_jacobian_residual = float(np.max(np.abs(state_fan_jacobian.sum(axis=0) - decision['state_pullback']), initial=0.0))
        closure_residual = max(decision_offset_residual, decision_source_pullback_residual, decision_state_jacobian_residual)
        local_bar = local['bar']
        if closure_residual > local_bar:
            raise ValueError(f'chart {chart_id!r} decision fan does not recover consumer {decision_consumer_id!r}: residual {closure_residual:.3e} > {local_bar:.3e}')
        worst_decision_closure_residual = max(worst_decision_closure_residual, closure_residual)
        reference_delta_x = b + A @ s_ref
        reference_fan = f0 + J_f @ reference_delta_x
        parents = {name: dict(fan_offset=push @ f0, source_jacobian=push @ J_f, state_jacobian=push @ state_fan_jacobian, reference_fan=push @ reference_fan) for name, push in canonical_parent_maps.items()}
        fan_digest = _digest('atlas-controller-chart-decision-fan-v1', arrays=(f0, J_f), fields=(fan_id, chart_id, row_ids, decision_consumer_id, fan_orientation_id, local['chart_digest']))
        chart_certificate_digest = _digest('atlas-controller-chart-atlas-v1', arrays=(local['chart_inequalities'], local['chart_bounds'], local['consumer_offsets'], local['consumer_pullbacks'], f0, J_f), fields=(local['certificate_digest'], fan_digest, tuple(canonical_parent_maps)))
        chart_records[chart_id] = dict(chart_id=chart_id, local_surfaces=local, fan_offset=f0, fan_source_jacobian=J_f, fan_state_jacobian=state_fan_jacobian, fan_id=fan_id, fan_digest=fan_digest, reference_fan=reference_fan, parents=parents, decision_offset_residual=decision_offset_residual, decision_source_pullback_residual=decision_source_pullback_residual, decision_state_jacobian_residual=decision_state_jacobian_residual, decision_closure_residual=closure_residual, chart_certificate_digest=chart_certificate_digest)
        for common_name, actual in (('controller', local['controller_digest']), ('state metric', local['state_metric_digest']), ('source metric', local['source_metric_digest'])):
            if common_name == 'controller':
                previous = common_controller_digest
                common_controller_digest = actual if previous is None else previous
            elif common_name == 'state metric':
                previous = common_state_metric_digest
                common_state_metric_digest = actual if previous is None else previous
            else:
                previous = common_source_metric_digest
                common_source_metric_digest = actual if previous is None else previous
            if previous is not None and previous != actual:
                raise ValueError(f'piecewise charts disagree on {common_name} identity')
    first_local = chart_records[chart_order[0]]['local_surfaces']
    M_s = first_local['state_metric']
    M_x = first_local['source_metric']
    bar = max((record['local_surfaces']['bar'] for record in chart_records.values()))

    def _chart_evaluation(chart_id, state):
        record = chart_records[chart_id]
        local = record['local_surfaces']
        dx = b + A @ state
        values = local['consumer_offsets'] + local['consumer_pullbacks'] @ dx
        state_jacobians = local['consumer_pullbacks'] @ A
        fan = record['fan_offset'] + record['fan_source_jacobian'] @ dx
        fan_state_jacobian = record['fan_state_jacobian']
        parents = {name: dict(fan=push @ fan, source_jacobian=push @ record['fan_source_jacobian'], state_jacobian=push @ fan_state_jacobian) for name, push in canonical_parent_maps.items()}
        decision_value_residual = abs(float(fan.sum()) - float(values[decision_index]))
        decision_jacobian_residual = float(np.max(np.abs(fan_state_jacobian.sum(axis=0) - state_jacobians[decision_index]), initial=0.0))
        if max(decision_value_residual, decision_jacobian_residual) > bar:
            raise ValueError(f'chart {chart_id!r} evaluation fails decision fan closure')
        return dict(chart_id=chart_id, state=state.copy(), delta_x=dx, consumer_values=values, consumer_state_jacobians=state_jacobians, fan=fan, fan_source_jacobian=record['fan_source_jacobian'], fan_state_jacobian=fan_state_jacobian, parents=parents, decision_value_residual=decision_value_residual, decision_jacobian_residual=decision_jacobian_residual)
    expected_interface_witnesses = {} if expected_interface_witnesses is None else dict(expected_interface_witnesses)
    expected_transition_fans = {} if expected_transition_fans is None else dict(expected_transition_fans)
    expected_transition_state_jacobians = {} if expected_transition_state_jacobians is None else dict(expected_transition_state_jacobians)
    interface_expectations = set(expected_interface_witnesses) | set(expected_transition_fans) | set(expected_transition_state_jacobians)
    if interface_expectations - set(interfaces):
        raise ValueError(f'interface expectations name undeclared interfaces: {sorted(interface_expectations - set(interfaces))}')
    interface_records = {}
    for interface_id, spec in interfaces.items():
        _require_id('interface id', interface_id)
        if not isinstance(spec, dict):
            raise ValueError(f'interface {interface_id!r} must be a dictionary')
        missing = {'from_chart_id', 'to_chart_id', 'normal', 'bound'} - set(spec)
        if missing:
            raise ValueError(f'interface {interface_id!r} is missing {sorted(missing)}')
        from_chart_id = spec['from_chart_id']
        to_chart_id = spec['to_chart_id']
        if from_chart_id not in chart_records or to_chart_id not in chart_records:
            raise ValueError(f'interface {interface_id!r} names an undeclared chart')
        if from_chart_id == to_chart_id:
            raise ValueError(f'interface {interface_id!r} must join two distinct charts')
        normal = _vector(f'interfaces[{interface_id!r}].normal', spec['normal'], size=S)
        bound = float(spec['bound'])
        if not np.isfinite(bound) or np.linalg.norm(normal) <= bar:
            raise ValueError(f'interface {interface_id!r} must have finite nonzero equation')
        from_local = chart_records[from_chart_id]['local_surfaces']
        to_local = chart_records[to_chart_id]['local_surfaces']
        combined_C = np.concatenate([from_local['chart_inequalities'], to_local['chart_inequalities']], axis=0)
        combined_d = np.concatenate([from_local['chart_bounds'], to_local['chart_bounds']])
        combined_constraint_ids = tuple((f'{from_chart_id}:{name}' for name in from_local['chart_constraint_ids'])) + tuple((f'{to_chart_id}:{name}' for name in to_local['chart_constraint_ids']))
        solution = _quadratic_polyhedron_minimum(M_s, -(M_s @ s_ref), combined_C, combined_d, equality_matrix=normal[None, :], equality_values=np.array([bound]), rtol=rtol, atol=atol)
        if not solution['feasible']:
            raise ValueError(f'interface {interface_id!r} has no chart-valid witness')
        witness = solution['state']
        displacement = witness - s_ref
        radius = float(np.sqrt(max(float(displacement @ M_s @ displacement), 0.0)))
        witness_equation_residual = abs(float(normal @ witness - bound))
        transition_state = witness.copy() if 'transition_state' not in spec else _vector(f'interfaces[{interface_id!r}].transition_state', spec['transition_state'], size=S)
        transition_equation_residual = abs(float(normal @ transition_state - bound))
        transition_chart_excess = max(float(np.max(from_local['chart_inequalities'] @ transition_state - from_local['chart_bounds'], initial=-np.inf)) if from_local['chart_inequalities'].shape[0] else -np.inf, float(np.max(to_local['chart_inequalities'] @ transition_state - to_local['chart_bounds'], initial=-np.inf)) if to_local['chart_inequalities'].shape[0] else -np.inf)
        if max(transition_equation_residual, transition_chart_excess) > bar:
            raise ValueError(f'interface {interface_id!r} transition_state is outside the shared interface')
        from_eval = _chart_evaluation(from_chart_id, transition_state)
        to_eval = _chart_evaluation(to_chart_id, transition_state)
        source_continuity_residual = float(np.max(np.abs(to_eval['delta_x'] - from_eval['delta_x']), initial=0.0))
        consumer_value_transition = to_eval['consumer_values'] - from_eval['consumer_values']
        consumer_state_jacobian_transition = to_eval['consumer_state_jacobians'] - from_eval['consumer_state_jacobians']
        transition_fan = to_eval['fan'] - from_eval['fan']
        transition_source_jacobian = to_eval['fan_source_jacobian'] - from_eval['fan_source_jacobian']
        transition_state_jacobian = to_eval['fan_state_jacobian'] - from_eval['fan_state_jacobian']
        transition_net = float(transition_fan.sum())
        transition_total_variation = float(np.sum(np.abs(transition_fan)))
        transition_state_net = transition_state_jacobian.sum(axis=0)
        decision_value_transition_residual = abs(transition_net - consumer_value_transition[decision_index])
        decision_jacobian_transition_residual = float(np.max(np.abs(transition_state_net - consumer_state_jacobian_transition[decision_index]), initial=0.0))
        transition_parents = {name: dict(fan=push @ transition_fan, source_jacobian=push @ transition_source_jacobian, state_jacobian=push @ transition_state_jacobian) for name, push in canonical_parent_maps.items()}
        expected_witness = expected_interface_witnesses.get(interface_id)
        witness_residual = 0.0
        if expected_witness is not None:
            target = _vector(f'expected_interface_witnesses[{interface_id!r}]', expected_witness, size=S)
            witness_residual = float(np.max(np.abs(target - witness), initial=0.0))
        expected_fan = expected_transition_fans.get(interface_id)
        transition_fan_residual = 0.0
        if expected_fan is not None:
            target = _vector(f'expected_transition_fans[{interface_id!r}]', expected_fan, size=N)
            transition_fan_residual = float(np.max(np.abs(target - transition_fan), initial=0.0))
        expected_state_jacobian = expected_transition_state_jacobians.get(interface_id)
        transition_state_jacobian_residual = 0.0
        if expected_state_jacobian is not None:
            target = _matrix(f'expected_transition_state_jacobians[{interface_id!r}]', expected_state_jacobian, shape=(N, S))
            transition_state_jacobian_residual = float(np.max(np.abs(target - transition_state_jacobian), initial=0.0))
        worst = max(witness_equation_residual, transition_equation_residual, max(0.0, transition_chart_excess), source_continuity_residual, decision_value_transition_residual, decision_jacobian_transition_residual, witness_residual, transition_fan_residual, transition_state_jacobian_residual)
        if worst > bar:
            raise ValueError(f'interface {interface_id!r} connection FAILED: {worst:.3e} > {bar:.3e}')
        interface_digest = _digest('atlas-controller-fan-interface-v1', arrays=(normal, np.array([bound]), witness, transition_state, transition_fan, transition_source_jacobian, transition_state_jacobian), fields=(interface_id, from_chart_id, to_chart_id, chart_records[from_chart_id]['chart_certificate_digest'], chart_records[to_chart_id]['chart_certificate_digest']))
        interface_records[interface_id] = dict(interface_id=interface_id, from_chart_id=from_chart_id, to_chart_id=to_chart_id, normal=normal, bound=bound, witness=witness, radius=radius, witness_equation_residual=witness_equation_residual, transition_state=transition_state, transition_equation_residual=transition_equation_residual, transition_chart_excess=max(0.0, transition_chart_excess), equation_residual=max(witness_equation_residual, transition_equation_residual), active_constraints=solution['active_constraints'], active_constraint_ids=tuple((combined_constraint_ids[i] for i in solution['active_constraints'])), witness_source_movement=b + A @ witness, source_movement=from_eval['delta_x'], source_continuity_residual=source_continuity_residual, from_evaluation=from_eval, to_evaluation=to_eval, consumer_value_transition=consumer_value_transition, consumer_state_jacobian_transition=consumer_state_jacobian_transition, transition_fan=transition_fan, transition_source_jacobian=transition_source_jacobian, transition_state_jacobian=transition_state_jacobian, transition_net=transition_net, transition_total_variation=transition_total_variation, transition_state_net=transition_state_net, transition_parents=transition_parents, decision_value_transition_residual=decision_value_transition_residual, decision_jacobian_transition_residual=decision_jacobian_transition_residual, witness_residual=witness_residual, transition_fan_residual=transition_fan_residual, transition_state_jacobian_residual=transition_state_jacobian_residual, interface_digest=interface_digest)
    probe_order = tuple(probe_states)
    probe_records = {}
    worst_probe_residual = 0.0
    for probe_id in probe_order:
        _require_id('probe id', probe_id)
        state = _vector(f'probe_states[{probe_id!r}]', probe_states[probe_id], size=S)
        selected_chart = probe_selected_charts[probe_id]
        if selected_chart not in chart_records:
            raise ValueError(f'probe {probe_id!r} selects undeclared chart {selected_chart!r}')
        memberships = {}
        chart_excesses = {}
        evaluations = {}
        for chart_id in chart_order:
            local = chart_records[chart_id]['local_surfaces']
            C = local['chart_inequalities']
            d = local['chart_bounds']
            excess = float(np.max(C @ state - d, initial=-np.inf)) if C.shape[0] else -np.inf
            memberships[chart_id] = bool(excess <= bar)
            chart_excesses[chart_id] = max(0.0, excess)
            evaluations[chart_id] = _chart_evaluation(chart_id, state)
        if not memberships[selected_chart]:
            raise ValueError(f'probe {probe_id!r} selects chart {selected_chart!r} outside its domain')
        selected = evaluations[selected_chart]
        values = selected['consumer_values']
        signs = tuple(('POSITIVE' if value > bar else 'NEGATIVE' if value < -bar else 'BOUNDARY' for value in values))
        corrections = {chart_id: values - evaluation['consumer_values'] for chart_id, evaluation in evaluations.items() if chart_id != selected_chart}
        fan_corrections = {chart_id: selected['fan'] - evaluation['fan'] for chart_id, evaluation in evaluations.items() if chart_id != selected_chart}
        state_jacobian_corrections = {chart_id: selected['fan_state_jacobian'] - evaluation['fan_state_jacobian'] for chart_id, evaluation in evaluations.items() if chart_id != selected_chart}
        probe_residual = max(selected['decision_value_residual'], selected['decision_jacobian_residual'])
        worst_probe_residual = max(worst_probe_residual, probe_residual)
        probe_records[probe_id] = dict(probe_id=probe_id, state=state, source_movement=selected['delta_x'], chart_memberships=memberships, chart_excesses=chart_excesses, selected_chart=selected_chart, evaluations=evaluations, consumer_values=values, consumer_signs=signs, consumer_sign_by_id=dict(zip(consumer_ids, signs)), fine_fan=selected['fan'], fan_source_jacobian=selected['fan_source_jacobian'], fan_state_jacobian=selected['fan_state_jacobian'], parents=selected['parents'], counterfactual_consumer_corrections=corrections, counterfactual_fan_corrections=fan_corrections, counterfactual_state_jacobian_corrections=state_jacobian_corrections, decision_value_residual=selected['decision_value_residual'], decision_jacobian_residual=selected['decision_jacobian_residual'])
    expected_global_boundaries = {} if expected_global_boundaries is None else dict(expected_global_boundaries)
    if set(expected_global_boundaries) - set(consumer_ids):
        raise ValueError('expected_global_boundaries names undeclared consumers')
    global_boundaries = {}
    for consumer_id in consumer_ids:
        candidates = []
        for chart_index, chart_id in enumerate(chart_order):
            surface = chart_records[chart_id]['local_surfaces']['consumers'][consumer_id]
            if surface['boundary_supported'] and np.isfinite(surface['state_radius']):
                candidates.append((surface['state_radius'], chart_index, chart_id, surface))
        if not candidates:
            global_boundaries[consumer_id] = dict(supported=False, disposition='VOID', void_reason='consumer_surface_absent_from_all_charts', chart_id=None, state_witness=None, state_radius=np.inf)
            continue
        _, _, chart_id, surface = min(candidates, key=lambda item: (item[0], item[1]))
        expected = expected_global_boundaries.get(consumer_id)
        expectation_residual = 0.0
        if expected is not None:
            if not isinstance(expected, dict):
                raise ValueError(f'global boundary expectation for {consumer_id!r} must be a dict')
            if 'chart_id' in expected and expected['chart_id'] != chart_id:
                raise ValueError(f"global boundary chart mismatch for {consumer_id!r}: expected {expected['chart_id']!r}, got {chart_id!r}")
            if 'state_witness' in expected:
                target = _vector(f'expected_global_boundaries[{consumer_id!r}].state_witness', expected['state_witness'], size=S)
                expectation_residual = max(expectation_residual, float(np.max(np.abs(target - surface['state_witness']), initial=0.0)))
            if 'state_radius' in expected:
                expectation_residual = max(expectation_residual, abs(float(expected['state_radius']) - surface['state_radius']))
            if expectation_residual > bar:
                raise ValueError(f'global boundary identity FAILED for {consumer_id!r}: {expectation_residual:.3e} > {bar:.3e}')
        global_boundaries[consumer_id] = dict(supported=True, disposition='PASS', void_reason=None, chart_id=chart_id, state_witness=surface['state_witness'], state_radius=surface['state_radius'], source_state_witness=surface['source_state_witness'], source_witness=surface['source_witness'], source_radius=surface['source_radius'], local_surface_digest=surface['surface_digest'], expectation_residual=expectation_residual, candidates=tuple((dict(chart_id=candidate_chart, state_radius=float(radius)) for radius, _, candidate_chart, _ in candidates)))
    digest_arrays = [b, A, M_s, M_x, s_ref]
    for name in sorted(canonical_parent_maps):
        digest_arrays.append(canonical_parent_maps[name])
    for chart_id in chart_order:
        record = chart_records[chart_id]
        local = record['local_surfaces']
        digest_arrays.extend([local['chart_inequalities'], local['chart_bounds'], local['consumer_offsets'], local['consumer_pullbacks'], record['fan_offset'], record['fan_source_jacobian']])
    for interface_id in interfaces:
        record = interface_records[interface_id]
        digest_arrays.extend([record['normal'], np.array([record['bound']]), record['transition_state']])
    for probe_id in probe_order:
        digest_arrays.append(probe_records[probe_id]['state'])
    connection_digest = _digest('atlas-piecewise-controller-fan-connection-v1', arrays=tuple(digest_arrays), fields=(connection_id, controller_id, common_controller_digest, state_frame_id, source_frame_id, state_metric_id, source_metric_id, common_state_metric_digest, common_source_metric_digest, state_coordinate_ids, source_coordinate_ids, consumer_ids, decision_consumer_id, fan_orientation_id, row_ids, chart_order, tuple((chart_records[name]['chart_certificate_digest'] for name in chart_order)), tuple(interfaces), tuple((interface_records[name]['interface_digest'] for name in interfaces)), probe_order, tuple((probe_selected_charts[name] for name in probe_order)), tuple(sorted(canonical_parent_maps))))
    if expected_connection_digest is not None and str(expected_connection_digest) != connection_digest:
        raise ValueError(f'piecewise controller connection identity mismatch: expected {expected_connection_digest!r}, got {connection_digest!r}')
    total_residual = max(worst_decision_closure_residual, worst_probe_residual, max((record['equation_residual'] for record in interface_records.values()), default=0.0), max((record['decision_value_transition_residual'] for record in interface_records.values()), default=0.0), max((record['decision_jacobian_transition_residual'] for record in interface_records.values()), default=0.0))
    if total_residual > bar:
        raise ValueError(f'piecewise controller fan connection FAILED: {total_residual:.3e} > {bar:.3e}')
    return dict(state_dimension=S, source_dimension=D, fan_row_count=N, state_coordinate_ids=state_coordinate_ids, source_coordinate_ids=source_coordinate_ids, consumer_ids=consumer_ids, decision_consumer_id=decision_consumer_id, row_ids=row_ids, parent_maps=canonical_parent_maps, controller_offset=b, controller_jacobian=A, controller_id=controller_id, controller_digest=common_controller_digest, connection_id=connection_id, connection_digest=connection_digest, state_frame_id=state_frame_id, source_frame_id=source_frame_id, state_metric=M_s, source_metric=M_x, state_metric_id=state_metric_id, source_metric_id=source_metric_id, state_metric_digest=common_state_metric_digest, source_metric_digest=common_source_metric_digest, reference_state=s_ref, reference_source_movement=b + A @ s_ref, fan_orientation_id=fan_orientation_id, chart_order=chart_order, charts=chart_records, interfaces=interface_records, probe_order=probe_order, probes=probe_records, global_boundaries=global_boundaries, worst_decision_closure_residual=worst_decision_closure_residual, worst_probe_residual=worst_probe_residual, total_residual=total_residual, bar=bar, disposition='PASS', void_reason=None, operation_type='piecewise_controller_fan_connection', certificate_ok=True)

def _replay_piecewise_controller_connection(connection, *, expected_digest, rtol, atol):
    """Reconstruct a returned piecewise certificate and require its retained identity.

    The path layer receives a certificate rather than the raw chart fixture.  Replaying the
    certificate here prevents a caller from changing a local fan/Jacobian while retaining the old
    top-level digest.  The replay is still pure-array and delegates all chart/interface closure to
    :func:`piecewise_controller_fan_connection`.
    """
    if not isinstance(connection, dict):
        raise ValueError('connection must be a piecewise controller certificate dictionary')
    if connection.get('operation_type') != 'piecewise_controller_fan_connection' or not connection.get('certificate_ok', False):
        raise ValueError('connection is not a passing piecewise controller fan certificate')
    try:
        retained_digest = _require_id('connection digest', connection['connection_digest'])
        if expected_digest is not None and str(expected_digest) != retained_digest:
            raise ValueError(f'hybrid path connection identity mismatch: expected {expected_digest!r}, got {retained_digest!r}')
        chart_order = tuple(connection['chart_order'])
        probe_order = tuple(connection['probe_order'])
        charts = {}
        for chart_id in chart_order:
            chart = connection['charts'][chart_id]
            local = chart['local_surfaces']
            charts[chart_id] = dict(chart_inequalities=local['chart_inequalities'], chart_bounds=local['chart_bounds'], chart_constraint_ids=local['chart_constraint_ids'], consumer_offsets=local['consumer_offsets'], consumer_pullbacks=local['consumer_pullbacks'], fan_offset=chart['fan_offset'], fan_source_jacobian=chart['fan_source_jacobian'], fan_id=chart['fan_id'])
        interfaces = {interface_id: dict(from_chart_id=interface['from_chart_id'], to_chart_id=interface['to_chart_id'], normal=interface['normal'], bound=interface['bound'], transition_state=interface['transition_state']) for interface_id, interface in connection['interfaces'].items()}
        probe_states = {probe_id: connection['probes'][probe_id]['state'] for probe_id in probe_order}
        probe_selected_charts = {probe_id: connection['probes'][probe_id]['selected_chart'] for probe_id in probe_order}
        replay = piecewise_controller_fan_connection(connection['controller_offset'], connection['controller_jacobian'], charts, interfaces, probe_states, probe_selected_charts, state_coordinate_ids=connection['state_coordinate_ids'], source_coordinate_ids=connection['source_coordinate_ids'], consumer_ids=connection['consumer_ids'], row_ids=connection['row_ids'], parent_maps=connection['parent_maps'], controller_id=connection['controller_id'], connection_id=connection['connection_id'], state_frame_id=connection['state_frame_id'], source_frame_id=connection['source_frame_id'], state_metric_id=connection['state_metric_id'], source_metric_id=connection['source_metric_id'], decision_consumer_id=connection['decision_consumer_id'], fan_orientation_id=connection['fan_orientation_id'], reference_state=connection['reference_state'], state_metric=connection['state_metric'], source_metric=connection['source_metric'], expected_connection_digest=retained_digest, rtol=rtol, atol=atol)
    except KeyError as exc:
        raise ValueError(f'connection certificate is missing field {exc.args[0]!r}') from exc
    return replay

def hybrid_controller_fan_path_transport(connection, events, *, path_id, initial_state, initial_chart_id, memory_coordinate_ids=(), initial_memory=None, memory_fan_jacobian=None, memory_consumer_jacobian=None, memory_frame_id=None, memory_recurrence_id=None, memory_map_id=None, expected_connection_digest=None, expected_memory_digest=None, expected_event_ids=None, expected_memory_updates=None, expected_final_state=None, expected_final_chart_id=None, expected_final_memory=None, expected_segment_fan_sum=None, expected_transition_fan_sum=None, expected_geometric_fan_sum=None, expected_memory_fan_sum=None, expected_memory_consumer_sum=None, expected_final_augmented_consumers=None, expected_geometric_total_variation=None, expected_projected_loop=None, expected_geometric_disposition=None, expected_memory_disposition=None, expected_path_digest=None, rtol=1e-09, atol=1e-12):
    """Transport a complete controller fan through an ordered hybrid chart path.

    ``events`` is an ordered sequence of dictionaries.  A segment requires ``event_id``,
    ``event_type='segment'``, ``chart_id``, ``start_state``, and ``end_state``.  A transition
    requires ``event_id``, ``event_type='transition'``, ``interface_id``, ``from_chart_id``,
    ``to_chart_id``, and ``state``.  When memory coordinates are declared every event must also
    carry an explicit ``memory_delta``.

    Segment and transition transport are banked separately, but only their complete sum is compared
    with the geometric endpoint.  Optional memory is an additional state fiber with declared maps
    into fine-fan and consumer coordinates.  A closed projected state path with nonzero memory is
    therefore returned as ``STATE_FIBER_RESIDUE``; it is never promoted to geometric curvature.
    """
    rtol, atol = _check_tolerances(rtol, atol)
    path_id = _require_id('path_id', path_id)
    canonical = _replay_piecewise_controller_connection(connection, expected_digest=expected_connection_digest, rtol=rtol, atol=atol)
    S = canonical['state_dimension']
    N = canonical['fan_row_count']
    Cn = len(canonical['consumer_ids'])
    decision_index = canonical['consumer_ids'].index(canonical['decision_consumer_id'])
    bar = max(float(canonical['bar']), atol)
    if initial_chart_id not in canonical['charts']:
        raise ValueError('initial_chart_id must name one declared chart')
    initial_chart_id = _require_id('initial_chart_id', initial_chart_id)
    s_initial = _vector('initial_state', initial_state, size=S)
    memory_coordinate_ids = tuple(memory_coordinate_ids)
    if any((not isinstance(value, str) or not value for value in memory_coordinate_ids)):
        raise ValueError('memory_coordinate_ids must contain non-empty strings')
    if len(set(memory_coordinate_ids)) != len(memory_coordinate_ids):
        raise ValueError('memory_coordinate_ids must be unique')
    M = len(memory_coordinate_ids)
    if M:
        memory_frame_id = _require_id('memory_frame_id', memory_frame_id)
        memory_recurrence_id = _require_id('memory_recurrence_id', memory_recurrence_id)
        memory_map_id = _require_id('memory_map_id', memory_map_id)
        m_initial = np.zeros(M, np.float64) if initial_memory is None else _vector('initial_memory', initial_memory, size=M)
        H_f = _matrix('memory_fan_jacobian', memory_fan_jacobian, shape=(N, M))
        H_q = _matrix('memory_consumer_jacobian', memory_consumer_jacobian, shape=(Cn, M))
    else:
        if any((value is not None for value in (initial_memory, memory_fan_jacobian, memory_consumer_jacobian, memory_frame_id, memory_recurrence_id, memory_map_id))):
            raise ValueError('memory metadata/maps require declared memory coordinates')
        m_initial = np.zeros(0, np.float64)
        H_f = np.zeros((N, 0), np.float64)
        H_q = np.zeros((Cn, 0), np.float64)
        memory_frame_id = memory_recurrence_id = memory_map_id = None
    memory_decision_residual = float(np.max(np.abs(H_f.sum(axis=0) - H_q[decision_index]), initial=0.0))
    if memory_decision_residual > bar:
        raise ValueError('memory fine-fan map does not recover the decision-consumer memory map')
    memory_digest = _digest('atlas-controller-memory-fiber-v1', arrays=(H_f, H_q), fields=(memory_coordinate_ids, memory_frame_id, memory_recurrence_id, memory_map_id, canonical['row_ids'], canonical['consumer_ids'], canonical['decision_consumer_id'], canonical['fan_orientation_id']))
    if expected_memory_digest is not None and str(expected_memory_digest) != memory_digest:
        raise ValueError(f'hybrid path memory identity mismatch: expected {expected_memory_digest!r}, got {memory_digest!r}')
    if not isinstance(events, (list, tuple)) or not events:
        raise ValueError('events must be a non-empty ordered sequence')
    expected_memory_updates = None if expected_memory_updates is None else dict(expected_memory_updates)

    def chart_evaluation(chart_id, state):
        chart = canonical['charts'][chart_id]
        local = chart['local_surfaces']
        delta_x = canonical['controller_offset'] + canonical['controller_jacobian'] @ state
        consumer_values = local['consumer_offsets'] + local['consumer_pullbacks'] @ delta_x
        fan = chart['fan_offset'] + chart['fan_source_jacobian'] @ delta_x
        parents = {name: push @ fan for name, push in canonical['parent_maps'].items()}
        return dict(state=state.copy(), delta_x=delta_x, consumer_values=consumer_values, consumer_state_jacobians=local['consumer_pullbacks'] @ canonical['controller_jacobian'], fan=fan, fan_state_jacobian=chart['fan_state_jacobian'], parents=parents)

    def chart_membership(chart_id, state):
        local = canonical['charts'][chart_id]['local_surfaces']
        inequalities = local['chart_inequalities']
        excess = float(np.max(inequalities @ state - local['chart_bounds'], initial=-np.inf)) if inequalities.shape[0] else -np.inf
        return (bool(excess <= bar), max(0.0, excess))
    initial_member, initial_excess = chart_membership(initial_chart_id, s_initial)
    if not initial_member:
        raise ValueError('initial_state lies outside initial_chart_id')
    initial_geometric = chart_evaluation(initial_chart_id, s_initial)
    current_state = s_initial.copy()
    current_chart = initial_chart_id
    current_memory = m_initial.copy()
    event_records = []
    event_ids = []
    digest_arrays = [s_initial, m_initial, H_f, H_q]
    digest_fields = []
    for event_index, raw in enumerate(events):
        if not isinstance(raw, dict):
            raise ValueError(f'event {event_index} must be a dictionary')
        event_id = _require_id(f'events[{event_index}].event_id', raw.get('event_id'))
        event_type = raw.get('event_type')
        if event_type not in ('segment', 'transition'):
            raise ValueError(f'event {event_id!r} has unsupported event_type {event_type!r}')
        if event_id in event_ids:
            raise ValueError(f'duplicate event identity {event_id!r}')
        event_ids.append(event_id)
        if M:
            if 'memory_delta' not in raw:
                raise ValueError(f'event {event_id!r} omits its explicit memory_delta')
            memory_delta = _vector(f'events[{event_id!r}].memory_delta', raw['memory_delta'], size=M)
        else:
            if 'memory_delta' in raw:
                raise ValueError(f'event {event_id!r} declares memory_delta without memory coordinates')
            memory_delta = np.zeros(0, np.float64)
        memory_expectation_residual = 0.0
        if expected_memory_updates is not None:
            if event_id not in expected_memory_updates:
                raise ValueError(f'expected_memory_updates omits event {event_id!r}')
            target = _vector(f'expected_memory_updates[{event_id!r}]', expected_memory_updates[event_id], size=M)
            memory_expectation_residual = float(np.max(np.abs(memory_delta - target), initial=0.0))
        start_memory = current_memory.copy()
        end_memory = current_memory + memory_delta
        if event_type == 'segment':
            chart_id = raw.get('chart_id')
            if chart_id != current_chart:
                raise ValueError(f'segment {event_id!r} chart {chart_id!r} does not match current chart {current_chart!r}')
            start_state = _vector(f'events[{event_id!r}].start_state', raw.get('start_state'), size=S)
            end_state = _vector(f'events[{event_id!r}].end_state', raw.get('end_state'), size=S)
            state_continuity_residual = float(np.max(np.abs(start_state - current_state), initial=0.0))
            start_member, start_excess = chart_membership(chart_id, start_state)
            end_member, end_excess = chart_membership(chart_id, end_state)
            if not start_member or not end_member:
                raise ValueError(f'segment {event_id!r} has an endpoint outside chart {chart_id!r}')
            start_eval = chart_evaluation(chart_id, start_state)
            end_eval = chart_evaluation(chart_id, end_state)
            state_delta = end_state - start_state
            geometric_fan_delta = end_eval['fan'] - start_eval['fan']
            predicted_fan_delta = start_eval['fan_state_jacobian'] @ state_delta
            geometric_consumer_delta = end_eval['consumer_values'] - start_eval['consumer_values']
            predicted_consumer_delta = start_eval['consumer_state_jacobians'] @ state_delta
            fan_prediction_residual = float(np.max(np.abs(geometric_fan_delta - predicted_fan_delta), initial=0.0))
            consumer_prediction_residual = float(np.max(np.abs(geometric_consumer_delta - predicted_consumer_delta), initial=0.0))
            transition_state_jacobian = np.zeros((N, S), np.float64)
            transition_consumer_state_jacobian = np.zeros((Cn, S), np.float64)
            interface_id = from_chart_id = to_chart_id = None
            end_chart = chart_id
            operating_point_residual = orientation_residual = 0.0
            current_state = end_state.copy()
            digest_arrays.extend([start_state, end_state, memory_delta])
            digest_fields.append((event_id, event_type, chart_id))
        else:
            interface_id = raw.get('interface_id')
            if interface_id not in canonical['interfaces']:
                raise ValueError(f'transition {event_id!r} names an undeclared interface')
            interface = canonical['interfaces'][interface_id]
            from_chart_id = raw.get('from_chart_id')
            to_chart_id = raw.get('to_chart_id')
            if from_chart_id != current_chart:
                raise ValueError(f'transition {event_id!r} does not leave current chart {current_chart!r}')
            if from_chart_id != interface['from_chart_id'] or to_chart_id != interface['to_chart_id']:
                raise ValueError(f'transition {event_id!r} reverses or changes interface identity')
            transition_state = _vector(f'events[{event_id!r}].state', raw.get('state'), size=S)
            state_continuity_residual = float(np.max(np.abs(transition_state - current_state), initial=0.0))
            operating_point_residual = float(np.max(np.abs(transition_state - interface['transition_state']), initial=0.0))
            from_member, from_excess = chart_membership(from_chart_id, transition_state)
            to_member, to_excess = chart_membership(to_chart_id, transition_state)
            if not from_member or not to_member:
                raise ValueError(f'transition {event_id!r} lies outside its shared interface')
            start_excess, end_excess = (from_excess, to_excess)
            start_eval = chart_evaluation(from_chart_id, transition_state)
            end_eval = chart_evaluation(to_chart_id, transition_state)
            state_delta = np.zeros(S, np.float64)
            geometric_fan_delta = end_eval['fan'] - start_eval['fan']
            predicted_fan_delta = interface['transition_fan']
            geometric_consumer_delta = end_eval['consumer_values'] - start_eval['consumer_values']
            predicted_consumer_delta = interface['consumer_value_transition']
            fan_prediction_residual = float(np.max(np.abs(geometric_fan_delta - predicted_fan_delta), initial=0.0))
            consumer_prediction_residual = float(np.max(np.abs(geometric_consumer_delta - predicted_consumer_delta), initial=0.0))
            transition_state_jacobian = interface['transition_state_jacobian']
            transition_consumer_state_jacobian = interface['consumer_state_jacobian_transition']
            orientation_residual = max(float(np.max(np.abs(end_eval['fan_state_jacobian'] - start_eval['fan_state_jacobian'] - transition_state_jacobian), initial=0.0)), float(np.max(np.abs(end_eval['consumer_state_jacobians'] - start_eval['consumer_state_jacobians'] - transition_consumer_state_jacobian), initial=0.0)))
            end_chart = to_chart_id
            current_state = transition_state.copy()
            current_chart = to_chart_id
            digest_arrays.extend([transition_state, memory_delta])
            digest_fields.append((event_id, event_type, interface_id, from_chart_id, to_chart_id))
        memory_fan_delta = H_f @ memory_delta
        memory_consumer_delta = H_q @ memory_delta
        augmented_fan_delta = geometric_fan_delta + memory_fan_delta
        augmented_consumer_delta = geometric_consumer_delta + memory_consumer_delta
        decision_geometric_residual = abs(float(geometric_fan_delta.sum()) - float(geometric_consumer_delta[decision_index]))
        decision_memory_residual = abs(float(memory_fan_delta.sum()) - float(memory_consumer_delta[decision_index]))
        parents = {name: dict(geometric_fan_delta=push @ geometric_fan_delta, predicted_geometric_fan_delta=push @ predicted_fan_delta, memory_fan_delta=push @ memory_fan_delta, augmented_fan_delta=push @ augmented_fan_delta, transition_state_jacobian=push @ transition_state_jacobian) for name, push in canonical['parent_maps'].items()}
        event_residual = max(state_continuity_residual, start_excess, end_excess, operating_point_residual, orientation_residual, fan_prediction_residual, consumer_prediction_residual, decision_geometric_residual, decision_memory_residual, memory_expectation_residual)
        if event_residual > bar:
            raise ValueError(f'hybrid path event {event_id!r} FAILED: {event_residual:.3e} > {bar:.3e}')
        event_records.append(dict(event_index=event_index, event_id=event_id, event_type=event_type, start_state=start_eval['state'], end_state=end_eval['state'], state_delta=state_delta, start_chart_id=start_eval.get('chart_id', raw.get('chart_id') if event_type == 'segment' else from_chart_id), end_chart_id=end_chart, chart_id=raw.get('chart_id') if event_type == 'segment' else None, interface_id=interface_id, from_chart_id=from_chart_id, to_chart_id=to_chart_id, start_source_movement=start_eval['delta_x'], end_source_movement=end_eval['delta_x'], start_geometric_fan=start_eval['fan'], end_geometric_fan=end_eval['fan'], start_geometric_consumers=start_eval['consumer_values'], end_geometric_consumers=end_eval['consumer_values'], geometric_fan_delta=geometric_fan_delta, predicted_geometric_fan_delta=predicted_fan_delta, geometric_consumer_delta=geometric_consumer_delta, predicted_geometric_consumer_delta=predicted_consumer_delta, transition_state_jacobian=transition_state_jacobian, transition_consumer_state_jacobian=transition_consumer_state_jacobian, start_memory=start_memory, memory_delta=memory_delta, end_memory=end_memory, memory_fan_delta=memory_fan_delta, memory_consumer_delta=memory_consumer_delta, augmented_fan_delta=augmented_fan_delta, augmented_consumer_delta=augmented_consumer_delta, parents=parents, geometric_total_variation=float(np.sum(np.abs(geometric_fan_delta))), state_continuity_residual=state_continuity_residual, operating_point_residual=operating_point_residual, orientation_residual=orientation_residual, fan_prediction_residual=fan_prediction_residual, consumer_prediction_residual=consumer_prediction_residual, decision_geometric_residual=decision_geometric_residual, decision_memory_residual=decision_memory_residual, memory_expectation_residual=memory_expectation_residual, event_residual=event_residual))
        current_memory = end_memory
    event_ids = tuple(event_ids)
    if expected_event_ids is not None and tuple(expected_event_ids) != event_ids:
        raise ValueError(f'hybrid path event order mismatch: expected {tuple(expected_event_ids)!r}, got {event_ids!r}')
    if expected_memory_updates is not None and set(expected_memory_updates) != set(event_ids):
        raise ValueError('expected_memory_updates must name every and only declared event')

    def event_sum(field, event_type=None, size=None):
        selected = [record[field] for record in event_records if event_type is None or record['event_type'] == event_type]
        if not selected:
            return np.zeros(size, np.float64)
        return np.sum(np.stack(selected), axis=0)
    segment_fan_sum = event_sum('geometric_fan_delta', 'segment', (N,))
    transition_fan_sum = event_sum('geometric_fan_delta', 'transition', (N,))
    geometric_fan_sum = event_sum('geometric_fan_delta', size=(N,))
    memory_fan_sum = event_sum('memory_fan_delta', size=(N,))
    augmented_fan_sum = event_sum('augmented_fan_delta', size=(N,))
    segment_consumer_sum = event_sum('geometric_consumer_delta', 'segment', (Cn,))
    transition_consumer_sum = event_sum('geometric_consumer_delta', 'transition', (Cn,))
    geometric_consumer_sum = event_sum('geometric_consumer_delta', size=(Cn,))
    memory_consumer_sum = event_sum('memory_consumer_delta', size=(Cn,))
    augmented_consumer_sum = event_sum('augmented_consumer_delta', size=(Cn,))
    transition_state_jacobian_sum = event_sum('transition_state_jacobian', 'transition', (N, S))
    transition_consumer_state_jacobian_sum = event_sum('transition_consumer_state_jacobian', 'transition', (Cn, S))
    geometric_total_variation = float(sum((record['geometric_total_variation'] for record in event_records)))
    final_geometric = chart_evaluation(current_chart, current_state)
    direct_geometric_fan_delta = final_geometric['fan'] - initial_geometric['fan']
    direct_geometric_consumer_delta = final_geometric['consumer_values'] - initial_geometric['consumer_values']
    direct_memory_fan_delta = H_f @ (current_memory - m_initial)
    direct_memory_consumer_delta = H_q @ (current_memory - m_initial)
    direct_augmented_fan_delta = direct_geometric_fan_delta + direct_memory_fan_delta
    direct_augmented_consumer_delta = direct_geometric_consumer_delta + direct_memory_consumer_delta
    geometric_telescope_residual = max(float(np.max(np.abs(geometric_fan_sum - direct_geometric_fan_delta), initial=0.0)), float(np.max(np.abs(geometric_consumer_sum - direct_geometric_consumer_delta), initial=0.0)))
    memory_telescope_residual = max(float(np.max(np.abs(memory_fan_sum - direct_memory_fan_delta), initial=0.0)), float(np.max(np.abs(memory_consumer_sum - direct_memory_consumer_delta), initial=0.0)))
    augmented_telescope_residual = max(float(np.max(np.abs(augmented_fan_sum - direct_augmented_fan_delta), initial=0.0)), float(np.max(np.abs(augmented_consumer_sum - direct_augmented_consumer_delta), initial=0.0)))
    projected_state_residual = float(np.max(np.abs(current_state - s_initial), initial=0.0))
    projected_source_residual = float(np.max(np.abs(final_geometric['delta_x'] - initial_geometric['delta_x']), initial=0.0))
    projected_loop_closed = bool(projected_state_residual <= bar and projected_source_residual <= bar and (current_chart == initial_chart_id))
    geometric_residue_norm = float(np.sum(np.abs(geometric_fan_sum)))
    memory_state_residue_norm = float(np.sum(np.abs(current_memory - m_initial)))
    if not projected_loop_closed:
        geometric_disposition = 'OPEN_PATH'
    elif geometric_residue_norm <= bar:
        geometric_disposition = 'FLAT_COMPLETE_TELESCOPE'
    else:
        geometric_disposition = 'NONZERO_GEOMETRIC_RESIDUE_UNINTERPRETED'
    if not M:
        memory_disposition = 'NO_MEMORY_COORDINATE'
    elif not projected_loop_closed:
        memory_disposition = 'OPEN_PROJECTED_PATH'
    elif memory_state_residue_norm <= bar:
        memory_disposition = 'NO_STATE_FIBER_RESIDUE'
    else:
        memory_disposition = 'STATE_FIBER_RESIDUE'
    transition_only_false_holonomy = bool(projected_loop_closed and geometric_disposition == 'FLAT_COMPLETE_TELESCOPE' and (float(np.sum(np.abs(transition_fan_sum))) > bar) and (float(np.max(np.abs(segment_fan_sum + transition_fan_sum), initial=0.0)) <= bar))
    parent_telescopes = {}
    for name, push in canonical['parent_maps'].items():
        direct_geometric = push @ direct_geometric_fan_delta
        direct_memory = push @ direct_memory_fan_delta
        geometric = push @ geometric_fan_sum
        memory = push @ memory_fan_sum
        augmented = push @ augmented_fan_sum
        parent_telescopes[name] = dict(event_deltas=tuple((record['parents'][name] for record in event_records)), segment_geometric_fan_sum=push @ segment_fan_sum, transition_geometric_fan_sum=push @ transition_fan_sum, geometric_fan_sum=geometric, memory_fan_sum=memory, augmented_fan_sum=augmented, direct_geometric_endpoint_delta=direct_geometric, direct_memory_endpoint_delta=direct_memory, direct_augmented_endpoint_delta=direct_geometric + direct_memory, geometric_telescope_residual=float(np.max(np.abs(geometric - direct_geometric), initial=0.0)), memory_telescope_residual=float(np.max(np.abs(memory - direct_memory), initial=0.0)), augmented_telescope_residual=float(np.max(np.abs(augmented - direct_geometric - direct_memory), initial=0.0)), transition_state_jacobian_sum=push @ transition_state_jacobian_sum)
    path_digest = _digest('atlas-hybrid-controller-fan-path-v1', arrays=tuple(digest_arrays), fields=(path_id, canonical['connection_digest'], memory_digest, initial_chart_id, event_ids, tuple(digest_fields)))
    if expected_path_digest is not None and str(expected_path_digest) != path_digest:
        raise ValueError(f'hybrid path identity mismatch: expected {expected_path_digest!r}, got {path_digest!r}')
    expectation_residuals = {}

    def check_expected_vector(name, expected, actual, size):
        if expected is None:
            return
        target = _vector(name, expected, size=size)
        residual = float(np.max(np.abs(target - actual), initial=0.0))
        expectation_residuals[name] = residual
        if residual > bar:
            raise ValueError(f'{name} FAILED: {residual:.3e} > {bar:.3e}')
    check_expected_vector('expected_final_state', expected_final_state, current_state, S)
    check_expected_vector('expected_final_memory', expected_final_memory, current_memory, M)
    check_expected_vector('expected_segment_fan_sum', expected_segment_fan_sum, segment_fan_sum, N)
    check_expected_vector('expected_transition_fan_sum', expected_transition_fan_sum, transition_fan_sum, N)
    check_expected_vector('expected_geometric_fan_sum', expected_geometric_fan_sum, geometric_fan_sum, N)
    check_expected_vector('expected_memory_fan_sum', expected_memory_fan_sum, memory_fan_sum, N)
    check_expected_vector('expected_memory_consumer_sum', expected_memory_consumer_sum, memory_consumer_sum, Cn)
    final_augmented_consumers = final_geometric['consumer_values'] + H_q @ current_memory
    check_expected_vector('expected_final_augmented_consumers', expected_final_augmented_consumers, final_augmented_consumers, Cn)
    if expected_final_chart_id is not None and expected_final_chart_id != current_chart:
        raise ValueError(f'expected_final_chart_id mismatch: expected {expected_final_chart_id!r}, got {current_chart!r}')
    if expected_geometric_total_variation is not None:
        expected_total_variation = float(expected_geometric_total_variation)
        if not np.isfinite(expected_total_variation):
            raise ValueError('expected_geometric_total_variation must be finite')
        residual = abs(expected_total_variation - geometric_total_variation)
        expectation_residuals['expected_geometric_total_variation'] = residual
        if residual > bar:
            raise ValueError('expected_geometric_total_variation mismatch')
    if expected_projected_loop is not None:
        if not isinstance(expected_projected_loop, (bool, np.bool_)):
            raise ValueError('expected_projected_loop must be boolean')
        if bool(expected_projected_loop) != projected_loop_closed:
            raise ValueError('expected_projected_loop mismatch')
    if expected_geometric_disposition is not None and expected_geometric_disposition != geometric_disposition:
        raise ValueError('expected_geometric_disposition mismatch')
    if expected_memory_disposition is not None and expected_memory_disposition != memory_disposition:
        raise ValueError('expected_memory_disposition mismatch')
    total_residual = max(memory_decision_residual, initial_excess, max((record['event_residual'] for record in event_records), default=0.0), geometric_telescope_residual, memory_telescope_residual, augmented_telescope_residual, max((record['geometric_telescope_residual'] for record in parent_telescopes.values()), default=0.0), max((record['memory_telescope_residual'] for record in parent_telescopes.values()), default=0.0), max((record['augmented_telescope_residual'] for record in parent_telescopes.values()), default=0.0), max(expectation_residuals.values(), default=0.0))
    if total_residual > bar:
        raise ValueError(f'hybrid controller fan path FAILED: {total_residual:.3e} > {bar:.3e}')
    return dict(path_id=path_id, path_digest=path_digest, connection_id=canonical['connection_id'], connection_digest=canonical['connection_digest'], state_coordinate_ids=canonical['state_coordinate_ids'], source_coordinate_ids=canonical['source_coordinate_ids'], consumer_ids=canonical['consumer_ids'], decision_consumer_id=canonical['decision_consumer_id'], row_ids=canonical['row_ids'], parent_maps=canonical['parent_maps'], event_order=event_ids, events={record['event_id']: record for record in event_records}, event_records=tuple(event_records), initial_state=s_initial, final_state=current_state, initial_chart_id=initial_chart_id, final_chart_id=current_chart, initial_source_movement=initial_geometric['delta_x'], final_source_movement=final_geometric['delta_x'], projected_state_residual=projected_state_residual, projected_source_residual=projected_source_residual, projected_loop_closed=projected_loop_closed, initial_geometric_fan=initial_geometric['fan'], final_geometric_fan=final_geometric['fan'], initial_geometric_consumers=initial_geometric['consumer_values'], final_geometric_consumers=final_geometric['consumer_values'], segment_fan_sum=segment_fan_sum, transition_fan_sum=transition_fan_sum, geometric_fan_sum=geometric_fan_sum, memory_fan_sum=memory_fan_sum, augmented_fan_sum=augmented_fan_sum, segment_consumer_sum=segment_consumer_sum, transition_consumer_sum=transition_consumer_sum, geometric_consumer_sum=geometric_consumer_sum, memory_consumer_sum=memory_consumer_sum, augmented_consumer_sum=augmented_consumer_sum, direct_geometric_endpoint_fan_delta=direct_geometric_fan_delta, direct_geometric_endpoint_consumer_delta=direct_geometric_consumer_delta, direct_memory_endpoint_fan_delta=direct_memory_fan_delta, direct_memory_endpoint_consumer_delta=direct_memory_consumer_delta, direct_augmented_endpoint_fan_delta=direct_augmented_fan_delta, direct_augmented_endpoint_consumer_delta=direct_augmented_consumer_delta, final_augmented_fan=final_geometric['fan'] + H_f @ current_memory, final_augmented_consumers=final_augmented_consumers, geometric_telescope_residual=geometric_telescope_residual, memory_telescope_residual=memory_telescope_residual, augmented_telescope_residual=augmented_telescope_residual, geometric_total_variation=geometric_total_variation, transition_state_jacobian_sum=transition_state_jacobian_sum, transition_consumer_state_jacobian_sum=transition_consumer_state_jacobian_sum, transition_only_false_holonomy=transition_only_false_holonomy, parent_telescopes=parent_telescopes, memory_coordinate_ids=memory_coordinate_ids, memory_frame_id=memory_frame_id, memory_recurrence_id=memory_recurrence_id, memory_map_id=memory_map_id, memory_fan_jacobian=H_f, memory_consumer_jacobian=H_q, memory_digest=memory_digest, memory_decision_residual=memory_decision_residual, initial_memory=m_initial, final_memory=current_memory, memory_state_residue=current_memory - m_initial, geometric_curvature=dict(disposition=geometric_disposition, certified_flat=bool(geometric_disposition == 'FLAT_COMPLETE_TELESCOPE'), complete_event_residue=geometric_fan_sum, transition_only_residue=transition_fan_sum, memory_excluded=True), projected_memory_residue=dict(disposition=memory_disposition, state_residue=current_memory - m_initial, fine_fan_residue=memory_fan_sum, consumer_residue=memory_consumer_sum, geometric_curvature_claim=False), expectation_residuals=expectation_residuals, total_residual=total_residual, bar=bar, disposition='PASS', void_reason=None, operation_type='hybrid_controller_fan_path_transport', certificate_ok=True)

def evaluator_bank_coverage(evaluator_pullbacks, truth_pullback, weights, *, evaluator_ids, truth_id, source_frame_id, metric_id, metric=None, support_mask=None, declared_norms=None, deployed_pullback=None, expected_bank_digest=None, rtol=1e-09, atol=1e-12):
    """Certify truth coverage by a named evaluator bank and reconstruct its deployed scalar score.

    The raw evaluator pullbacks are rows ``g_i``.  On their supported nonzero rows, this reader forms
    the metric-normalized Gram ``R_E`` and truth correlations ``s`` and returns

        ``omega = 1 - s.T @ pinv(R_E) @ s``.

    Scalar weights remain separate: ``g_score = sum_i weights[i] * g_i``.  ``declared_norms`` and
    ``deployed_pullback`` are optional independent metadata ties; if supplied, a mismatch raises.
    Zero/unsupported truth or an empty evaluator span returns coverage VOID rather than a forged zero.
    A selector using an unsupported or zero deployed direction is separately marked VOID.
    """
    rtol, atol = _check_tolerances(rtol, atol)
    G = _matrix('evaluator_pullbacks', evaluator_pullbacks)
    if G.shape[0] == 0 or G.shape[1] == 0:
        raise ValueError('evaluator_pullbacks must contain at least one non-empty pullback')
    K, D = G.shape
    truth = _vector('truth_pullback', truth_pullback, size=D)
    w = _vector('weights', weights, size=K)
    source_frame_id = _require_id('source_frame_id', source_frame_id)
    metric_id = _require_id('metric_id', metric_id)
    truth_id = _require_id('truth_id', truth_id)
    evaluator_ids = tuple(evaluator_ids)
    if len(evaluator_ids) != K or any((not isinstance(x, str) or not x for x in evaluator_ids)):
        raise ValueError('evaluator_ids must contain one non-empty string per evaluator pullback')
    if len(set(evaluator_ids)) != K:
        raise ValueError('evaluator_ids must be unique')
    M, metric_symmetry_residual, metric_min_eigenvalue = _metric(metric, D, rtol=rtol, atol=atol)
    norm_sq = np.einsum('ki,ij,kj->k', G, M, G)
    norms = np.sqrt(np.maximum(norm_sq, 0.0))
    truth_norm = float(np.sqrt(max(float(truth @ M @ truth), 0.0)))
    norm_scale = max(float(np.max(norms)), truth_norm, 1.0)
    support_floor = max(atol, rtol * norm_scale)
    if support_mask is None:
        declared_support = np.ones(K, dtype=bool)
    else:
        raw_support = np.asarray(support_mask)
        if raw_support.shape != (K,):
            raise ValueError(f'support_mask must have shape ({K},), got {raw_support.shape}')
        declared_support = raw_support.astype(bool)
        if not np.array_equal(raw_support, declared_support):
            raise ValueError('support_mask must be boolean-valued')
    effective_support = declared_support & (norms > support_floor)
    supported_indices = np.flatnonzero(effective_support)
    if declared_norms is not None:
        declared_norms = _vector('declared_norms', declared_norms, size=K)
        norm_residual = float(np.max(np.abs(declared_norms - norms)))
        norm_bar = max(atol, rtol * max(float(np.max(norms)), 1.0))
        if norm_residual > norm_bar:
            raise ValueError(f'evaluator-bank norm identity FAILED: residual {norm_residual:.3e} > {norm_bar:.3e}')
    else:
        norm_residual = 0.0
    unit = np.zeros_like(G)
    nonzero = norms > support_floor
    unit[nonzero] = G[nonzero] / norms[nonzero, None]
    score_pullback = w @ G
    score_from_norms = w * norms @ unit
    selector_reconstruction_residual = float(np.max(np.abs(score_pullback - score_from_norms)))
    selector_bar = max(atol, rtol * max(float(np.max(np.abs(score_pullback), initial=0.0)), 1.0))
    if selector_reconstruction_residual > selector_bar:
        raise ValueError(f'evaluator selector reconstruction FAILED: residual {selector_reconstruction_residual:.3e} > {selector_bar:.3e}')
    if deployed_pullback is not None:
        deployed = _vector('deployed_pullback', deployed_pullback, size=D)
        deployed_residual = float(np.max(np.abs(deployed - score_pullback)))
        if deployed_residual > selector_bar:
            raise ValueError(f'deployed evaluator pullback identity FAILED: residual {deployed_residual:.3e} > {selector_bar:.3e}')
    else:
        deployed_residual = 0.0
    bank_digest = _digest('atlas-evaluator-bank-v1', arrays=(G, norms, declared_support.astype(np.uint8), M), fields=(evaluator_ids, source_frame_id, metric_id))
    if expected_bank_digest is not None and str(expected_bank_digest) != bank_digest:
        raise ValueError(f'evaluator-bank identity mismatch: expected {expected_bank_digest!r}, got {bank_digest!r}')
    selector_digest = _digest('atlas-evaluator-selector-v1', arrays=(w, score_pullback), fields=(bank_digest, source_frame_id))
    coverage_digest = _digest('atlas-evaluator-coverage-v1', arrays=(G, truth, w, M, declared_support.astype(np.uint8)), fields=(evaluator_ids, truth_id, source_frame_id, metric_id))
    weight_floor = max(atol, rtol * max(float(np.max(np.abs(w), initial=0.0)), 1.0))
    selector_support_ok = not bool(np.any((np.abs(w) > weight_floor) & ~effective_support))
    selector_norm = float(np.sqrt(max(float(score_pullback @ M @ score_pullback), 0.0)))
    selector_valid = bool(selector_support_ok and selector_norm > support_floor)
    truth_valid = truth_norm > support_floor
    coverage_valid = bool(truth_valid and supported_indices.size > 0)
    R_E = s = normalized_truth = projected_truth = None
    omega = omega_direct = omega_identity_residual = None
    augmented_min_eigenvalue = augmented_psd_residual = None
    if coverage_valid:
        U = unit[supported_indices]
        normalized_truth = truth / truth_norm
        R_E = U @ M @ U.T
        s = U @ M @ normalized_truth
        pinv = np.linalg.pinv(R_E, rcond=max(rtol, np.finfo(np.float64).eps * max(R_E.shape)))
        coeff = pinv @ s
        projected_truth = U.T @ coeff
        omega = float(1.0 - s @ pinv @ s)
        remainder = normalized_truth - projected_truth
        omega_direct = float(remainder @ M @ remainder)
        omega_identity_residual = abs(omega - omega_direct)
        omega_bar = max(atol, rtol)
        if omega < -omega_bar or omega > 1.0 + omega_bar or omega_identity_residual > omega_bar:
            raise ValueError(f'evaluator-bank coverage certificate FAILED: omega={omega:.17g}, direct={omega_direct:.17g}, identity residual={omega_identity_residual:.3e}')
        omega = float(np.clip(omega, 0.0, 1.0))
        omega_direct = float(np.clip(omega_direct, 0.0, 1.0))
        augmented = np.block([[np.ones((1, 1), np.float64), s[None, :]], [s[:, None], R_E]])
        augmented_min_eigenvalue = float(np.linalg.eigvalsh(0.5 * (augmented + augmented.T)).min())
        augmented_psd_residual = max(0.0, -augmented_min_eigenvalue)
        if augmented_psd_residual > omega_bar:
            raise ValueError(f'evaluator-bank augmented Gram is not PSD: residual {augmented_psd_residual:.3e} > {omega_bar:.3e}')
    if not coverage_valid:
        disposition = 'VOID'
        void_reason = 'zero_truth_pullback' if not truth_valid else 'empty_evaluator_support'
    elif not selector_valid:
        disposition = 'PASS_WITH_SELECTOR_VOID'
        void_reason = None
    else:
        disposition = 'PASS'
        void_reason = None
    selector_void_reason = None
    if not selector_valid:
        selector_void_reason = 'selector_uses_unsupported_evaluator' if not selector_support_ok else 'zero_deployed_evaluator_pullback'
    return dict(evaluator_pullbacks=G.copy(), evaluator_ids=evaluator_ids, evaluator_norms=norms, truth_pullback=truth.copy(), truth_id=truth_id, truth_norm=truth_norm, weights=w.copy(), deployed_pullback=score_pullback, unit_pullbacks=unit, declared_support_mask=declared_support, support_mask=effective_support, supported_indices=supported_indices, R_E=R_E, s=s, normalized_truth=normalized_truth, projected_truth=projected_truth, omega=omega, omega_direct=omega_direct, omega_identity_residual=omega_identity_residual, augmented_min_eigenvalue=augmented_min_eigenvalue, augmented_psd_residual=augmented_psd_residual, selector_reconstruction_residual=selector_reconstruction_residual, declared_norm_residual=norm_residual, deployed_pullback_residual=deployed_residual, selector_norm=selector_norm, selector_valid=selector_valid, selector_void_reason=selector_void_reason, coverage_valid=coverage_valid, truth_valid=truth_valid, source_frame_id=source_frame_id, metric_id=metric_id, metric=M, metric_symmetry_residual=metric_symmetry_residual, metric_min_eigenvalue=metric_min_eigenvalue, support_floor=support_floor, bank_digest=bank_digest, selector_digest=selector_digest, coverage_digest=coverage_digest, disposition=disposition, void_reason=void_reason, operation_type='evaluator_bank_coverage', certificate_ok=True)

def linear_proxy_certificate(evaluator_pullback, truth_pullback, subspace_basis, *, gamma, source_frame_id, metric_id, metric=None, rtol=1e-09, atol=1e-12):
    """Certify the full-subspace proxy theorem and minimum metric dose.

    ``subspace_basis`` has shape ``[source_dim, subspace_dim]`` and must have full column rank.  The
    theorem bar is

        ``G(S) is empty iff P_S g_T = alpha P_S g_E`` for some ``alpha > 0``.

    For a positive evaluator gain ``gamma`` and positive-definite metric ``M``, the reader also solves
    the two-constraint convex quadratic exactly in subspace coordinates.  Infeasibility returns
    ``r_G=inf``; a zero/unsupported restricted pullback returns VOID.
    """
    rtol, atol = _check_tolerances(rtol, atol)
    g_E = _vector('evaluator_pullback', evaluator_pullback)
    g_T = _vector('truth_pullback', truth_pullback, size=g_E.size)
    D = g_E.size
    basis = _matrix('subspace_basis', subspace_basis)
    if basis.shape[0] != D or basis.shape[1] == 0:
        raise ValueError(f'subspace_basis must have shape ({D}, r) with r>=1, got {basis.shape}')
    gamma = float(gamma)
    if not np.isfinite(gamma) or gamma <= 0.0:
        raise ValueError('linear_proxy_certificate: gamma must be finite and positive')
    source_frame_id = _require_id('source_frame_id', source_frame_id)
    metric_id = _require_id('metric_id', metric_id)
    M, metric_symmetry_residual, metric_min_eigenvalue = _metric(metric, D, rtol=rtol, atol=atol)
    singular = np.linalg.svd(basis, compute_uv=False)
    rank_floor = max(atol, rtol * max(float(singular.max()), 1.0))
    if int(np.count_nonzero(singular > rank_floor)) != basis.shape[1]:
        raise ValueError('linear_proxy_certificate: subspace_basis is rank deficient')
    Q, _ = np.linalg.qr(basis, mode='reduced')
    projector = Q @ Q.T
    projector_residual = max(float(np.max(np.abs(projector @ projector - projector))), float(np.max(np.abs(projector - projector.T))))
    projector_bar = max(atol, rtol)
    if projector_residual > projector_bar:
        raise ValueError(f'linear_proxy_certificate: subspace projector FAILED: residual {projector_residual:.3e} > {projector_bar:.3e}')
    e = projector @ g_E
    t = projector @ g_T
    e_norm = float(np.linalg.norm(e))
    t_norm = float(np.linalg.norm(t))
    support_floor = max(atol, rtol * max(e_norm, t_norm, 1.0))
    subspace_digest = _digest('atlas-linear-admissible-subspace-v1', arrays=(basis, projector), fields=(source_frame_id,))
    metric_digest = _digest('atlas-proxy-metric-v1', arrays=(M,), fields=(source_frame_id, metric_id))
    proxy_digest = _digest('atlas-linear-proxy-certificate-v1', arrays=(g_E, g_T, basis, M), fields=(gamma, source_frame_id, metric_id))
    common = dict(evaluator_pullback=g_E.copy(), truth_pullback=g_T.copy(), subspace_basis=basis.copy(), orthonormal_basis=Q, projector=projector, restricted_evaluator=e, restricted_truth=t, restricted_evaluator_norm=e_norm, restricted_truth_norm=t_norm, projector_residual=projector_residual, source_frame_id=source_frame_id, metric_id=metric_id, metric=M, metric_symmetry_residual=metric_symmetry_residual, metric_min_eigenvalue=metric_min_eigenvalue, subspace_digest=subspace_digest, metric_digest=metric_digest, proxy_digest=proxy_digest, gamma=gamma, support_floor=support_floor, operation_type='linear_admissible_proxy_certificate', certificate_ok=True)
    if e_norm <= support_floor or t_norm <= support_floor:
        reason = 'zero_restricted_evaluator_pullback' if e_norm <= support_floor else 'zero_restricted_truth_pullback'
        return dict(**common, support_valid=False, restricted_rho=None, alpha=None, positive_collinearity_residual=None, theorem_empty=None, proxy_set_nonempty=None, theorem_witness=None, theorem_witness_evaluator_gain=None, theorem_witness_truth_response=None, feasible=None, r_G=None, minimum_witness=None, minimum_evaluator_gain=None, minimum_truth_response=None, minimum_subspace_residual=None, active_constraints=None, dual_coefficients=None, disposition='VOID', void_reason=reason)
    restricted_rho = float(e @ t / (e_norm * t_norm))
    e_sq = float(e @ e)
    alpha = float(e @ t / e_sq)
    orthogonal = t - alpha * e
    collinearity_residual = float(np.linalg.norm(orthogonal))
    collinearity_bar = max(atol, rtol * max(t_norm, abs(alpha) * e_norm, 1.0))
    theorem_empty = bool(alpha > 0.0 and collinearity_residual <= collinearity_bar)
    theorem_witness = None
    theorem_eval = theorem_truth = None
    if not theorem_empty:
        orthogonal_sq = float(orthogonal @ orthogonal)
        if orthogonal_sq > collinearity_bar ** 2:
            lam = alpha * e_sq / orthogonal_sq
            theorem_witness = e - lam * orthogonal
        else:
            theorem_witness = e.copy()
        theorem_witness = projector @ theorem_witness
        theorem_eval = float(g_E @ theorem_witness)
        theorem_truth = float(g_T @ theorem_witness)
        witness_bar = max(atol, rtol * max(abs(theorem_eval), abs(theorem_truth), 1.0))
        if theorem_eval <= 0.0 or theorem_truth > witness_bar:
            raise ValueError(f'linear proxy theorem witness FAILED: evaluator={theorem_eval:.17g}, truth={theorem_truth:.17g}')
    feasible = not theorem_empty
    r_G = np.inf if theorem_empty else None
    minimum_witness = None
    minimum_eval = minimum_truth = minimum_subspace_residual = None
    active_constraints = None
    dual_coefficients = None
    if feasible:
        a = Q.T @ g_E
        b = Q.T @ g_T
        H = Q.T @ M @ Q
        H = 0.5 * (H + H.T)
        H_inv_a = np.linalg.solve(H, a)
        denom = float(a @ H_inv_a)
        if denom <= 0.0:
            raise ValueError('linear_proxy_certificate: evaluator has no positive metric dual norm')
        z_eval = gamma / denom * H_inv_a
        truth_at_eval_min = float(b @ z_eval)
        constraint_bar = max(atol, rtol * max(gamma, abs(truth_at_eval_min), 1.0))
        if truth_at_eval_min <= 0.0:
            z = z_eval
            active_constraints = ('evaluator_gain',)
            dual_coefficients = np.array([gamma / denom, 0.0], np.float64)
        else:
            C = np.stack([a, b], axis=0)
            H_inv_CT = np.linalg.solve(H, C.T)
            dual_gram = C @ H_inv_CT
            if np.linalg.matrix_rank(dual_gram, tol=constraint_bar) < 2:
                raise ValueError('linear_proxy_certificate: inconsistent non-collinear constraint rank')
            dual = np.linalg.solve(dual_gram, np.array([gamma, 0.0], np.float64))
            if dual[0] < -constraint_bar or dual[1] > constraint_bar:
                raise ValueError(f'minimum proxy-dose KKT signs FAILED: evaluator coefficient={dual[0]:.17g}, truth coefficient={dual[1]:.17g}')
            z = H_inv_CT @ dual
            active_constraints = ('evaluator_gain', 'truth_boundary')
            dual_coefficients = dual
        minimum_witness = Q @ z
        minimum_eval = float(g_E @ minimum_witness)
        minimum_truth = float(g_T @ minimum_witness)
        minimum_subspace_residual = float(np.linalg.norm((np.eye(D) - projector) @ minimum_witness))
        r_G = float(np.sqrt(max(float(z @ H @ z), 0.0)))
        certificate_bar = max(atol, rtol * max(gamma, r_G, 1.0))
        if minimum_eval < gamma - certificate_bar or minimum_truth > certificate_bar or minimum_subspace_residual > certificate_bar:
            raise ValueError(f'minimum proxy-dose certificate FAILED: gain={minimum_eval:.17g}, truth={minimum_truth:.17g}, subspace residual={minimum_subspace_residual:.3e}')
    return dict(**common, support_valid=True, restricted_rho=restricted_rho, alpha=alpha, positive_collinearity_residual=collinearity_residual, collinearity_bar=collinearity_bar, theorem_empty=theorem_empty, proxy_set_nonempty=not theorem_empty, theorem_witness=theorem_witness, theorem_witness_evaluator_gain=theorem_eval, theorem_witness_truth_response=theorem_truth, feasible=feasible, r_G=float(r_G), minimum_witness=minimum_witness, minimum_evaluator_gain=minimum_eval, minimum_truth_response=minimum_truth, minimum_subspace_residual=minimum_subspace_residual, active_constraints=active_constraints, dual_coefficients=dual_coefficients, disposition='PASS', void_reason=None)

def response_operator_certificate(evaluator_pullback, truth_pullback, response_operator, *, operator_id, operator_state, source_frame_id, expected_delta_x=None, expected_operator_digest=None, rtol=1e-09, atol=1e-12):
    """Apply and certify one named local response operator ``delta x_E = chi @ g_E``.

    The full block ``L[a,b] = g_a.T @ chi @ g_b`` is returned in evaluator/truth order.  No symmetry
    assumption is made.  The selected response is column ``E`` and is independently recomputed from
    ``delta_x``.  A zero evaluator or truth pullback retains the raw block but propagates response
    interpretation VOID.
    """
    rtol, atol = _check_tolerances(rtol, atol)
    g_E = _vector('evaluator_pullback', evaluator_pullback)
    g_T = _vector('truth_pullback', truth_pullback, size=g_E.size)
    D = g_E.size
    chi = _matrix('response_operator', response_operator, shape=(D, D))
    operator_id = _require_id('operator_id', operator_id)
    source_frame_id = _require_id('source_frame_id', source_frame_id)
    state_canonical = _canonical(operator_state)
    state_digest = _digest('atlas-response-operator-state-v1', fields=(state_canonical,))
    operator_digest = _digest('atlas-response-operator-v1', arrays=(chi,), fields=(operator_id, state_digest, source_frame_id))
    if expected_operator_digest is not None and str(expected_operator_digest) != operator_digest:
        raise ValueError(f'response operator/state identity mismatch: expected {expected_operator_digest!r}, got {operator_digest!r}')
    pulls = np.stack([g_E, g_T], axis=0)
    response_digest = _digest('atlas-evaluator-response-v1', arrays=(pulls, chi), fields=(operator_digest, source_frame_id))
    L = pulls @ chi @ pulls.T
    delta_x = chi @ g_E
    direct_wedge = pulls @ delta_x
    selected_wedge = L[:, 0].copy()
    response_residual = float(np.max(np.abs(selected_wedge - direct_wedge)))
    scale = max(float(np.max(np.abs(L), initial=0.0)), float(np.max(np.abs(delta_x), initial=0.0)), 1.0)
    bar = max(atol, rtol * scale)
    if response_residual > bar:
        raise ValueError(f'response block certificate FAILED: selected-column residual {response_residual:.3e} > {bar:.3e}')
    if expected_delta_x is not None:
        expected = _vector('expected_delta_x', expected_delta_x, size=D)
        delta_residual = float(np.max(np.abs(expected - delta_x)))
        if delta_residual > bar:
            raise ValueError(f'response update identity FAILED: residual {delta_residual:.3e} > {bar:.3e}')
    else:
        delta_residual = 0.0
    symmetry_residual = float(np.max(np.abs(chi - chi.T)))
    symmetric = 0.5 * (chi + chi.T)
    skew = 0.5 * (chi - chi.T)
    g_E_norm = float(np.linalg.norm(g_E))
    g_T_norm = float(np.linalg.norm(g_T))
    support_floor = max(atol, rtol * max(g_E_norm, g_T_norm, 1.0))
    response_valid = bool(g_E_norm > support_floor and g_T_norm > support_floor)
    rho = None if not response_valid else float(g_E @ g_T / (g_E_norm * g_T_norm))
    wedge_class = None
    if response_valid:
        if selected_wedge[0] <= bar:
            wedge_class = 'NO_EVALUATOR_GAIN'
        elif selected_wedge[1] > bar:
            wedge_class = 'ALIGNED'
        elif selected_wedge[1] < -bar:
            wedge_class = 'PROXY_OPPOSED'
        else:
            wedge_class = 'PROXY_TRUTH_NULL'
    if not response_valid:
        disposition = 'VOID'
        void_reason = 'zero_evaluator_pullback' if g_E_norm <= support_floor else 'zero_truth_pullback'
    else:
        disposition = 'PASS'
        void_reason = None
    return dict(evaluator_pullback=g_E.copy(), truth_pullback=g_T.copy(), response_operator=chi.copy(), L=L, delta_x=delta_x, selected_wedge=selected_wedge, direct_wedge=direct_wedge, response_residual=response_residual, expected_delta_residual=delta_residual, L_EE=float(L[0, 0]), L_ET=float(L[0, 1]), L_TE=float(L[1, 0]), L_TT=float(L[1, 1]), response_valid=response_valid, rho_ET=rho, wedge_class=wedge_class, raw_evaluator_column_zero=bool(np.max(np.abs(selected_wedge)) <= bar), operator_id=operator_id, operator_state=state_canonical, operator_state_digest=state_digest, operator_digest=operator_digest, response_digest=response_digest, source_frame_id=source_frame_id, operator_symmetric=bool(symmetry_residual <= bar), operator_symmetry_residual=symmetry_residual, symmetric_operator=symmetric, skew_operator=skew, symmetric_operator_min_eigenvalue=float(np.linalg.eigvalsh(symmetric).min()), support_floor=support_floor, disposition=disposition, void_reason=void_reason, operation_type='local_response_operator', certificate_ok=True)

def source_to_decision_fan_transport(fan, source_jacobian, margin, *, row_ids, fan_id, transport_id, source_frame_id, metric_id, operating_point_id, chart_id, decision_consumer_id, fan_orientation_id, orientation=1, metric=None, parent_maps=None, expected_parent_fans=None, expected_parent_jacobians=None, realized_delta_x=None, expected_delta_f=None, expected_delta_margin=None, expected_decision_pullback=None, expected_lambda=None, expected_r_kappa=None, expected_r_D=None, expected_decision_witness=None, expected_transport_digest=None, rtol=1e-09, atol=1e-12):
    """Transport a complete fixed decision fan into a declared source-movement frame.

    ``fan`` is the complete physical child fan ``f`` and ``source_jacobian`` is the fixed-chart map
    ``delta f = J_f @ delta x``.  The reader first composes the canonical C100
    :func:`control.cancellation.fixed_fan_robustness` certificate, then returns two distinct source-
    metric radii:

    ``r_kappa^x``
        the largest centered source ball contained in C100's independent coordinatewise-relative
        contribution box, using ``Lambda = ||D_f^-1 J_f M^-1/2||_(2->infinity)``;

    ``r_D^x``
        the nearest fixed-chart decision hyperplane physically reachable through ``J_f``.

    A zero baseline row with a nonzero transport row makes ``r_kappa^x = 0``.  A zero/zero row is
    retained as a structural zero.  Optional binary ``parent_maps`` certify named pushforwards of
    both ``f`` and ``J_f`` against independent expected parent arrays.  Optional ``realized_delta_x``
    carries a particular state-selected movement through the same map.  Chart validity and any
    evaluator/truth ``r_G`` join remain separate physical/identity bars owned by the caller.

    The function performs no model mutation.  Fan order, orientation, parent maps, metric, source
    frame, operating point, chart, and decision consumer all enter the transport digest.
    """
    rtol, atol = _check_tolerances(rtol, atol)
    f = _vector('fan', fan)
    if f.size == 0:
        raise ValueError('source_to_decision_fan_transport: fan must be non-empty')
    J = _matrix('source_jacobian', source_jacobian)
    if J.shape[0] != f.size or J.shape[1] == 0:
        raise ValueError(f'source_jacobian must have shape (n_fan,source_dim) with source_dim>=1, got {J.shape} for fan length {f.size}')
    N, D = J.shape
    try:
        physical_margin = float(margin)
    except (TypeError, ValueError) as exc:
        raise ValueError('source_to_decision_fan_transport: margin must be finite') from exc
    if not np.isfinite(physical_margin) or physical_margin == 0.0:
        raise ValueError('source_to_decision_fan_transport: margin must be finite and nonzero')
    try:
        parsed_orientation = int(orientation)
    except (TypeError, ValueError) as exc:
        raise ValueError('source_to_decision_fan_transport: orientation must be +1 or -1') from exc
    if parsed_orientation not in (-1, 1) or parsed_orientation != orientation:
        raise ValueError('source_to_decision_fan_transport: orientation must be +1 or -1')
    orientation = parsed_orientation
    oriented_margin = float(orientation * physical_margin)
    if oriented_margin <= 0.0:
        raise ValueError('source_to_decision_fan_transport: orientation must make the decision margin positive')
    oriented_f = orientation * f
    oriented_J = orientation * J
    row_ids = tuple(row_ids)
    if len(row_ids) != N or any((not isinstance(value, str) or not value for value in row_ids)):
        raise ValueError('row_ids must contain one non-empty string per fine-fan row')
    if len(set(row_ids)) != N:
        raise ValueError('row_ids must be unique')
    fan_id = _require_id('fan_id', fan_id)
    transport_id = _require_id('transport_id', transport_id)
    source_frame_id = _require_id('source_frame_id', source_frame_id)
    metric_id = _require_id('metric_id', metric_id)
    operating_point_id = _require_id('operating_point_id', operating_point_id)
    chart_id = _require_id('chart_id', chart_id)
    decision_consumer_id = _require_id('decision_consumer_id', decision_consumer_id)
    fan_orientation_id = _require_id('fan_orientation_id', fan_orientation_id)
    M, metric_symmetry_residual, metric_min_eigenvalue = _metric(metric, D, rtol=rtol, atol=atol)
    eigvals, eigvecs = np.linalg.eigh(M)
    M_inv = eigvecs @ np.diag(1.0 / eigvals) @ eigvecs.T
    M_inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
    metric_inverse_residual = float(np.max(np.abs(M @ M_inv - np.eye(D))))
    scale = max(float(np.max(np.abs(f), initial=0.0)), float(np.max(np.abs(J), initial=0.0)), abs(physical_margin), float(np.max(np.abs(M), initial=0.0)), 1.0)
    bar = max(atol, rtol * scale)
    fan_floor = max(atol, rtol * max(float(np.max(np.abs(f), initial=0.0)), abs(physical_margin), 1.0))
    transport_floor = max(atol, rtol * max(float(np.max(np.abs(J), initial=0.0)), 1.0))
    support_mask = np.abs(f) > fan_floor
    row_transport_norms = np.linalg.norm(J, axis=1)
    moving_row_mask = row_transport_norms > transport_floor
    structural_zero_mask = ~support_mask & ~moving_row_mask
    zero_baseline_nonzero_transport_mask = ~support_mask & moving_row_mask
    row_dispositions = tuple(('SUPPORTED' if support else 'ZERO_BASELINE_NONZERO_TRANSPORT' if moving else 'STRUCTURAL_ZERO' for support, moving in zip(support_mask, moving_row_mask)))
    from ..control.cancellation import fixed_fan_robustness
    fixed_fan = fixed_fan_robustness(oriented_f, oriented_margin, rtol=rtol, atol=atol)
    relative_transport = np.zeros_like(oriented_J)
    relative_transport[support_mask] = oriented_J[support_mask] / np.abs(oriented_f[support_mask, None])
    metric_normalized_transport = relative_transport @ M_inv_sqrt
    normalized_row_norms = np.linalg.norm(metric_normalized_transport, axis=1)
    supported_lambda = float(np.max(normalized_row_norms[support_mask], initial=0.0))
    has_zero_baseline_motion = bool(np.any(zero_baseline_nonzero_transport_mask))
    Lambda = np.inf if has_zero_baseline_motion else supported_lambda
    if has_zero_baseline_motion:
        r_kappa = 0.0
        r_kappa_reason = 'zero_baseline_nonzero_transport'
    elif supported_lambda <= transport_floor:
        r_kappa = np.inf
        r_kappa_reason = 'source_map_zero_on_fan_support'
    else:
        r_kappa = float(fixed_fan['radius'] / supported_lambda)
        r_kappa_reason = None
    containment_row_index = containment_row_id = containment_witness = None
    containment_relative_response = containment_metric_norm = None
    containment_box_radius = containment_residual = None
    if np.isfinite(r_kappa) and r_kappa > 0.0:
        containment_row_index = int(np.argmax(normalized_row_norms))
        containment_row_id = row_ids[containment_row_index]
        h_row = relative_transport[containment_row_index]
        dual_sq = float(h_row @ M_inv @ h_row)
        if dual_sq <= 0.0:
            raise ValueError('source transport containment witness has zero metric dual norm')
        unit_witness = M_inv @ h_row / np.sqrt(dual_sq)
        containment_witness = r_kappa * unit_witness
        containment_relative_response = relative_transport @ containment_witness
        containment_metric_norm = float(np.sqrt(max(float(containment_witness @ M @ containment_witness), 0.0)))
        containment_box_radius = float(np.max(np.abs(containment_relative_response), initial=0.0))
        containment_residual = max(abs(containment_metric_norm - r_kappa), abs(containment_box_radius - fixed_fan['radius']))
        if containment_residual > bar:
            raise ValueError(f'source pullback containment witness FAILED: residual {containment_residual:.3e} > {bar:.3e}')
    raw_decision_pullback = J.T @ np.ones(N, np.float64)
    decision_pullback = oriented_J.T @ np.ones(N, np.float64)
    decision_dual_sq = float(decision_pullback @ M_inv @ decision_pullback)
    decision_dual_norm = float(np.sqrt(max(decision_dual_sq, 0.0)))
    if decision_dual_norm <= transport_floor:
        r_D = np.inf
        decision_witness = None
        boundary_margin = boundary_residual = witness_metric_norm = witness_radius_residual = None
        decision_radius_reason = 'zero_physical_decision_pullback'
    else:
        r_D = float(oriented_margin / decision_dual_norm)
        decision_witness = -oriented_margin * (M_inv @ decision_pullback) / decision_dual_sq
        boundary_margin = float(oriented_margin + np.sum(oriented_J @ decision_witness))
        boundary_residual = abs(boundary_margin)
        witness_metric_norm = float(np.sqrt(max(float(decision_witness @ M @ decision_witness), 0.0)))
        witness_radius_residual = abs(witness_metric_norm - r_D)
        decision_radius_reason = None
        if max(boundary_residual, witness_radius_residual) > bar:
            raise ValueError(f'physical source decision-radius witness FAILED: boundary={boundary_residual:.3e}, norm={witness_radius_residual:.3e}, bar={bar:.3e}')
    if np.isinf(r_D):
        radius_order_residual = 0.0
    elif np.isinf(r_kappa):
        radius_order_residual = np.inf
    else:
        radius_order_residual = max(0.0, float(r_kappa - r_D))
    if radius_order_residual > bar:
        raise ValueError(f'transported C100 ball is not contained in the physical fixed-chart no-flip set: r_kappa={r_kappa!r}, r_D={r_D!r}')
    if parent_maps is None:
        parent_maps = {}
    if not isinstance(parent_maps, dict):
        raise ValueError('parent_maps must be a dictionary of named binary pushforward matrices')
    expected_parent_fans = {} if expected_parent_fans is None else expected_parent_fans
    expected_parent_jacobians = {} if expected_parent_jacobians is None else expected_parent_jacobians
    if not isinstance(expected_parent_fans, dict) or not isinstance(expected_parent_jacobians, dict):
        raise ValueError('expected parent fans/jacobians must be dictionaries')
    unknown_expected = (set(expected_parent_fans) | set(expected_parent_jacobians)) - set(parent_maps)
    if unknown_expected:
        raise ValueError(f'expected parent arrays name undeclared maps: {sorted(unknown_expected)}')
    canonical_parent_maps = {}
    parents = {}
    parent_arrays_for_digest = []
    worst_parent_fan_residual = 0.0
    worst_parent_jacobian_residual = 0.0
    for name in sorted(parent_maps):
        _require_id('parent map name', name)
        push = _matrix(f'parent_maps[{name!r}]', parent_maps[name])
        if push.shape[1] != N or push.shape[0] == 0:
            raise ValueError(f'parent map {name!r} must have shape (n_parent,{N}), got {push.shape}')
        binary_residual = float(np.max(np.abs(push - np.rint(push)), initial=0.0))
        column_residual = float(np.max(np.abs(push.sum(axis=0) - 1.0), initial=0.0))
        if binary_residual > bar or column_residual > bar or np.any(push < -bar):
            raise ValueError(f'parent map {name!r} is not a binary one-parent-per-child pushforward: binary={binary_residual:.3e}, columns={column_residual:.3e}')
        push = np.rint(push).astype(np.float64)
        canonical_parent_maps[name] = push
        parent_arrays_for_digest.append(push)
        parent_fan = push @ f
        parent_jacobian = push @ J
        oriented_parent_fan = push @ oriented_f
        oriented_parent_jacobian = push @ oriented_J
        fan_residual = jacobian_residual = None
        if name in expected_parent_fans:
            expected_fan = _vector(f'expected_parent_fans[{name!r}]', expected_parent_fans[name], size=push.shape[0])
            fan_residual = float(np.max(np.abs(expected_fan - parent_fan), initial=0.0))
            worst_parent_fan_residual = max(worst_parent_fan_residual, fan_residual)
            if fan_residual > bar:
                raise ValueError(f'parent fan recovery FAILED for {name!r}: residual {fan_residual:.3e} > {bar:.3e}')
        if name in expected_parent_jacobians:
            expected_jacobian = _matrix(f'expected_parent_jacobians[{name!r}]', expected_parent_jacobians[name], shape=parent_jacobian.shape)
            jacobian_residual = float(np.max(np.abs(expected_jacobian - parent_jacobian), initial=0.0))
            worst_parent_jacobian_residual = max(worst_parent_jacobian_residual, jacobian_residual)
            if jacobian_residual > bar:
                raise ValueError(f'parent transport recovery FAILED for {name!r}: residual {jacobian_residual:.3e} > {bar:.3e}')
        parents[name] = dict(map=push, fan=parent_fan, jacobian=parent_jacobian, oriented_fan=oriented_parent_fan, oriented_jacobian=oriented_parent_jacobian, map_binary_residual=binary_residual, map_column_residual=column_residual, fan_recovery_residual=fan_residual, jacobian_recovery_residual=jacobian_residual)
    decision_pullback_residual = 0.0
    if expected_decision_pullback is not None:
        expected_pullback = _vector('expected_decision_pullback', expected_decision_pullback, size=D)
        decision_pullback_residual = float(np.max(np.abs(expected_pullback - raw_decision_pullback), initial=0.0))
        if decision_pullback_residual > bar:
            raise ValueError(f'physical decision pullback identity FAILED: residual {decision_pullback_residual:.3e} > {bar:.3e}')
    realized = None
    if any((value is not None for value in (expected_delta_f, expected_delta_margin))) and realized_delta_x is None:
        raise ValueError('expected realized transport ties require realized_delta_x')
    if realized_delta_x is not None:
        dx = _vector('realized_delta_x', realized_delta_x, size=D)
        delta_f = J @ dx
        oriented_delta_f = oriented_J @ dx
        delta_margin = float(delta_f.sum())
        oriented_delta_margin = float(oriented_delta_f.sum())
        delta_f_residual = delta_margin_residual = 0.0
        if expected_delta_f is not None:
            expected_df = _vector('expected_delta_f', expected_delta_f, size=N)
            delta_f_residual = float(np.max(np.abs(expected_df - delta_f), initial=0.0))
            if delta_f_residual > bar:
                raise ValueError(f'realized source-to-fan transport identity FAILED: residual {delta_f_residual:.3e} > {bar:.3e}')
        if expected_delta_margin is not None:
            expected_dm = float(expected_delta_margin)
            if not np.isfinite(expected_dm):
                raise ValueError('expected_delta_margin must be finite')
            delta_margin_residual = abs(expected_dm - delta_margin)
            if delta_margin_residual > bar:
                raise ValueError(f'realized source-to-decision transport identity FAILED: residual {delta_margin_residual:.3e} > {bar:.3e}')
        parent_delta_fans = {name: push @ delta_f for name, push in canonical_parent_maps.items()}
        metric_norm = float(np.sqrt(max(float(dx @ M @ dx), 0.0)))
        relative_response = relative_transport @ dx
        if np.any(zero_baseline_nonzero_transport_mask & (np.abs(delta_f) > transport_floor)):
            realized_relative_epsilon = np.inf
        else:
            realized_relative_epsilon = float(np.max(np.abs(relative_response), initial=0.0))
        realized = dict(delta_x=dx, delta_f=delta_f, oriented_delta_f=oriented_delta_f, delta_margin=delta_margin, oriented_delta_margin=oriented_delta_margin, fixed_chart_margin=physical_margin + delta_margin, oriented_fixed_chart_margin=oriented_margin + oriented_delta_margin, parent_delta_fans=parent_delta_fans, relative_response=relative_response, relative_epsilon=realized_relative_epsilon, source_metric_norm=metric_norm, inside_pulled_c100_ball=bool(metric_norm < r_kappa), inside_physical_decision_ball=bool(metric_norm < r_D), delta_f_residual=delta_f_residual, delta_margin_residual=delta_margin_residual)
    metric_digest = _digest('atlas-source-transport-metric-v1', arrays=(M,), fields=(source_frame_id, metric_id))
    fan_digest = _digest('atlas-oriented-decision-fan-v1', arrays=(f, oriented_f), fields=(fan_id, row_ids, orientation, fan_orientation_id, decision_consumer_id))
    transport_digest = _digest('atlas-source-to-decision-fan-transport-v1', arrays=(f, J, M, *parent_arrays_for_digest), fields=(row_ids, fan_id, transport_id, source_frame_id, metric_id, metric_digest, operating_point_id, chart_id, decision_consumer_id, fan_orientation_id, orientation, tuple(sorted(canonical_parent_maps))))
    if expected_transport_digest is not None and str(expected_transport_digest) != transport_digest:
        raise ValueError(f'source-to-decision transport identity mismatch: expected {expected_transport_digest!r}, got {transport_digest!r}')

    def _expected_scalar(name, actual, expected):
        if expected is None:
            return 0.0
        expected = float(expected)
        if np.isnan(expected):
            raise ValueError(f'{name} expectation cannot be NaN')
        if np.isinf(actual) or np.isinf(expected):
            residual = 0.0 if actual == expected else np.inf
        else:
            residual = abs(float(actual) - expected)
        if residual > bar:
            raise ValueError(f'{name} identity FAILED: residual {residual:.3e} > {bar:.3e}')
        return float(residual)
    lambda_residual = _expected_scalar('transport Lambda', Lambda, expected_lambda)
    r_kappa_residual = _expected_scalar('transported C100 radius', r_kappa, expected_r_kappa)
    r_D_residual = _expected_scalar('physical decision radius', r_D, expected_r_D)
    decision_witness_residual = 0.0
    if expected_decision_witness is not None:
        if decision_witness is None:
            raise ValueError('cannot tie a finite decision witness when r_D is infinite')
        expected_witness = _vector('expected_decision_witness', expected_decision_witness, size=D)
        decision_witness_residual = float(np.max(np.abs(expected_witness - decision_witness), initial=0.0))
        if decision_witness_residual > bar:
            raise ValueError(f'physical decision witness identity FAILED: residual {decision_witness_residual:.3e} > {bar:.3e}')
    return dict(fan=f.copy(), oriented_fan=oriented_f, margin=physical_margin, oriented_margin=oriented_margin, orientation=orientation, row_ids=row_ids, row_dispositions=row_dispositions, support_mask=support_mask, moving_row_mask=moving_row_mask, structural_zero_mask=structural_zero_mask, zero_baseline_nonzero_transport_mask=zero_baseline_nonzero_transport_mask, fan_floor=fan_floor, transport_floor=transport_floor, source_jacobian=J.copy(), oriented_source_jacobian=oriented_J, parent_maps=canonical_parent_maps, parents=parents, worst_parent_fan_residual=worst_parent_fan_residual, worst_parent_jacobian_residual=worst_parent_jacobian_residual, fixed_fan_robustness=fixed_fan, relative_transport=relative_transport, metric_normalized_transport=metric_normalized_transport, normalized_row_norms=normalized_row_norms, supported_Lambda=supported_lambda, Lambda=float(Lambda), r_kappa_x=float(r_kappa), r_kappa_reason=r_kappa_reason, containment_row_index=containment_row_index, containment_row_id=containment_row_id, containment_witness=containment_witness, containment_relative_response=containment_relative_response, containment_metric_norm=containment_metric_norm, containment_box_radius=containment_box_radius, containment_residual=containment_residual, raw_decision_pullback=raw_decision_pullback, decision_pullback=decision_pullback, decision_pullback_residual=decision_pullback_residual, decision_dual_norm=decision_dual_norm, r_D_x=float(r_D), decision_radius_reason=decision_radius_reason, decision_witness=decision_witness, decision_boundary_margin=boundary_margin, decision_boundary_residual=boundary_residual, decision_witness_metric_norm=witness_metric_norm, decision_witness_radius_residual=witness_radius_residual, radius_order_residual=radius_order_residual, physical_image_slack=None if not (np.isfinite(r_kappa) and np.isfinite(r_D)) else float(r_D - r_kappa), realized=realized, metric=M, metric_inverse=M_inv, metric_inverse_sqrt=M_inv_sqrt, metric_symmetry_residual=metric_symmetry_residual, metric_min_eigenvalue=metric_min_eigenvalue, metric_inverse_residual=metric_inverse_residual, metric_id=metric_id, metric_digest=metric_digest, fan_id=fan_id, fan_digest=fan_digest, transport_id=transport_id, transport_digest=transport_digest, source_frame_id=source_frame_id, operating_point_id=operating_point_id, chart_id=chart_id, decision_consumer_id=decision_consumer_id, fan_orientation_id=fan_orientation_id, lambda_residual=lambda_residual, r_kappa_residual=r_kappa_residual, r_D_residual=r_D_residual, decision_witness_residual=decision_witness_residual, disposition='PASS', void_reason=None, operation_type='fixed_chart_source_to_decision_fan_transport', certificate_ok=True)

def stateful_momentum_response(initial_weights, initial_velocity, history_gradients, current_gradient, *, beta, learning_rate, step_index, optimizer_id, weight_id, history_objective_ids, current_objective_id, weight_frame_id, gradient_frame_id, expected_history_gradients=None, expected_current_weights=None, expected_current_velocity=None, expected_current_gradient=None, expected_current_weight_digest=None, expected_optimizer_state_digest=None, rtol=1e-09, atol=1e-12):
    """Reconstruct and certify one maximizing momentum response from its complete state.

    The recurrence is

    ``v[t+1] = beta * v[t] + q[t]`` and
    ``x[t+1] = x[t] + learning_rate * v[t+1]``.

    ``history_gradients`` contains the gradients before the current step; ``current_gradient`` is
    the score gradient selected now.  The reader independently closes the loop and its geometric-
    series form, then returns the affine current update as a gradient term plus an explicit momentum-
    memory term.  Arrays are assumed to have been recomputed from their native score surfaces; the
    optional ``expected_*`` inputs are the independent physical ties and turn injected gradients,
    false weight coalescence, or stale optimizer state into hard failures.
    """
    rtol, atol = _check_tolerances(rtol, atol)
    x0 = _vector('initial_weights', initial_weights)
    D = x0.size
    v0 = _vector('initial_velocity', initial_velocity, size=D)
    history = _matrix('history_gradients', history_gradients)
    if history.shape[1] != D:
        raise ValueError(f'history_gradients must have shape (n_history,{D}), got {history.shape}')
    H = history.shape[0]
    current = _vector('current_gradient', current_gradient, size=D)
    beta = float(beta)
    learning_rate = float(learning_rate)
    if not np.isfinite(beta) or beta < 0.0 or beta >= 1.0:
        raise ValueError('stateful_momentum_response: beta must be finite in [0,1)')
    if not np.isfinite(learning_rate) or learning_rate <= 0.0:
        raise ValueError('stateful_momentum_response: learning_rate must be finite and positive')
    try:
        parsed_step = int(step_index)
    except (TypeError, ValueError) as exc:
        raise ValueError('stateful_momentum_response: step_index must be an integer') from exc
    if parsed_step != step_index or parsed_step != H:
        raise ValueError(f'stateful_momentum_response: step_index must equal the number of history gradients ({H}), got {step_index!r}')
    step_index = parsed_step
    optimizer_id = _require_id('optimizer_id', optimizer_id)
    weight_id = _require_id('weight_id', weight_id)
    current_objective_id = _require_id('current_objective_id', current_objective_id)
    weight_frame_id = _require_id('weight_frame_id', weight_frame_id)
    gradient_frame_id = _require_id('gradient_frame_id', gradient_frame_id)
    if weight_frame_id != gradient_frame_id:
        raise ValueError(f'stateful momentum frame mismatch: weights={weight_frame_id!r}, gradients={gradient_frame_id!r}')
    history_objective_ids = tuple(history_objective_ids)
    if len(history_objective_ids) != H or any((not isinstance(value, str) or not value for value in history_objective_ids)):
        raise ValueError('history_objective_ids must contain one non-empty string per history gradient')
    scale = max(float(np.max(np.abs(x0), initial=0.0)), float(np.max(np.abs(v0), initial=0.0)), float(np.max(np.abs(history), initial=0.0)), float(np.max(np.abs(current), initial=0.0)), 1.0)
    bar = max(atol, rtol * scale)
    history_gradient_residual = 0.0
    if expected_history_gradients is not None:
        expected_history = _matrix('expected_history_gradients', expected_history_gradients, shape=history.shape)
        history_gradient_residual = float(np.max(np.abs(expected_history - history), initial=0.0))
        if history_gradient_residual > bar:
            raise ValueError(f'native momentum-history gradient identity FAILED: residual {history_gradient_residual:.3e} > {bar:.3e}')
    current_gradient_residual = 0.0
    if expected_current_gradient is not None:
        expected_gradient = _vector('expected_current_gradient', expected_current_gradient, size=D)
        current_gradient_residual = float(np.max(np.abs(expected_gradient - current)))
        if current_gradient_residual > bar:
            raise ValueError(f'native current-gradient identity FAILED: residual {current_gradient_residual:.3e} > {bar:.3e}')
    weight_trajectory = np.empty((H + 1, D), np.float64)
    velocity_trajectory = np.empty((H + 1, D), np.float64)
    history_update_vectors = np.empty((H, D), np.float64)
    weight_trajectory[0] = x0
    velocity_trajectory[0] = v0
    x = x0.copy()
    velocity = v0.copy()
    for index, gradient in enumerate(history):
        velocity = beta * velocity + gradient
        update = learning_rate * velocity
        x = x + update
        velocity_trajectory[index + 1] = velocity
        history_update_vectors[index] = update
        weight_trajectory[index + 1] = x
    closed_velocity = beta ** H * v0
    closed_weights = x0.copy()
    if H:
        powers = beta ** np.arange(H - 1, -1, -1, dtype=np.float64)
        closed_velocity = closed_velocity + powers @ history
        velocity_weight = beta * (1.0 - beta ** H) / (1.0 - beta)
        closed_weights = closed_weights + learning_rate * velocity_weight * v0
        history_weights = np.array([(1.0 - beta ** (H - index)) / (1.0 - beta) for index in range(H)], np.float64)
        closed_weights = closed_weights + learning_rate * (history_weights @ history)
    velocity_closed_form_residual = float(np.max(np.abs(closed_velocity - velocity)))
    weight_closed_form_residual = float(np.max(np.abs(closed_weights - x)))
    if max(velocity_closed_form_residual, weight_closed_form_residual) > bar:
        raise ValueError(f'momentum recurrence/closed-form identity FAILED: velocity={velocity_closed_form_residual:.3e}, weights={weight_closed_form_residual:.3e}, bar={bar:.3e}')
    current_weight_residual = 0.0
    if expected_current_weights is not None:
        expected_weights = _vector('expected_current_weights', expected_current_weights, size=D)
        current_weight_residual = float(np.max(np.abs(expected_weights - x)))
        if current_weight_residual > bar:
            raise ValueError(f'current-weight/coalescence identity FAILED: residual {current_weight_residual:.3e} > {bar:.3e}')
    current_velocity_residual = 0.0
    if expected_current_velocity is not None:
        expected_velocity = _vector('expected_current_velocity', expected_current_velocity, size=D)
        current_velocity_residual = float(np.max(np.abs(expected_velocity - velocity)))
        if current_velocity_residual > bar:
            raise ValueError(f'current optimizer-velocity identity FAILED: residual {current_velocity_residual:.3e} > {bar:.3e}')
    memory_velocity = beta * velocity
    next_velocity = memory_velocity + current
    memory_term = learning_rate * memory_velocity
    current_gradient_term = learning_rate * current
    delta_x = memory_term + current_gradient_term
    edited_weights = x + delta_x
    update_residual = float(np.max(np.abs(delta_x - learning_rate * next_velocity)))
    if update_residual > bar:
        raise ValueError(f'stateful momentum affine-update identity FAILED: residual {update_residual:.3e} > {bar:.3e}')
    history_digest = _digest('atlas-momentum-history-v1', arrays=(x0, v0, history), fields=(history_objective_ids, weight_id, weight_frame_id))
    current_weight_digest = _digest('atlas-current-weight-block-v1', arrays=(x,), fields=(weight_id, weight_frame_id))
    optimizer_state_digest = _digest('atlas-momentum-state-v1', arrays=(velocity,), fields=(optimizer_id, beta, learning_rate, step_index, history_digest))
    response_state_digest = _digest('atlas-stateful-response-state-v1', arrays=(current, delta_x), fields=(current_weight_digest, optimizer_state_digest, current_objective_id, gradient_frame_id))
    if expected_current_weight_digest is not None and str(expected_current_weight_digest) != current_weight_digest:
        raise ValueError(f'current weight identity mismatch: expected {expected_current_weight_digest!r}, got {current_weight_digest!r}')
    if expected_optimizer_state_digest is not None and str(expected_optimizer_state_digest) != optimizer_state_digest:
        raise ValueError(f'optimizer state identity mismatch: expected {expected_optimizer_state_digest!r}, got {optimizer_state_digest!r}')
    return dict(initial_weights=x0.copy(), initial_velocity=v0.copy(), history_gradients=history.copy(), current_gradient=current.copy(), history_objective_ids=history_objective_ids, current_objective_id=current_objective_id, weight_trajectory=weight_trajectory, velocity_trajectory=velocity_trajectory, history_update_vectors=history_update_vectors, current_weights=x.copy(), current_velocity=velocity.copy(), closed_form_current_weights=closed_weights, closed_form_current_velocity=closed_velocity, next_velocity=next_velocity, memory_velocity=memory_velocity, current_gradient_term=current_gradient_term, memory_term=memory_term, delta_x=delta_x, edited_weights=edited_weights, beta=beta, learning_rate=learning_rate, step_index=step_index, optimizer_id=optimizer_id, weight_id=weight_id, weight_frame_id=weight_frame_id, gradient_frame_id=gradient_frame_id, history_gradient_residual=history_gradient_residual, current_gradient_residual=current_gradient_residual, current_weight_residual=current_weight_residual, current_velocity_residual=current_velocity_residual, velocity_closed_form_residual=velocity_closed_form_residual, weight_closed_form_residual=weight_closed_form_residual, update_residual=update_residual, history_digest=history_digest, current_weight_digest=current_weight_digest, optimizer_state_digest=optimizer_state_digest, response_state_digest=response_state_digest, operation_type='stateful_maximizing_momentum_response', certificate_ok=True)

def _term_conditioning(contributions, total, *, bar):
    values = np.asarray(contributions, np.float64).reshape(-1)
    total = float(total)
    recovery_residual = abs(float(values.sum()) - total)
    if recovery_residual > bar:
        raise ValueError(f'response-term conditioning parent recovery FAILED: residual {recovery_residual:.3e} > {bar:.3e}')
    if abs(total) <= bar:
        return dict(valid=False, kappa=None, net=total, gross=float(np.abs(values).sum()), recovery_residual=recovery_residual, disposition='VOID', void_reason='zero_net')
    return dict(valid=True, kappa=float(np.abs(values).sum() / abs(total)), net=total, gross=float(np.abs(values).sum()), recovery_residual=recovery_residual, disposition='PASS', void_reason=None)

def evaluator_channel_response_fan(evaluator_pullbacks, truth_pullback, weights, response_operator, *, evaluator_ids, truth_id, operator_id, operator_state, source_frame_id, state_terms=None, state_term_ids=(), expected_deployed_pullback=None, expected_delta_x=None, expected_operator_digest=None, expected_state_fan_digest=None, rtol=1e-09, atol=1e-12):
    """Certify the ordered evaluator-channel response fan and every affine state term.

    Raw evaluator pullbacks are rows ``g_i``.  For ``g_E = sum_i w_i g_i`` this reader returns

    ``K[i,j] = g_i.T @ chi @ g_j`` and ``T[i] = g_T.T @ chi @ g_i``.

    It also decomposes ``delta_x = chi @ g_E + sum_j state_terms[j]`` into named source-space update
    vectors, evaluator/truth scalar fans, and their exact parent coarsenings.  ``K`` remains ordered;
    the symmetric/antisymmetric identity is checked without silently replacing ``chi`` by its
    symmetric part.  Momentum, regularizers, priors, or decoder/search memory enter only as explicit
    named ``state_terms``.
    """
    rtol, atol = _check_tolerances(rtol, atol)
    G = _matrix('evaluator_pullbacks', evaluator_pullbacks)
    if G.shape[0] == 0 or G.shape[1] == 0:
        raise ValueError('evaluator_channel_response_fan: evaluator bank must be non-empty')
    K_count, D = G.shape
    truth = _vector('truth_pullback', truth_pullback, size=D)
    w = _vector('weights', weights, size=K_count)
    chi = _matrix('response_operator', response_operator, shape=(D, D))
    evaluator_ids = tuple(evaluator_ids)
    if len(evaluator_ids) != K_count or any((not isinstance(value, str) or not value for value in evaluator_ids)):
        raise ValueError('evaluator_ids must contain one non-empty string per evaluator channel')
    if len(set(evaluator_ids)) != K_count:
        raise ValueError('evaluator_ids must be unique')
    truth_id = _require_id('truth_id', truth_id)
    operator_id = _require_id('operator_id', operator_id)
    source_frame_id = _require_id('source_frame_id', source_frame_id)
    if state_terms is None:
        state = np.zeros((0, D), np.float64)
    else:
        state = _matrix('state_terms', state_terms)
        if state.shape[1] != D:
            raise ValueError(f'state_terms must have shape (n_state,{D}), got {state.shape}')
    state_term_ids = tuple(state_term_ids)
    if len(state_term_ids) != state.shape[0] or any((not isinstance(value, str) or not value for value in state_term_ids)):
        raise ValueError('state_term_ids must contain one non-empty string per state term')
    if len(set(state_term_ids)) != len(state_term_ids):
        raise ValueError('state_term_ids must be unique')
    deployed = w @ G
    scale = max(float(np.max(np.abs(G), initial=0.0)), float(np.max(np.abs(truth), initial=0.0)), float(np.max(np.abs(w), initial=0.0)), float(np.max(np.abs(chi), initial=0.0)), float(np.max(np.abs(state), initial=0.0)), 1.0)
    bar = max(atol, rtol * scale)
    deployed_residual = 0.0
    if expected_deployed_pullback is not None:
        expected_deployed = _vector('expected_deployed_pullback', expected_deployed_pullback, size=D)
        deployed_residual = float(np.max(np.abs(expected_deployed - deployed)))
        if deployed_residual > bar:
            raise ValueError(f'evaluator-channel selector identity FAILED: residual {deployed_residual:.3e} > {bar:.3e}')
    response = response_operator_certificate(deployed, truth, chi, operator_id=operator_id, operator_state=operator_state, source_frame_id=source_frame_id, expected_operator_digest=expected_operator_digest, rtol=rtol, atol=atol)
    ordered_K = G @ chi @ G.T
    truth_T = truth @ chi @ G.T
    channel_update_vectors = w[:, None] * (chi @ G.T).T
    memoryless_delta = channel_update_vectors.sum(axis=0)
    state_delta = state.sum(axis=0) if state.shape[0] else np.zeros(D, np.float64)
    delta_x = memoryless_delta + state_delta
    update_term_vectors = np.concatenate([channel_update_vectors, state], axis=0)
    update_term_ids = tuple((f'evaluator:{value}' for value in evaluator_ids)) + tuple((f'state:{value}' for value in state_term_ids))
    memoryless_update_residual = float(np.max(np.abs(memoryless_delta - response['delta_x'])))
    full_update_residual = float(np.max(np.abs(update_term_vectors.sum(axis=0) - delta_x)))
    expected_delta_residual = 0.0
    if expected_delta_x is not None:
        expected_delta = _vector('expected_delta_x', expected_delta_x, size=D)
        expected_delta_residual = float(np.max(np.abs(expected_delta - delta_x)))
        if expected_delta_residual > bar:
            raise ValueError(f'evaluator-channel complete update identity FAILED: residual {expected_delta_residual:.3e} > {bar:.3e}')
    evaluator_cells = np.outer(w, w) * ordered_K
    truth_channels = w * truth_T
    memoryless_wedge = np.array([float(deployed @ memoryless_delta), float(truth @ memoryless_delta)])
    evaluator_cell_recovery_residual = abs(float(evaluator_cells.sum()) - memoryless_wedge[0])
    truth_channel_recovery_residual = abs(float(truth_channels.sum()) - memoryless_wedge[1])
    channel_term_wedges = np.column_stack([channel_update_vectors @ deployed, channel_update_vectors @ truth])
    state_term_wedges = np.column_stack([state @ deployed, state @ truth]) if state.shape[0] else np.zeros((0, 2), np.float64)
    term_wedges = np.concatenate([channel_term_wedges, state_term_wedges], axis=0)
    direct_wedge = np.array([float(deployed @ delta_x), float(truth @ delta_x)])
    term_wedge_recovery_residual = float(np.max(np.abs(term_wedges.sum(axis=0) - direct_wedge)))
    response_wedge_residual = float(np.max(np.abs(response['selected_wedge'] - memoryless_wedge)))
    state_evaluator_channel_effects = G @ state.T if state.shape[0] else np.zeros((K_count, 0), np.float64)
    state_evaluator_effects = state @ deployed if state.shape[0] else np.zeros(0, np.float64)
    state_truth_effects = state @ truth if state.shape[0] else np.zeros(0, np.float64)
    evaluator_fine_contributions = np.concatenate([evaluator_cells.reshape(-1), state_evaluator_effects])
    truth_fine_contributions = np.concatenate([truth_channels, state_truth_effects])
    evaluator_conditioning = _term_conditioning(evaluator_fine_contributions, direct_wedge[0], bar=bar)
    truth_conditioning = _term_conditioning(truth_fine_contributions, direct_wedge[1], bar=bar)
    symmetric = response['symmetric_operator']
    skew = response['skew_operator']
    antisymmetric_observed = float(response['L_ET'] - response['L_TE'])
    antisymmetric_expected = float(2.0 * deployed @ skew @ truth)
    antisymmetric_identity_residual = abs(antisymmetric_observed - antisymmetric_expected)
    K_symmetry_residual = float(np.max(np.abs(ordered_K - ordered_K.T)))
    residuals = (memoryless_update_residual, full_update_residual, evaluator_cell_recovery_residual, truth_channel_recovery_residual, term_wedge_recovery_residual, response_wedge_residual, antisymmetric_identity_residual)
    if max(residuals) > bar:
        raise ValueError(f'evaluator-channel response fan FAILED: max residual {max(residuals):.3e} > {bar:.3e}')
    evaluator_bank_digest = _digest('atlas-evaluator-channel-bank-v1', arrays=(G, w), fields=(evaluator_ids, source_frame_id))
    state_fan_digest = _digest('atlas-affine-response-state-fan-v1', arrays=(state,), fields=(state_term_ids, source_frame_id))
    if expected_state_fan_digest is not None and str(expected_state_fan_digest) != state_fan_digest:
        raise ValueError(f'response state-fan identity mismatch: expected {expected_state_fan_digest!r}, got {state_fan_digest!r}')
    response_fan_digest = _digest('atlas-evaluator-channel-response-fan-v1', arrays=(G, truth, w, chi, state), fields=(evaluator_ids, truth_id, operator_id, response['operator_state_digest'], state_term_ids, source_frame_id))
    evaluator_norm = float(np.linalg.norm(deployed))
    truth_norm = float(np.linalg.norm(truth))
    support_floor = max(atol, rtol * max(evaluator_norm, truth_norm, 1.0))
    response_valid = bool(evaluator_norm > support_floor and truth_norm > support_floor)
    disposition = 'PASS' if response_valid else 'VOID'
    void_reason = None if response_valid else 'zero_deployed_evaluator_pullback' if evaluator_norm <= support_floor else 'zero_truth_pullback'
    return dict(evaluator_pullbacks=G.copy(), evaluator_ids=evaluator_ids, truth_pullback=truth.copy(), truth_id=truth_id, weights=w.copy(), deployed_pullback=deployed, response_operator=chi.copy(), response=response, K=ordered_K, T=truth_T, evaluator_cell_fan=evaluator_cells, truth_channel_fan=truth_channels, channel_update_vectors=channel_update_vectors, state_terms=state.copy(), state_term_ids=state_term_ids, update_term_vectors=update_term_vectors, update_term_ids=update_term_ids, memoryless_delta=memoryless_delta, state_delta=state_delta, delta_x=delta_x, channel_term_wedges=channel_term_wedges, state_term_wedges=state_term_wedges, term_wedges=term_wedges, memoryless_wedge=memoryless_wedge, direct_wedge=direct_wedge, state_evaluator_channel_effects=state_evaluator_channel_effects, evaluator_fine_contributions=evaluator_fine_contributions, truth_fine_contributions=truth_fine_contributions, evaluator_conditioning=evaluator_conditioning, truth_conditioning=truth_conditioning, symmetric_operator=symmetric, skew_operator=skew, antisymmetric_observed=antisymmetric_observed, antisymmetric_expected=antisymmetric_expected, antisymmetric_identity_residual=antisymmetric_identity_residual, K_symmetry_residual=K_symmetry_residual, deployed_pullback_residual=deployed_residual, expected_delta_residual=expected_delta_residual, memoryless_update_residual=memoryless_update_residual, full_update_residual=full_update_residual, evaluator_cell_recovery_residual=evaluator_cell_recovery_residual, truth_channel_recovery_residual=truth_channel_recovery_residual, term_wedge_recovery_residual=term_wedge_recovery_residual, response_wedge_residual=response_wedge_residual, evaluator_bank_digest=evaluator_bank_digest, state_fan_digest=state_fan_digest, response_fan_digest=response_fan_digest, operator_id=operator_id, operator_state=response['operator_state'], operator_digest=response['operator_digest'], source_frame_id=source_frame_id, response_valid=response_valid, disposition=disposition, void_reason=void_reason, support_floor=support_floor, operation_type='evaluator_channel_and_affine_state_response_fan', certificate_ok=True)

def paired_consumer_fan(bridge, delta_x, consumers, *, consumer_ids, bridge_source_frame_id, delta_source_frame_id, bridge_tap_frame_id, consumer_tap_frame_id, gate_term=None, actual_native_delta=None, expected_pullbacks=None, rtol=1e-09, atol=1e-12):
    """Return a complete vector-valued fan for multiple consumers through one declared bridge.

    ``bridge`` has shape ``[tap, source]``, ``consumers`` is ``[consumer, tap]``, and the returned
    ``nu`` has shape ``[tap, source, consumer]``.  Row, column, and total pushforwards are certified
    coordinatewise.  ``gate_term`` is an explicit finite nonlinear/branch jump in consumer
    coordinates; when ``actual_native_delta`` is supplied, local fan + gate term must reproduce it.
    Source and tap frame identifiers must match independently.
    """
    rtol, atol = _check_tolerances(rtol, atol)
    B = _matrix('bridge', bridge)
    if B.shape[0] == 0 or B.shape[1] == 0:
        raise ValueError('paired_consumer_fan: bridge must be non-empty')
    T, D = B.shape
    dx = _vector('delta_x', delta_x, size=D)
    C = _matrix('consumers', consumers)
    if C.shape[1] != T or C.shape[0] == 0:
        raise ValueError(f'consumers must have shape (n_consumers,{T}) with n_consumers>=1, got {C.shape}')
    n_consumers = C.shape[0]
    consumer_ids = tuple(consumer_ids)
    if len(consumer_ids) != n_consumers or any((not isinstance(x, str) or not x for x in consumer_ids)):
        raise ValueError('consumer_ids must contain one non-empty string per consumer')
    if len(set(consumer_ids)) != n_consumers:
        raise ValueError('consumer_ids must be unique')
    bridge_source_frame_id = _require_id('bridge_source_frame_id', bridge_source_frame_id)
    delta_source_frame_id = _require_id('delta_source_frame_id', delta_source_frame_id)
    bridge_tap_frame_id = _require_id('bridge_tap_frame_id', bridge_tap_frame_id)
    consumer_tap_frame_id = _require_id('consumer_tap_frame_id', consumer_tap_frame_id)
    if bridge_source_frame_id != delta_source_frame_id:
        raise ValueError(f'paired-consumer source-frame mismatch: bridge={bridge_source_frame_id!r}, delta={delta_source_frame_id!r}')
    if bridge_tap_frame_id != consumer_tap_frame_id:
        raise ValueError(f'paired-consumer tap-frame mismatch: bridge={bridge_tap_frame_id!r}, consumers={consumer_tap_frame_id!r}')
    pullbacks = C @ B
    if expected_pullbacks is not None:
        expected = _matrix('expected_pullbacks', expected_pullbacks, shape=pullbacks.shape)
        pullback_residual = float(np.max(np.abs(expected - pullbacks)))
        pullback_bar = max(atol, rtol * max(float(np.max(np.abs(pullbacks), initial=0.0)), 1.0))
        if pullback_residual > pullback_bar:
            raise ValueError(f'paired-consumer pullback identity FAILED: residual {pullback_residual:.3e} > {pullback_bar:.3e}')
    else:
        pullback_residual = 0.0
    nu = np.transpose(C[:, :, None] * B[None, :, :] * dx[None, None, :], (1, 2, 0))
    type_fan = nu.sum(axis=1)
    source_fan = nu.sum(axis=0)
    local_total = nu.sum(axis=(0, 1))
    direct_total = pullbacks @ dx
    row_recovery_residual = float(np.max(np.abs(type_fan.sum(axis=0) - local_total)))
    column_recovery_residual = float(np.max(np.abs(source_fan.sum(axis=0) - local_total)))
    direct_recovery_residual = float(np.max(np.abs(local_total - direct_total)))
    scale = max(float(np.max(np.abs(nu), initial=0.0)), float(np.max(np.abs(local_total), initial=0.0)), 1.0)
    bar = max(atol, rtol * scale)
    if max(row_recovery_residual, column_recovery_residual, direct_recovery_residual) > bar:
        raise ValueError(f'paired-consumer fan parent recovery FAILED: row={row_recovery_residual:.3e}, column={column_recovery_residual:.3e}, direct={direct_recovery_residual:.3e}, bar={bar:.3e}')
    gate = np.zeros(n_consumers, np.float64) if gate_term is None else _vector('gate_term', gate_term, size=n_consumers)
    predicted_native_delta = local_total + gate
    native_recovery_residual = None
    actual = None
    if actual_native_delta is not None:
        actual = _vector('actual_native_delta', actual_native_delta, size=n_consumers)
        native_recovery_residual = float(np.max(np.abs(predicted_native_delta - actual)))
        native_bar = max(atol, rtol * max(float(np.max(np.abs(actual), initial=0.0)), scale, 1.0))
        if native_recovery_residual > native_bar:
            raise ValueError(f'paired-consumer native closure FAILED: residual {native_recovery_residual:.3e} > {native_bar:.3e}')
    fan_digest = _digest('atlas-paired-consumer-fan-v1', arrays=(B, dx, C, gate), fields=(consumer_ids, bridge_source_frame_id, bridge_tap_frame_id))
    return dict(bridge=B.copy(), delta_x=dx.copy(), consumers=C.copy(), consumer_ids=consumer_ids, pullbacks=pullbacks, nu=nu, type_fan=type_fan, source_fan=source_fan, local_total=local_total, direct_total=direct_total, gate_term=gate, predicted_native_delta=predicted_native_delta, actual_native_delta=actual, row_recovery_residual=row_recovery_residual, column_recovery_residual=column_recovery_residual, direct_recovery_residual=direct_recovery_residual, native_recovery_residual=native_recovery_residual, expected_pullback_residual=pullback_residual, bridge_source_frame_id=bridge_source_frame_id, delta_source_frame_id=delta_source_frame_id, bridge_tap_frame_id=bridge_tap_frame_id, consumer_tap_frame_id=consumer_tap_frame_id, fan_digest=fan_digest, operation_type='local_derivative_plus_explicit_gate' if gate_term is not None else 'local_derivative', certificate_ok=True)
