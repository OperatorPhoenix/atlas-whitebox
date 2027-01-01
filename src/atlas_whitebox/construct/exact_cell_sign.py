"""Exact sign alternatives for a complete centered affine cell.

Floating LPs nominate only. The existing homogeneous certificate reader and
complete cell readers establish every accepted identity and point admission.
The polyhedral proposal omits the ball, which remains a separate obligation.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from fractions import Fraction
import time
import numpy as np
linprog = _wb_from_optional_one('scipy.optimize', 'linprog', extra='symbolic')
H = _wb_from_optional_one('atlas_whitebox.geometry', 'exact_homogeneous_feasibility', extra='optional')
B = _wb_import_optional('atlas_whitebox.construct.normalized_cell', extra='optional')
W = _wb_import_optional('atlas_whitebox.construct.cell_witness', extra='optional')
T = _wb_import_optional('atlas_whitebox.construct.finite_vote_transport', extra='optional')
D = _wb_import_optional('atlas_whitebox.construct.consumer_curvature', extra='optional')
need = _wb_from_optional_one('atlas_whitebox.construct.fractional_count', 'need', extra='optional')
LAW = 'complete-centered-cell-exact-sign/v1'

def packet(certificate):
    return {'status': certificate.status, 'dimension': certificate.dimension, 'row_count': certificate.row_count, 'witness': None if certificate.witness is None else list(map(str, certificate.witness)), 'gordan_row_indices': list(certificate.gordan_row_indices), 'gordan_coefficients': list(map(str, certificate.gordan_coefficients)), 'float_role': certificate.float_role}

def restore(record):
    need(record.get('float_role') == 'SUPPORT_PROPOSAL_ONLY', 'invalid numerical authority')
    return H.ExactStrictConeCertificate(record['status'], record['dimension'], record['row_count'], None if record['witness'] is None else tuple(map(T.q, record['witness'])), tuple(record['gordan_row_indices']), tuple(map(T.q, record['gordan_coefficients'])))

def nominate(rows, progress=None):
    """Bounded reuse of the archived proposer; no combinatorial fallback."""
    rows = H._rows(rows)
    dimension, count = (len(rows[0]), len(rows))
    events = []

    def event(kind, started, **details):
        row = {'kind': kind, 'elapsed_seconds': time.perf_counter() - started, **details}
        events.append(row)
        if progress:
            progress(row)
    zero = next((i for i, row in enumerate(rows) if not any(row)), None)
    if zero is not None:
        certificate = H.ExactStrictConeCertificate('EMPTY', dimension, count, gordan_row_indices=(zero,), gordan_coefficients=(Fraction(1),))
        return (packet(certificate), events)
    matrix = H._normalized_float_rows(rows)
    started = time.perf_counter()
    proposed = linprog(np.r_[np.zeros(dimension), -1.0], A_ub=np.column_stack((-matrix, np.ones(count))), b_ub=np.zeros(count), bounds=[(-1.0, 1.0)] * dimension + [(0.0, 1.0)], method='highs')
    event('strict_point_lp', started, status=int(proposed.status), success=bool(proposed.success), iterations=int(proposed.nit), margin=None if proposed.x is None else float(proposed.x[-1]))
    if proposed.success and proposed.x[-1] > 1e-10:
        candidates = [tuple((Fraction(float(x)) for x in proposed.x[:dimension])), tuple((Fraction(float(x)) for x in proposed.x[:dimension]))]
        for index, point in enumerate(candidates):
            started = time.perf_counter()
            certificate = H.ExactStrictConeCertificate('FEASIBLE', dimension, count, witness=point)
            accepted = H.replay_strict_homogeneous_cone_certificate(rows, certificate)
            event('exact_point_replay', started, candidate=index, accepted=accepted)
            if accepted:
                return (packet(certificate), events)
    equality = np.vstack((matrix.T, np.ones(count)))
    rhs = np.r_[np.zeros(dimension), 1.0]
    for attempt in range(4):
        started = time.perf_counter()
        objective = np.asarray([(i + 3) * (attempt + 5) % (count + 11) + 1 for i in range(count)], dtype=float)
        proposed = linprog(objective, A_eq=equality, b_eq=rhs, bounds=(0.0, None), method='highs')
        event('gordan_support_lp', started, attempt=attempt, status=int(proposed.status), success=bool(proposed.success), iterations=int(proposed.nit))
        if not proposed.success:
            continue
        support = tuple((int(i) for i in np.argsort(-proposed.x) if proposed.x[i] > 1e-10))
        if not support or len(support) > dimension + 1:
            events.append({'kind': 'support_not_admitted', 'attempt': attempt, 'size': len(support), 'reason': 'outside_sparse_support_contract'})
            continue
        started = time.perf_counter()
        if progress:
            progress({'kind': 'exact_support_started', 'attempt': attempt, 'size': len(support)})
        exact = H._exact_gordan_on_support(rows, support)
        event('exact_support_reconstruction', started, attempt=attempt, size=len(support), accepted=exact is not None)
        if exact is not None:
            indices, values = exact
            certificate = H.ExactStrictConeCertificate('EMPTY', dimension, count, gordan_row_indices=indices, gordan_coefficients=values)
            need(H.replay_strict_homogeneous_cone_certificate(rows, certificate), 'archived Gordan identity failed exact replay')
            return (packet(certificate), events)
    return (packet(H.ExactStrictConeCertificate('UNRESOLVED', dimension, count)), events)

class Prepared:

    def __init__(self, cell, strict_rows=()):
        need(isinstance(cell, B.Cell), 'complete centered cell required')
        self.cell = cell
        self.points = W.Prepared(cell, strict_rows)
        self.halfspaces = tuple((tuple(a[:-1] - a[-1]) + (b,) for a, b in zip(cell.normals, cell.offsets)))
        self.scale_row = (Fraction(0),) * (cell.width - 1) + (Fraction(1),)

    def rows(self, objective, constant):
        a, b = (T.exact(objective), T.q(constant))
        need(a.shape == (self.cell.width,), 'complete objective required')
        return self.halfspaces + (self.scale_row, tuple(-a[:-1] + a[-1]) + (-b,))

    def read(self, objective, constant, certificate, start):
        """Replay a proposed exact alternative; retain unresolved obligations."""
        a, b = (T.exact(objective), T.q(constant))
        rows = self.rows(a, b)
        exact = restore(certificate)
        need(H.replay_strict_homogeneous_cone_certificate(rows, exact), 'homogeneous alternative has a nonzero residual or invalid witness')
        initial = self.points.point(start)
        need(initial['admitted'], 'banked starting point fails complete cell')
        result = {'law': LAW, 'cell': self.cell.identity, 'frame': self.cell.frame, 'objective': T.saved(a), 'constant': str(b), 'strict_rows': self.points.strict_rows.copy(), 'alternative': certificate, 'start': initial, 'homogeneous_identity_residual': '0', 'status': 'unresolved', 'strict_positive_proved': False, 'nonnegative_proved': False, 'negative_relaxed_point_proved': False, 'source_preimage_proved': False, 'zero_optimization_gap_claimed': False, 'actual_nonlinear_counterexample_proved': False, 'native_decision_proved': False, 'whole_procedure_proved': False}
        if exact.status == 'EMPTY':
            coefficients = dict(zip(exact.gordan_row_indices, exact.gordan_coefficients))
            objective_weight = coefficients.get(self.cell.rows + 1, Fraction(0))
            result['objective_multiplier'] = str(objective_weight)
            if objective_weight == 0:
                result['status'] = 'domain_only_alternative'
                return result
            weights = [coefficients.get(i, Fraction(0)) / objective_weight for i in range(self.cell.rows)]
            lower = self.cell.certify(a, b, weights)
            need(T.q(lower['residual_squared_norm']) == 0, 'Gordan transport leaves a centered coefficient residual')
            floor = b - T.q(lower['offset_contribution'])
            need(floor == coefficients.get(self.cell.rows, Fraction(0)) / objective_weight and floor >= 0, 'homogeneous constant transport has a residue')
            strict = [i for i in self.points.strict_rows if weights[i] > 0]
            positive = floor > 0 or bool(strict)
            result.update(status='strict_positive' if positive else 'nonnegative', strict_positive_proved=positive, nonnegative_proved=True, exact_constant_floor=str(floor), positively_weighted_strict_rows=strict, lower_certificate=lower, coefficient_identity_residual='0', positive_uniform_constant_floor_proved=bool(floor > 0))
        elif exact.status == 'FEASIBLE':
            y = exact.witness
            need(y[-1] > 0, 'affine slice scale must be strictly positive')
            reduced = T.exact([v / y[-1] for v in y[:-1]])
            point = np.r_[reduced, -sum(reduced)]
            outer = self.points.point(point)
            outer_value = sum(a * point) + b
            need(outer_value < 0 and all((T.q(s) > 0 for s in outer['complete_halfspace_slacks'])), 'homogeneous witness does not descend to strict affine rows')
            w0 = T.exact(initial['coordinates'])
            step = Fraction(1)
            if not outer['admitted']:
                delta = point - w0
                c0, c1, c2 = (sum(w0 * w0), 2 * sum(w0 * delta), sum(delta * delta))
                low, high = (Fraction(0), Fraction(1))
                for _ in range(48):
                    mid = (low + high) / 2
                    if c0 + mid * c1 + mid * mid * c2 <= self.cell.radius_squared:
                        low = mid
                    else:
                        high = mid
                step = low
            chosen = w0 + step * (point - w0)
            admitted = self.points.point(chosen)
            need(admitted['admitted'], 'ball-clipped witness fails complete admission')
            value = sum(a * chosen) + b
            need(value == (1 - step) * (sum(a * w0) + b) + step * outer_value, 'affine segment objective has a residue')
            negative = value < 0
            result.update(status='negative_relaxed_point' if negative else 'outer_negative_only', negative_relaxed_point_proved=bool(negative), outer_point=outer, outer_value=str(outer_value), ball_segment_step=str(step), witness=admitted, witness_value=str(value), positive_uniform_lower_on_this_relaxation_excluded=bool(negative), segment_identity_residual='0')
        return result

    def verify(self, record):
        need(record == self.read(record['objective'], record['constant'], record['alternative'], record['start']['coordinates']), 'exact cell sign record differs on replay')
        return True
