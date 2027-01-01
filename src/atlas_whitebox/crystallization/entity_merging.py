"""Read pair geometry and a matched orthogonal-coordinate control from finite rows."""
from dataclasses import asdict
import numpy as np
from .invariant_split import class_projection
PORTS = ('q', 'k', 'v', 'mlp')
ORTHOGONALITY_TOL = 1e-12

def _finite_array(values, name):
    if np.iscomplexobj(values):
        raise ValueError(f'{name} must be real')
    array = np.asarray(values, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f'{name} must be finite')
    return array

def pairwise_distances(rows):
    """Return the complete symmetric Euclidean distance matrix with its zero diagonal."""
    rows = _finite_array(rows, 'coordinate rows')
    if rows.ndim != 2 or not all(rows.shape):
        raise ValueError('Coordinate rows must be a nonempty matrix')
    distances = np.linalg.norm(rows[:, None, :] - rows[None, :, :], axis=-1)
    if not np.isfinite(distances).all():
        raise ValueError('Coordinate distances overflowed float64')
    return distances

def _extrema(distances, within, between):
    diameter = float(distances[within].max())
    separation = float(distances[between].min())
    if separation == 0.0:
        return (diameter, separation, np.inf if diameter > 0.0 else np.nan)
    return (diameter, separation, diameter / separation)

def _ratio_readout(diameter, separation, ratio):
    if np.isnan(ratio):
        status = 'UNDEFINED_ZERO_DIAMETER_AND_SEPARATION'
    elif np.isposinf(ratio):
        status = 'POSITIVE_INFINITY'
    else:
        status = 'FINITE'
    return {'within_class_diameter': diameter, 'between_class_separation': separation, 'R_merge': float(ratio) if status == 'FINITE' else None, 'ratio_status': status}

def _haar_frame(gaussian, identity):
    """Use the positive-diagonal thin QR and independently check its column Gram."""
    lower = np.linalg.cholesky(gaussian.T @ gaussian)
    frame = np.linalg.solve(lower, gaussian.T).T
    residual = float(np.max(np.abs(frame.T @ frame - identity)))
    if not np.isfinite(residual) or residual > ORTHOGONALITY_TOL:
        raise ValueError(f'Projected coordinates failed the orthogonality check: {residual:.3g}')
    return (frame, residual)

def _null_ratios(bank, within, between, *, seed, draws, rank):
    rng = np.random.Generator(np.random.PCG64(seed))
    shape = (bank.shape[1], rank)
    identity = np.eye(rank, dtype=np.float64)
    ratios = np.empty(draws, dtype=np.float64)
    orthogonality = np.empty(draws, dtype=np.float64)
    for index in range(draws):
        frame, orthogonality[index] = _haar_frame(rng.standard_normal(shape), identity)
        projected = pairwise_distances(bank @ frame)
        _, _, ratios[index] = _extrema(projected, within, between)
    return (ratios, orthogonality)

def _empirical_tail(ratios, observed):
    denominator = len(ratios)
    if np.isnan(observed) or np.isnan(ratios).any():
        return {'numerator': None, 'denominator': denominator, 'p_value': None}
    numerator = int(np.count_nonzero(ratios <= observed))
    return {'numerator': numerator, 'denominator': denominator, 'p_value': numerator / denominator, 'less': int(np.count_nonzero(ratios < observed)), 'equal': int(np.count_nonzero(ratios == observed)), 'greater': int(np.count_nonzero(ratios > observed))}

def _null_receipt(ratios, orthogonality, width, *, seed, rank):
    finite = ratios[np.isfinite(ratios)]
    statistics = {'count': int(finite.size)}
    if finite.size:
        statistics.update(minimum=float(finite.min()), maximum=float(finite.max()), mean=float(finite.mean()), population_sd=float(finite.std(ddof=0)), median=float(np.median(finite)))
    return {'projector_law': 'positive-diagonal thin QR of independent standard-normal columns', 'generator': 'NumPy PCG64', 'numpy_version': np.__version__, 'seed': seed, 'ambient_width': width, 'projected_rank': rank, 'bank_row_order': ['completed', 'active'], 'draw_count': len(ratios), 'R_null': [float(value) if np.isfinite(value) else None for value in ratios], 'positive_infinity_draw_indices': np.flatnonzero(np.isposinf(ratios)).tolist(), 'undefined_draw_indices': np.flatnonzero(np.isnan(ratios)).tolist(), 'finite_summary': statistics, 'orthogonality_tolerance': ORTHOGONALITY_TOL, 'orthogonality_residuals': orthogonality.tolist(), 'orthogonality_max_abs_residual': float(orthogonality.max())}

def _arm_receipt(rows, pair_labels, within, between, null_ratios=None):
    distances = pairwise_distances(rows)
    diameter, separation, ratio = _extrema(distances, within, between)
    invariant = class_projection(distances, pair_labels)
    projection = asdict(invariant)
    projection['invariant'] = invariant.invariant.tolist()
    projection['residual'] = invariant.residual.tolist()
    result = {**_ratio_readout(diameter, separation, ratio), 'coordinate_width': rows.shape[1], 'distances': distances.tolist(), 'invariant_split': projection}
    if null_ratios is not None:
        result['empirical_lower_tail'] = _empirical_tail(null_ratios, ratio)
    return result

def read_entity_merging(labels, gate_rows, bank_rows, router_logits, *, seed=20261122, draws=1000, rank=64):
    """Read Q/K/V/MLP and router rows using one null on the two complete bank rows."""
    labels = np.asarray(labels)
    gates = _finite_array(gate_rows, 'gate rows')
    banks = _finite_array(bank_rows, 'bank rows')
    router = _finite_array(router_logits, 'router logits')
    if labels.ndim != 1 or labels.dtype.kind != 'U' or np.any(labels == ''):
        raise ValueError('Labels must be ordered nonempty country strings')
    n = labels.size
    if gates.shape != (n, len(PORTS), rank) or banks.ndim != 3 or banks.shape[:2] != (n, 2) or (router.ndim != 2) or (router.shape[0] != n) or (router.shape[1] == 0):
        raise ValueError('Gate, bank and router rows must follow the same country order')
    if type(rank) is not int or type(draws) is not int or (not 0 < rank <= 2 * banks.shape[2]) or (draws < 1):
        raise ValueError('Use a positive rank within the full bank width and a positive draw count')
    same = labels[:, None] == labels[None, :]
    pair_labels = same.astype(np.int64)
    distinct = np.triu(np.ones((n, n), dtype=bool), k=1)
    within = distinct & same
    between = distinct & ~same
    if not within.any() or not between.any():
        raise ValueError('The panel needs distinct same-country and different-country pairs')
    bank = banks.reshape(n, -1)
    null_ratios, orthogonality = _null_ratios(bank, within, between, seed=seed, draws=draws, rank=rank)
    arms = {name: _arm_receipt(gates[:, index], pair_labels, within, between, null_ratios) for index, name in enumerate(PORTS)}
    arms['mlp_router_logits'] = _arm_receipt(router, pair_labels, within, between)
    ambient = n * n - 1
    free = arms['q']['invariant_split']['n_classes_realized'] - 1
    return {'ordered_labels': labels.tolist(), 'pair_labels': pair_labels.tolist(), 'pair_counts': {'same_country_ordered_including_diagonal': int(np.count_nonzero(same)), 'different_country_ordered': int(np.count_nonzero(~same)), 'distinct_within_unordered': int(np.count_nonzero(within)), 'between_unordered': int(np.count_nonzero(between))}, 'analytic_reference': {'D': ambient, 'd': free, 'beta_alpha': free / 2, 'beta_beta': (ambient - free) / 2, 'domain': 'isotropic on the centered full ordered-pair space', 'diagonal': 'fixed zero self-distances included in the same-country class', 'symmetry': 'mirrored distances are tied and the diagonal influences the captured fraction'}, 'arms': arms, 'generic_null': _null_receipt(null_ratios, orthogonality, bank.shape[1], seed=seed, rank=rank)}
