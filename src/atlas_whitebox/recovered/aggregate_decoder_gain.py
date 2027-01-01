"""Certify a probability decoder's worst amplification across a finite token roster."""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from fractions import Fraction
import numpy as np
if __package__:
    from .attention_aggregate_write import value_contrast_matrices
    DyadicArray = _wb_from_optional_one('atlas_whitebox.recovered.attention_dyadic_radius', 'DyadicArray', extra='optional')
else:
    from atlas_whitebox.recovered.attention_aggregate_write import value_contrast_matrices
    DyadicArray = _wb_from_optional_one('attention_dyadic_radius', 'DyadicArray', extra='optional')

def pack_heads(values):
    shift = max((a.shift for a in values))
    rows = [a.numerator * (1 << shift - a.shift) for a in values]
    return DyadicArray(np.stack(rows, axis=1), shift)

def gain_bounds(q, k):
    shift = max(q.shift, k.shift)
    cols = k.numerator * (1 << shift - k.shift)
    rows = q.numerator * (1 << shift - q.shift)
    worst = Fraction(0)
    largest_residual = Fraction(0)
    worst_index = None
    bound_values = []
    for i, row in enumerate(rows):
        exact = value_contrast_matrices(row, cols)
        n = exact.shape[-1]
        floating = np.ldexp(exact.astype(np.float64), -shift)
        b = DyadicArray.lift(np.linalg.inv(floating))
        denominator = 1 << shift + b.shift
        residual = np.eye(n, dtype=np.int64).astype(object) * denominator - b.numerator @ exact
        norms = np.abs(b.numerator).sum(axis=2).max(axis=1)
        residuals = np.abs(residual).sum(axis=2).max(axis=1)
        for j, (bnorm, rho) in enumerate(zip(norms, residuals)):
            if rho >= denominator:
                raise ArithmeticError('Approximate inverse did not certify this cell')
            bound = Fraction(int(bnorm) << shift, denominator - int(rho))
            bound_values.append(float(bound))
            if bound > worst:
                worst, worst_index = (bound, (i, j))
            largest_residual = max(largest_residual, Fraction(int(rho), denominator))
    cap = 1
    while cap < worst:
        cap *= 2
    return {'maximum_certified_gain': str(worst), 'maximum_certified_gain_approx': float(worst), 'maximum_residual_inf': str(largest_residual), 'worst_query_key_indices': list(worst_index), 'median_certified_gain_approx': float(np.median(bound_values)), 'nonreference_probability_gain_cap': cap, 'all_probability_gain_cap': 2 * cap, 'number_of_checked_decoders': len(bound_values)}

def replay_gain(report):
    q, k = (DyadicArray.from_record({'numerators': row, 'denominator_power_of_two': report['shift']}) for row in (report['query_matrix_flat'], report['key_matrix_flat']))
    nhead = report['head_count']
    q = DyadicArray(q.numerator.reshape(-1, nhead, 2 * nhead), q.shift)
    k = DyadicArray(k.numerator.reshape(-1, nhead, 2 * nhead), k.shift)
    got = gain_bounds(q, k)
    return got['number_of_checked_decoders'] == report['bounds']['number_of_checked_decoders'] and Fraction(got['maximum_certified_gain']) <= report['bounds']['nonreference_probability_gain_cap'] and (report['bounds']['all_probability_gain_cap'] == 2 * report['bounds']['nonreference_probability_gain_cap'])
