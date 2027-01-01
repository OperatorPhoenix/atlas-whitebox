"""Exact feasible counterfactual utility interval on a finite rational decision roster."""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from fractions import Fraction
from itertools import combinations
from math import comb
span = _wb_from_optional_one('atlas_whitebox.atlas.operation_closure', 'span', extra='optional')
number = _wb_from_optional_one('atlas_whitebox.geometry.exact_affine_feasibility', 'number', extra='optional')
from .oversight_bellman import audit_scores

def _basis_weights(rows, target):
    """Carry reconstruction weights beside each basis row during exact row reduction."""
    n = len(target)
    k = len(rows)
    tagged = [row + tuple((Fraction(j == i) for j in range(k))) for i, row in enumerate(rows)]
    reduced = span(tagged, n + k).basis
    remainder = list(target)
    weights = [Fraction(0)] * k
    for row in reduced:
        pivot = next((i for i, x in enumerate(row[:n]) if x), None)
        if pivot is None:
            return None
        scale = remainder[pivot]
        remainder = [x - scale * y for x, y in zip(remainder, row[:n])]
        weights = [x + scale * y for x, y in zip(weights, row[n:])]
    return None if any(remainder) else tuple(weights)

def utility_interval(design, scores, errors, target, *, basis_budget=5000, **solver_budgets):
    """Give tight endpoints and their witnesses, or an invisible direction or a solver refusal.

    Each finite endpoint is checked both ways: a signed reconstruction bounds every
    compatible utility and a fitted original parameter table attains the endpoint.
    """
    design = tuple((tuple(map(number, row)) for row in design))
    scores, errors, target = (tuple(map(number, xs)) for xs in (scores, errors, target))
    if not design or not target or len(target) != len(design[0]):
        raise ValueError('Target must use the same nonempty parameter roster as the observations')
    if type(basis_budget) is not int or basis_budget < 0:
        raise ValueError('A nonnegative basis budget is required')
    fit = audit_scores(design, scores, errors, **solver_budgets)
    if fit['status'] != 'FEASIBLE':
        return {'status': fit['status'], 'fit': fit}
    n = len(target)
    row_space = span(design, n)
    if not row_space.contains(target):
        augmented = design + (target,)
        direction = audit_scores(augmented, (0,) * len(design) + (1,), (0,) * len(augmented), **solver_budgets)
        if direction['status'] == 'UNRESOLVED':
            return {'status': 'UNRESOLVED', 'fit': direction}
        if direction['status'] != 'FEASIBLE':
            raise ArithmeticError('A target outside the observation span must have a null direction')
        return {'status': 'UNRESTRICTED', 'base': fit['receipt']['certificate']['witness'], 'direction': direction['receipt']['certificate']['witness']}
    rank = row_space.dim
    if comb(len(design), rank) > basis_budget:
        return {'status': 'UNRESOLVED', 'reason': 'basis budget', 'rank': rank}
    lower = upper = None
    for indices in combinations(range(len(design)), rank):
        weights = _basis_weights(tuple((design[i] for i in indices)), target)
        if weights is None:
            continue
        center = sum((w * scores[i] for i, w in zip(indices, weights)), Fraction(0))
        radius = sum((abs(w) * errors[i] for i, w in zip(indices, weights)), Fraction(0))
        if lower is None or center - radius > lower[0]:
            lower = (center - radius, indices, weights)
        if upper is None or center + radius < upper[0]:
            upper = (center + radius, indices, weights)
    if lower is None or upper is None or lower[0] > upper[0]:
        raise ArithmeticError('Consistent data and an observable target require a nonempty interval')
    endpoints = []
    for value, indices, weights in (lower, upper):
        for j in range(n):
            if sum((w * design[i][j] for i, w in zip(indices, weights))) != target[j]:
                raise ArithmeticError('Signed reconstruction does not reproduce the declared target')
        endpoint = audit_scores(design + (target,), scores + (value,), errors + (0,), **solver_budgets)
        if endpoint['status'] == 'UNRESOLVED':
            return {'status': 'UNRESOLVED', 'fit': endpoint}
        if endpoint['status'] != 'FEASIBLE':
            raise ArithmeticError('Predicted endpoint did not admit a parameter witness')
        endpoints.append(dict(value=value, indices=indices, weights=weights, parameters=tuple(map(Fraction, endpoint['receipt']['certificate']['witness']))))
    return {'status': 'BOUNDED', 'lower': endpoints[0], 'upper': endpoints[1]}
