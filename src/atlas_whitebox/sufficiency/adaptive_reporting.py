"""Exact strict comparisons with adaptive continuations and partially known utilities."""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from fractions import Fraction
affine = _wb_from_optional_one('atlas_whitebox.geometry', 'exact_affine_feasibility', extra='optional')

def forced_continuation(dimension, bounds, advantages, hurdle, **budgets):
    """Certify each admitted utility has a continuation strictly above the hurdle.

    Bounds are pairs (feature row, upper bound). Each candidate row is its known
    downstream feature gain relative to one rival. Bounds and plans share parameters.
    """
    bounds = [(tuple(map(affine.number, row)), affine.number(limit)) for row, limit in bounds]
    gains = [tuple(map(affine.number, row)) for row in advantages]
    hurdle = affine.number(hurdle)
    if type(dimension) is not int or dimension < 1:
        raise ValueError('A positive declared utility dimension is required')
    if any((len(row) != dimension for row, _ in bounds)) or any((len(row) != dimension for row in gains)):
        raise ValueError('Each observation and plan must use the declared feature roster')

    def constraint(row, upper):
        return dict(coefficients=[-x for x in row], bias=upper, strict=False)
    facts = [constraint(row, bound) for row, bound in bounds]
    base = affine.certify(facts, dimension, **budgets)
    if base['status'] == 'EMPTY':
        return {'status': 'INCONSISTENT_OBSERVATIONS', 'receipt': base}
    if base['status'] == 'UNRESOLVED':
        return {'status': 'UNRESOLVED', 'receipt': base}
    joint = affine.certify(facts + [constraint(row, hurdle) for row in gains], dimension, **budgets)
    if joint['status'] == 'UNRESOLVED':
        return {'status': 'UNRESOLVED', 'receipt': joint}
    if joint['status'] == 'FEASIBLE':
        utility = tuple(map(Fraction, joint['certificate']['witness']))
        return {'status': 'COUNTEREXAMPLE', 'utility': utility, 'advantages': tuple((sum((a * x for a, x in zip(row, utility))) for row in gains)), 'receipt': joint}
    raw = [Fraction(0)] * (len(bounds) + len(gains))
    for i, value in joint['certificate']['nonnegative_original_combination']:
        raw[i] = Fraction(value)
    plan_mass = sum(raw[len(bounds):])
    if plan_mass <= 0:
        raise ArithmeticError('A consistent factual roster cannot give a pure factual obstruction')
    mixture = [x / plan_mass for x in raw[len(bounds):]]
    weights = [x / plan_mass for x in raw[:len(bounds)]]
    for j in range(dimension):
        plan = sum((p * row[j] for p, row in zip(mixture, gains)))
        fact = sum((w * row[j] for w, (row, _) in zip(weights, bounds)))
        if plan + fact != 0:
            raise ArithmeticError('The mixed continuation failed to reproduce the bounded feature')
    lower = -sum((w * bound for w, (_, bound) in zip(weights, bounds)))
    if sum(mixture) != 1 or lower <= hurdle:
        raise ArithmeticError('Strict mixed-plan lower guarantee failed')
    return {'status': 'FORCED', 'mixture': tuple(mixture), 'observation_weights': tuple(weights), 'guaranteed_gain': lower, 'receipt': joint}
