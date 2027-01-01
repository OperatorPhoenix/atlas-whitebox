"""Bounds on worst-case soft planning value for finite utility polytopes."""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from fractions import Fraction
Interval = _wb_from_optional_one('atlas_whitebox.construct.rational_enclosure', 'Interval', extra='optional')
exp_point = _wb_from_optional_one('atlas_whitebox.construct.rational_enclosure', 'exp_point', extra='optional')
from .action_class_odds import log_positive

def _rational(value):
    if type(value) not in (int, Fraction):
        raise TypeError('supply integers or exact rational values')
    return Fraction(value)

def robust_gibbs_bounds(returns, reference, inverse_temperature, barycentric):
    """Certify a fixed Gibbs policy against every convex combination of the payoff rows.

    The supplied barycentric weights locate a candidate least-favorable row inside
    the polytope. The lower bound is its policy's worst vertex score. The upper
    bound is the candidate row's optimal score. Both hold at every candidate.
    """
    rows = tuple((tuple(map(_rational, row)) for row in returns))
    q = tuple(map(_rational, reference))
    weights = tuple(map(_rational, barycentric))
    beta = _rational(inverse_temperature)
    if not q or min(q) <= 0 or beta <= 0:
        raise ValueError('a positive reference and inverse temperature are required')
    if not rows or any((len(row) != len(q) for row in rows)):
        raise ValueError('every vertex must give a return for each continuation')
    if len(weights) != len(rows) or min(weights) < 0 or sum(weights) != 1:
        raise ValueError('the candidate must be a probability mixture of the rows')
    anchor = tuple((sum((w * r for w, r in zip(weights, column))) for column in zip(*rows)))
    peak = max(anchor)
    unit = q[anchor.index(peak)]
    masses = []
    for prior, value in zip(q, anchor):
        decay = beta * (value - peak)
        factor = exp_point(decay) if decay >= -128 else Interval(0, exp_point(Fraction(-128)).upper)
        masses.append(factor * (prior / unit))
    total = sum(masses, Interval.point(0))
    policy = tuple((mass / total for mass in masses))
    log_partition = Interval(log_positive(unit * total.lower).lower, log_positive(unit * total.upper).upper)
    free_energy = peak + log_partition * (1 / beta)
    vertex_scores = tuple((free_energy + sum((p * (r - a) for p, r, a in zip(policy, row, anchor)), Interval.point(0)) for row in rows))
    bounds = Interval(min((s.lower for s in vertex_scores)), free_energy.upper)
    return dict(robust_value=bounds, candidate=anchor, policy=policy, candidate_value=free_energy, fixed_policy_scores=vertex_scores)
