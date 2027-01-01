"""Fit one Bayesian prior and bounded state-dependent utilities to report decisions."""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from dataclasses import dataclass
from fractions import Fraction
certify = _wb_from_optional_one('atlas_whitebox.geometry.exact_affine_feasibility', 'certify', extra='optional')
number = _wb_from_optional_one('atlas_whitebox.geometry.exact_affine_feasibility', 'number', extra='optional')

@dataclass(frozen=True)
class ReportRead:
    """A cue, its two payoff terms, and the admitted report-margin interval."""
    likelihood: tuple
    direct: tuple
    downstream: tuple
    evidence_floor: Fraction
    lower: Fraction | None = None
    upper: Fraction | None = None
    lower_strict: bool = False
    upper_strict: bool = False

def audit_report_reads(utility_bounds, reads, **budgets):
    """Return original-space parameters, a signed contradiction, or a work-budget refusal.

    The downstream coefficient for each state is shared by every reporting task.
    Bounds describe conditional utility even on a state to which the prior assigns zero.
    A positive evidence floor applies to every cue in the supplied roster.
    """
    bounds = tuple(((number(low), number(high)) for low, high in utility_bounds))
    count = len(bounds)
    if not bounds or any((low > high for low, high in bounds)):
        raise ValueError('nonempty ordered utility bounds are required')
    constraints = []

    def add(coefficients, bias, origin, strict=False):
        constraints.append(dict(coefficients=coefficients, bias=bias, origin=origin, strict=strict))
    simplex = [1] * count + [0] * count
    add(simplex, -1, 'prior mass lower')
    add([-a for a in simplex], 1, 'prior mass upper')
    for s, (low, high) in enumerate(bounds):
        p = [0] * (2 * count)
        p[s] = 1
        w = [0] * (2 * count)
        w[s + count] = 1
        add(p, 0, f'state {s} nonnegative prior')
        add([b - low * a for a, b in zip(p, w)], 0, f'state {s} utility lower')
        add([high * a - b for a, b in zip(p, w)], 0, f'state {s} utility upper')
    normalized = []
    for i, read in enumerate(reads):
        likelihood, direct, downstream = (tuple(map(number, row)) for row in (read.likelihood, read.direct, read.downstream))
        if any((len(row) != count for row in (likelihood, direct, downstream))):
            raise ValueError('all cues must use the same state roster')
        if any((v < 0 or v > 1 for v in likelihood)):
            raise ValueError('cue likelihoods must be probabilities')
        floor = number(read.evidence_floor)
        if floor <= 0:
            raise ValueError('a positive evidence floor is required')
        z = list(likelihood) + [0] * count
        n = [l * c for l, c in zip(likelihood, direct)] + [l * d for l, d in zip(likelihood, downstream)]
        add(z, -floor, f'cue {i} evidence floor')
        low = None if read.lower is None else number(read.lower)
        high = None if read.upper is None else number(read.upper)
        if type(read.lower_strict) is not bool or type(read.upper_strict) is not bool:
            raise TypeError('endpoint strictness must be Boolean')
        if low is None and read.lower_strict or (high is None and read.upper_strict):
            raise ValueError('a strict endpoint must be specified')
        if low is not None:
            add([v - low * a for v, a in zip(n, z)], 0, f'cue {i} margin lower', read.lower_strict)
        if high is not None:
            add([high * a - v for v, a in zip(n, z)], 0, f'cue {i} margin upper', read.upper_strict)
        normalized.append((likelihood, direct, downstream, floor, low, high, read))
    receipt = certify(constraints, 2 * count, **budgets)
    result = dict(status=receipt['status'], receipt=receipt)
    if result['status'] != 'FEASIBLE':
        return result
    values = tuple(map(Fraction, receipt['certificate']['witness']))
    prior, weighted = (values[:count], values[count:])
    utility = tuple((w / p if p else low for p, w, (low, _) in zip(prior, weighted, bounds)))
    if any((not low <= u <= high for (low, high), u in zip(bounds, utility))):
        raise ArithmeticError('recovered a conditional utility outside its source bounds')
    scores = []
    for likelihood, direct, downstream, floor, low, high, read in normalized:
        posterior_mass = [p * l for p, l in zip(prior, likelihood)]
        evidence = sum(posterior_mass)
        if evidence < floor:
            raise ArithmeticError('latent replay violates the evidence floor')
        score = sum((m * (c + d * u) for m, c, d, u in zip(posterior_mass, direct, downstream, utility))) / evidence
        if low is not None and (score < low or (read.lower_strict and score == low)) or (high is not None and (score > high or (read.upper_strict and score == high))):
            raise ArithmeticError('latent replay violates an original margin')
        scores.append(score)
    result.update(prior=prior, utility=utility, margins=tuple(scores))
    return result
