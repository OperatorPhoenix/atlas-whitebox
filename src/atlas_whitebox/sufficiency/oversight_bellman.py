"""Shared-reward audit for a finite, declared soft Bellman design.

Rows are temperature-scaled log policy/reference ratios, each with an absolute
error allowance. The exact rational solver returns a fit, a signed state-action
witness against the shared reward, or its original finite-work refusal.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from fractions import Fraction
from math import fsum, isfinite, log
affine = _wb_from_optional_one('atlas_whitebox.geometry', 'exact_affine_feasibility', extra='optional')

def bellman_design(features, sources, transitions, discounts):
    """Return one row of shared reward and environment-specific value coefficients per read.

    State indices include their environment; terminal states may occur only as successors.
    Transition rows are ordinary probability distributions. A terminal read may use discount zero.
    """
    result = []
    width = state_count = None
    for feat, source, transition, discount in zip(features, sources, transitions, discounts, strict=True):
        feat = tuple(map(affine.number, feat))
        transition = tuple(map(affine.number, transition))
        discount = affine.number(discount)
        if width is None:
            width, state_count = (len(feat), len(transition))
        if len(feat) != width or len(transition) != state_count:
            raise ValueError('Every row needs the same ordered feature and state roster')
        if type(source) is not int or not 0 <= source < state_count:
            raise ValueError('Source state outside the declared roster')
        if not 0 <= discount <= 1 or any((p < 0 for p in transition)) or sum(transition) != 1:
            raise ValueError('Invalid discount or transition distribution')
        flow = tuple((discount * p - int(x == source) for x, p in enumerate(transition)))
        result.append(feat + flow)
    if not result:
        raise ValueError('At least one state-action read is required')
    return tuple(result)

def audit_scores(design, scores, errors, **budgets):
    """Certify the model family in the declared score units; every rejection includes a balance witness."""
    design = tuple((tuple(map(affine.number, row)) for row in design))
    scores = tuple(map(affine.number, scores))
    errors = tuple(map(affine.number, errors))
    if not design or not design[0] or any((len(row) != len(design[0]) for row in design)):
        raise ValueError('A nonempty rectangular design is required')
    constraints = []
    for row, score, error in zip(design, scores, errors, strict=True):
        if error < 0:
            raise ValueError('Score tolerances must be nonnegative')
        for sign in (1, -1):
            constraints.append(dict(coefficients=[sign * x for x in row], bias=error - sign * score, strict=False))
    receipt = affine.certify(constraints, len(design[0]), **budgets)
    result = {'status': receipt['status'], 'receipt': receipt}
    if receipt['status'] != 'EMPTY':
        return result
    weights = [Fraction(0)] * len(design)
    for index, multiplier in receipt['certificate']['nonnegative_original_combination']:
        weights[index // 2] += (1 if index % 2 == 0 else -1) * Fraction(multiplier)
    balances = tuple((sum((w * x for w, x in zip(weights, col))) for col in zip(*design)))
    value = sum((w * score for w, score in zip(weights, scores)))
    charge = sum((abs(w) * e for w, e in zip(weights, errors)))
    if any(balances) or value <= charge:
        raise ArithmeticError('Original reward or transition balance witness failed exact replay')
    result.update(weights=tuple(weights), witness_score=value, uncertainty_charge=charge)
    return result

def distinguish_mechanism(design, change, null_errors, alternative_errors, **budgets):
    """Return a separating signed test or one observation possible under both hypotheses.

    The nominated change is a fixed vector in the same score units as the inputs.
    Each hypothesis independently admits all parameters of the same nuisance design.
    """
    design = tuple((tuple(map(affine.number, row)) for row in design))
    change = tuple(map(affine.number, change))
    null_errors = tuple(map(affine.number, null_errors))
    alternative_errors = tuple(map(affine.number, alternative_errors))
    if any((e < 0 for e in null_errors + alternative_errors)):
        raise ValueError('Both uncertainty bands must be nonnegative')
    total = [a + b for a, b in zip(null_errors, alternative_errors, strict=True)]
    result = audit_scores(design, change, total, **budgets)
    if result['status'] == 'UNRESOLVED':
        return {'status': 'UNRESOLVED', 'fit': result}
    if result['status'] == 'EMPTY':
        weights = result['weights']
        threshold = sum((abs(w) * e for w, e in zip(weights, null_errors)))
        alternative_floor = result['witness_score'] - sum((abs(w) * e for w, e in zip(weights, alternative_errors)))
        return {'status': 'SEPARABLE', 'weights': weights, 'null_ceiling': threshold, 'alternative_floor': alternative_floor, 'fit': result}
    params = tuple(map(Fraction, result['receipt']['certificate']['witness']))
    fitted = tuple((sum((x * p for x, p in zip(row, params))) for row in design))
    shared = tuple((max(f - a, g - b) for f, a, g, b in zip(fitted, null_errors, change, alternative_errors)))
    if any((abs(y - f) > a or abs(y - g) > b for y, f, a, g, b in zip(shared, fitted, null_errors, change, alternative_errors))):
        raise ArithmeticError('Failed to replay shared observation against both hypotheses')
    return {'status': 'OVERLAP', 'observation': shared, 'null_parameters': params, 'fit': result}

def native_balanced_read(model, contexts, temperature=1.0, backend=None):
    """Account for a row-balanced witness from raw logits through the existing native reader.

    Each context is (input IDs, read position, [(action token, rational weight, reference probability)]).
    The policy is conditional on the action roster. Each row must sum to zero in its witness weights.
    The return carries floating forward residuals; a numerical error bound for certification is separate.
    """
    from ..readers import single_logit_fan
    if not isfinite(temperature) or temperature <= 0:
        raise ValueError('The temperature must be positive and finite')
    contributions = {}
    raw, prior, residuals = ([], [], [])
    for ids, pos, actions in contexts:
        actions = [(tok, affine.number(w), affine.number(q)) for tok, w, q in actions]
        if not actions or len({tok for tok, _, _ in actions}) != len(actions):
            raise ValueError('Each context needs a distinct action roster')
        if sum((w for _, w, _ in actions)) or any((q <= 0 for _, _, q in actions)) or sum((q for _, _, q in actions)) != 1:
            raise ValueError('Each row must balance, with a normalized positive reference')
        for token, weight, reference in actions:
            if not weight:
                continue
            pieces, logit, residual = single_logit_fan(model, ids, pos, token, backend=backend)
            scale = float(weight) * temperature
            raw.append(scale * logit)
            prior.append(-scale * log(float(reference)))
            residuals.append(abs(scale * residual))
            for name, piece in pieces.items():
                contributions.setdefault(name, []).append(scale * piece)
    if not raw:
        raise ValueError('A native read requires a nonzero witness')
    pieces = {name: fsum(values) for name, values in contributions.items()}
    prior_score = fsum(prior)
    observed = fsum(raw) + prior_score
    return dict(score=observed, source_scores=pieces, reference_score=prior_score, ledger_residual=observed - (fsum(pieces.values()) + prior_score), weighted_forward_residual=fsum(residuals))
