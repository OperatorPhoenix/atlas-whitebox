"""Certify additive class scores or a conflicting trade of reachable winner/rival rows."""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from math import gcd, lcm
replay_strict_homogeneous_cone_certificate = _wb_from_optional_one('atlas_whitebox.geometry.exact_homogeneous_feasibility', 'replay_strict_homogeneous_cone_certificate', extra='optional')
strict_homogeneous_cone_certificate = _wb_from_optional_one('atlas_whitebox.geometry.exact_homogeneous_feasibility', 'strict_homogeneous_cone_certificate', extra='optional')

def _primitive_weights(coefficients):
    denominator = lcm(*(v.denominator for v in coefficients))
    numbers = tuple((int(v * denominator) for v in coefficients))
    divisor = gcd(*numbers)
    return tuple((n // divisor for n in numbers))

def certify_local_decision(reads, decisions, *, classes=None):
    """Use one score for each class, summing local tables on all supplied read coordinates.

    Inputs are admitted original rows, each carrying a categorical value per read.
    With an omitted class roster, the output program ranges over the observed labels.
    An unobserved class can be included as a requested rival explicitly.
    """
    reads = tuple((tuple(row) for row in reads))
    decisions = tuple(decisions)
    if len(reads) != len(decisions):
        raise ValueError('each original needs its decision')
    width = len(reads[0]) if reads else 0
    if any((len(row) != width for row in reads)):
        raise ValueError('inconsistent read coordinates')
    classes = tuple(dict.fromkeys(decisions)) if classes is None else tuple(classes)
    if len(set(classes)) != len(classes) or any((y not in classes for y in decisions)):
        raise ValueError('class roster must be distinct and contain every observed decision')
    levels = tuple((tuple(dict.fromkeys((row[q] for row in reads))) for q in range(width)))
    columns = tuple(((k, q, v) for k in classes for q in range(width) for v in levels[q]))
    position = {c: i for i, c in enumerate(columns)}
    comparisons = tuple(((i, k) for i, y in enumerate(decisions) for k in classes if k != y))
    if not comparisons:
        return {'status': 'FEASIBLE', 'scores': {col: 0 for col in columns}, 'classes': classes}
    rows = []
    for i, rival in comparisons:
        row = [0] * max(1, len(columns))
        for q, v in enumerate(reads[i]):
            row[position[decisions[i], q, v]] += 1
            row[position[rival, q, v]] -= 1
        rows.append(tuple(row))
    certificate = strict_homogeneous_cone_certificate(rows)
    if not replay_strict_homogeneous_cone_certificate(rows, certificate):
        raise ArithmeticError('strict-cone certificate did not replay on the native comparisons')
    if certificate.status == 'UNRESOLVED':
        return {'status': 'UNRESOLVED'}
    if certificate.status == 'FEASIBLE':
        weights = certificate.witness
        for scale in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
            trial = tuple((round(value * scale) for value in weights))
            if all((sum((a * b for a, b in zip(row, trial, strict=True))) > 0 for row in rows)):
                weights = trial
                break
        else:
            weights = _primitive_weights(weights)
        scores = dict(zip(columns, weights, strict=True))
        for i, rival in comparisons:
            margin = sum((scores[decisions[i], q, v] - scores[rival, q, v] for q, v in enumerate(reads[i])))
            if margin < 1:
                raise ArithmeticError('incorrect integral local score table')
        return {'status': 'FEASIBLE', 'classes': classes, 'scores': scores}
    counts = _primitive_weights(certificate.gordan_coefficients)
    trade = tuple(((*comparisons[i], n) for i, n in zip(certificate.gordan_row_indices, counts, strict=True)))
    balance = {col: 0 for col in columns}
    for i, rival, count in trade:
        if count <= 0 or rival == decisions[i]:
            raise ArithmeticError('invalid native comparison trade')
        for q, v in enumerate(reads[i]):
            balance[decisions[i], q, v] += count
            balance[rival, q, v] -= count
    if any(balance.values()):
        raise ArithmeticError('class/read/value histograms do not balance')
    return {'status': 'EMPTY', 'classes': classes, 'trade': trade}
