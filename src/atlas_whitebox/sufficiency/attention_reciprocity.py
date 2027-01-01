"""Convention-independent shared conductance tests for two finite attention responses."""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from fractions import Fraction as Q
from itertools import combinations
affine = _wb_from_optional_one('atlas_whitebox.geometry', 'exact_affine_feasibility', extra='optional')
from ..recovered.enclosures import softmax_row_enclosure
from .softmax_edge_sources import relative_row

def probability_change_boxes(rows, *, bits=80, extra=Q(0)):
    """Rigorous real-softmax bounds conditional on the supplied stored score words."""
    z = tuple((relative_row(row) for row in rows))
    extra = affine.number(extra)
    if len(z) != 4 or any((len(t) != len(z[0]) for t in z)) or extra < 0:
        raise ValueError('four equal nonempty score rows and a nonnegative error allowance are required')

    def change(a, b):
        d = tuple((y - x for x, y in zip(a, b)))
        if a == b:
            return (d, tuple(((-extra, extra) for _ in a)))
        pa, pb = (softmax_row_enclosure(v, v, bits=bits) for v in (a, b))
        if not (pa.holds and pb.holds):
            raise ArithmeticError('the repository softmax enclosures failed their predicates')
        return (d, tuple(((pb.emitted[f'lo[{i}]'] - pa.emitted[f'hi[{i}]'] - extra, pb.emitted[f'hi[{i}]'] - pa.emitted[f'lo[{i}]'] + extra) for i in range(len(a)))))
    return (change(z[0], z[1]), change(z[2], z[3]))

def _nonnegative_rows(drives, boxes, pairs):
    result = []
    for j in range(len(pairs)):
        result.append(dict(coefficients=[int(i == j) for i in range(len(pairs))], bias=0, strict=False, origin=f'edge nonnegativity {pairs[j]}'))
    for k, (d, intervals) in enumerate(zip(drives, boxes)):
        for i, (low, high) in enumerate(intervals):
            a = [(int(i == u) - int(i == v)) * (d[u] - d[v]) for u, v in pairs]
            result.append(dict(coefficients=a, bias=-low, strict=False, origin=f'context {k} key {i} lower'))
            result.append(dict(coefficients=[-x for x in a], bias=high, strict=False, origin=f'context {k} key {i} upper'))
    return result

def audit_shared(drive0, box0, drive1, box1, *, row_budget=20000, pair_budget=200000):
    """Return a certified shared fit, separating read, or solver budget refusal.

    The potential drives are exact rational representatives. Probability-change
    intervals are closed and may incorporate independent measurement errors.
    """
    drives = tuple((tuple(map(affine.number, d)) for d in (drive0, drive1)))
    boxes = tuple((tuple(((affine.number(lo), affine.number(hi)) for lo, hi in box)) for box in (box0, box1)))
    n = len(drives[0])
    if not n or len(drives[1]) != n or any((len(x) != n for x in boxes)) or any((lo > hi for box in boxes for lo, hi in box)):
        raise ValueError('two nonempty equal-width drives and ordered probability-change bands are required')

    def center(values):
        mean = sum(values) / n
        return tuple((x - mean for x in values))
    d, e = map(center, drives)
    pairs = list(combinations(range(n), 2))
    r = tuple((-x for x in e)) + d
    h = boxes[0] + boxes[1]
    lo = sum((min(t * a, t * b) for t, (a, b) in zip(r, h)))
    hi = sum((max(t * a, t * b) for t, (a, b) in zip(r, h)))
    lower = max(Q(0), lo, -hi)
    scale = sum((abs((d[u] - d[v]) * (e[u] - e[v])) for u, v in pairs))
    base = dict(reciprocity_lower=str(lo), reciprocity_upper=str(hi), maximum_change_lower_bound=str(lower / scale) if scale else None, drive_product_sum=str(scale))
    if lower > 0:
        witness = r if lo > 0 else tuple((-v for v in r))
        for u, v in pairs:
            balance = (witness[u] - witness[v]) * (d[u] - d[v]) + (witness[n + u] - witness[n + v]) * (e[u] - e[v])
            if balance:
                raise ArithmeticError('reciprocity read failed edge annihilation')
        if sum((min(t * a, t * b) for t, (a, b) in zip(witness, h))) != lower:
            raise ArithmeticError('reciprocity witness failed its error charge')
        return dict(base, status='INCOMPATIBLE', method='reciprocity', witness=list(map(str, witness)))
    if all((a <= 0 <= b for a, b in h)):
        return dict(base, status='COMPATIBLE', method='zero common conductance', witness=['0'] * len(pairs))
    if not pairs:
        return dict(base, status='INCOMPATIBLE', method='single key has zero divergence', offending_coordinate=next((i for i, (a, b) in enumerate(h) if not a <= 0 <= b)))
    rows = _nonnegative_rows((d, e), boxes, pairs)
    result = affine.certify(rows, len(pairs), row_budget=row_budget, pair_budget=pair_budget)
    affine.verify(rows, len(pairs), result)
    statuses = {'FEASIBLE': 'COMPATIBLE', 'EMPTY': 'INCOMPATIBLE', 'UNRESOLVED': 'UNRESOLVED'}
    return dict(base, status=statuses[result['status']], method='exact affine alternative', certificate=result)
