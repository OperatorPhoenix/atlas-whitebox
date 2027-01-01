"""Exact upper and lower certificates for the error of a finite linear predictor."""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, product
_rref = _wb_from_optional_one('atlas_whitebox.atlas.linear_packets', '_rref', extra='optional')

@dataclass(frozen=True)
class AffineCertificate:
    coefficients: tuple[Fraction, ...]
    signed_corner_weights: tuple[Fraction, ...]
    error: Fraction

def verifies(design, values, certificate):
    """Check a supplied certificate independently of its construction."""
    a, w, e = (certificate.coefficients, certificate.signed_corner_weights, certificate.error)
    if not design or len(design) != len(values) or len(w) != len(values) or any((len(row) != len(a) for row in design)):
        return False
    if sum(map(abs, w)) != 1 or sum((x * y for x, y in zip(w, values, strict=True))) != e:
        return False
    if any((sum((wi * row[j] for wi, row in zip(w, design, strict=True))) != 0 for j in range(len(a)))):
        return False
    return all((abs(y - sum((c * x for c, x in zip(a, row, strict=True)))) <= e for row, y in zip(design, values, strict=True)))

def three_switch_affine_fit(values):
    """Exact certificate for the eight masks, with slopes in least significant bit first order."""
    values = tuple(map(Fraction, values))
    if len(values) != 8:
        raise ValueError('Supply the eight scalar corner values in mask order')
    design = [(1, *(int(mask >> j & 1) for j in range(3))) for mask in range(8)]
    for active in combinations(range(8), 5):
        for signs in product((-1, 1), repeat=5):
            matrix = [list(map(Fraction, (*design[m], sign, *(int(i == j) for j in range(5))))) for i, (m, sign) in enumerate(zip(active, signs, strict=True))]
            reduced, pivots = _rref(matrix, 5)
            if len(pivots) != 5:
                continue
            inverse = [r[5:] for r in reduced]
            weights = [Fraction(0)] * 8
            for m, w in zip(active, inverse[-1], strict=True):
                weights[m] = w
            if sum(map(abs, weights)) != 1:
                continue
            params = [sum((k * values[m] for k, m in zip(r, active, strict=True))) for r in inverse]
            certificate = AffineCertificate(tuple(params[:-1]), tuple(weights), params[-1])
            if verifies(design, values, certificate):
                return certificate
    raise ArithmeticError('No verifiable finite-cube primal/dual certificate was found')
