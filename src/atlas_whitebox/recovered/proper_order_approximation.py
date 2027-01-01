"""Optimal worst-corner approximation of a Boolean table by all proper-order terms."""
from dataclasses import dataclass
from fractions import Fraction
from atlas_whitebox.recovered.deciding import _mobius_inplace

@dataclass(frozen=True)
class ProperOrderFit:
    error: Fraction
    coefficients: tuple[Fraction, ...]

@dataclass(frozen=True)
class ContactFit:
    inflation: Fraction
    coefficients: tuple[Fraction, ...]

def fit_with_contacts(corners, widths) -> ContactFit | None:
    """Minimum nonnegative inflation, or None if even unlimited inflation leaves a hard conflict."""
    values = tuple(map(Fraction, corners))
    tolerances = tuple(map(Fraction, widths))
    size = len(values)
    if size == 0 or size & size - 1:
        raise ValueError('Supply exactly one value for each corner of a complete Boolean cube')
    if len(tolerances) != size or any((width < 0 for width in tolerances)):
        raise ValueError('Supply one nonnegative tolerance per corner')
    dimension = size.bit_length() - 1
    parity = [(-1) ** (dimension - mask.bit_count()) for mask in range(size)]
    top = sum((s * v for s, v in zip(parity, values, strict=True)))
    total = sum(tolerances)
    if not total and top:
        return None
    scale = top / total if total else Fraction(0)
    repaired = [v - s * w * scale for v, s, w in zip(values, parity, tolerances, strict=True)]
    coefficients = _mobius_inplace(repaired, dimension)
    return ContactFit(abs(scale), tuple(coefficients[:-1]))

def best_proper_fit(corners) -> ProperOrderFit:
    """Input index m is the bit mask of an original corner. Fractions preserve exact words."""
    values = tuple(corners)
    fitted = fit_with_contacts(values, (1 for _ in values))
    return ProperOrderFit(fitted.inflation, fitted.coefficients)
