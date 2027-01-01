"""Four-run, gauge-invariant edge accounts for a finite positive softmax support."""
from dataclasses import dataclass
from fractions import Fraction
from math import exp, fsum, isfinite, log, log1p

def relative_row(values):
    """Center the supplied real representatives exactly before binary64 evaluation."""
    values = tuple((Fraction(v) for v in values))
    if not values:
        raise ValueError('a softmax row requires at least one allowed key')
    anchor = max(values)
    return tuple((x - anchor for x in values))

def probabilities(row):
    weights = tuple((exp(float(z)) for z in row))
    total = fsum(weights)
    mass = tuple((w / total for w in weights))
    if not all((p > 0 for p in mass)):
        raise ValueError('binary64 cannot represent a positive probability on this support')
    return mass

def log_mean(a, b):
    """Positive logarithmic mean, with stable evaluation near coincident endpoints."""
    if not (isfinite(a) and isfinite(b) and (a > 0) and (b > 0)):
        raise ValueError('the logarithmic mean requires positive finite endpoints')
    if a == b:
        return a
    lo, hi = sorted((a, b))
    gap = hi - lo
    log_gap = -log1p(-gap / hi) if lo > hi / 2 else log(hi) - log(lo)
    return gap / log_gap

@dataclass(frozen=True)
class Edge:
    i: int
    j: int
    drive0: float
    drive1: float
    conductance0: float
    conductance1: float
    transported: float
    generated: float

@dataclass(frozen=True)
class Account:
    probabilities: tuple
    scores: tuple
    interaction: float
    edges: tuple
    residual: float

def audit(rows, read):
    """Resolve the mixed change of a fixed read of four native softmax rows.

    The four observations are baseline and changed task in each of two contexts.
    Pass only the same unmasked keys in all runs. Rational row shifts are removed
    exactly, including when the original binary64 values are lifted to Fractions.
    Exponentials and positive logarithmic means are evaluated in binary64.
    """
    z = tuple((relative_row(row) for row in rows))
    r = tuple((float(v) for v in read))
    if len(z) != 4 or not all((len(row) == len(r) for row in z)):
        raise ValueError('supply four rows with one shared key support and a matching read')
    if not all((isfinite(v) for v in r)):
        raise ValueError('the declared read must be finite')
    p = tuple((probabilities(row) for row in z))
    m0 = tuple(map(log_mean, p[0], p[1]))
    m1 = tuple(map(log_mean, p[2], p[3]))
    s0, s1 = (fsum(m0), fsum(m1))
    edges = []
    for i in range(len(r)):
        for j in range(i + 1, len(r)):
            g0 = z[1][i] - z[1][j] - (z[0][i] - z[0][j])
            g1 = z[3][i] - z[3][j] - (z[2][i] - z[2][j])
            a = m0[i] * (m0[j] / s0)
            b = m1[i] * (m1[j] / s1)
            if not (a > 0 and b > 0):
                raise ValueError('binary64 cannot represent this positive edge conductance')
            if g0 == 0:
                a = b if g1 else 0.0
            if g1 == 0:
                b = a
            weight = r[i] - r[j]
            transported = weight * ((a + b) / 2) * float(g1 - g0)
            generated = weight * (b - a) * float((g1 + g0) / 2)
            if not (isfinite(transported) and isfinite(generated)):
                raise ValueError('binary64 cannot represent the weighted edge terms')
            edges.append(Edge(i, j, float(g0), float(g1), a, b, transported, generated))
    scores = tuple((fsum((a * b for a, b in zip(row, r))) for row in p))
    interaction = scores[3] - scores[2] - (scores[1] - scores[0])
    residual = interaction - fsum((value for e in edges for value in (e.transported, e.generated)))
    return Account(p, scores, interaction, tuple(edges), residual)
