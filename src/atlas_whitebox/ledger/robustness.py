"""ledger/robustness.py — the margin-scaled robustness bar / certified preservation radius
(GRAIN5_CALCULUS_S49 §3 + its build rider; the §61.7 runbook line "scale robustness by margin"
made an object).

For a decision at margin `m = φ(0) > 0` (the winner-vs-runner-up crossing scalar,
FM.26/FM.112–FM.116) and a parameter direction δ̂, the certified margin motion along α·δ̂ is

    B(α) = α·g1 + (α²/2)·h2 + (α³/6)·k3        (α ≥ 0; g1, h2, k3 ≥ 0 magnitudes:
                                                |exact 1st|, |exact 2nd|, CERTIFIED 3rd sup)

with `k3` a genuine path-supremum majorant (the tower: `d3_majorant`/`r1_majorant` on the
ledger substrates; `finalnorm_crossing_bound.phi3_bound` on the zero-depth family; the (C1)
gelu suprema through a future C2 composition). THE BAR:

    r_rob = sup { α ≥ 0 : B(α) < m }           (the certified preservation radius)

— below r_rob the decision PROVABLY survives (FM.402 consumed at the margin coordinate with an
honest K; the object the refuted sampled-grid warranty pretended to be). B is strictly
increasing on α ≥ 0 (any coefficient positive), so r_rob is the unique positive root of
B(α) = m, found by monotone bisection to relative precision 1e-12 (deterministic; no np.roots
branch ambiguity). Where no certified k3 exists the record types `K_UNCERTIFIED` and carries
NO magnitude radius (an ordinal robustness ranking stays legitimate; the magnitude bar does
not). On indefinite substrates the coefficients are computed on the τ-ladder quotient and
r_rob inherits the ladder (`tau_ladder.py` composes).

Pure numpy/python arithmetic; no model, no forward.
"""
from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class PreservationRadius:
    kind: str
    margin: float
    g1: float
    h2: float
    k3: float | None
    r_rob: float | None

def _B(alpha, g1, h2, k3):
    return alpha * g1 + 0.5 * alpha * alpha * h2 + alpha ** 3 / 6.0 * k3

def preservation_radius(margin, g1, h2, k3):
    """The certified preservation radius record. `k3=None` types K_UNCERTIFIED (no magnitude
    radius). All magnitude inputs must be >= 0; margin must be > 0."""
    m = float(margin)
    if not m > 0.0:
        raise ValueError('margin must be > 0 (a crossed decision has no radius)')
    g1 = float(g1)
    h2 = float(h2)
    if g1 < 0.0 or h2 < 0.0:
        raise ValueError('g1/h2 are magnitudes (>= 0)')
    if k3 is None:
        return PreservationRadius(kind='K_UNCERTIFIED', margin=m, g1=g1, h2=h2, k3=None, r_rob=None)
    k3 = float(k3)
    if k3 < 0.0:
        raise ValueError('k3 is a magnitude (>= 0)')
    if g1 == 0.0 and h2 == 0.0 and (k3 == 0.0):
        return PreservationRadius(kind='CERTIFIED', margin=m, g1=g1, h2=h2, k3=k3, r_rob=float('inf'))
    hi = 1.0
    while _B(hi, g1, h2, k3) < m:
        hi *= 2.0
    lo = 0.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _B(mid, g1, h2, k3) < m:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-12 * max(hi, 1.0):
            break
    return PreservationRadius(kind='CERTIFIED', margin=m, g1=g1, h2=h2, k3=k3, r_rob=0.5 * (lo + hi))

def robustness_ratio(alpha, margin, g1, h2, k3):
    """B(α)/m — the dimensionless margin-scaled robustness ratio at a proposed step α ≥ 0
    (< 1 ⟺ the decision provably survives the step)."""
    m = float(margin)
    if not m > 0.0:
        raise ValueError('margin must be > 0')
    return _B(float(alpha), float(g1), float(h2), float(k3)) / m
