"""ledger/tau_ladder.py — the τ-ladder certificate assembler (GRAIN5_CALCULUS_S49 §1 + its
build rider).

Magnitude-grade claims on indefinite substrates are certified only ON A DECLARED LADDER of
retained-subspace floors — a claim banked at a single τ is uncertified by definition (the
indefinite-substrate through-line "ordinal survives, magnitude fails" made a positive form;
the [225] r_exact(τ) precedent: verdicts can flip WITH τ, so τ is a claim coordinate).

The FM.385/FM.387 objects, verbatim (rule 6): for symmetric `H = V diag(λ) Vᵀ`, sensitivity
row `g`, floor `τ`:  `I_τ = {i : λ_i > τ}`,  `f_τ(g) = Σ_{I_τ} (gᵀv_i)²/λ_i`,
`q_τ(g) = Σ_{i∉I_τ} (gᵀv_i)²` (the DISCARDED functional mass — the complement quantity), and
the FM.387 band `b_τ = √(2ε f_τ(g))` (exact on the retained subspace at a stationary point of
the quadratic surrogate; never a whole-space certificate — FM.387's own scope note).

The certificate 4-tuple (per the derivation page):
  1. the declared ladder (≥ 3 rungs spanning ≥ 2 decades — validated, ValueError otherwise);
  2. per-rung values on the retained quotient (f_τ, q_τ, b_τ, |I_τ|);
  3. the typed stability verdict over the caller's `verdict(b_τ) -> bool`:
     LADDER_STABLE / TAU_CROSSING(τ_a, τ_b) (located) / LADDER_VOID (an empty rung, typed);
  4. the grade: MAGNITUDE iff `q_τ(g) ≤ q_bar` at EVERY rung (the discarded mass declared
     negligible at the caller's named bar), else ORDINAL (the honest demotion, typed — never
     a silent pass).

Pure numpy on materializable symmetric operators; no model, no forward.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class TauRung:
    tau: float
    n_retained: int
    f_tau: float
    q_tau: float
    band: float
    verdict: bool | None

@dataclass(frozen=True)
class TauLadderCertificate:
    stability: str
    crossing: tuple | None
    grade: str
    q_bar: float
    rungs: tuple

def tau_ladder_certificate(H, g, epsilon, ladder, verdict, *, q_bar, symmetry_bar=1e-12):
    """Assemble the 4-tuple certificate. `verdict` is the caller's boolean claim on the
    per-rung band value b_τ (the committed reading); `q_bar` is the caller's NAMED
    discarded-mass bar (the grade rule). H must be symmetric within `symmetry_bar`
    (relative, max-entry convention — named here per napkin 10b)."""
    H = np.asarray(H, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64).ravel()
    ladder = [float(t) for t in ladder]
    if len(ladder) < 3:
        raise ValueError('the declared ladder needs >= 3 rungs')
    if sorted(ladder) != ladder or len(set(ladder)) != len(ladder):
        raise ValueError('the ladder must be strictly increasing')
    if ladder[0] <= 0.0:
        raise ValueError('rungs must be positive floors')
    if ladder[-1] / ladder[0] < 100.0:
        raise ValueError('the ladder must span >= 2 decades')
    scale = float(np.abs(H).max())
    asym = float(np.abs(H - H.T).max())
    if asym > symmetry_bar * max(scale, 1e-300):
        raise ValueError(f'H is not symmetric within the declared bar ({asym:.2e})')
    lam, V = np.linalg.eigh(0.5 * (H + H.T))
    proj = V.T @ g
    rungs = []
    verdicts = []
    for tau in ladder:
        keep = lam > tau
        n_ret = int(keep.sum())
        q_tau = float((proj[~keep] ** 2).sum())
        if n_ret == 0:
            rungs.append(TauRung(tau=tau, n_retained=0, f_tau=0.0, q_tau=q_tau, band=0.0, verdict=None))
            verdicts.append(None)
            continue
        f_tau = float((proj[keep] ** 2 / lam[keep]).sum())
        band = float(np.sqrt(2.0 * float(epsilon) * f_tau))
        v = bool(verdict(band))
        rungs.append(TauRung(tau=tau, n_retained=n_ret, f_tau=f_tau, q_tau=q_tau, band=band, verdict=v))
        verdicts.append(v)
    if any((v is None for v in verdicts)):
        stability, crossing = ('LADDER_VOID', None)
    else:
        flips = [(ladder[j], ladder[j + 1]) for j in range(len(verdicts) - 1) if verdicts[j] != verdicts[j + 1]]
        if flips:
            stability, crossing = ('TAU_CROSSING', flips[0])
        else:
            stability, crossing = ('LADDER_STABLE', None)
    grade = 'MAGNITUDE' if all((r.q_tau <= float(q_bar) for r in rungs)) else 'ORDINAL'
    return TauLadderCertificate(stability=stability, crossing=crossing, grade=grade, q_bar=float(q_bar), rungs=tuple(rungs))
