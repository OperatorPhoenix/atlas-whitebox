"""ledger/matrixfree.py — the matrix-free half of the Krylov completeness certificate
(WALL_AUDIT_S50 §3 + MATRIXFREE_TRACE_CERT_S50 + the wall-audit build rider).

SYMMETRY-BY-PROVENANCE (the felled wall): an operator DECLARED as the Hessian-vector
product of a C² scalar program is symmetric AS A MATHEMATICAL OPERATOR by Schwarz's
theorem — the certificate is the provenance record (program identity + the CHECKED C²
domain condition), with the fp-realization panel DEMOTED to a consistency check whose only
job is catching a LYING provenance (a claimed-HVP matvec that is not one). Operators
presented WITHOUT provenance refuse (FM §60.21's promotion refusal, rescoped exactly
there — it was right, its scope was too wide).

THE TRACE TIERS (MATRIXFREE_TRACE_CERT_S50):
  EXACT SWEEP    ‖A‖_F² = Σ_j ‖A e_j‖²  — n matvecs, exact arithmetic, the ONLY route to
                 the unqualified completeness certificate.
  ANYTIME REFUSAL  partial column sums L_S ≤ ‖A‖_F² are monotone lower bounds, so the
                 completeness claim REFUSES at the FIRST prefix where
                 L_S − Σλ_i² ≥ (max(|λ_k| − gap_tol, 0))² — cheap to fail, exact to pass.
  PROBABILISTIC  the Hutchinson estimator E‖Az‖² = tr(A²) on Rademacher probes — TYPED,
                 never promoted (napkin 20e: a probabilistic bound is not a proved bound
                 for THIS instance); feeding it where an exact certificate is required
                 raises PromotionRefusal.

The ρ_k inequality itself is krylov_complete's (the materializable half); this module
supplies the same certificate on matvec oracles. Pure numpy; no model, no forward.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Optional
import numpy as np
from .krylov_complete import SymmetryRefusal

class PromotionRefusal(TypeError):
    """A PROBABILISTIC trace record was offered where an EXACT certificate is required."""

@dataclass(frozen=True)
class HVPProvenance:
    """The symmetry-by-provenance record: WHAT scalar program this operator differentiates,
    and the checked C² domain condition (e.g. erf-GELU real-analytic; LN smooth on the
    declared sigma > 0 domain). `c2_domain_checked` is asserted by the DECLARER; a False
    value refuses — the check is a claim someone signs, never a default."""
    program_id: str
    c2_domain_checked: bool
    domain_note: str = ''

@dataclass(frozen=True)
class TraceCertificate:
    kind: str
    value: float
    n: int
    columns_swept: int
    probes: int = 0
    seed: Optional[int] = None

@dataclass(frozen=True)
class MatrixFreeCompleteness:
    symmetry: str
    verdict: str
    rho_k: float
    lam_k_abs: float
    gap_tol: float
    frob_sq: Optional[float]
    found_sq: float
    columns_swept: int
    n: int

def certify_symmetry_by_provenance(matvec: Callable, n: int, provenance: Optional[HVPProvenance], *, panel_probes: int=4, panel_bar: float=1e-08, seed: int=0) -> str:
    """The Schwarz certificate. Refuses (SymmetryRefusal) on: no provenance, an unchecked
    domain condition, or a realized panel inconsistent with the claim (the lying-provenance
    catch). The panel is a CONSISTENCY check on the fp realization, not the certificate."""
    if provenance is None:
        raise SymmetryRefusal("no provenance: a black-box matvec cannot be certified symmetric (FM §60.21's refusal, rescoped to provenance-free operators — supply an HVPProvenance for a declared C² scalar program, or materialize)")
    if not provenance.c2_domain_checked:
        raise SymmetryRefusal(f"provenance '{provenance.program_id}' does not assert the C² domain condition; Schwarz needs continuous second derivatives on the declared domain")
    rng = np.random.default_rng(seed)
    worst = 0.0
    scale = 0.0
    for _ in range(int(panel_probes)):
        v = rng.normal(0.0, 1.0, n)
        w = rng.normal(0.0, 1.0, n)
        av = np.asarray(matvec(v), dtype=np.float64)
        aw = np.asarray(matvec(w), dtype=np.float64)
        if av.shape != (n,) or aw.shape != (n,):
            raise ValueError(f'matvec output shape {av.shape} != declared ({n},)')
        lhs = float(av @ w)
        rhs = float(v @ aw)
        worst = max(worst, abs(lhs - rhs))
        scale = max(scale, abs(lhs), abs(rhs), 1e-300)
    if worst > panel_bar * scale:
        raise SymmetryRefusal(f"provenance '{provenance.program_id}' is INCONSISTENT with the realized operator: panel |<Av,w>-<v,Aw>| = {worst:.3e} exceeds {panel_bar:.1e} x scale {scale:.3e} — a lying provenance, refused")
    return 'EXACT_SYMMETRIC_BY_PROVENANCE'

def frobenius_exact_sweep(matvec: Callable, n: int) -> TraceCertificate:
    """The exact tier: n matvecs against the standard basis; exact arithmetic."""
    total = 0.0
    for j in range(int(n)):
        e = np.zeros(n)
        e[j] = 1.0
        col = np.asarray(matvec(e), dtype=np.float64)
        if col.shape != (n,):
            raise ValueError(f'matvec output shape {col.shape} != declared ({n},)')
        total += float(col @ col)
    return TraceCertificate(kind='EXACT_SWEEP', value=total, n=int(n), columns_swept=int(n))

def hutchinson_typed(matvec: Callable, n: int, *, probes: int, seed: int) -> TraceCertificate:
    """The stochastic tier, TYPED: an unbiased tr(A²) estimate on Rademacher probes.
    Deterministic given the seed; NEVER promotable (PromotionRefusal downstream)."""
    rng = np.random.default_rng(seed)
    acc = 0.0
    for _ in range(int(probes)):
        z = rng.choice(np.array([-1.0, 1.0]), size=n)
        az = np.asarray(matvec(z), dtype=np.float64)
        if az.shape != (n,):
            raise ValueError(f'matvec output shape {az.shape} != declared ({n},)')
        acc += float(az @ az)
    return TraceCertificate(kind='PROBABILISTIC', value=acc / max(int(probes), 1), n=int(n), columns_swept=0, probes=int(probes), seed=int(seed))

def anytime_completeness(matvec: Callable, n: int, found_eigs, *, gap_tol: float, provenance: Optional[HVPProvenance], trace: Optional[TraceCertificate]=None, panel_bar: float=1e-08, seed: int=0) -> MatrixFreeCompleteness:
    """The matrix-free completeness certificate. Symmetry-by-provenance is consumed FIRST.
    With `trace=None`, sweeps columns with the anytime refusal live (returns
    REFUSED_INCOMPLETE_AT_PREFIX the moment a partial lower bound settles the verdict);
    a supplied trace must be an EXACT_SWEEP certificate — a PROBABILISTIC record raises
    PromotionRefusal (the promotion poison; use `probabilistic_completeness`)."""
    sym = certify_symmetry_by_provenance(matvec, n, provenance, panel_bar=panel_bar, seed=seed)
    found = np.asarray(found_eigs, dtype=np.float64).ravel()
    if found.size == 0:
        raise ValueError('found_eigs must be nonempty')
    found_sq = float((found ** 2).sum())
    lam_k_abs = float(np.abs(found).min())
    refusal_floor = max(lam_k_abs - float(gap_tol), 0.0) ** 2
    if trace is not None:
        if trace.kind != 'EXACT_SWEEP':
            raise PromotionRefusal(f'a {trace.kind} trace record cannot enter the exact completeness certificate (napkin 20e: sampled/stochastic is disclosure, never the bound) — use probabilistic_completeness for the typed verdict')
        frob_sq = float(trace.value)
        swept = int(trace.columns_swept)
    else:
        acc = 0.0
        for j in range(int(n)):
            e = np.zeros(n)
            e[j] = 1.0
            col = np.asarray(matvec(e), dtype=np.float64)
            if col.shape != (n,):
                raise ValueError(f'matvec output shape {col.shape} != declared ({n},)')
            acc += float(col @ col)
            if acc - found_sq >= refusal_floor and j + 1 < int(n):
                return MatrixFreeCompleteness(symmetry=sym, verdict='REFUSED_INCOMPLETE_AT_PREFIX', rho_k=float(np.sqrt(max(acc - found_sq, 0.0))), lam_k_abs=lam_k_abs, gap_tol=float(gap_tol), frob_sq=None, found_sq=found_sq, columns_swept=j + 1, n=int(n))
        frob_sq = acc
        swept = int(n)
    rho_k = float(np.sqrt(max(frob_sq - found_sq, 0.0)))
    complete = bool(rho_k < lam_k_abs - float(gap_tol))
    return MatrixFreeCompleteness(symmetry=sym, verdict='COMPLETE' if complete else 'NOT_COMPLETE', rho_k=rho_k, lam_k_abs=lam_k_abs, gap_tol=float(gap_tol), frob_sq=frob_sq, found_sq=found_sq, columns_swept=swept, n=int(n))

def probabilistic_completeness(matvec: Callable, n: int, found_eigs, *, gap_tol: float, provenance: Optional[HVPProvenance], probes: int, seed: int, panel_bar: float=1e-08) -> dict:
    """The typed stochastic verdict — a DICT whose 'verdict' values carry the
    PROBABILISTIC_ prefix and whose record carries (probes, seed); structurally incapable
    of impersonating MatrixFreeCompleteness (different type, different vocabulary)."""
    sym = certify_symmetry_by_provenance(matvec, n, provenance, panel_bar=panel_bar, seed=seed)
    tr = hutchinson_typed(matvec, n, probes=probes, seed=seed)
    found = np.asarray(found_eigs, dtype=np.float64).ravel()
    found_sq = float((found ** 2).sum())
    lam_k_abs = float(np.abs(found).min())
    rho_est = float(np.sqrt(max(tr.value - found_sq, 0.0)))
    verdict = 'PROBABILISTIC_COMPLETE' if rho_est < lam_k_abs - float(gap_tol) else 'PROBABILISTIC_NOT_COMPLETE'
    return {'symmetry': sym, 'verdict': verdict, 'rho_k_estimate': rho_est, 'lam_k_abs': lam_k_abs, 'gap_tol': float(gap_tol), 'trace': tr, 'promotable': False}
