"""ledger/krylov_complete.py — the Frobenius-residue Krylov completeness certificate
(GRAIN5_CALCULUS_S49 §2 + its build rider).

FM §60.21's boundary: finite Ritz residuals and seeded exhaustions do NOT prove global top-k
completeness or multiplicity, and the supplied-adjoint check cannot authorize symmetric
Lanczos on a nonsymmetric operator. This reader supplies the missing certificate on
MATERIALIZABLE substrates by one exact inequality:

    ρ_k² = ‖A‖_F² − Σ_{i≤k} λ_i²   ⟹   every unfound eigenvalue μ has |μ| ≤ ρ_k

(spectral theorem: the eigenvalue multiset's squared magnitudes sum to ‖A‖_F² exactly).
COMPLETENESS: ρ_k < |λ_k| − gap_tol ⟹ the found top-k BY MAGNITUDE is provably complete.
MULTIPLICITY: a cluster isolated by more than ρ_k has exact found multiplicity (an unfound
member would spend more than ρ_k² of the residue).

THE SYMMETRY CERTIFICATE IS CONSUMED FIRST (the §60.21 promotion refusal made structural):
kind = "EXACT_SYMMETRIC" (max|A−Aᵀ| == 0.0 — byte-identical halves) or "EPS_SYMMETRIC"
(≤ the declared relative bar, convention NAMED: max-entry, relative to max|A|) — anything
beyond the bar REFUSES (SymmetryRefusal), never silently symmetrizes.

The matrix-free half (a trace-estimator certificate) is a named OWED row, not this reader.
Pure numpy; no model, no forward.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

class SymmetryRefusal(ValueError):
    """The operator failed the symmetry certificate — symmetric-spectrum machinery refused."""

@dataclass(frozen=True)
class CompletenessCertificate:
    symmetry: str
    rho_k: float
    lam_k_abs: float
    complete: bool
    gap_tol: float
    frob_sq: float
    found_sq: float

@dataclass(frozen=True)
class MultiplicityCertificate:
    symmetry: str
    rho_k: float
    center: float
    half_width: float
    isolation: float
    n_found_in_cluster: int
    exact: bool

def _symmetry_certificate(A, symmetry_bar):
    A = np.asarray(A, dtype=np.float64)
    asym = float(np.abs(A - A.T).max())
    scale = float(np.abs(A).max())
    if asym == 0.0:
        return (A, 'EXACT_SYMMETRIC')
    if asym <= symmetry_bar * max(scale, 1e-300):
        return (A, 'EPS_SYMMETRIC')
    raise SymmetryRefusal(f'max|A - A^T| = {asym:.3e} exceeds the declared bar ({symmetry_bar:.1e} x max|A| = {symmetry_bar * scale:.3e}); a correct adjoint does not make an operator symmetric (FM §60.21)')

def frobenius_completeness(A, found_eigs, *, gap_tol, symmetry_bar=1e-12):
    """The top-k-by-magnitude completeness certificate for the residual-certified `found_eigs`
    on the symmetric materializable `A`. Independently fail-able: a hidden eigenvalue keeps
    ρ_k large and the certificate refuses (complete=False)."""
    A, sym = _symmetry_certificate(A, symmetry_bar)
    found = np.asarray(found_eigs, dtype=np.float64).ravel()
    if found.size == 0:
        raise ValueError('found_eigs must be nonempty')
    frob_sq = float((A * A).sum())
    found_sq = float((found ** 2).sum())
    rho_k = float(np.sqrt(max(frob_sq - found_sq, 0.0)))
    lam_k_abs = float(np.abs(found).min())
    complete = bool(rho_k < lam_k_abs - float(gap_tol))
    return CompletenessCertificate(symmetry=sym, rho_k=rho_k, lam_k_abs=lam_k_abs, complete=complete, gap_tol=float(gap_tol), frob_sq=frob_sq, found_sq=found_sq)

def cluster_multiplicity(A, found_eigs, *, center, half_width, symmetry_bar=1e-12):
    """The cluster-multiplicity certificate: with the cluster window [center−hw, center+hw]
    isolated by more than ρ_k (an unfound member of the window would need |μ| > ρ_k), the
    found in-window multiplicity is exact."""
    A, sym = _symmetry_certificate(A, symmetry_bar)
    found = np.asarray(found_eigs, dtype=np.float64).ravel()
    frob_sq = float((A * A).sum())
    rho_k = float(np.sqrt(max(frob_sq - float((found ** 2).sum()), 0.0)))
    lo = abs(float(center)) - float(half_width)
    isolation = lo - rho_k
    n_in = int(((found >= center - half_width) & (found <= center + half_width)).sum())
    return MultiplicityCertificate(symmetry=sym, rho_k=rho_k, center=float(center), half_width=float(half_width), isolation=float(isolation), n_found_in_cluster=n_in, exact=bool(isolation > 0.0))
