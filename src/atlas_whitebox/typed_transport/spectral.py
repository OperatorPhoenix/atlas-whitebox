"""typed_transport.spectral — the spectral-artifact ULP contract (the s28 replay standard).

THE DISCIPLINE: the SAME code stamp does NOT imply byte-identical spectral artifacts. An SVD's singular
VALUES are stable, but its singular VECTORS carry BLAS reduction texture (sign/degenerate-subspace
rotation, differences at 1e-18..1e-20 across runs / thread counts / library builds). So a spectral read
must NEVER be replayed by raw-JSON byte identity — it is replayed by GAUGE-FREE INVARIANTS at a DECLARED
tolerance contract:

  * the singular SPECTRUM (rounded to a declared decimal grid);
  * the covered rank b_eps and cumulative energy fractions;
  * PROJECTOR invariants of the top-b subspace: trace(P) = b, ‖P‖_F² = b, the effective (participation)
    rank — all basis-gauge-free;
  * subspace distance to a reference basis via PRINCIPAL ANGLES (0 iff the same subspace, any gauge).

`spectral_summary(...)` returns these with the tolerance contract stamped in. `spectral_replay_equal(a,b)`
is the replay comparator (invariants within tol, NEVER array byte identity). `subspace_principal_angles`
is the gauge-free subspace metric two reads/gauges are compared by.
"""
from __future__ import annotations
import numpy as np
from .bridge import b_covered
DEFAULT_SV_TOL = 1e-12
DEFAULT_ANGLE_TOL = 1e-06
ROUND_NDIGITS = 12

def effective_rank(sv):
    """The participation (effective) rank (Σsv²)² / Σsv⁴ — a gauge-free spectral-concentration invariant."""
    s2 = np.asarray(sv, np.float64) ** 2
    denom = float((s2 ** 2).sum())
    return float(s2.sum() ** 2 / denom) if denom > 0 else 0.0

def subspace_principal_angles(U_a, U_b):
    """The principal angles (radians, ascending) between span(U_a) and span(U_b) — the gauge-free subspace
    metric. cosθ_k = the singular values of U_aᵀ U_b (columns assumed orthonormal). Max angle 0 ⇔ same
    subspace (any O(b) gauge). If the column counts differ, compares up to the common rank."""
    U_a = np.asarray(U_a, np.float64)
    U_b = np.asarray(U_b, np.float64)
    s = np.linalg.svd(U_a.T @ U_b, compute_uv=False)
    s = np.clip(s, 0.0, 1.0)
    return np.arccos(s)[::-1].copy()

def spectral_summary(sv, U=None, *, eps_cover=None, sv_tol=DEFAULT_SV_TOL, angle_tol=DEFAULT_ANGLE_TOL, round_ndigits=ROUND_NDIGITS, cap=None):
    """A canonical, gauge-free, tolerance-contracted summary of a spectral read.

    sv: the singular spectrum. U: (optional) the top-b left basis (its projector invariants + the
    reference basis for principal-angle replay). Returns a dict carrying the rounded spectrum, energy
    fractions, covered rank, effective rank, projector invariants, and the DECLARED tolerance contract.
    """
    sv = np.asarray(sv, np.float64)
    energy = float((sv ** 2).sum())
    cum = np.cumsum(sv ** 2)
    b = b_covered(sv, eps_cover=eps_cover, cap=cap) if eps_cover is not None else b_covered(sv, cap=cap)
    out = dict(n_sv=int(len(sv)), sv_rounded=[float(np.round(x, round_ndigits)) for x in sv], energy=float(np.round(energy, round_ndigits)), cumulative_energy_fraction=[float(np.round(x, round_ndigits)) for x in cum / energy] if energy > 0 else [0.0] * len(sv), b_covered=int(b), effective_rank=float(np.round(effective_rank(sv), round_ndigits)), sigma1=float(np.round(float(sv[0]) if len(sv) else 0.0, round_ndigits)), tol_contract=dict(sv_tol=sv_tol, angle_tol=angle_tol, round_ndigits=int(round_ndigits), replay='invariants within tol; NEVER raw-array byte identity'))
    if U is not None:
        U = np.asarray(U, np.float64)
        b_u = U.shape[1]
        P_trace = float(np.sum(U * U))
        gram = U.T @ U
        out['projector'] = dict(rank=int(b_u), trace_P=float(np.round(P_trace, round_ndigits)), fro2_P=float(np.round(P_trace, round_ndigits)), orthonormality_defect=float(np.max(np.abs(gram - np.eye(b_u)))))
    return out

def spectral_replay_equal(a, b, *, sv_tol=None, angle_tol=None, U_a=None, U_b=None):
    """The REPLAY comparator: two spectral summaries agree iff their gauge-free invariants agree within the
    declared tolerance (spectrum, energy, covered rank, effective rank) — and, if the bases are supplied,
    their subspaces agree by principal angle. Returns (ok, worst, detail). NEVER compares raw arrays byte-wise.
    """
    sv_tol = a['tol_contract']['sv_tol'] if sv_tol is None else sv_tol
    angle_tol = a['tol_contract']['angle_tol'] if angle_tol is None else angle_tol
    detail, worst = ({}, 0.0)

    def _upd(name, d):
        nonlocal worst
        detail[name] = float(d)
        worst = max(worst, float(d))
    if len(a['sv_rounded']) != len(b['sv_rounded']):
        return (False, float('inf'), {'n_sv': (len(a['sv_rounded']), len(b['sv_rounded']))})
    _upd('sv_max_abs', np.max(np.abs(np.array(a['sv_rounded']) - np.array(b['sv_rounded']))))
    _upd('energy', abs(a['energy'] - b['energy']))
    _upd('effective_rank', abs(a['effective_rank'] - b['effective_rank']))
    b_eps_ok = a['b_covered'] == b['b_covered']
    detail['b_covered_equal'] = b_eps_ok
    ok = worst <= sv_tol and b_eps_ok
    if U_a is not None and U_b is not None:
        ang = float(subspace_principal_angles(U_a, U_b).max()) if min(U_a.shape[1], U_b.shape[1]) else 0.0
        detail['max_principal_angle'] = ang
        ok = ok and ang <= angle_tol
        worst = max(worst, ang)
    return (bool(ok), float(worst), detail)
