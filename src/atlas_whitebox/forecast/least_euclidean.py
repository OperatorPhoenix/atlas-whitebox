"""forecast/least_euclidean.py -- THE LEAST EUCLIDEAN POINT OF A RATIONAL INEQUALITY SYSTEM, BY ITS GRAM ALONE (A19, lane
ROW12, 2026-11-19; row 1c of relic/docs/working/edit-calculus-a17/DERIVATION_PLAN_V4.md section 2, V3's A1.4).

WHAT IT COMPUTES. For rows r_k (never formed here) given only through their Gram G_kl = <r_k, r_l> and thresholds h_k, the
least ||u||^2 over {u : <r_k, u> >= h_k for every k}: a float nomination of the active set, an EXACT active-set (KKT)
certificate in Fractions, and a repair of the active set within a declared work limit. The minimiser is
u* = sum_k lam_k r_k with lam >= 0, lam = 0 off the active set I, G_II lam_I = h_I, every margin (G lam)_k - h_k >= 0, and
||u*||^2 = lam^T G lam = sum_{k in I} lam_k h_k. Lines (V2 A1.4): for any feasible u, ||u||^2 - ||u*||^2 =
||u - u*||^2 + 2 sum_k lam_k (<r_k, u> - h_k) >= 0. The caller forms u* = sum lam_k r_k once, at the end.

CROSSINGS FROM CODEX'S LINE (the kit's clause 6), each copied, the originals untouched:
  (1) `relic/docs/working/primary-recovery/derive_output_geometry.py` `certify(rows, thresholds)` (Codex, git 1cb106e7d1,
      2026-10-27; sha256 30bc91f3...ccf1f at this copy): its LOOP BODY for one subset is `certify_on_subset` below, with
      four changes and no other: (a) the Gram is supplied instead of formed from row vectors (`dot(rows[i], rows[k])` ->
      `gram[i][k]`; u is not formed, margins are (G lam)_k - h_k and ||u||^2 is lam^T G_II lam); (b) its `assert
      sum(u)==0` is DROPPED (its source's centring premise: its rows were centred LayerNorm differences; ours are not,
      V3 section 0 item 1, REPLAN19's check C); (c) its two identity asserts (complementary slackness on the subset, the
      value identity) are explicit raises, so that `python -O` keeps them; (d) a subset it would skip returns a typed
      reason (singular, negative multiplier, violated margin) so the repair can act. The subset ENUMERATION
      (itertools.combinations over every subset) is not copied: the subset comes from the nomination.
  (2) `relic/prototype/mathematical_atlas_navigator/continuation_moving_bundle.py` `inequality_step(a, b)` (Codex, git
      828d38bae9, 2026-09-30; sha256 2b9c6d80...53c2 at this copy): copied BYTE FOR BYTE in its body (gate cell L0 compares
      the two ASTs), with `require` (its import from `chess_system_inputs`) defined here as a ValueError raise. It reads
      its rows only through gram = a @ a.T and returns dual @ a, so it is handed a float FACTOR F of G (F F^T = G).
The exact solve is `atlas.linear_packets.LinearSystem` (the owner Codex's certify itself calls).

WHAT IS NEW HERE (assembly, V3 A1.4 (1) and (3)): the float factor and the tight-row nomination; the repair when the
nominated set does not certify (violated rows join, multipliers that reach zero leave), run in the order of the dual
active-set method of Goldfarb and Idnani (1983) on the Gram, exact, so that it terminates (each full step raises the
value) and its active set stays independent (no singular G_II reaches the lifted body), bounded by `max_steps`;
`verify_least`, the exact replay of a returned certificate. The certificate is always the lifted body's.
A failed or exhausted search is UNRESOLVED and never a claim that no least point exists (the repair loop's rule,
relic/core/proofs/repair-loop.md line 40). Infeasibility is not decided here: the affine owner decides it
(forecast/decision_contract.py, 1b). Gate: --decision-contract-check (cells L0 and R1 to R5).
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from fractions import Fraction as Q
import numpy as np
LinearSystem = _wb_from_optional_one('atlas_whitebox.atlas.linear_packets', 'LinearSystem', extra='optional')
LAW = 'least-euclidean-by-gram/v1'

class LeastEuclideanRefusal(ValueError):
    """A malformed system (shape, a non-rational entry, an asymmetric Gram)."""

def require(cond, msg):
    """The navigator's `chess_system_inputs.require`, as a raise."""
    if not cond:
        raise ValueError(msg)

def inequality_step(a, b):
    """Minimum-norm local half-space projection by dual coordinate descent."""
    gram = a @ a.T
    diag = np.diag(gram)
    require(np.all(diag > 1e-24), 'Degenerate local constraint')
    dual = np.zeros(len(b))
    product = np.zeros(len(b))
    for sweep in range(2000):
        change = 0.0
        for i in range(len(b)):
            value = max(0.0, dual[i] + (b[i] - product[i]) / diag[i])
            delta = value - dual[i]
            if delta:
                product += gram[:, i] * delta
                dual[i] = value
                change = max(change, abs(delta) * np.sqrt(diag[i]))
        if change < 1e-09:
            break
    return (dual @ a, {'sweeps': sweep + 1, 'linear_violation': float(max(0.0, np.max(b - product)))})

def _admit(gram, thresholds):
    K = len(thresholds)
    if not (isinstance(gram, (list, tuple)) and len(gram) == K and all((len(r) == K for r in gram))):
        raise LeastEuclideanRefusal('a K x K Gram for K thresholds is required')
    G = [[Q(x) for x in r] for r in gram]
    h = [Q(x) for x in thresholds]
    for i in range(K):
        for j in range(i + 1, K):
            if G[i][j] != G[j][i]:
                raise LeastEuclideanRefusal('the Gram must be symmetric')
        if G[i][i] < 0:
            raise LeastEuclideanRefusal('a Gram has a nonnegative diagonal')
    return (G, h)

def certify_on_subset(gram, thresholds, subset):
    """Codex's `derive_output_geometry.certify` loop body on ONE subset, with the Gram supplied (see the header).
    Returns {"ok": True, "active", "multipliers" (on the subset), "squared_norm", "margins"} or {"ok": False, "reason",
    ...}: "singular" (the owner's `continue` on a singular or inconsistent subset), "negative" (with the negative
    indices), "violated" (with the violated indices)."""
    G, h = (gram, thresholds)
    subset = tuple(subset)
    size = len(subset)
    if not subset:
        coefficients = []
    else:
        system = LinearSystem(size)
        for local, i in enumerate(subset):
            system.add_row({j: G[i][k] for j, k in enumerate(subset)}, h[i])
        solution = system.solve()
        if not solution.solvable or solution.kernel_basis:
            return {'ok': False, 'reason': 'singular', 'subset': subset}
        coefficients = list(solution.particular)
        if min(coefficients) < 0:
            return {'ok': False, 'reason': 'negative', 'subset': subset, 'negative': [k for a, k in zip(coefficients, subset) if a < 0]}
    margins = [sum((a * G[row][k] for a, k in zip(coefficients, subset)), Q(0)) - h[row] for row in range(len(h))]
    if min(margins) < 0:
        return {'ok': False, 'reason': 'violated', 'subset': subset, 'violated': [k for k, m in enumerate(margins) if m < 0], 'multipliers': coefficients}
    if not all((margins[k] == 0 for k in subset)):
        raise ArithmeticError('complementary slackness failed on the active subset')
    sq = sum((coefficients[a] * coefficients[b] * G[i][k] for a, i in enumerate(subset) for b, k in enumerate(subset)), Q(0))
    if sq != sum((a * h[k] for a, k in zip(coefficients, subset)), Q(0)):
        raise ArithmeticError('the value identity ||u||^2 = sum lam_k h_k failed')
    return {'ok': True, 'active': list(subset), 'multipliers': coefficients, 'squared_norm': sq, 'margins': margins}

def nominate(gram, thresholds, tol=1e-07):
    """The float nomination (V3 A1.4 (1)): `inequality_step` on a float factor F of G (F F^T = G), its rows and
    thresholds scaled by each row's norm sqrt(G_kk); the nominated active set is the rows tight at its point within
    `tol`. Rows with G_kk = 0 are left out (the caller decides them: a zero row reads no change)."""
    K = len(thresholds)
    live = [k for k in range(K) if gram[k][k] != 0]
    if not live:
        return ((), {'sweeps': 0, 'linear_violation': 0.0, 'live': 0})
    Gf = np.array([[float(gram[i][j]) for j in live] for i in live], np.float64)
    w, V = np.linalg.eigh((Gf + Gf.T) / 2)
    F = V * np.sqrt(np.clip(w, 0.0, None))[None, :]
    lens = np.sqrt(np.diag(Gf))
    a = F / lens[:, None]
    b = np.array([float(thresholds[k]) for k in live], np.float64) / lens
    step, info = inequality_step(a, b)
    tight = tuple((live[i] for i in range(len(live)) if abs(float(a[i] @ step) - b[i]) <= tol))
    info = dict(info, live=len(live))
    return (tight, info)

def _solve_sub(G, A, rhs):
    """G_AA x = rhs exactly (LinearSystem); None when G_AA is singular."""
    system = LinearSystem(len(A))
    for r, k in enumerate(A):
        system.add_row({c: G[k][j] for c, j in enumerate(A)}, rhs[r])
    sol = system.solve()
    if not sol.solvable or sol.kernel_basis:
        return None
    return list(sol.particular)

def dual_active_set(G, h, start=(), lam_start=None, *, max_steps=10000):
    """The repair (V3 A1.4 (3): violated rows join, multipliers that reach zero leave), in the order of the dual
    active-set method of Goldfarb and Idnani (1983) on the Gram: from a dual-feasible state (A independent, lam_A >= 0,
    every row of A tight), the most violated row p enters along the direction that keeps A tight; a multiplier that
    reaches zero first leaves (a partial step); a full step adds p. Every full step raises ||u||^2, so no subset repeats.
    Exact (Fractions, LinearSystem). Returns ("optimal", A, lam) | ("unbounded", ...) | ("work-limit", ...)."""
    K = len(h)
    lam = [Q(0)] * K
    A = list(start)
    for k, x in zip(A, lam_start or []):
        lam[k] = Q(x)
    steps = 0
    while steps < max_steps:
        steps += 1
        sup = [j for j in range(K) if lam[j]]
        s = [sum((G[k][j] * lam[j] for j in sup), Q(0)) - h[k] for k in range(K)]
        viol = [k for k in range(K) if s[k] < 0]
        if not viol:
            return ('optimal', A, lam, steps)
        p = min(viol, key=lambda k: (s[k], k))
        sp = s[p]
        while True:
            steps += 1
            if steps > max_steps:
                return ('work-limit', A, lam, steps)
            n = _solve_sub(G, A, [G[a][p] for a in A]) if A else []
            if n is None:
                raise ArithmeticError('the active set lost its independence')
            zz = G[p][p] - sum((G[p][a] * x for a, x in zip(A, n)), Q(0))
            t2 = -sp / zz if zz > 0 else None
            block = [(lam[a] / x, a) for a, x in zip(A, n) if x > 0]
            t1, jd = min(block) if block else (None, None)
            if t1 is None and t2 is None:
                return ('unbounded', A, lam, steps)
            full = t2 is not None and (t1 is None or t2 <= t1)
            t = t2 if full else t1
            for a, x in zip(A, n):
                lam[a] -= t * x
            lam[p] += t
            if full:
                A.append(p)
                break
            sp += t * zz
            lam[jd] = Q(0)
            A.remove(jd)
    return ('work-limit', A, lam, steps)

def least_change(gram, thresholds, *, tol=1e-07, start=None, max_steps=10000):
    """The least ||u||^2 over <r_k, u> >= h_k, given G and h only (see the header). The float nomination
    (`start` overrides it) is certified by the lifted loop body; when it fails, the exact repair (`dual_active_set`,
    warm-started from the nominated set when its multipliers are nonnegative) finds the active set and the lifted body
    certifies it. Returns {"law", "status": "certified minimum" | "unresolved", "multipliers" (length K, zero off the
    active set), "active", "squared_norm", "margins", "route", "nomination"}; an unresolved search carries "reason" and
    is never a claim that the system has no least point."""
    G, h = _admit(gram, thresholds)
    K = len(h)
    for k in range(K):
        if G[k][k] == 0 and h[k] > 0:
            return {'law': LAW, 'status': 'unresolved', 'reason': 'a zero row with a positive threshold (an infeasible row: decide it with the affine owner)', 'rounds': 0, 'row': k}
    if start is None:
        nominated, info = nominate(G, h, tol)
    else:
        nominated, info = (tuple(start), {'supplied': True})
    I = tuple(sorted(set(nominated)))
    res = certify_on_subset(G, h, I)
    route = 'nomination'
    if not res['ok']:
        warm = res['reason'] == 'violated' and _solve_sub(G, list(I), [h[k] for k in I]) is not None
        status, A, lam, steps = dual_active_set(G, h, list(I) if warm else [], res.get('multipliers') if warm else None, max_steps=max_steps)
        if status != 'optimal':
            return {'law': LAW, 'status': 'unresolved', 'reason': f'the exact repair ended {status} after {steps} steps (an unbounded dual is an infeasible system: decide it with the affine owner)', 'rounds': steps, 'nomination': {'active': list(nominated), **info}}
        I = tuple(sorted(A))
        res = certify_on_subset(G, h, I)
        if not res['ok']:
            raise ArithmeticError('the repaired active set did not certify: a defect')
        route = f'nomination then exact repair ({steps} steps, warm={warm})'
    lam = [Q(0)] * K
    for a, k in zip(res['multipliers'], res['active']):
        lam[k] = a
    return {'law': LAW, 'status': 'certified minimum', 'multipliers': lam, 'active': res['active'], 'squared_norm': res['squared_norm'], 'margins': res['margins'], 'rounds': 1, 'route': route, 'exact_kkt_residual': '0', 'nomination': {'active': list(nominated), **info}}

def verify_least(gram, thresholds, record):
    """Replay a certified minimum exactly against (G, h): lam >= 0 and zero off the active set, G_II lam_I = h_I,
    every margin (G lam)_k - h_k >= 0, and lam^T G lam = sum lam_k h_k. Raises on any failure; returns True."""
    G, h = _admit(gram, thresholds)
    if record.get('status') != 'certified minimum':
        raise LeastEuclideanRefusal('only a certified minimum is replayed')
    lam = [Q(x) for x in record['multipliers']]
    act = set(record['active'])
    if len(lam) != len(h) or any((x < 0 for x in lam)) or any((lam[k] != 0 for k in range(len(h)) if k not in act)):
        raise ArithmeticError('multipliers: negative, or nonzero off the active set')
    Gl = [sum((G[i][k] * lam[k] for k in range(len(h))), Q(0)) for i in range(len(h))]
    if any((Gl[i] - h[i] < 0 for i in range(len(h)))) or any((Gl[i] != h[i] for i in act)):
        raise ArithmeticError('a margin is negative, or an active row is not tight')
    val = sum((lam[i] * Gl[i] for i in range(len(h))), Q(0))
    if val != sum((lam[k] * h[k] for k in act), Q(0)) or val != Q(record['squared_norm']):
        raise ArithmeticError('the value identity failed')
    return True
