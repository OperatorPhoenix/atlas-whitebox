"""calculus/corner.py — the SET-GRAIN gate locate (the 046 corner, formalized; ROADMAP Stage 1).

THE OBJECT. 046 banked that at every break step NO single wall member is LOO-necessary while the
wall class carries the margin (042) — the deciding object is a SET: a corner-grade crossing in the
chart complex. This module lifts the fan's minimal-completing-set cumulation (the locate primitive
of `docs/ATLAS_TOOLS.md`) from "which components explain a logit" to "which subset of a named
population DECIDES a named margin", and returns the CROSS-GRAIN APPORTIONMENT PROFILE the
multi-grain axiom asks for (ROADMAP §1 A3): where contribution closure appears on the ladder
unit → set → class, and how DEGENERATE the deciding corner is (the causal-emergence signature
quantifier — read off the closure structure by exact counting, never by perturbation).

THE GRAIN. Inputs are exact signed contributions {c_i} to a margin M > 0 at the fan/preact grain —
an IDENTITY, so subset removal is exact subtraction HERE. The paired nonlinear confirm on a real
model is the caller's `recon_forward(remove=...)` (the one sanctioned removal); this module is the
locate, not the confirm.

THE MINIMALITY FACT (used, and gated). A minimal-cardinality closing subset never contains a
negative contribution: if a k-subset containing c < 0 closed the margin, its k−1 positive members
would sum to >= M − c > M and close alone, contradicting minimality. So the greedy prefix of the
descending-sorted positives is PROVABLY a minimum-cardinality closing set, and the degeneracy
count may restrict to the positives.
"""
from math import comb
import numpy as np
__all__ = ['deciding_set']

def _count_closing(pos, k, need, cap):
    """The EXACT count of k-subsets of `pos` (sorted descending) with sum >= need, branch-and-bound:
    UPPER prune (best k remaining can't reach) + the ALL-COMPLETIONS shortcut (worst k remaining
    already reach -> add C(n_rem, k) in one step — the equal-shares case closes at the root).
    Returns (count, cap_hit); count saturates at cap, checked on EVERY increment (a cap=1 call
    returns right after the greedy path — the cheap "exists" mode the neuron grain uses).
    ITERATIVE explicit-stack DFS, include-branch first — recursion depth blew the interpreter
    stack at n ~ 15k in first live use (047); the traversal order does not change the count
    (the gate's brute-force tie re-certifies)."""
    m = len(pos)
    pref = np.concatenate(([0.0], np.cumsum(pos)))
    count = 0
    stack = [(0, k, 0.0)]
    while stack:
        i, r, s = stack.pop()
        if r == 0:
            if s >= need:
                count += 1
                if count >= cap:
                    return (cap, True)
            continue
        n_rem = m - i
        if n_rem < r or s + (pref[i + r] - pref[i]) < need:
            continue
        if m - r >= i and s + (pref[m] - pref[m - r]) >= need:
            count += comb(n_rem, r)
            if count >= cap:
                return (cap, True)
            continue
        stack.append((i + 1, r, s))
        stack.append((i + 1, r - 1, s + pos[i]))
    return (count, False)

def deciding_set(contribs, margin, names=None, tol=0.0, count_cap=10000000):
    """The minimal wall subset whose joint contribution closes a decided margin, with the
    apportionment profile. `contribs` [n] signed (the fan/preact grain), `margin` M > 0 oriented
    by the caller (decided side minus alternative). Closure: sum over the subset >= M − tol.

    Returns dict:
      k_star         minimal closing cardinality; None if the positives cannot close the margin
                     (the honest miss — this population does not decide it; a lens statement in
                     the completeness-criterion shape, naming a missing grain/population)
      members        THE minimal closing set (greedy: the k_star largest positives; ties broken
                     by index — deterministic), as indices or `names`
      joint, residual  sum over members; margin − joint (<= tol when closed)
      loo_necessary  members closing ALONE (c_i >= M − tol) — unit-grain necessity sites
      closure_curve  [m] cumulative best-k share of the margin over the descending positives
                     (curve[0] = the best unit share; crosses 1 at k_star; curve[-1] = the whole
                     positive class's share) — the unit → set → class profile
      multiplicity, cap_hit  the EXACT count of distinct k_star-sized closing subsets
                     (1 = a unique corner; comb(n_pos, k_star) = full redundancy), capped
      n_pos, class_share  the positive-member count and total positive share of the margin
    """
    c = np.asarray(contribs, dtype=float).ravel()
    if not np.isfinite(margin) or margin <= 0:
        raise ValueError('margin must be a decided (> 0) quantity, oriented by the caller')
    need = float(margin) - float(tol)
    order = np.argsort(-c, kind='stable')
    pos_idx = order[c[order] > 0]
    pos = c[pos_idx]
    curve = np.cumsum(pos) / margin if pos.size else np.zeros(0)
    out = dict(k_star=None, members=[], joint=0.0, residual=float(margin), loo_necessary=[], closure_curve=curve.tolist(), multiplicity=0, cap_hit=False, n_pos=int(pos.size), class_share=float(pos.sum() / margin) if pos.size else 0.0)
    lab = (lambda i: names[i]) if names is not None else lambda i: int(i)
    out['loo_necessary'] = [lab(i) for i in pos_idx[pos >= need]]
    if pos.size == 0 or float(pos.sum()) < need:
        return out
    k_star = int(np.searchsorted(np.cumsum(pos), need) + 1)
    members = pos_idx[:k_star]
    joint = float(pos[:k_star].sum())
    mult, hit = _count_closing(pos, k_star, need, int(count_cap))
    out.update(k_star=k_star, members=[lab(i) for i in members], joint=joint, residual=float(margin - joint), multiplicity=mult, cap_hit=bool(hit))
    return out
