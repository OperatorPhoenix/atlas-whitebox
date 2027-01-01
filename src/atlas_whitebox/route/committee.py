"""committee.py — the pure route-carrier / committee reader (the [207] lift).

Object (verbatim from [207]): given two ALREADY-READ discrete-contrast component fans — `base`
and `contrast` (each a dict {component -> signed contribution to a declared scalar margin};
e.g. `from_weights_fan`/`discrete_contrast_fan` at k=0 vs k>0, or two checkpoints) — the fan
of the CHANGE is `D(c) = contrast[c] - base[c]`, and the scalar dose response is
`Δ = contrast_scalar - base_scalar`. Because the fan is the exact identity (Σ_c fan[c] ==
scalar, residual -> 0), `Σ_c D(c) == Δ` closes too, so `share(c) = D(c) / Δ` is an exact
partition of the dose response across components.

Reads produced:
  - carrier ranking          — components by |D| descending; carrier = argmax|D| ([207] P1).
  - committee membership      — {c : |share(c)| >= share_threshold}, ALL of them (the split-
                                carrier discipline; [207] P2 is the single pre-named-carrier
                                special case at threshold 0.5).
  - covered / residual share  — how much of Δ the named committee carries, and the uncovered
                                remainder (an unnamed component if it is large, not a dead end).
  - the enumeration null      — `carrier_null` / `committee_census`: under H0 "no privileged
                                component" the carrier lands uniformly on any of n components,
                                so a pre-named component being the carrier in >= h of S units is
                                P(Binom(S, 1/n) >= h), exact (the analytic form of the uniform
                                component-relabel permutation null).

PURE: no torch, no model, no hooks, no live-forward mutation at module import. The only
from-weights entry, `discrete_contrast_fan`, lazily routes through `from_weights_fan` (the
backend contract the [207] probe itself uses) — recompute from the weights, never intervene.
"""
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
DEFAULT_SCALAR_TOL = 1e-09
DEFAULT_CLOSURE_TOL = 1e-08

@dataclass(frozen=True)
class CommitteeRead:
    """The result of one two-state committee read (base -> contrast on ONE declared scalar)."""
    components: Tuple[Any, ...]
    D: Dict[Any, float]
    delta_scalar: float
    dose_response: bool
    ranking: Tuple[Any, ...]
    carrier: Any
    carrier_abs_D: float
    shares: Optional[Dict[Any, float]]
    share_threshold: float
    members: Tuple[Any, ...]
    covered_share: Optional[float]
    residual_share: Optional[float]
    closure: Dict[str, float] = field(default_factory=dict)
    n_components: int = 0

    def as_dict(self) -> Dict[str, Any]:
        """A JSON-safe view (tuple component keys -> str), for banking next to a probe's cells."""

        def k(x):
            return str(x)
        out = {'components': [k(c) for c in self.components], 'D': {k(c): v for c, v in self.D.items()}, 'delta_scalar': self.delta_scalar, 'dose_response': self.dose_response, 'ranking': [k(c) for c in self.ranking], 'carrier': k(self.carrier), 'carrier_abs_D': self.carrier_abs_D, 'shares': None if self.shares is None else {k(c): v for c, v in self.shares.items()}, 'share_threshold': self.share_threshold, 'members': [k(c) for c in self.members], 'covered_share': self.covered_share, 'residual_share': self.residual_share, 'closure': dict(self.closure), 'n_components': self.n_components}
        return out

def _check_closure(fan: Dict[Any, float], scalar: float, tol: float, tag: str) -> float:
    resid = abs(sum(fan.values()) - float(scalar))
    if resid > tol:
        raise ValueError(f'{tag} fan does not close: |Σ fan - scalar| = {resid:.3e} > tol {tol:.1e}. A non-closing fan is an unnamed component, not a valid read (docs/ATLAS_TOOLS.md).')
    return resid

def committee_fan(base: Dict[Any, float], contrast: Dict[Any, float], base_scalar: float, contrast_scalar: float, *, share_threshold: float=0.5, scalar_tol: float=DEFAULT_SCALAR_TOL, closure_tol: float=DEFAULT_CLOSURE_TOL) -> CommitteeRead:
    """Locate the route carrier / committee between two already-read reconstruction states.

    `base`, `contrast`: discrete-contrast component fans (dict {component -> contribution}).
        They MUST share an identical component key set — the fan is one fixed decomposition;
        a mismatch is an unnamed component and is refused.
    `base_scalar`, `contrast_scalar`: the declared scalar (zA / margin) each fan sums to. The
        closure Σ fan == scalar is asserted per state (residual <= closure_tol).
    `share_threshold`: a component is a committee MEMBER iff |D(c)/Δ| >= threshold. All members
        are reported (the split-carrier discipline), sorted by |share| descending.

    Returns a CommitteeRead. When |Δ| < scalar_tol there is no dose response to partition:
    `dose_response=False`, `shares=None`, `members=()` (the benign-twin / zero-control answer).
    """
    if set(base.keys()) != set(contrast.keys()):
        missing = set(base) ^ set(contrast)
        raise ValueError(f'base and contrast fans have different component sets (symmetric diff {sorted(map(str, missing))}). The fan must be the same decomposition on both states.')
    components = tuple(base.keys())
    c_base = _check_closure(base, base_scalar, closure_tol, 'base')
    c_contrast = _check_closure(contrast, contrast_scalar, closure_tol, 'contrast')
    D = {c: float(contrast[c]) - float(base[c]) for c in components}
    delta_scalar = float(contrast_scalar) - float(base_scalar)
    order = {c: i for i, c in enumerate(components)}
    ranking = tuple(sorted(components, key=lambda c: (-abs(D[c]), order[c])))
    carrier = ranking[0]
    dose = abs(delta_scalar) >= scalar_tol
    if not dose:
        return CommitteeRead(components=components, D=D, delta_scalar=delta_scalar, dose_response=False, ranking=ranking, carrier=carrier, carrier_abs_D=abs(D[carrier]), shares=None, share_threshold=share_threshold, members=tuple(), covered_share=None, residual_share=None, closure={'base': c_base, 'contrast': c_contrast}, n_components=len(components))
    shares = {c: D[c] / delta_scalar for c in components}
    members = tuple(sorted((c for c in components if abs(shares[c]) >= share_threshold), key=lambda c: (-abs(shares[c]), order[c])))
    covered = sum((shares[c] for c in members))
    residual = 1.0 - covered
    return CommitteeRead(components=components, D=D, delta_scalar=delta_scalar, dose_response=True, ranking=ranking, carrier=carrier, carrier_abs_D=abs(D[carrier]), shares=shares, share_threshold=share_threshold, members=members, covered_share=covered, residual_share=residual, closure={'base': c_base, 'contrast': c_contrast}, n_components=len(components))

def _binom_tail(n: int, k: int, p: float) -> float:
    """P(Binom(n, p) >= k), exact (sum of the closed-form pmf)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return float(sum((math.comb(n, i) * p ** i * (1.0 - p) ** (n - i) for i in range(k, n + 1))))

def carrier_null(n_components: int, n_units: int, hits: int, *, pre_named: bool=True) -> Dict[str, Any]:
    """The exact enumeration null for the multi-unit carrier-identity claim ([207] P1).

    Under H0 "no privileged component", each unit's argmax-|D| carrier lands uniformly on any
    of `n_components` components, independently across `n_units` units (seeds / contexts). The
    probability that a PRE-NAMED component is the carrier in >= `hits` units is
    P(Binom(n_units, 1/n_components) >= hits) — the analytic form of the uniform
    component-relabel permutation null.

    `pre_named=True`  : the carrier was pre-registered (the [207] case) -> the single-component
                        tail is the p-value.
    `pre_named=False` : the carrier was DISCOVERED (any component could have been modal) ->
                        union-bound the tail over all n components (conservative), so a
                        post-hoc committee cannot be won by the multiplicity.

    Returns the p-value plus the full reachable ladder `per_hits` (h=0..n_units -> tail prob),
    so the bar's whole reachable range is visible and its fail-ability is checkable: `min_p`
    (all units hit) is the floor, `p_at_one` (h=1) the chance ceiling.
    """
    p = 1.0 / float(n_components)
    tail = _binom_tail(n_units, hits, p)
    per_hits = {h: _binom_tail(n_units, h, p) for h in range(0, n_units + 1)}
    p_value = tail if pre_named else min(1.0, n_components * tail)
    return {'p_value': p_value, 'single_component_tail': tail, 'pre_named': pre_named, 'p_component': p, 'n_components': n_components, 'n_units': n_units, 'hits': hits, 'per_hits': per_hits, 'min_p': per_hits[n_units], 'p_at_one': per_hits[1] if n_units >= 1 else 1.0}

def committee_census(reads: Sequence[CommitteeRead], *, pre_named: Optional[Any]=None, vote_min: Optional[int]=None) -> Dict[str, Any]:
    """Aggregate per-unit CommitteeReads (e.g. one per seed) into a population committee.

    - `carrier_hits`      : {component -> # units where it is the argmax carrier}.
    - `member_hits`       : {component -> # units where it is a share-threshold member}.
    - `modal_carrier`     : argmax carrier_hits (ties -> the first component seen).
    - `population_members`: components with member_hits >= vote_min (default: strict majority),
                            sorted by member_hits then mean |share| descending — the committee
                            at the population grain, reporting EVERY carrier that recurs (the
                            split-carrier discipline across units, not the modal one alone).
    - `carrier_p`         : the enumeration null on the tested carrier's hit count. Tested carrier
                            = `pre_named` if given (the [207] pre-registered ('mlp',0) case),
                            else the modal carrier with `pre_named=False` (discovery -> union bound).

    All units must share one component set and one n_components.
    """
    if not reads:
        raise ValueError('committee_census needs at least one CommitteeRead')
    n_units = len(reads)
    n_components = reads[0].n_components
    comp_set = set(reads[0].components)
    for r in reads:
        if set(r.components) != comp_set or r.n_components != n_components:
            raise ValueError('all units must share one component set / n_components')
    if vote_min is None:
        vote_min = n_units // 2 + 1
    carrier_hits: Dict[Any, int] = {c: 0 for c in reads[0].components}
    member_hits: Dict[Any, int] = {c: 0 for c in reads[0].components}
    share_sum: Dict[Any, float] = {c: 0.0 for c in reads[0].components}
    for r in reads:
        carrier_hits[r.carrier] += 1
        for c in r.members:
            member_hits[c] += 1
        if r.shares is not None:
            for c, v in r.shares.items():
                share_sum[c] += abs(v)
    order = {c: i for i, c in enumerate(reads[0].components)}
    modal_carrier = max(reads[0].components, key=lambda c: (carrier_hits[c], -order[c]))
    population_members = tuple(sorted((c for c in reads[0].components if member_hits[c] >= vote_min), key=lambda c: (-member_hits[c], -share_sum[c] / n_units, order[c])))
    tested = pre_named if pre_named is not None else modal_carrier
    tested_hits = carrier_hits.get(tested, 0)
    null = carrier_null(n_components, n_units, tested_hits, pre_named=pre_named is not None)
    return {'n_units': n_units, 'n_components': n_components, 'vote_min': vote_min, 'carrier_hits': carrier_hits, 'member_hits': member_hits, 'modal_carrier': modal_carrier, 'population_members': population_members, 'tested_carrier': tested, 'tested_hits': tested_hits, 'carrier_p': null['p_value'], 'null': null}

def discrete_contrast_fan(model, ctx: Sequence[int], cue_tok: int, match_ids: Sequence[int], read_pos: int, target_id: int, foil_id: int, *, backend=None, closure_tol: float=1e-09) -> Tuple[Dict[Any, float], float]:
    """[207]'s discrete presence contrast at the component grain (lifted from probe_burn3_207).

    Dcon(cue) = fan(ctx with `cue_tok` at `read_pos`) - mean over the `match_ids` fans, per
    component; plus the scalar margin contrast. Routed through `from_weights_fan` — the exact
    identity reader (residual -> 0) — so this is a NATIVE from-weights read, no hook, no
    mutation. Returns (fan_dict, scalar), ready to feed `committee_fan` as one state.

    The from-weights recon is imported lazily so this module stays pure (torch-free) at import.
    """
    import numpy as np
    from ..readers import from_weights_fan

    def _token_fan(tok):
        ids = np.asarray(ctx).copy()
        ids[read_pos] = tok
        con, logit_diff, resid = from_weights_fan(model, ids, read_pos, target_id, foil_id=foil_id, backend=backend)
        if abs(resid) > closure_tol:
            raise ValueError(f'fan residual {resid:.1e} > tol {closure_tol:.1e}')
        return (con, logit_diff)
    con_t, ld_t = _token_fan(cue_tok)
    keys = list(con_t.keys())
    acc = {k: 0.0 for k in keys}
    ld_m = 0.0
    m = len(match_ids)
    for mid in match_ids:
        con_m, ld = _token_fan(mid)
        for k in keys:
            acc[k] += con_m[k] / m
        ld_m += ld / m
    fan = {k: float(con_t[k] - acc[k]) for k in keys}
    return (fan, float(ld_t - ld_m))
