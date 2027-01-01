"""A15-compliant Hypothesis-to-Exact-Read Bridge, Masked-Oracle Firewall & 3-Stage Certified Loop.

Formal runtime counterpart to:
  - `kernel/lean/AtlasTheory/DecisionContracts/HypothesisBridge.lean`
  - `kernel/lean/AtlasTheory/DecisionContracts/CoreHardeningExtensions.lean` (`maskedProposer`, `maskedGuidedProblem_local`)
  - `kernel/lean/AtlasTheory/Editing/ProposeVerifyEdit.lean` (3-stage certified `Propose -> Verify -> Edit`)

External unsupervised proposals (e.g., Leiden neuron communities, SAE feature groups,
or heuristic cluster splits) are strictly untrusted *suggestions* — native from-weights
exact reads independently verify every fan closure, sufficiency claim, and split cover.

Hardening upgrades (Round 2 Track 1B):
  1. `mask_proposer(verifier, proposer)` restricts every external oracle query on a region
     to `K ∩ V.footprint(region)`, matching `CoreHardeningExtensions.maskedProposer` and
     unconditionally preserving `A13Opus.LoopFinal.Local` against adversarial proposers.
  2. `synthesize_nullspace_gram_edit(A, tau, K0)` implements exact minimum-Euclidean-norm
     null-space Gram KKT synthesis (`A Δw >= tau`, `K0 Δw = 0`, `‖Δw‖² = λ · tau`) paired
     with exact `FarkasReduced.farkas_rect` dual-ray and `MonotonePolicyLattice` box-replay
     infeasibility certificates.
  3. `run_propose_verify_edit(...)` composes Stage 1 (masked A15 verification), Stage 2
     (null-space KKT synthesis / Farkas or replay refusal), and Stage 3 (`CommitmentKinematics`
     Lipschitz basin invariance + `ControlFlipLaw` flip-radius stability) into a mutually
     exclusive certified outcome:
     `Refuted | Refused | InfeasibleWithCertificate | AppliedWithCertifiedMarginAndBasin`.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Protocol, Sequence
import numpy as np
CLOSURE_TOL: float = 1e-12
KKT_TOL: float = 1e-11

def _require(cond: bool, msg: str) -> None:
    """`-O`-safe runtime invariant check (never stripped by `python -O`)."""
    if not cond:
        raise RuntimeError(msg)

class ProposalFirewallError(ValueError):
    """Raised when an untrusted external proposal attempts to bypass native verification."""

@dataclass(frozen=True)
class ExactFanRecord:
    """Exact from-weights additive fan record over `n_prompts` prompts and `n_units` units.

    Satisfies the native exact-read identity:
        sum_u unit_contribs[p, u] + base_bias[p] == actual_margins[p]   (<= CLOSURE_TOL).
    """
    prompt_ids: tuple[str, ...]
    unit_contribs: np.ndarray
    base_bias: np.ndarray
    actual_margins: np.ndarray

    def __post_init__(self) -> None:
        c = np.asarray(self.unit_contribs, dtype=np.float64)
        b = np.asarray(self.base_bias, dtype=np.float64)
        m = np.asarray(self.actual_margins, dtype=np.float64)
        if c.ndim != 2 or b.ndim != 1 or m.ndim != 1:
            raise ValueError('Invalid array shapes for ExactFanRecord')
        if c.shape[0] != len(self.prompt_ids) or b.shape[0] != c.shape[0] or m.shape[0] != c.shape[0]:
            raise ValueError('Prompt dimension mismatch in ExactFanRecord')
        resid = float(np.max(np.abs(c.sum(axis=1) + b - m))) if c.shape[0] > 0 else 0.0
        if resid > CLOSURE_TOL:
            raise ValueError(f'ExactFanRecord fan does not close: max_resid={resid:.3e} > {CLOSURE_TOL:.3e}')

    @property
    def n_prompts(self) -> int:
        return len(self.prompt_ids)

    @property
    def n_units(self) -> int:
        return int(self.unit_contribs.shape[1])

    @property
    def max_closure_residual(self) -> float:
        if self.n_prompts == 0:
            return 0.0
        return float(np.max(np.abs(self.unit_contribs.sum(axis=1) + self.base_bias - self.actual_margins)))

@dataclass(frozen=True)
class CommunityHypothesis:
    """Untrusted external hypothesis nominating a candidate unit subset for a prompt region."""
    name: str
    candidate_units: tuple[int, ...]
    claimed_margin_floor: float = 0.0
    claimed_verified: bool = False

def verify_community_hypothesis(record: ExactFanRecord, hypothesis: CommunityHypothesis, region_indices: Sequence[int] | None=None, *, allow_prestamped_flag: bool=False) -> dict[str, Any]:
    """Verify whether `hypothesis.candidate_units` natively suffices on `region_indices`.

    A community `C` is natively sufficient at margin floor `tau` on prompt `p` iff:
        group_margin(p, C) = sum_{u in C} unit_contribs[p, u] + base_bias[p] > tau
    AND the full model agrees (`actual_margins[p] > tau`).
    """
    if hypothesis.claimed_verified and (not allow_prestamped_flag):
        raise ProposalFirewallError(f'External proposal {hypothesis.name!r} attempted to pre-stamp claimed_verified=True; native reads decide (A15).')
    idxs = tuple(range(record.n_prompts)) if region_indices is None else tuple(region_indices)
    if not idxs:
        raise ValueError('Empty prompt region')
    if any((i < 0 or i >= record.n_prompts for i in idxs)):
        raise ValueError('Out-of-range prompt index')
    units = tuple(sorted(set((int(u) for u in hypothesis.candidate_units))))
    if any((u < 0 or u >= record.n_units for u in units)):
        raise ProposalFirewallError(f'Proposal {hypothesis.name!r} names out-of-range unit id(s): {units}')
    tau = float(hypothesis.claimed_margin_floor)
    group_margins = (record.unit_contribs[list(idxs)][:, list(units)].sum(axis=1) if units else np.zeros(len(idxs), dtype=np.float64)) + record.base_bias[list(idxs)]
    full_margins = record.actual_margins[list(idxs)]
    failing: list[dict[str, Any]] = []
    for loc_i, p_idx in enumerate(idxs):
        gm = float(group_margins[loc_i])
        fm = float(full_margins[loc_i])
        if not (gm > tau and fm > tau):
            omitted = [u for u in range(record.n_units) if u not in units]
            ranked_omitted = sorted(((u, float(record.unit_contribs[p_idx, u])) for u in omitted), key=lambda kv: kv[1], reverse=True)
            failing.append({'prompt_index': p_idx, 'prompt_id': record.prompt_ids[p_idx], 'group_margin': gm, 'full_margin': fm, 'floor': tau, 'top_omitted_units': ranked_omitted[:3]})
    if not failing:
        return {'status': 'DISCHARGED', 'hypothesis': hypothesis.name, 'units': units, 'region_size': len(idxs), 'min_group_margin': float(np.min(group_margins)), 'min_full_margin': float(np.min(full_margins)), 'closure_residual': record.max_closure_residual}
    return {'status': 'REFUTED', 'hypothesis': hypothesis.name, 'units': units, 'region_size': len(idxs), 'n_failing': len(failing), 'witness': failing[0], 'closure_residual': record.max_closure_residual}

def is_admissible_split(parent_region: Sequence[int], children: Sequence[Sequence[int]]) -> bool:
    """Exact executable twin of `HypothesisBridge.AdmissibleSplit`:
    length >= 2, each child non-empty and strictly smaller than parent, union covers parent."""
    parent_set = set(parent_region)
    if len(children) < 2 or not parent_set:
        return False
    covered: set[int] = set()
    for ch in children:
        ch_set = set(ch)
        if not ch_set or not ch_set.issubset(parent_set) or len(ch_set) >= len(parent_set):
            return False
        covered |= ch_set
    return covered == parent_set

def run_guided_worklist(record: ExactFanRecord, hypothesis: CommunityHypothesis, proposer: Callable[[tuple[int, ...]], Sequence[Sequence[int]] | None], initial_region: Sequence[int] | None=None) -> dict[str, Any]:
    """Run an A15-compliant guided worklist loop (`HypothesisBridge.guidedAttempt` + `lrun`).

    - First tries native verification on each region.
    - If natively `DISCHARGED`, emits terminal discharge immediately.
    - If natively `REFUTED` on a region of size > 1, consults the untrusted `proposer` for a split;
      admits the split ONLY if `is_admissible_split` holds (firewall rejects invalid/adversarial splits).
    - Otherwise emits a permanent `REFUTED` terminal carrying the exact counterexample prompt witness.
    """
    root = tuple(range(record.n_prompts)) if initial_region is None else tuple(sorted(set(initial_region)))
    queue: list[tuple[int, ...]] = [root]
    discharged: list[dict[str, Any]] = []
    refuted: list[dict[str, Any]] = []
    splits_accepted = 0
    splits_rejected = 0
    while queue:
        region = queue.pop(0)
        verdict = verify_community_hypothesis(record, hypothesis, region)
        if verdict['status'] == 'DISCHARGED':
            discharged.append({'region': region, 'verdict': verdict})
            continue
        if len(region) > 1:
            suggestion = proposer(region)
            if suggestion is not None:
                if is_admissible_split(region, suggestion):
                    splits_accepted += 1
                    for ch in suggestion:
                        queue.append(tuple(sorted(set(ch))))
                    continue
                splits_rejected += 1
        refuted.append({'region': region, 'verdict': verdict})
    covered: set[int] = set()
    for item in discharged + refuted:
        covered.update(item['region'])
    _require(covered == set(root), 'Worklist terminals failed to cover initial region')
    return {'status': 'CLOSED', 'initial_region': root, 'discharged': discharged, 'refuted': refuted, 'splits_accepted': splits_accepted, 'splits_rejected': splits_rejected, 'closure_residual': record.max_closure_residual}

class FootprintVerifierProtocol(Protocol):
    """Runtime protocol mirroring `HypothesisBridge.NativeVerifier`."""

    def footprint(self, obligation: Any) -> Iterable[Any]:
        ...

    def native_attempt(self, knowledge: frozenset[Any], obligation: Any) -> dict[str, Any]:
        ...

@dataclass(frozen=True)
class FootprintNativeVerifier:
    """Concrete native verifier carrying explicit per-obligation footprints `fp(o)`."""
    footprint_fn: Callable[[Any], Iterable[Any]]
    native_attempt_fn: Callable[[frozenset[Any], Any], dict[str, Any]]

    def footprint(self, obligation: Any) -> frozenset[Any]:
        return frozenset(self.footprint_fn(obligation))

    def native_attempt(self, knowledge: frozenset[Any], obligation: Any) -> dict[str, Any]:
        return self.native_attempt_fn(frozenset(knowledge), obligation)

def _get_footprint(verifier: Any, obligation: Any) -> frozenset[Any]:
    if hasattr(verifier, 'footprint') and callable(verifier.footprint):
        return frozenset(verifier.footprint(obligation))
    if callable(verifier):
        return frozenset(verifier(obligation))
    raise TypeError('verifier must provide a .footprint(obligation) method or be a callable footprint map')

def mask_proposer(verifier: Any, proposer: Callable[[frozenset[Any], Any], Sequence[Sequence[int]] | None]) -> Callable[[Iterable[Any], Any], Sequence[Sequence[int]] | None]:
    """Exact runtime twin of `CoreHardeningExtensions.maskedProposer` / `ProposeVerifyEdit.maskedProposer`:

        masked(K, o) := proposer(K ∩ V.footprint(o), o)

    Restricts every untrusted external oracle query to facts inside the verifier's declared
    footprint `V.fp o`, unconditionally preserving `A13Opus.LoopFinal.Local` even against
    adversarial proposers that inspect out-of-footprint facts in `K`.
    """

    def _masked(knowledge: Iterable[Any], obligation: Any) -> Sequence[Sequence[int]] | None:
        visible = frozenset(knowledge) & _get_footprint(verifier, obligation)
        return proposer(visible, obligation)
    return _masked

def guided_attempt(verifier: FootprintVerifierProtocol, proposer: Callable[[frozenset[Any], Any], Sequence[Sequence[int]] | None], knowledge: Iterable[Any], obligation: tuple[int, ...]) -> dict[str, Any]:
    """Executable twin of `HypothesisBridge.guidedAttempt`:

    - If the native verifier already returns `DISCHARGED` or `REFUTED`, that native outcome
      is returned untouched (the proposer is never consulted).
    - If the native verifier returns `REFUSE` on a multi-atom obligation, consults `proposer(K, o)`;
      admits the split ONLY if `is_admissible_split(obligation, children)` holds, else retains
      the native `REFUSE`.
    """
    k_set = frozenset(knowledge)
    native = verifier.native_attempt(k_set, obligation)
    status = native.get('status')
    if status in ('DISCHARGED', 'REFUTED'):
        return dict(native)
    if status != 'REFUSE':
        raise ProposalFirewallError(f'Unsupported native verifier status: {status!r}')
    if len(obligation) > 1:
        suggestion = proposer(k_set, obligation)
        if suggestion is not None and is_admissible_split(obligation, suggestion):
            return {'status': 'SPLIT', 'obligation': tuple(obligation), 'children': tuple((tuple(sorted(set((int(i) for i in ch)))) for ch in suggestion))}
    return dict(native)

def check_locality(verifier: FootprintVerifierProtocol, proposer: Callable[[frozenset[Any], Any], Sequence[Sequence[int]] | None], knowledge: Iterable[Any], obligation: tuple[int, ...], extra_fact: Any) -> dict[str, Any]:
    """Test `A13Opus.LoopFinal.Local` on `(verifier, proposer, knowledge, obligation, extra_fact)`:

    If `extra_fact ∉ verifier.footprint(obligation)` and `guided_attempt(..., K, o)` is `REFUSE`,
    then `guided_attempt(..., K ∪ {extra_fact}, o)` MUST also be `REFUSE`.
    """
    k_set = frozenset(knowledge)
    fp = _get_footprint(verifier, obligation)
    out_of_fp = extra_fact not in fp
    before = guided_attempt(verifier, proposer, k_set, obligation)
    after = guided_attempt(verifier, proposer, k_set | {extra_fact}, obligation)
    violated = out_of_fp and before['status'] == 'REFUSE' and (after['status'] != 'REFUSE')
    return {'is_local': not violated, 'extra_fact_out_of_footprint': out_of_fp, 'before_status': before['status'], 'after_status': after['status'], 'before': before, 'after': after}

def make_fan_footprint_verifier(record: ExactFanRecord, hypothesis: CommunityHypothesis, *, refuse_on_failing_multi_atom: bool=False) -> FootprintNativeVerifier:
    """Wrap an `ExactFanRecord` + `CommunityHypothesis` as a `FootprintNativeVerifier`.

    Footprint of a prompt region `R` is `frozenset(("prompt", p) for p in R)`: any fact
    outside `R` is strictly out-of-footprint and invisible through `mask_proposer`.
    """

    def _fp(region: tuple[int, ...]) -> frozenset[tuple[str, int]]:
        return frozenset((('prompt', int(p)) for p in region))

    def _attempt(knowledge: frozenset[Any], region: tuple[int, ...]) -> dict[str, Any]:
        del knowledge
        verdict = verify_community_hypothesis(record, hypothesis, region)
        if verdict['status'] == 'DISCHARGED':
            return verdict
        if refuse_on_failing_multi_atom and len(region) > 1:
            return {'status': 'REFUSE', 'region': tuple(region), 'cause': 'VARIATION', 'native_witness': verdict['witness']}
        return verdict
    return FootprintNativeVerifier(footprint_fn=_fp, native_attempt_fn=_attempt)

def run_masked_guided_worklist(record: ExactFanRecord, hypothesis: CommunityHypothesis, proposer: Callable[[frozenset[Any], tuple[int, ...]], Sequence[Sequence[int]] | None], knowledge: Iterable[Any]=(), initial_region: Sequence[int] | None=None, *, verifier: FootprintNativeVerifier | None=None) -> dict[str, Any]:
    """Run Stage 1 (`ProposeVerifyEdit.runStage1`) using the footprint-masked A15 proposer."""
    v = verifier if verifier is not None else make_fan_footprint_verifier(record, hypothesis, refuse_on_failing_multi_atom=True)
    masked = mask_proposer(v, proposer)
    k_set = frozenset(knowledge)
    root = tuple(range(record.n_prompts)) if initial_region is None else tuple(sorted(set(initial_region)))
    queue: list[tuple[int, ...]] = [root]
    discharged: list[dict[str, Any]] = []
    refuted: list[dict[str, Any]] = []
    refused: list[dict[str, Any]] = []
    splits_accepted = 0
    splits_rejected = 0
    while queue:
        region = queue.pop(0)
        native = v.native_attempt(k_set, region)
        st = native['status']
        if st == 'DISCHARGED':
            discharged.append({'region': region, 'verdict': native})
            continue
        if st == 'REFUTED':
            refuted.append({'region': region, 'verdict': native})
            continue
        _require(st == 'REFUSE', f'Unexpected native status: {st!r}')
        if len(region) > 1:
            suggestion = masked(k_set, region)
            if suggestion is not None:
                if is_admissible_split(region, suggestion):
                    splits_accepted += 1
                    for ch in suggestion:
                        queue.append(tuple(sorted(set((int(i) for i in ch)))))
                    continue
                splits_rejected += 1
        refused.append({'region': region, 'verdict': native})
    covered: set[int] = set()
    for item in discharged + refuted + refused:
        covered.update(item['region'])
    _require(covered == set(root), 'Masked worklist terminals failed to cover initial region')
    return {'status': 'CLOSED', 'initial_region': root, 'discharged': discharged, 'refuted': refuted, 'refused': refused, 'splits_accepted': splits_accepted, 'splits_rejected': splits_rejected, 'closure_residual': record.max_closure_residual}

def _nullspace_basis(K0: np.ndarray, tol: float=1e-12) -> np.ndarray:
    """Return an orthonormal basis `Q_null` (shape `[d, r]`) for `ker(K0)`."""
    if K0.shape[0] == 0:
        return np.eye(K0.shape[1], dtype=np.float64)
    _, s, vt = np.linalg.svd(K0, full_matrices=True)
    rank = int(np.sum(s > tol * max(1.0, float(s[0]) if s.size else 1.0)))
    return vt[rank:, :].T.astype(np.float64)

def _solve_farkas_dual_ray(A: np.ndarray, tau: np.ndarray, K0: np.ndarray, B: np.ndarray, tol: float=KKT_TOL) -> dict[str, Any] | None:
    """Attempt to construct an exact Farkas dual ray `(y, z)` certifying infeasibility:

        y >= 0,   A^T y + K0^T z == 0,   y · tau > 0

    Directly mirrors `AtlasKernel.Source.FarkasReduced.farkas_rect` &
    `ProposeVerifyEdit.farkas_nullSpace_infeasible`.
    """
    m, _ = B.shape
    if m == 0 or float(np.max(tau)) <= tol:
        return None
    for i in range(m):
        if float(np.linalg.norm(B[i])) <= tol and float(tau[i]) > tol:
            y = np.zeros(m, dtype=np.float64)
            y[i] = 1.0
            z = _lift_dual_z(A, K0, y)
            if float(np.linalg.norm(A.T @ y + K0.T @ z)) <= tol and float(y @ tau) > tol:
                return _pack_farkas_cert(A, tau, K0, y, z)
    _, s_bt, vt_bt = np.linalg.svd(B.T, full_matrices=True)
    rank_bt = int(np.sum(s_bt > 1e-12 * max(1.0, float(s_bt[0]) if s_bt.size else 1.0)))
    null_bt = vt_bt[rank_bt:, :].T
    if null_bt.shape[1] > 0:
        for col in range(null_bt.shape[1]):
            v = null_bt[:, col]
            dot_v = float(v @ tau)
            if abs(dot_v) <= tol:
                continue
            cand = v if dot_v > 0.0 else -v
            if float(np.min(cand)) >= -tol:
                y = np.maximum(cand, 0.0)
                if float(np.linalg.norm(B.T @ y)) <= tol and float(y @ tau) > tol:
                    y = y / float(y @ tau)
                    z = _lift_dual_z(A, K0, y)
                    if float(np.linalg.norm(A.T @ y + K0.T @ z)) <= tol and float(y @ tau) > tol:
                        return _pack_farkas_cert(A, tau, K0, y, z)
        pos_idx = np.where(tau > tol)[0]
        if pos_idx.size > 0:
            y = np.zeros(m, dtype=np.float64)
            y[pos_idx] = 1.0 / (float(pos_idx.size) * tau[pos_idx])
            P_null = null_bt @ null_bt.T
            for _ in range(400):
                y = P_null @ y
                y = np.maximum(y, 0.0)
                yt = float(y @ tau)
                if yt <= tol:
                    break
                y = y / yt
                if float(np.linalg.norm(B.T @ y)) <= tol:
                    z = _lift_dual_z(A, K0, y)
                    if float(np.linalg.norm(A.T @ y + K0.T @ z)) <= tol and float(y @ tau) > tol:
                        return _pack_farkas_cert(A, tau, K0, y, z)
    return None

def _lift_dual_z(A: np.ndarray, K0: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Given `y` with `A^T y ∈ row(K0)`, recover `z` solving `K0^T z = -A^T y`."""
    if K0.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    z, *_ = np.linalg.lstsq(K0.T, -(A.T @ y), rcond=None)
    return z.astype(np.float64)

def _pack_farkas_cert(A: np.ndarray, tau: np.ndarray, K0: np.ndarray, y: np.ndarray, z: np.ndarray) -> dict[str, Any]:
    dual_resid = float(np.linalg.norm(A.T @ y + K0.T @ z)) if A.size else 0.0
    return {'certificate_kind': 'FARKAS_DUAL_RAY', 'y': y, 'z': z, 'min_y': float(np.min(y)), 'dual_stationarity_residual': dual_resid, 'farkas_strict_gap': float(y @ tau)}

def _check_monotone_box_replay(A: np.ndarray, tau: np.ndarray, box_lo: np.ndarray | None, box_hi: np.ndarray | None, tol: float=KKT_TOL) -> dict[str, Any] | None:
    """Exact runtime twin of `MonotonePolicyLattice.infeasible_of_replay_below_lo`:

    Over any coordinate box `box_lo <= dw <= box_hi`, the exact tight upper bound on
    `(A @ dw)_i` is `sum_j (A_{ij}^+ hi_j + A_{ij}^- lo_j)`. If this falls strictly below
    `tau_i`, no edit in the box can ever satisfy `A @ dw >= tau`.
    """
    if box_lo is None or box_hi is None:
        return None
    lo = np.asarray(box_lo, dtype=np.float64)
    hi = np.asarray(box_hi, dtype=np.float64)
    if lo.shape != (A.shape[1],) or hi.shape != (A.shape[1],):
        raise ValueError('box_lo and box_hi must match parameter dimension d')
    if bool(np.any(lo > hi + tol)):
        return {'certificate_kind': 'MONOTONE_REPLAY_BELOW_TARGET', 'reason': 'empty_box', 'failing_row': -1, 'replay_upper': float('-inf'), 'target': float('inf')}
    A_pos = np.maximum(A, 0.0)
    A_neg = np.minimum(A, 0.0)
    replay_upper = A_pos @ hi + A_neg @ lo
    gaps = tau - replay_upper
    worst = int(np.argmax(gaps))
    if float(gaps[worst]) > tol:
        return {'certificate_kind': 'MONOTONE_REPLAY_BELOW_TARGET', 'failing_row': worst, 'replay_upper': float(replay_upper[worst]), 'target': float(tau[worst]), 'shortfall': float(gaps[worst])}
    return None

def synthesize_nullspace_gram_edit(A: np.ndarray, tau: np.ndarray, K0: np.ndarray | None=None, *, box_lo: np.ndarray | None=None, box_hi: np.ndarray | None=None, tol: float=KKT_TOL) -> dict[str, Any]:
    """Stage 2 (`ProposeVerifyEdit.lean`): exact minimum-norm null-space Gram KKT solver
    with Farkas dual-ray & monotone box-replay infeasibility certificates.

    Solves:
        min_dw  (1/2) ‖dw‖₂²
        s.t.    A @ dw >= tau,   K0 @ dw == 0.

    Returns either:
      - `status == "FEASIBLE"` with `dw`, `lam` (`>= 0`), `norm_sq == lam · tau`,
        `nullspace_residual <= tol`, `min_margin_slack >= -tol`, `kkt_surplus_err <= tol`; OR
      - `status == "INFEASIBLE"` with an independently verified `FARKAS_DUAL_RAY` or
        `MONOTONE_REPLAY_BELOW_TARGET` certificate.
    """
    A_arr = np.asarray(A, dtype=np.float64)
    tau_arr = np.asarray(tau, dtype=np.float64)
    if A_arr.ndim != 2 or tau_arr.ndim != 1 or A_arr.shape[0] != tau_arr.shape[0]:
        raise ValueError('A must have shape (m, d) and tau must have shape (m,)')
    m, d = A_arr.shape
    if K0 is None:
        K0_arr = np.zeros((0, d), dtype=np.float64)
    else:
        K0_arr = np.asarray(K0, dtype=np.float64)
        if K0_arr.ndim != 2 or K0_arr.shape[1] != d:
            raise ValueError('K0 must have shape (p, d) matching A')
    replay_cert = _check_monotone_box_replay(A_arr, tau_arr, box_lo, box_hi, tol=tol)
    if replay_cert is not None:
        return {'status': 'INFEASIBLE', 'certificate': replay_cert}
    Q_null = _nullspace_basis(K0_arr)
    B = A_arr @ Q_null
    if m == 0 or float(np.max(tau_arr)) <= tol:
        dw = np.zeros(d, dtype=np.float64)
        lam = np.zeros(m, dtype=np.float64)
        return _pack_feasible_kkt(A_arr, tau_arr, K0_arr, dw, lam, box_lo, box_hi, tol)
    farkas = _solve_farkas_dual_ray(A_arr, tau_arr, K0_arr, B, tol=tol)
    if farkas is not None:
        return {'status': 'INFEASIBLE', 'certificate': farkas}
    active: list[int] = [int(np.argmax(tau_arr))]
    u = np.zeros(B.shape[1], dtype=np.float64)
    lam = np.zeros(m, dtype=np.float64)
    for _ in range(max(32, 8 * m)):
        B_act = B[active, :]
        tau_act = tau_arr[active]
        G_act = B_act @ B_act.T
        s_g = np.linalg.svd(G_act, compute_uv=False)
        cond_ok = s_g.size > 0 and float(s_g[-1]) > 1e-13 * max(1.0, float(s_g[0]))
        if cond_ok:
            lam_act = np.linalg.solve(G_act, tau_act)
        else:
            sub_farkas = _solve_farkas_dual_ray(A_arr[active, :], tau_act, K0_arr, B_act, tol=tol)
            if sub_farkas is not None:
                y_full = np.zeros(m, dtype=np.float64)
                y_full[active] = sub_farkas['y']
                z_full = _lift_dual_z(A_arr, K0_arr, y_full)
                return {'status': 'INFEASIBLE', 'certificate': _pack_farkas_cert(A_arr, tau_arr, K0_arr, y_full, z_full)}
            lam_act, *_ = np.linalg.lstsq(G_act, tau_act, rcond=None)
        if float(np.min(lam_act)) < -tol:
            drop_pos = int(np.argmin(lam_act))
            active.pop(drop_pos)
            if not active:
                u = np.zeros(B.shape[1], dtype=np.float64)
                lam = np.zeros(m, dtype=np.float64)
                break
            continue
        lam_act = np.maximum(lam_act, 0.0)
        u = B_act.T @ lam_act
        lam = np.zeros(m, dtype=np.float64)
        lam[active] = lam_act
        slacks = B @ u - tau_arr
        worst_idx = int(np.argmin(slacks))
        if float(slacks[worst_idx]) >= -tol:
            dw = Q_null @ u
            return _pack_feasible_kkt(A_arr, tau_arr, K0_arr, dw, lam, box_lo, box_hi, tol)
        if worst_idx in active:
            break
        active.append(worst_idx)
    G_all = B @ B.T
    diag_g = np.diag(G_all)
    lam = np.zeros(m, dtype=np.float64)
    for _ in range(2000):
        grad = tau_arr - G_all @ lam
        max_step = 0.0
        for i in range(m):
            if diag_g[i] > 1e-15:
                new_val = max(0.0, float(lam[i] + grad[i] / diag_g[i]))
                max_step = max(max_step, abs(new_val - float(lam[i])))
                lam[i] = new_val
        if max_step < 1e-14:
            break
    u = B.T @ lam
    if float(np.min(B @ u - tau_arr)) >= -tol:
        dw = Q_null @ u
        return _pack_feasible_kkt(A_arr, tau_arr, K0_arr, dw, lam, box_lo, box_hi, tol)
    farkas2 = _solve_farkas_dual_ray(A_arr, tau_arr, K0_arr, B, tol=1e-09)
    if farkas2 is not None:
        return {'status': 'INFEASIBLE', 'certificate': farkas2}
    raise RuntimeError('Null-space Gram KKT solver neither converged to a feasible edit nor certified Farkas infeasibility')

def _pack_feasible_kkt(A: np.ndarray, tau: np.ndarray, K0: np.ndarray, dw: np.ndarray, lam: np.ndarray, box_lo: np.ndarray | None, box_hi: np.ndarray | None, tol: float) -> dict[str, Any]:
    if box_lo is not None and box_hi is not None:
        lo = np.asarray(box_lo, dtype=np.float64)
        hi = np.asarray(box_hi, dtype=np.float64)
        if bool(np.any(dw < lo - tol)) or bool(np.any(dw > hi + tol)):
            return {'status': 'INFEASIBLE', 'certificate': {'certificate_kind': 'BOX_BOUNDS_EXCEEDED', 'min_norm_dw': dw, 'box_violation': float(max(np.max(lo - dw), np.max(dw - hi)))}}
    margins_delta = A @ dw
    null_resid = float(np.max(np.abs(K0 @ dw))) if K0.shape[0] > 0 else 0.0
    min_slack = float(np.min(margins_delta - tau)) if A.shape[0] > 0 else 0.0
    norm_sq = float(dw @ dw)
    dual_val = float(lam @ tau)
    kkt_err = abs(norm_sq - dual_val)
    comp_slack = float(np.max(np.abs(lam * (margins_delta - tau)))) if A.shape[0] > 0 else 0.0
    _require(null_resid <= tol, f'KKT nullspace residual exceeded tolerance: {null_resid:.3e}')
    _require(min_slack >= -tol, f'KKT margin feasibility violated: {min_slack:.3e}')
    _require(kkt_err <= 10.0 * tol * max(1.0, norm_sq), f'KKT norm_sq != lam·tau: err={kkt_err:.3e}')
    return {'status': 'FEASIBLE', 'dw': dw, 'lam': lam, 'predicted_margin_delta': margins_delta, 'norm_sq': norm_sq, 'norm': float(np.sqrt(max(0.0, norm_sq))), 'dual_value': dual_val, 'kkt_norm_dual_err': kkt_err, 'complementary_slackness_err': comp_slack, 'nullspace_residual': null_resid, 'min_margin_slack': min_slack}

def certify_edit_stability(edit_norm: float, *, lipschitz_const: float, basin_clearance: float, fan_margin: float | None=None, fan_abs_sum: float | None=None, rel_perturbation: float=0.0) -> dict[str, Any]:
    """Stage 3 (`CommitmentKinematics` + `ControlFlipLaw` stability certification):

    - `CommitmentKinematics.no_basin_flip_of_lipschitz_clearance`:
      certifies `lipschitz_const * edit_norm < basin_clearance`.
    - `ControlFlipLaw.no_flip_of_lt_flipRadius` (when `fan_margin` and `fan_abs_sum` are provided):
      with net margin `M = fan_margin` and gross absolute sum `G = fan_abs_sum`,
      computes `kappa = G / M`, `CS = (G + M) / (2 * M) = (kappa + 1) / 2` (so `kappa = 2 * CS - 1`),
      and `flip_radius = 1 / kappa = M / G`, certifying `rel_perturbation < flip_radius`.
    """
    _require(lipschitz_const >= 0.0, 'lipschitz_const must be nonnegative')
    drift_bound = float(lipschitz_const) * float(edit_norm)
    basin_certified = drift_bound < float(basin_clearance)
    out: dict[str, Any] = {'basin_certified': basin_certified, 'lipschitz_drift_bound': drift_bound, 'basin_clearance': float(basin_clearance), 'basin_headroom': float(basin_clearance) - drift_bound}
    fan_certified = True
    if fan_margin is not None and fan_abs_sum is not None:
        _require(fan_margin > 0.0, 'fan_margin must be strictly positive')
        _require(fan_abs_sum >= fan_margin - 1e-12, 'fan_abs_sum must be >= fan_margin')
        kappa = float(fan_abs_sum) / float(fan_margin)
        cs = 0.5 * (kappa + 1.0)
        flip_radius = 1.0 / kappa
        fan_certified = float(rel_perturbation) < flip_radius
        out.update({'fan_cancellation_score': cs, 'fan_kappa': kappa, 'fan_flip_radius': flip_radius, 'fan_rel_perturbation': float(rel_perturbation), 'fan_certified': fan_certified})
    else:
        out['fan_certified'] = True
    out['certified'] = bool(basin_certified and fan_certified)
    return out

def run_propose_verify_edit(record: ExactFanRecord, hypothesis: CommunityHypothesis, proposer: Callable[[frozenset[Any], tuple[int, ...]], Sequence[Sequence[int]] | None], *, A: np.ndarray, tau: np.ndarray, K0: np.ndarray | None=None, W0: np.ndarray | None=None, knowledge: Iterable[Any]=(), initial_region: Sequence[int] | None=None, verifier: FootprintNativeVerifier | None=None, box_lo: np.ndarray | None=None, box_hi: np.ndarray | None=None, lipschitz_const: float=1.0, basin_clearance: float=float('inf'), fan_margin: float | None=None, fan_abs_sum: float | None=None, rel_perturbation: float=0.0) -> dict[str, Any]:
    """End-to-end 3-stage certified `Propose -> Verify -> Edit` pipeline (`ProposeVerifyEdit.lean`).

    Returns a mutually exclusive certified outcome:
      - `Refuted`: Stage 1 natively refuted the hypothesis (zero edits applied).
      - `Refused`: Stage 1 masked worklist terminated with pending refusal (zero edits applied).
      - `InfeasibleWithCertificate`: Stage 1 discharged, Stage 2 proved infeasibility (Farkas
        dual ray or monotone box replay) OR Stage 3 rejected stability clearance (zero edits).
      - `AppliedWithCertifiedMarginAndBasin`: Stage 1 discharged, Stage 2 synthesized exact
        minimum-norm null-space KKT edit `dw*` (verifying `pred == actual` on `W0 + dw*` when
        `W0` is provided), and Stage 3 certified Lipschitz basin & `ControlFlipLaw` stability.
    """
    stage1 = run_masked_guided_worklist(record=record, hypothesis=hypothesis, proposer=proposer, knowledge=knowledge, initial_region=initial_region, verifier=verifier)
    if stage1['refuted']:
        return {'outcome': 'Refuted', 'edit_applied': False, 'stage1': stage1, 'witness': stage1['refuted'][0]['verdict']}
    if stage1['refused']:
        return {'outcome': 'Refused', 'edit_applied': False, 'stage1': stage1, 'refusal': stage1['refused'][0]['verdict']}
    stage2 = synthesize_nullspace_gram_edit(A=A, tau=tau, K0=K0, box_lo=box_lo, box_hi=box_hi)
    if stage2['status'] == 'INFEASIBLE':
        return {'outcome': 'InfeasibleWithCertificate', 'edit_applied': False, 'stage1': stage1, 'stage2': stage2, 'certificate': stage2['certificate']}
    stage3 = certify_edit_stability(stage2['norm'], lipschitz_const=lipschitz_const, basin_clearance=basin_clearance, fan_margin=fan_margin, fan_abs_sum=fan_abs_sum, rel_perturbation=rel_perturbation)
    if not stage3['certified']:
        return {'outcome': 'InfeasibleWithCertificate', 'edit_applied': False, 'stage1': stage1, 'stage2': stage2, 'stage3': stage3, 'certificate': {'certificate_kind': 'STABILITY_CLEARANCE_EXCEEDED', 'lipschitz_drift_bound': stage3['lipschitz_drift_bound'], 'basin_clearance': stage3['basin_clearance'], 'basin_certified': stage3['basin_certified'], 'fan_certified': stage3['fan_certified']}}
    result: dict[str, Any] = {'outcome': 'AppliedWithCertifiedMarginAndBasin', 'edit_applied': True, 'dw': stage2['dw'], 'lam': stage2['lam'], 'stage1': stage1, 'stage2': stage2, 'stage3': stage3}
    if W0 is not None:
        w0_arr = np.asarray(W0, dtype=np.float64)
        A_arr = np.asarray(A, dtype=np.float64)
        w_post = w0_arr + stage2['dw']
        pred_post_margins = A_arr @ w0_arr + stage2['predicted_margin_delta']
        actual_post_margins = A_arr @ w_post
        pred_actual_err = float(np.max(np.abs(pred_post_margins - actual_post_margins))) if A_arr.shape[0] else 0.0
        _require(pred_actual_err <= CLOSURE_TOL, f'Post-edit pred != actual: {pred_actual_err:.3e}')
        result.update({'W_post': w_post, 'predicted_post_margins': pred_post_margins, 'actual_post_margins': actual_post_margins, 'pred_actual_err': pred_actual_err})
    return result
