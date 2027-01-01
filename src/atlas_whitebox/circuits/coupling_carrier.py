"""circuits/coupling_carrier.py -- THE COUPLING-CARRIER / INSTALLER DRAWER (s64).

THE DEBT THIS PAYS (napkin 28 s63, the CARRIER clause; the OWED_SURFACES_LEDGER engine-build row
minted from the [311] A1 root cause). [307] GRAFT and [310] COUPLING GATE derived a class carrier
(u^class_perp per layer) and a per-head key direction (v_h per mover), installed a rank-one Q x K
coupling gate through them, and banked ONLY SCALAR CERTIFICATES -- no carrier vector was ever
written to any artifact, and the installer was a CLOSURE (`_apply`) inside a monolithic `close()`.
So [311]'s freeze clause "the probe never re-derives the carrier, it loads and ties it" was
UNEXECUTABLE, and [311] amendment A1 had to acquire the carrier by re-derivation through the
producers' imported code and tie it to every banked scalar. This drawer makes that repair the
ENGINE'S capability instead of a probe's private act:

  * the producers' math lifted as clean library functions (provenance named per function);
  * the installer lifted OUT of the closure into `installer_update` / `install_coupling_gate`;
  * the ACQUIRE-AND-TIE contract lifted as a TYPED verifier (`verify_ties` /
    `verify_310_carrier_ties`) whose every row carries its own EXACTNESS TIER -- a 4-dp published
    floor is reported as a stated floor and is NEVER claimed as 0.0 (napkin 10 s62 / 10b: the
    convention rides beside the number).

PROVENANCE (napkin 5: copied from SOURCE CODE, never re-derived from a README). Every function
below names the producer file and function it was transcribed from, at atlas-whitebox:
  experiments/307-graft/probe_graft_stage1_307.py        -- `_ln1`, `_wq`, `_wk_bk`, `_consistency`
  experiments/310-coupling-gate/probe_couplinggate_stage1_310.py
                                                         -- `extract_item`, `orthogonalize`, and
                                                            the (1b)/(1c) carrier composition
                                                            left inline in `run()`
  experiments/310-coupling-gate/probe_couplinggate_stage2_310.py
                                                         -- the `close()` v_h derivation, the
                                                            lambda calibration, and the `_apply`
                                                            installer closure
  experiments/311-category-b/probe_catb_stage1_311.py    -- `acquire_carrier`'s tie table (A1.1),
                                                            the sign(-lambda) T_h convention
The compositions the producers left INLINE are re-expressed here over those transcribed atoms in
the producers' own iteration/reduction order -- the exact-0.0 ties depend on that order, so it is
part of the contract, not an implementation detail.

THE OBJECTS.
  u^c_perp(L)   the class-c retraction-seen residual direction at layer L, orthogonalized against
                the other classes' mean directions (lstsq) and normalized. The gate's Q-side
                CONDITION: the class noun cancels in d by construction, so the direction carries
                class-specific retraction processing, not class identity.
  v_h           the mean recorded-vs-current KEY difference at mover head h, normalized. The
                gate's K-side SPAN selector.
  lambda_h      the gate strength calibrated so the realized score change hits a target g at the
                roster median of the per-item q*k factor.
  T_h           the UNIT-STRENGTH installer direction: outer(u_L, v_h) * (-sign(lambda_h)),
                Frobenius-normalized. `installer_update` is |lambda_h| * T_h -- the actual weight
                delta written into `c_attn.weight[:, h*dh:(h+1)*dh]`.

EXACTNESS TIERS (the reason this drawer exists). A tie is a claim about how many digits survive
in the object being tied AGAINST. `verify_ties` carries `decimals=None` for an EXACT 0.0 tie (the
banked value is a full-precision JSON float) and `decimals=n` for a STATED n-DP FLOOR (the banked
value survives only to n places in printed stdout). The floor tier rounds the re-derived value to
n places BEFORE differencing; it certifies agreement to the published precision and asserts
NOTHING beyond it. An empty tie set is typed VOID_NO_ROWS and is FALSY -- a verifier that returned
green on zero rows would be the exact false-green this drawer was minted to kill.

Everything above `extract_carrier_inputs` is PURE-ARRAY: no model, no backend, no forward, no
torch import on those paths (the gate proves it by poison, napkin 20c).
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np
E = 768
DH = 64
NH = 12
MOVERS_310: Tuple[Tuple[int, int], ...] = ((10, 7), (9, 9), (11, 1), (11, 10), (10, 10))
LAYERS_310: Tuple[int, ...] = (9, 10, 11)
MOVER_LAYER_310: Dict[Tuple[int, int], int] = {(9, 9): 9, (10, 7): 10, (10, 10): 10, (11, 1): 11, (11, 10): 11}
CLASSES_310: Tuple[str, ...] = ('name', 'animal', 'color', 'number')
NULL_CLASSES_310: Tuple[str, ...] = ('animal', 'color', 'number')
G_GRAFT_310 = 12.0
UNIT_NORM_TOL = 1e-12
TIER_EXACT = 'EXACT 0.0'

def _floor_tier(decimals: int) -> str:
    return f'{int(decimals)}-DP PUBLISHED FLOOR'
BANKED_310: Dict[str, Any] = {'invariants': {9: {'retained': 0.6315001516288016, 'S_perp': 1.0, 'rho_Q': 7.726903625527345}, 10: {'retained': 0.7015068967547275, 'S_perp': 1.0, 'rho_Q': 13.424585826009842}, 11: {'retained': 0.7508765698329739, 'S_perp': 1.0, 'rho_Q': 29.674838998482965}}, 'lambda_banked': {(10, 7): -11.16632009211633, (9, 9): 26.719474142766185, (11, 1): -156.6158208309688, (11, 10): -2303.1864647059992, (10, 10): -134.2149698172728}, 'lambda_4dp': {(10, 7): -10.7516, (9, 9): 26.7195, (11, 1): -144.9193, (11, 10): -1331.7127, (10, 10): -125.7928}, 'median_qk_4dp': {(10, 7): -1.1161, (9, 9): 0.4491, (11, 1): -0.0828, (11, 10): -0.009, (10, 10): -0.0954}, 'cert_medians': {(10, 7): 11.967211220448707, (9, 9): 12.0, (11, 1): 12.005960030677178, (11, 10): 11.861260982187199, (10, 10): 11.979205358937548}, 'lambda_exact_anchor': (9, 9), 'margin_anchor': {'x': 'John', 'y': 'Mary', 'm_P1_edited': 3.3288244244154868}, 'g_graft': G_GRAFT_310, 'recons': 176, 'census': {'name': 24, 'animal': 24, 'number': 20, 'color': 20}}
CARRIER_BANK_SCHEMA = 'coupling_carrier/310/v1'

def consistency(ds: Sequence[np.ndarray]) -> Optional[float]:
    """S = ||sum d|| / sum ||d|| over item vectors; 1.0 = perfectly aligned.

    Transcribed from probe_graft_stage1_307.py::_consistency (VERBATIM, including the
    `None`-on-zero-denominator convention -- a typed nothing, never a 0/0)."""
    tot = np.linalg.norm(np.sum(ds, axis=0))
    den = float(np.sum([np.linalg.norm(d) for d in ds]))
    return float(tot / den) if den > 0 else None

def orthogonalize(v: np.ndarray, null_vs: Sequence[np.ndarray]) -> np.ndarray:
    """v minus its least-squares projection onto span(null_vs).

    Transcribed from probe_couplinggate_stage1_310.py::orthogonalize (VERBATIM; rcond=None). The
    COLUMN ORDER of `null_vs` is part of the contract: lstsq's residual is order-invariant in
    exact arithmetic but not bitwise, and the [310] ties are bitwise."""
    A = np.stack(list(null_vs), axis=1)
    coef, *_ = np.linalg.lstsq(A, v, rcond=None)
    return v - A @ coef

def carrier_invariants(*, projections: Sequence[float], activations_abs: Mapping[str, Sequence[float]], norm_v_perp: float, norm_target_raw: float, target_class: str, null_classes: Sequence[str]) -> Dict[str, Any]:
    """The three banked [310] carrier certificates, computed from the carrier's own projections.

    Transcribed from the (1b)/(1c) blocks of probe_couplinggate_stage1_310.py::run() (and the
    identical block in probe_couplinggate_stage2_310.py::close()), factored so that BANKED
    PROJECTIONS ALONE reproduce every invariant -- which is what lets the tie be re-verified
    offline from an artifact, with no model and no forward.

      retained  = ||v_perp|| / ||v_target_raw||     (the orthogonalization's surviving norm share)
      S_perp    = consistency of the per-item scalar projections d_i . u_hat (1.0 iff every item
                  projects with the same sign)
      rho_Q     = median|LN1(r_q^P1) . u_hat| over target items / the same over the pooled nulls
                  (the CONDITION-SELECTIVITY RATIO -- the gate's class selectivity at Q)

    Raises ValueError on an empty/non-finite input or a zero denominator: the numbers this feeds
    are tie targets, so a manufactured value here would be a silent false green."""
    projs = [float(p) for p in projections]
    if not projs:
        raise ValueError('EMPTY: no target-class projections (an invariant needs its items)')
    if not all((math.isfinite(p) for p in projs)):
        raise ValueError('NONFINITE: a target-class projection is not finite')
    if not math.isfinite(norm_v_perp) or not math.isfinite(norm_target_raw):
        raise ValueError('NONFINITE: carrier norms must be finite')
    if not norm_target_raw > 0.0:
        raise ValueError(f'ZERO DENOMINATOR: ||v_target_raw|| = {norm_target_raw!r}')
    missing = [k for k in (target_class, *null_classes) if k not in activations_abs]
    if missing:
        raise ValueError(f'MISSING CLASS: activations_abs lacks {missing}')
    tgt_act = [float(a) for a in activations_abs[target_class]]
    null_act = [float(a) for kl in null_classes for a in activations_abs[kl]]
    if not tgt_act or not null_act:
        raise ValueError('EMPTY: rho_Q needs both target and pooled-null activations')
    if not (all((math.isfinite(a) for a in tgt_act)) and all((math.isfinite(a) for a in null_act))):
        raise ValueError('NONFINITE: an activation magnitude is not finite')
    med_tgt = float(np.median(tgt_act))
    med_null = float(np.median(null_act))
    if not med_null > 0.0:
        raise ValueError(f'ZERO DENOMINATOR: pooled-null median activation = {med_null!r}')
    s_perp = consistency([np.array([p]) for p in projs])
    return {'retained': float(norm_v_perp / norm_target_raw), 'S_perp': s_perp, 'rho_Q': float(med_tgt / med_null), 'median_target_activation': med_tgt, 'median_null_activation': med_null, 'n_target_items': len(projs), 'n_null_activations': len(null_act), 'norm_v_perp': float(norm_v_perp), 'norm_target_raw': float(norm_target_raw), 'target_class': str(target_class), 'null_classes': [str(k) for k in null_classes]}

def class_carrier(d_by_class: Mapping[str, Sequence[np.ndarray]], ln_q1_by_class: Mapping[str, Sequence[np.ndarray]], *, target_class: str='name', null_classes: Sequence[str]=NULL_CLASSES_310) -> Dict[str, Any]:
    """u^target_perp for ONE layer, with its three invariants and the disclosed cross-class cosines.

    Transcribed from the (1b)/(1c) composition of probe_couplinggate_stage1_310.py::run(); the
    reduction order is the producers': per class, `np.sum(items, axis=0)` over the ROSTER's own
    item order, and the null means stacked in `null_classes` order. Pass the per-item d and
    LN1(r_q^P1) vectors for a single layer.

    Returns {u, retained, S_perp, rho_Q, cos, projections, activations_abs, ...} -- `projections`
    and `activations_abs` are the BANKABLE per-item grain that reproduces every invariant offline
    (napkin 12b: bank what regenerates the certificate, not just the certificate)."""
    if target_class not in d_by_class:
        raise ValueError(f'MISSING CLASS: d_by_class lacks target {target_class!r}')
    missing = [k for k in null_classes if k not in d_by_class]
    if missing:
        raise ValueError(f'MISSING CLASS: d_by_class lacks null classes {missing}')
    sums: Dict[str, np.ndarray] = {}
    for kl in (target_class, *null_classes):
        rows = [np.asarray(v, np.float64) for v in d_by_class[kl]]
        if not rows:
            raise ValueError(f'EMPTY: class {kl!r} carries no items')
        if not all((r.ndim == 1 and r.shape == rows[0].shape for r in rows)):
            raise ValueError(f'SHAPE: class {kl!r} d-vectors are not uniform 1-D')
        s = np.sum(rows, axis=0)
        if not np.isfinite(s).all():
            raise ValueError(f'NONFINITE: class {kl!r} d-sum carries a non-finite entry')
        if not float(np.linalg.norm(s)) > 0.0:
            raise ValueError(f'DEGENERATE: class {kl!r} d-sum has zero norm (no mean direction)')
        sums[kl] = s
    v_target_raw = sums[target_class]
    unit = {kl: sums[kl] / np.linalg.norm(sums[kl]) for kl in (target_class, *null_classes)}
    v_perp = orthogonalize(v_target_raw, [unit[kl] for kl in null_classes])
    n_perp = float(np.linalg.norm(v_perp))
    if not n_perp > 0.0:
        raise ValueError('DEGENERATE: the target direction lies entirely in the null-class span')
    u = v_perp / n_perp
    projections = [float(np.asarray(d, np.float64) @ u) for d in d_by_class[target_class]]
    activations_abs = {kl: [abs(float(np.asarray(a, np.float64) @ u)) for a in ln_q1_by_class[kl]] for kl in ln_q1_by_class}
    inv = carrier_invariants(projections=projections, activations_abs=activations_abs, norm_v_perp=n_perp, norm_target_raw=float(np.linalg.norm(v_target_raw)), target_class=target_class, null_classes=null_classes)
    cos = {f'{target_class}|{kl}': float(unit[target_class] @ unit[kl]) for kl in null_classes}
    return {'u': u, 'cos': cos, 'projections': projections, 'activations_abs': activations_abs, **inv}

def head_direction(kdiffs: Sequence[np.ndarray]) -> np.ndarray:
    """v_h = normalize(mean_i kdiff_i) -- the mover's mean recorded-vs-current key difference.

    Transcribed from probe_couplinggate_stage2_310.py::close() (`m = np.mean([...], axis=0);
    m / ||m||`), which is the [307] Stage-2 derivation it cites."""
    rows = [np.asarray(k, np.float64) for k in kdiffs]
    if not rows:
        raise ValueError('EMPTY: a head direction needs at least one kdiff')
    if not all((r.ndim == 1 and r.shape == rows[0].shape for r in rows)):
        raise ValueError('SHAPE: kdiff vectors are not uniform 1-D')
    m = np.mean(rows, axis=0)
    if not np.isfinite(m).all():
        raise ValueError('NONFINITE: the mean kdiff carries a non-finite entry')
    n = float(np.linalg.norm(m))
    if not n > 0.0:
        raise ValueError('DEGENERATE: the mean kdiff has zero norm')
    return m / n

def qk_factor(q_ln: np.ndarray, u: np.ndarray, k_span: np.ndarray, v: np.ndarray, dh: int=DH) -> float:
    """The per-item calibration factor (LN1(r_q).u)(k_span.v)/sqrt(dh) -- the gate's own realized
    score-change coefficient at unit strength.

    Transcribed from the lambda-calibration block of probe_couplinggate_stage2_310.py::close()."""
    qfac = float(np.asarray(q_ln, np.float64) @ np.asarray(u, np.float64))
    kfac = float(np.asarray(k_span, np.float64) @ np.asarray(v, np.float64))
    return qfac * kfac / np.sqrt(int(dh))

def calibrate_gate_strength(qk_factors: Sequence[float], *, g_target: float=G_GRAFT_310) -> Dict[str, Any]:
    """lambda = g_target / median_i(qk_factor_i) -- the PRE-POLISH strength [310] calibrated.

    Transcribed from probe_couplinggate_stage2_310.py::close(). This is the FORWARD ANCHOR the
    [311] A1.1 tie runs through: for the one head whose certification landed on g exactly, the
    polish factor was 1.0 and the banked lambda IS this value bitwise."""
    facs = [float(f) for f in qk_factors]
    if not facs:
        raise ValueError('EMPTY: calibration needs at least one q*k factor')
    if not all((math.isfinite(f) for f in facs)):
        raise ValueError('NONFINITE: a q*k factor is not finite')
    med = float(np.median(facs))
    if med == 0.0:
        raise ValueError('ZERO DENOMINATOR: the median q*k factor is exactly 0 (no strength is calibratable at this head)')
    return {'lambda': float(g_target) / med, 'median_qk_factor': med, 'n_items': len(facs), 'g_target': float(g_target)}

def _check_unit(name: str, x: np.ndarray, tol: float) -> np.ndarray:
    a = np.asarray(x, np.float64)
    if a.ndim != 1 or a.size == 0:
        raise ValueError(f'SHAPE: {name} must be a non-empty 1-D vector, got {a.shape}')
    if not np.isfinite(a).all():
        raise ValueError(f'NONFINITE: {name} carries a non-finite entry')
    n = float(np.linalg.norm(a))
    if abs(n - 1.0) > tol:
        raise ValueError(f"NOT UNIT: ||{name}|| = {n!r} (tol {tol:g}) -- the installer's strength lives in lambda, never in the carrier's length")
    return a

def installer_direction(u: np.ndarray, v: np.ndarray, lam: float, *, tol: float=UNIT_NORM_TOL) -> Dict[str, Any]:
    """T_h := normalize(outer(u, v) * (-sign(lambda))) -- the UNIT-STRENGTH installer direction.

    Transcribed from probe_catb_stage1_311.py::acquire_carrier (A1.1). The sign convention is
    load-bearing and is CARRIED, not absorbed: T_h points along the parameter-space update that
    INSTALLS the gate, so <-G, T_h> reads as pressure TOWARD the gate whatever the sign of the
    banked lambda. lambda == 0 has no direction and is a typed raise, never a silent zero."""
    ua = _check_unit('u', u, tol)
    va = _check_unit('v', v, tol)
    lam = float(lam)
    if not math.isfinite(lam):
        raise ValueError(f'NONFINITE: lambda = {lam!r}')
    if lam == 0.0:
        raise ValueError('DEGENERATE: lambda == 0 carries no installer direction (sign undefined)')
    sign = -float(np.sign(lam))
    M = np.outer(ua, va) * sign
    fro = float(np.linalg.norm(M))
    return {'T': M / fro, 'sign': sign, 'frobenius_pre_normalization': fro, 'frobenius': float(np.linalg.norm(M / fro)), 'shape': tuple(M.shape), 'lambda': lam}

def installer_update(u: np.ndarray, v: np.ndarray, lam: float, *, tol: float=UNIT_NORM_TOL) -> np.ndarray:
    """The rank-one weight delta the gate installer writes: (-lambda) * outer(u, v).

    Transcribed from the `_apply` CLOSURE inside probe_couplinggate_stage2_310.py::close() -- the
    closure this drawer exists to retire. Equals |lambda| * T_h up to the Frobenius normalization
    of T_h (both forms shipped so a caller can work in either)."""
    ua = _check_unit('u', u, tol)
    va = _check_unit('v', v, tol)
    lam = float(lam)
    if not math.isfinite(lam):
        raise ValueError(f'NONFINITE: lambda = {lam!r}')
    return np.outer(ua, va) * -lam

def tie_row(obj: str, invariant: str, banked: float, rederived: float, *, decimals: Optional[int]=None) -> Dict[str, Any]:
    """One tie row with its own EXACTNESS TIER.

    `decimals=None` -> the banked value is full precision, so the residual is differenced raw and
    the row claims EXACT 0.0. `decimals=n` -> the banked value survives only to n printed places,
    so the re-derived value is ROUNDED TO n PLACES FIRST and the row claims agreement to that
    STATED FLOOR and nothing more (napkin 10b: the convention rides beside the number). Every
    public field is populated on every row -- there is no path that returns a partial row."""
    b, r = (float(banked), float(rederived))
    if not (math.isfinite(b) and math.isfinite(r)):
        raise ValueError(f'NONFINITE tie row {obj!r}/{invariant!r}: banked={b!r} rederived={r!r}')
    if decimals is None:
        residual = r - b
        tier = TIER_EXACT
        compared = r
    else:
        d = int(decimals)
        if d < 0:
            raise ValueError(f'decimals must be >= 0, got {d}')
        compared = round(r, d)
        residual = compared - b
        tier = _floor_tier(d)
    return {'object': str(obj), 'invariant': str(invariant), 'banked': b, 'rederived': r, 'compared': float(compared), 'residual': float(residual), 'decimals': None if decimals is None else int(decimals), 'tier': tier, 'claims_exact_zero': decimals is None, 'tied': residual == 0.0}

def verify_ties(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """The typed verdict over a tie set (napkin 20c ASSERT-THE-TYPE: status + counts + the failing
    rows, every field populated on every path).

    status is one of:
      TIED            every row's residual is exactly 0.0 at its own declared tier
      UNTIED          at least one row missed its tier (`failures` names which)
      VOID_NO_ROWS    the tie set is EMPTY -- FALSY, never green. A verifier that returned a pass
                      on zero rows is the false green this drawer was minted to kill: [310] banked
                      scalars only, so [311]'s "load and tie the carrier" had nothing to tie and
                      would have sailed through a count-free check.
    `all_tied` is the boolean a caller should branch on; it is False for VOID_NO_ROWS."""
    rs = [dict(r) for r in rows]
    for i, r in enumerate(rs):
        for f in ('object', 'invariant', 'banked', 'rederived', 'residual', 'tier', 'tied', 'claims_exact_zero', 'decimals'):
            if f not in r:
                raise ValueError(f'MALFORMED tie row {i}: field {f!r} missing (build rows with tie_row -- a partial row cannot be typed)')
    n_exact = sum((1 for r in rs if r['claims_exact_zero']))
    n_floor = len(rs) - n_exact
    failures = [r for r in rs if not r['tied']]
    if not rs:
        status, all_tied = ('VOID_NO_ROWS', False)
    elif failures:
        status, all_tied = ('UNTIED', False)
    else:
        status, all_tied = ('TIED', True)
    return {'status': status, 'all_tied': all_tied, 'n_rows': len(rs), 'n_tied': len(rs) - len(failures), 'n_untied': len(failures), 'n_exact_tier': n_exact, 'n_floor_tier': n_floor, 'tiers': sorted({r['tier'] for r in rs}), 'rows': rs, 'failures': failures, 'worst_residual': max((abs(r['residual']) for r in rs)) if rs else None}

def format_tie_table(result: Mapping[str, Any]) -> str:
    """The tie table as the producers print it (object / invariant / banked / re-derived /
    residual / TIER), one row per line. The TIER column is not decoration: it is the claim."""
    head = f"    {'object':<12} {'invariant':<38} {'banked':>18} {'re-derived':>20} {'resid':>10}  TIER"
    lines = [head]
    for r in result['rows']:
        lines.append(f"    {r['object']:<12} {r['invariant']:<38} {r['banked']:>18.10g} {r['rederived']:>20.16g} {r['residual']:>10.3g}  {r['tier']}{('' if r['tied'] else '  <-- FAIL')}")
    lines.append(f"    -> {result['status']}: {result['n_tied']}/{result['n_rows']} tied ({result['n_exact_tier']} at EXACT 0.0, {result['n_floor_tier']} at a stated floor; no tie above its tier is claimed)")
    return '\n'.join(lines)

def verify_310_carrier_ties(invariants: Mapping[int, Mapping[str, float]], lambda_init: Mapping[Tuple[int, int], float], *, banked: Mapping[str, Any]=BANKED_310, layers: Sequence[int]=LAYERS_310, movers: Sequence[Tuple[int, int]]=MOVERS_310) -> Dict[str, Any]:
    """THE [311] A1.1 TIE SET, lifted: 14 rows tying a re-derived carrier to every banked [310]
    scalar certificate, each at its own tier.

      9 rows   u(L) for L in layers x {retained, S_perp, rho_Q}   -> EXACT 0.0 (stage1 JSON floats)
      1 row    v(exact anchor) via its forward anchor lambda      -> EXACT 0.0 (the head whose
               certification landed on g exactly, so its banked lambda is its pre-polish lambda)
      4 rows   v(other movers) lambda vs close_stdout             -> STATED 4-DP FLOOR

    `invariants` = {L: {retained, S_perp, rho_Q}} and `lambda_init` = {(L,h): pre-polish lambda},
    both as produced by `class_carrier` / `calibrate_gate_strength`. Adds a SIGN-CONSISTENCY check
    across the polish rounds (a lambda that flipped sign between calibration and the banked polish
    would tie at 4 dp only by accident and must halt) -- reported as its own typed field, and
    folded into `all_tied` so a sign flip cannot pass."""
    rows: List[Dict[str, Any]] = []
    for L in layers:
        if L not in invariants:
            raise ValueError(f'MISSING LAYER: re-derived invariants lack L{L}')
        for key in ('retained', 'S_perp', 'rho_Q'):
            rows.append(tie_row(f'u(L{L})', key, banked['invariants'][L][key], invariants[L][key], decimals=None))
    anchor = tuple(banked['lambda_exact_anchor'])
    for mv in movers:
        mv = tuple(mv)
        if mv not in lambda_init:
            raise ValueError(f'MISSING MOVER: re-derived lambda lacks {mv}')
        if mv == anchor:
            rows.append(tie_row(f'v{mv}', 'lambda forward anchor (unpolished)', banked['lambda_banked'][mv], lambda_init[mv], decimals=None))
        else:
            rows.append(tie_row(f'v{mv}', 'lambda vs close_stdout (pre-polish)', banked['lambda_4dp'][mv], lambda_init[mv], decimals=4))
    res = verify_ties(rows)
    signs = {tuple(mv): {'lambda_init': float(lambda_init[tuple(mv)]), 'lambda_banked': float(banked['lambda_banked'][tuple(mv)]), 'consistent': bool(np.sign(lambda_init[tuple(mv)]) == np.sign(banked['lambda_banked'][tuple(mv)]))} for mv in movers}
    sign_ok = all((s['consistent'] for s in signs.values()))
    res['sign_consistency'] = {'all_consistent': bool(sign_ok), 'per_head': signs, 'n_flipped': int(sum((1 for s in signs.values() if not s['consistent'])))}
    res['all_tied'] = bool(res['all_tied'] and sign_ok)
    if res['status'] == 'TIED' and (not sign_ok):
        res['status'] = 'UNTIED'
        res['failures'] = res['failures'] + [{'object': f'v{mv}', 'invariant': 'lambda sign across polish rounds', 'banked': signs[tuple(mv)]['lambda_banked'], 'rederived': signs[tuple(mv)]['lambda_init'], 'compared': float('nan'), 'residual': float('nan'), 'decimals': None, 'tier': 'SIGN', 'claims_exact_zero': False, 'tied': False} for mv in movers if not signs[tuple(mv)]['consistent']]
        res['n_untied'] = len(res['failures'])
        res['n_tied'] = res['n_rows'] - res['n_untied']
    return res

def ln1(model, L: int, x: np.ndarray) -> np.ndarray:
    """The layer's ln_1 applied exactly (gamma/beta/eps from the model), numpy fp64.

    Transcribed from probe_graft_stage1_307.py::_ln1 (VERBATIM)."""
    blk = model.transformer.h[L]
    g = blk.ln_1.weight.detach().double().numpy()
    b = blk.ln_1.bias.detach().double().numpy()
    eps = float(model.config.layer_norm_epsilon)
    x = np.asarray(x, np.float64)
    mu = x.mean()
    v = ((x - mu) ** 2).mean()
    return (x - mu) / np.sqrt(v + eps) * g + b

def wq(model, L: int, h: int, dh: int=DH) -> np.ndarray:
    """The head's Q block of c_attn.weight. From probe_graft_stage1_307.py::_wq (VERBATIM)."""
    W = model.transformer.h[L].attn.c_attn.weight.detach().double().numpy()
    return W[:, h * dh:(h + 1) * dh]

def wk_bk(model, L: int, h: int, dh: int=DH, n_embd: int=E) -> Tuple[np.ndarray, np.ndarray]:
    """The head's K block + bias. From probe_graft_stage1_307.py::_wk_bk (VERBATIM)."""
    W = model.transformer.h[L].attn.c_attn.weight.detach().double().numpy()
    b = model.transformer.h[L].attn.c_attn.bias.detach().double().numpy()
    return (W[:, n_embd + h * dh:n_embd + (h + 1) * dh], b[n_embd + h * dh:n_embd + (h + 1) * dh])

def extract_carrier_inputs(model, tok, roster: Mapping[str, Any], *, layers: Sequence[int]=LAYERS_310, movers: Sequence[Tuple[int, int]]=MOVERS_310, target_class: str='name', dh: int=DH, n_embd: int=E, recon_forward=None) -> Dict[str, Any]:
    """The full from-weights extraction the carrier derivation consumes, over a [304]-shaped roster.

    Transcribed from probe_couplinggate_stage1_310.py::extract_item plus the name-internals block
    of probe_couplinggate_stage2_310.py::close() (== probe_catb_stage1_311.py's
    extract_name_internals). Iteration order is the ROSTER's own `classes.items()` order, and the
    d/ln_q1/ln_q2 arrays are appended in that order -- the exact-0.0 ties depend on it.

    A READ, not an intervention: two recon_forward passes per item (P1 and P2), every quantity
    recomputed from the weights; nothing hooked, ablated, or patched.

    Returns {d_by_class, ln_q1_by_class, ln_q2_by_class, key_internals, recons, census} where
    `d_by_class[kl][L]` is the per-item list at layer L and `key_internals[f"{x}__{y}"]` carries
    the target-class p1/positions/rq/kspan/kdiff the calibration needs."""
    if recon_forward is None:
        from ..backends.gpt2 import recon_forward as _rf
        recon_forward = _rf
    wpe = model.transformer.wpe.weight.detach().double().numpy()
    d_by_class: Dict[str, Dict[int, List[np.ndarray]]] = {}
    lq1: Dict[str, Dict[int, List[np.ndarray]]] = {}
    lq2: Dict[str, Dict[int, List[np.ndarray]]] = {}
    key_internals: Dict[str, Dict[str, Any]] = {}
    recons = 0
    for klass, cd in roster['classes'].items():
        noun = roster['class_noun'][klass]
        d_by_class[klass] = {L: [] for L in layers}
        lq1[klass] = {L: [] for L in layers}
        lq2[klass] = {L: [] for L in layers}
        for it in cd['items']:
            x, y = (it['x'], it['y'])
            p1 = tok.encode(roster['template']['P1'].format(v=noun, x=x, y=y))
            p2 = tok.encode(roster['template']['P2'].format(v=noun, y=y))
            inn1 = recon_forward(model, p1)[3]
            inn2 = recon_forward(model, p2)[3]
            recons += 2
            q1, q2 = (len(p1) - 1, len(p2) - 1)
            dwpe = wpe[q1] - wpe[q2]
            for L in layers:
                r1L = np.asarray(inn1[L]['resid_in'], np.float64)
                r2L = np.asarray(inn2[L]['resid_in'], np.float64)
                d_by_class[klass][L].append(r1L[q1] - r2L[q2] - dwpe)
                lq1[klass][L].append(ln1(model, L, r1L[q1]))
                lq2[klass][L].append(ln1(model, L, r2L[q2]))
            if klass == target_class:
                x_id, y_id = (tok.encode(' ' + x)[0], tok.encode(' ' + y)[0])
                x_pos = [p for p, t in enumerate(p1) if t == x_id]
                y_pos = [p for p, t in enumerate(p1) if t == y_id]
                if not x_pos or not y_pos:
                    raise ValueError(f'POSITION NOT FOUND: {klass}/{x}->{y} span or current token absent from the P1 encoding')
                rec: Dict[str, Any] = {'p1': p1, 'q1': q1, 'ps': x_pos[0], 'pc': y_pos[-1]}
                for L in layers:
                    r1L = np.asarray(inn1[L]['resid_in'], np.float64)
                    rec[f'rq_{L}'] = r1L[q1]
                    for Lh, h in movers:
                        if Lh != L:
                            continue
                        Wk, bk = wk_bk(model, L, h, dh=dh, n_embd=n_embd)
                        k_span = ln1(model, L, r1L[rec['ps']]) @ Wk + bk
                        k_cur = ln1(model, L, r1L[rec['pc']]) @ Wk + bk
                        rec[f'kspan_{L}_{h}'] = k_span
                        rec[f'kdiff_{L}_{h}'] = k_span - k_cur
                key_internals[f'{x}__{y}'] = rec
    census = {kl: len(cd['items']) for kl, cd in roster['classes'].items()}
    return {'d_by_class': d_by_class, 'ln_q1_by_class': lq1, 'ln_q2_by_class': lq2, 'key_internals': key_internals, 'recons': recons, 'census': census, 'layers': [int(L) for L in layers], 'movers': [tuple(m) for m in movers], 'target_class': str(target_class)}

def derive_310_carrier(model, tok, roster: Mapping[str, Any], *, layers: Sequence[int]=LAYERS_310, movers: Sequence[Tuple[int, int]]=MOVERS_310, target_class: str='name', null_classes: Sequence[str]=NULL_CLASSES_310, g_target: float=G_GRAFT_310, lambda_for_sign: Optional[Mapping[Tuple[int, int], float]]=None, dh: int=DH, n_embd: int=E, recon_forward=None) -> Dict[str, Any]:
    """THE ONE-CALL ACQUISITION: extraction -> u per layer + invariants -> v_h per mover ->
    pre-polish lambda -> T_h. The library replacement for probe_catb_stage1_311.py's private
    `acquire_carrier` (A1.1) and for [310]'s inline `close()` composition.

    `lambda_for_sign` supplies the BANKED (post-polish) lambda whose sign carries the installer
    direction, exactly as [311] does; default is the [310] bank. Pass the pre-polish dict itself to
    derive T from an uncalibrated carrier.

    Returns {u, invariants, projections, activations_abs, v, qk_factors, lambda_init, lambda_sign,
    T, extraction} -- everything the tie set and the re-bank consume."""
    ext = extract_carrier_inputs(model, tok, roster, layers=layers, movers=movers, target_class=target_class, dh=dh, n_embd=n_embd, recon_forward=recon_forward)
    u: Dict[int, np.ndarray] = {}
    invariants: Dict[int, Dict[str, float]] = {}
    projections: Dict[int, List[float]] = {}
    activations: Dict[int, Dict[str, List[float]]] = {}
    norms: Dict[int, Dict[str, float]] = {}
    cosines: Dict[int, Dict[str, float]] = {}
    for L in layers:
        c = class_carrier({kl: ext['d_by_class'][kl][L] for kl in ext['d_by_class']}, {kl: ext['ln_q1_by_class'][kl][L] for kl in ext['ln_q1_by_class']}, target_class=target_class, null_classes=null_classes)
        u[L] = c['u']
        invariants[L] = {'retained': c['retained'], 'S_perp': c['S_perp'], 'rho_Q': c['rho_Q']}
        projections[L] = c['projections']
        activations[L] = c['activations_abs']
        norms[L] = {'v_perp': c['norm_v_perp'], 'target_raw': c['norm_target_raw']}
        cosines[L] = c['cos']
    items = roster['classes'][target_class]['items']
    keys = [f"{it['x']}__{it['y']}" for it in items]
    v: Dict[Tuple[int, int], np.ndarray] = {}
    facs: Dict[Tuple[int, int], List[float]] = {}
    lam_init: Dict[Tuple[int, int], float] = {}
    for L, h in movers:
        v[L, h] = head_direction([ext['key_internals'][k][f'kdiff_{L}_{h}'] for k in keys])
        facs[L, h] = [qk_factor(ln1(model, L, ext['key_internals'][k][f'rq_{L}']), u[L], ext['key_internals'][k][f'kspan_{L}_{h}'], v[L, h], dh=dh) for k in keys]
        lam_init[L, h] = calibrate_gate_strength(facs[L, h], g_target=g_target)['lambda']
    lam_sign = dict(lambda_for_sign) if lambda_for_sign is not None else dict(BANKED_310['lambda_banked'])
    T = {mv: installer_direction(u[mv[0]], v[mv], lam_sign[mv]) for mv in (tuple(m) for m in movers)}
    return {'u': u, 'invariants': invariants, 'projections': projections, 'activations_abs': activations, 'norms': norms, 'cosines': cosines, 'v': v, 'qk_factors': facs, 'lambda_init': lam_init, 'lambda_sign': lam_sign, 'T': T, 'extraction': {k: ext[k] for k in ('recons', 'census', 'layers', 'movers', 'target_class')}, 'g_target': float(g_target)}

def install_coupling_gate(model, u_by_layer: Mapping[int, np.ndarray], v_by_head: Mapping[Tuple[int, int], np.ndarray], lam_by_head: Mapping[Tuple[int, int], float], *, dh: int=DH, inplace: bool=False, dtype=None):
    """THE INSTALLER, lifted out of the closure. Writes (-lambda_h) * outer(u_L, v_h) into each
    mover's Q block of `c_attn.weight` and returns the edited model.

    Transcribed from the `_apply` closure inside probe_couplinggate_stage2_310.py::close() (and
    the identical block in probe_catb_stage1_311.py::reconstruct_theta_edit). [310] hardcoded
    `dtype=torch.float64` against an fp64-upcast model; the default here takes the TARGET SLICE's
    own dtype, which is float64 on that path -- bitwise identical there, and correct elsewhere.
    Pass `dtype=` to force. `inplace=False` deep-copies (the [310] behavior: theta is never
    mutated, so a paired read against the unedited model stays available)."""
    import copy as _copy
    torch = _wb_import_optional('torch', extra='torch')
    ed = model if inplace else _copy.deepcopy(model)
    with torch.no_grad():
        for mv in lam_by_head:
            L, h = tuple(mv)
            block = ed.transformer.h[L].attn.c_attn.weight[:, h * dh:(h + 1) * dh]
            upd = installer_update(u_by_layer[L], v_by_head[tuple(mv)], lam_by_head[mv])
            block += torch.as_tensor(upd, dtype=block.dtype if dtype is None else dtype)
    return ed
