"""recovered/behaviors.py -- BEHAVIOR PREDICATES OVER LOGIT ENCLOSURES (2026-10-31).

The field reports a language model's behavior -- indirect-object identification, greater-than, induction -- as a
sample average of a logit statistic. The instrument's statement is a verdict per member of a DECLARED input family:
the behavior's predicate on the next-token logits at the read position, decided on an enclosure of those logits.
This module owns the predicates and their composition with the enclosures the backends produce
(`affine.enclose_affine`, the box composer's `enclose_float`); `--recovered-behaviors-check` gates it on planted
ground truth.

THE ENCLOSURE A PREDICATE READS. `RelBox(lo, hi)`: for the true logit vector l there is ONE real s with
lo_u <= l_u - s <= hi_u for every token u -- a box up to a common shift. Every predicate here is invariant under a
common score shift (FM.100-101's cells, FM.109-110's exponential-sum walls), so s is never needed. Sources:
  `RelBox.from_margins(mlo, mhi, ref)` -- the FM.19 pair-margin enclosures m_u = l_ref - l_u in [mlo_u, mhi_u] that
      the backends return against every token: l_u - l_ref in [-mhi_u, -mlo_u], the reference's own entry exactly 0
      (s = l_ref; the backends' +inf / -inf sentinel at the reference replaced; a NaN margin becomes [-inf, inf]).
      Each margin was read as a form with its shared symbols cancelled, so the box is tight along every pair through
      the reference and looser along the others.
  `RelBox.point(logits)` -- float logits read as the exact rationals they are (lo = hi, s = 0).

THE PREDICATES (kind `logit-box-predicate`: the predicate holds -- or, with `side="fails"`, fails -- for EVERY logit
vector in the box; each emits every value it compares, as exact rationals; a non-finite bound it reads is refused,
`nonfinite-logit-bound`):
  pair(a, b)       l_a > l_b. Emits pair_lo = lo_a - hi_b and pair_hi = hi_a - lo_b exactly; holds iff pair_lo > 0,
                   fails iff pair_hi <= 0.
  top1(t)          l_t > l_u for every u != t. Strict, so a verdict either way is valid under FM.101's
                   lowest-index tie ownership. Emits top1_lo = lo_t - max_{u != t} hi_u and top1_hi = hi_t -
                   max_{u != t} lo_u, with the rivals attaining them; holds iff top1_lo > 0, fails iff top1_hi <= 0.
  set_mass(A, B)   sum_{a in A} e^{l_a} > sum_{b in B} e^{l_b}, i.e. P(A) > P(B) under the softmax of ANY token set
                   containing A u B (the normalizer cancels): FM.110's exponential-sum inequality, A and B disjoint and
                   nonempty. A sum of exponentials increases in each argument, so on the box the left side is least at
                   lo_A and the right side greatest at hi_B. After a float shift m (each difference rounded outward),
                   every e^x is enclosed by the kernel's range-reduced exp (`composer._exp_bounds`, its constants'
                   verdicts taken into the ledger) and the sums by the gamma_n bound (`composer._nsum`), downward for
                   A and upward for B. Emits mass_A_lo, mass_B_hi (both scaled by e^-m; `shift` = m), gap_lo = their
                   exact difference and ratio_lo = their exact quotient; holds iff gap_lo > 0. The fails side reads the
                   opposite corners (mass_A_hi at hi_A, mass_B_lo at lo_B) and fails iff gap_hi = mass_A_hi -
                   mass_B_lo <= 0.

THE BEHAVIOR CERTIFICATE (`behavior_verdict`, `behavior_from_affine`): a predicate on the margins one backend returned
for one declared input set, with that enclosure's soundness conditions decisive beside it: every margin the predicate
reads finite, every component verdict in the enclosure's ledger holding, the affine backend's premise (Z0) named, and
for N the class's premises emitted. Kind `behavior-predicate` (F_R, the real program) or `native-behavior-predicate`
(every member of the native class N, conditional on its premises). A non-finite margin the predicate reads is a
RESULT: the verdict FAILS with the count emitted (`nonfinite_used_margins`), the predicate not evaluated.

THE REAL PROGRAM FROM THE NATIVE ENCLOSURE (`behavior_from_affine(..., real_from_native=True)`): in the recon64
dialect each native form holds F_R's value at its wire, so an N enclosure decides the F_R verdict on the same input
set with no second run. The js32 dialect is refused (`js32-store-not-real`: its store collapses a coordinate to a
binary32 value F_R does not take).

THE SHARED CAUSAL PREFIX (`enclose_affine_positions`): on a causal net ONE affine composition of a sequence encloses
the member whose prefix ends at each read position t, in both semantics, each read against its own reference; a
bidirectional net is refused (`prefix-needs-causal`). It composes with the affine backend's FROZEN PREFIX (`frozen`,
`prefix_kv`: positions 0..s-1 not carried, their keys and values a point run's record of that prefix).

THE REVERSE BOUND AS A BACKEND (`behavior_from_reverse`; lane BR): the every-token margin enclosure of any generation
of `reverse.certify_reverse` (the family `certificates.REVERSE`: RV, RX, RV3, LL, both semantics) is ONE `RelBox`
(`from_margins(lower, upper, top)`), and every predicate here reads it whatever the certificate's own top-1 verdict
says. Decisive beside the predicate: the certificate's component verdicts hold, every margin read is finite, (Z0)
named; for N the declared class is the one the certificate ran (its premises compared). A certificate read in the
other semantics is refused (`reverse-semantics`); `real_from_native=True` reads an N certificate as F_R's (F_R is the
execution with every contact zero, inside N's ball); js32 is refused as for the affine backend. A consumer grouped by
the decision functional (the adjoint of LSE_A - LSE_B) needs a general final functional in `reverse.adjoint_bound`;
it is named, not built.

THE MEMBER RECORD AND THE FAMILY VERDICT (`declare_family`, `member_record`, `check_member_record`,
`family_verdict`). A declared sub-family is a finite list of members (key, token ids, read position, predicate) with
the sha256 of its canonical JSON. A member record cites one certificate run on one member (the declaration digest,
the member, the semantics and method, the served token, the box's sha256, the certificate's kind and emitted values,
the weights snapshot, its claimed sides, its own digest). `check_member_record` (kind `behavior-member-record`) emits
each comparison against the declaration and the declared snapshot, then RE-DECIDES
the declared predicate on the stored box, both sides, from the stored certificate values (a claim its box does not
re-derive is a forgery). `family_verdict` (kind `behavior-family-verdict`) decides every declared member from intact,
current records (the F_R family reads N's records as F_R's), refuses on a missing, undecided, contradictory, forged,
stale, mismatched or stray record, and claims `holds`, `fails` or `decided`. A family with one uncertified member is
refused, whatever the others say.

The soundness of each step (the predicates on the box, real-from-native for both backends, the shared prefix, the
reverse box, the re-decision): `mechanics/developments/RECOVERED_COMPUTATION_CORE_PROOFS.md` T9.

BLIND CLASS. A verdict proves its predicate about the numbers it was handed; that the margins are the declared
member's (the weights, the token ids, the read position, the reference) is the caller's binding. A
`logit-box-predicate` on a recon's float logits is the native program's decision on that member, not a certificate
of F_R or of N.
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import hashlib
import json
from dataclasses import dataclass
from fractions import Fraction
import numpy as np
from . import affine as AF
from . import composer as CP
REVERSE_KINDS = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'REVERSE_KINDS', extra='optional')
Refusal = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Refusal', extra='optional')
Verdict = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Verdict', extra='optional')
decide = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'decide', extra='optional')
_INF = np.inf
SIDES = ('holds', 'fails')

def _fq(x) -> Fraction:
    """A finite float as the exact rational it is."""
    x = float(x)
    if not np.isfinite(x):
        raise Refusal('nonfinite-logit-bound', repr(x))
    return Fraction(x)

def _side(side):
    if side not in SIDES:
        raise Refusal('predicate-side', f"{side!r}; known: {', '.join(SIDES)}")
    return side

@dataclass(frozen=True)
class RelBox:
    """lo [V], hi [V] floats: for the true logits l there is one real s with lo <= l - s <= hi. `ref`: the token the
    box was read against (its entry exactly 0), or None."""
    lo: np.ndarray
    hi: np.ndarray
    ref: int | None = None

    def __post_init__(self):
        lo, hi = (np.asarray(self.lo), np.asarray(self.hi))
        if lo.ndim != 1 or lo.shape != hi.shape or lo.size == 0:
            raise Refusal('shape', 'a logit box is two equal nonempty vectors')
        if np.isnan(lo).any() or np.isnan(hi).any():
            raise Refusal('nan-input', 'a logit box bound is NaN')
        if np.any(lo > hi):
            raise Refusal('bad-box', f'lo > hi at {int(np.argmax(lo > hi))}')

    @property
    def V(self) -> int:
        return int(self.lo.shape[0])

    @staticmethod
    def point(logits) -> 'RelBox':
        """Float logits read exactly: the box is the one vector."""
        lg = np.array(logits, dtype=np.float64)
        return RelBox(lg, lg.copy(), None)

    @staticmethod
    def from_margins(mlo, mhi, ref: int) -> 'RelBox':
        """From pair-margin enclosures m_u = l_ref - l_u in [mlo_u, mhi_u]: l_u - l_ref in [-mhi_u, -mlo_u]; the
        reference's entry exactly 0 (whatever sentinel the backend left there); a NaN margin the whole line."""
        mlo, mhi = (np.asarray(mlo, np.float64), np.asarray(mhi, np.float64))
        bad = np.isnan(mlo) | np.isnan(mhi)
        lo, hi = (np.where(bad, -_INF, -mhi), np.where(bad, _INF, -mlo))
        ref = int(ref)
        lo[ref] = hi[ref] = 0.0
        return RelBox(lo, hi, ref)

def pair(box: RelBox, a: int, b: int, side: str='holds', claims=()) -> Verdict:
    """l_a > l_b on every vector of the box (side "holds"), or l_a <= l_b on every one (side "fails")."""
    a, b = (int(a), int(b))
    if a == b:
        raise Refusal('pair-same-token', str(a))
    lo_ab = _fq(box.lo[a]) - _fq(box.hi[b])
    hi_ab = _fq(box.hi[a]) - _fq(box.lo[b])
    em = {'pair_lo': lo_ab, 'pair_hi': hi_ab, 'token_a': Fraction(a), 'token_b': Fraction(b)}
    claim = ('l_a > l_b on the box', 'pair_lo', '>', 0) if _side(side) == 'holds' else ('l_a <= l_b on the box', 'pair_hi', '<=', 0)
    return decide('logit-box-predicate', f'pair: logit {a} over logit {b} ({side})', em, [claim, *claims])

def top1(box: RelBox, t: int, side: str='holds', claims=()) -> Verdict:
    """l_t > l_u for every u != t on every vector of the box (side "holds"); some u with l_u >= l_t on every vector
    (side "fails", by one rival u with lo_u >= hi_t)."""
    t = int(t)
    if box.V < 2:
        raise Refusal('shape', 'top-1 needs two tokens')
    hi = np.array(box.hi, np.float64)
    hi[t] = -_INF
    u = int(np.argmax(hi))
    lo = np.array(box.lo, np.float64)
    lo[t] = -_INF
    w = int(np.argmax(lo))
    em = {'top1_lo': _fq(box.lo[t]) - _fq(hi[u]), 'top1_hi': _fq(box.hi[t]) - _fq(lo[w]), 'rival_at_lo': Fraction(u), 'rival_at_hi': Fraction(w), 'target': Fraction(t)}
    claim = ('the target strictly above every other token on the box', 'top1_lo', '>', 0) if _side(side) == 'holds' else ('some token at or above the target on the box', 'top1_hi', '<=', 0)
    return decide('logit-box-predicate', f'top-1: token {t} against all {box.V} ({side})', em, [claim, *claims])

def _sets(A, B, V):
    A, B = (np.unique(np.asarray(A, np.int64)), np.unique(np.asarray(B, np.int64)))
    if A.size == 0 or B.size == 0 or np.intersect1d(A, B).size:
        raise Refusal('set-mass-sets', 'A and B must be nonempty and disjoint')
    if min(A.min(), B.min()) < 0 or max(A.max(), B.max()) >= V:
        raise Refusal('set-mass-sets', 'a token outside the vocabulary')
    return (A, B)

def set_mass(box: RelBox, A, B, side: str='holds', ledger=None, claims=()) -> Verdict:
    """sum_A e^{l} > sum_B e^{l} on every vector of the box (side "holds"), or sum_A <= sum_B on every one (side
    "fails"). The exp constants' verdicts enter `ledger` (a fresh one when None) and are decisive."""
    A, B = _sets(A, B, box.V)
    led = ledger if ledger is not None else CP.Ledger()
    n0 = len(led.failed)
    C = CP._float_constants(led)
    holds = _side(side) == 'holds'
    xa = np.asarray(box.lo if holds else box.hi, np.float64)[A]
    xb = np.asarray(box.hi if holds else box.lo, np.float64)[B]
    if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(xb))):
        raise Refusal('nonfinite-logit-bound', 'a set-mass corner is not finite')
    m = float(max(np.max(xa), np.max(xb)))
    if holds:
        ea = CP._exp_bounds(CP._dn(xa - m), C)[0]
        eb = CP._exp_bounds(CP._up(xb - m), C)[1]
        sa, sb = (float(CP._nsum(ea, False)), float(CP._nsum(eb, True)))
        em = {'mass_A_lo': Fraction(sa), 'mass_B_hi': Fraction(sb)}
        em['gap_lo'] = em['mass_A_lo'] - em['mass_B_hi']
        em['ratio_lo'] = em['mass_A_lo'] / em['mass_B_hi'] if sb > 0 else Fraction(-1)
        claim = ('P(A) > P(B) on the box', 'gap_lo', '>', 0)
    else:
        ea = CP._exp_bounds(CP._up(xa - m), C)[1]
        eb = CP._exp_bounds(CP._dn(xb - m), C)[0]
        sa, sb = (float(CP._nsum(ea, True)), float(CP._nsum(eb, False)))
        em = {'mass_A_hi': Fraction(sa), 'mass_B_lo': Fraction(sb)}
        em['gap_hi'] = em['mass_A_hi'] - em['mass_B_lo']
        claim = ('P(A) <= P(B) on the box', 'gap_hi', '<=', 0)
    em.update({'shift': Fraction(m), 'size_A': Fraction(A.size), 'size_B': Fraction(B.size), 'failed_constant_verdicts': Fraction(len(led.failed) - n0)})
    return decide('logit-box-predicate', f"set mass: P(A) {('>' if holds else '<=')} P(B), |A| = {A.size}, |B| = {B.size} ({side})", em, [claim, ("the exp constants' verdicts hold", 'failed_constant_verdicts', '==', 0), *claims], 'e^x by the range-reduced exp (composer._exp_bounds); sums by the gamma_n bound; shift m outward')
PREDICATES = {'pair': pair, 'top1': top1, 'set_mass': set_mass}

def _used(pred: tuple, V: int):
    """The tokens a predicate reads: pair (a, b); top1 every token; set_mass A u B."""
    name = pred[0]
    if name == 'pair':
        return np.asarray([pred[1], pred[2]], np.int64)
    if name == 'top1':
        return np.arange(V)
    if name == 'set_mass':
        return np.union1d(np.asarray(pred[1], np.int64), np.asarray(pred[2], np.int64))
    raise Refusal('unknown-predicate', repr(name))

def evaluate(box: RelBox, pred: tuple, side: str='holds', ledger=None) -> Verdict:
    """One declared predicate tuple -- ("pair", a, b), ("top1", t) or ("set_mass", A, B) -- on a box."""
    name = pred[0]
    if name == 'set_mass':
        return set_mass(box, pred[1], pred[2], side, ledger)
    if name in PREDICATES:
        return PREDICATES[name](box, *pred[1:], side=side)
    raise Refusal('unknown-predicate', repr(name))

def behavior_verdict(margin_lo, margin_hi, ref: int, ledger, pred: tuple, native=None, side: str='holds', extra: dict | None=None, notes: str='', real_from_native: bool=False) -> Verdict:
    """The declared predicate on the enclosure a backend returned for one input set (margins relative to `ref`
    against every token, the enclosure's `ledger`), with the enclosure's soundness conditions decisive. `extra`:
    emitted values of the backend (e.g. its premises). `real_from_native`: the margins are a recon64 NATIVE enclosure,
    read as the F_R verdict (the module docstring's containment; js32 refused)."""
    if real_from_native:
        if native is None:
            raise Refusal('real-from-native', 'name the native class whose enclosure is read')
        if native.js32:
            raise Refusal('js32-store-not-real', 'a js32 store collapses to a binary32 value F_R does not take')
    mlo, mhi = (np.asarray(margin_lo, np.float64), np.asarray(margin_hi, np.float64))
    V = mlo.shape[0]
    used = _used(pred, V)
    used = used[used != int(ref)]
    nonfin = int(np.sum(~(np.isfinite(mlo[used]) & np.isfinite(mhi[used]))))
    em = {'nonfinite_used_margins': Fraction(nonfin), 'failed_component_verdicts': Fraction(len(ledger.failed))}
    em.update(extra or {})
    claims = []
    if nonfin == 0:
        pv = evaluate(RelBox.from_margins(mlo, mhi, ref), pred, side)
        em.update(pv.emitted)
        claims = [(p.name, p.lhs, p.op, p.rhs) for p in pv.predicates]
        theorem = pv.theorem
    else:
        theorem = f'{pred[0]} ({side}): not evaluated, {nonfin} margin(s) it reads not finite'
    claims += [('every margin the predicate reads is finite', 'nonfinite_used_margins', '==', 0), ('every component verdict of the enclosure holds', 'failed_component_verdicts', '==', 0)]
    if real_from_native:
        em['dialect_js32'] = Fraction(int(native.js32))
        claims.append(("the recon64 dialect (each native form holds F_R's value)", 'dialect_js32', '==', 0))
        kind, sem = ('behavior-predicate', 'F_R, read from the recon64 native enclosure that holds it')
    elif native is not None:
        em.update(native.premises())
        notes = (notes + '; ' if notes else '') + native.notes()
        kind, sem = ('native-behavior-predicate', 'every member of the native class N')
    else:
        kind, sem = ('behavior-predicate', 'F_R, the real program')
    return decide(kind, f'the declared behavior on the declared input set, {sem}: {theorem}', em, claims, notes)

def behavior_from_affine(res: dict, pred: tuple, native=None, K: int=4096, promote: str='half', side: str='holds', notes: str='', real_from_native: bool=False) -> Verdict:
    """`behavior_verdict` on one `affine.enclose_affine` result (or one read of `enclose_affine_positions`): its
    margins against every token, its reference, its ledger, the premise (Z0) emitted and named."""
    extra = {'premise_blas_tree': Fraction(1), 'symbols_kept_max': Fraction(int(K))}
    return behavior_verdict(res['margin_lo'], res['margin_hi'], res['top'], res['ledger'], pred, native, side, extra, (notes + '; ' if notes else '') + AF._notes(native, K, promote), real_from_native)

def enclose_affine_positions(P, X0, reads: dict, native=None, start: int=0, K: int=4096, promote: str='half', trace=None, ledger=None, observe=None, jac=None, crit=None, weight: str='auto', second_order: bool=False, promote_top: int=0, ops_from=None, frozen: int=0, prefix_kv=None, record_kv=None) -> dict:
    """One affine composition of the sequence X0 (forms or float boxes entering block `start`, every position), the
    last block at every position, then the FM.14/19 read at each read position t against its reference reads[t].
    Returns {"reads": {t: {"top", "margin_lo", "margin_hi", "ledger", ...}}, "ledger", "symbols"}; each read is the
    enclosure of the member whose prefix ends at t (causal nets only). The backend options are `enclose_affine`'s;
    `jac` and `crit` may stack several read positions' directions (tightness inputs; soundness never rests on them).
    `frozen` s with `prefix_kv` (`affine.enclose_affine`'s frozen prefix): positions 0..s-1 are None in X0 and their
    keys and values at every block are a point run's record of that prefix; the reads are at positions >= s."""
    if not P.causal:
        raise Refusal('prefix-needs-causal', 'a bidirectional net reads later positions at t')
    pos = sorted((int(t) for t in reads))
    if not pos or pos[0] < max(0, int(frozen)) or pos[-1] >= len(X0):
        raise Refusal('read-positions', f'{pos} against {len(X0)} positions, {frozen} frozen')
    led = ledger if ledger is not None else CP.Ledger()
    be = AF._Zono(P, native, led, len(X0), K, promote, trace, observe, jac, crit, weight, second_order, promote_top, ops_from, prefix_kv, record_kv)
    out = {}
    with np.errstate(invalid='ignore', over='ignore'):
        X = CP._forward(be, P, X0, None, start, int(frozen)) if frozen else CP._forward(be, P, X0, None, start)
        for t in pos:
            mlo, mhi = be.logits_read(X[t], int(reads[t]), chunk=2048)
            out[t] = {'top': int(reads[t]), 'margin_lo': mlo.copy(), 'margin_hi': mhi.copy(), 'ledger': led, 'margin_center': be.margin_center.copy(), 'margin_radius': be.margin_radius.copy()}
            X[t] = None
    return {'reads': out, 'ledger': led, 'symbols': be.k}

def stacked_directions(P, Xc, reads: dict, p: int=16, start: int=0, frozen: int=0):
    """The tightness inputs of `enclose_affine_positions` for several read positions of one sequence: `jac` {L: w}
    with w [1, n D] the sum over read positions of each stream coordinate's column l1 weight in the decision's stream
    Jacobian (the reduction's weights), and `crit` {L: A_L} an orthonormal basis of the stacked margin gradients of the
    p closest rivals of every read position (the projected merge's read directions; `affine.decision_basis` per read
    position, then one QR -- with ONE read position its basis as it stands, already orthonormal). Computed one read
    position at a time (each Jacobian is [D, n D] per block). `frozen` s: the coordinates of the carried positions s..
    only (the frozen prefix's indexing)."""
    W, rows = ({}, {})
    D = np.asarray(Xc).shape[1]
    for t in sorted(reads):
        jac = {L: J[:, int(frozen) * D:] for L, J in AF.stream_jacobians(P, Xc, int(t), start).items()}
        for L, J in jac.items():
            cw = np.abs(J).sum(axis=0)
            W[L] = cw if L not in W else W[L] + cw
        if p:
            basis, _ = AF.decision_basis(P, Xc, int(t), int(reads[t]), p, start, jac)
            for L, A in basis.items():
                rows.setdefault(L, []).append(A)
        del jac
    crit = None
    if p:
        crit = {}
        for L, As in rows.items():
            if len(As) == 1:
                crit[L] = As[0]
                continue
            M = np.vstack(As)
            Q, R = np.linalg.qr(M.T)
            d = np.abs(np.diag(R))
            crit[L] = np.ascontiguousarray(Q[:, d > 1e-09 * d.max()].T)
    return ({L: w[None, :] for L, w in W.items()}, crit)
_REVERSE_METHOD = {'': 'RV1-RV6', '-ii': 'RV1-RV6, RX1-RX5', '-iii': 'RV1-RV6, RX1-RX5, RV3', '-llama': 'RV1-RV6, RX1-RX5, LL1-LL6', '-llama-iii': 'RV1-RV6, RX1-RX5, LL1-LL6, RV3'}

class _Count:
    """A ledger stand-in for `behavior_verdict`: the number of failed component verdicts an owner's certificate
    emitted (`reverse.certify_reverse` keeps its ledger inside and emits the count)."""

    def __init__(self, n):
        self.failed = [None] * int(n)

def _reverse_box_verdict(lower, upper, top, kind, emitted, pred, native, side, notes, real_from_native):
    if kind not in REVERSE_KINDS:
        raise Refusal('reverse-kind', f'{kind!r} is not a reverse decision bound')
    if kind.startswith('native-') != (native is not None):
        raise Refusal('reverse-semantics', f"a {kind} certificate read as {('N' if native is not None else 'F_R')}")
    em = {k: Fraction(v) for k, v in emitted.items()}
    if native is not None:
        for k, v in native.premises().items():
            if em.get(k) != v:
                raise Refusal('reverse-native-class', f'premise {k}: the certificate ran {em.get(k)}, declared {v}')
    extra = {'premise_blas_tree': Fraction(1), 'reverse_d_F': em['d_F'], 'reverse_tier2_rivals': em['tier2_rivals'], 'reverse_served_token': Fraction(int(top)), 'reverse_min_lower_margin': em['min_lower_margin']}
    return behavior_verdict(lower, upper, int(top), _Count(em['failed_component_verdicts']), pred, native, side, extra, notes, real_from_native)

def behavior_from_reverse(res: dict, pred: tuple, native=None, side: str='holds', notes: str='', real_from_native: bool=False) -> Verdict:
    """`behavior_verdict` on one `reverse.certify_reverse` result: its enclosures of every token's margin against its
    served token read as ONE box (the module docstring's THE REVERSE BOUND AS A BACKEND), the certificate's own
    component verdicts and the declared class's premises decisive beside the predicate. `native`: the class the
    certificate ran (None for an F_R certificate); `real_from_native`: an N certificate read as the F_R verdict."""
    v = res['verdict']
    method = _REVERSE_METHOD.get(v.kind.removeprefix('native-').removeprefix('reverse-decision-bound'), '?')
    return _reverse_box_verdict(res['lower'], res['upper'], res['top'], v.kind, v.emitted, pred, native, side, (notes + '; ' if notes else '') + f'the reverse decision bound ({method}) read as one logit box', real_from_native)
RECORD_SCHEMA = 'behavior-member-record/1'
FAMILY_CLAIMS = ('holds', 'fails', 'decided')

def _canon_pred(pred) -> list:
    """A predicate tuple in canonical JSON form: ["pair", a, b], ["top1", t] or ["set_mass", sorted A, sorted B]."""
    name = pred[0]
    if name == 'pair':
        return ['pair', int(pred[1]), int(pred[2])]
    if name == 'top1':
        return ['top1', int(pred[1])]
    if name == 'set_mass':
        return ['set_mass', sorted((int(a) for a in pred[1])), sorted((int(b) for b in pred[2]))]
    raise Refusal('unknown-predicate', repr(name))

def canonical_sha256(obj) -> str:
    """sha256 of obj's canonical JSON (sorted keys, no spaces, ASCII)."""
    s = json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=True)
    return hashlib.sha256(s.encode('ascii')).hexdigest()

def box_sha256(lower, upper) -> str:
    """sha256 of a margin box: the little-endian float64 bytes of lower, then of upper."""
    h = hashlib.sha256()
    for a in (lower, upper):
        h.update(np.ascontiguousarray(np.asarray(a, np.float64), dtype='<f8').tobytes())
    return h.hexdigest()

def declare_family(name: str, members, info=None) -> dict:
    """A declared sub-family: members [{"key", "ids", "read_pos", "pred"}] in canonical form (keys unique, each read
    position inside its ids); `info` (the rule that chose them, the parent family) enters the digest `sha256`."""
    out, seen = ([], set())
    for m in members:
        key = str(m['key'])
        if key in seen:
            raise Refusal('family-duplicate-member', key)
        seen.add(key)
        ids, rp = ([int(i) for i in m['ids']], int(m['read_pos']))
        if not 0 <= rp < len(ids):
            raise Refusal('read-positions', f'{key}: {rp} against {len(ids)} ids')
        out.append({'key': key, 'ids': ids, 'read_pos': rp, 'pred': _canon_pred(m['pred'])})
    if not out:
        raise Refusal('family-empty', str(name))
    body = {'family': str(name), 'members': out, 'info': dict(info or {})}
    return {**body, 'sha256': canonical_sha256(body)}

def member_record(decl: dict, key: str, res: dict, semantics: str, method: str, snapshot: str, run_ids, claimed: dict | None=None, extra: dict | None=None):
    """The record of one `reverse.certify_reverse` run (`res`, on the token ids `run_ids`) for the declared member `key`
    of `decl`. Returns (record, (lower, upper)): the box arrays the record's `box_sha256` names, which the caller stores
    beside it. `claimed`: the sides the run's own reading decided ({"holds": bool, "fails": bool}); the checker
    re-derives them from the box and never reads them as evidence."""
    m = {x['key']: x for x in decl['members']}.get(key)
    if m is None:
        raise Refusal('family-undeclared-member', key)
    if semantics not in ('real', 'native'):
        raise Refusal('record-semantics', repr(semantics))
    lower, upper = (np.array(res['lower'], np.float64), np.array(res['upper'], np.float64))
    v = res['verdict']
    rec = {'schema': RECORD_SCHEMA, 'family': decl['family'], 'declaration_sha256': decl['sha256'], 'member': key, 'ids': m['ids'], 'read_pos': m['read_pos'], 'pred': m['pred'], 'semantics': semantics, 'method': str(method), 'run_ids': [int(i) for i in run_ids], 'run_read_pos': int(res['read_pos']), 'served': int(res['top']), 'box_sha256': box_sha256(lower, upper), 'certificate': {'kind': v.kind, 'holds': bool(v.holds), 'emitted': {k: str(x) for k, x in v.emitted.items()}}, 'snapshot': str(snapshot), 'claimed': {k: bool(x) for k, x in (claimed or {}).items()}, 'extra': dict(extra or {})}
    rec['record_sha256'] = canonical_sha256({k: x for k, x in rec.items() if k != 'record_sha256'})
    return (rec, (lower, upper))
_FORGED = ('schema_ok', 'record_digest_ok', 'box_digest_ok')
_STALE = ('declaration_ok', 'snapshot_ok')
_MISMATCHED = ('member_declared', 'ids_ok', 'read_pos_ok', 'pred_ok', 'run_prefix_ok', 'semantics_ok', 'class_ok')

def check_member_record(decl: dict, rec: dict, box, snapshot: str, native=None, real_from_native: bool=False):
    """One record against the declaration and the declared snapshot (kind `behavior-member-record`; every comparison
    emitted, 1 for equal), then -- when it is intact -- the declared predicate RE-DECIDED on the stored box, on both
    sides, from the stored certificate values. `box`: the (lower, upper) arrays the caller loaded, or None. `native`:
    the class an N record ran (None for an F_R record); `real_from_native`: an N record read as F_R's.
    Returns (record verdict, {"holds": Verdict or None, "fails": Verdict or None}, decision "holds", "fails" or
    None)."""
    m = {x['key']: x for x in decl['members']}.get(rec.get('member'))
    body = {k: x for k, x in rec.items() if k != 'record_sha256'}
    ok = {'schema_ok': rec.get('schema') == RECORD_SCHEMA, 'record_digest_ok': canonical_sha256(body) == rec.get('record_sha256'), 'box_digest_ok': box is not None and box_sha256(*box) == rec.get('box_sha256'), 'declaration_ok': rec.get('declaration_sha256') == decl['sha256'] and rec.get('family') == decl['family'], 'member_declared': m is not None, 'snapshot_ok': rec.get('snapshot') == snapshot}
    ok['ids_ok'] = m is not None and rec.get('ids') == m['ids']
    ok['read_pos_ok'] = m is not None and rec.get('read_pos') == m['read_pos']
    ok['pred_ok'] = m is not None and rec.get('pred') == m['pred']
    ok['run_prefix_ok'] = m is not None and rec.get('run_ids') == m['ids'][:m['read_pos'] + 1] and (rec.get('run_read_pos') == m['read_pos'])
    kind = (rec.get('certificate') or {}).get('kind', '')
    nat_rec = rec.get('semantics') == 'native'
    ok['semantics_ok'] = nat_rec == kind.startswith('native-') and nat_rec == (native is not None) and (not real_from_native or nat_rec)
    sides, decision = ({'holds': None, 'fails': None}, None)
    ok['class_ok'], ok['claim_consistent'] = (False, False)
    if all((ok[k] for k in ok if k not in ('class_ok', 'claim_consistent'))):
        c = rec['certificate']
        try:
            for sd in SIDES:
                sides[sd] = _reverse_box_verdict(box[0], box[1], rec['served'], c['kind'], c['emitted'], tuple(m['pred']), native, sd, f"record {rec['record_sha256'][:12]}", real_from_native)
            ok['class_ok'] = True
        except Refusal:
            sides = {'holds': None, 'fails': None}
        if ok['class_ok']:
            dec = [sd for sd in SIDES if sides[sd].holds]
            decision = dec[0] if len(dec) == 1 else None
            cl = rec.get('claimed') or {}
            ok['claim_consistent'] = all((bool(cl[sd]) == sides[sd].holds for sd in SIDES if sd in cl))
    em = {k: Fraction(int(bool(x))) for k, x in ok.items()}
    claims = [(f"{k.replace('_ok', '').replace('_', ' ')} holds", k, '==', 1) for k in ok]
    v = decide('behavior-member-record', f"the record of member {rec.get('member')!r} of {decl['family']} is intact, current and the declared member's", em, claims, f"declaration {decl['sha256'][:16]}; record {str(rec.get('record_sha256'))[:16]}")
    return (v, sides, decision if v.holds else None)

def _record_class(v: Verdict):
    """forged, stale, mismatched or None (intact), by the first failing group of a record verdict's predicates: its
    digests, then its currency, then its binding to the declared member, then its claim against the re-decided box (a
    claim the box does not re-derive is a forgery)."""
    bad = {p.lhs for p in v.predicates if not p.holds}
    if bad & set(_FORGED):
        return 'forged'
    if bad & set(_STALE):
        return 'stale'
    if bad & set(_MISMATCHED):
        return 'mismatched'
    if 'claim_consistent' in bad:
        return 'forged'
    return None

def family_verdict(decl: dict, cited, snapshot: str, semantics: str='real', native=None, claim: str='decided'):
    """THE FAMILY VERDICT (kind `behavior-family-verdict`): the declared predicate on every member of the declared
    sub-family `decl`, from the cited (record, box) pairs. `semantics` "real" (F_R: F_R records direct, N records read
    as F_R's) or "native" (N records only); `native`: the declared class (required whenever an N record is cited).
    `claim`: "holds" (every member holds), "fails" (every member fails) or "decided" (every member decided either way).
    Returns (verdict, details): the holds-, fails-, undecided-, missing- and contradictory-member lists and each
    member's records with their classes and decisions."""
    if claim not in FAMILY_CLAIMS:
        raise Refusal('family-claim', f"{claim!r}; known: {', '.join(FAMILY_CLAIMS)}")
    if semantics not in ('real', 'native'):
        raise Refusal('family-semantics', repr(semantics))
    if semantics == 'native' and native is None:
        raise Refusal('family-semantics', 'an N family names its native class')
    keys = [m['key'] for m in decl['members']]
    per = {k: [] for k in keys}
    cnt = {'forged': 0, 'stale': 0, 'mismatched': 0, 'stray': 0}
    for rec, box in cited:
        k = rec.get('member')
        if k not in per:
            cnt['stray'] += 1
            continue
        rsem = rec.get('semantics')
        if rsem == 'native' and native is not None:
            nat, rfn = (native, semantics == 'real')
        elif rsem == 'real' and semantics == 'real':
            nat, rfn = (None, False)
        else:
            cnt['mismatched'] += 1
            per[k].append({'record': rec.get('record_sha256'), 'class': 'mismatched', 'decision': None})
            continue
        rv, _, dec = check_member_record(decl, rec, box, snapshot, nat, rfn)
        cls = _record_class(rv)
        if cls:
            cnt[cls] += 1
        per[k].append({'record': rec.get('record_sha256'), 'class': cls or 'intact', 'decision': dec, 'semantics': rsem, 'method': rec.get('method')})
    out = {'holds': [], 'fails': [], 'undecided': [], 'missing': [], 'contradictory': []}
    for k in keys:
        ds = {e['decision'] for e in per[k] if e['class'] == 'intact' and e['decision']}
        out['missing' if not per[k] else 'contradictory' if len(ds) == 2 else ds.pop() if ds else 'undecided'].append(k)
    em = {'members': Fraction(len(keys)), **{f'{x}_members': Fraction(len(v)) for x, v in out.items()}, **{f'{x}_records': Fraction(n) for x, n in cnt.items()}}
    claims = [('every declared member cited', 'missing_members', '==', 0), ('every member decided', 'undecided_members', '==', 0), ('no member decided both ways', 'contradictory_members', '==', 0), ('no forged record', 'forged_records', '==', 0), ('no stale record', 'stale_records', '==', 0), ('no mismatched record', 'mismatched_records', '==', 0), ('no record of an undeclared member', 'stray_records', '==', 0)]
    if claim == 'holds':
        claims.append(('the predicate holds on every member', 'fails_members', '==', 0))
    elif claim == 'fails':
        claims.append(('the predicate fails on every member', 'holds_members', '==', 0))
    sem = 'F_R, the real program' if semantics == 'real' else 'every member of the native class N'
    p0 = decl['members'][0]['pred'][0]
    said = 'is decided' if claim == 'decided' else claim
    v = decide('behavior-family-verdict', f"the declared predicate ({p0}) {said} on every member of the declared sub-family {decl['family']} ({len(keys)} members), {sem}", em, claims, f"declaration {decl['sha256']}; every member's records cited and re-decided on their stored boxes")
    return (v, {**out, 'per_member': per})
