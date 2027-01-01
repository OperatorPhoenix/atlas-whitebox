"""recovered/carrier.py -- THE CARRIER: a declared finite dynamic carried by an exact two-layer ReLU net, read through
the recovered kernel (s212, 2026-11-02; lane EXEC212, landing the four no-owner items of CARRIER212 section 3.6).

The mathematics is `tools/relic_bridge/lanes/CARRIER212-the-carrier-s212.md`: a CARRIER of a dynamic Phi: D -> Q^m on a
finite declared domain D is a net N defined everywhere with N|_D = Phi + eps, eps the representation contact; accounts
transfer additively and equalities only through Phi's own margin (its sections 1-2). The plan it froze (its section 3)
reads objects that had no owner; this module is their one home, every function a thin caller of the kernel's owners:

  (a) `carrier`, `install`, `installation_dividends`
        THE TABLE-TO-CARRIER BUILDER AND THE INSTALLATION RULE. `carrier(U, bias, R)` returns one
        `certificates.ReluReadout` per output channel: raw_i(z) = b0_i + sum_j R[i][j] ReLU(sum_k U[j][k] ReLU(z_k) +
        bias[j]). The inner ReLU is the readout's own form; on inputs z >= 0 (bits, tremble rates) it is the identity,
        so on such inputs the channel IS R relu(U z + bias). `install(base, programs)` starts from a `Base` of declared
        width with biases 0, input rows 0 and readout 0 -- the empty construction reads 0 -- and each `CarrierProgram`
        ADDS its input rows and its readout columns (Codex's z = b + sum u_i form at base bias 0). The installation
        dividends of programs P_1..P_p at an input z are the Moebius dividends of the set function S -> C_S(z) over the
        program subsets; for two programs the top one is Delta({A,B}) = C_AB - C_A - C_B + C_0, which on D IS the joint
        carrier's representation contact when each program alone is exact and the empty construction reads 0 (CARRIER212
        section 3.5, the bridge eps_AB = Delta({A,B})).
  (b) `mobius`, `zeta`, `dividends_verdict`
        THE PUBLIC MOEBIUS INVERSION of a set function on 2^n in exact rationals, indexed by bitmask (bit i = switch i):
        Delta(T) = sum_{S subset T} (-1)^{|T \\ S|} f(S). It is computed through `deciding._zeta` (the private subset-sum
        transform, CALLED, never copied) by the sign identity Delta = s . zeta(s . f), s(S) = (-1)^{|S|}, over
        common-denominator integers (`deciding._common`). `zeta` is the forward transform, f(S) = sum_{T subset S}
        Delta(T). `dividends_verdict(values, dividends)` decides the DEFINING relation: a claimed set of dividends
        reconstitutes the set function at every subset, and emits the mismatch count and the largest residual.
  (c) `secant_witness`
        THE REALIZED-PAIR SECANT WITNESS of one `ReluReadout` at (z, z'): every ReLU replaced by its divided difference
        over the pair and the stages composed, S = q diag(sigma) A diag(sigma_in), so that S (z' - z) = raw(z') - raw(z)
        exactly; the residual comes back as a Verdict through `certificates.exact_identity`. A unit or input whose
        argument does not move contributes nothing to S (z' - z), so its slope is a CONVENTION, declared: a hidden unit
        resting at its kink t = 0 takes `at_rest` (default 0, CARRIER212 section 3.4's ReLU'(0) = 0); an input resting
        at 0 takes slope 1 (the inner stage is the identity on the declared domain z >= 0, so on D the witness is the
        page's R diag(sigma) U). Two conventions give two witnesses that agree on the displacement and differ off it:
        GL-A1's shape. A witness licenses its own displacement only.
  (d) `orbits`
        THE ORBIT READER of a finite map on a declared finite domain: every state followed until it repeats, so the
        fixed points, the cycles (each in orbit order, rotated to start at its first member in domain order), the
        transient lengths, the attractor of every state and the basins come out by enumeration. Its verdict re-checks
        the reading by STEPPING the map, independently of how the reading was found: every cycle closes under the map,
        every state reaches its cycle in exactly its transient and not one step sooner, and the basins partition D.

Inputs are exact (`certificates.q`: a Python float is refused); a float weight enters only through its caller's
explicit lift (`Fraction(float)` is exact). The verdicts' kinds are the kernel's `exact-identity`.

BLIND CLASS. A verdict proves its predicates about the numbers it was handed. That a weight table is the declared
construction, that a set function's values are the net's at the declared reference, that a map handed to `orbits` is
the decoded carrier's -- each is its caller's binding. Nothing here sees the carrier off the points it is evaluated
at: its values off D are the carrier's own, never Phi's (CARRIER212 section 3.4, ADV1).
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Callable, Iterable, Mapping, Sequence
import numpy as np
ReluReadout = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'ReluReadout', extra='optional')
Refusal = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Refusal', extra='optional')
Verdict = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Verdict', extra='optional')
decide = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'decide', extra='optional')
exact_identity = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'exact_identity', extra='optional')
q = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'q', extra='optional')
qvec = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'qvec', extra='optional')
from .deciding import _common, _sizes, _zeta
MAX_SWITCHES = 20

def carrier(U: Sequence[Sequence], bias: Sequence, R: Sequence[Sequence], out_bias: Sequence | None=None) -> tuple:
    """One `ReluReadout` per output channel of the one-hidden-layer table (U: width x n_in, bias: width, R: n_out x
    width, out_bias: n_out or None for zeros). Refuses a ragged or empty table."""
    if not U or not R:
        raise Refusal('shape', 'a carrier needs at least one hidden unit and one output channel')
    width = len(U)
    if len(bias) != width or any((len(row) != width for row in R)):
        raise Refusal('shape', 'bias and every readout row must have the hidden width')
    ob = [0] * len(R) if out_bias is None else list(out_bias)
    if len(ob) != len(R):
        raise Refusal('shape', 'one output bias per channel')
    return tuple((ReluReadout.of(U, bias, row, b0) for row, b0 in zip(R, ob)))

def evaluate(channels: Sequence[ReluReadout], z: Sequence) -> tuple:
    """The carrier's exact output at z: one `raw` per channel."""
    return tuple((ch.raw(z) for ch in channels))

@dataclass(frozen=True)
class Base:
    """The installation base: `width` hidden units over `n_in` inputs and `n_out` channels, with biases 0, input rows 0
    and readout 0 (the empty construction reads 0)."""
    width: int
    n_in: int
    n_out: int

    def __post_init__(self):
        if min(self.width, self.n_in, self.n_out) < 1:
            raise Refusal('shape', 'a base needs a positive width, input count and channel count')

@dataclass(frozen=True)
class CarrierProgram:
    """One installed program: `rows` maps (unit, input) to the weight it ADDS to that input row; `readout` maps
    (channel, unit) to the weight it ADDS to that readout column. Exact values (floats refused at install)."""
    name: str
    rows: Mapping = field(default_factory=dict)
    readout: Mapping = field(default_factory=dict)

def install(base: Base, programs: Sequence[CarrierProgram]) -> tuple:
    """The installation rule: from the zero base, each program adds its input rows and readout columns. Returns the
    carrier's channels (`carrier` at zero biases). Refuses a duplicate program name and an index outside the base."""
    U = [[Fraction(0)] * base.n_in for _ in range(base.width)]
    R = [[Fraction(0)] * base.width for _ in range(base.n_out)]
    seen = set()
    for p in programs:
        if p.name in seen:
            raise Refusal('duplicate-program', p.name)
        seen.add(p.name)
        for (j, k), w in p.rows.items():
            if not (0 <= j < base.width and 0 <= k < base.n_in):
                raise Refusal('index-outside-base', f'{p.name}: row ({j}, {k})')
            U[j][k] += q(w)
        for (i, j), w in p.readout.items():
            if not (0 <= i < base.n_out and 0 <= j < base.width):
                raise Refusal('index-outside-base', f'{p.name}: readout ({i}, {j})')
            R[i][j] += q(w)
    return carrier(U, [0] * base.width, R)

def installation_dividends(base: Base, programs: Sequence[CarrierProgram], z: Sequence) -> tuple:
    """Per channel, the Moebius dividends at input z of S -> C_S(z) over the subsets S of `programs` (bitmask, bit i =
    programs[i]); index 0 is the empty construction's reading, the last index the top interaction (for two programs,
    Delta({A,B}) = C_AB - C_A - C_B + C_0)."""
    p = len(programs)
    if p > MAX_SWITCHES:
        raise Refusal('scan-too-large', f'{p} programs')
    readings = [evaluate(install(base, [programs[i] for i in range(p) if m >> i & 1]), z) for m in range(1 << p)]
    return tuple((mobius([readings[m][c] for m in range(1 << p)]) for c in range(base.n_out)))

def _switches(values: Sequence) -> int:
    size = len(values)
    if size < 1 or size & size - 1:
        raise Refusal('not-a-power-of-two', f'a set function on 2^n needs 2^n values, got {size}')
    n = size.bit_length() - 1
    if n > MAX_SWITCHES:
        raise Refusal('scan-too-large', f'2^{n} subsets')
    return n

def _as_integers(vals: tuple, D: int, signed: bool, n: int) -> np.ndarray:
    a = np.zeros(1 << n, dtype=object)
    a[:] = 0
    sizes = _sizes(n) if signed else None
    for m, v in enumerate(vals):
        k = v * D
        if k.denominator != 1:
            raise Refusal('common-denominator', f'{v} * {D} is not an integer')
        a[m] = -int(k) if signed and sizes[m] & 1 else int(k)
    return a

def mobius(values: Sequence) -> tuple:
    """Delta(T) = sum_{S subset T} (-1)^{|T \\ S|} f(S) for the set function f given as 2^n exact values indexed by
    bitmask; through `deciding._zeta` by the sign identity Delta = s . zeta(s . f), s(S) = (-1)^{|S|}."""
    n = _switches(values)
    vals = qvec(values)
    D = _common(vals)
    z = _zeta(_as_integers(vals, D, True, n), n)
    sizes = _sizes(n)
    return tuple((Fraction(-int(z[m]) if sizes[m] & 1 else int(z[m]), D) for m in range(1 << n)))

def zeta(dividends: Sequence) -> tuple:
    """f(S) = sum_{T subset S} Delta(T): the forward transform, through `deciding._zeta`."""
    n = _switches(dividends)
    vals = qvec(dividends)
    D = _common(vals)
    z = _zeta(_as_integers(vals, D, False, n), n)
    return tuple((Fraction(int(z[m]), D) for m in range(1 << n)))

def dividends_verdict(values: Sequence, dividends: Sequence, theorem: str='Moebius dividends reconstitute f') -> Verdict:
    """The defining relation f(S) = sum_{T subset S} Delta(T) at every subset S. Emits the subset count, the mismatch
    count and the largest absolute residual; holds iff there is no mismatch."""
    f = qvec(values)
    if len(f) != len(dividends):
        raise Refusal('shape', 'values and dividends must index the same 2^n subsets')
    recon = zeta(dividends)
    res = [r - v for r, v in zip(recon, f)]
    em = {'subsets': Fraction(len(f)), 'mismatches': Fraction(sum((1 for r in res if r != 0))), 'max_abs_residual': max((abs(r) for r in res), default=Fraction(0))}
    return decide('exact-identity', theorem, em, [('every subset reconstituted', 'mismatches', '==', 0), ('largest residual zero', 'max_abs_residual', '==', 0)])

def _relu(t: Fraction) -> Fraction:
    return t if t > 0 else Fraction(0)

def secant_witness(readout: ReluReadout, z: Sequence, zp: Sequence, at_rest=0, theorem: str="realized-pair secant: S (z' - z) = raw(z') - raw(z)") -> tuple:
    """(S, verdict): S = q diag(sigma) A diag(sigma_in), a row over the inputs, with sigma_j the divided difference of
    the hidden unit j's ReLU over the pair (a resting unit: 1 above its kink, 0 below, `at_rest` at it) and sigma_in_k
    that of the input stage (a resting input: 1 at or above 0, 0 below). The verdict is `exact_identity` of the terms
    S_k (z'_k - z_k) against raw(z') - raw(z): residual exactly zero for every convention."""
    z, zp = (qvec(z), qvec(zp))
    n_in = len(readout.A[0])
    if len(z) != n_in or len(zp) != n_in:
        raise Refusal('shape', "z and z' must have the readout's input width")
    rest = q(at_rest)
    h = [_relu(v) for v in z]
    hp = [_relu(v) for v in zp]
    s_in = [(b - a) / (vp - v) if vp != v else Fraction(1) if v >= 0 else Fraction(0) for v, vp, a, b in zip(z, zp, h, hp)]
    S = [Fraction(0)] * n_in
    for row, dj, qj in zip(readout.A, readout.d, readout.q):
        t = sum((a * x for a, x in zip(row, h)), Fraction(0)) + dj
        tp = sum((a * x for a, x in zip(row, hp)), Fraction(0)) + dj
        if tp != t:
            sj = (_relu(tp) - _relu(t)) / (tp - t)
        else:
            sj = Fraction(1) if t > 0 else rest if t == 0 else Fraction(0)
        for k in range(n_in):
            S[k] += qj * sj * row[k] * s_in[k]
    terms = [S[k] * (zp[k] - z[k]) for k in range(n_in)]
    return (tuple(S), exact_identity(terms, readout.raw(zp) - readout.raw(z), theorem))

@dataclass(frozen=True)
class Orbits:
    """The orbit structure of a finite map on its declared domain. `cycles` in order of their first member in domain
    order, each in orbit order from that member; `transient[x]` the steps from x to its cycle; `attractor[x]` the index
    of x's cycle; `basins[c]` the states (domain order) whose orbit ends in cycle c."""
    domain: tuple
    image: Mapping
    cycles: tuple
    fixed_points: tuple
    transient: Mapping
    attractor: Mapping
    basins: tuple
    verdict: Verdict

def orbits(mapping, domain: Iterable) -> Orbits:
    """Fixed points, cycles, transients and basins of `mapping` (a Mapping or a callable) on the finite `domain`, by
    enumeration; refuses an empty or repeated domain and a map that leaves it. The verdict steps the map to re-check
    the reading."""
    dom = tuple(domain)
    if not dom:
        raise Refusal('empty-domain', 'a finite map needs a nonempty declared domain')
    pos = {x: i for i, x in enumerate(dom)}
    if len(pos) != len(dom):
        raise Refusal('repeated-domain', 'the declared domain lists a state twice')
    step: Callable = mapping.__getitem__ if isinstance(mapping, Mapping) else mapping
    image = {}
    for x in dom:
        y = step(x)
        if y not in pos:
            raise Refusal('map-leaves-domain', f'{x!r} -> {y!r}')
        image[x] = y
    cycles, transient, attractor = ([], {}, {})
    for x in dom:
        if x in attractor:
            continue
        path, seen, cur = ([], {}, x)
        while cur not in seen and cur not in attractor:
            seen[cur] = len(path)
            path.append(cur)
            cur = image[cur]
        if cur in seen:
            start = seen[cur]
            loop = path[start:]
            k = min(range(len(loop)), key=lambda i: pos[loop[i]])
            cyc = tuple(loop[k:] + loop[:k])
            cycles.append(cyc)
            ci = len(cycles) - 1
            for c in cyc:
                attractor[c], transient[c] = (ci, 0)
            head, base = (path[:start], 0)
        else:
            head, base = (path, transient[cur])
            ci = attractor[cur]
        L = len(head)
        for i, s in enumerate(head):
            attractor[s], transient[s] = (ci, base + (L - i))
    order = sorted(range(len(cycles)), key=lambda i: pos[cycles[i][0]])
    remap = {old: new for new, old in enumerate(order)}
    cycles = [cycles[i] for i in order]
    attractor = {x: remap[c] for x, c in attractor.items()}
    basins = tuple((tuple((x for x in dom if attractor[x] == c)) for c in range(len(cycles))))
    fixed = tuple((c[0] for c in cycles if len(c) == 1))
    closure = 0
    for c in cycles:
        L = len(c)
        if len(set(c)) != L or any((image[c[i]] != c[(i + 1) % L] for i in range(L))):
            closure += 1
    trans_fail = 0
    for x in dom:
        members = set(cycles[attractor[x]])
        cur = x
        for _ in range(transient[x]):
            cur = image[cur]
        early = transient[x] > 0 and _nth(image, x, transient[x] - 1) in members
        if cur not in members or early:
            trans_fail += 1
    total = sum((len(b) for b in basins))
    em = {'domain_size': Fraction(len(dom)), 'cycles': Fraction(len(cycles)), 'fixed_points': Fraction(len(fixed)), 'basin_total': Fraction(total), 'partition_residual': Fraction(total - len(dom)), 'cycle_closure_failures': Fraction(closure), 'transient_failures': Fraction(trans_fail)}
    v = decide('exact-identity', 'orbit reading: cycles close, transients exact, basins partition D', em, [('basins partition D', 'partition_residual', '==', 0), ('every cycle closes under the map', 'cycle_closure_failures', '==', 0), ('every transient exact', 'transient_failures', '==', 0)])
    return Orbits(dom, dict(image), tuple(cycles), fixed, dict(transient), dict(attractor), basins, v)

def _nth(image: Mapping, x, n: int):
    for _ in range(n):
        x = image[x]
    return x
