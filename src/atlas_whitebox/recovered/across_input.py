"""recovered/across_input.py -- THE ACROSS-INPUT RE-USE COUNT (M4) AND ITS NOMINATING STEP (A15, lane REUSEM15, 2026-11-17).

AMENDMENT A14-1.8 (decided, not entered) measures re-use ACROSS INPUTS by M4: for a fixed part and a held-out family declared
and sealed before the target is opened, the number of the family's members on which the part carries the decision by the
program's exact test, against a shuffled-assignment null. A14-1.2's Sort N admits ONE form of grouping proposer: the
program's own exact per-input data goes in, the grouping only NOMINATES, and an exact read decides on held-out inputs. This
module is that apparatus, general over any reader that returns an exact per-input record; the two nulls are
`reuse_nulls.py`, the page `docs/ACROSS_INPUT_REUSE.md`, the cells `_check_across_input.py` (`--across-input-check`).

THE DECLARED READ IS A PARAMETER. A reader returns, per input, a `Record` holding one or more declared READS (`Read`): which
quantity is fanned (`quantity`), at which component (`component`), in which direction (`direction`), its exact FAN over
named components (`deciding.Fan`; it closes by construction; a float is refused), which components are UNITS, and
optionally the removal re-forward of the same quantity (`corner`, the paired confirm), the competitor fans of a categorical
answer and the served-label corner. Every piece below takes the read by name (`read=`, no default): the readout's margin is
one read among others, and a unit's own input (its pre-activation decomposed by its sources) is another. A fan at the
readout credits only what writes into the readout's direction; a part that acts through a later unit is seen at that
unit's read, or on the lattice. The record also carries the CALL PARTITION it was evaluated under (how the member was run:
whole, or prefill then single, with which lengths); a family declares its partition in its seal, and a record of another
partition is refused, since stored words move with the call shape.

THE REALIZATION BAND. A caller declares `band`, an exact bound on how far any compared sum can move between admissible
realizations of the declared read (0 for an exact program; for a float dialect the measured spread across call shapes with
its stated margin). Every threshold the pieces compare (a margin's sign, FM.308's closing rule, the cut of a minimum
deciding set, a positive term, a lattice corner's sign) is TYPED: within the band it is a `band-tie`, never a silent
choice; a band-tie row is excluded from the presence matrix and listed; a band-tie member is listed apart from the count.

THE DATA (exact, per input, per read; `present`). The oriented fan (the decided side positive; a sign within the band is a
tie) and a DECLARED rule: `minimum` (FM.308's minimum deciding set through `k_star`, tied to `minimum`); `pivotal` (units in
some inclusion-minimal deciding set: `redundant` fails; refused under a nonzero band); `positive` (units with a positive
oriented term); `switch` (the reader's switch set; refused under a nonzero band). Each is an arm with its blind class.

THE NOMINATING STEP (`nominate`). On the DISCOVERY family only: the presence matrix of one declared read and rule, every
pair's co-occurrence read against the degree-preserving null (exact pair law, the exchangeable curveball construction, or
the one-margin closed form, each an arm), a link where the pair's p-value is at most alpha / P (Bonferroni over the P pairs
whose null is not a point mass; alpha declared, P derived), the groups the connected components of the links (or the
maximal cliques). Under the null the family-wise chance of any link is at most alpha. ITS OUTPUT IS A NOMINATION: a set of
units with the rule that produced it, and nothing else.

THE IDENTIFICATION (`identify`), at one input and one declared read. FAN GRAIN (the exact read, the measure of record): the
part's terms close the oriented margin (`deciding.decides`, FM.308's rule at the declared tolerance) and the rest does not
(`claim="fails"`); since c(rest) = M - c(part), the conjunction is the one inequality c(part) >= max(N, M - N) (strict on the
second side), and the second clause is implied by the first whenever tol < M / 2. LATTICE GRAIN (the paired confirm,
through the read's `corner`): switches for the part's members and one block switch for the rest of the units (`block="all"`)
or for the rest at the part's sites (`block="sites"`); the part sufficient (`deciding.product_sufficient` at the all-on
corner) and the block not. A CATEGORICAL answer (argmax over a roster): at the fan grain the test against EVERY competitor's
margin (one inequality per competitor); on the lattice, the served label's sufficiency (`deciding.Answers`).

THE COUNT (`count`). M4 is reported as TWO COUNTS SIDE BY SIDE at every held-out member: the fan-grain count of the declared
read (the measure of record) and the lattice count (the paired confirm), with the members where they differ (an effect of
the part that is not direct at that read), the ties and the band-ties; the fan count is read against
`reuse_nulls.part_null` by `reuse_nulls.against` (the lattice count's own null on request). `check_split` refuses
overlapping families, a seal that does not match its members and partitions that differ; every count calls it first.

THE DRIVER (`drive`). A form for a decoder: declared input families with their call partition, a reader (input -> Record;
the planted decoder of the cells is its only run here; `backend_reader` builds one from the float64 backend's owned
readers), the declared read and the arms; it seals both families before any read, reads the discovery family, nominates,
writes the nominations with the host clock, then reads the held-out family and counts.

BLIND CLASS. The verdicts prove their predicates about the records handed in; that a read is the net's (its fan the declared
quantity's, its corners the weights' removals) is the reader's binding. A count over a declared family says NOTHING about
inputs outside it. The nominating step sees co-presence only, at one read: a group whose members are never present at the
same input is never nominated; under `minimum` a redundant member past k* never enters the data; at a read whose per-input
sets are non-empty only where its own decision is active, a unit present at every non-empty row has a point-mass
degree-preserving null. A fan rule at a read credits direct terms at that read only: a part acting through a later unit is
seen at that unit's read, on the lattice, or under `switch`. M4 against the assignment null asks whether the part carries
more often than parts of its shape drawn from its pools; a single strong carrier in a pool raises the null to its count.
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import hashlib
import itertools
import json
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence
Refusal = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Refusal', extra='optional')
q = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'q', extra='optional')
from .deciding import Answers, Fan, Lattice, decides, k_star, minimum, product_sufficient, redundant
from . import reuse_nulls as N
RULES = ('minimum', 'pivotal', 'positive', 'switch')
GRAINS = ('fan', 'lattice')
DECISIONS = ('sign', 'categorical')
BLOCKS = ('all', 'sites')
REST = 'rest'

def input_key(x) -> str:
    """The content key of an input: sha256 of its canonical JSON (lists for tuples, sorted keys)."""

    def canon(v):
        if isinstance(v, (list, tuple)):
            return [canon(w) for w in v]
        if isinstance(v, Mapping):
            return {str(k): canon(w) for k, w in sorted(v.items(), key=lambda kv: str(kv[0]))}
        if isinstance(v, (int, str)) and (not isinstance(v, bool)):
            return v
        raise Refusal('input-shape', f'{type(v).__name__}: an input is ints, strings, lists and maps')
    return hashlib.sha256(json.dumps(canon(x), separators=(',', ':'), sort_keys=True).encode('utf-8')).hexdigest()

@dataclass(frozen=True)
class Read:
    """One declared read at one input: what is fanned (`quantity`), at which component, in which direction; its exact fan;
    the fan's components that are units; optionally `corner(removed) -> exact value of the same quantity` (the removal
    re-forward), `competitors` ((label, fan of answer minus that competitor), ...) and `label_corner(removed) -> served
    label` for a categorical answer."""
    name: str
    quantity: str
    component: str
    direction: str
    fan: Fan
    units: tuple
    corner: Callable | None = None
    competitors: tuple | None = None
    label_corner: Callable | None = None

    def __post_init__(self):
        names = set(self.fan.names)
        for u in self.units:
            if u not in names:
                raise Refusal('unknown-unit', f'{u}: not a component of read {self.name}')
        for _, f in self.competitors or ():
            if f.names != self.fan.names:
                raise Refusal('competitor-shape', "every competitor fan names the read's components")

@dataclass(frozen=True)
class Record:
    """One input's exact reads, by name; every unit's site; the call partition the member was evaluated under; the
    units on (optional); the served answer (optional); the reader's realization residual against its own forward (a
    number, never dropped; 0 for an exact program)."""
    key: str
    reads: Mapping
    site: Mapping
    partition: str
    switches: frozenset | None = None
    answer: object = None
    residual: Fraction = Fraction(0)

    def __post_init__(self):
        for name, r in self.reads.items():
            if r.name != name:
                raise Refusal('read-name', f'{name} holds read {r.name}')
            for u in r.units:
                if u not in self.site:
                    raise Refusal('unknown-unit', f'{u}: no site')
        if self.switches is not None and (not set(self.switches) <= set(self.site)):
            raise Refusal('unknown-unit', 'a switch that is not a unit')

    def read(self, name: str) -> Read:
        if name not in self.reads:
            raise Refusal('unknown-read', f'{name}: this record declares {sorted(self.reads)}')
        return self.reads[name]

def oriented(fan: Fan, band=0) -> tuple:
    """(sign of the margin, the fan with the decided side positive). A margin within `band` of zero returns (0, fan): a
    tie decides nothing."""
    M = fan.total
    if abs(M) <= q(band):
        return (0, fan)
    if M > 0:
        return (1, fan)
    return (-1, Fan(fan.names, tuple((-v for v in fan.values))))

@dataclass(frozen=True)
class Family:
    """A declared input family: its name, its members' keys (sorted), the call partition every member is evaluated under,
    its seal (sha256 of name, partition and keys) and the host clock at which it was sealed."""
    name: str
    keys: tuple
    partition: str
    seal: str
    sealed_at: str

def _seal(name: str, partition: str, keys: tuple) -> str:
    return hashlib.sha256(json.dumps([name, partition, list(keys)], separators=(',', ':')).encode('utf-8')).hexdigest()

def declare(name: str, keys: Iterable[str], partition: str, sealed_at: str | None=None) -> Family:
    """Seal a family. `partition` names how each member is evaluated (for example "exact program, one evaluation",
    "whole call", "prefill n-1 then single"); it enters the seal."""
    ks = tuple(keys)
    if not ks:
        raise Refusal('family-empty', name)
    if len(set(ks)) != len(ks):
        raise Refusal('family-duplicate', f'{name}: a member listed twice')
    if not isinstance(partition, str) or not partition.strip():
        raise Refusal('partition-undeclared', f'{name}: a family declares its call partition')
    ks = tuple(sorted(ks))
    return Family(str(name), ks, partition, _seal(str(name), partition, ks), sealed_at or time.strftime('%Y-%m-%dT%H:%M:%S%z'))

def check_split(discovery: Family, heldout: Family) -> None:
    """Refuses a family whose seal does not match its members, partitions that differ, and any shared member."""
    for f in (discovery, heldout):
        if _seal(f.name, f.partition, f.keys) != f.seal:
            raise Refusal('family-seal-mismatch', f'{f.name}: members or partition differ from the sealed listing')
    if discovery.partition != heldout.partition:
        raise Refusal('partition-mismatch', f'{discovery.partition!r} against {heldout.partition!r}: a comparison across inputs is made within one call partition')
    shared = set(discovery.keys) & set(heldout.keys)
    if shared:
        raise Refusal('family-overlap', f'{len(shared)} member(s) in both {discovery.name} and {heldout.name}: the discovery and held-out families are disjoint by construction')

def _records_of(records: Mapping, family: Family) -> list:
    out = []
    for key in family.keys:
        if key not in records:
            raise Refusal('record-missing', f'{family.name}: no record for {key[:16]}')
        r = records[key]
        if r.partition != family.partition:
            raise Refusal('partition-mismatch', f'{key[:16]} was evaluated under {r.partition!r}, the family declares {family.partition!r}')
        out.append(r)
    return out

def present(rec: Record, rule: str, read: str, tol=0, band=0, budget: int=2000000) -> tuple:
    """(the units in the declared exact set at this input and read, status): status "ok", "tie" (the read's sign within
    the band) or "band-tie" (some compared quantity of the rule within the band)."""
    if rule not in RULES:
        raise Refusal('unknown-rule', f'{rule}: one of {RULES}')
    band = q(band)
    if band < 0:
        raise Refusal('band-shape', f'band {band}')
    if rule == 'switch':
        if band:
            raise Refusal('band-unsupported', 'the switch rule carries no margins to type against a band')
        if rec.switches is None:
            raise Refusal('no-switches', 'the reader supplied no switch set')
        return (frozenset(rec.switches), 'ok')
    r = rec.read(read)
    s, f = oriented(r.fan, band)
    if s == 0:
        return (frozenset(), 'tie')
    units = set(r.units)
    if rule == 'positive':
        near = [n for n, v in zip(f.names, f.values) if n in units and v != 0 and (abs(v) <= band)]
        if near:
            return (frozenset(), 'band-tie')
        return (frozenset((n for n, v in zip(f.names, f.values) if n in units and v > 0)), 'ok')
    if rule == 'minimum':
        k, pre = k_star(f, tol)
        if k is None:
            return (frozenset(), 'ok')
        pos = f.positives()
        S = [f.names[i] for i, _ in pos[:k]]
        v = minimum(f, S, tol)
        if not v.holds:
            raise Refusal('minimum-untied', "the descending prefix is not FM.308's minimum (owner disagreement)")
        if band:
            Nt = f.total - q(tol)
            cut = pre[k - 1] - Nt
            below = Nt - (pre[k - 2] if k >= 2 else Fraction(0))
            order = pos[k - 1][1] - pos[k][1] if k < len(pos) else None
            if cut <= band or below <= band or (order is not None and order <= band):
                return (frozenset(), 'band-tie')
        return (frozenset((n for n in S if n in units)), 'ok')
    if band:
        raise Refusal('band-unsupported', "the pivotal rule's swing search is not typed against a band")
    out = set()
    for n, v in zip(f.names, f.values):
        if n in units and v > 0 and (not redundant(f, n, tol, budget).holds):
            out.add(n)
    return (frozenset(out), 'ok')

@dataclass(frozen=True)
class Presence:
    """The binary data of one family at one read under one rule: rows (one per member kept, in the family's key order) of
    unit indices into `units`; `kept` the keys of those rows; `ties` ((key, status), ...) the rows excluded as ties."""
    family: Family
    rule: str
    read: str
    tol: Fraction
    band: Fraction
    units: tuple
    site: Mapping
    rows: tuple
    kept: tuple = ()
    ties: tuple = ()

    def frequency(self) -> dict:
        _, k = N.margins(self.rows, len(self.units))
        return {u: c for u, c in zip(self.units, k)}

def presence(records: Mapping, family: Family, rule: str, read: str, tol=0, band=0) -> Presence:
    """The presence matrix of `family` at `read` under `rule`. Every record's read must name the same units at the same
    sites; rows typed as ties are excluded and listed."""
    recs = _records_of(records, family)
    units = tuple(sorted(recs[0].read(read).units))
    site = {u: recs[0].site[u] for u in units}
    for r in recs[1:]:
        if tuple(sorted(r.read(read).units)) != units or any((r.site[u] != site[u] for u in units)):
            raise Refusal('unit-roster-differs', 'every record of a family names the same units at the same sites')
    index = {u: i for i, u in enumerate(units)}
    rows, kept, ties = ([], [], [])
    for key, r in zip(family.keys, recs):
        s, status = present(r, rule, read, tol, band)
        if status == 'ok':
            rows.append(frozenset((index[u] for u in s)))
            kept.append(key)
        else:
            ties.append((key, status))
    return Presence(family, rule, read, q(tol), q(band), units, site, tuple(rows), tuple(kept), tuple(ties))
NULLS = ('exact', 'exchangeable', 'one-margin')

def _live(pres: Presence) -> tuple:
    n = len(pres.rows)
    _, k = N.margins(pres.rows, len(pres.units))
    return ([i for i, c in enumerate(k) if 0 < c < n], k)

def tested_pairs(pres: Presence) -> list:
    """The pairs whose null law is not a point mass: both units present at least once and absent at least once."""
    live, _ = _live(pres)
    return [(a, b) for a, b in itertools.combinations(live, 2)]

def one_margin_floor(pres: Presence) -> tuple:
    """(P, the least attainable one-margin tail over the tested pairs): the tail at full overlap, minimized over the
    pairs of frequencies the live units hold. Computed from the frequencies alone, without listing the pairs."""
    live, k = _live(pres)
    P = len(live) * (len(live) - 1) // 2
    if P == 0:
        return (0, Fraction(1))
    mult: dict = {}
    for i in live:
        mult[k[i]] = mult.get(k[i], 0) + 1
    vals = sorted(mult)
    n = len(pres.rows)
    floor = min((N.hypergeometric_tail(n, a, b, min(a, b)) for i, a in enumerate(vals) for b in vals[i:] if a != b or mult[a] >= 2))
    return (P, floor)

def pair_tails(pres: Presence, null: str='exchangeable', alpha=Fraction(1, 20), steps: int | None=None, seed: int=0, budget: int=N.DEFAULT_STATE_BUDGET) -> dict:
    """The null's p-value for every tested pair (index pairs). The NULL's reading, used to link; it is never reported as a
    finding about a group. `exact`: the pair law's tail; `exchangeable`: the rank p-value over S = draws_for(alpha, P)
    exchangeable curveball draws of `steps` trades each (default 10 per input; validity holds at every value); `one-margin`:
    the hypergeometric tail, refused (`level-unreachable`) when no pair could reach alpha / P on this family."""
    if null not in NULLS:
        raise Refusal('unknown-null', f'{null}: one of {NULLS}')
    if null == 'one-margin':
        P, floor = one_margin_floor(pres)
        if P and floor > Fraction(alpha) / P:
            raise Refusal('level-unreachable', f'{len(pres.rows)} inputs, {P} pairs: the least attainable one-margin tail {floor} exceeds alpha / P = {Fraction(alpha) / P}; no link is possible on this family')
    pairs = tested_pairs(pres)
    if not pairs:
        return {}
    r, k = N.margins(pres.rows, len(pres.units))
    n = len(pres.rows)
    C = N.cooccurrence(pres.rows, len(pres.units))
    if null == 'one-margin':
        return {(a, b): N.hypergeometric_tail(n, k[a], k[b], C.get((a, b), 0)) for a, b in pairs}
    if null == 'exact':
        M = N.MarginCounter(budget)
        out = {}
        for a, b in pairs:
            tot, law = N.pair_law(r, k, a, b, counter=M)
            c = C.get((a, b), 0)
            out[a, b] = Fraction(sum((m for t, m in law.items() if t >= c)), tot)
        return out
    S = N.draws_for(alpha, len(pairs))
    T = int(steps) if steps is not None else 10 * n
    _, draws = N.exchangeable_draws(pres.rows, T, S, seed)
    return N.rank_tails(C, [N.cooccurrence(d, len(pres.units)) for d in draws], pairs)

@dataclass(frozen=True)
class Nomination:
    """A set of units nominated for an exact read, and the rule that produced it. Nothing else."""
    units: frozenset
    rule: str

@dataclass(frozen=True)
class NominationRun:
    """The nominations of one run, the rule, and the mechanism's firing counts (pairs tested, links made)."""
    nominations: tuple
    rule: str
    pairs_tested: int
    links: int

def _components(nodes: set, edges: set) -> list:
    adj = {v: set() for v in nodes}
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    seen, out = (set(), [])
    for v in sorted(nodes):
        if v in seen or not adj[v]:
            continue
        comp, stack = (set(), [v])
        while stack:
            x = stack.pop()
            if x in comp:
                continue
            comp.add(x)
            stack.extend(adj[x] - comp)
        seen |= comp
        out.append(frozenset(comp))
    return out

def _cliques(nodes: set, edges: set) -> list:
    """Maximal cliques of size >= 2 (Bron-Kerbosch with pivoting; deterministic order)."""
    adj = {v: set() for v in nodes}
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    out = []

    def bk(R, P, X):
        if not P and (not X):
            if len(R) >= 2:
                out.append(frozenset(R))
            return
        u = max(sorted(P | X), key=lambda w: len(adj[w] & P))
        for v in sorted(P - adj[u]):
            bk(R | {v}, P & adj[v], X & adj[v])
            P = P - {v}
            X = X | {v}
    bk(set(), set(nodes), set())
    return sorted(out, key=lambda c: sorted(c))

def nominate(pres: Presence, alpha=Fraction(1, 20), null: str='exchangeable', grouping: str='components', steps: int | None=None, seed: int=0, budget: int=N.DEFAULT_STATE_BUDGET) -> NominationRun:
    """Groups nominated from the discovery family's presence matrix at one read: links at p <= alpha / P, groups the
    connected components of the links (or the maximal cliques)."""
    alpha = Fraction(alpha)
    if not 0 < alpha < 1:
        raise Refusal('level-shape', f'alpha = {alpha}')
    if grouping not in ('components', 'cliques'):
        raise Refusal('unknown-grouping', grouping)
    tails = pair_tails(pres, null, alpha, steps, seed, budget)
    P = len(tails)
    level = alpha / P if P else Fraction(0)
    edges = {pair for pair, p in tails.items() if p <= level}
    nodes = {i for pair in edges for i in pair}
    groups = _components(nodes, edges) if grouping == 'components' else _cliques(nodes, edges)
    T = int(steps) if steps is not None else 10 * len(pres.rows)
    rule = f'data {pres.rule} at read {pres.read} tol {pres.tol} band {pres.band} on {pres.family.name} {pres.family.seal[:16]} ({len(pres.rows)} rows, {len(pres.ties)} typed ties excluded); null {null}' + (f' (S {(N.draws_for(alpha, P) if P else 0)}, T {T}, seed {seed})' if null == 'exchangeable' else '') + f'; link p <= {alpha}/{P}; group {grouping}'
    noms = tuple((Nomination(frozenset((pres.units[i] for i in g)), rule) for g in sorted(groups, key=lambda g: sorted((pres.units[i] for i in g)))))
    return NominationRun(noms, rule, P, len(edges))

def naive_nominate(pres: Presence, floor: int) -> tuple:
    """THE ADVERSARY the cells hold the null against: link every pair co-present at least `floor` times (no null),
    group by connected components. Never a route to a nomination."""
    C = N.cooccurrence(pres.rows, len(pres.units))
    edges = {pair for pair, c in C.items() if c >= floor}
    nodes = {i for pair in edges for i in pair}
    return tuple((frozenset((pres.units[i] for i in g)) for g in _components(nodes, edges)))

def write_nominations(run: NominationRun, path: str | Path) -> dict:
    """The nominations written to `path` with the host clock, before any held-out read; returns the receipt."""
    body = {'written_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'rule': run.rule, 'nominations': [sorted(n.units) for n in run.nominations]}
    text = json.dumps(body, indent=1, sort_keys=True)
    Path(path).write_text(text, encoding='utf-8')
    return {'path': str(path), 'sha256': hashlib.sha256(text.encode('utf-8')).hexdigest(), 'written_at': body['written_at']}

@dataclass(frozen=True)
class Identification:
    """The exact deciding read of a part at one input and one declared read: `holds`, `status` ("carries", "not", "tie",
    "band-tie"), the read, grain and decision, and the owned verdicts read."""
    key: str
    part: frozenset
    holds: bool
    status: str
    read: str
    grain: str
    decision: str
    verdicts: tuple = field(default_factory=tuple)

def _fan_test(f: Fan, part: frozenset, tol, band) -> tuple:
    rest = [n for n in f.names if n not in part]
    v1 = decides(f, sorted(part), tol)
    v2 = decides(f, rest, tol, claim='fails')
    near = band and (abs(v1.emitted['slack']) <= band or abs(v2.emitted['slack']) <= band)
    return (v1.holds and v2.holds, bool(near), (v1, v2))

def identify(part: Iterable, rec: Record, read: str, grain: str='fan', decision: str='sign', tol=0, block: str='all', band=0) -> Identification:
    """Does the part carry the decision of the declared read at this input? See the module docstring for the grains."""
    P = frozenset((str(u) for u in part))
    r = rec.read(read)
    band = q(band)
    if not P:
        raise Refusal('empty-part', 'a part holds at least one unit')
    if not P <= set(r.units):
        raise Refusal('unknown-unit', f'{sorted(P - set(r.units))}: not units of read {read}')
    if grain not in GRAINS or decision not in DECISIONS or block not in BLOCKS:
        raise Refusal('unknown-test', f'grain {grain}, decision {decision}, block {block}')

    def out(holds, status, vs=()):
        return Identification(rec.key, P, holds, status, read, grain, decision, tuple(vs))
    if grain == 'fan':
        if decision == 'sign':
            s, f = oriented(r.fan, band)
            if s == 0:
                return out(False, 'tie')
            ok, near, vs = _fan_test(f, P, tol, band)
            if near:
                return out(False, 'band-tie', vs)
            return out(ok, 'carries' if ok else 'not', vs)
        if not r.competitors:
            raise Refusal('no-competitors', 'a categorical test needs the competitor fans')
        vs, ok = ([], True)
        for _, f in r.competitors:
            if f.total <= band:
                return out(False, 'tie', vs)
            o, near, v = _fan_test(f, P, tol, band)
            vs.extend(v)
            if near:
                return out(False, 'band-tie', vs)
            ok = ok and o
        return out(ok, 'carries' if ok else 'not', vs)
    corner = r.corner if decision == 'sign' else r.label_corner
    if corner is None:
        raise Refusal('no-corner', f"the lattice grain needs read {read}'s removal re-forward")
    if decision == 'categorical' and band:
        raise Refusal('band-unsupported', 'a served-label corner carries no margin to type against a band')
    members = sorted(P)
    if block == 'all':
        rest = [u for u in r.units if u not in P]
    else:
        sites = {rec.site[u] for u in P}
        rest = [u for u in r.units if u not in P and rec.site[u] in sites]
    switches = members + [REST]
    table = {}
    for m in range(1 << len(switches)):
        removed = {members[i] for i in range(len(members)) if not m >> i & 1}
        if not m >> len(members) & 1:
            removed |= set(rest)
        table[''.join(('1' if m >> i & 1 else '0' for i in range(len(switches))))] = corner(frozenset(removed))
    full = '1' * len(switches)
    if decision == 'sign':
        if abs(q(table[full])) <= band:
            return out(False, 'tie')
        if band and any((abs(q(v)) <= band for v in table.values())):
            return out(False, 'band-tie')
        lat = Lattice.of(switches, table)
        v1 = product_sufficient(lat, full, members, rule='sign')
        v2 = product_sufficient(lat, full, [REST], rule='sign')
    else:
        ans = Answers.of({s: ('0', '1') for s in switches}, {tuple(lab): a for lab, a in table.items()})
        v1 = product_sufficient(ans, tuple(full), members)
        v2 = product_sufficient(ans, tuple(full), [REST])
    ok = v1.holds and (not v2.holds)
    return out(ok, 'carries' if ok else 'not', (v1, v2))

@dataclass(frozen=True)
class Count:
    """M4 for one part at one declared read on one sealed held-out family, as TWO COUNTS SIDE BY SIDE: the fan-grain count
    (the measure of record, read against `null`) and the lattice count (the paired confirm; None when the read has no
    corner), the members of each, the members where they differ with both statuses, and the typed ties of each grain."""
    part: frozenset
    read: str
    heldout: str
    discovery: str
    decision: str
    tol: Fraction
    band: Fraction
    block: str
    fan_count: int
    fan_members: tuple
    lattice_count: int | None
    lattice_members: tuple | None
    differ: tuple
    fan_ties: tuple
    lattice_ties: tuple
    null: object
    lattice_null: object = None

    @property
    def count(self) -> int:
        return self.fan_count

def statuses(part: Iterable, keys: Sequence[str], records: Mapping, read: str, grain: str, decision: str, tol, block: str, band) -> dict:
    return {key: identify(part, records[key], read, grain, decision, tol, block, band).status for key in keys}

def carries_on(part: Iterable, keys: Sequence[str], records: Mapping, read: str, grain: str, decision: str, tol, block: str, band=0) -> tuple:
    st = statuses(part, keys, records, read, grain, decision, tol, block, band)
    return (tuple((k for k in keys if st[k] == 'carries')), tuple(((k, st[k]) for k in keys if st[k] in ('tie', 'band-tie'))))

def count(part: Iterable, heldout: Family, discovery: Family, records: Mapping, null, *, read: str, alpha=Fraction(1, 20), decision: str='sign', tol=0, block: str='all', band=0, lattice: bool=True, lattice_null: bool=False, budget: int=N.DEFAULT_ENUMERATION_BUDGET, draws: int | None=None, seed: int | None=None) -> Count:
    """M4: the fan-grain and lattice counts of `part` at `read` on `heldout`, the fan count read against `null` (an
    `AssignmentNull`; the same test applied to every null part), the lattice count's null on request. Refuses
    overlapping, unsealed or differently partitioned families and a missing record."""
    check_split(discovery, heldout)
    _records_of(records, heldout)
    P = frozenset((str(u) for u in part))
    if tuple(sorted(P)) != tuple(null.part):
        raise Refusal('null-of-another-part', f'the null was built for {null.part}')
    keys = heldout.keys
    fs = statuses(P, keys, records, read, 'fan', decision, tol, block, band)
    fan_m = tuple((k for k in keys if fs[k] == 'carries'))
    fan_ties = tuple(((k, fs[k]) for k in keys if fs[k] in ('tie', 'band-tie')))
    lat_m, lat_ties, differ, ls = (None, (), (), None)
    has_corner = all(((records[k].read(read).corner if decision == 'sign' else records[k].read(read).label_corner) is not None for k in keys))
    if lattice and has_corner:
        ls = statuses(P, keys, records, read, 'lattice', decision, tol, block, band)
        lat_m = tuple((k for k in keys if ls[k] == 'carries'))
        lat_ties = tuple(((k, ls[k]) for k in keys if ls[k] in ('tie', 'band-tie')))
        differ = tuple(((k, fs[k], ls[k]) for k in keys if (fs[k] == 'carries') != (ls[k] == 'carries')))

    def count_of(grain):
        return lambda p: len(carries_on(p, keys, records, read, grain, decision, tol, block, band)[0])
    reading = N.against(null, count_of('fan'), len(fan_m), alpha, budget, draws, seed)
    lreading = None
    if lattice_null and lat_m is not None:
        lreading = N.against(null, count_of('lattice'), len(lat_m), alpha, budget, draws, seed)
    return Count(P, read, heldout.seal, discovery.seal, decision, q(tol), q(band), block, len(fan_m), fan_m, None if lat_m is None else len(lat_m), lat_m, differ, fan_ties, lat_ties, reading, lreading)

@dataclass(frozen=True)
class Drive:
    discovery: Family
    heldout: Family
    presence: Presence
    run: NominationRun
    receipt: dict
    counts: tuple

def drive(discovery_inputs: Sequence, heldout_inputs: Sequence, reader: Callable, out_dir: str | Path, *, read: str, partition: str, rule: str='positive', tol=0, band=0, alpha_link=Fraction(1, 20), alpha_count=Fraction(1, 20), link_null: str='exchangeable', grouping: str='components', steps: int | None=None, seed: int=0, classes: Callable | None=None, decision: str='sign', block: str='all', lattice: bool=True, budget: int=N.DEFAULT_ENUMERATION_BUDGET, draws: int | None=None, names=('discovery', 'heldout')) -> Drive:
    """The across-input count on a decoder, as a form: seal both families with their call partition, read the discovery
    family, nominate at the declared read, write the nominations with the clock, read the held-out family, then count each
    nomination (two counts) against its assignment null. `reader(input) -> Record`; the record's key must equal
    `input_key(input)` and its partition the declared one."""
    dk = [input_key(x) for x in discovery_inputs]
    hk = [input_key(x) for x in heldout_inputs]
    disc, held = (declare(names[0], dk, partition), declare(names[1], hk, partition))
    check_split(disc, held)
    records = {}

    def take(x, key):
        r = reader(x)
        if r.key != key:
            raise Refusal('record-key', "the reader's record key is not the input's content key")
        records[key] = r
    for x, key in zip(discovery_inputs, dk):
        take(x, key)
    pres = presence(records, disc, rule, read, tol, band)
    run = nominate(pres, alpha_link, link_null, grouping, steps, seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    receipt = write_nominations(run, out / 'nominations.json')
    for x, key in zip(heldout_inputs, hk):
        take(x, key)
    freq = pres.frequency()
    counts = []
    for nom in run.nominations:
        try:
            null = N.part_null(nom.units, pres.site, freq, classes)
            counts.append(count(nom.units, held, disc, records, null, read=read, alpha=alpha_count, decision=decision, tol=tol, block=block, band=band, lattice=lattice, budget=budget, draws=draws, seed=seed))
        except Refusal as e:
            counts.append(f'REFUSED {e}')
    return Drive(disc, held, pres, run, receipt, tuple(counts))

def backend_reader(backend, model, tokenize: Callable, target_id: int, foil_id: int, read_pos: int=-1, partition: str='whole call') -> Callable:
    """A reader from the float64 backend's owned readers (`backend.recon`, `final_norm`, `unembed`, `mlp_neuron_writes`;
    `backends.norm_sigma`, `backends.fan_through_norm`): per input, the read `readout` (z_target - z_foil through the frozen
    final norm at `read_pos`): the per-neuron fan, every other write as one component, and the final norm's bias term, each
    float64 term lifted exactly (`Fraction(float)`), with the read-position removal (`recon(remove=..., remove_pos=...)`)
    as its corner; the realization residual (the float64 logit difference minus the lifted sum) is kept on the record, and
    the record names its call partition (`recon` evaluates the whole sequence in one call). Units are neurons `n{L}.{j}`,
    site `L{L}`; switches are the neurons with a positive activation. NOT RUN by this lane on any network checkpoint."""
    import numpy as np
    from ..backends import fan_through_norm, norm_sigma

    def read(x) -> Record:
        ids = tokenize(x)
        pos = read_pos if read_pos >= 0 else len(ids) + read_pos
        logits, resid, writes, internals = backend.recon(model, ids)
        gamma, beta, center, eps = backend.final_norm(model)
        U = backend.unembed(model)
        xf = np.asarray(resid, np.float64)[read_pos]
        sigma = norm_sigma(xf, center, eps)
        d = np.asarray(U[target_id] - U[foil_id], np.float64)
        terms, units, site, on = ({}, [], {}, set())
        for k, w in writes.items():
            name = 'w.' + '.'.join((str(p) for p in (k if isinstance(k, tuple) else (k,))))
            if isinstance(k, tuple) and k[0] == 'mlp' and (k[1] in internals):
                L = k[1]
                act = np.asarray(internals[L]['act'], np.float64)[read_pos]
                rows, bias = backend.mlp_neuron_writes(model, L)
                rows = np.asarray(rows, np.float64)
                rc = rows - rows.mean(1, keepdims=True) if center else rows
                c = act * (rc * (gamma / sigma) @ d)
                for j in range(c.shape[0]):
                    nm = f'n{L}.{j}'
                    terms[nm] = Fraction(float(c[j]))
                    units.append(nm)
                    site[nm] = f'L{L}'
                    if act[j] > 0:
                        on.add(nm)
                if bias is not None:
                    terms[f'b{L}'] = Fraction(fan_through_norm(np.asarray(bias, np.float64), gamma, sigma, d, center))
                continue
            terms[name] = Fraction(fan_through_norm(np.asarray(w, np.float64)[read_pos], gamma, sigma, d, center))
        if beta is not None:
            terms['ln_f_bias'] = Fraction(float(np.asarray(beta, np.float64) @ d))
        lg = np.asarray(logits, np.float64)[read_pos]
        fan = Fan.of(terms)
        resid_q = Fraction(float(lg[target_id] - lg[foil_id])) - fan.total

        def corner(removed: frozenset):
            keys = {('neuron', int(u[1:].split('.')[0]), int(u.split('.')[1])) for u in removed}
            lg2 = np.asarray(backend.recon(model, ids, remove=keys, remove_pos=pos)[0], np.float64)[read_pos]
            return Fraction(float(lg2[target_id] - lg2[foil_id]))
        rd = Read('readout', f'z[{target_id}] - z[{foil_id}]', f'final norm output at position {pos}', f'U[{target_id}] - U[{foil_id}]', fan, tuple(units), corner)
        return Record(input_key(x), {'readout': rd}, site, partition, frozenset(on), residual=resid_q)
    return read
