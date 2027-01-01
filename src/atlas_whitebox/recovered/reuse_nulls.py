"""recovered/reuse_nulls.py -- THE TWO NULLS OF THE ACROSS-INPUT RE-USE COUNT, AS EXACT COMBINATORIAL OBJECTS (A15, lane
REUSEM15, 2026-11-17).

AMENDMENT A14-1.8 (decided, not entered) defines M4, the across-input count, against a shuffled-assignment null, and
A14-1.2's Sort N sets a degree-preserving null beside a grouping proposer. Neither null reads a network: each takes exact
per-input binary data (which units are in a declared exact set at each input) or a part with its pools, and nothing else.
The page: `docs/ACROSS_INPUT_REUSE.md`; the cells: `_check_across_input.py` (`--across-input-check`).

NULL D -- THE DEGREE-PRESERVING NULL OF CO-OCCURRENCE (the outside article's I2). A is a 0-1 matrix, inputs by units, with
row sums r (each input's count of present units) and column sums k (each unit's count of inputs). Omega(r, k) is the set
of every 0-1 matrix with those row and column sums. THE NULL IS THE UNIFORM LAW ON Omega(r, k): both margins held fixed,
everything else uniform. The statistic is a pair's co-occurrence C_uv(B) = sum_x B[x,u] B[x,v].
  EXACT ROUTE. `margin_count(r, k)` is |Omega(r, k)| by the column recursion over the MULTISET of remaining row sums: rows
  with equal remaining sum are exchangeable, so the count depends on that multiset alone (Miller and Harrison, "Exact
  sampling and counting for fixed-margin matrices", 2013, whose recursion this is), memoized and pruned by the Gale-Ryser
  condition, refused past a declared state budget. `pair_law(r, k, u, v)` is the exact law of C_uv: the count does not
  depend on column order, so columns u and v are placed first, split over the row classes with t_s rows of class s taking
  both, and each split is weighted by the count of the rest. `exact_uniform` draws from Omega exactly uniformly by the
  sequential choice proportional to completion counts.
  SCALABLE ROUTE. The curveball chain (Strona, Nappo, Boccacci, Fattorini and San-Miguel-Ayanz 2014): pick two rows, pool
  the units present in exactly one of them, redistribute the pool uniformly keeping both row sums. Its kernel is symmetric
  on Omega and irreducible (Carstens 2015), so its stationary law is the uniform law on Omega; `curveball_kernel` builds
  the kernel exactly on an enumerated class so a cell can check symmetry, stochasticity and irreducibility. ITS MIXING
  TIME IS NOT BOUNDED IN GENERAL, so a long run is not a draw from the null. THE TEST IS MADE EXACT WITHOUT ANY MIXING
  ARGUMENT by Besag and Clifford's parallel construction ("Generalized Monte Carlo significance tests", 1989):
  `exchangeable_draws` runs the chain T steps from the observed matrix to a hub, then S independent T-step chains from the
  hub. The kernel is reversible with respect to the uniform law, so under the null the observed matrix and the S draws are
  EXCHANGEABLE, and the rank p-value (1 + #{s : C(B_s) >= C(A)}) / (S + 1) satisfies P(p <= a) <= a for every a and every T.
  A short or badly mixing chain costs power, never validity: T is an arm with no effect on the error rate, and S is
  derived from the level it must resolve (`draws_for`).
  ONE-MARGIN ARM. `hypergeometric_tail(n, ku, kv, c)`: the closed form of P(C_uv >= c) under the uniform law over matrices
  with only the column sums fixed (each unit's frequency kept, each input's count free). It is exact and cheap; it does
  not hold input counts, so a pair present together on busy inputs can look linked under it and not under NULL D.

NULL A -- THE SHUFFLED-ASSIGNMENT NULL OF A PART (M4's). A part is a set of units. A CELL is a site (a layer or a position)
with a frequency class; the null part takes, in every cell, as many units as the part holds there, drawn uniformly without
replacement from the cell's POOL. Held fixed: the part's size, its count at every site, and every member's frequency class.
Uniform: which units fill the slots. `part_null` builds it with frequency read on the DISCOVERY family's exact per-input data
(the only data that does not consult the held-out family), the class rule declared (default: exact equality), and the part's
own members EXCLUDED from the pools by default (included, a random part that keeps k* members of a redundant part carries
exactly as often as the part, so the null would not be another part of the same shape). `dictionary_null` is the outside
article's form, the per-part law of a dictionary whose members are permuted across parts within each site; it keeps each
unit's multiplicity in the dictionary jointly, and its per-part law is a uniform draw from the site's dictionary units with
the part's own members included. `against` reads a count against either: the exact law by enumeration when the support is
under a declared budget, else S uniform draws (an exact sampler of the law, so the rank p-value is valid). REFUSALS: a null
whose support is the part alone (`null-degenerate`: the count could never be significant), a pool shorter than its take
(`null-cell-short`), and a null that cannot resolve the declared level (`null-cannot-reach-alpha`, runbook 3.13: a bar that
cannot fail or cannot pass is not a bar).

BLIND CLASS. Every statement here is about the binary data or the pools handed in: that a 1 in the matrix is the exact
read it claims (a minimum deciding set, a pivotal carrier, a switch) is the caller's binding (`recovered/across_input.py`).
A null rate is a property of the null, never of a network. NULL D sees co-presence only: a group whose members are never
present at the same input is invisible to it whatever its joint effect. NULL A compares a part with parts of the same shape
drawn from its pools; it says nothing about units outside every pool, or about inputs outside the family the count reads.
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import itertools
import random
from dataclasses import dataclass
from fractions import Fraction
from math import comb, prod
from typing import Callable, Iterable, Mapping, Sequence
Refusal = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Refusal', extra='optional')
DEFAULT_STATE_BUDGET = 200000
DEFAULT_ENUMERATION_BUDGET = 20000

def as_rows(rows: Sequence[Iterable[int]], n_units: int) -> tuple:
    """Rows as frozensets of unit indices in [0, n_units). Refuses an index out of range or a non-integer."""
    out = []
    for i, row in enumerate(rows):
        s = set()
        for u in row:
            if isinstance(u, bool) or not isinstance(u, int):
                raise Refusal('binary-shape', f'row {i}: unit {u!r} is not an integer index')
            if not 0 <= u < n_units:
                raise Refusal('binary-shape', f'row {i}: unit {u} outside [0, {n_units})')
            s.add(u)
        out.append(frozenset(s))
    return tuple(out)

def margins(rows: Sequence[frozenset], n_units: int) -> tuple:
    """(row sums, column sums) of the binary matrix whose rows are the given unit sets."""
    r = tuple((len(x) for x in rows))
    k = [0] * n_units
    for x in rows:
        for u in x:
            k[u] += 1
    return (r, tuple(k))

def cooccurrence(rows: Sequence[frozenset], n_units: int) -> dict:
    """C_uv for every unordered pair u < v present together at least once (absent pairs are 0)."""
    C = {}
    for x in rows:
        s = sorted(x)
        for a in range(len(s)):
            for b in range(a + 1, len(s)):
                C[s[a], s[b]] = C.get((s[a], s[b]), 0) + 1
    return C

def _counts_of(r: Sequence[int]) -> tuple:
    if not r:
        return (0,)
    c = [0] * (max(r) + 1)
    for x in r:
        c[x] += 1
    return _trim(c)

def _trim(c) -> tuple:
    c = list(c)
    while len(c) > 1 and c[-1] == 0:
        c.pop()
    return tuple(c)

def _feasible(cols: tuple, counts: tuple) -> bool:
    """Gale-Ryser on (row-sum multiset as counts, column sums sorted descending)."""
    if sum(cols) != sum((s * n for s, n in enumerate(counts))):
        return False
    if len(counts) - 1 > len(cols):
        return False
    acc = 0
    for t, c in enumerate(cols, start=1):
        acc += c
        cap = sum((n * min(s, t) for s, n in enumerate(counts)))
        if acc > cap:
            return False
    return True

def _compositions(counts: tuple, k: int):
    """Every (c_1, ..., c_S) with 0 <= c_s <= counts[s] and sum k (c_0 = 0: a row at 0 takes nothing), with its number of
    row choices prod_s C(counts[s], c_s)."""
    S = len(counts) - 1
    cap = [0] * (S + 2)
    for s in range(S, 0, -1):
        cap[s] = cap[s + 1] + counts[s]

    def rec(s, left, acc, ways):
        if s > S:
            if left == 0:
                yield (tuple(acc), ways)
            return
        lo = max(0, left - cap[s + 1])
        hi = min(counts[s], left)
        for c in range(lo, hi + 1):
            yield from rec(s + 1, left - c, acc + [c], ways * comb(counts[s], c))
    yield from rec(1, k, [], 1)

def _apply(counts: tuple, comp: tuple) -> tuple:
    new = list(counts)
    for s, c in enumerate(comp, start=1):
        new[s] -= c
        new[s - 1] += c
    return _trim(new)

class MarginCounter:
    """|Omega| for (column-sum multiset, row-sum multiset), memoized; refused past `budget` states."""

    def __init__(self, budget: int=DEFAULT_STATE_BUDGET):
        self.budget = int(budget)
        self.memo: dict = {}

    def count(self, cols: Sequence[int], counts: tuple) -> int:
        cols = tuple(sorted((c for c in cols if c > 0), reverse=True))
        return self._n(cols, _trim(counts))

    def _n(self, cols: tuple, counts: tuple) -> int:
        key = (cols, counts)
        hit = self.memo.get(key)
        if hit is not None:
            return hit
        if not cols:
            val = 1 if all((n == 0 for n in counts[1:])) else 0
        elif not _feasible(cols, counts):
            val = 0
        else:
            if len(self.memo) >= self.budget:
                raise Refusal('null-state-budget', f'{self.budget} states: the exact margin count is refused; use the exchangeable curveball route')
            k, rest = (cols[0], cols[1:])
            val = 0
            for comp, ways in _compositions(counts, k):
                val += ways * self._n(rest, _apply(counts, comp))
        self.memo[key] = val
        return val

def margin_count(r: Sequence[int], k: Sequence[int], budget: int=DEFAULT_STATE_BUDGET) -> int:
    """|Omega(r, k)|, exact."""
    if sum(r) != sum(k):
        return 0
    return MarginCounter(budget).count(k, _counts_of(r))

def pair_law(r: Sequence[int], k: Sequence[int], u: int, v: int, budget: int=DEFAULT_STATE_BUDGET, counter: MarginCounter | None=None) -> tuple:
    """The exact law of C_uv under the uniform law on Omega(r, k): (total |Omega|, {t: number of matrices with C_uv = t}).
    Columns u and v are placed first; in each row class s, t_s rows take both, a_s - t_s take u alone, b_s - t_s take v
    alone; each split is weighted by prod_s C(n_s, t_s) C(n_s - t_s, a_s - t_s) C(n_s - a_s, b_s - t_s) and by the count of
    the remaining columns over the resulting row sums."""
    if u == v:
        raise Refusal('pair-shape', 'a pair has two distinct units')
    M = counter or MarginCounter(budget)
    ku, kv = (k[u], k[v])
    rest = tuple((c for i, c in enumerate(k) if i not in (u, v)))
    counts = _counts_of(r)
    S = len(counts) - 1
    law: dict = {}

    def rec(s, au, bv, new, t, ways):
        if s > S:
            if au == 0 and bv == 0:
                n = M.count(rest, _trim(new))
                if n:
                    law[t] = law.get(t, 0) + ways * n
            return
        ns = counts[s]
        for a in range(0, min(ns, au) + 1):
            for b in range(0, min(ns, bv) + 1):
                t_hi = min(a, b) if s >= 2 else 0
                t_lo = max(0, a + b - ns)
                for ts in range(t_lo, t_hi + 1):
                    w = comb(ns, ts) * comb(ns - ts, a - ts) * comb(ns - a, b - ts)
                    if not w:
                        continue
                    nw = list(new)
                    nw[s] -= a + b - ts
                    nw[s - 1] += a - ts + (b - ts)
                    if ts:
                        nw[s - 2] += ts
                    rec(s + 1, au - a, bv - b, nw, t + ts, ways * w)
    rec(1, ku, kv, list(counts), 0, 1)
    total = sum(law.values())
    if total == 0:
        raise Refusal('margins-infeasible', 'no 0-1 matrix has these row and column sums')
    return (total, dict(sorted(law.items())))

def exact_uniform(r: Sequence[int], k: Sequence[int], seed: int, budget: int=DEFAULT_STATE_BUDGET, counter: MarginCounter | None=None) -> tuple:
    """One exactly uniform draw from Omega(r, k), as rows of unit indices. Columns are filled in the counter's canonical
    order (descending sum); in each, the split over row classes is chosen with integer weights proportional to its number
    of completions, then the rows within each class uniformly. `seed` is recorded by the caller."""
    rng = random.Random(seed)
    M = counter or MarginCounter(budget)
    order = sorted(range(len(k)), key=lambda j: (-k[j], j))
    order = [j for j in order if k[j] > 0]
    remaining = list(r)
    rows = [set() for _ in r]
    for pos, j in enumerate(order):
        rest = tuple((k[i] for i in order[pos + 1:]))
        counts = _counts_of(remaining)
        options = []
        for comp, ways in _compositions(counts, k[j]):
            w = ways * M.count(rest, _apply(counts, comp))
            if w:
                options.append((comp, w))
        if not options:
            raise Refusal('margins-infeasible', 'no 0-1 matrix has these row and column sums')
        pick = rng.randrange(sum((w for _, w in options)))
        for comp, w in options:
            if pick < w:
                break
            pick -= w
        for s, c in enumerate(comp, start=1):
            if c:
                cls = [x for x in range(len(r)) if remaining[x] == s]
                for x in rng.sample(cls, c):
                    rows[x].add(j)
        remaining = [r[x] - len(rows[x]) for x in range(len(r))]
    return tuple((frozenset(x) for x in rows))

def sampler_probability(r: Sequence[int], k: Sequence[int], rows: Sequence[frozenset], counter: MarginCounter | None=None, completions: bool=True) -> Fraction:
    """The exact probability that `exact_uniform` returns `rows`: the product over its columns of the chosen split's
    weight share and the within-class row choice. With `completions=False` the split is weighted by its row choices
    alone (the naive sequential sampler, which is NOT uniform; a cell's adversary)."""
    M = counter or MarginCounter()
    order = [j for j in sorted(range(len(k)), key=lambda j: (-k[j], j)) if k[j] > 0]
    remaining = list(r)
    p = Fraction(1)
    for pos, j in enumerate(order):
        rest = tuple((k[i] for i in order[pos + 1:]))
        counts = _counts_of(remaining)
        chosen = [0] * len(counts)
        for x in range(len(r)):
            if j in rows[x]:
                if remaining[x] <= 0:
                    return Fraction(0)
                chosen[remaining[x]] += 1
        comp = tuple(chosen[1:])
        weights = {}
        for c, ways in _compositions(counts, k[j]):
            weights[c] = ways * M.count(rest, _apply(counts, c)) if completions else ways
        total = sum(weights.values())
        if comp not in weights or total == 0:
            return Fraction(0)
        ways_c = prod((comb(counts[s], cs) for s, cs in enumerate(comp, start=1)))
        p *= Fraction(weights[comp], total) / ways_c
        for x in range(len(r)):
            if j in rows[x]:
                remaining[x] -= 1
    return p

def enumerate_class(r: Sequence[int], k: Sequence[int], cap: int=5000) -> list:
    """Every member of Omega(r, k), for a small class (refused past `cap` members). Rows as frozensets."""
    m = len(k)
    out = []

    def rec(i, colleft, acc):
        if len(out) > cap:
            raise Refusal('class-too-large', f'more than {cap} members')
        if i == len(r):
            if all((c == 0 for c in colleft)):
                out.append(tuple(acc))
            return
        avail = [j for j in range(m) if colleft[j] > 0]
        for S in itertools.combinations(avail, r[i]):
            nl = list(colleft)
            for j in S:
                nl[j] -= 1
            rec(i + 1, nl, acc + [frozenset(S)])
    rec(0, list(k), [])
    return out

def curveball(rows: Sequence[frozenset], steps: int, rng: random.Random) -> tuple:
    """`steps` curveball trades from `rows`: each picks an unordered pair of distinct rows uniformly, pools the units
    present in exactly one of the two and redistributes the pool uniformly, each row keeping its sum (`_curveball_bits`
    is the one implementation)."""
    return _from_bits(_curveball_bits(_to_bits(rows), steps, rng))

def curveball_kernel(members: Sequence[tuple]) -> dict:
    """The curveball kernel on an enumerated class, EXACT: {(x, y): P(x -> y)} over member indices. A trade picks an
    unordered pair of distinct rows uniformly (1 / C(n, 2)) and one of the C(p, p_i) redistributions of its pool of size
    p uniformly. Used by a cell to check rows sum to one, symmetry and irreducibility (hence the uniform stationary law)."""
    index = {m: i for i, m in enumerate(members)}
    n = len(members[0])
    pairs = comb(n, 2)
    P: dict = {}
    for x, m in enumerate(members):
        for i, j in itertools.combinations(range(n), 2):
            a, b = (m[i], m[j])
            common = a & b
            only_a, only_b = (a - b, b - a)
            pool = sorted(only_a | only_b)
            na = len(only_a)
            choices = list(itertools.combinations(pool, na)) if pool else [()]
            for ch in choices:
                na_set = frozenset(common | set(ch))
                nb_set = frozenset(common | set(pool) - set(ch))
                rows = list(m)
                rows[i], rows[j] = (na_set, nb_set)
                y = index[tuple(rows)]
                P[x, y] = P.get((x, y), Fraction(0)) + Fraction(1, pairs * len(choices))
    return P

def draws_for(alpha: Fraction, tests: int=1) -> int:
    """The least S with 1 / (S + 1) <= alpha / tests: the number of exchangeable draws a rank p-value needs to resolve a
    Bonferroni level alpha over `tests` tests. Derived, not chosen."""
    a = Fraction(alpha) / int(tests)
    if not 0 < a < 1:
        raise Refusal('level-shape', f'alpha / tests = {a}')
    S = -(-(1 / a).numerator // (1 / a).denominator) - 1
    return max(S, 1)

def _to_bits(rows: Sequence[frozenset]) -> list:
    return [sum((1 << u for u in row)) for row in rows]

def _from_bits(rows: Sequence[int]) -> tuple:
    return tuple((frozenset((i for i in range(r.bit_length()) if r >> i & 1)) for r in rows))

def _bits_of(x: int) -> list:
    out = []
    while x:
        low = x & -x
        out.append(low)
        x ^= low
    return out

def _curveball_bits(rows: list, steps: int, rng: random.Random) -> list:
    """The curveball chain on rows held as integer bitsets (the same kernel as `curveball`: an unordered pair of rows
    uniformly, then a uniform redistribution of the units present in exactly one of them)."""
    out = list(rows)
    n = len(out)
    if n < 2:
        return out
    for _ in range(int(steps)):
        i, j = rng.sample(range(n), 2)
        a, b = (out[i], out[j])
        oa, ob = (a & ~b, b & ~a)
        if not oa or not ob:
            continue
        pool = sorted(_bits_of(oa | ob))
        rng.shuffle(pool)
        na = bin(oa).count('1')
        common = a & b
        out[i] = common | sum(pool[:na])
        out[j] = common | sum(pool[na:])
    return out

def exchangeable_draws(rows: Sequence[frozenset], steps: int, draws: int, seed: int) -> tuple:
    """Besag and Clifford's parallel construction: (hub, the S draws). Under the null the observed rows and the draws are
    exchangeable for every `steps`, since the curveball kernel is reversible with respect to the uniform law."""
    rng = random.Random(seed)
    hub = _curveball_bits(_to_bits(rows), steps, rng)
    out = tuple((_from_bits(_curveball_bits(hub, steps, rng)) for _ in range(int(draws))))
    return (_from_bits(hub), out)

def rank_tails(observed: Mapping, sampled: Sequence[Mapping], keys: Iterable) -> dict:
    """For each key, the rank p-value (1 + #{s : sampled_s[key] >= observed[key]}) / (S + 1) (absent = 0)."""
    S = len(sampled)
    out = {}
    for key in keys:
        o = observed.get(key, 0)
        b = sum((1 for d in sampled if d.get(key, 0) >= o))
        out[key] = Fraction(1 + b, S + 1)
    return out

def hypergeometric_tail(n: int, ku: int, kv: int, c: int) -> Fraction:
    """P(C_uv >= c) when the column of v is a uniform kv-subset of the n inputs, independently of u's ku-subset."""
    den = comb(n, kv)
    num = sum((comb(ku, t) * comb(n - ku, kv - t) for t in range(max(c, 0), min(ku, kv) + 1)))
    return Fraction(num, den)

@dataclass(frozen=True)
class AssignmentNull:
    """The law of a random part of the same shape as `part`: in every cell, `take` units drawn uniformly without
    replacement from `pool`. `rule` names how the cells and pools were formed."""
    part: tuple
    cells: tuple
    rule: str

    @property
    def support(self) -> int:
        return prod((comb(len(pool), take) for _, pool, take in self.cells))

    def parts(self):
        """Every part in the support, in a fixed order."""
        for combo in itertools.product(*(itertools.combinations(pool, take) for _, pool, take in self.cells)):
            yield frozenset(itertools.chain.from_iterable(combo))

    def draw(self, rng: random.Random) -> frozenset:
        return frozenset(itertools.chain.from_iterable((rng.sample(list(pool), take) for _, pool, take in self.cells)))

def _check_part(part: Iterable, site: Mapping) -> tuple:
    p = tuple(sorted({str(u) for u in part}))
    if not p:
        raise Refusal('empty-part', 'a part holds at least one unit')
    for u in p:
        if u not in site:
            raise Refusal('unknown-unit', f'{u}: no site declared')
    return p

def part_null(part: Iterable, site: Mapping, frequency: Mapping, classes: Callable | None=None, own_eligible: bool=False, rule_name: str='exact') -> AssignmentNull:
    """M4's null for one part: each member's slot filled from the units of the same site and the same frequency class
    (`classes(frequency)`; default the frequency itself), the part's own members excluded unless `own_eligible`.
    `frequency` is the unit's count on the DISCOVERY family's per-input data. Refuses `null-cell-short` and
    `null-degenerate`."""
    site = {str(u): s for u, s in site.items()}
    frequency = {str(u): int(f) for u, f in frequency.items()}
    p = _check_part(part, site)
    cls = classes or (lambda f: f)
    for u in p:
        if u not in frequency:
            raise Refusal('unknown-unit', f'{u}: no discovery frequency')
    want: dict = {}
    for u in p:
        want.setdefault((site[u], cls(frequency[u])), []).append(u)
    own = set(p)
    cells = []
    for key in sorted(want, key=repr):
        s, c = key
        pool = sorted((w for w in site if site[w] == s and w in frequency and (cls(frequency[w]) == c) and (own_eligible or w not in own)))
        take = len(want[key])
        if len(pool) < take:
            raise Refusal('null-cell-short', f'cell {key!r}: pool of {len(pool)} for {take} slots')
        cells.append((key, tuple(pool), take))
    null = AssignmentNull(p, tuple(cells), f"part-null(site, frequency class {rule_name}, own {('eligible' if own_eligible else 'excluded')}, discovery frequency)")
    if null.support <= 1:
        raise Refusal('null-degenerate', f'the null of {p} has support {null.support}: a count can never be significant')
    return null

def dictionary_null(part: Iterable, dictionary: Sequence[Iterable], site: Mapping) -> AssignmentNull:
    """The per-part law of the dictionary shuffle (members permuted across the dictionary's parts within each site, each
    part keeping its size and site profile, each unit its multiplicity in the dictionary): in each site the part's slots
    are a uniform draw from the site's dictionary units, its own members included. Refuses `null-degenerate` where every
    site of the part holds no other part's members."""
    site = {str(u): s for u, s in site.items()}
    p = _check_part(part, site)
    if frozenset(p) not in {frozenset((str(u) for u in d)) for d in dictionary}:
        raise Refusal('part-not-in-dictionary', f'{p}')
    pools: dict = {}
    for d in dictionary:
        for u in d:
            u = str(u)
            if u not in site:
                raise Refusal('unknown-unit', f'{u}: no site declared')
            pools.setdefault(site[u], set()).add(u)
    want: dict = {}
    for u in p:
        want[site[u]] = want.get(site[u], 0) + 1
    cells = tuple((((s,), tuple(sorted(pools[s])), want[s]) for s in sorted(want, key=repr)))
    null = AssignmentNull(p, cells, "dictionary-null(site; own members included; the article's shuffled dictionary)")
    if null.support <= 1:
        raise Refusal('null-degenerate', f'the dictionary null of {p} has support {null.support}: no other part shares its sites')
    return null

@dataclass(frozen=True)
class NullCount:
    """A count read against a null of parts. `law` is ((count, multiplicity), ...): the exact law when `exact`, else the
    sampled counts. `tail` = #{null >= observed} / draws; `p` = (1 + #{null >= observed}) / (draws + 1), the rank p-value
    (valid for an exact enumeration and for exact uniform draws alike)."""
    observed: int
    law: tuple
    exact: bool
    support: int
    draws: int
    seed: object
    tail: Fraction
    p: Fraction
    alpha: Fraction
    rule: str

    @property
    def significant(self) -> bool:
        return self.p <= self.alpha

def against(null: AssignmentNull, count_of: Callable, observed: int, alpha, budget: int=DEFAULT_ENUMERATION_BUDGET, draws: int | None=None, seed: int | None=None) -> NullCount:
    """`observed` read against the law of `count_of(part)` over the null. Enumerates exactly when the support is at most
    `budget`; else draws `draws` parts uniformly with `seed` (both required then; draws at least `draws_for(alpha)`).
    Refuses `null-cannot-reach-alpha` when the least attainable p exceeds alpha."""
    alpha = Fraction(alpha)
    support = null.support
    law: dict = {}
    if support <= budget:
        if Fraction(1, support + 1) > alpha:
            raise Refusal('null-cannot-reach-alpha', f'support {support}: least p 1/{support + 1} > alpha {alpha}')
        for part in null.parts():
            c = int(count_of(part))
            law[c] = law.get(c, 0) + 1
        exact, n, used_seed = (True, support, None)
    else:
        if draws is None or seed is None:
            raise Refusal('null-draws-undeclared', f'support {support} > budget {budget}: declare draws and a seed')
        if int(draws) < draws_for(alpha):
            raise Refusal('null-cannot-reach-alpha', f'{draws} draws: least p 1/{int(draws) + 1} > alpha {alpha}')
        rng = random.Random(seed)
        for _ in range(int(draws)):
            c = int(count_of(null.draw(rng)))
            law[c] = law.get(c, 0) + 1
        exact, n, used_seed = (False, int(draws), seed)
    b = sum((m for c, m in law.items() if c >= observed))
    return NullCount(int(observed), tuple(sorted(law.items())), exact, support, n, used_seed, Fraction(b, n), Fraction(1 + b, n + 1), alpha, null.rule)
