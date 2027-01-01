"""recovered/noncommutative.py -- EXACT IDENTITIES IN THE FREE ASSOCIATIVE ALGEBRA (2026-10-31).

The kernel's method for matrix laws whose content is FACTOR ORDER. `certificates.exact_identity` compares numbers, and
Codex's `function_identity` multiplies commuting atoms (one scalar symbol per matrix), so neither can tell
B2 C2 D B1 C1 from C1 B1 D C2 B2 -- and a commuting checker sends every commutator C Pi - Pi C to zero. Here a
polynomial is a finite Q-linear combination of WORDS in noncommuting symbols, held in its unique expanded normal form
(a map word -> nonzero Fraction): expand, collect, compare. An identity of the free algebra Q<x_1..x_n> holds for EVERY
assignment of its symbols to matrices of compatible shapes over Q (the free algebra's universal property; maps between
spaces of different sizes embed as blocks of one square algebra, so one symbol may stand for a family of maps, such as
one site permutation acting on spaces of different channel counts).

RELATIONS. An identity that holds only under relations (A^2 = A, a commuting pair, Pi beta = beta) is decided in the
quotient algebra, each relation applied EXPLICITLY as a rewrite rule word -> polynomial that the caller declares and
the verdict names with how often it fired; an undeclared relation is never used. Every rule must strictly DECREASE in
the degree-lexicographic word order (symbol ranks: symbols not in `order` lowest, by name; then those `order` lists,
lowest first) -- a well-order compatible with concatenation, so rewriting terminates (`rule-not-decreasing` otherwise).
By Bergman's diamond lemma the normal form is then unique -- the system CONFLUENT -- iff every overlap and inclusion
ambiguity of the rules resolves; the method reduces every one and emits the count left unresolved.

THE VERDICT (`nc_identity`, kind `noncommutative-identity`). The decisive predicate is the residual's normal form being
zero. The verdict emits the residual's every word with its coefficient (`residual[<word>]`), the term counts, each
rule's firing count, `confluent` and `refutes`. A zero residual PROVES the identity in the quotient by the declared
relations (each rewrite is an equality there), confluent or not. A nonzero residual REFUTES it (`refutes` = 1) only
when the system is confluent -- in the free algebra always; under a non-confluent system a nonzero residual is "not
proved", never a refutation, and the verdict says so. With `necessity=True` each declared rule is dropped in turn and
`necessary[<rule>]` records 1 (the residual turns nonzero under a confluent remainder), 0 (not needed) or -1 (nonzero
under a non-confluent remainder: undetermined).

SHAPES. Optionally every symbol is typed (codomain, domain) by space labels, or "endo" for a polymorphic endomorphism
(acting on every space, as a site permutation does); every word of both sides and of every rule must compose and all
words of one identity share one type, else `ill-typed-word` / `untyped-symbol`.

Coefficients and matrix entries are exact (`certificates.q`: a Python float is refused). `evaluate` assigns matrices
to the symbols -- the spot check a gate ties a normal form to, never the certificate.

BLIND CLASS. The verdict proves the identity about the words it was handed. That the words transcribe the page's law,
that each declared relation is true of the source's matrices, and that a non-polynomial step (a positive part, a
sigmoid) was replaced by its own certified law are the caller's bindings, each checked against the source or typed as
a premise.
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import re
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Mapping, Sequence
Refusal = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Refusal', extra='optional')
Verdict = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Verdict', extra='optional')
decide = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'decide', extra='optional')
q = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'q', extra='optional')
_NAME = re.compile("[A-Za-z_][A-Za-z0-9_']*\\Z")
_TOKEN = re.compile("\\s*(?:(\\d+(?:\\.\\d+)?(?:/\\d+)?)|([A-Za-z_][A-Za-z0-9_']*)|(\\S))")

def word_str(w: tuple) -> str:
    return ' '.join(w) if w else '1'

def _acc(d: dict, w: tuple, c: Fraction) -> None:
    v = d.get(w, 0) + c
    if v:
        d[w] = v
    else:
        d.pop(w, None)

class NCPoly:
    """An element of Q<symbols>: {word (tuple of symbol names): nonzero Fraction}, always expanded and collected."""
    __slots__ = ('terms',)

    def __init__(self, terms: Mapping | None=None):
        t: dict = {}
        for w, c in (terms or {}).items():
            w = tuple(w)
            for s in w:
                _check_name(s)
            _acc(t, w, q(c))
        self.terms = t

    @classmethod
    def _raw(cls, terms: dict) -> 'NCPoly':
        p = cls.__new__(cls)
        p.terms = terms
        return p

    @classmethod
    def sym(cls, name: str) -> 'NCPoly':
        return cls._raw({(_check_name(name),): Fraction(1)})

    @classmethod
    def word(cls, w: Sequence[str], c=1) -> 'NCPoly':
        return cls({tuple(w): c})

    @classmethod
    def one(cls) -> 'NCPoly':
        return cls._raw({(): Fraction(1)})

    @staticmethod
    def _lift(x) -> 'NCPoly':
        if isinstance(x, NCPoly):
            return x
        c = q(x)
        return NCPoly._raw({(): c} if c else {})

    def __add__(self, other):
        o = NCPoly._lift(other)
        t = dict(self.terms)
        for w, c in o.terms.items():
            _acc(t, w, c)
        return NCPoly._raw(t)
    __radd__ = __add__

    def __neg__(self):
        return NCPoly._raw({w: -c for w, c in self.terms.items()})

    def __sub__(self, other):
        return self + -NCPoly._lift(other)

    def __rsub__(self, other):
        return NCPoly._lift(other) - self

    def __mul__(self, other):
        o = NCPoly._lift(other)
        t: dict = {}
        for w1, c1 in self.terms.items():
            for w2, c2 in o.terms.items():
                _acc(t, w1 + w2, c1 * c2)
        return NCPoly._raw(t)

    def __rmul__(self, other):
        return NCPoly._lift(other) * self

    def __pow__(self, n: int):
        if type(n) is not int or n < 0:
            raise Refusal('power', f'{n!r}: a nonnegative integer power')
        out = NCPoly.one()
        for _ in range(n):
            out = out * self
        return out

    def __eq__(self, other):
        return isinstance(other, NCPoly) and self.terms == other.terms
    __hash__ = None

    def is_zero(self) -> bool:
        return not self.terms

    def symbols(self) -> set:
        return {s for w in self.terms for s in w}

    def substitute(self, defs: Mapping[str, 'NCPoly']) -> 'NCPoly':
        """Replace every symbol named in `defs` by its polynomial (a ring homomorphism of the free algebra)."""
        out = NCPoly._raw({})
        for w, c in self.terms.items():
            p = NCPoly._raw({(): c})
            for s in w:
                p = p * (defs[s] if s in defs else NCPoly._raw({(s,): Fraction(1)}))
            out = out + p
        return out

    def rename(self, fn) -> 'NCPoly':
        t: dict = {}
        for w, c in self.terms.items():
            _acc(t, tuple((_check_name(fn(s)) for s in w)), c)
        return NCPoly._raw(t)

    def abelianize(self) -> dict:
        """The COMMUTATIVE image (each word sent to its sorted multiset of symbols): what a checker with one commuting
        scalar atom per matrix sees. A map, never a certificate."""
        t: dict = {}
        for w, c in self.terms.items():
            _acc(t, tuple(sorted(w)), c)
        return t

    def __str__(self):
        if not self.terms:
            return '0'
        parts = []
        for w, c in sorted(self.terms.items(), key=lambda kv: (len(kv[0]), kv[0])):
            sign = '-' if c < 0 else '+'
            a = abs(c)
            body = word_str(w) if a == 1 and w else str(a) if not w else f'{a} {word_str(w)}'
            parts.append(f'{sign} {body}')
        s = ' '.join(parts)
        return s[2:] if s.startswith('+ ') else s
    __repr__ = __str__

def _check_name(s) -> str:
    if not isinstance(s, str) or not _NAME.match(s):
        raise Refusal('symbol-name', repr(s))
    return s

def parse(text: str, defs: Mapping[str, NCPoly] | None=None, opaque: Iterable[str]=()) -> NCPoly:
    """Parse `text` into a normal form. Grammar: sums and differences of products; a product is juxtaposition or `*`;
    `x^n` a nonnegative integer power; numbers exact (`3`, `1/2`, `0.25`). An identifier named in `defs` is replaced by
    its polynomial (an abbreviation such as R1 := C1 Pi - Pi C1); an identifier in `opaque` followed by `( ... )` is one
    symbol, its argument list recorded only (an opaque function value, e.g. a crossing correction K(Pi t0, E_t))."""
    defs = dict(defs or {})
    opaque = set(opaque)
    toks = []
    for m in _TOKEN.finditer(text):
        num, ident, op = m.groups()
        if num is not None:
            toks.append(('num', num))
        elif ident is not None:
            toks.append(('id', ident))
        elif op is not None:
            if op not in '+-*()^,':
                raise Refusal('parse', f'unexpected {op!r} in {text!r}')
            toks.append(('op', op))
    pos = [0]

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else ('end', '')

    def take(kind=None, val=None):
        t = peek()
        if kind and t[0] != kind or (val and t[1] != val):
            raise Refusal('parse', f'expected {val or kind} at token {pos[0]} of {text!r}, got {t[1]!r}')
        pos[0] += 1
        return t

    def atom():
        k, v = peek()
        if k == 'num':
            take()
            return NCPoly._lift(v)
        if k == 'id':
            take()
            if v in opaque and peek() == ('op', '('):
                depth = 0
                while True:
                    kk, vv = take()
                    if kk == 'end':
                        raise Refusal('parse', f'unbalanced {v}(...) in {text!r}')
                    depth += (vv == '(') - (vv == ')')
                    if depth == 0:
                        break
                return NCPoly.sym(v)
            return defs[v] if v in defs else NCPoly.sym(v)
        if (k, v) == ('op', '('):
            take()
            e = expr()
            take('op', ')')
            return e
        raise Refusal('parse', f'unexpected {v!r} at token {pos[0]} of {text!r}')

    def power():
        b = atom()
        if peek() == ('op', '^'):
            take()
            n = take('num')[1]
            if not n.isdigit():
                raise Refusal('parse', f'power {n!r}')
            b = b ** int(n)
        return b

    def starts_factor():
        k, v = peek()
        return k in ('num', 'id') or (k, v) == ('op', '(')

    def term():
        sign = 1
        while peek() in (('op', '+'), ('op', '-')):
            sign = -sign if take()[1] == '-' else sign
        f = power()
        while True:
            if peek() == ('op', '*'):
                take()
                f = f * power()
            elif starts_factor():
                f = f * power()
            else:
                break
        return f if sign == 1 else -f

    def expr():
        t = term()
        while peek() in (('op', '+'), ('op', '-')):
            op = take()[1]
            t2 = term()
            t = t + t2 if op == '+' else t - t2
        return t
    out = expr()
    if peek()[0] != 'end':
        raise Refusal('parse', f'trailing {peek()[1]!r} in {text!r}')
    return out

def _poly(x, defs=None, opaque=()) -> NCPoly:
    return parse(x, defs, opaque) if isinstance(x, str) else NCPoly._lift(x)

@dataclass(frozen=True)
class Relation:
    """One rewrite rule lhs (a word) -> rhs (a polynomial): the relation lhs = rhs, applied left to right. `basis`
    records why the relation is true of the declared matrices (checked, a premise, or a page's statement)."""
    name: str
    lhs: tuple
    rhs: NCPoly
    basis: str = ''

def relation(lhs, rhs, name: str | None=None, basis: str='', defs=None) -> Relation:
    lp = _poly(lhs, defs)
    if len(lp.terms) != 1 or next(iter(lp.terms.values())) != 1 or () in lp.terms:
        raise Refusal('relation-lhs', f"{lhs!r}: a rule's left side is one nonempty word with coefficient 1")
    w = next(iter(lp.terms))
    rp = _poly(rhs, defs)
    return Relation(name or f'{word_str(w)} -> {rp}', w, rp, basis)

def commuting(a: str, b: str, basis: str='') -> Relation:
    """a b = b a, oriented a b -> b a (a moves right past b; `order` must rank a above b)."""
    return relation(f'{a} {b}', f'{b} {a}', basis=basis)

def idempotent(a: str, basis: str='') -> Relation:
    return relation(f'{a} {a}', a, basis=basis)

def _ranker(order: Sequence[str]):
    pos = {s: i for i, s in enumerate(order)}

    def key(w):
        return (len(w), tuple(((1, pos[s], '') if s in pos else (0, 0, s) for s in w)))
    return key

class _System:
    """A terminating rewriting system: rules checked decreasing in the deglex order, applied leftmost-first."""

    def __init__(self, relations: Sequence[Relation], order: Sequence[str]=()):
        self.rels = tuple(relations)
        self.key = _ranker(order)
        names = [r.name for r in self.rels]
        if len(set(names)) != len(names):
            raise Refusal('relation-name', 'two declared rules share a name')
        self.first = defaultdict(list)
        for j, r in enumerate(self.rels):
            if not r.lhs:
                raise Refusal('relation-lhs', r.name)
            kl = self.key(r.lhs)
            bad = [w for w in r.rhs.terms if not self.key(w) < kl]
            if bad:
                raise Refusal('rule-not-decreasing', f'{r.name}: {word_str(bad[0])} is not below {word_str(r.lhs)} in the declared order')
            self.first[r.lhs[0]].append(j)
        self.fired = [0] * len(self.rels)
        self.rewrites = 0

    def _match(self, w: tuple):
        for i, s in enumerate(w):
            for j in self.first.get(s, ()):
                lhs = self.rels[j].lhs
                if w[i:i + len(lhs)] == lhs:
                    return (i, j)
        return None

    def reduce(self, poly: NCPoly, count: bool=True, budget: int=5000000) -> NCPoly:
        cur, out = (dict(poly.terms), {})
        while cur:
            nxt: dict = {}
            for w, c in cur.items():
                m = self._match(w)
                if m is None:
                    _acc(out, w, c)
                    continue
                i, j = m
                r = self.rels[j]
                if count:
                    self.fired[j] += 1
                    self.rewrites += 1
                pre, post = (w[:i], w[i + len(r.lhs):])
                for rw, rc in r.rhs.terms.items():
                    _acc(nxt, pre + rw + post, c * rc)
                budget -= 1
            if budget < 0:
                raise Refusal('rewrite-budget', 'rewriting exceeded its step budget')
            cur = nxt
        return NCPoly._raw(out)

    def ambiguities(self) -> list:
        """Every overlap and inclusion ambiguity that does not resolve: [(word, difference of the two reductions)].
        Empty iff the (terminating) system is confluent (Bergman's diamond lemma)."""
        out = []
        W = NCPoly.word
        for a, r1 in enumerate(self.rels):
            for b, r2 in enumerate(self.rels):
                l1, l2 = (r1.lhs, r2.lhs)
                for k in range(1, min(len(l1), len(l2))):
                    if l1[-k:] == l2[:k]:
                        d = self.reduce(r1.rhs * W(l2[k:]) - W(l1[:-k]) * r2.rhs, count=False)
                        if not d.is_zero():
                            out.append((l1 + l2[k:], d))
                if a != b and len(l2) <= len(l1):
                    for i in range(len(l1) - len(l2) + 1):
                        if l1[i:i + len(l2)] == l2:
                            d = self.reduce(r1.rhs - W(l1[:i]) * r2.rhs * W(l1[i + len(l2):]), count=False)
                            if not d.is_zero():
                                out.append((l1, d))
        return out

def normal_form(poly, relations: Sequence[Relation]=(), order: Sequence[str]=()) -> NCPoly:
    return _System(relations, order).reduce(_poly(poly), count=False)

def confluence(relations: Sequence[Relation], order: Sequence[str]=()) -> list:
    """The unresolved ambiguities of a declared rule set (empty: confluent)."""
    return _System(relations, order).ambiguities()

class _Types:

    def __init__(self, shapes: Mapping[str, object]):
        self.shapes, self.parent, self.n = (shapes, {}, 0)

    def fresh(self):
        self.n += 1
        return ('V', self.n)

    def find(self, x):
        while x in self.parent:
            x = self.parent[x]
        return x

    def union(self, a, b, where: str):
        ra, rb = (self.find(a), self.find(b))
        if ra == rb:
            return
        if ra[0] == 'V':
            self.parent[ra] = rb
        elif rb[0] == 'V':
            self.parent[rb] = ra
        else:
            raise Refusal('ill-typed-word', f'{where}: space {ra[1]!r} meets {rb[1]!r}')

    def word(self, w: tuple):
        if not w:
            v = self.fresh()
            return (v, v)
        types = []
        for s in w:
            if s not in self.shapes:
                raise Refusal('untyped-symbol', s)
            t = self.shapes[s]
            if t == 'endo':
                v = self.fresh()
                types.append((v, v))
            else:
                cod, dom = t
                types.append((('L', cod), ('L', dom)))
        for i in range(len(w) - 1):
            self.union(types[i][1], types[i + 1][0], f'{word_str(w)} at {w[i]} {w[i + 1]}')
        return (types[0][0], types[-1][1])

    def common(self, words: Iterable[tuple], where: str) -> int:
        n, first = (0, None)
        for w in words:
            t = self.word(w)
            n += 1
            if first is None:
                first = t
            else:
                self.union(first[0], t[0], f'{where}: codomain of {word_str(w)}')
                self.union(first[1], t[1], f'{where}: domain of {word_str(w)}')
        return n

def nc_identity(lhs, rhs, relations: Sequence[Relation]=(), order: Sequence[str]=(), shapes=None, theorem: str='noncommutative identity', claims: Sequence[tuple]=(), necessity: bool=False, notes: str='', defs=None, opaque=()) -> Verdict:
    """lhs == rhs in Q<symbols> / (declared relations). Strings are parsed (`parse`, with `defs` and `opaque`)."""
    L, R = (_poly(lhs, defs, opaque), _poly(rhs, defs, opaque))
    system = _System(relations, order)
    em: dict = {'lhs_terms': Fraction(len(L.terms)), 'rhs_terms': Fraction(len(R.terms)), 'relations': Fraction(len(system.rels))}
    if shapes is not None:
        ty = _Types(shapes)
        em['typed_words'] = Fraction(ty.common(list(L.terms) + list(R.terms), theorem))
        for r in system.rels:
            rt = _Types(shapes)
            rt.common([r.lhs, *r.rhs.terms], f'rule {r.name}')
    diff = L - R
    res = system.reduce(diff)
    unresolved = system.ambiguities()
    confluent = not unresolved
    em.update({'residual_terms': Fraction(len(res.terms)), 'rewrites': Fraction(system.rewrites), 'unresolved_ambiguities': Fraction(len(unresolved)), 'confluent': Fraction(int(confluent)), 'refutes': Fraction(int(bool(res.terms) and confluent))})
    for r, k in zip(system.rels, system.fired):
        em[f'fired[{r.name}]'] = Fraction(k)
    for w, c in sorted(res.terms.items(), key=lambda kv: (len(kv[0]), kv[0])):
        em[f'residual[{word_str(w)}]'] = c
    if necessity:
        for j, r in enumerate(system.rels):
            sub = _System(system.rels[:j] + system.rels[j + 1:], order)
            rj = sub.reduce(diff, count=False)
            em[f'necessary[{r.name}]'] = Fraction(0 if rj.is_zero() else 1 if not sub.ambiguities() else -1)
    auto = []
    if res.terms and (not confluent):
        auto.append(f'nonzero residual under a NON-confluent rule set ({len(unresolved)} unresolved ambiguities, first at {word_str(unresolved[0][0])}): not proved, and not a refutation')
    if system.rels:
        auto.append('relations: ' + '; '.join((f'{r.name}' + (f' [{r.basis}]' if r.basis else '') for r in system.rels)))
    return decide('noncommutative-identity', theorem, em, [('residual normal form zero', 'residual_terms', '==', 0), *claims], notes=' | '.join([n for n in (notes, *auto) if n]))

def residual_of(v: Verdict) -> NCPoly:
    """The residual normal form a `nc_identity` verdict emitted, rebuilt as a polynomial."""
    t = {}
    for k, c in v.emitted.items():
        if k.startswith('residual[') and k.endswith(']'):
            body = k[len('residual['):-1]
            t[() if body == '1' else tuple(body.split(' '))] = c
    return NCPoly(t)

def _qmat(m) -> tuple:
    rows = tuple((tuple((q(x) for x in row)) for row in m))
    if not rows or len({len(r) for r in rows}) != 1:
        raise Refusal('shape', 'a matrix is a nonempty rectangular sequence of rows')
    return rows

def _mm(A: tuple, B: tuple) -> tuple:
    if len(A[0]) != len(B):
        raise Refusal('shape', f'{len(A)}x{len(A[0])} times {len(B)}x{len(B[0])}')
    cols = list(zip(*B))
    return tuple((tuple((sum((a * b for a, b in zip(row, col)), Fraction(0)) for col in cols)) for row in A))

def evaluate(poly, assignment: Mapping[str, object], n: int | None=None):
    """The exact matrix value of `poly` with each symbol assigned an exact matrix (`n` sizes the identity a constant
    term needs). Returns a tuple of row tuples, or None for the zero polynomial. Suffix products are shared."""
    P = _poly(poly)
    mats = {s: _qmat(m) for s, m in assignment.items()}
    memo: dict = {}

    def val(w):
        if w not in memo:
            if w[0] not in mats:
                raise Refusal('unassigned-symbol', w[0])
            memo[w] = mats[w[0]] if len(w) == 1 else _mm(mats[w[0]], val(w[1:]))
        return memo[w]
    total = None
    for w, c in P.terms.items():
        if not w:
            if n is None:
                raise Refusal('shape', "a constant term needs the identity's size n")
            m = tuple((tuple((Fraction(int(i == j)) for j in range(n))) for i in range(n)))
        else:
            m = val(w)
        if total is None:
            total = tuple((tuple((c * x for x in row)) for row in m))
        else:
            if len(m) != len(total) or len(m[0]) != len(total[0]):
                raise Refusal('shape', f'terms of shapes {len(total)}x{len(total[0])} and {len(m)}x{len(m[0])}')
            total = tuple((tuple((t + c * x for t, x in zip(tr, mr))) for tr, mr in zip(total, m)))
    return total

def is_zero_matrix(m) -> bool:
    return m is None or all((x == 0 for row in m for x in row))
