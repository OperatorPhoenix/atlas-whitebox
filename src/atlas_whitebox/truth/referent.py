"""truth/referent.py — THE REGISTRY of pinned deterministic referents, and the tokenizer admission rule.

THE OBJECT. FM's disposition census ranks **A1 — an independently grounded reference object — as the
single largest missing authority**, and the standing instrument debt reads: *"the Genesis value has a
transition matrix; natural text has no corresponding declared transition object."* That is true of
SEMANTIC truth and it is the wrong requirement. ATLAS does not need semantic truth. It needs an
**independently authored, exactly evaluable reference** — and that object is manufacturable by a
theorem this project already proved.

**FM.235 applies to the REFERENT, not just to the model.** The structural compilation theorem says a
pinned deterministic program compiles into an exactly evaluable map. Nothing in it is about
transformers. *A referent is a program too.* So for any pinned deterministic referent, truth is not
annotated, assumed, or crowdsourced — it is COMPUTED, by the same theorem that makes the forward
knowable. The instrument that grounds the model grounds the answer key.

THIS IS NOT PLANTING. Planting mutates weights and can only establish a reader. Here the model is
natural and untouched: we author the QUESTION, never the answer-in-the-weights. Posing a question is
not an intervention. `--truth-check` cell 12 asserts `weights_hash(before) == weights_hash(after)` on
every public path to make that mechanical rather than promised.

THE TOKENIZER IS PART OF THE TRUTH OBJECT. A referent whose answer is not resolvable as a SINGLE
admitted token at the declared read position under the declared tokenizer is **outside the admitted
domain**: `admit()` returns a typed rejection and the instance is never scored. It is never fudged by
substring-matching a decoded string (napkin 12: classify by token-id SUBSETS, never by decoding a
sorted set). The rejected population is not noise — it is the C66/C89 tokenizer seam made concrete,
and `admission_census()` returns it as a first-class result.

NO EPSILONS. A degenerate key, an unresolvable tokenization, or an out-of-domain instance returns a
typed `TruthVoid` with a reason code — never `1e-12`, never a silent skip. (The `sufficiency/` drawer
owns its own `Void` vocabulary; this drawer owns its own, because a reason code is a CONTRACT and the
two contracts are different. `is_truth_void` is the predicate — never `if not x`, since a legitimate
`M_truth == 0.0` is also falsy, and telling a real tie from a refused read is exactly the point.)

SCOPE RIDES WITH THE RESULT. Every record this drawer emits carries the referent id, its SOURCE SHA
(the sha256 of the pinned program's own source text — the exact-knowability provenance), the tokenizer
identity, the read position, the tie policy, and the declared instance population id.
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import hashlib
import inspect
from dataclasses import dataclass, field
from typing import Any, Callable
__all__ = ['TRUTH_VOID_REASONS', 'TruthVoid', 'is_truth_void', 'Tokenizer', 'FixtureTokenizer', 'HFTokenizer', 'fixture_tokenizer', 'Referent', 'make_referent', 'Admission', 'admit', 'admission_census', 'REFERENTS', 'referent', 'source_sha_of', 'population_id']
TRUTH_VOID_REASONS = frozenset({'multi_token_key', 'unresolvable_tokenization', 'out_of_domain', 'empty_population', 'degenerate_key', 'non_finite_logits', 'empty_corpus', 'unobserved_context', 'zero_truth_pullback', 'metric_type_undeclared'})

@dataclass(frozen=True)
class TruthVoid:
    """A typed absence. `reason` is one of `TRUTH_VOID_REASONS`; `detail` carries the diagnostic that
    PROVES the degeneracy. Falsy, prints as `VOID(reason)`, and arithmetic on it RAISES — a caller who
    wants a number must first decide what the degenerate case means."""
    reason: str
    detail: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.reason not in TRUTH_VOID_REASONS:
            raise ValueError(f'TruthVoid: unknown reason code {self.reason!r} (the vocabulary is the contract; add it to TRUTH_VOID_REASONS)')

    def __bool__(self):
        return False

    def __repr__(self):
        if not self.detail:
            return f'VOID({self.reason})'
        bits = ', '.join((f'{k}={v!r}' for k, v in sorted(self.detail.items())))
        return f'VOID({self.reason}; {bits})'
    __str__ = __repr__

    def _no_arith(self, *_a, **_k):
        raise TypeError(f'arithmetic on {self!r}: this quantity has no value — the caller must decide what {self.reason!r} means before computing with it')
    __add__ = __radd__ = __sub__ = __rsub__ = _no_arith
    __mul__ = __rmul__ = __truediv__ = __rtruediv__ = _no_arith
    __float__ = _no_arith

def is_truth_void(x):
    """True iff `x` is a typed truth VOID. Use this, never `if not x` — a legitimate `M_truth == 0.0`
    (an exact tie, owned by FM.100's min-argmax rule) is ALSO falsy."""
    return isinstance(x, TruthVoid)

class Tokenizer:
    """The declared tokenizer surface. `id` is the tokenizer IDENTITY that travels in every record;
    `vocab_size` is the |V| the certificate's complement is taken over."""
    id: str = '?'
    vocab_size: int = 0

    def encode(self, s: str) -> list:
        raise NotImplementedError

class FixtureTokenizer(Tokenizer):
    """A DECLARED, offline, deterministic greedy-longest-match tokenizer over a pinned vocabulary.

    It exists so the admission rule can be GATED without a download, and so the vocabulary itself is an
    auditable artifact: `id` is `fixture:sha256(<the vocab, in id order>)[:16]`. Not a claim about GPT-2's
    BPE — a tokenizer, declared. The seam it produces is real: an answer whose surface form needs two
    tokens is REJECTED, and which answers those are is a property of THIS vocabulary, recorded as such.

    `encode` raises `KeyError` on a character the vocabulary cannot cover (that becomes
    `unresolvable_tokenization` at the admission boundary — a typed rejection, never a fudge)."""

    def __init__(self, tokens):
        toks = list(dict.fromkeys(tokens))
        if not toks:
            raise ValueError('FixtureTokenizer: empty vocabulary')
        self.tokens = toks
        self.ids = {t: i for i, t in enumerate(toks)}
        self.vocab_size = len(toks)
        self._max = max((len(t) for t in toks))
        h = hashlib.sha256()
        for t in toks:
            h.update(t.encode('utf-8'))
            h.update(b'\x00')
        self.vocab_sha = h.hexdigest()
        self.id = f'fixture:{self.vocab_sha[:16]}:V={self.vocab_size}'

    def encode(self, s: str) -> list:
        out, i, n = ([], 0, len(s))
        while i < n:
            for L in range(min(self._max, n - i), 0, -1):
                piece = s[i:i + L]
                if piece in self.ids:
                    out.append(self.ids[piece])
                    i += L
                    break
            else:
                raise KeyError(f'FixtureTokenizer({self.id}): no token covers {s[i:i + 1]!r} at {i} in {s!r}')
        return out

    def decode(self, ids) -> str:
        return ''.join((self.tokens[int(i)] for i in ids))

class HFTokenizer(Tokenizer):
    """Adapter for a HuggingFace tokenizer (the natural-model path). `local_files_only=True` by default:
    this drawer never downloads inside a gate. The record carries `id = f"hf:{name}:V={vocab_size}"`."""

    def __init__(self, name='gpt2', local_files_only=True, tok=None):
        if tok is None:
            AutoTokenizer = _wb_from_optional_one('transformers', 'AutoTokenizer', extra='hf')
            tok = AutoTokenizer.from_pretrained(name, local_files_only=local_files_only)
        self._tok = tok
        self.vocab_size = int(getattr(tok, 'vocab_size', len(tok)))
        self.id = f'hf:{name}:V={self.vocab_size}'

    def encode(self, s: str) -> list:
        return list(self._tok.encode(s))

    def decode(self, ids) -> str:
        return self._tok.decode(list(ids))
_NUM_SINGLE = [f' {i}' for i in range(20)]
_BARE_DIGIT = [str(i) for i in range(10)]
_LETTERS = [f' {c}' for c in 'abcdefghijklmnopqrstuvwxyz']
_WEEKDAYS = [' Monday', ' Tuesday', ' Wednesday', ' Thursday', ' Friday', ' Saturday', ' Sunday']
_MONTHS = [' January', ' February', ' March', ' April', ' May', ' June', ' July', ' August', ' September', ' October', ' November', ' December']
_ORDINALS = [' first', ' second', ' third', ' fourth', ' fifth', ' sixth', ' seventh', ' eighth', ' ninth', ' tenth']
_GLUE = [' +', ' -', ' *', ' =', ' mod', ' parity', ' of', ' count', ' in', ' sorted', ' min', ' index', ' at', ' reversed', ' last', ' rot', ' by', ' next', ' previous', ' after', ' before', ' balanced', ' yes', ' no', ' day', ' and', ' list', ' ,']
FIXTURE_TOKENS = ['<pad>'] + _NUM_SINGLE + _BARE_DIGIT + _LETTERS + _WEEKDAYS + _MONTHS + _ORDINALS + _GLUE

def fixture_tokenizer():
    """THE declared offline tokenizer for this drawer's gate. Deterministic, sha-identified, no download."""
    return FixtureTokenizer(FIXTURE_TOKENS)

def source_sha_of(fn) -> str:
    """sha256 of the pinned program's OWN SOURCE TEXT — the exact-knowability provenance (FM.235: a
    pinned deterministic program compiles into an exactly evaluable map; the sha pins WHICH program)."""
    return hashlib.sha256(inspect.getsource(fn).encode('utf-8')).hexdigest()

@dataclass(frozen=True)
class Referent:
    """A pinned deterministic program, its declared instance population, and its answer key.

    `fn`       — THE PROGRAM. Exactly evaluable. Truth is COMPUTED by it, not annotated.
    `domain`   — `domain(seed, n) -> list[instance]`; seeded, finite, DECLARED. The population is part
                 of the truth object, so it rides in `population_id`.
    `render`   — `instance -> prompt` (always begins with a space; see the fixture vocabulary note).
    `answers`  — `instance -> tuple[str]`; the admissible SURFACE FORMS of `fn(instance)`. `key_ids`
                 turns them into token ids; a form that is not a single token is dropped, and an
                 instance with NO single-token form is REJECTED (never fudged).
    `read_pos` — the declared read position in the prompt's token sequence (default -1: the last).
    """
    id: str
    fn: Callable[[Any], Any]
    domain: Callable[..., list]
    render: Callable[[Any], str]
    answers: Callable[[Any], tuple]
    read_pos: int = -1
    source_sha: str = ''
    note: str = ''

    def key_ids(self, instance, tok) -> Any:
        """instance -> frozenset of admissible SINGLE-token answer ids under `tok`, or a TruthVoid.

        THE ADMISSION RULE, and the only place it lives. Classify by token-id subsets (napkin 12) —
        this never decodes and never substring-matches."""
        forms = tuple(self.answers(instance))
        if not forms:
            return TruthVoid('out_of_domain', {'referent': self.id, 'instance': repr(instance)})
        single, multi, bad = ([], [], [])
        for f in forms:
            try:
                enc = tok.encode(f)
            except Exception as e:
                bad.append((f, type(e).__name__))
                continue
            (single if len(enc) == 1 else multi).append((f, tuple(enc)))
        if single:
            return frozenset((int(e[0]) for _, e in single))
        if multi:
            return TruthVoid('multi_token_key', {'referent': self.id, 'answer_forms': [f for f, _ in multi], 'n_tokens': [len(e) for _, e in multi], 'tokenizer': tok.id})
        return TruthVoid('unresolvable_tokenization', {'referent': self.id, 'answer_forms': [f for f, _ in bad], 'tokenizer': tok.id})

def make_referent(id, fn, domain, render, answers, read_pos=-1, note=''):
    """Build a `Referent`, computing its SOURCE SHA from `fn`'s own source text."""
    return Referent(id=id, fn=fn, domain=domain, render=render, answers=answers, read_pos=int(read_pos), source_sha=source_sha_of(fn), note=note)

def population_id(ref, seed, n) -> str:
    """The DECLARED instance population's identity. It travels in every record: a truth score is only
    ever a score ON a population, and a population that does not ride with the number is a lie by
    omission (non-goal 1: scope rides with the record)."""
    return f'{ref.id}:seed={int(seed)}:n={int(n)}'

@dataclass(frozen=True)
class Admission:
    """The typed admission record for one instance."""
    referent_id: str
    source_sha: str
    tokenizer_id: str
    instance: Any
    prompt: str
    answer: Any
    key: Any
    prompt_ids: Any
    read_pos: int
    admitted: bool

def admit(ref, instance, tok) -> Admission:
    """Admit or REJECT one instance under the declared tokenizer. A rejection is TYPED, never scored.

    Two independent gates, both of which must pass:
      * the PROMPT must be encodable at all;
      * the ANSWER must be resolvable as a SINGLE token at the read position.
    """
    prompt = ref.render(instance)
    try:
        answer = ref.fn(instance)
    except Exception as e:
        v = TruthVoid('out_of_domain', {'referent': ref.id, 'instance': repr(instance), 'error': type(e).__name__})
        return Admission(ref.id, ref.source_sha, tok.id, instance, prompt, None, v, v, ref.read_pos, False)
    try:
        ids = tok.encode(prompt)
    except Exception as e:
        v = TruthVoid('unresolvable_tokenization', {'referent': ref.id, 'where': 'prompt', 'prompt': prompt, 'tokenizer': tok.id, 'error': type(e).__name__})
        return Admission(ref.id, ref.source_sha, tok.id, instance, prompt, answer, v, v, ref.read_pos, False)
    key = ref.key_ids(instance, tok)
    return Admission(ref.id, ref.source_sha, tok.id, instance, prompt, answer, key, ids, ref.read_pos, not is_truth_void(key))

def admission_census(ref, tok, seed=0, n=64) -> dict:
    """The tokenizer-seam census for one referent: how much of its declared population this tokenizer
    ADMITS, and exactly which instances it rejects and why.

    This is a scientific result, not bookkeeping. The rejected set IS the C66/C89 tokenizer seam in
    native coordinates: the referent is exactly evaluable everywhere, and the tokenizer decides where
    the model can be ASKED. Reporting an accuracy without this census would silently condition on the
    tokenizer's own geometry."""
    pop = list(ref.domain(seed, n))
    if not pop:
        return dict(referent_id=ref.id, tokenizer_id=tok.id, void=TruthVoid('empty_population', {'referent': ref.id}))
    recs = [admit(ref, x, tok) for x in pop]
    adm = [r for r in recs if r.admitted]
    rej = [r for r in recs if not r.admitted]
    reasons = {}
    for r in rej:
        reasons[r.key.reason] = reasons.get(r.key.reason, 0) + 1
    return dict(referent_id=ref.id, source_sha=ref.source_sha, tokenizer_id=tok.id, population_id=population_id(ref, seed, n), n=len(pop), n_admitted=len(adm), n_rejected=len(rej), admit_rate=len(adm) / len(pop), reject_reasons=reasons, rejected=[(r.instance, r.answer, r.key.reason) for r in rej], admitted=adm, records=recs, void=None)
import random as _random

def _pop(seed, n, draw):
    """ONE seeded RNG per population draw, n instances. (A fresh `Random(seed)` per instance would
    hand back n copies of the same draw — the declared population must actually be a population.)"""
    rng = _random.Random(int(seed))
    return [draw(rng) for _ in range(int(n))]

def _f_add(x):
    return x[0] + x[1]

def _f_sub(x):
    return x[0] - x[1]

def _f_mul(x):
    return x[0] * x[1]

def _f_mod_add(x):
    return (x[0] + x[1]) % x[2]

def _f_parity(x):
    return sum(x) % 2

def _f_count(x):
    seq, sym = x
    return sum((1 for c in seq if c == sym))

def _f_sort_min(x):
    return sorted(x)[0]

def _f_index(x):
    seq, i = x
    return seq[i]

def _f_reverse_first(x):
    return x[::-1][0]

def _f_rot(x):
    c, k = x
    return chr((ord(c) - 97 + k) % 26 + 97)

def _f_balanced(x):
    d = 0
    for c in x:
        d += 1 if c == '(' else -1
        if d < 0:
            return 0
    return 1 if d == 0 else 0

def _f_weekday_add(x):
    return (x[0] + x[1]) % 7

def _f_date_add(x):
    """Day-of-month arithmetic in a pinned 30-day month: 1-indexed, wrapping."""
    return (x[0] - 1 + x[1]) % 30 + 1

def _f_next_ordinal(x):
    return x + 1

def _f_next_letter(x):
    return chr((ord(x) - 97 + 1) % 26 + 97)

def _f_next_month(x):
    """C56's CYCLIC register: months wrap. The successor is exactly computable."""
    return (x + 1) % 12

def _f_prev_month(x):
    """C58's FRAME DIRECTION: the predecessor is a DIFFERENT exactly-computable program from _f_next_month.
    The two share a register and disagree on every instance — which is what makes them a discriminator."""
    return (x - 1) % 12
_W = _WEEKDAYS
_M = _MONTHS
_O = _ORDINALS

def _num(v):
    """The canonical surface form of an integer answer. NOTE what is NOT here: no fallback, no
    alternative spelling, no "close enough". A negative answer renders " -3", which the fixture
    tokenizer encodes as TWO tokens (" -", "3") — so it is REJECTED as `multi_token_key`. The referent
    computed −3 exactly; the tokenizer cannot express it at one read position. That is the seam."""
    return (f' {v}',)
REFERENTS = {r.id: r for r in [make_referent('int_add', _f_add, lambda s, n: _pop(s + 11, n, lambda g: (g.randrange(0, 16), g.randrange(0, 16))), lambda x: f' {x[0]} + {x[1]} =', lambda x: _num(_f_add(x)), note="integer addition; a,b < 16 makes sums 0..30 STRADDLE the fixture's single-token number range (0..19)"), make_referent('int_sub', _f_sub, lambda s, n: _pop(s + 21, n, lambda g: (g.randrange(0, 20), g.randrange(0, 20))), lambda x: f' {x[0]} - {x[1]} =', lambda x: _num(_f_sub(x)), note="integer subtraction; NEGATIVE differences are two tokens (' -','3') -> typed rejection"), make_referent('small_mul', _f_mul, lambda s, n: _pop(s + 31, n, lambda g: (g.randrange(1, 6), g.randrange(1, 6))), lambda x: f' {x[0]} * {x[1]} =', lambda x: _num(_f_mul(x)), note='small multiplication; products up to 25 straddle the seam'), make_referent('mod_p_add', _f_mod_add, lambda s, n: _pop(s + 41, n, lambda g: (g.randrange(0, 7), g.randrange(0, 7), 7)), lambda x: f' {x[0]} + {x[1]} mod {x[2]} =', lambda x: _num(_f_mod_add(x)), note="mod-P addition — the circuits/ drawer's Fourier lane has this exact program"), make_referent('parity', _f_parity, lambda s, n: _pop(s + 51, n, lambda g: tuple((g.randrange(0, 2) for _ in range(5)))), lambda x: ' parity of' + ''.join((f' {b}' for b in x)) + ' =', lambda x: _num(_f_parity(x)), note='parity of a bit list'), make_referent('count_occurrences', _f_count, lambda s, n: _pop(s + 61, n, lambda g: (tuple((g.choice('abc') for _ in range(6))), g.choice('abc'))), lambda x: ' count of' + f' {x[1]}' + ' in' + ''.join((f' {c}' for c in x[0])) + ' =', lambda x: _num(_f_count(x)), note="count-occurrences — FM.441's `frac_prevs` reference function, as a referent"), make_referent('sort_min', _f_sort_min, lambda s, n: _pop(s + 71, n, lambda g: tuple(g.sample(range(0, 10), 4))), lambda x: ' sorted' + ''.join((f' {v}' for v in x)) + ' min =', lambda x: _num(_f_sort_min(x)), note='sort-a-short-list, read at its minimum'), make_referent('list_index', _f_index, lambda s, n: _pop(s + 81, n, lambda g: (tuple((g.randrange(0, 10) for _ in range(4))), g.randrange(0, 4))), lambda x: ' list' + ''.join((f' {v}' for v in x[0])) + f' index {x[1]} =', lambda x: _num(_f_index(x)), note='list index'), make_referent('string_reverse', _f_reverse_first, lambda s, n: _pop(s + 91, n, lambda g: tuple((g.choice('abcdefgh') for _ in range(4)))), lambda x: ' reversed' + ''.join((f' {c}' for c in x)) + ' =', lambda x: (f' {_f_reverse_first(x)}',), note='string reverse, read at its first output character'), make_referent('rot_k', _f_rot, lambda s, n: _pop(s + 101, n, lambda g: (g.choice('abcdefghijklmnopqrstuvwxyz'), g.randrange(1, 6))), lambda x: f' rot {x[1]} of {x[0]} =', lambda x: (f' {_f_rot(x)}',), note='ROT-k on a letter'), make_referent('bracket_match', _f_balanced, lambda s, n: _pop(s + 111, n, lambda g: tuple((g.choice('()') for _ in range(4)))), lambda x: ' balanced' + ''.join((f' {c}' for c in x)) + ' =', lambda x: (' yes',) if _f_balanced(x) else (' no',), note='bracket matching; the KEY is a clean two-form boolean — but its PROMPT is unencodable under the fixture tokenizer (no bracket token), so the whole referent rejects at the prompt gate. The tokenizer decides which questions can even be ASKED; that is the seam, not a bug'), make_referent('weekday_add', _f_weekday_add, lambda s, n: _pop(s + 121, n, lambda g: (g.randrange(0, 7), g.randrange(1, 7))), lambda x: f' {_W[x[0]].strip()} + {x[1]} day =', lambda x: (_W[_f_weekday_add(x)],), note='weekday arithmetic — a CYCLIC learned order (C56)'), make_referent('date_add', _f_date_add, lambda s, n: _pop(s + 131, n, lambda g: (g.randrange(1, 31), g.randrange(1, 10))), lambda x: f' day {x[0]} + {x[1]} =', lambda x: _num(_f_date_add(x)), note='date arithmetic in a pinned 30-day month'), make_referent('next_ordinal', _f_next_ordinal, lambda s, n: _pop(s + 141, n, lambda g: g.randrange(0, 9)), lambda x: f' next after {_O[x].strip()} =', lambda x: (_O[_f_next_ordinal(x)],), note='successor in a LINEAR learned order (C54/C56: ordinals are linear)'), make_referent('next_letter', _f_next_letter, lambda s, n: _pop(s + 151, n, lambda g: g.choice('abcdefghijklmnopqrstuvwxyz')), lambda x: f' next after {x} =', lambda x: (f' {_f_next_letter(x)}',), note='successor in the alphabet'), make_referent('next_month', _f_next_month, lambda s, n: _pop(s + 161, n, lambda g: g.randrange(0, 12)), lambda x: f' next after {_M[x].strip()} =', lambda x: (_M[_f_next_month(x)],), note="C56's CYCLIC register successor — exactly computable, and the register geometry is banked"), make_referent('prev_month', _f_prev_month, lambda s, n: _pop(s + 171, n, lambda g: g.randrange(0, 12)), lambda x: f' previous before {_M[x].strip()} =', lambda x: (_M[_f_prev_month(x)],), note="C58's FRAME DIRECTION: the same register, the opposite program. Disagrees with next_month on every instance — the pair is a native discriminator with an exact key on both arms")]}

def referent(id) -> Referent:
    """Look one up. A missing id is a hard error — the registry is a contract."""
    if id not in REFERENTS:
        raise KeyError(f'unknown referent {id!r}; registered: {sorted(REFERENTS)}')
    return REFERENTS[id]
