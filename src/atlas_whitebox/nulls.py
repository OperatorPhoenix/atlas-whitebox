"""nulls.py — matched-null CONSTRUCTION helpers (the CANON §VIII null-ladder family).

The null ladder (CANON §VIII, THE_TWO_POLE_PICTURE §7) says a matched null must reproduce every
structural regularity of the real object EXCEPT the one being tested — else the "separation" is an
artifact of the regularity the null failed to match. This module builds the ladder's frequency- and
form-matched rungs:

  frequency_matched_token_sets — the SIXTH RUNG, bought by [139] P5. A LINE BASIS built from a
  token SET (a lock lexicon, a fact family, any vocab subset) inherits a `|cos| ≈ 0.38` alignment
  with the embedding mean SOLELY because real lexicons are FREQUENT tokens, and frequent tokens
  share the "common/frequency direction everything reads." A naive uniform random token set is NOT
  frequency-matched — its line is more isotropic, UNDERSTATES that baseline, and the real lexicon
  then reads as "separating" when it is merely frequent (the [139] `lex` column voided census-wide,
  and the random-COMPONENT calibration class caught it). The matched null draws random token sets
  that reproduce the real set's FREQUENCY profile, so the frequency-carried alignment is subtracted
  and only genuine lexicon-specific structure survives.

  form_matched_token_sets — the SEVENTH RUNG, one step past frequency-matching; the instrument for
  the C72 SEMANTIC-vs-FORM-KIND discriminator (CONNECTIONS C72). A token set can look "separating"
  not only because its members are FREQUENT but because they share a FORM KIND (all leading-space,
  all UPPER-case, all short digits, …) and the model's embedding carries a form-correlated direction.
  Frequency-matching alone does not subtract that: two tokens of equal frequency can differ in form.
  This rung draws sets that reproduce the real set's per-token FORM-KIND profile AND its frequency
  band, so BOTH the frequency- and form-carried alignments are subtracted and only genuine
  lexicon-specific (semantic) structure survives. The C72 residue = semantic reading − form-matched
  scramble reading is the meaning quantity; residue ≈ 0 with high separation is a pure form operator
  (a real, labelable thing per C29 — not a failure).

DESIGN DECISION — the frequency reference is MODEL-NATIVE, no corpus, no external frequency table:
`probs=None` pulls `softmax(U@β)` (the final norm's bias through the unembedding — `prior.beta_floor_prior`,
[083]), the engine's own FROM-WEIGHTS stationary prior over the vocabulary. This keeps the null inside
the one rule of evidence (docs/ATLAS_TOOLS.md: recompute from the weights; no hook, no dataset). A
caller MAY override with an explicit probability vector via `probs=` (e.g. an empirical unigram table,
or a uniform vector to recover the naive baseline as the [139] failure-mode control). The FORM reference
is the token TEXT — `token_strings` [V] (or a `tokenizer=`), the model's OWN vocabulary, model-native
metadata (the tokenizer is part of the artifact), not an external corpus.

Matching is PER-TOKEN quantile-band: each real token is replaced by a random token drawn from the
same prior-percentile BAND (default ±2.5 percentile points, `band=`), so the drawn set's per-token
frequency profile ties the real set's within the band, position by position. Deterministic given
`seed`. RMSNorm backends (β=None) have no floor → `beta_floor_prior` is uniform → the model-native
path degenerates to the uniform baseline (stated, not silent).
"""
import numpy as np

def prior_percentiles(probs):
    """Tie-safe MIDRANK percentile [V] of each vocab token by its prior probability: token t's
    percentile = 100·(#{p < p_t} + ½·#{p == p_t}) / V. Monotone in probability, equal for ties,
    and — the load-bearing property for the uniform fallback — a UNIFORM prior maps EVERY token to
    percentile 50, so every band spans the whole vocabulary (the naive draw)."""
    p = np.asarray(probs, np.float64).ravel()
    V = p.shape[0]
    order = np.argsort(p, kind='stable')
    ps = p[order]
    less = np.searchsorted(ps, p, side='left').astype(np.float64)
    leq = np.searchsorted(ps, p, side='right').astype(np.float64)
    return 100.0 * 0.5 * (less + leq) / V

def _draw_one(rng, cand, avoid):
    """Sample one id uniformly from `cand`, avoiding `avoid` (within-draw distinctness). Rejection
    while the band dwarfs |avoid| (the common case), exact set-difference on exhaustion; a genuinely
    exhausted band returns a (documented) duplicate rather than hang. rng consumed deterministically."""
    if not avoid:
        return int(cand[int(rng.integers(len(cand)))])
    for _ in range(64):
        tok = int(cand[int(rng.integers(len(cand)))])
        if tok not in avoid:
            return tok
    remaining = [int(c) for c in cand if int(c) not in avoid]
    if remaining:
        return remaining[int(rng.integers(len(remaining)))]
    return int(cand[int(rng.integers(len(cand)))])

def frequency_matched_token_sets(model, token_set, n_draws, seed, backend=None, probs=None, band=2.5, distinct=True, pool=None):
    """`n_draws` random token sets, each `|token_set|`-sized, drawn to MATCH the real set's
    prior-probability FREQUENCY profile — the §VIII sixth-rung matched null for token-set line bases.

    The frequency reference is MODEL-NATIVE (`probs=None` → `softmax(U@β)` via `prior.beta_floor_prior`,
    no corpus/table); pass `probs=` a [V] vector to override (uniform → the naive baseline). Matching is
    PER-TOKEN quantile-band: token i of every drawn set is drawn uniformly from the band of vocab tokens
    whose prior percentile is within `band` points of `token_set[i]`'s (default ±2.5). The returned sets
    preserve POSITIONAL correspondence — `draws[d][i]` is the frequency-match of `token_set[i]` — so a
    caller can tie the per-token profile directly. `distinct=True` enforces within-draw distinct ids
    (best-effort; a band narrower than the set can force a duplicate, documented). Deterministic in `seed`.

    `pool=` (an id subset, default None = the whole vocab) restricts every candidate band to that subset
    — the form the `label_forecast` frequency bar needs: draw frequency-matched NON-MEMBERS. With
    `pool=None` the bands are byte-identical to the un-pooled form (each band always contains the real
    token, so it is never empty). With a `pool` that EXCLUDES the real token, a band may be empty; the
    frequency band is then WIDENED geometrically (×2, documented) until the band ∩ pool is non-empty
    (guaranteed to terminate: at band ≥ 100 every token is in-band, so the band ∩ pool == pool ≠ ∅).

    Returns a list of `n_draws` lists of python ints (each `len(token_set)` long).
    """
    token_set = [int(t) for t in token_set]
    if probs is None:
        if model is None:
            raise ValueError('frequency_matched_token_sets: pass probs=[V] or a model — probs=None pulls the model-native prior softmax(U@β) (prior.beta_floor_prior)')
        from .prior import beta_floor_prior
        probs = beta_floor_prior(model, backend)
    probs = np.asarray(probs, np.float64).ravel()
    V = probs.shape[0]
    if any((t < 0 or t >= V for t in token_set)):
        raise ValueError('frequency_matched_token_sets: a token id is out of range for probs')
    pct = prior_percentiles(probs)
    pool_mask = None
    if pool is not None:
        pool_mask = np.zeros(V, bool)
        pool_mask[np.asarray(list(pool), np.int64)] = True
    bands = []
    for t in token_set:
        cur = float(band)
        while True:
            m = np.abs(pct - pct[t]) <= cur
            if pool_mask is not None:
                m = m & pool_mask
            idx = np.where(m)[0]
            if idx.size >= 1 or cur >= 100.0:
                break
            cur *= 2.0
        bands.append(idx)
    rng = np.random.default_rng(int(seed))
    draws = []
    for _ in range(int(n_draws)):
        chosen, chosen_set = ([], set())
        for cand in bands:
            tok = _draw_one(rng, cand, chosen_set if distinct else None)
            chosen.append(tok)
            if distinct:
                chosen_set.add(tok)
        draws.append(chosen)
    return draws
DEFAULT_LENGTH_EDGES = (1.5, 2.5, 4.5, 6.5)
FORM_FEATURES = ('leading_space', 'cap', 'char_class', 'length_band')
DEFAULT_FORM_RELAX_LADDER = ('length_band', 'cap', 'char_class', 'leading_space')
_FEATURE_IDX = {'leading_space': 0, 'cap': 1, 'char_class': 2, 'length_band': 3}

def token_form_profile(s, length_edges=DEFAULT_LENGTH_EDGES):
    """The FORM-KIND profile of a decoded token string `s` (the model's own vocabulary text — a byte-level
    BPE decode preserves the leading space). A stated, documented feature set:

      leading_space : bool  — does the string begin with ' ' (a word-boundary token)?
      cap           : str   — the capitalization pattern of the CORE (the string minus a leading space),
                              read off its cased letters: 'UPPER' (all upper; a single cap letter is UPPER),
                              'Title' (initial upper, rest lower), 'lower' (all lower), 'mixed' (else),
                              'none' (no cased letters — digits/punct).
      char_class    : str   — 'alpha' | 'digit' | 'punct' (no alphanumerics) | 'mixed' | 'empty' of the core.
      length_band   : int   — the core character count binned by `length_edges` (np.digitize).

    Two tokens are "form-matched" iff these four agree (the strict profile). Deterministic; content-free
    (the actual letters don't enter — only their kind), so the null destroys semantic identity while
    keeping the form kind. Returns (leading_space, cap, char_class, length_band).
    """
    s = '' if s is None else str(s)
    lead = len(s) > 0 and s[0] == ' '
    core = s[1:] if lead else s
    has_letter = any((c.isalpha() for c in core))
    if not has_letter:
        cap = 'none'
    elif core.isupper():
        cap = 'UPPER'
    elif core.istitle():
        cap = 'Title'
    elif core.islower():
        cap = 'lower'
    else:
        cap = 'mixed'
    if len(core) == 0:
        cclass = 'empty'
    elif all((c.isalpha() for c in core)):
        cclass = 'alpha'
    elif all((c.isdigit() for c in core)):
        cclass = 'digit'
    elif not any((c.isalnum() for c in core)):
        cclass = 'punct'
    else:
        cclass = 'mixed'
    lband = int(np.digitize(len(core), np.asarray(length_edges, np.float64)))
    return (bool(lead), cap, cclass, lband)

def decode_vocab(tokenizer, V=None):
    """The [V] list of decoded token strings for a HF tokenizer — the model-native FORM reference (the token
    text is part of the model artifact, not an external corpus). Each id -> `tokenizer.decode([id])` (byte-level
    BPE: the leading space is preserved). `V` defaults to the tokenizer's vocab size."""
    n = int(V) if V is not None else int(getattr(tokenizer, 'vocab_size', 0) or len(tokenizer))
    return [tokenizer.decode([i]) for i in range(n)]

def _form_feature_arrays(token_strings, length_edges):
    """Per-feature integer-coded arrays over the vocab (for vectorized profile matching)."""
    profiles = [token_form_profile(s, length_edges) for s in token_strings]
    V = len(profiles)
    lead = np.array([p[0] for p in profiles], bool)
    cap_codes = {v: i for i, v in enumerate(sorted({p[1] for p in profiles}))}
    ccl_codes = {v: i for i, v in enumerate(sorted({p[2] for p in profiles}))}
    cap = np.array([cap_codes[p[1]] for p in profiles], np.int64)
    ccl = np.array([ccl_codes[p[2]] for p in profiles], np.int64)
    lband = np.array([p[3] for p in profiles], np.int64)
    arrs = {'leading_space': lead, 'cap': cap, 'char_class': ccl, 'length_band': lband}
    return (profiles, arrs)

def form_matched_bands(token_strings, token_set, probs, band=2.5, length_edges=DEFAULT_LENGTH_EDGES, relax_ladder=DEFAULT_FORM_RELAX_LADDER, min_candidates=2, pool=None):
    """The per-token candidate BANDS (form-kind profile ∩ frequency band) with the DOCUMENTED relaxation
    ladder and a per-token relaxation RECORD — the "feasibility before draws" object (napkin 9).

    For each `token_set[i]`, the candidate band is the set of vocab tokens whose FORM profile matches
    `token_set[i]`'s on the currently-active features AND whose prior percentile is within `band` points.
    The strict (all-four-features) band always contains the real token itself, so it is never empty; but a
    band with fewer than `min_candidates` members yields a degenerate draw (only the token itself), so the
    ladder RELAXES form features softest-first (`relax_ladder`) until the band reaches `min_candidates` or
    the form constraint is exhausted. If even the form-free (frequency-only) band is short, the FREQUENCY
    band is widened geometrically (documented). Every relaxation is RECORDED per token — no silent fallback.

    `probs` is the [V] frequency reference (model-native `softmax(U@β)` or caller vector); `pool` (an id
    subset, default None) restricts the candidates. Returns a list of per-token dicts:
      {real_id, profile, candidates [ids], n_candidates, relax_rung (0 = strict), dropped_features,
       freq_relaxed (bool), freq_band}.
    """
    token_set = [int(t) for t in token_set]
    probs = np.asarray(probs, np.float64).ravel()
    V = probs.shape[0]
    strings = list(token_strings)
    if len(strings) != V:
        raise ValueError('form_matched_bands: len(token_strings) must equal len(probs) (the vocab size)')
    if any((t < 0 or t >= V for t in token_set)):
        raise ValueError('form_matched_bands: a token id is out of range for probs/token_strings')
    pct = prior_percentiles(probs)
    profiles, arrs = _form_feature_arrays(strings, length_edges)
    pool_mask = np.ones(V, bool)
    if pool is not None:
        pool_mask = np.zeros(V, bool)
        pool_mask[np.asarray(list(pool), np.int64)] = True
    active_sets = [set(FORM_FEATURES)]
    cur = set(FORM_FEATURES)
    for feat in relax_ladder:
        cur = cur - {feat}
        active_sets.append(set(cur))

    def _form_mask(active, real):
        m = np.ones(V, bool)
        for f in FORM_FEATURES:
            if f in active:
                m &= arrs[f] == arrs[f][real]
        return m
    reports = []
    for real in token_set:
        freq_mask = np.abs(pct - pct[real]) <= band
        chosen_rung, cand, freq_relaxed, cur_band = (None, None, False, float(band))
        for rung, active in enumerate(active_sets):
            c = np.where(_form_mask(active, real) & freq_mask & pool_mask)[0]
            if c.size >= min_candidates:
                chosen_rung, cand = (rung, c)
                break
        if chosen_rung is None:
            chosen_rung = len(active_sets) - 1
            cur = float(band)
            while True:
                c = np.where((np.abs(pct - pct[real]) <= cur) & pool_mask)[0]
                if c.size >= min_candidates or cur >= 100.0:
                    break
                cur *= 2.0
            cand, cur_band, freq_relaxed = (c, cur, cur > band)
            if cand.size == 0:
                cand = np.array([real], np.int64)
        dropped = [f for f in FORM_FEATURES if f not in active_sets[chosen_rung]]
        reports.append(dict(real_id=int(real), profile=profiles[real], candidates=np.asarray(cand, np.int64), n_candidates=int(cand.size), relax_rung=int(chosen_rung), dropped_features=dropped, freq_relaxed=bool(freq_relaxed), freq_band=float(cur_band)))
    return reports

def form_matched_token_sets(model, token_set, n_draws, seed, token_strings=None, tokenizer=None, backend=None, probs=None, band=2.5, length_edges=DEFAULT_LENGTH_EDGES, relax_ladder=DEFAULT_FORM_RELAX_LADDER, min_candidates=2, pool=None, distinct=True):
    """`n_draws` random token sets, each `|token_set|`-sized, drawn to MATCH the real set's FORM-KIND profile
    (leading-space / capitalization / character-class / length-band) AND its frequency band — the §VIII
    seventh-rung matched null, the C72 SEMANTIC-vs-FORM-KIND discriminator's instrument.

    Composes the frequency machinery: the frequency reference is MODEL-NATIVE (`probs=None` → `softmax(U@β)`
    via `prior.beta_floor_prior`; caller-overridable via `probs=`, uniform → the naive baseline) and the FORM
    reference is the token TEXT (`token_strings` [V], or a HF `tokenizer=` decoded via `decode_vocab`). Token
    i of every drawn set is drawn from the band of vocab tokens that share `token_set[i]`'s form profile AND
    sit within `band` percentile points — the DOCUMENTED relaxation ladder (`form_matched_bands`) handles
    short bands, recording every relaxation per token (no silent fallback). Positional correspondence is
    preserved (`draws[d][i]` is the form+frequency match of `token_set[i]`). `distinct=True` enforces
    within-draw distinct ids (best-effort). Deterministic in `seed`. Returns a list of `n_draws` lists of ints.
    """
    token_set = [int(t) for t in token_set]
    if probs is None:
        if model is None:
            raise ValueError('form_matched_token_sets: pass probs=[V] or a model — probs=None pulls the model-native prior softmax(U@β) (prior.beta_floor_prior)')
        from .prior import beta_floor_prior
        probs = beta_floor_prior(model, backend)
    probs = np.asarray(probs, np.float64).ravel()
    V = probs.shape[0]
    if token_strings is None:
        if tokenizer is None:
            raise ValueError('form_matched_token_sets: pass token_strings=[V] (or tokenizer=) — the model-native FORM reference (the token text; not an external corpus)')
        token_strings = decode_vocab(tokenizer, V)
    reports = form_matched_bands(token_strings, token_set, probs, band=band, length_edges=length_edges, relax_ladder=relax_ladder, min_candidates=min_candidates, pool=pool)
    bands = [r['candidates'] for r in reports]
    rng = np.random.default_rng(int(seed))
    draws = []
    for _ in range(int(n_draws)):
        chosen, chosen_set = ([], set())
        for cand in bands:
            tok = _draw_one(rng, cand, chosen_set if distinct else None)
            chosen.append(tok)
            if distinct:
                chosen_set.add(tok)
        draws.append(chosen)
    return draws
