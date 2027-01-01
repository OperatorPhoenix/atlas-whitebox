"""characterize/label_forecast.py — MEANING AS A SCORED FORECAST (the CANON §XIV closure path:
a label promoted from a description of what was seen to a PREDICTION about what was never seen).

`label.predictive_check` scores a label against the SAME evidence image the labeler consulted —
it validates the description. This module adds the forecast grade: the label, read as a CLASS
SPEC (a set of token ids the locus is claimed to be "about"), must predict the locus's exact
read on HELD-OUT members of that class — items the labeler never saw. Meaning is closed the way
everything here closes: the description predicts the read on fresh material, pred vs null.

The disciplines preserved (docs/ATLAS_TOOLS.md):
  1. The SCORE is exact and from-weights: it reads the SAME evidence image `locus_evidence`
     produced (no forward mutated, no corpus); the statistic is a separation of exact logit-image
     values with a seeded permutation null — never NL agreement.
  2. The LABEL stays NON-LOAD-BEARING: forecasting mutates nothing; the evidence record is
     bit-identical before and after.
  3. LEAKAGE is guarded loudly: design/held-out overlap raises; held-out members that appeared in
     the evidence record's VISIBLE top-k (what the labeler was shown) are EXCLUDED from scoring
     and counted — scoring them would be post-diction (napkin 3's bar applied to semantics).

`label_forecast(evidence, class_tokens, ...)` splits the class into design/held-out halves
(seeded, deterministic) unless an explicit held-out set is given, then scores:
  sep        = median(image[held-out members]) − median(image[non-members])
  null       = the same statistic under `n_null` seeded random draws of |held-out|-sized token
               sets from the non-member pool (the class-label permutation null)
  passed     = sep > null p99          (the forecast grade)
  strict_margin = min(held-out) − max(non-members)   (the predictive_check form on unseen
               members — reported, harsher, not the primary bar)

THE FREQUENCY BAR ([142]'s filed debt — the class-permutation null is frequency-WEAK on
real-vocab claims: real held-out members are FREQUENT tokens, and the non-member pool is
mostly RARE tokens with systematically lower image values, so `sep` looks big just because the
class is frequent — the [142] catch, 10/12 passed incl. declared-incoherent classes). When a
frequency reference is available (`model`/`backend` → the model-native `softmax(U@β)` via
`prior.beta_floor_prior`, or an explicit `freq_probs=` vector — no corpus), a SECOND in-module
bar is computed and returned ALONGSIDE the class-perm bar: the same statistic under `n_null`
FREQUENCY-MATCHED draws of non-members (`nulls.frequency_matched_token_sets`, §VIII sixth rung,
pooled to the non-members), so the frequency-carried separation is subtracted. The caller sees
both p-values (`p_value` / `p_value_freq`, `passed` / `passed_freq`). Backward-compatible: with
no frequency reference the freq keys are OMITTED and the returned dict is unchanged.

THE FORM BAR (C72 — the §VIII SEVENTH rung; ds4_c72 §10.2's engine lift centralized). One rung
past frequency: a class can separate not only because its members are FREQUENT but because they
share a FORM KIND (all leading-space, all UPPER, all short digits, …) and the embedding carries a
form-correlated direction. When a FORM reference is available (`token_strings=[V]` decoded vocab, or
a HF `tokenizer=` — model-native metadata, no corpus) AND a frequency reference for the band, a
THIRD in-module bar is computed alongside the class-perm and frequency bars: the same statistic under
`n_null` FORM-MATCHED SCRAMBLE draws (`nulls.form_matched_token_sets`, pooled to non-members), which
preserve each held-out member's form-kind profile AND frequency band while destroying semantic
identity — so BOTH the form- and the frequency-carried separation are subtracted and only genuine
content survives (the C72 residue, `sep − form-matched sep`, centralized as a bar). The caller sees
`form_null_p95/p99`, `p_value_form`, `passed_form`, `form_band`. Backward-compatible: with no form
reference the form keys are OMITTED. No silent fallback — asking for the form bar (a form reference)
without a frequency reference for its band raises loudly.

Gated by `--label-forecast-check`: a planted concept class where the CORRECT spec's held-out
half separates (> p99) and a WRONG spec sits inside its null; the leakage guard raises; the
seen-in-top-k exclusion works; deterministic under seed; a FREQUENCY-ARTIFACT label that
passes the class-perm bar is CAUGHT by the frequency bar (a genuine class passes both); and a
pure-FORM-ARTIFACT label that clears BOTH the class-perm and frequency bars is CAUGHT by the form
bar (a genuine class passes all three).
"""
import numpy as np
_TOL = 1e-09

def _split_class(class_tokens, holdout_frac, seed):
    """Deterministic design/held-out split of a class-token list (seeded shuffle; at least one
    token on each side)."""
    toks = list(dict.fromkeys((int(t) for t in class_tokens)))
    if len(toks) < 2:
        raise ValueError('label_forecast: a class needs >= 2 tokens to split design/held-out')
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(toks))
    n_hold = max(1, min(len(toks) - 1, int(round(holdout_frac * len(toks)))))
    hold = [toks[i] for i in order[:n_hold]]
    design = [toks[i] for i in order[n_hold:]]
    return (design, hold)

def label_forecast(evidence, class_tokens, design_tokens=None, heldout_tokens=None, holdout_frac=0.5, n_null=2000, seed=0, model=None, backend=None, freq_probs=None, freq_band=2.5, token_strings=None, tokenizer=None, form_band=None, form_min_candidates=2):
    """Score a class-spec label as a FORECAST on held-out class members, against the evidence
    image of `locus_evidence` (any image_mode; the record is consumed read-only).

    `class_tokens` = the label's claimed class (token ids). Either pass `design_tokens` +
    `heldout_tokens` explicitly (they must be disjoint — the guard raises), or let the seeded
    split carve `class_tokens` into design/held-out halves. Held-out members that appear in the
    evidence record's visible `top_tokens` are EXCLUDED from scoring (the labeler saw them;
    scoring them is post-diction) and counted in `n_excluded_seen`.

    THE FREQUENCY BAR: when a frequency reference is available (an explicit `freq_probs=` [V]
    vector, or a `model` whose model-native `softmax(U@β)` is pulled via `prior.beta_floor_prior`
    — no corpus), a SECOND null is computed alongside the class-perm null: the same statistic
    under `n_null` FREQUENCY-MATCHED non-member draws (`nulls.frequency_matched_token_sets`,
    pooled to the non-members, matched per-position to the held-out members' frequency band). The
    returned dict then GAINS `freq_null_p95, freq_null_p99, p_value_freq, passed_freq, freq_band`.
    With no frequency reference these keys are OMITTED (backward-compatible).

    THE FORM BAR (C72 — the §VIII seventh rung, ds4_c72 §10.2's engine lift): when a FORM reference
    is available (`token_strings=[V]` decoded vocab, or a HF `tokenizer=` decoded via
    `nulls.decode_vocab` — model-native metadata, no corpus) AND a frequency reference for the band,
    a THIRD null is computed: the same statistic under `n_null` FORM-MATCHED SCRAMBLE draws
    (`nulls.form_matched_token_sets`, pooled to the non-members), each held-out member replaced by a
    non-member sharing its form-kind profile (leading-space / capitalization / character-class /
    length-band) AND its frequency band (`form_band`, default `freq_band`; `form_min_candidates`
    controls the relaxation ladder). The returned dict then GAINS `form_null_p95, form_null_p99,
    p_value_form, passed_form, form_band`. With no form reference these keys are OMITTED
    (backward-compatible); a form reference WITHOUT a frequency reference for the band raises loudly
    (no silent fallback).

    Returns dict(sep, null_p95, null_p99, p_value, passed, strict_margin, n_heldout_scored,
    n_excluded_seen, design_tokens, heldout_scored, n_null, seed [, freq_null_p95, freq_null_p99,
    p_value_freq, passed_freq, freq_band] [, form_null_p95, form_null_p99, p_value_form, passed_form,
    form_band]). Consumes the evidence record without mutating it."""
    logits = np.asarray(evidence['logits'], np.float64)
    V = logits.shape[0]
    if heldout_tokens is None:
        design, hold = _split_class(class_tokens, holdout_frac, seed)
    else:
        design = [int(t) for t in (design_tokens if design_tokens is not None else class_tokens)]
        hold = [int(t) for t in heldout_tokens]
    overlap = set(design) & set(hold)
    if overlap:
        raise AssertionError(f'label_forecast: design/held-out LEAKAGE — overlapping tokens {sorted(overlap)} (the forecast must be scored on unseen members)')
    bad = [t for t in set(design) | set(hold) if not 0 <= t < V]
    if bad:
        raise ValueError(f'label_forecast: token ids outside the vocab: {sorted(bad)}')
    seen = set((int(t) for t in evidence.get('top_tokens', [])))
    hold_scored = [t for t in hold if t not in seen]
    n_excluded = len(hold) - len(hold_scored)
    if not hold_scored:
        return dict(sep=float('nan'), null_p95=float('nan'), null_p99=float('nan'), p_value=float('nan'), passed=False, strict_margin=float('nan'), n_heldout_scored=0, n_excluded_seen=n_excluded, design_tokens=design, heldout_scored=[], n_null=int(n_null), seed=int(seed), void='every held-out member was visible in the evidence top-k')
    members = set((int(t) for t in class_tokens)) | set(design) | set(hold)
    pool = np.array([t for t in range(V) if t not in members], np.int64)
    if pool.size < len(hold_scored):
        raise ValueError('label_forecast: non-member pool smaller than the held-out set')
    hvals = logits[np.array(hold_scored, np.int64)]
    pvals = logits[pool]
    sep = float(np.median(hvals) - np.median(pvals))
    strict = float(hvals.min() - pvals.max())
    rng = np.random.default_rng(seed + 1)
    null = np.empty(int(n_null))
    med_pool = float(np.median(pvals))
    for i in range(int(n_null)):
        draw = rng.choice(pool, size=len(hold_scored), replace=False)
        null[i] = float(np.median(logits[draw]) - med_pool)
    p95, p99 = (float(np.percentile(null, 95)), float(np.percentile(null, 99)))
    p_value = float((1 + np.sum(null >= sep)) / (1 + null.size))
    result = dict(sep=sep, null_p95=p95, null_p99=p99, p_value=p_value, passed=bool(sep > p99), strict_margin=strict, n_heldout_scored=len(hold_scored), n_excluded_seen=n_excluded, design_tokens=design, heldout_scored=hold_scored, n_null=int(n_null), seed=int(seed))
    resolved_probs = None
    if freq_probs is not None:
        resolved_probs = np.asarray(freq_probs, np.float64).ravel()
    elif model is not None:
        from ..prior import beta_floor_prior
        resolved_probs = np.asarray(beta_floor_prior(model, backend), np.float64).ravel()
    if resolved_probs is not None:
        from ..nulls import frequency_matched_token_sets
        fdraws = frequency_matched_token_sets(None, hold_scored, int(n_null), seed + 2, probs=resolved_probs, band=freq_band, pool=pool, distinct=True)
        fnull = np.array([float(np.median(logits[np.asarray(s, np.int64)]) - med_pool) for s in fdraws])
        fp95, fp99 = (float(np.percentile(fnull, 95)), float(np.percentile(fnull, 99)))
        pf = float((1 + np.sum(fnull >= sep)) / (1 + fnull.size))
        result.update(freq_null_p95=fp95, freq_null_p99=fp99, p_value_freq=pf, passed_freq=bool(sep > fp99), freq_band=float(freq_band))
    if token_strings is not None or tokenizer is not None:
        if resolved_probs is None:
            raise ValueError('label_forecast: the form bar (token_strings=/tokenizer=) needs a frequency reference for its band — pass freq_probs=[V] or model= (softmax(U@β)); no silent fallback')
        from ..nulls import form_matched_token_sets
        fb = freq_band if form_band is None else form_band
        mdraws = form_matched_token_sets(None, hold_scored, int(n_null), seed + 3, token_strings=token_strings, tokenizer=tokenizer, probs=resolved_probs, band=fb, pool=pool, min_candidates=int(form_min_candidates), distinct=True)
        mnull = np.array([float(np.median(logits[np.asarray(s, np.int64)]) - med_pool) for s in mdraws])
        mp95, mp99 = (float(np.percentile(mnull, 95)), float(np.percentile(mnull, 99)))
        pm = float((1 + np.sum(mnull >= sep)) / (1 + mnull.size))
        result.update(form_null_p95=mp95, form_null_p99=mp99, p_value_form=pm, passed_form=bool(sep > mp99), form_band=float(fb))
    return result

def forecast_label_locus(locus, model, class_tokens, backend=None, top_k=8, image_mode='folded', freq_null=True, form_null=False, states=None, reduce='mean', form_profile=False, token_strings=None, tokenizer=None, length_edges=None, **kw):
    """Convenience composition: `locus_evidence` (read-only, from-weights) + `label_forecast` on
    a claimed class. Returns dict(locus, evidence, forecast). `freq_null=True` (default) passes the
    model through so the forecast reports the frequency bar (class-perm + the model-native
    frequency-matched null); the model-native `softmax(U@β)` is the natural frequency reference when the
    model is in hand. `form_null=True` (opt-in) ADDITIONALLY forwards the FORM reference
    (`token_strings`/`tokenizer`) to `label_forecast` so the forecast also reports the C72 form bar; it
    raises if no form reference is supplied (no silent fallback).

    The full evidence-channel surface forwards to `locus_evidence` so a [145]-style extraction pack can
    request the DELIVERED image (`image_mode="delivered"` + operating `states`/`reduce` — the 19b-native
    late-layer-honest object) and/or the FORM-CLASS fingerprint (`form_profile=True` +
    `token_strings`/`tokenizer`); the forecast is then scored on whatever image the record carries and the
    form fields ride ALONGSIDE (non-load-bearing — the score reads only `logits`/`top_tokens`)."""
    from .label import locus_evidence
    ev = locus_evidence(locus, model, backend=backend, top_k=top_k, image_mode=image_mode, states=states, reduce=reduce, form_profile=form_profile, token_strings=token_strings, tokenizer=tokenizer, length_edges=length_edges)
    if freq_null and 'freq_probs' not in kw and ('model' not in kw):
        kw = dict(kw, model=model, backend=backend)
    if form_null:
        if token_strings is None and tokenizer is None:
            raise ValueError('forecast_label_locus: form_null=True needs the FORM reference token_strings=[V] or tokenizer= (the model-native vocabulary text; no silent fallback)')
        kw = dict(kw, token_strings=token_strings, tokenizer=tokenizer)
        if 'freq_probs' not in kw and 'model' not in kw:
            kw = dict(kw, model=model, backend=backend)
    fc = label_forecast(ev, class_tokens, **kw)
    return dict(locus=tuple(locus), evidence=ev, forecast=fc)
