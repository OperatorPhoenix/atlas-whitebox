"""semantics/residue.py — THE SEMANTIC-BEYOND-FORM RESIDUE (C72 / CANON §XIV): the meaning quantity.

PROVENANCE: lifted VERBATIM from `experiments/148-c72-paired-claims/score_c72.py` at atlas-whitebox
commit 53ba28d6efa42980a5f69dc0003743423fe8fb3a (the [148] pre-data FREEZE, 2026-07-06) — the instrument
[148]/[154]/[156]/[157] imported via sys.path hacks; this lift ends that (engine-first). Definition code
is COPIED, never re-derived (napkin rule 5): `_split` / `residue_split` / `residue_locus` /
`_perm_contrast_exact` / `group_scores` and the frozen constants keep the source's exact bodies and seed
arithmetic (split seeds `seed0 + 7919*s`; the form-null draw seed = split seed + 3). The gate
(`--semantics-check`) ties this module to the source self-test's own printed numbers at <= 1e-12.

THE ONE QUANTITY — the RESIDUE (the meaning quantity, CONNECTIONS C72 / CANON §XIV):

    residue(c) = sep_sem(c)  −  median( form_matched_scramble_null(c) )

on the SAME folded write image, the SAME held-out semantic members, and the SAME non-member pool:

  sep_sem   = median(image[held-out semantic members]) − median(image[non-member pool])
              (the label_forecast separation of the labeler's SEMANTIC spec — one spec per locus)
  form null = the §VIII SEVENTH rung (nulls.form_matched_token_sets): non-member sets that REPRODUCE
              each held-out member's FORM-KIND profile (leading-space / capitalization / char-class /
              length-band) AND its frequency band, destroying semantic identity; sep_scr_i =
              median(image[scramble_i]) − median(image[pool]).

  residue > 0 ⟺ the semantic set separates BEYOND its own form-kind+frequency ⟺ genuine content.
  residue ≈ 0 ⟺ a PURE FORM operator (a real, labelable thing per C29 — NOT a failure).

── THE CALIBRATION TRAP (found at the [148] design; the reason the verdict is not the naive quantile) ──
The per-locus form null UNDER-DISPERSES relative to sep_sem's split-to-split sampling: the draws are
matched to the REALIZED held-out set, so they inherit its central tendency and spread ~1.7× tighter
than a fresh held-out median. Consequence: the naive bars `sep>form_p99` (a >0 test) and
`sep∈[p2.5,p97.5]` (an equivalence test) are ANTI-CONSERVATIVE — on a PURE-FORM gate plant, fixing the
image and varying only the split, the raw >0 bar FALSE-FIRES ~17% and the raw equivalence band covers
only ~57%. So the verdict is NOT the raw quantile. It is the PLANT-CALIBRATED signed z:

    z_residue(c) = (sep_sem − median(form_null)) / sd(form_null)        [per split]
    z_bar(c)     = median over M_SPLIT frozen split seeds of z_residue  [split-robust, deterministic]

    significant positive : z_bar >  K       (residue > 0; semantic content)
    EQUIVALENT (≈ 0)     : |z_bar| < K       (TOST-style; certified resolution δ = K·median(form_sd))
    significant negative : z_bar < −K       (residue < 0; the image AVOIDS the semantic class)

K = 3.0 is the PURE-FORM GATE-PLANT ceiling (the gate asserts: single-split |z|<K ≥ 95% coverage and
z>K ≤ 5% false-positive on the plant; applied to the less-dispersed split-median z_bar it is uniformly
conservative — the safe direction for BOTH endpoints).

LIFT NOTES (plumbing only; every definition body is byte-faithful to the source):
  - the form-null machinery is imported from `..nulls` exactly as the source imported it from
    `atlas_whitebox.nulls` (napkin 15: relative imports inside the package).
  - PANEL / POSITIVE / ZERO (the frozen [148] 12-locus panel) ride along because `group_scores`'
    E1/E2 registered endpoints are KEYED to them — they are part of the lifted definition, not config.
  - SEED_PERM is defined-but-unused in the source (the G2 permutation is EXACT — all C(n,k)
    partitions, no draw); preserved as-is.
  - the experiment-specific parts (calib / main / _panel_and_prior_exclusions / _engine_commit /
    the --science refusal) are NOT lifted — they stay with the experiment.
"""
import numpy as np
from ..nulls import form_matched_token_sets, form_matched_bands
PANEL = {('head', 10, 6): dict(tag='positive', role="copy head; [142] 'agent' family sep 2.02", reg='E1 residue>0'), ('neuron', 9, 860): dict(tag='positive', role="value neuron v=4 [134/135]; [142] 'ends-in-4' panel-strongest"), ('neuron', 10, 144): dict(tag='positive', role='value neuron v=19 [134/135]'), ('neuron', 10, 706): dict(tag='positive', role='value neuron v=19 [134/135]'), ('neuron', 9, 374): dict(tag='zero', role='escape organ; C29 capital-onset FORM; [142] sep 6.84', reg='E2 residue≈0'), ('neuron', 1, 73): dict(tag='zero', role='corps eraser [050]; [141] no key'), ('neuron', 2, 410): dict(tag='zero', role='corps eraser [050]; [142] form-kind sep 0.91'), ('neuron', 6, 1862): dict(tag='disclosed', role='decider/spine [050/093]'), ('neuron', 3, 1450): dict(tag='disclosed', role='decider [050]'), ('neuron', 10, 657): dict(tag='disclosed', role='decider [050]'), ('neuron', 4, 2555): dict(tag='disclosed', role='decider/spine [050/093]'), ('head', 7, 2): dict(tag='disclosed', role='wall head [139] A2')}
POSITIVE = tuple((k for k, v in PANEL.items() if v['tag'] == 'positive'))
ZERO = tuple((k for k, v in PANEL.items() if v['tag'] == 'zero'))
HOLDOUT_FRAC = 0.5
N_FORM = 2000
BAND = 2.5
MIN_CAND = 2
K_EQUIV = 3.0
M_SPLIT = 15
FIDELITY_FLOOR = 0.3
MIN_HELDOUT = 6
SEED_BASE = 720000
SEED_PERM = 720900

def _split(class_tokens, holdout_frac, seed):
    """Deterministic design/held-out split — mirrors label_forecast._split_class exactly."""
    toks = list(dict.fromkeys((int(t) for t in class_tokens)))
    if len(toks) < 2:
        raise ValueError('residue: a class needs >= 2 tokens to split')
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(toks))
    n_hold = max(1, min(len(toks) - 1, int(round(holdout_frac * len(toks)))))
    return ([toks[i] for i in order[n_hold:]], [toks[i] for i in order[:n_hold]])

def residue_split(logits, top_tokens, class_tokens, token_strings, probs, *, holdout_frac=HOLDOUT_FRAC, seed=0, n_form=N_FORM, band=BAND, min_candidates=MIN_CAND):
    """The C72 residue on ONE split. Returns the per-split record (sep_sem / form null / z_residue /
    fidelity / raw-quantile flags). `logits` [V] the exact folded image; `top_tokens` the visible
    top-k (held-out members appearing here EXCLUDED — post-diction guard); `class_tokens` the SEMANTIC
    spec; `token_strings` [V] the FORM reference; `probs` [V] the model-native frequency reference."""
    logits = np.asarray(logits, np.float64)
    V = logits.shape[0]
    design, hold = _split(class_tokens, holdout_frac, seed)
    seen = set((int(t) for t in top_tokens))
    hold_scored = [t for t in hold if t not in seen]
    n_excluded = len(hold) - len(hold_scored)
    members = set((int(t) for t in class_tokens)) | set(design) | set(hold)
    pool = np.array([t for t in range(V) if t not in members], np.int64)
    if not hold_scored or pool.size < len(hold_scored):
        return dict(void=True, n_excluded_seen=n_excluded)
    med_pool = float(np.median(logits[pool]))
    sep_sem = float(np.median(logits[np.asarray(hold_scored, np.int64)]) - med_pool)
    reports = form_matched_bands(token_strings, hold_scored, probs, band=band, min_candidates=min_candidates, pool=list(pool))
    fdraws = form_matched_token_sets(None, hold_scored, n_form, seed + 3, token_strings=token_strings, probs=probs, band=band, min_candidates=min_candidates, pool=list(pool))
    form_null = np.array([float(np.median(logits[np.asarray(s, np.int64)]) - med_pool) for s in fdraws])
    fmed, fsd = (float(np.median(form_null)), float(form_null.std()))
    residue = sep_sem - fmed
    z_residue = residue / (fsd + 1e-12)
    f_p95, f_p99 = (float(np.percentile(form_null, 95)), float(np.percentile(form_null, 99)))
    f_p25, f_p975 = (float(np.percentile(form_null, 2.5)), float(np.percentile(form_null, 97.5)))
    passed_form_raw = bool(sep_sem > f_p99)
    equivalent_raw = bool(f_p25 <= sep_sem <= f_p975)
    rungs = [r['relax_rung'] for r in reports]
    n_kept = [4 - len(r['dropped_features']) for r in reports]
    fidelity = dict(mean_rung=float(np.mean(rungs)), frac_strict=float(np.mean([r == 0 for r in rungs])), frac_any_form=float(np.mean([k > 0 for k in n_kept])), frac_freq_widened=float(np.mean([r['freq_relaxed'] for r in reports])), mean_n_candidates=float(np.mean([r['n_candidates'] for r in reports])))
    return dict(void=False, sep_sem=sep_sem, form_med=fmed, form_sd=fsd, residue=residue, z_residue=z_residue, form_p95=f_p95, form_p99=f_p99, form_p2_5=f_p25, form_p97_5=f_p975, passed_form_raw=passed_form_raw, equivalent_raw=equivalent_raw, n_heldout_scored=len(hold_scored), n_excluded_seen=n_excluded, form_null_width=float(form_null.max() - form_null.min()), reachable_sep=[float(logits[pool].min() - med_pool), float(logits[pool].max() - med_pool)], fidelity=fidelity, low_fidelity=bool(fidelity['frac_any_form'] < FIDELITY_FLOOR))

def residue_locus(logits, top_tokens, class_tokens, token_strings, probs, *, m_split=M_SPLIT, seed0=SEED_BASE, n_form=N_FORM, k=K_EQUIV, **kw):
    """Split-bootstrap the residue over `m_split` frozen split seeds; the verdict is on the split-median
    z_bar vs the plant-calibrated K. Deterministic. Returns the aggregated per-locus record."""
    splits = [residue_split(logits, top_tokens, class_tokens, token_strings, probs, seed=seed0 + 7919 * s, n_form=n_form, **kw) for s in range(m_split)]
    ok = [r for r in splits if not r.get('void')]
    if not ok:
        return dict(void=True, why='every split voided (held-out all visible / pool too small)')
    z = np.array([r['z_residue'] for r in ok])
    resid = np.array([r['residue'] for r in ok])
    sep = np.array([r['sep_sem'] for r in ok])
    fsd = np.array([r['form_sd'] for r in ok])
    z_bar = float(np.median(z))
    z_sd = float(z.std())
    sig_pos = bool(z_bar > k)
    sig_neg = bool(z_bar < -k)
    equivalent = bool(abs(z_bar) < k)
    delta_equiv = float(k * np.median(fsd))
    fid = {kk: float(np.median([r['fidelity'][kk] for r in ok])) for kk in ok[0]['fidelity']}
    return dict(void=False, n_splits=len(ok), z_bar=z_bar, z_sd=z_sd, residue_bar=float(np.median(resid)), sep_bar=float(np.median(sep)), form_sd_bar=float(np.median(fsd)), z_min=float(z.min()), z_max=float(z.max()), significant_positive=sig_pos, significant_negative=sig_neg, equivalent=equivalent, delta_equiv=delta_equiv, K=k, n_heldout_median=float(np.median([r['n_heldout_scored'] for r in ok])), form_null_width_median=float(np.median([r['form_null_width'] for r in ok])), fidelity=fid, low_fidelity=bool(fid['frac_any_form'] < FIDELITY_FLOOR), raw_passed_form_rate=float(np.mean([r['passed_form_raw'] for r in ok])), raw_equivalent_rate=float(np.mean([r['equivalent_raw'] for r in ok])), reachable_sep=ok[0]['reachable_sep'])

def _perm_contrast_exact(z, is_pos):
    """EXACT permutation of median(z[positive]) − median(z[zero]) over ALL C(n,k) anchor relabelings.
    With only ~7 anchors the random-draw null SATURATES (the observed extreme contrast IS the null max,
    so obs>p95 can never pass — napkin 16); the EXACT p-value is the honest magnitude bar. Returns
    (obs, null[all partitions], p_value, min_reachable_p = 1/C(n,k))."""
    from itertools import combinations
    z = np.asarray(z, float)
    is_pos = np.asarray(is_pos, bool)
    n = len(z)
    kk = int(is_pos.sum())
    obs = float(z[is_pos].mean() - z[~is_pos].mean())
    null = []
    for idx in combinations(range(n), kk):
        m = np.zeros(n, bool)
        m[list(idx)] = True
        null.append(z[m].mean() - z[~m].mean())
    null = np.array(null)
    p = float(np.mean(null >= obs))
    return (obs, null, p, float(1.0 / len(null)))

def group_scores(recs, k=K_EQUIV):
    """recs: {locus_tuple: residue_locus record}. E1/E2 registered endpoints + G1/G2/G3 group tests."""
    out = {}
    pos = [(kk, recs[kk]) for kk in POSITIVE if kk in recs and (not recs[kk].get('void'))]
    zer = [(kk, recs[kk]) for kk in ZERO if kk in recs and (not recs[kk].get('void'))]
    h = recs.get(('head', 10, 6))
    if h and (not h.get('void')):
        out['E1_L10H6'] = dict(z_bar=h['z_bar'], z_sd=h['z_sd'], residue=h['residue_bar'], passed=bool(h['significant_positive']), K=k, n_heldout=h['n_heldout_median'], low_fidelity=h['low_fidelity'])
    n = recs.get(('neuron', 9, 374))
    if n and (not n.get('void')):
        out['E2_n374'] = dict(z_bar=n['z_bar'], z_sd=n['z_sd'], residue=n['residue_bar'], delta_equiv=n['delta_equiv'], equivalent=bool(n['equivalent']), not_positive=bool(not n['significant_positive']), passed=bool(n['equivalent']), K=k, n_heldout=n['n_heldout_median'], low_fidelity=n['low_fidelity'])
    elig = [(kk, r) for kk, r in pos if r['n_heldout_median'] >= MIN_HELDOUT]
    n_pass = sum((1 for _, r in elig if r['significant_positive']))
    out['G1_recovery'] = dict(n_positive=len(pos), n_eligible=len(elig), n_significant=n_pass, passed=bool(n_pass >= 3), members={str(kk): dict(z_bar=r['z_bar'], passed=r['significant_positive'], n_heldout=r['n_heldout_median'], low_fidelity=r['low_fidelity']) for kk, r in pos})
    if len(pos) >= 2 and len(zer) >= 2:
        anchors = pos + zer
        z = np.array([r['z_bar'] for _, r in anchors])
        is_pos = np.array([True] * len(pos) + [False] * len(zer))
        obs, null, pval, min_p = _perm_contrast_exact(z, is_pos)
        out['G2_discrimination'] = dict(obs=obs, p_value=pval, min_reachable_p=min_p, n_partitions=len(null), null_width=float(null.max() - null.min()), dir_passed=bool(obs > 0), mag_passed=bool(pval <= 0.05), mag_bar_reachable=bool(min_p <= 0.05), null_moves=bool(null.max() - null.min() > 1e-12), note='7-anchor exact permutation: floor p=1/C(n,k); passes only near perfect separation (napkin 16 low-power disclosure)')
    n_zero_equiv = sum((1 for _, r in zer if r['equivalent']))
    out['G3_calibration'] = dict(n_zero_equivalent=n_zero_equiv, n_zero=len(zer), zero_detail={str(kk): dict(residue=r['residue_bar'], z_bar=r['z_bar'], equivalent=r['equivalent'], delta=r['delta_equiv']) for kk, r in zer}, passed=bool(n_zero_equiv >= max(2, len(zer) - 1) and n_pass >= 3))
    return out
