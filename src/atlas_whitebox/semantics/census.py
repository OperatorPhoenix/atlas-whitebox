"""semantics/census.py — THE CENSUS VERDICT LAYER: relative-to-calibration semantic verdicts
(the [158] SEMANTIC-SURFACE REPAIR RUNG; napkin rule 30; the [139]-P5 calibration-class rule;
the napkin-20b reachability guard).

PROVENANCE: experiment [158] (banked 2026-07-09, session 24) — THE SELF-CLASS SATURATION, an
INSTRUMENT finding: the residue's ABSOLUTE verdict (`residue_locus`'s z_bar vs the plant-calibrated
K = 3.0) is INVALID for IMAGE-DERIVED class specs. A "self-class" spec (the class = the image's own
top-M tokens) saturates by SELECTION: on the real model, 48/48 random gpt2 components cleared K at
medians +12.3/+12.6 — vs the [148] labeler-spec value neurons at +4.48. The session-25 feasibility
derivation reproduced the saturation ON THE EXISTING PLANT (no unembedding geometry needed): 24
pure-NOISE images read z_bar med +8.48 (24/24 > K) and 12 pure-FORM plants med +7.52 (12/12 > K)
through the self-class spec — the trap fires on structureless images and on the very plant family
that calibrated K.

WHY the absolute verdict is REFUSED on image-derived specs: K was calibrated on the pure-form gate
plant with a spec drawn INDEPENDENTLY of the image's realized values. A spec CONDITIONED on the
image (its own top-M) selects tokens at the image's upper tail, while the form-matched scramble
null draws form/frequency twins WITHOUT that conditioning — so the selected set separates from its
scrambles almost BY CONSTRUCTION, semantics or no semantics. The absolute z_bar > K flag on such a
spec is a selection artifact, not a meaning reading. `residue_census` therefore VOIDS the absolute
flags for `spec_source="image-derived"` (they ride along DISCLOSED, never as verdicts) and scores
RELATIVE to a same-machinery calibration class instead.

THE REPAIR (napkin rule 30, the [158] spec seed): census semantic claims need IMAGE-INDEPENDENT
class specs (labeler/held-out-derived — the [148]/[142]/[149] mode) OR scoring RELATIVE to a
same-machinery CALIBRATION CLASS; the calibration class ([139]-P5: random components through the
IDENTICAL machinery) rides EVERY residue census — it is what caught the saturation. The relative
verdict's p is the add-one exact rank p = (1 + #{cal_z >= obs_z}) / (1 + n_cal), with the
napkin-20b REACHABILITY guard built in: min_reachable_p = 1/(1 + n_cal), so with n_cal = 16 the
floor is 1/17 = 0.0588 > 0.05 and an alpha = 0.05 bar is structurally UNPASSABLE — n_cal must be
>= 19 for alpha = 0.05 (the gate's band uses n_cal = 24, floor 0.04).

The functions (numpy-level, deterministic, NO model access — the same layer as residue.py):

  self_class_spec   — the image-DERIVED spec constructor (spec = the image's own top-m token ids;
                      top_tokens = the visible top set `residue_split` excludes from scoring).
                      Provided so the construction is NAMED and testable; it is SELECTION-
                      CONFOUNDED — never score it against the absolute K.
  calibration_band  — aggregate a calibration class's `residue_locus` records into the band
                      (voids skipped and counted; the z list + med/sd/min/max/p5/p95).
  relative_residue  — ONE component vs the band: excess = z_bar − band median; the add-one exact
                      upper-tail rank p + the DISCLOSED anti-tail p (the [158] anti-concentration
                      hook's statistic); the reachability guard; the relative_positive verdict.
  residue_census    — the repaired census verdict layer: the calibration class is REQUIRED
                      ([139]-P5 — raises without it); the caller DECLARES the spec's provenance
                      (`spec_source` ∈ {"independent", "image-derived"} — the engine cannot infer
                      it); image-derived specs get their absolute flags VOIDED for verdicts
                      (copied under `absolute_*_disclosed`, never under their verdict names);
                      independent specs keep the absolute surface alongside the relative fields.
  min_rank_join     — the [158] duplicate-locus JOIN guard: banked rosters can contain DUPLICATE
                      loci (calibration draws colliding with fixed sets); joins key by
                      (locus, MIN rank), never locus alone — a naive locus-keyed last-wins join
                      silently picks the wrong record (the 0.0-tie assertion is what caught it).

Gate: `--semantics-check` cells (6)–(9) — the saturation exhibited on the plant, the repair's
specificity/power/direction, the API guards, and the min-rank join hazard made real.
"""
import numpy as np
SPEC_SOURCES = ('independent', 'image-derived')

def self_class_spec(logits, m=48, top_visible=8):
    """The IMAGE-DERIVED spec constructor: spec = the image's own top-`m` token ids (descending
    logit order); top_tokens = the top-`top_visible` ids (the visible set `residue_split` excludes
    from scoring). This construction is SELECTION-CONFOUNDED (the [158] finding): the spec is
    conditioned on the image's own upper tail, so it separates from its form-matched scrambles
    almost by construction — NEVER score it against the absolute K; it exists so image-derived
    census pipelines are explicit about what they built and can be scored RELATIVE to a
    same-machinery calibration class (`residue_census(spec_source="image-derived")`)."""
    logits = np.asarray(logits, np.float64)
    order = np.argsort(logits)[::-1]
    spec = [int(t) for t in order[:m]]
    top_tokens = [int(t) for t in order[:top_visible]]
    return (spec, top_tokens)

def calibration_band(cal_records):
    """Aggregate a calibration class's `residue_locus` records (a list) into the band the relative
    verdicts score against ([139]-P5: random components through the IDENTICAL machinery). Records
    with void=True are skipped and counted (n_void). Raises ValueError if no non-void records."""
    cal_records = list(cal_records)
    ok = [r for r in cal_records if not r.get('void')]
    n_void = len(cal_records) - len(ok)
    if not ok:
        raise ValueError('calibration_band: every calibration record is void — no band; the [139]-P5 calibration class must yield scoreable records')
    z = np.array([float(r['z_bar']) for r in ok], np.float64)
    return dict(n=len(ok), n_void=int(n_void), z=[float(v) for v in z], z_med=float(np.median(z)), z_sd=float(z.std()), z_min=float(z.min()), z_max=float(z.max()), z_p5=float(np.percentile(z, 5)), z_p95=float(np.percentile(z, 95)))

def relative_residue(record, band, alpha=0.05):
    """ONE component's relative verdict vs the calibration band. `record` a `residue_locus` record;
    `band` a `calibration_band` dict. Returns the relative record: excess = z_bar − band median;
    rank_p the ADD-ONE EXACT upper-tail p = (1 + #{cal_z >= z_bar}) / (1 + n_cal); rank_p_low the
    anti-tail (DISCLOSED — the [158] anti-concentration hook's statistic, never a primary verdict);
    the napkin-20b reachability guard (min_reachable_p = 1/(1+n_cal); bar_reachable — with a
    too-small band an alpha bar is structurally unpassable and NO verdict fires)."""
    if record.get('void'):
        return dict(void=True)
    z_bar = float(record['z_bar'])
    zc = np.asarray(band['z'], np.float64)
    n_cal = int(band['n'])
    excess = float(z_bar - float(band['z_med']))
    rank_p = float((1 + int(np.sum(zc >= z_bar))) / (1 + n_cal))
    rank_p_low = float((1 + int(np.sum(zc <= z_bar))) / (1 + n_cal))
    min_reachable_p = float(1.0 / (1 + n_cal))
    bar_reachable = bool(min_reachable_p <= alpha)
    return dict(void=False, z_bar=z_bar, excess=excess, rank_p=rank_p, rank_p_low=rank_p_low, min_reachable_p=min_reachable_p, bar_reachable=bar_reachable, relative_positive=bool(bar_reachable and rank_p <= alpha and (excess > 0)), relative_negative_disclosed=bool(bar_reachable and rank_p_low <= alpha and (excess < 0)), alpha=float(alpha))

def residue_census(component_records, cal_records, spec_source, alpha=0.05):
    """The REPAIRED census verdict layer (the [158] rung). `component_records`: {locus:
    residue_locus record}; `cal_records`: list of residue_locus records — the same-machinery
    CALIBRATION CLASS, REQUIRED ([139]-P5: it rides every residue census; raises without it);
    `spec_source`: the caller DECLARES the spec's provenance — "independent" (image-independent:
    labeler/held-out-derived) or "image-derived" (e.g. `self_class_spec`); the engine cannot infer
    it, so anything else raises. Per locus: the `relative_residue` record, PLUS the absolute
    surface — VOIDED for image-derived specs (the [158] saturation: flags copied under
    `absolute_*_disclosed`, `absolute_disclosed_only=True`, never emitted under their verdict
    names) or emitted under the usual names for independent specs."""
    if spec_source not in SPEC_SOURCES:
        raise ValueError(f"residue_census: spec_source must be one of {SPEC_SOURCES} — the caller declares the spec's provenance (the engine cannot infer it); got {spec_source!r}")
    if not cal_records:
        raise ValueError('residue_census: a same-machinery CALIBRATION CLASS is REQUIRED (the [139]-P5 rule — it rides every residue census; it is what caught the [158] self-class saturation); got no cal_records')
    band = calibration_band(cal_records)
    components = {}
    n_void = 0
    n_relative_positive = 0
    for locus, record in component_records.items():
        rec = relative_residue(record, band, alpha=alpha)
        if rec.get('void'):
            n_void += 1
            components[locus] = rec
            continue
        if spec_source == 'image-derived':
            rec['absolute_disclosed_only'] = True
            rec['absolute_significant_positive_disclosed'] = bool(record['significant_positive'])
            rec['absolute_equivalent_disclosed'] = bool(record['equivalent'])
            rec['absolute_significant_negative_disclosed'] = bool(record['significant_negative'])
        else:
            rec['significant_positive'] = bool(record['significant_positive'])
            rec['equivalent'] = bool(record['equivalent'])
            rec['significant_negative'] = bool(record['significant_negative'])
        n_relative_positive += int(rec['relative_positive'])
        components[locus] = rec
    return dict(spec_source=spec_source, alpha=float(alpha), band=band, components=components, n_relative_positive=int(n_relative_positive), summary=dict(n_components=len(components), n_void=int(n_void), n_relative_positive=int(n_relative_positive)))

def min_rank_join(roster):
    """The [158] duplicate-locus JOIN guard. `roster`: iterable of dicts with keys `locus`
    (hashable, e.g. a tuple), `rank` (int), `record` (the payload). Key by locus keeping the
    MIN-rank entry; ties on rank keep the first encountered. THE HAZARD ([158]): banked component
    rosters can contain DUPLICATE loci — calibration draws colliding with fixed sets — and a naive
    locus-keyed last-wins join (`{r["locus"]: r["record"] for r in roster}`) silently picks the
    WRONG record; the 0.0-tie assertion downstream is what caught the silent wrong pick. Joins key
    by (locus, MIN rank), never locus alone."""
    best_rank = {}
    out = {}
    for entry in roster:
        locus = entry['locus']
        rank = int(entry['rank'])
        if locus not in best_rank or rank < best_rank[locus]:
            best_rank[locus] = rank
            out[locus] = entry['record']
    return out
