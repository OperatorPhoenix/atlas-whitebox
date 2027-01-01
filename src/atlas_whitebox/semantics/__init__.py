"""semantics/ — the SEMANTIC-BEYOND-FORM RESIDUE drawer (C72 / CANON §XIV; the [148] lift).

The meaning instrument five banked experiments lean on ([148]/[154]/[156]/[157] imported the source
module via sys.path hacks; this drawer ends that — engine-first). Lifted VERBATIM-FAITHFUL from
`experiments/148-c72-paired-claims/score_c72.py` at atlas-whitebox commit
53ba28d6efa42980a5f69dc0003743423fe8fb3a (the [148] pre-data FREEZE):

  residue.py — the residue core: `residue_split` (the C72 residue on one deterministic split:
      sep_sem − median(form-matched scramble null), on the same image/held-out/pool) and
      `residue_locus` (the split-bootstrap verdict: the plant-calibrated z_bar vs K_EQUIV —
      significant-positive / EQUIVALENT / significant-negative), plus the group layer
      (`group_scores`: E1/E2 registered endpoints + G1 recovery / G2 exact-permutation
      discrimination / G3 calibration) and the frozen constants.
  plant.py — THE SEMANTIC PLANT: the program's first planted ground truth for MEANING
      (`synthetic_vocab` + `plant_pure_form` the K ceiling + `plant_pure_semantic` planted
      aboutness; form-identical twins by construction via `nulls.form_matched_token_sets`).
  census.py — THE CENSUS VERDICT LAYER (the [158] SEMANTIC-SURFACE REPAIR RUNG; napkin rule 30):
      the residue's absolute z_bar-vs-K verdict is INVALID for IMAGE-DERIVED class specs — a
      self-class spec (the image's own top-M tokens, `self_class_spec`) saturates by SELECTION
      (48/48 random gpt2 components cleared K; the pure-noise/pure-form plants clear it too), so
      census semantics score RELATIVE to a same-machinery calibration class ([139]-P5, REQUIRED):
      `calibration_band` + `relative_residue` (the add-one exact rank p, the disclosed anti-tail,
      the napkin-20b reachability guard) + `residue_census` (the verdict layer: image-derived
      specs get their absolute flags VOIDED to `absolute_*_disclosed`) + `min_rank_join` (the
      [158] duplicate-locus join guard: key by (locus, MIN rank), never locus alone).

Gate: `--semantics-check` (`atlas_tools/_check_semantics.py`) — ties the lifted module to the source
self-test's own frozen numbers at <= 1e-12 (bit-compatibility with the banked instrument) + the
twin-discrimination cell + determinism + the group/permutation layer, PLUS the census cells (6)–(9)
(the saturation exhibited on the plant; the repair's specificity/power; the join hazard made real).
"""
from .residue import residue_split, residue_locus, group_scores, PANEL, POSITIVE, ZERO, HOLDOUT_FRAC, N_FORM, BAND, MIN_CAND, K_EQUIV, M_SPLIT, FIDELITY_FLOOR, MIN_HELDOUT, SEED_BASE, SEED_PERM
from .plant import synthetic_vocab, plant_pure_form, plant_pure_semantic
from .census import self_class_spec, calibration_band, relative_residue, residue_census, min_rank_join
__all__ = ['residue_split', 'residue_locus', 'group_scores', 'PANEL', 'POSITIVE', 'ZERO', 'HOLDOUT_FRAC', 'N_FORM', 'BAND', 'MIN_CAND', 'K_EQUIV', 'M_SPLIT', 'FIDELITY_FLOOR', 'MIN_HELDOUT', 'SEED_BASE', 'SEED_PERM', 'synthetic_vocab', 'plant_pure_form', 'plant_pure_semantic', 'self_class_spec', 'calibration_band', 'relative_residue', 'residue_census', 'min_rank_join']
