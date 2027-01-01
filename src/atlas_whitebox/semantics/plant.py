"""semantics/plant.py — THE SEMANTIC PLANT: the program's first PLANTED GROUND TRUTH FOR MEANING.

PROVENANCE: lifted VERBATIM from `experiments/148-c72-paired-claims/score_c72.py` at atlas-whitebox
commit 53ba28d6efa42980a5f69dc0003743423fe8fb3a (the [148] pre-data FREEZE, 2026-07-06):
`_synthetic_vocab` / `_plant_pure_form` / `_plant_pure_semantic`, public names here
(`synthetic_vocab` / `plant_pure_form` / `plant_pure_semantic`), same seeds/params, bodies byte-faithful.

Every other gate plants a COMPUTATION and reads it back; these plant MEANING itself:

  - `plant_pure_form` supplies the CEILING (K_EQUIV's calibration): the image knows ONLY a form KIND
    (one big form group boosted); any "semantic" spec drawn inside it is indistinguishable from its
    form-matched scrambles → residue ≈ 0 BY CONSTRUCTION. The pure-form plant is what calibrates the
    plant-calibrated z ceiling K (and is where the [148] design measured the naive raw-quantile bars
    anti-conservative — the reason the verdict is the calibrated z, never the raw quantile).
  - `plant_pure_semantic` supplies planted ABOUTNESS: a SPECIFIC token set spanning MULTIPLE forms is
    boosted BEYOND its form+frequency prediction → residue > 0 BY CONSTRUCTION (a class the image is
    ABOUT, not a form it prefers).
  - FORM-IDENTICAL TWINS BY CONSTRUCTION: a form-matched draw of the boosted spec
    (`nulls.form_matched_token_sets`) reproduces every member's form-kind profile + frequency band
    while destroying semantic identity — the boosted class clears K while its twin reads inside the
    equivalence band (the `--semantics-check` twin-discrimination cell).

`synthetic_vocab` builds the vocabulary the plants live on: V constructed token strings drawn from six
form templates (leading-space capitalized / leading-space lower / no-space lower / digits / all-caps
2-grams / leading-space long capitalized), a log-normal frequency prior, and the `token_form_profile`
grouping — so form kind, frequency, and semantic identity are three SEPARABLE axes.
"""
import numpy as np
from ..nulls import token_form_profile

def synthetic_vocab(V=900, seed=0):
    rng = np.random.default_rng(seed)
    letters = 'abcdefghijklmnopqrstuvwxyz'
    strings = []
    for _ in range(V):
        t = rng.integers(0, 6)
        if t == 0:
            s = ' ' + rng.choice(list(letters)).upper() + ''.join(rng.choice(list(letters), size=rng.integers(2, 4)))
        elif t == 1:
            s = ' ' + ''.join(rng.choice(list(letters), size=rng.integers(5, 7)))
        elif t == 2:
            s = ''.join(rng.choice(list(letters), size=rng.integers(3, 5)))
        elif t == 3:
            s = str(int(rng.integers(0, 100)))
        elif t == 4:
            s = ''.join(rng.choice(list(letters), size=2)).upper()
        else:
            s = ' ' + rng.choice(list(letters)).upper() + ''.join(rng.choice(list(letters), size=rng.integers(7, 10)))
        strings.append(s)
    logp = rng.normal(0, 1.5, V)
    probs = np.exp(logp)
    probs /= probs.sum()
    groups = {}
    for i, s in enumerate(strings):
        groups.setdefault(token_form_profile(s), []).append(i)
    return (strings, probs, groups)

def plant_pure_form(V, groups, rng, hi=6.0, noise=0.4):
    """Image knows ONLY form kind (one big form group boosted); the 'semantic' spec is a subset of it →
    form-matched scrambles (same form) separate too → residue ≈ 0 (the pure-form endpoint + FP control)."""
    big = max(groups.values(), key=len)
    logits = rng.normal(0, noise, V)
    logits[np.asarray(big)] += hi
    spec = list(rng.choice(big, size=min(48, len(big)), replace=False))
    return (logits, spec, list(np.argsort(logits)[::-1][:8]))

def plant_pure_semantic(V, groups, rng, hi=6.0, noise=0.4):
    """Image knows a SPECIFIC token set spanning MULTIPLE forms → form-matched scrambles (other tokens of
    matched form) are NOT boosted → residue > 0 (semantic recovery / power)."""
    spec = list(rng.choice(np.arange(V), size=48, replace=False))
    logits = rng.normal(0, noise, V)
    logits[np.asarray(spec)] += hi
    return (logits, spec, list(np.argsort(logits)[::-1][:8]))
