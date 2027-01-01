"""construct/reading.py — the σ-shadow READING law (the read-side discipline a planted net is read under).

When you read a planted feature through `ln_f` (or a pre-MLP `ln_2`), the read divides by the residual's σ. σ DRIFTS
with the injected magnitude, so an ABSOLUTE magnitude read is σ-APPROXIMATE. But a RATIO of two contributions computed
in the SAME forward divides by the SAME σ, so σ CANCELS EXACTLY — read a ratio when you want an exact magnitude.

This matters for verifying a planted gain (the construct gate's "magnitude match"): two planted neurons read in one
forward have their σ (and any shared input scale) cancel in their contribution ratio, so the ratio recovers the ratio
of their planted WRITE gains to machine precision — the exact magnitude check, no σ bookkeeping.

The deeper law (e75/e80): to prove a composition is additive (not a non-additivity), DON'T assert "it's σ" — READ it.
Read each primitive's contribution ALONE vs composed; if every group compresses by the SAME ratio, it is one shared LN
σ (the ratio-match IS the proof), not a non-additive interaction. `read_ratio` is the tool for that check.

Pure (operates on a `con` dict from `from_weights_fan` or a per-neuron contribution array — no model).
"""
import numpy as np

def read_ratio(con, k1, k2):
    """The σ-EXACT magnitude read: con[k1] / con[k2] for two keys of a fan `con` (a dict from `from_weights_fan`) OR
    two indices of a per-neuron contribution array (from `neuron_decompose`). Both contributions divide by the same
    read-position σ, so σ cancels — the ratio is exact even though each absolute magnitude is σ-approximate. Use it to
    verify a planted gain ratio (== the ratio of the planted write gains) without σ bookkeeping."""
    a = con[k1] if isinstance(con, dict) else np.asarray(con, np.float64)[k1]
    b = con[k2] if isinstance(con, dict) else np.asarray(con, np.float64)[k2]
    return float(a) / float(b)

def ratios_match(values_a, values_b, tol=1e-09):
    """The e75/e80 additivity VERIFICATION: given a set of contributions read ALONE (`values_a`) and the SAME set read
    COMPOSED (`values_b`), return (all_match, ratios) — whether every group compressed by the SAME factor. A uniform
    ratio is the proof that the only difference is one shared LN σ (additive up to σ), not a non-additive interaction.
    `values_a`/`values_b` are equal-length sequences of contributions. Returns (bool, list[float])."""
    a = np.asarray(values_a, np.float64)
    b = np.asarray(values_b, np.float64)
    ratios = [float(x / y) if abs(y) > 1e-300 else float('nan') for x, y in zip(a, b)]
    finite = [r for r in ratios if np.isfinite(r)]
    ok = bool(finite) and max(finite) - min(finite) < tol * max(1.0, abs(np.mean(finite)))
    return (ok, ratios)
