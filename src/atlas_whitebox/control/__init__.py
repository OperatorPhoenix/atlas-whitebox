"""control/ — the CONTROL-GEOMETRY drawer: three already-repeated objects packaged as one gated
capability (H45, `--control-check`). Two NATIVE reads over the gated readers + one protocol record.

1. delivery.delivery_pullback — the FIXED-NORM delivered-margin coordinate r_s of a write row (the
   [167] σ-fixed ĝ construction): the row-space pullback with Δm_s^{σ-fixed}(δw) = ⟨r_s, δw⟩, its
   unit r̂_s, the delivery projection w·r̂_s, and the erase family δ_s(u) = −u·(w·r̂_s)·r̂_s. Certified
   linear at machine zero (the σ-fixed linearity certificate).

2. anatomy.decision_anatomy — the shared [166]/[168] per-state DECISION-ANATOMY object A_s (k*,
   members, prior share v_lnf/M, cancellation ratio CS = pos_mass/M, tier profile by L-band, roster
   overlap, the L3-L8 strict organ, store-tier neuron members), COMPOSED over from_weights_fan /
   neuron_decompose / calculus.corner.deciding_set (it does not fork them). Plus the two FROZEN
   classifier rules classify_anatomy_166 (CAP_HIT→UPSTREAM-ORGAN→STORE-ORGAN→FLOOR) and
   classify_anatomy_ds16 (bench / prior-closed-cancellation / second-committee / unresolved).

3. continuation.lint_continuation_record — the intervention-continuation record type + linter
   (protocol machinery, STATE_EVENT_SCHEMA "Intervention-conditioned records"): rejects overwriting
   a base row, a missing decoder-policy declaration, and an inherited (non-re-derived) post-edit
   deciding set.

4. cancellation.{censored_redundancy, fixed_fan_robustness, cancellation_pair,
   injection_certificate, sham_pair} — THE C92/C100
   CONTROL PACKAGE (instrument-completion package 1): a RIGHT-CENSORED redundancy reader that keeps
   CAP_HIT a censored object (never treats `>= cap` as a number) + a censoring-robust graded scalar
   `eff_positives`; and the certified cancellation-only INJECTION coordinate for [172] — the +/-
   paired write construction (net fixed-σ margin cancels exactly, opposing mass rises), its exact
   pre/post native re-forward certificate (|ΔM| <= floor, CS moved as predicted, selection invariant),
   and the CS-flat matched sham. Composes deciding_set / participation_ratio / delivery_pullback /
   grafted_write / decision_anatomy — no fork.

   `fixed_fan_robustness` is the adjacent C100 exact warranty: it certifies κ=2CS−1 and the sharp
   ``1/κ`` boundary under a declared coordinatewise-relative perturbation of the fixed fan, including
   the explicit boundary-reaching adversary. It does not promote that local envelope to a native edit.

Gate: `--control-check` (`check_control`) — the delivery-pullback identity vs the [167] banked d2,
the three-archetype anatomy discrimination (STORE-ORGAN / FLOOR / SECOND-COMMITTEE, three exact
ties), the continuation-record lint (planted valid + three rejections), the CENSORED-REDUNDANCY
planted cell (realistic scale, closed-form ground truth), and the CANCELLATION-INJECTION planted
cell (tiny gpt2: the pair cancels + certifies, the sham is fan-verified flat).
"""
from .delivery import delivery_pullback, delivery_projection, erase_family, delivery_pullback_at_state
from .anatomy import decision_anatomy, classify_anatomy_166, classify_anatomy_ds16, ORGAN_BAND, STORE_TIERS
from .continuation import lint_continuation_record, continuation_record_template, CONTINUATION_RECORD_SCHEMA, MODES, DECODER_POLICIES, FATES
from .cancellation import censored_redundancy, fixed_fan_robustness, cancellation_pair, injection_certificate, sham_pair
__all__ = ['delivery_pullback', 'delivery_projection', 'erase_family', 'delivery_pullback_at_state', 'decision_anatomy', 'classify_anatomy_166', 'classify_anatomy_ds16', 'ORGAN_BAND', 'STORE_TIERS', 'lint_continuation_record', 'continuation_record_template', 'CONTINUATION_RECORD_SCHEMA', 'MODES', 'DECODER_POLICIES', 'FATES', 'censored_redundancy', 'fixed_fan_robustness', 'cancellation_pair', 'injection_certificate', 'sham_pair', 'check_control']

def check_control():
    """The control/ drawer gate — see `_gate.check_control`."""
    from ._gate import check_control as _cc
    return _cc()
