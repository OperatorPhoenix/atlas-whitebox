"""denotation/ — THE DENOTATION PLANT (CANON §XVI / CONNECTIONS C81; instrument-completion package 2,
the first rung of the semantic-plant ladder).

C81's forward rule is "harden a soft grade by extending the PLANT, not the reader." The `semantics/`
drawer took the first step (the pure-form + pure-semantic image plants); this drawer takes the
DENOTATION step: a FORM-IDENTICAL symbol that refers to TWO different planted objects, the reference
resolved by CONTEXT STATE, produced by a REAL model forward whose downstream behavior DEPENDS on the
referent — and the instrument recovers the REFERENCE (which object), not the string/form.

  plant.py   — `build_denotation_plant` (the copy-head reference-delivery + conjunction-MUX
               dereference + semantic readout on a tiny frozen GPT-2), the three modes (denotation /
               twin matched-form control / randomized calibration member), `denotation_image` (the
               folded native read), `ground_truth_table` + `bank_ground_truth` (the banked reference
               table + weights hash), `mux_drives` (the truth-table verifier).
  reader.py  — `recover_reference` / `denotation_flip` (thin `semantics.residue_locus` callers: which
               object CLASS the image separates, and whether the recovered reference FLIPS with the
               context) + `reference_band` / `relative_reference` (the [139]-P5 calibration layer).

Gate: `--denotation-check` (`atlas_tools/_check_denotation.py`) — (1) the plant is exact + deterministic
(recon == model, weights-hash tie, the MUX truth table, the raw-image flip); (2) REFERENCE RECOVERY vs
the planted ground truth (the flip, both correct); (3) the MATCHED-FORM control (the mono-referential
twin does NOT flip; the symbol-swap kills the denotation); (4) the [139]-P5 CALIBRATION class (the
reader is not saturated — the real reference clears the random-component band, a random member does
not); (5) EVERY BAR FAILABLE (napkin 20b break-and-restore).

Scope (the honest limit): this licenses REFERENCE RECOVERY on PLANTED substrates only — it certifies
that the residue reader recovers a context-resolved reference where one was constructed. It is NOT a
real-model semantic claim. The named next rung is LATENT-STATE-REFERENCE (a symbol's referent carried
by a MUTABLE internal state; changing the state changes the correct downstream behavior with form held
fixed) — CANON §XVI / INSTRUMENT_COMPLETION.md package 2.
"""
from .plant import build_denotation_plant, denotation_image, denotation_classes, mux_drives, vocab_reference, ground_truth_table, bank_ground_truth, plant_weights_hash, V, VOCAB, D, C_A, C_B, SYM, ALT, THETA, MODES
from .reader import recover_reference, denotation_flip, score_class, reference_band, relative_reference
__all__ = ['build_denotation_plant', 'denotation_image', 'denotation_classes', 'mux_drives', 'vocab_reference', 'ground_truth_table', 'bank_ground_truth', 'plant_weights_hash', 'V', 'VOCAB', 'D', 'C_A', 'C_B', 'SYM', 'ALT', 'THETA', 'MODES', 'recover_reference', 'denotation_flip', 'score_class', 'reference_band', 'relative_reference']
