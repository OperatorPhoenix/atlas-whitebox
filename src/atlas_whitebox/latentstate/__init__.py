"""latentstate/ — THE LATENT-STATE-REFERENCE PLANT (CANON §XVI / CONNECTIONS C81; instrument-completion
package 2, the SECOND rung of the semantic-plant ladder — the composition of the denotation rung and the
truth certificate, the Codex s28 proposal: "latent-state denotation and the truth certificate should
become one plant").

Rung 1 (`denotation/`) resolved a form-identical symbol's reference from an ADJACENT context token. This
rung resolves it from a WRITABLE REGISTER that PERSISTS and is UPDATED across positions: the same symbol
S, at different positions of ONE trajectory, with the SAME local window, denotes a DIFFERENT object because
an EARLIER, NON-ADJACENT state-write token set the register differently ([169] THE TAPE IS THE STATE). The
binding definition (INSTRUMENT_COMPLETION.md package 2, the latent-state rung): a symbol's reference is
carried by a MUTABLE INTERNAL STATE; changing that state changes the correct downstream behavior with FORM
held fixed.

  plant.py       — `build_latentstate_plant` (a recency-biased copy-head register + conjunction-MUX
                   dereference + semantic readout on a tiny frozen GPT-2, last-write-wins; the three modes
                   latentstate / state-insensitive twin / randomized calibration), the transducer law
                   (`transition` / `fold_states` / `canonical_trajectory` / `state_trajectories`), the
                   native reads (`latent_image` / `recency_pattern` / `mux_drives`), the state-conditioned
                   target law (`state_target_law`), and the frozen hash-verified law
                   (`law_hash` / `freeze_law` / `load_law`).
  reader.py      — `state_track` / `latent_flip` (thin `denotation.reader.recover_reference` callers:
                   recover the referent at successive SYM positions and test whether it FOLLOWS / TRACKS
                   the register state) + `reference_band` / `relative_reference` (the [139]-P5 layer).
  certificate.py — `state_certificate` (the STATE-CONDITIONED distribution certificate: mean forward KL of
                   the model's emission vs the exact state-conditioned target law, HIGH for the matched
                   reference and LOW for the state-scrambled reference; the truthcert KL/band/skill math,
                   conditioned on the hidden register state instead of the last token) + `realize_band`.

Gate: `--latentstate-check` (`atlas_tools/_check_latentstate.py`) — (1) the plant is exact + deterministic
(recon == model, weights + law hashes, last-write-wins attention, the MUX truth table, the raw-image
follow); (2) STATE-TRACKING RECOVERY vs ground truth (the recovered reference is A,B,A on the canonical
mutable-register trajectory, it FOLLOWS + TRACKS the state, each occurrence resolves); (3) the STATE-
INSENSITIVE twin does NOT follow + the symbol-swap kills the reference; (4) the [139]-P5 CALIBRATION class
(not saturated); (5) THE DISTRIBUTION CERTIFICATE (the exact band realized to fp64 zero; matched HIGH /
scrambled LOW; the law hash pinned); (6) EVERY BAR FAILABLE (napkin 20b break-and-restore).

Scope (the honest limit): this licenses STATE-TRACKING REFERENCE RECOVERY on PLANTED substrates only — it
certifies that the residue reader recovers a state-resolved reference, and that the model's emission
certifies against the exact state-conditioned law, where both were constructed. It is NOT a real-model
semantic claim. The named next endpoint is a fresh preregistered REAL-MODEL latent-state experiment.
"""
from .plant import build_latentstate_plant, latent_image, recency_pattern, mux_drives, latentstate_classes, state_target_law, vocab_reference, ground_truth_table, transition, fold_states, canonical_trajectory, state_trajectories, law_hash, freeze_law, load_law, LawHashError, plant_weights_hash, V, VOCAB, D, WA, WB, FILL, SYM, ALT, THETA, RAMP, STATES, MODES
from .reader import state_track, latent_flip, recover_reference, score_class, reference_band, relative_reference
from .certificate import state_certificate, state_certificate_from_logits, realize_band, uniform_row
__all__ = ['build_latentstate_plant', 'latent_image', 'recency_pattern', 'mux_drives', 'latentstate_classes', 'state_target_law', 'vocab_reference', 'ground_truth_table', 'transition', 'fold_states', 'canonical_trajectory', 'state_trajectories', 'law_hash', 'freeze_law', 'load_law', 'LawHashError', 'plant_weights_hash', 'V', 'VOCAB', 'D', 'WA', 'WB', 'FILL', 'SYM', 'ALT', 'THETA', 'RAMP', 'STATES', 'MODES', 'state_track', 'latent_flip', 'recover_reference', 'score_class', 'reference_band', 'relative_reference', 'state_certificate', 'state_certificate_from_logits', 'realize_band', 'uniform_row']
