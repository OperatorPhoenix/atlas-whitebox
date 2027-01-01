"""telescope/ — R1, the per-step NATIVE TRAJECTORY TELESCOPE that FEEDS the sufficiency reader (s36).

The run-queue object `FM_MINING.md §2` ranks the single highest-leverage blocked run: *"a per-step
native trajectory telescope with branch+committee re-derivation at every re-decision boundary"* — the
executable twin of authority A4, and the PRODUCER `sufficiency/` (FM.507 Tier 2) was shipped without.
`cycle_residue` had only the H49 frozen plant to consume; R1 builds the tape from a real trajectory.

This drawer is a PRODUCER and a set of ADAPTERS; it does NOT re-derive the telescope arithmetic
(FM.505, `typed_transport`) nor the cycle residue (FM.507, `sufficiency.residue`). Its own arithmetic
is confined to (a) native tape construction, (b) FM.184 earliest-event location, (c) the FM.765
three-term decomposition, (d) the `CERT-R1-NOISE-LIFT` state exposure.

  * `tape`        — `build_tape` / `earliest_event`: the ordered typed event tape (segment |
                    transition), FM.184-located, with the G185 status (REALIZED/BRACKETED/
                    RIGHT_CENSORED) and shared simultaneous ownership.
  * `attribution` — `attribute_step`: the FM.765 three-term hybrid calculus; the branch-jump middle
                    term is an EVENT VALUE, never absorbed into a Jacobian (the G1 discipline).
  * `join`        — `to_telescope_events` / `to_sufficiency_tape` / `step_linops` / `state_futures` /
                    `h49_score_state_fiber_certificate`: the adapters into `typed_transport` and
                    the three `sufficiency` tiers, including the frozen H49 score→next-memory join.
  * `lift`        — `noise_lift_state`: the training-arm state exposure the endpoint-ledger's
                    `CERT-R1-NOISE-LIFT` is built on (OPEN_AUTHORITY for the noise law itself).

No verdicts (typed events/increments/residuals only), no epsilon-regularised scores (typed VOIDs via
`sufficiency.void.Void`), no hooks (every model touch is `backend.recon` or `chains.LinOp.from_torch`
on a from-weights step function — a read, never an intervention). Gate: `--telescope-check`.
"""
from .attribution import ThreeTerm, attribute_step
from .join import h49_score_state_fiber_certificate, state_futures, step_linops, to_sufficiency_tape, to_telescope_events
from .lift import NoiseLiftState, noise_lift_state
from .tape import EVENT_STATUS, EarliestEvent, Tape, TapeEvent, build_tape, earliest_event
__all__ = ['TapeEvent', 'Tape', 'EarliestEvent', 'EVENT_STATUS', 'build_tape', 'earliest_event', 'ThreeTerm', 'attribute_step', 'to_telescope_events', 'to_sufficiency_tape', 'step_linops', 'state_futures', 'h49_score_state_fiber_certificate', 'NoiseLiftState', 'noise_lift_state']
