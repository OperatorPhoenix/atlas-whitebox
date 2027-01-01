"""sufficiency/ — THE MISSING READER: "is this coordinate sufficient for the next grain?"

Every reader ATLAS has ever built answers **"does this account CLOSE?"** — the terminal fan
(FM.18–FM.22), the neuron partition (FM.34), the minimum deciding set (FM.308), the bridge Gram
(FM.472), the preactivation account (FM.323), the boundary telescope (FM.278), the hybrid telescope
(FM.505). Residual → 0 is the verification, and it works.

**No reader answered "is this coordinate sufficient for the next grain?"** FM.242 proves these are
different questions:

    F = G∘ρ   ⟺   [ρ(x) = ρ(x′) ⟹ F(x) = F(x′)]

Closure is an identity at grain `G`. Sufficiency is a statement about grain `G+1`, and a closing
account implies NOTHING about the second. FM §19.9's residual tuple has a slot for exactly this —
`r_parent`, the no-bypass/future-fiber residual — and no banked ATLAS result had ever reported it.
It was an empty column across the whole program. FM §12's "missing middle" names the gap twice
(items 8 and 11). This drawer fills it.

THE TWO FINGERPRINTS THE GAP LEFT IN THE SCIENCE

  1. **Six scalar bets, zero successes, all scored on the wrong quantity** (C65, C68, C91's
     trajectory scalar, C92's CS→fate, C100's radius→fate, C107's fate score). FM.166 gives TWO
     conditions a scalar axis must satisfy — `β = QJᵀd = 0` (LEFT) and `c = QJd = 0` (RIGHT) — and
     every one of those bets was scored on the same-axis contraction `α = dᵀJd`, which tests
     NEITHER. The six refutations are not evidence that no scalar closes; they are evidence that the
     instrument never tested the condition that would decide it.
  2. **"Closes but does not determine", seven times** (C88, C110, [218], C84/C86, C103, C92/C97/C100,
     C98). Every one is a fiber-nonconstancy, and none carried the residual that would quantify it.

FM.165 (off-subspace residual), FM.166 (the two conditions), FM.242 (the finite factorization
theorem) and FM.507 (the cycle-residue obstruction) are THREE FACES OF ONE READER. All three tiers
are here.

    TIER 0  fiber.py   — the finite fiber test (FM.242). No model, no Jacobian, no forward: the
                         exact law-of-total-variance split on ANY banked census. `within` IS the
                         sufficiency residual.
    TIER 1  axis.py    — the local axis/subspace test (FM.164–FM.166, FM.196, FM.211). Consumes a
                         matrix-free `chains.LinOp`; emits α ONLY beside ‖β‖ and ‖c‖; returns the
                         EXACT diagonal-product error the project's loop readers were missing.
    TIER 2  residue.py — the trajectory residue (FM.507–FM.511). A nonzero cycle residue PROVES the
                         projected vertex is not a sufficient Markov state.

THE BINDING NON-GOALS (they are what make the drawer trustworthy)

  * **NO VERDICTS.** Every function returns residuals and their scales. The CALLER thresholds. There
    is no `sufficient: bool` field anywhere in this drawer.
  * **NO EPSILON-REGULARISED SCORES.** FM records this defect repeatedly (FM.365/FM.366 launder a
    zero-width null into a `K=3` verdict; FM.429's `1e-12` ratios feed hard `±0.05` labels; FM.426's
    signed ratio is not in `[0,1]`). A zero norm, an empty fiber, a singular Gram, a zero total
    variance, or an acyclic tape returns a **typed `Void` with a reason code** — never `1e-12`,
    never `1e-300`, never `nan`. See `void.py`.
  * **NO HOOKS, NO INTERVENTIONS.** Tier 1 consumes a caller-supplied `LinOp` (in practice
    `backends.gpt2_torch.bridge_linop` / `margin_pullback`, the certified matrix-free slice). Tier 0
    consumes banked arrays. Tier 2 consumes an event tape. Nothing here installs a forward hook or
    mutates a parameter.
  * **NO SYMMETRY ASSUMPTION.** FM.399: `top_eigen(symmetry_check=True)` validates the supplied
    `rmatvec` against `matvec`; it does NOT establish `A = Aᵀ`. Tier 1 is the general nonsymmetric
    path — the adjoint probe runs on EVERY call, and a failing rmatvec VOIDs every other field.
  * **NOT ANOTHER SᵀMS.** `feedback.loop_jacobian` already returns the projected block. This drawer
    returns its COMPLEMENT, and repairs the known FM.211 gap (its gate uses orthonormal planted
    axes, so it never exercises the Gram correction or the off-subspace residual).

The score-state-fiber successor keeps the exact score quotient separate from its finite-plant
future test (`state_fiber.py`). Natural complete-state sufficiency remains outside that plant.  The
observer compiler (`observer.py`) is a distinct approximate-source operation: it preserves the
declared additive observer image with retained native atoms and scalar coefficients, and reports the
residual without promoting that image tie into a complete-state quotient.

The WHest successors remain equally narrow.  `terminal_control.py` reads an already-constructed
antithetic final-transition tape and keeps provider error separate from the exact control identity.
`spherical_sampling.py` constructs target-free Gaussian, fixed-radius, and canonical Haar tapes from
an explicit RNG while keeping semantic radial exactness separate from norm/QR realization cost.
`future_observer.py` streams the complete future `(3,)`/`(2,1)` K3 observer, keeping semantic
closure, chronology, analytical work, and realization time as distinct fields.

Gate: `--sufficiency-check` (40 cells, planted ground truth, no download, seconds).
"""
from .void import Void, is_void, VOID_REASONS
from .fiber import FiberResidual, NullBand, fiber_residual, fiber_residual_null
from .state_fiber import SCORE_FIBER_QUOTIENT_SCHEMA_VERSION, SCORE_FIBER_CERTIFICATE_SCHEMA_VERSION, STATE_FIBER_SCHEMA_VERSION, ScoreFiberCertificate, ScoreFiberQuotient, ScoreFiberVoid, exact_score_quotient, future_fiber_residual, score_state_fiber_certificate, validate_score_fiber_quotient, validate_score_fiber_certificate
from .axis import AxisResidual, DiagError, SubspaceResidual, axis_sufficiency, diagonal_product_error, subspace_sufficiency
from .residue import CycleResidue, cycle_residue, project_tape, repeated_loop_pump
from .observer import OBSERVER_COMPILER_SCHEMA_VERSION, ObserverCompilerVoid, ObserverCompilation, k3_direct_mean_signature, k3_suffix_transports, compile_observer_subset, apply_k3_compilation
from .terminal_control import TERMINAL_CONTROL_SCHEMA_VERSION, TerminalControlVoid, TerminalControlResult, fixed_beta_bias, fixed_beta_mse_difference, fixed_beta_identity, crossfit_terminal_control, pilot_eval_terminal_control, beta_zero_terminal_control
from .spherical_sampling import SPHERICAL_SAMPLING_SCHEMA_VERSION, SphericalSamplingVoid, SphericalPrimitiveCost, SphericalSamplingRecord, SamplingReplayDiagnostics, HomogeneityIdentityRecord, chi_mean_radius, spherical_primitive_cost, gaussian_antithetic, sphere_antithetic, sphere_unpaired, haar_antithetic, replay_diagnostics, positive_homogeneity_identity
from .future_observer import FUTURE_OBSERVER_SCHEMA_VERSION, FutureObserverVoid, FutureObserverRow, FutureObserverRowPlan, FutureFactorTape, FutureObserverSample, FutureObserverCompilation, FutureClosureBlock, FutureClosure, k3_slice3_signature, k3_slice21_signature, iter_k3_slice3_blocks, iter_k3_slice21_blocks, future_factor_transports, future_factor_tape, deterministic_future_row_plan, sample_future_observer_matrix, compile_future_observer_subset, streamed_future_closure
__all__ = ['Void', 'is_void', 'VOID_REASONS', 'FiberResidual', 'NullBand', 'fiber_residual', 'fiber_residual_null', 'SCORE_FIBER_QUOTIENT_SCHEMA_VERSION', 'SCORE_FIBER_CERTIFICATE_SCHEMA_VERSION', 'STATE_FIBER_SCHEMA_VERSION', 'ScoreFiberVoid', 'ScoreFiberQuotient', 'ScoreFiberCertificate', 'exact_score_quotient', 'future_fiber_residual', 'score_state_fiber_certificate', 'validate_score_fiber_quotient', 'validate_score_fiber_certificate', 'AxisResidual', 'DiagError', 'SubspaceResidual', 'axis_sufficiency', 'diagonal_product_error', 'subspace_sufficiency', 'CycleResidue', 'cycle_residue', 'project_tape', 'repeated_loop_pump', 'OBSERVER_COMPILER_SCHEMA_VERSION', 'ObserverCompilerVoid', 'ObserverCompilation', 'k3_direct_mean_signature', 'k3_suffix_transports', 'compile_observer_subset', 'apply_k3_compilation', 'TERMINAL_CONTROL_SCHEMA_VERSION', 'TerminalControlVoid', 'TerminalControlResult', 'fixed_beta_bias', 'fixed_beta_mse_difference', 'fixed_beta_identity', 'crossfit_terminal_control', 'pilot_eval_terminal_control', 'beta_zero_terminal_control', 'SPHERICAL_SAMPLING_SCHEMA_VERSION', 'SphericalSamplingVoid', 'SphericalPrimitiveCost', 'SphericalSamplingRecord', 'SamplingReplayDiagnostics', 'HomogeneityIdentityRecord', 'chi_mean_radius', 'spherical_primitive_cost', 'gaussian_antithetic', 'sphere_antithetic', 'sphere_unpaired', 'haar_antithetic', 'replay_diagnostics', 'positive_homogeneity_identity', 'FUTURE_OBSERVER_SCHEMA_VERSION', 'FutureObserverVoid', 'FutureObserverRow', 'FutureObserverRowPlan', 'FutureFactorTape', 'FutureObserverSample', 'FutureObserverCompilation', 'FutureClosureBlock', 'FutureClosure', 'k3_slice3_signature', 'k3_slice21_signature', 'iter_k3_slice3_blocks', 'iter_k3_slice21_blocks', 'future_factor_transports', 'future_factor_tape', 'deterministic_future_row_plan', 'sample_future_observer_matrix', 'compile_future_observer_subset', 'streamed_future_closure']
