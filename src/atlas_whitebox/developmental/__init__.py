"""developmental/ — the DEVELOPMENTAL reader (FRONTIER_PLAN §G / field-parity M3).

Exact Hessian-spectrum COMPLEXITY (degeneracy) read + its trajectory over a genesis training run, so a
phase transition (a capability onset) is LOCATED by a jump in the loss-Hessian's effective rank — read
exactly from the weights (autograd double-backward of the from-weights forward), no fit, no sampling.

  complexity.hessian_degeneracy    the PRIMARY read — the exact loss-Hessian spectrum in per-neuron
                                   write-gain (calibration) space → effective_rank / null_dim /
                                   spectral_entropy, reusing calculus.curvature.
  complexity.component_degeneracy  the same read restricted to ONE component's calibration params (the
                                   Hessian's diagonal block — the per-head/per-neuron rLLC analogue).
  trajectory.complexity_curve      the complexity read at every checkpoint of a genesis run.
  trajectory.phase_transitions     the EXACT change-point read on that curve (a jump = a phase transition).

The honest LLC limitation lives in `complexity.hessian_degeneracy`'s docstring: the quadratic Hessian
UNDER-counts the degeneracy at genuinely singular points; a sampled LLC is at most a FLAGGED external
cross-check, never primary, never a gate criterion.
"""
from .complexity import hessian_degeneracy, component_degeneracy, mlp_write_params, mlp_write_gain_axis, spectrum_metrics
from .trajectory import complexity_curve, phase_transitions, read_model
__all__ = ['hessian_degeneracy', 'component_degeneracy', 'mlp_write_params', 'mlp_write_gain_axis', 'spectrum_metrics', 'complexity_curve', 'phase_transitions', 'read_model']
