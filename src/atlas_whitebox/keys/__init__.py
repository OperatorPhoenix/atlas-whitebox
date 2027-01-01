"""keys/ — THE CONDITION-SET DRAWER (C46: the atlas of keys — the condition-side dual of the fan).

The fan (readers.py / score_fan/) is write-side complete: who writes a logit, a pre-activation, a
score. This drawer reads the DUAL: what a component's gate CONDITIONS ON — the exact operating-
point gradient of its gating quantity (a neuron's u; a head's (top, runner) score margin) with
respect to the residual state, the source decomposition of that gate, and sensitivity spectra
with matched nulls. Promoted from the [135]-T2 Q-side consultation read (WAVE-19); the axis math
is `atoms.ln_jacobian` (exact, LN-shadow included). Session 24 (C82's scope amendment): the head
margin's KEY-side gradients (`head_key_axes`) complete the Q-side read, and `attention_object`
assembles the four-part read (q_axis, k_axis_top, k_axis_run, payload). Gated by `--keys-check`."""
from .condition import attention_object, condition_sensitivity, condition_set, condition_sources, head_condition_axis, head_key_axes, neuron_condition_axis, neuron_condition_axes
__all__ = ['neuron_condition_axis', 'neuron_condition_axes', 'head_condition_axis', 'head_key_axes', 'attention_object', 'condition_sensitivity', 'condition_sources', 'condition_set']
