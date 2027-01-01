"""calculus/ — the loss/edit calculus (the instrument as a closed-form forecaster / trainer).

Stage 2 of the build (ATLAS_TOOLS_MANIFEST §3.3). `closed_form.py` is the closed-form LAST-LAYER loss/gradient/step
(the exact loss AND gradient w.r.t. a last-MLP weight change, from the read alone — no full forward, no backprop).
Backend-parametric (the contract + norm_forward/norm_jacobian). suffix_reforward.py (loss at any layer via the
per-block suffix re-forward) + edits.py (batch/budgeted edit forecasters) follow.
"""
from .closed_form import last_layer_calculator, optimal_step
from .corner import deciding_set
from .suffix_reforward import suffix_loss_forecast, forward_from_blocks
from .edits import quantize_delta, prune_loss_forecast, quantize_loss_forecast, protected_disturbance, design_safe_edit
from .curvature import gain_loss, gain_loss_indexed, param_curvature, curvature_spectrum, edit_decompose, forecast_edit, directional_series, directional_coeffs, third_directional, vhv, hvp_operator, lanczos_topk
from .certificate import next_token_certificate, margin_spread_source
