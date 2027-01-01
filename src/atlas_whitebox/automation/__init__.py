"""automation/ — the autonomous characterize→install-with-warranty→verify loop (FRONTIER_PLAN §E2, the telos's
automation meta-goal). Lifts the [101] one-off into a reusable, gated capability; E2-at-scale is a thin caller.
`warranty` (the [111] follow-up-2 lift) adds the warranty GRID + the [098] direction family + the D3 a-priori
error estimate; pair with `calculus.gain_loss_indexed` for global-z-order corps coordinates. The Stage-3
BOUND (session 20) adds `warranty_bound` (the path-sup Taylor guarantee |R₂|≤B(α)) + `warranty_radius` (the
Domb–Sykes analytic radius ρ_v) — the guarantee half of the install warranty (STAGE3_BOUND_ARC.md)."""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from .loop import characterize_install_verify, pick_target
install_directions = _wb_from_optional_one('atlas_whitebox.automation.warranty', 'install_directions', extra='optional')
warranty_grid = _wb_from_optional_one('atlas_whitebox.automation.warranty', 'warranty_grid', extra='optional')
warranty_bound = _wb_from_optional_one('atlas_whitebox.automation.warranty', 'warranty_bound', extra='optional')
warranty_radius = _wb_from_optional_one('atlas_whitebox.automation.warranty', 'warranty_radius', extra='optional')
__all__ = ['characterize_install_verify', 'pick_target', 'install_directions', 'warranty_grid', 'warranty_bound', 'warranty_radius']
