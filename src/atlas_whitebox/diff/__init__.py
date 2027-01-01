"""diff/ — model diffing by the EXACT weight-delta (the crosscoder counterpart, no fit). FRONTIER_PLAN §F / M1.

v1 (`weight_delta`): the STATIC weights-only diff — which loci moved by ‖ΔW‖. v2 (`same_arch`): the DYNAMIC + GEOMETRIC
deltas a weight subtraction cannot see — `delta_sigma_loop` (Δσ/loop), `chart_rotation` (subspace-chart rotation, the
declared-metric principal angles), `qk_pattern_delta` (the selection-surface delta), composed by `same_arch_diff_report`.
Same-arch only; cross-arch (permutation-aligned) stays deferred. Gated by `--diff-check` (v1) + `--diff2-check` (v2)."""
from .weight_delta import locate_delta, locate_delta_functional, DiffInvalid, VOID, READ
from .same_arch import delta_sigma_loop, chart_rotation, qk_pattern_delta, same_arch_diff_report, principal_angles
__all__ = ['locate_delta', 'locate_delta_functional', 'DiffInvalid', 'VOID', 'READ', 'delta_sigma_loop', 'chart_rotation', 'qk_pattern_delta', 'same_arch_diff_report', 'principal_angles']
