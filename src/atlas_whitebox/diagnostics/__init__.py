"""diagnostics/ — exact-read DIAGNOSTICS: locate / detect / adjudicate structural pathologies from the weights.

A third kind of tool beyond the reads and `construct/`: given a circuit (planted or real), find a WALL in the topology
where evaluation doesn't fire (Ω_e / a catch surface), detect it COLD without the objective, and adjudicate it with a
single targeted oracle query — all as exact signed-fan reads, residual → 0. The direct CHIDI-T / EBT-LILGUY bridge:
what CHIDI-T can only INFER from training dynamics is here a locatable, cold-detectable read.

Promoted from AFFECT-ATLAS (e65/e66/e67 the catch-surface family). gpt2-weight-layout-targeted (the connectivity read is
mlp0's c_fc), like construct/; the fan it composes is backend-parametric.
"""
from .catch_surface import fan_along, reads_direction, catch_surface_detect, evaluation_acts, adjudicate, catch_surface_trace, gate as catch_surface_gate
from .settle import predict as predict_fate, jacobian as loop_jacobian, jacobian_native, analytic_delta, possibility_empty, run_loop, classify_run, delta as loop_delta, violations, solve_fixed_point, setup as plant_triggers, INSTANCES as SETTLE_INSTANCES, gate as settle_gate
from .routing import routing_audit, gate as routing_gate
from .persist import experience as persist_experience, promote as persist_promote, revise as persist_revise, fast_learn as persist_fast_learn, setup as plant_persist, gate as persist_gate
from .reads import neuron_axis_contrib, comparator_strength, gate as reads_gate
from .locate import locate as confabulation_locate, raw_dla, find_confab, gate as locate_gate
from .reads_ran import NativeReadCounter, ReadsRan, ReadsRanRefusal, ResidualCoverage, coverage_blind_verdict, residual_coverage
__all__ = ['fan_along', 'reads_direction', 'catch_surface_detect', 'evaluation_acts', 'adjudicate', 'catch_surface_trace', 'catch_surface_gate', 'predict_fate', 'loop_jacobian', 'jacobian_native', 'analytic_delta', 'possibility_empty', 'run_loop', 'classify_run', 'loop_delta', 'violations', 'solve_fixed_point', 'plant_triggers', 'SETTLE_INSTANCES', 'settle_gate', 'routing_audit', 'routing_gate', 'persist_experience', 'persist_promote', 'persist_revise', 'persist_fast_learn', 'plant_persist', 'persist_gate', 'neuron_axis_contrib', 'comparator_strength', 'reads_gate', 'confabulation_locate', 'raw_dla', 'find_confab', 'locate_gate', 'NativeReadCounter', 'ReadsRan', 'ReadsRanRefusal', 'ResidualCoverage', 'coverage_blind_verdict', 'residual_coverage']
