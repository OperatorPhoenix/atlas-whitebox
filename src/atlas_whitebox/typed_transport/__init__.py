"""typed_transport — the typed-transport lift (s28, H49).

Lifts the reusable reader logic that had leaked into atlas-whitebox across [159] (bridge-rank),
[170]/[171] (typed state bank / c86 first-number) and [173] (read-axis geometry) into one gated drawer,
and provides [175]'s consumed-type object as an engine capability so [175]/[173] callers import instead
of re-deriving (the fourth recopy prevented).

Public surface
  tap-space substrate     tapspace.TapTypes / type_join / labels_from_mech / dedup_tap_order /
                          tap_types_from_codes
  B_s machinery ([159])   bridge.b_covered / bridge_spectrum / kappa_alignment / component_coupling /
                          equitable_normalize / component_equitable_directions / entry_of /
                          consumer_pullback / materialize_bridge  (covered-rank rule + consumer c_s route,
                          certificates mandatory; numerics VERBATIM)
  profile machinery ([170]) profile.tap_mass_profile(_batch) / divergence_D / enrichment /
                          type_label_permutation_null / per_type_p / random_subspace_calibration /
                          profile_report  (one implementation, scalar or batched)
  consumed-type ([175])   consumed.consumed_type_decomposition / consumed_type_blocks /
                          source_conditioned_type_delivery
                          (g_s / a_τ + C96/C103 block geometry + C104's local delivery fan)
  evaluator response     response.evaluator_bank_coverage / linear_proxy_certificate /
                          response_operator_certificate / source_to_decision_fan_transport /
                          affine_controller_surface_pullback / piecewise_controller_fan_connection /
                          hybrid_controller_fan_path_transport /
                          stateful_momentum_response /
                          evaluator_channel_response_fan / paired_consumer_fan
                          (C107 coverage, cone/dose, operator/state, channel, and vector-fan certificates)
  block-rotation null     blockrot.off_type_mixing / per_type_subspace_mass / block_rotation_surrogate /
                          label_permutation_null_mixing / off_type_mixing_report
  spectral ULP contract   spectral.spectral_summary / spectral_replay_equal / subspace_principal_angles /
                          effective_rank
  G185 physical direction g185_direction.prepare_direction_prediction / certify_physical_direction /
                          require_full_delivery_support
                          (strict d<->x/write/full-delivery prediction + certificate; native acquisition is
                          explicitly imported from construct.g185_direction because it is not kernel-core)
  G185 comparison maps   g185_comparison.certify_fine_fan_map / certify_standing_map /
                          build_shared_slice_map / certify_guard_map / certify_reset_map /
                          assemble_comparison_bundle / normalize_comparison_bundle
                          (pure typed geometry; the native artifact adapter remains an explicit import from
                          construct.g185_comparison because it is not kernel-core)

Gate: `python atlas_tools/gates.py --transport-check` (H49, single-registry; folded into --all).
"""
from .tapspace import TapTypes, type_join, labels_from_mech, dedup_tap_order, tap_types_from_codes
from .bridge import EPS_COVER, b_covered, bridge_spectrum, kappa_alignment, component_coupling, equitable_normalize, component_equitable_directions, entry_of, consumer_pullback, materialize_bridge
from .profile import tap_mass_profile, tap_mass_profile_batch, divergence_D, enrichment, type_label_permutation_null, per_type_p, random_subspace_calibration, profile_report
from .consumed import consumed_type_decomposition, consumed_type_blocks, source_conditioned_type_delivery
from .response import evaluator_bank_coverage, linear_proxy_certificate, response_operator_certificate, source_to_decision_fan_transport, affine_controller_surface_pullback, piecewise_controller_fan_connection, hybrid_controller_fan_path_transport, stateful_momentum_response, evaluator_channel_response_fan, paired_consumer_fan
from .blockrot import per_type_subspace_mass, off_type_mixing, block_rotation_surrogate, label_permutation_null_mixing, off_type_mixing_report
from .spectral import spectral_summary, spectral_replay_equal, subspace_principal_angles, effective_rank
from .g185_direction import G185DirectionFailure, canonical_sha256, build_source_frame, validate_source_frame, build_direction_frame, validate_direction_frame, prepare_direction_prediction, validate_direction_prediction, build_native_provenance, validate_native_provenance, certify_physical_direction, require_full_delivery_support
from .g185_comparison import FINE_FAN, STANDING, SHARED_SLICE, GUARD, RESET, G185ComparisonFailure, validate_direction_binding, standing_vector_sha256, certify_fine_fan_map, certify_standing_map, build_shared_slice_map, build_mode_record, certify_guard_map, certify_reset_map, validate_comparison_record, assemble_comparison_bundle, validate_comparison_bundle, normalize_comparison_bundle
from ._anchor import load_anchor
__all__ = ['TapTypes', 'type_join', 'labels_from_mech', 'dedup_tap_order', 'tap_types_from_codes', 'EPS_COVER', 'b_covered', 'bridge_spectrum', 'kappa_alignment', 'component_coupling', 'equitable_normalize', 'component_equitable_directions', 'entry_of', 'consumer_pullback', 'materialize_bridge', 'tap_mass_profile', 'tap_mass_profile_batch', 'divergence_D', 'enrichment', 'type_label_permutation_null', 'per_type_p', 'random_subspace_calibration', 'profile_report', 'consumed_type_decomposition', 'consumed_type_blocks', 'source_conditioned_type_delivery', 'evaluator_bank_coverage', 'linear_proxy_certificate', 'response_operator_certificate', 'source_to_decision_fan_transport', 'affine_controller_surface_pullback', 'piecewise_controller_fan_connection', 'hybrid_controller_fan_path_transport', 'stateful_momentum_response', 'evaluator_channel_response_fan', 'paired_consumer_fan', 'per_type_subspace_mass', 'off_type_mixing', 'block_rotation_surrogate', 'label_permutation_null_mixing', 'off_type_mixing_report', 'spectral_summary', 'spectral_replay_equal', 'subspace_principal_angles', 'effective_rank', 'G185DirectionFailure', 'canonical_sha256', 'build_source_frame', 'validate_source_frame', 'build_direction_frame', 'validate_direction_frame', 'prepare_direction_prediction', 'validate_direction_prediction', 'build_native_provenance', 'validate_native_provenance', 'certify_physical_direction', 'require_full_delivery_support', 'FINE_FAN', 'STANDING', 'SHARED_SLICE', 'GUARD', 'RESET', 'G185ComparisonFailure', 'validate_direction_binding', 'standing_vector_sha256', 'certify_fine_fan_map', 'certify_standing_map', 'build_shared_slice_map', 'build_mode_record', 'certify_guard_map', 'certify_reset_map', 'validate_comparison_record', 'assemble_comparison_bundle', 'validate_comparison_bundle', 'normalize_comparison_bundle', 'load_anchor']
