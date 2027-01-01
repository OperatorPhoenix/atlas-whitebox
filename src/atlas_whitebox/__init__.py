"""`atlas-whitebox` (`v0.1.0`, Arenas #10-#11) — Exact-Read White-Box Neural Verification Engine.

Core package depends strictly on `numpy>=1.24` and `verification-kernel>=0.1.0,<0.2`
(`0` torch, `0` transformers, `0` scipy, `0` sympy in core; optional live-checkpoint
adapters load lazily under `[torch]`, `[hf]`, `[symbolic]`).
"""
from __future__ import annotations

import importlib.util

from ._optional_extras import OptionalDependencyError
from .certificates import (
    AtlasWhiteboxRefusal,
    C14_CONTRACT_VERSION,
    THEOREM_FQNS,
    THEOREM_SEMANTIC_CONTRACTS,
    WB_BOUNDARIES,
    WB_RECEIPT_SCHEMA,
    audit_aggregate_attention_write,
    audit_normalized_readout_flip_radius,
    audit_rdt_pullback_comp,
    audit_swiglu_bilinear_ghost_cross_terms,
    audit_swiglu_cubic_gauge_invariance,
    audit_swiglu_four_channel_diff,
    audit_swiglu_subspace_firewall,
    audit_swiglu_zero_ghost_merge,
    certify_aggregate_attention_write,
    certify_normalized_readout_flip_radius,
    certify_rdt_pullback_comp,
    certify_swiglu_bilinear_ghost_cross_terms,
    certify_swiglu_cubic_gauge_invariance,
    certify_swiglu_four_channel_diff,
    certify_swiglu_subspace_firewall,
    certify_swiglu_zero_ghost_merge,
    certify_whitebox_fan_stream_resumable,
    compose_stage_maps,
    decision_cell_partition,
    get_boundary,
    materialize_pullback_decision,
    preimage_partition_along,
    resolve_theorem_fqns,
    run_all_certificates,
    verify_wb_receipt_integrity,
)
from .resumable_audit import (
    RESUMABLE_CHECKPOINT_SCHEMA,
    audit_whitebox_fan_stream_resumable,
    exact_dyadic_fraction,
    wb_model_digest,
    wb_result_digest,
)

__version__ = "0.1.6"


def optional_extra_available(module_name: str) -> bool:
    """Non-importing availability check for optional extras (`torch`, `transformers`, `scipy`, `sympy`)."""
    return importlib.util.find_spec(module_name) is not None


__all__ = [
    "__version__",
    "WB_RECEIPT_SCHEMA",
    "C14_CONTRACT_VERSION",
    "RESUMABLE_CHECKPOINT_SCHEMA",
    "THEOREM_FQNS",
    "THEOREM_SEMANTIC_CONTRACTS",
    "WB_BOUNDARIES",
    "AtlasWhiteboxRefusal",
    "OptionalDependencyError",
    "optional_extra_available",
    "exact_dyadic_fraction",
    "wb_model_digest",
    "wb_result_digest",
    "get_boundary",
    "resolve_theorem_fqns",
    "verify_wb_receipt_integrity",
    "run_all_certificates",
    "compose_stage_maps",
    "materialize_pullback_decision",
    "decision_cell_partition",
    "preimage_partition_along",
    "audit_aggregate_attention_write",
    "audit_swiglu_four_channel_diff",
    "audit_swiglu_cubic_gauge_invariance",
    "audit_swiglu_subspace_firewall",
    "audit_swiglu_zero_ghost_merge",
    "audit_swiglu_bilinear_ghost_cross_terms",
    "audit_normalized_readout_flip_radius",
    "audit_rdt_pullback_comp",
    "audit_whitebox_fan_stream_resumable",
    "certify_aggregate_attention_write",
    "certify_swiglu_four_channel_diff",
    "certify_swiglu_cubic_gauge_invariance",
    "certify_swiglu_subspace_firewall",
    "certify_swiglu_zero_ghost_merge",
    "certify_swiglu_bilinear_ghost_cross_terms",
    "certify_normalized_readout_flip_radius",
    "certify_rdt_pullback_comp",
    "certify_whitebox_fan_stream_resumable",
]
