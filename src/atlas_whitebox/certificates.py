"""Semantic `C14` v3 & `C15`-Consistent White-Box Certificate Bridge (`atlas-whitebox` v0.1.0).

Strictly pure-NumPy + `verification-kernel` (`0` torch/scipy/sympy/transformers imports,
`0` bare `assert`s, `0` `.limit_denominator`).

Includes all 8 exact-Q companion `audit_*` routes and 8 flagship Arena #10-#11 Semantic
`C14` v3 certificates plus `certify_whitebox_fan_stream_resumable`, `run_all_certificates`,
`verify_wb_receipt_integrity`, `resolve_theorem_fqns`, and `WB-B01..WB-B04` scope boundaries.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
from verification_kernel.certificates.core import (
    Refusal,
    Verdict,
    decide,
    is_consistent_verdict_payload,
    q,
    verify_verdict,
)

from ._compat_shims import exact_rref_rank
from .resumable_audit import (
    audit_whitebox_fan_stream_resumable,
    exact_dyadic_fraction,
    wb_model_digest,
)

WB_RECEIPT_SCHEMA = "atlas-whitebox-receipt/v1"
C14_CONTRACT_VERSION = "semantic_c14_v3"
_VACUOUS_COUNT_KEYS = frozenset({"count", "sample_count", "n", "size"})
VALID_PROVENANCE_CLASSES = frozenset({"verified", "inherited", "assumed", "unresolved"})
VALID_APPLICABILITY_STATUSES = frozenset({
    "unconditionally_applicable",
    "conditionally_applicable",
    "unresolved",
    "refuted",
})
VALID_CERTIFICATE_STATUSES = frozenset({"exact", "conditional", "bounded_incomplete"})
VALID_INTERPRETATION_TIERS = frozenset({
    "algebraic_identity",
    "structural_invariance_law",
    "compositional_algebra_law",
    "geometric_radius_bound",
    "probabilistic_law",
    "filtrated_martingale_law",
    "domain_risk_bound",
    "empirical_statistical_claim",
})

ALGEBRAIC_OVERCLAIM_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bprobabilistic\s+variance\b", re.I),
    re.compile(r"\bdoob\s+martingale\b", re.I),
    re.compile(r"\bgeneralization\s+bound\b", re.I),
    re.compile(r"\bempirical\s+(?:accuracy|generalization)\b", re.I),
    re.compile(r"\bstatistical\s+significance\b", re.I),
    re.compile(r"\bmodel[- ]wide\s+safety\b", re.I),
    re.compile(r"\bout[- ]of[- ]distribution\b", re.I),
    re.compile(r"\bVar\s*\("),
)

ALGEBRAIC_FORBIDDEN_SUMMARY_KEYS: frozenset[str] = frozenset({
    "var_total",
    "centered_var_total",
    "p_value",
    "generalization_error_bound",
})

THEOREM_FQNS: dict[str, str] = {
    "aggregate_attention_write": "AtlasWhitebox.Attention.AggregateAttentionWrite.fixed_value_aggregate_iff",
    "normalized_readout_flip_radius": "AtlasWhitebox.DecisionContracts.NormalizedReadoutFlipRadius.equal_bias_normalized_readout_sharp_flip_iff_any_radius",
    "rdt_pullback_comp": "AtlasWhitebox.RDT.CompositionalRDTAlgebra.pullbackDecision_comp",
    "swiglu_bilinear_ghost": "AtlasWhitebox.Editing.ZeroInterferenceSwiGLUMerging.linear_merge_bilinear_ghost_cross_terms",
    "swiglu_cubic_gauge_invariance": "AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability.swigluCubicForm_gauge_invariant",
    "swiglu_four_channel_diff": "AtlasWhitebox.Editing.PostTrainingSwiGLUDiffDecomposition.swiglu_nonlinear_four_channel_diff",
    "swiglu_subspace_firewall": "AtlasWhitebox.Editing.NonlinearSwiGLULEACESubspaceFirewall.swiglu_projector_complete_nonlinear_invariance",
    "swiglu_zero_ghost_merge": "AtlasWhitebox.Editing.ZeroInterferenceSwiGLUMerging.prune_and_graft_swiglu_zero_ghost"
}

THEOREM_SEMANTIC_CONTRACTS: dict[str, dict[str, Any]] = {
    "AtlasWhitebox.Attention.AggregateAttentionWrite.fixed_value_aggregate_iff": {
        "formal_constants": {
            "simplex_sum": "1"
        },
        "interpretation_tier": "algebraic_identity",
        "required_interpretation_obligations": [],
        "required_lean_binders": [
            "hO",
            "hV",
            "hs",
            "hs'"
        ]
    },
    "AtlasWhitebox.DecisionContracts.NormalizedReadoutFlipRadius.equal_bias_normalized_readout_sharp_flip_iff_any_radius": {
        "formal_constants": {
            "radius_law": "M / sum(|delta_i|)"
        },
        "interpretation_tier": "geometric_radius_bound",
        "required_interpretation_obligations": [
            "equal_bias_regime",
            "positive_radius_and_norm"
        ],
        "required_lean_binders": [
            "hD",
            "heps",
            "hc",
            "hM"
        ]
    },
    "AtlasWhitebox.Editing.NonlinearSwiGLULEACESubspaceFirewall.swiglu_projector_complete_nonlinear_invariance": {
        "formal_constants": {
            "nullspace_residual": "0"
        },
        "interpretation_tier": "structural_invariance_law",
        "required_interpretation_obligations": [],
        "required_lean_binders": [
            "hs"
        ]
    },
    "AtlasWhitebox.Editing.PostTrainingSwiGLUDiffDecomposition.swiglu_nonlinear_four_channel_diff": {
        "formal_constants": {
            "channel_count": "4"
        },
        "interpretation_tier": "algebraic_identity",
        "required_interpretation_obligations": [],
        "required_lean_binders": []
    },
    "AtlasWhitebox.Editing.ZeroInterferenceSwiGLUMerging.linear_merge_bilinear_ghost_cross_terms": {
        "formal_constants": {
            "cross_term_count": "2"
        },
        "interpretation_tier": "algebraic_identity",
        "required_interpretation_obligations": [],
        "required_lean_binders": []
    },
    "AtlasWhitebox.Editing.ZeroInterferenceSwiGLUMerging.prune_and_graft_swiglu_zero_ghost": {
        "formal_constants": {
            "ghost_terms": "0"
        },
        "interpretation_tier": "algebraic_identity",
        "required_interpretation_obligations": [],
        "required_lean_binders": [
            "hcov",
            "h01",
            "h02",
            "h12"
        ]
    },
    "AtlasWhitebox.RDT.CompositionalRDTAlgebra.pullbackDecision_comp": {
        "formal_constants": {
            "composition_stages": "2"
        },
        "interpretation_tier": "compositional_algebra_law",
        "required_interpretation_obligations": [],
        "required_lean_binders": []
    },
    "AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability.swigluCubicForm_gauge_invariant": {
        "formal_constants": {
            "cubic_degree": "3"
        },
        "interpretation_tier": "structural_invariance_law",
        "required_interpretation_obligations": [],
        "required_lean_binders": [
            "h\u03b1"
        ]
    }
}

WB_BOUNDARIES: list[dict[str, str]] = [
    {
        "boundary_id": "WB-B01",
        "description": "Zero-residual exact reads verify algebraic reconstruction against raw weight tensors; hook-based or surrogate-probe diagnostics are non-authoritative.",
        "id": "WB-B01",
        "statement": "Zero-residual exact reads verify algebraic reconstruction against raw weight tensors; hook-based or surrogate-probe diagnostics are non-authoritative.",
        "title": "Exact-read residual verification requires native weight recomputation"
    },
    {
        "boundary_id": "WB-B02",
        "description": "Sharp flip-radius warranties apply on the pre-norm shell with positive epsilon and verified clearance; outside the certified ball no decision stability is asserted.",
        "id": "WB-B02",
        "statement": "Sharp flip-radius warranties apply on the pre-norm shell with positive epsilon and verified clearance; outside the certified ball no decision stability is asserted.",
        "title": "Normalized-readout flip radius holds strictly inside certified margin balls"
    },
    {
        "boundary_id": "WB-B03",
        "description": "Linear concept erasure (LEACE) leaves exact quadratic SwiGLU leakage via antipodal pairs; all-order invariance holds only under explicit projector annihilation P s = 0.",
        "id": "WB-B03",
        "statement": "Linear concept erasure (LEACE) leaves exact quadratic SwiGLU leakage via antipodal pairs; all-order invariance holds only under explicit projector annihilation P s = 0.",
        "title": "SwiGLU nonlinear subspace firewalls require full projector annihilation"
    },
    {
        "boundary_id": "WB-B04",
        "description": "Executable whitebox certificates run in exact dyadic Fraction arithmetic and fail closed on nonfinite inputs; float64/bf16 checkpoint inference sits behind optional [torch]/[hf] extras.",
        "id": "WB-B04",
        "statement": "Executable whitebox certificates run in exact dyadic Fraction arithmetic and fail closed on nonfinite inputs; float64/bf16 checkpoint inference sits behind optional [torch]/[hf] extras.",
        "title": "Finite-precision float hosts vs. exact dyadic rational certificates"
    }
]


class AtlasWhiteboxRefusal(ValueError):
    """Fail-closed refusal raised on tampered receipts, unsound bounds, vacuous predicates, or invalid C14 v3."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"WB_REFUSAL[{code}]: {detail}")


def resolve_theorem_fqns(
    fqns: Sequence[str] | None = None,
    index_paths: Sequence[Path | str] | None = None,
) -> dict[str, Any]:
    """Resolve canonical `AtlasWhitebox.*` FQNs or verify a list of FQNs against compiled `public_theorem_index.json` files."""
    if fqns is None and index_paths is None:
        return dict(THEOREM_FQNS)
    target_fqns = list(THEOREM_FQNS.values()) if fqns is None else [str(f) for f in fqns]
    paths = [Path(p) for p in (index_paths or ())]
    compiled: set[str] = set()
    for p in paths:
        if not p.is_file():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        decls = (data.get("declarations") or data.get("entries")) if isinstance(data, dict) else None
        if isinstance(decls, list):
            for d in decls:
                if not isinstance(d, dict):
                    continue
                fqn = d.get("public_fqn") or d.get("fqn") or d.get("name")
                is_aux = bool(d.get("is_compiler_auxiliary", False))
                kind = str(d.get("kind", "theorem"))
                if isinstance(fqn, str) and not is_aux and kind in ("theorem", "lemma"):
                    compiled.add(fqn)
    resolved = [f for f in target_fqns if f in compiled]
    missing = [f for f in target_fqns if f not in compiled]
    return {
        "passed": len(missing) == 0 and len(target_fqns) > 0,
        "resolved_count": len(resolved),
        "missing_count": len(missing),
        "resolved": resolved,
        "missing": missing,
    }


def get_boundary(boundary_id: str | None = None) -> Any:
    """Return all formal scope boundaries (`WB-B01..WB-B04`) or a single boundary by ID."""
    if boundary_id is None:
        return [dict(b) for b in WB_BOUNDARIES]
    for b in WB_BOUNDARIES:
        if b.get("id") == boundary_id or b.get("boundary_id") == boundary_id:
            return dict(b)
    raise AtlasWhiteboxRefusal("unknown-boundary", f"Unknown boundary_id: {boundary_id!r}")


# ---------------------------------------------------------------------------
# Strict Dimensional Admission & Exact-Q Linear Algebra Helpers (`A1` + `C15`)
# ---------------------------------------------------------------------------


def _scalar_q(v: Any, label: str) -> Fraction:
    if isinstance(v, (list, tuple, set, frozenset, Mapping, np.ndarray, bytes, bytearray)):
        raise AtlasWhiteboxRefusal("dimension-mismatch", f"{label}: nested/non-scalar element of type {type(v).__name__}")
    if isinstance(v, bool) or isinstance(v, np.bool_):
        raise AtlasWhiteboxRefusal("invalid-scalar", f"{label}: boolean scalar rejected")
    try:
        return exact_dyadic_fraction(v)
    except ValueError as exc:
        raise AtlasWhiteboxRefusal("invalid-scalar", f"{label}: {exc}") from exc


def _vec_q(xs: Sequence[Any], name: str = "vector", *, min_len: int = 1) -> list[Fraction]:
    if isinstance(xs, np.ndarray):
        if xs.dtype == np.bool_:
            raise AtlasWhiteboxRefusal("invalid-scalar", f"{name}: boolean numpy array rejected")
        if xs.ndim != 1:
            raise AtlasWhiteboxRefusal("dimension-mismatch", f"{name}: expected 1D vector, got ndim={xs.ndim} shape={xs.shape}")
        items = xs.tolist()
    elif isinstance(xs, Sequence) and not isinstance(xs, (str, bytes, bytearray)):
        items = list(xs)
    else:
        raise AtlasWhiteboxRefusal("dimension-mismatch", f"{name}: expected 1D sequence, got {type(xs).__name__}")
    if len(items) < min_len:
        raise AtlasWhiteboxRefusal("dimension-mismatch", f"{name}: expected length >= {min_len}, got {len(items)}")
    return [_scalar_q(v, f"{name}[{idx}]") for idx, v in enumerate(items)]


def _mat_q(mat: Sequence[Sequence[Any]], name: str = "matrix") -> list[list[Fraction]]:
    if isinstance(mat, np.ndarray):
        if mat.dtype == np.bool_:
            raise AtlasWhiteboxRefusal("invalid-scalar", f"{name}: boolean numpy array rejected")
        if mat.ndim != 2:
            raise AtlasWhiteboxRefusal("dimension-mismatch", f"{name}: expected 2D matrix, got ndim={mat.ndim} shape={mat.shape}")
        raw_rows = mat.tolist()
    elif isinstance(mat, Sequence) and not isinstance(mat, (str, bytes, bytearray)):
        raw_rows = list(mat)
    else:
        raise AtlasWhiteboxRefusal("dimension-mismatch", f"{name}: expected 2D sequence, got {type(mat).__name__}")
    if not raw_rows:
        raise AtlasWhiteboxRefusal("dimension-mismatch", f"{name}: matrix must be non-empty")
    rows: list[list[Fraction]] = []
    width: int | None = None
    for r_idx, r in enumerate(raw_rows):
        row_q = _vec_q(r, name=f"{name}[{r_idx}]", min_len=1)
        if width is None:
            width = len(row_q)
        elif len(row_q) != width:
            raise AtlasWhiteboxRefusal("dimension-mismatch", f"{name}: ragged row {r_idx} has length {len(row_q)} != {width}")
        rows.append(row_q)
    return rows


def _require_shape(mat: Sequence[Sequence[Fraction]], expected: tuple[int, int], name: str) -> None:
    actual = (len(mat), len(mat[0]))
    if actual != expected:
        raise AtlasWhiteboxRefusal("dimension-mismatch", f"{name}: expected shape {expected}, got {actual}")


def _require_neuron_index_set(indices: Sequence[Any], *, m: int, name: str) -> set[int]:
    if isinstance(indices, np.ndarray):
        if indices.dtype == np.bool_:
            raise AtlasWhiteboxRefusal("invalid-neuron-index", f"{name}: boolean array rejected")
        if indices.ndim != 1:
            raise AtlasWhiteboxRefusal("dimension-mismatch", f"{name}: expected 1D index sequence, got shape {indices.shape}")
        raw = indices.tolist()
    elif isinstance(indices, Sequence) and not isinstance(indices, (str, bytes, bytearray)):
        raw = list(indices)
    else:
        raise AtlasWhiteboxRefusal("dimension-mismatch", f"{name}: expected 1D index sequence, got {type(indices).__name__}")
    out: set[int] = set()
    for pos, elem in enumerate(raw):
        if isinstance(elem, (bool, np.bool_)) or not isinstance(elem, (int, np.integer)):
            raise AtlasWhiteboxRefusal("invalid-neuron-index", f"{name}[{pos}]: expected non-bool integer, got {type(elem).__name__} ({elem!r})")
        idx = int(elem)
        if idx < 0 or idx >= m:
            raise AtlasWhiteboxRefusal("invalid-neuron-index", f"{name}[{pos}]: index {idx} out of range [0, {m - 1}]")
        if idx in out:
            raise AtlasWhiteboxRefusal("invalid-neuron-index", f"{name}: duplicate neuron index {idx}")
        out.add(idx)
    return out


def _dot_q(a: Sequence[Fraction], b: Sequence[Fraction]) -> Fraction:
    if len(a) != len(b):
        raise AtlasWhiteboxRefusal("dimension-mismatch", f"Vector length mismatch: {len(a)} != {len(b)}")
    acc = Fraction(0)
    for x, y in zip(a, b, strict=True):
        acc += x * y
    return acc


def _matvec_q(M: Sequence[Sequence[Fraction]], x: Sequence[Fraction]) -> list[Fraction]:
    if len(M[0]) != len(x):
        raise AtlasWhiteboxRefusal("dimension-mismatch", f"Matrix columns ({len(M[0])}) != vector length ({len(x)})")
    return [_dot_q(row, x) for row in M]


def _vec_add_q(a: Sequence[Fraction], b: Sequence[Fraction]) -> list[Fraction]:
    if len(a) != len(b):
        raise AtlasWhiteboxRefusal("dimension-mismatch", f"Vector add mismatch: {len(a)} != {len(b)}")
    return [x + y for x, y in zip(a, b, strict=True)]


def _vec_sub_q(a: Sequence[Fraction], b: Sequence[Fraction]) -> list[Fraction]:
    if len(a) != len(b):
        raise AtlasWhiteboxRefusal("dimension-mismatch", f"Vector sub mismatch: {len(a)} != {len(b)}")
    return [x - y for x, y in zip(a, b, strict=True)]


def _mat_add_q(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    if len(A) != len(B) or len(A[0]) != len(B[0]):
        raise AtlasWhiteboxRefusal("dimension-mismatch", f"Matrix shape mismatch: ({len(A)}, {len(A[0])}) != ({len(B)}, {len(B[0])})")
    return [_vec_add_q(ra, rb) for ra, rb in zip(A, B, strict=True)]


def _l1_norm_q(v: Sequence[Fraction]) -> Fraction:
    acc = Fraction(0)
    for x in v:
        acc += abs(x)
    return acc


def _gate_eval_q(vals: Sequence[Fraction], gate_mode: str = "quadratic_silu") -> list[Fraction]:
    if gate_mode == "identity":
        return list(vals)
    if gate_mode == "quadratic_silu":
        half = Fraction(1, 2)
        quarter = Fraction(1, 4)
        return [u * (half + u * quarter) for u in vals]
    if gate_mode == "square":
        return [u * u for u in vals]
    raise AtlasWhiteboxRefusal("invalid-gate-mode", f"Unsupported exact gate_mode: {gate_mode!r}")


def audit_aggregate_attention_write(
    O: Sequence[Sequence[Any]],
    V: Sequence[Sequence[Any]],
    p: Sequence[Any],
    p_prime: Sequence[Any],
) -> dict[str, Any]:
    """Exact-Q companion audit for `AggregateAttentionWrite.fixed_value_aggregate_iff`."""
    O_q = _mat_q(O, "O")
    V_q = _mat_q(V, "V")
    p_q = _vec_q(p, "p")
    pp_q = _vec_q(p_prime, "p_prime")
    k = len(V_q)
    d_v = len(V_q[0])
    if len(p_q) != k or len(pp_q) != k:
        raise AtlasWhiteboxRefusal("dimension-mismatch", f"Attention vector lengths ({len(p_q)}, {len(pp_q)}) must equal V rows ({k})")
    if len(O_q[0]) != d_v:
        raise AtlasWhiteboxRefusal("dimension-mismatch", f"Output projection O columns ({len(O_q[0])}) must equal value dim ({d_v})")

    o_rank = exact_rref_rank(O_q)
    o_injective = o_rank == d_v
    aug_v = [row + [Fraction(1)] for row in V_q]
    v_aff_rank = exact_rref_rank(aug_v)
    v_affine_independent = v_aff_rank == k

    sum_p = sum(p_q, Fraction(0))
    sum_pp = sum(pp_q, Fraction(0))
    p_simplex = sum_p == Fraction(1)
    pp_simplex = sum_pp == Fraction(1)

    agg_p = [sum(p_q[j] * V_q[j][c] for j in range(k)) for c in range(d_v)]
    agg_pp = [sum(pp_q[j] * V_q[j][c] for j in range(k)) for c in range(d_v)]
    write_p = _matvec_q(O_q, agg_p)
    write_pp = _matvec_q(O_q, agg_pp)
    write_diff_l1 = _l1_norm_q(_vec_sub_q(write_p, write_pp))
    weight_diff_l1 = _l1_norm_q(_vec_sub_q(p_q, pp_q))

    writes_equal = write_diff_l1 == 0
    weights_equal = weight_diff_l1 == 0
    return {
        "o_rank": o_rank,
        "value_dim": d_v,
        "o_injective": o_injective,
        "v_affine_rank": v_aff_rank,
        "num_keys": k,
        "v_affine_independent": v_affine_independent,
        "sum_p_exact": str(sum_p),
        "sum_p_prime_exact": str(sum_pp),
        "p_simplex": p_simplex,
        "p_prime_simplex": pp_simplex,
        "write_diff_l1_exact": str(write_diff_l1),
        "weight_diff_l1_exact": str(weight_diff_l1),
        "writes_equal": writes_equal,
        "weights_equal": weights_equal,
        "iff_holds": writes_equal == weights_equal,
    }


def audit_swiglu_four_channel_diff(
    Wg: Sequence[Sequence[Any]],
    Wv: Sequence[Sequence[Any]],
    Wd: Sequence[Sequence[Any]],
    dWg: Sequence[Sequence[Any]],
    dWv: Sequence[Sequence[Any]],
    dWd: Sequence[Sequence[Any]],
    x: Sequence[Any],
    *,
    gate_mode: str = "quadratic_silu",
) -> dict[str, Any]:
    """Exact-Q companion audit for `PostTrainingSwiGLUDiffDecomposition.swiglu_nonlinear_four_channel_diff`."""
    Wg_q = _mat_q(Wg, "Wg")
    Wv_q = _mat_q(Wv, "Wv")
    Wd_q = _mat_q(Wd, "Wd")
    dWg_q = _mat_q(dWg, "dWg")
    dWv_q = _mat_q(dWv, "dWv")
    dWd_q = _mat_q(dWd, "dWd")
    x_q = _vec_q(x, "x")

    h, d = len(Wg_q), len(Wg_q[0])
    o = len(Wd_q)
    if len(x_q) != d:
        raise AtlasWhiteboxRefusal("dimension-mismatch", f"x length ({len(x_q)}) != Wg input dim d={d}")
    _require_shape(Wv_q, (h, d), "Wv")
    _require_shape(dWg_q, (h, d), "dWg")
    _require_shape(dWv_q, (h, d), "dWv")
    _require_shape(Wd_q, (o, h), "Wd")
    _require_shape(dWd_q, (o, h), "dWd")

    Wg2 = _mat_add_q(Wg_q, dWg_q)
    Wd2 = _mat_add_q(Wd_q, dWd_q)

    g1 = _gate_eval_q(_matvec_q(Wg_q, x_q), gate_mode)
    g2 = _gate_eval_q(_matvec_q(Wg2, x_q), gate_mode)
    dg = _vec_sub_q(g2, g1)

    v1 = _matvec_q(Wv_q, x_q)
    dv = _matvec_q(dWv_q, x_q)
    v2 = _vec_add_q(v1, dv)

    h1 = [a * b for a, b in zip(g1, v1, strict=True)]
    h2 = [a * b for a, b in zip(g2, v2, strict=True)]
    direct_diff = _vec_sub_q(_matvec_q(Wd2, h2), _matvec_q(Wd_q, h1))

    ch1 = _matvec_q(dWd_q, h1)
    ch2 = _matvec_q(Wd2, [a * b for a, b in zip(g1, dv, strict=True)])
    ch3 = _matvec_q(Wd2, [a * b for a, b in zip(dg, v1, strict=True)])
    ch4 = _matvec_q(Wd2, [a * b for a, b in zip(dg, dv, strict=True)])

    sum_4ch = _vec_add_q(_vec_add_q(ch1, ch2), _vec_add_q(ch3, ch4))
    residual_l1 = _l1_norm_q(_vec_sub_q(direct_diff, sum_4ch))
    return {
        "gate_mode": gate_mode,
        "input_dim": d,
        "hidden_dim": h,
        "output_dim": o,
        "channel_count": 4,
        "direct_diff_l1_exact": str(_l1_norm_q(direct_diff)),
        "channel_l1_exact": [str(_l1_norm_q(c)) for c in (ch1, ch2, ch3, ch4)],
        "residual_l1_exact": str(residual_l1),
        "identity_holds": residual_l1 == 0,
    }


def audit_swiglu_cubic_gauge_invariance(
    U: Sequence[Sequence[Any]],
    V: Sequence[Sequence[Any]],
    W: Sequence[Sequence[Any]],
    alpha: Sequence[Any],
    x: Sequence[Any],
) -> dict[str, Any]:
    """Exact-Q companion audit for `SwiGLUCubicTensorIdentifiability.swigluCubicForm_gauge_invariant`."""
    U_q = _mat_q(U, "U")
    V_q = _mat_q(V, "V")
    W_q = _mat_q(W, "W")
    alpha_q = _vec_q(alpha, "alpha")
    x_q = _vec_q(x, "x")
    m, d = len(U_q), len(U_q[0])
    if len(x_q) != d:
        raise AtlasWhiteboxRefusal("dimension-mismatch", f"x length ({len(x_q)}) != U input dim d={d}")
    _require_shape(V_q, (m, d), "V")
    _require_shape(W_q, (m, d), "W")
    if len(alpha_q) != m:
        raise AtlasWhiteboxRefusal("dimension-mismatch", f"alpha length ({len(alpha_q)}) != m={m}")

    all_nonzero = all(a != 0 for a in alpha_q)
    orig = Fraction(0)
    for j in range(m):
        orig += _dot_q(U_q[j], x_q) * _dot_q(V_q[j], x_q) * _dot_q(W_q[j], x_q)

    if not all_nonzero:
        return {
            "num_neurons": m,
            "input_dim": d,
            "all_alpha_nonzero": False,
            "original_cubic_exact": str(orig),
            "gauged_cubic_exact": None,
            "residual_exact": None,
            "invariance_holds": False,
        }

    gauged = Fraction(0)
    for j in range(m):
        a = alpha_q[j]
        u_scaled = [a * val for val in U_q[j]]
        v_scaled = [val / a for val in V_q[j]]
        gauged += _dot_q(u_scaled, x_q) * _dot_q(v_scaled, x_q) * _dot_q(W_q[j], x_q)
    res = abs(orig - gauged)
    return {
        "num_neurons": m,
        "input_dim": d,
        "all_alpha_nonzero": True,
        "original_cubic_exact": str(orig),
        "gauged_cubic_exact": str(gauged),
        "residual_exact": str(res),
        "invariance_holds": res == 0,
    }


def audit_swiglu_subspace_firewall(
    P: Sequence[Sequence[Any]],
    s: Sequence[Any],
    Wg: Sequence[Sequence[Any]],
    Wv: Sequence[Sequence[Any]],
    Wd: Sequence[Sequence[Any]],
    x: Sequence[Any],
    *,
    gate_mode: str = "quadratic_silu",
) -> dict[str, Any]:
    """Exact-Q companion audit for `NonlinearSwiGLULEACESubspaceFirewall.swiglu_projector_complete_nonlinear_invariance`."""
    P_q = _mat_q(P, "P")
    s_q = _vec_q(s, "s")
    x_q = _vec_q(x, "x")
    Wg_q = _mat_q(Wg, "Wg")
    Wv_q = _mat_q(Wv, "Wv")
    Wd_q = _mat_q(Wd, "Wd")

    d = len(x_q)
    if len(s_q) != d:
        raise AtlasWhiteboxRefusal("dimension-mismatch", f"s length ({len(s_q)}) != x length ({d})")
    _require_shape(P_q, (d, d), "P")
    h = len(Wg_q)
    o = len(Wd_q)
    _require_shape(Wg_q, (h, d), "Wg")
    _require_shape(Wv_q, (h, d), "Wv")
    _require_shape(Wd_q, (o, h), "Wd")

    nullspace_res = _l1_norm_q(_matvec_q(P_q, s_q))
    in_nullspace = nullspace_res == 0

    def _eval_swiglu(inp: list[Fraction]) -> list[Fraction]:
        px = _matvec_q(P_q, inp)
        g = _gate_eval_q(_matvec_q(Wg_q, px), gate_mode)
        v = _matvec_q(Wv_q, px)
        return _matvec_q(Wd_q, [a * b for a, b in zip(g, v, strict=True)])

    out_x = _eval_swiglu(x_q)
    out_xs = _eval_swiglu(_vec_add_q(x_q, s_q))
    output_res = _l1_norm_q(_vec_sub_q(out_xs, out_x))
    return {
        "gate_mode": gate_mode,
        "input_dim": d,
        "hidden_dim": h,
        "output_dim": o,
        "nullspace_residual_l1_exact": str(nullspace_res),
        "in_nullspace": in_nullspace,
        "output_residual_l1_exact": str(output_res),
        "invariance_holds": output_res == 0,
    }


def audit_swiglu_zero_ghost_merge(
    Wg: Sequence[Sequence[Any]],
    Wv: Sequence[Sequence[Any]],
    Wd: Sequence[Sequence[Any]],
    S_kept: Sequence[int],
    S1: Sequence[int],
    S2: Sequence[int],
    x: Sequence[Any],
    *,
    gate_mode: str = "quadratic_silu",
) -> dict[str, Any]:
    """Exact-Q companion audit for `ZeroInterferenceSwiGLUMerging.prune_and_graft_swiglu_zero_ghost`."""
    Wg_q = _mat_q(Wg, "Wg")
    Wv_q = _mat_q(Wv, "Wv")
    Wd_q = _mat_q(Wd, "Wd")
    x_q = _vec_q(x, "x")
    m, d = len(Wg_q), len(Wg_q[0])
    o = len(Wd_q)
    if len(x_q) != d:
        raise AtlasWhiteboxRefusal("dimension-mismatch", f"x length ({len(x_q)}) != Wg input dim d={d}")
    _require_shape(Wv_q, (m, d), "Wv")
    _require_shape(Wd_q, (o, m), "Wd")

    s0 = _require_neuron_index_set(S_kept, m=m, name="S_kept")
    s1 = _require_neuron_index_set(S1, m=m, name="S1")
    s2 = _require_neuron_index_set(S2, m=m, name="S2")
    univ = set(range(m))

    covers_univ = (s0 | s1 | s2) == univ
    disjoint_01 = len(s0 & s1) == 0
    disjoint_02 = len(s0 & s2) == 0
    disjoint_12 = len(s1 & s2) == 0

    g_all = _gate_eval_q(_matvec_q(Wg_q, x_q), gate_mode)
    v_all = _matvec_q(Wv_q, x_q)
    h_all = [a * b for a, b in zip(g_all, v_all, strict=True)]

    def _masked_out(idx_set: set[int]) -> list[Fraction]:
        masked = [h_all[j] if j in idx_set else Fraction(0) for j in range(m)]
        return _matvec_q(Wd_q, masked)

    merged_out = _matvec_q(Wd_q, h_all)
    sum_parts = _vec_add_q(_vec_add_q(_masked_out(s0), _masked_out(s1)), _masked_out(s2))
    ghost_l1 = _l1_norm_q(_vec_sub_q(merged_out, sum_parts))
    return {
        "input_dim": d,
        "hidden_dim": m,
        "output_dim": o,
        "covers_universe": covers_univ,
        "disjoint_01": disjoint_01,
        "disjoint_02": disjoint_02,
        "disjoint_12": disjoint_12,
        "ghost_cross_term_l1_exact": str(ghost_l1),
        "zero_ghost_holds": ghost_l1 == 0,
    }


def audit_swiglu_bilinear_ghost_cross_terms(
    u1: Sequence[Any],
    v1: Sequence[Any],
    u2: Sequence[Any],
    v2: Sequence[Any],
    x: Sequence[Any],
) -> dict[str, Any]:
    """Exact-Q companion audit for `ZeroInterferenceSwiGLUMerging.linear_merge_bilinear_ghost_cross_terms`."""
    u1_q = _vec_q(u1, "u1")
    v1_q = _vec_q(v1, "v1")
    u2_q = _vec_q(u2, "u2")
    v2_q = _vec_q(v2, "v2")
    x_q = _vec_q(x, "x")
    d = len(x_q)
    for nm, vec in (("u1", u1_q), ("v1", v1_q), ("u2", u2_q), ("v2", v2_q)):
        if len(vec) != d:
            raise AtlasWhiteboxRefusal("dimension-mismatch", f"{nm} length ({len(vec)}) != x length ({d})")
    u_sum = _vec_add_q(u1_q, u2_q)
    v_sum = _vec_add_q(v1_q, v2_q)

    merged_bilin = _dot_q(u_sum, x_q) * _dot_q(v_sum, x_q)
    own_terms = _dot_q(u1_q, x_q) * _dot_q(v1_q, x_q) + _dot_q(u2_q, x_q) * _dot_q(v2_q, x_q)
    cross_12 = _dot_q(u1_q, x_q) * _dot_q(v2_q, x_q)
    cross_21 = _dot_q(u2_q, x_q) * _dot_q(v1_q, x_q)
    residual = abs((merged_bilin - own_terms) - (cross_12 + cross_21))
    return {
        "input_dim": d,
        "cross_term_count": 2,
        "merged_bilinear_exact": str(merged_bilin),
        "own_terms_exact": str(own_terms),
        "cross_12_exact": str(cross_12),
        "cross_21_exact": str(cross_21),
        "ghost_total_exact": str(cross_12 + cross_21),
        "residual_exact": str(residual),
        "identity_holds": residual == 0,
    }


def audit_normalized_readout_flip_radius(
    deltas: Sequence[Any],
    margin: Any | None = None,
    *,
    weights: Sequence[Any] | None = None,
    D: Any = Fraction(1),
    eps: Any = Fraction(1, 100000),
    c_t: Any = Fraction(0),
    c_j: Any = Fraction(0),
) -> dict[str, Any]:
    """Exact-Q companion audit for `NormalizedReadoutFlipRadius.equal_bias_normalized_readout_sharp_flip_iff_any_radius`.

    Derives BOTH projected fan margin `M = sum(w_k * delta_k)` and gross mass `G = sum(|w_k * delta_k|)`
    from the exact same effective contributions `w_k * delta_k`. Optional `margin` is strictly checked
    for exact equality against `M`; any mismatch or violated premise withholds the radius (`None`).
    """
    delta_q = _vec_q(deltas, "deltas", min_len=1)
    if weights is not None:
        weight_q = _vec_q(weights, "weights", min_len=1)
        if len(weight_q) != len(delta_q):
            raise AtlasWhiteboxRefusal("dimension-mismatch", f"weights length ({len(weight_q)}) != deltas length ({len(delta_q)})")
    else:
        weight_q = [Fraction(1)] * len(delta_q)

    contribs = [w * d for w, d in zip(weight_q, delta_q, strict=True)]
    derived_margin_q = sum(contribs, Fraction(0))
    gross_mass_q = _l1_norm_q(contribs)

    supplied_margin_q: Fraction | None = None if margin is None else _scalar_q(margin, "margin")
    margin_consistent = True if supplied_margin_q is None else (supplied_margin_q == derived_margin_q)

    D_q = _scalar_q(D, "D")
    eps_q = _scalar_q(eps, "eps")
    ct_q = _scalar_q(c_t, "c_t")
    cj_q = _scalar_q(c_j, "c_j")

    d_pos = D_q > 0
    eps_pos = eps_q > 0
    equal_bias = ct_q == cj_q
    margin_pos = derived_margin_q > 0

    if not margin_consistent:
        bound_available = False
        radius_status = "inconsistent_supplied_margin"
        flip_radius_str: str | None = None
    elif not margin_pos:
        bound_available = False
        radius_status = "nonpositive_margin"
        flip_radius_str = None
    elif not d_pos:
        bound_available = False
        radius_status = "invalid_scale_D"
        flip_radius_str = None
    elif not eps_pos:
        bound_available = False
        radius_status = "invalid_norm_eps"
        flip_radius_str = None
    elif not equal_bias:
        bound_available = False
        radius_status = "unequal_bias"
        flip_radius_str = None
    else:
        r_star = derived_margin_q / gross_mass_q
        if not (Fraction(0) < r_star <= Fraction(1)):
            raise RuntimeError(f"Normalized flip radius invariant violated: r_star={r_star} outside (0, 1]")
        bound_available = True
        radius_status = "finite_exact"
        flip_radius_str = str(r_star)

    return {
        "D_exact": str(D_q),
        "eps_exact": str(eps_q),
        "bias_diff_exact": str(ct_q - cj_q),
        "supplied_margin_exact": None if supplied_margin_q is None else str(supplied_margin_q),
        "margin_consistent": margin_consistent,
        "fan_margin_exact": str(derived_margin_q),
        "margin_exact": str(derived_margin_q),
        "gross_mass_exact": str(gross_mass_q),
        "sum_abs_delta_exact": str(gross_mass_q),
        "d_pos": d_pos,
        "eps_pos": eps_pos,
        "equal_bias": equal_bias,
        "margin_pos": margin_pos,
        "bound_available": bound_available,
        "radius_status": radius_status,
        "flip_radius_exact": flip_radius_str,
        "upper_bound": flip_radius_str,
    }


def _apply_stage(fn: Mapping[Any, Any] | Callable[[Any], Any], val: Any) -> Any:
    return fn[val] if isinstance(fn, Mapping) else fn(val)


def compose_stage_maps(
    g_map: Mapping[Any, Any] | Callable[[Any], Any],
    f_map: Mapping[Any, Any] | Callable[[Any], Any],
    domain: Sequence[Any],
) -> dict[Any, Any]:
    """Materialize the composed stage map `(g o f)(x) = g(f(x))` over `domain`."""
    return {x: _apply_stage(g_map, _apply_stage(f_map, x)) for x in domain}


def materialize_pullback_decision(
    stage_map: Mapping[Any, Any] | Callable[[Any], Any],
    dec_map: Mapping[Any, Any] | Callable[[Any], Any],
    domain: Sequence[Any],
) -> dict[Any, Any]:
    """Materialize the pullback decision table `x |-> dec_map(stage_map(x))` over `domain`."""
    return {x: _apply_stage(dec_map, _apply_stage(stage_map, x)) for x in domain}


def decision_cell_partition(
    decision_table: Mapping[Any, Any],
    domain: Sequence[Any],
) -> dict[Any, list[Any]]:
    """Partition `domain` into decision cells grouped by decision label."""
    cells: dict[Any, list[Any]] = {}
    for x in domain:
        lbl = decision_table[x]
        cells.setdefault(lbl, []).append(x)
    return cells


def preimage_partition_along(
    f_map: Mapping[Any, Any] | Callable[[Any], Any],
    domain: Sequence[Any],
    target_cells: Mapping[Any, Sequence[Any]],
) -> dict[Any, list[Any]]:
    """Pull back a partition of the codomain along `f_map` via preimages over `domain`."""
    inv_target: dict[Any, Any] = {}
    for lbl, members in target_cells.items():
        for y in members:
            inv_target[y] = lbl
    out: dict[Any, list[Any]] = {}
    for x in domain:
        lbl = inv_target[_apply_stage(f_map, x)]
        out.setdefault(lbl, []).append(x)
    return out


def audit_rdt_pullback_comp(
    f_map: Mapping[Any, Any] | Callable[[Any], Any],
    g_map: Mapping[Any, Any] | Callable[[Any], Any],
    dec_map: Mapping[Any, Any] | Callable[[Any], Any],
    domain: Sequence[Any],
    *,
    composed_override: Mapping[Any, Any] | Callable[[Any], Any] | None = None,
) -> dict[str, Any]:
    """Two-route exact audit for `CompositionalRDTAlgebra.pullbackDecision_comp` & cell pullback.

    Route 1 (Composed-morphism pullback `(g o f)^*(D)`): materialize `gf_table` (or `composed_override`),
    pull back `dec_map` in one step, and partition `domain` into decision cells.
    Route 2 (Iterated contravariant pullback `f^*(g^*(D))`): compute intermediate image `mid_domain`,
    materialize stage-2 pullback `pb_g` and cells `cells_g`, then pull both back along `f_map`.
    """
    if isinstance(domain, np.ndarray):
        if domain.ndim != 1:
            raise AtlasWhiteboxRefusal("dimension-mismatch", f"domain must be 1D, got shape {domain.shape}")
        dom_list = domain.tolist()
    elif isinstance(domain, (str, bytes, bytearray, Mapping)):
        raise AtlasWhiteboxRefusal("dimension-mismatch", f"domain must be a 1D iterable, got {type(domain).__name__}")
    elif isinstance(domain, Iterable):
        dom_list = list(domain)
    else:
        raise AtlasWhiteboxRefusal("dimension-mismatch", f"domain must be a 1D iterable, got {type(domain).__name__}")
    if not dom_list:
        raise AtlasWhiteboxRefusal("dimension-mismatch", "Evaluation domain must be non-empty")

    # Route 1: Composed-morphism pullback (g o f)^*(D)
    if composed_override is not None:
        gf_table = {x: _apply_stage(composed_override, x) for x in dom_list}
    else:
        gf_table = compose_stage_maps(g_map, f_map, dom_list)
    pb_composed = materialize_pullback_decision(gf_table, dec_map, dom_list)
    cells_composed = decision_cell_partition(pb_composed, dom_list)

    # Route 2: Iterated contravariant pullback f^*(g^*(D))
    mid_domain = list(dict.fromkeys(_apply_stage(f_map, x) for x in dom_list))
    pb_g = materialize_pullback_decision(g_map, dec_map, mid_domain)
    cells_g = decision_cell_partition(pb_g, mid_domain)
    pb_iterated = materialize_pullback_decision(f_map, pb_g, dom_list)
    cells_iterated = preimage_partition_along(f_map, dom_list, cells_g)

    pointwise_mismatches = sum(1 for x in dom_list if pb_composed[x] != pb_iterated[x])
    all_labels = list(dict.fromkeys(list(cells_composed.keys()) + list(cells_iterated.keys())))
    cell_mismatches = sum(1 for lbl in all_labels if cells_composed.get(lbl, []) != cells_iterated.get(lbl, []))
    total_mismatches = pointwise_mismatches + cell_mismatches
    return {
        "composition_stages": 2,
        "domain_checked": len(dom_list),
        "mid_domain_size": len(mid_domain),
        "cell_count": len(cells_iterated),
        "pointwise_mismatches": pointwise_mismatches,
        "cell_mismatches": cell_mismatches,
        "mismatches": total_mismatches,
        "pullback_comp_holds": (pointwise_mismatches == 0 and cell_mismatches == 0),
    }


# ---------------------------------------------------------------------------
# Semantic C14 v3 Receipt Engine
# ---------------------------------------------------------------------------


def _decision_projection_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    raw_v = payload.get("verdict")
    v_dict = raw_v if isinstance(raw_v, Mapping) else {}
    return {
        "operation": str(payload.get("operation", "")),
        "proposition_id": str(payload.get("proposition_id", "")),
        "proposition_statement": str(payload.get("proposition_statement", "")),
        "theorem_applicability": payload.get("theorem_applicability"),
        "interpretation_tier": payload.get("interpretation_tier"),
        "formal_constants": payload.get("formal_constants"),
        "interpretation_obligations": payload.get("interpretation_obligations"),
        "certificate_status": str(payload.get("certificate_status", "")),
        "exhaustive": bool(payload.get("exhaustive")),
        "incompleteness_reasons": list(payload.get("incompleteness_reasons", [])),
        "holds": bool(payload.get("holds")),
        "conditional_holds": bool(payload.get("conditional_holds", False)),
        "summary": payload.get("summary") if isinstance(payload.get("summary"), Mapping) else {},
        "verdict_holds": bool(v_dict.get("holds")),
        "verdict_kind": v_dict.get("kind"),
        "verdict_theorem": v_dict.get("theorem"),
        "verdict_emitted": v_dict.get("emitted"),
        "verdict_predicates": v_dict.get("predicates"),
    }


def _decision_projection_digest(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(_decision_projection_payload(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _receipt_digest(payload: Mapping[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "wb_receipt_sha256"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _is_vacuous_count_only(predicates: Sequence[Any]) -> bool:
    if not predicates:
        return True
    for p in predicates:
        if hasattr(p, "lhs") and hasattr(p, "op") and hasattr(p, "rhs"):
            key, op, rhs_raw = str(p.lhs), str(p.op), p.rhs
        elif isinstance(p, Mapping):
            key, op, rhs_raw = str(p.get("lhs", p.get("key", ""))), str(p.get("op", "")), p.get("rhs", p.get("bound"))
        else:
            if len(p) < 4:
                return False
            key, op, rhs_raw = str(p[1]), str(p[2]), p[3]
        try:
            rhs_q = q(rhs_raw)
        except Exception:
            return False
        if not (key in _VACUOUS_COUNT_KEYS and op in (">=", ">") and rhs_q <= Fraction(1)):
            return False
    return True


def _build_theorem_applicability(
    theorem_fqn: str,
    hypotheses: Sequence[Mapping[str, Any]],
    *,
    interpretation_obligations: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    if not isinstance(theorem_fqn, str) or not theorem_fqn.strip():
        raise AtlasWhiteboxRefusal("missing-theorem-fqn", "Non-empty theorem_fqn required")
    if not hypotheses:
        raise AtlasWhiteboxRefusal("empty-hypotheses", "theorem_applicability.hypotheses must be non-empty")

    norm_h: list[dict[str, Any]] = []
    counts: dict[str, int] = {"verified": 0, "inherited": 0, "assumed": 0, "unresolved": 0}
    assumed_h: list[str] = []
    unresolved_h: list[str] = []
    falsified_h: list[str] = []
    unsat_h: list[str] = []

    for h in hypotheses:
        binder = str(h["lean_binder"]).strip()
        stmt = str(h["statement"]).strip()
        chk = str(h["executable_check"]).strip()
        if not binder or not stmt or not chk:
            raise AtlasWhiteboxRefusal("invalid-hypothesis-entry", "Empty binder/statement/check")
        sat = h["satisfied"]
        if type(sat) is not bool:
            raise AtlasWhiteboxRefusal("invalid-hypothesis-flag", f"{binder}: satisfied must be bool")
        prov = h.get("provenance_class")
        if prov not in VALID_PROVENANCE_CLASSES:
            raise AtlasWhiteboxRefusal("invalid-provenance-class", f"{binder}: {prov!r}")
        ev_ref = h.get("evidence_ref", None)
        if ev_ref is not None and not isinstance(ev_ref, str):
            raise AtlasWhiteboxRefusal("invalid-evidence-ref", f"{binder}: evidence_ref must be str | None")
        if prov in ("inherited", "assumed") and (not isinstance(ev_ref, str) or not ev_ref.strip()):
            raise AtlasWhiteboxRefusal("missing-evidence-ref", f"{binder}: {prov} requires non-empty evidence_ref")
        if prov == "unresolved" and sat is not False:
            raise AtlasWhiteboxRefusal("unresolved-marked-satisfied", f"{binder}: unresolved MUST have satisfied=False")

        counts[prov] += 1
        norm_h.append({
            "lean_binder": binder,
            "statement": stmt,
            "executable_check": chk,
            "satisfied": sat,
            "provenance_class": prov,
            "evidence_ref": ev_ref,
        })
        if prov == "assumed":
            assumed_h.append(binder)
            unsat_h.append(binder)
        elif prov == "unresolved":
            unresolved_h.append(binder)
            unsat_h.append(binder)
        elif not sat:
            falsified_h.append(binder)
            unsat_h.append(binder)

    all_vi = (len(norm_h) > 0) and (len(unsat_h) == 0)
    if falsified_h:
        app_status = "refuted"
    elif unresolved_h:
        app_status = "unresolved"
    elif assumed_h:
        app_status = "conditionally_applicable"
    else:
        app_status = "unconditionally_applicable"

    contract = THEOREM_SEMANTIC_CONTRACTS.get(theorem_fqn)
    if contract is None:
        raise AtlasWhiteboxRefusal("missing-semantic-contract", f"No Semantic C14 v3 contract for {theorem_fqn!r}")

    obls = [dict(o) for o in interpretation_obligations] if interpretation_obligations is not None else [
        {"obligation_id": str(o), "satisfied": True} for o in contract.get("required_interpretation_obligations", [])
    ]

    return {
        "c14_contract_version": C14_CONTRACT_VERSION,
        "theorem_fqn": theorem_fqn,
        "interpretation_tier": contract["interpretation_tier"],
        "formal_constants": dict(contract["formal_constants"]),
        "required_interpretation_obligations": list(contract.get("required_interpretation_obligations", [])),
        "interpretation_obligations": obls,
        "provenance_counts": counts,
        "assumed_hypotheses": assumed_h,
        "unresolved_hypotheses": unresolved_h,
        "falsified_hypotheses": falsified_h,
        "unsatisfied_hypotheses": unsat_h,
        "all_hypotheses_verified_or_inherited": all_vi,
        "all_hypotheses_satisfied": all_vi,
        "applicability_status": app_status,
        "hypotheses": norm_h,
    }


def _validate_theorem_applicability(
    ta: Any,
    verdict: Verdict,
    *,
    certificate_status: str,
    conditional_holds: bool,
    incompleteness_reasons: Sequence[str],
    proposition_id: str = "",
    proposition_statement: str = "",
    summary: Mapping[str, Any] | None = None,
) -> str:
    if not isinstance(ta, Mapping):
        raise AtlasWhiteboxRefusal("missing-theorem-applicability", "theorem_applicability must be mapping")
    if ta.get("c14_contract_version") != C14_CONTRACT_VERSION:
        raise AtlasWhiteboxRefusal("invalid-c14-version", repr(ta.get("c14_contract_version")))
    fqn = ta.get("theorem_fqn")
    tier = ta.get("interpretation_tier")
    fconst = ta.get("formal_constants")
    req_ob = ta.get("required_interpretation_obligations")
    obls = ta.get("interpretation_obligations") or []
    hyps = ta.get("hypotheses")
    all_sat = ta.get("all_hypotheses_satisfied")
    all_vi = ta.get("all_hypotheses_verified_or_inherited")
    app_status = ta.get("applicability_status")
    prov_counts = ta.get("provenance_counts")
    assumed_h = ta.get("assumed_hypotheses")
    unresolved_h = ta.get("unresolved_hypotheses")
    falsified_h = ta.get("falsified_hypotheses")
    unsat = ta.get("unsatisfied_hypotheses")

    if not isinstance(fqn, str) or not fqn.strip():
        raise AtlasWhiteboxRefusal("invalid-theorem-fqn", repr(fqn))
    if verdict.theorem != fqn:
        raise AtlasWhiteboxRefusal("theorem-fqn-mismatch", f"{verdict.theorem!r} != {fqn!r}")
    if tier not in VALID_INTERPRETATION_TIERS:
        raise AtlasWhiteboxRefusal("invalid-interpretation-tier", repr(tier))
    contract = THEOREM_SEMANTIC_CONTRACTS.get(fqn)
    if contract is not None:
        if tier != contract["interpretation_tier"]:
            raise AtlasWhiteboxRefusal("interpretation-tier-mismatch", f"{tier!r} != {contract['interpretation_tier']!r}")
        if not isinstance(fconst, Mapping):
            raise AtlasWhiteboxRefusal("formal-constants-mismatch", repr(fconst))
        for ck, cval in contract["formal_constants"].items():
            if ck not in fconst or str(fconst[ck]) != str(cval):
                raise AtlasWhiteboxRefusal("formal-constants-mismatch", f"{ck}: {fconst.get(ck)!r} != {cval!r}")
        if not isinstance(req_ob, list) or list(req_ob) != list(contract.get("required_interpretation_obligations", [])):
            raise AtlasWhiteboxRefusal("interpretation-obligations-mismatch", repr(req_ob))
        obl_map = {str(o.get("obligation_id")): bool(o.get("satisfied", False)) for o in obls if isinstance(o, Mapping)}
        for ro in contract.get("required_interpretation_obligations", []):
            if ro not in obl_map:
                raise AtlasWhiteboxRefusal("missing-interpretation-obligation", f"Missing obligation {ro!r}")
            if verdict.holds and not obl_map[ro]:
                raise AtlasWhiteboxRefusal("unsatisfied-interpretation-obligation", f"Unsatisfied obligation {ro!r} with holds=True")
    if tier == "algebraic_identity":
        claim_text = f"{proposition_id} {proposition_statement}"
        for rx in ALGEBRAIC_OVERCLAIM_PATTERNS:
            m = rx.search(claim_text)
            if m:
                raise AtlasWhiteboxRefusal("algebraic-overclaim", f"algebraic_identity cannot claim {m.group(0)!r}")
        if isinstance(summary, Mapping):
            for fkey in ALGEBRAIC_FORBIDDEN_SUMMARY_KEYS:
                if summary.get(fkey) is not None:
                    raise AtlasWhiteboxRefusal("algebraic-summary-overclaim", f"algebraic_identity forbids {fkey!r}")
    if not isinstance(hyps, list) or len(hyps) == 0:
        raise AtlasWhiteboxRefusal("empty-hypotheses", "hypotheses must be non-empty list")
    if type(all_sat) is not bool or type(all_vi) is not bool or all_sat != all_vi:
        raise AtlasWhiteboxRefusal("invalid-applicability-flags", "all_hypotheses_satisfied must equal all_hypotheses_verified_or_inherited")
    if app_status not in VALID_APPLICABILITY_STATUSES:
        raise AtlasWhiteboxRefusal("invalid-applicability-status", repr(app_status))
    if not isinstance(prov_counts, Mapping) or set(prov_counts.keys()) != VALID_PROVENANCE_CLASSES:
        raise AtlasWhiteboxRefusal("invalid-provenance-counts", repr(prov_counts))

    comp_counts: dict[str, int] = {"verified": 0, "inherited": 0, "assumed": 0, "unresolved": 0}
    comp_assumed: list[str] = []
    comp_unresolved: list[str] = []
    comp_falsified: list[str] = []
    comp_unsat: list[str] = []
    present_binders: set[str] = set()
    for h in hyps:
        if not isinstance(h, Mapping):
            raise AtlasWhiteboxRefusal("invalid-hypothesis-entry", repr(h))
        for k in ("lean_binder", "statement", "executable_check"):
            if not isinstance(h.get(k), str) or not h[k].strip():
                raise AtlasWhiteboxRefusal("invalid-hypothesis-entry", f"Missing {k}")
        if type(h.get("satisfied")) is not bool:
            raise AtlasWhiteboxRefusal("invalid-hypothesis-entry", "satisfied must be bool")
        prov = h.get("provenance_class")
        if prov not in VALID_PROVENANCE_CLASSES:
            raise AtlasWhiteboxRefusal("invalid-provenance-class", repr(prov))
        if "evidence_ref" not in h:
            raise AtlasWhiteboxRefusal("missing-evidence-ref-key", "evidence_ref key required")
        ev = h.get("evidence_ref")
        if ev is not None and not isinstance(ev, str):
            raise AtlasWhiteboxRefusal("invalid-evidence-ref", repr(ev))
        if prov in ("inherited", "assumed") and (not isinstance(ev, str) or not ev.strip()):
            raise AtlasWhiteboxRefusal("missing-evidence-ref", f"{h['lean_binder']} requires non-empty evidence_ref")
        if prov == "unresolved" and h["satisfied"] is not False:
            raise AtlasWhiteboxRefusal("unresolved-marked-satisfied", f"{h['lean_binder']}")

        comp_counts[prov] += 1
        b = h["lean_binder"]
        present_binders.add(b)
        if prov == "assumed":
            comp_assumed.append(b)
            comp_unsat.append(b)
        elif prov == "unresolved":
            comp_unresolved.append(b)
            comp_unsat.append(b)
        elif not h["satisfied"]:
            comp_falsified.append(b)
            comp_unsat.append(b)

    if contract is not None:
        for rb in contract.get("required_lean_binders", []):
            if rb not in present_binders:
                raise AtlasWhiteboxRefusal("missing-required-binder", f"Missing required Lean binder {rb!r}")

    comp_all_vi = (len(hyps) > 0) and (len(comp_unsat) == 0)
    if comp_falsified:
        comp_status = "refuted"
    elif comp_unresolved:
        comp_status = "unresolved"
    elif comp_assumed:
        comp_status = "conditionally_applicable"
    else:
        comp_status = "unconditionally_applicable"

    if (
        dict(prov_counts) != comp_counts
        or assumed_h != comp_assumed
        or unresolved_h != comp_unresolved
        or falsified_h != comp_falsified
        or unsat != comp_unsat
        or all_vi != comp_all_vi
        or all_sat != comp_all_vi
        or app_status != comp_status
    ):
        raise AtlasWhiteboxRefusal("theorem-applicability-inconsistent", f"status={app_status} vs {comp_status}")

    if verdict.holds and comp_status != "unconditionally_applicable":
        raise AtlasWhiteboxRefusal("holds-without-unconditional", f"holds=True forbidden under {comp_status!r}")
    if certificate_status == "exact" and (comp_status != "unconditionally_applicable" or not verdict.holds):
        raise AtlasWhiteboxRefusal("exact-without-unconditional", f"exact forbidden under {comp_status!r}")
    if comp_status == "conditionally_applicable":
        if certificate_status != "conditional" or verdict.holds or not conditional_holds:
            raise AtlasWhiteboxRefusal("invalid-conditional-coupling", "conditionally_applicable requires conditional, holds=False, conditional_holds=True")
        for ab in comp_assumed:
            if not any(ab in r for r in incompleteness_reasons):
                raise AtlasWhiteboxRefusal("missing-assumed-reason", f"incompleteness_reasons missing {ab!r}")
    elif comp_status in ("unresolved", "refuted"):
        if certificate_status != "bounded_incomplete" or verdict.holds or conditional_holds:
            raise AtlasWhiteboxRefusal("invalid-incomplete-coupling", f"{comp_status} requires bounded_incomplete, holds=False, conditional_holds=False")
    else:
        if conditional_holds:
            raise AtlasWhiteboxRefusal("conditional-holds-on-unconditional", "conditional_holds must be False when unconditional")
    return comp_status


def _verify_bound_soundness(*, reloaded: Verdict, summary: Mapping[str, Any], certificate_status: str, exhaustive: bool) -> None:
    em = reloaded.emitted
    if "bound_available" in em:
        avail = em["bound_available"]
        if avail not in (Fraction(0), Fraction(1)):
            raise AtlasWhiteboxRefusal("invalid-bound-availability", repr(avail))
        if avail == Fraction(0):
            if "upper_bound" in em:
                raise AtlasWhiteboxRefusal("forged-bound-when-unavailable", "Numeric upper_bound forbidden when bound_available==0")
            if summary.get("upper_bound") not in (None, "unbounded"):
                raise AtlasWhiteboxRefusal("forged-summary-bound", repr(summary.get("upper_bound")))
            if reloaded.holds or certificate_status != "bounded_incomplete" or exhaustive:
                raise AtlasWhiteboxRefusal("invalid-unavailable-status", "bound_available==0 requires bounded_incomplete, holds=False")
        else:
            if "upper_bound" not in em:
                raise AtlasWhiteboxRefusal("missing-upper-bound", "upper_bound required when bound_available==1")
            ub = em["upper_bound"]
            if ub < Fraction(0):
                raise AtlasWhiteboxRefusal("negative-upper-bound", f"upper_bound={ub} < 0")
            if "measured_error" in em:
                me = em["measured_error"]
                if me < Fraction(0) or me > ub:
                    raise AtlasWhiteboxRefusal("unsound-error-bound", f"measured_error={me} outside [0, {ub}]")
            if summary.get("upper_bound") != str(ub):
                raise AtlasWhiteboxRefusal("summary-bound-mismatch", f"{summary.get('upper_bound')!r} != {str(ub)!r}")
    if "lower_bound" in em and "upper_bound" in em and em["lower_bound"] > em["upper_bound"]:
        raise AtlasWhiteboxRefusal("inverted-interval", f"{em['lower_bound']} > {em['upper_bound']}")


def _verify_evidence_fidelity(*, reloaded: Verdict, summary: Mapping[str, Any], ta: Mapping[str, Any]) -> None:
    """Enforce A2 numerical evidence fidelity: `Verdict.emitted` MUST match unmodified `summary` measurements bit-for-bit."""
    em = reloaded.emitted
    if "premises_verified" in em:
        expected_pv = Fraction(1 if ta.get("applicability_status") == "unconditionally_applicable" else 0)
        if em["premises_verified"] != expected_pv:
            raise AtlasWhiteboxRefusal(
                "evidence-fidelity-mismatch",
                f"premises_verified={em['premises_verified']} != expected {expected_pv} for applicability={ta.get('applicability_status')!r}",
            )

    direct_pairs = (
        ("write_diff_l1", "write_diff_l1_exact"),
        ("weight_diff_l1", "weight_diff_l1_exact"),
        ("residual_l1", "residual_l1_exact"),
        ("nullspace_residual_l1", "nullspace_residual_l1_exact"),
        ("firewall_output_residual_l1", "output_residual_l1_exact"),
        ("ghost_cross_term_l1", "ghost_cross_term_l1_exact"),
        ("bilinear_residual", "residual_exact"),
        ("fan_margin", "fan_margin_exact"),
        ("gross_mass", "gross_mass_exact"),
    )
    for em_k, sum_k in direct_pairs:
        if em_k in em and sum_k in summary:
            sval = summary.get(sum_k)
            if sval is None:
                raise AtlasWhiteboxRefusal("evidence-fidelity-mismatch", f"emitted[{em_k!r}] present while summary[{sum_k!r}] is None")
            expected_q = exact_dyadic_fraction(sval)
            if em[em_k] != expected_q:
                raise AtlasWhiteboxRefusal("evidence-fidelity-mismatch", f"emitted[{em_k!r}]={em[em_k]} != summary[{sum_k!r}]={expected_q}")

    int_pairs = (
        ("mismatches", "mismatches"),
        ("pointwise_mismatches", "pointwise_mismatches"),
        ("cell_mismatches", "cell_mismatches"),
    )
    for em_k, sum_k in int_pairs:
        if em_k in em and sum_k in summary:
            expected_q = Fraction(int(summary[sum_k]), 1)
            if em[em_k] != expected_q:
                raise AtlasWhiteboxRefusal("evidence-fidelity-mismatch", f"emitted[{em_k!r}]={em[em_k]} != summary[{sum_k!r}]={expected_q}")

    if "iff_holds" in em and "iff_holds" in summary:
        expected_q = Fraction(1 if bool(summary["iff_holds"]) else 0)
        if em["iff_holds"] != expected_q:
            raise AtlasWhiteboxRefusal("evidence-fidelity-mismatch", f"emitted['iff_holds']={em['iff_holds']} != {expected_q}")

    if "measurement_available" in em:
        avail = em["measurement_available"]
        if avail not in (Fraction(0), Fraction(1)):
            raise AtlasWhiteboxRefusal("evidence-fidelity-mismatch", f"Invalid measurement_available={avail!r}")
        if avail == Fraction(0):
            if "cubic_gauge_residual" in em:
                raise AtlasWhiteboxRefusal("evidence-fidelity-mismatch", "cubic_gauge_residual forbidden when measurement_available==0")
            if summary.get("residual_exact") is not None:
                raise AtlasWhiteboxRefusal("evidence-fidelity-mismatch", "measurement_available==0 while summary.residual_exact is non-None")
        else:
            if "cubic_gauge_residual" not in em or summary.get("residual_exact") is None:
                raise AtlasWhiteboxRefusal("evidence-fidelity-mismatch", "measurement_available==1 requires cubic_gauge_residual and non-None residual_exact")
            expected_q = exact_dyadic_fraction(summary["residual_exact"])
            if em["cubic_gauge_residual"] != expected_q:
                raise AtlasWhiteboxRefusal("evidence-fidelity-mismatch", f"cubic_gauge_residual={em['cubic_gauge_residual']} != {expected_q}")


def _seal_receipt(
    *,
    operation: str,
    proposition_id: str,
    proposition_statement: str,
    theorem_applicability: Mapping[str, Any],
    verdict: Verdict,
    certificate_status: str,
    exhaustive: bool,
    conditional_holds: bool = False,
    incompleteness_reasons: Sequence[str] = (),
    summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    verdict.verify_consistency()
    if not isinstance(proposition_id, str) or not proposition_id.strip():
        raise AtlasWhiteboxRefusal("missing-proposition-id", "Non-empty proposition_id required")
    if not isinstance(proposition_statement, str) or not proposition_statement.strip():
        raise AtlasWhiteboxRefusal("missing-proposition-statement", "Non-empty proposition_statement required")
    if _is_vacuous_count_only(verdict.predicates):
        raise AtlasWhiteboxRefusal("vacuous-predicate", f"{operation}: vacuous count-only predicate")
    if type(conditional_holds) is not bool:
        raise AtlasWhiteboxRefusal("invalid-conditional-holds", "conditional_holds must be bool")
    reasons = [str(r) for r in incompleteness_reasons]
    if certificate_status not in VALID_CERTIFICATE_STATUSES:
        raise AtlasWhiteboxRefusal("invalid-certificate-status", repr(certificate_status))
    if certificate_status == "exact" and (not exhaustive or bool(reasons)):
        raise AtlasWhiteboxRefusal("invalid-exact-status", "exact requires exhaustive=True and empty reasons")
    if certificate_status == "conditional" and (exhaustive or not reasons):
        raise AtlasWhiteboxRefusal("invalid-conditional-status", "conditional requires exhaustive=False and reasons")
    if certificate_status == "bounded_incomplete" and (exhaustive and not reasons):
        raise AtlasWhiteboxRefusal("invalid-bounded-status", "bounded_incomplete requires non-exhaustive or reasons")

    summary_dict = dict(summary or {})
    _validate_theorem_applicability(
        theorem_applicability,
        verdict,
        certificate_status=certificate_status,
        conditional_holds=conditional_holds,
        incompleteness_reasons=reasons,
        proposition_id=proposition_id,
        proposition_statement=proposition_statement,
        summary=summary_dict,
    )
    _verify_bound_soundness(
        reloaded=verdict,
        summary=summary_dict,
        certificate_status=certificate_status,
        exhaustive=exhaustive,
    )
    _verify_evidence_fidelity(
        reloaded=verdict,
        summary=summary_dict,
        ta=theorem_applicability,
    )

    payload: dict[str, Any] = {
        "schema": WB_RECEIPT_SCHEMA,
        "c14_contract_version": C14_CONTRACT_VERSION,
        "operation": operation,
        "proposition_id": proposition_id,
        "proposition_statement": proposition_statement,
        "theorem_fqn": str(theorem_applicability["theorem_fqn"]),
        "interpretation_tier": str(theorem_applicability["interpretation_tier"]),
        "formal_constants": dict(theorem_applicability["formal_constants"]),
        "interpretation_obligations": list(theorem_applicability["interpretation_obligations"]),
        "theorem_applicability": dict(theorem_applicability),
        "certificate_status": certificate_status,
        "exhaustive": bool(exhaustive),
        "incompleteness_reasons": reasons,
        "holds": bool(verdict.holds),
        "conditional_holds": bool(conditional_holds),
        "summary": summary_dict,
        "verdict": verdict.to_dict(),
    }
    payload["decision_projection_sha256"] = _decision_projection_digest(payload)
    payload["wb_receipt_sha256"] = _receipt_digest(payload)
    return payload


def verify_wb_receipt_integrity(receipt: Mapping[str, Any]) -> Verdict:
    """Re-verify every SHA-256 digest, `verification-kernel` verdict, bound soundness, and Semantic C14 v3 rule."""
    if not isinstance(receipt, Mapping):
        raise AtlasWhiteboxRefusal("invalid-receipt", "Receipt must be a mapping")
    if receipt.get("schema") != WB_RECEIPT_SCHEMA:
        raise AtlasWhiteboxRefusal("invalid-schema", repr(receipt.get("schema")))
    expected_sha = _receipt_digest(receipt)
    if receipt.get("wb_receipt_sha256") != expected_sha:
        raise AtlasWhiteboxRefusal("receipt-digest-mismatch", "wb_receipt_sha256 mismatch")
    expected_proj = _decision_projection_digest(receipt)
    if receipt.get("decision_projection_sha256") != expected_proj:
        raise AtlasWhiteboxRefusal("projection-digest-mismatch", "decision_projection_sha256 mismatch")

    raw_v = receipt.get("verdict")
    if not isinstance(raw_v, Mapping):
        raise AtlasWhiteboxRefusal("missing-verdict", "verdict must be a mapping")
    if not is_consistent_verdict_payload(raw_v):
        raise AtlasWhiteboxRefusal("inconsistent-verdict-payload", "verification_kernel consistency failed")
    try:
        reloaded = verify_verdict(raw_v)
    except (Refusal, ValueError, KeyError) as exc:
        raise AtlasWhiteboxRefusal("invalid-verdict", str(exc)) from exc

    if bool(receipt.get("holds")) != bool(reloaded.holds):
        raise AtlasWhiteboxRefusal("holds-mismatch", "Top-level holds disagrees with verdict.holds")
    if _is_vacuous_count_only(reloaded.predicates):
        raise AtlasWhiteboxRefusal("vacuous-predicate", "Vacuous count-only predicate rejected")

    cert_status = str(receipt.get("certificate_status", ""))
    exhaustive = bool(receipt.get("exhaustive"))
    cond_holds = receipt.get("conditional_holds")
    if type(cond_holds) is not bool:
        raise AtlasWhiteboxRefusal("invalid-conditional-holds", "conditional_holds must be bool")
    reasons = receipt.get("incompleteness_reasons")
    if not isinstance(reasons, list):
        raise AtlasWhiteboxRefusal("invalid-reasons", "incompleteness_reasons must be list")
    summary = receipt.get("summary")
    if not isinstance(summary, Mapping):
        raise AtlasWhiteboxRefusal("invalid-summary", "summary must be mapping")

    ta = receipt.get("theorem_applicability")
    _validate_theorem_applicability(
        ta,
        reloaded,
        certificate_status=cert_status,
        conditional_holds=cond_holds,
        incompleteness_reasons=reasons,
        proposition_id=str(receipt.get("proposition_id", "")),
        proposition_statement=str(receipt.get("proposition_statement", "")),
        summary=summary,
    )
    if receipt.get("theorem_fqn") != ta["theorem_fqn"]:
        raise AtlasWhiteboxRefusal("top-fqn-mismatch", "Top-level theorem_fqn != theorem_applicability.theorem_fqn")
    if receipt.get("interpretation_tier") != ta["interpretation_tier"]:
        raise AtlasWhiteboxRefusal("top-tier-mismatch", "Top-level interpretation_tier mismatch")
    if receipt.get("formal_constants") != ta["formal_constants"]:
        raise AtlasWhiteboxRefusal("top-constants-mismatch", "Top-level formal_constants mismatch")

    _verify_bound_soundness(
        reloaded=reloaded,
        summary=summary,
        certificate_status=cert_status,
        exhaustive=exhaustive,
    )
    _verify_evidence_fidelity(
        reloaded=reloaded,
        summary=summary,
        ta=ta,
    )
    return reloaded


def _finalize_status(
    ta: Mapping[str, Any],
    conclusion_ok: bool,
    extra_reasons: Sequence[str] = (),
) -> tuple[str, bool, bool, bool, list[str]]:
    app = str(ta["applicability_status"])
    reasons = list(extra_reasons)
    if app == "unconditionally_applicable":
        if conclusion_ok and not reasons:
            return "exact", True, True, False, []
        if not reasons:
            reasons.append("conclusion_check_failed")
        return "bounded_incomplete", False, False, False, reasons
    if app == "conditionally_applicable":
        for ab in ta["assumed_hypotheses"]:
            reasons.append(f"assumed:{ab}")
        if conclusion_ok:
            return "conditional", False, False, True, reasons
        reasons.append("conclusion_check_failed")
        return "bounded_incomplete", False, False, False, reasons
    for fb in ta["falsified_hypotheses"]:
        reasons.append(f"falsified:{fb}")
    for ub in ta["unresolved_hypotheses"]:
        reasons.append(f"unresolved:{ub}")
    return "bounded_incomplete", False, False, False, reasons


# ---------------------------------------------------------------------------
# 8 Flagship Arena #10-#11 Semantic C14 v3 Certificates + Resumable Audit Cert
# ---------------------------------------------------------------------------


def certify_aggregate_attention_write(
    O: Sequence[Sequence[Any]],
    V: Sequence[Sequence[Any]],
    p: Sequence[Any],
    p_prime: Sequence[Any],
    *,
    assume_injective_O: bool = False,
    evidence_ref_O: str | None = None,
) -> dict[str, Any]:
    """Certify `AggregateAttentionWrite.fixed_value_aggregate_iff`."""
    fqn = THEOREM_FQNS["aggregate_attention_write"]
    aud = audit_aggregate_attention_write(O, V, p, p_prime)

    if assume_injective_O:
        hO = {
            "lean_binder": "hO",
            "statement": "Function.Injective O",
            "executable_check": "caller_assumed_injective_O",
            "satisfied": True,
            "provenance_class": "assumed",
            "evidence_ref": evidence_ref_O or "caller:injective_O_assumed",
        }
    else:
        hO = {
            "lean_binder": "hO",
            "statement": "Function.Injective O",
            "executable_check": "exact_rref_rank(O) == value_dim",
            "satisfied": bool(aud["o_injective"]),
            "provenance_class": "verified",
            "evidence_ref": f"exact_q:rank={aud['o_rank']}/{aud['value_dim']}",
        }

    ta = _build_theorem_applicability(
        fqn,
        [
            hO,
            {
                "lean_binder": "hV",
                "statement": "AffineIndependent R V",
                "executable_check": "exact_rref_rank([V|1]) == num_keys",
                "satisfied": bool(aud["v_affine_independent"]),
                "provenance_class": "verified",
                "evidence_ref": f"exact_q:aff_rank={aud['v_affine_rank']}/{aud['num_keys']}",
            },
            {
                "lean_binder": "hs",
                "statement": "sum_j p_j = 1",
                "executable_check": "sum_q(p) == 1",
                "satisfied": bool(aud["p_simplex"]),
                "provenance_class": "verified",
                "evidence_ref": f"exact_q:sum_p={aud['sum_p_exact']}",
            },
            {
                "lean_binder": "hs'",
                "statement": "sum_j p'_j = 1",
                "executable_check": "sum_q(p') == 1",
                "satisfied": bool(aud["p_prime_simplex"]),
                "provenance_class": "verified",
                "evidence_ref": f"exact_q:sum_p_prime={aud['sum_p_prime_exact']}",
            },
        ],
    )
    cert_status, exhaustive, verdict_ok, cond_holds, reasons = _finalize_status(ta, bool(aud["iff_holds"]))
    premises_ok = ta["applicability_status"] == "unconditionally_applicable"
    emitted = {
        "premises_verified": Fraction(1 if premises_ok else 0),
        "iff_holds": Fraction(1 if aud["iff_holds"] else 0),
        "write_diff_l1": exact_dyadic_fraction(aud["write_diff_l1_exact"]),
        "weight_diff_l1": exact_dyadic_fraction(aud["weight_diff_l1_exact"]),
    }
    verdict = decide(
        "exact-identity",
        fqn,
        emitted,
        [
            ("premises_verified", "premises_verified", "==", Fraction(1)),
            ("exact_iff_holds", "iff_holds", "==", Fraction(1)),
        ],
    )
    return _seal_receipt(
        operation="certify_aggregate_attention_write",
        proposition_id="WB-P01:aggregate-attention-write-identifiability",
        proposition_statement="Fixed-value aggregate write equality O(pV) = O(p'V) iff p = p' under injective O, affinely independent V, and unit-sum weight rows (sum_j p_j = 1).",
        theorem_applicability=ta,
        verdict=verdict,
        certificate_status=cert_status,
        exhaustive=exhaustive,
        conditional_holds=cond_holds,
        incompleteness_reasons=reasons,
        summary=aud,
    )


def certify_swiglu_four_channel_diff(
    Wg: Sequence[Sequence[Any]],
    Wv: Sequence[Sequence[Any]],
    Wd: Sequence[Sequence[Any]],
    dWg: Sequence[Sequence[Any]],
    dWv: Sequence[Sequence[Any]],
    dWd: Sequence[Sequence[Any]],
    x: Sequence[Any],
    *,
    gate_mode: str = "quadratic_silu",
) -> dict[str, Any]:
    """Certify `PostTrainingSwiGLUDiffDecomposition.swiglu_nonlinear_four_channel_diff`."""
    fqn = THEOREM_FQNS["swiglu_four_channel_diff"]
    aud = audit_swiglu_four_channel_diff(Wg, Wv, Wd, dWg, dWv, dWd, x, gate_mode=gate_mode)
    ta = _build_theorem_applicability(
        fqn,
        [
            {
                "lean_binder": "hdim",
                "statement": "Conformable exact-Q SwiGLU matrices and input vector x",
                "executable_check": "exact_q_four_channel_residual_l1 == 0",
                "satisfied": bool(aud["identity_holds"]),
                "provenance_class": "verified",
                "evidence_ref": f"exact_q:residual={aud['residual_l1_exact']}",
            }
        ],
    )
    cert_status, exhaustive, verdict_ok, cond_holds, reasons = _finalize_status(ta, bool(aud["identity_holds"]))
    premises_ok = ta["applicability_status"] == "unconditionally_applicable"
    res_q = exact_dyadic_fraction(aud["residual_l1_exact"])
    verdict = decide(
        "exact-identity",
        fqn,
        {"premises_verified": Fraction(1 if premises_ok else 0), "residual_l1": res_q, "channel_count": Fraction(4)},
        [
            ("premises_verified", "premises_verified", "==", Fraction(1)),
            ("zero_four_channel_residual", "residual_l1", "==", Fraction(0)),
        ],
    )
    return _seal_receipt(
        operation="certify_swiglu_four_channel_diff",
        proposition_id="WB-P02:swiglu-four-channel-diff",
        proposition_statement="Exact 4-channel pointwise nonlinear SwiGLU post-training weight-diff decomposition has residual 0 in Q.",
        theorem_applicability=ta,
        verdict=verdict,
        certificate_status=cert_status,
        exhaustive=exhaustive,
        conditional_holds=cond_holds,
        incompleteness_reasons=reasons,
        summary=aud,
    )


def certify_swiglu_cubic_gauge_invariance(
    U: Sequence[Sequence[Any]],
    V: Sequence[Sequence[Any]],
    W: Sequence[Sequence[Any]],
    alpha: Sequence[Any],
    x: Sequence[Any],
) -> dict[str, Any]:
    """Certify `SwiGLUCubicTensorIdentifiability.swigluCubicForm_gauge_invariant`."""
    fqn = THEOREM_FQNS["swiglu_cubic_gauge_invariance"]
    aud = audit_swiglu_cubic_gauge_invariance(U, V, W, alpha, x)
    ta = _build_theorem_applicability(
        fqn,
        [
            {
                "lean_binder": "hα",
                "statement": "forall j, alpha_j != 0",
                "executable_check": "all(alpha_j != 0)",
                "satisfied": bool(aud["all_alpha_nonzero"]),
                "provenance_class": "verified",
                "evidence_ref": f"exact_q:all_nonzero={aud['all_alpha_nonzero']}",
            }
        ],
    )
    cert_status, exhaustive, verdict_ok, cond_holds, reasons = _finalize_status(ta, bool(aud["invariance_holds"]))
    premises_ok = ta["applicability_status"] == "unconditionally_applicable"
    if aud["residual_exact"] is None:
        emitted_cg = {
            "measurement_available": Fraction(0),
            "premises_verified": Fraction(1 if premises_ok else 0),
            "cubic_degree": Fraction(3),
        }
        preds_cg = [
            ("premises_verified", "premises_verified", "==", Fraction(1)),
            ("cubic_gauge_measurement_available", "measurement_available", "==", Fraction(1)),
        ]
    else:
        res_q = exact_dyadic_fraction(aud["residual_exact"])
        emitted_cg = {
            "measurement_available": Fraction(1),
            "premises_verified": Fraction(1 if premises_ok else 0),
            "cubic_gauge_residual": res_q,
            "cubic_degree": Fraction(3),
        }
        preds_cg = [
            ("premises_verified", "premises_verified", "==", Fraction(1)),
            ("zero_cubic_gauge_residual", "cubic_gauge_residual", "==", Fraction(0)),
        ]
    verdict = decide(
        "exact-identity",
        fqn,
        emitted_cg,
        preds_cg,
    )
    return _seal_receipt(
        operation="certify_swiglu_cubic_gauge_invariance",
        proposition_id="WB-P03:swiglu-cubic-gauge-invariance",
        proposition_statement="SwiGLU cubic form is invariant under nonzero diagonal rescaling (alpha_j u_j, alpha_j^-1 v_j, w_j).",
        theorem_applicability=ta,
        verdict=verdict,
        certificate_status=cert_status,
        exhaustive=exhaustive,
        conditional_holds=cond_holds,
        incompleteness_reasons=reasons,
        summary=aud,
    )


def certify_swiglu_subspace_firewall(
    P: Sequence[Sequence[Any]],
    s: Sequence[Any],
    Wg: Sequence[Sequence[Any]],
    Wv: Sequence[Sequence[Any]],
    Wd: Sequence[Sequence[Any]],
    x: Sequence[Any],
    *,
    gate_mode: str = "quadratic_silu",
) -> dict[str, Any]:
    """Certify `NonlinearSwiGLULEACESubspaceFirewall.swiglu_projector_complete_nonlinear_invariance`."""
    fqn = THEOREM_FQNS["swiglu_subspace_firewall"]
    aud = audit_swiglu_subspace_firewall(P, s, Wg, Wv, Wd, x, gate_mode=gate_mode)
    ta = _build_theorem_applicability(
        fqn,
        [
            {
                "lean_binder": "hs",
                "statement": "P.mulVec s = 0",
                "executable_check": "l1_q(P @ s) == 0",
                "satisfied": bool(aud["in_nullspace"]),
                "provenance_class": "verified",
                "evidence_ref": f"exact_q:Ps_l1={aud['nullspace_residual_l1_exact']}",
            }
        ],
    )
    cert_status, exhaustive, verdict_ok, cond_holds, reasons = _finalize_status(ta, bool(aud["invariance_holds"]))
    premises_ok = ta["applicability_status"] == "unconditionally_applicable"
    null_res = exact_dyadic_fraction(aud["nullspace_residual_l1_exact"])
    out_res = exact_dyadic_fraction(aud["output_residual_l1_exact"])
    verdict = decide(
        "exact-identity",
        fqn,
        {
            "premises_verified": Fraction(1 if premises_ok else 0),
            "nullspace_residual_l1": null_res,
            "firewall_output_residual_l1": out_res,
        },
        [
            ("nullspace_premise_verified", "premises_verified", "==", Fraction(1)),
            ("zero_firewall_output_residual", "firewall_output_residual_l1", "==", Fraction(0)),
        ],
    )
    return _seal_receipt(
        operation="certify_swiglu_subspace_firewall",
        proposition_id="WB-P04:swiglu-subspace-firewall",
        proposition_statement="SwiGLU block preceded by projector P is completely nonlinearly invariant under perturbations s with P s = 0.",
        theorem_applicability=ta,
        verdict=verdict,
        certificate_status=cert_status,
        exhaustive=exhaustive,
        conditional_holds=cond_holds,
        incompleteness_reasons=reasons,
        summary=aud,
    )


def certify_swiglu_zero_ghost_merge(
    Wg: Sequence[Sequence[Any]],
    Wv: Sequence[Sequence[Any]],
    Wd: Sequence[Sequence[Any]],
    S_kept: Sequence[int],
    S1: Sequence[int],
    S2: Sequence[int],
    x: Sequence[Any],
    *,
    gate_mode: str = "quadratic_silu",
) -> dict[str, Any]:
    """Certify `ZeroInterferenceSwiGLUMerging.prune_and_graft_swiglu_zero_ghost`."""
    fqn = THEOREM_FQNS["swiglu_zero_ghost_merge"]
    aud = audit_swiglu_zero_ghost_merge(Wg, Wv, Wd, S_kept, S1, S2, x, gate_mode=gate_mode)
    ta = _build_theorem_applicability(
        fqn,
        [
            {
                "lean_binder": "hcov",
                "statement": "S_kept U S1 U S2 = Finset.univ",
                "executable_check": "set_union == range(hidden_dim)",
                "satisfied": bool(aud["covers_universe"]),
                "provenance_class": "verified",
                "evidence_ref": f"exact_set:covers={aud['covers_universe']}",
            },
            {
                "lean_binder": "h01",
                "statement": "Disjoint S_kept S1",
                "executable_check": "S_kept & S1 == empty",
                "satisfied": bool(aud["disjoint_01"]),
                "provenance_class": "verified",
                "evidence_ref": f"exact_set:disjoint_01={aud['disjoint_01']}",
            },
            {
                "lean_binder": "h02",
                "statement": "Disjoint S_kept S2",
                "executable_check": "S_kept & S2 == empty",
                "satisfied": bool(aud["disjoint_02"]),
                "provenance_class": "verified",
                "evidence_ref": f"exact_set:disjoint_02={aud['disjoint_02']}",
            },
            {
                "lean_binder": "h12",
                "statement": "Disjoint S1 S2",
                "executable_check": "S1 & S2 == empty",
                "satisfied": bool(aud["disjoint_12"]),
                "provenance_class": "verified",
                "evidence_ref": f"exact_set:disjoint_12={aud['disjoint_12']}",
            },
        ],
    )
    cert_status, exhaustive, verdict_ok, cond_holds, reasons = _finalize_status(ta, bool(aud["zero_ghost_holds"]))
    premises_ok = ta["applicability_status"] == "unconditionally_applicable"
    ghost_q = exact_dyadic_fraction(aud["ghost_cross_term_l1_exact"])
    verdict = decide(
        "exact-identity",
        fqn,
        {
            "premises_verified": Fraction(1 if premises_ok else 0),
            "ghost_cross_term_l1": ghost_q,
        },
        [
            ("partition_premises_verified", "premises_verified", "==", Fraction(1)),
            ("zero_ghost_cross_term", "ghost_cross_term_l1", "==", Fraction(0)),
        ],
    )
    return _seal_receipt(
        operation="certify_swiglu_zero_ghost_merge",
        proposition_id="WB-P05:swiglu-zero-ghost-merge",
        proposition_statement="Prune-and-graft SwiGLU merging over a disjoint covering neuron partition (S_kept, S1, S2) yields 0 ghost cross-terms.",
        theorem_applicability=ta,
        verdict=verdict,
        certificate_status=cert_status,
        exhaustive=exhaustive,
        conditional_holds=cond_holds,
        incompleteness_reasons=reasons,
        summary=aud,
    )


def certify_swiglu_bilinear_ghost_cross_terms(
    u1: Sequence[Any],
    v1: Sequence[Any],
    u2: Sequence[Any],
    v2: Sequence[Any],
    x: Sequence[Any],
) -> dict[str, Any]:
    """Certify `ZeroInterferenceSwiGLUMerging.linear_merge_bilinear_ghost_cross_terms`."""
    fqn = THEOREM_FQNS["swiglu_bilinear_ghost"]
    aud = audit_swiglu_bilinear_ghost_cross_terms(u1, v1, u2, v2, x)
    ta = _build_theorem_applicability(
        fqn,
        [
            {
                "lean_binder": "hdim",
                "statement": "Conformable vectors u1, v1, u2, v2, x in Q^d",
                "executable_check": "bilinear_ghost_residual == 0",
                "satisfied": bool(aud["identity_holds"]),
                "provenance_class": "verified",
                "evidence_ref": f"exact_q:residual={aud['residual_exact']}",
            }
        ],
    )
    cert_status, exhaustive, verdict_ok, cond_holds, reasons = _finalize_status(ta, bool(aud["identity_holds"]))
    premises_ok = ta["applicability_status"] == "unconditionally_applicable"
    res_q = exact_dyadic_fraction(aud["residual_exact"])
    verdict = decide(
        "exact-identity",
        fqn,
        {"premises_verified": Fraction(1 if premises_ok else 0), "bilinear_residual": res_q, "cross_term_count": Fraction(2)},
        [
            ("premises_verified", "premises_verified", "==", Fraction(1)),
            ("zero_bilinear_residual", "bilinear_residual", "==", Fraction(0)),
        ],
    )
    return _seal_receipt(
        operation="certify_swiglu_bilinear_ghost_cross_terms",
        proposition_id="WB-P06:swiglu-bilinear-ghost-cross-terms",
        proposition_statement="Exact algebraic identity: linear merging of two bilinear neurons generates exactly 2 ghost cross-terms.",
        theorem_applicability=ta,
        verdict=verdict,
        certificate_status=cert_status,
        exhaustive=exhaustive,
        conditional_holds=cond_holds,
        incompleteness_reasons=reasons,
        summary=aud,
    )


def certify_normalized_readout_flip_radius(
    deltas: Sequence[Any],
    margin: Any | None = None,
    *,
    weights: Sequence[Any] | None = None,
    D: Any = Fraction(1),
    eps: Any = Fraction(1, 100000),
    c_t: Any = Fraction(0),
    c_j: Any = Fraction(0),
    unresolved_margin: bool = False,
) -> dict[str, Any]:
    """Certify `NormalizedReadoutFlipRadius.equal_bias_normalized_readout_sharp_flip_iff_any_radius`."""
    fqn = THEOREM_FQNS["normalized_readout_flip_radius"]
    aud = audit_normalized_readout_flip_radius(deltas, margin, weights=weights, D=D, eps=eps, c_t=c_t, c_j=c_j)

    hm_ok = bool(aud["margin_pos"] and aud["margin_consistent"])
    if unresolved_margin:
        hM = {
            "lean_binder": "hM",
            "statement": "0 < fanMargin S (derived from effective fan contributions)",
            "executable_check": "unresolved_margin_requested",
            "satisfied": False,
            "provenance_class": "unresolved",
            "evidence_ref": "caller:margin_unresolved",
        }
    else:
        hM = {
            "lean_binder": "hM",
            "statement": "0 < fanMargin S (derived from effective fan contributions)",
            "executable_check": "derived_margin_q > 0 and margin_consistent",
            "satisfied": hm_ok,
            "provenance_class": "verified",
            "evidence_ref": f"exact_q:fan_margin={aud['fan_margin_exact']},supplied={aud['supplied_margin_exact']},consistent={aud['margin_consistent']}",
        }

    obls = [
        {"obligation_id": "equal_bias_regime", "satisfied": bool(aud["equal_bias"])},
        {"obligation_id": "positive_radius_and_norm", "satisfied": bool(aud["d_pos"] and aud["eps_pos"] and hm_ok and aud["bound_available"])},
    ]
    ta = _build_theorem_applicability(
        fqn,
        [
            {
                "lean_binder": "hD",
                "statement": "0 < D",
                "executable_check": "D_q > 0",
                "satisfied": bool(aud["d_pos"]),
                "provenance_class": "verified",
                "evidence_ref": f"exact_q:D={aud['D_exact']}",
            },
            {
                "lean_binder": "heps",
                "statement": "0 < eps",
                "executable_check": "eps_q > 0",
                "satisfied": bool(aud["eps_pos"]),
                "provenance_class": "verified",
                "evidence_ref": f"exact_q:eps={aud['eps_exact']}",
            },
            {
                "lean_binder": "hc",
                "statement": "c t = c j",
                "executable_check": "c_t == c_j",
                "satisfied": bool(aud["equal_bias"]),
                "provenance_class": "verified",
                "evidence_ref": f"exact_q:bias_diff={aud['bias_diff_exact']}",
            },
            hM,
        ],
        interpretation_obligations=obls,
    )
    extra_reasons: list[str] = []
    if not aud["margin_consistent"]:
        extra_reasons.append("falsified_hypothesis:margin_mismatch_with_fan_sum")
    if not aud["bound_available"]:
        extra_reasons.append(f"bound_unavailable:{aud['radius_status']}")
    conclusion_ok = bool(aud["bound_available"])
    cert_status, exhaustive, verdict_ok, cond_holds, reasons = _finalize_status(ta, conclusion_ok, extra_reasons)

    premises_ok = ta["applicability_status"] == "unconditionally_applicable"
    fan_margin_q = exact_dyadic_fraction(aud["fan_margin_exact"])
    gross_mass_q = exact_dyadic_fraction(aud["gross_mass_exact"])
    if aud["bound_available"] and aud["flip_radius_exact"] is not None:
        rad_q = exact_dyadic_fraction(aud["flip_radius_exact"])
        emitted = {
            "premises_verified": Fraction(1 if premises_ok else 0),
            "bound_available": Fraction(1),
            "fan_margin": fan_margin_q,
            "gross_mass": gross_mass_q,
            "upper_bound": rad_q,
        }
        preds = [
            ("premises_verified", "premises_verified", "==", Fraction(1)),
            ("exact_flip_radius_available", "bound_available", "==", Fraction(1)),
        ]
    else:
        emitted = {
            "premises_verified": Fraction(1 if premises_ok else 0),
            "bound_available": Fraction(0),
            "fan_margin": fan_margin_q,
            "gross_mass": gross_mass_q,
        }
        preds = [
            ("premises_verified", "premises_verified", "==", Fraction(1)),
            ("exact_flip_radius_available", "bound_available", "==", Fraction(1)),
        ]

    verdict = decide(
        "exact-identity",
        fqn,
        emitted,
        preds,
    )
    return _seal_receipt(
        operation="certify_normalized_readout_flip_radius",
        proposition_id="WB-P07:normalized-readout-flip-radius",
        proposition_statement="Sharp L_inf normalized readout flip radius equals M / G in (0, 1] derived from the same effective fan contributions under D>0, eps>0, c_t=c_j, M>0.",
        theorem_applicability=ta,
        verdict=verdict,
        certificate_status=cert_status,
        exhaustive=exhaustive,
        conditional_holds=cond_holds,
        incompleteness_reasons=reasons,
        summary=aud,
    )


def certify_rdt_pullback_comp(
    f_map: Mapping[Any, Any] | Callable[[Any], Any],
    g_map: Mapping[Any, Any] | Callable[[Any], Any],
    dec_map: Mapping[Any, Any] | Callable[[Any], Any],
    domain: Sequence[Any],
    *,
    composed_override: Mapping[Any, Any] | Callable[[Any], Any] | None = None,
) -> dict[str, Any]:
    """Certify `CompositionalRDTAlgebra.pullbackDecision_comp` via two independent routes."""
    fqn = THEOREM_FQNS["rdt_pullback_comp"]
    aud = audit_rdt_pullback_comp(f_map, g_map, dec_map, domain, composed_override=composed_override)
    ta = _build_theorem_applicability(
        fqn,
        [
            {
                "lean_binder": "hcomp",
                "statement": "pullbackDecision (g o f) dec = pullbackDecision f (pullbackDecision g dec) and cell partitions agree",
                "executable_check": "pointwise_mismatches == 0 and cell_mismatches == 0 over domain",
                "satisfied": bool(aud["pullback_comp_holds"]),
                "provenance_class": "verified",
                "evidence_ref": f"exact_domain:checked={aud['domain_checked']},pw={aud['pointwise_mismatches']},cells={aud['cell_mismatches']}",
            }
        ],
    )
    cert_status, exhaustive, verdict_ok, cond_holds, reasons = _finalize_status(ta, bool(aud["pullback_comp_holds"]))
    premises_ok = ta["applicability_status"] == "unconditionally_applicable"
    verdict = decide(
        "exact-identity",
        fqn,
        {
            "premises_verified": Fraction(1 if premises_ok else 0),
            "mismatches": Fraction(int(aud["mismatches"])),
            "pointwise_mismatches": Fraction(int(aud["pointwise_mismatches"])),
            "cell_mismatches": Fraction(int(aud["cell_mismatches"])),
            "composition_stages": Fraction(2),
        },
        [
            ("premises_verified", "premises_verified", "==", Fraction(1)),
            ("zero_pullback_mismatches", "mismatches", "==", Fraction(0)),
        ],
    )
    return _seal_receipt(
        operation="certify_rdt_pullback_comp",
        proposition_id="WB-P08:rdt-pullback-composition",
        proposition_statement="Compositional RDT decision pullback and cell partitions commute strictly across two-stage maps (g o f).",
        theorem_applicability=ta,
        verdict=verdict,
        certificate_status=cert_status,
        exhaustive=exhaustive,
        conditional_holds=cond_holds,
        incompleteness_reasons=reasons,
        summary=aud,
    )


def certify_whitebox_fan_stream_resumable(
    stream: Sequence[Any],
    *,
    margin: Any | None = None,
    D: Any = Fraction(1),
    eps: Any = Fraction(1, 100000),
    c_t: Any = Fraction(0),
    c_j: Any = Fraction(0),
    checkpoint: Mapping[str, Any] | None = None,
    resume: Mapping[str, Any] | None = None,
    max_chunks: int | None = None,
    stop_after: int | None = None,
    model_digest: str | None = None,
) -> dict[str, Any]:
    """Certify resumable white-box fan stream sensitivity & sharp flip radius bound."""
    fqn = THEOREM_FQNS["normalized_readout_flip_radius"]
    res = audit_whitebox_fan_stream_resumable(
        stream,
        margin=margin,
        D=D,
        eps=eps,
        c_t=c_t,
        c_j=c_j,
        checkpoint=checkpoint,
        resume=resume,
        max_chunks=max_chunks,
        stop_after=stop_after,
        model_digest=model_digest,
    )
    hm_ok = bool(res["margin_pos"] and res["margin_consistent"])
    obls = [
        {"obligation_id": "equal_bias_regime", "satisfied": bool(res["equal_bias"])},
        {"obligation_id": "positive_radius_and_norm", "satisfied": bool(res["d_pos"] and res["eps_pos"] and hm_ok and res["bound_available"])},
    ]
    ta = _build_theorem_applicability(
        fqn,
        [
            {
                "lean_binder": "hD",
                "statement": "0 < D",
                "executable_check": "D_q > 0",
                "satisfied": bool(res["d_pos"]),
                "provenance_class": "verified",
                "evidence_ref": f"exact_q:D={res['D_exact']}",
            },
            {
                "lean_binder": "heps",
                "statement": "0 < eps",
                "executable_check": "eps_q > 0",
                "satisfied": bool(res["eps_pos"]),
                "provenance_class": "verified",
                "evidence_ref": f"exact_q:eps={res['eps_exact']}",
            },
            {
                "lean_binder": "hc",
                "statement": "c t = c j",
                "executable_check": "c_t == c_j",
                "satisfied": bool(res["equal_bias"]),
                "provenance_class": "verified",
                "evidence_ref": f"exact_q:bias_diff={res['bias_diff_exact']}",
            },
            {
                "lean_binder": "hM",
                "statement": "0 < fanMargin S (derived from effective fan contributions)",
                "executable_check": "derived_margin_q > 0 and margin_consistent",
                "satisfied": hm_ok,
                "provenance_class": "verified",
                "evidence_ref": f"exact_q:fan_margin={res['fan_margin_exact']},supplied={res['supplied_margin_exact']},consistent={res['margin_consistent']}",
            },
        ],
        interpretation_obligations=obls,
    )
    extra_reasons: list[str] = []
    if not res["completed"]:
        extra_reasons.append("stream_incomplete_paused")
    if not res["margin_consistent"]:
        extra_reasons.append("falsified_hypothesis:margin_mismatch_with_fan_sum")
    if not res["bound_available"]:
        extra_reasons.append(f"bound_unavailable:{res['radius_status']}")
    conclusion_ok = bool(res["completed"] and res["bound_available"])
    cert_status, exhaustive, verdict_ok, cond_holds, reasons = _finalize_status(ta, conclusion_ok, extra_reasons)

    premises_ok = ta["applicability_status"] == "unconditionally_applicable"
    fan_margin_q = exact_dyadic_fraction(res["fan_margin_exact"])
    gross_mass_q = exact_dyadic_fraction(res["gross_mass_exact"])
    if res["bound_available"] and res["flip_radius_exact"] is not None:
        rad_q = exact_dyadic_fraction(res["flip_radius_exact"])
        emitted = {
            "premises_verified": Fraction(1 if premises_ok else 0),
            "stream_completed": Fraction(1 if res["completed"] else 0),
            "bound_available": Fraction(1),
            "fan_margin": fan_margin_q,
            "gross_mass": gross_mass_q,
            "upper_bound": rad_q,
        }
        preds = [
            ("premises_verified", "premises_verified", "==", Fraction(1)),
            ("stream_completed", "stream_completed", "==", Fraction(1)),
            ("resumable_stream_radius_available", "bound_available", "==", Fraction(1)),
        ]
    else:
        emitted = {
            "premises_verified": Fraction(1 if premises_ok else 0),
            "stream_completed": Fraction(1 if res["completed"] else 0),
            "bound_available": Fraction(0),
            "fan_margin": fan_margin_q,
            "gross_mass": gross_mass_q,
        }
        preds = [
            ("premises_verified", "premises_verified", "==", Fraction(1)),
            ("stream_completed", "stream_completed", "==", Fraction(1)),
            ("resumable_stream_radius_available", "bound_available", "==", Fraction(1)),
        ]

    verdict = decide(
        "exact-identity",
        fqn,
        emitted,
        preds,
    )
    return _seal_receipt(
        operation="certify_whitebox_fan_stream_resumable",
        proposition_id="WB-P09:resumable-fan-stream-radius",
        proposition_statement="Exact dyadic Fraction resumable white-box fan stream yields bit-identical sharp flip radius bound M / G in (0, 1] across arbitrary chunk splits.",
        theorem_applicability=ta,
        verdict=verdict,
        certificate_status=cert_status,
        exhaustive=exhaustive,
        conditional_holds=cond_holds,
        incompleteness_reasons=reasons,
        summary=res,
    )


def run_all_certificates() -> dict[str, dict[str, Any]]:
    """Run canonical self-contained fixtures across all 8 flagship Arena #10-#11 theorems + resumable stream.

    Returns a flat mapping `{cert_key: receipt_dict}` where every receipt passes `verify_wb_receipt_integrity`.
    """
    r1 = certify_aggregate_attention_write(
        O=[[1, 0], [0, 1]],
        V=[[1, 0], [0, 1]],
        p=[Fraction(1, 3), Fraction(2, 3)],
        p_prime=[Fraction(1, 3), Fraction(2, 3)],
    )
    r2 = certify_swiglu_four_channel_diff(
        Wg=[[1, 2], [0, 1]],
        Wv=[[2, -1], [1, 1]],
        Wd=[[1, 1], [-1, 2]],
        dWg=[[Fraction(1, 4), 0], [0, Fraction(1, 2)]],
        dWv=[[0, Fraction(1, 2)], [Fraction(-1, 4), 0]],
        dWd=[[Fraction(1, 2), 0], [0, Fraction(-1, 4)]],
        x=[Fraction(3, 2), Fraction(-1, 2)],
    )
    r3 = certify_swiglu_cubic_gauge_invariance(
        U=[[1, 2], [-1, 3]],
        V=[[2, -1], [1, 1]],
        W=[[1, 1], [2, -1]],
        alpha=[Fraction(3, 2), Fraction(-2, 5)],
        x=[Fraction(1, 2), Fraction(3, 4)],
    )
    r4 = certify_swiglu_subspace_firewall(
        P=[[1, 0], [0, 0]],
        s=[0, Fraction(7, 3)],
        Wg=[[2, 1], [-1, 3]],
        Wv=[[1, -2], [3, 1]],
        Wd=[[1, 1], [0, 2]],
        x=[Fraction(5, 4), Fraction(-2, 3)],
    )
    r5 = certify_swiglu_zero_ghost_merge(
        Wg=[[1, 0], [0, 1], [1, 1]],
        Wv=[[2, 1], [-1, 2], [1, -1]],
        Wd=[[1, 0, 1], [0, 1, -1]],
        S_kept=[0],
        S1=[1],
        S2=[2],
        x=[Fraction(1, 2), Fraction(3, 2)],
    )
    r6 = certify_swiglu_bilinear_ghost_cross_terms(
        u1=[1, 2],
        v1=[3, -1],
        u2=[-2, 1],
        v2=[1, 4],
        x=[Fraction(1, 2), Fraction(-3, 4)],
    )
    r7 = certify_normalized_readout_flip_radius(
        deltas=[Fraction(3, 2), Fraction(-1, 4), Fraction(1, 4)],
        D=Fraction(4),
        eps=Fraction(1, 100000),
        c_t=Fraction(1, 10),
        c_j=Fraction(1, 10),
    )
    r8 = certify_rdt_pullback_comp(
        f_map={0: 1, 1: 2, 2: 0},
        g_map={0: "a", 1: "b", 2: "a"},
        dec_map={"a": True, "b": False},
        domain=[0, 1, 2],
    )
    md = wb_model_digest({"w_out": [[1.0, -0.5], [0.25, 0.75]]})
    r9 = certify_whitebox_fan_stream_resumable(
        stream=[[(2, Fraction(1, 2))], [(-1, Fraction(1, 4))]],
        model_digest=md,
    )
    receipts: dict[str, dict[str, Any]] = {
        "aggregate_attention_write": r1,
        "swiglu_four_channel_diff": r2,
        "swiglu_cubic_gauge_invariance": r3,
        "swiglu_subspace_firewall": r4,
        "swiglu_zero_ghost_merge": r5,
        "swiglu_bilinear_ghost": r6,
        "normalized_readout_flip_radius": r7,
        "rdt_pullback_comp": r8,
        "resumable_fan_stream": r9,
    }
    for rec in receipts.values():
        verify_wb_receipt_integrity(rec)
    return receipts
