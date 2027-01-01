"""Exact dyadic `Fraction` & IEEE-754 word-bound resumable white-box fan stream auditor.

Enforces Standing Requirements #1 (Resumption Equivalence) and #2 (Bound Soundness):
  - Exact dyadic `Fraction(*float.as_integer_ratio())` accumulation with ZERO float drift
    across normal values, subnormals (`2^-1074`, `2^-600`), catastrophic cancellation (`2^54`),
    and extreme magnitudes (`1e308`), with ZERO `.limit_denominator(...)` calls.
  - Strict non-finite (`NaN`, `±Inf`) and boolean refusal (`ValueError`).
  - Cryptographic `wb_model_digest` over exact IEEE-754 `binary64` big-endian bit patterns.
  - Pause/resume checkpoint serialization (`wb-resumable-v1`) with prefix-tamper detection
    and bit-identical final state, exact flip radius, and `result_sha256` across any split.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
import struct
from typing import Any, Mapping, Sequence

import numpy as np

RESUMABLE_CHECKPOINT_SCHEMA = "wb-resumable-v1"


def exact_dyadic_fraction(value: Any) -> Fraction:
    """Convert finite int/float/Fraction/str to exact dyadic `Fraction` (zero `.limit_denominator`)."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        raise ValueError("Boolean scalar rejected in exact dyadic conversion")
    if isinstance(value, (int, np.integer)):
        return Fraction(int(value), 1)
    if isinstance(value, (float, np.floating)):
        fv = float(value)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite scalar rejected: {fv!r}")
        return Fraction(*fv.as_integer_ratio())
    if isinstance(value, str):
        s = value.strip()
        if not s:
            raise ValueError("Empty rational string rejected")
        return Fraction(s)
    raise ValueError(f"Unsupported scalar type for exact conversion: {type(value).__name__}")


def _ieee754_word_hex(value: Any) -> str:
    if isinstance(value, Fraction):
        return f"Q:{value.numerator}/{value.denominator}"
    if isinstance(value, bool):
        raise ValueError("Boolean rejected in IEEE-754 digest")
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(f"Non-finite value rejected in IEEE-754 digest: {fv!r}")
    if fv == 0.0:
        fv = 0.0
    return struct.pack(">d", fv).hex()


def wb_model_digest(weights: Mapping[str, Any]) -> str:
    """Compute deterministic SHA-256 over sorted parameter names, shapes, and exact IEEE-754 words."""
    if not isinstance(weights, Mapping) or not weights:
        raise ValueError("weights must be a non-empty mapping of name -> array/scalar")
    h = hashlib.sha256()
    h.update(b"wb-model-digest/v1\n")
    for name in sorted(weights.keys()):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Weight parameter names must be non-empty strings")
        arr = np.asarray(weights[name])
        if arr.dtype == np.bool_:
            raise ValueError(f"Boolean tensor rejected for weight {name!r}")
        h.update(f"{name}:{tuple(int(d) for d in arr.shape)}:".encode("utf-8"))
        for elem in arr.flat:
            item = elem.item() if hasattr(elem, "item") else elem
            h.update(_ieee754_word_hex(item).encode("ascii"))
            h.update(b",")
        h.update(b"\n")
    return h.hexdigest()


def wb_result_digest(payload: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 over canonical sorted UTF-8 JSON."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _fraction_to_pair(val: Fraction) -> list[str]:
    return [str(val.numerator), str(val.denominator)]


def _pair_to_fraction(pair: Any, field_name: str) -> Fraction:
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        raise ValueError(f"Corrupt checkpoint field {field_name!r}: expected [num, den]")
    num = int(pair[0])
    den = int(pair[1])
    if den <= 0:
        raise ValueError(f"Corrupt checkpoint denominator in {field_name!r}: {den}")
    return Fraction(num, den)


def _checkpoint_core_digest(core: Mapping[str, Any]) -> str:
    raw = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _normalize_stream_steps(stream: Sequence[Any]) -> list[list[tuple[Fraction, Fraction]]]:
    """Accept flat scalar sequences, dict records, or nested chunk lists uniformly; reject malformed shapes."""
    if isinstance(stream, np.ndarray):
        if stream.dtype == np.bool_:
            raise ValueError("Boolean numpy array rejected in fan stream")
        if stream.ndim not in (1, 2):
            raise ValueError(f"Fan stream numpy array must be 1D or 2D, got ndim={stream.ndim} shape={stream.shape}")
        if stream.size == 0:
            raise ValueError("Fan stream must be non-empty")
        stream = stream.tolist()
    if not isinstance(stream, Sequence) or isinstance(stream, (str, bytes, bytearray)):
        raise ValueError("stream must be a non-empty sequence of records or chunks")
    if len(stream) == 0:
        raise ValueError("Fan stream must be non-empty")
    steps: list[list[tuple[Fraction, Fraction]]] = []
    for item in stream:
        if isinstance(item, np.ndarray):
            if item.dtype == np.bool_ or item.ndim != 1:
                raise ValueError(f"Chunk numpy array must be non-boolean 1D, got ndim={item.ndim} dtype={item.dtype}")
            item = item.tolist()
        if isinstance(item, Mapping):
            if "delta" not in item:
                raise ValueError("Dict stream record must contain 'delta'")
            d_q = exact_dyadic_fraction(item["delta"])
            w_q = exact_dyadic_fraction(item.get("weight", Fraction(1)))
            steps.append([(d_q, w_q)])
        elif isinstance(item, (list, tuple)):
            if len(item) == 0:
                raise ValueError("Empty chunk rejected in fan stream")
            if (
                isinstance(item, tuple)
                and len(item) == 2
                and not isinstance(item[0], (list, tuple, Mapping, np.ndarray))
                and not isinstance(item[1], (list, tuple, Mapping, np.ndarray))
            ):
                steps.append([(exact_dyadic_fraction(item[0]), exact_dyadic_fraction(item[1]))])
            else:
                chunk_pairs: list[tuple[Fraction, Fraction]] = []
                for rec in item:
                    if isinstance(rec, Mapping):
                        if "delta" not in rec:
                            raise ValueError("Dict chunk record must contain 'delta'")
                        chunk_pairs.append((exact_dyadic_fraction(rec["delta"]), exact_dyadic_fraction(rec.get("weight", Fraction(1)))))
                    elif isinstance(rec, (list, tuple)):
                        if len(rec) != 2:
                            raise ValueError(f"Weighted record must be a 2-tuple (delta, weight), got length {len(rec)}")
                        chunk_pairs.append((exact_dyadic_fraction(rec[0]), exact_dyadic_fraction(rec[1])))
                    else:
                        chunk_pairs.append((exact_dyadic_fraction(rec), Fraction(1)))
                steps.append(chunk_pairs)
        else:
            steps.append([(exact_dyadic_fraction(item), Fraction(1))])
    return steps


def _advance_chain(chain: str, pairs: Sequence[tuple[Fraction, Fraction]]) -> str:
    cur = chain
    for d_q, w_q in pairs:
        payload = f"{cur}|{d_q.numerator}/{d_q.denominator}|{w_q.numerator}/{w_q.denominator}".encode("ascii")
        cur = hashlib.sha256(payload).hexdigest()
    return cur


def audit_whitebox_fan_stream_resumable(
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
    """Stream exact-Q white-box fan contributions with pause/resume parity & prefix-tamper detection.

    Derives BOTH projected fan margin `M = sum(w_k * delta_k)` and gross mass
    `G = sum(|w_k * delta_k|)` from the exact same effective contributions `w_k * delta_k`.
    If `margin` is supplied, it is enforced strictly as an exact consistency check against
    `derived_margin_q`; mismatches or violated theorem premises (`D <= 0`, `eps <= 0`,
    `c_t != c_j`, `M <= 0`, paused stream) fail closed by withholding the radius
    (`bound_available = False`, `flip_radius_exact = None`, `upper_bound = None`).
    """
    D_q = exact_dyadic_fraction(D)
    eps_q = exact_dyadic_fraction(eps)
    ct_q = exact_dyadic_fraction(c_t)
    cj_q = exact_dyadic_fraction(c_j)
    supplied_margin_q: Fraction | None = None if margin is None else exact_dyadic_fraction(margin)
    supplied_margin_pair = None if supplied_margin_q is None else _fraction_to_pair(supplied_margin_q)

    eff_ckpt = resume if resume is not None else checkpoint
    eff_limit = stop_after if stop_after is not None else max_chunks
    if eff_limit is not None and (isinstance(eff_limit, bool) or not isinstance(eff_limit, int) or eff_limit < 0):
        raise ValueError(f"stop_after/max_chunks must be non-negative int or None, got {eff_limit!r}")

    steps = _normalize_stream_steps(stream)
    total_steps = len(steps)
    init_chain = hashlib.sha256(b"wb-fan-stream-init/v1").hexdigest()

    if eff_ckpt is not None:
        if not isinstance(eff_ckpt, Mapping):
            raise ValueError("checkpoint/resume must be a mapping")
        if eff_ckpt.get("schema") != RESUMABLE_CHECKPOINT_SCHEMA:
            raise ValueError(f"Unsupported checkpoint schema: {eff_ckpt.get('schema')!r}")
        core = {k: v for k, v in eff_ckpt.items() if k != "checkpoint_sha256"}
        expected_sha = _checkpoint_core_digest(core)
        if eff_ckpt.get("checkpoint_sha256") != expected_sha:
            raise ValueError("Checkpoint SHA-256 verification failed (tampered checkpoint)")
        if model_digest is not None and eff_ckpt.get("model_digest") != model_digest:
            raise ValueError("Checkpoint model_digest mismatch")
        if eff_ckpt.get("supplied_margin_pair") != supplied_margin_pair:
            raise ValueError("Checkpoint supplied_margin mismatch")
        if eff_ckpt.get("D_pair") != _fraction_to_pair(D_q):
            raise ValueError("Checkpoint D mismatch")
        if eff_ckpt.get("eps_pair") != _fraction_to_pair(eps_q):
            raise ValueError("Checkpoint eps mismatch")
        if eff_ckpt.get("c_t_pair") != _fraction_to_pair(ct_q):
            raise ValueError("Checkpoint c_t mismatch")
        if eff_ckpt.get("c_j_pair") != _fraction_to_pair(cj_q):
            raise ValueError("Checkpoint c_j mismatch")
        next_step = int(eff_ckpt["next_chunk_index"])
        record_count = int(eff_ckpt["record_count"])
        if next_step < 0 or next_step > total_steps:
            raise ValueError(f"Invalid next_chunk_index {next_step} for {total_steps} steps")
        recomputed_prefix = init_chain
        prefix_count = 0
        for idx in range(next_step):
            recomputed_prefix = _advance_chain(recomputed_prefix, steps[idx])
            prefix_count += len(steps[idx])
        if recomputed_prefix != eff_ckpt.get("stream_word_sha256") or prefix_count != record_count:
            raise ValueError("Input stream prefix mutated relative to checkpoint")
        sum_abs_delta = _pair_to_fraction(eff_ckpt["sum_abs_delta_pair"], "sum_abs_delta_pair")
        signed_weighted_sum = _pair_to_fraction(eff_ckpt["signed_weighted_sum_pair"], "signed_weighted_sum_pair")
        sum_sq_delta = _pair_to_fraction(eff_ckpt["sum_sq_delta_pair"], "sum_sq_delta_pair")
        stream_chain = str(eff_ckpt["stream_word_sha256"])
        eff_model_digest = eff_ckpt.get("model_digest")
    else:
        next_step = 0
        record_count = 0
        sum_abs_delta = Fraction(0)
        signed_weighted_sum = Fraction(0)
        sum_sq_delta = Fraction(0)
        stream_chain = init_chain
        eff_model_digest = model_digest

    end_step = total_steps if eff_limit is None else min(total_steps, next_step + eff_limit)

    for idx in range(next_step, end_step):
        pairs = steps[idx]
        for d_q, w_q in pairs:
            contrib_q = w_q * d_q
            sum_abs_delta += abs(contrib_q)
            signed_weighted_sum += contrib_q
            sum_sq_delta += contrib_q * contrib_q
            record_count += 1
        stream_chain = _advance_chain(stream_chain, pairs)

    completed = end_step == total_steps
    derived_margin_q = signed_weighted_sum
    gross_mass_q = sum_abs_delta
    d_pos = D_q > 0
    eps_pos = eps_q > 0
    equal_bias = ct_q == cj_q
    margin_pos = derived_margin_q > 0
    margin_consistent = True if supplied_margin_q is None else (supplied_margin_q == derived_margin_q)

    if not completed:
        bound_available = False
        radius_status = "stream_incomplete_paused"
        flip_radius_str: str | None = None
    elif not margin_consistent:
        bound_available = False
        radius_status = "inconsistent_supplied_margin"
        flip_radius_str = None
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

    ckpt_core: dict[str, Any] = {
        "schema": RESUMABLE_CHECKPOINT_SCHEMA,
        "model_digest": eff_model_digest,
        "D_pair": _fraction_to_pair(D_q),
        "eps_pair": _fraction_to_pair(eps_q),
        "c_t_pair": _fraction_to_pair(ct_q),
        "c_j_pair": _fraction_to_pair(cj_q),
        "supplied_margin_pair": supplied_margin_pair,
        "next_chunk_index": end_step,
        "record_count": record_count,
        "sum_abs_delta_pair": _fraction_to_pair(gross_mass_q),
        "signed_weighted_sum_pair": _fraction_to_pair(derived_margin_q),
        "sum_sq_delta_pair": _fraction_to_pair(sum_sq_delta),
        "stream_word_sha256": stream_chain,
    }
    ckpt_out = dict(ckpt_core)
    ckpt_out["checkpoint_sha256"] = _checkpoint_core_digest(ckpt_core)

    result_core: dict[str, Any] = {
        "completed": completed,
        "chunks_processed": end_step,
        "total_chunks": total_steps,
        "record_count": record_count,
        "model_digest": eff_model_digest,
        "D_exact": str(D_q),
        "eps_exact": str(eps_q),
        "bias_diff_exact": str(ct_q - cj_q),
        "d_pos": d_pos,
        "eps_pos": eps_pos,
        "equal_bias": equal_bias,
        "margin_pos": margin_pos,
        "margin_consistent": margin_consistent,
        "supplied_margin_exact": None if supplied_margin_q is None else str(supplied_margin_q),
        "fan_margin_exact": str(derived_margin_q),
        "margin_exact": str(derived_margin_q),
        "gross_mass_exact": str(gross_mass_q),
        "sum_abs_delta_exact": str(gross_mass_q),
        "signed_weighted_sum_exact": str(derived_margin_q),
        "sum_sq_delta_exact": str(sum_sq_delta),
        "bound_available": bound_available,
        "radius_status": radius_status,
        "flip_radius_exact": flip_radius_str,
        "upper_bound": flip_radius_str,
        "stream_word_sha256": stream_chain,
    }
    out = dict(result_core)
    out["checkpoint"] = ckpt_out
    out["result_sha256"] = wb_result_digest(result_core)
    return out
