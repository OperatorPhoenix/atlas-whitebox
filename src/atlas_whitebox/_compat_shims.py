"""Exact-Q and `verification-kernel` compatibility shims for extracted drawers.

Pure stdlib + `numpy` + `verification-kernel` (`0` optional third-party imports).
"""
from __future__ import annotations

from fractions import Fraction
import math
from typing import Any, Sequence


def exact_fraction(value: Any) -> Fraction:
    """Exact dyadic/rational conversion with zero `.limit_denominator`."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        raise ValueError("Boolean is not a valid exact rational scalar")
    if isinstance(value, int):
        return Fraction(value, 1)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite scalar rejected: {value!r}")
        return Fraction(*value.as_integer_ratio())
    if isinstance(value, str):
        return Fraction(value)
    return Fraction(*float(value).as_integer_ratio())


def exact_rref_rank(matrix: Sequence[Sequence[Any]]) -> int:
    """Exact Gauss-Jordan rank over Q (zero floating-point drift)."""
    rows = [[exact_fraction(v) for v in row] for row in matrix]
    if not rows or not rows[0]:
        return 0
    m = len(rows)
    n = len(rows[0])
    rank = 0
    for col in range(n):
        pivot = None
        for r in range(rank, m):
            if rows[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        pv = rows[rank][col]
        rows[rank] = [v / pv for v in rows[rank]]
        for r in range(m):
            if r != rank and rows[r][col] != 0:
                factor = rows[r][col]
                rows[r] = [rows[r][c] - factor * rows[rank][c] for c in range(n)]
        rank += 1
        if rank == m:
            break
    return rank


def resolve_compat(module_name: str, attr_name: str | None = None) -> tuple[bool, Any]:
    if module_name in ("atlas_whitebox.protocol.manifest", "protocol.manifest"):
        from verification_kernel.protocol import manifest as vk_manifest

        if attr_name is None:
            return True, vk_manifest
        if hasattr(vk_manifest, attr_name):
            return True, getattr(vk_manifest, attr_name)
    if module_name in ("atlas_whitebox.protocol.schema", "protocol.schema"):
        from verification_kernel.protocol import schema as vk_schema

        if attr_name is None:
            return True, vk_schema
        if hasattr(vk_schema, attr_name):
            return True, getattr(vk_schema, attr_name)
    if module_name in ("atlas_whitebox.identity.record", "identity.record"):
        from verification_kernel.identity import record as vk_record

        if attr_name is None:
            return True, vk_record
        if hasattr(vk_record, attr_name):
            return True, getattr(vk_record, attr_name)
    if module_name in ("atlas_whitebox.recovered.certificates", "recovered.certificates", "certificates"):
        from verification_kernel.certificates import core as vk_cert_core

        if attr_name is None:
            return True, vk_cert_core
        if hasattr(vk_cert_core, attr_name):
            return True, getattr(vk_cert_core, attr_name)
    return False, None
