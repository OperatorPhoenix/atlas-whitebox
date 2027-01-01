#!/usr/bin/env python3
"""Standalone zero-torch verification demo for `atlas-whitebox` (`v0.1.0`)."""
from __future__ import annotations

from fractions import Fraction
import json
import sys

import atlas_whitebox as wb


def main() -> int:
    receipts = wb.run_all_certificates()
    if len(receipts) != 9 or not all(bool(r["holds"]) for r in receipts.values()):
        raise RuntimeError(f"Expected 9 verified flagship receipts, got {len(receipts)}")

    stream = [2.0 ** -600, 2.0 ** 54, -(2.0 ** 54), 1.0]
    md = wb.wb_model_digest({"W_readout": [[1.0, -0.5], [0.25, 0.75]]})
    whole = wb.audit_whitebox_fan_stream_resumable(stream, model_digest=md)
    part1 = wb.audit_whitebox_fan_stream_resumable(stream, stop_after=2, model_digest=md)
    part2 = wb.audit_whitebox_fan_stream_resumable(
        stream, resume=part1["checkpoint"], model_digest=md
    )
    if whole["result_sha256"] != part2["result_sha256"]:
        raise RuntimeError("Resumption digest mismatch!")

    for forbidden in ("torch", "transformers", "safetensors", "scipy", "sympy"):
        if forbidden in sys.modules:
            raise RuntimeError(f"Unexpected optional dependency loaded in core run: {forbidden}")

    print(
        json.dumps(
            {
                "status": "PASS",
                "version": wb.__version__,
                "receipt_count": len(receipts),
                "resumption_sha256": whole["result_sha256"],
                "subnormal_exact_radius": whole["flip_radius_exact"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
