"""CLI entrypoints for `atlas-whitebox` (`self-check`, `inspect`, `boundary`).

Pure stdlib + `numpy` + `verification-kernel` (`0` optional third-party imports).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from typing import Sequence

from . import __version__
from .certificates import C14_CONTRACT_VERSION, THEOREM_FQNS, WB_BOUNDARIES, get_boundary, run_all_certificates


def _extra_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="atlas-whitebox", description="Exact-read white-box neural verification instrument.")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("self-check", help="Run all 8 flagship Semantic C14 v3 certificates + resumable audit.")
    sub.add_parser("inspect", help="Inspect package version, core deps, optional extras, and flagship Lean FQNs.")
    bp = sub.add_parser("boundary", help="Print formal scope boundaries WB-B01..WB-B04.")
    bp.add_argument("--id", dest="boundary_id", default=None, help="Optional single boundary ID (e.g. WB-B01).")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.command == "self-check":
        receipts = run_all_certificates()
        all_ok = all(bool(r["holds"]) for r in receipts.values())
        compact = {
            "package": "atlas-whitebox",
            "version": __version__,
            "all_verified": all_ok,
            "receipt_count": len(receipts),
            "c14_contract_version": C14_CONTRACT_VERSION,
            "receipts_summary": {
                k: {
                    "theorem_fqn": v["theorem_fqn"],
                    "holds": v["holds"],
                    "certificate_status": v["certificate_status"],
                    "applicability_status": v["theorem_applicability"]["applicability_status"],
                    "interpretation_tier": v["interpretation_tier"],
                    "wb_receipt_sha256": v["wb_receipt_sha256"],
                }
                for k, v in receipts.items()
            },
        }
        print(json.dumps(compact, indent=2, sort_keys=True))
        return 0 if all_ok else 1

    if args.command == "inspect":
        info = {
            "package": "atlas-whitebox",
            "version": __version__,
            "core_dependencies": ["numpy>=1.24", "verification-kernel>=0.1.0,<0.2"],
            "optional_extras_installed": {
                "torch": _extra_available("torch"),
                "transformers": _extra_available("transformers"),
                "safetensors": _extra_available("safetensors"),
                "scipy": _extra_available("scipy"),
                "sympy": _extra_available("sympy"),
            },
            "flagship_theorem_count": len(THEOREM_FQNS),
            "theorem_fqns": THEOREM_FQNS,
            "boundary_ids": [b["id"] for b in WB_BOUNDARIES],
        }
        print(json.dumps(info, indent=2, sort_keys=True))
        return 0

    if args.command == "boundary":
        res = get_boundary(args.boundary_id)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
