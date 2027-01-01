"""Standalone `-I -P -B -O`-safe unittest suite for `atlas-whitebox` (`v0.1.0`).

Zero bare `assert`s, zero `torch`/`transformers`/`scipy`/`sympy` imports.
Tests all 5 Standing Cross-Library Requirements + Semantic C14 v3 + C15 parity +
subnormal/cancellation/overflow/nonfinite numerical hardening + full submodule sweep.
"""
from __future__ import annotations

import copy
from fractions import Fraction
import importlib
import json
import pkgutil
import sys
import unittest

import atlas_whitebox as wb


class TestAtlasWhiteboxCore(unittest.TestCase):
    def test_01_all_flagship_certificates_verified(self) -> None:
        receipts = wb.run_all_certificates()
        self.assertEqual(len(receipts), 9)
        for key, rec in receipts.items():
            verdict = wb.verify_wb_receipt_integrity(rec)
            self.assertTrue(verdict.holds, f"{key} verdict did not hold")
            self.assertEqual(rec["c14_contract_version"], "semantic_c14_v3")
            self.assertEqual(rec["theorem_applicability"]["applicability_status"], "unconditionally_applicable")
            self.assertFalse(rec["conditional_holds"])

    def test_02_semantic_c14_v3_four_applicability_states(self) -> None:
        r_uncond = wb.certify_aggregate_attention_write(
            O=[[1, 0], [0, 1]],
            V=[[1, 0], [0, 1]],
            p=[Fraction(1, 2), Fraction(1, 2)],
            p_prime=[Fraction(1, 2), Fraction(1, 2)],
        )
        self.assertEqual(r_uncond["theorem_applicability"]["applicability_status"], "unconditionally_applicable")
        self.assertTrue(r_uncond["holds"])
        self.assertFalse(r_uncond["conditional_holds"])
        self.assertEqual(r_uncond["certificate_status"], "exact")
        wb.verify_wb_receipt_integrity(r_uncond)

        r_cond = wb.certify_aggregate_attention_write(
            O=[[1, 0], [0, 1]],
            V=[[1, 0], [0, 1]],
            p=[Fraction(1, 2), Fraction(1, 2)],
            p_prime=[Fraction(1, 2), Fraction(1, 2)],
            assume_injective_O=True,
            evidence_ref_O="caller:unit-test-assumed-hO",
        )
        self.assertEqual(r_cond["theorem_applicability"]["applicability_status"], "conditionally_applicable")
        self.assertFalse(r_cond["holds"])
        self.assertTrue(r_cond["conditional_holds"])
        self.assertEqual(r_cond["certificate_status"], "conditional")
        wb.verify_wb_receipt_integrity(r_cond)

        r_unres = wb.certify_normalized_readout_flip_radius(
            deltas=[1, 2],
            unresolved_margin=True,
        )
        self.assertEqual(r_unres["theorem_applicability"]["applicability_status"], "unresolved")
        self.assertFalse(r_unres["holds"])
        self.assertFalse(r_unres["conditional_holds"])
        self.assertEqual(r_unres["certificate_status"], "bounded_incomplete")
        wb.verify_wb_receipt_integrity(r_unres)

        r_ref = wb.certify_swiglu_cubic_gauge_invariance(
            U=[[1, 2], [3, 4]],
            V=[[1, 0], [0, 1]],
            W=[[1, 1], [1, -1]],
            alpha=[1, 0],
            x=[1, 2],
        )
        self.assertEqual(r_ref["theorem_applicability"]["applicability_status"], "refuted")
        self.assertFalse(r_ref["holds"])
        self.assertFalse(r_ref["conditional_holds"])
        self.assertEqual(r_ref["certificate_status"], "bounded_incomplete")
        wb.verify_wb_receipt_integrity(r_ref)

    def test_03_tampered_receipts_and_overclaim_refused(self) -> None:
        base = wb.certify_swiglu_four_channel_diff(
            Wg=[[1, 0], [0, 1]],
            Wv=[[1, 1], [0, 1]],
            Wd=[[1, 0], [0, 1]],
            dWg=[[1, 0], [0, 0]],
            dWv=[[0, 1], [0, 0]],
            dWd=[[0, 0], [0, 1]],
            x=[1, 2],
        )
        t1 = copy.deepcopy(base)
        t1["formal_constants"]["channel_count"] = "99"
        with self.assertRaises(wb.AtlasWhiteboxRefusal):
            wb.verify_wb_receipt_integrity(t1)

        t2 = copy.deepcopy(base)
        t2["conditional_holds"] = True
        with self.assertRaises(wb.AtlasWhiteboxRefusal):
            wb.verify_wb_receipt_integrity(t2)

        t3 = copy.deepcopy(base)
        t3["proposition_statement"] = "Proves empirical generalization bound for model-wide safety."
        with self.assertRaises(wb.AtlasWhiteboxRefusal):
            wb.verify_wb_receipt_integrity(t3)

    def test_04_flip_radius_binding_and_premise_withholding(self) -> None:
        # 1. Derived margin & gross mass from [2, -1]: M=1, G=3, r*=1/3 in (0, 1]
        r_ok = wb.certify_normalized_readout_flip_radius([2, -1])
        self.assertTrue(r_ok["holds"])
        self.assertEqual(r_ok["summary"]["fan_margin_exact"], "1")
        self.assertEqual(r_ok["summary"]["gross_mass_exact"], "3")
        self.assertEqual(r_ok["summary"]["flip_radius_exact"], "1/3")
        wb.verify_wb_receipt_integrity(r_ok)

        # 2. Inconsistent supplied margin ([2, -1], margin=6) & ([-1], margin=2) refused across direct + streaming
        for deltas, bad_m in (([2, -1], 6), ([-1], 2)):
            a_bad = wb.audit_normalized_readout_flip_radius(deltas, margin=bad_m)
            self.assertFalse(a_bad["bound_available"])
            self.assertIsNone(a_bad["flip_radius_exact"])
            self.assertIsNone(a_bad["upper_bound"])
            self.assertEqual(a_bad["radius_status"], "inconsistent_supplied_margin")

            c_bad = wb.certify_normalized_readout_flip_radius(deltas, margin=bad_m)
            self.assertFalse(c_bad["holds"])
            self.assertEqual(c_bad["theorem_applicability"]["applicability_status"], "refuted")
            self.assertIsNone(c_bad["summary"]["flip_radius_exact"])
            self.assertIn("falsified_hypothesis:margin_mismatch_with_fan_sum", c_bad["incompleteness_reasons"])
            wb.verify_wb_receipt_integrity(c_bad)

            s_bad = wb.certify_whitebox_fan_stream_resumable(deltas, margin=bad_m)
            self.assertFalse(s_bad["holds"])
            self.assertEqual(s_bad["theorem_applicability"]["applicability_status"], "refuted")
            self.assertIsNone(s_bad["summary"]["flip_radius_exact"])
            self.assertIn("falsified_hypothesis:margin_mismatch_with_fan_sum", s_bad["incompleteness_reasons"])
            wb.verify_wb_receipt_integrity(s_bad)

        # 3. Weighted stream [[(2, 1/2)], [(-1, 1/4)]]: M=3/4, G=5/4, r*=3/5, resumed == fresh
        w_stream = [[(2, Fraction(1, 2))], [(-1, Fraction(1, 4))]]
        w_fresh = wb.audit_whitebox_fan_stream_resumable(w_stream)
        w_p1 = wb.audit_whitebox_fan_stream_resumable(w_stream, stop_after=1)
        w_res = wb.audit_whitebox_fan_stream_resumable(w_stream, resume=w_p1["checkpoint"])
        self.assertEqual(json.dumps(w_fresh, sort_keys=True), json.dumps(w_res, sort_keys=True))
        self.assertEqual(w_fresh["fan_margin_exact"], "3/4")
        self.assertEqual(w_fresh["gross_mass_exact"], "5/4")
        self.assertEqual(w_fresh["flip_radius_exact"], "3/5")

        # 4. Premise violations (unequal bias, D<=0, eps<=0, zero derived margin [1, -1]) withhold radius on both routes
        for kw in ({"c_t": 1, "c_j": 0}, {"D": 0}, {"eps": 0}):
            c_pv = wb.certify_normalized_readout_flip_radius([2, -1], **kw)
            self.assertFalse(c_pv["holds"])
            self.assertIsNone(c_pv["summary"]["flip_radius_exact"])
            wb.verify_wb_receipt_integrity(c_pv)
            s_pv = wb.certify_whitebox_fan_stream_resumable([2, -1], **kw)
            self.assertFalse(s_pv["holds"])
            self.assertIsNone(s_pv["summary"]["flip_radius_exact"])
            wb.verify_wb_receipt_integrity(s_pv)

        c_zero = wb.certify_normalized_readout_flip_radius([1, -1])
        self.assertFalse(c_zero["holds"])
        self.assertIsNone(c_zero["summary"]["flip_radius_exact"])
        self.assertNotIn("upper_bound", c_zero["verdict"]["emitted"])
        wb.verify_wb_receipt_integrity(c_zero)

        # 5. Non-commuting RDT stage-order swap must be caught by two-route audit & cert
        dom = [0, 1, 2, 3, 4]
        f_fn = lambda x: (2 * x + 1) % 5  # noqa: E731
        g_fn = lambda y: (y * y) % 5  # noqa: E731
        dec_fn = lambda z: z in (0, 1)  # noqa: E731
        r_good = wb.certify_rdt_pullback_comp(f_fn, g_fn, dec_fn, dom)
        self.assertTrue(r_good["holds"])
        self.assertEqual(r_good["summary"]["mismatches"], 0)
        wb.verify_wb_receipt_integrity(r_good)

        swapped = wb.compose_stage_maps(f_fn, g_fn, dom)
        r_swap = wb.certify_rdt_pullback_comp(f_fn, g_fn, dec_fn, dom, composed_override=swapped)
        self.assertFalse(r_swap["holds"])
        self.assertGreater(r_swap["summary"]["mismatches"], 0)
        self.assertEqual(r_swap["theorem_applicability"]["applicability_status"], "refuted")
        wb.verify_wb_receipt_integrity(r_swap)

    def test_05_resumption_equivalence_and_extreme_numerics(self) -> None:
        stream = [2.0 ** -1074, 2.0 ** -600, 2.0 ** 54, -(2.0 ** 54), 1e308, -1e308]
        md = wb.wb_model_digest({"W": [[1.0, 2.0 ** -600], [1e308, 0.0]]})
        full = wb.audit_whitebox_fan_stream_resumable(stream, model_digest=md)
        s1 = wb.audit_whitebox_fan_stream_resumable(stream, stop_after=2, model_digest=md)
        s2 = wb.audit_whitebox_fan_stream_resumable(stream, resume=s1["checkpoint"], stop_after=2, model_digest=md)
        s3 = wb.audit_whitebox_fan_stream_resumable(stream, resume=s2["checkpoint"], model_digest=md)
        self.assertEqual(json.dumps(full, sort_keys=True), json.dumps(s3, sort_keys=True))
        expected_signed = Fraction(*((2.0 ** -1074).as_integer_ratio())) + Fraction(*((2.0 ** -600).as_integer_ratio()))
        self.assertEqual(full["signed_weighted_sum_exact"], str(expected_signed))

        # Prefix mutation and checkpoint tamper must fail closed
        mut_stream = list(stream)
        mut_stream[0] = 999.0
        with self.assertRaises(ValueError):
            wb.audit_whitebox_fan_stream_resumable(mut_stream, resume=s1["checkpoint"], model_digest=md)
        bad_ck = copy.deepcopy(s1["checkpoint"])
        bad_ck["checkpoint_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            wb.audit_whitebox_fan_stream_resumable(stream, resume=bad_ck, model_digest=md)

        for bad in (float("nan"), float("inf"), float("-inf"), True):
            with self.assertRaises(ValueError):
                wb.audit_whitebox_fan_stream_resumable([bad])
            with self.assertRaises(ValueError):
                wb.wb_model_digest({"bad": [bad]})

    def test_06_c15_head_to_head_parity_across_extremes(self) -> None:
        eps_sub = 2.0 ** -600
        big = 2.0 ** 54
        a_rad = wb.audit_normalized_readout_flip_radius([eps_sub, big])
        c_rad = wb.certify_normalized_readout_flip_radius([eps_sub, big])
        self.assertEqual(a_rad, c_rad["summary"])
        self.assertTrue(c_rad["holds"])

        a_bilin = wb.audit_swiglu_bilinear_ghost_cross_terms([big, eps_sub], [1.0, -1.0], [-big, eps_sub], [1.0, 1.0], [1.0, 1.0])
        c_bilin = wb.certify_swiglu_bilinear_ghost_cross_terms([big, eps_sub], [1.0, -1.0], [-big, eps_sub], [1.0, 1.0], [1.0, 1.0])
        self.assertEqual(a_bilin, c_bilin["summary"])
        self.assertTrue(c_bilin["holds"])

    def test_07_zero_torch_full_submodule_sweep(self) -> None:
        imported = 0
        for modinfo in pkgutil.walk_packages(wb.__path__, wb.__name__ + "."):
            importlib.import_module(modinfo.name)
            imported += 1
        self.assertGreaterEqual(imported, 10)
        for forbidden in ("torch", "transformers", "safetensors", "scipy", "sympy"):
            self.assertNotIn(forbidden, sys.modules, f"Forbidden module {forbidden!r} loaded during zero-torch sweep")

    def test_08_boundaries_and_cli_registry(self) -> None:
        bnds = wb.get_boundary()
        self.assertEqual([b["id"] for b in bnds], ["WB-B01", "WB-B02", "WB-B03", "WB-B04"])
        self.assertEqual(wb.get_boundary("WB-B02")["id"], "WB-B02")
        with self.assertRaises(wb.AtlasWhiteboxRefusal):
            wb.get_boundary("WB-B99")

    def test_09_a1_dimensional_admission_and_counterexamples_a_b(self) -> None:
        import numpy as np

        # Astra Counterexample A: extra gate neuron holding the edit silently dropped by non-strict zip()
        with self.assertRaises(wb.AtlasWhiteboxRefusal):
            wb.certify_swiglu_four_channel_diff(
                Wg=[[1], [99]], Wv=[[1]], Wd=[[1]],
                dWg=[[0], [1]], dWv=[[0]], dWd=[[0]], x=[1],
            )
        # Astra Counterexample B: mismatched Wg vs Wv in subspace firewall
        with self.assertRaises(wb.AtlasWhiteboxRefusal):
            wb.certify_swiglu_subspace_firewall([[1]], [0], [[1], [99]], [[1]], [[1]], [1])

        # Ragged rows, empty inputs, non-square P, broadcasting traps, bool/negative/OOB/duplicate indices
        with self.assertRaises(wb.AtlasWhiteboxRefusal):
            wb.audit_swiglu_four_channel_diff([[1, 2], [3]], [[1, 2], [3, 4]], [[1, 1]], [[0, 0], [0, 0]], [[0, 0], [0, 0]], [[0, 0]], [1, 1])
        with self.assertRaises(wb.AtlasWhiteboxRefusal):
            wb.audit_swiglu_subspace_firewall([[1, 0]], [0, 0], [[1, 0]], [[1, 0]], [[1]], [1, 0])
        with self.assertRaises(wb.AtlasWhiteboxRefusal):
            wb.audit_swiglu_cubic_gauge_invariance(np.ones((1, 3)), np.ones((2, 3)), np.ones((2, 3)), [1, 1], [1, 1, 1])
        with self.assertRaises(wb.AtlasWhiteboxRefusal):
            wb.audit_swiglu_zero_ghost_merge([[1], [2]], [[1], [2]], [[1, 1]], [True], [0], [], [1])
        with self.assertRaises(wb.AtlasWhiteboxRefusal):
            wb.audit_swiglu_zero_ghost_merge([[1], [2]], [[1], [2]], [[1, 1]], [-1], [0], [1], [1])
        with self.assertRaises(wb.AtlasWhiteboxRefusal):
            wb.audit_swiglu_zero_ghost_merge([[1], [2]], [[1], [2]], [[1, 1]], [0, 0], [1], [], [1])
        with self.assertRaises(wb.AtlasWhiteboxRefusal):
            wb.audit_swiglu_zero_ghost_merge([[1], [2]], [[1], [2]], [[1, 1]], [2], [0], [1], [1])
        with self.assertRaises(wb.AtlasWhiteboxRefusal):
            wb.audit_normalized_readout_flip_radius([])
        with self.assertRaises(wb.AtlasWhiteboxRefusal):
            wb.audit_normalized_readout_flip_radius(np.ones((1, 3)))

        # Valid rectangular (d=3, h=2, o=4) and 1x1 degenerate cases MUST NOT be over-rejected!
        r_rect = wb.certify_swiglu_four_channel_diff(
            Wg=[[1, 2, 0], [0, -1, 1]],
            Wv=[[2, 0, 1], [1, 1, -1]],
            Wd=[[1, 0], [0, 1], [1, 1], [1, -1]],
            dWg=[[Fraction(1, 2), 0, 0], [0, 0, Fraction(1, 4)]],
            dWv=[[0, Fraction(1, 2), 0], [0, 0, Fraction(-1, 2)]],
            dWd=[[0, Fraction(1, 2)], [Fraction(-1, 4), 0], [0, 0], [Fraction(1, 4), Fraction(1, 4)]],
            x=[1, 2, -1],
        )
        self.assertTrue(r_rect["holds"])
        wb.verify_wb_receipt_integrity(r_rect)
        r_1x1 = wb.certify_swiglu_subspace_firewall([[0]], [3], [[2]], [[3]], [[5]], [7])
        self.assertTrue(r_1x1["holds"])
        wb.verify_wb_receipt_integrity(r_1x1)

    def test_10_a2_numerical_evidence_fidelity_zero_mutation(self) -> None:
        # 1. Subspace firewall: failed premise + ZERO measured output residual -> emitted MUST be "0", holds=False
        r_fw0 = wb.certify_swiglu_subspace_firewall([[1]], [1], [[1]], [[1]], [[0]], [1])
        self.assertFalse(r_fw0["holds"])
        self.assertEqual(r_fw0["certificate_status"], "bounded_incomplete")
        self.assertEqual(r_fw0["summary"]["output_residual_l1_exact"], "0")
        self.assertEqual(r_fw0["verdict"]["emitted"]["firewall_output_residual_l1"], "0")
        self.assertEqual(r_fw0["verdict"]["emitted"]["premises_verified"], "0")
        wb.verify_wb_receipt_integrity(r_fw0)

        # 2. Subspace firewall: failed premise + nonzero residual 13/4 -> emitted MUST equal "13/4" (NEVER 17/4!)
        r_fw_nz = wb.certify_swiglu_subspace_firewall([[1]], [1], [[1]], [[1]], [[1]], [1])
        self.assertFalse(r_fw_nz["holds"])
        self.assertEqual(r_fw_nz["summary"]["output_residual_l1_exact"], "13/4")
        self.assertEqual(r_fw_nz["verdict"]["emitted"]["firewall_output_residual_l1"], "13/4")
        wb.verify_wb_receipt_integrity(r_fw_nz)

        # 3. Zero-ghost merge: failed partition premise + 0 residual and + 3/4 nonzero residual -> exact unmodified emitted!
        r_zg0 = wb.certify_swiglu_zero_ghost_merge([[1], [1]], [[1], [1]], [[0, 0]], [0], [0, 1], [], [1])
        self.assertFalse(r_zg0["holds"])
        self.assertEqual(r_zg0["summary"]["ghost_cross_term_l1_exact"], "0")
        self.assertEqual(r_zg0["verdict"]["emitted"]["ghost_cross_term_l1"], "0")
        wb.verify_wb_receipt_integrity(r_zg0)

        r_zg_nz = wb.certify_swiglu_zero_ghost_merge([[1], [1]], [[1], [1]], [[1, 1]], [0], [0, 1], [], [1])
        self.assertFalse(r_zg_nz["holds"])
        self.assertEqual(r_zg_nz["summary"]["ghost_cross_term_l1_exact"], "3/4")
        self.assertEqual(r_zg_nz["verdict"]["emitted"]["ghost_cross_term_l1"], "3/4")
        wb.verify_wb_receipt_integrity(r_zg_nz)

        # 4. Cubic gauge invariance with alpha_j == 0: residual_exact is None -> OMITTED from emitted (never invented as 1!)
        r_cg = wb.certify_swiglu_cubic_gauge_invariance([[1]], [[1]], [[1]], [0], [2])
        self.assertFalse(r_cg["holds"])
        self.assertIsNone(r_cg["summary"]["residual_exact"])
        self.assertNotIn("cubic_gauge_residual", r_cg["verdict"]["emitted"])
        self.assertEqual(r_cg["verdict"]["emitted"]["measurement_available"], "0")
        wb.verify_wb_receipt_integrity(r_cg)

        # 5. Tamper test: verify_wb_receipt_integrity MUST reject receipts where Verdict.emitted disagrees with summary!
        tampered = copy.deepcopy(r_fw0)
        tampered["verdict"]["emitted"]["firewall_output_residual_l1"] = "1"
        with self.assertRaises(wb.AtlasWhiteboxRefusal):
            wb.verify_wb_receipt_integrity(tampered)


if __name__ == "__main__":
    unittest.main()
