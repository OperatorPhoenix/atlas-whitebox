import AtlasWhitebox.Crystallization.MibTrack1Laws

/-! # Coverage limits for nonadaptive mechanism audits

If changing a source component leaves every transcript unchanged whenever the
component is uninspected, the power gained over the null is bounded by the
probability of inspecting it. This also applies to randomized decision rules. -/

namespace AtlasWhitebox.DecisionContracts.FixedAuditCoverage

open scoped BigOperators
open AtlasWhitebox.Crystallization.MibTrack1Laws

variable {P I : Type*} [Fintype P] [Fintype I] [Nonempty I] [DecidableEq I]

theorem fixed_coverage (μ : P → ℝ) (hn : ∀ p, 0 ≤ μ p) (hm : ∑ p, μ p = 1)
    (S : P → Finset I) (k : ℕ) (hk : ∀ p, (S p).card ≤ k) :
    ∃ i : I, (∑ p, if i ∈ S p then μ p else 0) * Fintype.card I ≤ k := by
  let cover (i : I) := ∑ p, if i ∈ S p then μ p else 0
  obtain ⟨i, _, least⟩ := Finset.exists_min_image Finset.univ cover Finset.univ_nonempty
  refine ⟨i, ?_⟩
  calc
    cover i * Fintype.card I = ∑ _ : I, cover i := by simp [mul_comm]
    _ ≤ ∑ j, cover j := Finset.sum_le_sum fun j hj => least j hj
    _ = ∑ p, ((S p).card : ℝ) * μ p := dag_path_length_multiplicity S μ
    _ ≤ ∑ p, (k : ℝ) * μ p :=
      Finset.sum_le_sum fun p _ => mul_le_mul_of_nonneg_right (by exact_mod_cast hk p) (hn p)
    _ = k := by rw [← Finset.mul_sum, hm, mul_one]

/-- Some alternative gains at most k/n in detection probability relative to
its paired null, including every source-index-dependent false-alarm rate. -/
theorem paired_power_budget (μ : P → ℝ) (hn : ∀ p, 0 ≤ μ p) (hm : ∑ p, μ p = 1)
    (S : P → Finset I) (k : ℕ) (hk : ∀ p, (S p).card ≤ k)
    (null alt : I → P → ℝ) (hnull : ∀ i p, 0 ≤ null i p) (halt : ∀ i p, alt i p ≤ 1)
    (coupled : ∀ i p, i ∉ S p → alt i p = null i p) :
    ∃ i : I, ((∑ p, μ p * alt i p) - ∑ p, μ p * null i p) * Fintype.card I ≤ k := by
  obtain ⟨i, budget⟩ := fixed_coverage μ hn hm S k hk
  refine ⟨i, le_trans (mul_le_mul_of_nonneg_right ?_ (by positivity)) budget⟩
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_le_sum fun p _ => ?_
  by_cases h : i ∈ S p
  · rw [if_pos h, ← mul_sub]
    simpa using mul_le_mul_of_nonneg_left (by linarith [hnull i p, halt i p] : alt i p-null i p ≤ 1) (hn p)
  · simp [h, coupled i p h]

end AtlasWhitebox.DecisionContracts.FixedAuditCoverage
