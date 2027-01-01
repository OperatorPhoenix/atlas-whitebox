import AtlasWhitebox.DecisionContracts.ProperOrderApproximation

/-! Exact feasibility of proper-subset explanations with separate numerical tolerances
at the corners of a complete Boolean face. -/
namespace AtlasWhitebox.DecisionContracts.UnequalProperOrderContact
open Finset VerificationKernel.Mechanics.Recovered.Deciding VerificationKernel.Mechanics.Recovered.DecidingComposition
open AtlasWhitebox.DecisionContracts.ProperOrderApproximation
open scoped BigOperators

variable {I : Type*} [DecidableEq I]
noncomputable section

private theorem proper_top_zero (c : Finset I → ℝ) (T : Finset I) :
    interaction (properFit c T) T = 0 := by
  have bound := (least_proper_error (properFit c T) T).2
    (show (0 : ℝ) ∈ {r : ℝ | ∃ k : Finset I → ℝ, ∀ U ⊆ T,
      |properFit c T U - properFit k T U| ≤ r} from ⟨c, by simp⟩)
  exact abs_nonpos_iff.mp (by simpa using (div_le_iff₀ (by positivity)).mp bound)

theorem proper_error_budget_necessary (g w c : Finset I → ℝ) (T : Finset I)
    (contact : ∀ U ⊆ T, |g U - properFit c T U| ≤ w U) :
    |interaction g T| ≤ ∑ U ∈ T.powerset, w U := by
  have bound := interaction_error_bound g (properFit c T) w T contact
  simpa [proper_top_zero] using bound

theorem proper_contact_iff (g w : Finset I → ℝ) (T : Finset I)
    (hw : ∀ U ⊆ T, 0 ≤ w U) :
    (∃ c : Finset I → ℝ, ∀ U ⊆ T, |g U - properFit c T U| ≤ w U) ↔
      |interaction g T| ≤ ∑ U ∈ T.powerset, w U := by
  constructor
  · rintro ⟨c, h⟩
    exact proper_error_budget_necessary g w c T h
  intro budget
  let W := ∑ U ∈ T.powerset, w U
  let a := interaction g T / W
  let sign := fun U : Finset I => (-1 : ℝ)^(T.card-U.card)
  let e := fun U : Finset I => sign U * (w U * a)
  have nonnegative : 0 ≤ W := sum_nonneg fun U hU => hw U (mem_powerset.mp hU)
  have reconstruct : W * a = interaction g T := by
    by_cases hz : W = 0
    · have z : interaction g T = 0 := abs_nonpos_iff.mp (hz ▸ (show |interaction g T| ≤ W from budget))
      simp [a, hz, z]
    · dsimp [a]
      field_simp
  have small : |a| ≤ 1 := by
    by_cases hz : W = 0
    · simp [a, hz]
    · rw [show |a| = |interaction g T| / W by simp [a, abs_div, abs_of_nonneg nonnegative]]
      exact (div_le_iff₀ (lt_of_le_of_ne nonnegative (Ne.symm hz))).2 (by simpa using budget)
  have alt : interaction e T = interaction g T := by
    rw [← reconstruct]
    change interaction e T = (∑ U ∈ T.powerset, w U) * a
    rw [sum_mul]
    unfold interaction
    apply sum_congr rfl
    intro U _
    change sign U * (sign U * (w U * a)) = _
    have square : sign U * sign U = 1 := by
      dsimp [sign]
      rw [← mul_pow]
      norm_num
    rw [← mul_assoc, square, one_mul]
  let h := fun U : Finset I => g U - e U
  have zero : interaction h T = 0 := by
    change interaction (fun U => g U - e U) T = 0
    rw [interaction_sub, alt, sub_self]
  refine ⟨interaction (corrected h T), ?_⟩
  intro U hU
  have exactFit := optimal_fit_error h T U
  simp [zero] at exactFit
  rw [← sub_eq_zero.mp exactFit]
  change |g U - (g U - e U)| ≤ w U
  have wpos := hw U hU
  simpa [e, sign, abs_mul, abs_of_nonneg wpos] using mul_le_mul_of_nonneg_left small wpos

theorem least_contact_inflation (g w : Finset I → ℝ) (T : Finset I)
    (hw : ∀ U ⊆ T, 0 ≤ w U) (hW : 0 < ∑ U ∈ T.powerset, w U) :
    IsLeast {s : ℝ | ∃ c : Finset I → ℝ, ∀ U ⊆ T, |g U - properFit c T U| ≤ s * w U}
      (|interaction g T| / (∑ U ∈ T.powerset, w U)) := by
  let a := |interaction g T| / (∑ U ∈ T.powerset, w U)
  have ha : 0 ≤ a := div_nonneg (abs_nonneg _) hW.le
  constructor
  · apply (proper_contact_iff g (fun U => a * w U) T (fun U hU => mul_nonneg ha (hw U hU))).2
    rw [← mul_sum]
    exact (le_of_eq (div_mul_cancel₀ _ hW.ne').symm)
  · rintro s ⟨c, hc⟩
    have bound := proper_error_budget_necessary g (fun U => s * w U) c T hc
    rw [← mul_sum] at bound
    exact (div_le_iff₀ hW).2 bound

end
end AtlasWhitebox.DecisionContracts.UnequalProperOrderContact

#print axioms AtlasWhitebox.DecisionContracts.UnequalProperOrderContact.proper_contact_iff
#print axioms AtlasWhitebox.DecisionContracts.UnequalProperOrderContact.least_contact_inflation
