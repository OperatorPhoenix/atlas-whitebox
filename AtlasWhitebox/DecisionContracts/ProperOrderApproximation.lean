import VerificationKernel.Kernel.Algebra.Interaction

/-! On the complete face of an admitted Boolean cube, removing its highest-order
interaction has an exact minimax price. The coefficients of the optimal proper-order
model are the Möbius coefficients of an explicit corrected table. -/
namespace AtlasWhitebox.DecisionContracts.ProperOrderApproximation
open Finset VerificationKernel.Mechanics.Recovered.Deciding VerificationKernel.Mechanics.Recovered.DecidingComposition
open scoped BigOperators

variable {I : Type*} [DecidableEq I]
noncomputable section

def properFit (c : Finset I → ℝ) (T U : Finset I) : ℝ := ∑ A ∈ U.powerset.erase T, c A

def corrected (g : Finset I → ℝ) (T U : Finset I) : ℝ :=
  g U - (-1 : ℝ)^(T.card - U.card) * (interaction g T / (2 : ℝ)^T.card)

omit [DecidableEq I] in
private theorem corrected_top_zero (g : Finset I → ℝ) (T : Finset I) :
    interaction (corrected g T) T = 0 := by
  let d := interaction g T / (2 : ℝ)^T.card
  have parity : interaction (fun U : Finset I => (-1 : ℝ)^(T.card-U.card)*d) T =
      (2 : ℝ)^T.card * d := by
    unfold interaction
    calc
      _ = ∑ _U ∈ T.powerset, d := by
        apply sum_congr rfl
        intro U _
        rw [← mul_assoc, ← mul_pow]
        norm_num
      _ = _ := by simp [card_powerset]
  change interaction (fun U => g U - (-1 : ℝ)^(T.card-U.card)*d) T = 0
  rw [interaction_sub, parity]
  dsimp [d]
  field_simp
  ring

/-- Every fitted corner attains the same absolute error, with alternating sign. -/
theorem optimal_fit_error (g : Finset I → ℝ) (T U : Finset I) :
    |g U - properFit (interaction (corrected g T)) T U| = |interaction g T| / (2 : ℝ)^T.card := by
  have eq : properFit (interaction (corrected g T)) T U = corrected g T U := by
    unfold properFit
    by_cases ht : T ∈ U.powerset
    · have h := sum_erase_add U.powerset (interaction (corrected g T)) ht
      rwa [corrected_top_zero, add_zero, sum_interaction] at h
    · rw [erase_eq_of_notMem ht, sum_interaction]
  rw [eq]
  simp [corrected, abs_mul, abs_div]

private theorem fit_as_sum (c : Finset I → ℝ) {T U : Finset I} (hU : U ⊆ T) :
    (∑ A ∈ T.powerset.erase T, if A ⊆ U then c A else 0) = properFit c T U := by
  rw [← sum_filter, properFit]
  apply sum_congr _ (fun _ _ => rfl)
  ext A
  simp only [mem_filter, mem_erase, mem_powerset]
  constructor
  · rintro ⟨⟨ne, _⟩, ha⟩
    exact ⟨ne, ha⟩
  · rintro ⟨ne, ha⟩
    exact ⟨⟨ne, ha.trans hU⟩, ha⟩

theorem least_proper_error (g : Finset I → ℝ) (T : Finset I) :
    IsLeast {r : ℝ | ∃ c : Finset I → ℝ, ∀ U ⊆ T, |g U - properFit c T U| ≤ r}
      (|interaction g T| / (2 : ℝ)^T.card) := by
  refine ⟨⟨interaction (corrected g T), fun U _ => (optimal_fit_error g T U).le⟩, ?_⟩
  rintro r ⟨c, hr⟩
  let h := fun A U : Finset I => if A ⊆ U then c A else 0
  have low : ∀ A ∈ T.powerset.erase T, ∃ i ∈ T, ∀ U ⊆ T.erase i,
      h A (insert i U) = h A U := by
    intro A hA
    obtain ⟨hne, hmem⟩ := mem_erase.mp hA
    have hAT := mem_powerset.mp hmem
    have no : ¬ T ⊆ A := fun hTA => hne (Subset.antisymm hAT hTA)
    obtain ⟨i, hi, hni⟩ := Finset.not_subset.mp no
    refine ⟨i, hi, fun U _ => ?_⟩
    have equiv : A ⊆ insert i U ↔ A ⊆ U := by
      constructor
      · intro sub j hj
        exact (mem_insert.mp (sub hj)).resolve_left (fun eq => hni (eq ▸ hj))
      · exact fun sub => sub.trans (subset_insert _ _)
    simp [h, equiv]
  obtain ⟨U, hU, error⟩ := lower_order_corner_error (T.powerset.erase T) g h T low
  change _ ≤ |g U - ∑ A ∈ T.powerset.erase T, if A ⊆ U then c A else 0| at error
  rw [fit_as_sum c hU] at error
  exact error.trans (hr U hU)

end
end AtlasWhitebox.DecisionContracts.ProperOrderApproximation

#print axioms AtlasWhitebox.DecisionContracts.ProperOrderApproximation.least_proper_error
