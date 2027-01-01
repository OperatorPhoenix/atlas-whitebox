import VerificationKernel.Kernel.Algebra.Interaction

/-!
# Compiling a native intervention read by its exact mixed coefficients

The union rule permits repeated switches across both inputs of a product. A nonlinear scalar
contact can be evaluated on the current support alone, including a specified rounding map.
A missing corner of an otherwise unknown response can hide a full-order interaction.
-/
namespace AtlasWhitebox.DecisionContracts.NativeInteractionArithmetic
open Finset VerificationKernel.Mechanics.Recovered.Deciding VerificationKernel.Mechanics.Recovered.DecidingComposition
open scoped BigOperators

variable {ι : Type*} [DecidableEq ι]

private theorem coefficient_from_subset_sums (f g : Finset ι → ℝ) (S : Finset ι)
    (he : ∀ U ⊆ S, ∑ T ∈ U.powerset, f T = ∑ T ∈ U.powerset, g T) :
    f S = g S := by
  induction S using Finset.strongInductionOn
  case _ S ih =>
    have hm : S ∈ S.powerset := mem_powerset.mpr (Subset.rfl)
    have hh := he S (Subset.rfl)
    rw [← sum_erase_add _ _ hm, ← sum_erase_add _ _ hm] at hh
    have hsmall : (∑ T ∈ S.powerset.erase S, f T) = ∑ T ∈ S.powerset.erase S, g T := by
      apply sum_congr rfl
      intro T hT
      obtain ⟨hne, hmem⟩ := mem_erase.mp hT
      have sub := mem_powerset.mp hmem
      exact ih T (ssubset_of_subset_of_ne sub hne) (fun U hU => he U (hU.trans sub))
    linarith

private theorem restrict_sum (S U : Finset ι) (h : U ⊆ S) (f : Finset ι → ℝ) :
    ∑ T ∈ S.powerset, (if T ⊆ U then f T else 0) = ∑ T ∈ U.powerset, f T := by
  rw [← sum_filter]
  congr 1
  ext T
  simp only [mem_filter, mem_powerset]
  exact ⟨And.right, fun ht => ⟨ht.trans h, ht⟩⟩

/-- Sparse union convolution computes the exact coefficient of a product. -/
theorem interaction_product (g h : Finset ι → ℝ) (S : Finset ι) :
    interaction (fun U => g U * h U) S =
      ∑ A ∈ S.powerset, ∑ B ∈ S.powerset, if A ∪ B = S then interaction g A * interaction h B else 0 := by
  classical
  let c := fun T : Finset ι => ∑ A ∈ S.powerset, ∑ B ∈ S.powerset,
    if A ∪ B = T then interaction g A * interaction h B else 0
  change _ = c S
  apply coefficient_from_subset_sums
  intro U hU
  rw [sum_interaction]
  have inner (A : Finset ι) :
      ∑ B ∈ S.powerset, (if A ∪ B ⊆ U then interaction g A * interaction h B else 0) =
        if A ⊆ U then interaction g A * h U else 0 := by
    by_cases ha : A ⊆ U
    · simp only [union_subset_iff, ha, true_and, if_true]
      rw [restrict_sum S U hU, ← mul_sum, sum_interaction]
    · simp [union_subset_iff, ha]
  calc
    g U * h U = ∑ A ∈ S.powerset, (if A ⊆ U then interaction g A * h U else 0) := by
      rw [restrict_sum S U hU, ← sum_mul, sum_interaction]
    _ = ∑ A ∈ S.powerset, ∑ B ∈ S.powerset,
        (if A ∪ B ⊆ U then interaction g A * interaction h B else 0) := by simp_rw [inner]
    _ = ∑ T ∈ U.powerset, c T := by
      unfold c
      rw [sum_comm (s := U.powerset)]
      apply sum_congr rfl
      intro A _
      rw [sum_comm (s := U.powerset)]
      apply sum_congr rfl
      intro B _
      simp [mem_powerset]

/-- Any unary native contact may be confined to its certified input support. -/
theorem interaction_local_contact (φ : ℝ → ℝ) (g : Finset ι → ℝ) (scope : Finset ι)
    (hlocal : ∀ U, g U = g (U ∩ scope)) (S : Finset ι) :
    interaction (fun U => φ (g U)) S = if S ⊆ scope then
      ∑ T ∈ S.powerset, (-1 : ℝ) ^ (S.card - T.card) * φ (∑ A ∈ T.powerset, interaction g A)
    else 0 := by
  classical
  by_cases hs : S ⊆ scope
  · rw [if_pos hs]
    simp_rw [sum_interaction]
    rfl
  · rw [if_neg hs]
    obtain ⟨i, hi, hnot⟩ := not_subset.mp hs
    rw [← insert_erase hi]
    apply interaction_zero_of_independent _ _ _ (by simp)
    intro U _
    congr 1
    calc
      g (insert i U) = g (insert i U ∩ scope) := hlocal _
      _ = g (U ∩ scope) := by rw [insert_inter_of_notMem hnot]
      _ = g U := (hlocal _).symm

/-- Any unseen corner may hide an interaction joining every switch. -/
theorem unseen_corner_full_interaction [Fintype ι] (queried : Finset (Finset ι)) (P : Finset ι)
    (hP : P ∉ queried) : ∃ g : Finset ι → ℝ,
      (∀ U ∈ queried, g U = 0) ∧ interaction g univ ≠ 0 := by
  classical
  refine ⟨fun U => if U = P then 1 else 0, ?_, ?_⟩
  · intro U hU
    have hne : U ≠ P := fun h => hP (h ▸ hU)
    exact if_neg hne
  · simp [interaction, mul_ite]

end AtlasWhitebox.DecisionContracts.NativeInteractionArithmetic
