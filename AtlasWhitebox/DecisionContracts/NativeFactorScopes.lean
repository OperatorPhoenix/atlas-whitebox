import VerificationKernel.Kernel.Algebra.Interaction

/-! # Overlapping factor scopes for an exact intervention read -/
namespace AtlasWhitebox.DecisionContracts.NativeFactorScopes
open Finset VerificationKernel.Mechanics.Recovered.Deciding VerificationKernel.Mechanics.Recovered.DecidingComposition
open scoped BigOperators

variable {ι : Type*} [DecidableEq ι]

def FactorsOn (g : Finset ι → ℝ) (scopes : Finset (Finset ι)) : Prop :=
  ∃ (c : ℝ) (f : Finset ι → Finset ι → ℝ), ∀ S, g S = c + ∑ A ∈ scopes, f A (S ∩ A)

theorem factors_iff_covered (g : Finset ι → ℝ) (scopes : Finset (Finset ι)) :
    FactorsOn g scopes ↔ ∀ T : Finset ι, T.Nonempty → interaction g T ≠ 0 → ∃ A ∈ scopes, T ⊆ A := by
  classical
  constructor
  · rintro ⟨c, f, he⟩ T hT hn
    by_contra uncovered
    apply hn
    let part (A U : Finset ι) := f A (U ∩ A)
    have hg : g = fun S => c + ∑ A ∈ scopes, part A S := funext he
    have hlin := interaction_weighted scopes (fun _ => (1 : ℝ)) part T
    simp only [one_mul] at hlin
    rw [hg, interaction_add, interaction_const_nonempty _ _ hT, zero_add, hlin]
    apply sum_eq_zero
    intro A hA
    have hnot : ¬ T ⊆ A := fun h => uncovered ⟨A, hA, h⟩
    obtain ⟨i, hi, hIA⟩ := not_subset.mp hnot
    rw [← insert_erase hi]
    apply interaction_zero_of_independent _ _ _ (by simp)
    intro U _
    simp only [part, insert_inter_of_notMem hIA]
  · intro h
    let existsScope (T : Finset ι) := ∃ A ∈ scopes, T ⊆ A
    let tag (T : Finset ι) := if e : existsScope T then e.choose else ∅
    have htag (T : Finset ι) (e : existsScope T) : tag T ∈ scopes ∧ T ⊆ tag T := by
      simpa [tag, e] using e.choose_spec
    let weight (A T : Finset ι) := if T.Nonempty ∧ tag T = A then interaction g T else 0
    refine ⟨g ∅, fun A R => ∑ T ∈ R.powerset, weight A T, fun S => ?_⟩
    have hrestrict (A : Finset ι) : ∑ T ∈ (S ∩ A).powerset, weight A T =
        ∑ T ∈ S.powerset, weight A T := by
      apply sum_subset (fun T ht => mem_powerset.mpr ((mem_powerset.mp ht).trans inter_subset_left))
      intro T ht hout
      by_cases hb : T.Nonempty ∧ tag T = A
      · rw [show weight A T = interaction g T by simp [weight, hb]]
        by_contra hn
        have sub := (htag T (h T hb.1 hn)).2
        rw [hb.2] at sub
        exact hout (mem_powerset.mpr (subset_inter (mem_powerset.mp ht) sub))
      · simp [weight, hb]
    simp_rw [hrestrict]
    rw [sum_comm, ← sum_interaction g S]
    have hsingle (T : Finset ι) : ∑ A ∈ scopes, weight A T =
        if T = ∅ then 0 else interaction g T := by
      by_cases hne : T = ∅
      · simp [weight, hne]
      · have ht := nonempty_iff_ne_empty.mpr hne
        by_cases hn : interaction g T = 0
        · simp [weight, hn]
        · simp [weight, ht, hne, (htag T (h T ht hn)).1]
    simp_rw [hsingle]
    have hzero : interaction g ∅ = g ∅ := by simp [interaction]
    rw [← sum_erase_add _ _ (show ∅ ∈ S.powerset by simp)]
    rw [← sum_erase_add S.powerset (fun T => if T = ∅ then 0 else interaction g T) (show ∅ ∈ S.powerset by simp)]
    simp only [if_true, add_zero, hzero]
    rw [add_comm]
    congr 1
    apply sum_congr rfl
    intro T hT
    simp [(mem_erase.mp hT).1]

/-- Exact degree equals least allowable maximum factor arity on the original switches. -/
theorem factor_arity_iff [Fintype ι] (g : Finset ι → ℝ) (k : ℕ) :
    (∃ scopes : Finset (Finset ι), (∀ A ∈ scopes, A.card ≤ k) ∧ FactorsOn g scopes) ↔
      ∀ T : Finset ι, interaction g T ≠ 0 → T.card ≤ k := by
  classical
  constructor
  · rintro ⟨scopes, bound, hf⟩ T hn
    by_cases ht : T.Nonempty
    · obtain ⟨A, hA, sub⟩ := (factors_iff_covered g scopes).mp hf T ht hn
      exact (card_le_card sub).trans (bound A hA)
    · simp [not_nonempty_iff_eq_empty.mp ht]
  · intro h
    let scopes := (univ : Finset (Finset ι)).filter (fun T => T.card ≤ k)
    refine ⟨scopes, fun A hA => (mem_filter.mp hA).2, (factors_iff_covered g scopes).mpr ?_⟩
    intro T _ hn
    exact ⟨T, mem_filter.mpr ⟨mem_univ _, h T hn⟩, Subset.rfl⟩

end AtlasWhitebox.DecisionContracts.NativeFactorScopes
