import VerificationKernel.Kernel.Algebra.Interaction

/-!
# Finest additive partition of a native intervention response

The switches and the scalar read are supplied by the source. The semantic relation below
identifies the smallest groups that can contribute additively over the full intervention cube.
A direct relation between distinct switches admits a four-corner witness on that cube.
-/

namespace AtlasWhitebox.DecisionContracts.NativeInteractionPartition

open Finset VerificationKernel.Mechanics.Recovered.Deciding VerificationKernel.Mechanics.Recovered.DecidingComposition
open scoped BigOperators

variable {ι B : Type*} [DecidableEq ι] [Fintype B] [DecidableEq B]

/-- Each summand may depend on all switches in its own fiber. -/
def AdditiveAlong (g : Finset ι → ℝ) (π : ι → B) : Prop :=
  ∃ f : B → Finset ι → ℝ, ∀ S, g S = ∑ b, f b (S.filter (fun i => π i = b))

/-- Two switches occur in the same nonzero anchored coefficient. -/
def Linked (g : Finset ι → ℝ) (i j : ι) : Prop :=
  ∃ T : Finset ι, interaction g T ≠ 0 ∧ i ∈ T ∧ j ∈ T

theorem additive_iff_monochromatic [Nonempty B] (g : Finset ι → ℝ) (π : ι → B) :
    AdditiveAlong g π ↔ ∀ T : Finset ι, interaction g T ≠ 0 →
      ∀ i ∈ T, ∀ j ∈ T, π i = π j := by
  classical
  constructor
  · rintro ⟨f, hf⟩ T hT i hi j hj
    by_contra hne
    let part (b : B) (U : Finset ι) := f b (U.filter (fun a => π a = b))
    have hsum : g = fun U => ∑ b, part b U := funext hf
    have hlin := interaction_weighted (univ : Finset B) (fun _ => (1 : ℝ)) part T
    simp only [one_mul] at hlin
    apply hT
    rw [hsum, hlin]
    apply sum_eq_zero
    intro b _
    obtain ⟨k, hk, hkb⟩ : ∃ k ∈ T, π k ≠ b := by
      by_cases hib : π i = b
      · exact ⟨j, hj, fun hjb => hne (hib.trans hjb.symm)⟩
      · exact ⟨i, hi, hib⟩
    rw [← insert_erase hk]
    apply interaction_zero_of_independent _ _ _ (by simp)
    intro U _
    simp [part, filter_insert, hkb]
  · intro h
    let tag (T : Finset ι) : B := if ht : T.Nonempty then π ht.choose else Classical.arbitrary B
    have htag {T : Finset ι} (hn : interaction g T ≠ 0) {i : ι} (hi : i ∈ T) :
        π i = tag T := by
      have ht : T.Nonempty := ⟨i, hi⟩
      simpa [tag, ht] using h T hn i hi ht.choose ht.choose_spec
    let weight (b : B) (T : Finset ι) := if tag T = b then interaction g T else 0
    refine ⟨fun b R => ∑ T ∈ R.powerset, weight b T, fun S => ?_⟩
    have hrestrict (b : B) :
        ∑ T ∈ (S.filter (fun i => π i = b)).powerset, weight b T =
          ∑ T ∈ S.powerset, weight b T := by
      apply sum_subset (fun T ht => mem_powerset.mpr ((mem_powerset.mp ht).trans (filter_subset _ _)))
      intro T ht hout
      by_cases hb : tag T = b
      · simp only [weight, if_pos hb]
        by_contra hn
        apply hout
        exact mem_powerset.mpr (fun i hi => mem_filter.mpr
          ⟨mem_powerset.mp ht hi, (htag hn hi).trans hb⟩)
      · simp [weight, hb]
    simp_rw [hrestrict]
    rw [sum_comm, ← sum_interaction g S]
    apply sum_congr rfl
    intro T _
    simp [weight]

/-- Universal property of the finest partition: every successful grouping factors through it. -/
theorem finest_partition [Nonempty B] (g : Finset ι → ℝ) (π : ι → B) :
    AdditiveAlong g π ↔ ∀ i j, Relation.EqvGen (Linked g) i j → π i = π j := by
  rw [additive_iff_monochromatic]
  constructor
  · intro h i j related
    induction related with
    | rel i j edge =>
      obtain ⟨T, hn, hi, hj⟩ := edge
      exact h T hn i hi j hj
    | refl => rfl
    | symm _ _ _ ih => exact ih.symm
    | trans _ _ _ _ _ ih₁ ih₂ => exact ih₁.trans ih₂
  · intro h T hn i hi j hj
    exact h i j (.rel i j ⟨T, hn, hi, hj⟩)

private def mixed (g : Finset ι → ℝ) (i j : ι) (S : Finset ι) :=
  (g (insert i (insert j S)) - g (insert j S)) - (g (insert i S) - g S)

private theorem coefficient_mixed (g : Finset ι → ℝ) {i j : ι} (hij : i ≠ j)
    (U : Finset ι) (hi : i ∉ U) (hj : j ∉ U) :
    interaction g (insert i (insert j U)) = interaction (mixed g i j) U := by
  rw [interaction_insert g _ i (by simp [hij, hi]),
    interaction_insert _ U j hj, interaction_insert g U j hj]
  unfold mixed
  rw [interaction_sub, interaction_sub, interaction_sub]
  ring

/-- An edge between distinct switches can always be falsified or certified at actual corners. -/
theorem linked_iff_four_corners (g : Finset ι → ℝ) {i j : ι} (hij : i ≠ j) :
    Linked g i j ↔ ∃ S : Finset ι, i ∉ S ∧ j ∉ S ∧
      g (insert i (insert j S)) - g (insert i S) - g (insert j S) + g S ≠ 0 := by
  classical
  have translate (S : Finset ι) : mixed g i j S =
      g (insert i (insert j S)) - g (insert i S) - g (insert j S) + g S := by
    unfold mixed
    ring
  constructor
  · rintro ⟨T, nonzero, hiT, hjT⟩
    let U := (T.erase i).erase j
    have hi : i ∉ U := by simp [U]
    have hj : j ∉ U := by simp [U]
    have he : insert i (insert j U) = T := by
      dsimp [U]
      rw [insert_erase (mem_erase.mpr ⟨hij.symm, hjT⟩), insert_erase hiT]
    have hn : interaction (mixed g i j) U ≠ 0 := by
      rwa [← coefficient_mixed g hij U hi hj, he]
    by_contra hnone
    apply hn
    unfold interaction
    apply sum_eq_zero
    intro V hV
    have sub := mem_powerset.mp hV
    have hz : mixed g i j V = 0 := by
      rw [translate]
      by_contra hx
      exact hnone ⟨V, fun h => hi (sub h), fun h => hj (sub h), hx⟩
    rw [hz, mul_zero]
  · rintro ⟨S, hi, hj, hnon⟩
    by_contra hnone
    apply hnon
    rw [← translate, ← sum_interaction (mixed g i j) S]
    apply sum_eq_zero
    intro U hU
    have sub := mem_powerset.mp hU
    rw [← coefficient_mixed g hij U (fun h => hi (sub h)) (fun h => hj (sub h))]
    by_contra hx
    exact hnone ⟨insert i (insert j U), hx, by simp, by simp⟩

/-- A minimal containing coefficient itself gives the four ordered reads of a witness. -/
theorem minimal_support_four_corners (g : Finset ι → ℝ) {i j : ι} (hij : i ≠ j)
    (U : Finset ι) (hi : i ∉ U) (hj : j ∉ U)
    (minimal : ∀ V : Finset ι, V ⊂ U → interaction g (insert i (insert j V)) = 0) :
    g (insert i (insert j U)) - g (insert i U) - g (insert j U) + g U =
      interaction g (insert i (insert j U)) := by
  classical
  calc
    _ = mixed g i j U := by unfold mixed; ring
    _ = ∑ V ∈ U.powerset, interaction (mixed g i j) V := (sum_interaction _ _).symm
    _ = interaction (mixed g i j) U := by
      apply sum_eq_single U
      · intro V hV hne
        have sub := mem_powerset.mp hV
        rw [← coefficient_mixed g hij V (fun h => hi (sub h)) (fun h => hj (sub h))]
        exact minimal V (ssubset_of_subset_of_ne sub hne)
      · simp
    _ = _ := (coefficient_mixed g hij U hi hj).symm

end AtlasWhitebox.DecisionContracts.NativeInteractionPartition
