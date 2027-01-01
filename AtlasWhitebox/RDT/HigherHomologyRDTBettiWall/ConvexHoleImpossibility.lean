import AtlasWhitebox.RDT.HigherHomologyRDTBettiWall.AnnularDecisionCells
import AtlasWhitebox.DecisionContracts.ReadoutConvexity

/-!
# Convex / Linear / Single-Hyperplane Hole-Enclosure Impossibility

Sub-module 3 of `AtlasWhitebox.RDT.HigherHomologyRDTBettiWall`.
Proves that every convex set containing an enclosing sphere swallows the full closed ball,
ruling out linear `StrictGreedyCell` / `ClosedGreedyCell` and single half-spaces from realizing
annular decision cells, and states the sharp `H₀`-blindness vs. `H₁`-obstruction separation.
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.HigherHomologyRDTBettiWall

open EconomicNetworks.Hodge.DiscreteHodge
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity

section ConvexHoleImpossibility

/-- **No Convex Set Can Enclose a Missing Interior Point (`convex_has_no_enclosed_hole`):**
If `C` is convex and contains antipodal points `c + v` and `c - v`, then `c ∈ C`! -/
theorem convex_has_no_enclosed_hole {E : Type*} [AddCommGroup E] [Module ℝ E]
    {C : Set E} (hC : Convex ℝ C) {c v : E}
    (hp : c + v ∈ C) (hm : c - v ∈ C) :
    c ∈ C := by
  have hmid := hC hp hm (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num : (0 : ℝ) ≤ 1 / 2)
    (by norm_num : (1 : ℝ) / 2 + 1 / 2 = 1)
  have heq : ((1 : ℝ) / 2) • (c + v) + ((1 : ℝ) / 2) • (c - v) = c := by
    rw [smul_add, smul_sub]
    have hadd : ((1 : ℝ) / 2) • c + ((1 : ℝ) / 2) • c = c := by rw [← add_smul]; norm_num
    abel_nf; simpa [two_smul] using hadd
  rwa [heq] at hmid

/-- **Convex Sets Swallow Every Enclosed Ball (`convex_swallows_enclosed_ball`):**
In ANY nontrivial real normed space `E`, if a convex set `C` contains the sphere
`{x | ‖x - c‖ = r}` (`0 < r`), then `C` MUST contain the **entire closed ball `Metric.closedBall c r`**
— no convex set can enclose an interior hole anywhere inside the sphere! -/
theorem convex_swallows_enclosed_ball {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [Nontrivial E] {C : Set E} (hC : Convex ℝ C) {c : E} {r : ℝ} (hr : 0 < r)
    (hsphere : ∀ x : E, ‖x - c‖ = r → x ∈ C) :
    Metric.closedBall c r ⊆ C := by
  intro y hy
  rw [Metric.mem_closedBall, dist_eq_norm] at hy
  by_cases hyc : y = c
  · subst hyc
    obtain ⟨w, hw⟩ := exists_ne (0 : E)
    have hwn : 0 < ‖w‖ := norm_pos_iff.mpr hw
    let v : E := (r / ‖w‖) • w
    have hv_norm : ‖v‖ = r := by
      dsimp only [v]
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (div_pos hr hwn), div_mul_cancel₀ _ hwn.ne']
    exact convex_has_no_enclosed_hole hC
      (hsphere (y + v) (by simpa [add_sub_cancel_left] using hv_norm))
      (hsphere (y - v) (by simpa [sub_sub_cancel_left, norm_neg] using hv_norm))
  · let d : E := y - c
    have hd_pos : 0 < ‖d‖ := norm_pos_iff.mpr (sub_ne_zero.mpr hyc)
    let v : E := (r / ‖d‖) • d
    have hv_norm : ‖v‖ = r := by
      dsimp only [v]
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (div_pos hr hd_pos), div_mul_cancel₀ _ hd_pos.ne']
    have hp : c + v ∈ C := hsphere (c + v) (by simpa [add_sub_cancel_left] using hv_norm)
    have hm : c - v ∈ C := hsphere (c - v) (by simpa [sub_sub_cancel_left, norm_neg] using hv_norm)
    let α : ℝ := (1 + ‖d‖ / r) / 2
    let β : ℝ := (1 - ‖d‖ / r) / 2
    have hdiv_le : ‖d‖ / r ≤ 1 := (div_le_one hr).mpr hy
    have hdiv_nn : 0 ≤ ‖d‖ / r := div_nonneg hd_pos.le hr.le
    have hαβ : α + β = 1 := by dsimp only [α, β]; ring
    have hcomb := hC hp hm (by dsimp only [α]; linarith) (by dsimp only [β]; linarith) hαβ
    have heq : α • (c + v) + β • (c - v) = y := by
      rw [smul_add, smul_sub]
      have h1 : α • c + β • c = c := by rw [← add_smul, hαβ, one_smul]
      have h2 : α • v - β • v = d := by
        rw [← sub_smul, show α - β = ‖d‖ / r by dsimp only [α, β]; ring]
        dsimp only [v]; rw [smul_smul, show (‖d‖ / r) * (r / ‖d‖) = 1 by field_simp [hr.ne', hd_pos.ne'],
          one_smul]
      have hrearr : α • c + α • v + (β • c - β • v) = (α • c + β • c) + (α • v - β • v) := by abel
      rw [hrearr, h1, h2]; dsimp only [d]; abel
    rwa [heq] at hcomb

/-- No `ReadoutConvexity.StrictGreedyCell` can enclose a missing interior hole. -/
theorem strictGreedyCell_no_enclosed_hole {E K : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] (a : K → E) (c : K → ℝ) (k : K) {x₀ v : E}
    (hp : x₀ + v ∈ StrictGreedyCell a c k) (hm : x₀ - v ∈ StrictGreedyCell a c k) :
    x₀ ∈ StrictGreedyCell a c k :=
  convex_has_no_enclosed_hole (strictGreedyCell_convex a c k) hp hm

/-- No `ReadoutConvexity.ClosedGreedyCell` can enclose a missing interior hole. -/
theorem closedGreedyCell_no_enclosed_hole {E K : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] (a : K → E) (c : K → ℝ) (k : K) {x₀ v : E}
    (hp : x₀ + v ∈ ClosedGreedyCell a c k) (hm : x₀ - v ∈ ClosedGreedyCell a c k) :
    x₀ ∈ ClosedGreedyCell a c k :=
  convex_has_no_enclosed_hole (closedGreedyCell_convex a c k) hp hm

/-- No single open hyperplane half-space `{x | b < ⟨w, x⟩}` can enclose a missing interior hole. -/
theorem halfSpace_no_enclosed_hole {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (w : E) (b : ℝ) {x₀ v : E}
    (hp : b < inner ℝ w (x₀ + v)) (hm : b < inner ℝ w (x₀ - v)) :
    b < inner ℝ w x₀ := by
  rw [inner_add_right] at hp; rw [inner_sub_right] at hm; linarith

/-- No linear readout `StrictGreedyCell` can equal `euclidAnnulus r₁ r₂`. -/
theorem euclidAnnulus_not_strictGreedyCell {K : Type*} (a : K → EuclideanSpace ℝ (Fin 2))
    (c : K → ℝ) (k : K) {r₁ r₂ : ℝ} (hr₁ : 0 < r₁) (hr : r₁ < r₂) :
    StrictGreedyCell a c k ≠ euclidAnnulus r₁ r₂ :=
  fun heq => euclidAnnulus_not_convex hr₁ hr (heq ▸ strictGreedyCell_convex a c k)

/-- No linear readout `ClosedGreedyCell` can equal `euclidAnnulus r₁ r₂`. -/
theorem euclidAnnulus_not_closedGreedyCell {K : Type*} (a : K → EuclideanSpace ℝ (Fin 2))
    (c : K → ℝ) (k : K) {r₁ r₂ : ℝ} (hr₁ : 0 < r₁) (hr : r₁ < r₂) :
    ClosedGreedyCell a c k ≠ euclidAnnulus r₁ r₂ :=
  fun heq => euclidAnnulus_not_convex hr₁ hr (heq ▸ closedGreedyCell_convex a c k)

/-- **Sharp `H₀`-Blindness vs. `H₁`-Obstruction Separation (`annulus_invisible_to_h0_yet_h1_obstructed`):**
For every `0 < r₁ < r₂`, `boxAnnulus r₁ r₂` is simultaneously:
1. Path-connected (`β₀ = 1` — invisible to EVERY `H₀` disconnection wall!),
2. Strictly non-convex (`¬ Convex ℝ`),
3. Covered identically by 4 convex open sets whose Čech nerve is the hollow 4-cycle `C₄`, with zero
   2-simplices and a non-exact unit 1-cocycle forcing irreducible harmonic energy `≥ 4`! -/
theorem annulus_invisible_to_h0_yet_h1_obstructed {r₁ r₂ : ℝ} (hr₁ : 0 < r₁) (hr : r₁ < r₂) :
    IsPathConnected (boxAnnulus r₁ r₂) ∧
    ¬ Convex ℝ (boxAnnulus r₁ r₂) ∧
    (∀ i : Fin 4, IsOpen (boxAnnulusChart r₁ r₂ i) ∧ Convex ℝ (boxAnnulusChart r₁ r₂ i)) ∧
    (⋃ i : Fin 4, boxAnnulusChart r₁ r₂ i) = boxAnnulus r₁ r₂ ∧
    IsHollowCycleNerve (by decide : 0 < 4) (boxAnnulusChart r₁ r₂) ∧
    ¬ IsExact (cycleGraph 4 (by decide)) (fun _ => (1 : ℝ)) := by
  have hnerve := boxAnnulusChart_isHollowCycleNerve hr₁ hr
  exact ⟨boxAnnulus_isPathConnected hr₁ hr, boxAnnulus_not_convex hr₁ hr,
    boxAnnulusChart_isOpen_and_convex r₁ r₂, boxAnnulusChart_iUnion_eq hr₁, hnerve,
    (hollow_cycle_nerve_h1_obstruction (le_refl 4) hnerve).2.1⟩

end ConvexHoleImpossibility

end AtlasWhitebox.RDT.HigherHomologyRDTBettiWall
