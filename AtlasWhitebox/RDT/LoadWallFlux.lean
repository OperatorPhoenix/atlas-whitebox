import VerificationKernel.Kernel.Applications.Planning
import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic

/-! # Winner-field motion under shared-bus DPR preparation

The hypothetical load probe `(0,u)` reads a cut of the actual source trajectory.
The driving load alone advances the state. Each field step sweeps a half-open
interval of loads, whose Lebesgue length is twice the preparation work. Along
any finite prefix, two half-open bands count every crossing with multiplicity.
-/

namespace AtlasWhitebox.RDT.LoadWallFlux

open VerificationKernel.Mechanics.Recovered
open VerificationKernel.Mechanics.Recovered.DPRSharedBus VerificationKernel.Mechanics.Recovered.DPRWorkBudget
open MeasureTheory
open scoped BigOperators
noncomputable section

variable {I : Type*} [Fintype I]

def wall (q : I → DCELLParent.Q) : ℝ := threshold (Fintype.card I) (image q)

def band (a b u : ℝ) : ℝ := if a ≤ u ∧ u < b then 1 else 0

def stepCross (p q : I → DCELLParent.Q) (u : ℝ) : ℝ :=
  if sourceSelect p (0,u) ≠ sourceSelect q (0,u) then 1 else 0

def crossings (q : ℕ → I → DCELLParent.Q) (n : ℕ) (u : ℝ) : ℝ :=
  ∑ t ∈ Finset.range n, stepCross (q t) (q (t+1)) u

private theorem select_probe (p : I → DCELLParent.Q) (u : ℝ) :
    sourceSelect p (0,u) = decide (u < wall p) := by
  apply Bool.eq_iff_iff.mpr
  simp [select_image, select_iff, wall, threshold]

/-- All tie endpoints follow the original zero-first source selector. -/
theorem stepCross_eq_band (p q : I → DCELLParent.Q) (u : ℝ) :
    stepCross p q u = band (min (wall p) (wall q)) (max (wall p) (wall q)) u := by
  simp only [stepCross, select_probe, band, min_le_iff, lt_max_iff]
  by_cases hp : u < wall p <;> by_cases hq : u < wall q
  all_goals simp_all
  all_goals grind

private theorem band_eq_indicator (a b : ℝ) :
    band a b = (Set.Ico a b).indicator (fun _ : ℝ => (1:ℝ)) := by
  funext x
  simp [band, Set.indicator_apply]

private theorem band_integrable (a b : ℝ) : Integrable (band a b) := by
  rw [band_eq_indicator, integrable_indicator_iff measurableSet_Ico]
  exact integrableOn_const (by simp [Real.volume_Ico])

private theorem integral_band {a b : ℝ} (h : a ≤ b) : (∫ u, band a b u) = b-a := by
  rw [band_eq_indicator, integral_indicator_const (1:ℝ) measurableSet_Ico, Real.volume_real_Ico_of_le h,
    smul_eq_mul, mul_one]

private theorem stepCross_integrable (p q : I → DCELLParent.Q) : Integrable (stepCross p q) := by
  rw [funext (stepCross_eq_band p q)]
  exact band_integrable ..

/-- The complete source field swept in one step has load length twice its
actual preparation work, for either direction of wall motion. -/
theorem step_flux_work (p : I → DCELLParent.Q) (l : DCELLParent.Load) :
    (∫ u, stepCross p (fine.step p l) u) = 2 * ((fine.out p l).2.2 : ℝ) := by
  rw [funext (stepCross_eq_band p (fine.step p l)), integral_band (min_le_max ..),
    max_sub_min_eq_abs]
  have h := source_threshold_work p l
  change wall (fine.step p l) - wall p = _ at h
  rw [h]
  split <;> simp [abs_mul]

/-- Exact coarea/work and the state-dependent and sharp universal budgets. -/
theorem source_load_wall_flux_work (q : ℕ → I → DCELLParent.Q) (loads : ℕ → DCELLParent.Load)
    (hs : ∀ t, q (t+1) = fine.step (q t) (loads t)) (n : ℕ) :
    (∫ u, crossings q n u) = 2 * (∑ t ∈ Finset.range n, ((fine.out (q t) (loads t)).2.2 : ℝ)) ∧
    (∫ u, crossings q n u) ≤ 2 * (potential (image (q 0)) : ℝ) ∧
    (∫ u, crossings q n u) ≤ 6 * (Fintype.card I : ℝ) := by
  have heq : (∫ u, crossings q n u) = _ := calc
    (∫ u, crossings q n u) = ∑ t ∈ Finset.range n, ∫ u, stepCross (q t) (q (t+1)) u :=
      integral_finsetSum _ (fun t _ => stepCross_integrable (q t) (q (t+1)))
    _ = 2 * (∑ t ∈ Finset.range n, ((fine.out (q t) (loads t)).2.2 : ℝ)) := by
      simp_rw [hs, step_flux_work, Finset.mul_sum]
  refine ⟨heq, ?_, ?_⟩ <;> rw [heq]
  · exact mul_le_mul_of_nonneg_left (by exact_mod_cast actual_prefix_bound q loads hs n) (by norm_num)
  · have h : (∑ t ∈ Finset.range n, ((fine.out (q t) (loads t)).2.2 : ℝ)) ≤ 3 * (Fintype.card I : ℝ) :=
      by exact_mod_cast actual_prefix_coarse q loads hs n
    linarith

private theorem arrival_prepared (p : I → DCELLParent.Q) (l : DCELLParent.Load) :
    (image (fine.step p l)).1 = 2*(image (fine.step p l)).2 := by
  rw [step_image]
  change (nextCounts _ _).1 = 2*(nextCounts _ _).2
  unfold nextCounts
  split <;> simp

private theorem wall_nonincreasing_after_arrival (q : ℕ → I → DCELLParent.Q) (loads : ℕ → DCELLParent.Load)
    (hs : ∀ t, q (t+1) = fine.step (q t) (loads t)) (t : ℕ) :
    wall (q (t+2)) ≤ wall (q (t+1)) := by
  have hp : (image (q (t+1))).1 = 2*(image (q (t+1))).2 := by rw [hs t]; exact arrival_prepared ..
  suffices hh : (image (q (t+2))).1 ≤ (image (q (t+1))).1 by
    unfold wall threshold
    gcongr
  rw [hs (t+1),step_image]
  change (nextCounts _ _).1 ≤ _
  unfold nextCounts
  split <;> simp [hp]

private theorem band_split {a b c : ℝ} (hab : a ≤ b) (hbc : b ≤ c) (u : ℝ) :
    band a b u + band b c u = band a c u := by
  unfold band
  split_ifs <;> norm_num <;> grind

private theorem first_cross (p q : I → DCELLParent.Q) (u : ℝ) :
    stepCross p q u = band (wall p) (max (wall p) (wall q)) u +
      band (wall q) (max (wall p) (wall q)) u := by
  rw [stepCross_eq_band]
  rcases le_total (wall p) (wall q) with h | h <;> simp [h,band]

private theorem wall_le_peak (q : ℕ → I → DCELLParent.Q) (loads : ℕ → DCELLParent.Load)
    (hs : ∀ t, q (t+1) = fine.step (q t) (loads t)) (r : ℕ) :
    wall (q (r+1)) ≤ max (wall (q 0)) (wall (q 1)) := by
  induction r with
  | zero => exact le_max_right ..
  | succ r ih => exact (wall_nonincreasing_after_arrival q loads hs r).trans ih

/-- Exact crossing multiplicity on every load in an arbitrary finite driven
prefix. The peak is attained before the second update. -/
theorem source_exact_wall_crossing_spectrum (q : ℕ → I → DCELLParent.Q) (loads : ℕ → DCELLParent.Load)
    (hs : ∀ t, q (t+1) = fine.step (q t) (loads t)) (n : ℕ) (u : ℝ) :
    let H := if n = 0 then wall (q 0) else max (wall (q 0)) (wall (q 1))
    crossings q n u = band (wall (q 0)) H u + band (wall (q n)) H u := by
  have mono := wall_nonincreasing_after_arrival q loads hs
  cases n with
  | zero =>
    have hh : ¬ (wall (q 0) ≤ u ∧ u < wall (q 0)) := fun h => (not_lt_of_ge h.1) h.2
    simp [crossings,band,hh]
  | succ r =>
    simp only [Nat.succ_ne_zero, if_false]
    induction r with
    | zero => simpa [crossings] using first_cross (q 0) (q 1) u
    | succ r ih =>
      change crossings q (r+1+1) u = _
      rw [show crossings q (r+1+1) u = crossings q (r+1) u + stepCross (q (r+1)) (q (r+2)) u from
        Finset.sum_range_succ .., ih, stepCross_eq_band, min_eq_right (mono r), max_eq_left (mono r)]
      rw [add_assoc, add_comm (band (wall (q (r+1))) _ u), band_split (mono r) (wall_le_peak q loads hs r)]

/-- Twice-crossed loads are exactly the load band missed by comparing only the
initial and final winner fields. -/
theorem recrossing_excess (q : ℕ → I → DCELLParent.Q) (loads : ℕ → DCELLParent.Load)
    (hs : ∀ t, q (t+1) = fine.step (q t) (loads t)) (n : ℕ) (u : ℝ) :
    let H := if n = 0 then wall (q 0) else max (wall (q 0)) (wall (q 1))
    crossings q n u = stepCross (q 0) (q n) u + 2 * band (max (wall (q 0)) (wall (q n))) H u := by
  intro H
  have h₀ : wall (q 0) ≤ H := by cases n <;> simp [H]
  have hn : wall (q n) ≤ H := by
    cases n with
    | zero => simp [H]
    | succ r => exact wall_le_peak q loads hs r
  have hc : crossings q n u = band (wall (q 0)) H u + band (wall (q n)) H u :=
    source_exact_wall_crossing_spectrum q loads hs n u
  rw [hc,stepCross_eq_band]
  rcases le_total (wall (q 0)) (wall (q n)) with h | h
  · rw [min_eq_left h, max_eq_right h, ←band_split h hn u]
    ring
  · rw [min_eq_right h, max_eq_left h, ←band_split h h₀ u]
    ring

/-- A real fine-source trajectory attaining the maximum flux. The top half
of its swept load interval changes winner twice and its lower half once. -/
theorem all_mixed_double_crossing_and_sharp_integral :
    let m := Fintype.card I
    let q₀ : I → DCELLParent.Q := fun _ => (true,false)
    let q₁ := fine.step q₀ (onLoad m)
    let q₂ := fine.step q₁ offLoad
    let C := fun u => stepCross q₀ q₁ u + stepCross q₁ q₂ u
    (∀ u, C u = band (-2*(m:ℝ)) 0 u + band (-4*(m:ℝ)) 0 u) ∧ (∫ u, C u) = 6*(m:ℝ) := by
  intro m q₀ q₁ q₂ C
  have hi₀ : image q₀ = (m,m) := by
    simp [q₀,m,image,counts,total,active,modes,DCELLParent.mode,alive]
  have hi₁ : image q₁ = (2*m,m) := by
    change image (fine.step q₀ (onLoad m)) = _
    rw [step_image]
    change nextCounts (image q₀) (select m (image q₀) (onLoad m)) = _
    rw [select_on,hi₀]
    rfl
  have hi₂ : image q₂ = (0,0) := by
    change image (fine.step q₁ offLoad) = _
    rw [step_image]
    change nextCounts (image q₁) (select m (image q₁) offLoad) = _
    rw [select_off m (image q₁) (counts_valid (modes q₁))]
    rfl
  have hw₀ : wall q₀ = -2*(m:ℝ) := by simp [wall,threshold,hi₀,m]; ring
  have hw₁ : wall q₁ = 0 := by simp [wall,threshold,hi₁,m]; ring
  have hw₂ : wall q₂ = -4*(m:ℝ) := by simp [wall,threshold,hi₂,m]
  have hm₂ : -2*(m:ℝ) ≤ 0 := by linarith [Nat.cast_nonneg (α := ℝ) m]
  have hm₄ : -4*(m:ℝ) ≤ 0 := by linarith [Nat.cast_nonneg (α := ℝ) m]
  have hc (u : ℝ) : C u = band (-2*(m:ℝ)) 0 u + band (-4*(m:ℝ)) 0 u := by
    simp only [C, stepCross_eq_band, hw₀, hw₁, hw₂, min_eq_left hm₂, max_eq_right hm₂,
      min_eq_right hm₄, max_eq_left hm₄]
  refine ⟨hc, ?_⟩
  rw [funext hc, integral_add (band_integrable ..) (band_integrable ..), integral_band hm₂, integral_band hm₄]
  ring

end
end AtlasWhitebox.RDT.LoadWallFlux
