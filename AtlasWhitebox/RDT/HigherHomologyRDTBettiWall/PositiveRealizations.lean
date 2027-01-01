import AtlasWhitebox.RDT.HigherHomologyRDTBettiWall.ConvexHoleImpossibility
import AtlasWhitebox.RDT.CertifiedCoverNerve
import AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear

/-!
# Positive Realizations — Degree-2 Quadratic / Pearce & 1-Layer 4-Neuron ReLU Annuli

Sub-module 4 of `AtlasWhitebox.RDT.HigherHomologyRDTBettiWall`.
Constructs two finite positive realizations of `H₁`-obstructed annular decision cells:
1. A 3-class degree-2 Pearce bilinear classifier realizing `euclidAnnulus r₁ r₂`.
2. A 3-class 1-hidden-layer 4-neuron ReLU MLP realizing `diamondAnnulus r₁ r₂`, intertwined with
   `boxAnnulus r₁ r₂` via the 45° linear homeomorphism `rot45Homeomorph`.
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.HigherHomologyRDTBettiWall

open EconomicNetworks.Hodge.DiscreteHodge
open AtlasWhitebox.RDT.CertifiedCoverNerve
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear

section PositiveRealizations

private theorem pi_fin2_norm_eq' (x : Fin 2 → ℝ) : ‖x‖ = max |x 0| |x 1| := by
  rw [Pi.norm_def]
  have huniv : (Finset.univ : Finset (Fin 2)) = {0, 1} := by decide
  have h1 : (Finset.univ.sup (fun i : Fin 2 => ‖x i‖₊) : NNReal) = max ‖x 0‖₊ ‖x 1‖₊ := by
    rw [huniv, Finset.sup_insert, Finset.sup_singleton]
  rw [h1, NNReal.coe_max, coe_nnnorm, coe_nnnorm, Real.norm_eq_abs, Real.norm_eq_abs]

/-- 3-class degree-2 quadratic / Pearce bilinear logits on `EuclideanSpace ℝ (Fin 2)` whose
strict-winner cell for class `1` is **identically `euclidAnnulus r₁ r₂`**:
- class `0` (inner disk): `r₁² - ‖x‖²`
- class `1` (annular ring): `0`
- class `2` (outer exterior): `‖x‖² - r₂²` -/
noncomputable def quadAnnulusLogit (r₁ r₂ : ℝ) : Fin 3 → EuclideanSpace ℝ (Fin 2) → ℝ
  | ⟨0, _⟩ => fun x => r₁ ^ 2 - ‖x‖ ^ 2
  | ⟨1, _⟩ => fun _ => 0
  | ⟨2, _⟩ => fun x => ‖x‖ ^ 2 - r₂ ^ 2

/-- Exact 2-neuron symmetric Pearce bilinear realization (`SwiGLUEvenBilinear.bilinearMLP`) of
`‖x‖²` on `EuclideanSpace ℝ (Fin 2)`. -/
theorem euclidNormSq_eq_pearce_two_neuron (x : EuclideanSpace ℝ (Fin 2)) :
    ‖x‖ ^ 2 =
      bilinearMLP (Finset.univ : Finset (Fin 2))
        (fun i => EuclideanSpace.single i (1 : ℝ))
        (fun i => EuclideanSpace.single i (1 : ℝ))
        (fun _ => (1 : ℝ)) x := by
  unfold bilinearMLP bilinearUnit
  rw [EuclideanSpace.norm_sq_eq, Fin.sum_univ_two, Fin.sum_univ_two]
  simp [EuclideanSpace.inner_single_left, Real.norm_eq_abs, sq]

/-- **Exact Degree-2 Quadratic / Pearce Realization of `euclidAnnulus r₁ r₂`:**
For ALL `0 < r₁ < r₂` and ALL `x : EuclideanSpace ℝ (Fin 2)`,
`x ∈ euclidAnnulus r₁ r₂ ↔ CertifiedCoverNerve.IsStrictWinner (quadAnnulusLogit r₁ r₂) 1 x`! -/
theorem euclidAnnulus_eq_quad_strictWinner {r₁ r₂ : ℝ} (hr₁ : 0 < r₁) (hr : r₁ < r₂)
    (x : EuclideanSpace ℝ (Fin 2)) :
    x ∈ euclidAnnulus r₁ r₂ ↔ IsStrictWinner (quadAnnulusLogit r₁ r₂) 1 x := by
  have hr₂ : 0 < r₂ := lt_trans hr₁ hr
  have hnx : 0 ≤ ‖x‖ := norm_nonneg x
  constructor
  · intro hx j hj
    fin_cases j
    · simp only [quadAnnulusLogit]; nlinarith [hx.1]
    · exact absurd rfl hj
    · simp only [quadAnnulusLogit]; nlinarith [hx.2]
  · intro hwin
    have h0 : r₁ ^ 2 - ‖x‖ ^ 2 < 0 := hwin 0 (by decide)
    have h2 : ‖x‖ ^ 2 - r₂ ^ 2 < 0 := hwin 2 (by decide)
    exact ⟨by nlinarith, by nlinarith⟩

/-- **Complete Quadratic-vs-Linear `H₁` Annulus Realizability Separation (`quadAnnulus_realizes_h1_annulus`):**
For every `0 < r₁` and `√2 · r₁ < r₂`, `euclidAnnulus r₁ r₂` is:
1. Realized identically as the strict-winner cell of the 3-class degree-2 Pearce/quadratic classifier
   `quadAnnulusLogit r₁ r₂`;
2. Path-connected (`β₀ = 1`, invisible to `H₀`);
3. Impossible for ANY linear `StrictGreedyCell` or `ClosedGreedyCell`;
4. Equipped with 4 convex open slices covering `euclidAnnulus (√2 · r₁) r₂` whose Čech nerve is the
   hollow 4-cycle `C₄` with nontrivial `H₁` cocycle! -/
theorem quadAnnulus_realizes_h1_annulus {r₁ r₂ : ℝ} (hr₁ : 0 < r₁)
    (hr : Real.sqrt 2 * r₁ < r₂) :
    ({x : EuclideanSpace ℝ (Fin 2) | IsStrictWinner (quadAnnulusLogit r₁ r₂) 1 x} =
        euclidAnnulus r₁ r₂) ∧
    IsPathConnected (euclidAnnulus r₁ r₂) ∧
    (∀ (K : Type) (a : K → EuclideanSpace ℝ (Fin 2)) (c : K → ℝ) (k : K),
      StrictGreedyCell a c k ≠ euclidAnnulus r₁ r₂ ∧
      ClosedGreedyCell a c k ≠ euclidAnnulus r₁ r₂) ∧
    (euclidAnnulus (Real.sqrt 2 * r₁) r₂ ⊆ ⋃ i : Fin 4, euclidAnnulusChart r₁ r₂ i) ∧
    IsHollowCycleNerve (by decide : 0 < 4) (euclidAnnulusChart r₁ r₂) ∧
    ¬ IsExact (cycleGraph 4 (by decide)) (fun _ => (1 : ℝ)) := by
  have hr12 : r₁ < r₂ := by
    have h1lt : (1 : ℝ) < Real.sqrt 2 := by rw [Real.lt_sqrt (by norm_num : (0 : ℝ) ≤ 1)]; norm_num
    nlinarith
  have hnerve := euclidAnnulusChart_isHollowCycleNerve hr₁ hr
  exact ⟨Set.ext fun x => (euclidAnnulus_eq_quad_strictWinner hr₁ hr12 x).symm,
    euclidAnnulus_isPathConnected hr₁ hr12,
    fun _ a c k => ⟨euclidAnnulus_not_strictGreedyCell a c k hr₁ hr12,
      euclidAnnulus_not_closedGreedyCell a c k hr₁ hr12⟩,
    euclidAnnulusChart_covers_subAnnulus hr₁, hnerve,
    (hollow_cycle_nerve_h1_obstruction (le_refl 4) hnerve).2.1⟩

/-- 1-hidden-layer 4-neuron ReLU realization of the 2-D `L₁` norm `|x 0| + |x 1|`. -/
noncomputable def reluL1Norm (x : Fin 2 → ℝ) : ℝ :=
  max 0 (x 0) + max 0 (-x 0) + max 0 (x 1) + max 0 (-x 1)

theorem reluL1Norm_eq_abs_add (x : Fin 2 → ℝ) :
    reluL1Norm x = |x 0| + |x 1| := by
  unfold reluL1Norm
  have habs : ∀ t : ℝ, max 0 t + max 0 (-t) = |t| := fun t => by
    rcases le_total 0 t with ht | ht
    · rw [max_eq_right ht, max_eq_left (by linarith), abs_of_nonneg ht]; ring
    · rw [max_eq_left ht, max_eq_right (by linarith), abs_of_nonpos ht]; ring
  linarith [habs (x 0), habs (x 1)]

/-- Exact 45° `L₁`–`L∞` identity: `|a| + |b| = max |a + b| |a - b|`. -/
theorem abs_add_eq_max_rot (a b : ℝ) :
    |a| + |b| = max |a + b| |a - b| := by
  rcases le_total 0 a with ha | ha <;> rcases le_total 0 b with hb | hb
  · rw [abs_of_nonneg ha, abs_of_nonneg hb,
      max_eq_left (by rw [abs_of_nonneg (by linarith : 0 ≤ a + b)]; exact abs_le.mpr ⟨by linarith, by linarith⟩),
      abs_of_nonneg (by linarith : 0 ≤ a + b)]
  · rw [abs_of_nonneg ha, abs_of_nonpos hb,
      max_eq_right (by rw [abs_of_nonneg (by linarith : 0 ≤ a - b)]; exact abs_le.mpr ⟨by linarith, by linarith⟩),
      abs_of_nonneg (by linarith : 0 ≤ a - b)]; ring
  · rw [abs_of_nonpos ha, abs_of_nonneg hb,
      max_eq_right (by rw [abs_of_nonpos (by linarith : a - b ≤ 0)]; exact abs_le.mpr ⟨by linarith, by linarith⟩),
      abs_of_nonpos (by linarith : a - b ≤ 0)]; ring
  · rw [abs_of_nonpos ha, abs_of_nonpos hb,
      max_eq_left (by rw [abs_of_nonpos (by linarith : a + b ≤ 0)]; exact abs_le.mpr ⟨by linarith, by linarith⟩),
      abs_of_nonpos (by linarith : a + b ≤ 0)]; ring

/-- 2-D `L₁` (diamond) annulus `{x : Fin 2 → ℝ | r₁ < reluL1Norm x ∧ reluL1Norm x < r₂}`. -/
def diamondAnnulus (r₁ r₂ : ℝ) : Set (Fin 2 → ℝ) :=
  {x : Fin 2 → ℝ | r₁ < reluL1Norm x ∧ reluL1Norm x < r₂}

/-- 3-class 1-hidden-layer 4-neuron ReLU classifier realizing `diamondAnnulus r₁ r₂`. -/
noncomputable def reluAnnulusLogit (r₁ r₂ : ℝ) : Fin 3 → (Fin 2 → ℝ) → ℝ
  | ⟨0, _⟩ => fun x => r₁ - reluL1Norm x
  | ⟨1, _⟩ => fun _ => 0
  | ⟨2, _⟩ => fun x => reluL1Norm x - r₂

/-- Explicit linear 45° homeomorphism `(x₀, x₁) ↦ (x₀ + x₁, x₀ - x₁)` intertwining `diamondAnnulus`
and `boxAnnulus`. -/
noncomputable def rot45Homeomorph : (Fin 2 → ℝ) ≃ₜ (Fin 2 → ℝ) where
  toFun := fun x => ![x 0 + x 1, x 0 - x 1]
  invFun := fun y => ![(y 0 + y 1) / 2, (y 0 - y 1) / 2]
  left_inv := fun x => funext fun i => by fin_cases i <;> simp
  right_inv := fun y => funext fun i => by fin_cases i <;> simp <;> ring
  continuous_toFun := continuous_pi fun i => by
    fin_cases i
    · exact Continuous.add (continuous_apply 0) (continuous_apply 1)
    · exact Continuous.sub (continuous_apply 0) (continuous_apply 1)
  continuous_invFun := continuous_pi fun i => by
    fin_cases i
    · exact (Continuous.add (continuous_apply 0) (continuous_apply 1)).div_const 2
    · exact (Continuous.sub (continuous_apply 0) (continuous_apply 1)).div_const 2

private theorem rot45Homeomorph_apply (x : Fin 2 → ℝ) :
    rot45Homeomorph x = ![x 0 + x 1, x 0 - x 1] := rfl

theorem diamondAnnulus_eq_preimage_boxAnnulus (r₁ r₂ : ℝ) :
    diamondAnnulus r₁ r₂ = rot45Homeomorph ⁻¹' boxAnnulus r₁ r₂ := by
  ext x
  simp only [diamondAnnulus, boxAnnulus, normAnnulus, Set.mem_preimage, Set.mem_setOf_eq,
    pi_fin2_norm_eq', rot45Homeomorph_apply, Matrix.cons_val_zero, Matrix.cons_val_one,
    reluL1Norm_eq_abs_add, abs_add_eq_max_rot]

theorem diamondAnnulus_eq_relu_strictWinner (r₁ r₂ : ℝ) (x : Fin 2 → ℝ) :
    x ∈ diamondAnnulus r₁ r₂ ↔ IsStrictWinner (reluAnnulusLogit r₁ r₂) 1 x := by
  constructor
  · intro hx j hj
    fin_cases j
    · simp only [reluAnnulusLogit]; linarith [hx.1]
    · exact absurd rfl hj
    · simp only [reluAnnulusLogit]; linarith [hx.2]
  · intro hwin
    have h0 : r₁ - reluL1Norm x < 0 := hwin 0 (by decide)
    have h2 : reluL1Norm x - r₂ < 0 := hwin 2 (by decide)
    exact ⟨by linarith, by linarith⟩

/-- **Complete 1-Layer 4-Neuron ReLU `H₁` Annulus Theorem (`diamondAnnulus_complete_h1_theorem`):**
For EVERY `0 < r₁ < r₂`, the 1-hidden-layer 4-neuron ReLU decision cell `diamondAnnulus r₁ r₂` is:
1. Realized identically by `reluAnnulusLogit r₁ r₂` (4 ReLU neurons, depth 1);
2. Path-connected (`β₀ = 1`, invisible to `H₀` disconnection) and strictly non-convex;
3. Covered **100% identically** by 4 convex open sets (`rot45Homeomorph ⁻¹' boxAnnulusChart r₁ r₂ i`)
   whose Čech nerve is the exact hollow 4-cycle `C₄` with zero 2-simplices and a non-exact unit
   1-cocycle forcing irreducible harmonic energy `≥ 4`! -/
theorem diamondAnnulus_complete_h1_theorem {r₁ r₂ : ℝ} (hr₁ : 0 < r₁) (hr : r₁ < r₂) :
    let U : Fin 4 → Set (Fin 2 → ℝ) := fun i => rot45Homeomorph ⁻¹' boxAnnulusChart r₁ r₂ i
    ({x : Fin 2 → ℝ | IsStrictWinner (reluAnnulusLogit r₁ r₂) 1 x} = diamondAnnulus r₁ r₂) ∧
    IsPathConnected (diamondAnnulus r₁ r₂) ∧
    ¬ Convex ℝ (diamondAnnulus r₁ r₂) ∧
    (∀ i : Fin 4, IsOpen (U i) ∧ Convex ℝ (U i)) ∧
    (⋃ i : Fin 4, U i) = diamondAnnulus r₁ r₂ ∧
    IsHollowCycleNerve (by decide : 0 < 4) U ∧
    ¬ IsExact (cycleGraph 4 (by decide)) (fun _ => (1 : ℝ)) := by
  intro U
  have hpre_eq_img : ∀ S : Set (Fin 2 → ℝ), rot45Homeomorph ⁻¹' S = rot45Homeomorph.symm '' S :=
    fun S => (rot45Homeomorph.image_symm_eq_preimage S).symm
  have hU_img : U = fun i => rot45Homeomorph.symm '' boxAnnulusChart r₁ r₂ i :=
    funext fun i => hpre_eq_img _
  have hdiam_img : diamondAnnulus r₁ r₂ = rot45Homeomorph.symm '' boxAnnulus r₁ r₂ := by
    rw [diamondAnnulus_eq_preimage_boxAnnulus, hpre_eq_img]
  have hnerve_U : IsHollowCycleNerve (by decide : 0 < 4) U := by
    rw [hU_img]
    exact (hollow_cycle_nerve_homeomorph_iff (by decide : 0 < 4) rot45Homeomorph.symm
      (boxAnnulusChart r₁ r₂)).1.mpr (boxAnnulusChart_isHollowCycleNerve hr₁ hr)
  have hrot_comb : ∀ (x y : Fin 2 → ℝ) (α β : ℝ),
      rot45Homeomorph (α • x + β • y) = α • rot45Homeomorph x + β • rot45Homeomorph y :=
    fun x y α β => funext fun i => by fin_cases i <;> simp [rot45Homeomorph] <;> ring
  refine ⟨Set.ext fun x => (diamondAnnulus_eq_relu_strictWinner r₁ r₂ x).symm,
    hdiam_img ▸ (boxAnnulus_isPathConnected hr₁ hr).image rot45Homeomorph.symm.continuous,
    ?_, fun i => ?_, ?_, hnerve_U, (hollow_cycle_nerve_h1_obstruction (le_refl 4) hnerve_U).2.1⟩
  · intro hconv
    refine boxAnnulus_not_convex hr₁ hr fun y₁ hy₁ y₂ hy₂ α β hα hβ hαβ => ?_
    have hx₁ : rot45Homeomorph.symm y₁ ∈ diamondAnnulus r₁ r₂ := by
      rw [diamondAnnulus_eq_preimage_boxAnnulus]; simpa using hy₁
    have hx₂ : rot45Homeomorph.symm y₂ ∈ diamondAnnulus r₁ r₂ := by
      rw [diamondAnnulus_eq_preimage_boxAnnulus]; simpa using hy₂
    have hmid := hconv hx₁ hx₂ hα hβ hαβ
    rwa [diamondAnnulus_eq_preimage_boxAnnulus, Set.mem_preimage, hrot_comb,
      rot45Homeomorph.apply_symm_apply, rot45Homeomorph.apply_symm_apply] at hmid
  · have hbc := boxAnnulusChart_isOpen_and_convex r₁ r₂ i
    exact ⟨hbc.1.preimage rot45Homeomorph.continuous, fun x hx y hy α β hα hβ hαβ => by
      simp only [U, Set.mem_preimage] at hx hy ⊢; rw [hrot_comb]; exact hbc.2 hx hy hα hβ hαβ⟩
  · rw [hU_img, (hollow_cycle_nerve_homeomorph_iff (by decide : 0 < 4) rot45Homeomorph.symm
      (boxAnnulusChart r₁ r₂)).2, boxAnnulusChart_iUnion_eq hr₁, hdiam_img]

end PositiveRealizations

end AtlasWhitebox.RDT.HigherHomologyRDTBettiWall
