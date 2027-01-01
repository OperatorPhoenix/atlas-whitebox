import Mathlib
import AtlasWhitebox.DecisionContracts.ReadoutConvexity
import AtlasWhitebox.SwiGLU.QuadraticHyperboloidCurvature

/-!
# Sharp Flat-Polyhedral vs. Curved-Hyperboloid Contrast

Sub-module 4 of `AtlasWhitebox.Superposition.TropicalPiecewiseLinearRegions`.
Proves convexity/closedness/openness of ReLU sign cells for arbitrary bias and contrasts this
with Pre-Norm hyperboloid convexity shattering (`flat_vs_hyperboloid_contrast`) plus its concrete
`ℝ²` witness.
-/

set_option autoImplicit false

namespace AtlasWhitebox.Superposition.TropicalPiecewiseLinearRegions

open VerificationKernel.Mechanics.Recovered
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.SwiGLU.QuadraticHyperboloidCurvature

section FlatVsHyperboloid

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Closed ReLU sign cell `{x : E | ∀ i, σ i ⇒ 0 ≤ ⟨w_i, x⟩ + b_i ∧ ¬σ i ⇒ ⟨w_i, x⟩ + b_i ≤ 0}`. -/
def reluSignCell {m : ℕ} (w : Fin m → E) (b : Fin m → ℝ) (σ : Fin m → Bool) : Set E :=
  {x : E | ∀ i : Fin m, if σ i then 0 ≤ inner ℝ (w i) x + b i else inner ℝ (w i) x + b i ≤ 0}

/-- Strict open ReLU sign cell `{x : E | ∀ i, σ i ⇒ 0 < ⟨w_i, x⟩ + b_i ∧ ¬σ i ⇒ ⟨w_i, x⟩ + b_i < 0}`. -/
def reluStrictSignCell {m : ℕ} (w : Fin m → E) (b : Fin m → ℝ) (σ : Fin m → Bool) : Set E :=
  {x : E | ∀ i : Fin m, if σ i then 0 < inner ℝ (w i) x + b i else inner ℝ (w i) x + b i < 0}

private theorem affine_convex_comb (w : E) (b : ℝ) {x y : E} {α β : ℝ} (hαβ : α + β = 1) :
    inner ℝ w (α • x + β • y) + b =
      α * (inner ℝ w x + b) + β * (inner ℝ w y + b) := by
  rw [inner_add_right, real_inner_smul_right, real_inner_smul_right]
  calc α * inner ℝ w x + β * inner ℝ w y + b
      = α * inner ℝ w x + β * inner ℝ w y + (α + β) * b := by rw [hαβ, one_mul]
    _ = α * (inner ℝ w x + b) + β * (inner ℝ w y + b) := by ring

/-- Every closed ReLU activation cell is convex for EVERY bias vector `b`. -/
theorem reluSignCell_convex {m : ℕ} (w : Fin m → E) (b : Fin m → ℝ) (σ : Fin m → Bool) :
    Convex ℝ (reluSignCell w b σ) := fun x hx y hy α β hα hβ hαβ i => by
  have hxi := hx i; have hyi := hy i
  cases hσ : σ i <;> simp only [hσ, Bool.false_eq_true, ↓reduceIte] at hxi hyi ⊢ <;>
    (rw [affine_convex_comb (w i) (b i) hαβ]; nlinarith)

/-- Every closed ReLU activation cell is topologically closed for EVERY bias vector `b`. -/
theorem reluSignCell_isClosed {m : ℕ} (w : Fin m → E) (b : Fin m → ℝ) (σ : Fin m → Bool) :
    IsClosed (reluSignCell w b σ) := by
  have hset : reluSignCell w b σ =
      ⋂ i : Fin m, {x : E | if σ i then 0 ≤ inner ℝ (w i) x + b i else inner ℝ (w i) x + b i ≤ 0} := by
    ext x; simp [reluSignCell]
  rw [hset]
  refine isClosed_iInter fun i => ?_
  have hcont : Continuous (fun x : E => inner ℝ (w i) x + b i) :=
    (continuous_const.inner continuous_id).add continuous_const
  cases σ i <;> simp only [Bool.false_eq_true, ↓reduceIte]
  · exact isClosed_le hcont continuous_const
  · exact isClosed_le continuous_const hcont

/-- Every strict open ReLU activation cell is convex for EVERY bias vector `b`. -/
theorem reluStrictSignCell_convex {m : ℕ} (w : Fin m → E) (b : Fin m → ℝ) (σ : Fin m → Bool) :
    Convex ℝ (reluStrictSignCell w b σ) := fun x hx y hy α β hα hβ hαβ i => by
  have hxi := hx i; have hyi := hy i
  cases hσ : σ i <;> simp only [hσ, Bool.false_eq_true, ↓reduceIte] at hxi hyi ⊢
  · rw [affine_convex_comb (w i) (b i) hαβ]
    rcases eq_or_lt_of_le hα with rfl | hαp
    · rw [show β = 1 by linarith]; linarith
    · nlinarith
  · rw [affine_convex_comb (w i) (b i) hαβ]
    rcases eq_or_lt_of_le hα with rfl | hαp
    · rw [show β = 1 by linarith]; linarith
    · nlinarith

/-- Every strict open ReLU activation cell is topologically open for EVERY bias vector `b`. -/
theorem reluStrictSignCell_isOpen {m : ℕ} (w : Fin m → E) (b : Fin m → ℝ) (σ : Fin m → Bool) :
    IsOpen (reluStrictSignCell w b σ) := by
  have hset : reluStrictSignCell w b σ =
      ⋂ i : Fin m, {x : E | if σ i then 0 < inner ℝ (w i) x + b i else inner ℝ (w i) x + b i < 0} := by
    ext x; simp [reluStrictSignCell]
  rw [hset]
  refine isOpen_iInter_of_finite fun i => ?_
  have hcont : Continuous (fun x : E => inner ℝ (w i) x + b i) :=
    (continuous_const.inner continuous_id).add continuous_const
  cases σ i <;> simp only [Bool.false_eq_true, ↓reduceIte]
  · exact isOpen_lt hcont continuous_const
  · exact isOpen_lt continuous_const hcont

/-- Every strict affine half-space `{x : E | 0 < ⟨w, x⟩ + b}` is convex for EVERY bias `b`. -/
theorem affineHalfspace_convex (w : E) (b : ℝ) :
    Convex ℝ {x : E | 0 < inner ℝ w x + b} := by
  have heq : {x : E | 0 < inner ℝ w x + b} =
      reluStrictSignCell (fun _ : Fin 1 => w) (fun _ : Fin 1 => b) (fun _ => true) := by
    ext x; simp [reluStrictSignCell]
  rw [heq]; exact reluStrictSignCell_convex _ _ _

omit [InnerProductSpace ℝ E] in
/-- Positive vertex normal curvature in the active biased Pre-Norm regime `0 < |b| < ‖w‖ √D`. -/
theorem vertexCurvature_pos_of_active {D eps b : ℝ} {w : E}
    (hD : 0 < D) (heps : 0 < eps) (hb0 : b ≠ 0) (hact : |b| < ‖w‖ * Real.sqrt D) :
    0 < vertexCurvature D eps w b := by
  have hden : 0 < D * ‖w‖ ^ 2 - b ^ 2 := by
    have h1 := sq_lt_sq' (by linarith [abs_nonneg b]) hact
    rw [sq_abs, mul_pow, Real.sq_sqrt hD.le] at h1; linarith
  unfold vertexCurvature
  exact div_pos (abs_pos.mpr hb0) (Real.sqrt_pos.mpr (mul_pos (mul_pos heps hD) hden))

/-- **Sharp Flat-Polyhedral vs. Curved-Hyperboloid Contrast (`flat_vs_hyperboloid_contrast`):**
In any real inner-product space `E` of dimension `≥ 2` (witnessed by `w ≠ 0` and unit orthogonal
`u ⊥ w`) with active positive bias `0 < b < ‖w‖ √D`:
1. **Flat ReLU / Tropical Polyhedral Permanence:** the unnormalized strict ReLU active region
   `{x | 0 < ⟨w, x⟩ + b}` AND its flat hyperplane boundary `{x | ⟨w, x⟩ + b = 0}` are BOTH convex
   for ALL `b`.
2. **Curved Pre-Norm Hyperboloid Shattering:** the Pre-Norm active region
   `{x | 0 < NormalizedRegionLift.read D eps w b x}` is **STRICTLY NON-CONVEX**, with an explicit
   midpoint-flip pair `(x₁, x₂)` (both strictly active, midpoint strictly inactive).
3. **Strict Hyperboloid Curvature & Non-Flat Boundary:** its boundary is NOT a flat hyperplane
   through the origin, its unique minimum-norm apex lies at strictly positive distance
   `0 < apexRadius D eps w b`, and its vertex normal curvature is strictly positive
   `0 < vertexCurvature D eps w b`. -/
theorem flat_vs_hyperboloid_contrast {D eps b : ℝ} {w u : E}
    (hD : 0 < D) (heps : 0 < eps) (hb0 : 0 < b) (hb : b < ‖w‖ * Real.sqrt D)
    (hu : ‖u‖ = 1) (hwu : inner ℝ w u = 0) :
    Convex ℝ {x : E | 0 < inner ℝ w x + b} ∧
    Convex ℝ {x : E | inner ℝ w x + b = 0} ∧
    ¬ Convex ℝ {x : E | 0 < NormalizedRegionLift.read D eps w b x} ∧
    (∃ x₁ x₂ : E,
      0 < NormalizedRegionLift.read D eps w b x₁ ∧
      0 < NormalizedRegionLift.read D eps w b x₂ ∧
      NormalizedRegionLift.read D eps w b ((1 / 2 : ℝ) • x₁ + (1 / 2 : ℝ) • x₂) < 0) ∧
    {x : E | NormalizedRegionLift.read D eps w b x = 0} ≠ {x : E | inner ℝ w x = 0} ∧
    0 < apexRadius D eps w b ∧
    0 < vertexCurvature D eps w b := by
  have hwn_pos : 0 < ‖w‖ := pos_of_mul_pos_left (lt_trans hb0 hb) (Real.sqrt_pos.mpr hD).le
  have hw0 : w ≠ 0 := norm_ne_zero_iff.mp hwn_pos.ne'
  let e : E := ‖w‖⁻¹ • w
  have he : ‖e‖ = 1 := by
    dsimp only [e]
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hwn_pos), inv_mul_cancel₀ hwn_pos.ne']
  have heu : inner ℝ e u = 0 := by dsimp only [e]; rw [real_inner_smul_left, hwu, mul_zero]
  have hset_eq : {x : E | 0 < NormalizedRegionLift.read D eps w b x} =
      {x : E | 0 < NormalizedReadBall.read D eps ‖w‖ b e x} := by
    ext x; simp only [Set.mem_setOf_eq]; rw [prenormRead_eq_normalizedReadBall D eps hw0 b x]
  have hact : |b| < ‖w‖ * Real.sqrt D := by rwa [abs_of_pos hb0]
  refine ⟨affineHalfspace_convex w b, ?_, ?_, ?_, ?_,
    apexRadius_pos hD heps hb0.ne' hact,
    vertexCurvature_pos_of_active hD heps hb0.ne' hact⟩
  · intro x hx y hy α β _ _ hαβ
    simp only [Set.mem_setOf_eq] at hx hy ⊢
    rw [affine_convex_comb w b hαβ, hx, hy]; ring
  · rw [hset_eq, prenorm_strict_region_convex_iff hD heps hwn_pos he hu heu]
    rintro (h1 | h2) <;> linarith
  · obtain ⟨x₁, x₂, hx₁, hx₂, hmid⟩ :=
      prenorm_midpoint_flips_of_pos_bias hD heps hwn_pos hb0 hb he hu heu
    refine ⟨x₁, x₂, ?_, ?_, ?_⟩ <;> rwa [prenormRead_eq_normalizedReadBall D eps hw0 b]
  · intro heq; exact hb0.ne' ((prenormRead_boundary_eq_hyperplane_iff hD heps w b).mp heq)

/-- **Non-Vacuous Concrete `ℝ²` Witness (`flat_vs_hyperboloid_contrast_euclidean2`):**
Instantiates `flat_vs_hyperboloid_contrast` on `EuclideanSpace ℝ (Fin 2)` with
`D = 2, ε = 1, b = 1, w = e₀, u = e₁`, confirming all hypotheses are simultaneously satisfiable. -/
theorem flat_vs_hyperboloid_contrast_euclidean2 :
    let w : EuclideanSpace ℝ (Fin 2) := EuclideanSpace.single 0 1
    Convex ℝ {x : EuclideanSpace ℝ (Fin 2) | 0 < inner ℝ w x + 1} ∧
    ¬ Convex ℝ {x : EuclideanSpace ℝ (Fin 2) | 0 < NormalizedRegionLift.read 2 1 w 1 x} ∧
    0 < apexRadius 2 1 w 1 ∧
    0 < vertexCurvature 2 1 w 1 := by
  let w : EuclideanSpace ℝ (Fin 2) := EuclideanSpace.single 0 1
  let u : EuclideanSpace ℝ (Fin 2) := EuclideanSpace.single 1 1
  have hw_norm : ‖w‖ = 1 := by simp [w, EuclideanSpace.single, PiLp.norm_single]
  have hu_norm : ‖u‖ = 1 := by simp [u, EuclideanSpace.single, PiLp.norm_single]
  have hwu : inner ℝ w u = 0 := by
    dsimp only [w, u]; rw [EuclideanSpace.inner_single_left]; simp [EuclideanSpace.single]
  have hb : (1 : ℝ) < ‖w‖ * Real.sqrt 2 := by
    rw [hw_norm, one_mul]
    have hsq : (1 : ℝ) ^ 2 < (Real.sqrt 2) ^ 2 := by
      rw [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]; norm_num
    nlinarith [Real.sqrt_nonneg 2]
  have hmain := flat_vs_hyperboloid_contrast
    (D := 2) (eps := 1) (b := 1) (w := w) (u := u)
    (by norm_num) (by norm_num) (by norm_num) hb hu_norm hwu
  exact ⟨hmain.1, hmain.2.2.1, hmain.2.2.2.2.2.1, hmain.2.2.2.2.2.2⟩

end FlatVsHyperboloid

end AtlasWhitebox.Superposition.TropicalPiecewiseLinearRegions
