import Mathlib
import AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
import AtlasWhitebox.DecisionContracts.ReadoutConvexity
import AtlasWhitebox.Superposition.TopKRouterPolytope

/-!
# Bias-Free Pre-Norm `UnitSumGate` Residual Antipodal Collapse

Formalizes antipodal probing of bias-free Pre-Norm GLU residual blocks
`B(x) = x + GLU(Γ (C x / √(ε + ‖C x‖² / D)))` for arbitrary linear centering/projection
`C : E →ₗ[ℝ] E` (instantiating Pre-RMSNorm `C = LinearMap.id` and Pre-LayerNorm
`C = orthCenter v` / `meanCenterEuclidean d`), linear gain `Γ : E →ₗ[ℝ] E`, and
`UnitSumGate ψ` (`SwiGLU`, `GeGLU`, `ReGLU`):
- `prenorm_glu_residual_antipodal_collapse`: for `D > 0`, `ε ≥ 0`, `B(x) + B(-x)` cancels the
  residual skip `x`, the gate nonlinearity `ψ`, and the `Real.sqrt` radical, yielding the
  homogeneous quadratic numerator `bilinearMLP s w u d (Γ (C x))` divided by the radial
  denominator `ε + ‖C x‖² / D`.
- Concrete corollaries for Pre-RMSNorm/Pre-LayerNorm SwiGLU, Pre-RMSNorm GeGLU (exact Gaussian
  CDF), and Pre-RMSNorm ReGLU (`max z 0`).
- `prenorm_antipodal_bilinear_clear`, `prenorm_antipodal_tensor_recovery`, sphere collapse /
  polarization, orthogonal 4-point unweighted bilinear extraction, and the large-radius ray
  formula and `t → ∞` limit (`prenormGLUResidual_antipodal_ray`,
  `prenormGLUResidual_antipodal_ray_tendsto`).
-/

namespace AtlasWhitebox.SwiGLU.PreNormBlockExactComposition
open VerificationKernel.Foundations.DecisionContracts
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open VerificationKernel.Foundations.DecisionContracts
open AtlasWhitebox.DecisionContracts

open scoped BigOperators
open Finset Matrix VerificationKernel.Mechanics.Recovered
open AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.Superposition.TopKRouterPolytope

noncomputable section

/-! ### 1. Radical-Free Pre-Norm `UnitSumGate` Residual Antipodal Collapse -/

section PreNormParity

variable {J E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

omit [InnerProductSpace ℝ E] in
/-- `normScale` is an even function of the pre-norm state: `σ(-z) = σ(z)`. -/
theorem normScale_neg (D eps : ℝ) (z : E) :
    ReadoutConvexity.normScale D eps (-z) = ReadoutConvexity.normScale D eps z := by
  unfold ReadoutConvexity.normScale
  rw [norm_neg]

/-- `normVec` is an odd function of the pre-norm state: `n(-z) = -n(z)`. -/
theorem normVec_neg (D eps : ℝ) (z : E) :
    ReadoutConvexity.normVec D eps (-z) = -ReadoutConvexity.normVec D eps z := by
  unfold ReadoutConvexity.normVec
  rw [normScale_neg, smul_neg]

/-- Bias-free pre-norm normalized activation `x ↦ Γ (C x / σ(C x))` for arbitrary linear
centering/projection `C` and linear gain `Γ`. -/
def prenormVec (D eps : ℝ) (C Γ : E →ₗ[ℝ] E) (x : E) : E :=
  Γ (ReadoutConvexity.normVec D eps (C x))

/-- `prenormVec` pulls out the inverse scale outside the linear gain `Γ`. -/
theorem prenormVec_eq_inv_scale_smul (D eps : ℝ) (C Γ : E →ₗ[ℝ] E) (x : E) :
    prenormVec D eps C Γ x = (ReadoutConvexity.normScale D eps (C x))⁻¹ • Γ (C x) := by
  unfold prenormVec ReadoutConvexity.normVec
  rw [map_smul]

/-- `prenormVec` is strictly odd: `n(-x) = -n(x)`. -/
theorem prenormVec_neg (D eps : ℝ) (C Γ : E →ₗ[ℝ] E) (x : E) :
    prenormVec D eps C Γ (-x) = -prenormVec D eps C Γ x := by
  unfold prenormVec
  rw [map_neg, normVec_neg, map_neg]

/-- Orthogonal centering operator `x ↦ x - (⟨v, x⟩ / ‖v‖²) • v` (abstract LayerNorm projection
away from direction `v`). -/
def orthCenter (v : E) : E →ₗ[ℝ] E where
  toFun x := x - (inner ℝ v x / ‖v‖ ^ 2) • v
  map_add' x y := by
    rw [inner_add_right, add_div, add_smul]
    abel
  map_smul' c x := by
    simp only [RingHom.id_apply, real_inner_smul_right, mul_div_assoc, mul_smul, smul_sub]

/-- `orthCenter v` annihilates multiples of `v` (LayerNorm uniform-shift kernel). -/
theorem orthCenter_smul_self {v : E} (hv : v ≠ 0) (c : ℝ) :
    orthCenter v (c • v) = 0 := by
  change c • v - (inner ℝ v (c • v) / ‖v‖ ^ 2) • v = 0
  have hvn : ‖v‖ ^ 2 ≠ 0 := pow_ne_zero 2 (norm_ne_zero_iff.mpr hv)
  rw [real_inner_smul_right, real_inner_self_eq_norm_sq, mul_div_cancel_right₀ c hvn, sub_self]

/-- The uniform ones vector `(1, …, 1)` in `EuclideanSpace ℝ (Fin d)`. -/
def euclideanOnes (d : ℕ) : EuclideanSpace ℝ (Fin d) :=
  WithLp.toLp 2 (fun _ : Fin d => (1 : ℝ))

/-- Concrete mean-centering LayerNorm linear operator on `EuclideanSpace ℝ (Fin d)`. -/
def meanCenterEuclidean (d : ℕ) : EuclideanSpace ℝ (Fin d) →ₗ[ℝ] EuclideanSpace ℝ (Fin d) :=
  orthCenter (euclideanOnes d)

/-- Pre-norm GLU residual block `B(x) = x + GLU(Γ (C x / σ(C x)))`. -/
def prenormGLUResidual (D eps : ℝ) (C Γ : E →ₗ[ℝ] E) (s : Finset J)
    (act : ℝ → ℝ) (w u d : J → E) (x : E) : E :=
  x + SwiGLUEvenBilinear.gluMLP s act w u d (prenormVec D eps C Γ x)

/-- **Triple-cancellation identity (`prenorm_glu_residual_antipodal_collapse`):**
for `D > 0`, `ε ≥ 0`, linear centering `C`, linear gain `Γ`, and `UnitSumGate ψ`,
antipodal probing `B(x) + B(-x)` cancels the residual skip `x`, the gate nonlinearity `ψ`, and
the `Real.sqrt` normalization denominator into a homogeneous quadratic numerator divided by the
radial denominator `ε + ‖C x‖² / D`:
`B(x) + B(-x) = (ε + ‖C x‖² / D)⁻¹ • bilinearMLP s w u d (Γ (C x))`. -/
theorem prenorm_glu_residual_antipodal_collapse {D eps : ℝ} (hD : 0 < D) (heps : 0 ≤ eps)
    (C Γ : E →ₗ[ℝ] E) (s : Finset J) {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (w u d : J → E) (x : E) :
    prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d x +
        prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d (-x) =
      (eps + ‖C x‖ ^ 2 / D)⁻¹ • bilinearMLP s w u d (Γ (C x)) := by
  unfold prenormGLUResidual
  have hskip :
      (x + gluMLP s (gatedAct ψ) w u d (prenormVec D eps C Γ x)) +
        (-x + gluMLP s (gatedAct ψ) w u d (prenormVec D eps C Γ (-x))) =
      gluMLP s (gatedAct ψ) w u d (prenormVec D eps C Γ x) +
        gluMLP s (gatedAct ψ) w u d (-(prenormVec D eps C Γ x)) := by
    rw [prenormVec_neg]
    abel
  rw [hskip, glu_even_eq_bilinear s hψ, prenormVec_eq_inv_scale_smul, bilinearMLP_smul,
    inv_pow, normScale_sq hD heps (C x)]

/-- **Exact Odd-Part Identity for Pre-Norm Residual GLU Blocks:**
`B(x) - B(-x) = 2 • x + gluOddMLP s ψ w u d (prenormVec D eps C Γ x)`. -/
theorem prenorm_glu_residual_antipodal_diff (D eps : ℝ) (C Γ : E →ₗ[ℝ] E)
    (s : Finset J) {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ) (w u d : J → E) (x : E) :
    prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d x -
        prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d (-x) =
      (2 : ℝ) • x + gluOddMLP s ψ w u d (prenormVec D eps C Γ x) := by
  unfold prenormGLUResidual
  have hre :
      (x + gluMLP s (gatedAct ψ) w u d (prenormVec D eps C Γ x)) -
        (-x + gluMLP s (gatedAct ψ) w u d (prenormVec D eps C Γ (-x))) =
      (2 : ℝ) • x +
        (gluMLP s (gatedAct ψ) w u d (prenormVec D eps C Γ x) -
          gluMLP s (gatedAct ψ) w u d (-(prenormVec D eps C Γ x))) := by
    rw [prenormVec_neg, two_smul]
    abel
  rw [hre, glu_odd_eq s hψ]

/-! #### Concrete Architecture Instantiations: Pre-RMSNorm / Pre-LayerNorm × SwiGLU / GeGLU / ReGLU -/

/-- **Pre-RMSNorm SwiGLU Residual Antipodal Collapse:** `C = id`, `act = EditGauge.silu`. -/
theorem preRMSNorm_swiglu_residual_antipodal_collapse {D eps : ℝ} (hD : 0 < D) (heps : 0 ≤ eps)
    (Γ : E →ₗ[ℝ] E) (s : Finset J) (w u d : J → E) (x : E) :
    prenormGLUResidual D eps LinearMap.id Γ s EditGauge.silu w u d x +
        prenormGLUResidual D eps LinearMap.id Γ s EditGauge.silu w u d (-x) =
      (eps + ‖x‖ ^ 2 / D)⁻¹ • bilinearMLP s w u d (Γ x) := by
  simpa only [gatedAct_sigmoid_eq_silu, LinearMap.id_apply] using
    prenorm_glu_residual_antipodal_collapse hD heps LinearMap.id Γ s unitSumGate_sigmoid w u d x

/-- **Pre-LayerNorm SwiGLU Residual Antipodal Collapse (Abstract Orthogonal Centering):**
`C = orthCenter v`, `act = EditGauge.silu`. -/
theorem preLayerNorm_swiglu_residual_antipodal_collapse {D eps : ℝ} (hD : 0 < D) (heps : 0 ≤ eps)
    (v : E) (Γ : E →ₗ[ℝ] E) (s : Finset J) (w u d : J → E) (x : E) :
    prenormGLUResidual D eps (orthCenter v) Γ s EditGauge.silu w u d x +
        prenormGLUResidual D eps (orthCenter v) Γ s EditGauge.silu w u d (-x) =
      (eps + ‖orthCenter v x‖ ^ 2 / D)⁻¹ • bilinearMLP s w u d (Γ (orthCenter v x)) := by
  simpa only [gatedAct_sigmoid_eq_silu] using
    prenorm_glu_residual_antipodal_collapse hD heps (orthCenter v) Γ s unitSumGate_sigmoid w u d x

/-- **Pre-LayerNorm SwiGLU Residual Antipodal Collapse on `EuclideanSpace ℝ (Fin d)`:**
exact mean-centering `C = meanCenterEuclidean d`. -/
theorem preLayerNorm_euclidean_swiglu_collapse {dim : ℕ} {D eps : ℝ} (hD : 0 < D) (heps : 0 ≤ eps)
    (Γ : EuclideanSpace ℝ (Fin dim) →ₗ[ℝ] EuclideanSpace ℝ (Fin dim))
    (s : Finset J) (w u d : J → EuclideanSpace ℝ (Fin dim)) (x : EuclideanSpace ℝ (Fin dim)) :
    prenormGLUResidual D eps (meanCenterEuclidean dim) Γ s EditGauge.silu w u d x +
        prenormGLUResidual D eps (meanCenterEuclidean dim) Γ s EditGauge.silu w u d (-x) =
      (eps + ‖meanCenterEuclidean dim x‖ ^ 2 / D)⁻¹ •
        bilinearMLP s w u d (Γ (meanCenterEuclidean dim x)) :=
  preLayerNorm_swiglu_residual_antipodal_collapse hD heps (euclideanOnes dim) Γ s w u d x

/-- **Pre-RMSNorm GeGLU Residual Antipodal Collapse (Exact Gaussian CDF):**
`C = id`, `act = SwiGLUEvenBilinear.gelu`. -/
theorem preRMSNorm_geglu_residual_antipodal_collapse {D eps : ℝ} (hD : 0 < D) (heps : 0 ≤ eps)
    (Γ : E →ₗ[ℝ] E) (s : Finset J) (w u d : J → E) (x : E) :
    prenormGLUResidual D eps LinearMap.id Γ s SwiGLUEvenBilinear.gelu w u d x +
        prenormGLUResidual D eps LinearMap.id Γ s SwiGLUEvenBilinear.gelu w u d (-x) =
      (eps + ‖x‖ ^ 2 / D)⁻¹ • bilinearMLP s w u d (Γ x) := by
  have hact : SwiGLUEvenBilinear.gelu = gatedAct gaussianCDF := rfl
  simpa only [hact, LinearMap.id_apply] using
    prenorm_glu_residual_antipodal_collapse hD heps LinearMap.id Γ s
      unitSumGate_gaussianCDF w u d x

/-- **Pre-RMSNorm ReGLU Residual Antipodal Collapse:** `C = id`, `act = fun z => max z 0`. -/
theorem preRMSNorm_reglu_residual_antipodal_collapse {D eps : ℝ} (hD : 0 < D) (heps : 0 ≤ eps)
    (Γ : E →ₗ[ℝ] E) (s : Finset J) (w u d : J → E) (x : E) :
    prenormGLUResidual D eps LinearMap.id Γ s (fun z => max z 0) w u d x +
        prenormGLUResidual D eps LinearMap.id Γ s (fun z => max z 0) w u d (-x) =
      (eps + ‖x‖ ^ 2 / D)⁻¹ • bilinearMLP s w u d (Γ x) := by
  have hact : gatedAct symStep = fun z => max z 0 := funext gatedAct_symStep_eq_relu
  simpa only [hact, LinearMap.id_apply] using
    prenorm_glu_residual_antipodal_collapse hD heps LinearMap.id Γ s unitSumGate_symStep w u d x

/-! #### Exact Polynomial Recovery, Polarization, Sphere Recovery & Radial Scale-Limit -/

/-- Multiplying `B(x) + B(-x)` by the rational denominator `(ε + ‖C x‖² / D)` recovers the exact
Pearce quadratic map `bilinearMLP s w u d (Γ (C x))` identically. -/
theorem prenorm_antipodal_bilinear_clear {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (C Γ : E →ₗ[ℝ] E) (s : Finset J) {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (w u d : J → E) (x : E) :
    (eps + ‖C x‖ ^ 2 / D) •
        (prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d x +
          prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d (-x)) =
      bilinearMLP s w u d (Γ (C x)) := by
  rw [prenorm_glu_residual_antipodal_collapse hD heps.le C Γ s hψ w u d x, smul_smul]
  have hpos : eps + ‖C x‖ ^ 2 / D ≠ 0 := ne_of_gt (by positivity)
  rw [mul_inv_cancel₀ hpos, one_smul]

/-- **Exact Pearce Bilinear Tensor Polarization Recovery:**
the full symmetric bilinear tensor `symBilinearTensor s w u d (Γ (C x)) (Γ (C y))` is recovered
identically from six residual-block queries at `±(x + y), ±x, ±y`. -/
theorem prenorm_antipodal_tensor_recovery {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (C Γ : E →ₗ[ℝ] E) (s : Finset J) {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (w u d : J → E) (x y : E) :
    (2 : ℝ) • symBilinearTensor s w u d (Γ (C x)) (Γ (C y)) =
      (eps + ‖C (x + y)‖ ^ 2 / D) •
          (prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d (x + y) +
            prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d (-(x + y))) -
        (eps + ‖C x‖ ^ 2 / D) •
          (prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d x +
            prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d (-x)) -
        (eps + ‖C y‖ ^ 2 / D) •
          (prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d y +
            prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d (-y)) := by
  rw [prenorm_antipodal_bilinear_clear hD heps C Γ s hψ w u d (x + y),
    prenorm_antipodal_bilinear_clear hD heps C Γ s hψ w u d x,
    prenorm_antipodal_bilinear_clear hD heps C Γ s hψ w u d y,
    map_add, map_add]
  have hpol := symBilinearTensor_antipodal_polarization s hψ w u d (Γ (C x)) (Γ (C y))
  rw [glu_even_eq_bilinear s hψ, glu_even_eq_bilinear s hψ, glu_even_eq_bilinear s hψ] at hpol
  exact hpol

/-- **Constant-Norm Sphere Collapse:** on any sphere `‖C x‖ = R`, the antipodal sum has constant
rational factor `(ε + R² / D)⁻¹`. -/
theorem prenorm_sphere_antipodal_collapse {D eps R : ℝ} (hD : 0 < D) (heps : 0 ≤ eps)
    (C Γ : E →ₗ[ℝ] E) (s : Finset J) {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (w u d : J → E) {x : E} (hx : ‖C x‖ = R) :
    prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d x +
        prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d (-x) =
      (eps + R ^ 2 / D)⁻¹ • bilinearMLP s w u d (Γ (C x)) := by
  rw [prenorm_glu_residual_antipodal_collapse hD heps C Γ s hψ w u d x, hx]

/-- **Constant-Norm Sphere Polarization:** when `‖C x‖ = R` and `‖C y‖ = R`, the diagonal terms
share the exact constant factor `(ε + R² / D)`. -/
theorem prenorm_sphere_polarization {D eps R : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (C Γ : E →ₗ[ℝ] E) (s : Finset J) {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (w u d : J → E) {x y : E} (hx : ‖C x‖ = R) (hy : ‖C y‖ = R) :
    (2 : ℝ) • symBilinearTensor s w u d (Γ (C x)) (Γ (C y)) =
      (eps + ‖C (x + y)‖ ^ 2 / D) •
          (prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d (x + y) +
            prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d (-(x + y))) -
        (eps + R ^ 2 / D) •
          ((prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d x +
              prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d (-x)) +
            (prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d y +
              prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d (-y))) := by
  rw [prenorm_antipodal_tensor_recovery hD heps C Γ s hψ w u d x y, hx, hy, sub_sub, ← smul_add]

/-- **Orthogonal 4-point unweighted bilinear extraction:**
for any pair `(x, y)` with `C x ⊥ C y`, `‖C (x + y)‖² = ‖C (x - y)‖² = ‖C x‖² + ‖C y‖²`, so the
unweighted 4-point antipodal difference cancels diagonal terms and recovers the off-diagonal
Pearce symmetric bilinear tensor up to a scalar factor. -/
theorem prenorm_orthogonal_four_point_bilinear {D eps : ℝ} (hD : 0 < D) (heps : 0 ≤ eps)
    (C Γ : E →ₗ[ℝ] E) (s : Finset J) {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (w u d : J → E) {x y : E} (horth : inner ℝ (C x) (C y) = 0) :
    (prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d (x + y) +
        prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d (-(x + y))) -
      (prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d (x - y) +
        prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d (-(x - y))) =
      (4 * (eps + (‖C x‖ ^ 2 + ‖C y‖ ^ 2) / D)⁻¹) •
        symBilinearTensor s w u d (Γ (C x)) (Γ (C y)) := by
  rw [prenorm_glu_residual_antipodal_collapse hD heps C Γ s hψ w u d (x + y),
    prenorm_glu_residual_antipodal_collapse hD heps C Γ s hψ w u d (x - y)]
  have hnorm_add : ‖C (x + y)‖ ^ 2 = ‖C x‖ ^ 2 + ‖C y‖ ^ 2 := by
    rw [map_add, norm_add_sq_real, horth]
    ring
  have hnorm_sub : ‖C (x - y)‖ ^ 2 = ‖C x‖ ^ 2 + ‖C y‖ ^ 2 := by
    rw [map_sub, norm_sub_sq_real, horth]
    ring
  rw [hnorm_add, hnorm_sub, ← smul_sub, map_add, map_add, map_sub, map_sub]
  have hfour :
      bilinearMLP s w u d (Γ (C x) + Γ (C y)) - bilinearMLP s w u d (Γ (C x) - Γ (C y)) =
        (4 : ℝ) • symBilinearTensor s w u d (Γ (C x)) (Γ (C y)) := by
    unfold bilinearMLP bilinearUnit symBilinearTensor
    rw [← Finset.sum_sub_distrib, Finset.smul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [inner_add_right, inner_add_right, inner_sub_right, inner_sub_right, ← sub_smul, smul_smul]
    congr 1
    ring
  rw [hfour, smul_smul, mul_comm]

/-- **Equal-norm orthogonal sphere 4-point bilinear extraction:**
for any orthogonal pair `(x, y)` on the sphere `‖C x‖ = ‖C y‖ = R`, the unweighted 4-point
antipodal difference recovers `symBilinearTensor (Γ (C x)) (Γ (C y))` with the constant
sphere-wide scalar factor `4 * (ε + 2 R² / D)⁻¹`. -/
theorem prenorm_orthonormal_sphere_four_point_bilinear {D eps R : ℝ} (hD : 0 < D) (heps : 0 ≤ eps)
    (C Γ : E →ₗ[ℝ] E) (s : Finset J) {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (w u d : J → E) {x y : E} (hx : ‖C x‖ = R) (hy : ‖C y‖ = R)
    (horth : inner ℝ (C x) (C y) = 0) :
    (prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d (x + y) +
        prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d (-(x + y))) -
      (prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d (x - y) +
        prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d (-(x - y))) =
      (4 * (eps + 2 * R ^ 2 / D)⁻¹) • symBilinearTensor s w u d (Γ (C x)) (Γ (C y)) := by
  rw [prenorm_orthogonal_four_point_bilinear hD heps C Γ s hψ w u d horth, hx, hy]
  congr 3
  ring

/-- **Exact Ray Formula:** along any nonzero ray `t • x`, the antipodal sum equals
`(ε / t² + ‖C x‖² / D)⁻¹ • bilinearMLP s w u d (Γ (C x))`. -/
theorem prenormGLUResidual_antipodal_ray {D eps : ℝ} (hD : 0 < D) (heps : 0 ≤ eps)
    (C Γ : E →ₗ[ℝ] E) (s : Finset J) {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (w u d : J → E) (x : E) {t : ℝ} (ht : t ≠ 0) :
    prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d (t • x) +
        prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d (-(t • x)) =
      (eps / t ^ 2 + ‖C x‖ ^ 2 / D)⁻¹ • bilinearMLP s w u d (Γ (C x)) := by
  rw [prenorm_glu_residual_antipodal_collapse hD heps C Γ s hψ w u d (t • x),
    map_smul, map_smul, bilinearMLP_smul, smul_smul, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
  congr 1
  have ht2 : t ^ 2 ≠ 0 := pow_ne_zero 2 ht
  have hDne : D ≠ 0 := ne_of_gt hD
  field_simp

/-- **Exact Large-Radius Radial Limit:** as `t → ∞` along any ray with `C x ≠ 0`,
`B(t • x) + B(-(t • x)) → (D / ‖C x‖²) • bilinearMLP s w u d (Γ (C x))`. -/
theorem prenormGLUResidual_antipodal_ray_tendsto {D eps : ℝ} (hD : 0 < D) (heps : 0 ≤ eps)
    (C Γ : E →ₗ[ℝ] E) (s : Finset J) {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (w u d : J → E) {x : E} (hCx : C x ≠ 0) :
    Filter.Tendsto
      (fun t : ℝ =>
        prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d (t • x) +
          prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d (-(t • x)))
      Filter.atTop
      (nhds ((D / ‖C x‖ ^ 2) • bilinearMLP s w u d (Γ (C x)))) := by
  have hCx_pos : 0 < ‖C x‖ ^ 2 / D := div_pos (pow_pos (norm_pos_iff.mpr hCx) 2) hD
  have hsum : Filter.Tendsto (fun t : ℝ => eps / t ^ 2 + ‖C x‖ ^ 2 / D) Filter.atTop
      (nhds (‖C x‖ ^ 2 / D)) := by
    have hdiv0 : Filter.Tendsto (fun t : ℝ => eps / t ^ 2) Filter.atTop (nhds 0) :=
      tendsto_const_nhds.div_atTop (Filter.tendsto_pow_atTop (by norm_num : 2 ≠ 0))
    simpa only [zero_add] using hdiv0.add tendsto_const_nhds
  have hinv : Filter.Tendsto (fun t : ℝ => (eps / t ^ 2 + ‖C x‖ ^ 2 / D)⁻¹) Filter.atTop
      (nhds (D / ‖C x‖ ^ 2)) := by
    simpa only [inv_div] using hsum.inv₀ hCx_pos.ne'
  refine (hinv.smul_const (bilinearMLP s w u d (Γ (C x)))).congr' ?_
  filter_upwards [Filter.eventually_gt_atTop (0 : ℝ)] with t ht
  exact (prenormGLUResidual_antipodal_ray hD heps C Γ s hψ w u d x ht.ne').symm

end PreNormParity

end

end AtlasWhitebox.SwiGLU.PreNormBlockExactComposition
