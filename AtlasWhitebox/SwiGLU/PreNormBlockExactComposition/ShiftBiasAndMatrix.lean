import AtlasWhitebox.SwiGLU.PreNormBlockExactComposition.PreNormParity

/-!
# Pre-Norm Shift-Bias Obstruction and Matrix-Coordinate Forms

Formalizes the additive shift-bias obstruction (`shiftedPrenormVec_odd_iff`,
`shifted_prenorm_antipodal_zero_eval`, single-unit `⟨w, β⟩ = 0` odd-gate residual
`shifted_prenorm_unit_antipodal_odd_residual`, and SwiGLU non-vanishing witness
`shifted_prenorm_swiglu_odd_residual_ne_zero`), together with matrix-coordinate bias-free
Pre-RMSNorm and Pre-LayerNorm antipodal collapse wired to `EditGauge.rmsScale`.
-/

namespace AtlasWhitebox.SwiGLU.PreNormBlockExactComposition
open VerificationKernel.Foundations.DecisionContracts
open AtlasWhitebox.DecisionContracts

open scoped BigOperators
open Finset Matrix VerificationKernel.Mechanics.Recovered
open AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.Superposition.TopKRouterPolytope

noncomputable section

section PreNormParity

variable {J E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-! #### Exact Shift-Bias Obstruction (`β ≠ 0`) -/

/-- Shifted pre-norm activation `n_β(x) = Γ (C x / σ(C x)) + β` (LayerNorm with additive bias `β`). -/
def shiftedPrenormVec (D eps : ℝ) (C Γ : E →ₗ[ℝ] E) (β x : E) : E :=
  prenormVec D eps C Γ x + β

/-- Shifted pre-norm GLU residual block `B_β(x) = x + GLU(n_β(x))`. -/
def shiftedPrenormGLUResidual (D eps : ℝ) (C Γ : E →ₗ[ℝ] E) (β : E)
    (s : Finset J) (act : ℝ → ℝ) (w u d : J → E) (x : E) : E :=
  x + SwiGLUEvenBilinear.gluMLP s act w u d (shiftedPrenormVec D eps C Γ β x)

/-- Antipodal sum of a shifted pre-norm activation is identically `2 • β`. -/
theorem shiftedPrenormVec_antipodal_sum (D eps : ℝ) (C Γ : E →ₗ[ℝ] E) (β x : E) :
    shiftedPrenormVec D eps C Γ β x + shiftedPrenormVec D eps C Γ β (-x) = (2 : ℝ) • β := by
  unfold shiftedPrenormVec
  rw [prenormVec_neg, two_smul]
  abel

/-- A shifted pre-norm activation is odd (`n_β(-x) = -n_β(x)`) if and only if `β = 0`. -/
theorem shiftedPrenormVec_odd_iff (D eps : ℝ) (C Γ : E →ₗ[ℝ] E) (β x : E) :
    shiftedPrenormVec D eps C Γ β (-x) = -shiftedPrenormVec D eps C Γ β x ↔ β = 0 := by
  constructor
  · intro h
    have hsum := shiftedPrenormVec_antipodal_sum D eps C Γ β x
    rw [h, add_neg_cancel] at hsum
    exact (smul_eq_zero.mp hsum.symm).resolve_left (by norm_num : (2 : ℝ) ≠ 0)
  · intro hβ
    subst hβ
    unfold shiftedPrenormVec
    rw [add_zero, add_zero, prenormVec_neg]

/-- At `x = 0`, any nonzero shift bias `β` leaves a residual antipodal offset `2 • GLU(β)`
(whereas the bias-free rational bilinear form vanishes at `0`). -/
theorem shifted_prenorm_antipodal_zero_eval (D eps : ℝ) (C Γ : E →ₗ[ℝ] E) (β : E)
    (s : Finset J) (act : ℝ → ℝ) (w u d : J → E) :
    shiftedPrenormGLUResidual D eps C Γ β s act w u d 0 +
        shiftedPrenormGLUResidual D eps C Γ β s act w u d (-0) =
      (2 : ℝ) • SwiGLUEvenBilinear.gluMLP s act w u d β := by
  unfold shiftedPrenormGLUResidual shiftedPrenormVec prenormVec ReadoutConvexity.normVec
  rw [neg_zero, map_zero, smul_zero, map_zero, zero_add, zero_add, two_smul]

/-- **Shift-bias odd-gate obstruction (single unit, `⟨w, β⟩ = 0`):**
even when the shift bias `β` is orthogonal to the gate direction `w` (so `β` does not shift the
gate argument), an up-aligned shift component `⟨u, β⟩ ≠ 0` injects the non-canceling odd-gate
radical residual `((⟨w, n(x)⟩ * ⟨u, β⟩) * (2 ψ(⟨w, n(x)⟩) - 1)) • d`. -/
theorem shifted_prenorm_unit_antipodal_odd_residual {D eps : ℝ} (hD : 0 < D) (heps : 0 ≤ eps)
    (C Γ : E →ₗ[ℝ] E) (β w u d : E) {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (hwβ : inner ℝ w β = 0) (x : E) :
    (x + EditGauge.gluWrite (gatedAct ψ) w u d (shiftedPrenormVec D eps C Γ β x)) +
        ((-x) + EditGauge.gluWrite (gatedAct ψ) w u d (shiftedPrenormVec D eps C Γ β (-x))) =
      (eps + ‖C x‖ ^ 2 / D)⁻¹ • bilinearUnit w u d (Γ (C x)) +
        ((inner ℝ w (prenormVec D eps C Γ x) * inner ℝ u β) *
          oddGateFactor ψ (inner ℝ w (prenormVec D eps C Γ x))) • d := by
  set v := prenormVec D eps C Γ x
  have hneg : shiftedPrenormVec D eps C Γ β (-x) = -v + β := by
    unfold shiftedPrenormVec; rw [prenormVec_neg]
  have hbil : bilinearUnit w u d v = (eps + ‖C x‖ ^ 2 / D)⁻¹ • bilinearUnit w u d (Γ (C x)) := by
    change bilinearUnit w u d (prenormVec D eps C Γ x) = _
    rw [prenormVec_eq_inv_scale_smul]; unfold bilinearUnit
    rw [real_inner_smul_right, real_inner_smul_right, smul_smul]
    congr 1; rw [← normScale_sq hD heps (C x)]; ring
  rw [hneg, ← hbil]
  have hskip : (x + EditGauge.gluWrite (gatedAct ψ) w u d (shiftedPrenormVec D eps C Γ β x)) +
      ((-x) + EditGauge.gluWrite (gatedAct ψ) w u d (-v + β)) =
      EditGauge.gluWrite (gatedAct ψ) w u d (v + β) +
      EditGauge.gluWrite (gatedAct ψ) w u d (-v + β) := by unfold shiftedPrenormVec; abel
  rw [hskip]; unfold EditGauge.gluWrite gatedAct bilinearUnit
  rw [inner_add_right, inner_add_right, inner_add_right, inner_add_right,
    inner_neg_right, inner_neg_right, hwβ, add_zero, add_zero, ← add_smul, ← add_smul]
  congr 1
  have hsum := hψ (inner ℝ w v)
  have hsub := unitSumGate_sub_neg hψ (inner ℝ w v)
  linear_combination (inner ℝ w v * inner ℝ u v) * hsum + (inner ℝ w v * inner ℝ u β) * hsub

/-- **Sharpness of the Shift-Bias Obstruction:**
for `C = id, Γ = id`, `w ≠ 0, d ≠ 0`, `⟨w, β⟩ = 0`, `⟨u, β⟩ ≠ 0`, the shift-bias odd-gate
residual is strictly nonzero whenever `ψ` differs from `1/2` on the reachable interval. -/
theorem shifted_prenorm_odd_residual_ne_zero_of_ne_half {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    {β w u d : E} (hw : w ≠ 0) (hd : d ≠ 0) (huβ : inner ℝ u β ≠ 0)
    {ψ : ℝ → ℝ}
    (hne : ∃ t : ℝ, 0 < t ∧ ψ (t * ‖w‖ ^ 2 / Real.sqrt (eps + (t * ‖w‖) ^ 2 / D)) ≠ 1 / 2) :
    ∃ x : E,
      ((inner ℝ w (prenormVec D eps LinearMap.id LinearMap.id x) * inner ℝ u β) *
        oddGateFactor ψ (inner ℝ w (prenormVec D eps LinearMap.id LinearMap.id x))) • d ≠ 0 := by
  obtain ⟨t, ht, hψne⟩ := hne
  refine ⟨t • w, ?_⟩
  have hwn_pos : 0 < ‖w‖ := norm_pos_iff.mpr hw
  have hrad_pos : 0 < Real.sqrt (eps + (t * ‖w‖) ^ 2 / D) := Real.sqrt_pos.mpr (by positivity)
  have hval : inner ℝ w (prenormVec D eps LinearMap.id LinearMap.id (t • w)) =
      t * ‖w‖ ^ 2 / Real.sqrt (eps + (t * ‖w‖) ^ 2 / D) := by
    unfold prenormVec ReadoutConvexity.normVec ReadoutConvexity.normScale
    simp only [LinearMap.id_apply]
    rw [real_inner_smul_right, real_inner_smul_right, real_inner_self_eq_norm_sq,
      norm_smul, Real.norm_of_nonneg ht.le, div_eq_mul_inv]; ring
  rw [hval]
  exact smul_ne_zero (mul_ne_zero (mul_ne_zero
    (div_ne_zero (mul_ne_zero ht.ne' (pow_ne_zero 2 hwn_pos.ne')) hrad_pos.ne') huβ)
    (mt (oddGateFactor_eq_zero_iff ψ _).mp hψne)) hd

/-- Concrete SwiGLU shift-bias obstruction: for any nondegenerate SwiGLU unit (`w ≠ 0, d ≠ 0`)
and any shift bias `β` with `⟨w, β⟩ = 0` and `⟨u, β⟩ ≠ 0`, the shift-bias odd-gate residual is
strictly nonzero at `x = w`. -/
theorem shifted_prenorm_swiglu_odd_residual_ne_zero {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    {β w u d : E} (hw : w ≠ 0) (hd : d ≠ 0) (huβ : inner ℝ u β ≠ 0) :
    ∃ x : E,
      ((inner ℝ w (prenormVec D eps LinearMap.id LinearMap.id x) * inner ℝ u β) *
        oddGateFactor sigmoid (inner ℝ w (prenormVec D eps LinearMap.id LinearMap.id x))) • d ≠ 0 := by
  refine shifted_prenorm_odd_residual_ne_zero_of_ne_half hD heps hw hd huβ ⟨1, one_pos, fun h => ?_⟩
  have hwn_pos : 0 < ‖w‖ := norm_pos_iff.mpr hw
  have hrad_pos : 0 < Real.sqrt (eps + (1 * ‖w‖) ^ 2 / D) := Real.sqrt_pos.mpr (by positivity)
  have hz_pos : 0 < 1 * ‖w‖ ^ 2 / Real.sqrt (eps + (1 * ‖w‖) ^ 2 / D) := by positivity
  unfold sigmoid at h
  have hden : 1 + Real.exp (-(1 * ‖w‖ ^ 2 / Real.sqrt (eps + (1 * ‖w‖) ^ 2 / D))) ≠ 0 := by positivity
  have heq : Real.exp (-(1 * ‖w‖ ^ 2 / Real.sqrt (eps + (1 * ‖w‖) ^ 2 / D))) = 1 := by
    have := congrArg (· * (1 + Real.exp (-(1 * ‖w‖ ^ 2 / Real.sqrt (eps + (1 * ‖w‖) ^ 2 / D))))) h
    rw [inv_mul_cancel₀ hden] at this; linarith
  linarith [Real.exp_injective (heq.trans Real.exp_zero.symm)]

end PreNormParity

/-! #### Matrix-Coordinate Pre-Norm Form (Wired Directly to `EditGauge.rmsScale`) -/

section MatrixPreNorm

/-- Mean-centering linear map on `Fin n → ℝ`: `x ↦ x - ((∑ i, x i) / n) · 1`. -/
def meanCenterFin (n : ℕ) : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ) where
  toFun x i := x i - (∑ k : Fin n, x k) / (n : ℝ)
  map_add' x y := by
    ext i
    simp only [Pi.add_apply, Finset.sum_add_distrib]
    ring
  map_smul' c x := by
    ext i
    simp only [Pi.smul_apply, smul_eq_mul, ← Finset.mul_sum, RingHom.id_apply]
    ring

theorem rmsScale_neg {n : ℕ} (eps : ℝ) (r : Fin n → ℝ) :
    EditGauge.rmsScale eps (-r) = EditGauge.rmsScale eps r := by
  unfold EditGauge.rmsScale
  have hsum : (∑ i : Fin n, (-r) i ^ 2) = ∑ i : Fin n, r i ^ 2 := by
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [Pi.neg_apply, neg_sq]
  rw [hsum]

theorem rmsScale_sq {n : ℕ} {eps : ℝ} (heps : 0 ≤ eps) (r : Fin n → ℝ) :
    (EditGauge.rmsScale eps r) ^ 2 = eps + (∑ i : Fin n, r i ^ 2) / n := by
  unfold EditGauge.rmsScale
  exact Real.sq_sqrt (add_nonneg heps
    (div_nonneg (Finset.sum_nonneg fun i _ => sq_nonneg (r i)) (Nat.cast_nonneg n)))

/-- Matrix-form bias-free pre-norm activation `x ↦ (rmsScale eps (C x))⁻¹ • (γ * C x)`. -/
def prenormMatrixVec {n : ℕ} (eps : ℝ) (C : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ))
    (γ x : Fin n → ℝ) : Fin n → ℝ :=
  (EditGauge.rmsScale eps (C x))⁻¹ • (γ * C x)

theorem prenormMatrixVec_neg {n : ℕ} (eps : ℝ) (C : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ))
    (γ x : Fin n → ℝ) :
    prenormMatrixVec eps C γ (-x) = -prenormMatrixVec eps C γ x := by
  unfold prenormMatrixVec
  rw [map_neg, rmsScale_neg, mul_neg, smul_neg]

/-- Matrix-form bias-free Pre-Norm GLU residual block:
`B(x) = x + W_d ((W_g n(x)) ⊙ ψ(W_g n(x)) ⊙ (W_u n(x)))`. -/
def prenormMatrixResidual {m n : ℕ} (eps : ℝ) (C : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ))
    (γ : Fin n → ℝ) (ψ : ℝ → ℝ) (Wg Wu : Matrix (Fin m) (Fin n) ℝ)
    (Wd : Matrix (Fin n) (Fin m) ℝ) (x : Fin n → ℝ) : Fin n → ℝ :=
  x + gluMatrix ψ Wg Wu Wd (prenormMatrixVec eps C γ x)

/-- **Matrix-form triple-cancellation identity (`EditGauge.rmsScale`):**
for `ε ≥ 0`, linear centering `C` (`LinearMap.id` for Pre-RMSNorm, `meanCenterFin n` for
Pre-LayerNorm), elementwise gain `γ`, and `UnitSumGate ψ`:
`B(x) + B(-x) = (ε + (∑ i, (C x i)²) / n)⁻¹ • W_d ((W_g (γ * C x)) ⊙ (W_u (γ * C x)))`. -/
theorem prenormMatrix_glu_residual_antipodal_collapse {m n : ℕ} {eps : ℝ} (heps : 0 ≤ eps)
    (C : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ)) (γ : Fin n → ℝ)
    {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin n) (Fin m) ℝ) (x : Fin n → ℝ) :
    prenormMatrixResidual eps C γ ψ Wg Wu Wd x +
        prenormMatrixResidual eps C γ ψ Wg Wu Wd (-x) =
      (eps + (∑ i : Fin n, C x i ^ 2) / n)⁻¹ •
        bilinearMatrix Wg Wu Wd (γ * C x) := by
  unfold prenormMatrixResidual
  have hskip :
      (x + gluMatrix ψ Wg Wu Wd (prenormMatrixVec eps C γ x)) +
        (-x + gluMatrix ψ Wg Wu Wd (prenormMatrixVec eps C γ (-x))) =
      gluMatrix ψ Wg Wu Wd (prenormMatrixVec eps C γ x) +
        gluMatrix ψ Wg Wu Wd (-(prenormMatrixVec eps C γ x)) := by
    rw [prenormMatrixVec_neg]
    abel
  rw [hskip, gluMatrix_even_eq_bilinear hψ]
  unfold bilinearMatrix prenormMatrixVec
  rw [Matrix.mulVec_smul, Matrix.mulVec_smul]
  have hmul :
      ((EditGauge.rmsScale eps (C x))⁻¹ • Wg.mulVec (γ * C x)) *
          ((EditGauge.rmsScale eps (C x))⁻¹ • Wu.mulVec (γ * C x)) =
        ((EditGauge.rmsScale eps (C x)) ^ 2)⁻¹ •
          (Wg.mulVec (γ * C x) * Wu.mulVec (γ * C x)) := by
    funext i
    simp only [Pi.mul_apply, Pi.smul_apply, smul_eq_mul]
    rw [← inv_pow]
    ring
  rw [hmul, Matrix.mulVec_smul, rmsScale_sq heps (C x)]

/-- Explicit Pre-RMSNorm SwiGLU matrix corollary (`C = LinearMap.id`, `ψ = sigmoid`). -/
theorem preRMSNorm_swigluMatrix_collapse {m n : ℕ} {eps : ℝ} (heps : 0 ≤ eps)
    (γ : Fin n → ℝ) (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin n) (Fin m) ℝ)
    (x : Fin n → ℝ) :
    prenormMatrixResidual eps LinearMap.id γ sigmoid Wg Wu Wd x +
        prenormMatrixResidual eps LinearMap.id γ sigmoid Wg Wu Wd (-x) =
      (eps + (∑ i : Fin n, x i ^ 2) / n)⁻¹ • bilinearMatrix Wg Wu Wd (γ * x) := by
  simpa only [LinearMap.id_apply] using
    prenormMatrix_glu_residual_antipodal_collapse heps LinearMap.id γ unitSumGate_sigmoid Wg Wu Wd x

/-- Explicit Pre-LayerNorm SwiGLU matrix corollary (`C = meanCenterFin n`, `ψ = sigmoid`). -/
theorem preLayerNorm_swigluMatrix_collapse {m n : ℕ} {eps : ℝ} (heps : 0 ≤ eps)
    (γ : Fin n → ℝ) (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin n) (Fin m) ℝ)
    (x : Fin n → ℝ) :
    prenormMatrixResidual eps (meanCenterFin n) γ sigmoid Wg Wu Wd x +
        prenormMatrixResidual eps (meanCenterFin n) γ sigmoid Wg Wu Wd (-x) =
      (eps + (∑ i : Fin n, meanCenterFin n x i ^ 2) / n)⁻¹ •
        bilinearMatrix Wg Wu Wd (γ * meanCenterFin n x) :=
  prenormMatrix_glu_residual_antipodal_collapse heps (meanCenterFin n) γ unitSumGate_sigmoid
    Wg Wu Wd x

end MatrixPreNorm

end

end AtlasWhitebox.SwiGLU.PreNormBlockExactComposition
