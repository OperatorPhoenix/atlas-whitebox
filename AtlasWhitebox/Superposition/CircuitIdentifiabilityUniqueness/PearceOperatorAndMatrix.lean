import Mathlib
import AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
import AtlasWhitebox.SwiGLU.PreNormBlockExactComposition

/-!
# Exact Symmetric Operator & Matrix Form of Discovery A's Pearce Bilinear Tensor

Sub-module 1 of `AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness`.
Defines `pearceOp` (`E →ₗ[ℝ] E`) and `pearceMatrix` (`Matrix (Fin n) (Fin n) ℝ`), proves exact
symmetry, wires them to `SwiGLUEvenBilinear` and Discovery A's antipodal Pre-Norm collapse, and
establishes polarization uniqueness of symmetric operators and matrices from quadratic readouts.
-/

set_option autoImplicit false

namespace AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness

open scoped BigOperators
open Finset Matrix
open VerificationKernel.Mechanics.Recovered
open AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
open AtlasWhitebox.SwiGLU.PreNormBlockExactComposition

noncomputable section

section PearceOperatorForm

variable {J E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Symmetric Pearce bilinear operator `H_v : E →ₗ[ℝ] E` associated to readout direction `v`:
`H_v(x) = (1/2) ∑_{j ∈ s} ⟨v, d_j⟩ (⟨w_j, x⟩ u_j + ⟨u_j, x⟩ w_j)`. -/
def pearceOp (s : Finset J) (w u d : J → E) (v : E) : E →ₗ[ℝ] E :=
  ∑ j ∈ s, (inner ℝ v (d j) / 2) •
    ((innerSL ℝ (w j)).toLinearMap.smulRight (u j) +
      (innerSL ℝ (u j)).toLinearMap.smulRight (w j))

theorem pearceOp_apply (s : Finset J) (w u d : J → E) (v x : E) :
    pearceOp s w u d v x =
      ∑ j ∈ s, (inner ℝ v (d j) / 2) •
        (inner ℝ (w j) x • u j + inner ℝ (u j) x • w j) := by
  simp [pearceOp, LinearMap.sum_apply, LinearMap.smul_apply, LinearMap.add_apply,
    LinearMap.smulRight_apply]

/-- **Exact Symmetry of the Pearce Operator (`H_vᵀ = H_v`):**
`⟨H_v x, y⟩ = ⟨x, H_v y⟩` for all `x, y : E`. -/
theorem pearceOp_isSymmetric (s : Finset J) (w u d : J → E) (v : E) :
    (pearceOp s w u d v).IsSymmetric := fun x y => by
  rw [pearceOp_apply, pearceOp_apply, sum_inner, inner_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [real_inner_smul_left, real_inner_smul_right, inner_add_left, inner_add_right,
    real_inner_smul_left, real_inner_smul_left, real_inner_smul_right, real_inner_smul_right,
    real_inner_comm (u j) x, real_inner_comm (w j) x]
  ring

/-- **Exact Bilinear-Form Bridge to `SwiGLUEvenBilinear.symBilinearTensor`:**
`⟨v, symBilinearTensor s w u d x y⟩ = ⟨x, pearceOp s w u d v y⟩`. -/
theorem inner_symBilinearTensor_eq_pearceOp (s : Finset J) (w u d : J → E) (v x y : E) :
    inner ℝ v (symBilinearTensor s w u d x y) = inner ℝ x (pearceOp s w u d v y) := by
  unfold symBilinearTensor
  rw [pearceOp_apply, inner_sum, inner_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [real_inner_smul_right, real_inner_smul_right, inner_add_right,
    real_inner_smul_right, real_inner_smul_right,
    real_inner_comm x (u j), real_inner_comm x (w j)]
  ring

/-- **Exact Quadratic-Form Bridge to `SwiGLUEvenBilinear.bilinearMLP`:**
`⟨v, bilinearMLP s w u d x⟩ = ⟨x, pearceOp s w u d v x⟩`. -/
theorem inner_bilinearMLP_eq_pearceOp (s : Finset J) (w u d : J → E) (v x : E) :
    inner ℝ v (bilinearMLP s w u d x) = inner ℝ x (pearceOp s w u d v x) := by
  rw [← symBilinearTensor_diag, inner_symBilinearTensor_eq_pearceOp]

/-- **Antipodal Unit-Sum GLU Readout = Exact Pearce Quadratic Form:**
for EVERY `UnitSumGate ψ` (`SwiGLU`, `GeGLU`, `ReGLU`),
`⟨v, GLU(x) + GLU(-x)⟩ = ⟨x, pearceOp s w u d v x⟩`. -/
theorem inner_glu_even_eq_pearceOp (s : Finset J) {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (w u d : J → E) (v x : E) :
    inner ℝ v (gluMLP s (gatedAct ψ) w u d x + gluMLP s (gatedAct ψ) w u d (-x)) =
      inner ℝ x (pearceOp s w u d v x) := by
  rw [glu_even_eq_bilinear s hψ, inner_bilinearMLP_eq_pearceOp]

/-- **Discovery A Pre-Norm Residual Block Antipodal Readout = Exact Scaled Pearce Quadratic Form:**
for EVERY `D > 0`, `ε ≥ 0`, linear centering `C`, linear gain `Γ`, and `UnitSumGate ψ`,
`⟨v, B(x) + B(-x)⟩ = (ε + ‖C x‖² / D)⁻¹ * ⟨Γ (C x), pearceOp s w u d v (Γ (C x))⟩`. -/
theorem inner_prenorm_antipodal_eq_pearceOp {D eps : ℝ} (hD : 0 < D) (heps : 0 ≤ eps)
    (C Γ : E →ₗ[ℝ] E) (s : Finset J) {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (w u d : J → E) (v x : E) :
    inner ℝ v (prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d x +
        prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d (-x)) =
      (eps + ‖C x‖ ^ 2 / D)⁻¹ * inner ℝ (Γ (C x)) (pearceOp s w u d v (Γ (C x))) := by
  rw [prenorm_glu_residual_antipodal_collapse hD heps C Γ s hψ,
    real_inner_smul_right, inner_bilinearMLP_eq_pearceOp]

/-- **Polarization Uniqueness of Symmetric Operators:**
if two symmetric linear operators `H₁, H₂ : E →ₗ[ℝ] E` induce the exact same quadratic form
`∀ x, ⟨x, H₁ x⟩ = ⟨x, H₂ x⟩`, then `H₁ = H₂` identically! -/
theorem symmetric_operator_unique_of_quadratic_eq {H₁ H₂ : E →ₗ[ℝ] E}
    (h₁ : H₁.IsSymmetric) (h₂ : H₂.IsSymmetric)
    (hquad : ∀ x : E, inner ℝ x (H₁ x) = inner ℝ x (H₂ x)) :
    H₁ = H₂ := by
  ext y
  have hbilin : ∀ x : E, inner ℝ x (H₁ y) = inner ℝ x (H₂ y) := fun x => by
    have hexp : ∀ (H : E →ₗ[ℝ] E), H.IsSymmetric →
        inner ℝ (x + y) (H (x + y)) = inner ℝ x (H x) + 2 * inner ℝ x (H y) + inner ℝ y (H y) :=
      fun H hH => by
        rw [map_add, inner_add_left, inner_add_right, inner_add_right,
          show inner ℝ y (H x) = inner ℝ x (H y) by rw [real_inner_comm (H x) y, hH x y]]
        ring
    have hxy := hquad (x + y)
    rw [hexp H₁ h₁, hexp H₂ h₂, hquad x, hquad y] at hxy
    linarith
  exact sub_eq_zero.mp ((inner_self_eq_zero (𝕜 := ℝ)).mp
    (by rw [inner_sub_right, hbilin (H₁ y - H₂ y), sub_self]))

/-- **Pre-RMSNorm Antipodal Probing Uniquely Recovers the Symmetric Pearce Operator:**
if two bias-free Pre-RMSNorm `UnitSumGate` residual blocks (`C = id, Γ = id`) produce identical
antipodal readouts along `v` for all `x`, then their symmetric Pearce operators `H_v` are equal! -/
theorem prenorm_antipodal_identifies_pearceOp {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    {J₁ J₂ : Type*} (s₁ : Finset J₁) (s₂ : Finset J₂)
    {ψ₁ ψ₂ : ℝ → ℝ} (hψ₁ : UnitSumGate ψ₁) (hψ₂ : UnitSumGate ψ₂)
    (w₁ u₁ d₁ : J₁ → E) (w₂ u₂ d₂ : J₂ → E) (v : E)
    (hobs : ∀ x : E,
      inner ℝ v (prenormGLUResidual D eps LinearMap.id LinearMap.id s₁ (gatedAct ψ₁) w₁ u₁ d₁ x +
          prenormGLUResidual D eps LinearMap.id LinearMap.id s₁ (gatedAct ψ₁) w₁ u₁ d₁ (-x)) =
      inner ℝ v (prenormGLUResidual D eps LinearMap.id LinearMap.id s₂ (gatedAct ψ₂) w₂ u₂ d₂ x +
          prenormGLUResidual D eps LinearMap.id LinearMap.id s₂ (gatedAct ψ₂) w₂ u₂ d₂ (-x))) :
    pearceOp s₁ w₁ u₁ d₁ v = pearceOp s₂ w₂ u₂ d₂ v := by
  refine symmetric_operator_unique_of_quadratic_eq
    (pearceOp_isSymmetric s₁ w₁ u₁ d₁ v) (pearceOp_isSymmetric s₂ w₂ u₂ d₂ v) fun x => ?_
  have h := hobs x
  rw [inner_prenorm_antipodal_eq_pearceOp hD heps.le LinearMap.id LinearMap.id s₁ hψ₁,
    inner_prenorm_antipodal_eq_pearceOp hD heps.le LinearMap.id LinearMap.id s₂ hψ₂] at h
  simp only [LinearMap.id_apply] at h
  exact mul_left_cancel₀ (inv_ne_zero (by positivity : (0 : ℝ) < eps + ‖x‖ ^ 2 / D).ne') h

end PearceOperatorForm

section PearceMatrixForm

/-- Explicit coordinate symmetric Pearce matrix `H_v ∈ ℝ^{n × n}` for weight matrices
`W_g, W_u ∈ ℝ^{m × n}`, `W_d ∈ ℝ^{p × m}`, and readout vector `v ∈ ℝ^p`:
`(H_v)_{ab} = (1/2) ∑_i (vᵀ W_d)_i ((W_g)_{ia} (W_u)_{ib} + (W_u)_{ia} (W_g)_{ib})`. -/
def pearceMatrix {m n p : ℕ} (Wg Wu : Matrix (Fin m) (Fin n) ℝ)
    (Wd : Matrix (Fin p) (Fin m) ℝ) (v : Fin p → ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun a b =>
    (1 / 2 : ℝ) * ∑ i : Fin m,
      (∑ r : Fin p, v r * Wd r i) * (Wg i a * Wu i b + Wu i a * Wg i b)

/-- `pearceMatrix` is identically symmetric (`H_vᵀ = H_v`). -/
theorem pearceMatrix_isSymm {m n p : ℕ} (Wg Wu : Matrix (Fin m) (Fin n) ℝ)
    (Wd : Matrix (Fin p) (Fin m) ℝ) (v : Fin p → ℝ) :
    (pearceMatrix Wg Wu Wd v).IsSymm := by
  ext a b
  simp only [Matrix.transpose_apply, pearceMatrix, Matrix.of_apply]
  exact congrArg _ (Finset.sum_congr rfl fun _ _ => by ring)

/-- **Exact Coordinate Quadratic Identity:**
`v ⬝ᵥ bilinearMatrix Wg Wu Wd x = x ⬝ᵥ (pearceMatrix Wg Wu Wd v) *ᵥ x`. -/
theorem dotProduct_bilinearMatrix_eq_pearceMatrix {m n p : ℕ}
    (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ)
    (v : Fin p → ℝ) (x : Fin n → ℝ) :
    dotProduct v (bilinearMatrix Wg Wu Wd x) =
      dotProduct x ((pearceMatrix Wg Wu Wd v).mulVec x) := by
  simp only [bilinearMatrix, pearceMatrix, dotProduct, Matrix.mulVec, Pi.mul_apply, Matrix.of_apply]
  have hlhs :
      ∑ r : Fin p, v r * ∑ i : Fin m, Wd r i *
          ((∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b)) =
        ∑ i : Fin m, (∑ r : Fin p, v r * Wd r i) *
          ((∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b)) := by
    have hpush : ∀ r : Fin p,
        v r * ∑ i : Fin m, Wd r i * ((∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b)) =
          ∑ i : Fin m, v r * (Wd r i * ((∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b))) :=
      fun _ => Finset.mul_sum ..
    rw [Finset.sum_congr rfl fun r _ => hpush r, Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_congr rfl fun r _ => (mul_assoc (v r) (Wd r i) _).symm, ← Finset.sum_mul]
  have hrhs :
      ∑ a : Fin n, x a * ∑ b : Fin n,
          ((1 / 2 : ℝ) * ∑ i : Fin m,
            (∑ r : Fin p, v r * Wd r i) * (Wg i a * Wu i b + Wu i a * Wg i b)) * x b =
        ∑ i : Fin m, (∑ r : Fin p, v r * Wd r i) *
          ((∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b)) := by
    have hpull :
        ∑ a : Fin n, x a * ∑ b : Fin n,
            ((1 / 2 : ℝ) * ∑ i : Fin m,
              (∑ r : Fin p, v r * Wd r i) * (Wg i a * Wu i b + Wu i a * Wg i b)) * x b =
          ∑ a : Fin n, ∑ b : Fin n, ∑ i : Fin m,
            (1 / 2 : ℝ) * (∑ r : Fin p, v r * Wd r i) *
              ((Wg i a * x a) * (Wu i b * x b) + (Wu i a * x a) * (Wg i b * x b)) := by
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun b _ => ?_
      rw [Finset.mul_sum, Finset.sum_mul, Finset.mul_sum]
      exact Finset.sum_congr rfl fun _ _ => by ring
    rw [hpull]
    rw [Finset.sum_congr rfl fun _ _ => Finset.sum_comm, Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    set c := ∑ r : Fin p, v r * Wd r i
    have hprod : ∀ (f g : Fin n → ℝ),
        (∑ a : Fin n, f a) * (∑ b : Fin n, g b) = ∑ a : Fin n, ∑ b : Fin n, f a * g b :=
      fun f g => by rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun _ _ => Finset.mul_sum _ _ _
    have hfac :
        ∑ a : Fin n, ∑ b : Fin n, (1 / 2 : ℝ) * c *
            ((Wg i a * x a) * (Wu i b * x b) + (Wu i a * x a) * (Wg i b * x b)) =
          (1 / 2 : ℝ) * c *
            ((∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b) +
              (∑ a : Fin n, Wu i a * x a) * (∑ b : Fin n, Wg i b * x b)) := by
      rw [hprod, hprod, ← Finset.sum_add_distrib]
      simp_rw [← Finset.sum_add_distrib, Finset.mul_sum]
    rw [hfac]; ring
  rw [hlhs, hrhs]

/-- **Matrix-Form Antipodal GLU Readout = Exact Pearce Matrix Quadratic Form.** -/
theorem dotProduct_gluMatrix_even_eq_pearceMatrix {m n p : ℕ} {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ)
    (v : Fin p → ℝ) (x : Fin n → ℝ) :
    dotProduct v (gluMatrix ψ Wg Wu Wd x + gluMatrix ψ Wg Wu Wd (-x)) =
      dotProduct x ((pearceMatrix Wg Wu Wd v).mulVec x) := by
  rw [gluMatrix_even_eq_bilinear hψ, dotProduct_bilinearMatrix_eq_pearceMatrix]

/-- **Matrix Polarization Uniqueness:**
two symmetric matrices inducing the same quadratic form `xᵀ H x` are equal entrywise! -/
theorem symmetric_matrix_unique_of_quadratic_eq {n : ℕ} {H₁ H₂ : Matrix (Fin n) (Fin n) ℝ}
    (h₁ : H₁.IsSymm) (h₂ : H₂.IsSymm)
    (hquad : ∀ x : Fin n → ℝ, dotProduct x (H₁.mulVec x) = dotProduct x (H₂.mulVec x)) :
    H₁ = H₂ := by
  have hdiag : ∀ a : Fin n, H₁ a a = H₂ a a := fun a => by
    simpa [dotProduct, Matrix.mulVec, Pi.single_apply] using hquad (Pi.single a (1 : ℝ))
  ext a b
  have hexp : ∀ (H : Matrix (Fin n) (Fin n) ℝ), H.IsSymm →
      dotProduct (Pi.single a (1 : ℝ) + Pi.single b (1 : ℝ))
        (H.mulVec (Pi.single a (1 : ℝ) + Pi.single b (1 : ℝ))) =
      H a a + 2 * H a b + H b b := fun H hH => by
    rw [Matrix.mulVec_add, add_dotProduct, dotProduct_add, dotProduct_add]
    have hba : H b a = H a b := by simpa [Matrix.transpose_apply] using congrFun (congrFun hH a) b
    simp [dotProduct, Matrix.mulVec, Pi.single_apply, hba]; ring
  have hsum := hquad (Pi.single a (1 : ℝ) + Pi.single b (1 : ℝ))
  rw [hexp H₁ h₁, hexp H₂ h₂, hdiag a, hdiag b] at hsum; linarith

end PearceMatrixForm

end

end AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness
