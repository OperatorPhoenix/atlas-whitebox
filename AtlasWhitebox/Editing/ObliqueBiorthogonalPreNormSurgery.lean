import Mathlib
import AtlasWhitebox.SwiGLU.LayerNormVsRMSNormQuotientSplit
import AtlasWhitebox.SwiGLU.PreLayerNormVsRMSNormInvertibility

/-!
# Oblique Biorthogonal Surgery × Pre-LayerNorm Mean-Quotient Compatibility

Machine-checked (`0 sorry`, 3 standard axioms `[propext, Classical.choice, Quot.sound]`, pure
`NO DATA` general-law extent, zero bundled top-level `A ∧ B` conjunctions) cross-family synthesis
bridging oblique biorthogonal projectors `P = U (Vᵀ U)⁻¹ Vᵀ` (`P² = P`, `P ≠ Pᵀ`) with
`LayerNormVsRMSNormQuotientSplit` (`unitOnes`, `centerProj`) and
`PreLayerNormVsRMSNormInvertibility`:

1. **Oblique Biorthogonal Surgery vs. Orthogonal Collateral Leakage:**
   `obliqueProj_idempotent`, `obliqueAnnih_idempotent`, `obliqueAnnih_mul_U_zero`,
   `obliqueAnnih_annihilates_col`, `obliqueAnnih_preserves_ker_VT`,
   `obliqueProj_not_symm_of_cross_overlap`, `orthProj_symm`, `orthAnnih_collateral_eq`,
   `orthAnnih_collateral_ne_zero`, and `rank1_orthAnnih_collateral_sq_eq_cos_sq`.
2. **Pre-LayerNorm Mean-Subtraction Quotient `C = I - (1/n) 1 1ᵀ` Compatibility:**
   `meanCenterMat_symm`, `meanCenterMat_idempotent`, `meanCenterMat_mul_obliqueProj_eq_iff`
   (`C * P = P ↔ 1ᵀ U = 0`), `obliqueAnnih_preserves_mean_iff`,
   `obliqueProj_mul_meanCenterMat_eq_iff` (`P * C = P ↔ 1ᵀ V = 0`),
   `obliqueAnnih_commutes_meanCenterMat_of_centered`, `orthAnnih_commutes_meanCenterMat_of_centered`,
   `centerProj_unitOnes_eq_meanCenterMat`, and `preLayerNormResBlock_obliqueSurgery_commutes_centerProj`.
3. **Explicit 2-D Finite Witness (`witU = [[1], [-1]]`, `witV = [[1], [0]]`, `witZ = ![0, 1]`):**
   separate atomic theorems certifying zero-collateral oblique erasure, non-symmetry, mean
   preservation, and strict nonzero orthogonal collateral leakage.
-/

set_option autoImplicit false

namespace AtlasWhitebox.Editing.ObliqueBiorthogonalPreNormSurgery

open scoped BigOperators Matrix
open Finset
open AtlasWhitebox.SwiGLU.LayerNormVsRMSNormQuotientSplit
open AtlasWhitebox.SwiGLU.PreLayerNormVsRMSNormInvertibility

/-! ## Section 1: Oblique Biorthogonal Surgery vs. Orthogonal Collateral Leakage -/

section ObliqueVsOrthogonal

variable {n r : Type*} [Fintype n] [Fintype r]

/-- Oblique biorthogonal projector `P = U M Vᵀ` where `M = (Vᵀ U)⁻¹`. -/
def obliqueProj (U V : Matrix n r ℝ) (M : Matrix r r ℝ) : Matrix n n ℝ := U * M * Vᵀ

/-- Oblique feature-annihilating surgery operator `I - P = I - U M Vᵀ`. -/
def obliqueAnnih [DecidableEq n] (U V : Matrix n r ℝ) (M : Matrix r r ℝ) : Matrix n n ℝ :=
  1 - obliqueProj U V M

/-- Orthogonal projector `P_orth = U G⁻¹ Uᵀ` where `G = Uᵀ U`. -/
def orthProj (U : Matrix n r ℝ) (Ginv : Matrix r r ℝ) : Matrix n n ℝ := U * Ginv * Uᵀ

/-- Orthogonal feature-annihilating projector `I - U G⁻¹ Uᵀ`. -/
def orthAnnih [DecidableEq n] (U : Matrix n r ℝ) (Ginv : Matrix r r ℝ) : Matrix n n ℝ :=
  1 - orthProj U Ginv

theorem obliqueProj_idempotent [DecidableEq r] (U V : Matrix n r ℝ) (M : Matrix r r ℝ)
    (hL : M * (Vᵀ * U) = 1) : obliqueProj U V M * obliqueProj U V M = obliqueProj U V M := by
  unfold obliqueProj
  calc (U * M * Vᵀ) * (U * M * Vᵀ) = U * (M * (Vᵀ * U)) * M * Vᵀ := by simp only [Matrix.mul_assoc]
    _ = U * (1 : Matrix r r ℝ) * M * Vᵀ := by rw [hL]
    _ = U * M * Vᵀ := by rw [Matrix.mul_one]

theorem obliqueAnnih_idempotent [DecidableEq n] [DecidableEq r]
    (U V : Matrix n r ℝ) (M : Matrix r r ℝ) (hL : M * (Vᵀ * U) = 1) :
    obliqueAnnih U V M * obliqueAnnih U V M = obliqueAnnih U V M := by
  unfold obliqueAnnih
  simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one,
    obliqueProj_idempotent U V M hL]
  abel

theorem obliqueAnnih_mul_U_zero [DecidableEq n] [DecidableEq r]
    (U V : Matrix n r ℝ) (M : Matrix r r ℝ) (hL : M * (Vᵀ * U) = 1) :
    obliqueAnnih U V M * U = 0 := by
  unfold obliqueAnnih obliqueProj
  rw [Matrix.sub_mul, Matrix.one_mul]
  have hPU : U * M * Vᵀ * U = U := by
    calc U * M * Vᵀ * U = U * (M * (Vᵀ * U)) := by simp only [Matrix.mul_assoc]
      _ = U * (1 : Matrix r r ℝ) := by rw [hL]
      _ = U := Matrix.mul_one U
  rw [hPU, sub_self]

/-- **Exact Feature Annihilation on `col(U)`:** `(I - P) (U α) = 0` for all `α`. -/
theorem obliqueAnnih_annihilates_col [DecidableEq n] [DecidableEq r]
    (U V : Matrix n r ℝ) (M : Matrix r r ℝ) (hL : M * (Vᵀ * U) = 1) (α : r → ℝ) :
    obliqueAnnih U V M *ᵥ (U *ᵥ α) = 0 := by
  rw [Matrix.mulVec_mulVec, obliqueAnnih_mul_U_zero U V M hL, Matrix.zero_mulVec]

/-- **Exact Zero-Interference Preservation of `ker(Vᵀ)`:** `(I - P) z = z` when `Vᵀ z = 0`. -/
theorem obliqueAnnih_preserves_ker_VT [DecidableEq n]
    (U V : Matrix n r ℝ) (M : Matrix r r ℝ) {z : n → ℝ} (hz : Vᵀ *ᵥ z = 0) :
    obliqueAnnih U V M *ᵥ z = z := by
  unfold obliqueAnnih obliqueProj
  rw [Matrix.sub_mulVec, Matrix.one_mulVec, ← Matrix.mulVec_mulVec, hz, Matrix.mulVec_zero, sub_zero]

/-- **Non-Symmetry Forced by Non-Orthogonal Protected Feature (`Pᵀ ≠ P`):** -/
theorem obliqueProj_not_symm_of_cross_overlap [DecidableEq r]
    (U V : Matrix n r ℝ) (M : Matrix r r ℝ) (hL : M * (Vᵀ * U) = 1)
    {z : n → ℝ} (hzV : Vᵀ *ᵥ z = 0) (hzU : Uᵀ *ᵥ z ≠ 0) :
    (obliqueProj U V M)ᵀ ≠ obliqueProj U V M := by
  intro hsym
  have hPz : obliqueProj U V M *ᵥ z = 0 := by
    unfold obliqueProj; rw [← Matrix.mulVec_mulVec, hzV, Matrix.mulVec_zero]
  have hPU : obliqueProj U V M * U = U := by
    unfold obliqueProj
    calc U * M * Vᵀ * U = U * (M * (Vᵀ * U)) := by simp only [Matrix.mul_assoc]
      _ = U * (1 : Matrix r r ℝ) := by rw [hL]
      _ = U := Matrix.mul_one U
  set α : r → ℝ := Uᵀ *ᵥ z
  have hdot0 : dotProduct α α = 0 := by
    calc dotProduct α α = dotProduct (Uᵀ *ᵥ z) α := rfl
      _ = dotProduct z (U *ᵥ α) :=
            (by rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose] :
              dotProduct z (U *ᵥ α) = dotProduct (Uᵀ *ᵥ z) α).symm
      _ = dotProduct z ((obliqueProj U V M * U) *ᵥ α) := by rw [hPU]
      _ = dotProduct z (obliqueProj U V M *ᵥ (U *ᵥ α)) := by rw [← Matrix.mulVec_mulVec]
      _ = dotProduct ((obliqueProj U V M)ᵀ *ᵥ z) (U *ᵥ α) := by
            rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
      _ = dotProduct (obliqueProj U V M *ᵥ z) (U *ᵥ α) := by rw [hsym]
      _ = 0 := by rw [hPz, zero_dotProduct]
  apply hzU; funext j
  have hsq : ∀ i ∈ (Finset.univ : Finset r), 0 ≤ α i * α i := fun i _ => mul_self_nonneg (α i)
  exact mul_self_eq_zero.mp ((Finset.sum_eq_zero_iff_of_nonneg hsq).mp hdot0 j (Finset.mem_univ j))

theorem orthProj_symm [DecidableEq r] (U : Matrix n r ℝ) (Ginv : Matrix r r ℝ)
    (hR : (Uᵀ * U) * Ginv = 1) : (orthProj U Ginv)ᵀ = orthProj U Ginv := by
  have hGsym : Ginvᵀ = Ginv := by
    calc Ginvᵀ = Ginvᵀ * (1 : Matrix r r ℝ) := (Matrix.mul_one _).symm
      _ = Ginvᵀ * ((Uᵀ * U) * Ginv) := by rw [hR]
      _ = (Ginvᵀ * (Uᵀ * U)ᵀ) * Ginv := by
            simp only [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
      _ = ((Uᵀ * U) * Ginv)ᵀ * Ginv := by rw [← Matrix.transpose_mul]
      _ = Ginv := by rw [hR, Matrix.transpose_one, Matrix.one_mul]
  unfold orthProj
  rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose, hGsym, Matrix.mul_assoc]

theorem orthAnnih_collateral_eq [DecidableEq n] (U : Matrix n r ℝ) (Ginv : Matrix r r ℝ)
    (z : n → ℝ) : orthAnnih U Ginv *ᵥ z - z = -(orthProj U Ginv *ᵥ z) := by
  unfold orthAnnih; rw [Matrix.sub_mulVec, Matrix.one_mulVec]; abel

/-- **Strict Non-Zero Collateral Leakage of Orthogonal Projection (`Uᵀ z ≠ 0`):** -/
theorem orthAnnih_collateral_ne_zero [DecidableEq n] [DecidableEq r]
    (U : Matrix n r ℝ) (Ginv : Matrix r r ℝ) (hR : (Uᵀ * U) * Ginv = 1)
    {z : n → ℝ} (hzU : Uᵀ *ᵥ z ≠ 0) : orthAnnih U Ginv *ᵥ z - z ≠ 0 := by
  rw [orthAnnih_collateral_eq]; intro hneg
  have hzero : orthProj U Ginv *ᵥ z = 0 := neg_eq_zero.mp hneg
  apply hzU
  calc Uᵀ *ᵥ z = (1 : Matrix r r ℝ) *ᵥ (Uᵀ *ᵥ z) := (Matrix.one_mulVec _).symm
    _ = ((Uᵀ * U) * Ginv) *ᵥ (Uᵀ *ᵥ z) := by rw [hR]
    _ = Uᵀ *ᵥ ((U * Ginv * Uᵀ) *ᵥ z) := by simp only [Matrix.mulVec_mulVec, Matrix.mul_assoc]
    _ = Uᵀ *ᵥ (orthProj U Ginv *ᵥ z) := rfl
    _ = 0 := by rw [hzero, Matrix.mulVec_zero]

/-- **Rank-1 Cosine-Squared Collateral Norm (`‖-(u · z) u‖² = (u · z)²`):** -/
theorem rank1_orthAnnih_collateral_sq_eq_cos_sq (u z : n → ℝ) (hu : dotProduct u u = 1) :
    let c : n → ℝ := -((dotProduct u z) • u)
    dotProduct c c = (dotProduct u z) ^ 2 := by
  intro c; dsimp only [c]
  rw [neg_dotProduct, dotProduct_neg, neg_neg, smul_dotProduct, dotProduct_smul, smul_eq_mul,
    smul_eq_mul, hu, mul_one, sq]

end ObliqueVsOrthogonal

/-! ## Section 2: Pre-LayerNorm Mean-Subtraction Quotient `C = I - (1/n) 1 1ᵀ` Compatibility -/

section PreLayerNormCompatibility

def onesVec (n : ℕ) : Fin n → ℝ := fun _ => 1
def onesMat (n : ℕ) : Matrix (Fin n) (Fin n) ℝ := fun _ _ => 1

/-- Pre-LayerNorm mean-subtraction matrix `C_n = I_n - (1/n) 1 1ᵀ`. -/
noncomputable def meanCenterMat (n : ℕ) : Matrix (Fin n) (Fin n) ℝ :=
  1 - (1 / (n : ℝ)) • onesMat n

theorem meanCenterMat_symm (n : ℕ) : (meanCenterMat n)ᵀ = meanCenterMat n := by
  unfold meanCenterMat onesMat; ext i j
  simp [Matrix.transpose_apply, Matrix.one_apply, eq_comm]

theorem meanCenterMat_mulVec_apply (n : ℕ) (x : Fin n → ℝ) (i : Fin n) :
    (meanCenterMat n *ᵥ x) i = x i - (∑ j : Fin n, x j) / (n : ℝ) := by
  unfold meanCenterMat onesMat
  rw [Matrix.sub_mulVec, Matrix.one_mulVec, Matrix.smul_mulVec]
  simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Matrix.mulVec, dotProduct, one_mul]; ring

theorem meanCenterMat_mulVec_ones_zero {n : ℕ} (hn : n ≠ 0) :
    meanCenterMat n *ᵥ onesVec n = 0 := by
  ext i; rw [meanCenterMat_mulVec_apply]
  simp only [onesVec, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one,
    Pi.zero_apply]
  rw [div_self (Nat.cast_ne_zero.mpr hn), sub_self]

theorem meanCenterMat_idempotent {n : ℕ} (hn : n ≠ 0) :
    meanCenterMat n * meanCenterMat n = meanCenterMat n := by
  have hn_pos : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn
  have h1sq : onesMat n * onesMat n = (n : ℝ) • onesMat n := by
    ext i j
    simp [onesMat, Matrix.mul_apply, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul]
  unfold meanCenterMat
  rw [Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one,
    Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, Matrix.mul_smul, h1sq, smul_smul, smul_smul,
    show 1 / (n : ℝ) * (1 / (n : ℝ)) * (n : ℝ) = 1 / (n : ℝ) by field_simp [hn_pos]]; abel

private lemma onesMat_mul_eq_zero_iff {n r : ℕ} (A : Matrix (Fin n) (Fin r) ℝ) (hn : n ≠ 0) :
    onesMat n * A = 0 ↔ Aᵀ *ᵥ onesVec n = 0 := by
  constructor
  · intro h; ext j
    have hij := congrFun (congrFun h ⟨0, Nat.pos_of_ne_zero hn⟩) j
    simpa [onesMat, onesVec, Matrix.mul_apply, Matrix.mulVec, dotProduct] using hij
  · intro h; ext i j
    simpa [onesMat, onesVec, Matrix.mul_apply, Matrix.mulVec, dotProduct] using congrFun h j

/-- **Exact Centered-Output Compatibility (`C * P = P ↔ 1ᵀ U = 0`):** -/
theorem meanCenterMat_mul_obliqueProj_eq_iff {n r : ℕ} (hn : n ≠ 0)
    (U V : Matrix (Fin n) (Fin r) ℝ) (M : Matrix (Fin r) (Fin r) ℝ)
    (hL : M * (Vᵀ * U) = 1) :
    meanCenterMat n * obliqueProj U V M = obliqueProj U V M ↔ Uᵀ *ᵥ onesVec n = 0 := by
  constructor
  · intro hCP
    have hPT1 : (obliqueProj U V M)ᵀ *ᵥ onesVec n = 0 := by
      calc (obliqueProj U V M)ᵀ *ᵥ onesVec n
          = (meanCenterMat n * obliqueProj U V M)ᵀ *ᵥ onesVec n := by rw [hCP]
        _ = (obliqueProj U V M)ᵀ *ᵥ (meanCenterMat n *ᵥ onesVec n) := by
              rw [Matrix.transpose_mul, meanCenterMat_symm, Matrix.mulVec_mulVec]
        _ = 0 := by rw [meanCenterMat_mulVec_ones_zero hn, Matrix.mulVec_zero]
    have hV_pull : Uᵀ * (obliqueProj U V M)ᵀ = Uᵀ := by
      unfold obliqueProj
      calc Uᵀ * (U * M * Vᵀ)ᵀ
          = (M * (Vᵀ * U))ᵀ * Uᵀ := by
              rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose,
                Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose]
              simp only [Matrix.mul_assoc]
        _ = Uᵀ := by rw [hL, Matrix.transpose_one, Matrix.one_mul]
    calc Uᵀ *ᵥ onesVec n = (Uᵀ * (obliqueProj U V M)ᵀ) *ᵥ onesVec n := by rw [hV_pull]
      _ = Uᵀ *ᵥ ((obliqueProj U V M)ᵀ *ᵥ onesVec n) := by rw [Matrix.mulVec_mulVec]
      _ = 0 := by rw [hPT1, Matrix.mulVec_zero]
  · intro hU1
    have hCU : meanCenterMat n * U = U := by
      unfold meanCenterMat
      rw [Matrix.sub_mul, Matrix.one_mul, Matrix.smul_mul, (onesMat_mul_eq_zero_iff U hn).mpr hU1,
        smul_zero, sub_zero]
    unfold obliqueProj
    calc meanCenterMat n * (U * M * Vᵀ) = (meanCenterMat n * U) * M * Vᵀ := by simp only [Matrix.mul_assoc]
      _ = U * M * Vᵀ := by rw [hCU]

/-- **Mean Preservation Equivalence (`∀ x, 1ᵀ ((I - P) x) = 1ᵀ x ↔ 1ᵀ U = 0`):** -/
theorem obliqueAnnih_preserves_mean_iff {n r : ℕ} (hn : n ≠ 0)
    (U V : Matrix (Fin n) (Fin r) ℝ) (M : Matrix (Fin r) (Fin r) ℝ)
    (hL : M * (Vᵀ * U) = 1) :
    (∀ x : Fin n → ℝ, dotProduct (onesVec n) (obliqueAnnih U V M *ᵥ x) =
        dotProduct (onesVec n) x) ↔ Uᵀ *ᵥ onesVec n = 0 := by
  rw [← meanCenterMat_mul_obliqueProj_eq_iff hn U V M hL]
  constructor
  · intro hpres
    have hP0 : ∀ x : Fin n → ℝ, dotProduct (onesVec n) (obliqueProj U V M *ᵥ x) = 0 := fun x => by
      have hx := hpres x; unfold obliqueAnnih at hx
      rw [Matrix.sub_mulVec, Matrix.one_mulVec, dotProduct_sub] at hx; linarith
    have h1P : onesMat n * obliqueProj U V M = 0 := by
      ext i j
      have hj := hP0 (Pi.single j 1)
      have hmv : obliqueProj U V M *ᵥ Pi.single j (1 : ℝ) = fun k => obliqueProj U V M k j := by
        ext k
        simp [Matrix.mulVec, dotProduct, Pi.single_apply]
      rw [hmv] at hj
      simpa [onesMat, onesVec, Matrix.mul_apply, dotProduct] using hj
    unfold meanCenterMat; rw [Matrix.sub_mul, Matrix.one_mul, Matrix.smul_mul, h1P, smul_zero, sub_zero]
  · intro hCP x
    have hPT1 : (obliqueProj U V M)ᵀ *ᵥ onesVec n = 0 := by
      calc (obliqueProj U V M)ᵀ *ᵥ onesVec n
          = (meanCenterMat n * obliqueProj U V M)ᵀ *ᵥ onesVec n := by rw [hCP]
        _ = (obliqueProj U V M)ᵀ *ᵥ (meanCenterMat n *ᵥ onesVec n) := by
              rw [Matrix.transpose_mul, meanCenterMat_symm, Matrix.mulVec_mulVec]
        _ = 0 := by rw [meanCenterMat_mulVec_ones_zero hn, Matrix.mulVec_zero]
    have hP0 : dotProduct (onesVec n) (obliqueProj U V M *ᵥ x) = 0 := by
      rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, hPT1, zero_dotProduct]
    unfold obliqueAnnih; rw [Matrix.sub_mulVec, Matrix.one_mulVec, dotProduct_sub, hP0, sub_zero]

/-- **Quotient-Descent Equivalence (`P * C = P ↔ 1ᵀ V = 0`):** -/
theorem obliqueProj_mul_meanCenterMat_eq_iff {n r : ℕ} (hn : n ≠ 0)
    (U V : Matrix (Fin n) (Fin r) ℝ) (M : Matrix (Fin r) (Fin r) ℝ)
    (hR : (Vᵀ * U) * M = 1) :
    obliqueProj U V M * meanCenterMat n = obliqueProj U V M ↔ Vᵀ *ᵥ onesVec n = 0 := by
  have hP : (obliqueProj U V M)ᵀ = obliqueProj V U Mᵀ := by
    unfold obliqueProj
    rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
  have htr : (obliqueProj U V M * meanCenterMat n = obliqueProj U V M) ↔
      (meanCenterMat n * obliqueProj V U Mᵀ = obliqueProj V U Mᵀ) := by
    constructor
    · intro h; have ht := congrArg Matrix.transpose h
      rwa [Matrix.transpose_mul, meanCenterMat_symm, hP] at ht
    · intro h; have ht := congrArg Matrix.transpose h
      rw [Matrix.transpose_mul, meanCenterMat_symm, ← hP, Matrix.transpose_transpose] at ht; exact ht
  have hL' : Mᵀ * (Uᵀ * V) = 1 := by
    calc Mᵀ * (Uᵀ * V) = ((Vᵀ * U) * M)ᵀ := by
            rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose]
      _ = 1 := by rw [hR, Matrix.transpose_one]
  rw [htr, meanCenterMat_mul_obliqueProj_eq_iff hn V U Mᵀ hL']

/-- **Exact Commutation of Centered Oblique Surgery with `meanCenterMat n`:** -/
theorem obliqueAnnih_commutes_meanCenterMat_of_centered {n r : ℕ} (hn : n ≠ 0)
    (U V : Matrix (Fin n) (Fin r) ℝ) (M : Matrix (Fin r) (Fin r) ℝ)
    (hL : M * (Vᵀ * U) = 1) (hR : (Vᵀ * U) * M = 1)
    (hU : Uᵀ *ᵥ onesVec n = 0) (hV : Vᵀ *ᵥ onesVec n = 0) :
    meanCenterMat n * obliqueAnnih U V M = obliqueAnnih U V M * meanCenterMat n := by
  have hCP := (meanCenterMat_mul_obliqueProj_eq_iff hn U V M hL).mpr hU
  have hPC := (obliqueProj_mul_meanCenterMat_eq_iff hn U V M hR).mpr hV
  unfold obliqueAnnih; rw [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, Matrix.one_mul, hCP, hPC]

/-- For symmetric orthogonal surgery (`V = U`), `1ᵀ U = 0` alone gives full commutation. -/
theorem orthAnnih_commutes_meanCenterMat_of_centered {n r : ℕ} (hn : n ≠ 0)
    (U : Matrix (Fin n) (Fin r) ℝ) (Ginv : Matrix (Fin r) (Fin r) ℝ)
    (hL : Ginv * (Uᵀ * U) = 1) (hR : (Uᵀ * U) * Ginv = 1) (hU : Uᵀ *ᵥ onesVec n = 0) :
    meanCenterMat n * orthAnnih U Ginv = orthAnnih U Ginv * meanCenterMat n :=
  obliqueAnnih_commutes_meanCenterMat_of_centered hn U U Ginv hL hR hU hU

/-- Direct bridge to `LayerNormVsRMSNormQuotientSplit.centerProj (unitOnes n)`. -/
theorem centerProj_unitOnes_eq_meanCenterMat {n : ℕ} (hn : 1 ≤ n)
    (x : EuclideanSpace ℝ (Fin n)) (i : Fin n) :
    (centerProj (unitOnes n) x) i = (meanCenterMat n *ᵥ (fun j => x j)) i := by
  rw [centerProj_unitOnes_apply hn x i, meanCenterMat_mulVec_apply]

theorem preLayerNormResBlock_obliqueSurgery_commutes_centerProj {n r : ℕ} (hn : 1 ≤ n)
    (U V : Matrix (Fin n) (Fin r) ℝ) (M : Matrix (Fin r) (Fin r) ℝ)
    (hL : M * (Vᵀ * U) = 1) (hR : (Vᵀ * U) * M = 1)
    (hU : Uᵀ *ᵥ onesVec n = 0) (hV : Vᵀ *ᵥ onesVec n = 0)
    (x : EuclideanSpace ℝ (Fin n)) :
    let S : EuclideanSpace ℝ (Fin n) → EuclideanSpace ℝ (Fin n) :=
      fun y => WithLp.toLp 2 (obliqueAnnih U V M *ᵥ fun j => y j)
    centerProj (unitOnes n) (S x) = S (centerProj (unitOnes n) x) := by
  intro S
  have hcomm := obliqueAnnih_commutes_meanCenterMat_of_centered (by omega) U V M hL hR hU hV
  ext i
  rw [centerProj_unitOnes_eq_meanCenterMat hn (S x) i]
  have hC : (fun j => (centerProj (unitOnes n) x) j) = meanCenterMat n *ᵥ (fun j => x j) :=
    funext fun j => centerProj_unitOnes_eq_meanCenterMat hn x j
  change (meanCenterMat n *ᵥ (obliqueAnnih U V M *ᵥ fun j => x j)) i =
    (obliqueAnnih U V M *ᵥ fun j => (centerProj (unitOnes n) x) j) i
  rw [hC, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, hcomm]

end PreLayerNormCompatibility

/-! ## Section 3: Explicit 2-D Finite Witness -/

section ExplicitWitness

def witU : Matrix (Fin 2) (Fin 1) ℝ := ![![1], ![-1]]
def witV : Matrix (Fin 2) (Fin 1) ℝ := ![![1], ![0]]
def witZ : Fin 2 → ℝ := ![0, 1]

theorem witness_VT_U_eq_one : witVᵀ * witU = (1 : Matrix (Fin 1) (Fin 1) ℝ) := by
  ext i j; fin_cases i; fin_cases j; simp [witU, witV, Matrix.mul_apply, Fin.sum_univ_two]

theorem witness_U_centered : witUᵀ *ᵥ onesVec 2 = 0 := by
  ext j; fin_cases j; simp [witU, onesVec, Matrix.mulVec, dotProduct, Fin.sum_univ_two]

theorem witness_oblique_annihilates_u : obliqueAnnih witU witV 1 *ᵥ (witU *ᵥ ![1]) = 0 :=
  obliqueAnnih_annihilates_col witU witV 1 (by rw [Matrix.one_mul, witness_VT_U_eq_one]) ![1]

theorem witness_oblique_preserves_z : obliqueAnnih witU witV 1 *ᵥ witZ = witZ :=
  obliqueAnnih_preserves_ker_VT witU witV 1 (by
    ext j; fin_cases j; simp [witV, witZ, Matrix.mulVec, dotProduct, Fin.sum_univ_two])

theorem witness_oblique_not_symm : (obliqueProj witU witV 1)ᵀ ≠ obliqueProj witU witV 1 := by
  have hzV : witVᵀ *ᵥ witZ = 0 := by
    ext j; fin_cases j; simp [witV, witZ, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  have hzU : witUᵀ *ᵥ witZ ≠ 0 := by
    intro h0; have h := congrFun h0 0
    simp [witU, witZ, Matrix.mulVec, dotProduct, Fin.sum_univ_two] at h
  exact obliqueProj_not_symm_of_cross_overlap witU witV 1
    (by rw [Matrix.one_mul, witness_VT_U_eq_one]) hzV hzU

theorem witness_oblique_centered_compat :
    meanCenterMat 2 * obliqueProj witU witV 1 = obliqueProj witU witV 1 :=
  (meanCenterMat_mul_obliqueProj_eq_iff (by norm_num) witU witV 1
    (by rw [Matrix.one_mul, witness_VT_U_eq_one])).mpr witness_U_centered

theorem witness_orth_leaks_nonzero_collateral :
    orthAnnih witU ((1 / 2 : ℝ) • 1) *ᵥ witZ - witZ ≠ 0 := by
  have hR : (witUᵀ * witU) * ((1 / 2 : ℝ) • (1 : Matrix (Fin 1) (Fin 1) ℝ)) = 1 := by
    ext i j; fin_cases i; fin_cases j; simp [witU, Matrix.mul_apply, Fin.sum_univ_two]; norm_num
  refine orthAnnih_collateral_ne_zero witU ((1 / 2 : ℝ) • 1) hR ?_
  intro h0; have h := congrFun h0 0
  simp [witU, witZ, Matrix.mulVec, dotProduct, Fin.sum_univ_two] at h

end ExplicitWitness

end AtlasWhitebox.Editing.ObliqueBiorthogonalPreNormSurgery
