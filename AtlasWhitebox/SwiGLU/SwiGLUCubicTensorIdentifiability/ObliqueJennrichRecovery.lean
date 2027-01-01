import Mathlib
import AtlasWhitebox.Editing.ObliqueBiorthogonalPreNormSurgery

/-!
# Oblique & Untied Jennrich Matrix-Pencil Identifiability and Biorthogonal Atom Projectors

Extends `SwiGLUCubicTensorIdentifiability` beyond tied collinear orthonormal neurons
(`OrthogonalRecovery`) to **obliquely correlated** (`Aᵀ A ≠ I_k`) and **untied** (`A ≠ B`, i.e.,
`W_gate ≠ W_up`) rank-`k` third-order bilinear-cubic slices:

1. **Two-Slice Jennrich Matrix-Pencil Similarity (`jennrich_pencil_similarity_diagonalization`):**
   For invertible `k × k` reduced factor matrices `A` (gate columns) and `B` (untied up columns)
   and readout slice weights `α, β : k → ℝ` with `∀ i, β i ≠ 0`, the slices
   `T₁ = A diag(α) Bᵀ` and `T₂ = A diag(β) Bᵀ` satisfy
   `T₁ T₂⁻¹ = A diag(α / β) A⁻¹`, turning oblique factor recovery into an ordinary matrix
   eigenproblem with zero iterative optimization.
2. **Oblique Eigenvector Uniqueness Up to Permutation & Scale (`jennrich_oblique_eigenvec_unique_atom`):**
   Whenever the slice ratios `ρ_i = α_i / β_i` are pairwise distinct (`Function.Injective ρ`),
   every nonzero eigenvector `v` of `A diag(ρ) A⁻¹` aligns uniquely with a single true column
   `col(A, i₀)` (`∃! i₀, ∃ c ≠ 0, v = c • col(A, i₀)`), breaking `GL(k)` and `O(k)` superposition
   mixing even under arbitrary inter-feature correlation.
3. **Dual Biorthogonal Atom Resolution of the Identity (`jennrichAtomProj_*`):**
   Each rank-1 oblique projector `P_i = col(A, i) ⊗ row(A⁻¹, i)` satisfies `P_i² = P_i`,
   `P_i P_j = 0` (`i ≠ j`), `∑_i P_i = 1`, and `P_i col(A, j) = 0` (`i ≠ j`), directly supplying
   zero-collateral surgical projectors for `ObliqueBiorthogonalPreNormSurgery`.
4. **Explicit 2-D Oblique Untied Witness (`cos θ = 3/5 ≠ 0`, `witA ≠ witB`):**
   Concrete non-orthogonal untied matrix pair certified at exact rational coordinates.

Literature: Harshman / Jennrich (1970); Kruskal (*LAA* 1977); Anandkumar et al. (*JMLR* 2014).
-/

set_option autoImplicit false

namespace AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability

open scoped BigOperators Matrix
open Finset Matrix

noncomputable section

section ObliqueJennrichPencil

variable {d_in k : Type*} [Fintype k] [DecidableEq k]

/-- Asymmetric rank-`k` third-order bilinear-cubic slice `T(α) = A diag(α) Bᵀ`. -/
def cubicSliceMat (A B : Matrix d_in k ℝ) (α : k → ℝ) : Matrix d_in d_in ℝ :=
  A * Matrix.diagonal α * Bᵀ

/-- Entrywise rank-1 atom expansion of `cubicSliceMat`: `(A diag(α) Bᵀ)_{r,s} = ∑_i A_{r,i} α_i B_{s,i}`. -/
theorem cubicSliceMat_apply (A B : Matrix d_in k ℝ) (α : k → ℝ) (r s : d_in) :
    cubicSliceMat A B α r s = ∑ i : k, A r i * α i * B s i := by
  unfold cubicSliceMat
  simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.diagonal_apply, mul_ite, mul_zero,
    Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]

/-- Explicit inverse of a square invertible slice `T(β) = A diag(β) Bᵀ`:
`(B⁻¹)ᵀ diag(β⁻¹) A⁻¹`. -/
def jennrichDualInv (A_inv B_inv : Matrix k k ℝ) (β : k → ℝ) : Matrix k k ℝ :=
  B_invᵀ * Matrix.diagonal (fun i => (β i)⁻¹) * A_inv

/-- Right-inverse verification: `(A diag(β) Bᵀ) ((B⁻¹)ᵀ diag(β⁻¹) A⁻¹) = 1` when `∀ i, β i ≠ 0`. -/
theorem jennrichDualInv_right_inv
    (A A_inv B B_inv : Matrix k k ℝ)
    (hA_right : A * A_inv = 1)
    (hBt_right : Bᵀ * B_invᵀ = 1)
    (β : k → ℝ) (hβ : ∀ i : k, β i ≠ 0) :
    cubicSliceMat A B β * jennrichDualInv A_inv B_inv β = 1 := by
  unfold cubicSliceMat jennrichDualInv
  have hdiag : Matrix.diagonal β * Matrix.diagonal (fun i => (β i)⁻¹) = (1 : Matrix k k ℝ) := by
    ext i j
    by_cases hij : i = j
    · subst hij; simp [mul_inv_cancel₀ (hβ i)]
    · simp [hij]
  calc (A * Matrix.diagonal β * Bᵀ) * (B_invᵀ * Matrix.diagonal (fun i => (β i)⁻¹) * A_inv)
      = A * Matrix.diagonal β * (Bᵀ * B_invᵀ) * Matrix.diagonal (fun i => (β i)⁻¹) * A_inv := by
          simp only [Matrix.mul_assoc]
    _ = A * (Matrix.diagonal β * Matrix.diagonal (fun i => (β i)⁻¹)) * A_inv := by
          rw [hBt_right, Matrix.mul_one]; simp only [Matrix.mul_assoc]
    _ = A * A_inv := by rw [hdiag, Matrix.mul_one]
    _ = 1 := hA_right

/-- **Jennrich Two-Slice Matrix-Pencil Similarity Diagonalization:**
for arbitrary invertible (not necessarily orthogonal or tied) factor matrices `A, B`,
`T(α) T(β)⁻¹ = A diag(α / β) A⁻¹`. -/
theorem jennrich_pencil_similarity_diagonalization
    (A A_inv B B_inv : Matrix k k ℝ)
    (hBt_right : Bᵀ * B_invᵀ = 1) :
    ∀ (α β : k → ℝ),
      cubicSliceMat A B α * jennrichDualInv A_inv B_inv β =
        A * Matrix.diagonal (fun i => α i / β i) * A_inv := by
  intro α β
  unfold cubicSliceMat jennrichDualInv
  have hdiag : Matrix.diagonal α * Matrix.diagonal (fun i => (β i)⁻¹) =
      Matrix.diagonal (fun i => α i / β i) := by
    ext i j
    by_cases hij : i = j <;> simp [hij, div_eq_mul_inv]
  calc (A * Matrix.diagonal α * Bᵀ) * (B_invᵀ * Matrix.diagonal (fun i => (β i)⁻¹) * A_inv)
      = A * Matrix.diagonal α * (Bᵀ * B_invᵀ) * Matrix.diagonal (fun i => (β i)⁻¹) * A_inv := by
          simp only [Matrix.mul_assoc]
    _ = A * (Matrix.diagonal α * Matrix.diagonal (fun i => (β i)⁻¹)) * A_inv := by
          rw [hBt_right, Matrix.mul_one]
          simp only [Matrix.mul_assoc]
    _ = A * Matrix.diagonal (fun i => α i / β i) * A_inv := by rw [hdiag]

/-- Every column `col(A, i)` of `A` is an exact eigenvector of `A diag(ρ) A⁻¹` with eigenvalue `ρ i`. -/
theorem jennrich_pencil_col_eigenvec
    (A A_inv : Matrix k k ℝ) (hA_left : A_inv * A = 1) (ρ : k → ℝ) (i : k) :
    (A * Matrix.diagonal ρ * A_inv) *ᵥ (fun r => A r i) = ρ i • (fun r => A r i) := by
  have hcol : A_inv *ᵥ (fun r => A r i) = fun j => if j = i then 1 else 0 := by
    ext j
    have h := congrFun (congrFun hA_left j) i
    simpa [Matrix.mul_apply, Matrix.mulVec, dotProduct, Matrix.one_apply] using h
  rw [Matrix.mul_assoc, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, hcol]
  have hdiag : Matrix.diagonal ρ *ᵥ (fun j : k => if j = i then (1 : ℝ) else 0) =
      fun j : k => if j = i then ρ i else 0 := by
    ext j
    simp only [Matrix.mulVec, dotProduct, Matrix.diagonal_apply, mul_ite, mul_one, mul_zero]
    by_cases hji : j = i <;> simp [hji]
  rw [hdiag]
  ext r
  simp [Matrix.mulVec, dotProduct, mul_ite, mul_zero, smul_eq_mul, mul_comm]

/-- **Jennrich Oblique Eigenvector Uniqueness (`GL(k) → S_k × (ℝˣ)^k`):**
when the slice ratios `ρ : k → ℝ` are pairwise distinct (`Function.Injective ρ`), ANY nonzero
eigenvector `v` of `A diag(ρ) A⁻¹` is a nonzero scalar multiple of a unique column `col(A, i₀)`,
even when `A`'s columns have arbitrary oblique correlations. -/
theorem jennrich_oblique_eigenvec_unique_atom
    (A A_inv : Matrix k k ℝ)
    (hA_left : A_inv * A = 1)
    (hA_right : A * A_inv = 1)
    (ρ : k → ℝ) (hdist : Function.Injective ρ)
    {v : k → ℝ} (hv : v ≠ 0) {μ : ℝ}
    (heig : (A * Matrix.diagonal ρ * A_inv) *ᵥ v = μ • v) :
    ∃! i₀ : k, ∃ c : ℝ, c ≠ 0 ∧ v = c • (fun r => A r i₀) := by
  set w : k → ℝ := A_inv *ᵥ v
  have hw_recover : A *ᵥ w = v := by
    dsimp [w]
    rw [Matrix.mulVec_mulVec, hA_right, Matrix.one_mulVec]
  have hw_ne : w ≠ 0 := by
    intro h0
    apply hv
    rw [← hw_recover, h0, Matrix.mulVec_zero]
  have hcoord : ∀ j : k, ρ j * w j = μ * w j := by
    intro j
    have hmul : A_inv *ᵥ ((A * Matrix.diagonal ρ * A_inv) *ᵥ v) = A_inv *ᵥ (μ • v) :=
      congrArg (A_inv *ᵥ ·) heig
    have hlhs : A_inv *ᵥ ((A * Matrix.diagonal ρ * A_inv) *ᵥ v) = Matrix.diagonal ρ *ᵥ w := by
      dsimp [w]
      calc A_inv *ᵥ ((A * Matrix.diagonal ρ * A_inv) *ᵥ v)
          = ((A_inv * A) * Matrix.diagonal ρ * A_inv) *ᵥ v := by
              simp only [Matrix.mulVec_mulVec, Matrix.mul_assoc]
        _ = (Matrix.diagonal ρ * A_inv) *ᵥ v := by rw [hA_left, Matrix.one_mul]
        _ = Matrix.diagonal ρ *ᵥ (A_inv *ᵥ v) := by rw [Matrix.mulVec_mulVec]
    rw [hlhs, Matrix.mulVec_smul] at hmul
    have hj := congrFun hmul j
    simpa [w, Matrix.mulVec, dotProduct, Matrix.diagonal_apply, Pi.smul_apply, smul_eq_mul] using hj
  obtain ⟨i₀, hi₀⟩ : ∃ i₀ : k, w i₀ ≠ 0 := Function.ne_iff.mp hw_ne
  have hμ : ρ i₀ = μ := by
    have h0 : (ρ i₀ - μ) * w i₀ = 0 := by linear_combination hcoord i₀
    exact sub_eq_zero.mp ((mul_eq_zero.mp h0).resolve_right hi₀)
  have hw_other : ∀ j : k, j ≠ i₀ → w j = 0 := by
    intro j hj
    have h0 : (ρ j - ρ i₀) * w j = 0 := by
      rw [hμ]; linear_combination hcoord j
    have hne_ρ : ρ j - ρ i₀ ≠ 0 := sub_ne_zero.mpr (fun heq => hj (hdist heq))
    exact (mul_eq_zero.mp h0).resolve_left hne_ρ
  have hv_eq : v = w i₀ • (fun r => A r i₀) := by
    rw [← hw_recover]
    ext r
    simp only [Matrix.mulVec, dotProduct, Pi.smul_apply, smul_eq_mul]
    rw [Finset.sum_eq_single i₀]
    · ring
    · intro j _ hj; rw [hw_other j hj, mul_zero]
    · intro habs; exact absurd (Finset.mem_univ i₀) habs
  refine ⟨i₀, ⟨w i₀, hi₀, hv_eq⟩, ?_⟩
  intro i₁ ⟨c₁, hc₁, hv₁⟩
  by_contra hne
  have h1 : A_inv *ᵥ v = c₁ • (A_inv *ᵥ (fun r => A r i₁)) := by
    rw [hv₁, Matrix.mulVec_smul]
  have hi₁_at_i₀ := congrFun h1 i₀
  have hdelta : (A_inv *ᵥ (fun r => A r i₁)) i₀ = 0 := by
    have h := congrFun (congrFun hA_left i₀) i₁
    simpa [Matrix.mul_apply, Matrix.mulVec, dotProduct, Matrix.one_apply, Ne.symm hne] using h
  rw [Pi.smul_apply, hdelta, smul_zero] at hi₁_at_i₀
  exact hi₀ hi₁_at_i₀

/-- Rank-1 oblique biorthogonal atom projector `P_i = col(A, i) ⊗ row(A⁻¹, i)`. -/
def jennrichAtomProj (A A_inv : Matrix k k ℝ) (i : k) : Matrix k k ℝ :=
  Matrix.of (fun r s => A r i * A_inv i s)

/-- Idempotence of each individual oblique atom projector: `P_i * P_i = P_i`. -/
theorem jennrichAtomProj_idempotent
    (A A_inv : Matrix k k ℝ) (hA_left : A_inv * A = 1) (i : k) :
    jennrichAtomProj A A_inv i * jennrichAtomProj A A_inv i = jennrichAtomProj A A_inv i := by
  ext r s
  simp only [jennrichAtomProj, Matrix.mul_apply, Matrix.of_apply]
  have hsum : ∑ m : k, (A r i * A_inv i m) * (A m i * A_inv i s) =
      A r i * (∑ m : k, A_inv i m * A m i) * A_inv i s := by
    rw [Finset.mul_sum, Finset.sum_mul]
    refine Finset.sum_congr rfl fun m _ => by ring
  rw [hsum]
  have hii : ∑ m : k, A_inv i m * A m i = 1 := by
    have h := congrFun (congrFun hA_left i) i
    simpa [Matrix.mul_apply] using h
  rw [hii, mul_one]

/-- Mutual annihilation of distinct oblique atom projectors: `i ≠ j → P_i * P_j = 0`. -/
theorem jennrichAtomProj_orth_sibling
    (A A_inv : Matrix k k ℝ) (hA_left : A_inv * A = 1) {i j : k} (hij : i ≠ j) :
    jennrichAtomProj A A_inv i * jennrichAtomProj A A_inv j = 0 := by
  ext r s
  simp only [jennrichAtomProj, Matrix.mul_apply, Matrix.of_apply, Matrix.zero_apply]
  have hsum : ∑ m : k, (A r i * A_inv i m) * (A m j * A_inv j s) =
      A r i * (∑ m : k, A_inv i m * A m j) * A_inv j s := by
    rw [Finset.mul_sum, Finset.sum_mul]
    refine Finset.sum_congr rfl fun m _ => by ring
  rw [hsum]
  have hij0 : ∑ m : k, A_inv i m * A m j = 0 := by
    have h := congrFun (congrFun hA_left i) j
    simpa [Matrix.mul_apply, Matrix.one_apply, hij] using h
  rw [hij0, mul_zero, zero_mul]

/-- **Exact Biorthogonal Resolution of the Identity:** `∑_i P_i = 1` (zero reconstruction residual). -/
theorem jennrichAtomProj_sum_eq_one
    (A A_inv : Matrix k k ℝ) (hA_right : A * A_inv = 1) :
    (∑ i : k, jennrichAtomProj A A_inv i) = 1 := by
  ext r s
  simp only [Matrix.sum_apply, jennrichAtomProj, Matrix.of_apply]
  have h := congrFun (congrFun hA_right r) s
  simpa [Matrix.mul_apply] using h

/-- **Zero Sibling Collateral Leakage:** `P_i` annihilates every sibling oblique column `j ≠ i`. -/
theorem jennrichAtomProj_zero_sibling_leakage
    (A A_inv : Matrix k k ℝ) (hA_left : A_inv * A = 1) {i j : k} (hij : i ≠ j) :
    jennrichAtomProj A A_inv i *ᵥ (fun r => A r j) = 0 := by
  ext r
  simp only [jennrichAtomProj, Matrix.mulVec, dotProduct, Matrix.of_apply, Pi.zero_apply]
  have hsum : ∑ s : k, (A r i * A_inv i s) * A s j = A r i * (∑ s : k, A_inv i s * A s j) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun s _ => by ring
  rw [hsum]
  have hij0 : ∑ s : k, A_inv i s * A s j = 0 := by
    have h := congrFun (congrFun hA_left i) j
    simpa [Matrix.mul_apply, Matrix.one_apply, hij] using h
  rw [hij0, mul_zero]

end ObliqueJennrichPencil

/-! ## Explicit 2-D Oblique (`cos θ = 3/5`) & Untied (`witA ≠ witB`) Witness -/

section Concrete2DWitness

/-- Non-orthogonal unit-norm 2-D gate factor matrix with column inner product `3/5 ≠ 0`. -/
def witJennrichA : Matrix (Fin 2) (Fin 2) ℝ := !![1, 3 / 5; 0, 4 / 5]

/-- Exact inverse of `witJennrichA`. -/
def witJennrichAInv : Matrix (Fin 2) (Fin 2) ℝ := !![1, -(3 / 4); 0, 5 / 4]

/-- Untied 2-D up-projection factor matrix (`witJennrichB ≠ witJennrichA`). -/
def witJennrichB : Matrix (Fin 2) (Fin 2) ℝ := !![1, 0; 1 / 2, 1]

/-- Exact inverse of `witJennrichB`. -/
def witJennrichBInv : Matrix (Fin 2) (Fin 2) ℝ := !![1, 0; -(1 / 2), 1]

/-- The columns of `witJennrichA` are genuinely oblique (`⟨a₀, a₁⟩ = 3/5 ≠ 0`). -/
theorem witJennrichA_oblique_overlap :
    (∑ r : Fin 2, witJennrichA r 0 * witJennrichA r 1) = 3 / 5 := by
  simp [witJennrichA, Fin.sum_univ_two]

/-- The witness SwiGLU pair is genuinely untied (`witJennrichA ≠ witJennrichB`). -/
theorem witJennrich_untied : witJennrichA ≠ witJennrichB := by
  intro h
  have h01 := congrFun (congrFun h 0) 1
  simp [witJennrichA, witJennrichB] at h01

theorem witJennrichA_left_inv : witJennrichAInv * witJennrichA = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;> (simp [witJennrichA, witJennrichAInv, Matrix.mul_apply]; try norm_num)

theorem witJennrichA_right_inv : witJennrichA * witJennrichAInv = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;> (simp [witJennrichA, witJennrichAInv, Matrix.mul_apply]; try norm_num)

theorem witJennrichBt_right_inv : witJennrichBᵀ * witJennrichBInvᵀ = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [witJennrichB, witJennrichBInv, Matrix.mul_apply, Matrix.transpose_apply]

/-- Concrete verification of zero sibling leakage on the oblique `cos θ = 3/5` witness. -/
theorem witJennrich_zero_sibling_leakage :
    jennrichAtomProj witJennrichA witJennrichAInv 0 *ᵥ (fun r => witJennrichA r 1) = 0 :=
  jennrichAtomProj_zero_sibling_leakage witJennrichA witJennrichAInv witJennrichA_left_inv (by decide)

end Concrete2DWitness

end

end AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability
