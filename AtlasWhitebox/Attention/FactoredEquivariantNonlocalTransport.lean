import Mathlib

/-!
# Factored `S_K`-Equivariant Nonlocal Spatial Transport & Schulz-Hotelling Gram Preconditioning

Formalizes the closed-form visual cortex equations backing nonlocal transport benchmark R41B:

1. **Factored Nonlocal Correspondence & `M5 == 0` Birth/GROW Invariance (`factoredTransport_*`):**
   `factoredTransport Q K_mat W_corr Z = Q * (W_corr * (K_matᵀ * Z))` equals dense spatial
   correspondence `(Q * W_corr * K_matᵀ) * Z` at `O(N d_k K)` complexity, and vanishes identically
   at `W_corr = 0` (`factoredTransport_zero_weight_m5`).
2. **Exact `S_K` Color-Permutation Equivariance (`factoredTransport_color_equivariant`):**
   Whenever the structural query/key maps `ΦQ, ΦK` are invariant under foreground color permutations
   `σ ∈ Perm(Col)` (e.g., morphological occupancy, degree, cavity, or component-area channels),
   `factoredTransport` commutes identically with every color permutation `σ`.
3. **2×2 Rook-Switch Axial Blindness vs. Nonlocal Separation on `Fin 4 × Fin 4`:**
   Constructs two `{0, 1}` boards `rookBoard1, rookBoard2` with **identical pixel values at `(0, 0)`,
   identical row sums across ALL 4 rows, identical column sums across ALL 4 columns, and identical
   global mass**, yet opposite values at off-axis cell `(2, 2)`, proving every local + axial PDE
   readout at `(0, 0)` is blind while 1-hop `factoredTransport` separates them cleanly.
4. **Schulz-Hotelling Quadratic Residual Contraction (`schulzHotelling_*`):**
   Proves `1 - G (X (2 • 1 - G X)) = (1 - G X)²` and its `m`-step doubly-exponential iterate
   `1 - G (step^[m] X) = (1 - G X)^(2^m)` using pure matrix multiplications (zero matrix inverse).
-/

set_option autoImplicit false

namespace AtlasWhitebox.Attention.FactoredEquivariantNonlocalTransport

open scoped BigOperators Matrix
open Finset Matrix

section FactoredEquivariantTransport

variable {Pos Ch Col : Type*} [Fintype Pos] [Fintype Ch]

/-- Low-rank factored nonlocal spatial correspondence operator `Q (W_corr (Kᵀ Z))`. -/
def factoredTransport (Q K_mat : Matrix Pos Ch ℝ) (W_corr : Matrix Ch Ch ℝ)
    (Z : Matrix Pos Col ℝ) : Matrix Pos Col ℝ :=
  Q * (W_corr * (K_matᵀ * Z))

/-- Exact algebraic equivalence between dense `(Q W_corr Kᵀ) Z` and factored `Q (W_corr (Kᵀ Z))`. -/
theorem factoredTransport_eq_dense_attention
    (Q K_mat : Matrix Pos Ch ℝ) (W_corr : Matrix Ch Ch ℝ) (Z : Matrix Pos Col ℝ) :
    (Q * W_corr * K_matᵀ) * Z = factoredTransport Q K_mat W_corr Z := by
  unfold factoredTransport
  simp only [Matrix.mul_assoc]

/-- Exact `M5 == 0` birth/GROW invariance: `W_corr = 0` introduces zero perturbation on any canvas `Z`. -/
theorem factoredTransport_zero_weight_m5
    (Q K_mat : Matrix Pos Ch ℝ) (Z : Matrix Pos Col ℝ) :
    factoredTransport Q K_mat 0 Z = 0 := by
  unfold factoredTransport
  rw [Matrix.zero_mul, Matrix.mul_zero]

/-- Action of a color permutation `σ ∈ Perm(Col)` on a spatial-color canvas `Z : Matrix Pos Col ℝ`. -/
def permCols (σ : Equiv.Perm Col) (Z : Matrix Pos Col ℝ) : Matrix Pos Col ℝ :=
  Matrix.of (fun p c => Z p (σ.symm c))

/-- **Exact `S_K` Color-Permutation Equivariance of Structural Nonlocal Transport:**
if `ΦQ` and `ΦK` are color-permutation-invariant structural maps (`Φ(permCols σ Z) = Φ(Z)`),
then `factoredTransport` commutes identically with every color permutation `σ ∈ Perm(Col)`. -/
theorem factoredTransport_color_equivariant
    (ΦQ ΦK : Matrix Pos Col ℝ → Matrix Pos Ch ℝ)
    (hQ : ∀ (σ : Equiv.Perm Col) (Z : Matrix Pos Col ℝ), ΦQ (permCols σ Z) = ΦQ Z)
    (hK : ∀ (σ : Equiv.Perm Col) (Z : Matrix Pos Col ℝ), ΦK (permCols σ Z) = ΦK Z)
    (W_corr : Matrix Ch Ch ℝ) (σ : Equiv.Perm Col) (Z : Matrix Pos Col ℝ) :
    factoredTransport (ΦQ (permCols σ Z)) (ΦK (permCols σ Z)) W_corr (permCols σ Z) =
      permCols σ (factoredTransport (ΦQ Z) (ΦK Z) W_corr Z) := by
  rw [hQ σ Z, hK σ Z]
  ext p c
  simp only [factoredTransport, permCols, Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply]

end FactoredEquivariantTransport

/-! ## 2×2 Rook-Switch Local + Axial Blindness vs. Nonlocal Separation on `Fin 4 × Fin 4` -/

section AxialBlindnessVsNonlocal

/-- `{0, 1}` board with active off-diagonal rook pair `(1, 2)` and `(2, 1)`. -/
def rookBoard1 : Fin 4 → Fin 4 → ℝ :=
  fun r c => if (r = 1 ∧ c = 2) ∨ (r = 2 ∧ c = 1) then 1 else 0

/-- `{0, 1}` board with active diagonal rook pair `(1, 1)` and `(2, 2)`. -/
def rookBoard2 : Fin 4 → Fin 4 → ℝ :=
  fun r c => if (r = 1 ∧ c = 1) ∨ (r = 2 ∧ c = 2) then 1 else 0

theorem rookBoards_agree_at_origin : rookBoard1 0 0 = rookBoard2 0 0 := rfl

/-- Every row `r : Fin 4` has the exact same row sum on `rookBoard1` and `rookBoard2`. -/
theorem rookBoards_all_row_sums_eq (r : Fin 4) :
    (∑ c : Fin 4, rookBoard1 r c) = ∑ c : Fin 4, rookBoard2 r c := by
  fin_cases r <;> simp [rookBoard1, rookBoard2]

/-- Every column `c : Fin 4` has the exact same column sum on `rookBoard1` and `rookBoard2`. -/
theorem rookBoards_all_col_sums_eq (c : Fin 4) :
    (∑ r : Fin 4, rookBoard1 r c) = ∑ r : Fin 4, rookBoard2 r c := by
  fin_cases c <;> simp [rookBoard1, rookBoard2]

/-- Both boards have identical global foreground mass (`2`). -/
theorem rookBoards_global_sum_eq :
    (∑ r : Fin 4, ∑ c : Fin 4, rookBoard1 r c) = ∑ r : Fin 4, ∑ c : Fin 4, rookBoard2 r c := by
  refine Finset.sum_congr rfl fun r _ => rookBoards_all_row_sums_eq r

/-- Yet `rookBoard1` and `rookBoard2` differ at off-axis cell `(2, 2)` (`0 ≠ 1`), proving that ANY
readout depending solely on `(Z 0 0, rowSums Z, colSums Z)` is blind to `(2, 2)`. -/
theorem rookBoards_differ_off_axis : rookBoard1 2 2 ≠ rookBoard2 2 2 := by
  simp [rookBoard1, rookBoard2]

/-- Nonlocal 1-channel factored correspondence from key `(2, 2)` to query `(0, 0)` evaluates to `0`
on `rookBoard1`. -/
theorem factoredTransport_rookBoard1_eq_zero :
    let Q : Matrix (Fin 4 × Fin 4) (Fin 1) ℝ := Matrix.of (fun p _ => if p = (0, 0) then 1 else 0)
    let K_mat : Matrix (Fin 4 × Fin 4) (Fin 1) ℝ := Matrix.of (fun p _ => if p = (2, 2) then 1 else 0)
    let Z1 : Matrix (Fin 4 × Fin 4) (Fin 1) ℝ := Matrix.of (fun p _ => rookBoard1 p.1 p.2)
    factoredTransport Q K_mat 1 Z1 (0, 0) 0 = 0 := by
  dsimp [factoredTransport]
  simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply,
    Finset.univ_unique, Fin.default_eq_zero, Fin.isValue, Finset.sum_singleton, ↓reduceIte, one_mul]
  rw [Finset.sum_eq_single ((2 : Fin 4), (2 : Fin 4))]
  · simp [rookBoard1]
  · intro x _ hx; simp [hx]
  · intro habs; exact absurd (Finset.mem_univ _) habs

/-- Nonlocal 1-channel factored correspondence from key `(2, 2)` to query `(0, 0)` evaluates to `1`
on `rookBoard2`, cleanly separating `rookBoard2` from `rookBoard1` at `(0, 0)`. -/
theorem factoredTransport_rookBoard2_eq_one :
    let Q : Matrix (Fin 4 × Fin 4) (Fin 1) ℝ := Matrix.of (fun p _ => if p = (0, 0) then 1 else 0)
    let K_mat : Matrix (Fin 4 × Fin 4) (Fin 1) ℝ := Matrix.of (fun p _ => if p = (2, 2) then 1 else 0)
    let Z2 : Matrix (Fin 4 × Fin 4) (Fin 1) ℝ := Matrix.of (fun p _ => rookBoard2 p.1 p.2)
    factoredTransport Q K_mat 1 Z2 (0, 0) 0 = 1 := by
  dsimp [factoredTransport]
  simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply,
    Finset.univ_unique, Fin.default_eq_zero, Fin.isValue, Finset.sum_singleton, ↓reduceIte, one_mul]
  rw [Finset.sum_eq_single ((2 : Fin 4), (2 : Fin 4))]
  · simp [rookBoard2]
  · intro x _ hx; simp [hx]
  · intro habs; exact absurd (Finset.mem_univ _) habs

end AxialBlindnessVsNonlocal

/-! ## Schulz-Hotelling Inversion-Free Quadratic Gram Preconditioning -/

section SchulzHotellingPreconditioner

variable {d : Type*} [Fintype d] [DecidableEq d]

/-- One quadratic Schulz-Hotelling matrix-inverse refinement step `X ↦ X (2 I - G X)`. -/
def schulzHotellingStep (G X : Matrix d d ℝ) : Matrix d d ℝ :=
  X * ((2 : ℝ) • (1 : Matrix d d ℝ) - G * X)

/-- **Exact Quadratic Residual Squaring (`I - G X_{m+1} = (I - G X_m)²`):**
each Schulz-Hotelling step squares the preconditioner residual using only matrix multiplications. -/
theorem schulzHotelling_residual_sq (G X : Matrix d d ℝ) :
    (1 : Matrix d d ℝ) - G * schulzHotellingStep G X = ((1 : Matrix d d ℝ) - G * X) ^ 2 := by
  unfold schulzHotellingStep
  rw [sq]
  simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, Matrix.one_mul, Matrix.mul_smul,
    Matrix.mul_assoc]
  ext i j
  simp only [Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
  ring

/-- **Doubly-Exponential `2^m` Residual Contraction Identity:**
iterating `schulzHotellingStep G` `m` times yields exact residual power `(1 - G X)^(2^m)`. -/
theorem schulzHotelling_iter_residual_pow (G X : Matrix d d ℝ) (m : ℕ) :
    (1 : Matrix d d ℝ) - G * (schulzHotellingStep G)^[m] X =
      ((1 : Matrix d d ℝ) - G * X) ^ (2 ^ m) := by
  induction m with
  | zero => simp
  | succ m ih =>
    rw [Function.iterate_succ_apply', schulzHotelling_residual_sq, ih, ← pow_mul, pow_succ]

end SchulzHotellingPreconditioner

end AtlasWhitebox.Attention.FactoredEquivariantNonlocalTransport
