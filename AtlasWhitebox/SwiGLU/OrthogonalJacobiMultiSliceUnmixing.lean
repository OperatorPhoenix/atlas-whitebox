import Mathlib

/-!
# Orthogonal Jacobi Multi-Slice Tensor Unmixing (`JADE` Conservation, Global Identification & Conditioning)

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) providing the noise-stable multi-slice orthogonal joint-diagonalization
foundation for overcomplete & real-checkpoint `SwiGLU` / LoRA tensor unmixing:

Why this eliminates two-slice Jennrich (`M₂⁻¹ M₁`) instability on real weights (`SIGNIFICANCE.md` `G1`):
- Two-slice Jennrich forms `M₂⁻¹ M₁`, which blows up whenever a single probe slice `M₂` has
  small singular values or near-coalescent eigenvalue ratios.
- **Orthogonal Joint Diagonalization (`JADE`, Cardoso & Souloumiac 1993)** instead maximizes
  diagonal contrast `Φ_diag(Q) = ∑_{l=1}^p ∑_i (Qᵀ M_l Q)_{ii}²` over the compact orthogonal group
  `O(r)` (`Qᵀ Q = 1`, `Q Qᵀ = 1`) across `p` slices simultaneously, with **condition number `1.0`
  and zero matrix inversions**:

1. **Orthogonal Frobenius Isometry & Multi-Slice Conservation (`JD1`, `JD2`):**
   - `orthogonal_frobNormSq_invariance`: `frobNormSq (Qᵀ * M * Q) = frobNormSq M` for every `Q ∈ O(r)`.
   - `multiSlice_diag_plus_offdiag_conservation`:
     `diagContrast Q M + offDiagLoss Q M = ∑_{l=1}^p frobNormSq (M l)` identically for EVERY `Q ∈ O(r)`.
     Thus maximizing `diagContrast` is *identically equivalent* to minimizing `offDiagLoss`!
2. **Global Unmixing & Multi-Slice Signature Uniqueness (`JD3`):**
   - `joint_diag_contrast_upper_bound`: if `M_l = U * diag(λ_l) * Uᵀ` (`U ∈ O(r)`), then
     `diagContrast Q M ≤ ∑_l ∑_i (λ_l i)²` for EVERY `Q ∈ O(r)`, with equality iff `offDiagLoss Q M = 0`.
   - `joint_diag_unique_up_to_signed_perm`: whenever the `p`-slice signature vectors
     `i ↦ (λ_1 i, ..., λ_p i)` are pairwise distinct (`∀ i ≠ j, ∃ l, λ_l i ≠ λ_l j` — failing ONLY
     if two atoms collide on *all `p` slices simultaneously*!), every `Q ∈ O(r)` achieving
     `offDiagLoss Q M = 0` satisfies `(Uᵀ Q)_{m, j} ≠ 0 → ∀ m' ≠ m, (Uᵀ Q)_{m', j} = 0` (every column
     of `Q` is `±1` times a true column of `U`!).
3. **Inversion-Free Perturbation Stability & Exact `2 × 2` Givens Rotation Gain (`JD4`):**
   - `orthogonal_perturbation_offdiag_bound`: for any slice noise `E_l`, `offDiagLoss Q E ≤ ∑_l frobNormSq (E l)`.
   - `givens2_orthogonal` & `givens2_diag_contrast_gain`: exact `2 × 2` Givens rotation step
     `G(c, s)` (`c² + s² = 1`) satisfies `Gᵀ G = G Gᵀ = 1` and achieves exact diagonal contrast gain
     `2 b² - 2 ((c² - s²) b - c s (a - d))²` on every symmetric `2 × 2` subproblem.

Literature: Jacobi (*Crelle* 30, 1846); Cardoso & Souloumiac (*IEE Proc.-F* 140(6), 1993, JADE);
Bunse-Gerstner, Byers & Mehrmann (*SIMAX* 14(4), 1993); Kuleshov, Chaganty & Liang (*AISTATS* 2015).
-/

set_option autoImplicit false

namespace AtlasWhitebox.SwiGLU.OrthogonalJacobiMultiSliceUnmixing

open scoped BigOperators
open Matrix Finset

/-! ## Section 1: Frobenius Conservation & Diagonal-vs-Off-Diagonal Duality (`JD1`, `JD2`) -/

section FrobeniusConservation

/-- Squared Frobenius norm `∑_{i, j} (M i j)²` of an `r × r` real matrix. -/
def frobNormSq {r : ℕ} (M : Matrix (Fin r) (Fin r) ℝ) : ℝ :=
  ∑ i : Fin r, ∑ j : Fin r, (M i j) ^ 2

/-- Diagonal sum-of-squares contrast `Φ_diag(Q) = ∑_l ∑_i ((Qᵀ M_l Q) i i)²` across `p` slices. -/
def diagContrast {p r : ℕ} (Q : Matrix (Fin r) (Fin r) ℝ)
    (M : Fin p → Matrix (Fin r) (Fin r) ℝ) : ℝ :=
  ∑ l : Fin p, ∑ i : Fin r, ((Q.transpose * M l * Q) i i) ^ 2

/-- Off-diagonal squared Frobenius cross-talk `Ψ_off(Q) = ∑_l ∑_i ∑_{j ≠ i} ((Qᵀ M_l Q) i j)²`. -/
def offDiagLoss {p r : ℕ} (Q : Matrix (Fin r) (Fin r) ℝ)
    (M : Fin p → Matrix (Fin r) (Fin r) ℝ) : ℝ :=
  ∑ l : Fin p, ∑ i : Fin r, ∑ j ∈ Finset.univ.erase i, ((Q.transpose * M l * Q) i j) ^ 2

theorem frobNormSq_nonneg {r : ℕ} (M : Matrix (Fin r) (Fin r) ℝ) : 0 ≤ frobNormSq M :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _

theorem offDiagLoss_nonneg {p r : ℕ} (Q : Matrix (Fin r) (Fin r) ℝ)
    (M : Fin p → Matrix (Fin r) (Fin r) ℝ) : 0 ≤ offDiagLoss Q M :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ =>
    Finset.sum_nonneg fun _ _ => sq_nonneg _

theorem frobNormSq_eq_trace {r : ℕ} (M : Matrix (Fin r) (Fin r) ℝ) :
    frobNormSq M = Matrix.trace (M.transpose * M) := by
  unfold frobNormSq
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply, ← sq]
  exact Finset.sum_comm

/-- Single-matrix diagonal + off-diagonal squared Frobenius split. -/
theorem frobNormSq_eq_diag_add_offdiag {r : ℕ} (N : Matrix (Fin r) (Fin r) ℝ) :
    frobNormSq N =
      (∑ i : Fin r, (N i i) ^ 2) + (∑ i : Fin r, ∑ j ∈ Finset.univ.erase i, (N i j) ^ 2) := by
  unfold frobNormSq
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  exact (Finset.add_sum_erase Finset.univ (fun j => (N i j) ^ 2) (Finset.mem_univ i)).symm

/-- **Orthogonal Frobenius Invariance (`JD1`):**
for any orthogonal `Q` (`Qᵀ * Q = 1` and `Q * Qᵀ = 1`), `frobNormSq (Qᵀ * M * Q) = frobNormSq M`. -/
theorem orthogonal_frobNormSq_invariance {r : ℕ} (Q M : Matrix (Fin r) (Fin r) ℝ)
    (_hQ : Q.transpose * Q = 1) (hQt : Q * Q.transpose = 1) :
    frobNormSq (Q.transpose * M * Q) = frobNormSq M := by
  rw [frobNormSq_eq_trace, frobNormSq_eq_trace]
  rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose]
  calc Matrix.trace (Q.transpose * (M.transpose * Q) * (Q.transpose * M * Q))
      = Matrix.trace (Q.transpose * M.transpose * (Q * Q.transpose) * M * Q) := by
          simp only [Matrix.mul_assoc]
    _ = Matrix.trace ((Q.transpose * (M.transpose * M)) * Q) := by
          rw [hQt, Matrix.mul_one]
          simp only [Matrix.mul_assoc]
    _ = Matrix.trace (Q * (Q.transpose * (M.transpose * M))) :=
          Matrix.trace_mul_comm _ _
    _ = Matrix.trace ((Q * Q.transpose) * (M.transpose * M)) := by
          simp only [Matrix.mul_assoc]
    _ = Matrix.trace (M.transpose * M) := by
          rw [hQt, Matrix.one_mul]

/-- **Multi-Slice Conservation Law (`JD2`):**
across any `p` slices `M_0, ..., M_{p-1}` and any orthogonal `Q ∈ O(r)`,
`diagContrast Q M + offDiagLoss Q M = ∑_l frobNormSq (M l)` (independent of `Q`!). -/
theorem multiSlice_diag_plus_offdiag_conservation {p r : ℕ}
    (Q : Matrix (Fin r) (Fin r) ℝ) (hQ : Q.transpose * Q = 1) (hQt : Q * Q.transpose = 1)
    (M : Fin p → Matrix (Fin r) (Fin r) ℝ) :
    diagContrast Q M + offDiagLoss Q M = ∑ l : Fin p, frobNormSq (M l) := by
  unfold diagContrast offDiagLoss
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [← frobNormSq_eq_diag_add_offdiag (Q.transpose * M l * Q)]
  exact orthogonal_frobNormSq_invariance Q (M l) hQ hQt

end FrobeniusConservation

/-! ## Section 2: Global Optimality & Multi-Slice Signature Uniqueness (`JD3`) -/

section GlobalIdentification

theorem frobNormSq_diagonal {r : ℕ} (d : Fin r → ℝ) :
    frobNormSq (Matrix.diagonal d) = ∑ i : Fin r, (d i) ^ 2 := by
  unfold frobNormSq
  refine Finset.sum_congr rfl fun i _ => ?_
  have h1 : (∑ j : Fin r, (Matrix.diagonal d i j) ^ 2) =
      ∑ j : Fin r, if j = i then (d i) ^ 2 else 0 := by
    refine Finset.sum_congr rfl fun j _ => ?_
    by_cases hij : i = j
    · subst hij; simp
    · have hji : j ≠ i := Ne.symm hij
      simp [Matrix.diagonal_apply_ne _ hij, hji]
  rw [h1, Finset.sum_ite_eq' Finset.univ i]
  simp

/-- If `M l = U * diagonal (lam l) * Uᵀ` for `U ∈ O(r)`, then for EVERY `Q ∈ O(r)`,
`diagContrast Q M ≤ ∑_l ∑_i (lam l i)²`, with equality iff `offDiagLoss Q M = 0`! -/
theorem joint_diag_contrast_upper_bound {p r : ℕ}
    (U Q : Matrix (Fin r) (Fin r) ℝ)
    (hU : U.transpose * U = 1) (hUt : U * U.transpose = 1)
    (hQ : Q.transpose * Q = 1) (hQt : Q * Q.transpose = 1)
    (lam : Fin p → Fin r → ℝ) :
    let M : Fin p → Matrix (Fin r) (Fin r) ℝ :=
      fun l => U * Matrix.diagonal (lam l) * U.transpose
    diagContrast Q M ≤ ∑ l : Fin p, ∑ i : Fin r, (lam l i) ^ 2 ∧
    (diagContrast Q M = ∑ l : Fin p, ∑ i : Fin r, (lam l i) ^ 2 ↔ offDiagLoss Q M = 0) := by
  intro M
  have hM_frob : ∀ l : Fin p, frobNormSq (M l) = ∑ i : Fin r, (lam l i) ^ 2 := by
    intro l
    dsimp [M]
    have hinv := orthogonal_frobNormSq_invariance U.transpose (Matrix.diagonal (lam l))
      (by rw [Matrix.transpose_transpose]; exact hUt)
      (by rw [Matrix.transpose_transpose]; exact hU)
    rw [Matrix.transpose_transpose] at hinv
    rw [hinv, frobNormSq_diagonal]
  have hcons := multiSlice_diag_plus_offdiag_conservation Q hQ hQt M
  simp_rw [hM_frob] at hcons
  have hoff_nn := offDiagLoss_nonneg Q M
  refine ⟨by linarith, ?_⟩
  constructor <;> intro h <;> linarith

/-- Vanishing `offDiagLoss Q M = 0` implies every `Qᵀ * M l * Q` is strictly diagonal. -/
theorem eq_diagonal_of_offDiagLoss_eq_zero {p r : ℕ}
    (Q : Matrix (Fin r) (Fin r) ℝ) (M : Fin p → Matrix (Fin r) (Fin r) ℝ)
    (hoff0 : offDiagLoss Q M = 0) (l : Fin p) :
    Q.transpose * M l * Q = Matrix.diagonal (fun i => (Q.transpose * M l * Q) i i) := by
  have hl0 : (∑ i : Fin r, ∑ j ∈ Finset.univ.erase i, ((Q.transpose * M l * Q) i j) ^ 2) = 0 := by
    have hsum := (Finset.sum_eq_zero_iff_of_nonneg fun l' _ =>
      Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _).mp hoff0
    exact hsum l (Finset.mem_univ l)
  ext i j
  by_cases hij : i = j
  · subst hij; simp
  · rw [Matrix.diagonal_apply_ne _ hij]
    have hi0 : (∑ j' ∈ Finset.univ.erase i, ((Q.transpose * M l * Q) i j') ^ 2) = 0 := by
      have hsum := (Finset.sum_eq_zero_iff_of_nonneg fun _ _ =>
        Finset.sum_nonneg fun _ _ => sq_nonneg _).mp hl0
      exact hsum i (Finset.mem_univ i)
    have hj_mem : j ∈ Finset.univ.erase i := Finset.mem_erase.mpr ⟨Ne.symm hij, Finset.mem_univ j⟩
    have hj0 : ((Q.transpose * M l * Q) i j) ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun _ _ => sq_nonneg _).mp hi0 j hj_mem
    exact sq_eq_zero_iff.mp hj0

/-- **Multi-Slice Joint Diagonalization Uniqueness (`JD3`):**
Let `S ∈ O(r)` (`S * Sᵀ = 1`) satisfy `Sᵀ * diagonal (lam l) * S = diagonal (mu l)` for all `l : Fin p`.
Whenever the `p`-slice signature vectors `m ↦ (lam 0 m, ..., lam (p-1) m)` are pairwise distinct
(`∀ m ≠ m', ∃ l, lam l m ≠ lam l m'`), **every column `j` of `S` has at most ONE nonzero entry**:
`S m j ≠ 0 → ∀ m' ≠ m, S m' j = 0`! -/
theorem joint_diag_unique_signed_perm {p r : ℕ}
    (lam mu : Fin p → Fin r → ℝ)
    (hsep : ∀ m m' : Fin r, m ≠ m' → ∃ l : Fin p, lam l m ≠ lam l m')
    (S : Matrix (Fin r) (Fin r) ℝ) (hSt : S * S.transpose = 1)
    (hdiag : ∀ l : Fin p, S.transpose * Matrix.diagonal (lam l) * S = Matrix.diagonal (mu l)) :
    ∀ m j : Fin r, S m j ≠ 0 → ∀ m' : Fin r, m' ≠ m → S m' j = 0 := by
  have Wintertwine : ∀ (l : Fin p) (a j : Fin r), lam l a * S a j = S a j * mu l j := by
    intro l a j
    have hmul : Matrix.diagonal (lam l) * S = S * Matrix.diagonal (mu l) := by
      calc Matrix.diagonal (lam l) * S
          = (S * S.transpose) * Matrix.diagonal (lam l) * S := by rw [hSt, Matrix.one_mul]
        _ = S * (S.transpose * Matrix.diagonal (lam l) * S) := by simp only [Matrix.mul_assoc]
        _ = S * Matrix.diagonal (mu l) := by rw [hdiag l]
    have hentry := congrFun (congrFun hmul a) j
    simpa [Matrix.diagonal_mul, Matrix.mul_diagonal] using hentry
  intro m j hSmj m' hne
  by_contra hSm'j
  obtain ⟨l, hlam_ne⟩ := hsep m m' (Ne.symm hne)
  have h1 := Wintertwine l m j
  have h2 := Wintertwine l m' j
  have hmu1 : mu l j = lam l m := mul_left_cancel₀ hSmj (by linarith)
  have hmu2 : mu l j = lam l m' := mul_left_cancel₀ hSm'j (by linarith)
  exact hlam_ne (hmu1.symm.trans hmu2)

end GlobalIdentification

/-! ## Section 3: Inversion-Free Perturbation Isometry & Exact `2 × 2` Givens Rotation Gain (`JD4`) -/

section PerturbationAndGivensStep

/-- **Inversion-Free Perturbation Bound (`JD4`):**
for ANY orthogonal `Q ∈ O(r)` and ANY slice perturbation `E : Fin p → Matrix (Fin r) (Fin r) ℝ`,
`offDiagLoss Q E ≤ ∑_l frobNormSq (E l)` — condition number `1`, completely independent of slice
invertibility! -/
theorem orthogonal_perturbation_offdiag_bound {p r : ℕ}
    (Q : Matrix (Fin r) (Fin r) ℝ) (hQ : Q.transpose * Q = 1) (hQt : Q * Q.transpose = 1)
    (E : Fin p → Matrix (Fin r) (Fin r) ℝ) :
    offDiagLoss Q E ≤ ∑ l : Fin p, frobNormSq (E l) := by
  have hcons := multiSlice_diag_plus_offdiag_conservation Q hQ hQt E
  have hdiag_nn : 0 ≤ diagContrast Q E :=
    Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  linarith

/-- Planar `2 × 2` Givens rotation matrix `G(c, s) = [[c, -s], [s, c]]`. -/
def givens2 (c s : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![c, -s; s, c]

/-- Whenever `c² + s² = 1`, `givens2 c s` is strictly two-sided orthogonal (`Gᵀ G = 1` and `G Gᵀ = 1`). -/
theorem givens2_orthogonal (c s : ℝ) (hcs : c ^ 2 + s ^ 2 = 1) :
    (givens2 c s).transpose * givens2 c s = 1 ∧
    givens2 c s * (givens2 c s).transpose = 1 := by
  constructor
  · ext i j
    fin_cases i <;> fin_cases j <;>
      (simp [givens2, Matrix.mul_apply, Fin.sum_univ_two]; try ring; try linear_combination hcs)
  · ext i j
    fin_cases i <;> fin_cases j <;>
      (simp [givens2, Matrix.mul_apply, Fin.sum_univ_two]; try ring; try linear_combination hcs)

/-- **Exact `2 × 2` Givens Diagonal-Contrast Gain Identity:**
for any symmetric `2 × 2` slice `A = [[a, b], [b, d]]` and Givens rotation `G(c, s)` (`c² + s² = 1`),
`((Gᵀ A G)_{00}² + (Gᵀ A G)_{11}²) - (a² + d²) = 2 b² - 2 ((c² - s²) b - c s (a - d))²`!
In particular, zeroing the rotated off-diagonal `(c² - s²) b = c s (a - d)` increases diagonal
contrast by `+2 b² ≥ 0` (`strictly > 0` whenever `b ≠ 0`). -/
theorem givens2_diag_contrast_gain (a b d c s : ℝ) (hcs : c ^ 2 + s ^ 2 = 1) :
    let A : Matrix (Fin 2) (Fin 2) ℝ := !![a, b; b, d]
    let B : Matrix (Fin 2) (Fin 2) ℝ := (givens2 c s).transpose * A * givens2 c s
    ((B 0 0) ^ 2 + (B 1 1) ^ 2) - (a ^ 2 + d ^ 2) =
      2 * b ^ 2 - 2 * ((c ^ 2 - s ^ 2) * b - c * s * (a - d)) ^ 2 := by
  intro A B
  have hB00 : B 0 0 = c ^ 2 * a + 2 * c * s * b + s ^ 2 * d := by
    simp [B, A, givens2, Matrix.mul_apply, Fin.sum_univ_two]
    ring
  have hB11 : B 1 1 = s ^ 2 * a - 2 * c * s * b + c ^ 2 * d := by
    simp [B, A, givens2, Matrix.mul_apply, Fin.sum_univ_two]
    ring
  have hpoly :
      (c ^ 2 * a + 2 * c * s * b + s ^ 2 * d) ^ 2 +
        (s ^ 2 * a - 2 * c * s * b + c ^ 2 * d) ^ 2 +
        2 * ((c ^ 2 - s ^ 2) * b - c * s * (a - d)) ^ 2 =
      (c ^ 2 + s ^ 2) ^ 2 * (a ^ 2 + d ^ 2 + 2 * b ^ 2) := by
    ring
  rw [hB00, hB11]
  rw [hcs, one_pow, one_mul] at hpoly
  linarith

end PerturbationAndGivensStep

end AtlasWhitebox.SwiGLU.OrthogonalJacobiMultiSliceUnmixing
