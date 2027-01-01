import AtlasWhitebox.Attention.AttentionHeadWidth
import Mathlib.Data.Matrix.ColumnRowPartitioned
import Mathlib.LinearAlgebra.Matrix.Transvection

set_option linter.all false

/-! # Indispensable observations on a nonsingular calibration cross

One full-rank source table forces a reader of individual cells to query every
cell in the cross. The witnesses preserve rank and differ in exactly one cell.
-/
namespace AtlasWhitebox.Attention.CalibrationCrossCost
open Matrix
open scoped Matrix BigOperators

private theorem rank_bottom_zero {d m : ℕ} {Y : Type*} [Fintype Y]
    (A : Matrix (Fin d ⊕ Fin m) Y ℝ) (zero : ∀ i j, A (.inr i) j = 0) : A.rank ≤ d := by
  let P := Matrix.fromRows (1 : Matrix (Fin d) (Fin d) ℝ) (0 : Matrix (Fin m) (Fin d) ℝ)
  have fac : P * A.submatrix Sum.inl id = A := by
    dsimp only [P]
    rw [Matrix.fromRows_mul, Matrix.one_mul, Matrix.zero_mul]
    ext (i|i) j <;> simp [Matrix.submatrix_apply, zero]
  rw [← fac]
  exact (Matrix.rank_mul_le_left _ _).trans (by simpa using P.rank_le_card_width)

private theorem rank_right_zero {d n : ℕ} {X : Type*} [Fintype X]
    (A : Matrix X (Fin d ⊕ Fin n) ℝ) (zero : ∀ i j, A i (.inr j) = 0) : A.rank ≤ d := by
  let P := Matrix.fromCols (1 : Matrix (Fin d) (Fin d) ℝ) (0 : Matrix (Fin d) (Fin n) ℝ)
  have fac : A.submatrix id Sum.inl * P = A := by
    dsimp only [P]
    rw [Matrix.mul_fromCols, Matrix.mul_one, Matrix.mul_zero]
    ext i (j|j) <;> simp [Matrix.submatrix_apply, zero]
  rw [← fac]
  exact (Matrix.rank_mul_le_left _ _).trans (by simpa using (A.submatrix id Sum.inl).rank_le_card_width)

private theorem pivot_perturbation {d : ℕ} (i j : Fin d) :
    ((1 : Matrix (Fin d) (Fin d) ℝ) + Matrix.single i j 1).det ≠ 0 := by
  classical
  by_cases h : i = j
  · subst j
    have diag : (1 : Matrix (Fin d) (Fin d) ℝ) + Matrix.single i i 1 =
        Matrix.diagonal (fun a => if a = i then (2:ℝ) else 1) := by
      ext a b
      by_cases ha : a = i <;> by_cases hb : b = i <;> by_cases hab : a = b <;>
        simp_all [Matrix.single] <;> norm_num <;> tauto
    rw [diag, Matrix.det_diagonal]
    exact Finset.prod_ne_zero_iff.mpr fun a _ => by split <;> norm_num
  · change (Matrix.transvection i j (1:ℝ)).det ≠ 0
    rw [Matrix.det_transvection_of_ne _ _ h 1]
    exact one_ne_zero

theorem determines_pivot_source_iff_contains_cross {d m n : ℕ}
    (S : Set ((Fin d ⊕ Fin m) × (Fin d ⊕ Fin n))) :
    let M : Matrix (Fin d ⊕ Fin m) (Fin d ⊕ Fin n) ℝ := Matrix.fromBlocks 1 0 0 0
    (∀ A : Matrix (Fin d ⊕ Fin m) (Fin d ⊕ Fin n) ℝ, A.rank ≤ d →
      (A.submatrix Sum.inl Sum.inl).det ≠ 0 →
      (∀ i j, (i,j) ∈ S → A i j = M i j) → A = M) ↔
      ∀ i j, ((∃ t, i = Sum.inl t) ∨ (∃ t, j = Sum.inl t)) → (i,j) ∈ S := by
  classical
  intro M
  constructor
  · intro determines i j cross
    by_contra missing
    let A := M + Matrix.single i j (1:ℝ)
    have small : A.rank ≤ d := by
      rcases cross with ⟨t,rfl⟩ | ⟨t,rfl⟩
      · apply rank_bottom_zero
        intro u v
        cases v <;> simp [A,M,Matrix.single]
      · apply rank_right_zero
        intro u v
        cases u <;> simp [A,M,Matrix.single]
    have nonsing : (A.submatrix Sum.inl Sum.inl).det ≠ 0 := by
      cases i with
      | inl a =>
        cases j with
        | inl b =>
          have eq : A.submatrix Sum.inl Sum.inl = 1 + Matrix.single a b 1 := by
            ext x y
            simp [A,M,Matrix.submatrix_apply,Matrix.single]
          rw [eq]
          exact pivot_perturbation _ _
        | inr b =>
          have eq : A.submatrix Sum.inl Sum.inl = 1 := by
            ext x y
            simp [A,M,Matrix.submatrix_apply,Matrix.single]
          simp [eq]
      | inr a =>
        have eq : A.submatrix Sum.inl Sum.inl = 1 := by
          ext x y
          simp [A,M,Matrix.submatrix_apply,Matrix.single]
        simp [eq]
    have eq := determines A small nonsing (by
      intro u v huv
      have different : ¬ (i = u ∧ j = v) := by rintro ⟨rfl,rfl⟩; exact missing huv
      simp [A,Matrix.single,different])
    have impossible := congrFun (congrFun eq i) j
    simp [A] at impossible
  · intro covers A small _ hagree
    have top (i : Fin d) (j) := hagree (.inl i) j (covers _ _ (Or.inl ⟨i,rfl⟩))
    have left (i) (j : Fin d) := hagree i (.inl j) (covers _ _ (Or.inr ⟨j,rfl⟩))
    ext (i|i) (j|j)
    · exact top _ _
    · exact top _ _
    · exact left _ _
    · change A (.inr i) (.inr j) = 0
      by_contra nz
      let r : Fin d ⊕ Unit → Fin d ⊕ Fin m := Sum.map id (fun _ => i)
      let c : Fin d ⊕ Unit → Fin d ⊕ Fin n := Sum.map id (fun _ => j)
      let B := A.submatrix r c
      let V : Matrix Unit Unit ℝ := fun _ _ => A (.inr i) (.inr j)
      have form : B = Matrix.fromBlocks 1 0 0 V := by
        ext (a|a) (b|b)
        · exact top a (.inl b)
        · exact top a (.inr j)
        · exact left (.inr i) b
        · rfl
      have hdet : B.det ≠ 0 := by
        rw [form,Matrix.det_fromBlocks_zero₂₁,Matrix.det_one,one_mul,Matrix.det_unique]
        exact nz
      have full := B.rank_of_isUnit ((B.isUnit_iff_isUnit_det).mpr (isUnit_iff_ne_zero.mpr hdet))
      have upper := (A.rank_submatrix_le r c).trans small
      change B.rank ≤ d at upper
      rw [full] at upper
      simpa using upper

end AtlasWhitebox.Attention.CalibrationCrossCost
