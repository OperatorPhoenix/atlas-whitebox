import AtlasWhitebox.Attention.AttentionHeadWidth
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse

/-! # Converse query/key gauge identification from a nonsingular calibration cross

The latent factors may be evaluated on arbitrary sets of queries and keys.
Observations on the selected rows and columns suffice. Every compatible
minimal-width factorization is related by a unique linear change of basis.
-/
namespace AtlasWhitebox.Attention.CalibrationCrossGauge

open scoped Matrix

theorem cross_iff_unique_gauge {X Y : Type*} {d : ℕ}
    (Q Q' : Matrix X (Fin d) ℝ) (K K' : Matrix (Fin d) Y ℝ)
    (r : Fin d → X) (c : Fin d → Y) (hp : (Q.submatrix r id * K.submatrix id c).det ≠ 0) :
    (Q * K.submatrix id c = Q' * K'.submatrix id c ∧
      Q.submatrix r id * K = Q'.submatrix r id * K') ↔
    ∃! G : Matrix (Fin d) (Fin d) ℝ, IsUnit G ∧ Q' = Q * G ∧ K = G * K' := by
  classical
  let A := Q.submatrix r id
  let B := K.submatrix id c
  let A' := Q'.submatrix r id
  let B' := K'.submatrix id c
  constructor
  · rintro ⟨hcol,hrow⟩
    have core : A*B = A'*B' := by
      ext i j
      exact congrFun (congrFun hcol (r i)) j
    change (A*B).det ≠ 0 at hp
    have hpair : A.det ≠ 0 ∧ B.det ≠ 0 := by simpa only [Matrix.det_mul,mul_ne_zero_iff] using hp
    rw [core] at hp
    have hpair' : A'.det ≠ 0 ∧ B'.det ≠ 0 := by simpa only [Matrix.det_mul,mul_ne_zero_iff] using hp
    have ha := isUnit_iff_ne_zero.mpr hpair.1
    have hb := isUnit_iff_ne_zero.mpr hpair.2
    have hb' := isUnit_iff_ne_zero.mpr hpair'.2
    let G := B * B'⁻¹
    have gu : IsUnit G :=
      ((Matrix.isUnit_iff_isUnit_det B).mpr hb).mul
        ((Matrix.isUnit_iff_isUnit_det _).mpr (B'.isUnit_nonsing_inv_det hb'))
    have qg : Q' = Q * G := by
      calc
        Q' = Q' * B' * B'⁻¹ := (B'.mul_nonsing_inv_cancel_right Q' hb').symm
        _ = Q * B * B'⁻¹ := congrArg (fun m => m * B'⁻¹) hcol.symm
        _ = Q * G := Matrix.mul_assoc _ _ _
    have restricted (H : Matrix (Fin d) (Fin d) ℝ) (hq : Q' = Q * H) : A' = A * H := by
      ext i j
      exact congrFun (congrFun hq (r i)) j
    have ag := restricted G qg
    have kg : K = G * K' := by
      change A * K = A' * K' at hrow
      rw [ag, Matrix.mul_assoc] at hrow
      have hh := congrArg (fun v => A⁻¹ * v) hrow
      simpa only [A.nonsing_inv_mul_cancel_left _ ha] using hh
    refine ⟨G,⟨gu,qg,kg⟩,?_⟩
    rintro H ⟨_,hq,_⟩
    have hh := congrArg (fun v => A⁻¹ * v) ((restricted H hq).symm.trans ag)
    simpa only [A.nonsing_inv_mul_cancel_left _ ha] using hh
  · rintro ⟨G,⟨_,hq,hk⟩,_⟩
    have whole : Q*K = Q'*K' := by rw [hk,hq,Matrix.mul_assoc]
    constructor
    · ext i j
      exact congrFun (congrFun whole i) (c j)
    · ext i j
      exact congrFun (congrFun whole (r i)) j

/-- The product on the whole rectangular family is forced by cross agreement. -/
theorem cross_determines_table {X Y : Type*} {d : ℕ}
    (Q Q' : Matrix X (Fin d) ℝ) (K K' : Matrix (Fin d) Y ℝ)
    (r : Fin d → X) (c : Fin d → Y) (hp : (Q.submatrix r id * K.submatrix id c).det ≠ 0)
    (hcol : Q * K.submatrix id c = Q' * K'.submatrix id c)
    (hrow : Q.submatrix r id * K = Q'.submatrix r id * K') : Q*K = Q'*K' := by
  obtain ⟨G,⟨_,hg,hk⟩,_⟩ := (cross_iff_unique_gauge Q Q' K K' r c hp).mp ⟨hcol,hrow⟩
  rw [hg,hk,Matrix.mul_assoc]

end AtlasWhitebox.Attention.CalibrationCrossGauge
