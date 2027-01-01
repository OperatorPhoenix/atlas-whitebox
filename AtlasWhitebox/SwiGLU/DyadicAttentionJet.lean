import Mathlib.LinearAlgebra.Matrix.SchurComplement
import Mathlib.Algebra.Field.ZMod
import Mathlib.Data.Real.Basic
import Mathlib.Tactic

/-!
# A nonsingular singleton attention Jacobian at zero for dyadic weights

For the exact decimal RMS epsilon 1/100000, the multiplier s = 1/sqrt(epsilon)
satisfies s² = 100000. After writing the dyadic matrix as A/2^k, the product of
the signed Jacobians has an integer numerator which becomes an invertible scalar
matrix modulo five. A separate root-free law accepts data for other epsilons.
-/

namespace AtlasWhitebox.SwiGLU.DyadicAttentionJet

private instance : Fact (Nat.Prime 5) := ⟨by decide⟩

/-- A nonsingular difference of squares certifies the positive signed factor. -/
theorem signed_root_free {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) (c : ℝ)
    (h : IsUnit ((c^2 • (1 : Matrix (Fin n) (Fin n) ℝ) - A * A).det)) :
    IsUnit ((c • (1 : Matrix (Fin n) (Fin n) ℝ) + A).det) := by
  have hp : (c • (1 : Matrix (Fin n) (Fin n) ℝ) + A) * (c • 1 - A) =
      c^2 • 1 - A * A := by
    simp only [add_mul, mul_sub, Matrix.smul_mul, Matrix.mul_smul, one_mul, mul_one, smul_smul,
      sq]
    abel
  rw [← hp, Matrix.det_mul] at h
  exact isUnit_of_mul_isUnit_left h

private theorem map_pencil {R : Type*} [CommRing R] {n : ℕ} (B : Matrix (Fin n) (Fin n) ℤ)
    (a z : ℤ) :
    (Int.castRingHom R).mapMatrix (a • (1 : Matrix (Fin n) (Fin n) ℤ) - z • (B * B)) =
      (a : R) • 1 - (z : R) • ((Int.castRingHom R).mapMatrix B * (Int.castRingHom R).mapMatrix B) := by
  simp only [map_sub, map_zsmul, map_one, map_mul, Int.cast_smul_eq_zsmul]

/-- The integer determinant reduces to a nonzero scalar determinant modulo five. -/
theorem integer_pencil_ne_zero {n : ℕ} (B : Matrix (Fin n) (Fin n) ℤ) (a z : ℤ)
    (ha : (a : ZMod 5) ≠ 0) (hz : (z : ZMod 5) = 0) :
    (a • (1 : Matrix (Fin n) (Fin n) ℤ) - z • (B * B)).det ≠ 0 := by
  let N := a • (1 : Matrix (Fin n) (Fin n) ℤ) - z • (B * B)
  have hmap : ((Int.castRingHom (ZMod 5)).mapMatrix N).det ≠ 0 := by
    dsimp only [N]
    rw [map_pencil, hz, zero_smul, sub_zero, Matrix.det_smul, Matrix.det_one, mul_one]
    exact pow_ne_zero _ ha
  intro hn
  apply hmap
  rw [← RingHom.map_det]
  change (N.det : ZMod 5) = 0
  simp [show N.det = 0 from hn]

/-- Every dyadic weight matrix leads to a nonsingular attention residual jet for the
decimal convention, irrespective of the integer numerators or the denominator exponent. -/
theorem decimal_dyadic_jet_ne_zero {n : ℕ} (A : Matrix (Fin n) (Fin n) ℤ) (k : ℕ)
    (s : ℝ) (hs : s^2 = 100000) :
    (1 + (s / (2 : ℝ)^k) • (Int.castRingHom ℝ).mapMatrix A).det ≠ 0 := by
  let q : ℤ := 2^k
  let B := (Int.castRingHom ℝ).mapMatrix A
  have hq : (q : ℝ) ≠ 0 := by dsimp [q]; positivity
  have hq5 : ((q^2 : ℤ) : ZMod 5) ≠ 0 := by
    simp only [q, Int.cast_pow, Int.cast_ofNat]
    exact pow_ne_zero _ (pow_ne_zero _ (by decide))
  have hn := integer_pencil_ne_zero A (q^2) 100000 hq5 (by decide)
  have hr : ((q : ℝ)^2 • (1 : Matrix (Fin n) (Fin n) ℝ) -
      (100000 : ℝ) • (B * B)).det ≠ 0 := by
    have hh := (Int.castRingHom ℝ).map_det
      ((q^2) • (1 : Matrix (Fin n) (Fin n) ℤ) - (100000 : ℤ) • (A * A))
    rw [map_pencil] at hh
    push_cast at hh
    rw [← hh]
    simp only [Int.coe_castRingHom]
    exact_mod_cast hn
  have hu := signed_root_free (s • B) (q : ℝ) (by
    apply isUnit_iff_ne_zero.mpr
    rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, ← sq, hs]
    exact hr)
  have hc : (q : ℝ) • (1 + (s / q) • B) = (q : ℝ) • 1 + s • B := by
    rw [smul_add, smul_smul, show (q : ℝ) * (s / q) = s by field_simp]
  have hreal : (q : ℝ) = 2^k := by simp [q]
  rw [← hreal]
  intro h0
  apply isUnit_iff_ne_zero.mp hu
  rw [← hc, Matrix.det_smul, h0, mul_zero]

/-- Specialize the decimal theorem to the positive square root used by RMS normalization. -/
theorem decimal_rms_jet_ne_zero {n : ℕ} (A : Matrix (Fin n) (Fin n) ℤ) (k : ℕ) :
    (1 + ((Real.sqrt (1 / 100000 : ℝ))⁻¹ / (2 : ℝ)^k) • (Int.castRingHom ℝ).mapMatrix A).det ≠ 0 := by
  apply decimal_dyadic_jet_ne_zero
  rw [inv_pow, Real.sq_sqrt (by positivity)]
  norm_num

/-- A root-free certificate on the compact GQA space proves the full residual derivative nonsingular. -/
theorem compact_root_free_jet {n h : ℕ} (O : Matrix (Fin n) (Fin h) ℝ)
    (V : Matrix (Fin h) (Fin n) ℝ) (eps : ℝ) (he : 0 < eps)
    (hp : (eps • (1 : Matrix (Fin h) (Fin h) ℝ) - (V * O) * (V * O)).det ≠ 0) :
    (1 + (Real.sqrt eps)⁻¹ • (O * V)).det ≠ 0 := by
  let r := Real.sqrt eps
  have hr : r ≠ 0 := (Real.sqrt_pos.mpr he).ne'
  have hunit := signed_root_free (V * O) r (by
    rw [show r^2 = eps from Real.sq_sqrt he.le]
    exact isUnit_iff_ne_zero.mpr hp)
  have hn : (r⁻¹ • (r • (1 : Matrix (Fin h) (Fin h) ℝ) + V * O)).det ≠ 0 := by
    rw [Matrix.det_smul]
    exact mul_ne_zero (pow_ne_zero _ (inv_ne_zero hr)) (isUnit_iff_ne_zero.mp hunit)
  change (1 + r⁻¹ • (O * V)).det ≠ 0
  rw [← Matrix.smul_mul, Matrix.det_one_add_mul_comm, Matrix.mul_smul]
  simpa only [smul_add, smul_smul, inv_mul_cancel₀ hr, one_smul] using hn

end AtlasWhitebox.SwiGLU.DyadicAttentionJet
