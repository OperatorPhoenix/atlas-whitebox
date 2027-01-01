import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Data.ZMod.Basic
import Mathlib.Data.Real.Basic

/-!
# Finite certificates for the width and orientation of a SwiGLU layer

The unsigned gate invariant of a bias-free sublayer gives a covering of the occupied
classes by the neurons of every equivalent representation. Its quadratic invariant
gives an equality of sums across sampled input and output coordinates. These lemmas
turn the two premises into a width bound and uniqueness of the gate orientations.
The sampled columns for neuron j have entries down[o,j] * gate[j,k] * up[j,k].
-/

namespace AtlasWhitebox.SwiGLU.NativeGateRigidity

open scoped BigOperators

/-- Each distinct occupied class requires its own neuron in a competing representation. -/
theorem occupied_width_le {ι ν γ : Type*} [Fintype ι] [Fintype ν]
    (g : ι → γ) (g' : ν → γ) (hg : Function.Injective g)
    (hcover : ∀ i, ∃ j, g' j = g i) : Fintype.card ι ≤ Fintype.card ν := by
  classical
  choose repr hrepr using hcover
  apply Fintype.card_le_of_injective repr
  intro i j hij
  exact hg ((hrepr i).symm.trans ((congrArg g' hij).trans (hrepr j)))

/-- Independent probe columns determine every coefficient in their signed sum. -/
theorem orientations_eq_one {ι κ : Type*} [Fintype ι] (v : ι → κ → ℝ)
    (hv : LinearIndependent ℝ v) (s : ι → ℝ)
    (h : ∀ k, ∑ i, s i * v i k = ∑ i, v i k) : ∀ i, s i = 1 := by
  apply Fintype.linearIndependent_iffₛ.mp hv s (fun _ => 1)
  ext k
  simpa [Finset.sum_apply] using h k

/-- Reduction of a nonzero integer determinant in a residue ring proves real nonsingularity.
This direction works even for composite moduli. -/
theorem real_det_ne_zero_of_modular_minor {n : ℕ} (A : Matrix (Fin n) (Fin n) ℤ)
    (p : ℕ) (h : (A.det : ZMod p) ≠ 0) : (A.map (Int.castRingHom ℝ)).det ≠ 0 := by
  have hi : A.det ≠ 0 := fun hz => h (by simp [hz])
  change (A.map fun x => (x : ℝ)).det ≠ 0
  rw [← Int.cast_det]
  exact_mod_cast hi

/-- The integer minor can be any common denominator clearing of selected real probe rows.
A nonzero minor modulo p then certifies every orientation coefficient directly. -/
theorem orientations_of_cleared_minor {n : ℕ} {κ : Type*}
    (v : Fin n → κ → ℝ) (probe : Fin n → κ) (A : Matrix (Fin n) (Fin n) ℤ)
    (den : ℝ) (hentry : ∀ r j, (A r j : ℝ) = den * v j (probe r))
    (p : ℕ) (hmod : (A.det : ZMod p) ≠ 0) (s : Fin n → ℝ)
    (h : ∀ k, ∑ j, s j * v j k = ∑ j, v j k) : ∀ j, s j = 1 := by
  let B := A.map (Int.castRingHom ℝ)
  have hi : LinearIndependent ℝ B.col :=
    Matrix.linearIndependent_cols_iff_isUnit.mpr ((Matrix.isUnit_iff_isUnit_det B).mpr
      (isUnit_iff_ne_zero.mpr (real_det_ne_zero_of_modular_minor A p hmod)))
  apply orientations_eq_one B.col hi s
  intro r
  change ∑ j, s j * (A r j : ℝ) = ∑ j, (A r j : ℝ)
  simp_rw [hentry, mul_left_comm (s _) den]
  simpa only [Finset.mul_sum] using congrArg (den * ·) (h (probe r))

end AtlasWhitebox.SwiGLU.NativeGateRigidity
