import Mathlib.LinearAlgebra.Dimension.Constructions
import Mathlib.LinearAlgebra.Dimension.Finite
import Mathlib.Data.Real.Basic

/-!
# The number of vector reads needed to identify real SwiGLU moment coefficients

At a fixed roster of quadratic atoms the sampled moment is linear in its real
coefficients. Independent columns identify every coefficient; m vector reads of q
coordinates can supply at most m*q independent columns.
-/

namespace AtlasWhitebox.SwiGLU.FiniteGateMomentProbes

open scoped BigOperators

/-- A family of continuous amplitudes is identifiable through a design with independent columns. -/
theorem all_amplitudes_distinguished {ι κ : Type*} [Fintype ι] (v : ι → κ → ℝ)
    (hv : LinearIndependent ℝ v) (s t : ι → ℝ) :
    (∀ k, ∑ i, s i * v i k = ∑ i, t i * v i k) ↔ s = t := by
  constructor
  · intro h
    apply funext
    apply Fintype.linearIndependent_iffₛ.mp hv
    ext k
    simpa [Finset.sum_apply] using h k
  · rintro rfl k
    rfl

/-- The continuous coefficient count cannot exceed the number of scalar read coordinates. -/
theorem insufficient_vector_reads {n m q : ℕ} (v : Fin n → Fin m × Fin q → ℝ)
    (h : m * q < n) : ¬ LinearIndependent ℝ v := by
  intro hi
  have hn := hi.fintype_card_le_finrank
  simp [Module.finrank_fintype_fun_eq_card] at hn
  exact (Nat.not_le_of_lt h) hn

end AtlasWhitebox.SwiGLU.FiniteGateMomentProbes
