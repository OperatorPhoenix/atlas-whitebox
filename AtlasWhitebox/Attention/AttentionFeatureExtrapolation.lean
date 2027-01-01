import AtlasWhitebox.Attention.AttentionHeadWidth
import Mathlib.LinearAlgebra.Matrix.Dual

/-! A dense finite roster determines a held-out bilinear score contrast
exactly on the product of its query and key-contrast spans. A rank-one
head already realizes every failure of this universal determination. -/

namespace AtlasWhitebox.Attention.AttentionFeatureExtrapolation

open scoped Matrix BigOperators

/-- A normalized linear functional vanishing on a subspace and reading one on
any specified vector outside it. -/
theorem separating_vector {p : ℕ} (S : Submodule ℝ (Fin p → ℝ))
    (x : Fin p → ℝ) (hx : x ∉ S) :
    ∃ u : Fin p → ℝ, u ⬝ᵥ x = 1 ∧ ∀ y ∈ S, u ⬝ᵥ y = 0 := by
  have hq : S.mkQ x ≠ 0 := fun h => hx ((Submodule.Quotient.mk_eq_zero S).mp h)
  obtain ⟨f, hf⟩ := Module.Projective.exists_dual_eq_one ℝ hq
  obtain ⟨u, hu⟩ := (dotProductEquiv ℝ (Fin p)).surjective (f.comp S.mkQ)
  have he (y) : u ⬝ᵥ y = f (S.mkQ y) := LinearMap.congr_fun hu y
  refine ⟨u, (he x).trans hf, fun y hy => ?_⟩
  rw [he, show S.mkQ y = 0 from (Submodule.Quotient.mk_eq_zero S).mpr hy, map_zero]

private theorem kills_matrix {k n : ℕ} (Y : Matrix (Fin k) (Fin n) ℝ) (v : Fin k → ℝ)
    (hv : ∀ y ∈ LinearMap.range Y.mulVecLin, v ⬝ᵥ y = 0) : v ᵥ* Y = 0 := by
  funext j
  apply hv (Y.col j)
  exact ⟨Pi.single j 1, Matrix.mulVec_single_one Y j⟩

/-- Coefficients interpolating the new features also interpolate its log odds
from the observed bilinear table, for every middle matrix. -/
theorem interpolate {m n p k : ℕ} (X : Matrix (Fin m) (Fin p) ℝ)
    (Y : Matrix (Fin k) (Fin n) ℝ) (W : Matrix (Fin p) (Fin k) ℝ)
    (a : Fin m → ℝ) (b : Fin n → ℝ) :
    (X.transpose *ᵥ a) ⬝ᵥ (W *ᵥ (Y *ᵥ b)) = a ⬝ᵥ ((X * W * Y) *ᵥ b) := by
  rw [Matrix.mulVec_transpose, ← Matrix.dotProduct_mulVec]
  simp only [Matrix.mulVec_mulVec, Matrix.mul_assoc]

/-- Any nonzero held-out contrast outside the product of observed feature
spans has a rank-at-most-one witness that reads zero on the full roster
and one on the held-out pair. -/
theorem indistinguishable_rank_one {m n p k : ℕ} (X : Matrix (Fin m) (Fin p) ℝ)
    (Y : Matrix (Fin k) (Fin n) ℝ) (x : Fin p → ℝ) (z : Fin k → ℝ)
    (hx : x ≠ 0) (hz : z ≠ 0)
    (h : ¬(x ∈ LinearMap.range X.transpose.mulVecLin ∧ z ∈ LinearMap.range Y.mulVecLin)) :
    ∃ W : Matrix (Fin p) (Fin k) ℝ, W.rank ≤ 1 ∧ X * W * Y = 0 ∧ x ⬝ᵥ (W *ᵥ z) = 1 := by
  have build (u : Fin p → ℝ) (v : Fin k → ℝ) (hu : u ⬝ᵥ x = 1) (hv : v ⬝ᵥ z = 1)
      (hnull : X *ᵥ u = 0 ∨ v ᵥ* Y = 0) :
      ∃ W : Matrix (Fin p) (Fin k) ℝ, W.rank ≤ 1 ∧ X * W * Y = 0 ∧ x ⬝ᵥ (W *ᵥ z) = 1 := by
    refine ⟨Matrix.vecMulVec u v, Matrix.rank_vecMulVec_le _ _, ?_, ?_⟩
    · rw [Matrix.mul_vecMulVec, Matrix.vecMulVec_mul]
      rcases hnull with h' | h' <;> rw [h'] <;> ext i j <;> simp [Matrix.vecMulVec]
    · rw [Matrix.vecMulVec_mulVec, hv]
      simpa [dotProduct_comm] using hu
  by_cases hrow : x ∈ LinearMap.range X.transpose.mulVecLin
  · obtain ⟨u, hu, _⟩ := separating_vector ⊥ x (by simpa using hx)
    obtain ⟨v, hv, hvY⟩ := separating_vector _ z (fun hzY => h ⟨hrow, hzY⟩)
    exact build u v hu hv (.inr (kills_matrix Y v hvY))
  · obtain ⟨u, hu, huX⟩ := separating_vector _ x hrow
    obtain ⟨v, hv, _⟩ := separating_vector ⊥ z (by simpa using hz)
    have hzero := kills_matrix X.transpose u huX
    rw [Matrix.vecMul_transpose] at hzero
    exact build u v hu hv (.inl hzero)

/-- A held-out query/key contrast has a unique value over every observational
fiber with positive width cap exactly when each side is in its observed span. -/
theorem observational_extrapolability_iff {m n p k d : ℕ} (hd : 0 < d)
    (X : Matrix (Fin m) (Fin p) ℝ) (Y : Matrix (Fin k) (Fin n) ℝ)
    (x : Fin p → ℝ) (z : Fin k → ℝ) (hx : x ≠ 0) (hz : z ≠ 0) :
    (∀ W W' : Matrix (Fin p) (Fin k) ℝ, W.rank ≤ d → W'.rank ≤ d →
      X * W * Y = X * W' * Y → x ⬝ᵥ (W *ᵥ z) = x ⬝ᵥ (W' *ᵥ z)) ↔
      x ∈ LinearMap.range X.transpose.mulVecLin ∧ z ∈ LinearMap.range Y.mulVecLin := by
  constructor
  · intro hdet
    by_contra hout
    obtain ⟨W, hr, hW, hpair⟩ := indistinguishable_rank_one X Y x z hx hz hout
    have heq := hdet W 0 (hr.trans hd) (by simp) (by simpa using hW)
    simp [hpair] at heq
  · rintro ⟨⟨a, rfl⟩, ⟨b, rfl⟩⟩ W W' _ _ heq
    simp only [Matrix.mulVecLin_apply, interpolate, heq]

end AtlasWhitebox.Attention.AttentionFeatureExtrapolation
