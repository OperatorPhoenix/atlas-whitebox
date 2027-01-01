import AtlasWhitebox.Attention.AttentionHeadWidth
import EconomicNetworks.Foundations.CellularSheafObstruction

/-! The classical rank-constrained nullspace criterion for a requested
linear functional, including individual attention log odds on sparse rosters. -/

namespace AtlasWhitebox.Attention.SparseAttentionObservation

open scoped Matrix BigOperators
open AtlasWhitebox.Attention.AttentionHeadWidth

/-- Rank at most twice the head budget characterizes differences of two
admissible effective bilinear forms. -/
theorem rank_le_double_iff_difference {p k d : ℕ} (T : Matrix (Fin p) (Fin k) ℝ) :
    T.rank ≤ d + d ↔ ∃ U V : Matrix (Fin p) (Fin k) ℝ,
      U.rank ≤ d ∧ V.rank ≤ d ∧ T = U - V := by
  constructor
  · intro ht
    obtain ⟨P,Q,hpq⟩ := (rank_le_iff_factor T).mp ht
    let P₁ := P.submatrix id (Fin.castAdd d)
    let P₂ := P.submatrix id (Fin.natAdd d)
    let Q₁ := Q.submatrix (Fin.castAdd d) id
    let Q₂ := Q.submatrix (Fin.natAdd d) id
    refine ⟨P₁ * Q₁, (-P₂) * Q₂, (Matrix.rank_mul_le_left _ _).trans P₁.rank_le_width,
      (Matrix.rank_mul_le_left _ _).trans (-P₂).rank_le_width, ?_⟩
    rw [← hpq, Matrix.neg_mul, sub_neg_eq_add]
    ext i j
    simp only [Matrix.mul_apply, Fin.sum_univ_add, Matrix.add_apply,
      P₁, P₂, Q₁, Q₂, Matrix.submatrix_apply, id_eq]
  · rintro ⟨U,V,hu,hv,rfl⟩
    obtain ⟨P,Q,rfl⟩ := (rank_le_iff_factor V).mp hv
    have hn : (-(P * Q)).rank ≤ d := by
      rw [← Matrix.neg_mul]
      exact (Matrix.rank_mul_le_left _ _).trans (-P).rank_le_width
    rw [sub_eq_add_neg]
    have hs : (U + -(P * Q)).rank ≤ U.rank + (-(P * Q)).rank := by
      unfold Matrix.rank
      rw [Matrix.mulVecLin_add]
      exact EconomicNetworks.Foundations.CellularSheafObstruction.finrank_range_add_le _ _
    omega

/-- Identifiability of any specified linear score from any linear measurement
roster is exactly vanishing on the invisible rank-at-most-twice-budget cone. -/
theorem sparse_score_iff_nullspace {p k d : ℕ} {F : Type*} [AddCommGroup F] [Module ℝ F]
    (E : Matrix (Fin p) (Fin k) ℝ →ₗ[ℝ] F) (s : Matrix (Fin p) (Fin k) ℝ →ₗ[ℝ] ℝ) :
    (∀ U V : Matrix (Fin p) (Fin k) ℝ, U.rank ≤ d → V.rank ≤ d → E U = E V → s U = s V) ↔
    ∀ T : Matrix (Fin p) (Fin k) ℝ, T.rank ≤ d+d → E T = 0 → s T = 0 := by
  constructor
  · intro h T ht hE
    obtain ⟨U,V,hu,hv,rfl⟩ := (rank_le_double_iff_difference T).mp ht
    rw [map_sub, sub_eq_zero] at hE ⊢
    exact h U V hu hv hE
  · intro h U V hu hv hE
    have hr := (rank_le_double_iff_difference (U-V)).mpr ⟨U,V,hu,hv,rfl⟩
    have hs := h (U-V) hr (by simp [hE])
    exact sub_eq_zero.mp (by simpa only [map_sub] using hs)

end AtlasWhitebox.Attention.SparseAttentionObservation
