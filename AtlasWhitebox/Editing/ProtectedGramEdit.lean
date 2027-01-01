import AtlasWhitebox.Editing.GramTableSignature

/-! Compatible protected outputs do not increase the least whole-table edit rank. -/
namespace AtlasWhitebox.Editing.ProtectedGramEdit

noncomputable section
open Module GramTableEditRank GramTableSignature

variable {E F : Type*} [AddCommGroup E] [Module ℝ E] [FiniteDimensional ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F] [FiniteDimensional ℝ F]

/-- A compatible protected input subspace can lie in the kernel of a rank-optimal edit. -/
theorem protected_rank_iff (A B : E →ₗ[ℝ] F) (S : Submodule ℝ E) (Q : QuadraticForm ℝ E)
    (hq : ∀ x, Q x = ‖B x‖^2 - ‖A x‖^2) (k : ℕ) :
    (∃ W : E →ₗ[ℝ] F, SameGram W B ∧ (∀ x ∈ S, W x=A x) ∧
      finrank ℝ (LinearMap.range (W-A)) ≤ k) ↔
      (∀ x ∈ S, Q x=0) ∧ max (sigPos Q) (sigNeg Q) ≤ k := by
  constructor
  · rintro ⟨W,hw,hs,hk⟩
    refine ⟨?_,(signature_budget_iff A B Q hq k).mp ⟨W,hw,hk⟩⟩
    intro x hx
    rw [hq, ← hw.norm_eq, hs x hx, sub_self]
  · rintro ⟨hS, hk⟩
    obtain ⟨a,b,hab⟩ := (AtlasWhitebox.SwiGLU.QuadraticNativeWidth.bilinear_width_iff Q k).mpr hk
    let V := EuclideanSpace ℝ (Fin k)
    let p : E →ₗ[ℝ] V := (WithLp.linearEquiv 2 ℝ _).symm.toLinearMap.comp
      (LinearMap.pi fun i => a i+b i)
    let n : E →ₗ[ℝ] V := (WithLp.linearEquiv 2 ℝ _).symm.toLinearMap.comp
      (LinearMap.pi fun i => a i-b i)
    have identity (x : E) : ‖p x‖^2 - ‖n x‖^2 = 4*Q x := by
      rw [EuclideanSpace.real_norm_sq_eq, EuclideanSpace.real_norm_sq_eq, hab,
        ← Finset.sum_sub_distrib, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i _
      change (a i x+b i x)^2-(a i x-b i x)^2 = _
      ring
    obtain ⟨U,hU,hUS⟩ := align_on_subspace n p S (by
      intro x hx
      apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
      have h := identity x
      rw [hS x hx] at h
      linarith)
    let T := U-n
    have hmatch (x : E) (hx : x ∈ LinearMap.ker T) : ‖A x‖=‖B x‖ := by
      have hu : U x-n x=0 := hx
      have h := identity x
      rw [← hU.norm_eq,sub_eq_zero.mp hu,sub_self,hq] at h
      exact (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp (by linarith)
    obtain ⟨W, hW, hWT⟩ := align_on_subspace A B (LinearMap.ker T) hmatch
    have hker : LinearMap.ker T ≤ LinearMap.ker (W-A) := fun x hx => sub_eq_zero.mpr (hWT x hx)
    have hT : finrank ℝ (LinearMap.range T) ≤ k := by simpa [V] using T.range.finrank_le
    have hdim := Submodule.finrank_mono hker
    have ht := T.finrank_range_add_finrank_ker
    have hw := (W-A).finrank_range_add_finrank_ker
    exact ⟨W,hW,fun x hx => hWT x (sub_eq_zero.mpr (hUS x hx)),by omega⟩

end
end AtlasWhitebox.Editing.ProtectedGramEdit
