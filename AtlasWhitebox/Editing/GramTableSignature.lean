import AtlasWhitebox.Editing.GramTableEditRank
import AtlasWhitebox.SwiGLU.QuadraticNativeWidth

/-! The least rank of an edit realizing a given table of pairwise scores. -/
namespace AtlasWhitebox.Editing.GramTableSignature

noncomputable section
open Module GramTableEditRank

variable {E F : Type*} [AddCommGroup E] [Module ℝ E] [FiniteDimensional ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F] [FiniteDimensional ℝ F]

/-- The target Gram form minus the initial Gram form. -/
def differenceForm (A B : E →ₗ[ℝ] F) : QuadraticForm ℝ E :=
  (LinearMap.BilinMap.toQuadraticMap (innerₗ F)).comp B - (LinearMap.BilinMap.toQuadraticMap (innerₗ F)).comp A

omit [FiniteDimensional ℝ E] [FiniteDimensional ℝ F] in
theorem differenceForm_apply (A B : E →ₗ[ℝ] F) (x : E) :
    differenceForm A B x = ‖B x‖^2 - ‖A x‖^2 := by
  change inner ℝ (B x) (B x) - inner ℝ (A x) (A x) = _
  rw [real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq]

/-- The larger definite index exactly characterizes the budget for matching all scores. -/
theorem signature_budget_iff (A B : E →ₗ[ℝ] F) (Q : QuadraticForm ℝ E)
    (hq : ∀ x, Q x = ‖B x‖^2 - ‖A x‖^2) (k : ℕ) :
    (∃ W : E →ₗ[ℝ] F, SameGram W B ∧ finrank ℝ (LinearMap.range (W-A)) ≤ k) ↔
      max (sigPos Q) (sigNeg Q) ≤ k := by
  constructor
  · rintro ⟨W,hW,hk⟩
    have bound (S : Submodule ℝ E) (hS : ∀ x : S, x ≠ 0 → Q x ≠ 0) : finrank ℝ S ≤ k := by
      let T := (W-A).rangeRestrict.comp S.subtype
      have inj : Function.Injective T := by
        rw [injective_iff_map_eq_zero]
        intro x hx
        by_contra hne
        apply hS x hne
        have eq : W x-A x=0 := congrArg Subtype.val hx
        rw [hq, ← hW.norm_eq, sub_eq_zero.mp eq, sub_self]
      exact (LinearMap.finrank_le_finrank_of_injective inj).trans hk
    obtain ⟨P,hP,hp⟩ := exists_finrank_eq_sigPos_and_posDef Q
    obtain ⟨N,hN,hn⟩ := exists_finrank_eq_sigNeg_and_negDef Q
    rw [← hP, ← hN]
    exact max_le (bound P (fun x hx => (hp x hx).ne'))
      (bound N (fun x hx => ne_of_lt (by simpa using hn x hx)))
  · intro hk
    obtain ⟨a,b,hab⟩ := (AtlasWhitebox.SwiGLU.QuadraticNativeWidth.bilinear_width_iff Q k).mpr hk
    let L : E →ₗ[ℝ] (Fin k → ℝ) := LinearMap.pi a
    apply (rank_budget_iff A B k).mpr
    refine ⟨LinearMap.ker L, ?_, ?_⟩
    · have h := L.finrank_range_add_finrank_ker
      have hl : finrank ℝ (LinearMap.range L) ≤ k := by simpa using L.range.finrank_le
      omega
    · intro x hx
      have hzero : Q x=0 := by
        rw [hab]
        apply Finset.sum_eq_zero
        intro i _
        have hi : a i x=0 := congr_fun (show L x=0 from hx) i
        rw [hi,zero_mul]
      rw [hq,sub_eq_zero] at hzero
      exact (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp hzero.symm

/-- The intrinsic criterion needs only the two supplied maps and the edit budget. -/
theorem minimum_rank_iff (A B : E →ₗ[ℝ] F) (k : ℕ) :
    (∃ W : E →ₗ[ℝ] F, SameGram W B ∧ finrank ℝ (LinearMap.range (W-A)) ≤ k) ↔
      max (sigPos (differenceForm A B)) (sigNeg (differenceForm A B)) ≤ k :=
  signature_budget_iff A B _ (differenceForm_apply A B) k

end
end AtlasWhitebox.Editing.GramTableSignature
