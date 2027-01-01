import AtlasWhitebox.Editing.GramTableSignature

/-! The exact rank of a weight edit measured on a linearly dependent input roster. -/
namespace AtlasWhitebox.Editing.ProbeGramEdit

noncomputable section
open Module GramTableEditRank GramTableSignature

private theorem extend_difference {P E F : Type*} [AddCommGroup P] [Module ℝ P]
    [AddCommGroup E] [Module ℝ E] [AddCommGroup F] [Module ℝ F]
    (X : P →ₗ[ℝ] E) (D : P →ₗ[ℝ] F) (h : LinearMap.ker X ≤ LinearMap.ker D) :
    ∃ T : E →ₗ[ℝ] F, T.comp X=D ∧ LinearMap.range T ≤ LinearMap.range D := by
  let R := LinearMap.range X
  obtain ⟨s,hs⟩ := X.rangeRestrict.exists_rightInverse_of_surjective X.range_rangeRestrict
  let J := s.comp R.subtype.leftInverse
  have inner_inverse (v : P) : X (J (X v))=X v := by
    have retract : R.subtype.leftInverse (X v)=X.rangeRestrict v :=
      LinearMap.leftInverse_apply_of_inj R.ker_subtype (X.rangeRestrict v)
    change X (s (R.subtype.leftInverse (X v)))=X v
    rw [retract]
    exact congrArg Subtype.val (LinearMap.congr_fun hs (X.rangeRestrict v))
  refine ⟨D.comp J, ?_,LinearMap.range_comp_le_range _ _⟩
  ext v
  have hx : J (X v)-v ∈ LinearMap.ker X := by
    change X (J (X v)-v)=0
    rw [map_sub,inner_inverse,sub_self]
  have hd : D (J (X v)-v)=0 := h hx
  rw [map_sub,sub_eq_zero] at hd
  exact hd

/-- A table on probes respects their linear dependencies; all remaining rank cost
is exactly the larger definite index on the probe coefficient space. -/
theorem probe_rank_iff {P E F : Type*} [AddCommGroup P] [Module ℝ P] [FiniteDimensional ℝ P]
    [AddCommGroup E] [Module ℝ E] [FiniteDimensional ℝ E]
    [NormedAddCommGroup F] [InnerProductSpace ℝ F] [FiniteDimensional ℝ F]
    (X : P →ₗ[ℝ] E) (A : E →ₗ[ℝ] F) (B : P →ₗ[ℝ] F) (Q : QuadraticForm ℝ P)
    (hq : ∀ v, Q v=‖B v‖^2-‖A (X v)‖^2) (k : ℕ) :
    (∃ W : E →ₗ[ℝ] F, SameGram (W.comp X) B ∧ finrank ℝ (LinearMap.range (W-A)) ≤ k) ↔
      LinearMap.ker X ≤ LinearMap.ker B ∧ max (sigPos Q) (sigNeg Q) ≤ k := by
  constructor
  · rintro ⟨W,hW,hr⟩
    constructor
    · intro v hv
      have hx : X v=0 := hv
      have hn := hW.norm_eq v
      change ‖W (X v)‖=‖B v‖ at hn
      rw [hx,map_zero,norm_zero] at hn
      exact norm_eq_zero.mp hn.symm
    · apply (signature_budget_iff (A.comp X) B Q hq k).mp
      refine ⟨W.comp X,hW,?_⟩
      have he : W.comp X-A.comp X=(W-A).comp X := rfl
      rw [he]
      exact (Submodule.finrank_mono (LinearMap.range_comp_le_range _ _)).trans hr
  · rintro ⟨hker,hk⟩
    obtain ⟨V,hV,hbound⟩ := (signature_budget_iff (A.comp X) B Q hq k).mpr hk
    let D := V-A.comp X
    have annih : LinearMap.ker X ≤ LinearMap.ker D := by
      intro v hv
      have hB : B v=0 := hker hv
      have hx : X v=0 := hv
      have hV0 : V v=0 := norm_eq_zero.mp (by rw [hV.norm_eq, hB,norm_zero])
      change V v-A (X v)=0
      rw [hV0,hx,map_zero,sub_self]
    obtain ⟨T,hT,hR⟩ := extend_difference X D annih
    have agree : (A+T).comp X=V := by
      ext v
      have ht : T (X v)=V v-A (X v) := LinearMap.congr_fun hT v
      change A (X v)+T (X v)=V v
      rw [ht]
      abel
    refine ⟨A+T,by rwa [agree],?_⟩
    rw [add_sub_cancel_left]
    exact (Submodule.finrank_mono hR).trans hbound

end
end AtlasWhitebox.Editing.ProbeGramEdit
