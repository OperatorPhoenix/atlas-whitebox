import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Tactic

/-! The rank of an edit realizing an entire prescribed Gram form. -/

namespace AtlasWhitebox.Editing.GramTableEditRank

noncomputable section
open Module

variable {E F : Type*} [AddCommGroup E] [Module ℝ E] [FiniteDimensional ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F] [FiniteDimensional ℝ F]

/-- Target Gram data fix all pairwise inner products of images. -/
def SameGram (W B : E →ₗ[ℝ] F) : Prop := ∀ x y, inner ℝ (W x) (W y) = inner ℝ (B x) (B y)

omit [FiniteDimensional ℝ E] [FiniteDimensional ℝ F] in
theorem SameGram.norm_eq {W B : E →ₗ[ℝ] F} (h : SameGram W B) (x : E) : ‖W x‖=‖B x‖ := by
  have he := h x x
  rw [real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq] at he
  exact (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp he

/-- Matching lengths on a subspace suffices to align the two maps there
while preserving the complete target table, including its singular part. -/
theorem align_on_subspace (A B : E →ₗ[ℝ] F) (S : Submodule ℝ E)
    (hS : ∀ x ∈ S, ‖A x‖=‖B x‖) :
    ∃ W : E →ₗ[ℝ] F, SameGram W B ∧ ∀ x ∈ S, W x=A x := by
  let f := B.comp S.subtype
  let g := A.comp S.subtype
  obtain ⟨j, hj⟩ := f.rangeRestrict.exists_rightInverse_of_surjective f.range_rangeRestrict
  have section_eq (y : LinearMap.range f) : f (j y) = (y : F) :=
    congrArg Subtype.val (LinearMap.congr_fun hj y)
  let iso : (LinearMap.range f) →ₗᵢ[ℝ] F :=
    { g.comp j with
      norm_map' := fun y => (hS (j y) (j y).property).trans (congrArg norm (section_eq y)) }
  let U := iso.extend
  refine ⟨U.toLinearMap.comp B,fun x y => U.inner_map_map _ _,?_⟩
  intro x hx
  let s : S := ⟨x,hx⟩
  let y := f.rangeRestrict s
  have hy : f (j y) = f s := section_eq y
  have hzero : f (j y-s)=0 := by rw [map_sub,hy,sub_self]
  have hz : ‖g (j y-s)‖=0 := (hS (j y-s) (j y-s).property).trans (by
    change ‖f (j y-s)‖=0
    rw [hzero,norm_zero])
  have hg := norm_eq_zero.mp hz
  rw [map_sub,sub_eq_zero] at hg
  change iso.extend (y : F) = g s
  rw [LinearIsometry.extend_apply]
  exact hg

/-- A rank budget reaches the whole table precisely when the two maps
induce equal lengths on a subspace of the corresponding codimension. -/
theorem rank_budget_iff (A B : E →ₗ[ℝ] F) (k : ℕ) :
    (∃ W : E →ₗ[ℝ] F, SameGram W B ∧ finrank ℝ (LinearMap.range (W-A)) ≤ k) ↔
      ∃ S : Submodule ℝ E, finrank ℝ E ≤ finrank ℝ S+k ∧ ∀ x ∈ S, ‖A x‖=‖B x‖ := by
  constructor
  · rintro ⟨W, hgram, hbudget⟩
    refine ⟨LinearMap.ker (W-A), ?_, ?_⟩
    · have h := (W-A).finrank_range_add_finrank_ker
      omega
    · intro x hx
      have he : W x-A x=0 := hx
      rw [← sub_eq_zero.mp he]
      exact hgram.norm_eq x
  · rintro ⟨S, hsize, hS⟩
    obtain ⟨W, hgram, hW⟩ := align_on_subspace A B S hS
    have hsub : S ≤ LinearMap.ker (W-A) := fun x hx => sub_eq_zero.mpr (hW x hx)
    have hdim := Submodule.finrank_mono hsub
    have hr := (W-A).finrank_range_add_finrank_ker
    exact ⟨W,hgram,by omega⟩

private theorem embedding_of_dim {P N : Type*} [NormedAddCommGroup P] [InnerProductSpace ℝ P]
    [FiniteDimensional ℝ P] [NormedAddCommGroup N] [InnerProductSpace ℝ N] [FiniteDimensional ℝ N]
    (hd : finrank ℝ P ≤ finrank ℝ N) : Nonempty (P →ₗᵢ[ℝ] N) := by
  let b := stdOrthonormalBasis ℝ P
  let c := stdOrthonormalBasis ℝ N
  let e : Fin (finrank ℝ P) ↪ Fin (finrank ℝ N) := Fin.castLEEmb hd
  let f := b.toBasis.constr ℝ (fun i => c (e i))
  have hf : f ∘ b.toBasis = fun i => c (e i) := by funext i; exact b.toBasis.constr_basis _ _ _
  refine ⟨f.isometryOfOrthonormal (v := b.toBasis) b.orthonormal ?_⟩
  rw [hf]
  exact c.orthonormal.comp e e.injective

variable {P N : Type*} [NormedAddCommGroup P] [InnerProductSpace ℝ P] [FiniteDimensional ℝ P]
  [NormedAddCommGroup N] [InnerProductSpace ℝ N] [FiniteDimensional ℝ N]

omit [FiniteDimensional ℝ F] in
private theorem signed_lower (A B W : E →ₗ[ℝ] F) (p : E →ₗ[ℝ] P) (n : E →ₗ[ℝ] N)
    (hs : Function.Surjective (p.prod n))
    (hd : ∀ x, ‖B x‖^2-‖A x‖^2=‖p x‖^2-‖n x‖^2) (hW : SameGram W B) :
    finrank ℝ P ≤ finrank ℝ (LinearMap.range (W-A)) := by
  obtain ⟨j,hj⟩ := (p.prod n).exists_rightInverse_of_surjective (LinearMap.range_eq_top.mpr hs)
  let f := j.comp (LinearMap.inl ℝ P N)
  have hf (x : P) : (p (f x), n (f x)) = (x,0) := LinearMap.congr_fun hj (x,0)
  let L := (W-A).rangeRestrict.comp f
  have inj : Function.Injective L := by
    rw [injective_iff_map_eq_zero]
    intro x hx
    have hwa : W (f x)-A (f x)=0 := congrArg Subtype.val hx
    have hnorm := hW.norm_eq (f x)
    rw [sub_eq_zero.mp hwa] at hnorm
    have hsign := hd (f x)
    have hpx := congrArg Prod.fst (hf x)
    have hnx := congrArg Prod.snd (hf x)
    change p (f x) = x at hpx
    change n (f x) = 0 at hnx
    rw [← hnorm,hpx,hnx,norm_zero] at hsign
    exact norm_eq_zero.mp (by nlinarith only [hsign])
  exact LinearMap.finrank_le_finrank_of_injective inj

omit [FiniteDimensional ℝ F] in
private theorem signed_upper (A B : E →ₗ[ℝ] F) (p : E →ₗ[ℝ] P) (n : E →ₗ[ℝ] N)
    (d : finrank ℝ P ≤ finrank ℝ N)
    (hd : ∀ x, ‖B x‖^2-‖A x‖^2=‖p x‖^2-‖n x‖^2) :
    ∃ S : Submodule ℝ E, finrank ℝ E ≤ finrank ℝ S+finrank ℝ N ∧ ∀ x ∈ S, ‖A x‖=‖B x‖ := by
  obtain ⟨U⟩ := embedding_of_dim d
  let g := n-U.toLinearMap.comp p
  refine ⟨LinearMap.ker g, ?_, ?_⟩
  · have hr := g.finrank_range_add_finrank_ker
    have hdim := g.range.finrank_le
    omega
  · intro x hx
    have he : n x-U (p x)=0 := hx
    have hh := hd x
    rw [sub_eq_zero.mp he,U.norm_map,sub_self] at hh
    exact (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp (by linarith)

/-- A surjective decomposition into positive and negative squares determines
the least edit rank, including when the difference form has a radical. -/
theorem least_rank_of_signed_factors (A B : E →ₗ[ℝ] F) (p : E →ₗ[ℝ] P) (n : E →ₗ[ℝ] N)
    (hs : Function.Surjective (p.prod n))
    (hd : ∀ x, ‖B x‖^2-‖A x‖^2=‖p x‖^2-‖n x‖^2) :
    IsLeast {k : ℕ | ∃ W : E →ₗ[ℝ] F, SameGram W B ∧ finrank ℝ (LinearMap.range (W-A))=k}
      (max (finrank ℝ P) (finrank ℝ N)) := by
  have rev : Function.Surjective (n.prod p) := by
    rintro ⟨z,y⟩
    obtain ⟨x,hx⟩ := hs (y,z)
    exact ⟨x,congrArg Prod.swap hx⟩
  have lower (W : E →ₗ[ℝ] F) (hw : SameGram W B) :
      max (finrank ℝ P) (finrank ℝ N) ≤ finrank ℝ (LinearMap.range (W-A)) := by
    have same (x : E) : ‖W x‖^2-‖A x‖^2 = ‖p x‖^2-‖n x‖^2 := by rw [hw.norm_eq,hd]
    have rel (x : E) : ‖A x‖^2-‖W x‖^2 = ‖n x‖^2-‖p x‖^2 := by linarith [same x]
    have hi := signed_lower W A A n p rev rel (fun _ _ => rfl)
    have heq : LinearMap.range (A-W) = LinearMap.range (W-A) := by
      rw [← neg_sub W A, LinearMap.range_neg]
    rw [heq] at hi
    exact max_le (signed_lower A B W p n hs hd hw) hi
  have sub : ∃ S : Submodule ℝ E, finrank ℝ E ≤ finrank ℝ S+max (finrank ℝ P) (finrank ℝ N) ∧
      ∀ x ∈ S, ‖A x‖=‖B x‖ := by
    rcases le_total (finrank ℝ P) (finrank ℝ N) with d | d
    · rw [max_eq_right d]
      exact signed_upper A B p n d hd
    · rw [max_eq_left d]
      obtain ⟨S,hm,he⟩ := signed_upper B A n p d (fun x => by linarith [hd x])
      exact ⟨S,hm,fun x hx => (he x hx).symm⟩
  obtain ⟨W,hw,hk⟩ := (rank_budget_iff A B _).mpr sub
  exact ⟨⟨W,hw,le_antisymm hk (lower W hw)⟩,fun _ ⟨Z,hz,he⟩ => he ▸ lower Z hz⟩

end
end AtlasWhitebox.Editing.GramTableEditRank
