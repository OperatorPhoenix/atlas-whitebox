import AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall.SimplicialNerveEulerChar
import SequenceOptim.Training.TrainingRDTBifurcationBarriers
import AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus.SimplicialEckmannHodgeBetti

/-!
# Exact realization of decision nerves from pointwise score intervals

For one target class, all winner sets between the forced and possible strict
winners admit a single score table inside the given rectangular error set.
The induced Čech nerves retain additional coupling: a selected input witnesses
every nonempty face of its chart support. A right adjoint gives an exact test
and the greatest realizing support for a proposed candidate nerve.

The theorem is about pointwise score intervals. Realization by a network with
shared parameters is a further constraint. The nerve is a Dowker nerve of the
input/chart incidence relation.
-/

namespace AtlasWhitebox.RDT.AttainableDecisionNerve

open AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall
open SequenceOptim.Training.TrainingRDTBifurcationBarriers

section Scores

variable {X : Type*} {n : ℕ}

/-- A class wins at an input only when it strictly beats every rival. -/
abbrev winners (f : X → Fin n → ℝ) (c : Fin n) : Set X :=
  strictWinnerSet (fun _ : Unit => f) () c

/-- Compare one target endpoint with every opposing endpoint. -/
def dominates (target rivals : X → Fin n → ℝ) (c : Fin n) : Set X :=
  {x | ∀ j, j ≠ c → rivals x j < target x c}

/-- Exact attainable winner sets, including ties and single-class score tables. -/
theorem winner_set_realizable_iff (lo hi : X → Fin n → ℝ) (hbox : ∀ x j, lo x j ≤ hi x j)
    (c : Fin n) (S : Set X) :
    (∃ f : X → Fin n → ℝ, (∀ x j, lo x j ≤ f x j ∧ f x j ≤ hi x j) ∧
      winners f c = S) ↔ dominates lo hi c ⊆ S ∧ S ⊆ dominates hi lo c := by
  classical
  constructor
  · rintro ⟨f,hf,rfl⟩
    exact ⟨fun x hx j hj => ((hf x j).2.trans_lt (hx j hj)).trans_le (hf x c).1,
           fun x hx j hj => ((hf x j).1.trans_lt (hx j hj)).trans_le (hf x c).2⟩
  · rintro ⟨hforced,hpossible⟩
    let f := fun (x : X) (j : Fin n) =>
      if x ∈ S then (if j = c then hi x j else lo x j)
      else (if j = c then lo x j else hi x j)
    refine ⟨f, fun x j => ?_, ?_⟩
    · dsimp [f]
      split_ifs <;> exact ⟨by first | apply le_rfl | apply hbox,
        by first | apply le_rfl | apply hbox⟩
    · ext x
      by_cases hx : x ∈ S
      · constructor
        · exact fun _ => hx
        · intro _ j hj
          simpa [f,hx,hj] using hpossible hx j hj
      · constructor
        · intro hw
          apply hforced
          intro j hj
          simpa [f,hx,hj] using hw j hj
        · exact fun h => (hx h).elim

end Scores

noncomputable section

variable {X ι : Type*} [Fintype ι] [DecidableEq ι]

/-- Čech nerve of the charts restricted to the selected input sites. -/
def siteNerve (U : ι → Set X) (S : Set X) : Finset (Finset ι) :=
  nerveNonemptySimplices (fun i => S ∩ U i)

/-- All input sites whose every nonempty chart face is allowed by the candidate. -/
def compatibleSites (U : ι → Set X) (K : Finset (Finset ι)) : Set X :=
  {x | ∀ T : Finset ι, T.Nonempty → (∀ i ∈ T, x ∈ U i) → T ∈ K}

theorem mem_siteNerve_iff (U : ι → Set X) (S : Set X) (T : Finset ι) :
    T ∈ siteNerve U S ↔ T.Nonempty ∧ ∃ x ∈ S, ∀ i ∈ T, x ∈ U i := by
  classical
  simp only [siteNerve, nerveNonemptySimplices, Finset.mem_filter, Finset.mem_univ, true_and]
  constructor
  · rintro ⟨hn,x,hx⟩
    obtain ⟨i,hi⟩ := hn
    exact ⟨⟨i,hi⟩,x,(Set.mem_iInter₂.mp hx i hi).1,fun j hj => (Set.mem_iInter₂.mp hx j hj).2⟩
  · rintro ⟨hn,x,hx,hu⟩
    exact ⟨hn,x,Set.mem_iInter₂.mpr fun i hi => ⟨hx,hu i hi⟩⟩

/-- The site/face incidence Galois connection. Uncovered sites are allowed. -/
theorem siteNerve_gc (U : ι → Set X) : GaloisConnection (siteNerve U) (compatibleSites U) := by
  intro S K
  constructor
  · intro h x hx T hn hu
    exact h ((mem_siteNerve_iff U S T).mpr ⟨hn,x,hx,hu⟩)
  · intro h T hT
    obtain ⟨hn,x,hx,hu⟩ := (mem_siteNerve_iff U S T).mp hT
    exact h hx T hn hu

/-- Exact criterion and constructive largest realizing set for uncertain witnesses. -/
theorem siteNerve_realizable_iff (U : ι → Set X) {A B : Set X} (hAB : A ⊆ B)
    (K : Finset (Finset ι)) :
    (∃ S : Set X, A ⊆ S ∧ S ⊆ B ∧ siteNerve U S = K) ↔
      siteNerve U A ⊆ K ∧ K ⊆ siteNerve U (B ∩ compatibleSites U K) := by
  have gc := siteNerve_gc U
  constructor
  · rintro ⟨S,hAS,hSB,hSK⟩
    have hs : S ⊆ compatibleSites U K := (gc S K).mp hSK.le
    exact ⟨(gc.monotone_l hAS).trans hSK.le,
      hSK.ge.trans (gc.monotone_l (Set.subset_inter hSB hs))⟩
  · rintro ⟨hA,hK⟩
    refine ⟨B ∩ compatibleSites U K, Set.subset_inter hAB ((gc A K).mp hA),
      Set.inter_subset_left, le_antisymm ?_ hK⟩
    exact (gc _ _).mpr Set.inter_subset_right

/-- For a realizable candidate, all realizing selections lie inside this realizing selection. -/
theorem greatest_realizing_sites (U : ι → Set X) {A B : Set X} (hAB : A ⊆ B)
    (K : Finset (Finset ι)) (hex : ∃ S : Set X, A ⊆ S ∧ S ⊆ B ∧ siteNerve U S = K) :
    IsGreatest {S : Set X | A ⊆ S ∧ S ⊆ B ∧ siteNerve U S = K}
      (B ∩ compatibleSites U K) := by
  have gc := siteNerve_gc U
  obtain ⟨hA,hK⟩ := (siteNerve_realizable_iff U hAB K).mp hex
  refine ⟨⟨Set.subset_inter hAB ((gc A K).mp hA), Set.inter_subset_left,
    le_antisymm ((gc _ _).mpr Set.inter_subset_right) hK⟩, ?_⟩
  intro S hS
  exact Set.subset_inter hS.2.1 ((gc S K).mp hS.2.2.le)

/-- Endpoint comparisons and face witnesses completely decide realizability by
a score table in the product of the stated intervals. -/
theorem score_nerve_realizable_iff {n : ℕ} (lo hi : X → Fin n → ℝ)
    (hbox : ∀ x j, lo x j ≤ hi x j) (c : Fin n) (U : ι → Set X) (K : Finset (Finset ι)) :
    (∃ f : X → Fin n → ℝ, (∀ x j, lo x j ≤ f x j ∧ f x j ≤ hi x j) ∧
      siteNerve U (winners f c) = K) ↔
      siteNerve U (dominates lo hi c) ⊆ K ∧
        K ⊆ siteNerve U (dominates hi lo c ∩ compatibleSites U K) := by
  have hAB : dominates lo hi c ⊆ dominates hi lo c :=
    fun x hx j hj => ((hbox x j).trans_lt (hx j hj)).trans_le (hbox x c)
  rw [← siteNerve_realizable_iff U hAB K]
  constructor
  · rintro ⟨f,hf,hK⟩
    obtain ⟨hA,hB⟩ := (winner_set_realizable_iff lo hi hbox c _).mp ⟨f,hf,rfl⟩
    exact ⟨_,hA,hB,hK⟩
  · rintro ⟨S,hA,hB,hK⟩
    obtain ⟨f,hf,hS⟩ := (winner_set_realizable_iff lo hi hbox c S).mpr ⟨hA,hB⟩
    exact ⟨f,hf,hS ▸ hK⟩

/-- All chart indices occurring at one input. -/
def chartSupport (U : ι → Set X) (x : X) : Finset ι := by
  classical
  exact Finset.univ.filter (fun i => x ∈ U i)

omit [DecidableEq ι] in
@[simp] theorem mem_chartSupport (U : ι → Set X) (x : X) (i : ι) :
    i ∈ chartSupport U x ↔ x ∈ U i := by
  classical
  simp [chartSupport]

/-- The maximal faces of a proposed finite nerve. -/
def facets (K : Finset (Finset ι)) : Finset (Finset ι) := by
  classical
  exact K.filter (Maximal (· ∈ K))

omit [Fintype ι] [DecidableEq ι] in
@[simp] theorem mem_facets {K : Finset (Finset ι)} {T : Finset ι} :
    T ∈ facets K ↔ Maximal (· ∈ K) T := by
  classical
  exact ⟨fun h => (Finset.mem_filter.mp h).2, fun h => Finset.mem_filter.mpr ⟨h.1,h⟩⟩

/-- A maximal face of a realized nerve is the full chart support of a selected site. -/
theorem facet_has_exact_witness (U : ι → Set X) (S : Set X) {T : Finset ι}
    (h : T ∈ facets (siteNerve U S)) : ∃ x ∈ S, chartSupport U x = T := by
  have hm := mem_facets.mp h
  obtain ⟨hne,x,hx,hw⟩ := (mem_siteNerve_iff U S T).mp hm.1
  have hsub : T ⊆ chartSupport U x := fun i hi => (mem_chartSupport U x i).mpr (hw i hi)
  have hfull : chartSupport U x ∈ siteNerve U S :=
    (mem_siteNerve_iff _ _ _).mpr ⟨hne.mono hsub,x,hx,fun i hi => (mem_chartSupport U x i).mp hi⟩
  exact ⟨x,hx,(hm.eq_of_le hfull hsub).symm⟩

/-- Exact finite certificate: the largest selected site never introduces an extra
face, and every required maximal face equals the whole support of an available site. -/
theorem realizable_facets_iff (U : ι → Set X) {A B : Set X} (hAB : A ⊆ B)
    (K : Finset (Finset ι)) (hK : AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus.IsSimplicialComplex K) :
    (∃ S : Set X, A ⊆ S ∧ S ⊆ B ∧ siteNerve U S = K) ↔
      siteNerve U A ⊆ K ∧ ∀ T ∈ facets K, ∃ x ∈ B, chartSupport U x = T := by
  constructor
  · rintro ⟨S,hAS,hSB,rfl⟩
    refine ⟨(siteNerve_gc U).monotone_l hAS, ?_⟩
    intro T hT
    obtain ⟨x,hx,he⟩ := facet_has_exact_witness U S hT
    exact ⟨x,hSB hx,he⟩
  · rintro ⟨hA,hfac⟩
    apply (siteNerve_realizable_iff U hAB K).mpr
    refine ⟨hA,?_⟩
    intro T hT
    obtain ⟨F,hTF,hm⟩ := K.exists_le_maximal hT
    obtain ⟨x,hx,he⟩ := hfac F (mem_facets.mpr hm)
    have hs : x ∈ compatibleSites U K := by
      intro T' hn hU
      apply hK.2 hm.1 hn
      intro i hi
      rw [← he]
      exact (mem_chartSupport U x i).mpr (hU i hi)
    have hn : T.Nonempty := Finset.nonempty_iff_ne_empty.mpr fun he => hK.1 (he ▸ hT)
    exact (mem_siteNerve_iff _ _ _).mpr ⟨hn,x,⟨hx,hs⟩,fun i hi =>
      (mem_chartSupport U x i).mp (he ▸ hTF hi)⟩

/-- Among all finite realizing choices with mandatory sites A, the minimum
additional site count is exactly the number of facets missing a witness in A. -/
theorem minimum_optional_sites [DecidableEq X] (U : ι → Set X)
    (A B : Finset X) (K : Finset (Finset ι))
    (hex : ∃ S : Finset X, A ⊆ S ∧ S ⊆ B ∧ siteNerve U (S : Set X) = K) :
    IsLeast {k : ℕ | ∃ S : Finset X,
      A ⊆ S ∧ S ⊆ B ∧ siteNerve U (S : Set X) = K ∧ (S \ A).card = k}
      ((facets K) \ A.image (chartSupport U)).card := by
  classical
  let p := chartSupport U
  let missing := facets K \ A.image p
  have covers (S : Finset X) (hS : siteNerve U (S : Set X) = K) :
      missing ⊆ (S \ A).image p := by
    intro T hT
    obtain ⟨hF,hNA⟩ := Finset.mem_sdiff.mp hT
    rw [← hS] at hF
    obtain ⟨x,hx,hp⟩ := facet_has_exact_witness U (S : Set X) hF
    have hnot : x ∉ A := fun ha => hNA (Finset.mem_image.mpr ⟨x,ha,hp⟩)
    exact Finset.mem_image.mpr ⟨x,Finset.mem_sdiff.mpr ⟨hx,hnot⟩,hp⟩
  have lower (S : Finset X) (hS : siteNerve U (S : Set X) = K) :
      missing.card ≤ (S \ A).card :=
    (Finset.card_le_card (covers S hS)).trans Finset.card_image_le
  obtain ⟨S0,hAS,hSB,hSK⟩ := hex
  have hs : (↑(S0 \ A) : Set X).SurjOn p (↑missing : Set (Finset ι)) := by
    intro T hT
    obtain ⟨x,hx,hp⟩ := Finset.mem_image.mp (covers S0 hSK hT)
    exact ⟨x,hx,hp⟩
  obtain ⟨W,hW,hinj,himg⟩ := Finset.exists_subset_injOn_image_eq_of_surjOn _ missing hs
  have hcard : W.card = missing.card := (Finset.card_image_of_injOn hinj).symm.trans (congrArg Finset.card himg)
  have inside : A ∪ W ⊆ S0 := Finset.union_subset hAS (fun _ hw => (Finset.mem_sdiff.mp (hW hw)).1)
  have realize : siteNerve U (↑(A ∪ W) : Set X) = K := by
    apply le_antisymm (((siteNerve_gc U).monotone_l (show (↑(A ∪ W) : Set X) ⊆ S0 from inside)).trans hSK.le)
    intro T hT
    obtain ⟨F,hTF,hm⟩ := K.exists_le_maximal hT
    have hpick : F ∈ (A ∪ W).image p := by
      rw [Finset.image_union]
      by_cases hFA : F ∈ A.image p
      · exact Finset.mem_union_left _ hFA
      · exact Finset.mem_union_right _ (himg.symm ▸ Finset.mem_sdiff.mpr ⟨mem_facets.mpr hm,hFA⟩)
    obtain ⟨x,hx,hp⟩ := Finset.mem_image.mp hpick
    obtain ⟨hn,-⟩ := (mem_siteNerve_iff _ _ T).mp (hSK.symm ▸ hT)
    have hs : chartSupport U x = F := hp
    exact (mem_siteNerve_iff _ _ _).mpr ⟨hn,x,hx,fun i hi =>
      (mem_chartSupport U x i).mp (hs ▸ hTF hi)⟩
  have hsmall : ((A ∪ W) \ A) ⊆ W := by
    intro x hx
    obtain ⟨hu,ha⟩ := Finset.mem_sdiff.mp hx
    exact (Finset.mem_union.mp hu).resolve_left ha
  refine ⟨⟨A ∪ W,Finset.subset_union_left,inside.trans hSB,realize,
    le_antisymm ((Finset.card_le_card hsmall).trans_eq hcard) (lower _ realize)⟩,?_⟩
  rintro k ⟨S,_,_,hS,rfl⟩
  exact lower S hS

end
end AtlasWhitebox.RDT.AttainableDecisionNerve
