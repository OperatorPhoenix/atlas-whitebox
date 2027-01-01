import VerificationKernel.Kernel.Decisions.RequiredState

/-!
# Extracting every minimal sufficient read set on admitted original inputs

Each original returns component readings and an output. A contrary reachable original
contributes the set of components on which it differs from the anchor. Incrementally
extend the current minimal hitting sets only when they miss the new difference, and
discard strict supersets. The input roster may have arbitrary dependencies.
-/

namespace AtlasWhitebox.DecisionContracts.NativeExplanationFrontier
open Finset

variable {I : Type*} [DecidableEq I]

def covers (F : Finset (Finset I)) (S : Finset I) : Prop := ∃ T ∈ F, T ⊆ S

def prune (F : Finset (Finset I)) := F.filter fun T => ∀ U ∈ F, ¬ U ⊂ T

/-- Pruning never removes the last representative below a proposed read set. -/
theorem covers_prune (F : Finset (Finset I)) (S : Finset I) :
    covers (prune F) S ↔ covers F S := by
  constructor
  · rintro ⟨t, ht, hts⟩
    exact ⟨t, (mem_filter.mp ht).1, hts⟩
  · rintro ⟨t, ht, hts⟩
    let L := F.filter fun u => u ⊆ S
    obtain ⟨m, hm, least⟩ := L.exists_min_image Finset.card ⟨t, mem_filter.mpr ⟨ht, hts⟩⟩
    obtain ⟨hmF, hmS⟩ := mem_filter.mp hm
    refine ⟨m, mem_filter.mpr ⟨hmF, ?_⟩, hmS⟩
    intro u hu hus
    have huL : u ∈ L := mem_filter.mpr ⟨hu, (Finset.ssubset_iff_subset_ne.mp hus).1.trans hmS⟩
    exact (not_lt_of_ge (least u huL)) (card_lt_card hus)

def extend (F : Finset (Finset I)) (E : Finset I) : Finset (Finset I) :=
  prune (F.biUnion fun T => if (T ∩ E).Nonempty then {T} else E.image (fun i => insert i T))

theorem covers_extend (F : Finset (Finset I)) (E S : Finset I) :
    covers (extend F E) S ↔ covers F S ∧ (S ∩ E).Nonempty := by
  rw [extend, covers_prune]
  constructor
  · rintro ⟨U, hU, hUS⟩
    obtain ⟨T, hT, hu⟩ := mem_biUnion.mp hU
    split_ifs at hu with hit
    · obtain rfl := mem_singleton.mp hu
      obtain ⟨i, hi⟩ := hit
      exact ⟨⟨_, hT, hUS⟩, i, mem_inter.mpr ⟨hUS (mem_inter.mp hi).1, (mem_inter.mp hi).2⟩⟩
    · obtain ⟨i, hi, rfl⟩ := mem_image.mp hu
      exact ⟨⟨T, hT, (insert_subset_iff.mp hUS).2⟩, i, mem_inter.mpr ⟨(insert_subset_iff.mp hUS).1, hi⟩⟩
  · rintro ⟨⟨T, hT, hTS⟩, i, hi⟩
    by_cases hit : (T ∩ E).Nonempty
    · exact ⟨T, mem_biUnion.mpr ⟨T, hT, by simp [hit]⟩, hTS⟩
    · exact ⟨insert i T, mem_biUnion.mpr ⟨T, hT, by
        rw [if_neg hit]; exact mem_image.mpr ⟨i, (mem_inter.mp hi).2, rfl⟩⟩,
        insert_subset_iff.mpr ⟨(mem_inter.mp hi).1, hTS⟩⟩

private def irredundant (F : Finset (Finset I)) : Prop :=
  ∀ S ∈ F, ∀ T ∈ F, ¬ T ⊂ S

private theorem prune_irredundant (F : Finset (Finset I)) : irredundant (prune F) :=
  fun _ hs _ ht => (mem_filter.mp hs).2 _ (mem_filter.mp ht).1

private theorem fold_covers (es : List (Finset I)) (F : Finset (Finset I)) (S : Finset I) :
    covers (es.foldl extend F) S ↔ covers F S ∧ ∀ E ∈ es, (S ∩ E).Nonempty := by
  induction es generalizing F with
  | nil => simp
  | cons e es ih => simp only [List.foldl_cons, ih, covers_extend, List.forall_mem_cons, and_assoc]

private theorem fold_irredundant (es : List (Finset I)) (F : Finset (Finset I))
    (hf : irredundant F) : irredundant (es.foldl extend F) := by
  induction es generalizing F with
  | nil => exact hf
  | cons e es ih => exact ih _ (prune_irredundant _)

private theorem mem_iff_minimal_covered (F : Finset (Finset I)) (hf : irredundant F)
    (S : Finset I) : S ∈ F ↔ covers F S ∧ ∀ U : Finset I, U ⊂ S → ¬ covers F U := by
  constructor
  · intro hs
    refine ⟨⟨S, hs, Subset.rfl⟩, ?_⟩
    rintro U hus ⟨T, ht, htu⟩
    apply hf S hs T ht
    exact lt_of_le_of_lt htu hus
  · rintro ⟨⟨T, ht, hts⟩, hm⟩
    by_contra hs
    have hne : T ≠ S := fun h => hs (h ▸ ht)
    exact hm T (Finset.ssubset_iff_subset_ne.mpr ⟨hts, hne⟩) ⟨T, ht, Subset.rfl⟩

variable {X V O : Type*} [Fintype I] [DecidableEq V] [DecidableEq O]

def difference (read : X → I → V) (x y : X) := univ.filter fun i => read y i ≠ read x i

def adverse (D : Finset X) (read : X → I → V) (out : X → O) (x : X) :=
  (D.filter fun y => out y ≠ out x).image (difference read x)

def Sufficient (D : Finset X) (read : X → I → V) (out : X → O) (x : X) (S : Finset I) :=
  ∀ y ∈ D, (∀ i ∈ S, read y i = read x i) → out y = out x

theorem sufficient_iff_hits (D : Finset X) (read : X → I → V) (out : X → O) (x : X) (S : Finset I) :
    Sufficient D read out x S ↔ ∀ E ∈ adverse D read out x, (S ∩ E).Nonempty := by
  classical
  constructor
  · intro hs E he
    obtain ⟨y, hy, rfl⟩ := mem_image.mp he
    obtain ⟨hyD, hyOut⟩ := mem_filter.mp hy
    by_contra nohit
    apply hyOut (hs y hyD ?_)
    intro i hi
    by_contra h
    exact nohit ⟨i, mem_inter.mpr ⟨hi, mem_filter.mpr ⟨mem_univ _, h⟩⟩⟩
  · intro h y hy same
    by_contra different
    obtain ⟨i, hi⟩ := h _ (mem_image.mpr ⟨y, mem_filter.mpr ⟨hy, different⟩, rfl⟩)
    exact (mem_filter.mp (mem_inter.mp hi).2).2 (same i (mem_inter.mp hi).1)

/-- The complete antichain of explanations for the anchor and declared original input roster. -/
noncomputable def extract (D : Finset X) (read : X → I → V) (out : X → O) (x : X) : Finset (Finset I) :=
  (adverse D read out x).toList.foldl extend {∅}

theorem all_minimal_native_cuts (D : Finset X) (read : X → I → V) (out : X → O) (x : X) (S : Finset I) :
    S ∈ extract D read out x ↔ Sufficient D read out x S ∧
      ∀ U : Finset I, U ⊂ S → ∃ y ∈ D, (∀ i ∈ U, read y i = read x i) ∧ out y ≠ out x := by
  classical
  let es := (adverse D read out x).toList
  have anti : irredundant (extract D read out x) :=
    fold_irredundant es _ (by simp [irredundant])
  have cover (T : Finset I) : covers (extract D read out x) T ↔ Sufficient D read out x T := by
    rw [extract, fold_covers, sufficient_iff_hits]
    simp [covers]
  rw [mem_iff_minimal_covered _ anti, cover]
  simp only [cover, Sufficient, not_forall, exists_prop]

/-- A failed current frontier yields a genuinely new globally minimal attainable
difference. Every successful refinement therefore spends a distinct such support. -/
theorem frontier_refine_or_finished (D : Finset X) (read : X → I → V) (out : X → O) (x : X)
    (seen F : Finset (Finset I)) (_hseen : seen ⊆ prune (adverse D read out x))
    (hcover : ∀ S : Finset I, (∀ E ∈ seen, (S ∩ E).Nonempty) ↔ covers F S) :
    (∀ T ∈ F, Sufficient D read out x T) ∨
      ∃ E ∈ prune (adverse D read out x), E ∉ seen ∧ ∃ T ∈ F, Disjoint T E := by
  classical
  by_cases good : ∀ T ∈ F, Sufficient D read out x T
  · exact Or.inl good
  right
  push Not at good
  obtain ⟨T, ht, failed⟩ := good
  rw [sufficient_iff_hits] at failed
  push Not at failed
  obtain ⟨E, he, hmiss⟩ := failed
  obtain ⟨M, hm, hME⟩ := (covers_prune _ E).mpr ⟨E, he, Subset.rfl⟩
  have misses : Disjoint T M := by
    apply disjoint_left.mpr
    intro i hi him
    have inter : (T ∩ E).Nonempty := ⟨i, mem_inter.mpr ⟨hi, hME him⟩⟩
    simp [hmiss] at inter
  refine ⟨M, hm, ?_, T, ht, misses⟩
  intro known
  obtain ⟨i, hi⟩ := (hcover T).mpr ⟨T, ht, Subset.rfl⟩ M known
  exact disjoint_left.mp misses (mem_inter.mp hi).1 (mem_inter.mp hi).2

/-- Once every candidate passes on all originals, even a partially generated antichain
contains every minimal explanation. Each strict deletion fails on an actual original. -/
theorem certified_early_stop (D : Finset X) (read : X → I → V) (out : X → O) (x : X)
    (seen F : Finset (Finset I)) (hseen : seen ⊆ adverse D read out x)
    (hcover : ∀ S : Finset I, (∀ E ∈ seen, (S ∩ E).Nonempty) ↔ covers F S)
    (hanti : ∀ S ∈ F, ∀ T ∈ F, ¬ T ⊂ S)
    (hcheck : ∀ T ∈ F, Sufficient D read out x T) (S : Finset I) :
    S ∈ F ↔ Sufficient D read out x S ∧
      ∀ U : Finset I, U ⊂ S → ∃ y ∈ D, (∀ i ∈ U, read y i = read x i) ∧ out y ≠ out x := by
  classical
  have cover (U : Finset I) : covers F U ↔ Sufficient D read out x U := by
    constructor
    · rintro ⟨T, ht, hTU⟩ y hy same
      exact hcheck T ht y hy (fun i hi => same i (hTU hi))
    · intro hs
      exact (hcover U).mp (fun E he => (sufficient_iff_hits D read out x U).mp hs E (hseen he))
  rw [mem_iff_minimal_covered F hanti, cover]
  simp only [cover, Sufficient, not_forall, exists_prop]

/-- The incremental update implements the hypotheses of the stopping test for any
sequence of genuine contrary originals, including repeats and a proper subfamily. -/
theorem verified_partial_fold_eq_extract (D : Finset X) (read : X → I → V) (out : X → O)
    (x : X) (es : List (Finset I)) (hseen : ∀ E ∈ es, E ∈ adverse D read out x)
    (hcheck : ∀ T ∈ es.foldl extend {∅}, Sufficient D read out x T) :
    es.foldl extend {∅} = extract D read out x := by
  classical
  have hc (S : Finset I) : (∀ E ∈ es.toFinset, (S ∩ E).Nonempty) ↔
      covers (es.foldl extend {∅}) S := by
    rw [fold_covers]
    simp [covers]
  ext S
  exact (certified_early_stop D read out x es.toFinset _ (fun E he => hseen E (by simpa using he))
    hc (fold_irredundant es _ (by simp [irredundant])) hcheck S).trans
    (all_minimal_native_cuts D read out x S).symm

end AtlasWhitebox.DecisionContracts.NativeExplanationFrontier

#print axioms AtlasWhitebox.DecisionContracts.NativeExplanationFrontier.all_minimal_native_cuts
#print axioms AtlasWhitebox.DecisionContracts.NativeExplanationFrontier.frontier_refine_or_finished
#print axioms AtlasWhitebox.DecisionContracts.NativeExplanationFrontier.certified_early_stop
#print axioms AtlasWhitebox.DecisionContracts.NativeExplanationFrontier.verified_partial_fold_eq_extract
