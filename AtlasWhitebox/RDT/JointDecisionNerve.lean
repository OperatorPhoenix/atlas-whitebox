import AtlasWhitebox.RDT.AttainableDecisionNerve
import Mathlib.Combinatorics.Hall.Finite

/-!
# Hall's criterion for simultaneous decision nerves

Each desired class facet needs one input with exactly its chart support.
That input also needs to be eligible for the class. An input has only one
winning class, so the representatives for different labeled facets must be
distinct. The finite Hall inequalities, together with the requirement that
every input admits a label producing only allowed faces, exactly characterize
joint realization. For independent rectangular score uncertainty the theorem
constructs scores with a strict winner at every input.

Hall's theorem is Mathlib's distinct representatives theorem, due to P. Hall
(1935). The proof below identifies the representative family from the
actual simplicial nerves and justifies the passage to score tables.
-/

namespace AtlasWhitebox.RDT.JointDecisionNerve

open AtlasWhitebox.RDT.AttainableDecisionNerve
open AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus

variable {X C I : Type*} [Fintype X] [Fintype C] [Fintype I]
  [DecidableEq X] [DecidableEq C] [DecidableEq I]

/-- A required face with its class label. -/
abbrev Obligation (F : C → Finset (Finset I)) :=
  {o : C × Finset I // o.2 ∈ F o.1}

/-- Sites that could act as the unique witness for a particular label and face. -/
def neighboringSites (L : X → Finset C) (p : X → Finset I)
    {F : C → Finset (Finset I)} (o : Obligation F) : Finset X :=
  Finset.univ.filter fun x => o.1.1 ∈ L x ∧ p x = o.1.2

/-- Label requirements have a common assignment precisely under the finite Hall inequalities. -/
theorem labeled_facets_hall (L : X → Finset C) (p : X → Finset I) (F : C → Finset (Finset I)) :
    (∃ a : X → C, (∀ x, a x ∈ L x) ∧ ∀ c T, T ∈ F c → ∃ x, a x = c ∧ p x = T) ↔
      (∀ x, (L x).Nonempty) ∧ ∀ Q : Finset (Obligation F),
        Q.card ≤ (Q.biUnion (neighboringSites L p)).card := by
  classical
  let N := neighboringSites L p (F := F)
  have memN (o : Obligation F) (x : X) : x ∈ N o ↔ o.1.1 ∈ L x ∧ p x = o.1.2 := by
    simp [N,neighboringSites]
  constructor
  · rintro ⟨a,ha,hF⟩
    have existsSite (o : Obligation F) : ∃ x, a x = o.1.1 ∧ p x = o.1.2 :=
      hF o.1.1 o.1.2 o.2
    choose r hr using existsSite
    refine ⟨fun x => ⟨a x,ha x⟩, (Finset.all_card_le_biUnion_card_iff_existsInjective' N).mpr
      ⟨r,?_,?_⟩⟩
    · intro i j he
      apply Subtype.ext
      apply Prod.ext
      · exact (hr i).1.symm.trans ((congrArg a he).trans (hr j).1)
      · exact (hr i).2.symm.trans ((congrArg p he).trans (hr j).2)
    · intro i
      exact (memN i _).mpr ⟨(hr i).1 ▸ ha _,(hr i).2⟩
  · rintro ⟨hlegal,hall⟩
    obtain ⟨r,hinj,hr⟩ := (Finset.all_card_le_biUnion_card_iff_existsInjective' N).mp hall
    let a : X → C := fun x => if h : ∃ o, r o = x then h.choose.1.1 else (hlegal x).choose
    have matched (o : Obligation F) : a (r o) = o.1.1 := by
      have he : ∃ i, r i = r o := ⟨o,rfl⟩
      simp only [a,dif_pos he]
      exact congrArg (fun t : Obligation F => t.1.1) (hinj he.choose_spec)
    refine ⟨a,?_,?_⟩
    · intro x
      by_cases he : ∃ o, r o = x
      · obtain ⟨o,rfl⟩ := he
        rw [matched]
        exact ((memN o _).mp (hr o)).1
      · simpa only [a,dif_neg he] using (hlegal x).choose_spec
    · intro c T hT
      let o : Obligation F := ⟨(c,T),hT⟩
      exact ⟨r o, matched o, ((memN o _).mp (hr o)).2⟩

/-- A class is legal at a site only if every face witnessed there is allowed. -/
noncomputable def safeLabels (L : X → Finset C) (U : I → Set X)
    (K : C → Finset (Finset I)) (x : X) : Finset C := by
  classical
  exact (L x).filter fun c => x ∈ compatibleSites U (K c)

omit [Fintype X] [DecidableEq X] in
private theorem single_class_facets (U : I → Set X) (S : Set X) (K : Finset (Finset I))
    (hK : IsSimplicialComplex K) :
    siteNerve U S = K ↔ S ⊆ compatibleSites U K ∧
      ∀ T ∈ facets K, ∃ x ∈ S, chartSupport U x = T := by
  have h := realizable_facets_iff U (A:=S) (B:=S) (le_rfl) K hK
  rw [← (siteNerve_gc U) S K]
  constructor
  · intro hEq
    exact h.mp ⟨S,le_rfl,le_rfl,hEq⟩
  · intro hh
    obtain ⟨S',h₁,h₂,he⟩ := h.mpr hh
    exact (Set.Subset.antisymm h₁ h₂) ▸ he

/-- Full criterion for all target complexes using the actual chart-restricted nerves. -/
theorem joint_nerve_hall (L : X → Finset C) (U : I → Set X)
    (K : C → Finset (Finset I)) (hK : ∀ c, IsSimplicialComplex (K c)) :
    (∃ a : X → C, (∀ x, a x ∈ L x) ∧
      ∀ c, siteNerve U {x | a x = c} = K c) ↔
      (∀ x, (safeLabels L U K x).Nonempty) ∧
        ∀ Q : Finset (Obligation (fun c => facets (K c))),
          Q.card ≤ (Q.biUnion (neighboringSites (safeLabels L U K) (chartSupport U))).card := by
  classical
  rw [← labeled_facets_hall]
  constructor
  · rintro ⟨a,ha,hn⟩
    have hc c := (single_class_facets U {x | a x = c} (K c) (hK c)).mp (hn c)
    refine ⟨a,fun x => Finset.mem_filter.mpr ⟨ha x,(hc (a x)).1 rfl⟩,?_⟩
    exact fun c T ht => (hc c).2 T ht
  · rintro ⟨a,ha,hf⟩
    have hh (x : X) : a x ∈ L x ∧ x ∈ compatibleSites U (K (a x)) :=
      Finset.mem_filter.mp (ha x)
    refine ⟨a,fun x => (hh x).1, fun c => (single_class_facets U _ _ (hK c)).mpr ⟨?_, hf c⟩⟩
    intro x hx
    change a x = c at hx
    exact hx ▸ (hh x).2

/-- Classes for which the upper target endpoint strictly beats all lower rivals. -/
noncomputable def possibleLabels {n : ℕ} (lo hi : X → Fin n → ℝ) (x : X) : Finset (Fin n) := by
  classical
  exact Finset.univ.filter fun c => x ∈ dominates hi lo c

omit [Fintype X] [DecidableEq X] in
private theorem unique_winner {n : ℕ} {f : X → Fin n → ℝ} {x : X} {c d : Fin n}
    (hc : x ∈ winners f c) (hd : x ∈ winners f d) : c = d := by
  by_contra hn
  exact (lt_asymm (hd c hn)) (hc d (Ne.symm hn))

/-- Exact synthesis of a score table in which every site has a strict unique
winner and all class nerves are realized simultaneously. -/
theorem score_joint_nerve_hall {n : ℕ} (lo hi : X → Fin n → ℝ) (hbox : ∀ x c, lo x c ≤ hi x c)
    (U : I → Set X) (K : Fin n → Finset (Finset I)) (hK : ∀ c, IsSimplicialComplex (K c)) :
    (∃ f : X → Fin n → ℝ, (∀ x j, lo x j ≤ f x j ∧ f x j ≤ hi x j) ∧
      (∀ x, ∃ c, x ∈ winners f c) ∧ ∀ c, siteNerve U (winners f c) = K c) ↔
      (∀ x, (safeLabels (possibleLabels lo hi) U K x).Nonempty) ∧
        ∀ Q : Finset (Obligation (fun c => facets (K c))), Q.card ≤
          (Q.biUnion (neighboringSites (safeLabels (possibleLabels lo hi) U K) (chartSupport U))).card := by
  classical
  rw [← joint_nerve_hall _ _ _ hK]
  constructor
  · rintro ⟨f,hf,hwin,hnerve⟩
    choose a ha using hwin
    refine ⟨a,?_,?_⟩
    · intro x
      apply Finset.mem_filter.mpr
      exact ⟨Finset.mem_univ _,fun j hj => ((hf _ _).1.trans_lt (ha x j hj)).trans_le (hf _ _).2⟩
    · intro c
      have he : {x | a x = c} = winners f c := by
        ext x
        exact ⟨fun hx => (show a x = c from hx) ▸ ha x,fun hx => unique_winner (ha x) hx⟩
      exact he ▸ hnerve c
  · rintro ⟨a,ha,hn⟩
    let f := fun x j => if j = a x then hi x j else lo x j
    have hw (x : X) : x ∈ winners f (a x) := by
      have hp : x ∈ dominates hi lo (a x) := (Finset.mem_filter.mp (ha x)).2
      intro j hj
      simpa [f,hj] using hp j hj
    refine ⟨f,fun x j => ?_,fun x => ⟨_,hw x⟩,fun c => ?_⟩
    · dsimp [f]
      split_ifs <;> exact ⟨by first | apply le_rfl | apply hbox,by first | apply le_rfl | apply hbox⟩
    · have he : winners f c = {x | a x = c} := by
        ext x
        exact ⟨fun hx => unique_winner (hw x) hx, fun hx => (show a x = c from hx) ▸ hw x⟩
      exact he ▸ hn c

end AtlasWhitebox.RDT.JointDecisionNerve
