import Mathlib
import AtlasWhitebox.RDT.CertifiedCoverNerve
import AtlasWhitebox.RDT.DecisionTopologyNerve

/-!
# Exact Leray `π₀ / H₀` Bijection and `CertifiedCoverNerve` Bridge

Establishes zero-Lebesgue-number `IsClopen` completeness for finite closed covers and arbitrary
open covers (`closed_cover_completeness`, `open_cover_completeness`), the canonical 1-to-1
`π₀` bijection `cover_components_equiv_pathComponents` specialized to closed and open metric balls,
and the exact `CertifiedCoverNerve` × `DecisionTopologyNerve` equivalence
(`certified_ballCover_coverWalk_iff_joinedIn`, `certified_cover_decisionCell_pi0_equiv`,
`certified_cover_decisionCell_isPathConnected_iff`).
-/

namespace AtlasWhitebox.RDT.ConvexCoverNerveCompleteness

set_option autoImplicit false

open scoped BigOperators
open Finset Metric
open AtlasWhitebox.RDT.CertifiedCoverNerve
open AtlasWhitebox.RDT.DecisionTopologyNerve

section LerayPi0Bijection

/-- Overlap-graph adjacency on a family of sets `B : I → Set X`: `i ~ j` iff `B i ∩ B j ≠ ∅`. -/
def CoverAdj {X I : Type*} (B : I → Set X) (i j : I) : Prop :=
  (B i ∩ B j).Nonempty

/-- Connected-component equivalence relation of the cover overlap graph. -/
def CoverRel {X I : Type*} (B : I → Set X) : I → I → Prop :=
  Relation.ReflTransGen (CoverAdj B)

/-- Total union covered by the family `B : I → Set X`. -/
def coverUnion {X I : Type*} (B : I → Set X) : Set X :=
  ⋃ i : I, B i

/-- Path-connectedness equivalence relation on the subtype `{x : X // x ∈ U}`. -/
def PathRel {X : Type*} [TopologicalSpace X] (U : Set X)
    (p q : {x : X // x ∈ U}) : Prop :=
  JoinedIn U p.1 q.1

theorem coverAdj_symm {X I : Type*} {B : I → Set X} {i j : I}
    (h : CoverAdj B i j) : CoverAdj B j i := by
  unfold CoverAdj at h ⊢; rwa [Set.inter_comm]

theorem coverRel_symm {X I : Type*} {B : I → Set X} {i j : I}
    (h : CoverRel B i j) : CoverRel B j i := by
  induction h with
  | refl => exact Relation.ReflTransGen.refl
  | tail _ hab ih => exact Relation.ReflTransGen.head (coverAdj_symm hab) ih

theorem coverRel_equivalence {X I : Type*} (B : I → Set X) :
    Equivalence (CoverRel B) :=
  ⟨fun _ => Relation.ReflTransGen.refl, fun h => coverRel_symm h, fun h1 h2 => h1.trans h2⟩

theorem pathRel_equivalence {X : Type*} [TopologicalSpace X] (U : Set X) :
    Equivalence (PathRel U) :=
  ⟨fun p => JoinedIn.refl p.2, fun h => h.symm, fun h1 h2 => h1.trans h2⟩

/-- **Soundness (`CoverRel → JoinedIn`):**
For any family `B : I → Set X` of path-connected sets, any overlap-graph walk `CoverRel B i j`
certifies a continuous path `JoinedIn (coverUnion B) x y` between any `x ∈ B i` and `y ∈ B j`. -/
theorem coverRel_sound_joinedIn {X I : Type*} [TopologicalSpace X]
    {B : I → Set X} (hpc : ∀ k : I, IsPathConnected (B k))
    {i j : I} (hrel : CoverRel B i j) :
    ∀ {x y : X}, x ∈ B i → y ∈ B j → JoinedIn (coverUnion B) x y := by
  induction hrel with
  | refl => intro x y hx hy; exact ((hpc i).joinedIn x hx y hy).mono (Set.subset_iUnion B i)
  | @tail b c _ hab ih =>
    intro x y hx hy; rcases hab with ⟨p, hpb, hpc'⟩
    exact (ih hx hpb).trans (((hpc c).joinedIn p hpc' y hy).mono (Set.subset_iUnion B c))

/-- Shared `IsClopen` pullback core powering both closed-cover and open-cover completeness. -/
private lemma cover_completeness_core {X I : Type*} [TopologicalSpace X]
    (B : I → Set X) {i j : I} {x y : X} (hx : x ∈ B i) (hy : y ∈ B j)
    (hjoin : JoinedIn (coverUnion B) x y)
    (hsep : let C : Set I := {k : I | CoverRel B i k}
      (IsClosed (⋃ k ∈ C, B k) ∧ IsClosed (⋃ k ∈ Cᶜ, B k)) ∨
      (IsOpen (⋃ k ∈ C, B k) ∧ IsOpen (⋃ k ∈ Cᶜ, B k))) :
    CoverRel B i j := by
  rcases hjoin with ⟨γ, hγ⟩
  let C : Set I := {k : I | CoverRel B i k}
  let U_C : Set X := ⋃ k ∈ C, B k
  let U_rest : Set X := ⋃ k ∈ Cᶜ, B k
  have hdisj : Disjoint U_C U_rest := Set.disjoint_left.mpr fun z hzC hzR => by
    simp only [U_C, U_rest, Set.mem_iUnion, exists_prop] at hzC hzR
    rcases hzC with ⟨k₁, hk₁, hzk₁⟩; rcases hzR with ⟨k₂, hk₂, hzk₂⟩
    exact hk₂ (Relation.ReflTransGen.tail hk₁ ⟨z, hzk₁, hzk₂⟩)
  let A : Set unitInterval := γ ⁻¹' U_C
  let A' : Set unitInterval := γ ⁻¹' U_rest
  have hA_compl : Aᶜ = A' := by
    ext t; simp only [Set.mem_compl_iff, Set.mem_preimage, A, A']
    refine ⟨fun hnot => ?_, fun hrest hC => Set.disjoint_left.mp hdisj hC hrest⟩
    rcases Set.mem_iUnion.mp (hγ t) with ⟨k, hkt⟩
    by_cases hk : k ∈ C
    · exact absurd (Set.mem_biUnion hk hkt) hnot
    · exact Set.mem_biUnion hk hkt
  have hA_eq : A = A'ᶜ := by rw [← hA_compl, compl_compl]
  have hA_clopen : IsClopen A := by
    rcases hsep with ⟨hc1, hc2⟩ | ⟨ho1, ho2⟩
    · exact ⟨hc1.preimage γ.continuous, hA_eq ▸ (hc2.preimage γ.continuous).isOpen_compl⟩
    · exact ⟨hA_eq ▸ (ho2.preimage γ.continuous).isClosed_compl, ho1.preimage γ.continuous⟩
  have h0_mem : (0 : unitInterval) ∈ A := by
    show γ 0 ∈ U_C; rw [γ.source]
    exact Set.mem_biUnion (Relation.ReflTransGen.refl : CoverRel B i i) hx
  have h1_mem : (1 : unitInterval) ∈ A := by rw [hA_clopen.eq_univ ⟨0, h0_mem⟩]; trivial
  have hy_mem : y ∈ U_C := by have h1' : γ 1 ∈ U_C := h1_mem; rwa [γ.target] at h1'
  simp only [U_C, Set.mem_iUnion, exists_prop] at hy_mem
  rcases hy_mem with ⟨k, hkC, hyk⟩
  exact Relation.ReflTransGen.tail hkC ⟨y, hyk, hy⟩

/-- **Leray `π₀` Completeness for Finite Closed Covers (Zero-Lebesgue-Number `IsClopen` Proof):**
For any finite family `B : I → Set X` of closed sets, if `x ∈ B i` and `y ∈ B j` are joined by a
continuous path inside `⋃ k, B k`, then `CoverRel B i j` holds. -/
theorem closed_cover_completeness {X I : Type*} [TopologicalSpace X] [Fintype I]
    (B : I → Set X) (hclosed : ∀ k : I, IsClosed (B k))
    {i j : I} {x y : X} (hx : x ∈ B i) (hy : y ∈ B j)
    (hjoin : JoinedIn (coverUnion B) x y) :
    CoverRel B i j :=
  cover_completeness_core B hx hy hjoin (Or.inl
    ⟨(Set.toFinite _).isClosed_biUnion fun k _ => hclosed k,
     (Set.toFinite _).isClosed_biUnion fun k _ => hclosed k⟩)

/-- **Leray `π₀` Completeness for Arbitrary Open Covers:**
For any family `B : I → Set X` of open sets, if `x ∈ B i` and `y ∈ B j` are joined by a continuous
path inside `⋃ k, B k`, then `CoverRel B i j` holds. -/
theorem open_cover_completeness {X I : Type*} [TopologicalSpace X]
    (B : I → Set X) (hopen : ∀ k : I, IsOpen (B k))
    {i j : I} {x y : X} (hx : x ∈ B i) (hy : y ∈ B j)
    (hjoin : JoinedIn (coverUnion B) x y) :
    CoverRel B i j :=
  cover_completeness_core B hx hy hjoin (Or.inr
    ⟨isOpen_biUnion fun k _ => hopen k, isOpen_biUnion fun k _ => hopen k⟩)

/-- Exact `iff` between `JoinedIn (⋃ B)` and `CoverRel B` for finite closed path-connected covers. -/
theorem closed_cover_joinedIn_iff_coverRel {X I : Type*} [TopologicalSpace X] [Fintype I]
    (B : I → Set X) (hclosed : ∀ k : I, IsClosed (B k)) (hpc : ∀ k : I, IsPathConnected (B k))
    {i j : I} {x y : X} (hx : x ∈ B i) (hy : y ∈ B j) :
    JoinedIn (coverUnion B) x y ↔ CoverRel B i j :=
  ⟨closed_cover_completeness B hclosed hx hy, fun h => coverRel_sound_joinedIn hpc h hx hy⟩

/-- Exact `iff` between `JoinedIn (⋃ B)` and `CoverRel B` for arbitrary open path-connected covers. -/
theorem open_cover_joinedIn_iff_coverRel {X I : Type*} [TopologicalSpace X]
    (B : I → Set X) (hopen : ∀ k : I, IsOpen (B k)) (hpc : ∀ k : I, IsPathConnected (B k))
    {i j : I} {x y : X} (hx : x ∈ B i) (hy : y ∈ B j) :
    JoinedIn (coverUnion B) x y ↔ CoverRel B i j :=
  ⟨open_cover_completeness B hopen hx hy, fun h => coverRel_sound_joinedIn hpc h hx hy⟩

/-- **Exact Leray `π₀ / H₀` Bijection (`Quot (CoverRel B) ≃ Quot (PathRel (⋃ B))`):**
Constructs the canonical explicit 1-to-1 `Equiv` between connected components of the overlap graph
and continuous path components of `⋃ i, B i`. -/
noncomputable def cover_components_equiv_pathComponents {X I : Type*} [TopologicalSpace X]
    (B : I → Set X)
    (hne : ∀ i : I, (B i).Nonempty)
    (hpc : ∀ i : I, IsPathConnected (B i))
    (hcomp : ∀ {i j : I} {x y : X}, x ∈ B i → y ∈ B j →
      JoinedIn (coverUnion B) x y → CoverRel B i j) :
    Quot (CoverRel B) ≃ Quot (PathRel (coverUnion B)) where
  toFun := Quot.lift
    (fun i => Quot.mk (PathRel (coverUnion B))
      ⟨(hne i).choose, Set.mem_iUnion.mpr ⟨i, (hne i).choose_spec⟩⟩)
    (fun i j hij => Quot.sound
      (coverRel_sound_joinedIn hpc hij (hne i).choose_spec (hne j).choose_spec))
  invFun := Quot.lift
    (fun p => Quot.mk (CoverRel B) (Set.mem_iUnion.mp p.2).choose)
    (fun p q hpq => Quot.sound (hcomp (Set.mem_iUnion.mp p.2).choose_spec
      (Set.mem_iUnion.mp q.2).choose_spec hpq))
  left_inv := fun q => Quot.inductionOn q fun i =>
    Quot.sound (Relation.ReflTransGen.single ⟨(hne i).choose,
      (Set.mem_iUnion.mp (Set.mem_iUnion.mpr ⟨i, (hne i).choose_spec⟩)).choose_spec,
      (hne i).choose_spec⟩)
  right_inv := fun q => Quot.inductionOn q fun p =>
    let i := (Set.mem_iUnion.mp p.2).choose
    Quot.sound (((hpc i).joinedIn (hne i).choose (hne i).choose_spec p.1
      (Set.mem_iUnion.mp p.2).choose_spec).mono (Set.subset_iUnion B i))

/-- **Leray `π₀` Bijection for Finite Closed Path-Connected Covers.** -/
noncomputable def closed_cover_components_equiv_pathComponents {X I : Type*} [TopologicalSpace X]
    [Fintype I] (B : I → Set X)
    (hne : ∀ i : I, (B i).Nonempty)
    (hclosed : ∀ i : I, IsClosed (B i))
    (hpc : ∀ i : I, IsPathConnected (B i)) :
    Quot (CoverRel B) ≃ Quot (PathRel (coverUnion B)) :=
  cover_components_equiv_pathComponents B hne hpc
    (fun hx hy hj => closed_cover_completeness B hclosed hx hy hj)

/-- **Leray `π₀` Bijection for Arbitrary Open Path-Connected Covers.** -/
noncomputable def open_cover_components_equiv_pathComponents {X I : Type*} [TopologicalSpace X]
    (B : I → Set X)
    (hne : ∀ i : I, (B i).Nonempty)
    (hopen : ∀ i : I, IsOpen (B i))
    (hpc : ∀ i : I, IsPathConnected (B i)) :
    Quot (CoverRel B) ≃ Quot (PathRel (coverUnion B)) :=
  cover_components_equiv_pathComponents B hne hpc
    (fun hx hy hj => open_cover_completeness B hopen hx hy hj)

/-- **Exact Leray `π₀` Bijection for Finite Closed-Ball Covers in Any Real Normed Space `E`.** -/
noncomputable def closedBall_cover_components_equiv_pathComponents
    {E I : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [Fintype I]
    (c : I → E) (r : I → ℝ) (hr : ∀ i : I, 0 ≤ r i) :
    Quot (CoverRel (fun i => Metric.closedBall (c i) (r i))) ≃
      Quot (PathRel (coverUnion (fun i => Metric.closedBall (c i) (r i)))) :=
  closed_cover_components_equiv_pathComponents (fun i => Metric.closedBall (c i) (r i))
    (fun i => ⟨c i, Metric.mem_closedBall_self (hr i)⟩) (fun _ => Metric.isClosed_closedBall)
    (fun i => (convex_closedBall (c i) (r i)).isPathConnected ⟨c i, Metric.mem_closedBall_self (hr i)⟩)

/-- **Exact Leray `π₀` Bijection for Arbitrary Open-Ball Covers in Any Real Normed Space `E`.** -/
noncomputable def openBall_cover_components_equiv_pathComponents
    {E I : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (c : I → E) (r : I → ℝ) (hr : ∀ i : I, 0 < r i) :
    Quot (CoverRel (fun i => Metric.ball (c i) (r i))) ≃
      Quot (PathRel (coverUnion (fun i => Metric.ball (c i) (r i)))) :=
  open_cover_components_equiv_pathComponents (fun i => Metric.ball (c i) (r i))
    (fun i => ⟨c i, Metric.mem_ball_self (hr i)⟩) (fun _ => Metric.isOpen_ball)
    (fun i => (convex_ball (c i) (r i)).isPathConnected ⟨c i, Metric.mem_ball_self (hr i)⟩)

private lemma certified_label_union_eq
    {E Y I : Type*} [NormedAddCommGroup E] [DecidableEq Y]
    {D : E → Y} {K : Set E} {S : Finset I} {C : BallCover E Y I} (y : Y)
    (hcert : IsCertifiedCover D K S C)
    (hsub : ∀ k ∈ S, Metric.closedBall (C.center k) (C.radius k) ⊆ K) :
    coverUnion (fun k : {k : I // k ∈ S.filter (fun m => C.label m = y)} =>
      Metric.closedBall (C.center k.1) (C.radius k.1)) = DecisionCell D y ∩ K := by
  ext z
  simp only [coverUnion, Set.mem_iUnion, Set.mem_inter_iff, DecisionCell, Set.mem_setOf_eq]
  constructor
  · rintro ⟨⟨k, hk⟩, hzk⟩
    rw [Finset.mem_filter] at hk
    exact ⟨(hcert.2 k hk.1 hzk).trans hk.2, hsub k hk.1 hzk⟩
  · rintro ⟨hDz, hzK⟩
    rcases zero_missed_island_of_finite_cover hcert z hzK with ⟨k, hkS, hzk, hDk⟩
    exact ⟨⟨k, Finset.mem_filter.mpr ⟨hkS, hDk.symm.trans hDz⟩⟩, hzk⟩

/-- **Exact `CertifiedCoverNerve` × `DecisionTopologyNerve` Completeness (`CoverWalk ↔ JoinedIn`):**
For any finite certified ball cover `IsCertifiedCover D K S C` whose balls lie in `K`, two points
`x ∈ B_i`, `y ∈ B_j` (`i, j ∈ S`) are connected by a finite overlap-graph walk `CoverWalk C S i j`
if and only if `C.label i = C.label j` and they are joined by a continuous path inside
`DecisionCell D (C.label i) ∩ K`. -/
theorem certified_ballCover_coverWalk_iff_joinedIn
    {E Y I : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [DecidableEq Y]
    {D : E → Y} {K : Set E} {S : Finset I} {C : BallCover E Y I}
    (hcert : IsCertifiedCover D K S C)
    (hsub : ∀ k ∈ S, Metric.closedBall (C.center k) (C.radius k) ⊆ K)
    {i j : I} (hi : i ∈ S) (hj : j ∈ S)
    {x y : E} (hx : x ∈ Metric.closedBall (C.center i) (C.radius i))
    (hy : y ∈ Metric.closedBall (C.center j) (C.radius j)) :
    CoverWalk C S i j ↔ JoinedIn (DecisionCell D (C.label i) ∩ K) x y ∧ C.label i = C.label j := by
  let Sy : Finset I := S.filter (fun k => C.label k = C.label i)
  let By : {k : I // k ∈ Sy} → Set E := fun k => Metric.closedBall (C.center k.1) (C.radius k.1)
  have hU_eq : coverUnion By = DecisionCell D (C.label i) ∩ K :=
    certified_label_union_eq (C.label i) hcert hsub
  refine ⟨fun hwalk => ⟨(certified_path_connected_in_cover_union hcert.2 hwalk hx hy).mono ?_,
      coverWalk_label_eq hwalk⟩, fun ⟨hjoin, hlab⟩ => ?_⟩
  · rintro z ⟨hDz, hzU⟩
    simp only [Set.mem_iUnion, exists_prop] at hzU
    rcases hzU with ⟨k, hk, hzk⟩; exact ⟨hDz, hsub k hk hzk⟩
  · rw [← hU_eq] at hjoin
    have hrel : CoverRel By ⟨i, Finset.mem_filter.mpr ⟨hi, rfl⟩⟩
        ⟨j, Finset.mem_filter.mpr ⟨hj, hlab.symm⟩⟩ :=
      closed_cover_completeness By (fun _ => Metric.isClosed_closedBall) hx hy hjoin
    have hlift : ∀ {a b : {k : I // k ∈ Sy}}, CoverRel By a b → CoverWalk C S a.1 b.1 := by
      intro a b h; induction h with
      | refl => exact CoverWalk.refl (Finset.mem_filter.mp a.2).1
      | @tail u v _ huv ih =>
        have hu := Finset.mem_filter.mp u.2; have hv := Finset.mem_filter.mp v.2
        exact coverWalk_trans ih (CoverWalk.step ⟨hu.1, hv.1, hu.2.trans hv.2.symm, huv⟩ (CoverWalk.refl hv.1))
    exact hlift hrel

/-- **Exact `π₀` Bijection Between Certified `y`-Ball Overlap Components and True Path Components
of `DecisionCell D y ∩ K`.** -/
noncomputable def certified_cover_decisionCell_pi0_equiv
    {E Y I : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [DecidableEq Y]
    {D : E → Y} {K : Set E} {S : Finset I} {C : BallCover E Y I} (y : Y)
    (hcert : IsCertifiedCover D K S C)
    (hsub : ∀ k ∈ S, Metric.closedBall (C.center k) (C.radius k) ⊆ K)
    (hr : ∀ k ∈ S, 0 ≤ C.radius k) :
    Quot (fun a b : {k : I // k ∈ S.filter (fun m => C.label m = y)} =>
        CoverWalk C S a.1 b.1) ≃
      Quot (PathRel (DecisionCell D y ∩ K)) := by
  let Sy : Finset I := S.filter (fun m => C.label m = y)
  let By : {k : I // k ∈ Sy} → Set E := fun k => Metric.closedBall (C.center k.1) (C.radius k.1)
  have hU_eq : coverUnion By = DecisionCell D y ∩ K := certified_label_union_eq y hcert hsub
  have hrel_iff : ∀ a b : {k : I // k ∈ Sy}, CoverWalk C S a.1 b.1 ↔ CoverRel By a b := fun a b => by
    have ha := Finset.mem_filter.mp a.2; have hb := Finset.mem_filter.mp b.2
    have hca : C.center a.1 ∈ By a := Metric.mem_closedBall_self (hr a.1 ha.1)
    have hcb : C.center b.1 ∈ By b := Metric.mem_closedBall_self (hr b.1 hb.1)
    have hcw := certified_ballCover_coverWalk_iff_joinedIn hcert hsub ha.1 hb.1 hca hcb
    rw [ha.2, hb.2, ← hU_eq] at hcw
    have hcr := closed_cover_joinedIn_iff_coverRel By (fun _ => Metric.isClosed_closedBall)
      (fun k => (convex_closedBall _ _).isPathConnected
        ⟨C.center k.1, Metric.mem_closedBall_self (hr k.1 (Finset.mem_filter.mp k.2).1)⟩) hca hcb
    exact ⟨fun hw => hcr.mp (hcw.mp hw).1, fun hr' => hcw.mpr ⟨hcr.mpr hr', rfl⟩⟩
  refine Equiv.trans
    { toFun := Quot.lift (Quot.mk (CoverRel By)) (fun _ _ h => Quot.sound ((hrel_iff _ _).mp h))
      invFun := Quot.lift (Quot.mk _) (fun _ _ h => Quot.sound ((hrel_iff _ _).mpr h))
      left_inv := fun q => Quot.inductionOn q fun _ => rfl
      right_inv := fun q => Quot.inductionOn q fun _ => rfl }
    ((closedBall_cover_components_equiv_pathComponents
      (fun k : {k : I // k ∈ Sy} => C.center k.1) (fun k : {k : I // k ∈ Sy} => C.radius k.1)
      (fun k => hr k.1 (Finset.mem_filter.mp k.2).1)).trans (Equiv.cast (by rw [hU_eq])))

/-- **Exact Path-Connectedness `iff` for Certified Ball Covers:**
`DecisionCell D y ∩ K` is path-connected if and only if the certified `y`-ball set `S_y` is
nonempty and every pair of `y`-balls in `S_y` is connected by a finite `CoverWalk C S i j`. -/
theorem certified_cover_decisionCell_isPathConnected_iff
    {E Y I : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [DecidableEq Y]
    {D : E → Y} {K : Set E} {S : Finset I} {C : BallCover E Y I} (y : Y)
    (hcert : IsCertifiedCover D K S C)
    (hsub : ∀ k ∈ S, Metric.closedBall (C.center k) (C.radius k) ⊆ K)
    (hr : ∀ k ∈ S, 0 ≤ C.radius k) :
    IsPathConnected (DecisionCell D y ∩ K) ↔
      (S.filter (fun m => C.label m = y)).Nonempty ∧
        ∀ i ∈ S.filter (fun m => C.label m = y),
          ∀ j ∈ S.filter (fun m => C.label m = y), CoverWalk C S i j := by
  constructor
  · rintro ⟨x₀, hx₀, hjoin⟩
    rcases zero_missed_island_of_finite_cover hcert x₀ hx₀.2 with ⟨i₀, hi₀, _, hlab₀⟩
    refine ⟨⟨i₀, Finset.mem_filter.mpr ⟨hi₀, hlab₀.symm.trans hx₀.1⟩⟩, fun i hi j hj => ?_⟩
    have hi' := Finset.mem_filter.mp hi; have hj' := Finset.mem_filter.mp hj
    have hci := Metric.mem_closedBall_self (x := C.center i) (hr i hi'.1)
    have hcj := Metric.mem_closedBall_self (x := C.center j) (hr j hj'.1)
    have hji : JoinedIn (DecisionCell D (C.label i) ∩ K) (C.center i) (C.center j) := by
      rw [hi'.2]
      exact (hjoin ⟨(hcert.2 i hi'.1 hci).trans hi'.2, hsub i hi'.1 hci⟩).symm.trans
        (hjoin ⟨(hcert.2 j hj'.1 hcj).trans hj'.2, hsub j hj'.1 hcj⟩)
    exact (certified_ballCover_coverWalk_iff_joinedIn hcert hsub hi'.1 hj'.1 hci hcj).mpr
      ⟨hji, hi'.2.trans hj'.2.symm⟩
  · rintro ⟨⟨i₀, hi₀⟩, hall⟩
    have hi₀' := Finset.mem_filter.mp hi₀
    have hc₀ := Metric.mem_closedBall_self (x := C.center i₀) (hr i₀ hi₀'.1)
    refine ⟨C.center i₀, ⟨(hcert.2 i₀ hi₀'.1 hc₀).trans hi₀'.2, hsub i₀ hi₀'.1 hc₀⟩, fun x hx => ?_⟩
    rcases zero_missed_island_of_finite_cover hcert x hx.2 with ⟨j, hjS, hxj, hlabj⟩
    have hj_in := (certified_ballCover_coverWalk_iff_joinedIn hcert hsub hi₀'.1 hjS hc₀ hxj).mp
      (hall i₀ hi₀ j (Finset.mem_filter.mpr ⟨hjS, hlabj.symm.trans hx.1⟩))
    rw [hi₀'.2] at hj_in; exact hj_in.1

end LerayPi0Bijection

end AtlasWhitebox.RDT.ConvexCoverNerveCompleteness
