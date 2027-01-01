import AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus.SimplicialEckmannHodgeBetti
import AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus.MarginPersistenceStability

/-!
# Exact persistent rank of nested decision nerves

Over real coefficients, the image of restriction from outer cocycles modulo
inner coboundaries counts independent classes detected at both endpoints.
An intermediate complex can vary face by face. Its Betti number is bounded
below by this image rank in every degree. The block-rank identity computes
the image rank using only simplex incidences, without a choice of cocycle basis.

The persistent rank invariant is classical; see Mémoli, Wan and Wang,
*Persistent Laplacians*, SIAM J. Math. Data Sci. (2022).
-/

namespace AtlasWhitebox.RDT.PersistentNerveRank

open AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus
open AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall
open Module

noncomputable section

section Algebra

variable {X Y Z W : Type*}
  [AddCommGroup X] [Module ℝ X] [FiniteDimensional ℝ X]
  [AddCommGroup Y] [Module ℝ Y] [FiniteDimensional ℝ Y]
  [AddCommGroup Z] [Module ℝ Z] [FiniteDimensional ℝ Z]
  [AddCommGroup W] [Module ℝ W] [FiniteDimensional ℝ W]

omit [FiniteDimensional ℝ Y] in
private theorem map_rank_nullity (S : Submodule ℝ X) (f : X →ₗ[ℝ] Y) :
    finrank ℝ (S.map f) + finrank ℝ (S ⊓ f.ker : Submodule ℝ X) = finrank ℝ S := by
  have h := (f.domRestrict S).finrank_range_add_finrank_ker
  rw [LinearMap.range_domRestrict] at h
  have hker := Submodule.finrank_map_subtype_eq S (f.domRestrict S).ker
  rw [LinearMap.ker_domRestrict, Submodule.map_comap_subtype] at hker
  rw [LinearMap.ker_domRestrict, ← hker] at h
  exact h

omit [FiniteDimensional ℝ Y] [FiniteDimensional ℝ Z] in
private theorem joint_rank (D : X →ₗ[ℝ] Y) (F : X →ₗ[ℝ] Z) :
    finrank ℝ (D.prod F).range = finrank ℝ D.range + finrank ℝ (D.ker.map F) := by
  have h1 := (D.prod F).finrank_range_add_finrank_ker
  rw [LinearMap.ker_prod] at h1
  have h2 := D.finrank_range_add_finrank_ker
  have h3 := map_rank_nullity D.ker F
  omega

/-- The lower triangular block sends (x,y) to (Dx,Rx+By). -/
def incidenceBlock (D : X →ₗ[ℝ] Y) (R : X →ₗ[ℝ] Z) (B : W →ₗ[ℝ] Z) :
    (X × W) →ₗ[ℝ] Y × Z :=
  (D.comp (LinearMap.fst ℝ X W)).prod
    ((R.comp (LinearMap.fst ℝ X W)) + (B.comp (LinearMap.snd ℝ X W)))

omit [FiniteDimensional ℝ Y] in
/-- Its excess rank is the image of the outer nullspace in the inner quotient. -/
theorem incidenceBlock_rank (D : X →ₗ[ℝ] Y) (R : X →ₗ[ℝ] Z) (B : W →ₗ[ℝ] Z) :
    finrank ℝ (incidenceBlock D R B).range =
      finrank ℝ D.range + finrank ℝ B.range +
        finrank ℝ (D.ker.map (B.range.mkQ.comp R)) := by
  let A := D.comp (LinearMap.fst ℝ X W)
  let F := R.comp (LinearMap.fst ℝ X W) + B.comp (LinearMap.snd ℝ X W)
  have hA : A.range = D.range := by
    ext z
    constructor
    · rintro ⟨p, rfl⟩
      exact ⟨p.1, rfl⟩
    · rintro ⟨x, rfl⟩
      exact ⟨(x, 0), rfl⟩
  have hF : A.ker.map F = D.ker.map R ⊔ B.range := by
    ext z
    constructor
    · rintro ⟨p, hp, rfl⟩
      exact Submodule.mem_sup.mpr ⟨R p.1, ⟨p.1,hp,rfl⟩, B p.2, ⟨p.2,rfl⟩, rfl⟩
    · intro hz
      obtain ⟨_, ⟨x,hx,rfl⟩, _, ⟨y,rfl⟩, rfl⟩ := Submodule.mem_sup.mp hz
      exact ⟨(x,y), hx, rfl⟩
  have hq := map_rank_nullity (D.ker.map R ⊔ B.range) B.range.mkQ
  rw [Submodule.ker_mkQ, inf_eq_right.mpr le_sup_right, Submodule.map_sup,
      ← Submodule.map_comp] at hq
  have hz : B.range.map B.range.mkQ = ⊥ := by
    apply bot_unique
    rintro _ ⟨x,hx,rfl⟩
    exact (Submodule.Quotient.mk_eq_zero B.range).mpr hx
  rw [hz, sup_bot_eq] at hq
  have hj := joint_rank A F
  rw [hA, hF] at hj
  change finrank ℝ (A.prod F).range = _
  omega

end Algebra

section Nerves

variable {ι : Type*} [Fintype ι] [LinearOrder ι]
variable {K M L : Finset (Finset ι)}

/-- Coordinate restriction to the simplices in an inner complex. -/
def restrictCochain (h : K ⊆ L) (q : ℕ) :
    SimplicialCochain L q →ₗ[ℝ] SimplicialCochain K q where
  toFun ω := (EuclideanSpace.equiv _ ℝ).symm fun σ => ω ⟨σ.1, h σ.2.1, σ.2.2⟩
  map_add' _ _ := by ext σ; rfl
  map_smul' _ _ := by ext σ; rfl

private theorem restrict_coboundary (hK : IsSimplicialComplex K) (hL : IsSimplicialComplex L)
    (h : K ⊆ L) (q : ℕ) (x : SimplicialCochain L q) :
    restrictCochain h (q+1) (simplicialCoboundary L hL q x) =
      simplicialCoboundary K hK q (restrictCochain h q x) := by
  ext σ
  change (∑ j : Fin (q+2), (-1 : ℝ) ^ (j : ℕ) *
    x (faceSimplex hL ⟨σ.1, h σ.2.1, σ.2.2⟩ j)) =
      ∑ j : Fin (q+2), (-1 : ℝ) ^ (j : ℕ) *
      x ⟨(faceSimplex hK σ j).1, h (faceSimplex hK σ j).2.1, (faceSimplex hK σ j).2.2⟩
  exact Finset.sum_congr rfl fun j _ => by congr 2

/-- The previous coboundary image; degree zero has no incoming differential. -/
def boundaries (hK : IsSimplicialComplex K) : (q : ℕ) → Submodule ℝ (SimplicialCochain K q)
  | 0 => ⊥
  | q+1 => (simplicialCoboundary K hK q).range

private theorem boundaries_le_cycles (hK : IsSimplicialComplex K) (q : ℕ) :
    boundaries hK q ≤ (simplicialCoboundary K hK q).ker := by
  cases q with
  | zero => exact bot_le
  | succ q => exact simplicialCoboundary_range_le_ker K hK q

private theorem restrict_boundaries (hK : IsSimplicialComplex K) (hL : IsSimplicialComplex L)
    (h : K ⊆ L) (q : ℕ) :
    boundaries hL q ≤ (boundaries hK q).comap (restrictCochain h q) := by
  cases q with
  | zero => exact bot_le
  | succ q =>
    rintro _ ⟨x,rfl⟩
    exact ⟨restrictCochain h q x, (restrict_coboundary hK hL h q x).symm⟩

/-- Number of independent outer cocycles after restriction and quotient by inner boundaries. -/
def persistentRank (hK : IsSimplicialComplex K) (hL : IsSimplicialComplex L)
    (h : K ⊆ L) (q : ℕ) : ℕ :=
  finrank ℝ ((simplicialCoboundary L hL q).ker.map
    ((boundaries hK q).mkQ.comp (restrictCochain h q)))

private theorem quotient_cycles_rank (hM : IsSimplicialComplex M) (q : ℕ) :
    finrank ℝ ((simplicialCoboundary M hM q).ker.map (boundaries hM q).mkQ) =
      simplicialBetti M hM q := by
  have hr := map_rank_nullity (simplicialCoboundary M hM q).ker (boundaries hM q).mkQ
  rw [Submodule.ker_mkQ, inf_eq_right.mpr (boundaries_le_cycles hM q)] at hr
  cases q with
  | zero =>
    change finrank ℝ _ + finrank ℝ (⊥ : Submodule ℝ (SimplicialCochain M 0)) = _ at hr
    rw [finrank_bot, Nat.add_zero] at hr
    exact hr
  | succ q =>
    exact Nat.eq_sub_of_add_eq hr

/-- Every intermediate nerve has at least as many classes as survive from L to K. -/
theorem persistentRank_le_middle_betti
    (hK : IsSimplicialComplex K) (hM : IsSimplicialComplex M) (hL : IsSimplicialComplex L)
    (hKM : K ⊆ M) (hML : M ⊆ L) (q : ℕ) :
    persistentRank hK hL (hKM.trans hML) q ≤ simplicialBetti M hM q := by
  let T := (boundaries hM q).mapQ (boundaries hK q) (restrictCochain hKM q)
    (restrict_boundaries hK hM hKM q)
  let C := (simplicialCoboundary M hM q).ker.map (boundaries hM q).mkQ
  have hb : (simplicialCoboundary L hL q).ker.map
      ((boundaries hK q).mkQ.comp (restrictCochain (hKM.trans hML) q)) ≤ C.map T := by
    rintro _ ⟨x,hx,rfl⟩
    refine ⟨(boundaries hM q).mkQ (restrictCochain hML q x), ?_, ?_⟩
    · refine ⟨restrictCochain hML q x, ?_, rfl⟩
      change simplicialCoboundary M hM q (restrictCochain hML q x) = 0
      rw [← restrict_coboundary hM hL, show simplicialCoboundary L hL q x = 0 from hx, map_zero]
    · rfl
  exact (Submodule.finrank_mono hb).trans <|
    (Submodule.finrank_map_le T C).trans_eq (quotient_cycles_rank hM q)

/-- With identical endpoints the certificate gives the ordinary Betti number exactly. -/
theorem persistentRank_self (hK : IsSimplicialComplex K) (q : ℕ) :
    persistentRank hK hK (Finset.Subset.refl K) q = simplicialBetti K hK q := by
  have h : restrictCochain (Finset.Subset.refl K) q = LinearMap.id := by ext x σ; rfl
  unfold persistentRank
  rw [h, LinearMap.comp_id]
  exact quotient_cycles_rank hK q

/-- Closed-form numerical certificate, including complexes with empty simplex degrees. -/
theorem persistentRank_block (hK : IsSimplicialComplex K) (hL : IsSimplicialComplex L)
    (h : K ⊆ L) (q : ℕ) :
    persistentRank hK hL h q =
      finrank ℝ (incidenceBlock (simplicialCoboundary L hL q) (restrictCochain h q)
        (boundaries hK q).subtype).range - finrank ℝ (simplicialCoboundary L hL q).range -
        finrank ℝ (boundaries hK q) := by
  have hr := incidenceBlock_rank (simplicialCoboundary L hL q) (restrictCochain h q)
    (boundaries hK q).subtype
  rw [Submodule.range_subtype] at hr
  unfold persistentRank
  omega

/-- The positive-degree block uses the actual previous coboundary matrix directly. -/
theorem persistentRank_succ_block (hK : IsSimplicialComplex K) (hL : IsSimplicialComplex L)
    (h : K ⊆ L) (q : ℕ) :
    persistentRank hK hL h (q+1) =
      finrank ℝ (incidenceBlock (simplicialCoboundary L hL (q+1)) (restrictCochain h (q+1))
        (simplicialCoboundary K hK q)).range - finrank ℝ (simplicialCoboundary L hL (q+1)).range -
        finrank ℝ (simplicialCoboundary K hK q).range := by
  have hr := incidenceBlock_rank (simplicialCoboundary L hL (q+1)) (restrictCochain h (q+1))
    (simplicialCoboundary K hK q)
  unfold persistentRank
  rw [hr]
  rw [Nat.sub_sub, Nat.add_sub_cancel_left]
  rfl

/-- The cohomology space is the cycle image inside cochains modulo coboundaries. -/
def cohomology (hK : IsSimplicialComplex K) (q : ℕ) :
    Submodule ℝ (SimplicialCochain K q ⧸ boundaries hK q) :=
  (simplicialCoboundary K hK q).ker.map (boundaries hK q).mkQ

/-- The ordinary induced restriction, with the target included in its ambient quotient. -/
def restrictionOnClasses (hK : IsSimplicialComplex K) (hL : IsSimplicialComplex L)
    (h : K ⊆ L) (q : ℕ) :
    cohomology hL q →ₗ[ℝ] (SimplicialCochain K q ⧸ boundaries hK q) :=
  ((boundaries hL q).mapQ (boundaries hK q) (restrictCochain h q)
    (restrict_boundaries hK hL h q)).domRestrict (cohomology hL q)

/-- The certificate computes the rank of the induced map on actual cohomology classes. -/
theorem restrictionOnClasses_rank (hK : IsSimplicialComplex K) (hL : IsSimplicialComplex L)
    (h : K ⊆ L) (q : ℕ) :
    finrank ℝ (restrictionOnClasses hK hL h q).range = persistentRank hK hL h q := by
  unfold restrictionOnClasses persistentRank cohomology
  rw [LinearMap.range_domRestrict, ← Submodule.map_comp, Submodule.mapQ_mkQ]

theorem restrictionOnClasses_lands_in_cohomology
    (hK : IsSimplicialComplex K) (hL : IsSimplicialComplex L) (h : K ⊆ L) (q : ℕ) :
    (restrictionOnClasses hK hL h q).range ≤ cohomology hK q := by
  rintro _ ⟨⟨_,x,hx,rfl⟩,rfl⟩
  refine ⟨restrictCochain h q x, ?_, rfl⟩
  change simplicialCoboundary K hK q (restrictCochain h q x) = 0
  rw [← restrict_coboundary hK hL, show simplicialCoboundary L hL q x = 0 from hx, map_zero]

/-- Chartwise inclusion preserves every nonempty simplex of the finite Čech nerve. -/
theorem nerve_mono {X : Type*} {U V : ι → Set X} (h : ∀ i, U i ⊆ V i) :
    nerveNonemptySimplices U ⊆ nerveNonemptySimplices V := by
  classical
  intro S hS
  simp only [nerveNonemptySimplices, Finset.mem_filter, Finset.mem_univ, true_and] at hS ⊢
  obtain ⟨hn,x,hx⟩ := hS
  exact ⟨hn,x, Set.mem_iInter₂.mpr fun i hi => h i (Set.mem_iInter₂.mp hx i hi)⟩

/-- Chartwise certified inner and outer sets bound the Betti number of the true Čech nerve. -/
theorem cech_persistentRank_le_middle {X : Type*} {U V W : ι → Set X}
    (hu : ∀ i, U i ⊆ V i) (hw : ∀ i, V i ⊆ W i) (q : ℕ) :
    persistentRank (nerve_isSimplicialComplex U) (nerve_isSimplicialComplex W)
      ((nerve_mono hu).trans (nerve_mono hw)) q ≤
        simplicialBetti (nerveNonemptySimplices V) (nerve_isSimplicialComplex V) q :=
  persistentRank_le_middle_betti _ _ _ (nerve_mono hu) (nerve_mono hw) q

/-- Restrict each chart by a witnessed lower bound on every estimated score contrast. -/
def contrastCover {X : Type*} {n : ℕ} (s : X → Fin n → ℝ) (c : Fin n) (t : ℝ)
    (A : Set X) (U : ι → Set X) (i : ι) : Set X :=
  {x | (x ∈ A ∧ ∀ j, j ≠ c → t < s x c - s x j) ∧ x ∈ U i}

omit [Fintype ι] [LinearOrder ι] in
/-- Certified per-logit errors bracket the strict-winner decision nerve even with ties. -/
theorem decisionCover_sandwich {X Θ : Type*} {n : ℕ} (s : X → Fin n → ℝ)
    (f : Θ → X → Fin n → ℝ) (θ : Θ) (A : Set X) (U : ι → Set X) (c : Fin n)
    (ε : ℝ) (herr : ∀ x ∈ A, ∀ j, |s x j - f θ x j| ≤ ε) :
    (∀ i, contrastCover s c (2*ε) A U i ⊆ decisionRestrictedCover f θ A c U i) ∧
    (∀ i, decisionRestrictedCover f θ A c U i ⊆ contrastCover s c (-(2*ε)) A U i) := by
  constructor
  · rintro i x ⟨⟨hx,hm⟩,hu⟩
    refine ⟨⟨hx,fun j hj => ?_⟩,hu⟩
    linarith [(abs_le.mp (herr x hx c)).2, (abs_le.mp (herr x hx j)).1, hm j hj]
  · rintro i x ⟨⟨hx,hm⟩,hu⟩
    refine ⟨⟨hx,fun j hj => ?_⟩,hu⟩
    have hwin : f θ x j < f θ x c := hm j hj
    linarith [(abs_le.mp (herr x hx c)).1, (abs_le.mp (herr x hx j)).2]

/-- Exact endpoint rank certifies a lower bound for the unknown strict-winner nerve. -/
theorem decisionCover_persistentRank {X Θ : Type*} {n : ℕ} (s : X → Fin n → ℝ)
    (f : Θ → X → Fin n → ℝ) (θ : Θ) (A : Set X) (U : ι → Set X) (c : Fin n)
    (ε : ℝ) (herr : ∀ x ∈ A, ∀ j, |s x j - f θ x j| ≤ ε) (q : ℕ) :
    let bracket := decisionCover_sandwich s f θ A U c ε herr
    persistentRank (nerve_isSimplicialComplex (contrastCover s c (2*ε) A U))
        (nerve_isSimplicialComplex (contrastCover s c (-(2*ε)) A U))
        ((nerve_mono bracket.1).trans (nerve_mono bracket.2)) q ≤
      simplicialBetti (nerveNonemptySimplices (decisionRestrictedCover f θ A c U))
        (nerve_isSimplicialComplex _) q := by
  let bracket := decisionCover_sandwich s f θ A U c ε herr
  exact cech_persistentRank_le_middle bracket.1 bracket.2 q

end Nerves
end
end AtlasWhitebox.RDT.PersistentNerveRank
