import AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus.SimplicialEckmannHodgeBetti

/-!
# Betti numbers under finite edits of a simplicial complex

For an inclusion of finite complexes, restricting coboundaries onto the smaller complex is
surjective. The extra coboundary rank is bounded by the number of extra coordinates in its
target degree. With one new simplex this gives the two possible changes in homology. For any
two complexes on a common vertex set, the sum of the absolute changes in Betti numbers is
bounded by the number of faces in their symmetric difference.
-/

namespace AtlasWhitebox.RDT.SimplexAttachmentBetti

open AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus

variable {ι : Type*} [Fintype ι] [LinearOrder ι]
variable {K L : Finset (Finset ι)}

noncomputable section

private def restrictCochain (h : K ⊆ L) (q : ℕ) :
    SimplicialCochain L q →ₗ[ℝ] SimplicialCochain K q where
  toFun ω := (EuclideanSpace.equiv _ ℝ).symm fun σ => ω ⟨σ.1, h σ.2.1, σ.2.2⟩
  map_add' _ _ := by ext σ; rfl
  map_smul' _ _ := by ext σ; rfl

omit [Fintype ι] in
private theorem restrictCochain_surjective (h : K ⊆ L) (q : ℕ) :
    Function.Surjective (restrictCochain h q) := by
  intro ω
  refine ⟨(EuclideanSpace.equiv _ ℝ).symm (fun σ =>
    if hs : σ.1 ∈ K then ω ⟨σ.1, hs, σ.2.2⟩ else 0), ?_⟩
  ext σ
  change (if hs : σ.1 ∈ K then ω ⟨σ.1, hs, σ.2.2⟩ else 0) = ω σ
  simp [σ.2.1]

private theorem restrict_coboundary (hK : IsSimplicialComplex K) (hL : IsSimplicialComplex L)
    (h : K ⊆ L) (q : ℕ) (ω : SimplicialCochain L q) :
    restrictCochain h (q + 1) (simplicialCoboundary L hL q ω) =
      simplicialCoboundary K hK q (restrictCochain h q ω) := by
  ext τ
  change (∑ j : Fin (q + 2), (-1 : ℝ) ^ (j : ℕ) *
      ω (faceSimplex hL ⟨τ.1, h τ.2.1, τ.2.2⟩ j)) =
    ∑ j : Fin (q + 2), (-1 : ℝ) ^ (j : ℕ) *
      ω ⟨(faceSimplex hK τ j).1, h (faceSimplex hK τ j).2.1, (faceSimplex hK τ j).2.2⟩
  refine Finset.sum_congr rfl fun j _ => ?_
  congr 2

/-- Rank of the coboundary leaving degree `q`. -/
def coboundaryRank (K : Finset (Finset ι)) (hK : IsSimplicialComplex K) (q : ℕ) : ℕ :=
  Module.finrank ℝ (LinearMap.range (simplicialCoboundary K hK q))

/-- Rank of the coboundaries arriving in a degree, including the unreduced degree-zero case. -/
def incomingRank (K : Finset (Finset ι)) (hK : IsSimplicialComplex K) : ℕ → ℕ
  | 0 => 0
  | q + 1 => coboundaryRank K hK q

theorem betti_rank_balance (hK : IsSimplicialComplex K) (q : ℕ) :
    simplicialBetti K hK q + incomingRank K hK q + coboundaryRank K hK q = complexFVec K q := by
  have hr := (simplicialCoboundary K hK q).finrank_range_add_finrank_ker
  rw [simplicialCochain_finrank_eq_complexFVec] at hr
  cases q with
  | zero =>
    change Module.finrank ℝ (LinearMap.ker (simplicialCoboundary K hK 0)) + 0 +
      Module.finrank ℝ (LinearMap.range (simplicialCoboundary K hK 0)) = _
    omega
  | succ q =>
    have hle := Submodule.finrank_mono (simplicialCoboundary_range_le_ker K hK q)
    simp only [simplicialBetti, incomingRank, coboundaryRank]
    omega

/-- Restriction of coboundaries is onto. The rank it loses is bounded by the dimension that
restriction loses on all cochains, namely the number of added simplices in the target degree. -/
theorem coboundary_rank_inclusion (hK : IsSimplicialComplex K) (hL : IsSimplicialComplex L)
    (h : K ⊆ L) (q : ℕ) :
    coboundaryRank K hK q ≤ coboundaryRank L hL q ∧
    coboundaryRank L hL q + complexFVec K (q + 1) ≤
      coboundaryRank K hK q + complexFVec L (q + 1) := by
  let R := restrictCochain h (q + 1)
  let B := LinearMap.range (simplicialCoboundary L hL q)
  let D := R.domRestrict B
  have hd : LinearMap.range D = LinearMap.range (simplicialCoboundary K hK q) := by
    ext η
    constructor
    · rintro ⟨⟨_, ⟨ω, rfl⟩⟩, rfl⟩
      exact ⟨restrictCochain h q ω, (restrict_coboundary hK hL h q ω).symm⟩
    · rintro ⟨ω, rfl⟩
      obtain ⟨η, rfl⟩ := restrictCochain_surjective h q ω
      exact ⟨⟨_, LinearMap.mem_range_self _ η⟩, restrict_coboundary hK hL h q η⟩
  let inclusion : LinearMap.ker D →ₗ[ℝ] LinearMap.ker R :=
    (B.subtype.comp (LinearMap.ker D).subtype).codRestrict _ (fun z => z.2)
  have hinj : Function.Injective inclusion := by
    intro x y hxy
    apply Subtype.ext
    apply Subtype.ext
    exact congrArg (fun z : LinearMap.ker R => (z : SimplicialCochain L (q + 1))) hxy
  have hle := LinearMap.finrank_le_finrank_of_injective hinj
  have hr := R.finrank_range_add_finrank_ker
  have hs := D.finrank_range_add_finrank_ker
  have htop : LinearMap.range R = ⊤ :=
    LinearMap.range_eq_top.mpr (restrictCochain_surjective h (q + 1))
  rw [htop, finrank_top, simplicialCochain_finrank_eq_complexFVec,
    simplicialCochain_finrank_eq_complexFVec] at hr
  rw [hd] at hs
  change coboundaryRank K hK q + Module.finrank ℝ (LinearMap.ker D) = coboundaryRank L hL q at hs
  omega

omit [Fintype ι] in
private theorem face_count_insert (T : Finset ι) (hf : T ∉ K) (q : ℕ) :
    complexFVec (insert T K) q = complexFVec K q + if T.card = q + 1 then 1 else 0 := by
  unfold complexFVec
  by_cases hc : T.card = q + 1 <;> simp [Finset.filter_insert, hc, hf]

private theorem coboundary_rank_insert_of_ne (T : Finset ι) (hK : IsSimplicialComplex K)
    (hL : IsSimplicialComplex (insert T K)) (hf : T ∉ K) (q : ℕ) (hne : T.card ≠ q + 2) :
    coboundaryRank (insert T K) hL q = coboundaryRank K hK q := by
  have hr := coboundary_rank_inclusion hK hL (Finset.subset_insert T K) q
  have hc := face_count_insert T hf (q + 1)
  rw [if_neg hne] at hc
  omega

/-- All Betti numbers outside the two incident degrees survive an elementary attachment. -/
theorem simplex_attachment_betti_away (T : Finset ι) (hK : IsSimplicialComplex K)
    (hL : IsSimplicialComplex (insert T K)) (hf : T ∉ K) (q : ℕ)
    (h₁ : T.card ≠ q + 1) (h₂ : T.card ≠ q + 2) :
    simplicialBetti (insert T K) hL q = simplicialBetti K hK q := by
  have hc := face_count_insert T hf q
  rw [if_neg h₁] at hc
  have hr := coboundary_rank_insert_of_ne T hK hL hf q h₂
  have hi : incomingRank (insert T K) hL q = incomingRank K hK q := by
    cases q with
    | zero => rfl
    | succ k => exact coboundary_rank_insert_of_ne T hK hL hf k h₁
  have b₀ := betti_rank_balance hK q
  have b₁ := betti_rank_balance hL q
  omega

/-- Attaching a simplex of dimension p+1 either destroys one p-class or creates one
(p+1)-class. Both alternatives can occur. -/
theorem simplex_attachment_betti_dichotomy (K : Finset (Finset ι)) (T : Finset ι) (p : ℕ)
    (hK : IsSimplicialComplex K) (hL : IsSimplicialComplex (insert T K))
    (hf : T ∉ K) (hd : T.card = p + 2) :
    (simplicialBetti (insert T K) hL p + 1 = simplicialBetti K hK p ∧
      simplicialBetti (insert T K) hL (p + 1) = simplicialBetti K hK (p + 1)) ∨
    (simplicialBetti (insert T K) hL p = simplicialBetti K hK p ∧
      simplicialBetti (insert T K) hL (p + 1) = simplicialBetti K hK (p + 1) + 1) := by
  have hsub : K ⊆ insert T K := Finset.subset_insert _ _
  have counts (q : ℕ) := face_count_insert T hf q
  have fixed (q : ℕ) (hne : q ≠ p) :
      coboundaryRank (insert T K) hL q = coboundaryRank K hK q := by
    exact coboundary_rank_insert_of_ne T hK hL hf q (by omega)
  have prev : incomingRank (insert T K) hL p = incomingRank K hK p := by
    cases p with
    | zero => rfl
    | succ k => exact fixed k (by omega)
  have hr := coboundary_rank_inclusion hK hL hsub p
  have hnext := fixed (p + 1) (by omega)
  have c := counts p
  have c' := counts (p + 1)
  rw [if_neg (by omega)] at c
  rw [if_pos (by omega)] at c'
  have b₀ := betti_rank_balance hK p
  have b₁ := betti_rank_balance hL p
  have b₂ := betti_rank_balance hK (p + 1)
  have b₃ := betti_rank_balance hL (p + 1)
  simp only [incomingRank] at b₂ b₃
  omega

private theorem face_count_sum (hK : IsSimplicialComplex K) :
    (∑ q ∈ Finset.range (Fintype.card ι), complexFVec K q) = K.card := by
  have pos (S : Finset ι) (hS : S ∈ K) : 0 < S.card := by
    apply Finset.card_pos.mpr
    exact Finset.nonempty_iff_ne_empty.mpr (fun he => hK.1 (he ▸ hS))
  have maps : (K : Set (Finset ι)).MapsTo (fun S => S.card - 1)
      (Finset.range (Fintype.card ι)) := by
    intro S hS
    apply Finset.mem_range.mpr
    change S.card - 1 < Fintype.card ι
    have := Finset.card_le_univ S
    have := pos S hS
    omega
  rw [Finset.card_eq_sum_card_fiberwise maps]
  apply Finset.sum_congr rfl
  intro q _
  apply congrArg Finset.card
  apply Finset.filter_congr
  intro S hS
  have := pos S hS
  omega

private theorem face_count_at_vertex_count (K : Finset (Finset ι)) :
    complexFVec K (Fintype.card ι) = 0 := by
  unfold complexFVec
  rw [Finset.card_eq_zero, Finset.eq_empty_iff_forall_notMem]
  intro S hS
  have hcard := (Finset.mem_filter.mp hS).2
  have := Finset.card_le_univ S
  omega

/-- On a nested pair, the spectral change and all old faces fit within the new face count. -/
theorem betti_spectrum_inclusion_budget (hK : IsSimplicialComplex K)
    (hL : IsSimplicialComplex L) (h : K ⊆ L) :
    (∑ q ∈ Finset.range (Fintype.card ι),
      Nat.dist (simplicialBetti K hK q) (simplicialBetti L hL q)) + K.card ≤ L.card := by
  have incoming (q : ℕ) :
      incomingRank K hK q ≤ incomingRank L hL q ∧
      incomingRank L hL q + complexFVec K q ≤ incomingRank K hK q + complexFVec L q := by
    cases q with
    | zero =>
      refine ⟨le_rfl, ?_⟩
      simp only [incomingRank, zero_add]
      exact Finset.card_le_card (Finset.filter_subset_filter _ h)
    | succ q => exact coboundary_rank_inclusion hK hL h q
  have step (q : ℕ) :
      Nat.dist (simplicialBetti K hK q) (simplicialBetti L hL q) +
        complexFVec K q + incomingRank L hL q + coboundaryRank K hK q ≤
      complexFVec L q + incomingRank K hK q + coboundaryRank L hL q := by
    have hi := incoming q
    have ho := (coboundary_rank_inclusion hK hL h q).1
    have bk := betti_rank_balance hK q
    have bl := betti_rank_balance hL q
    unfold Nat.dist
    omega
  -- The outgoing rank for a degree is the incoming rank for the next one.
  have prefix_bound (m : ℕ) :
      (∑ q ∈ Finset.range m, Nat.dist (simplicialBetti K hK q) (simplicialBetti L hL q)) +
        (∑ q ∈ Finset.range m, complexFVec K q) + incomingRank K hK m ≤
      (∑ q ∈ Finset.range m, complexFVec L q) + incomingRank L hL m := by
    induction m with
    | zero => simp [incomingRank]
    | succ m ih =>
      simp only [Finset.sum_range_succ, incomingRank]
      have := step m
      omega
  have bound := prefix_bound (Fintype.card ι)
  rw [face_count_sum hK, face_count_sum hL] at bound
  have last := betti_rank_balance hL (Fintype.card ι)
  rw [face_count_at_vertex_count] at last
  omega

/-- For arbitrary finite simplicial complexes on common vertices, the full ℓ¹ distance of
the real Betti spectra is bounded by the number of differing nonempty faces. -/
theorem betti_spectrum_edit_budget (K L : Finset (Finset ι)) (hK : IsSimplicialComplex K)
    (hL : IsSimplicialComplex L) :
    (∑ q ∈ Finset.range (Fintype.card ι), Nat.dist (simplicialBetti K hK q)
      (simplicialBetti L hL q)) ≤ (K \ L).card + (L \ K).card := by
  let I := K ∩ L
  have hI : IsSimplicialComplex I := hK.inter hL
  have hk := betti_spectrum_inclusion_budget hI hK Finset.inter_subset_left
  have hl := betti_spectrum_inclusion_budget hI hL Finset.inter_subset_right
  have ck : (K \ L).card + I.card = K.card := Finset.card_sdiff_add_card_inter K L
  have cl : (L \ K).card + I.card = L.card := by
    simpa [I, Finset.inter_comm] using Finset.card_sdiff_add_card_inter L K
  calc
    _ ≤ ∑ q ∈ Finset.range (Fintype.card ι),
          (Nat.dist (simplicialBetti I hI q) (simplicialBetti K hK q) +
           Nat.dist (simplicialBetti I hI q) (simplicialBetti L hL q)) := by
      apply Finset.sum_le_sum
      intro q _
      rw [Nat.dist_comm (simplicialBetti I hI q) (simplicialBetti K hK q)]
      exact Nat.dist.triangle_inequality _ _ _
    _ ≤ _ := by rw [Finset.sum_add_distrib]; omega

/-- Every valid attachment of a positive-dimensional simplex attains the spectrum budget. -/
theorem simplex_attachment_spectrum_distance_one (T : Finset ι) (p : ℕ)
    (hK : IsSimplicialComplex K) (hL : IsSimplicialComplex (insert T K))
    (hf : T ∉ K) (hd : T.card = p + 2) :
    (∑ q ∈ Finset.range (Fintype.card ι), Nat.dist (simplicialBetti K hK q)
      (simplicialBetti (insert T K) hL q)) = 1 := by
  let d (q : ℕ) := Nat.dist (simplicialBetti K hK q) (simplicialBetti (insert T K) hL q)
  have small : K \ insert T K = ∅ := Finset.sdiff_eq_empty_iff_subset.mpr (Finset.subset_insert _ _)
  have large : insert T K \ K = {T} := by
    ext S
    simp only [Finset.mem_sdiff, Finset.mem_insert, Finset.mem_singleton]
    grind
  have hu := betti_spectrum_edit_budget K (insert T K) hK hL
  rw [small, large, Finset.card_empty, Finset.card_singleton, zero_add] at hu
  have hcard := Finset.card_le_univ T
  have one (q : ℕ) (hq : q < Fintype.card ι)
      (hs : simplicialBetti K hK q ≠ simplicialBetti (insert T K) hL q) :
      1 ≤ ∑ i ∈ Finset.range (Fintype.card ι), d i :=
    (Nat.dist_pos_of_ne hs).trans_le (Finset.single_le_sum (f := d) (fun _ _ => Nat.zero_le _)
      (Finset.mem_range.mpr hq))
  apply le_antisymm hu
  rcases simplex_attachment_betti_dichotomy K T p hK hL hf hd with h | h
  · exact one p (by omega) (by omega)
  · exact one (p + 1) (by omega) (by omega)

end
end AtlasWhitebox.RDT.SimplexAttachmentBetti
