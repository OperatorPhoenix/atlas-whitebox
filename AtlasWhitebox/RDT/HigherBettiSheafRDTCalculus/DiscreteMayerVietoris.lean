import AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus.HollowSimplexObstruction

/-!
# Combinatorial Simplicial Inclusion–Exclusion and Cover-Gluing Euler Characteristic Calculus

Sub-module 2 of `AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus`.
Establishes combinatorial inclusion–exclusion Euler-characteristic additivity
(`mayerVietoris_eulerChar_add`), subcover Euler-characteristic gluing
(`cover_mayerVietoris_subcover_eulerChar`), the Euler-characteristic drop `χ = 2 - c ≤ 0` and
non-conical obstruction from gluing two `χ = 1` subcovers along `c ≥ 2` disjoint overlap charts
(`cover_gluing_loop_birth`), and the `ℝ²` open-convex realization
`gluedLoopCover_loop_birth_witness` for every `c ≥ 2`.
Note: no homology groups or chain-complex objects are defined here; inferring topological `H₁`
loop birth from `χ = 2 - c` additionally requires acyclic/contractible pieces (not merely `χ = 1`).
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus

open scoped BigOperators
open Finset
open AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall
open AtlasWhitebox.RDT.HigherHomologyRDTBettiWall

noncomputable section

section DiscreteMayerVietorisCalculus

/-- `k`-simplex count (`f_k`) of an arbitrary finite simplicial complex `K : Finset (Finset ι)`. -/
def complexFVec {ι : Type*} [DecidableEq ι] (K : Finset (Finset ι)) (k : ℕ) : ℕ :=
  (K.filter fun S => S.card = k + 1).card

/-- Euler characteristic `χ(K) = ∑_{S ∈ K, S ≠ ∅} (-1)^{|S| - 1}` of a finite simplicial complex. -/
def complexEulerChar {ι : Type*} [DecidableEq ι] (K : Finset (Finset ι)) : ℤ :=
  ∑ S ∈ K.filter Finset.Nonempty, (-1 : ℤ) ^ (S.card - 1)

/-- Explicit `ℝ²` open-convex cover gluing two contractible star subcovers (`A = ℝ × (0, 2)` and
`B = ℝ × (-2, 0)`) along `c` pairwise-disjoint open convex overlap boxes `W_k = (3k - 1/2, 3k + 1/2)
× (-1/2, 1/2)` (`k < c`). -/
def gluedLoopCover (c : ℕ) (i : Fin (c + 2)) : Set (Fin 2 → ℝ) :=
  if i.val < c then
    {p : Fin 2 → ℝ | |p 0 - (3 * (i.val : ℝ))| < 1 / 2 ∧ |p 1| < 1 / 2}
  else if i.val = c then
    {p : Fin 2 → ℝ | 0 < p 1 ∧ p 1 < 2}
  else
    {p : Fin 2 → ℝ | -2 < p 1 ∧ p 1 < 0}

/-- Exact consistency with `ZaslavskyTopologicalCapacityWall.nerveEulerChar`:
`complexEulerChar (nerveNonemptySimplices U) = nerveEulerChar U`. -/
theorem complexEulerChar_nerve_eq {X ι : Type*} [Fintype ι] [DecidableEq ι] (U : ι → Set X) :
    complexEulerChar (nerveNonemptySimplices U) = nerveEulerChar U := by
  classical
  rw [nerveEulerChar_eq_sum_simplices]
  unfold complexEulerChar
  have hfilt : (nerveNonemptySimplices U).filter Finset.Nonempty = nerveNonemptySimplices U := by
    ext S; simp only [Finset.mem_filter, nerveNonemptySimplices, Finset.mem_univ, true_and]; tauto
  rw [hfilt]

/-- Alternating `f`-vector expansion for arbitrary finite simplicial complexes:
`complexEulerChar K = ∑_{k < |ι|} (-1)^k f_k(K)`. -/
theorem complexEulerChar_eq_alternating_fVec {ι : Type*} [Fintype ι] [DecidableEq ι]
    (K : Finset (Finset ι)) :
    complexEulerChar K =
      ∑ k ∈ Finset.range (Fintype.card ι), (-1 : ℤ) ^ k * (complexFVec K k : ℤ) := by
  unfold complexEulerChar
  have hmaps : ∀ S ∈ K.filter Finset.Nonempty, S.card - 1 ∈ Finset.range (Fintype.card ι) := fun S hS => by
    have hpos := Finset.card_pos.mpr (Finset.mem_filter.mp hS).2
    have hle := Finset.card_le_univ S
    exact Finset.mem_range.mpr (by omega)
  rw [← Finset.sum_fiberwise_of_maps_to hmaps]
  refine Finset.sum_congr rfl fun k _ => ?_
  have hfilt : (K.filter Finset.Nonempty).filter (fun S => S.card - 1 = k) =
      K.filter (fun S => S.card = k + 1) := by
    ext S; simp only [Finset.mem_filter]
    exact ⟨fun ⟨⟨hK, hne⟩, hc⟩ => ⟨hK, by have := Finset.card_pos.mpr hne; omega⟩,
      fun ⟨hK, hc⟩ => ⟨⟨hK, Finset.card_pos.mp (by omega)⟩, by omega⟩⟩
  rw [hfilt, Finset.sum_congr rfl fun S hS => by rw [(Finset.mem_filter.mp hS).2, Nat.add_sub_cancel],
    Finset.sum_const, nsmul_eq_mul, mul_comm]; rfl

/-- **Inclusion–exclusion Euler-characteristic additivity (`mayerVietoris_eulerChar_add`):**
for any two finite simplicial complexes `K₁, K₂ : Finset (Finset ι)`,
`χ(K₁ ∪ K₂) = χ(K₁) + χ(K₂) - χ(K₁ ∩ K₂)`. -/
theorem mayerVietoris_eulerChar_add {ι : Type*} [DecidableEq ι]
    (K₁ K₂ : Finset (Finset ι)) :
    complexEulerChar (K₁ ∪ K₂) =
      complexEulerChar K₁ + complexEulerChar K₂ - complexEulerChar (K₁ ∩ K₂) := by
  unfold complexEulerChar
  have hu : (K₁ ∪ K₂).filter Finset.Nonempty =
      K₁.filter Finset.Nonempty ∪ K₂.filter Finset.Nonempty := by
    ext S; simp only [Finset.mem_filter, Finset.mem_union]; tauto
  have hi : (K₁ ∩ K₂).filter Finset.Nonempty =
      K₁.filter Finset.Nonempty ∩ K₂.filter Finset.Nonempty := by
    ext S; simp only [Finset.mem_filter, Finset.mem_inter]; tauto
  rw [hu, hi]
  linarith [Finset.sum_union_inter (s₁ := K₁.filter Finset.Nonempty)
    (s₂ := K₂.filter Finset.Nonempty) (f := fun S : Finset ι => (-1 : ℤ) ^ (S.card - 1))]

/-- A `0`-dimensional discrete complex consisting of isolated vertices `V` has `χ = |V|`. -/
theorem complexEulerChar_isolated_vertices {ι : Type*} [DecidableEq ι]
    {K : Finset (Finset ι)} {V : Finset ι}
    (hV : K.filter Finset.Nonempty = V.image (fun v => ({v} : Finset ι))) :
    complexEulerChar K = (V.card : ℤ) := by
  unfold complexEulerChar
  rw [hV, Finset.sum_image (fun _ _ _ _ h => Finset.singleton_injective h)]; simp

/-- **Euler-characteristic gluing drop from disconnected overlap:**
gluing two complexes with `χ(K₁) = 1`, `χ(K₂) = 1` along `c` isolated vertices
(`(K₁ ∩ K₂).filter Nonempty = V.image singleton`, `V.card = c`) yields:
1. `χ(K₁ ∩ K₂) = c`,
2. `χ(K₁ ∪ K₂) = 2 - c`,
3. Whenever `2 ≤ c`: `χ(K₁ ∪ K₂) ≤ 0`, `1 - χ(K₁ ∪ K₂) = c - 1 ≥ 1`, and `χ(K₁ ∪ K₂) ≠ 1`
   (ruling out a conical nerve; topological loop-birth inference additionally requires acyclic
   pieces). -/
theorem mayerVietoris_loop_birth_from_disconnected_overlap {ι : Type*} [DecidableEq ι]
    {K₁ K₂ : Finset (Finset ι)} {V : Finset ι}
    (h1 : complexEulerChar K₁ = 1) (h2 : complexEulerChar K₂ = 1)
    (hinter : (K₁ ∩ K₂).filter Finset.Nonempty = V.image (fun v => ({v} : Finset ι))) :
    complexEulerChar (K₁ ∩ K₂) = (V.card : ℤ) ∧
    complexEulerChar (K₁ ∪ K₂) = 2 - (V.card : ℤ) ∧
    (2 ≤ V.card →
      complexEulerChar (K₁ ∪ K₂) ≤ 0 ∧
      1 - complexEulerChar (K₁ ∪ K₂) = (V.card : ℤ) - 1 ∧
      complexEulerChar (K₁ ∪ K₂) ≠ 1) := by
  have hi := complexEulerChar_isolated_vertices hinter
  have hchi : complexEulerChar (K₁ ∪ K₂) = 2 - (V.card : ℤ) := by
    linarith [mayerVietoris_eulerChar_add K₁ K₂]
  refine ⟨hi, hchi, fun hc => ?_⟩
  have hc_z : (2 : ℤ) ≤ (V.card : ℤ) := by exact_mod_cast hc
  exact ⟨by linarith, by linarith, by linarith⟩

/-- **1-dimensional simplicial graph Euler identity (`χ = |V| - |E|`):**
for any 1-dimensional simplicial complex `K` (no simplices of cardinality `≥ 3`),
`complexEulerChar K = f_0(K) - f_1(K)`. -/
theorem complexEulerChar_graph_eq_v_sub_e {ι : Type*} [Fintype ι] [DecidableEq ι]
    {K : Finset (Finset ι)} (hdim : ∀ S ∈ K, S.card ≤ 2) :
    complexEulerChar K = (complexFVec K 0 : ℤ) - (complexFVec K 1 : ℤ) := by
  unfold complexEulerChar complexFVec
  have hsplit : K.filter Finset.Nonempty =
      K.filter (fun S => S.card = 1) ∪ K.filter (fun S => S.card = 2) := by
    ext S; simp only [Finset.mem_filter, Finset.mem_union]
    exact ⟨fun ⟨hK, hne⟩ => by
        have hpos := Finset.card_pos.mpr hne; have hle := hdim S hK
        by_cases h1 : S.card = 1
        · exact Or.inl ⟨hK, h1⟩
        · exact Or.inr ⟨hK, by omega⟩,
      fun h => h.elim (fun ⟨hK, h1⟩ => ⟨hK, Finset.card_pos.mp (by omega)⟩)
        (fun ⟨hK, h2⟩ => ⟨hK, Finset.card_pos.mp (by omega)⟩)⟩
  have hdisj : Disjoint (K.filter fun S => S.card = 1) (K.filter fun S => S.card = 2) :=
    Finset.disjoint_left.mpr fun _ h1 h2 => by
      have := (Finset.mem_filter.mp h1).2; have := (Finset.mem_filter.mp h2).2; omega
  have hs1 : ∑ S ∈ K.filter (fun S => S.card = 1), (-1 : ℤ) ^ (S.card - 1) =
      ((K.filter fun S => S.card = 1).card : ℤ) := by
    have hconst : ∀ S ∈ K.filter (fun S => S.card = 1), (-1 : ℤ) ^ (S.card - 1) = 1 :=
      fun S hS => by rw [(Finset.mem_filter.mp hS).2]; norm_num
    rw [Finset.sum_congr rfl hconst, Finset.sum_const, nsmul_eq_mul, mul_one]
  have hs2 : ∑ S ∈ K.filter (fun S => S.card = 2), (-1 : ℤ) ^ (S.card - 1) =
      -((K.filter fun S => S.card = 2).card : ℤ) := by
    have hconst : ∀ S ∈ K.filter (fun S => S.card = 2), (-1 : ℤ) ^ (S.card - 1) = -1 :=
      fun S hS => by rw [(Finset.mem_filter.mp hS).2]; norm_num
    rw [Finset.sum_congr rfl hconst, Finset.sum_const, nsmul_eq_mul]; ring
  rw [hsplit, Finset.sum_union hdisj, hs1, hs2]; ring

/-- Subcover Euler characteristic identity: `nerveEulerChar (U|_A)` equals `complexEulerChar` of
the simplices of `U` contained in `A`. -/
theorem nerveEulerChar_subcover_eq_filter {X ι : Type*} [Fintype ι] [DecidableEq ι]
    (U : ι → Set X) (A : Finset ι) :
    nerveEulerChar (fun i : A => U i.val) =
      complexEulerChar ((nerveNonemptySimplices U).filter fun S => S ⊆ A) := by
  classical
  rw [nerveEulerChar_eq_sum_simplices]
  unfold complexEulerChar
  have hfilt_ne : ((nerveNonemptySimplices U).filter fun S => S ⊆ A).filter Finset.Nonempty =
      (nerveNonemptySimplices U).filter fun S => S ⊆ A := by
    ext S; simp only [Finset.mem_filter, nerveNonemptySimplices, Finset.mem_univ, true_and]; tauto
  rw [hfilt_ne]
  refine Finset.sum_bij (fun (T : Finset A) _ => T.map ⟨Subtype.val, Subtype.val_injective⟩)
    ?_ ?_ ?_ (fun _ _ => by simp)
  · intro T hT
    simp only [nerveNonemptySimplices, Finset.mem_filter, Finset.mem_univ, true_and] at hT ⊢
    obtain ⟨x, hx⟩ := hT.2
    exact ⟨⟨hT.1.map, x, Set.mem_iInter₂.mpr fun i hi => by
        obtain ⟨j, hj, rfl⟩ := Finset.mem_map.mp hi; exact Set.mem_iInter₂.mp hx j hj⟩,
      fun i hi => by obtain ⟨j, _, rfl⟩ := Finset.mem_map.mp hi; exact j.2⟩
  · intro T₁ _ T₂ _ hEq
    ext j
    simpa only [Finset.mem_map, Function.Embedding.coeFn_mk, Subtype.val_inj, exists_eq_right]
      using Finset.ext_iff.mp hEq j.val
  · intro S hS
    simp only [nerveNonemptySimplices, Finset.mem_filter, Finset.mem_univ, true_and] at hS
    refine ⟨S.attach.map ⟨fun x => ⟨x.val, hS.2 x.2⟩,
      fun _ _ h => by have hv := congrArg Subtype.val h; exact Subtype.ext hv⟩, ?_, ?_⟩
    · simp only [nerveNonemptySimplices, Finset.mem_filter, Finset.mem_univ, true_and]
      obtain ⟨i₀, hi₀⟩ := hS.1.1; obtain ⟨x, hx⟩ := hS.1.2
      exact ⟨⟨⟨i₀, hS.2 hi₀⟩, Finset.mem_map.mpr ⟨⟨i₀, hi₀⟩, Finset.mem_attach _ _, rfl⟩⟩,
        x, Set.mem_iInter₂.mpr fun j hj => by
          obtain ⟨y, _, hy⟩ := Finset.mem_map.mp hj
          dsimp only; rw [congrArg Subtype.val hy.symm]; exact Set.mem_iInter₂.mp hx y.val y.2⟩
    · ext i
      simp only [Finset.mem_map, Function.Embedding.coeFn_mk, Finset.mem_attach, true_and]
      exact ⟨fun ⟨_, ⟨b, hba⟩, hab⟩ => ((congrArg Subtype.val hba).trans hab) ▸ b.2,
        fun hi => ⟨⟨i, hS.2 hi⟩, ⟨⟨i, hi⟩, rfl⟩, rfl⟩⟩

/-- **Cover-level Euler-characteristic gluing (`cover_mayerVietoris_subcover_eulerChar`):**
whenever a finite cover `U : ι → Set X` is decomposed into two subcovers `I₁ ∪ I₂ = Finset.univ`
with no cross-intersections outside the overlap (`∀ i ∈ I₁ \ I₂, ∀ j ∈ I₂ \ I₁, U i ∩ U j = ∅`),
`nerveEulerChar U = nerveEulerChar (U|_{I₁}) + nerveEulerChar (U|_{I₂}) - nerveEulerChar (U|_{I₁ ∩ I₂})`. -/
theorem cover_mayerVietoris_subcover_eulerChar {X ι : Type*} [Fintype ι] [DecidableEq ι]
    (U : ι → Set X) (I₁ I₂ : Finset ι)
    (hcov : I₁ ∪ I₂ = Finset.univ)
    (hglue : ∀ i ∈ I₁, i ∉ I₂ → ∀ j ∈ I₂, j ∉ I₁ → U i ∩ U j = ∅) :
    nerveEulerChar U =
      nerveEulerChar (fun i : I₁ => U i.val) +
      nerveEulerChar (fun i : I₂ => U i.val) -
      nerveEulerChar (fun i : (I₁ ∩ I₂ : Finset ι) => U i.val) := by
  classical
  rw [← complexEulerChar_nerve_eq U, nerveEulerChar_subcover_eq_filter U I₁,
    nerveEulerChar_subcover_eq_filter U I₂, nerveEulerChar_subcover_eq_filter U (I₁ ∩ I₂)]
  let K₁ := (nerveNonemptySimplices U).filter fun S => S ⊆ I₁
  let K₂ := (nerveNonemptySimplices U).filter fun S => S ⊆ I₂
  have hunion : nerveNonemptySimplices U = K₁ ∪ K₂ := by
    ext S
    simp only [K₁, K₂, Finset.mem_union, Finset.mem_filter]
    refine ⟨fun hS => ?_, fun h => h.elim And.left And.left⟩
    by_cases h1 : S ⊆ I₁
    · exact Or.inl ⟨hS, h1⟩
    · refine Or.inr ⟨hS, fun j hjS => by_contra fun hj2 => ?_⟩
      obtain ⟨i, hiS, hi1⟩ := Finset.not_subset.mp h1
      have hi2 : i ∈ I₂ := (Finset.mem_union.mp (hcov ▸ Finset.mem_univ i)).resolve_left hi1
      have hj1 : j ∈ I₁ := (Finset.mem_union.mp (hcov ▸ Finset.mem_univ j)).resolve_right hj2
      simp only [nerveNonemptySimplices, Finset.mem_filter, Finset.mem_univ, true_and] at hS
      obtain ⟨x, hx⟩ := hS.2
      exact Set.notMem_empty x
        (hglue j hj1 hj2 i hi2 hi1 ▸ ⟨Set.mem_iInter₂.mp hx j hjS, Set.mem_iInter₂.mp hx i hiS⟩)
  have hinter : K₁ ∩ K₂ = (nerveNonemptySimplices U).filter fun S => S ⊆ I₁ ∩ I₂ := by
    ext S; simp only [K₁, K₂, Finset.mem_inter, Finset.mem_filter, Finset.subset_inter_iff]; tauto
  change complexEulerChar (nerveNonemptySimplices U) =
    complexEulerChar K₁ + complexEulerChar K₂ -
      complexEulerChar ((nerveNonemptySimplices U).filter fun S => S ⊆ I₁ ∩ I₂)
  rw [← hinter, hunion]; exact mayerVietoris_eulerChar_add K₁ K₂

/-- **Cover-level Euler-characteristic drop and non-conical obstruction (`cover_gluing_loop_birth`):**
gluing two `χ = 1` subcovers (`nerveEulerChar (U|_{I₁}) = 1`, `nerveEulerChar (U|_{I₂}) = 1`) along
`c = (I₁ ∩ I₂).card` nonempty pairwise-disjoint overlap charts gives `nerveEulerChar U = 2 - c`;
whenever `2 ≤ c`, `nerveEulerChar U ≤ 0`, `1 - nerveEulerChar U = c - 1`, and no cone vertex `i₀`
can exist. (Inferring topological `H₁` loop birth additionally requires acyclic pieces.) -/
theorem cover_gluing_loop_birth {X ι : Type*} [Fintype ι] [DecidableEq ι]
    (U : ι → Set X) (I₁ I₂ : Finset ι)
    (hcov : I₁ ∪ I₂ = Finset.univ)
    (hglue : ∀ i ∈ I₁, i ∉ I₂ → ∀ j ∈ I₂, j ∉ I₁ → U i ∩ U j = ∅)
    (hchi1 : nerveEulerChar (fun i : I₁ => U i.val) = 1)
    (hchi2 : nerveEulerChar (fun i : I₂ => U i.val) = 1)
    (hne : ∀ i ∈ I₁ ∩ I₂, (U i).Nonempty)
    (hdisj : ∀ i ∈ I₁ ∩ I₂, ∀ j ∈ I₁ ∩ I₂, i ≠ j → U i ∩ U j = ∅) :
    nerveEulerChar (fun i : (I₁ ∩ I₂ : Finset ι) => U i.val) = ((I₁ ∩ I₂).card : ℤ) ∧
    nerveEulerChar U = 2 - ((I₁ ∩ I₂).card : ℤ) ∧
    (2 ≤ (I₁ ∩ I₂).card →
      nerveEulerChar U ≤ 0 ∧
      1 - nerveEulerChar U = ((I₁ ∩ I₂).card : ℤ) - 1 ∧
      ¬ ∃ i₀ : ι, (U i₀).Nonempty ∧ ∀ S : Finset ι, CechSimplex U S → CechSimplex U (insert i₀ S)) := by
  classical
  have hchi12 : nerveEulerChar (fun i : (I₁ ∩ I₂ : Finset ι) => U i.val) = ((I₁ ∩ I₂).card : ℤ) := by
    rw [nerveEulerChar_subcover_eq_filter U (I₁ ∩ I₂)]
    apply complexEulerChar_isolated_vertices (V := I₁ ∩ I₂)
    ext S
    simp only [Finset.mem_filter, nerveNonemptySimplices, Finset.mem_univ, true_and, Finset.mem_image]
    constructor
    · rintro ⟨⟨⟨⟨a, ha⟩, x, hx⟩, hsub⟩, _⟩
      refine ⟨a, hsub ha, Finset.ext fun b => ?_⟩
      simp only [Finset.mem_singleton]
      exact ⟨fun h => h ▸ ha, fun hb => by_contra fun hba => Set.notMem_empty x
          (hdisj b (hsub hb) a (hsub ha) hba ▸ ⟨Set.mem_iInter₂.mp hx b hb, Set.mem_iInter₂.mp hx a ha⟩)⟩
    · rintro ⟨a, ha, rfl⟩
      exact ⟨⟨⟨Finset.singleton_nonempty a, by simpa [CechSimplex] using hne a ha⟩,
        Finset.singleton_subset_iff.mpr ha⟩, Finset.singleton_nonempty a⟩
  have hchi : nerveEulerChar U = 2 - ((I₁ ∩ I₂).card : ℤ) := by
    linarith [cover_mayerVietoris_subcover_eulerChar U I₁ I₂ hcov hglue]
  refine ⟨hchi12, hchi, fun hc => ?_⟩
  have hc_z : (2 : ℤ) ≤ ((I₁ ∩ I₂).card : ℤ) := by exact_mod_cast hc
  exact ⟨by linarith, by linarith, fun ⟨i₀, hi₀, hcone⟩ => by
    linarith [nerveEulerChar_cone_one i₀ hi₀ hcone]⟩

/-- Every chart of `gluedLoopCover c` is open and convex in `ℝ²` (`Fin 2 → ℝ`). -/
theorem gluedLoopCover_isOpen_and_convex (c : ℕ) (i : Fin (c + 2)) :
    IsOpen (gluedLoopCover c i) ∧ Convex ℝ (gluedLoopCover c i) := by
  have hstrip : ∀ lo hi : ℝ,
      IsOpen {p : Fin 2 → ℝ | lo < p 1 ∧ p 1 < hi} ∧
      Convex ℝ {p : Fin 2 → ℝ | lo < p 1 ∧ p 1 < hi} := fun lo hi =>
    ⟨(isOpen_lt continuous_const (continuous_apply 1)).inter (isOpen_lt (continuous_apply 1) continuous_const),
     fun x hx y hy a b ha hb hab => by
       change lo < a * x 1 + b * y 1 ∧ a * x 1 + b * y 1 < hi
       rcases eq_or_lt_of_le ha with rfl | ha_pos
       · rw [show b = 1 by linarith]; constructor <;> linarith [hy.1, hy.2]
       · have hlo : a * lo + b * lo = lo := by linear_combination lo * hab
         have hhi : a * hi + b * hi = hi := by linear_combination hi * hab
         exact ⟨by nlinarith [mul_lt_mul_of_pos_left hx.1 ha_pos, mul_le_mul_of_nonneg_left hy.1.le hb],
           by nlinarith [mul_lt_mul_of_pos_left hx.2 ha_pos, mul_le_mul_of_nonneg_left hy.2.le hb]⟩⟩
  unfold gluedLoopCover
  split_ifs with hlt heq
  · refine ⟨(isOpen_lt ((continuous_apply 0).sub continuous_const).abs continuous_const).inter
        (isOpen_lt (continuous_apply 1).abs continuous_const),
      fun x hx y hy a b ha hb hab => ?_⟩
    change |a * x 0 + b * y 0 - 3 * (i.val : ℝ)| < 1 / 2 ∧ |a * x 1 + b * y 1| < 1 / 2
    have hx0 := abs_lt.mp hx.1; have hy0 := abs_lt.mp hy.1
    have hx1 := abs_lt.mp hx.2; have hy1 := abs_lt.mp hy.2
    rcases eq_or_lt_of_le ha with rfl | ha_pos
    · rw [show b = 1 by linarith]; constructor <;> rw [abs_lt] <;> constructor <;> linarith
    · constructor <;> rw [abs_lt] <;> constructor <;> nlinarith
  · exact hstrip 0 2
  · exact hstrip (-2) 0

private theorem gluedLoopCover_boxes_disjoint (c : ℕ) {i j : Fin (c + 2)}
    (hi : i.val < c) (hj : j.val < c) (hne : i ≠ j) :
    gluedLoopCover c i ∩ gluedLoopCover c j = ∅ := by
  ext p
  simp only [Set.mem_inter_iff, Set.mem_empty_iff_false, iff_false, not_and]
  intro hpi hpj
  unfold gluedLoopCover at hpi hpj
  simp only [hi, hj, ↓reduceIte, Set.mem_setOf_eq] at hpi hpj
  have h1 := abs_lt.mp hpi.1; have h2 := abs_lt.mp hpj.1
  rcases lt_or_gt_of_ne (fun h => hne (Fin.ext h)) with hlt | hgt
  · have : (i.val : ℝ) + 1 ≤ (j.val : ℝ) := by exact_mod_cast hlt
    linarith
  · have : (j.val : ℝ) + 1 ≤ (i.val : ℝ) := by exact_mod_cast hgt
    linarith

/-- Unified cone contraction helper for both the upper half (`iA`) and lower half (`iB`) of
`gluedLoopCover c`. -/
private theorem gluedLoopCover_half_cone_one (c : ℕ) (I : Finset (Fin (c + 2)))
    (i₀ : Fin (c + 2)) (hi₀ : i₀ ∈ I) (y_full y_box : ℝ)
    (hfull : ![0, y_full] ∈ gluedLoopCover c i₀)
    (hstrip : ∀ k : ℕ, ![3 * (k : ℝ), y_box] ∈ gluedLoopCover c i₀)
    (hy_box : |y_box| < 1 / 2)
    (honly : ∀ j ∈ I, ¬ j.val < c → j = i₀) :
    nerveEulerChar (fun i : I => gluedLoopCover c i.val) = 1 := by
  refine nerveEulerChar_cone_one (⟨i₀, hi₀⟩ : I) ⟨![0, y_full], hfull⟩ fun S ⟨p, hp⟩ => ?_
  simp only [Set.mem_iInter] at hp
  by_cases hex : ∃ k : I, k ∈ S ∧ k.val.val < c
  · obtain ⟨k, hkS, hklt⟩ := hex
    refine ⟨![3 * (k.val.val : ℝ), y_box], Set.mem_iInter₂.mpr fun j hj => ?_⟩
    rcases Finset.mem_insert.mp hj with rfl | hjS
    · exact hstrip k.val.val
    · by_cases hjlt : j.val.val < c
      · have hjk : j = k := by_contra fun hne => Set.notMem_empty p
          (gluedLoopCover_boxes_disjoint c hjlt hklt (fun h => hne (Subtype.ext h)) ▸
            ⟨hp j hjS, hp k hkS⟩)
        subst hjk
        unfold gluedLoopCover
        simp only [hklt, ↓reduceIte, Set.mem_setOf_eq, Matrix.cons_val_zero, Matrix.cons_val_one,
          sub_self, abs_zero]
        exact ⟨by norm_num, hy_box⟩
      · dsimp only; rw [honly j.val j.2 hjlt]; exact hstrip k.val.val
  · push Not at hex
    refine ⟨![0, y_full], Set.mem_iInter₂.mpr fun j hj => ?_⟩
    rcases Finset.mem_insert.mp hj with rfl | hjS
    · exact hfull
    · dsimp only; rw [honly j.val j.2 (Nat.not_lt.mpr (hex j hjS))]; exact hfull

/-- **Explicit `ℝ²` open-convex Euler-characteristic gluing witness (`c ≥ 2` disjoint overlap →
`χ = 2 - c`):**
for every `c ≥ 2`, `gluedLoopCover c` glues two cone subcovers (`χ = 1`) along `c`
pairwise-disjoint open convex boxes in `ℝ²`, realizing `nerveEulerChar = 2 - c ≤ 0` and
`1 - nerveEulerChar = c - 1 ≥ 1`. -/
theorem gluedLoopCover_loop_birth_witness {c : ℕ} (hc : 2 ≤ c) :
    let iA : Fin (c + 2) := ⟨c, by omega⟩
    let iB : Fin (c + 2) := ⟨c + 1, by omega⟩
    let I₁ : Finset (Fin (c + 2)) := Finset.univ.erase iB
    let I₂ : Finset (Fin (c + 2)) := Finset.univ.erase iA
    (∀ i : Fin (c + 2), IsOpen (gluedLoopCover c i) ∧ Convex ℝ (gluedLoopCover c i)) ∧
    nerveEulerChar (fun i : I₁ => gluedLoopCover c i.val) = 1 ∧
    nerveEulerChar (fun i : I₂ => gluedLoopCover c i.val) = 1 ∧
    (I₁ ∩ I₂).card = c ∧
    nerveEulerChar (gluedLoopCover c) = 2 - (c : ℤ) ∧
    nerveEulerChar (gluedLoopCover c) ≤ 0 ∧
    1 - nerveEulerChar (gluedLoopCover c) = (c : ℤ) - 1 := by
  intro iA iB I₁ I₂
  have hAB : iA ≠ iB := fun h => by have := congrArg Fin.val h; dsimp only [iA, iB] at this; omega
  have hcov : I₁ ∪ I₂ = Finset.univ := by
    ext i; simp only [I₁, I₂, Finset.mem_union, Finset.mem_erase, Finset.mem_univ, and_true, iff_true]
    by_cases h : i = iB
    · exact Or.inr (h ▸ hAB.symm)
    · exact Or.inl h
  have hinter_eq : I₁ ∩ I₂ = Finset.univ.filter fun i : Fin (c + 2) => i.val < c := by
    ext i
    simp only [I₁, I₂, Finset.mem_inter, Finset.mem_erase, Finset.mem_univ, and_true,
      Finset.mem_filter, true_and]
    have hi := i.isLt
    exact ⟨fun ⟨hB, hA⟩ => by
        have : i.val ≠ c + 1 := fun h => hB (Fin.ext h)
        have : i.val ≠ c := fun h => hA (Fin.ext h); omega,
      fun hlt => ⟨fun h => by have := congrArg Fin.val h; dsimp only [iB] at this; omega,
        fun h => by have := congrArg Fin.val h; dsimp only [iA] at this; omega⟩⟩
  have hinter_card : (I₁ ∩ I₂).card = c := by
    rw [hinter_eq]
    have hbij : (Finset.univ.filter fun i : Fin (c + 2) => i.val < c).card =
        (Finset.univ : Finset (Fin c)).card :=
      Finset.card_bij (fun i hi => ⟨i.val, (Finset.mem_filter.mp hi).2⟩)
        (fun _ _ => Finset.mem_univ _) (fun _ _ _ _ h => by have hv := congrArg Fin.val h; exact Fin.ext hv)
        (fun j _ => ⟨⟨j.val, by omega⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, j.isLt⟩, rfl⟩)
    rw [hbij, Finset.card_univ, Fintype.card_fin]
  have hglue : ∀ i ∈ I₁, i ∉ I₂ → ∀ j ∈ I₂, j ∉ I₁ →
      gluedLoopCover c i ∩ gluedLoopCover c j = ∅ := by
    intro i _ hi2 j _ hj1
    have hiA : i = iA := by simpa [I₂] using hi2
    have hjB : j = iB := by simpa [I₁] using hj1
    subst hiA hjB
    ext p; simp only [Set.mem_inter_iff, Set.mem_empty_iff_false, iff_false, not_and]
    intro hA hB; unfold gluedLoopCover at hA hB
    have hA' : 0 < p 1 ∧ p 1 < 2 := by simpa [iA] using hA
    have hB' : -2 < p 1 ∧ p 1 < 0 := by
      simpa [iB, show ¬ (c + 1 < c) by omega, show ¬ (c + 1 = c) by omega] using hB
    linarith
  have hne_box : ∀ i ∈ I₁ ∩ I₂, (gluedLoopCover c i).Nonempty := fun i hi => by
    rw [hinter_eq] at hi
    have hlt : i.val < c := (Finset.mem_filter.mp hi).2
    refine ⟨![3 * (i.val : ℝ), 0], ?_⟩
    unfold gluedLoopCover; simp only [hlt, ↓reduceIte, Set.mem_setOf_eq,
      Matrix.cons_val_zero, Matrix.cons_val_one]; norm_num
  have hdisj_inter : ∀ i ∈ I₁ ∩ I₂, ∀ j ∈ I₁ ∩ I₂, i ≠ j →
      gluedLoopCover c i ∩ gluedLoopCover c j = ∅ := fun i hi j hj hne => by
    rw [hinter_eq] at hi hj
    exact gluedLoopCover_boxes_disjoint c (Finset.mem_filter.mp hi).2
      (Finset.mem_filter.mp hj).2 hne
  have hchi1 : nerveEulerChar (fun i : I₁ => gluedLoopCover c i.val) = 1 :=
    gluedLoopCover_half_cone_one c I₁ iA (Finset.mem_erase.mpr ⟨hAB, Finset.mem_univ _⟩) 1 (1 / 4)
      (by unfold gluedLoopCover; simp [iA])
      (fun _ => by unfold gluedLoopCover; simp [iA]; norm_num) (by norm_num)
      (fun j hj hjlt => Fin.ext (by
        have h1 : j.val ≠ c + 1 := fun h => (Finset.mem_erase.mp hj).1 (Fin.ext h)
        have h2 := j.isLt; dsimp only [iA]; omega))
  have hchi2 : nerveEulerChar (fun i : I₂ => gluedLoopCover c i.val) = 1 :=
    gluedLoopCover_half_cone_one c I₂ iB (Finset.mem_erase.mpr ⟨hAB.symm, Finset.mem_univ _⟩) (-1) (-(1 / 4))
      (by unfold gluedLoopCover; simp [iB, show ¬ (c + 1 < c) by omega])
      (fun _ => by unfold gluedLoopCover; simp [iB, show ¬ (c + 1 < c) by omega]; norm_num) (by norm_num)
      (fun j hj hjlt => Fin.ext (by
        have h1 : j.val ≠ c := fun h => (Finset.mem_erase.mp hj).1 (Fin.ext h)
        have h2 := j.isLt; dsimp only [iB]; omega))
  have hbirth := cover_gluing_loop_birth (gluedLoopCover c) I₁ I₂ hcov hglue hchi1 hchi2 hne_box hdisj_inter
  rw [hinter_card] at hbirth
  exact ⟨gluedLoopCover_isOpen_and_convex c, hchi1, hchi2, hinter_card,
    hbirth.2.1, (hbirth.2.2 hc).1, (hbirth.2.2 hc).2.1⟩

end DiscreteMayerVietorisCalculus

end

end AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus
