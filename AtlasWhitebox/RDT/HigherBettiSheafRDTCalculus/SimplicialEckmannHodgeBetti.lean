import AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus.HollowSimplexObstruction
import AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus.DiscreteMayerVietoris

/-!
# Arbitrary-Degree Simplicial Cochain Complex, Eckmann–Hodge Laplacian & Exact Higher Betti Calculus

Sub-module 4 of `AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus`.
Discharges the combinatorial Euler-characteristic limit of `HollowSimplexObstruction` and
`DiscreteMayerVietoris` by formalizing the full arbitrary-degree real simplicial cochain complex
`(C^q(K; ℝ), d_q)`, up/down/total Eckmann–Hodge Laplacians `L_q = d_{q-1} d_{q-1}^* + d_q^* d_q`,
and exact simplicial Betti numbers `β_q(K) = dim(ker d_q) - dim(range d_{q-1})` over any finite
abstract simplicial complex `K : Finset (Finset ι)` (and in particular every Čech nerve
`nerveNonemptySimplices U`):

1. **Cochain complex & Eckmann–Hodge theorem:**
   - `simplicialCoboundary_comp_zero`: `d_{q+1} ∘ d_q = 0` for every `q : ℕ`.
   - `hodge_harmonic_finrank_eq_betti`: `dim(ker L_q) = β_q(K)` for every `q : ℕ`.
   - `euler_poincare_betti_identity`: `complexEulerChar K = ∑_{q < |ι|} (-1)^q β_q(K)`.
2. **Arbitrary-apex cone acyclicity & hollow-simplex exact Betti numbers:**
   - `cone_complex_betti_acyclic`: signed cone homotopy `(-1)^{|σ_{< i₀}|} ω(insert i₀ σ)` proves
     `β_q(K) = if q = 0 then 1 else 0` for any apex `i₀ : ι` (not restricted to the minimum vertex).
   - `hollowSimplexNerve_betti_exact` and `hollowSphereChart_betti_exact`:
     `β_q(∂Δ^{k+1}) = (if q = 0 then 1 else 0) + (if q = k then 1 else 0)` for all `k, q : ℕ`.
3. **Split exact Mayer–Vietoris loop-birth laws:**
   - `mayerVietoris_h0_connected_exact`: `β₀(K₁ ∪ K₂) = 1`.
   - `mayerVietoris_h1_loop_birth_exact`: `β₁(K₁ ∪ K₂) = β₀(K₁ ∩ K₂) - 1`.
4. **Concrete `∂Δ³ ∪ C₃` Euler-proxy failure witness (`Fin 6`):**
   - `K₁ = ∂Δ³({0,1,2,3}) ∪ C₃({0,4,5})` has `χ(K₁) = 1` yet `β₁(K₁) = 1` and `β₂(K₁) = 1`.
   - Gluing the acyclic edge bridge `K₂ = {{3}, {4}, {3, 4}}` (`χ(K₂) = 1`, `β₀ = 1`, `β_{≥1} = 0`)
     along `K₁ ∩ K₂ = {{3}, {4}}` yields `χ(K₁ ∪ K₂) = 0` (Euler loop proxy `1 - χ = 1`) while the
     true Betti numbers are `β₀ = 1`, `β₁ = 2`, `β₂ = 1`.
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus

open scoped BigOperators
open Finset
open AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall
open AtlasWhitebox.RDT.HigherHomologyRDTBettiWall

noncomputable section

section SimplicialEckmannHodgeBetti

-- =============================================================================
-- Section 1: Abstract Simplicial Complexes, Cochains, Coboundary & Hodge Laplacians
-- =============================================================================

/-- Abstract finite simplicial complex predicate: does not contain `∅` and is downward-closed
under nonempty subsets. -/
def IsSimplicialComplex {ι : Type*} (K : Finset (Finset ι)) : Prop :=
  ∅ ∉ K ∧ ∀ ⦃T S : Finset ι⦄, T ∈ K → S.Nonempty → S ⊆ T → S ∈ K

/-- Union of two simplicial complexes is a simplicial complex. -/
theorem IsSimplicialComplex.union {ι : Type*} [DecidableEq ι]
    {K₁ K₂ : Finset (Finset ι)} (h₁ : IsSimplicialComplex K₁) (h₂ : IsSimplicialComplex K₂) :
    IsSimplicialComplex (K₁ ∪ K₂) := by
  refine ⟨fun h => (Finset.mem_union.mp h).elim h₁.1 h₂.1, fun T S hT hSne hST => ?_⟩
  rcases Finset.mem_union.mp hT with hT₁ | hT₂
  · exact Finset.mem_union_left K₂ (h₁.2 hT₁ hSne hST)
  · exact Finset.mem_union_right K₁ (h₂.2 hT₂ hSne hST)

/-- Intersection of two simplicial complexes is a simplicial complex. -/
theorem IsSimplicialComplex.inter {ι : Type*} [DecidableEq ι]
    {K₁ K₂ : Finset (Finset ι)} (h₁ : IsSimplicialComplex K₁) (h₂ : IsSimplicialComplex K₂) :
    IsSimplicialComplex (K₁ ∩ K₂) := by
  refine ⟨fun h => h₁.1 (Finset.mem_inter.mp h).1, fun T S hT hSne hST => ?_⟩
  rcases Finset.mem_inter.mp hT with ⟨hT₁, hT₂⟩
  exact Finset.mem_inter.mpr ⟨h₁.2 hT₁ hSne hST, h₂.2 hT₂ hSne hST⟩

/-- The Čech nerve `nerveNonemptySimplices U` of any finite cover is a simplicial complex. -/
theorem nerve_isSimplicialComplex {X ι : Type*} [Fintype ι] [DecidableEq ι] (U : ι → Set X) :
    IsSimplicialComplex (nerveNonemptySimplices U) := by
  classical
  refine ⟨?_, fun T S hT hSne hST => ?_⟩
  · simp [nerveNonemptySimplices]
  · simp only [nerveNonemptySimplices, Finset.mem_filter, Finset.mem_univ, true_and] at hT ⊢
    obtain ⟨x, hx⟩ := hT.2
    exact ⟨hSne, x, Set.mem_iInter₂.mpr fun i hi => Set.mem_iInter₂.mp hx i (hST hi)⟩

/-- Real `q`-cochain Euclidean space `C^q(K; ℝ)` indexed by `q`-simplices (`|S| = q + 1`) of `K`. -/
abbrev SimplicialCochain {ι : Type*} (K : Finset (Finset ι)) (q : ℕ) : Type _ :=
  EuclideanSpace ℝ {S : Finset ι // S ∈ K ∧ S.card = q + 1}

/-- The `j`-th codimension-1 face of a `(q + 1)`-simplex `τ` in sorted vertex order. -/
def faceSimplex {ι : Type*} [LinearOrder ι] {K : Finset (Finset ι)}
    (hK : IsSimplicialComplex K) {q : ℕ}
    (τ : {S : Finset ι // S ∈ K ∧ S.card = q + 2}) (j : Fin (q + 2)) :
    {S : Finset ι // S ∈ K ∧ S.card = q + 1} :=
  let v := τ.1.orderEmbOfFin τ.2.2 j
  have hv : v ∈ τ.1 := Finset.orderEmbOfFin_mem τ.1 τ.2.2 j
  have hcard : (τ.1.erase v).card = q + 1 := by rw [Finset.card_erase_of_mem hv, τ.2.2]; omega
  ⟨τ.1.erase v, hK.2 τ.2.1 (Finset.card_pos.mp (by omega)) (Finset.erase_subset v τ.1), hcard⟩

/-- Arbitrary-degree simplicial coboundary operator `d_q : C^q(K; ℝ) → C^{q+1}(K; ℝ)`:
`(d_q ω)(τ) = ∑_{j=0}^{q+1} (-1)^j ω(∂_j τ)`. -/
noncomputable def simplicialCoboundary {ι : Type*} [Fintype ι] [LinearOrder ι]
    (K : Finset (Finset ι)) (hK : IsSimplicialComplex K) (q : ℕ) :
    SimplicialCochain K q →ₗ[ℝ] SimplicialCochain K (q + 1) where
  toFun ω := (EuclideanSpace.equiv _ ℝ).symm fun τ =>
    ∑ j : Fin (q + 2), (-1 : ℝ) ^ (j : ℕ) * ω (faceSimplex hK τ j)
  map_add' _ _ := by ext τ; simp [mul_add, Finset.sum_add_distrib]
  map_smul' _ _ := by ext τ; simp [mul_left_comm, Finset.mul_sum]

/-- Up-Laplacian `L_q^up = d_q^* ∘ d_q : C^q(K; ℝ) → C^q(K; ℝ)`. -/
noncomputable def upLaplacian {ι : Type*} [Fintype ι] [LinearOrder ι]
    (K : Finset (Finset ι)) (hK : IsSimplicialComplex K) (q : ℕ) :
    SimplicialCochain K q →ₗ[ℝ] SimplicialCochain K q :=
  (LinearMap.adjoint (simplicialCoboundary K hK q)).comp (simplicialCoboundary K hK q)

/-- Down-Laplacian `L_q^down = d_{q-1} ∘ d_{q-1}^* : C^q(K; ℝ) → C^q(K; ℝ)` (`0` at `q = 0`). -/
noncomputable def downLaplacian {ι : Type*} [Fintype ι] [LinearOrder ι]
    (K : Finset (Finset ι)) (hK : IsSimplicialComplex K) :
    (q : ℕ) → SimplicialCochain K q →ₗ[ℝ] SimplicialCochain K q
  | 0 => 0
  | q + 1 => (simplicialCoboundary K hK q).comp (LinearMap.adjoint (simplicialCoboundary K hK q))

/-- Total Eckmann–Hodge Laplacian `L_q = L_q^down + L_q^up : C^q(K; ℝ) → C^q(K; ℝ)`. -/
noncomputable def hodgeLaplacian {ι : Type*} [Fintype ι] [LinearOrder ι]
    (K : Finset (Finset ι)) (hK : IsSimplicialComplex K) (q : ℕ) :
    SimplicialCochain K q →ₗ[ℝ] SimplicialCochain K q :=
  downLaplacian K hK q + upLaplacian K hK q

/-- Exact `q`-th real simplicial Betti number `β_q(K) = dim(ker d_q) - dim(range d_{q-1})`. -/
noncomputable def simplicialBetti {ι : Type*} [Fintype ι] [LinearOrder ι]
    (K : Finset (Finset ι)) (hK : IsSimplicialComplex K) : ℕ → ℕ
  | 0 => Module.finrank ℝ (LinearMap.ker (simplicialCoboundary K hK 0))
  | q + 1 =>
      Module.finrank ℝ (LinearMap.ker (simplicialCoboundary K hK (q + 1))) -
        Module.finrank ℝ (LinearMap.range (simplicialCoboundary K hK q))

/-- Dimension of the `q`-cochain space equals the combinatorial `f`-vector entry `complexFVec K q`. -/
theorem simplicialCochain_finrank_eq_complexFVec {ι : Type*} [Fintype ι] [LinearOrder ι]
    (K : Finset (Finset ι)) (q : ℕ) :
    Module.finrank ℝ (SimplicialCochain K q) = complexFVec K q := by
  have heq : Module.finrank ℝ (SimplicialCochain K q) =
      Fintype.card {S : Finset ι // S ∈ K ∧ S.card = q + 1} := by
    rw [(EuclideanSpace.equiv {S : Finset ι // S ∈ K ∧ S.card = q + 1} ℝ).finrank_eq,
      Module.finrank_pi]
  rw [heq]
  unfold complexFVec
  rw [Fintype.card_subtype]
  congr 1
  ext S
  simp

-- =============================================================================
-- Section 2: Order-Embedding Helpers & Arbitrary-Degree Cochain Identity d² = 0
-- =============================================================================

private lemma strictMono_eq_of_range_eq {ι : Type*} [LinearOrder ι] {n : ℕ}
    {f g : Fin n → ι} (hf : StrictMono f) (hg : StrictMono g)
    (hrange : ∀ x, (∃ i, f i = x) ↔ (∃ i, g i = x)) :
    f = g := by
  funext i
  induction hval : i.val using Nat.strong_induction_on generalizing i with
  | h m ih =>
    subst hval
    have hle1 : g i ≤ f i := by
      obtain ⟨k, hk⟩ := (hrange (f i)).mp ⟨i, rfl⟩
      rw [← hk]
      apply hg.monotone
      by_contra hlt
      push Not at hlt
      have hfk : f k = g k := ih k.val hlt k rfl
      have : f k < f i := hf hlt
      rw [hfk, hk] at this
      exact lt_irrefl _ this
    have hle2 : f i ≤ g i := by
      obtain ⟨k, hk⟩ := (hrange (g i)).mpr ⟨i, rfl⟩
      rw [← hk]
      apply hf.monotone
      by_contra hlt
      push Not at hlt
      have hgk : f k = g k := ih k.val hlt k rfl
      have : g k < g i := hg hlt
      rw [← hgk, hk] at this
      exact lt_irrefl _ this
    exact le_antisymm hle2 hle1

private lemma orderEmbOfFin_erase_eq {ι : Type*} [LinearOrder ι] {s : Finset ι} {n : ℕ}
    (hs : s.card = n + 1) (j : Fin (n + 1)) :
    let v := s.orderEmbOfFin hs j
    have hv : v ∈ s := Finset.orderEmbOfFin_mem s hs j
    have hcard : (s.erase v).card = n := by rw [Finset.card_erase_of_mem hv, hs]; omega
    ∀ i : Fin n, (s.erase v).orderEmbOfFin hcard i = s.orderEmbOfFin hs (j.succAbove i) := by
  intro v hv hcard
  have hfn : (s.erase v).orderEmbOfFin hcard = fun i : Fin n => s.orderEmbOfFin hs (j.succAbove i) := by
    apply strictMono_eq_of_range_eq (Finset.orderEmbOfFin _ hcard).strictMono
    · exact (Finset.orderEmbOfFin s hs).strictMono.comp (Fin.strictMono_succAbove j)
    · intro x
      constructor
      · rintro ⟨i, hi⟩
        have hmem := Finset.orderEmbOfFin_mem (s.erase v) hcard i
        rw [hi] at hmem
        obtain ⟨hnev, hxs⟩ := Finset.mem_erase.mp hmem
        have hrange := Finset.range_orderEmbOfFin s hs
        have hxmem : x ∈ Set.range (s.orderEmbOfFin hs) := by rw [hrange]; exact hxs
        obtain ⟨k, hk⟩ := hxmem
        have hkj : k ≠ j := fun h => hnev (by rw [← hk, h])
        obtain ⟨r, rfl⟩ := Fin.exists_succAbove_eq hkj
        exact ⟨r, hk⟩
      · rintro ⟨i, hi⟩
        have hmem_s := Finset.orderEmbOfFin_mem s hs (j.succAbove i)
        have hne : s.orderEmbOfFin hs (j.succAbove i) ≠ v := fun h =>
          Fin.succAbove_ne j i ((s.orderEmbOfFin hs).injective h)
        have hmem_er : s.orderEmbOfFin hs (j.succAbove i) ∈ s.erase v :=
          Finset.mem_erase.mpr ⟨hne, hmem_s⟩
        have hrange := Finset.range_orderEmbOfFin (s.erase v) hcard
        have hxmem : s.orderEmbOfFin hs (j.succAbove i) ∈ Set.range ((s.erase v).orderEmbOfFin hcard) := by
          rw [hrange]; exact hmem_er
        rw [← hi]
        exact hxmem
  intro i
  exact congrFun hfn i

private def cosimplicialSwap {q : ℕ} (p : Fin (q + 3) × Fin (q + 2)) :
    Fin (q + 3) × Fin (q + 2) :=
  if h : p.2.val < p.1.val then
    (⟨p.2.val, by omega⟩, ⟨p.1.val - 1, by omega⟩)
  else
    (⟨p.2.val + 1, by omega⟩, ⟨p.1.val, by omega⟩)

private lemma cosimplicialSwap_involutive {q : ℕ} (p : Fin (q + 3) × Fin (q + 2)) :
    cosimplicialSwap (cosimplicialSwap p) = p := by
  rcases p with ⟨j, i⟩
  unfold cosimplicialSwap
  split_ifs with h1 h2 h3
  · dsimp only at h1 h2; omega
  · dsimp only at h1 h2; exact Prod.ext (Fin.ext (by dsimp only; omega)) (Fin.ext rfl)
  · dsimp only at h1 h3; exact Prod.ext (Fin.ext rfl) (Fin.ext (by dsimp only; omega))
  · dsimp only at h1 h3; omega

private lemma cosimplicialSwap_face_eq {ι : Type*} [LinearOrder ι] {K : Finset (Finset ι)}
    (hK : IsSimplicialComplex K) {q : ℕ}
    (τ : {S : Finset ι // S ∈ K ∧ S.card = q + 3})
    (p : Fin (q + 3) × Fin (q + 2)) :
    faceSimplex hK (faceSimplex hK τ (cosimplicialSwap p).1) (cosimplicialSwap p).2 =
      faceSimplex hK (faceSimplex hK τ p.1) p.2 := by
  rcases p with ⟨j, i⟩
  apply Subtype.ext
  have hface : ∀ (a : Fin (q + 3)) (b : Fin (q + 2)),
      (faceSimplex hK (faceSimplex hK τ a) b).1 =
        (τ.1.erase (τ.1.orderEmbOfFin τ.2.2 a)).erase
          (τ.1.orderEmbOfFin τ.2.2 (a.succAbove b)) := fun a b => by
    change ((faceSimplex hK τ a).1.erase
      ((faceSimplex hK τ a).1.orderEmbOfFin (faceSimplex hK τ a).2.2 b)) = _
    have h1 := orderEmbOfFin_erase_eq τ.2.2 a b
    change (τ.1.erase (τ.1.orderEmbOfFin τ.2.2 a)).erase
      ((τ.1.erase (τ.1.orderEmbOfFin τ.2.2 a)).orderEmbOfFin _ b) = _
    rw [h1]
  rw [hface, hface]
  unfold cosimplicialSwap
  split_ifs with hlt
  · dsimp only at hlt
    have hsucc1 : j.succAbove i = ⟨i.val, by omega⟩ := by
      unfold Fin.succAbove
      have hcast : i.castSucc < j := hlt
      simp only [hcast, ↓reduceIte]; rfl
    have hsucc2 : (⟨i.val, by omega⟩ : Fin (q + 3)).succAbove ⟨j.val - 1, by omega⟩ = j := by
      unfold Fin.succAbove
      have hnot : ¬ (⟨j.val - 1, by omega⟩ : Fin (q + 2)).castSucc < (⟨i.val, by omega⟩ : Fin (q + 3)) := by
        show ¬ (j.val - 1 < i.val); omega
      simp only [hnot, ↓reduceIte]
      ext; show j.val - 1 + 1 = j.val; omega
    rw [hsucc1, hsucc2, Finset.erase_right_comm]
  · dsimp only at hlt
    have hsucc1 : j.succAbove i = ⟨i.val + 1, by omega⟩ := by
      unfold Fin.succAbove
      have hnot : ¬ i.castSucc < j := hlt
      simp only [hnot, ↓reduceIte]; rfl
    have hsucc2 : (⟨i.val + 1, by omega⟩ : Fin (q + 3)).succAbove ⟨j.val, by omega⟩ = j := by
      unfold Fin.succAbove
      have hcast : (⟨j.val, by omega⟩ : Fin (q + 2)).castSucc < (⟨i.val + 1, by omega⟩ : Fin (q + 3)) := by
        show j.val < i.val + 1; omega
      simp only [hcast, ↓reduceIte]
      ext; rfl
    rw [hsucc1, hsucc2, Finset.erase_right_comm]

private lemma cosimplicialSwap_sign {q : ℕ} (p : Fin (q + 3) × Fin (q + 2)) :
    (-1 : ℝ) ^ ((cosimplicialSwap p).1.val + (cosimplicialSwap p).2.val) =
      -((-1 : ℝ) ^ (p.1.val + p.2.val)) := by
  rcases p with ⟨j, i⟩
  unfold cosimplicialSwap
  dsimp only
  split_ifs with hlt
  · have hsum : j.val + i.val = (i.val + (j.val - 1)) + 1 := by omega
    rw [hsum, pow_succ]; ring
  · have hsum : i.val + 1 + j.val = (j.val + i.val) + 1 := by omega
    rw [hsum, pow_succ]; ring

/-- **Arbitrary-degree cochain complex identity (`d_{q+1} ∘ d_q = 0`):**
for every finite simplicial complex `K` and degree `q : ℕ`, successive coboundary maps compose
to zero. -/
theorem simplicialCoboundary_comp_zero {ι : Type*} [Fintype ι] [LinearOrder ι]
    (K : Finset (Finset ι)) (hK : IsSimplicialComplex K) (q : ℕ) :
    (simplicialCoboundary K hK (q + 1)).comp (simplicialCoboundary K hK q) = 0 := by
  ext ω τ
  simp only [LinearMap.comp_apply, LinearMap.zero_apply]
  change (∑ j : Fin (q + 3), (-1 : ℝ) ^ (j : ℕ) *
      (∑ i : Fin (q + 2), (-1 : ℝ) ^ (i : ℕ) * ω (faceSimplex hK (faceSimplex hK τ j) i))) = 0
  have hexp : (∑ j : Fin (q + 3), (-1 : ℝ) ^ (j : ℕ) *
      (∑ i : Fin (q + 2), (-1 : ℝ) ^ (i : ℕ) * ω (faceSimplex hK (faceSimplex hK τ j) i))) =
      ∑ p : Fin (q + 3) × Fin (q + 2),
        (-1 : ℝ) ^ (p.1.val + p.2.val) * ω (faceSimplex hK (faceSimplex hK τ p.1) p.2) := by
    rw [Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [pow_add]; ring
  rw [hexp]
  let f : Fin (q + 3) × Fin (q + 2) → ℝ := fun p =>
    (-1 : ℝ) ^ (p.1.val + p.2.val) * ω (faceSimplex hK (faceSimplex hK τ p.1) p.2)
  have hbij : ∑ p : Fin (q + 3) × Fin (q + 2), f (cosimplicialSwap p) =
      ∑ p : Fin (q + 3) × Fin (q + 2), f p :=
    Fintype.sum_bijective cosimplicialSwap
      (Function.Involutive.bijective cosimplicialSwap_involutive) _ _ fun _ => rfl
  have hneg : ∀ p, f (cosimplicialSwap p) = -f p := fun p => by
    dsimp only [f]
    rw [cosimplicialSwap_face_eq hK τ p, cosimplicialSwap_sign p]; ring
  have hsum_neg : ∑ p : Fin (q + 3) × Fin (q + 2), f (cosimplicialSwap p) =
      -(∑ p : Fin (q + 3) × Fin (q + 2), f p) := by
    rw [← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl fun p _ => hneg p
  linarith

/-- Coboundary image inclusion `range d_q ≤ ker d_{q+1}` for all `q : ℕ`. -/
theorem simplicialCoboundary_range_le_ker {ι : Type*} [Fintype ι] [LinearOrder ι]
    (K : Finset (Finset ι)) (hK : IsSimplicialComplex K) (q : ℕ) :
    LinearMap.range (simplicialCoboundary K hK q) ≤
      LinearMap.ker (simplicialCoboundary K hK (q + 1)) :=
  LinearMap.range_le_ker_iff.mpr (simplicialCoboundary_comp_zero K hK q)

-- =============================================================================
-- Section 3: Eckmann–Hodge Harmonic Kernel Theorem & Euler–Poincaré Identity
-- =============================================================================

/-- Degree-0 Eckmann–Hodge kernel characterization: `ker L₀ = ker d₀`. -/
theorem hodgeLaplacian_ker_eq_zero {ι : Type*} [Fintype ι] [LinearOrder ι]
    (K : Finset (Finset ι)) (hK : IsSimplicialComplex K) :
    LinearMap.ker (hodgeLaplacian K hK 0) =
      LinearMap.ker (simplicialCoboundary K hK 0) := by
  ext ω
  simp only [LinearMap.mem_ker, hodgeLaplacian, downLaplacian, zero_add, upLaplacian,
    LinearMap.comp_apply]
  constructor
  · intro h
    have hinner : inner ℝ (simplicialCoboundary K hK 0 ω) (simplicialCoboundary K hK 0 ω) = 0 := by
      rw [← LinearMap.adjoint_inner_left, h, inner_zero_left]
    exact inner_self_eq_zero.mp hinner
  · intro h
    rw [h, map_zero]

/-- Degree-`(q + 1)` Eckmann–Hodge kernel characterization:
`ker L_{q+1} = ker d_{q+1} ⊓ (range d_q)ᗮ`. -/
theorem hodgeLaplacian_ker_eq_succ {ι : Type*} [Fintype ι] [LinearOrder ι]
    (K : Finset (Finset ι)) (hK : IsSimplicialComplex K) (q : ℕ) :
    LinearMap.ker (hodgeLaplacian K hK (q + 1)) =
      LinearMap.ker (simplicialCoboundary K hK (q + 1)) ⊓
        (LinearMap.range (simplicialCoboundary K hK q))ᗮ := by
  ext ω
  simp only [LinearMap.mem_ker, Submodule.mem_inf, Submodule.mem_orthogonal,
    LinearMap.mem_range, hodgeLaplacian, downLaplacian, upLaplacian,
    LinearMap.add_apply, LinearMap.comp_apply]
  constructor
  · intro h
    have hsum :
        inner ℝ (LinearMap.adjoint (simplicialCoboundary K hK q) ω)
          (LinearMap.adjoint (simplicialCoboundary K hK q) ω) +
        inner ℝ (simplicialCoboundary K hK (q + 1) ω) (simplicialCoboundary K hK (q + 1) ω) = 0 := by
      have h1 : inner ℝ (simplicialCoboundary K hK q
          (LinearMap.adjoint (simplicialCoboundary K hK q) ω)) ω =
          inner ℝ (LinearMap.adjoint (simplicialCoboundary K hK q) ω)
            (LinearMap.adjoint (simplicialCoboundary K hK q) ω) := by
        rw [← LinearMap.adjoint_inner_right]
      have h2 : inner ℝ (LinearMap.adjoint (simplicialCoboundary K hK (q + 1))
          (simplicialCoboundary K hK (q + 1) ω)) ω =
          inner ℝ (simplicialCoboundary K hK (q + 1) ω) (simplicialCoboundary K hK (q + 1) ω) := by
        rw [LinearMap.adjoint_inner_left]
      rw [← h1, ← h2, ← inner_add_left, h, inner_zero_left]
    have hnn1 : 0 ≤ inner ℝ (LinearMap.adjoint (simplicialCoboundary K hK q) ω)
        (LinearMap.adjoint (simplicialCoboundary K hK q) ω) := real_inner_self_nonneg
    have hnn2 : 0 ≤ inner ℝ (simplicialCoboundary K hK (q + 1) ω)
        (simplicialCoboundary K hK (q + 1) ω) := real_inner_self_nonneg
    have hup0 : inner ℝ (simplicialCoboundary K hK (q + 1) ω)
        (simplicialCoboundary K hK (q + 1) ω) = 0 := by linarith
    have hadj0 : inner ℝ (LinearMap.adjoint (simplicialCoboundary K hK q) ω)
        (LinearMap.adjoint (simplicialCoboundary K hK q) ω) = 0 := by linarith
    have hker_up : simplicialCoboundary K hK (q + 1) ω = 0 :=
      inner_self_eq_zero.mp hup0
    have hker_adj : LinearMap.adjoint (simplicialCoboundary K hK q) ω = 0 :=
      inner_self_eq_zero.mp hadj0
    refine ⟨hker_up, ?_⟩
    rintro _ ⟨η, rfl⟩
    rw [← LinearMap.adjoint_inner_right, hker_adj, inner_zero_right]
  · rintro ⟨hup, horth⟩
    have hadj : LinearMap.adjoint (simplicialCoboundary K hK q) ω = 0 := by
      apply ext_inner_left ℝ
      intro η
      rw [LinearMap.adjoint_inner_right, inner_zero_right]
      exact horth (simplicialCoboundary K hK q η) ⟨η, rfl⟩
    rw [hadj, hup, map_zero, map_zero, add_zero]

/-- **Discrete Eckmann–Hodge Theorem (`hodge_harmonic_finrank_eq_betti`):**
for every finite simplicial complex `K` and every degree `q : ℕ`, the dimension of the harmonic
space `ker (hodgeLaplacian K hK q)` equals the exact simplicial Betti number `simplicialBetti K hK q`. -/
theorem hodge_harmonic_finrank_eq_betti {ι : Type*} [Fintype ι] [LinearOrder ι]
    (K : Finset (Finset ι)) (hK : IsSimplicialComplex K) (q : ℕ) :
    Module.finrank ℝ (LinearMap.ker (hodgeLaplacian K hK q)) = simplicialBetti K hK q := by
  cases q with
  | zero =>
    rw [hodgeLaplacian_ker_eq_zero K hK]
    rfl
  | succ q =>
    rw [hodgeLaplacian_ker_eq_succ K hK q]
    simp only [simplicialBetti]
    set A := LinearMap.range (simplicialCoboundary K hK q)
    set B := LinearMap.ker (simplicialCoboundary K hK (q + 1))
    have hAB : A ≤ B := simplicialCoboundary_range_le_ker K hK q
    have hsup : A ⊔ (B ⊓ Aᗮ) = B := by
      apply le_antisymm
      · exact sup_le hAB inf_le_left
      · intro x hxB
        have hmem : x ∈ A ⊔ Aᗮ := by
          rw [Submodule.sup_orthogonal_of_hasOrthogonalProjection]; trivial
        obtain ⟨a, ha, c, hc, rfl⟩ := Submodule.mem_sup.mp hmem
        have hcB : c ∈ B := by
          have := B.sub_mem hxB (hAB ha)
          simpa using this
        exact Submodule.mem_sup.mpr ⟨a, ha, c, ⟨hcB, hc⟩, rfl⟩
    have hinf : A ⊓ (B ⊓ Aᗮ) = ⊥ := by
      rw [eq_bot_iff]
      intro x ⟨hxA, _, hxOrth⟩
      have : x ∈ A ⊓ Aᗮ := ⟨hxA, hxOrth⟩
      rw [Submodule.inf_orthogonal_eq_bot] at this
      exact this
    have hdim := Submodule.finrank_sup_add_finrank_inf_eq A (B ⊓ Aᗮ)
    rw [hsup, hinf, finrank_bot, add_zero] at hdim
    omega

/-- All simplicial Betti numbers vanish at degrees `q ≥ Fintype.card ι`. -/
theorem simplicialBetti_eq_zero_of_card_le {ι : Type*} [Fintype ι] [LinearOrder ι]
    (K : Finset (Finset ι)) (hK : IsSimplicialComplex K) {q : ℕ} (hq : Fintype.card ι ≤ q) :
    simplicialBetti K hK q = 0 := by
  have hf0 : complexFVec K q = 0 := by
    unfold complexFVec
    rw [Finset.card_eq_zero, Finset.eq_empty_iff_forall_notMem]
    intro S hS
    have hcard := (Finset.mem_filter.mp hS).2
    have hle := Finset.card_le_univ S
    omega
  have hdim0 : Module.finrank ℝ (SimplicialCochain K q) = 0 := by
    rw [simplicialCochain_finrank_eq_complexFVec, hf0]
  have hker0 : Module.finrank ℝ (LinearMap.ker (simplicialCoboundary K hK q)) = 0 :=
    Nat.eq_zero_of_le_zero (hdim0 ▸ Submodule.finrank_le _)
  cases q with
  | zero => exact hker0
  | succ q =>
    simp only [simplicialBetti]
    rw [hker0, Nat.zero_sub]

/-- **Euler–Poincaré Betti Identity (`euler_poincare_betti_identity`):**
for every finite simplicial complex `K`, the alternating `f`-vector sum `complexEulerChar K`
equals the alternating sum of exact simplicial Betti numbers `∑_{q < |ι|} (-1)^q β_q(K)`. -/
theorem euler_poincare_betti_identity {ι : Type*} [Fintype ι] [LinearOrder ι]
    (K : Finset (Finset ι)) (hK : IsSimplicialComplex K) :
    complexEulerChar K =
      ∑ q ∈ Finset.range (Fintype.card ι), (-1 : ℤ) ^ q * (simplicialBetti K hK q : ℤ) := by
  rw [complexEulerChar_eq_alternating_fVec]
  set N := Fintype.card ι
  let c : ℕ → ℕ := fun q => Module.finrank ℝ (SimplicialCochain K q)
  let z : ℕ → ℕ := fun q => Module.finrank ℝ (LinearMap.ker (simplicialCoboundary K hK q))
  let b : ℕ → ℕ := fun q => Module.finrank ℝ (LinearMap.range (simplicialCoboundary K hK q))
  have hrn : ∀ q, b q + z q = c q := fun q =>
    LinearMap.finrank_range_add_finrank_ker (simplicialCoboundary K hK q)
  have hble : ∀ q, b q ≤ z (q + 1) := fun q =>
    Submodule.finrank_mono (simplicialCoboundary_range_le_ker K hK q)
  have hcf : ∀ q, c q = complexFVec K q := fun q =>
    simplicialCochain_finrank_eq_complexFVec K q
  have htelescope : ∀ m : ℕ, 1 ≤ m →
      ∑ q ∈ Finset.range m, (-1 : ℤ) ^ q * (simplicialBetti K hK q : ℤ) =
        (∑ q ∈ Finset.range m, (-1 : ℤ) ^ q * (c q : ℤ)) -
          (-1 : ℤ) ^ (m - 1) * (b (m - 1) : ℤ) := by
    intro m hm
    induction m with
    | zero => omega
    | succ m ih =>
      cases m with
      | zero =>
        rw [zero_add, Finset.sum_range_one, Finset.sum_range_one]
        simp only [pow_zero, one_mul, Nat.sub_self]
        have h0 := hrn 0
        have hbetti0 : simplicialBetti K hK 0 = z 0 := rfl
        rw [hbetti0]
        omega
      | succ k =>
        rw [Finset.sum_range_succ (n := k + 1), Finset.sum_range_succ (n := k + 1), ih (by omega)]
        have hbetti : (simplicialBetti K hK (k + 1) : ℤ) = (z (k + 1) : ℤ) - (b k : ℤ) := by
          simp only [simplicialBetti]
          exact Nat.cast_sub (hble k)
        have hrnk : (b (k + 1) : ℤ) + (z (k + 1) : ℤ) = (c (k + 1) : ℤ) := by
          exact_mod_cast hrn (k + 1)
        simp only [Nat.add_sub_cancel]
        rw [hbetti, pow_succ (-1 : ℤ) k, ← hrnk]
        ring
  cases hN : N with
  | zero => simp
  | succ m =>
    have htele := htelescope (m + 1) (by omega)
    have hbm : b m = 0 := by
      have hf0 : complexFVec K (m + 1) = 0 := by
        unfold complexFVec
        rw [Finset.card_eq_zero, Finset.eq_empty_iff_forall_notMem]
        intro S hS
        have hcard := (Finset.mem_filter.mp hS).2
        have hle : S.card ≤ m + 1 := hN ▸ Finset.card_le_univ S
        omega
      have hdim0 : Module.finrank ℝ (SimplicialCochain K (m + 1)) = 0 := by
        rw [simplicialCochain_finrank_eq_complexFVec, hf0]
      exact Nat.eq_zero_of_le_zero (hdim0 ▸ Submodule.finrank_le _)
    simp only [Nat.add_sub_cancel] at htele
    rw [hbm, Nat.cast_zero, mul_zero, sub_zero] at htele
    rw [htele]
    exact Finset.sum_congr rfl fun q _ => by rw [hcf q]

-- =============================================================================
-- Section 4: Arbitrary-Apex Cone Acyclicity & Exact Hollow-Simplex Betti Numbers
-- =============================================================================

/-- Signed cone homotopy `h_q : C^{q+1}(K; ℝ) → C^q(K; ℝ)` for an arbitrary cone apex `i₀ : ι`:
`(h_q ω)(σ) = (-1)^{|{v ∈ σ | v < i₀}|} ω(insert i₀ σ)` if `i₀ ∉ σ`, and `0` if `i₀ ∈ σ`. -/
noncomputable def coneHomotopy {ι : Type*} [Fintype ι] [LinearOrder ι]
    {K : Finset (Finset ι)} (i₀ : ι) (hcone : ∀ S ∈ K, insert i₀ S ∈ K) (q : ℕ) :
    SimplicialCochain K (q + 1) →ₗ[ℝ] SimplicialCochain K q where
  toFun ω := (EuclideanSpace.equiv _ ℝ).symm fun σ =>
    if hmem : i₀ ∈ σ.1 then 0
    else
      have hcard : (insert i₀ σ.1).card = q + 2 := by
        rw [Finset.card_insert_of_notMem hmem, σ.2.2]
      (-1 : ℝ) ^ ((σ.1.filter (· < i₀)).card) *
        ω ⟨insert i₀ σ.1, hcone σ.1 σ.2.1, hcard⟩
  map_add' ω₁ ω₂ := by
    ext σ
    change (if hmem : i₀ ∈ σ.1 then (0 : ℝ) else
        (-1 : ℝ) ^ ((σ.1.filter (· < i₀)).card) * (ω₁ _ + ω₂ _)) =
      (if hmem : i₀ ∈ σ.1 then (0 : ℝ) else (-1 : ℝ) ^ ((σ.1.filter (· < i₀)).card) * ω₁ _) +
      (if hmem : i₀ ∈ σ.1 then (0 : ℝ) else (-1 : ℝ) ^ ((σ.1.filter (· < i₀)).card) * ω₂ _)
    split_ifs <;> ring
  map_smul' r ω := by
    ext σ
    change (if hmem : i₀ ∈ σ.1 then (0 : ℝ) else
        (-1 : ℝ) ^ ((σ.1.filter (· < i₀)).card) * (r * ω _)) =
      r * (if hmem : i₀ ∈ σ.1 then (0 : ℝ) else (-1 : ℝ) ^ ((σ.1.filter (· < i₀)).card) * ω _)
    split_ifs <;> ring

private lemma orderEmbOfFin_lt_iff {ι : Type*} [LinearOrder ι] {s : Finset ι} {n : ℕ}
    (hs : s.card = n) (i₀ : ι) (r : Fin n) :
    s.orderEmbOfFin hs r < i₀ ↔ r.val < (s.filter (· < i₀)).card := by
  set p := (s.filter (· < i₀)).card
  have hcard_eq : (Finset.univ.filter fun j : Fin n => s.orderEmbOfFin hs j < i₀).card = p := by
    have himg : (Finset.univ.filter fun j : Fin n => s.orderEmbOfFin hs j < i₀).image
        (s.orderEmbOfFin hs) = s.filter (· < i₀) := by
      ext x
      simp only [Finset.mem_image, Finset.mem_filter, Finset.mem_univ, true_and]
      constructor
      · rintro ⟨j, hj, rfl⟩
        exact ⟨Finset.orderEmbOfFin_mem s hs j, hj⟩
      · rintro ⟨hxs, hxlt⟩
        have hrange := Finset.range_orderEmbOfFin s hs
        have hxmem : x ∈ Set.range (s.orderEmbOfFin hs) := by rw [hrange]; exact hxs
        obtain ⟨j, hj⟩ := hxmem
        exact ⟨j, hj.symm ▸ hxlt, hj⟩
    rw [show p = (s.filter (· < i₀)).card from rfl, ← himg,
      Finset.card_image_of_injective _ (s.orderEmbOfFin hs).injective]
  constructor
  · intro hlt
    by_contra hge
    push Not at hge
    have hsub : (Finset.univ.filter fun j : Fin n => j.val ≤ r.val) ⊆
        (Finset.univ.filter fun j : Fin n => s.orderEmbOfFin hs j < i₀) := by
      intro j hj
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hj ⊢
      exact lt_of_le_of_lt ((s.orderEmbOfFin hs).monotone hj) hlt
    have hcard_le := Finset.card_le_card hsub
    have hcard_left : (Finset.univ.filter fun j : Fin n => j.val ≤ r.val).card = r.val + 1 := by
      have hbij : (Finset.univ.filter fun j : Fin n => j.val ≤ r.val).card =
          (Finset.range (r.val + 1)).card :=
        Finset.card_bij (fun j _ => j.val)
          (fun j hj => Finset.mem_range.mpr (by
            have := (Finset.mem_filter.mp hj).2; omega))
          (fun _ _ _ _ h => Fin.ext h)
          (fun k hk => ⟨⟨k, by have := Finset.mem_range.mp hk; have := r.isLt; omega⟩,
            Finset.mem_filter.mpr ⟨Finset.mem_univ _, by
              have := Finset.mem_range.mp hk; dsimp only; omega⟩, rfl⟩)
      rw [hbij, Finset.card_range]
    rw [hcard_eq, hcard_left] at hcard_le
    omega
  · intro hrlt
    by_contra hnotlt
    have hsub : (Finset.univ.filter fun j : Fin n => s.orderEmbOfFin hs j < i₀) ⊆
        (Finset.univ.filter fun j : Fin n => j.val < r.val) := by
      intro j hj
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hj ⊢
      by_contra hge
      push Not at hge
      exact hnotlt (lt_of_le_of_lt ((s.orderEmbOfFin hs).monotone hge) hj)
    have hcard_le := Finset.card_le_card hsub
    have hcard_right : (Finset.univ.filter fun j : Fin n => j.val < r.val).card = r.val := by
      have hbij : (Finset.univ.filter fun j : Fin n => j.val < r.val).card =
          (Finset.range r.val).card :=
        Finset.card_bij (fun j _ => j.val)
          (fun j hj => Finset.mem_range.mpr (Finset.mem_filter.mp hj).2)
          (fun _ _ _ _ h => Fin.ext h)
          (fun k hk => ⟨⟨k, by have := Finset.mem_range.mp hk; have := r.isLt; omega⟩,
            Finset.mem_filter.mpr ⟨Finset.mem_univ _, Finset.mem_range.mp hk⟩, rfl⟩)
      rw [hbij, Finset.card_range]
    rw [hcard_eq, hcard_right] at hcard_le
    omega

private lemma orderEmbOfFin_insert_eq {ι : Type*} [LinearOrder ι] {s : Finset ι} {n : ℕ}
    (hs : s.card = n) {i₀ : ι} (hi₀ : i₀ ∉ s) :
    let p := (s.filter (· < i₀)).card
    have hp : p ≤ n := hs ▸ Finset.card_filter_le s (· < i₀)
    have hcard : (insert i₀ s).card = n + 1 := by rw [Finset.card_insert_of_notMem hi₀, hs]
    ∀ j : Fin (n + 1),
      (insert i₀ s).orderEmbOfFin hcard j =
        if hlt : j.val < p then s.orderEmbOfFin hs ⟨j.val, by omega⟩
        else if heq : j.val = p then i₀
        else s.orderEmbOfFin hs ⟨j.val - 1, by have := j.isLt; omega⟩ := by
  intro p hp hcard
  let g : Fin (n + 1) → ι := fun j =>
    if hlt : j.val < p then s.orderEmbOfFin hs ⟨j.val, by have := j.isLt; omega⟩
    else if heq : j.val = p then i₀
    else s.orderEmbOfFin hs ⟨j.val - 1, by have := j.isLt; omega⟩
  have hgt_i0 : ∀ r : Fin n, p ≤ r.val → i₀ < s.orderEmbOfFin hs r := fun r hr => by
    have hnotlt : ¬ s.orderEmbOfFin hs r < i₀ := by
      rw [orderEmbOfFin_lt_iff hs i₀ r]; omega
    have hne : s.orderEmbOfFin hs r ≠ i₀ := fun h =>
      hi₀ (h ▸ Finset.orderEmbOfFin_mem s hs r)
    exact lt_of_le_of_ne (le_of_not_gt hnotlt) hne.symm
  have hg_mono : StrictMono g := by
    intro a b hab
    have habv : a.val < b.val := hab
    have ha_lt := a.isLt
    have hb_lt := b.isLt
    dsimp only [g]
    split_ifs with h1 h2 h3 h4 h5 h6
    · exact (s.orderEmbOfFin hs).strictMono (show (⟨a.val, by omega⟩ : Fin n) < ⟨b.val, by omega⟩ from habv)
    · exact (orderEmbOfFin_lt_iff hs i₀ ⟨a.val, by omega⟩).mpr h1
    · exact (s.orderEmbOfFin hs).strictMono (show (⟨a.val, by omega⟩ : Fin n) < ⟨b.val - 1, by omega⟩ by
        show a.val < b.val - 1; omega)
    · omega
    · omega
    · exact hgt_i0 ⟨b.val - 1, by omega⟩ (by show p ≤ b.val - 1; omega)
    · omega
    · omega
    · exact (s.orderEmbOfFin hs).strictMono (show (⟨a.val - 1, by omega⟩ : Fin n) < ⟨b.val - 1, by omega⟩ by
        show a.val - 1 < b.val - 1; omega)
  have hfn : (insert i₀ s).orderEmbOfFin hcard = g := by
    apply strictMono_eq_of_range_eq (Finset.orderEmbOfFin _ hcard).strictMono hg_mono
    intro x
    constructor
    · rintro ⟨j, hj⟩
      have hmem := Finset.orderEmbOfFin_mem (insert i₀ s) hcard j
      rw [hj] at hmem
      rcases Finset.mem_insert.mp hmem with hxi | hxs
      · refine ⟨⟨p, by omega⟩, ?_⟩
        dsimp only [g]; simp [hxi]
      · have hrange := Finset.range_orderEmbOfFin s hs
        have hxmem : x ∈ Set.range (s.orderEmbOfFin hs) := by rw [hrange]; exact hxs
        obtain ⟨r, hr_eq⟩ := hxmem
        by_cases hr : r.val < p
        · refine ⟨⟨r.val, by omega⟩, ?_⟩
          dsimp only [g]; simp [hr, hr_eq]
        · refine ⟨⟨r.val + 1, by omega⟩, ?_⟩
          have h1 : ¬ r.val + 1 < p := by omega
          have h2 : ¬ r.val + 1 = p := by omega
          dsimp only [g]; simp [h1, h2, hr_eq]
    · rintro ⟨j, hj⟩
      have hmem : g j ∈ insert i₀ s := by
        dsimp only [g]
        split_ifs
        · exact Finset.mem_insert_of_mem (Finset.orderEmbOfFin_mem s hs _)
        · exact Finset.mem_insert_self i₀ s
        · exact Finset.mem_insert_of_mem (Finset.orderEmbOfFin_mem s hs _)
      have hrange := Finset.range_orderEmbOfFin (insert i₀ s) hcard
      have hxmem : x ∈ Set.range ((insert i₀ s).orderEmbOfFin hcard) := by
        rw [hrange, ← hj]; exact hmem
      exact hxmem
  intro j
  exact congrFun hfn j

private lemma coneHomotopy_identity {ι : Type*} [Fintype ι] [LinearOrder ι]
    {K : Finset (Finset ι)} (hK : IsSimplicialComplex K)
    (i₀ : ι) (hcone : ∀ S ∈ K, insert i₀ S ∈ K) (q : ℕ)
    (ω : SimplicialCochain K (q + 1)) :
    simplicialCoboundary K hK q (coneHomotopy i₀ hcone q ω) +
      coneHomotopy i₀ hcone (q + 1) (simplicialCoboundary K hK (q + 1) ω) = ω := by
  ext σ
  simp only [PiLp.add_apply]
  by_cases hi₀ : i₀ ∈ σ.1
  · -- Subcase A: i₀ ∈ σ. Second term vanishes; only j with σ_j = i₀ survives in first term.
    have hterm2 : coneHomotopy i₀ hcone (q + 1) (simplicialCoboundary K hK (q + 1) ω) σ = 0 := by
      change (if hmem : i₀ ∈ σ.1 then (0 : ℝ) else _) = 0
      simp [hi₀]
    rw [hterm2, add_zero]
    change (∑ j : Fin (q + 2), (-1 : ℝ) ^ (j : ℕ) *
      (coneHomotopy i₀ hcone q ω) (faceSimplex hK σ j)) = ω σ
    have hrange := Finset.range_orderEmbOfFin σ.1 σ.2.2
    have hi0_rng : i₀ ∈ Set.range (σ.1.orderEmbOfFin σ.2.2) := by rw [hrange]; exact hi₀
    obtain ⟨j₀, hj₀⟩ := hi0_rng
    rw [Finset.sum_eq_single j₀]
    · have hnotmem : i₀ ∉ (faceSimplex hK σ j₀).1 := by
        change i₀ ∉ σ.1.erase (σ.1.orderEmbOfFin σ.2.2 j₀)
        rw [hj₀]; exact Finset.notMem_erase i₀ σ.1
      have hins : insert i₀ (faceSimplex hK σ j₀).1 = σ.1 := by
        change insert i₀ (σ.1.erase (σ.1.orderEmbOfFin σ.2.2 j₀)) = σ.1
        rw [hj₀, Finset.insert_erase hi₀]
      have hflt : ((faceSimplex hK σ j₀).1.filter (· < i₀)).card = j₀.val := by
        have hfilt_eq : (faceSimplex hK σ j₀).1.filter (· < i₀) = σ.1.filter (· < i₀) := by
          change (σ.1.erase (σ.1.orderEmbOfFin σ.2.2 j₀)).filter (· < i₀) = σ.1.filter (· < i₀)
          rw [hj₀]
          ext x
          simp only [Finset.mem_filter, Finset.mem_erase]
          exact ⟨fun ⟨⟨_, hxs⟩, hlt⟩ => ⟨hxs, hlt⟩, fun ⟨hxs, hlt⟩ => ⟨⟨ne_of_lt hlt, hxs⟩, hlt⟩⟩
        rw [hfilt_eq]
        have hlt_iff := orderEmbOfFin_lt_iff σ.2.2 i₀
        by_contra hne
        rcases lt_or_gt_of_ne hne with hlt | hgt
        · have hlt2 : σ.1.orderEmbOfFin σ.2.2 ⟨(σ.1.filter (· < i₀)).card, by omega⟩ < i₀ := by
            have hsm := (σ.1.orderEmbOfFin σ.2.2).strictMono
              (show (⟨(σ.1.filter (· < i₀)).card, by omega⟩ : Fin (q + 2)) < j₀ from hlt)
            rwa [hj₀] at hsm
          have := (hlt_iff ⟨(σ.1.filter (· < i₀)).card, by omega⟩).mp hlt2
          dsimp only at this; omega
        · have h2 : σ.1.orderEmbOfFin σ.2.2 j₀ < i₀ := (hlt_iff j₀).mpr hgt
          rw [hj₀] at h2
          exact lt_irrefl _ h2
      have hsubeq : (⟨insert i₀ (faceSimplex hK σ j₀).1, hcone _ (faceSimplex hK σ j₀).2.1,
          by rw [Finset.card_insert_of_notMem hnotmem, (faceSimplex hK σ j₀).2.2]⟩ :
            {S : Finset ι // S ∈ K ∧ S.card = q + 2}) = σ := Subtype.ext hins
      have hcone_eval : (coneHomotopy i₀ hcone q ω) (faceSimplex hK σ j₀) =
          (-1 : ℝ) ^ j₀.val * ω σ := by
        change (if hmem : i₀ ∈ (faceSimplex hK σ j₀).1 then (0 : ℝ) else _) = _
        simp only [hnotmem, ↓reduceDIte, hflt, hsubeq]
      rw [hcone_eval, ← mul_assoc, ← pow_add, show j₀.val + j₀.val = 2 * j₀.val by omega, pow_mul]
      norm_num
    · intro j _ hne
      have hmem : i₀ ∈ (faceSimplex hK σ j).1 := by
        change i₀ ∈ σ.1.erase (σ.1.orderEmbOfFin σ.2.2 j)
        refine Finset.mem_erase.mpr ⟨fun h => hne ((σ.1.orderEmbOfFin σ.2.2).injective (hj₀.trans h)).symm, hi₀⟩
      have hzero : (coneHomotopy i₀ hcone q ω) (faceSimplex hK σ j) = 0 := by
        change (if h : i₀ ∈ (faceSimplex hK σ j).1 then (0 : ℝ) else _) = 0
        simp [hmem]
      rw [hzero, mul_zero]
    · intro h; exact absurd (Finset.mem_univ j₀) h
  · -- Subcase B: i₀ ∉ σ. Split τ = insert i₀ σ at position p = (σ.filter (· < i₀)).card.
    set p := (σ.1.filter (· < i₀)).card
    have hp_le : p ≤ q + 2 := σ.2.2 ▸ Finset.card_filter_le σ.1 (· < i₀)
    have hτ_card : (insert i₀ σ.1).card = q + 3 := by rw [Finset.card_insert_of_notMem hi₀, σ.2.2]
    let τ : {S : Finset ι // S ∈ K ∧ S.card = q + 3} := ⟨insert i₀ σ.1, hcone σ.1 σ.2.1, hτ_card⟩
    let j₀ : Fin (q + 3) := ⟨p, by omega⟩
    have hterm1 : simplicialCoboundary K hK q (coneHomotopy i₀ hcone q ω) σ =
        ∑ r : Fin (q + 2), (-1 : ℝ) ^ (r : ℕ) *
          ((-1 : ℝ) ^ (if r.val < p then p - 1 else p) *
            ω (faceSimplex hK τ (j₀.succAbove r))) := by
      change (∑ r : Fin (q + 2), (-1 : ℝ) ^ (r : ℕ) *
        (coneHomotopy i₀ hcone q ω) (faceSimplex hK σ r)) = _
      refine Finset.sum_congr rfl fun r _ => ?_
      have hr_notmem : i₀ ∉ (faceSimplex hK σ r).1 := fun h =>
        hi₀ (Finset.mem_of_mem_erase h)
      have hflt_r : ((faceSimplex hK σ r).1.filter (· < i₀)).card =
          if r.val < p then p - 1 else p := by
        change ((σ.1.erase (σ.1.orderEmbOfFin σ.2.2 r)).filter (· < i₀)).card = _
        have hlt_iff := orderEmbOfFin_lt_iff σ.2.2 i₀ r
        split_ifs with hlt
        · have hvlt : σ.1.orderEmbOfFin σ.2.2 r < i₀ := hlt_iff.mpr hlt
          have hvmem : σ.1.orderEmbOfFin σ.2.2 r ∈ σ.1.filter (· < i₀) :=
            Finset.mem_filter.mpr ⟨Finset.orderEmbOfFin_mem σ.1 σ.2.2 r, hvlt⟩
          have hfeq : (σ.1.erase (σ.1.orderEmbOfFin σ.2.2 r)).filter (· < i₀) =
              (σ.1.filter (· < i₀)).erase (σ.1.orderEmbOfFin σ.2.2 r) := by
            ext x; simp only [Finset.mem_filter, Finset.mem_erase]; tauto
          rw [hfeq, Finset.card_erase_of_mem hvmem]
        · have hvnotlt : ¬ σ.1.orderEmbOfFin σ.2.2 r < i₀ := fun h => hlt (hlt_iff.mp h)
          have hfeq : (σ.1.erase (σ.1.orderEmbOfFin σ.2.2 r)).filter (· < i₀) =
              σ.1.filter (· < i₀) := by
            ext x; simp only [Finset.mem_filter, Finset.mem_erase]
            exact ⟨fun ⟨⟨_, hxs⟩, hxlt⟩ => ⟨hxs, hxlt⟩,
              fun ⟨hxs, hxlt⟩ => ⟨⟨fun heq => hvnotlt (heq ▸ hxlt), hxs⟩, hxlt⟩⟩
          rw [hfeq]
      have hface_eq : (⟨insert i₀ (faceSimplex hK σ r).1, hcone _ (faceSimplex hK σ r).2.1,
          by rw [Finset.card_insert_of_notMem hr_notmem, (faceSimplex hK σ r).2.2]⟩ :
            {S : Finset ι // S ∈ K ∧ S.card = q + 2}) = faceSimplex hK τ (j₀.succAbove r) := by
        apply Subtype.ext
        change insert i₀ (σ.1.erase (σ.1.orderEmbOfFin σ.2.2 r)) =
          (insert i₀ σ.1).erase ((insert i₀ σ.1).orderEmbOfFin hτ_card (j₀.succAbove r))
        have hord := orderEmbOfFin_insert_eq σ.2.2 hi₀ (j₀.succAbove r)
        have hne : σ.1.orderEmbOfFin σ.2.2 r ≠ i₀ := fun h =>
          hi₀ (h ▸ Finset.orderEmbOfFin_mem σ.1 σ.2.2 r)
        have hval_eq : (insert i₀ σ.1).orderEmbOfFin hτ_card (j₀.succAbove r) =
            σ.1.orderEmbOfFin σ.2.2 r := by
          rw [hord]
          unfold Fin.succAbove
          by_cases hlt : r.val < p
          · have hrc : r.castSucc < j₀ := hlt
            simp only [hrc, ↓reduceIte, Fin.val_castSucc]
            rw [dif_pos hlt]
          · have hrc : ¬ r.castSucc < j₀ := hlt
            have h1 : ¬ r.val + 1 < p := by omega
            have h2 : ¬ r.val + 1 = p := by omega
            simp only [hrc, ↓reduceIte, Fin.val_succ]
            rw [dif_neg h1, dif_neg h2]
            exact congrArg (σ.1.orderEmbOfFin σ.2.2) (Fin.ext (Nat.add_sub_cancel r.val 1))
        rw [hval_eq, Finset.erase_insert_of_ne hne.symm]
      have hcone_r : (coneHomotopy i₀ hcone q ω) (faceSimplex hK σ r) =
          (-1 : ℝ) ^ (if r.val < p then p - 1 else p) * ω (faceSimplex hK τ (j₀.succAbove r)) := by
        change (if hmem : i₀ ∈ (faceSimplex hK σ r).1 then (0 : ℝ) else _) = _
        simp only [hr_notmem, ↓reduceDIte, hflt_r, hface_eq]
      rw [hcone_r]
    have hterm2 : coneHomotopy i₀ hcone (q + 1) (simplicialCoboundary K hK (q + 1) ω) σ =
        ω σ + ∑ r : Fin (q + 2), (-1 : ℝ) ^ p *
          ((-1 : ℝ) ^ ((j₀.succAbove r : Fin (q + 3)).val) *
            ω (faceSimplex hK τ (j₀.succAbove r))) := by
      have hcone_s : coneHomotopy i₀ hcone (q + 1) (simplicialCoboundary K hK (q + 1) ω) σ =
          (-1 : ℝ) ^ p * (simplicialCoboundary K hK (q + 1) ω) τ := by
        change (if hmem : i₀ ∈ σ.1 then (0 : ℝ) else _) = _
        simp only [hi₀, ↓reduceDIte]
        rfl
      rw [hcone_s]
      change (-1 : ℝ) ^ p * (∑ j : Fin (q + 3), (-1 : ℝ) ^ (j : ℕ) * ω (faceSimplex hK τ j)) = _
      rw [Fin.sum_univ_succAbove _ j₀, mul_add, Finset.mul_sum]
      congr 1
      have hface_j0 : faceSimplex hK τ j₀ = σ := by
        apply Subtype.ext
        change (insert i₀ σ.1).erase ((insert i₀ σ.1).orderEmbOfFin hτ_card j₀) = σ.1
        have hord := orderEmbOfFin_insert_eq σ.2.2 hi₀ j₀
        have hlt_p : ¬ j₀.val < p := by show ¬ p < p; exact lt_irrefl p
        have heq_p : j₀.val = p := rfl
        rw [hord, dif_neg hlt_p, dif_pos heq_p, Finset.erase_insert hi₀]
      rw [hface_j0]
      change (-1 : ℝ) ^ p * ((-1 : ℝ) ^ p * ω σ) = ω σ
      rw [← mul_assoc, ← pow_add, show p + p = 2 * p by omega, pow_mul]; norm_num
    rw [hterm1, hterm2]
    have hcancel :
        (∑ r : Fin (q + 2), (-1 : ℝ) ^ (r : ℕ) *
          ((-1 : ℝ) ^ (if r.val < p then p - 1 else p) *
            ω (faceSimplex hK τ (j₀.succAbove r)))) +
        (∑ r : Fin (q + 2), (-1 : ℝ) ^ p *
          ((-1 : ℝ) ^ ((j₀.succAbove r : Fin (q + 3)).val) *
            ω (faceSimplex hK τ (j₀.succAbove r)))) = 0 := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_eq_zero fun r _ => ?_
      unfold Fin.succAbove
      by_cases hlt : r.val < p
      · have hrc : r.castSucc < j₀ := hlt
        simp only [hlt, ↓reduceIte, hrc, Fin.val_castSucc]
        have hp_eq : p = (p - 1) + 1 := by omega
        calc (-1 : ℝ) ^ r.val * ((-1 : ℝ) ^ (p - 1) * ω (faceSimplex hK τ r.castSucc)) +
              (-1 : ℝ) ^ p * ((-1 : ℝ) ^ r.val * ω (faceSimplex hK τ r.castSucc))
            = ((-1 : ℝ) ^ r.val * (-1 : ℝ) ^ (p - 1) + (-1 : ℝ) ^ ((p - 1) + 1) * (-1 : ℝ) ^ r.val) *
                ω (faceSimplex hK τ r.castSucc) := by rw [← hp_eq]; ring
          _ = 0 := by rw [pow_succ]; ring
      · have hrc : ¬ r.castSucc < j₀ := hlt
        simp only [hlt, ↓reduceIte, hrc, Fin.val_succ]
        rw [pow_succ (-1 : ℝ) r.val]; ring
    linarith

/-- **Arbitrary-apex cone acyclicity (`cone_complex_betti_acyclic`):**
if `K` is a simplicial complex containing `{i₀}` and closed under `insert i₀`, then
`β_0(K) = 1` and `β_q(K) = 0` for every `q ≥ 1` (works for any `i₀ : ι`, not only the minimum). -/
theorem cone_complex_betti_acyclic {ι : Type*} [Fintype ι] [LinearOrder ι]
    {K : Finset (Finset ι)} (hK : IsSimplicialComplex K) (i₀ : ι) (hi₀ : ({i₀} : Finset ι) ∈ K)
    (hcone : ∀ S ∈ K, insert i₀ S ∈ K) (q : ℕ) :
    simplicialBetti K hK q = if q = 0 then 1 else 0 := by
  cases q with
  | zero =>
    simp only [↓reduceIte]
    unfold simplicialBetti
    let v₀ : {S : Finset ι // S ∈ K ∧ S.card = 1} := ⟨{i₀}, hi₀, Finset.card_singleton i₀⟩
    let one0 : SimplicialCochain K 0 := (EuclideanSpace.equiv _ ℝ).symm fun _ => 1
    have hone_ker : one0 ∈ LinearMap.ker (simplicialCoboundary K hK 0) := by
      rw [LinearMap.mem_ker]
      ext e
      change (∑ j : Fin 2, (-1 : ℝ) ^ (j : ℕ) * one0 (faceSimplex hK e j)) = 0
      rw [Fin.sum_univ_two]
      simp [one0]
    have hker_eq_span : LinearMap.ker (simplicialCoboundary K hK 0) = Submodule.span ℝ {one0} := by
      apply le_antisymm
      · intro ω hω
        rw [LinearMap.mem_ker] at hω
        have hconst : ∀ σ : {S : Finset ι // S ∈ K ∧ S.card = 1}, ω σ = ω v₀ := fun σ => by
          obtain ⟨v, hv⟩ := Finset.card_eq_one.mp σ.2.2
          by_cases hvi : v = i₀
          · have hseq : σ = v₀ := Subtype.ext (by rw [hv, hvi])
            rw [hseq]
          · have hpair_mem : ({i₀, v} : Finset ι) ∈ K := by
              have := hcone σ.1 σ.2.1; rw [hv] at this; exact this
            let e : {S : Finset ι // S ∈ K ∧ S.card = 2} :=
              ⟨{i₀, v}, hpair_mem, Finset.card_pair (Ne.symm hvi)⟩
            have he0 : simplicialCoboundary K hK 0 ω e = 0 := by rw [hω]; rfl
            change (∑ j : Fin 2, (-1 : ℝ) ^ (j : ℕ) * ω (faceSimplex hK e j)) = 0 at he0
            rw [Fin.sum_univ_two] at he0
            have h01 : faceSimplex hK e 0 = σ ∧ faceSimplex hK e 1 = v₀ ∨
                faceSimplex hK e 0 = v₀ ∧ faceSimplex hK e 1 = σ := by
              have hne_ord : e.1.orderEmbOfFin e.2.2 0 ≠ e.1.orderEmbOfFin e.2.2 1 :=
                fun h => by have := (e.1.orderEmbOfFin e.2.2).injective h; exact absurd this (by decide)
              have hm0 := Finset.orderEmbOfFin_mem e.1 e.2.2 0
              have hm1 := Finset.orderEmbOfFin_mem e.1 e.2.2 1
              rcases Finset.mem_insert.mp hm0 with h0 | h0
              · left
                have h1 : e.1.orderEmbOfFin e.2.2 1 = v := by
                  rcases Finset.mem_insert.mp hm1 with h1 | h1
                  · exact absurd (h0.trans h1.symm) hne_ord
                  · exact Finset.mem_singleton.mp h1
                constructor <;> apply Subtype.ext
                · change ({i₀, v} : Finset ι).erase (e.1.orderEmbOfFin e.2.2 0) = σ.1
                  rw [h0, hv, Finset.erase_insert (Finset.notMem_singleton.mpr (Ne.symm hvi))]
                · change ({i₀, v} : Finset ι).erase (e.1.orderEmbOfFin e.2.2 1) = {i₀}
                  rw [h1, Finset.pair_comm, Finset.erase_insert (Finset.notMem_singleton.mpr hvi)]
              · right
                have h0' := Finset.mem_singleton.mp h0
                have h1 : e.1.orderEmbOfFin e.2.2 1 = i₀ := by
                  rcases Finset.mem_insert.mp hm1 with h1 | h1
                  · exact h1
                  · exact absurd (h0'.trans (Finset.mem_singleton.mp h1).symm) hne_ord
                constructor <;> apply Subtype.ext
                · change ({i₀, v} : Finset ι).erase (e.1.orderEmbOfFin e.2.2 0) = {i₀}
                  rw [h0', Finset.pair_comm, Finset.erase_insert (Finset.notMem_singleton.mpr hvi)]
                · change ({i₀, v} : Finset ι).erase (e.1.orderEmbOfFin e.2.2 1) = σ.1
                  rw [h1, hv, Finset.erase_insert (Finset.notMem_singleton.mpr (Ne.symm hvi))]
            rcases h01 with ⟨ha, hb⟩ | ⟨ha, hb⟩
            · rw [ha, hb] at he0; simp at he0; linarith
            · rw [ha, hb] at he0; simp at he0; linarith
        have hEq : ω = ω v₀ • one0 := by ext σ; simp [one0, hconst σ]
        rw [hEq]
        exact Submodule.smul_mem _ _ (Submodule.subset_span (Set.mem_singleton one0))
      · exact Submodule.span_le.mpr (Set.singleton_subset_iff.mpr hone_ker)
    rw [hker_eq_span, finrank_span_singleton]
    intro h0
    have : one0 v₀ = 0 := by rw [h0]; rfl
    simp [one0] at this
  | succ q =>
    simp only [Nat.succ_ne_zero, ↓reduceIte]
    simp only [simplicialBetti]
    have heq : LinearMap.ker (simplicialCoboundary K hK (q + 1)) =
        LinearMap.range (simplicialCoboundary K hK q) := by
      apply le_antisymm
      · intro ω hω
        rw [LinearMap.mem_ker] at hω
        have hid := coneHomotopy_identity hK i₀ hcone q ω
        rw [hω, map_zero, add_zero] at hid
        exact ⟨coneHomotopy i₀ hcone q ω, hid⟩
      · exact simplicialCoboundary_range_le_ker K hK q
    rw [heq, Nat.sub_self]

private lemma simplicialBetti_eq_of_skeleton_eq {ι : Type*} [Fintype ι] [LinearOrder ι]
    {K₁ K₂ : Finset (Finset ι)} (hK₁ : IsSimplicialComplex K₁) (hK₂ : IsSimplicialComplex K₂)
    {q : ℕ}
    (hmatch : ∀ d : ℕ, d ≤ q + 1 → ∀ S : Finset ι, S.card = d + 1 → (S ∈ K₁ ↔ S ∈ K₂)) :
    simplicialBetti K₁ hK₁ q = simplicialBetti K₂ hK₂ q := by
  let equiv_d : ∀ d : ℕ, d ≤ q + 1 →
      SimplicialCochain K₁ d ≃ₗ[ℝ] SimplicialCochain K₂ d := fun d hd =>
    { toFun := fun ω => (EuclideanSpace.equiv _ ℝ).symm fun σ =>
        ω ⟨σ.1, (hmatch d hd σ.1 σ.2.2).mpr σ.2.1, σ.2.2⟩
      invFun := fun ω => (EuclideanSpace.equiv _ ℝ).symm fun σ =>
        ω ⟨σ.1, (hmatch d hd σ.1 σ.2.2).mp σ.2.1, σ.2.2⟩
      left_inv := fun ω => by ext σ; rfl
      right_inv := fun ω => by ext σ; rfl
      map_add' := fun _ _ => by ext σ; rfl
      map_smul' := fun _ _ => by ext σ; rfl }
  have hcomm : ∀ d : ℕ, (hd : d ≤ q) →
      ∀ ω : SimplicialCochain K₁ d,
        equiv_d (d + 1) (by omega) (simplicialCoboundary K₁ hK₁ d ω) =
          simplicialCoboundary K₂ hK₂ d (equiv_d d (by omega) ω) := fun d hd ω => by
    ext τ
    change (∑ j : Fin (d + 2), (-1 : ℝ) ^ (j : ℕ) *
        ω (faceSimplex hK₁ ⟨τ.1, (hmatch (d + 1) (by omega) τ.1 τ.2.2).mpr τ.2.1, τ.2.2⟩ j)) =
      ∑ j : Fin (d + 2), (-1 : ℝ) ^ (j : ℕ) *
        ω ⟨(faceSimplex hK₂ τ j).1, (hmatch d (by omega) _ (faceSimplex hK₂ τ j).2.2).mpr
          (faceSimplex hK₂ τ j).2.1, (faceSimplex hK₂ τ j).2.2⟩
    refine Finset.sum_congr rfl fun j _ => ?_
    congr 2
  have hker_eq : ∀ d : ℕ, (hd : d ≤ q) →
      Module.finrank ℝ (LinearMap.ker (simplicialCoboundary K₁ hK₁ d)) =
        Module.finrank ℝ (LinearMap.ker (simplicialCoboundary K₂ hK₂ d)) := fun d hd => by
    have hmap : (LinearMap.ker (simplicialCoboundary K₁ hK₁ d)).map (equiv_d d (by omega)).toLinearMap =
        LinearMap.ker (simplicialCoboundary K₂ hK₂ d) := by
      ext η
      simp only [Submodule.mem_map, LinearMap.mem_ker, LinearEquiv.coe_coe]
      constructor
      · rintro ⟨ω, hω, rfl⟩
        rw [← hcomm d hd ω, hω, map_zero]
      · intro hη
        refine ⟨(equiv_d d (by omega)).symm η, ?_, (equiv_d d (by omega)).apply_symm_apply η⟩
        have h1 := hcomm d hd ((equiv_d d (by omega)).symm η)
        rw [(equiv_d d (by omega)).apply_symm_apply η, hη] at h1
        exact (equiv_d (d + 1) (by omega)).injective (h1.trans (map_zero _).symm)
    rw [← hmap, LinearEquiv.finrank_map_eq]
  cases q with
  | zero => exact hker_eq 0 le_rfl
  | succ m =>
    simp only [simplicialBetti]
    have hker := hker_eq (m + 1) le_rfl
    have hrng : Module.finrank ℝ (LinearMap.range (simplicialCoboundary K₁ hK₁ m)) =
        Module.finrank ℝ (LinearMap.range (simplicialCoboundary K₂ hK₂ m)) := by
      have hmap : (LinearMap.range (simplicialCoboundary K₁ hK₁ m)).map
          (equiv_d (m + 1) (by omega)).toLinearMap =
          LinearMap.range (simplicialCoboundary K₂ hK₂ m) := by
        ext η
        simp only [Submodule.mem_map, LinearMap.mem_range, LinearEquiv.coe_coe]
        constructor
        · rintro ⟨_, ⟨ω, rfl⟩, rfl⟩
          exact ⟨equiv_d m (by omega) ω, (hcomm m (by omega) ω).symm⟩
        · rintro ⟨ω₂, rfl⟩
          exact ⟨simplicialCoboundary K₁ hK₁ m ((equiv_d m (by omega)).symm ω₂),
            ⟨_, rfl⟩, by rw [hcomm m (by omega), (equiv_d m (by omega)).apply_symm_apply]⟩
      rw [← hmap, LinearEquiv.finrank_map_eq]
    rw [hker, hrng]

/-- **Exact Arbitrary-Dimension Hollow-Simplex Betti Law (`hollowSimplexNerve_betti_exact`):**
for every `k : ℕ` and every cover `U : Fin (k + 2) → Set X` realizing `∂Δ^{k+1}`,
`β_q(∂Δ^{k+1}) = (if q = 0 then 1 else 0) + (if q = k then 1 else 0)` for all `q : ℕ`. -/
theorem hollowSimplexNerve_betti_exact {X : Type*} {k : ℕ}
    {U : Fin (k + 2) → Set X} (hU : IsHollowSimplexNerve U) (q : ℕ) :
    simplicialBetti (nerveNonemptySimplices U) (nerve_isSimplicialComplex U) q =
      (if q = 0 then 1 else 0) + (if q = k then 1 else 0) := by
  classical
  set K := nerveNonemptySimplices U
  have hK : IsSimplicialComplex K := nerve_isSimplicialComplex U
  have hmemK : ∀ S : Finset (Fin (k + 2)), S ∈ K ↔ S.Nonempty ∧ S ≠ Finset.univ := fun S => by
    simp only [K, nerveNonemptySimplices, Finset.mem_filter, Finset.mem_univ, true_and]
    exact ⟨fun ⟨hne, hsimp⟩ => ⟨hne, fun hu => hollowSimplexNerve_not_cechSimplex_univ hU (hu ▸ hsimp)⟩,
      fun ⟨hne, hne_u⟩ => ⟨hne, hU.1 S hne hne_u⟩⟩
  let Δ : Finset (Finset (Fin (k + 2))) := Finset.univ.filter Finset.Nonempty
  have hΔ : IsSimplicialComplex Δ :=
    ⟨by simp [Δ], fun _ S _ hSne _ => Finset.mem_filter.mpr ⟨Finset.mem_univ S, hSne⟩⟩
  have hΔ_cone : ∀ r : ℕ, simplicialBetti Δ hΔ r = if r = 0 then 1 else 0 :=
    cone_complex_betti_acyclic hΔ (0 : Fin (k + 2))
      (Finset.mem_filter.mpr ⟨Finset.mem_univ _, Finset.singleton_nonempty _⟩)
      (fun S _ => Finset.mem_filter.mpr ⟨Finset.mem_univ _, Finset.insert_nonempty _ S⟩)
  have hbetti_lt : ∀ r : ℕ, r < k → simplicialBetti K hK r = if r = 0 then 1 else 0 := fun r hr => by
    rw [← hΔ_cone r]
    apply simplicialBetti_eq_of_skeleton_eq hK hΔ
    intro d hd S hcard
    rw [hmemK S]
    simp only [Δ, Finset.mem_filter, Finset.mem_univ, true_and]
    have hne_u : S ≠ Finset.univ := fun hu => by
      have hc := congrArg Finset.card hu
      rw [Finset.card_univ, Fintype.card_fin] at hc; omega
    exact ⟨And.left, fun hne => ⟨hne, hne_u⟩⟩
  have hbetti_gt : ∀ r : ℕ, k < r → simplicialBetti K hK r = 0 := fun r hr => by
    have hf0 : complexFVec K r = 0 := by
      unfold complexFVec
      rw [Finset.card_eq_zero, Finset.eq_empty_iff_forall_notMem]
      intro S hS
      obtain ⟨hSK, hcard⟩ := Finset.mem_filter.mp hS
      have hle : S.card ≤ k + 2 := by simpa using Finset.card_le_univ S
      have hu : S = Finset.univ := Finset.eq_univ_of_card S (by simpa using (by omega : S.card = k + 2))
      exact ((hmemK S).mp hSK).2 hu
    have hdim0 : Module.finrank ℝ (SimplicialCochain K r) = 0 := by
      rw [simplicialCochain_finrank_eq_complexFVec, hf0]
    have hker0 : Module.finrank ℝ (LinearMap.ker (simplicialCoboundary K hK r)) = 0 :=
      Nat.eq_zero_of_le_zero (hdim0 ▸ Submodule.finrank_le _)
    cases r with
    | zero => omega
    | succ r' => simp only [simplicialBetti]; rw [hker0, Nat.zero_sub]
  cases k with
  | zero =>
    cases q with
    | zero =>
      simp only [↓reduceIte]
      simp only [simplicialBetti]
      have hf0 : complexFVec K 0 = 2 := by
        have h : K.filter (fun S => S.card = 1) = (Finset.univ : Finset (Fin 2)).powersetCard 1 := by
          ext S
          simp only [Finset.mem_filter, Finset.mem_powersetCard, Finset.subset_univ, true_and, hmemK]
          exact ⟨fun ⟨_, hc⟩ => hc, fun hc => ⟨⟨Finset.card_pos.mp (by omega), fun hu => by
            have := congrArg Finset.card hu; simp at this; omega⟩, hc⟩⟩
        unfold complexFVec
        rw [h, Finset.card_powersetCard, Finset.card_univ, Fintype.card_fin]
        decide
      have hf1 : complexFVec K 1 = 0 := by
        unfold complexFVec
        rw [Finset.card_eq_zero, Finset.eq_empty_iff_forall_notMem]
        intro S hS
        obtain ⟨hSK, hc⟩ := Finset.mem_filter.mp hS
        exact ((hmemK S).mp hSK).2 (Finset.eq_univ_of_card S (by simpa using hc))
      have hdim1 : Module.finrank ℝ (SimplicialCochain K 1) = 0 := by
        rw [simplicialCochain_finrank_eq_complexFVec, hf1]
      have hrange0 : Module.finrank ℝ (LinearMap.range (simplicialCoboundary K hK 0)) = 0 := by
        have hle : Module.finrank ℝ (LinearMap.range (simplicialCoboundary K hK 0)) ≤
            Module.finrank ℝ (SimplicialCochain K 1) :=
          Submodule.finrank_le _
        omega
      have hrn := LinearMap.finrank_range_add_finrank_ker (simplicialCoboundary K hK 0)
      rw [hrange0, zero_add, simplicialCochain_finrank_eq_complexFVec, hf0] at hrn
      exact hrn
    | succ q' =>
      simp only [Nat.succ_ne_zero, ↓reduceIte, add_zero]
      exact hbetti_gt (q' + 1) (by omega)
  | succ k' =>
    rcases lt_trichotomy q (k' + 1) with hlt | rfl | hgt
    · rw [hbetti_lt q hlt, if_neg (ne_of_lt hlt), add_zero]
    · -- q = k' + 1 ≥ 1: deduce β_{k'+1} = 1 directly from Euler–Poincaré + hollowSimplexNerve_eulerChar!
      simp only [Nat.succ_ne_zero, ↓reduceIte, zero_add]
      have hep := euler_poincare_betti_identity K hK
      have hchi : complexEulerChar K = 1 + (-1 : ℤ) ^ (k' + 1) := by
        rw [complexEulerChar_nerve_eq U, hollowSimplexNerve_eulerChar hU]
      rw [hchi, Fintype.card_fin] at hep
      rw [Finset.sum_range_succ, hbetti_gt (k' + 2) (by omega), Nat.cast_zero, mul_zero, add_zero] at hep
      rw [Finset.sum_range_succ, Finset.sum_range_succ'] at hep
      have hmid : ∑ j ∈ Finset.range k', (-1 : ℤ) ^ (j + 1) * (simplicialBetti K hK (j + 1) : ℤ) = 0 :=
        Finset.sum_eq_zero fun j hj => by
          rw [hbetti_lt (j + 1) (by have := Finset.mem_range.mp hj; omega)]
          simp
      rw [hmid, zero_add, hbetti_lt 0 (by omega)] at hep
      simp only [↓reduceIte, pow_zero, Nat.cast_one, one_mul] at hep
      have hmul : (-1 : ℤ) ^ (k' + 1) * (simplicialBetti K hK (k' + 1) : ℤ) =
          (-1 : ℤ) ^ (k' + 1) * 1 := by linarith
      have hne0 : (-1 : ℤ) ^ (k' + 1) ≠ 0 := pow_ne_zero _ (by norm_num)
      have hcast : (simplicialBetti K hK (k' + 1) : ℤ) = 1 := mul_left_cancel₀ hne0 hmul
      exact_mod_cast hcast
    · rw [hbetti_gt q hgt, if_neg (by omega), if_neg (ne_of_gt hgt)]

/-- Geometric realization corollary on `hollowSphereChart k`:
the Čech nerve of `hollowSphereChart k` on `ℝ^{k+1} \ {0}` has exact Betti numbers
`β_0 = 1`, `β_k = 1` (or `β_0 = 2` at `k = 0`), and `β_q = 0` for all other `q`. -/
theorem hollowSphereChart_betti_exact (k q : ℕ) :
    simplicialBetti (nerveNonemptySimplices (hollowSphereChart k))
      (nerve_isSimplicialComplex (hollowSphereChart k)) q =
      (if q = 0 then 1 else 0) + (if q = k then 1 else 0) :=
  hollowSimplexNerve_betti_exact (hollowSphereChart_isHollowSimplexNerve k) q

-- =============================================================================
-- Section 5: Split Exact Mayer–Vietoris Loop-Birth Calculus (β₀ & β₁)
-- =============================================================================

private noncomputable def cochainRestrict {ι : Type*} [Fintype ι] [LinearOrder ι]
    {K L : Finset (Finset ι)} (hsub : K ⊆ L) (q : ℕ) :
    SimplicialCochain L q →ₗ[ℝ] SimplicialCochain K q where
  toFun ω := (EuclideanSpace.equiv _ ℝ).symm fun σ => ω ⟨σ.1, hsub σ.2.1, σ.2.2⟩
  map_add' _ _ := by ext σ; rfl
  map_smul' _ _ := by ext σ; rfl

private lemma cochainRestrict_comm_coboundary {ι : Type*} [Fintype ι] [LinearOrder ι]
    {K L : Finset (Finset ι)} (hK : IsSimplicialComplex K) (hL : IsSimplicialComplex L)
    (hsub : K ⊆ L) (q : ℕ) (ω : SimplicialCochain L q) :
    cochainRestrict hsub (q + 1) (simplicialCoboundary L hL q ω) =
      simplicialCoboundary K hK q (cochainRestrict hsub q ω) := by
  ext τ
  change (∑ j : Fin (q + 2), (-1 : ℝ) ^ (j : ℕ) *
      ω (faceSimplex hL ⟨τ.1, hsub τ.2.1, τ.2.2⟩ j)) =
    ∑ j : Fin (q + 2), (-1 : ℝ) ^ (j : ℕ) *
      ω ⟨(faceSimplex hK τ j).1, hsub (faceSimplex hK τ j).2.1, (faceSimplex hK τ j).2.2⟩
  refine Finset.sum_congr rfl fun j _ => ?_
  congr 2

private noncomputable def cochainZeroExt {ι : Type*} [Fintype ι] [LinearOrder ι]
    {K L : Finset (Finset ι)} (q : ℕ) :
    SimplicialCochain K q →ₗ[ℝ] SimplicialCochain L q where
  toFun ω := (EuclideanSpace.equiv _ ℝ).symm fun σ =>
    if h : σ.1 ∈ K then ω ⟨σ.1, h, σ.2.2⟩ else 0
  map_add' ω₁ ω₂ := by
    ext σ
    by_cases h : σ.1 ∈ K
    · show (if h' : σ.1 ∈ K then (ω₁ + ω₂) ⟨σ.1, h', σ.2.2⟩ else (0 : ℝ)) =
        (if h' : σ.1 ∈ K then ω₁ ⟨σ.1, h', σ.2.2⟩ else (0 : ℝ)) +
        (if h' : σ.1 ∈ K then ω₂ ⟨σ.1, h', σ.2.2⟩ else (0 : ℝ))
      simp [h]
    · show (if h' : σ.1 ∈ K then (ω₁ + ω₂) ⟨σ.1, h', σ.2.2⟩ else (0 : ℝ)) =
        (if h' : σ.1 ∈ K then ω₁ ⟨σ.1, h', σ.2.2⟩ else (0 : ℝ)) +
        (if h' : σ.1 ∈ K then ω₂ ⟨σ.1, h', σ.2.2⟩ else (0 : ℝ))
      simp [h]
  map_smul' r ω := by
    ext σ
    by_cases h : σ.1 ∈ K
    · show (if h' : σ.1 ∈ K then (r • ω) ⟨σ.1, h', σ.2.2⟩ else (0 : ℝ)) =
        r * (if h' : σ.1 ∈ K then ω ⟨σ.1, h', σ.2.2⟩ else (0 : ℝ))
      simp [h]
    · show (if h' : σ.1 ∈ K then (r • ω) ⟨σ.1, h', σ.2.2⟩ else (0 : ℝ)) =
        r * (if h' : σ.1 ∈ K then ω ⟨σ.1, h', σ.2.2⟩ else (0 : ℝ))
      simp [h]

private noncomputable def mvRes {ι : Type*} [Fintype ι] [LinearOrder ι]
    (K₁ K₂ : Finset (Finset ι)) (q : ℕ) :
    SimplicialCochain (K₁ ∪ K₂) q →ₗ[ℝ] SimplicialCochain K₁ q × SimplicialCochain K₂ q :=
  LinearMap.prod (cochainRestrict Finset.subset_union_left q)
    (cochainRestrict Finset.subset_union_right q)

private noncomputable def mvDiff {ι : Type*} [Fintype ι] [LinearOrder ι]
    (K₁ K₂ : Finset (Finset ι)) (q : ℕ) :
    SimplicialCochain K₁ q × SimplicialCochain K₂ q →ₗ[ℝ] SimplicialCochain (K₁ ∩ K₂) q :=
  (cochainRestrict Finset.inter_subset_left q).comp (LinearMap.fst ℝ _ _) -
    (cochainRestrict Finset.inter_subset_right q).comp (LinearMap.snd ℝ _ _)

private lemma mvRes_injective {ι : Type*} [Fintype ι] [LinearOrder ι]
    (K₁ K₂ : Finset (Finset ι)) (q : ℕ) :
    Function.Injective (mvRes K₁ K₂ q) := by
  intro ω₁ ω₂ h
  ext σ
  rcases Finset.mem_union.mp σ.2.1 with h1 | h2
  · have hfst : cochainRestrict Finset.subset_union_left q ω₁ =
        cochainRestrict Finset.subset_union_left q ω₂ := congrArg Prod.fst h
    exact congrFun (congrArg (EuclideanSpace.equiv _ ℝ) hfst) ⟨σ.1, h1, σ.2.2⟩
  · have hsnd : cochainRestrict Finset.subset_union_right q ω₁ =
        cochainRestrict Finset.subset_union_right q ω₂ := congrArg Prod.snd h
    exact congrFun (congrArg (EuclideanSpace.equiv _ ℝ) hsnd) ⟨σ.1, h2, σ.2.2⟩

private lemma mvDiff_comp_mvRes {ι : Type*} [Fintype ι] [LinearOrder ι]
    (K₁ K₂ : Finset (Finset ι)) (q : ℕ) (ω : SimplicialCochain (K₁ ∪ K₂) q) :
    mvDiff K₁ K₂ q (mvRes K₁ K₂ q ω) = 0 := by
  ext σ
  have h1 : σ.1 ∈ K₁ ∪ K₂ := Finset.mem_union_left K₂ (Finset.mem_inter.mp σ.2.1).1
  change ω ⟨σ.1, h1, σ.2.2⟩ - ω ⟨σ.1, h1, σ.2.2⟩ = 0
  exact sub_self _

private lemma mvExact_ker_diff_le_range_res {ι : Type*} [Fintype ι] [LinearOrder ι]
    (K₁ K₂ : Finset (Finset ι)) (q : ℕ)
    {p : SimplicialCochain K₁ q × SimplicialCochain K₂ q}
    (hp : mvDiff K₁ K₂ q p = 0) :
    ∃ ω : SimplicialCochain (K₁ ∪ K₂) q, mvRes K₁ K₂ q ω = p := by
  let ω : SimplicialCochain (K₁ ∪ K₂) q := (EuclideanSpace.equiv _ ℝ).symm fun σ =>
    if h1 : σ.1 ∈ K₁ then p.1 ⟨σ.1, h1, σ.2.2⟩
    else p.2 ⟨σ.1, (Finset.mem_union.mp σ.2.1).resolve_left h1, σ.2.2⟩
  refine ⟨ω, Prod.ext ?_ ?_⟩
  · ext σ
    change (if h1 : σ.1 ∈ K₁ then p.1 ⟨σ.1, h1, σ.2.2⟩ else _) = p.1 σ
    simp [σ.2.1]
  · ext σ
    change (if h1 : σ.1 ∈ K₁ then p.1 ⟨σ.1, h1, σ.2.2⟩ else _) = p.2 σ
    split_ifs with h1
    · have h0 : (mvDiff K₁ K₂ q p) ⟨σ.1, Finset.mem_inter.mpr ⟨h1, σ.2.1⟩, σ.2.2⟩ = 0 := by
        rw [hp]; rfl
      change p.1 ⟨σ.1, h1, σ.2.2⟩ - p.2 σ = 0 at h0
      linarith
    · rfl

private noncomputable def mvD0Map {ι : Type*} [Fintype ι] [LinearOrder ι]
    {K₁ K₂ : Finset (Finset ι)} (hK₁ : IsSimplicialComplex K₁) (hK₂ : IsSimplicialComplex K₂) :
    (LinearMap.ker (simplicialCoboundary K₁ hK₁ 0) ×
        LinearMap.ker (simplicialCoboundary K₂ hK₂ 0)) →ₗ[ℝ]
      LinearMap.ker (simplicialCoboundary (K₁ ∩ K₂) (hK₁.inter hK₂) 0) where
  toFun p :=
    ⟨mvDiff K₁ K₂ 0 (p.1.1, p.2.1), by
      rw [LinearMap.mem_ker]
      have hc1 := cochainRestrict_comm_coboundary (hK₁.inter hK₂) hK₁ Finset.inter_subset_left 0 p.1.1
      have hc2 := cochainRestrict_comm_coboundary (hK₁.inter hK₂) hK₂ Finset.inter_subset_right 0 p.2.1
      have h1 : simplicialCoboundary K₁ hK₁ 0 p.1.1 = 0 := p.1.2
      have h2 : simplicialCoboundary K₂ hK₂ 0 p.2.1 = 0 := p.2.2
      change simplicialCoboundary (K₁ ∩ K₂) (hK₁.inter hK₂) 0
        (cochainRestrict Finset.inter_subset_left 0 p.1.1 -
          cochainRestrict Finset.inter_subset_right 0 p.2.1) = 0
      rw [map_sub, ← hc1, ← hc2, h1, h2, map_zero, map_zero, sub_self]⟩
  map_add' p₁ p₂ := by
    apply Subtype.ext
    exact map_add (mvDiff K₁ K₂ 0) (p₁.1.1, p₁.2.1) (p₂.1.1, p₂.2.1)
  map_smul' r p := by
    apply Subtype.ext
    exact map_smul (mvDiff K₁ K₂ 0) r (p.1.1, p.2.1)

private lemma mv_h0_finranks {ι : Type*} [Fintype ι] [LinearOrder ι]
    {K₁ K₂ : Finset (Finset ι)} (hK₁ : IsSimplicialComplex K₁) (hK₂ : IsSimplicialComplex K₂)
    (hb0₁ : simplicialBetti K₁ hK₁ 0 = 1) (hb0₂ : simplicialBetti K₂ hK₂ 0 = 1)
    (hinter : 1 ≤ simplicialBetti (K₁ ∩ K₂) (hK₁.inter hK₂) 0) :
    simplicialBetti (K₁ ∪ K₂) (hK₁.union hK₂) 0 = 1 ∧
      Module.finrank ℝ (LinearMap.range (mvD0Map hK₁ hK₂)) = 1 := by
  -- 1. ker (mvD0Map) ≃ ker (d₀^{K₁ ∪ K₂})
  let R₀ : LinearMap.ker (simplicialCoboundary (K₁ ∪ K₂) (hK₁.union hK₂) 0) →ₗ[ℝ]
      (LinearMap.ker (simplicialCoboundary K₁ hK₁ 0) ×
        LinearMap.ker (simplicialCoboundary K₂ hK₂ 0)) :=
    { toFun := fun ω =>
        (⟨cochainRestrict Finset.subset_union_left 0 ω.1, by
            rw [LinearMap.mem_ker, ← cochainRestrict_comm_coboundary hK₁ (hK₁.union hK₂), ω.2, map_zero]⟩,
         ⟨cochainRestrict Finset.subset_union_right 0 ω.1, by
            rw [LinearMap.mem_ker, ← cochainRestrict_comm_coboundary hK₂ (hK₁.union hK₂), ω.2, map_zero]⟩)
      map_add' := fun _ _ => by ext <;> rfl
      map_smul' := fun _ _ => by ext <;> rfl }
  have hR0_inj : Function.Injective R₀ := fun a b hab => by
    apply Subtype.ext
    apply mvRes_injective K₁ K₂ 0
    exact Prod.ext (congrArg (fun x => x.1.1) hab) (congrArg (fun x => x.2.1) hab)
  have hR0_rng : LinearMap.range R₀ = LinearMap.ker (mvD0Map hK₁ hK₂) := by
    ext p
    simp only [LinearMap.mem_range, LinearMap.mem_ker]
    constructor
    · rintro ⟨ω, rfl⟩
      apply Subtype.ext
      exact mvDiff_comp_mvRes K₁ K₂ 0 ω.1
    · intro hp
      have hp0 : mvDiff K₁ K₂ 0 (p.1.1, p.2.1) = 0 := congrArg Subtype.val hp
      obtain ⟨ω, hω⟩ := mvExact_ker_diff_le_range_res K₁ K₂ 0 hp0
      have hd0 : simplicialCoboundary (K₁ ∪ K₂) (hK₁.union hK₂) 0 ω = 0 := by
        apply mvRes_injective K₁ K₂ 1
        refine Prod.ext ?_ ?_
        · change cochainRestrict Finset.subset_union_left 1 _ = 0
          rw [cochainRestrict_comm_coboundary hK₁ (hK₁.union hK₂)]
          have hfst : cochainRestrict Finset.subset_union_left 0 ω = p.1.1 := congrArg Prod.fst hω
          rw [hfst]; exact p.1.2
        · change cochainRestrict Finset.subset_union_right 1 _ = 0
          rw [cochainRestrict_comm_coboundary hK₂ (hK₁.union hK₂)]
          have hsnd : cochainRestrict Finset.subset_union_right 0 ω = p.2.1 := congrArg Prod.snd hω
          rw [hsnd]; exact p.2.2
      refine ⟨⟨ω, hd0⟩, Prod.ext (Subtype.ext (congrArg Prod.fst hω))
        (Subtype.ext (congrArg Prod.snd hω))⟩
  have hker_eq : Module.finrank ℝ (LinearMap.ker (mvD0Map hK₁ hK₂)) =
      simplicialBetti (K₁ ∪ K₂) (hK₁.union hK₂) 0 := by
    rw [← hR0_rng, LinearMap.finrank_range_of_inj hR0_inj]
    rfl
  -- 2. K₁ ∩ K₂ has a 0-simplex v₀ because β₀(K₁ ∩ K₂) ≥ 1.
  have hv0_ex : Nonempty {S : Finset ι // S ∈ K₁ ∩ K₂ ∧ S.card = 1} := by
    by_contra hempty
    rw [not_nonempty_iff] at hempty
    have hdim0 : Module.finrank ℝ (SimplicialCochain (K₁ ∩ K₂) 0) = 0 := by
      rw [(EuclideanSpace.equiv _ ℝ).finrank_eq, Module.finrank_pi, Fintype.card_eq_zero]
    have hle : Module.finrank ℝ (LinearMap.ker (simplicialCoboundary (K₁ ∩ K₂) (hK₁.inter hK₂) 0)) ≤
        Module.finrank ℝ (SimplicialCochain (K₁ ∩ K₂) 0) := Submodule.finrank_le _
    have hb0 : simplicialBetti (K₁ ∩ K₂) (hK₁.inter hK₂) 0 = 0 := by
      change Module.finrank ℝ (LinearMap.ker (simplicialCoboundary (K₁ ∩ K₂) (hK₁.inter hK₂) 0)) = 0
      omega
    omega
  obtain ⟨v₀⟩ := hv0_ex
  -- 3. Constant 1-cochain on K₁ ∪ K₂ is nonzero in ker d₀^{K₁ ∪ K₂} → β₀(K₁ ∪ K₂) ≥ 1.
  let oneU : SimplicialCochain (K₁ ∪ K₂) 0 := (EuclideanSpace.equiv _ ℝ).symm fun _ => 1
  have honeU_ker : oneU ∈ LinearMap.ker (simplicialCoboundary (K₁ ∪ K₂) (hK₁.union hK₂) 0) := by
    rw [LinearMap.mem_ker]; ext e
    change (∑ j : Fin 2, (-1 : ℝ) ^ (j : ℕ) * oneU (faceSimplex (hK₁.union hK₂) e j)) = 0
    rw [Fin.sum_univ_two]; simp [oneU]
  have honeU_ne : (⟨oneU, honeU_ker⟩ : LinearMap.ker (simplicialCoboundary (K₁ ∪ K₂) (hK₁.union hK₂) 0)) ≠ 0 := by
    intro h0
    have := congrFun (congrArg (EuclideanSpace.equiv _ ℝ) (congrArg Subtype.val h0))
      ⟨v₀.1, Finset.mem_union_left K₂ (Finset.mem_inter.mp v₀.2.1).1, v₀.2.2⟩
    simp [oneU] at this
  have hge_ker : 1 ≤ simplicialBetti (K₁ ∪ K₂) (hK₁.union hK₂) 0 := by
    have hsp : Module.finrank ℝ (Submodule.span ℝ
        {(⟨oneU, honeU_ker⟩ : LinearMap.ker (simplicialCoboundary (K₁ ∪ K₂) (hK₁.union hK₂) 0))}) = 1 :=
      finrank_span_singleton honeU_ne
    exact hsp ▸ Submodule.finrank_le _
  -- 4. Constant (1_{K₁}, 0) maps to nonzero 1_{K₁ ∩ K₂} under mvD0Map → finrank (range mvD0Map) ≥ 1.
  let one1 : SimplicialCochain K₁ 0 := (EuclideanSpace.equiv _ ℝ).symm fun _ => 1
  have hone1_ker : one1 ∈ LinearMap.ker (simplicialCoboundary K₁ hK₁ 0) := by
    rw [LinearMap.mem_ker]; ext e
    change (∑ j : Fin 2, (-1 : ℝ) ^ (j : ℕ) * one1 (faceSimplex hK₁ e j)) = 0
    rw [Fin.sum_univ_two]; simp [one1]
  have hmv_ne : mvD0Map hK₁ hK₂ (⟨one1, hone1_ker⟩, 0) ≠ 0 := by
    intro h0
    have := congrFun (congrArg (EuclideanSpace.equiv _ ℝ) (congrArg Subtype.val h0)) v₀
    change (1 : ℝ) - 0 = 0 at this
    norm_num at this
  have hge_rng : 1 ≤ Module.finrank ℝ (LinearMap.range (mvD0Map hK₁ hK₂)) := by
    let y : LinearMap.range (mvD0Map hK₁ hK₂) := ⟨mvD0Map hK₁ hK₂ (⟨one1, hone1_ker⟩, 0), ⟨_, rfl⟩⟩
    have hy : y ≠ 0 := fun h => hmv_ne (congrArg Subtype.val h)
    have hsp : Module.finrank ℝ (Submodule.span ℝ {y}) = 1 := finrank_span_singleton hy
    have hle : Module.finrank ℝ (Submodule.span ℝ {y}) ≤
        Module.finrank ℝ (LinearMap.range (mvD0Map hK₁ hK₂)) := Submodule.finrank_le _
    omega
  -- 5. Rank-nullity on mvD0Map: finrank (range) + finrank (ker) = 1 + 1 = 2.
  have hrn := LinearMap.finrank_range_add_finrank_ker (mvD0Map hK₁ hK₂)
  rw [Module.finrank_prod, hker_eq] at hrn
  have hsum2 : Module.finrank ℝ (LinearMap.range (mvD0Map hK₁ hK₂)) +
      simplicialBetti (K₁ ∪ K₂) (hK₁.union hK₂) 0 = 2 := by
    have hb1 : Module.finrank ℝ (LinearMap.ker (simplicialCoboundary K₁ hK₁ 0)) = 1 := hb0₁
    have hb2 : Module.finrank ℝ (LinearMap.ker (simplicialCoboundary K₂ hK₂ 0)) = 1 := hb0₂
    omega
  exact ⟨by omega, by omega⟩

/-- **Exact Mayer–Vietoris `β₀` Gluing Theorem (`mayerVietoris_h0_connected_exact`):**
gluing two connected simplicial complexes `K₁, K₂` (`β₀ = 1`) along a nonempty overlap
(`β₀(K₁ ∩ K₂) ≥ 1`) yields a connected union (`β₀(K₁ ∪ K₂) = 1`). -/
theorem mayerVietoris_h0_connected_exact {ι : Type*} [Fintype ι] [LinearOrder ι]
    {K₁ K₂ : Finset (Finset ι)} (hK₁ : IsSimplicialComplex K₁) (hK₂ : IsSimplicialComplex K₂)
    (hb0₁ : simplicialBetti K₁ hK₁ 0 = 1) (hb0₂ : simplicialBetti K₂ hK₂ 0 = 1)
    (hinter : 1 ≤ simplicialBetti (K₁ ∩ K₂) (hK₁.inter hK₂) 0) :
    simplicialBetti (K₁ ∪ K₂) (hK₁.union hK₂) 0 = 1 :=
  (mv_h0_finranks hK₁ hK₂ hb0₁ hb0₂ hinter).1

/-- **Exact Mayer–Vietoris `β₁` Loop-Birth Theorem (`mayerVietoris_h1_loop_birth_exact`):**
gluing two `H₁`-acyclic connected simplicial complexes (`β₀ = 1, β₁ = 0`) along an overlap
with `β₀(K₁ ∩ K₂) ≥ 1` connected components creates exactly `β₁(K₁ ∪ K₂) = β₀(K₁ ∩ K₂) - 1`
independent 1-dimensional loops (with zero restriction on higher homology or `β₁(K₁ ∩ K₂)`). -/
theorem mayerVietoris_h1_loop_birth_exact {ι : Type*} [Fintype ι] [LinearOrder ι]
    {K₁ K₂ : Finset (Finset ι)} (hK₁ : IsSimplicialComplex K₁) (hK₂ : IsSimplicialComplex K₂)
    (hb0₁ : simplicialBetti K₁ hK₁ 0 = 1) (hb0₂ : simplicialBetti K₂ hK₂ 0 = 1)
    (hb1₁ : simplicialBetti K₁ hK₁ 1 = 0) (hb1₂ : simplicialBetti K₂ hK₂ 1 = 0)
    (hinter : 1 ≤ simplicialBetti (K₁ ∩ K₂) (hK₁.inter hK₂) 0) :
    simplicialBetti (K₁ ∪ K₂) (hK₁.union hK₂) 1 =
      simplicialBetti (K₁ ∩ K₂) (hK₁.inter hK₂) 0 - 1 := by
  have hrngD0 := (mv_h0_finranks hK₁ hK₂ hb0₁ hb0₂ hinter).2
  -- β₁(K_i) = 0 implies ker d₁^{K_i} = range d₀^{K_i}.
  have hker_eq_rng1 : LinearMap.ker (simplicialCoboundary K₁ hK₁ 1) =
      LinearMap.range (simplicialCoboundary K₁ hK₁ 0) := by
    have hle := simplicialCoboundary_range_le_ker K₁ hK₁ 0
    have hdim_le := Submodule.finrank_mono hle
    have hb1' : Module.finrank ℝ (LinearMap.ker (simplicialCoboundary K₁ hK₁ (0 + 1))) -
        Module.finrank ℝ (LinearMap.range (simplicialCoboundary K₁ hK₁ 0)) = 0 := hb1₁
    have hdim_eq : Module.finrank ℝ (LinearMap.range (simplicialCoboundary K₁ hK₁ 0)) =
        Module.finrank ℝ (LinearMap.ker (simplicialCoboundary K₁ hK₁ (0 + 1))) := by omega
    exact (Submodule.eq_of_le_of_finrank_eq hle hdim_eq).symm
  have hker_eq_rng2 : LinearMap.ker (simplicialCoboundary K₂ hK₂ 1) =
      LinearMap.range (simplicialCoboundary K₂ hK₂ 0) := by
    have hle := simplicialCoboundary_range_le_ker K₂ hK₂ 0
    have hdim_le := Submodule.finrank_mono hle
    have hb2' : Module.finrank ℝ (LinearMap.ker (simplicialCoboundary K₂ hK₂ (0 + 1))) -
        Module.finrank ℝ (LinearMap.range (simplicialCoboundary K₂ hK₂ 0)) = 0 := hb1₂
    have hdim_eq : Module.finrank ℝ (LinearMap.range (simplicialCoboundary K₂ hK₂ 0)) =
        Module.finrank ℝ (LinearMap.ker (simplicialCoboundary K₂ hK₂ (0 + 1))) := by omega
    exact (Submodule.eq_of_le_of_finrank_eq hle hdim_eq).symm
  -- Zero-extension lift0 : C^0(K₁ ∩ K₂) → C^0(K₁)
  let lift0 : SimplicialCochain (K₁ ∩ K₂) 0 →ₗ[ℝ] SimplicialCochain K₁ 0 :=
    cochainZeroExt (K := K₁ ∩ K₂) (L := K₁) 0
  have hlift0_res : ∀ η, cochainRestrict Finset.inter_subset_left 0 (lift0 η) = η := fun η => by
    ext σ
    show (if h : σ.1 ∈ K₁ ∩ K₂ then η ⟨σ.1, h, σ.2.2⟩ else 0) = η σ
    rw [dif_pos σ.2.1]
  have hlift0_diff : ∀ η, mvDiff K₁ K₂ 0 (lift0 η, 0) = η := fun η => by
    ext σ
    change (if h : σ.1 ∈ K₁ ∩ K₂ then η ⟨σ.1, h, σ.2.2⟩ else 0) - 0 = η σ
    simp [σ.2.1]
  -- Explicit connecting lift δ_raw : ker d₀^{K₁ ∩ K₂} → ker d₁^{K₁ ∪ K₂}
  let rawC1 : LinearMap.ker (simplicialCoboundary (K₁ ∩ K₂) (hK₁.inter hK₂) 0) →ₗ[ℝ]
      SimplicialCochain (K₁ ∪ K₂) 1 :=
    (cochainZeroExt (K := K₁) (L := K₁ ∪ K₂) 1).comp
      ((simplicialCoboundary K₁ hK₁ 0).comp
        (lift0.comp (LinearMap.ker (simplicialCoboundary (K₁ ∩ K₂) (hK₁.inter hK₂) 0)).subtype))
  have hraw_res : ∀ η : LinearMap.ker (simplicialCoboundary (K₁ ∩ K₂) (hK₁.inter hK₂) 0),
      mvRes K₁ K₂ 1 (rawC1 η) = (simplicialCoboundary K₁ hK₁ 0 (lift0 η.1), 0) := fun η => by
    refine Prod.ext ?_ ?_
    · ext e; simp [mvRes, cochainRestrict, rawC1, cochainZeroExt, e.2.1]
    · ext e
      change (if h1 : e.1 ∈ K₁ then simplicialCoboundary K₁ hK₁ 0 (lift0 η.1) ⟨e.1, h1, e.2.2⟩ else 0) = 0
      split_ifs with h1
      · have hcomm := cochainRestrict_comm_coboundary (hK₁.inter hK₂) hK₁
          Finset.inter_subset_left 0 (lift0 η.1)
        rw [hlift0_res η.1, η.2] at hcomm
        exact congrFun (congrArg (EuclideanSpace.equiv _ ℝ) hcomm)
          ⟨e.1, Finset.mem_inter.mpr ⟨h1, e.2.1⟩, e.2.2⟩
      · rfl
  let δRaw : LinearMap.ker (simplicialCoboundary (K₁ ∩ K₂) (hK₁.inter hK₂) 0) →ₗ[ℝ]
      LinearMap.ker (simplicialCoboundary (K₁ ∪ K₂) (hK₁.union hK₂) 1) :=
    LinearMap.codRestrict _ rawC1 fun η => by
      rw [LinearMap.mem_ker]
      apply mvRes_injective K₁ K₂ 2
      refine Prod.ext ?_ ?_
      · change cochainRestrict Finset.subset_union_left 2 _ = 0
        rw [cochainRestrict_comm_coboundary hK₁ (hK₁.union hK₂)]
        have hfst : cochainRestrict Finset.subset_union_left 1 (rawC1 η) =
            simplicialCoboundary K₁ hK₁ 0 (lift0 η.1) := congrArg Prod.fst (hraw_res η)
        rw [hfst]
        have hcomp := LinearMap.congr_fun (simplicialCoboundary_comp_zero K₁ hK₁ 0) (lift0 η.1)
        exact hcomp
      · change cochainRestrict Finset.subset_union_right 2 _ = 0
        rw [cochainRestrict_comm_coboundary hK₂ (hK₁.union hK₂)]
        have hsnd : cochainRestrict Finset.subset_union_right 1 (rawC1 η) = 0 :=
          congrArg Prod.snd (hraw_res η)
        rw [hsnd, map_zero]
  -- Coboundary submodule B ≤ ker d₁^{K₁ ∪ K₂} and connecting homomorphism δ : ker d₀^{K₁∩K₂} → ker d₁ / B
  let Z1 := LinearMap.ker (simplicialCoboundary (K₁ ∪ K₂) (hK₁.union hK₂) 1)
  let B1 : Submodule ℝ Z1 :=
    (LinearMap.range (simplicialCoboundary (K₁ ∪ K₂) (hK₁.union hK₂) 0)).comap Z1.subtype
  let δ : LinearMap.ker (simplicialCoboundary (K₁ ∩ K₂) (hK₁.inter hK₂) 0) →ₗ[ℝ] (Z1 ⧸ B1) :=
    B1.mkQ.comp δRaw
  have hδRaw_sub : ∀ η, Z1.subtype (δRaw η) = rawC1 η := fun _ => rfl
  -- Fact 1: δ is surjective
  have hδ_surj : Function.Surjective δ := by
    intro qα
    obtain ⟨α, rfl⟩ := Submodule.Quotient.mk_surjective B1 qα
    have hα1_ker : cochainRestrict Finset.subset_union_left 1 α.1 ∈
        LinearMap.ker (simplicialCoboundary K₁ hK₁ 1) := by
      rw [LinearMap.mem_ker, ← cochainRestrict_comm_coboundary hK₁ (hK₁.union hK₂), α.2, map_zero]
    have hα2_ker : cochainRestrict Finset.subset_union_right 1 α.1 ∈
        LinearMap.ker (simplicialCoboundary K₂ hK₂ 1) := by
      rw [LinearMap.mem_ker, ← cochainRestrict_comm_coboundary hK₂ (hK₁.union hK₂), α.2, map_zero]
    rw [hker_eq_rng1] at hα1_ker
    rw [hker_eq_rng2] at hα2_ker
    obtain ⟨f₁, hf₁⟩ := hα1_ker
    obtain ⟨f₂, hf₂⟩ := hα2_ker
    let η0 : SimplicialCochain (K₁ ∩ K₂) 0 := mvDiff K₁ K₂ 0 (f₁, f₂)
    have hη0_ker : η0 ∈ LinearMap.ker (simplicialCoboundary (K₁ ∩ K₂) (hK₁.inter hK₂) 0) := by
      rw [LinearMap.mem_ker]
      change simplicialCoboundary (K₁ ∩ K₂) (hK₁.inter hK₂) 0
        (cochainRestrict Finset.inter_subset_left 0 f₁ -
          cochainRestrict Finset.inter_subset_right 0 f₂) = 0
      rw [map_sub, ← cochainRestrict_comm_coboundary (hK₁.inter hK₂) hK₁,
        ← cochainRestrict_comm_coboundary (hK₁.inter hK₂) hK₂, hf₁, hf₂]
      exact mvDiff_comp_mvRes K₁ K₂ 1 α.1
    refine ⟨⟨η0, hη0_ker⟩, ?_⟩
    change Submodule.Quotient.mk (δRaw ⟨η0, hη0_ker⟩) = Submodule.Quotient.mk α
    rw [Submodule.Quotient.eq]
    -- Show δRaw ⟨η0, _⟩ - α ∈ B1, i.e. (rawC1 ⟨η0, _⟩ - α.1) ∈ range d₀^{K₁ ∪ K₂}
    have hdiff0 : mvDiff K₁ K₂ 0 (lift0 η0 - f₁, -f₂) = 0 := by
      have h1 : (lift0 η0 - f₁, -f₂) = (lift0 η0, 0) - (f₁, f₂) := by ext <;> simp
      rw [h1, map_sub, hlift0_diff η0]; exact sub_self _
    obtain ⟨g, hg⟩ := mvExact_ker_diff_le_range_res K₁ K₂ 0 hdiff0
    refine ⟨g, ?_⟩
    apply mvRes_injective K₁ K₂ 1
    rw [map_sub, hδRaw_sub, map_sub, hraw_res ⟨η0, hη0_ker⟩]
    refine Prod.ext ?_ ?_
    · change cochainRestrict Finset.subset_union_left 1 _ =
        simplicialCoboundary K₁ hK₁ 0 (lift0 η0) - cochainRestrict Finset.subset_union_left 1 α.1
      rw [cochainRestrict_comm_coboundary hK₁ (hK₁.union hK₂)]
      have hfst : cochainRestrict Finset.subset_union_left 0 g = lift0 η0 - f₁ := congrArg Prod.fst hg
      rw [hfst, map_sub, hf₁]
    · change cochainRestrict Finset.subset_union_right 1 _ =
        0 - cochainRestrict Finset.subset_union_right 1 α.1
      rw [cochainRestrict_comm_coboundary hK₂ (hK₁.union hK₂)]
      have hsnd : cochainRestrict Finset.subset_union_right 0 g = -f₂ := congrArg Prod.snd hg
      rw [hsnd, map_neg, hf₂, zero_sub]
  -- Fact 2: ker δ = range (mvD0Map hK₁ hK₂)
  have hδ_ker : LinearMap.ker δ = LinearMap.range (mvD0Map hK₁ hK₂) := by
    ext η
    simp only [LinearMap.mem_ker, LinearMap.mem_range, δ, LinearMap.comp_apply,
      Submodule.mkQ_apply, Submodule.Quotient.mk_eq_zero]
    constructor
    · rintro ⟨g, hg⟩
      rw [hδRaw_sub] at hg
      have hres : mvRes K₁ K₂ 1 (simplicialCoboundary (K₁ ∪ K₂) (hK₁.union hK₂) 0 g) =
          mvRes K₁ K₂ 1 (rawC1 η) := congrArg (mvRes K₁ K₂ 1) hg
      rw [hraw_res η] at hres
      let g₁ := cochainRestrict Finset.subset_union_left 0 g
      let g₂ := cochainRestrict Finset.subset_union_right 0 g
      have hc1 : lift0 η.1 - g₁ ∈ LinearMap.ker (simplicialCoboundary K₁ hK₁ 0) := by
        rw [LinearMap.mem_ker, map_sub, ← cochainRestrict_comm_coboundary hK₁ (hK₁.union hK₂)]
        have hfst : cochainRestrict Finset.subset_union_left 1
            (simplicialCoboundary (K₁ ∪ K₂) (hK₁.union hK₂) 0 g) =
            simplicialCoboundary K₁ hK₁ 0 (lift0 η.1) := congrArg Prod.fst hres
        rw [hfst, sub_self]
      have hc2 : -g₂ ∈ LinearMap.ker (simplicialCoboundary K₂ hK₂ 0) := by
        rw [LinearMap.mem_ker, map_neg, ← cochainRestrict_comm_coboundary hK₂ (hK₁.union hK₂)]
        have hsnd : cochainRestrict Finset.subset_union_right 1
            (simplicialCoboundary (K₁ ∪ K₂) (hK₁.union hK₂) 0 g) = 0 := congrArg Prod.snd hres
        rw [hsnd, neg_zero]
      refine ⟨(⟨lift0 η.1 - g₁, hc1⟩, ⟨-g₂, hc2⟩), Subtype.ext ?_⟩
      change mvDiff K₁ K₂ 0 (lift0 η.1 - g₁, -g₂) = η.1
      have hsplit : (lift0 η.1 - g₁, -g₂) = (lift0 η.1, 0) - mvRes K₁ K₂ 0 g := by
        ext <;> simp [g₁, g₂, mvRes]
      rw [hsplit, map_sub, hlift0_diff η.1, mvDiff_comp_mvRes K₁ K₂ 0 g, sub_zero]
    · rintro ⟨⟨c₁, c₂⟩, hEq⟩
      have hη : mvDiff K₁ K₂ 0 (c₁.1, c₂.1) = η.1 := congrArg Subtype.val hEq
      have hdiff0 : mvDiff K₁ K₂ 0 (lift0 η.1 - c₁.1, -c₂.1) = 0 := by
        have hsplit : (lift0 η.1 - c₁.1, -c₂.1) = (lift0 η.1, 0) - (c₁.1, c₂.1) := by ext <;> simp
        rw [hsplit, map_sub, hlift0_diff η.1, hη, sub_self]
      obtain ⟨g, hg⟩ := mvExact_ker_diff_le_range_res K₁ K₂ 0 hdiff0
      refine ⟨g, ?_⟩
      apply mvRes_injective K₁ K₂ 1
      rw [hδRaw_sub, hraw_res η]
      refine Prod.ext ?_ ?_
      · change cochainRestrict Finset.subset_union_left 1 _ = simplicialCoboundary K₁ hK₁ 0 (lift0 η.1)
        rw [cochainRestrict_comm_coboundary hK₁ (hK₁.union hK₂)]
        have hfst : cochainRestrict Finset.subset_union_left 0 g = lift0 η.1 - c₁.1 :=
          congrArg Prod.fst hg
        rw [hfst, map_sub, c₁.2, sub_zero]
      · change cochainRestrict Finset.subset_union_right 1 _ = 0
        rw [cochainRestrict_comm_coboundary hK₂ (hK₁.union hK₂)]
        have hsnd : cochainRestrict Finset.subset_union_right 0 g = -c₂.1 :=
          congrArg Prod.snd hg
        rw [hsnd, map_neg, c₂.2, neg_zero]
  -- Rank-nullity on δ and quotient finrank formula
  have hrn_δ := LinearMap.finrank_range_add_finrank_ker δ
  rw [LinearMap.range_eq_top.mpr hδ_surj, finrank_top, hδ_ker, hrngD0] at hrn_δ
  have hquot := Submodule.finrank_quotient_add_finrank B1
  have hB1_dim : Module.finrank ℝ B1 =
      Module.finrank ℝ (LinearMap.range (simplicialCoboundary (K₁ ∪ K₂) (hK₁.union hK₂) 0)) := by
    have hmap : B1.map Z1.subtype =
        LinearMap.range (simplicialCoboundary (K₁ ∪ K₂) (hK₁.union hK₂) 0) :=
      Submodule.map_comap_eq_of_le (by
        rw [Submodule.range_subtype]
        exact simplicialCoboundary_range_le_ker (K₁ ∪ K₂) (hK₁.union hK₂) 0)
    rw [← hmap, (Submodule.equivMapOfInjective Z1.subtype Subtype.val_injective B1).finrank_eq]
  rw [hB1_dim] at hquot
  change Module.finrank ℝ (LinearMap.ker (simplicialCoboundary (K₁ ∪ K₂) (hK₁.union hK₂) 1)) -
      Module.finrank ℝ (LinearMap.range (simplicialCoboundary (K₁ ∪ K₂) (hK₁.union hK₂) 0)) =
    Module.finrank ℝ (LinearMap.ker (simplicialCoboundary (K₁ ∩ K₂) (hK₁.inter hK₂) 0)) - 1
  have hZ1_eq : Module.finrank ℝ Z1 =
      Module.finrank ℝ (LinearMap.ker (simplicialCoboundary (K₁ ∪ K₂) (hK₁.union hK₂) 1)) := rfl
  omega

-- =============================================================================
-- Section 6: Concrete ∂Δ³ ∪ C₃ Euler-Proxy Failure Witness (χ = 0 while β₁ = 2)
-- =============================================================================

/-- Hollow tetrahedron `∂Δ³` embedded on vertices `{0, 1, 2, 3} ⊆ Fin 6`. -/
def hollowTetrahedronComplex : Finset (Finset (Fin 6)) :=
  (({0, 1, 2, 3} : Finset (Fin 6)).powerset.erase ∅).erase {0, 1, 2, 3}

/-- Hollow 3-cycle `C₃` on vertices `{0, 4, 5} ⊆ Fin 6` (wedged at vertex `0`). -/
def wedgeTriangleCycleComplex : Finset (Finset (Fin 6)) :=
  {{0}, {4}, {5}, {0, 4}, {4, 5}, {0, 5}}

/-- Piece `K₁ = ∂Δ³ ∪ C₃` on `Fin 6`: has `χ(K₁) = 1` despite non-trivial `β₁ = 1, β₂ = 1`. -/
def eulerProxyFailurePieceK1 : Finset (Finset (Fin 6)) :=
  hollowTetrahedronComplex ∪ wedgeTriangleCycleComplex

/-- Acyclic 1-simplex bridge `K₂ = {{3}, {4}, {3, 4}}` on `Fin 6` (cone with apex `3`). -/
def eulerProxyFailureBridgeK2 : Finset (Finset (Fin 6)) :=
  {{3}, {4}, {3, 4}}

/-- Glued complex `K₁ ∪ K₂` on `Fin 6`: `χ = 0` (Euler loop proxy `1 - χ = 1`) while `β₁ = 2`. -/
def eulerProxyFailureUnion : Finset (Finset (Fin 6)) :=
  eulerProxyFailurePieceK1 ∪ eulerProxyFailureBridgeK2

/-- `K₁ = ∂Δ³ ∪ C₃` is a valid simplicial complex. -/
theorem eulerProxyFailurePieceK1_isSimplicialComplex :
    IsSimplicialComplex eulerProxyFailurePieceK1 := by
  have h1 : IsSimplicialComplex hollowTetrahedronComplex := by
    refine ⟨by decide, fun T S hT hSne hST => ?_⟩
    simp only [hollowTetrahedronComplex, Finset.mem_erase, Finset.mem_powerset] at hT ⊢
    refine ⟨fun hu => hT.1 (Finset.Subset.antisymm hT.2.2 (hu ▸ hST)),
      Finset.Nonempty.ne_empty hSne, hST.trans hT.2.2⟩
  have h2 : IsSimplicialComplex wedgeTriangleCycleComplex := by
    refine ⟨by decide, fun T S hT hSne hST => ?_⟩
    have hmem : S ∈ T.powerset.erase ∅ :=
      Finset.mem_erase.mpr ⟨Finset.Nonempty.ne_empty hSne, Finset.mem_powerset.mpr hST⟩
    have hsub : ∀ T' ∈ wedgeTriangleCycleComplex, T'.powerset.erase ∅ ⊆ wedgeTriangleCycleComplex := by
      decide
    exact hsub T hT hmem
  exact h1.union h2

/-- `K₂ = {{3}, {4}, {3, 4}}` is a valid simplicial complex. -/
theorem eulerProxyFailureBridgeK2_isSimplicialComplex :
    IsSimplicialComplex eulerProxyFailureBridgeK2 := by
  refine ⟨by decide, fun T S hT hSne hST => ?_⟩
  have hmem : S ∈ T.powerset.erase ∅ :=
    Finset.mem_erase.mpr ⟨Finset.Nonempty.ne_empty hSne, Finset.mem_powerset.mpr hST⟩
  have hsub : ∀ T' ∈ eulerProxyFailureBridgeK2, T'.powerset.erase ∅ ⊆ eulerProxyFailureBridgeK2 := by
    decide
  exact hsub T hT hmem

/-- `K₁ ∪ K₂` is a valid simplicial complex. -/
theorem eulerProxyFailureUnion_isSimplicialComplex :
    IsSimplicialComplex eulerProxyFailureUnion :=
  eulerProxyFailurePieceK1_isSimplicialComplex.union eulerProxyFailureBridgeK2_isSimplicialComplex

private lemma star_vertex0_betti0_one {K : Finset (Finset (Fin 6))} (hK : IsSimplicialComplex K)
    (h0 : ({0} : Finset (Fin 6)) ∈ K)
    (hstar : ∀ v : Fin 6, v ≠ 0 → ({v} : Finset (Fin 6)) ∈ K → ({0, v} : Finset (Fin 6)) ∈ K) :
    simplicialBetti K hK 0 = 1 := by
  unfold simplicialBetti
  let v₀ : {S : Finset (Fin 6) // S ∈ K ∧ S.card = 1} := ⟨{0}, h0, Finset.card_singleton 0⟩
  let one0 : SimplicialCochain K 0 := (EuclideanSpace.equiv _ ℝ).symm fun _ => 1
  have hone_ker : one0 ∈ LinearMap.ker (simplicialCoboundary K hK 0) := by
    rw [LinearMap.mem_ker]; ext e
    change (∑ j : Fin 2, (-1 : ℝ) ^ (j : ℕ) * one0 (faceSimplex hK e j)) = 0
    rw [Fin.sum_univ_two]; simp [one0]
  have hker_eq : LinearMap.ker (simplicialCoboundary K hK 0) = Submodule.span ℝ {one0} := by
    apply le_antisymm
    · intro ω hω
      rw [LinearMap.mem_ker] at hω
      have hconst : ∀ σ : {S : Finset (Fin 6) // S ∈ K ∧ S.card = 1}, ω σ = ω v₀ := fun σ => by
        obtain ⟨v, hv⟩ := Finset.card_eq_one.mp σ.2.2
        by_cases hv0 : v = 0
        · exact congrArg ω (Subtype.ext (by rw [hv, hv0]))
        · have he_mem : ({0, v} : Finset (Fin 6)) ∈ K := hstar v hv0 (hv ▸ σ.2.1)
          let e : {S : Finset (Fin 6) // S ∈ K ∧ S.card = 2} :=
            ⟨{0, v}, he_mem, Finset.card_pair (Ne.symm hv0)⟩
          have he0 : simplicialCoboundary K hK 0 ω e = 0 := by rw [hω]; rfl
          change (∑ j : Fin 2, (-1 : ℝ) ^ (j : ℕ) * ω (faceSimplex hK e j)) = 0 at he0
          rw [Fin.sum_univ_two] at he0
          have h0lt : (0 : Fin 6) < v := Fin.pos_iff_ne_zero.mpr hv0
          have hord0 : e.1.orderEmbOfFin e.2.2 0 = 0 := by
            have hm0 := Finset.orderEmbOfFin_mem e.1 e.2.2 0
            have hm1 := Finset.orderEmbOfFin_mem e.1 e.2.2 1
            have hlt01 := (e.1.orderEmbOfFin e.2.2).strictMono (show (0 : Fin 2) < 1 by decide)
            rcases Finset.mem_insert.mp hm0 with h | h
            · exact h
            · rcases Finset.mem_insert.mp hm1 with h1 | h1
              · rw [Finset.mem_singleton.mp h, h1] at hlt01; exact absurd hlt01 (not_lt.mpr (Fin.zero_le v))
              · rw [Finset.mem_singleton.mp h, Finset.mem_singleton.mp h1] at hlt01; exact absurd hlt01 (lt_irrefl _)
          have hord1 : e.1.orderEmbOfFin e.2.2 1 = v := by
            have hm1 := Finset.orderEmbOfFin_mem e.1 e.2.2 1
            have hlt01 := (e.1.orderEmbOfFin e.2.2).strictMono (show (0 : Fin 2) < 1 by decide)
            rcases Finset.mem_insert.mp hm1 with h1 | h1
            · rw [hord0, h1] at hlt01; exact absurd hlt01 (lt_irrefl _)
            · exact Finset.mem_singleton.mp h1
          have hf0 : faceSimplex hK e 0 = σ := Subtype.ext (by
            change ({0, v} : Finset (Fin 6)).erase (e.1.orderEmbOfFin e.2.2 0) = σ.1
            rw [hord0, hv, Finset.erase_insert (Finset.notMem_singleton.mpr (Ne.symm hv0))])
          have hf1 : faceSimplex hK e 1 = v₀ := Subtype.ext (by
            change ({0, v} : Finset (Fin 6)).erase (e.1.orderEmbOfFin e.2.2 1) = {0}
            rw [hord1, Finset.pair_comm, Finset.erase_insert (Finset.notMem_singleton.mpr hv0)])
          rw [hf0, hf1] at he0; simp at he0; linarith
      have hEq : ω = ω v₀ • one0 := by ext σ; simp [one0, hconst σ]
      rw [hEq]
      exact Submodule.smul_mem _ _ (Submodule.subset_span (Set.mem_singleton one0))
    · exact Submodule.span_le.mpr (Set.singleton_subset_iff.mpr hone_ker)
  rw [hker_eq, finrank_span_singleton]
  intro h0'
  have : one0 v₀ = 0 := by rw [h0']; rfl
  simp [one0] at this

private lemma betti2_eq_one_of_same_triangles_as_d3
    {K : Finset (Finset (Fin 6))} (hK : IsSimplicialComplex K)
    (hdim : ∀ S ∈ K, S.card ≤ 3)
    (htri : ∀ S : Finset (Fin 6), S.card = 3 → (S ∈ K ↔ S ⊆ ({0, 1, 2, 3} : Finset (Fin 6))))
    (hedge : ∀ S : Finset (Fin 6), S.card = 2 → S ⊆ ({0, 1, 2, 3} : Finset (Fin 6)) → S ∈ K) :
    simplicialBetti K hK 2 = 1 := by
  classical
  set D3 := nerveNonemptySimplices (hollowSphereChart 2)
  have hD3 : IsSimplicialComplex D3 := nerve_isSimplicialComplex (hollowSphereChart 2)
  have hD3_b2 : simplicialBetti D3 hD3 2 = 1 := by
    simpa using hollowSphereChart_betti_exact 2 2
  have hD3_mem : ∀ T : Finset (Fin 4), T ∈ D3 ↔ T.Nonempty ∧ T ≠ Finset.univ := fun T => by
    have hU := hollowSphereChart_isHollowSimplexNerve 2
    simp only [D3, nerveNonemptySimplices, Finset.mem_filter, Finset.mem_univ, true_and]
    exact ⟨fun ⟨hne, hs⟩ => ⟨hne, fun hu => hollowSimplexNerve_not_cechSimplex_univ hU (hu ▸ hs)⟩,
      fun ⟨hne, hnu⟩ => ⟨hne, hU.1 T hne hnu⟩⟩
  let emb : Fin 4 ↪o Fin 6 := Fin.castLEOrderEmb (by omega)
  let mapS : Finset (Fin 4) → Finset (Fin 6) := fun T => T.map emb.toEmbedding
  have hmapS_sub : ∀ T : Finset (Fin 4), mapS T ⊆ ({0, 1, 2, 3} : Finset (Fin 6)) := fun T x hx => by
    obtain ⟨a, _, ha⟩ := Finset.mem_map.mp hx
    rw [← ha]
    fin_cases a <;> simp [emb]
  have hmapS_card : ∀ T : Finset (Fin 4), (mapS T).card = T.card := fun T =>
    Finset.card_map emb.toEmbedding
  have hmapS_ord : ∀ (T : Finset (Fin 4)) {n : ℕ} (hT : T.card = n) (hM : (mapS T).card = n) (j : Fin n),
      (mapS T).orderEmbOfFin hM j = emb (T.orderEmbOfFin hT j) := fun T n hT hM => by
    have hfn : (mapS T).orderEmbOfFin hM = fun j : Fin n => emb (T.orderEmbOfFin hT j) := by
      apply strictMono_eq_of_range_eq (Finset.orderEmbOfFin _ hM).strictMono
        (emb.strictMono.comp (T.orderEmbOfFin hT).strictMono)
      intro x
      constructor
      · rintro ⟨j, hj⟩
        have hm := Finset.orderEmbOfFin_mem (mapS T) hM j
        rw [hj] at hm
        obtain ⟨a, haT, ha⟩ := Finset.mem_map.mp hm
        have hrange := Finset.range_orderEmbOfFin T hT
        have hamem : a ∈ Set.range (T.orderEmbOfFin hT) := by rw [hrange]; exact haT
        obtain ⟨k, hk⟩ := hamem
        exact ⟨k, by change emb (T.orderEmbOfFin hT k) = x; rw [hk]; exact ha⟩
      · rintro ⟨j, hj⟩
        have hm : emb (T.orderEmbOfFin hT j) ∈ mapS T :=
          Finset.mem_map.mpr ⟨T.orderEmbOfFin hT j, Finset.orderEmbOfFin_mem T hT j, rfl⟩
        have hrange := Finset.range_orderEmbOfFin (mapS T) hM
        have hxmem : x ∈ Set.range ((mapS T).orderEmbOfFin hM) := by
          rw [hrange, ← hj]; exact hm
        exact hxmem
    intro j; exact congrFun hfn j
  let unmapS : Finset (Fin 6) → Finset (Fin 4) := fun S =>
    S.preimage emb (fun _ _ _ _ h => emb.injective h)
  have hmap_unmap : ∀ S : Finset (Fin 6), S ⊆ ({0, 1, 2, 3} : Finset (Fin 6)) → mapS (unmapS S) = S := by
    intro S hS
    ext x
    simp only [mapS, unmapS, Finset.mem_map, Finset.mem_preimage, RelEmbedding.coe_toEmbedding]
    constructor
    · rintro ⟨a, ha, rfl⟩; exact ha
    · intro hx
      have hx4 : x.val < 4 := by
        have := hS hx
        fin_cases x <;> simp at this ⊢
      exact ⟨⟨x.val, hx4⟩, by simpa [emb] using hx, Fin.ext rfl⟩
  have hunmap_map : ∀ T : Finset (Fin 4), unmapS (mapS T) = T := fun T => by
    ext a
    simp [mapS, unmapS]
  have hunmap_card : ∀ S : Finset (Fin 6), S ⊆ ({0, 1, 2, 3} : Finset (Fin 6)) →
      (unmapS S).card = S.card := fun S hS => by
    rw [← hmapS_card (unmapS S), hmap_unmap S hS]
  -- Linear equivalence Φ₂ : C²(D3) ≃ₗ C²(K)
  let Φ₂ : SimplicialCochain D3 2 ≃ₗ[ℝ] SimplicialCochain K 2 :=
    { toFun := fun ω => (EuclideanSpace.equiv _ ℝ).symm fun τ =>
        have hsub := (htri τ.1 τ.2.2).mp τ.2.1
        have hcard : (unmapS τ.1).card = 3 := by rw [hunmap_card τ.1 hsub, τ.2.2]
        have hmem : unmapS τ.1 ∈ D3 := (hD3_mem _).mpr ⟨Finset.card_pos.mp (by omega), fun hu => by
          have := congrArg Finset.card hu; simp at this; omega⟩
        ω ⟨unmapS τ.1, hmem, hcard⟩
      invFun := fun ω => (EuclideanSpace.equiv _ ℝ).symm fun τ =>
        have hcard : (mapS τ.1).card = 3 := by rw [hmapS_card, τ.2.2]
        have hmem : mapS τ.1 ∈ K := (htri (mapS τ.1) hcard).mpr (hmapS_sub τ.1)
        ω ⟨mapS τ.1, hmem, hcard⟩
      left_inv := fun ω => by ext τ; simp [hunmap_map]
      right_inv := fun ω => by
        ext τ
        have hsub := (htri τ.1 τ.2.2).mp τ.2.1
        simp [hmap_unmap τ.1 hsub]
      map_add' := fun _ _ => by ext τ; rfl
      map_smul' := fun _ _ => by ext τ; rfl }
  -- Restriction R₁ : C¹(K) →ₗ C¹(D3) and zero-extension E₁ : C¹(D3) →ₗ C¹(K)
  let R₁ : SimplicialCochain K 1 →ₗ[ℝ] SimplicialCochain D3 1 :=
    { toFun := fun ω => (EuclideanSpace.equiv _ ℝ).symm fun e =>
        have hcard : (mapS e.1).card = 2 := by rw [hmapS_card, e.2.2]
        have hmem : mapS e.1 ∈ K := hedge (mapS e.1) hcard (hmapS_sub e.1)
        ω ⟨mapS e.1, hmem, hcard⟩
      map_add' := fun _ _ => by ext e; rfl
      map_smul' := fun _ _ => by ext e; rfl }
  let toD3Edge : ∀ (e : {S : Finset (Fin 6) // S ∈ K ∧ S.card = 2}),
      e.1 ⊆ ({0, 1, 2, 3} : Finset (Fin 6)) → {S : Finset (Fin 4) // S ∈ D3 ∧ S.card = 2} :=
    fun e hsub =>
      have hcard : (unmapS e.1).card = 2 := by rw [hunmap_card e.1 hsub, e.2.2]
      have hmem : unmapS e.1 ∈ D3 := (hD3_mem _).mpr ⟨Finset.card_pos.mp (by omega), fun hu => by
        have := congrArg Finset.card hu; simp at this; omega⟩
      ⟨unmapS e.1, hmem, hcard⟩
  let E₁ : SimplicialCochain D3 1 →ₗ[ℝ] SimplicialCochain K 1 :=
    { toFun := fun ω => (EuclideanSpace.equiv _ ℝ).symm fun e =>
        if hsub : e.1 ⊆ ({0, 1, 2, 3} : Finset (Fin 6)) then ω (toD3Edge e hsub) else 0
      map_add' := fun ω₁ ω₂ => by
        ext e
        show (if hsub : e.1 ⊆ ({0, 1, 2, 3} : Finset (Fin 6)) then (ω₁ + ω₂) (toD3Edge e hsub) else (0 : ℝ)) =
          (if hsub : e.1 ⊆ ({0, 1, 2, 3} : Finset (Fin 6)) then ω₁ (toD3Edge e hsub) else (0 : ℝ)) +
          (if hsub : e.1 ⊆ ({0, 1, 2, 3} : Finset (Fin 6)) then ω₂ (toD3Edge e hsub) else (0 : ℝ))
        split_ifs <;> simp
      map_smul' := fun r ω => by
        ext e
        show (if hsub : e.1 ⊆ ({0, 1, 2, 3} : Finset (Fin 6)) then (r • ω) (toD3Edge e hsub) else (0 : ℝ)) =
          r * (if hsub : e.1 ⊆ ({0, 1, 2, 3} : Finset (Fin 6)) then ω (toD3Edge e hsub) else (0 : ℝ))
        split_ifs <;> simp }
  have hRE : ∀ η : SimplicialCochain D3 1, R₁ (E₁ η) = η := fun η => by
    ext e
    have hsub := hmapS_sub e.1
    have hcard : (mapS e.1).card = 2 := by rw [hmapS_card, e.2.2]
    have hmem : mapS e.1 ∈ K := hedge (mapS e.1) hcard hsub
    show (if h' : mapS e.1 ⊆ ({0, 1, 2, 3} : Finset (Fin 6)) then
      η (toD3Edge ⟨mapS e.1, hmem, hcard⟩ h') else (0 : ℝ)) = η e
    rw [dif_pos hsub]
    exact congrArg (fun x => η x) (Subtype.ext (hunmap_map e.1))
  have hcomm : ∀ ω : SimplicialCochain K 1,
      simplicialCoboundary K hK 1 ω = Φ₂ (simplicialCoboundary D3 hD3 1 (R₁ ω)) := fun ω => by
    ext τ
    have hsub := (htri τ.1 τ.2.2).mp τ.2.1
    set T := unmapS τ.1
    have hT_card : T.card = 3 := by rw [hunmap_card τ.1 hsub, τ.2.2]
    have hT_mem : T ∈ D3 := (hD3_mem T).mpr ⟨Finset.card_pos.mp (by omega), fun hu => by
      have := congrArg Finset.card hu; simp at this; omega⟩
    have hT_map : mapS T = τ.1 := hmap_unmap τ.1 hsub
    show (∑ j : Fin 3, (-1 : ℝ) ^ (j : ℕ) * ω (faceSimplex hK τ j)) =
      ∑ j : Fin 3, (-1 : ℝ) ^ (j : ℕ) *
        ω ⟨mapS (faceSimplex hD3 ⟨T, hT_mem, hT_card⟩ j).1,
          hedge _ (by rw [hmapS_card, (faceSimplex hD3 ⟨T, hT_mem, hT_card⟩ j).2.2])
            (hmapS_sub _),
          by rw [hmapS_card, (faceSimplex hD3 ⟨T, hT_mem, hT_card⟩ j).2.2]⟩
    refine Finset.sum_congr rfl fun j _ => ?_
    congr 1
    refine congrArg (fun x => ω x) (Subtype.ext ?_)
    change τ.1.erase (τ.1.orderEmbOfFin τ.2.2 j) =
      mapS (T.erase (T.orderEmbOfFin hT_card j))
    have hord := hmapS_ord T hT_card (by rw [hT_map, τ.2.2]) j
    have hord' : τ.1.orderEmbOfFin τ.2.2 j = emb (T.orderEmbOfFin hT_card j) := by
      simpa [hT_map] using hord
    rw [hord', ← hT_map]
    ext x
    simp only [mapS, Finset.mem_erase, Finset.mem_map, RelEmbedding.coe_toEmbedding]
    constructor
    · rintro ⟨hne, a, haT, rfl⟩
      exact ⟨a, ⟨fun h => hne (by rw [h]), haT⟩, rfl⟩
    · rintro ⟨a, ⟨hne, haT⟩, rfl⟩
      exact ⟨fun h => hne (emb.injective h), a, haT, rfl⟩
  -- Range equality up to Φ₂
  have hrng_map : (LinearMap.range (simplicialCoboundary D3 hD3 1)).map Φ₂.toLinearMap =
      LinearMap.range (simplicialCoboundary K hK 1) := by
    ext α
    simp only [Submodule.mem_map, LinearMap.mem_range, LinearEquiv.coe_coe]
    constructor
    · rintro ⟨_, ⟨η, rfl⟩, rfl⟩
      refine ⟨E₁ η, ?_⟩
      rw [hcomm (E₁ η), hRE η]
    · rintro ⟨ω, rfl⟩
      exact ⟨simplicialCoboundary D3 hD3 1 (R₁ ω), ⟨R₁ ω, rfl⟩, (hcomm ω).symm⟩
  have hrng_dim : Module.finrank ℝ (LinearMap.range (simplicialCoboundary K hK 1)) =
      Module.finrank ℝ (LinearMap.range (simplicialCoboundary D3 hD3 1)) := by
    rw [← hrng_map, LinearEquiv.finrank_map_eq]
  -- Both K and D3 have no 3-simplices, so ker d₂ = ⊤ in both!
  have hK_no3 : complexFVec K 3 = 0 := by
    unfold complexFVec
    rw [Finset.card_eq_zero, Finset.eq_empty_iff_forall_notMem]
    intro S hS
    obtain ⟨hSK, hc⟩ := Finset.mem_filter.mp hS
    have := hdim S hSK; omega
  have hD3_no3 : complexFVec D3 3 = 0 := by
    unfold complexFVec
    rw [Finset.card_eq_zero, Finset.eq_empty_iff_forall_notMem]
    intro S hS
    obtain ⟨hSD, hc⟩ := Finset.mem_filter.mp hS
    exact ((hD3_mem S).mp hSD).2 (Finset.eq_univ_of_card S (by simpa using hc))
  have hkerK : Module.finrank ℝ (LinearMap.ker (simplicialCoboundary K hK 2)) =
      Module.finrank ℝ (SimplicialCochain K 2) := by
    have h0 : Module.finrank ℝ (SimplicialCochain K 3) = 0 := by
      rw [simplicialCochain_finrank_eq_complexFVec, hK_no3]
    have hr0 : Module.finrank ℝ (LinearMap.range (simplicialCoboundary K hK 2)) = 0 :=
      Nat.eq_zero_of_le_zero (h0 ▸ Submodule.finrank_le _)
    have hrn := LinearMap.finrank_range_add_finrank_ker (simplicialCoboundary K hK 2)
    omega
  have hkerD3 : Module.finrank ℝ (LinearMap.ker (simplicialCoboundary D3 hD3 2)) =
      Module.finrank ℝ (SimplicialCochain D3 2) := by
    have h0 : Module.finrank ℝ (SimplicialCochain D3 3) = 0 := by
      rw [simplicialCochain_finrank_eq_complexFVec, hD3_no3]
    have hr0 : Module.finrank ℝ (LinearMap.range (simplicialCoboundary D3 hD3 2)) = 0 :=
      Nat.eq_zero_of_le_zero (h0 ▸ Submodule.finrank_le _)
    have hrn := LinearMap.finrank_range_add_finrank_ker (simplicialCoboundary D3 hD3 2)
    omega
  simp only [simplicialBetti] at hD3_b2 ⊢
  rw [hkerK, hrng_dim, ← Φ₂.finrank_eq, ← hkerD3]
  exact hD3_b2

private lemma betti_ge3_zero_of_dim2 {K : Finset (Finset (Fin 6))} (hK : IsSimplicialComplex K)
    (hdim : ∀ S ∈ K, S.card ≤ 3) {q : ℕ} (hq : 3 ≤ q) :
    simplicialBetti K hK q = 0 := by
  have hf0 : complexFVec K q = 0 := by
    unfold complexFVec
    rw [Finset.card_eq_zero, Finset.eq_empty_iff_forall_notMem]
    intro S hS
    obtain ⟨hSK, hc⟩ := Finset.mem_filter.mp hS
    have := hdim S hSK; omega
  have hdim0 : Module.finrank ℝ (SimplicialCochain K q) = 0 := by
    rw [simplicialCochain_finrank_eq_complexFVec, hf0]
  have hker0 : Module.finrank ℝ (LinearMap.ker (simplicialCoboundary K hK q)) = 0 :=
    Nat.eq_zero_of_le_zero (hdim0 ▸ Submodule.finrank_le _)
  cases q with
  | zero => omega
  | succ q' => simp only [simplicialBetti]; rw [hker0, Nat.zero_sub]

/-- Piece `K₁ = ∂Δ³ ∪ C₃` has Euler characteristic `χ(K₁) = 1` (masquerading as acyclic to `χ`). -/
theorem eulerProxyFailurePieceK1_eulerChar :
    complexEulerChar eulerProxyFailurePieceK1 = 1 := by
  decide

/-- Piece `K₁ = ∂Δ³ ∪ C₃` is connected: `β₀(K₁) = 1`. -/
theorem eulerProxyFailurePieceK1_betti0 :
    simplicialBetti eulerProxyFailurePieceK1 eulerProxyFailurePieceK1_isSimplicialComplex 0 = 1 :=
  star_vertex0_betti0_one eulerProxyFailurePieceK1_isSimplicialComplex (by decide) (by decide)

/-- Piece `K₁ = ∂Δ³ ∪ C₃` retains the hollow `∂Δ³` 2-cavity: `β₂(K₁) = 1`. -/
theorem eulerProxyFailurePieceK1_betti2 :
    simplicialBetti eulerProxyFailurePieceK1 eulerProxyFailurePieceK1_isSimplicialComplex 2 = 1 :=
  betti2_eq_one_of_same_triangles_as_d3 eulerProxyFailurePieceK1_isSimplicialComplex
    (by decide) (by decide) (by decide)

/-- Piece `K₁ = ∂Δ³ ∪ C₃` has a 1-cycle `β₁(K₁) = 1` despite `χ(K₁) = 1`. -/
theorem eulerProxyFailurePieceK1_betti1 :
    simplicialBetti eulerProxyFailurePieceK1 eulerProxyFailurePieceK1_isSimplicialComplex 1 = 1 := by
  have hep := euler_poincare_betti_identity eulerProxyFailurePieceK1
    eulerProxyFailurePieceK1_isSimplicialComplex
  rw [eulerProxyFailurePieceK1_eulerChar, Fintype.card_fin] at hep
  have hdim : ∀ S ∈ eulerProxyFailurePieceK1, S.card ≤ 3 := by decide
  have hb3 := betti_ge3_zero_of_dim2 eulerProxyFailurePieceK1_isSimplicialComplex hdim (q := 3) (by omega)
  have hb4 := betti_ge3_zero_of_dim2 eulerProxyFailurePieceK1_isSimplicialComplex hdim (q := 4) (by omega)
  have hb5 := betti_ge3_zero_of_dim2 eulerProxyFailurePieceK1_isSimplicialComplex hdim (q := 5) (by omega)
  rw [show Finset.range 6 = {0, 1, 2, 3, 4, 5} by decide] at hep
  simp only [Finset.sum_insert, Finset.mem_insert, Finset.mem_singleton, Finset.sum_singleton,
    OfNat.zero_ne_ofNat, OfNat.one_ne_ofNat, Nat.reduceEqDiff, or_self, not_false_eq_true,
    eulerProxyFailurePieceK1_betti0, eulerProxyFailurePieceK1_betti2, hb3, hb4, hb5] at hep
  norm_num at hep
  omega

/-- Bridge `K₂ = {{3}, {4}, {3, 4}}` is an acyclic cone: `β_q(K₂) = if q = 0 then 1 else 0`. -/
theorem eulerProxyFailureBridgeK2_betti (q : ℕ) :
    simplicialBetti eulerProxyFailureBridgeK2 eulerProxyFailureBridgeK2_isSimplicialComplex q =
      if q = 0 then 1 else 0 :=
  cone_complex_betti_acyclic eulerProxyFailureBridgeK2_isSimplicialComplex 3 (by decide) (by decide) q

/-- The glued union `K₁ ∪ K₂` has `χ(K₁ ∪ K₂) = 0` (Euler loop proxy `1 - χ = 1`). -/
theorem eulerProxyFailureUnion_eulerChar :
    complexEulerChar eulerProxyFailureUnion = 0 := by
  decide

/-- The glued union `K₁ ∪ K₂` is connected: `β₀(K₁ ∪ K₂) = 1`. -/
theorem eulerProxyFailureUnion_betti0 :
    simplicialBetti eulerProxyFailureUnion eulerProxyFailureUnion_isSimplicialComplex 0 = 1 :=
  star_vertex0_betti0_one eulerProxyFailureUnion_isSimplicialComplex (by decide) (by decide)

/-- The glued union `K₁ ∪ K₂` preserves the `∂Δ³` 2-cavity: `β₂(K₁ ∪ K₂) = 1`. -/
theorem eulerProxyFailureUnion_betti2 :
    simplicialBetti eulerProxyFailureUnion eulerProxyFailureUnion_isSimplicialComplex 2 = 1 :=
  betti2_eq_one_of_same_triangles_as_d3 eulerProxyFailureUnion_isSimplicialComplex
    (by decide) (by decide) (by decide)

/-- **Euler-Proxy Failure Witness (`eulerProxyFailureUnion_betti1`):**
gluing `K₁ = ∂Δ³ ∪ C₃` (`χ = 1`) to the acyclic bridge `K₂ = {{3}, {4}, {3, 4}}` (`χ = 1`)
along two vertices yields `χ(K₁ ∪ K₂) = 0` (so the Euler proxy `1 - χ` predicts `1` loop),
whereas the true first Betti number is `β₁(K₁ ∪ K₂) = 2`. -/
theorem eulerProxyFailureUnion_betti1 :
    simplicialBetti eulerProxyFailureUnion eulerProxyFailureUnion_isSimplicialComplex 1 = 2 := by
  have hep := euler_poincare_betti_identity eulerProxyFailureUnion
    eulerProxyFailureUnion_isSimplicialComplex
  rw [eulerProxyFailureUnion_eulerChar, Fintype.card_fin] at hep
  have hdim : ∀ S ∈ eulerProxyFailureUnion, S.card ≤ 3 := by decide
  have hb3 := betti_ge3_zero_of_dim2 eulerProxyFailureUnion_isSimplicialComplex hdim (q := 3) (by omega)
  have hb4 := betti_ge3_zero_of_dim2 eulerProxyFailureUnion_isSimplicialComplex hdim (q := 4) (by omega)
  have hb5 := betti_ge3_zero_of_dim2 eulerProxyFailureUnion_isSimplicialComplex hdim (q := 5) (by omega)
  rw [show Finset.range 6 = {0, 1, 2, 3, 4, 5} by decide] at hep
  simp only [Finset.sum_insert, Finset.mem_insert, Finset.mem_singleton, Finset.sum_singleton,
    OfNat.zero_ne_ofNat, OfNat.one_ne_ofNat, Nat.reduceEqDiff, or_self, not_false_eq_true,
    eulerProxyFailureUnion_betti0, eulerProxyFailureUnion_betti2, hb3, hb4, hb5] at hep
  norm_num at hep
  omega

end SimplicialEckmannHodgeBetti

end

end AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus
