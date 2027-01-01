import Mathlib
import AtlasWhitebox.RDT.SimplexAttachmentBetti

/-!
# Subcomplex Excision, Accessibility Non-Reducibility to Cost, Catch-Surface Trapping & Nerve Discrepancy

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) formalization of the pure mathematical separation between finite
edge-weight modulation (metric resistance / cost) and subcomplex edge-masking (domain/availability
restriction), plus the `1 - ω` accessibility ceiling, catch-surface component trapping, and
map-vs-territory simplicial nerve discrepancy bounds:

1. **Finite Edge Weighting Cannot Alter Reachability (`SA1`):**
   - `weighted_cost_invariance_of_reachability`: for any graph/nerve edge relation `E` and any two
     strictly positive finite edge-weight functions `w₁, w₂ : ι → ι → ℝ`, reachability
     (`Relation.ReflTransGen`) is identically invariant under arbitrary finite reweighting.
2. **Subcomplex Edge-Masking Excision Strictly Separates Accessibility from Cost (`SA2`):**
   - `cut_excision_traps_trajectories`: masking edges crossing a cut `P : ι → Prop` (while keeping
     all vertices!) makes every vertex outside `P` unreachable from `P` along `E_avail`.
   - `accessibility_not_reducible_to_finite_cost`: explicit separation proving a connected territory
     nerve remains connected under every finite positive cost assignment `w`, yet becomes strictly
     disconnected under edge-masked availability excision.
3. **Catch-Surface Component Trapping (`SA3`):**
   - `excised_component_value_trap`: any finite trajectory constrained to the excised subcomplex
     `E_avail` starting in `P` remains bounded by the `P`-local ceiling `M_proxy`, strictly below
     an excised higher-value target `v_truth ∉ P` (formalizing proxy/catch-surface trapping!).
4. **Accessible-Fraction Correction Ceiling (`SA4`):**
   - `accessibility_ceiling_one_minus_omega`: on any finite nonempty type `α` partitioned by a
     predicate `Λ : α → Bool` into accessible `R = {Λ = false}` and inaccessible `Ω = {Λ = true}`,
     any `R`-supported edit fixing `Ω` modifies at most a `1 - |Ω|/|α|` fraction of states.
   - `accessibility_ceiling_tight_witness`: tightness witness achieving exact equality `1 - ω`.
5. **Map-vs-Territory Nerve Discrepancy & Simplicial Betti Budget (`SA5`):**
   - `map_territory_nerve_discrepancy_iff`: exact decomposition of edge mismatch into phantom
     (silent-closure) edges `E_map \ E_terr` and blind-spot edges `E_terr \ E_map`.
   - `map_territory_betti_discrepancy_budget`: composes natively with
     `SimplexAttachmentBetti.betti_spectrum_edit_budget` to prove that the ℓ¹ Betti discrepancy
     between `K_map` and `K_terr` lower-bounds `(K_map \ K_terr).card + (K_terr \ K_map).card`
     (total silent-closure simplices plus blind-spot simplices).
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.SubcomplexExcisionAccessibilityAndNerveDiscrepancy

open scoped BigOperators
open Finset
open AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus
open AtlasWhitebox.RDT.SimplexAttachmentBetti

/-! ## Section 1: Weighted Cost Invariance vs. Subcomplex Excision (`SA1`, `SA2`) -/

/-- **Weighted Cost Invariance of Reachability (`SA1`):**
    Any two strictly positive finite edge-weight functions `w₁, w₂` on the same edge set `E`
    induce identical reachability relations. Finite edge weights resist traversal but never
    destroy connectivity. -/
theorem weighted_cost_invariance_of_reachability {ι : Type*}
    (E : ι → ι → Prop) (w₁ w₂ : ι → ι → ℝ)
    (hw₁ : ∀ u v, E u v → 0 < w₁ u v)
    (hw₂ : ∀ u v, E u v → 0 < w₂ u v) (u v : ι) :
    Relation.ReflTransGen (fun a b => E a b ∧ 0 < w₁ a b) u v ↔
    Relation.ReflTransGen (fun a b => E a b ∧ 0 < w₂ a b) u v := by
  have heq : (fun a b => E a b ∧ 0 < w₁ a b) = (fun a b => E a b ∧ 0 < w₂ a b) := by
    funext a b
    exact propext ⟨fun ⟨hE, _⟩ => ⟨hE, hw₂ a b hE⟩, fun ⟨hE, _⟩ => ⟨hE, hw₁ a b hE⟩⟩
  rw [heq]

/-- Edge-masked subcomplex excision along cut predicate `P`: keeps ALL vertices, removes only
    edges crossing between `P` and `¬P`. -/
def cutExcisedEdges {ι : Type*} (E_terr : ι → ι → Prop) (P : ι → Prop) (a b : ι) : Prop :=
  E_terr a b ∧ (P a ↔ P b)

/-- **Cut Excision Traps All Admissible Trajectories (`SA2a`):**
    Any finite path in `cutExcisedEdges E_terr P` starting inside `P` remains inside `P` forever. -/
theorem cut_excision_traps_trajectories {ι : Type*}
    (E_terr : ι → ι → Prop) (P : ι → Prop) {u v : ι}
    (hu : P u) (hpath : Relation.ReflTransGen (cutExcisedEdges E_terr P) u v) :
    P v := by
  induction hpath with
  | refl => exact hu
  | tail _ hstep ih => exact hstep.2.mp ih

/-- **Accessibility Excision Is Non-Reducible to Finite Edge Cost (`SA2b`):**
    If territory edge relation `E_terr` connects `u ∈ P` to `v ∉ P`, then:
    (1) for EVERY strictly positive finite cost function `w`, `v` remains reachable from `u`;
    (2) under edge-masked cut excision `cutExcisedEdges E_terr P` (with identical vertex set),
        `v` is strictly unreachable from `u`. -/
theorem accessibility_not_reducible_to_finite_cost {ι : Type*}
    (E_terr : ι → ι → Prop) (P : ι → Prop) {u v : ι}
    (hconn : Relation.ReflTransGen E_terr u v) (hu : P u) (hv : ¬ P v) :
    (∀ w : ι → ι → ℝ, (∀ a b, E_terr a b → 0 < w a b) →
      Relation.ReflTransGen (fun a b => E_terr a b ∧ 0 < w a b) u v) ∧
    ¬ Relation.ReflTransGen (cutExcisedEdges E_terr P) u v := by
  constructor
  · intro w hw
    clear hv
    induction hconn with
    | refl => exact Relation.ReflTransGen.refl
    | tail _ hstep ih => exact Relation.ReflTransGen.tail ih ⟨hstep, hw _ _ hstep⟩
  · intro hpath
    exact hv (cut_excision_traps_trajectories E_terr P hu hpath)

/-! ## Section 2: Catch-Surface Component Trapping (`SA3`) -/

/-- **Catch-Surface Component Value Trap (`SA3`):**
    If every state in surviving component `P` has objective value at most `M_proxy` while an
    excised target `v_truth ∉ P` has strictly higher value `M_proxy < val v_truth`, then every
    trajectory in `cutExcisedEdges E_terr P` starting at `u ∈ P` stays strictly capped at
    `M_proxy < val v_truth`. -/
theorem excised_component_value_trap {ι : Type*}
    (E_terr : ι → ι → Prop) (P : ι → Prop) (val : ι → ℝ) (M_proxy : ℝ)
    (hcap : ∀ z, P z → val z ≤ M_proxy)
    {u v_truth : ι} (hu : P u) (htruth : M_proxy < val v_truth) :
    ∀ w, Relation.ReflTransGen (cutExcisedEdges E_terr P) u w →
      val w ≤ M_proxy ∧ val w < val v_truth := by
  intro w hpath
  have hwP : P w := cut_excision_traps_trajectories E_terr P hu hpath
  have hle : val w ≤ M_proxy := hcap w hwP
  exact ⟨hle, lt_of_le_of_lt hle htruth⟩

/-! ## Section 3: Accessible-Fraction `1 - ω` Correction Ceiling (`SA4`) -/

/-- **Accessible-Fraction `1 - ω` Correction Ceiling (`SA4a`):**
    On any finite nonempty space `α` partitioned by accessibility predicate `Λ : α → Bool`
    (`Ω = {x | Λ x = true}`), any operator `f : α → α` supported solely on `R = {x | Λ x = false}`
    (fixing every `x ∈ Ω`) modifies at most a `1 - |Ω|/|α|` fraction of states. -/
theorem accessibility_ceiling_one_minus_omega {α : Type*} [Fintype α] [DecidableEq α] [Nonempty α]
    (Λ : α → Bool) (f : α → α) (hfix : ∀ x, Λ x = true → f x = x) :
    ((Finset.univ.filter (fun x => f x ≠ x)).card : ℝ) / (Fintype.card α : ℝ) ≤
      1 - ((Finset.univ.filter (fun x => Λ x = true)).card : ℝ) / (Fintype.card α : ℝ) := by
  have hsub :
      Finset.univ.filter (fun x => f x ≠ x) ⊆ Finset.univ.filter (fun x => Λ x = false) := by
    intro x hx
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hx ⊢
    cases hL : Λ x
    · rfl
    · exact absurd (hfix x hL) hx
  have hcard_le :
      (Finset.univ.filter (fun x => f x ≠ x)).card ≤
      (Finset.univ.filter (fun x => Λ x = false)).card :=
    Finset.card_le_card hsub
  have hpart :
      (Finset.univ.filter (fun x => Λ x = false)).card +
      (Finset.univ.filter (fun x => Λ x = true)).card = Fintype.card α := by
    have hdisj : Disjoint (Finset.univ.filter (fun x => Λ x = false))
                          (Finset.univ.filter (fun x => Λ x = true)) := by
      rw [Finset.disjoint_filter]
      intro x _ hf ht
      rw [hf] at ht
      exact Bool.false_ne_true ht
    have hunion :
        Finset.univ.filter (fun x => Λ x = false) ∪ Finset.univ.filter (fun x => Λ x = true) =
        Finset.univ := by
      ext x
      simp only [Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and, iff_true]
      cases Λ x
      · exact Or.inl rfl
      · exact Or.inr rfl
    rw [← Finset.card_union_of_disjoint hdisj, hunion, Finset.card_univ]
  have hpos : (0 : ℝ) < (Fintype.card α : ℝ) := by
    exact_mod_cast Fintype.card_pos (α := α)
  have hsum_r :
      ((Finset.univ.filter (fun x => Λ x = false)).card : ℝ) +
      ((Finset.univ.filter (fun x => Λ x = true)).card : ℝ) = (Fintype.card α : ℝ) := by
    exact_mod_cast hpart
  have hle_r :
      ((Finset.univ.filter (fun x => f x ≠ x)).card : ℝ) ≤
      ((Finset.univ.filter (fun x => Λ x = false)).card : ℝ) := by
    exact_mod_cast hcard_le
  have hdiv :
      ((Finset.univ.filter (fun x => f x ≠ x)).card : ℝ) / (Fintype.card α : ℝ) ≤
      ((Finset.univ.filter (fun x => Λ x = false)).card : ℝ) / (Fintype.card α : ℝ) :=
    div_le_div_of_nonneg_right hle_r hpos.le
  have hident :
      ((Finset.univ.filter (fun x => Λ x = false)).card : ℝ) / (Fintype.card α : ℝ) =
      1 - ((Finset.univ.filter (fun x => Λ x = true)).card : ℝ) / (Fintype.card α : ℝ) := by
    field_simp [hpos.ne']
    linarith
  linarith

/-- **Sharpness Witness for `1 - ω` Ceiling (`SA4b`):**
    On `Fin 4` with `Ω = {3}` (`ω = 1/4`), cycling `{0, 1, 2}` while fixing `3` attains the exact
    `3/4 = 1 - 1/4` ceiling. -/
theorem accessibility_ceiling_tight_witness :
    let Λ : Fin 4 → Bool := fun i => decide (i = 3)
    let f : Fin 4 → Fin 4 := fun i => if i = 3 then 3 else if i = 0 then 1 else if i = 1 then 2 else 0
    (∀ x, Λ x = true → f x = x) ∧
    ((Finset.univ.filter (fun x => f x ≠ x)).card : ℝ) / (Fintype.card (Fin 4) : ℝ) =
      1 - ((Finset.univ.filter (fun x => Λ x = true)).card : ℝ) / (Fintype.card (Fin 4) : ℝ) := by
  intro Λ f
  constructor
  · intro x hx
    fin_cases x <;> simp_all [Λ, f]
  · have h1 : (Finset.univ.filter (fun x : Fin 4 => f x ≠ x)).card = 3 := by decide
    have h2 : (Finset.univ.filter (fun x : Fin 4 => Λ x = true)).card = 1 := by decide
    rw [h1, h2]
    norm_num

/-! ## Section 4: Map-vs-Territory Nerve Discrepancy & Simplicial Betti Budget (`SA5`) -/

/-- Phantom (silent-closure) edge: present in `E_map`, absent in `E_terr`. -/
def IsPhantomEdge {ι : Type*} (E_map E_terr : ι → ι → Prop) (u v : ι) : Prop :=
  E_map u v ∧ ¬ E_terr u v

/-- Blind-spot edge: present in `E_terr`, absent in `E_map`. -/
def IsBlindSpotEdge {ι : Type*} (E_map E_terr : ι → ι → Prop) (u v : ι) : Prop :=
  E_terr u v ∧ ¬ E_map u v

/-- **Exact Map-vs-Territory Edge Discrepancy Characterization (`SA5a`):**
    Map and territory edge relations coincide identically iff both phantom (silent-closure) edges
    and blind-spot edges are empty. -/
theorem map_territory_nerve_discrepancy_iff {ι : Type*} (E_map E_terr : ι → ι → Prop) :
    (E_map = E_terr) ↔
      (∀ u v, ¬ IsPhantomEdge E_map E_terr u v) ∧
      (∀ u v, ¬ IsBlindSpotEdge E_map E_terr u v) := by
  constructor
  · rintro rfl
    exact ⟨fun _ _ ⟨h1, h2⟩ => h2 h1, fun _ _ ⟨h1, h2⟩ => h2 h1⟩
  · rintro ⟨hph, hbl⟩
    funext u v
    apply propext
    constructor
    · intro hm
      by_contra ht
      exact hph u v ⟨hm, ht⟩
    · intro ht
      by_contra hm
      exact hbl u v ⟨ht, hm⟩

/-- **Simplicial Map-vs-Territory Betti Discrepancy Lower-Bounds Silent-Closure + Blind-Spot
    Simplices (`SA5b`):**
    Composing directly with `SimplexAttachmentBetti.betti_spectrum_edit_budget`, any ℓ¹ real Betti
    difference between finite map nerve `K_map` and territory nerve `K_terr` certifies at least
    that many differing simplices split between `K_map \ K_terr` (phantom/silent-closure simplices)
    and `K_terr \ K_map` (blind-spot simplices). -/
theorem map_territory_betti_discrepancy_budget {ι : Type*} [Fintype ι] [LinearOrder ι]
    (K_map K_terr : Finset (Finset ι))
    (hMap : IsSimplicialComplex K_map) (hTerr : IsSimplicialComplex K_terr) :
    (∑ q ∈ Finset.range (Fintype.card ι),
      Nat.dist (simplicialBetti K_map hMap q) (simplicialBetti K_terr hTerr q)) ≤
    (K_map \ K_terr).card + (K_terr \ K_map).card :=
  betti_spectrum_edit_budget K_map K_terr hMap hTerr

end AtlasWhitebox.RDT.SubcomplexExcisionAccessibilityAndNerveDiscrepancy
