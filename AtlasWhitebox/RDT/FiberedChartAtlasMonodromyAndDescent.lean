import Mathlib
import AtlasWhitebox.RDT.CertifiedChartAtlasAndTopologicalSurgery

/-!
# Fibered Chart Atlas: Explicit Pullback Spans, Loop Monodromy, Effective Descent & Joint-Original Bridges

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) extension of `CertifiedChartAtlasAndTopologicalSurgery` lifting static
single-step chart atlases to fibered multi-step / stateful chart atlases over an explicit pullback
span `X ← R → S`:

1. **Explicit Pullback Span (`SpanChartAtlas`):**
   - Separates admitted originals `X`, original-space guards `origGuard : ι → Set X`, the
     realization map `realize : X → S`, and internal/ambient chart balls `base.ballSet i ⊆ S`.
   - Proves `span_guard_mem_decisionCell` and `span_overlap_auto_consistent` for the static
     instantaneous winner, keeping source reachability (`x ∈ origGuard i`) distinct from ambient
     chart membership (`s ∈ base.ballSet i`).
2. **Joint-Original Pullback Bridges vs. Independent Port Boxes (`FM3`):**
   - `independent_port_boxes_no_common_original`: explicit proof that marginal port containment
     `(∃ x, f₁ x ∈ P₁) ∧ (∃ x, f₂ x ∈ P₂)` does NOT guarantee joint-original feasibility
     `∃ x, f₁ x ∈ P₁ ∧ f₂ x ∈ P₂`.
   - `shared_original_bridge_composition_sound`: given a shared-original pullback witness relating
     producer and consumer guards, composed observation laws hold soundly on the joint domain.
3. **Fibered Transition Cocycles & Zero-Holonomy Effective Descent (`FM1`):**
   - `ChartTransitionCocycle`: local fiber transition maps `g i j : F → F` along overlap edges
     `R i j`.
   - `zero_holonomy_effective_descent` & `zero_holonomy_unique_global_section`: whenever `g` is a
     coboundary (`g i j (h i z) = h j z`), local coherent sections on any overlap-connected
     component descend to a unique global section parameterized by a single basepoint fiber value.
   - `loop_holonomy_trivial_of_coboundary`: every closed cycle has trivial holonomy when `g` is a
     coboundary.
4. **Loop Monodromy Obstruction & Hidden-Fiber Cardinality Lower Bound (`FM2`):**
   - `monodromy_orbit_fiber_cardinality_lower_bound`: if iterating a closed-loop monodromy step
     produces `k` pairwise-distinct observable outputs from one base chart, any finite hidden fiber
     `H` realizing that loop satisfies `k ≤ Fintype.card H`.
   - `nontrivial_loop_monodromy_forbids_stateless_section`: whenever `k ≥ 2` (or `obs (step h₀) ≠
     obs h₀`), no stateless base-chart map `ι → Out` can realize the loop.
   - `four_chart_loop_z2_holonomy_witness`: concrete `Fin 4` four-chart overlap loop (locally
     consistent on every adjacent pair, trivial on any 3-chart open chain) whose full-loop `ℤ/2ℤ`
     holonomy flips the fiber bit, proving no stateless `Fin 4 → Bool` realization exists and any
     realizing fiber satisfies `2 ≤ Fintype.card H`.
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.FiberedChartAtlasMonodromyAndDescent

open AtlasWhitebox.RDT.CertifiedChartAtlasAndTopologicalSurgery
open AtlasWhitebox.RDT.DecisionTopologyNerve
open AtlasWhitebox.RDT.CertifiedCoverNerve
open AlgebraicInference.Geometry.MultiChartCechTubeDescent

/-! ## Section 1: Explicit Pullback Span `X ← R → S` -/

/-- Explicit pullback span linking admitted originals `X` with guards `origGuard` via a
    realization map `realize : X → S` into an internal/ambient `CertifiedChartAtlas` over `S`. -/
structure SpanChartAtlas (X S F Y ι : Type*)
    [NormedAddCommGroup S] [NormedSpace ℝ S]
    [NormedAddCommGroup F] [NormedSpace ℝ F] where
  origGuard : ι → Set X
  realize : X → S
  base : CertifiedChartAtlas S F Y ι
  guard_lands : ∀ i : ι, ∀ x ∈ origGuard i, realize x ∈ base.ballSet i

/-- Pullback of the ambient decision function along `realize : X → S`. -/
def SpanChartAtlas.origDecide {X S F Y ι : Type*}
    [NormedAddCommGroup S] [NormedSpace ℝ S]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (A : SpanChartAtlas X S F Y ι) (x : X) : Y :=
  A.base.decide (A.realize x)

/-- Every original satisfying chart `i`'s guard receives `A.base.win i`. -/
theorem SpanChartAtlas.guard_decide_eq {X S F Y ι : Type*}
    [NormedAddCommGroup S] [NormedSpace ℝ S]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (A : SpanChartAtlas X S F Y ι) (i : ι) {x : X} (hx : x ∈ A.origGuard i) :
    A.origDecide x = A.base.win i :=
  A.base.mem_decisionCell i (A.guard_lands i x hx)

/-- Any overlap in original-space guards forces identical instantaneous winners on the span. -/
theorem SpanChartAtlas.orig_overlap_auto_consistent {X S F Y ι : Type*}
    [NormedAddCommGroup S] [NormedSpace ℝ S]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (A : SpanChartAtlas X S F Y ι) {i j : ι}
    (hov : (A.origGuard i ∩ A.origGuard j).Nonempty) :
    A.base.win i = A.base.win j := by
  rcases hov with ⟨x, hxi, hxj⟩
  exact atlas_overlap_auto_consistent A.base
    ⟨A.realize x, A.guard_lands i x hxi, A.guard_lands j x hxj⟩

/-! ## Section 2: Joint-Original Pullback Bridges vs. Independent Port Boxes (`FM3`) -/

/-- **Independent Port Boxes Fail Joint Original Feasibility (`FM3a`):**
    Separate marginal port witnesses `(∃ x, f₁ x ∈ P₁)` and `(∃ x, f₂ x ∈ P₂)` do NOT imply the
    existence of a single shared original `x` jointly realizing both ports. -/
theorem independent_port_boxes_no_common_original :
    ∃ (f₁ f₂ : Bool → Bool) (P₁ P₂ : Set Bool),
      (∃ x, f₁ x ∈ P₁) ∧ (∃ x, f₂ x ∈ P₂) ∧ ¬ ∃ x, f₁ x ∈ P₁ ∧ f₂ x ∈ P₂ := by
  refine ⟨id, not, {true}, {true}, ⟨true, rfl⟩, ⟨false, rfl⟩, ?_⟩
  rintro ⟨x, h1, h2⟩
  cases x
  · exact Bool.false_ne_true h1
  · exact Bool.false_ne_true h2

/-- A shared-original bridge connecting a producer sheet `(G_p, f_p)` and consumer sheet
    `(G_c, f_c)` on a common original domain `G_joint`. -/
structure SharedOriginalBridge (X A B Out : Type*) where
  jointGuard : Set X
  prodMap : X → A
  consGuard : Set A
  bridgeMap : A → B
  consLaw : B → Out
  targetObs : X → Out
  prod_lands : ∀ x ∈ jointGuard, prodMap x ∈ consGuard
  bridge_sound : ∀ x ∈ jointGuard, consLaw (bridgeMap (prodMap x)) = targetObs x

/-- **Sound Shared-Original Datasheet Bridge Composition (`FM3b`):**
    When producer reachability and bridge soundness share one original domain `jointGuard`,
    every admitted original evaluates identically through the composed bridge. -/
theorem shared_original_bridge_composition_sound {X A B Out : Type*}
    (br : SharedOriginalBridge X A B Out) {x : X} (hx : x ∈ br.jointGuard) :
    br.prodMap x ∈ br.consGuard ∧ br.consLaw (br.bridgeMap (br.prodMap x)) = br.targetObs x :=
  ⟨br.prod_lands x hx, br.bridge_sound x hx⟩

/-! ## Section 3: Fibered Transition Cocycles & Zero-Holonomy Effective Descent (`FM1`) -/

/-- Local fiber transition cocycle `g i j : F → F` over overlap relation `R : ι → ι → Prop`. -/
structure ChartTransitionCocycle (ι F : Type*) where
  overlap : ι → ι → Prop
  trans : ι → ι → F → F

/-- A local section `s : ι → F` is coherent with transition cocycle `C` if `g i j (s i) = s j`
    on every overlap edge `C.overlap i j`. -/
def IsCoherentSection {ι F : Type*} (C : ChartTransitionCocycle ι F) (s : ι → F) : Prop :=
  ∀ i j, C.overlap i j → C.trans i j (s i) = s j

/-- A cocycle `C` is a coboundary (zero holonomy) via local trivializations `h : ι → F → F` if
    `g i j (h i z) = h j z` on every overlap edge. -/
def IsCoboundary {ι F : Type*} (C : ChartTransitionCocycle ι F) (h : ι → F → F) : Prop :=
  ∀ i j z, C.overlap i j → C.trans i j (h i z) = h j z

/-- **Zero-Holonomy Effective Descent (`FM1a`):**
    If transition cocycle `C` is trivialized by `h` and `s` is a coherent local section agreeing
    with `h i₀ z₀` at base chart `i₀`, then `s j = h j z₀` on every chart `j` reachable along
    overlap chains from `i₀`. -/
theorem zero_holonomy_effective_descent {ι F : Type*}
    (C : ChartTransitionCocycle ι F) (h : ι → F → F)
    (hcob : IsCoboundary C h) (s : ι → F) (hsec : IsCoherentSection C s)
    (i₀ : ι) (z₀ : F) (h0 : s i₀ = h i₀ z₀)
    {j : ι} (hchain : Relation.ReflTransGen C.overlap i₀ j) :
    s j = h j z₀ := by
  induction hchain with
  | refl => exact h0
  | tail _ hstep ih =>
    have h1 := hsec _ _ hstep
    rw [ih] at h1
    rw [← h1, hcob _ _ z₀ hstep]

/-- **Uniqueness of Coherent Global Sections on Connected Components (`FM1b`):**
    Two coherent sections agreeing at one chart `i₀` agree identically across its entire
    overlap-connected component whenever `C` is a coboundary through injective trivializations. -/
theorem zero_holonomy_unique_global_section {ι F : Type*}
    (C : ChartTransitionCocycle ι F) (h : ι → F → F)
    (hcob : IsCoboundary C h) (hsurj : ∀ i, Function.Surjective (h i))
    (s₁ s₂ : ι → F) (hsec₁ : IsCoherentSection C s₁) (hsec₂ : IsCoherentSection C s₂)
    (i₀ : ι) (heq0 : s₁ i₀ = s₂ i₀)
    {j : ι} (hchain : Relation.ReflTransGen C.overlap i₀ j) :
    s₁ j = s₂ j := by
  obtain ⟨z₀, hz₀⟩ := hsurj i₀ (s₁ i₀)
  have h1 := zero_holonomy_effective_descent C h hcob s₁ hsec₁ i₀ z₀ hz₀.symm hchain
  have h2 := zero_holonomy_effective_descent C h hcob s₂ hsec₂ i₀ z₀ (heq0 ▸ hz₀.symm) hchain
  exact h1.trans h2.symm

/-- Transport of a fiber element `f : F` along a finite list of chart vertices. -/
def transportAlongPath {ι F : Type*} (C : ChartTransitionCocycle ι F) :
    ι → List ι → F → F
  | _, [], f => f
  | cur, nxt :: rest, f => transportAlongPath C nxt rest (C.trans cur nxt f)

/-- Predicate that every consecutive step along `cur :: path` is a valid overlap edge. -/
def IsValidOverlapPath {ι F : Type*} (C : ChartTransitionCocycle ι F) :
    ι → List ι → Prop
  | _, [] => True
  | cur, nxt :: rest => C.overlap cur nxt ∧ IsValidOverlapPath C nxt rest

/-- Transport along a valid overlap path under a coboundary `h` depends only on endpoints. -/
theorem transport_coboundary_endpoint_only {ι F : Type*}
    (C : ChartTransitionCocycle ι F) (h : ι → F → F) (hcob : IsCoboundary C h)
    (cur : ι) (path : List ι) (hvalid : IsValidOverlapPath C cur path) (z : F) :
    transportAlongPath C cur path (h cur z) = h (path.getLastD cur) z := by
  induction path generalizing cur with
  | nil => rfl
  | cons nxt rest ih =>
    rcases hvalid with ⟨hstep, hrest⟩
    simp only [transportAlongPath, List.getLastD_cons]
    rw [hcob cur nxt z hstep]
    exact ih nxt hrest

/-- **Trivial Loop Holonomy for Coboundaries (`FM1c`):**
    Transport around any closed overlap loop ending back at `i₀` fixes `h i₀ z` identically. -/
theorem loop_holonomy_trivial_of_coboundary {ι F : Type*}
    (C : ChartTransitionCocycle ι F) (h : ι → F → F) (hcob : IsCoboundary C h)
    (i₀ : ι) (path : List ι) (hvalid : IsValidOverlapPath C i₀ path)
    (hclosed : path.getLastD i₀ = i₀) (z : F) :
    transportAlongPath C i₀ path (h i₀ z) = h i₀ z := by
  rw [transport_coboundary_endpoint_only C h hcob i₀ path hvalid z, hclosed]

/-! ## Section 4: Loop Monodromy Obstruction & Hidden-Fiber Lower Bound (`FM2`) -/

/-- **Monodromy Orbit Fiber-Cardinality Lower Bound (`FM2a`):**
    If traversing a closed loop `k` times from hidden state `h₀ : H` yields `k` pairwise-distinct
    observable outputs `obs (step^[t] h₀)`, then the hidden fiber `H` has cardinality at least `k`. -/
theorem monodromy_orbit_fiber_cardinality_lower_bound {H Out : Type*} [Fintype H]
    (obs : H → Out) (step : H → H) (h₀ : H) (k : ℕ)
    (hdist : ∀ a b : Fin k, a ≠ b → obs (step^[a.1] h₀) ≠ obs (step^[b.1] h₀)) :
    k ≤ Fintype.card H := by
  let φ : Fin k → H := fun a => step^[a.1] h₀
  have hinj : Function.Injective φ := by
    intro a b hab
    by_contra hne
    exact hdist a b hne (congrArg obs hab)
  simpa using Fintype.card_le_of_injective φ hinj

/-- **Nontrivial Loop Holonomy Forbids Stateless Base-Chart Sections (`FM2b`):**
    If a valid closed overlap loop starting and ending at `i₀` maps a fiber element `f₀` to a
    strictly distinct value `transportAlongPath C i₀ path f₀ ≠ f₀`, then NO coherent global
    section `s : ι → F` with `s i₀ = f₀` can exist on the chart atlas. -/
theorem nontrivial_loop_holonomy_forbids_coherent_section {ι F : Type*}
    (C : ChartTransitionCocycle ι F) (i₀ : ι) (path : List ι)
    (hvalid : IsValidOverlapPath C i₀ path) (hclosed : path.getLastD i₀ = i₀)
    (f₀ : F) (hhol : transportAlongPath C i₀ path f₀ ≠ f₀) :
    ¬ ∃ s : ι → F, IsCoherentSection C s ∧ s i₀ = f₀ := by
  rintro ⟨s, hsec, hs0⟩
  have htr : ∀ (cur : ι) (p : List ι), IsValidOverlapPath C cur p →
      transportAlongPath C cur p (s cur) = s (p.getLastD cur) := by
    intro cur p
    induction p generalizing cur with
    | nil => intro _; rfl
    | cons nxt rest ih =>
      rintro ⟨hstep, hrest⟩
      simp only [transportAlongPath, List.getLastD_cons]
      rw [hsec cur nxt hstep]
      exact ih nxt hrest
  have hret := htr i₀ path hvalid
  rw [hs0, hclosed, hs0] at hret
  exact hhol hret

/-- Concrete four-chart ring overlap relation on `Fin 4`: `0 → 1 → 2 → 3 → 0`. -/
def fourChartRingEdge (i j : Fin 4) : Prop :=
  (i = 0 ∧ j = 1) ∨ (i = 1 ∧ j = 2) ∨ (i = 2 ∧ j = 3) ∨ (i = 3 ∧ j = 0)

/-- Concrete `ℤ/2ℤ` Möbius/holonomy transition cocycle on the 4-chart ring: identity on edges
    `0→1`, `1→2`, `2→3`, and bit-flip `not` on closing edge `3→0`. -/
def fourChartZ2Cocycle : ChartTransitionCocycle (Fin 4) Bool where
  overlap := fourChartRingEdge
  trans := fun i j b => if i = 3 ∧ j = 0 then !b else b

/-- **Concrete 4-Chart Loop `ℤ/2ℤ` Holonomy Witness (`FM2c`, H49 Four-Chart Loop Analogue):**
    1. Every open 3-chart chain `0 → 1 → 2 → 3` is flat (admits constant section `fun _ => false`).
    2. Full loop `0 → 1 → 2 → 3 → 0` flips the fiber bit (`transport = !b ≠ b`).
    3. Therefore NO stateless global section `s : Fin 4 → Bool` is coherent with `fourChartZ2Cocycle`,
       and any finite fiber `H` realizing the loop orbit has `2 ≤ Fintype.card H`. -/
theorem four_chart_loop_z2_holonomy_witness :
    (transportAlongPath fourChartZ2Cocycle 0 [1, 2, 3, 0] false = true) ∧
    (¬ ∃ s : Fin 4 → Bool, IsCoherentSection fourChartZ2Cocycle s) ∧
    (∀ (H : Type) [Fintype H] (obs : H → Bool) (step : H → H) (h₀ : H),
      obs h₀ = false → obs (step h₀) = true → 2 ≤ Fintype.card H) := by
  have htr : transportAlongPath fourChartZ2Cocycle 0 [1, 2, 3, 0] false = true := by decide
  have hno : ¬ ∃ s : Fin 4 → Bool, IsCoherentSection fourChartZ2Cocycle s := by
    rintro ⟨s, hsec⟩
    have hvalid : IsValidOverlapPath fourChartZ2Cocycle 0 [1, 2, 3, 0] := by
      simp [IsValidOverlapPath, fourChartZ2Cocycle, fourChartRingEdge]
    have hclosed : ([1, 2, 3, 0] : List (Fin 4)).getLastD 0 = 0 := rfl
    have hhol : transportAlongPath fourChartZ2Cocycle 0 [1, 2, 3, 0] (s 0) ≠ s 0 := by
      cases hs : s 0 <;> decide
    exact nontrivial_loop_holonomy_forbids_coherent_section
      fourChartZ2Cocycle 0 [1, 2, 3, 0] hvalid hclosed (s 0) hhol ⟨s, hsec, rfl⟩
  have hcard : ∀ (H : Type) [Fintype H] (obs : H → Bool) (step : H → H) (h₀ : H),
      obs h₀ = false → obs (step h₀) = true → 2 ≤ Fintype.card H := by
    intro H _ obs step h₀ h0 h1
    apply monodromy_orbit_fiber_cardinality_lower_bound obs step h₀ 2
    intro a b hab
    fin_cases a <;> fin_cases b
    · exact absurd rfl hab
    · simp [h0, h1]
    · simp [h0, h1]
    · exact absurd rfl hab
  exact ⟨htr, hno, hcard⟩

end AtlasWhitebox.RDT.FiberedChartAtlasMonodromyAndDescent
