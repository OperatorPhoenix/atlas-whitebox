import AtlasWhitebox.Crystallization.CausalAbstractionCrystallization.CoarsestCrystalQuotient

/-!
# Causal Abstraction Crystallization — TowerAndHorizonInheritance

Dynamical tower bridge (`GluingObstructionSpine`) and finite-abstraction
crystallization horizon inheritance (`N_Y - 1` and `N_Y - 2` Moore collapse).
-/

namespace AtlasWhitebox.Crystallization.CausalAbstractionCrystallization

set_option autoImplicit false

open scoped BigOperators
open VerificationKernel.Mechanics.Core
open VerificationKernel.Mechanics.Core.DeterministicSystem
open SequenceOptim.Foundations.CrystallizationDelay
open EconomicNetworks.Foundations.GluingObstructionSpine
open AtlasWhitebox.Crystallization.MibAlgebra

/-! ## Section 3: Dynamical Tower Bridge & Finite-Abstraction Horizon Inheritance -/

section HorizonInheritance

universe uSemantic uState uState'

variable {D : OutcomeDoctrine.{uSemantic}} {G : GeneratorRoster D}
  {O : ObservationDoctrine.{uSemantic, uSemantic} D}

/-- Total-carrier state map induced by a causal abstraction `τ : X → Y`. -/
def CausalAbstraction.mapTotal
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (τ : CausalAbstraction X Y) (p : Σ c : D.Color, X.State c) : Σ c : D.Color, Y.State c :=
  ⟨p.1, τ.align p.1 p.2⟩

/-- Exact causal abstractions preserve one-step live transitions (`GluingObstructionSpine.OneStep`). -/
theorem causalAbstraction_preserves_oneStep
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (τ : CausalAbstraction X Y) {p q : Σ c : D.Color, X.State c} (hstep : OneStep X p q) :
    OneStep Y (τ.mapTotal p) (τ.mapTotal q) := by
  rcases hstep with ⟨a, t, l, y, heval, rfl⟩
  refine ⟨a, t, l, τ.align (D.target a.1 t) y, ?_, rfl⟩
  change Y.evaluate a (τ.align p.1 p.2) = OutcomeDoctrine.Outcome.live t l (τ.align _ y)
  rw [← τ.interchange_commute a p.2, heval]; rfl

/-- Exact causal abstractions map `k`-step reachable carriers of `dynamicalRefinementTower`
forward into `Y`. -/
theorem causalAbstraction_maps_reachableInAtMost
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (τ : CausalAbstraction X Y) (S₀ : Set (Σ c : D.Color, X.State c))
    (k : ℕ) {p : Σ c : D.Color, X.State c} (hp : p ∈ ReachableInAtMost X S₀ k) :
    τ.mapTotal p ∈ ReachableInAtMost Y (τ.mapTotal '' S₀) k := by
  induction k generalizing p with
  | zero => exact ⟨p, hp, rfl⟩
  | succ _ ih =>
    rcases hp with hk | ⟨q, hq, hstep⟩
    · exact Or.inl (ih hk)
    · exact Or.inr ⟨τ.mapTotal q, ih hq, causalAbstraction_preserves_oneStep τ hstep⟩

/-- Exact causal abstractions preserve and reflect `TotalDepthRel` across the dynamical tower. -/
theorem causalAbstraction_totalDepthRel_iff
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (τ : CausalAbstraction X Y) (n : ℕ) (p q : Σ c : D.Color, X.State c) :
    TotalDepthRel Y n (τ.mapTotal p) (τ.mapTotal q) ↔ TotalDepthRel X n p q := by
  rcases p with ⟨c₁, x₁⟩; rcases q with ⟨c₂, x₂⟩
  exact ⟨fun ⟨hc, hrel⟩ => by cases hc; exact ⟨rfl, (causalAbstraction_depthRelation_iff τ n c₁ x₁ x₂).mp hrel⟩,
         fun ⟨hc, hrel⟩ => by cases hc; exact ⟨rfl, (causalAbstraction_depthRelation_iff τ n c₁ x₁ x₂).mpr hrel⟩⟩

/-- Exact causal abstractions preserve and reflect `TotalFutureEquiv`. -/
theorem causalAbstraction_totalFutureEquiv_iff
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (τ : CausalAbstraction X Y) (p q : Σ c : D.Color, X.State c) :
    TotalFutureEquiv Y (τ.mapTotal p) (τ.mapTotal q) ↔ TotalFutureEquiv X p q := by
  rcases p with ⟨c₁, x₁⟩; rcases q with ⟨c₂, x₂⟩
  exact ⟨fun ⟨hc, hfe⟩ => by cases hc; exact ⟨rfl, (causalAbstraction_futureEquivalent_iff τ c₁ x₁ x₂).mp hfe⟩,
         fun ⟨hc, hfe⟩ => by cases hc; exact ⟨rfl, (causalAbstraction_futureEquivalent_iff τ c₁ x₁ x₂).mpr hfe⟩⟩

/-- **Horizon-Stabilization Invariance under Surjective Causal Abstraction:**
If `τ : X ↠ Y` is a surjective exact causal abstraction, then the crystallization tower of `X`
stabilizes at depth `n` **if and only if** the tower of `Y` stabilizes at depth `n`. -/
theorem surjectiveCausalAbstraction_stabilization_iff
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (τ : SurjectiveCausalAbstraction X Y) (n : ℕ) :
    (∀ c (x₁ x₂ : X.State c), DepthRelation X n c x₁ x₂ → DepthRelation X (n + 1) c x₁ x₂) ↔
    (∀ c (y₁ y₂ : Y.State c), DepthRelation Y n c y₁ y₂ → DepthRelation Y (n + 1) c y₁ y₂) := by
  constructor
  · intro hX c y₁ y₂ hYn
    rcases τ.surjective c y₁ with ⟨x₁, rfl⟩
    rcases τ.surjective c y₂ with ⟨x₂, rfl⟩
    exact (causalAbstraction_depthRelation_iff τ.toCausalAbstraction (n + 1) c x₁ x₂).mpr
      (hX c x₁ x₂ ((causalAbstraction_depthRelation_iff τ.toCausalAbstraction n c x₁ x₂).mp hYn))
  · intro hY c x₁ x₂ hXn
    exact (causalAbstraction_depthRelation_iff τ.toCausalAbstraction (n + 1) c x₁ x₂).mp
      (hY c (τ.align c x₁) (τ.align c x₂)
        ((causalAbstraction_depthRelation_iff τ.toCausalAbstraction n c x₁ x₂).mpr hXn))

/-- **Finite-Abstraction Horizon Collapse (Even for Infinite-State Low-Level Models `X`):**
If an arbitrary (possibly infinite-state) deterministic system `X` admits an exact causal
abstraction `τ : X → Y` into ANY finite-carrier high-level model `Y` with
`N_Y = Fintype.card (Σ c, Y.State c)` states, then `X` itself crystallizes in at most `N_Y - 1`
steps. -/
theorem finite_abstraction_forces_finite_horizon
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    [Fintype (Σ c : D.Color, Y.State c)]
    (τ : CausalAbstraction X Y) (c : D.Color) (x y : X.State c) :
    FutureEquivalent X c x y ↔
      DepthRelation X (Fintype.card (Σ c : D.Color, Y.State c) - 1) c x y := by
  rw [← causalAbstraction_futureEquivalent_iff τ c x y,
    ← causalAbstraction_depthRelation_iff τ (Fintype.card (Σ c : D.Color, Y.State c) - 1) c x y]
  exact finite_carrier_moore_bound Y c (τ.align c x) (τ.align c y)

/-- **Split-Observation Finite-Abstraction Horizon Collapse (`N_Y - 2`):**
When the finite high-level model `Y` has non-constant present observations, the low-level system
`X` (even if infinite-state) crystallizes in at most `N_Y - 2` steps. -/
theorem finite_abstraction_forces_finite_horizon_of_obs_split
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    [Fintype (Σ c : D.Color, Y.State c)]
    (τ : CausalAbstraction X Y)
    (hsplit : ∃ (c₀ : D.Color) (u v : Y.State c₀), ¬ PresentEquivalent Y c₀ u v)
    (c : D.Color) (x y : X.State c) :
    FutureEquivalent X c x y ↔
      DepthRelation X (Fintype.card (Σ c : D.Color, Y.State c) - 2) c x y := by
  rw [← causalAbstraction_futureEquivalent_iff τ c x y,
    ← causalAbstraction_depthRelation_iff τ (Fintype.card (Σ c : D.Color, Y.State c) - 2) c x y]
  exact finite_carrier_moore_bound_of_obs_split Y hsplit c (τ.align c x) (τ.align c y)

end HorizonInheritance

end AtlasWhitebox.Crystallization.CausalAbstractionCrystallization
