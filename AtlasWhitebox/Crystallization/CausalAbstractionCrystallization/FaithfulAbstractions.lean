import Mathlib
import VerificationKernel.Mechanics.Core.Crystallization
import VerificationKernel.Mechanics.Core.Paths
import SequenceOptim.Foundations.CrystallizationDelay
import EconomicNetworks.Foundations.GluingObstructionSpine
import AtlasWhitebox.Crystallization.MibAlgebra

/-!
# Causal Abstraction Crystallization — FaithfulAbstractions

Exact interchange-faithful causal abstractions (`Geiger et al. 2025`), their
bisimulation kernels, multi-step intervention path/history commutation, and
equivalence with `DeterministicRealizedQuotient`.
-/

namespace AtlasWhitebox.Crystallization.CausalAbstractionCrystallization

set_option autoImplicit false

open scoped BigOperators
open VerificationKernel.Mechanics.Core
open VerificationKernel.Mechanics.Core.DeterministicSystem
open SequenceOptim.Foundations.CrystallizationDelay
open EconomicNetworks.Foundations.GluingObstructionSpine
open AtlasWhitebox.Crystallization.MibAlgebra

/-! ## Section 1: Exact Interchange-Faithful Causal Abstraction & `DeterministicRealizedQuotient` -/

section CausalAbstractionCore

universe uSemantic uState uState' uState''

variable {D : OutcomeDoctrine.{uSemantic}} {G : GeneratorRoster D}
  {O : ObservationDoctrine.{uSemantic, uSemantic} D}

/-- **Exact Interchange-Faithful Causal Abstraction (`Geiger et al. 2025` in `DeterministicSystem`):**
An alignment `align : (c : D.Color) → X.State c → Y.State c` from low-level deterministic system `X`
to high-level causal model `Y` that preserves all distinguished observations and commutes strictly
with every admitted intervention generator (across `live`, `nonlive`, and `excluded` outcomes). -/
structure CausalAbstraction
    (X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O)
    (Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O) where
  align : (c : D.Color) → X.State c → Y.State c
  obs_faithful : ∀ {c : D.Color} (i : O.Name c) (x : X.State c), Y.observe i (align c x) = X.observe i x
  interchange_commute :
    ∀ {c : D.Color} (a : G.Generator c) (x : X.State c),
      OutcomeDoctrine.Outcome.map align (X.evaluate a x) = Y.evaluate a (align c x)

/-- Two causal abstractions are equal iff their state alignments agree pointwise. -/
theorem CausalAbstraction.ext
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    {τ₁ τ₂ : CausalAbstraction X Y} (h : ∀ c x, τ₁.align c x = τ₂.align c x) :
    τ₁ = τ₂ := by
  cases τ₁; cases τ₂
  have ha : _ = _ := funext fun c => funext (h c)
  cases ha; rfl

/-- Identity causal abstraction. -/
def CausalAbstraction.id (X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O) :
    CausalAbstraction X X where
  align := fun _ x => x
  obs_faithful := fun _ _ => rfl
  interchange_commute := fun _ _ => OutcomeDoctrine.Outcome.map_id _

/-- Composition of exact causal abstractions (`σ ∘ τ`). -/
def CausalAbstraction.comp
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    {Z : DeterministicSystem.{uSemantic, uState'', uSemantic} D G O}
    (σ : CausalAbstraction Y Z) (τ : CausalAbstraction X Y) :
    CausalAbstraction X Z where
  align := fun c x => σ.align c (τ.align c x)
  obs_faithful := fun i x => by rw [σ.obs_faithful, τ.obs_faithful]
  interchange_commute := fun a x => by
    rw [OutcomeDoctrine.Outcome.map_comp, τ.interchange_commute, σ.interchange_commute]

@[simp] theorem CausalAbstraction.id_align
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    (c : D.Color) (x : X.State c) :
    (CausalAbstraction.id X).align c x = x := rfl

@[simp] theorem CausalAbstraction.comp_align
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    {Z : DeterministicSystem.{uSemantic, uState'', uSemantic} D G O}
    (σ : CausalAbstraction Y Z) (τ : CausalAbstraction X Y)
    (c : D.Color) (x : X.State c) :
    (σ.comp τ).align c x = σ.align c (τ.align c x) := rfl

/-- Underlying deterministic-system morphism of an exact causal abstraction. -/
def CausalAbstraction.toHom
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (τ : CausalAbstraction X Y) : Hom X Y where
  toState := τ.align
  observe_naturality := τ.obs_faithful
  evaluate_naturality := τ.interchange_commute

/-- Every deterministic-system morphism is an exact interchange-faithful causal abstraction. -/
def CausalAbstraction.ofHom
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (f : Hom X Y) : CausalAbstraction X Y where
  align := f.toState
  obs_faithful := f.observe_naturality
  interchange_commute := f.evaluate_naturality

/-- Exact structural equivalence `CausalAbstraction X Y ≃ Hom X Y`. -/
def CausalAbstraction.homEquiv
    (X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O)
    (Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O) :
    CausalAbstraction X Y ≃ Hom X Y where
  toFun := CausalAbstraction.toHom
  invFun := CausalAbstraction.ofHom
  left_inv _ := rfl
  right_inv _ := rfl

/-- The kernel equivalence relation induced by a causal abstraction alignment `τ`. -/
def CausalKernel
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (τ : CausalAbstraction X Y) : RelationFamily X :=
  fun c x y => τ.align c x = τ.align c y

/-- **Bisimulation Kernel Theorem:** the kernel of any exact interchange-faithful causal abstraction
is an observation-preserving sound future congruence on `X`. -/
theorem causalKernel_isSoundCongruence
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (τ : CausalAbstraction X Y) :
    IsSoundFutureCongruence X (CausalKernel τ) :=
  homKernel_sound τ.toHom

/-- **Exact Faithfulness Implies Future-Equivalence Containment (`ker τ ⊆ FutureEquivalent X`):**
Any two low-level states collapsed by an exact causal abstraction have identical complete finite
futures. -/
theorem causalKernel_le_futureEquivalent
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (τ : CausalAbstraction X Y) :
    ∀ c (x y : X.State c), τ.align c x = τ.align c y → FutureEquivalent X c x y :=
  soundCongruence_le_futureEquivalent (causalKernel_isSoundCongruence τ)

/-- Exact causal abstractions preserve and reflect every finite-depth behavioral relation. -/
theorem causalAbstraction_depthRelation_iff
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (τ : CausalAbstraction X Y) (n : ℕ) (c : D.Color) (x y : X.State c) :
    DepthRelation Y n c (τ.align c x) (τ.align c y) ↔ DepthRelation X n c x y := by
  have hx : depthSignature Y n c (τ.align c x) = depthSignature X n c x :=
    depthSignature_naturality τ.toHom n c x
  have hy : depthSignature Y n c (τ.align c y) = depthSignature X n c y :=
    depthSignature_naturality τ.toHom n c y
  rw [finiteDepthKernel n c (τ.align c x) (τ.align c y), finiteDepthKernel n c x y, hx, hy]

/-- Exact causal abstractions preserve and reflect complete future equivalence. -/
theorem causalAbstraction_futureEquivalent_iff
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (τ : CausalAbstraction X Y) (c : D.Color) (x y : X.State c) :
    FutureEquivalent Y c (τ.align c x) (τ.align c y) ↔ FutureEquivalent X c x y :=
  ⟨fun h n => (causalAbstraction_depthRelation_iff τ n c x y).mp (h n),
   fun h n => (causalAbstraction_depthRelation_iff τ n c x y).mpr (h n)⟩

/-! ### Multi-Step Intervention Path & History Commutation (`VerificationKernel.Mechanics.Core.Paths`) -/

/-- Transport any realized multi-step live intervention trajectory `LiveThread X p x` through an
exact causal abstraction `τ` to a realized live trajectory in `Y` starting at `τ(x)`. -/
def CausalAbstraction.mapLiveThread
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (τ : CausalAbstraction X Y) :
    ∀ {c d : D.Color} {p : Path G c d} {x : X.State c},
      LiveThread X p x → LiveThread Y p (τ.align c x)
  | _, _, .nil _, _, .nil _ => .nil _
  | _, _, .cons edge tailPath, _, .cons _ _ label next realizes tail =>
    .cons edge tailPath label (τ.align edge.target next)
      (by rw [← τ.interchange_commute edge.generator, realizes]; rfl)
      (τ.mapLiveThread tail)

/-- **Multi-Step Path Interchange Commutation:**
Applying `τ` to the endpoint of any multi-step live intervention `p` in `X` equals running `p` in
the high-level model `Y` from `τ(x)`. -/
@[simp] theorem CausalAbstraction.path_interchange_commute
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (τ : CausalAbstraction X Y)
    {c d : D.Color} {p : Path G c d} {x : X.State c} (th : LiveThread X p x) :
    (τ.mapLiveThread th).finish = τ.align d th.finish := by
  induction th with
  | nil _ => rfl
  | cons _ _ _ _ _ _ ih => exact ih

/-- Post-intervention observations after any multi-step live path `p` agree identically between
low-level `X` and high-level `Y`. -/
theorem CausalAbstraction.path_observe_faithful
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (τ : CausalAbstraction X Y)
    {c d : D.Color} {p : Path G c d} {x : X.State c}
    (th : LiveThread X p x) (i : O.Name d) :
    Y.observe i (τ.mapLiveThread th).finish = X.observe i th.finish := by
  rw [τ.path_interchange_commute th, τ.obs_faithful]

/-- Transport completed live histories through an exact causal abstraction. -/
def CausalAbstraction.mapCompletedLive
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (τ : CausalAbstraction X Y) {c : D.Color} {x : X.State c}
    (rec : CompletedLive X x) : CompletedLive Y (τ.align c x) where
  endpointColor := rec.endpointColor
  path := rec.path
  thread := τ.mapLiveThread rec.thread

/-- Transport stopped nonlive histories through an exact causal abstraction, preserving exact
nonlive disposition tag and payload. -/
def CausalAbstraction.mapNonliveStopped
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (τ : CausalAbstraction X Y) {c : D.Color} {x : X.State c}
    (rec : NonliveStopped X x) : NonliveStopped Y (τ.align c x) where
  livePrefix := τ.mapCompletedLive rec.livePrefix
  generator := rec.generator
  disposition := rec.disposition
  payload := rec.payload
  realizes := by
    have hreal : X.evaluate rec.generator rec.livePrefix.thread.finish =
        .nonlive rec.disposition rec.payload := rec.realizes
    change Y.evaluate rec.generator (τ.mapLiveThread rec.livePrefix.thread).finish =
      .nonlive rec.disposition rec.payload
    rw [τ.path_interchange_commute rec.livePrefix.thread,
      ← τ.interchange_commute rec.generator, hreal]; rfl

/-- Transport structural exclusion queries through an exact causal abstraction. -/
def CausalAbstraction.mapExcludedQuery
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (τ : CausalAbstraction X Y) {c : D.Color} {x : X.State c}
    (rec : ExcludedQuery X x) : ExcludedQuery Y (τ.align c x) where
  livePrefix := τ.mapCompletedLive rec.livePrefix
  generator := rec.generator
  witness := rec.witness
  realizes := by
    have hreal : X.evaluate rec.generator rec.livePrefix.thread.finish =
        .excluded rec.witness := rec.realizes
    change Y.evaluate rec.generator (τ.mapLiveThread rec.livePrefix.thread).finish =
      .excluded rec.witness
    rw [τ.path_interchange_commute rec.livePrefix.thread,
      ← τ.interchange_commute rec.generator, hreal]; rfl

/-- Transport complete histories (`LIVE`, `NONLIVE_STOPPED`, `EXCLUDED`) constructor-faithfully. -/
def CausalAbstraction.mapHistory
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (τ : CausalAbstraction X Y) {c : D.Color} {x : X.State c} :
    History X x → History Y (τ.align c x)
  | .LIVE rec => .LIVE (τ.mapCompletedLive rec)
  | .NONLIVE_STOPPED rec => .NONLIVE_STOPPED (τ.mapNonliveStopped rec)
  | .EXCLUDED rec => .EXCLUDED (τ.mapExcludedQuery rec)

/-! ### Surjective Causal Abstractions & Equivalence with `DeterministicRealizedQuotient` -/

/-- A surjective (constructive) exact interchange-faithful causal abstraction `τ : X ↠ Y`. -/
structure SurjectiveCausalAbstraction
    (X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O)
    (Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O)
    extends CausalAbstraction X Y where
  surjective : ∀ c : D.Color, Function.Surjective (align c)

/-- Every surjective causal abstraction over the same universe induces a genuine
`DeterministicRealizedQuotient X` in `VerificationKernel.Mechanics.Core.Crystallization`. -/
noncomputable def SurjectiveCausalAbstraction.toRealizedQuotient
    {X Y : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    (τ : SurjectiveCausalAbstraction X Y) : DeterministicRealizedQuotient X where
  target := Y
  projection := τ.toHom
  effective :=
    { surjective := τ.surjective
      descend := fun _ f _ c y => f c (Classical.choose (τ.surjective c y))
      descend_comp := fun _ _ h c x =>
        h c (Classical.choose (τ.surjective c (τ.align c x))) x
          (Classical.choose_spec (τ.surjective c (τ.align c x))) }

/-- Every `DeterministicRealizedQuotient X` is constructively a `SurjectiveCausalAbstraction`. -/
def SurjectiveCausalAbstraction.ofRealizedQuotient
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    (Z : DeterministicRealizedQuotient X) : SurjectiveCausalAbstraction X Z.target where
  align := Z.projection.toState
  obs_faithful := Z.projection.observe_naturality
  interchange_commute := Z.projection.evaluate_naturality
  surjective := Z.effective.surjective

@[simp] theorem SurjectiveCausalAbstraction.of_toRealizedQuotient_target
    {X Y : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    (τ : SurjectiveCausalAbstraction X Y) :
    τ.toRealizedQuotient.target = Y := rfl

@[simp] theorem SurjectiveCausalAbstraction.of_toRealizedQuotient_align
    {X Y : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    (τ : SurjectiveCausalAbstraction X Y) (c : D.Color) (x : X.State c) :
    (SurjectiveCausalAbstraction.ofRealizedQuotient τ.toRealizedQuotient).align c x =
      τ.align c x := rfl

end CausalAbstractionCore

end AtlasWhitebox.Crystallization.CausalAbstractionCrystallization
