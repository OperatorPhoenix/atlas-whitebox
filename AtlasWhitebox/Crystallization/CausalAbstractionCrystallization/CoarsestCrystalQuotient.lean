import AtlasWhitebox.Crystallization.CausalAbstractionCrystallization.FaithfulAbstractions

/-!
# Causal Abstraction Crystallization — CoarsestCrystalQuotient

`CrystalState X` as the unique coarsest (terminal) faithful causal abstraction,
uniqueness of `FutureSeparated` high-level models up to isomorphism, and the
exact factorization dichotomy between causal dynamics and future-consistency.
-/

namespace AtlasWhitebox.Crystallization.CausalAbstractionCrystallization

set_option autoImplicit false

open scoped BigOperators
open VerificationKernel.Mechanics.Core
open VerificationKernel.Mechanics.Core.DeterministicSystem
open SequenceOptim.Foundations.CrystallizationDelay
open EconomicNetworks.Foundations.GluingObstructionSpine
open AtlasWhitebox.Crystallization.MibAlgebra

/-! ## Section 2: `CrystalState X` as the Unique Coarsest Faithful Causal Abstraction -/

section CrystalUniversality

universe uSemantic uState uState' uState''

variable {D : OutcomeDoctrine.{uSemantic}} {G : GeneratorRoster D}
  {O : ObservationDoctrine.{uSemantic, uSemantic} D}

/-- An isomorphism of deterministic systems phrased directly in the causal-abstraction interface. -/
structure CausalAbstractionIso
    (X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O)
    (Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O) where
  toAbs : CausalAbstraction X Y
  invAbs : CausalAbstraction Y X
  left_inv : invAbs.comp toAbs = CausalAbstraction.id X
  right_inv : toAbs.comp invAbs = CausalAbstraction.id Y

/-- Symmetry of causal-abstraction isomorphism. -/
def CausalAbstractionIso.symm
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (e : CausalAbstractionIso X Y) : CausalAbstractionIso Y X where
  toAbs := e.invAbs
  invAbs := e.toAbs
  left_inv := e.right_inv
  right_inv := e.left_inv

/-- Transitivity of causal-abstraction isomorphism. -/
def CausalAbstractionIso.trans
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    {Z : DeterministicSystem.{uSemantic, uState'', uSemantic} D G O}
    (e₁ : CausalAbstractionIso X Y) (e₂ : CausalAbstractionIso Y Z) :
    CausalAbstractionIso X Z where
  toAbs := e₂.toAbs.comp e₁.toAbs
  invAbs := e₁.invAbs.comp e₂.invAbs
  left_inv := CausalAbstraction.ext fun c x =>
    (congrArg (e₁.invAbs.align c)
      (congrArg (fun k : CausalAbstraction Y Y => k.align c (e₁.toAbs.align c x)) e₂.left_inv)).trans
      (congrArg (fun k : CausalAbstraction X X => k.align c x) e₁.left_inv)
  right_inv := CausalAbstraction.ext fun c z =>
    (congrArg (e₂.toAbs.align c)
      (congrArg (fun k : CausalAbstraction Y Y => k.align c (e₂.invAbs.align c z)) e₁.right_inv)).trans
      (congrArg (fun k : CausalAbstraction Z Z => k.align c z) e₂.right_inv)

/-- Colorwise state bijection extracted from a causal-abstraction isomorphism. -/
def CausalAbstractionIso.toEquiv
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (e : CausalAbstractionIso X Y) (c : D.Color) : X.State c ≃ Y.State c where
  toFun := e.toAbs.align c
  invFun := e.invAbs.align c
  left_inv x := congrArg (fun k : CausalAbstraction X X => k.align c x) e.left_inv
  right_inv y := congrArg (fun k : CausalAbstraction Y Y => k.align c y) e.right_inv

/-- The canonical crystallization projection `X ↠ crystalSystem X` is a surjective exact faithful
causal abstraction. -/
def crystalCausalAbstraction (X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O) :
    SurjectiveCausalAbstraction X (crystalSystem X) :=
  SurjectiveCausalAbstraction.ofRealizedQuotient (crystalRealizedQuotient X)

/-- Every faithful causal abstraction `τ : X → Y` descends canonically to a unique causal
abstraction `CrystalState X → CrystalState Y`. -/
def CausalAbstraction.crystalMap
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (τ : CausalAbstraction X Y) : CausalAbstraction (crystalSystem X) (crystalSystem Y) :=
  CausalAbstraction.ofHom (crystallizeHom τ.toHom)

/-- Naturality of `crystalMap` with respect to `crystalCausalAbstraction`. -/
theorem CausalAbstraction.crystalMap_comp
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (τ : CausalAbstraction X Y) :
    τ.crystalMap.comp (crystalCausalAbstraction X).toCausalAbstraction =
      (crystalCausalAbstraction Y).toCausalAbstraction.comp τ :=
  CausalAbstraction.ext fun _ _ => rfl

/-- Uniqueness of the crystallized lift `τ.crystalMap`. -/
theorem CausalAbstraction.crystalMap_unique
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (τ : CausalAbstraction X Y)
    (g : CausalAbstraction (crystalSystem X) (crystalSystem Y))
    (hg : g.comp (crystalCausalAbstraction X).toCausalAbstraction =
      (crystalCausalAbstraction Y).toCausalAbstraction.comp τ) :
    g = τ.crystalMap :=
  CausalAbstraction.ext fun c q => Quotient.inductionOn q fun x =>
    congrArg (fun k : CausalAbstraction X (crystalSystem Y) => k.align c x) hg

/-- Canonical coarsening map from any surjective faithful causal abstraction `Y` of `X` onto
`crystalSystem X` (works across arbitrary state universes `uState, uState'`). -/
noncomputable def SurjectiveCausalAbstraction.toCrystal
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (τ : SurjectiveCausalAbstraction X Y) : CausalAbstraction Y (crystalSystem X) where
  align := fun c y => crystalQuotient X c (Classical.choose (τ.surjective c y))
  obs_faithful := fun {c} i y => by
    change crystalObserve X i (crystalQuotient X c (Classical.choose (τ.surjective c y))) = Y.observe i y
    rw [crystalObserve_mk, ← τ.obs_faithful, Classical.choose_spec (τ.surjective c y)]
  interchange_commute := fun {c} a y => by
    let x := Classical.choose (τ.surjective c y)
    have hxy : τ.align c x = y := Classical.choose_spec (τ.surjective c y)
    change OutcomeDoctrine.Outcome.map
        (fun d v => crystalQuotient X d (Classical.choose (τ.surjective d v))) (Y.evaluate a y) =
      crystalEvaluate X a (crystalQuotient X c x)
    rw [← hxy, ← τ.interchange_commute a x, ← OutcomeDoctrine.Outcome.map_comp, crystalEvaluate_mk]
    cases X.evaluate a x with
    | live tag label next =>
      simp only [OutcomeDoctrine.Outcome.map_live]
      exact congrArg (OutcomeDoctrine.Outcome.live tag label) <|
        Quotient.sound (causalKernel_le_futureEquivalent τ.toCausalAbstraction _ _ next
          (Classical.choose_spec (τ.surjective _ (τ.align _ next))))
    | nonlive _ _ => rfl
    | excluded _ => rfl

@[simp] theorem SurjectiveCausalAbstraction.toCrystal_align
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (τ : SurjectiveCausalAbstraction X Y) (c : D.Color) (x : X.State c) :
    τ.toCrystal.align c (τ.align c x) = crystalQuotient X c x :=
  Quotient.sound (causalKernel_le_futureEquivalent τ.toCausalAbstraction c _ x
    (Classical.choose_spec (τ.surjective c (τ.align c x))))

/-- The terminal coarsening map `Y → crystalSystem X` is itself surjective. -/
theorem SurjectiveCausalAbstraction.toCrystal_surjective
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (τ : SurjectiveCausalAbstraction X Y) (c : D.Color) :
    Function.Surjective (τ.toCrystal.align c) :=
  fun q => Quotient.inductionOn q fun x => ⟨τ.align c x, τ.toCrystal_align c x⟩

/-- **`CrystalState X` Is the Unique Coarsest Faithful Causal Abstraction:**
For EVERY surjective exact causal abstraction `τ : X ↠ Y` (in any state universe), there exists a
UNIQUE exact causal abstraction `h : Y → crystalSystem X` such that `h ∘ τ = crystalQuotient X`,
and `h` is automatically surjective. -/
theorem crystal_is_unique_coarsest_causal_abstraction
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (τ : SurjectiveCausalAbstraction X Y) :
    ∃ h : CausalAbstraction Y (crystalSystem X),
      (∀ c, Function.Surjective (h.align c)) ∧
      h.comp τ.toCausalAbstraction = (crystalCausalAbstraction X).toCausalAbstraction ∧
      ∀ h' : CausalAbstraction Y (crystalSystem X),
        h'.comp τ.toCausalAbstraction = (crystalCausalAbstraction X).toCausalAbstraction →
          h' = h :=
  ⟨τ.toCrystal, τ.toCrystal_surjective,
   CausalAbstraction.ext fun c x => τ.toCrystal_align c x,
   fun h' hh' => CausalAbstraction.ext fun c y => by
     rcases τ.surjective c y with ⟨x, rfl⟩
     exact (congrArg (fun k : CausalAbstraction X (crystalSystem X) => k.align c x) hh').trans
       (τ.toCrystal_align c x).symm⟩

/-- **Canonical Isomorphism for `FutureSeparated` High-Level Models:**
Whenever `τ : X ↠ Y` is a surjective exact causal abstraction onto a `FutureSeparated` high-level
model `Y`, `Y` is canonically isomorphic (`CausalAbstractionIso`) to `crystalSystem X` via the
unique terminal factor `τ.toCrystal` and the reflector inverse `reflectionFactor τ.toHom hY`. -/
noncomputable def surjective_futureSeparated_iso_crystal
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (τ : SurjectiveCausalAbstraction X Y) (hY : FutureSeparated Y) :
    CausalAbstractionIso Y (crystalSystem X) where
  toAbs := τ.toCrystal
  invAbs := CausalAbstraction.ofHom (reflectionFactor τ.toHom hY)
  left_inv := CausalAbstraction.ext fun c y => by
    rcases τ.surjective c y with ⟨x, rfl⟩
    change (reflectionFactor τ.toHom hY).toState c (τ.toCrystal.align c (τ.align c x)) = τ.align c x
    rw [τ.toCrystal_align c x]; rfl
  right_inv := CausalAbstraction.ext fun c q => Quotient.inductionOn q fun x =>
    τ.toCrystal_align c x

/-- Compatibility of `surjective_futureSeparated_iso_crystal` with the alignments. -/
theorem surjective_futureSeparated_iso_crystal_commutes
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (τ : SurjectiveCausalAbstraction X Y) (hY : FutureSeparated Y) :
    (surjective_futureSeparated_iso_crystal τ hY).toAbs.comp τ.toCausalAbstraction =
      (crystalCausalAbstraction X).toCausalAbstraction ∧
    (surjective_futureSeparated_iso_crystal τ hY).invAbs.comp
      (crystalCausalAbstraction X).toCausalAbstraction = τ.toCausalAbstraction :=
  ⟨CausalAbstraction.ext fun c x => τ.toCrystal_align c x, CausalAbstraction.ext fun _ _ => rfl⟩

/-- Any two surjective exact causal abstractions from `X` onto `FutureSeparated` high-level models
`Y₁, Y₂` are canonically isomorphic over `X`. -/
noncomputable def futureSeparated_causalAbstraction_unique_up_to_iso
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y₁ : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    {Y₂ : DeterministicSystem.{uSemantic, uState'', uSemantic} D G O}
    (τ₁ : SurjectiveCausalAbstraction X Y₁) (hY₁ : FutureSeparated Y₁)
    (τ₂ : SurjectiveCausalAbstraction X Y₂) (hY₂ : FutureSeparated Y₂) :
    CausalAbstractionIso Y₁ Y₂ :=
  (surjective_futureSeparated_iso_crystal τ₁ hY₁).trans
    (surjective_futureSeparated_iso_crystal τ₂ hY₂).symm

/-- The canonical isomorphism between two `FutureSeparated` high-level abstractions intertwines their
alignments identically. -/
theorem futureSeparated_causalAbstraction_iso_intertwines
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y₁ : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    {Y₂ : DeterministicSystem.{uSemantic, uState'', uSemantic} D G O}
    (τ₁ : SurjectiveCausalAbstraction X Y₁) (hY₁ : FutureSeparated Y₁)
    (τ₂ : SurjectiveCausalAbstraction X Y₂) (hY₂ : FutureSeparated Y₂) :
    (futureSeparated_causalAbstraction_unique_up_to_iso τ₁ hY₁ τ₂ hY₂).toAbs.comp
      τ₁.toCausalAbstraction = τ₂.toCausalAbstraction :=
  CausalAbstraction.ext fun c x => by
    change (reflectionFactor τ₂.toHom hY₂).toState c (τ₁.toCrystal.align c (τ₁.align c x)) =
      τ₂.align c x
    rw [τ₁.toCrystal_align c x]; rfl

/-! ### Exact Factorization Dichotomy: Dynamics Existence (`IsSoundFutureCongruence`) vs.
    Future-Consistency (`ker τ ⊆ FutureEquivalent X`) -/

/-- **Exact Causal-Dynamics Existence Criterion (`iff`):**
A surjective state map `τ : X.State ↠ S` admits exact interchange-faithful causal dynamics
`(obs, eval)` on `S` **if and only if** its kernel `fun c x y => τ c x = τ c y` is a sound future
congruence (`IsSoundFutureCongruence X`). -/
theorem surjection_admits_causal_dynamics_iff_sound_congruence
    (X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O)
    (S : D.Color → Type uState') (τ : (c : D.Color) → X.State c → S c)
    (hsurj : ∀ c, Function.Surjective (τ c)) :
    (∃ (obs : {c : D.Color} → (i : O.Name c) → S c → O.Value i)
       (eval : {c : D.Color} → (a : G.Generator c) → S c → D.Outcome S a.1),
       (∀ {c} (i : O.Name c) (x : X.State c), obs i (τ c x) = X.observe i x) ∧
       (∀ {c} (a : G.Generator c) (x : X.State c),
         OutcomeDoctrine.Outcome.map τ (X.evaluate a x) = eval a (τ c x))) ↔
    IsSoundFutureCongruence X (fun c x y => τ c x = τ c y) := by
  constructor
  · rintro ⟨obs, eval, hobs, heval⟩
    exact causalKernel_isSoundCongruence
      (Y := { State := S, observe := obs, evaluate := eval })
      { align := τ, obs_faithful := hobs, interchange_commute := heval }
  · intro hcong
    let sec : (c : D.Color) → S c → X.State c := fun c s => Classical.choose (hsurj c s)
    have hsec : ∀ c s, τ c (sec c s) = s := fun c s => Classical.choose_spec (hsurj c s)
    exact ⟨fun i s => X.observe i (sec _ s),
      fun a s => OutcomeDoctrine.Outcome.map τ (X.evaluate a (sec _ s)),
      fun i x => hcong.observes (hsec _ (τ _ x)) i,
      fun a x => ((OutcomeDoctrine.Outcome.rel_kernel_iff_map_eq τ _ _).mp
        (hcong.stable a (hsec _ (τ _ x)))).symm⟩

/-- **Exact Crystallization Factorization Criterion (`factors_iff_kernel_le_future`):**
For any surjective state map `τ : X.State ↠ S`, the terminal projection `crystalQuotient X` factors
through `τ` (`∃ h, ∀ c x, h c (τ c x) = crystalQuotient X c x`) **if and only if**
`ker τ ⊆ FutureEquivalent X`. -/
theorem crystal_factors_through_iff_kernel_le_future
    (X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O)
    (S : D.Color → Type uState') (τ : (c : D.Color) → X.State c → S c)
    (hsurj : ∀ c, Function.Surjective (τ c)) :
    (∃ h : (c : D.Color) → S c → CrystalState X c,
      ∀ c x, h c (τ c x) = crystalQuotient X c x) ↔
    (∀ c (x y : X.State c), τ c x = τ c y → FutureEquivalent X c x y) :=
  ⟨fun ⟨h, hh⟩ c x y hxy => (crystalQuotient_eq_iff X c x y).mp (by rw [← hh c x, ← hh c y, hxy]),
   fun hker => ⟨fun c s => crystalQuotient X c (Classical.choose (hsurj c s)),
     fun c x => Quotient.sound (hker c _ x (Classical.choose_spec (hsurj c (τ c x))))⟩⟩

/-- Trivial (empty) observation doctrine over `delayDoctrine`. -/
def trivialDelayObservation : ObservationDoctrine.{0, 0} delayDoctrine where
  Name := fun _ => PEmpty
  Value := fun i => PEmpty.elim i

/-- Explicit 3-state witness system `0 → 1 → 2 ↺` with trivial present observations (all 3 states
are `FutureEquivalent`). -/
def nonStableChainSystem :
    DeterministicSystem.{0, 0, 0} delayDoctrine delayRoster trivialDelayObservation where
  State := fun _ => Fin 3
  observe := fun i _ => PEmpty.elim i
  evaluate := fun _ s =>
    OutcomeDoctrine.Outcome.live () () (if s.val = 0 then ⟨1, by omega⟩ else ⟨2, by omega⟩)

/-- **Sharp Separation Witness (`ker τ ⊆ FutureEquivalent X` is strictly weaker than admitting
exact causal dynamics):**
On the 3-state chain `0 → 1 → 2 ↺` with trivial observations, the surjection `τ(0) = τ(1) = false`,
`τ(2) = true` satisfies `ker τ ⊆ FutureEquivalent` (hence `crystalQuotient` factors through `τ`),
yet `τ` fails one-step stability (`τ(step 0) = false ≠ true = τ(step 1)`) and therefore admits NO
exact causal-abstraction dynamics on `Bool`. -/
theorem kernel_le_future_strictly_weaker_than_dynamics :
    let X := nonStableChainSystem
    let S : delayDoctrine.Color → Type 0 := fun _ => Bool
    let τ : (c : delayDoctrine.Color) → X.State c → S c := fun _ s => decide (s.val = 2)
    (∀ c, Function.Surjective (τ c)) ∧
    (∀ c (x y : X.State c), τ c x = τ c y → FutureEquivalent X c x y) ∧
    ¬ IsSoundFutureCongruence X (fun c x y => τ c x = τ c y) := by
  intro X S τ
  have hall_fe : ∀ c (x y : X.State c), FutureEquivalent X c x y := fun c x y n => by
    induction n generalizing c x y with
    | zero => exact fun i => PEmpty.elim i
    | succ _ ih =>
      refine ⟨fun i => PEmpty.elim i, fun ⟨u, _⟩ => ?_⟩
      cases c; cases u
      exact OutcomeDoctrine.Outcome.Rel.live (D := delayDoctrine) (a := ()) () () (ih () _ _)
  refine ⟨fun c b => by cases c; cases b; exact ⟨⟨0, by omega⟩, rfl⟩; exact ⟨⟨2, by omega⟩, rfl⟩,
    fun c x y _ => hall_fe c x y, fun hcong => ?_⟩
  have h01 : τ () ⟨0, by omega⟩ = τ () ⟨1, by omega⟩ := rfl
  have hstab := hcong.stable (c := ()) ⟨(), trivial⟩ h01
  cases hstab with
  | live _ _ hnext => simp [τ] at hnext

end CrystalUniversality

end AtlasWhitebox.Crystallization.CausalAbstractionCrystallization
