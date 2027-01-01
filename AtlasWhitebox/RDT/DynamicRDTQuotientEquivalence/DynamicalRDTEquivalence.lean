import Mathlib
import VerificationKernel.Mechanics.Core.Crystallization
import AtlasWhitebox.Crystallization.CausalAbstractionCrystallization
import SequenceOptim.Foundations.BisimIdempotentReflector
import SequenceOptim.Foundations.BisimProductCrystallization
import SequenceOptim.Foundations.BisimProductHorizonGap

/-!
# Substrate-Agnostic Dynamical RDT Equivalence Over Declared Write Class `𝒢`

Defines `SameDynamicRDT` (canonical `HomIso` between `crystalSystem`s), proves equivalence with
`CausalAbstractionIso`, reflexivity/symmetry/transitivity, the Black-Box Dynamical RDT Uniqueness
Theorem (`signature_range_iff_crystal_iso`), surjective causal-abstraction invariance, the 4-way
common-refinement span characterization (`sameDynamicRDT_iff_exists_common_refinement`), and path
decision preservation.
-/

namespace AtlasWhitebox.RDT.DynamicRDTQuotientEquivalence

set_option autoImplicit false

open VerificationKernel.Mechanics.Core
open VerificationKernel.Mechanics.Core.DeterministicSystem
open AtlasWhitebox.Crystallization.CausalAbstractionCrystallization
open SequenceOptim.Foundations.BisimIdempotentReflector
open SequenceOptim.Foundations.BisimProductCrystallization
open SequenceOptim.Foundations.BisimProductHorizonGap

section DynamicalRDTEquivalence

universe uSem uS uS' uS''

variable
    {D : OutcomeDoctrine.{uSem}}
    {G : GeneratorRoster D}
    {O : ObservationDoctrine.{uSem, uSem} D}

/-- **Dynamical RDT Equivalence (`SameDynamicRDT`):**
Two deterministic architectures `X, Y` over the same intervention doctrine `(D, G, O)` have the
same Dynamical RDT when their crystallized effective-quotient systems are isomorphic. -/
def SameDynamicRDT
    (X : DeterministicSystem.{uSem, uS, uSem} D G O)
    (Y : DeterministicSystem.{uSem, uS', uSem} D G O) : Prop :=
  Nonempty (HomIso (crystalSystem X) (crystalSystem Y))

/-- Convert a `Hom` to a `CausalAbstraction`. -/
def homToCausalAbstraction
    {X : DeterministicSystem.{uSem, uS, uSem} D G O}
    {Y : DeterministicSystem.{uSem, uS', uSem} D G O}
    (f : Hom X Y) : CausalAbstraction X Y where
  align := f.toState
  obs_faithful := fun i x => f.observe_naturality i x
  interchange_commute := fun a x => f.evaluate_naturality a x

/-- Convert a `CausalAbstraction` to a `Hom`. -/
def causalAbstractionToHom
    {X : DeterministicSystem.{uSem, uS, uSem} D G O}
    {Y : DeterministicSystem.{uSem, uS', uSem} D G O}
    (τ : CausalAbstraction X Y) : Hom X Y where
  toState := τ.align
  observe_naturality := fun i x => τ.obs_faithful i x
  evaluate_naturality := fun a x => τ.interchange_commute a x

/-- Exact equivalence between `HomIso X Y` and `CausalAbstractionIso X Y`. -/
theorem homIso_iff_causalAbstractionIso
    (X : DeterministicSystem.{uSem, uS, uSem} D G O)
    (Y : DeterministicSystem.{uSem, uS', uSem} D G O) :
    Nonempty (HomIso X Y) ↔ Nonempty (CausalAbstractionIso X Y) :=
  ⟨fun ⟨e⟩ => ⟨⟨homToCausalAbstraction e.toHom, homToCausalAbstraction e.invHom,
      CausalAbstraction.ext fun c x => congrArg (fun k : Hom X X => k.toState c x) e.left_inv,
      CausalAbstraction.ext fun c y => congrArg (fun k : Hom Y Y => k.toState c y) e.right_inv⟩⟩,
   fun ⟨e⟩ => ⟨⟨causalAbstractionToHom e.toAbs, causalAbstractionToHom e.invAbs,
      Hom.ext fun c x => congrArg (fun k : CausalAbstraction X X => k.align c x) e.left_inv,
      Hom.ext fun c y => congrArg (fun k : CausalAbstraction Y Y => k.align c y) e.right_inv⟩⟩⟩

/-- Reflexivity of `HomIso`. -/
def homIsoRefl (X : DeterministicSystem.{uSem, uS, uSem} D G O) : HomIso X X where
  toHom := Hom.id X
  invHom := Hom.id X
  left_inv := Hom.ext fun _ _ => rfl
  right_inv := Hom.ext fun _ _ => rfl

/-- Symmetry of `HomIso`. -/
def homIsoSymm
    {X : DeterministicSystem.{uSem, uS, uSem} D G O}
    {Y : DeterministicSystem.{uSem, uS', uSem} D G O}
    (e : HomIso X Y) : HomIso Y X where
  toHom := e.invHom
  invHom := e.toHom
  left_inv := e.right_inv
  right_inv := e.left_inv

/-- Transitivity of `HomIso`. -/
def homIsoTrans
    {X : DeterministicSystem.{uSem, uS, uSem} D G O}
    {Y : DeterministicSystem.{uSem, uS', uSem} D G O}
    {Z : DeterministicSystem.{uSem, uS'', uSem} D G O}
    (e₁ : HomIso X Y) (e₂ : HomIso Y Z) : HomIso X Z where
  toHom := Hom.comp e₂.toHom e₁.toHom
  invHom := Hom.comp e₁.invHom e₂.invHom
  left_inv := Hom.ext fun c x => by
    have h2 := congrArg (fun k : Hom Y Y => k.toState c (e₁.toHom.toState c x)) e₂.left_inv
    change e₂.invHom.toState c (e₂.toHom.toState c (e₁.toHom.toState c x)) =
      e₁.toHom.toState c x at h2
    change e₁.invHom.toState c (e₂.invHom.toState c (e₂.toHom.toState c (e₁.toHom.toState c x))) = x
    rw [h2]
    exact congrArg (fun k : Hom X X => k.toState c x) e₁.left_inv
  right_inv := Hom.ext fun c z => by
    have h1 := congrArg (fun k : Hom Y Y => k.toState c (e₂.invHom.toState c z)) e₁.right_inv
    change e₁.toHom.toState c (e₁.invHom.toState c (e₂.invHom.toState c z)) =
      e₂.invHom.toState c z at h1
    change e₂.toHom.toState c (e₁.toHom.toState c (e₁.invHom.toState c (e₂.invHom.toState c z))) = z
    rw [h1]
    exact congrArg (fun k : Hom Z Z => k.toState c z) e₂.right_inv

theorem sameDynamicRDT_refl (X : DeterministicSystem.{uSem, uS, uSem} D G O) :
    SameDynamicRDT X X := ⟨homIsoRefl (crystalSystem X)⟩

theorem sameDynamicRDT_symm
    {X : DeterministicSystem.{uSem, uS, uSem} D G O}
    {Y : DeterministicSystem.{uSem, uS', uSem} D G O}
    (h : SameDynamicRDT X Y) : SameDynamicRDT Y X :=
  h.elim fun e => ⟨homIsoSymm e⟩

theorem sameDynamicRDT_trans
    {X : DeterministicSystem.{uSem, uS, uSem} D G O}
    {Y : DeterministicSystem.{uSem, uS', uSem} D G O}
    {Z : DeterministicSystem.{uSem, uS'', uSem} D G O}
    (h₁ : SameDynamicRDT X Y) (h₂ : SameDynamicRDT Y Z) : SameDynamicRDT X Z :=
  h₁.elim fun e₁ => h₂.elim fun e₂ => ⟨homIsoTrans e₁ e₂⟩

private theorem completeSignature_crystal_eq
    (X : DeterministicSystem.{uSem, uS, uSem} D G O)
    (c : D.Color) (q : CrystalState X c) :
    completeSignature (crystalSystem X) c q = crystalSignatureInclusion X c q :=
  Quotient.inductionOn q fun x => completeSignature_naturality (crystalProjection X) c x

/-- **Cross-System Signature Equality Preserves Observations & Transitions:**
If two states `x : X.State c` and `y : Y.State c` in DIFFERENT systems have identical
`completeSignature`, then their immediate observations coincide and every generator `a` produces
matching outcome constructors (`live`, `nonlive`, `excluded`) with matching complete signatures
on live successors! -/
theorem completeSignature_eq_obs_and_eval
    {X : DeterministicSystem.{uSem, uS, uSem} D G O}
    {Y : DeterministicSystem.{uSem, uS', uSem} D G O}
    {c : D.Color} {x : X.State c} {y : Y.State c}
    (hsig : completeSignature X c x = completeSignature Y c y) :
    (∀ i : O.Name c, X.observe i x = Y.observe i y) ∧
    (∀ a : G.Generator c,
      OutcomeDoctrine.Outcome.map (completeSignature X) (X.evaluate a x) =
        OutcomeDoctrine.Outcome.map (completeSignature Y) (Y.evaluate a y)) := by
  refine ⟨fun i => congrFun (congrFun hsig 0) i, fun a => ?_⟩
  have hstep : ∀ n : ℕ,
      OutcomeDoctrine.Outcome.map (depthSignature X n) (X.evaluate a x) =
        OutcomeDoctrine.Outcome.map (depthSignature Y n) (Y.evaluate a y) :=
    fun n => congrFun (congrArg Prod.snd (congrFun hsig (n + 1))) a
  have h0 := hstep 0
  cases hx : X.evaluate a x <;> cases hy : Y.evaluate a y
  · rw [hx, hy] at h0
    simp only [OutcomeDoctrine.Outcome.map_live] at h0 ⊢
    injection h0 with htag hlbl _
    subst htag; cases hlbl; congr 1
    funext n
    have hn := hstep n; rw [hx, hy] at hn
    simp only [OutcomeDoctrine.Outcome.map_live] at hn; injection hn
  · rw [hx, hy] at h0; simp at h0
  · rw [hx, hy] at h0; simp at h0
  · rw [hx, hy] at h0; simp at h0
  · rw [hx, hy] at h0
    simp only [OutcomeDoctrine.Outcome.map_nonlive] at h0 ⊢
    injection h0 with htag hpay; subst htag; cases hpay; rfl
  · rw [hx, hy] at h0; simp at h0
  · rw [hx, hy] at h0; simp at h0
  · rw [hx, hy] at h0; simp at h0
  · rfl

private def homOfCrystalSigEq
    {A : DeterministicSystem.{uSem, uS, uSem} D G O}
    {B : DeterministicSystem.{uSem, uS', uSem} D G O}
    (f : (c : D.Color) → CrystalState A c → CrystalState B c)
    (hsig : ∀ (c : D.Color) (q : CrystalState A c),
      completeSignature (crystalSystem B) c (f c q) = completeSignature (crystalSystem A) c q) :
    Hom (crystalSystem A) (crystalSystem B) where
  toState := f
  observe_naturality := fun {_} i q => (completeSignature_eq_obs_and_eval (hsig _ q)).1 i
  evaluate_naturality := fun {c} a q => by
    have hev := (completeSignature_eq_obs_and_eval (hsig c q)).2 a
    have hinj : ∀ d : D.Color, Function.Injective (completeSignature (crystalSystem B) d) :=
      fun d _ _ h12 => by
        rw [completeSignature_crystal_eq B d, completeSignature_crystal_eq B d] at h12
        exact crystalSignatureInclusion_injective B d h12
    cases hx : (crystalSystem A).evaluate a q <;> cases hy : (crystalSystem B).evaluate a (f c q)
    · rw [hx, hy] at hev
      simp only [OutcomeDoctrine.Outcome.map_live] at hev ⊢
      injection hev with htag hlbl hnext
      cases htag; cases hlbl; congr 1
      exact hinj _ ((hsig _ _).trans (eq_of_heq hnext).symm)
    · rw [hx, hy] at hev; simp at hev
    · rw [hx, hy] at hev; simp at hev
    · rw [hx, hy] at hev; simp at hev
    · rw [hx, hy] at hev
      simp only [OutcomeDoctrine.Outcome.map_nonlive] at hev ⊢
      injection hev with htag hpay; subst htag; cases hpay; rfl
    · rw [hx, hy] at hev; simp at hev
    · rw [hx, hy] at hev; simp at hev
    · rw [hx, hy] at hev; simp at hev
    · rfl

/-- Canonical system isomorphism between `crystalSystem X` and `crystalSystem Y` constructed purely
from black-box equality of complete `𝒢`-intervention signature ranges! -/
noncomputable def crystalIsoOfSignatureRangeEq
    (X : DeterministicSystem.{uSem, uS, uSem} D G O)
    (Y : DeterministicSystem.{uSem, uS', uSem} D G O)
    (hRange : ∀ c : D.Color,
      Set.range (completeSignature X c) = Set.range (completeSignature Y c)) :
    HomIso (crystalSystem X) (crystalSystem Y) := by
  have hiff : ∀ (c : D.Color) (s : CompleteFiniteFuture D G O c),
      (∃ x : X.State c, completeSignature X c x = s) ↔
        (∃ y : Y.State c, completeSignature Y c y = s) :=
    fun c s => show s ∈ Set.range (completeSignature X c) ↔ s ∈ Set.range (completeSignature Y c)
      by rw [hRange c]
  let eqv : (c : D.Color) → CrystalState X c ≃ CrystalState Y c := fun c =>
    (crystalSignatureEquiv X c).trans
      ((Equiv.subtypeEquivRight (hiff c)).trans (crystalSignatureEquiv Y c).symm)
  have hsig_fwd : ∀ (c : D.Color) (q : CrystalState X c),
      completeSignature (crystalSystem Y) c (eqv c q) = completeSignature (crystalSystem X) c q := by
    intro c q
    rw [completeSignature_crystal_eq Y c, completeSignature_crystal_eq X c]
    change (crystalToRealizedSignature Y c
      (realizedSignatureToCrystal Y c ⟨crystalSignatureInclusion X c q, _⟩)).val = _
    rw [crystalToRealizedSignature_backward]
  have hsig_bwd : ∀ (c : D.Color) (q : CrystalState Y c),
      completeSignature (crystalSystem X) c ((eqv c).symm q) =
        completeSignature (crystalSystem Y) c q := fun c q => by
    have h := hsig_fwd c ((eqv c).symm q)
    rw [(eqv c).apply_symm_apply] at h; exact h.symm
  exact {
    toHom := homOfCrystalSigEq (fun c => eqv c) hsig_fwd
    invHom := homOfCrystalSigEq (fun c => (eqv c).symm) hsig_bwd
    left_inv := Hom.ext fun c q => (eqv c).symm_apply_apply q
    right_inv := Hom.ext fun c q => (eqv c).apply_symm_apply q
  }

private theorem signature_mem_range_of_crystalHom
    {A : DeterministicSystem.{uSem, uS, uSem} D G O}
    {B : DeterministicSystem.{uSem, uS', uSem} D G O}
    (f : Hom (crystalSystem A) (crystalSystem B)) (c : D.Color) (a : A.State c) :
    completeSignature A c a ∈ Set.range (completeSignature B c) := by
  obtain ⟨b, hb⟩ := crystalQuotient_surjective B c (f.toState c (crystalQuotient A c a))
  refine ⟨b, ?_⟩
  have h1 : completeSignature (crystalSystem A) c (crystalQuotient A c a) =
      completeSignature A c a := completeSignature_naturality (crystalProjection A) c a
  have h2 := completeSignature_naturality f c (crystalQuotient A c a)
  have h3 : completeSignature (crystalSystem B) c (crystalQuotient B c b) =
      completeSignature B c b := completeSignature_naturality (crystalProjection B) c b
  rw [← h3, hb, h2, h1]

/-- **Black-Box Substrate-Agnostic Dynamical RDT Uniqueness Theorem:**
Two arbitrary deterministic architectures `X, Y` over `(D, G, O)` have canonically isomorphic
Dynamical RDTs (`SameDynamicRDT X Y`) **if and only if** they realize the exact same set of
complete `𝒢`-intervention signatures on every color — completely independent of internal
components or state-space representations! -/
theorem signature_range_iff_crystal_iso
    (X : DeterministicSystem.{uSem, uS, uSem} D G O)
    (Y : DeterministicSystem.{uSem, uS', uSem} D G O) :
    SameDynamicRDT X Y ↔
      ∀ c : D.Color, Set.range (completeSignature X c) = Set.range (completeSignature Y c) :=
  ⟨fun ⟨e⟩ c => Set.ext fun _ =>
    ⟨fun ⟨x, hx⟩ => hx ▸ signature_mem_range_of_crystalHom e.toHom c x,
     fun ⟨y, hy⟩ => hy ▸ signature_mem_range_of_crystalHom e.invHom c y⟩,
   fun hRange => ⟨crystalIsoOfSignatureRangeEq X Y hRange⟩⟩

/-- **Surjective Faithful Causal Abstraction Certifies Dynamical RDT Equivalence:**
Every surjective interchange-faithful causal abstraction `τ : X ↠ Y` yields identical
complete-signature ranges and a canonical Dynamical RDT isomorphism `SameDynamicRDT X Y`
(with explicit colorwise bijection `CrystalState X c ≃ CrystalState Y c`). -/
theorem surjective_causalAbstraction_sameDynamicRDT
    {X : DeterministicSystem.{uSem, uS, uSem} D G O}
    {Y : DeterministicSystem.{uSem, uS', uSem} D G O}
    (τ : SurjectiveCausalAbstraction X Y) :
    SameDynamicRDT X Y ∧
    ∀ c : D.Color, Set.range (completeSignature X c) = Set.range (completeSignature Y c) := by
  have hRange : ∀ c : D.Color,
      Set.range (completeSignature X c) = Set.range (completeSignature Y c) := fun c => Set.ext fun _ =>
    ⟨fun ⟨x, hx⟩ => ⟨τ.align c x,
        hx ▸ completeSignature_naturality (causalAbstractionToHom τ.toCausalAbstraction) c x⟩,
     fun ⟨y, hy⟩ => by
        obtain ⟨x, rfl⟩ := τ.surjective c y
        exact ⟨x, hy ▸ (completeSignature_naturality
          (causalAbstractionToHom τ.toCausalAbstraction) c x).symm⟩⟩
  exact ⟨(signature_range_iff_crystal_iso X Y).mpr hRange, hRange⟩

/-- A common refinement span witnessing shared Dynamical RDT between `X` and `Y`. -/
structure RDTCommonRefinement
    (X : DeterministicSystem.{uSem, uS, uSem} D G O)
    (Y : DeterministicSystem.{uSem, uS', uSem} D G O) where
  Apex : DeterministicSystem.{uSem, max uS uS', uSem} D G O
  toX : SurjectiveCausalAbstraction Apex X
  toY : SurjectiveCausalAbstraction Apex Y

private def pullbackOutcome
    {X : DeterministicSystem.{uSem, uS, uSem} D G O}
    {Y : DeterministicSystem.{uSem, uS', uSem} D G O}
    (e : HomIso (crystalSystem X) (crystalSystem Y))
    {c : D.Color} (a : G.Generator c)
    (ox : D.Outcome X.State a.1) (oy : D.Outcome Y.State a.1)
    (hev : OutcomeDoctrine.Outcome.map (fun d x => e.toHom.toState d (crystalQuotient X d x)) ox =
      OutcomeDoctrine.Outcome.map (crystalQuotient Y) oy) :
    D.Outcome (fun d => {p : X.State d × Y.State d //
      e.toHom.toState d (crystalQuotient X d p.1) = crystalQuotient Y d p.2}) a.1 :=
  match ox, oy, hev with
  | .live tag₁ lbl₁ next₁, .live tag₂ _ next₂, hev =>
    have htag : tag₁ = tag₂ := by simp only [OutcomeDoctrine.Outcome.map_live] at hev; injection hev
    have hnext : HEq (e.toHom.toState (D.target _ tag₁) (crystalQuotient X (D.target _ tag₁) next₁))
        (crystalQuotient Y (D.target _ tag₂) next₂) := by
      simp only [OutcomeDoctrine.Outcome.map_live] at hev; injection hev
    OutcomeDoctrine.Outcome.live tag₁ lbl₁ ⟨(next₁, htag ▸ next₂), by cases htag; exact eq_of_heq hnext⟩
  | .nonlive tag₁ pay₁, _, _ => .nonlive tag₁ pay₁
  | .excluded w₁, _, _ => .excluded w₁
  | .live _ _ _, .nonlive _ _, hev => False.elim (by simp at hev)
  | .live _ _ _, .excluded _, hev => False.elim (by simp at hev)

private theorem pullbackOutcome_fst
    {X : DeterministicSystem.{uSem, uS, uSem} D G O}
    {Y : DeterministicSystem.{uSem, uS', uSem} D G O}
    (e : HomIso (crystalSystem X) (crystalSystem Y))
    {c : D.Color} (a : G.Generator c) (ox : D.Outcome X.State a.1) (oy : D.Outcome Y.State a.1)
    (hev : OutcomeDoctrine.Outcome.map (fun d x => e.toHom.toState d (crystalQuotient X d x)) ox =
      OutcomeDoctrine.Outcome.map (crystalQuotient Y) oy) :
    OutcomeDoctrine.Outcome.map (fun _ z => z.1.1) (pullbackOutcome e a ox oy hev) = ox := by
  cases ox <;> cases oy <;> try rfl
  · simp at hev
  · simp at hev

private theorem pullbackOutcome_snd
    {X : DeterministicSystem.{uSem, uS, uSem} D G O}
    {Y : DeterministicSystem.{uSem, uS', uSem} D G O}
    (e : HomIso (crystalSystem X) (crystalSystem Y))
    {c : D.Color} (a : G.Generator c) (ox : D.Outcome X.State a.1) (oy : D.Outcome Y.State a.1)
    (hev : OutcomeDoctrine.Outcome.map (fun d x => e.toHom.toState d (crystalQuotient X d x)) ox =
      OutcomeDoctrine.Outcome.map (crystalQuotient Y) oy) :
    OutcomeDoctrine.Outcome.map (fun _ z => z.1.2) (pullbackOutcome e a ox oy hev) = oy := by
  cases ox <;> cases oy
  · simp only [OutcomeDoctrine.Outcome.map_live] at hev
    injection hev with htag hlbl _; cases htag; cases hlbl; rfl
  · simp at hev
  · simp at hev
  · simp at hev
  · simp only [OutcomeDoctrine.Outcome.map_nonlive] at hev
    injection hev with htag hpay; cases htag; cases hpay; rfl
  · simp at hev
  · simp at hev
  · simp at hev
  · rfl

/-- **4-Way Dynamical RDT Equivalence (`HomIso ↔ CausalAbstractionIso ↔ Signature Range ↔ Common
Refinement Span`):**
Constructs the canonical pullback common-refinement span whenever `SameDynamicRDT X Y` holds,
proving all four notions of Dynamical RDT Equivalence are strictly equivalent! -/
theorem sameDynamicRDT_iff_exists_common_refinement
    (X : DeterministicSystem.{uSem, uS, uSem} D G O)
    (Y : DeterministicSystem.{uSem, uS', uSem} D G O) :
    SameDynamicRDT X Y ↔ Nonempty (RDTCommonRefinement X Y) := by
  constructor
  · rintro ⟨e⟩
    let ZState : D.Color → Type (max uS uS') := fun c =>
      {p : X.State c × Y.State c //
        e.toHom.toState c (crystalQuotient X c p.1) = crystalQuotient Y c p.2}
    have hobs_eq : ∀ {c : D.Color} (i : O.Name c) (z : ZState c),
        Y.observe i z.1.2 = X.observe i z.1.1 := fun {c} i z =>
      calc Y.observe i z.1.2 = (crystalSystem Y).observe i (crystalQuotient Y c z.1.2) := rfl
        _ = (crystalSystem Y).observe i (e.toHom.toState c (crystalQuotient X c z.1.1)) := by rw [z.2]
        _ = (crystalSystem X).observe i (crystalQuotient X c z.1.1) :=
              e.toHom.observe_naturality i (crystalQuotient X c z.1.1)
        _ = X.observe i z.1.1 := rfl
    have hcompat : ∀ {c : D.Color} (a : G.Generator c) (z : ZState c),
        OutcomeDoctrine.Outcome.map (fun d x => e.toHom.toState d (crystalQuotient X d x))
            (X.evaluate a z.1.1) =
          OutcomeDoctrine.Outcome.map (crystalQuotient Y) (Y.evaluate a z.1.2) := fun a z => by
      have hev := e.toHom.evaluate_naturality a (crystalQuotient X _ z.1.1)
      rw [z.2] at hev
      simpa [crystalSystem, crystalEvaluate_mk, OutcomeDoctrine.Outcome.map_comp] using hev
    let Z : DeterministicSystem.{uSem, max uS uS', uSem} D G O :=
      { State := ZState
        observe := fun i z => X.observe i z.1.1
        evaluate := fun a z => pullbackOutcome e a (X.evaluate a z.1.1) (Y.evaluate a z.1.2) (hcompat a z) }
    refine ⟨⟨Z,
      { align := fun _ z => z.1.1
        obs_faithful := fun _ _ => rfl
        interchange_commute := fun a z => pullbackOutcome_fst e a _ _ (hcompat a z)
        surjective := fun c x => by
          obtain ⟨y, hy⟩ := crystalQuotient_surjective Y c (e.toHom.toState c (crystalQuotient X c x))
          exact ⟨⟨(x, y), hy.symm⟩, rfl⟩ },
      { align := fun _ z => z.1.2
        obs_faithful := fun i z => hobs_eq i z
        interchange_commute := fun a z => pullbackOutcome_snd e a _ _ (hcompat a z)
        surjective := fun c y => by
          obtain ⟨x, hx⟩ := crystalQuotient_surjective X c (e.invHom.toState c (crystalQuotient Y c y))
          refine ⟨⟨(x, y), ?_⟩, rfl⟩
          rw [hx]
          exact congrArg (fun k : Hom (crystalSystem Y) (crystalSystem Y) =>
            k.toState c (crystalQuotient Y c y)) e.right_inv }⟩⟩
  · rintro ⟨⟨_, toX, toY⟩⟩
    exact sameDynamicRDT_trans
      (sameDynamicRDT_symm (surjective_causalAbstraction_sameDynamicRDT toX).1)
      (surjective_causalAbstraction_sameDynamicRDT toY).1

private theorem mapLiveThread_finish_eq
    {X : DeterministicSystem.{uSem, uS, uSem} D G O}
    {Y : DeterministicSystem.{uSem, uS', uSem} D G O}
    (τ : CausalAbstraction X Y)
    {c d : D.Color} {p : Path G c d} {x : X.State c}
    (th : LiveThread X p x) :
    (τ.mapLiveThread th).finish = τ.align d th.finish := by
  induction th with
  | nil _ => rfl
  | cons _ _ _ _ _ _ ih => exact ih

/-- **Dynamical RDT Isomorphism Preserves Observable Decision Partitions on Every Finite
Intervention Slice `p : Path G c d`:**
Given `e : HomIso (crystalSystem X) (crystalSystem Y)`, any finite intervention word `p` and
live thread `thX` from `q : CrystalState X c` maps via `e` to a live thread `thY` from
`e.toHom.toState c q` attaining the EXACT same decision observation `(crystalSystem Y).observe i`! -/
theorem sameDynamicRDT_preserves_path_decisions
    {X : DeterministicSystem.{uSem, uS, uSem} D G O}
    {Y : DeterministicSystem.{uSem, uS', uSem} D G O}
    (e : HomIso (crystalSystem X) (crystalSystem Y))
    {c d : D.Color} (p : Path G c d)
    (q : CrystalState X c) (thX : LiveThread (crystalSystem X) p q)
    (i : O.Name d) :
    let thY := (homToCausalAbstraction e.toHom).mapLiveThread thX
    (crystalSystem Y).observe i thY.finish = (crystalSystem X).observe i thX.finish := by
  intro thY
  rw [mapLiveThread_finish_eq (homToCausalAbstraction e.toHom) thX]
  exact e.toHom.observe_naturality i thX.finish

end DynamicalRDTEquivalence

end AtlasWhitebox.RDT.DynamicRDTQuotientEquivalence
