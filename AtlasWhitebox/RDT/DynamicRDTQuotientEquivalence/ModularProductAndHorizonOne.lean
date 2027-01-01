import Mathlib
import SequenceOptim.Crystallization.ObservabilityCrystallization
import AtlasWhitebox.RDT.DynamicRDTQuotientEquivalence.DynamicalRDTEquivalence

/-!
# Modular Product Congruence & Horizon-1 RDT Certification

Defines `prodHom` and `prodHomIso`, proves that `SameDynamicRDT` is a monoidal congruence under
`prodSystem`, establishes `modular_product_rdt_decomposition` (`max kX kY` horizon) and
`exponential_modular_horizon_separation`, and certifies rank-1 Householder / Gated DeltaNet
memory stations and their modular products completely at horizon 1.
-/

namespace AtlasWhitebox.RDT.DynamicRDTQuotientEquivalence

set_option autoImplicit false

open scoped BigOperators Matrix
open VerificationKernel.Mechanics.Core
open VerificationKernel.Mechanics.Core.DeterministicSystem
open SequenceOptim.Foundations.CrystallizationDelay
open SequenceOptim.Foundations.BisimIdempotentReflector
open SequenceOptim.Foundations.BisimProductCrystallization
open SequenceOptim.Foundations.BisimProductHorizonGap
open SequenceOptim.Crystallization.ObservabilityCrystallization

section ModularProductAndHorizonOne

universe uS1 uS2 uS1' uS2'

/-- Product of two `Hom`s on `prodSystem`. -/
def prodHom
    {D₁ : OutcomeDoctrine.{0}} {G₁ : GeneratorRoster D₁} {O₁ : ObservationDoctrine.{0, 0} D₁}
    {D₂ : OutcomeDoctrine.{0}} {G₂ : GeneratorRoster D₂} {O₂ : ObservationDoctrine.{0, 0} D₂}
    {X₁ : DeterministicSystem.{0, uS1, 0} D₁ G₁ O₁}
    {X₂ : DeterministicSystem.{0, uS1', 0} D₁ G₁ O₁}
    {Y₁ : DeterministicSystem.{0, uS2, 0} D₂ G₂ O₂}
    {Y₂ : DeterministicSystem.{0, uS2', 0} D₂ G₂ O₂}
    (f : Hom X₁ X₂) (g : Hom Y₁ Y₂) :
    Hom (prodSystem X₁ Y₁) (prodSystem X₂ Y₂) where
  toState := fun c p => (f.toState c.1 p.1, g.toState c.2 p.2)
  observe_naturality := fun {_} i p => by
    cases i with
    | inl i₁ => exact f.observe_naturality i₁ p.1
    | inr i₂ => exact g.observe_naturality i₂ p.2
  evaluate_naturality := fun {c} a p => by
    rcases a with ⟨gen, hgen⟩
    cases gen with
    | inl a₁ =>
      have hf := f.evaluate_naturality ⟨a₁, hgen⟩ p.1
      change OutcomeDoctrine.Outcome.map
          (fun (d : (prodDoctrine D₁ D₂).Color) (q : (prodSystem X₁ Y₁).State d) =>
            (f.toState d.1 q.1, g.toState d.2 q.2))
          (liftOutcomeLeft p.2 (X₁.evaluate ⟨a₁, hgen⟩ p.1)) =
        liftOutcomeLeft (g.toState c.2 p.2) (X₂.evaluate ⟨a₁, hgen⟩ (f.toState c.1 p.1))
      rw [← hf]; cases X₁.evaluate ⟨a₁, hgen⟩ p.1 <;> rfl
    | inr a₂ =>
      have hg := g.evaluate_naturality ⟨a₂, hgen⟩ p.2
      change OutcomeDoctrine.Outcome.map
          (fun (d : (prodDoctrine D₁ D₂).Color) (q : (prodSystem X₁ Y₁).State d) =>
            (f.toState d.1 q.1, g.toState d.2 q.2))
          (liftOutcomeRight p.1 (Y₁.evaluate ⟨a₂, hgen⟩ p.2)) =
        liftOutcomeRight (f.toState c.1 p.1) (Y₂.evaluate ⟨a₂, hgen⟩ (g.toState c.2 p.2))
      rw [← hg]; cases Y₁.evaluate ⟨a₂, hgen⟩ p.2 <;> rfl

/-- Product of two `HomIso`s on `prodSystem`. -/
def prodHomIso
    {D₁ : OutcomeDoctrine.{0}} {G₁ : GeneratorRoster D₁} {O₁ : ObservationDoctrine.{0, 0} D₁}
    {D₂ : OutcomeDoctrine.{0}} {G₂ : GeneratorRoster D₂} {O₂ : ObservationDoctrine.{0, 0} D₂}
    {X₁ : DeterministicSystem.{0, uS1, 0} D₁ G₁ O₁}
    {X₂ : DeterministicSystem.{0, uS1', 0} D₁ G₁ O₁}
    {Y₁ : DeterministicSystem.{0, uS2, 0} D₂ G₂ O₂}
    {Y₂ : DeterministicSystem.{0, uS2', 0} D₂ G₂ O₂}
    (eX : HomIso X₁ X₂) (eY : HomIso Y₁ Y₂) :
    HomIso (prodSystem X₁ Y₁) (prodSystem X₂ Y₂) where
  toHom := prodHom eX.toHom eY.toHom
  invHom := prodHom eX.invHom eY.invHom
  left_inv := Hom.ext fun c p => Prod.ext
    (congrArg (fun k : Hom X₁ X₁ => k.toState c.1 p.1) eX.left_inv)
    (congrArg (fun k : Hom Y₁ Y₁ => k.toState c.2 p.2) eY.left_inv)
  right_inv := Hom.ext fun c p => Prod.ext
    (congrArg (fun k : Hom X₂ X₂ => k.toState c.1 p.1) eX.right_inv)
    (congrArg (fun k : Hom Y₂ Y₂ => k.toState c.2 p.2) eY.right_inv)

/-- **Modular Product Congruence of Dynamical RDT Equivalence:**
`SameDynamicRDT` is a monoidal congruence with respect to modular product composition `prodSystem`:
replacing either factor by a Dynamical-RDT-equivalent module preserves the composite Dynamical RDT! -/
theorem modular_product_rdt_congruence
    {D₁ : OutcomeDoctrine.{0}} {G₁ : GeneratorRoster D₁} {O₁ : ObservationDoctrine.{0, 0} D₁}
    {D₂ : OutcomeDoctrine.{0}} {G₂ : GeneratorRoster D₂} {O₂ : ObservationDoctrine.{0, 0} D₂}
    {X₁ : DeterministicSystem.{0, uS1, 0} D₁ G₁ O₁}
    {X₂ : DeterministicSystem.{0, uS1', 0} D₁ G₁ O₁}
    {Y₁ : DeterministicSystem.{0, uS2, 0} D₂ G₂ O₂}
    {Y₂ : DeterministicSystem.{0, uS2', 0} D₂ G₂ O₂}
    (hX : SameDynamicRDT X₁ X₂) (hY : SameDynamicRDT Y₁ Y₂) :
    SameDynamicRDT (prodSystem X₁ Y₁) (prodSystem X₂ Y₂) :=
  hX.elim fun eX => hY.elim fun eY =>
    ⟨homIsoTrans (prodCrystalSystemIso X₁ Y₁)
      (homIsoTrans (prodHomIso eX eY) (homIsoSymm (prodCrystalSystemIso X₂ Y₂)))⟩

/-- **Modular Product Decomposition & `max kX kY` Horizon Certification:**
Factored systems decompose multiplicatively at the crystal level
(`CrystalState (X × Y) ≃ CrystalState X × CrystalState Y`) and certify future equivalence at
horizon `max kX kY` (beating naive multiplicative Moore horizons). -/
theorem modular_product_rdt_decomposition
    {D₁ : OutcomeDoctrine.{0}} {G₁ : GeneratorRoster D₁} {O₁ : ObservationDoctrine.{0, 0} D₁}
    {D₂ : OutcomeDoctrine.{0}} {G₂ : GeneratorRoster D₂} {O₂ : ObservationDoctrine.{0, 0} D₂}
    (X : DeterministicSystem.{0, 0, 0} D₁ G₁ O₁)
    (Y : DeterministicSystem.{0, 0, 0} D₂ G₂ O₂)
    (kX kY : ℕ)
    (hX : ∀ c (x x' : X.State c), DepthRelation X kX c x x' → FutureEquivalent X c x x')
    (hY : ∀ c (y y' : Y.State c), DepthRelation Y kY c y y' → FutureEquivalent Y c y y') :
    (∀ c₁ c₂, Nonempty (CrystalState (prodSystem X Y) (c₁, c₂) ≃
      CrystalState X c₁ × CrystalState Y c₂)) ∧
    Nonempty (HomIso (crystalSystem (prodSystem X Y))
      (prodSystem (crystalSystem X) (crystalSystem Y))) ∧
    (∀ c₁ c₂ (p q : (prodSystem X Y).State (c₁, c₂)),
      FutureEquivalent (prodSystem X Y) (c₁, c₂) p q ↔
        DepthRelation (prodSystem X Y) (max kX kY) (c₁, c₂) p q) :=
  ⟨fun c₁ c₂ => ⟨prodCrystalEquiv X Y c₁ c₂⟩,
    ⟨prodCrystalSystemIso X Y⟩,
    fun c₁ c₂ p q => prodSystem_stabilizes_at_max X Y kX kY hX hY c₁ c₂ p q⟩

/-- **Exponential Modular Horizon Separation:**
`m` independent delay stations of horizon `k + 1` have exponential state cardinality `(k + 3)^m`,
factor cleanly as `CrystalState ≃ ∀ i : Fin m, CrystalState (delaySystem k) ()`, and certify
complete Dynamical RDT equivalence at constant horizon `k + 1` (independent of `m`). -/
theorem exponential_modular_horizon_separation (k m : ℕ) (hm : 2 ≤ m) :
    let P := piDelaySystem m (fun _ => k)
    Nonempty (CrystalState P () ≃ ∀ _i : Fin m, CrystalState (delaySystem k) ()) ∧
    Fintype.card (P.State ()) = (k + 3) ^ m ∧
    (∀ f g : P.State (), FutureEquivalent P () f g ↔ DepthRelation P (k + 1) () f g) ∧
    (∃ f g : P.State (), DepthRelation P k () f g ∧ ¬ FutureEquivalent P () f g) ∧
    k + 1 < Fintype.card (P.State ()) - 2 := by
  intro P
  have hgap := exponential_product_horizon_gap k m hm
  exact ⟨⟨piDelaySystem_crystalEquiv m (fun _ => k)⟩, hgap.1, hgap.2.1, hgap.2.2.1, hgap.2.2.2⟩

/-- **Rank-1 Householder / Gated DeltaNet Horizon-1 RDT Certification (`ObservabilityCrystallization`
Bridge):**
For ANY rank-1 Householder / Gated DeltaNet transition `A = α (I - β k kᵀ)` (`k ⬝ᵥ k = 1`) in
ANY ambient dimension `d`, two states share the same Dynamical RDT class
(`crystalQuotient x = crystalQuotient y`) **if and only if** they agree at horizon 1
(`DepthRelation (ssmSystem A C) 1 () x y` ↔ `C (x - y) = 0 ∧ C (A (x - y)) = 0`)! -/
theorem householder_horizon1_rdt_certification {d p : ℕ} (α β : ℝ)
    (k : Fin d → ℝ) (hk : k ⬝ᵥ k = 1) (C : Matrix (Fin p) (Fin d) ℝ)
    (x y : Fin d → ℝ) :
    let X := ssmSystem (deltaTransitionMatrix α β k) C
    (crystalQuotient X () x = crystalQuotient X () y ↔ DepthRelation X 1 () x y) ∧
    (crystalQuotient X () x = crystalQuotient X () y ↔
      C.mulVec (x - y) = 0 ∧ C.mulVec ((deltaTransitionMatrix α β k).mulVec (x - y)) = 0) := by
  intro X
  have h1 := householder_ssm_stabilizes_at_one α β k hk C x y
  dsimp only at h1
  have hq : crystalQuotient X () x = crystalQuotient X () y ↔ DepthRelation X 1 () x y :=
    (crystalQuotient_eq_iff X () x y).trans h1
  refine ⟨hq, hq.trans ?_⟩
  rw [ssm_depthRelation_iff]
  exact ⟨fun h => ⟨by simpa [pow_zero, Matrix.one_mulVec] using h 0 (by omega),
      by simpa [pow_one] using h 1 le_rfl⟩,
    fun ⟨h0, h1'⟩ j hj => by
      interval_cases j
      · simpa [pow_zero, Matrix.one_mulVec] using h0
      · simpa [pow_one] using h1'⟩

/-- **Modular Product of Rank-1 Householder / Gated DeltaNet Stations Remains Horizon-1 Certified:**
For ANY two independent Householder / Gated DeltaNet memory stations of arbitrary ambient dimensions
`(d₁, d₂)`, their modular product `prodSystem X₁ X₂` decomposes multiplicatively at the crystal
level AND certifies complete Dynamical RDT equivalence at **horizon 1** (`max 1 1 = 1`)! -/
theorem householder_product_horizon1_rdt_certification {d₁ p₁ d₂ p₂ : ℕ}
    (α₁ β₁ α₂ β₂ : ℝ) (k₁ : Fin d₁ → ℝ) (k₂ : Fin d₂ → ℝ)
    (hk₁ : k₁ ⬝ᵥ k₁ = 1) (hk₂ : k₂ ⬝ᵥ k₂ = 1)
    (C₁ : Matrix (Fin p₁) (Fin d₁) ℝ) (C₂ : Matrix (Fin p₂) (Fin d₂) ℝ) :
    let X₁ := ssmSystem (deltaTransitionMatrix α₁ β₁ k₁) C₁
    let X₂ := ssmSystem (deltaTransitionMatrix α₂ β₂ k₂) C₂
    Nonempty (CrystalState (prodSystem X₁ X₂) ((), ()) ≃
      CrystalState X₁ () × CrystalState X₂ ()) ∧
    ∀ p q : (prodSystem X₁ X₂).State ((), ()),
      FutureEquivalent (prodSystem X₁ X₂) ((), ()) p q ↔
        DepthRelation (prodSystem X₁ X₂) 1 ((), ()) p q := by
  intro X₁ X₂
  have hdec := modular_product_rdt_decomposition X₁ X₂ 1 1
    (fun c x x' h => by cases c; exact (householder_ssm_stabilizes_at_one α₁ β₁ k₁ hk₁ C₁ x x').mpr h)
    (fun c y y' h => by cases c; exact (householder_ssm_stabilizes_at_one α₂ β₂ k₂ hk₂ C₂ y y').mpr h)
  exact ⟨hdec.1 () (), fun p q => by simpa using hdec.2.2 () () p q⟩

end ModularProductAndHorizonOne

end AtlasWhitebox.RDT.DynamicRDTQuotientEquivalence
