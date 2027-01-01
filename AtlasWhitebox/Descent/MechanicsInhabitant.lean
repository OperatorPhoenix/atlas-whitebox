import Mathlib
import VerificationKernel.Mechanics.Core.Crystallization

/-!
# Exact-Read Residual-Stream Inhabitant of `VerificationKernel.Mechanics` (`DP-3`)

First non-synthetic instrument inhabitant of `VerificationKernel.Mechanics.Core.DeterministicSystem`,
`DeterministicRealizedQuotient`, and `crystal_terminal_effective_quotient`:

For ANY additive state carrier `V` (`[AddCommGroup V]`) and ANY surjective exact-rational
linear readout functional `readout : V →+ ℚ` (instantiated concretely to EVERY nonzero readout
vector `u : Fin d → ℚ` on residual streams `Fin d → ℚ`):

1. **`exactReadSystem readout`:** Lowers the residual stream under additive write interventions
   `x ↦ x + δ` and binary threshold decision observations `decide (0 < readout x)` directly
   into `VerificationKernel.Mechanics.Core.DeterministicSystem`.
2. **`scalarReadoutQuotient readout`:** Realizes the 1-D scalar margin projection `x ↦ readout x`
   as a `DeterministicRealizedQuotient (exactReadSystem readout)` inside `VerificationKernel.Mechanics`.
3. **`exactRead_futureEquivalent_iff_readout_eq`:** Proves that two residual states `x, y : V`
   are `FutureEquivalent` in `VerificationKernel.Mechanics` **if and only if** `readout x = readout y`
   (forward via linearity; converse by constructing the exact midpoint write `δ` with
   `readout δ = -((readout x + readout y) / 2)` that separates their 1-step decision signs).
4. **`exactRead_crystal_terminal` & `exactRead_crystal_equiv_rat`:** Instantiates
   `VerificationKernel.Mechanics.Core.DeterministicSystem.crystal_terminal_effective_quotient` on the
   realized quotient and proves `CrystalState (exactReadSystem readout) () ≃ ℚ` — certifying
   inside `VerificationKernel.Mechanics` that the exact 1-D scalar margin is the unique minimal future-sufficient
   quotient of an additive residual stream.
-/

namespace AtlasWhitebox.Descent.MechanicsInhabitant

open VerificationKernel.Mechanics.Core
open VerificationKernel.Mechanics.Core.DeterministicSystem

section GeneralLinearReadout

variable {V : Type} [AddCommGroup V]

/-- Single-color outcome doctrine whose primitive generators are additive residual writes `δ : V`. -/
def residualDoctrine (V : Type) : OutcomeDoctrine.{0} where
  Color := Unit
  Generator := fun _ => V
  LiveTag := fun _ => Unit
  target := fun _ _ => ()
  LiveLabel := fun _ _ => Unit
  NonliveTag := fun _ => PEmpty
  NonlivePayload := fun _ t => PEmpty.elim t
  hasExclusion := fun _ => false

/-- All residual writes `δ : V` are admitted generators. -/
def allWritesRoster (V : Type) : GeneratorRoster (residualDoctrine V) where
  Admitted := fun _ => True

/-- Single Boolean threshold observation `0 < readout x`. -/
def signObservation (V : Type) : ObservationDoctrine (residualDoctrine V) where
  Name := fun _ => Unit
  Value := fun _ => Bool

/-- Exact-read residual-stream deterministic system in `VerificationKernel.Mechanics.Core`. -/
def exactReadSystem (readout : V →+ ℚ) :
    DeterministicSystem (residualDoctrine V) (allWritesRoster V) (signObservation V) where
  State := fun _ => V
  observe := fun _ x => decide (0 < readout x)
  evaluate := fun {_} a x =>
    let δ : V := a.1
    OutcomeDoctrine.Outcome.live () () (x + δ)

/-- The 1-D scalar margin system (`State := ℚ`, shifted by `readout δ`). -/
def scalarMarginSystem (readout : V →+ ℚ) :
    DeterministicSystem (residualDoctrine V) (allWritesRoster V) (signObservation V) where
  State := fun _ => ℚ
  observe := fun _ s => decide (0 < s)
  evaluate := fun {_} a s =>
    let δ : V := a.1
    OutcomeDoctrine.Outcome.live () () (s + readout δ)

/-- System morphism projecting each residual vector `x : V` to its exact scalar readout `readout x : ℚ`. -/
def scalarMarginProjection (readout : V →+ ℚ) :
    Hom (exactReadSystem readout) (scalarMarginSystem readout) where
  toState := fun _ x => readout x
  observe_naturality := fun _ _ => rfl
  evaluate_naturality := by
    intro c a x
    let x' : V := x
    let δ : V := a.1
    change OutcomeDoctrine.Outcome.live (D := residualDoctrine V) (X := (scalarMarginSystem readout).State) (a := a.1) () () (readout (x' + δ)) =
      OutcomeDoctrine.Outcome.live (D := residualDoctrine V) (X := (scalarMarginSystem readout).State) (a := a.1) () () (readout x' + readout δ)
    rw [map_add]

/-- When `readout : V →+ ℚ` is surjective, the 1-D scalar projection is an `EffectiveQuotientMap`. -/
noncomputable def scalarMarginEffectiveQuotient (readout : V →+ ℚ)
    (hsurj : Function.Surjective readout) :
    EffectiveQuotientMap (exactReadSystem readout).State (scalarMarginSystem readout).State
      (scalarMarginProjection readout).toState where
  surjective := fun _ => hsurj
  descend := fun P f _ c s => f c (Classical.choose (hsurj s))
  descend_comp := by
    intro P f h c x
    apply h c
    exact Classical.choose_spec (hsurj (readout x))

/-- The 1-D scalar readout as a `DeterministicRealizedQuotient` inside `VerificationKernel.Mechanics`. -/
noncomputable def scalarReadoutQuotient (readout : V →+ ℚ)
    (hsurj : Function.Surjective readout) :
    DeterministicRealizedQuotient (exactReadSystem readout) where
  target := scalarMarginSystem readout
  projection := scalarMarginProjection readout
  effective := scalarMarginEffectiveQuotient readout hsurj

/-- **Exact-read future-equivalence theorem:**
Under any surjective exact-rational linear readout `readout : V →+ ℚ`, two residual states
have identical complete future decision signatures in `VerificationKernel.Mechanics` **if and only if**
they have the exact same scalar readout (`readout x = readout y`). -/
theorem exactRead_futureEquivalent_iff_readout_eq (readout : V →+ ℚ)
    (hsurj : Function.Surjective readout) (x y : V) :
    FutureEquivalent (exactReadSystem readout) () x y ↔ readout x = readout y := by
  constructor
  · intro hfe
    by_contra hne
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · -- Choose residual write `δ` with `readout δ = -((readout x + readout y) / 2)`.
      rcases hsurj (-((readout x + readout y) / 2)) with ⟨δ, hδ⟩
      have h1 := (hfe 1).2 ⟨δ, trivial⟩
      cases h1 with
      | live _ _ hrel =>
        have hobs := hrel ()
        simp only [exactReadSystem, map_add, hδ] at hobs
        have hneg : ¬ (0 < readout x + -((readout x + readout y) / 2)) := by linarith
        have hpos : 0 < readout y + -((readout x + readout y) / 2) := by linarith
        simp [hneg, hpos] at hobs
    · rcases hsurj (-((readout x + readout y) / 2)) with ⟨δ, hδ⟩
      have h1 := (hfe 1).2 ⟨δ, trivial⟩
      cases h1 with
      | live _ _ hrel =>
        have hobs := hrel ()
        simp only [exactReadSystem, map_add, hδ] at hobs
        have hpos : 0 < readout x + -((readout x + readout y) / 2) := by linarith
        have hneg : ¬ (0 < readout y + -((readout x + readout y) / 2)) := by linarith
        simp [hpos, hneg] at hobs
  · intro heq
    exact realizedQuotient_kernel_le_future (scalarReadoutQuotient readout hsurj) () x y heq

/-- **Instantiation of `crystal_terminal_effective_quotient` on the exact-read quotient.** -/
theorem exactRead_crystal_terminal (readout : V →+ ℚ)
    (hsurj : Function.Surjective readout) :
    ∃ h : Hom (scalarMarginSystem readout) (crystalSystem (exactReadSystem readout)),
      Hom.comp h (scalarMarginProjection readout) = crystalProjection (exactReadSystem readout) ∧
      ∀ h' : Hom (scalarMarginSystem readout) (crystalSystem (exactReadSystem readout)),
        Hom.comp h' (scalarMarginProjection readout) = crystalProjection (exactReadSystem readout) →
          h' = h :=
  crystal_terminal_effective_quotient (scalarReadoutQuotient readout hsurj)

/-- **Exact bijection `CrystalState ≃ ℚ`:** the terminal crystallized state space of an exact-read
residual stream in `VerificationKernel.Mechanics` is canonically equivalent to the 1-D scalar margin `ℚ`. -/
noncomputable def exactRead_crystal_equiv_rat (readout : V →+ ℚ)
    (hsurj : Function.Surjective readout) :
    CrystalState (exactReadSystem readout) () ≃ ℚ where
  toFun := Quotient.lift readout (fun x y hfe =>
    (exactRead_futureEquivalent_iff_readout_eq readout hsurj x y).mp hfe)
  invFun := fun s => crystalQuotient (exactReadSystem readout) () (Classical.choose (hsurj s))
  left_inv := by
    intro q
    refine Quotient.inductionOn q ?_
    intro x
    apply (crystalQuotient_eq_iff (exactReadSystem readout) () _ x).mpr
    exact (exactRead_futureEquivalent_iff_readout_eq readout hsurj _ x).mpr
      (Classical.choose_spec (hsurj (readout x)))
  right_inv := by
    intro s
    exact Classical.choose_spec (hsurj s)

end GeneralLinearReadout

/-! ## Concrete Instantiation on Finite-Dimensional Residual Streams `Fin d → ℚ` -/

section ResidualVectorInhabitant

open scoped BigOperators

/-- Linear dot-product readout `x ↦ ∑ i, u i * x i` on `d`-dimensional rational residual streams. -/
def dotReadout {d : ℕ} (u : Fin d → ℚ) : (Fin d → ℚ) →+ ℚ where
  toFun x := ∑ i : Fin d, u i * x i
  map_zero' := by simp
  map_add' x y := by
    simp_rw [Pi.add_apply, mul_add]
    exact Finset.sum_add_distrib

/-- Every nonzero readout vector `u : Fin d → ℚ` defines a surjective readout functional. -/
theorem dotReadout_surjective {d : ℕ} (u : Fin d → ℚ) (hne : ∃ k : Fin d, u k ≠ 0) :
    Function.Surjective (dotReadout u) := by
  rcases hne with ⟨k, hk⟩
  intro s
  refine ⟨fun i => if i = k then s / u k else 0, ?_⟩
  unfold dotReadout
  simp only [AddMonoidHom.coe_mk, ZeroHom.coe_mk]
  have hterm : ∀ i : Fin d, u i * (if i = k then s / u k else 0) = if i = k then s else 0 := by
    intro i
    split_ifs with hi
    · subst hi
      exact mul_div_cancel₀ s hk
    · simp
  simp_rw [hterm]
  simp

/-- **End-to-end finite-dimensional instantiation:** for ANY dimension `d` and ANY nonzero
exact-rational readout direction `u : Fin d → ℚ` (e.g., `u_io - u_sb`), the residual-stream
decision system inhabits `VerificationKernel.Mechanics.Core.DeterministicSystem`, satisfies
`crystal_terminal_effective_quotient`, and crystallizes bijectively onto `ℚ`. -/
noncomputable def residualStreamCrystalEquiv {d : ℕ} (u : Fin d → ℚ)
    (hne : ∃ k : Fin d, u k ≠ 0) :
    CrystalState (exactReadSystem (dotReadout u)) () ≃ ℚ :=
  exactRead_crystal_equiv_rat (dotReadout u) (dotReadout_surjective u hne)

end ResidualVectorInhabitant

end AtlasWhitebox.Descent.MechanicsInhabitant
