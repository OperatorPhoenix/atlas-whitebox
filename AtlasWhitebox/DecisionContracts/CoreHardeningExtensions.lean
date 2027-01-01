import Mathlib
import AtlasWhitebox.DecisionContracts.HypothesisBridge
import AtlasWhitebox.DecisionContracts.WorklistCover
import AtlasWhitebox.Descent.MechanicsInhabitant
import AtlasWhitebox.Crystallization.MibAlgebra
import VerificationKernel.Kernel.Numerics.FloatFormat

/-!
# Core Hardening Extensions (`#178` Critic Audit Closure)

Machine-checked (`0 sorry`, standard axioms only, pure `NO DATA` general-law extent) closure of
the baseline audit findings in `CRITIC_LOG.md` (`#178`) across `HypothesisBridge`,
`MechanicsInhabitant`, and `MibAlgebra`:

1. **Adversarial Locality Break & Masked-Oracle A15 Firewall (`HypothesisBridge` `#178` item 2):**
   - `unmasked_proposer_breaks_locality`: Explicit concrete `NativeLocal` verifier `advVerifier`
     and untrusted proposer `advProposer` proving `¬ Local (guidedProblem advVerifier advProposer)`
     (an unmasked proposer can inspect facts outside `V.fp o` to convert a refusal into an
     admissible split).
   - `maskedProposer`, `maskedGuidedAttempt`, `maskedGuidedProblem`: masks external oracle queries
     to `K ∩ V.fp o`.
   - `maskedGuidedProblem_local` & `maskedGuidedAttempt_total`: unconditionally lift `NativeLocal V`
     and `NativeTotal V` to `maskedGuidedProblem V proposer` for EVERY untrusted `proposer`.
   - `masked_guided_typed_closure`, `masked_lrun_all_discharged_sound`,
     `lresult_refuted_permanent`, `masked_lrun_refuted_covers_permanent`,
     `masked_lrun_pending_current_honest`: genuine, non-tautological `lrun`-backed soundness,
     refutation permanence, and final-pending honesty.
2. **Discrete Ordered-Group Crystallization (`MechanicsInhabitant` `#178` item 1):**
   - `orderedExactReadSystem`, `orderedRangeSystem`, `orderedRangeQuotient`,
     `orderedExactRead_futureEquivalent_iff_readout_eq`, `orderedExactRead_crystal_terminal`,
     `orderedExactRead_crystal_equiv_range`, `orderedExactRead_crystal_equiv_of_surjective`:
     eliminates BOTH surjectivity (`hsurj`) and division by `2` via `δ := -x`, proving exact
     crystallization `CrystalState ≃ Set.range readout` for ANY `readout : V →+ R` into ANY
     `[LinearOrder R] [AddCommGroup R] [IsOrderedAddMonoid R]`.
   - Instantiated concretely to integer lattices `ℤ` (`intDotReadout_futureEquivalent_iff`,
     `intDotReadout_crystal_equiv_range`) and discrete IEEE-754 float tick lattices via
     `VerificationKernel.Kernel.FloatFormat.ticks` (`floatTickReadout_futureEquivalent_iff`,
     `floatTickReadout_crystal_equiv_range`, `floatTickReadout_dvd_of_large`).
3. **`MibAlgebra` Boundary Equality & Position-Dependent Chains (`#178` item 5):**
   - `cpr_sub_cmd_eq_width_of_ge_one`: dual above-seam identity (`f ≥ 1 → CPR - CMD = W`).
   - `cmd_eq_abs_cpr_sub_width_iff` & `cmd_eq_abs_cpr_sub_width_strictMono_iff`: exact boundary
     equality characterization `CMD = |CPR - W|` iff `1 - f` does not change sign on any
     positive-width grid interval.
   - `content_eq_restoration_add_mixed_general`: per-source content split without unused
     `[Fintype ι] [DecidableEq ι]` constraints.
   - `evalPosDepChain`, `posDepChain_invariant`, `posDepChain_margin_zero`,
     `evalPosDepChain_const_eq`: generalizes `MibAlgebra.evalPositionwiseChain` to arbitrary
     position-dependent transforms `List (Pos → α → α)`.
-/

namespace AtlasWhitebox.DecisionContracts.CoreHardeningExtensions

/-! ## Section 1: Adversarial Locality Break & Masked-Oracle A15 Firewall (`HypothesisBridge`) -/

section MaskedHypothesisFirewall

open A13Opus.LoopFinal
open A13Opus.AUD6
open AtlasWhitebox.DecisionContracts.HypothesisBridge

universe u v w

/-- Underlying native `LProblem` of a `NativeVerifier` (without any external proposer). -/
def nativeProblem {O : Type u} {F : Type v} {X : Type w} [DecidableEq F] [Fintype F]
    (V : NativeVerifier O F X) : LProblem O F X where
  region := V.region
  size := V.size
  hsize := V.hsize
  Claim := V.Claim
  Fails := V.Fails
  cert := V.cert
  cert_sound := V.cert_sound
  honest := V.honest
  fp := V.fp
  R := V.R
  attempt := V.nativeAttempt

/-- Native locality of a verifier: facts outside `V.fp o` preserve native refusals. -/
def NativeLocal {O : Type u} {F : Type v} {X : Type w} [DecidableEq F] [Fintype F]
    (V : NativeVerifier O F X) : Prop :=
  Local (nativeProblem V)

/-- Native totality of a verifier: `V.nativeAttempt` never returns `.exhaust`. -/
def NativeTotal {O : Type u} {F : Type v} {X : Type w} [DecidableEq F] [Fintype F]
    (V : NativeVerifier O F X) : Prop :=
  ∀ K o, ¬ IsExhaust (V.nativeAttempt K o)

/-! ### Explicit Counterexample: Unmasked External Proposer Breaks `Local` -/

/-- Concrete region map on 3 obligations over 2 atoms: `0 ↦ {0, 1}`, `1 ↦ {0}`, `2 ↦ {1}`. -/
def advRegion : Fin 3 → Finset (Fin 2)
  | ⟨0, _⟩ => {0, 1}
  | ⟨1, _⟩ => {0}
  | ⟨2, _⟩ => {1}

/-- Concrete size map satisfying `size o + 1 ≤ (region o).card`. -/
def advSize : Fin 3 → ℕ
  | ⟨0, _⟩ => 1
  | ⟨1, _⟩ => 0
  | ⟨2, _⟩ => 0

/-- Concrete `NativeVerifier` with empty footprints (`fp _ = ∅`) that always natively refuses. -/
def advVerifier : NativeVerifier (Fin 3) Unit (Fin 2) where
  region := advRegion
  size := advSize
  hsize := by
    intro o
    fin_cases o <;> decide
  Claim := fun _ _ => True
  Fails := fun _ _ _ => True
  cert := fun _ _ => False
  cert_sound := fun _ _ h => False.elim h
  honest := fun _ _ _ _ h => h
  fp := fun _ => ∅
  R := 0
  nativeAttempt := fun _ _ =>
    LOutcome.refuse {Cause.variation} (Finset.singleton_nonempty Cause.variation) trivial

/-- Adversarial unmasked proposer that refuses at `K = ∅` (returns `none`) yet emits an
admissible split `[1, 2]` for obligation `0` as soon as the out-of-footprint fact `()` enters `K`. -/
def advProposer : ExternalProposer (Fin 3) Unit :=
  fun K o => if o = 0 ∧ () ∈ K then some [1, 2] else none

theorem advVerifier_local : NativeLocal advVerifier := by
  intro K o f _ _
  trivial

theorem advVerifier_total : NativeTotal advVerifier := by
  intro K o h
  exact h

theorem advSplit_admissible :
    AdmissibleSplit advVerifier.region advVerifier.size advVerifier.Claim 0 [1, 2] := by
  refine ⟨by decide, by decide, ?_⟩
  intro x hx
  fin_cases x
  · exact ⟨1, by simp, by decide, fun _ => trivial⟩
  · exact ⟨2, by simp, by decide, fun _ => trivial⟩

/-- **Adversarial Locality-Break Theorem (`#178` item 2):**
Even when `V` is `NativeLocal` (and `NativeTotal`), an unmasked untrusted `proposer` can break
`Local (guidedProblem V proposer)` by inspecting facts outside `V.fp o`. -/
theorem unmasked_proposer_breaks_locality :
    NativeLocal advVerifier ∧ NativeTotal advVerifier ∧
      ¬ Local (guidedProblem advVerifier advProposer) := by
  refine ⟨advVerifier_local, advVerifier_total, ?_⟩
  intro hloc
  have hnotMem : (() : Unit) ∉ (guidedProblem advVerifier advProposer).fp 0 := by
    simp [guidedProblem, advVerifier]
  have href0 : IsRefuse ((guidedProblem advVerifier advProposer).attempt ∅ 0) := by
    change IsRefuse (guidedAttempt advVerifier advProposer ∅ 0)
    unfold guidedAttempt advProposer
    simp [advVerifier, IsRefuse]
  have href1 := hloc ∅ 0 () hnotMem href0
  change IsRefuse (guidedAttempt advVerifier advProposer (insert () ∅) 0) at href1
  unfold guidedAttempt at href1
  have hprop : advProposer (insert () ∅) 0 = some [1, 2] := by
    simp [advProposer]
  rw [hprop] at href1
  simp only [advSplit_admissible, ↓reduceDIte, IsRefuse] at href1

/-! ### Masked-Oracle A15 Firewall (`proposer (K ∩ V.fp o) o`) -/

/-- Footprint-masked external proposer: hides all facts outside `V.fp o` from the untrusted oracle. -/
def maskedProposer {O : Type u} {F : Type v} {X : Type w} [DecidableEq F] [Fintype F]
    (V : NativeVerifier O F X) (proposer : ExternalProposer O F) : ExternalProposer O F :=
  fun K o => proposer (K ∩ V.fp o) o

/-- Masked A15 firewall attempt. -/
noncomputable def maskedGuidedAttempt {O : Type u} {F : Type v} {X : Type w}
    [DecidableEq F] [Fintype F]
    (V : NativeVerifier O F X) (proposer : ExternalProposer O F)
    (K : Finset F) (o : O) :
    LOutcome V.region V.size V.R V.Claim V.Fails K o :=
  guidedAttempt V (maskedProposer V proposer) K o

/-- Masked A15 firewall `LProblem`. -/
noncomputable def maskedGuidedProblem {O : Type u} {F : Type v} {X : Type w}
    [DecidableEq F] [Fintype F]
    (V : NativeVerifier O F X) (proposer : ExternalProposer O F) :
    LProblem O F X :=
  guidedProblem V (maskedProposer V proposer)

theorem insert_inter_eq_of_notMem {F : Type v} [DecidableEq F]
    {K S : Finset F} {f : F} (hf : f ∉ S) :
    (insert f K) ∩ S = K ∩ S := by
  ext x
  simp only [Finset.mem_inter, Finset.mem_insert]
  constructor
  · rintro ⟨rfl | hxK, hxS⟩
    · exact absurd hxS hf
    · exact ⟨hxK, hxS⟩
  · rintro ⟨hxK, hxS⟩
    exact ⟨Or.inr hxK, hxS⟩

/-- **Unconditional Locality Preservation of the Masked A15 Firewall:**
For EVERY untrusted or adversarial `proposer`, masking queries to `K ∩ V.fp o` guarantees
`Local (maskedGuidedProblem V proposer)` unconditionally from `NativeLocal V`. -/
theorem maskedGuidedProblem_local {O : Type u} {F : Type v} {X : Type w}
    [DecidableEq F] [Fintype F]
    (V : NativeVerifier O F X) (proposer : ExternalProposer O F)
    (hloc : NativeLocal V) :
    Local (maskedGuidedProblem V proposer) := by
  intro K o f hf href
  change IsRefuse (guidedAttempt V (maskedProposer V proposer) K o) at href
  change IsRefuse (guidedAttempt V (maskedProposer V proposer) (insert f K) o)
  have hfp : f ∉ V.fp o := hf
  have hmask : maskedProposer V proposer (insert f K) o = maskedProposer V proposer K o := by
    unfold maskedProposer
    rw [insert_inter_eq_of_notMem hfp]
  unfold guidedAttempt at href ⊢
  rw [hmask]
  cases hp : maskedProposer V proposer K o with
  | none =>
      rw [hp] at href
      exact hloc K o f hfp href
  | some ch =>
      rw [hp] at href
      by_cases hadm : AdmissibleSplit V.region V.size V.Claim o ch
      · simp only [hadm, ↓reduceDIte, IsRefuse] at href
      · simp only [hadm, ↓reduceDIte] at href ⊢
        exact hloc K o f hfp href

/-- **Unconditional Totality Preservation of the Masked A15 Firewall:**
Since `.split` never exhausts, `NativeTotal V` unconditionally guarantees totality of
`maskedGuidedAttempt V proposer` for EVERY untrusted `proposer`. -/
theorem maskedGuidedAttempt_total {O : Type u} {F : Type v} {X : Type w}
    [DecidableEq F] [Fintype F]
    (V : NativeVerifier O F X) (proposer : ExternalProposer O F)
    (htot : NativeTotal V) :
    ∀ K o, ¬ IsExhaust (maskedGuidedAttempt V proposer K o) := by
  intro K o
  unfold maskedGuidedAttempt guidedAttempt
  cases maskedProposer V proposer K o with
  | none =>
      exact htot K o
  | some ch =>
      by_cases hadm : AdmissibleSplit V.region V.size V.Claim o ch
      · simp only [hadm, ↓reduceDIte, IsExhaust]
        exact id
      · simp only [hadm, ↓reduceDIte]
        exact htot K o

/-- **Unconditional Masked-Oracle Typed Closure:**
Requires ONLY `NativeLocal V` and `NativeTotal V` — zero assumptions on the untrusted `proposer`. -/
theorem masked_guided_typed_closure {O : Type u} {F : Type v} {X : Type w}
    [DecidableEq F] [Fintype F]
    (V : NativeVerifier O F X) (proposer : ExternalProposer O F)
    (hloc : NativeLocal V) (htot : NativeTotal V)
    (K : Finset F) (q : List O) :
    ∀ o ∈ q, ∀ x ∈ V.region o,
      (∃ e ∈ (lrun (maskedGuidedProblem V proposer) K q []).2.1,
          x ∈ V.region e.1 ∧ (V.Claim e.1 x → V.Claim o x) ∧
          ∃ l hc, e.2 = LResult.discharged l hc) ∨
      (∃ e ∈ (lrun (maskedGuidedProblem V proposer) K q []).2.1,
          x ∈ V.region e.1 ∧ ∃ y hy hn, e.2 = LResult.refuted y hy hn) ∨
      (∃ o' ∈ (lrun (maskedGuidedProblem V proposer) K q []).2.2.1,
          x ∈ V.region o' ∧
          IsRefuse (maskedGuidedAttempt V proposer
            (lrun (maskedGuidedProblem V proposer) K q []).1 o') ∧
          (∃ cs, cs.Nonempty ∧ V.Fails cs o' (lrun (maskedGuidedProblem V proposer) K q []).1) ∧
          ¬ V.cert (lrun (maskedGuidedProblem V proposer) K q []).1 o') :=
  typed_closure (maskedGuidedProblem V proposer)
    (maskedGuidedProblem_local V proposer hloc)
    (maskedGuidedAttempt_total V proposer htot) K q

/-- **Genuine `lrun`-Backed Discharge Soundness (fixes `#178` tautology):**
When `lrun (maskedGuidedProblem V proposer) K q []` completes with empty pending refusals and
every emitted terminal is `.discharged`, EVERY atom `x ∈ V.region o` of EVERY queued obligation
`o ∈ q` genuinely satisfies `V.Claim o x` — unconditionally for ANY untrusted `proposer`. -/
theorem masked_lrun_all_discharged_sound {O : Type u} {F : Type v} {X : Type w}
    [DecidableEq F] [Fintype F]
    (V : NativeVerifier O F X) (proposer : ExternalProposer O F)
    (K : Finset F) (q : List O)
    (hpend : (lrun (maskedGuidedProblem V proposer) K q []).2.2.1 = [])
    (hdis : ∀ e ∈ (lrun (maskedGuidedProblem V proposer) K q []).2.1,
      ∃ l hc, e.2 = LResult.discharged l hc) :
    ∀ o ∈ q, ∀ x ∈ V.region o, V.Claim o x := by
  intro o ho x hx
  rcases lrun_covers (maskedGuidedProblem V proposer) K q [] o (Or.inl ho) x hx with
    ⟨e, he, hxe, hcl⟩ | ⟨o', ho', _, _⟩
  · rcases hdis e he with ⟨l, hc, hEq⟩
    exact hcl (hc x hxe)
  · rw [hpend] at ho'
    simp at ho'

/-- **Refutation Permanence for Any Refuted `LResult` Terminal:**
Any refuted terminal `LResult.refuted y hy hn` permanently blocks every certificate `V.cert K' o`
under ANY future knowledge state `K'` (clean statement with zero unused arguments). -/
theorem lresult_refuted_permanent {O : Type u} {F : Type v} {X : Type w}
    [DecidableEq F] [Fintype F]
    (V : NativeVerifier O F X)
    {e : Σ o : O, LResult V.region V.Claim o}
    (href : ∃ y hy hn, e.2 = LResult.refuted y hy hn) :
    (∃ y ∈ V.region e.1, ¬ V.Claim e.1 y) ∧ ∀ K' : Finset F, ¬ V.cert K' e.1 := by
  rcases href with ⟨y, hy, hn, _⟩
  exact ⟨⟨y, hy, hn⟩, fun K' hcert => hn (V.cert_sound K' e.1 hcert y hy)⟩

/-- **Genuine `lrun`-Backed Refutation-Cover Permanence:**
If `lrun (maskedGuidedProblem V proposer) K q []` finishes with empty pending refusals and every
terminal emitted for atom `x ∈ V.region o` (`o ∈ q`) is refuted, then `lrun_covers` genuinely
extracts a refuted terminal `e ∈ (lrun ...).2.1` covering `x` whose obligation `e.1` is
permanently uncertifiable under every future knowledge state `K'`. -/
theorem masked_lrun_refuted_covers_permanent {O : Type u} {F : Type v} {X : Type w}
    [DecidableEq F] [Fintype F]
    (V : NativeVerifier O F X) (proposer : ExternalProposer O F)
    (K : Finset F) (q : List O)
    (hpend : (lrun (maskedGuidedProblem V proposer) K q []).2.2.1 = [])
    (href : ∀ e ∈ (lrun (maskedGuidedProblem V proposer) K q []).2.1,
      ∃ y hy hn, e.2 = LResult.refuted y hy hn)
    {o : O} (ho : o ∈ q) {x : X} (hx : x ∈ V.region o) :
    ∃ e ∈ (lrun (maskedGuidedProblem V proposer) K q []).2.1,
      x ∈ V.region e.1 ∧
      (∃ y ∈ V.region e.1, ¬ V.Claim e.1 y) ∧
      ∀ K' : Finset F, ¬ V.cert K' e.1 := by
  rcases lrun_covers (maskedGuidedProblem V proposer) K q [] o (Or.inl ho) x hx with
    ⟨e, he, hxe, _⟩ | ⟨o', ho', _, _⟩
  · rcases lresult_refuted_permanent V (href e he) with ⟨hwit, hperm⟩
    exact ⟨e, he, hxe, hwit, hperm⟩
  · rw [hpend] at ho'
    simp at ho'

/-- **Genuine `lrun`-Backed Final-Pending Honesty:**
Under `NativeLocal V`, every obligation `o'` returned in the final pending list of
`lrun (maskedGuidedProblem V proposer) K q []` is a current refusal carrying a nonempty blame set,
a valid `V.Fails` witness, and `¬ V.cert K_final o'`. -/
theorem masked_lrun_pending_current_honest {O : Type u} {F : Type v} {X : Type w}
    [DecidableEq F] [Fintype F]
    (V : NativeVerifier O F X) (proposer : ExternalProposer O F)
    (hloc : NativeLocal V) (K : Finset F) (q : List O) :
    let res := lrun (maskedGuidedProblem V proposer) K q []
    ∀ o' ∈ res.2.2.1,
      IsRefuse (maskedGuidedAttempt V proposer res.1 o') ∧
        (∃ cs, cs.Nonempty ∧ V.Fails cs o' res.1) ∧
        ¬ V.cert res.1 o' := by
  intro res o' ho'
  have href : IsRefuse ((maskedGuidedProblem V proposer).attempt res.1 o') :=
    lrun_closed (maskedGuidedProblem V proposer)
      (maskedGuidedProblem_local V proposer hloc) K q [] (fun _ h => by simp at h) o' ho'
  rcases isRefuse_witness _ href with ⟨cs, hne, hfail⟩
  exact ⟨href, ⟨cs, hne, hfail⟩, V.honest cs o' res.1 hfail⟩

end MaskedHypothesisFirewall

/-! ## Section 2: Discrete Ordered-Group Crystallization (`MechanicsInhabitant` `#178` item 1) -/

section DiscreteOrderedCrystallization

open VerificationKernel.Mechanics.Core
open VerificationKernel.Mechanics.Core.DeterministicSystem
open AtlasWhitebox.Descent.MechanicsInhabitant

section GeneralOrderedReadout

variable {V R : Type} [AddCommGroup V] [AddCommGroup R] [LinearOrder R] [IsOrderedAddMonoid R]

/-- Additive residual-stream deterministic system for ANY additive readout `readout : V →+ R` into
ANY linearly ordered additive commutative group `R` (no surjectivity, no divisibility by `2`). -/
def orderedExactReadSystem (readout : V →+ R) :
    DeterministicSystem (residualDoctrine V) (allWritesRoster V) (signObservation V) where
  State := fun _ => V
  observe := fun _ x => decide (0 < readout x)
  evaluate := fun {_} a x =>
    let δ : V := a.1
    OutcomeDoctrine.Outcome.live () () (x + δ)

/-- Realized range-quotient system with carrier `Set.range readout` (always closed under
`s ↦ s + readout δ` without requiring surjectivity of `readout`). -/
def orderedRangeSystem (readout : V →+ R) :
    DeterministicSystem (residualDoctrine V) (allWritesRoster V) (signObservation V) where
  State := fun _ => Set.range readout
  observe := fun _ s => decide (0 < s.1)
  evaluate := fun {_} a s =>
    let δ : V := a.1
    OutcomeDoctrine.Outcome.live () ()
      ⟨s.1 + readout δ, by
        rcases s.2 with ⟨x, hx⟩
        exact ⟨x + δ, by rw [map_add, hx]⟩⟩

/-- Canonical system morphism projecting each state `x : V` onto `⟨readout x, ⟨x, rfl⟩⟩`. -/
def orderedRangeProjection (readout : V →+ R) :
    Hom (orderedExactReadSystem readout) (orderedRangeSystem readout) where
  toState := fun _ x => ⟨readout x, ⟨x, rfl⟩⟩
  observe_naturality := fun _ _ => rfl
  evaluate_naturality := by
    intro c a x
    let x' : V := x
    let δ : V := a.1
    change OutcomeDoctrine.Outcome.live (D := residualDoctrine V)
        (X := (orderedRangeSystem readout).State) (a := a.1) () ()
        ⟨readout (x' + δ), ⟨x' + δ, rfl⟩⟩ =
      OutcomeDoctrine.Outcome.live (D := residualDoctrine V)
        (X := (orderedRangeSystem readout).State) (a := a.1) () ()
        ⟨readout x' + readout δ, _⟩
    congr 1
    apply Subtype.ext
    exact map_add readout x' δ

/-- `orderedRangeProjection readout` is ALWAYS an `EffectiveQuotientMap` (zero `hsurj` needed). -/
noncomputable def orderedRangeEffectiveQuotient (readout : V →+ R) :
    EffectiveQuotientMap (orderedExactReadSystem readout).State (orderedRangeSystem readout).State
      (orderedRangeProjection readout).toState where
  surjective := fun _ s => by
    rcases s.2 with ⟨x, hx⟩
    exact ⟨x, Subtype.ext hx⟩
  descend := fun _ f _ c s => f c (Classical.choose s.2)
  descend_comp := by
    intro P f h c x
    apply h c
    apply Subtype.ext
    exact Classical.choose_spec (⟨x, rfl⟩ : readout x ∈ Set.range readout)

/-- Realized quotient of `orderedExactReadSystem readout` onto `Set.range readout`. -/
noncomputable def orderedRangeQuotient (readout : V →+ R) :
    DeterministicRealizedQuotient (orderedExactReadSystem readout) where
  target := orderedRangeSystem readout
  projection := orderedRangeProjection readout
  effective := orderedRangeEffectiveQuotient readout

/-- **General Ordered-Group Future-Equivalence Theorem (`#178` `δ := -x` construction):**
For ANY additive readout `readout : V →+ R` into ANY linearly ordered additive group `R`
(with ZERO surjectivity and ZERO division-by-2 assumption), two states `x, y : V` are
`FutureEquivalent` **if and only if** `readout x = readout y`. -/
theorem orderedExactRead_futureEquivalent_iff_readout_eq (readout : V →+ R) (x y : V) :
    FutureEquivalent (orderedExactReadSystem readout) () x y ↔ readout x = readout y := by
  constructor
  · intro hfe
    by_contra hne
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · -- Test additive write `δ := -x` (exists in every `AddCommGroup V`).
      have h1 := (hfe 1).2 ⟨-x, trivial⟩
      cases h1 with
      | live _ _ hrel =>
          have hobs := hrel ()
          simp only [orderedExactReadSystem, map_add, map_neg, add_neg_cancel] at hobs
          have hpos : (0 : R) < readout y + -readout x := by
            rw [← sub_eq_add_neg]
            exact sub_pos.mpr hlt
          simp [hpos] at hobs
    · -- Symmetrically test `δ := -y`.
      have h1 := (hfe 1).2 ⟨-y, trivial⟩
      cases h1 with
      | live _ _ hrel =>
          have hobs := hrel ()
          simp only [orderedExactReadSystem, map_add, map_neg, add_neg_cancel] at hobs
          have hpos : (0 : R) < readout x + -readout y := by
            rw [← sub_eq_add_neg]
            exact sub_pos.mpr hgt
          simp [hpos] at hobs
  · intro heq
    exact realizedQuotient_kernel_le_future (orderedRangeQuotient readout) () x y (Subtype.ext heq)

omit [IsOrderedAddMonoid R] in
/-- Instantiation of `crystal_terminal_effective_quotient` on `orderedRangeQuotient readout`
without requiring surjectivity of `readout`. -/
theorem orderedExactRead_crystal_terminal (readout : V →+ R) :
    ∃ h : Hom (orderedRangeSystem readout) (crystalSystem (orderedExactReadSystem readout)),
      Hom.comp h (orderedRangeProjection readout) =
          crystalProjection (orderedExactReadSystem readout) ∧
      ∀ h' : Hom (orderedRangeSystem readout) (crystalSystem (orderedExactReadSystem readout)),
        Hom.comp h' (orderedRangeProjection readout) =
            crystalProjection (orderedExactReadSystem readout) →
          h' = h :=
  crystal_terminal_effective_quotient (orderedRangeQuotient readout)

/-- **Exact Crystallized State Space Equivalence (`CrystalState ≃ Set.range readout`):**
Valid for EVERY additive readout into EVERY linearly ordered additive commutative group `R`. -/
noncomputable def orderedExactRead_crystal_equiv_range (readout : V →+ R) :
    CrystalState (orderedExactReadSystem readout) () ≃ Set.range readout where
  toFun := Quotient.lift (fun x => ⟨readout x, ⟨x, rfl⟩⟩) (fun x y hfe =>
    Subtype.ext ((orderedExactRead_futureEquivalent_iff_readout_eq readout x y).mp hfe))
  invFun := fun s => crystalQuotient (orderedExactReadSystem readout) () (Classical.choose s.2)
  left_inv q := Quotient.inductionOn q fun x => by
    apply (crystalQuotient_eq_iff (orderedExactReadSystem readout) () _ x).mpr
    exact (orderedExactRead_futureEquivalent_iff_readout_eq readout _ x).mpr
      (Classical.choose_spec (⟨x, rfl⟩ : readout x ∈ Set.range readout))
  right_inv s := Subtype.ext (Classical.choose_spec s.2)

/-- When `readout` is surjective onto `R`, `CrystalState (orderedExactReadSystem readout) () ≃ R`. -/
noncomputable def orderedExactRead_crystal_equiv_of_surjective (readout : V →+ R)
    (hsurj : Function.Surjective readout) :
    CrystalState (orderedExactReadSystem readout) () ≃ R :=
  (orderedExactRead_crystal_equiv_range readout).trans
    { toFun := Subtype.val
      invFun := fun r => ⟨r, hsurj r⟩
      left_inv := fun _ => rfl
      right_inv := fun _ => rfl }

end GeneralOrderedReadout

/-! ### Concrete Discrete Instantiations: `ℤ` Lattices & IEEE-754 `FloatFormat.ticks` -/

section DiscreteLatticeInstantiations

open scoped BigOperators

/-- Integer dot-product readout `x ↦ ∑ i, u i * x i` on `Fin d → ℤ`. -/
def intDotReadout {d : ℕ} (u : Fin d → ℤ) : (Fin d → ℤ) →+ ℤ where
  toFun x := ∑ i : Fin d, u i * x i
  map_zero' := by simp
  map_add' x y := by
    simp_rw [Pi.add_apply, mul_add]
    exact Finset.sum_add_distrib

/-- Future equivalence on an integer residual lattice holds iff integer dot products match
(even when `intDotReadout u` is NOT surjective onto `ℤ`, e.g. `gcd(u_i) > 1`). -/
theorem intDotReadout_futureEquivalent_iff {d : ℕ} (u : Fin d → ℤ) (x y : Fin d → ℤ) :
    FutureEquivalent (orderedExactReadSystem (intDotReadout u)) () x y ↔
      ∑ i : Fin d, u i * x i = ∑ i : Fin d, u i * y i :=
  orderedExactRead_futureEquivalent_iff_readout_eq (intDotReadout u) x y

/-- Canonical crystallization of an integer lattice readout onto its realized integer subgroup. -/
noncomputable def intDotReadout_crystal_equiv_range {d : ℕ} (u : Fin d → ℤ) :
    CrystalState (orderedExactReadSystem (intDotReadout u)) () ≃ Set.range (intDotReadout u) :=
  orderedExactRead_crystal_equiv_range (intDotReadout u)

/-- Exact IEEE-754 float tick linear readout: for any `FloatFormat` (such as `bf16` or `fp32`)
and stored weight words `words : Fin d → ℕ`, reads tick-valued streams via `F.ticks (words i)`. -/
def floatTickReadout (F : VerificationKernel.Kernel.FloatFormat) {d : ℕ} (words : Fin d → ℕ) :
    (Fin d → ℤ) →+ ℤ :=
  intDotReadout (fun i => F.ticks (words i))

theorem floatTickReadout_futureEquivalent_iff (F : VerificationKernel.Kernel.FloatFormat) {d : ℕ}
    (words : Fin d → ℕ) (x y : Fin d → ℤ) :
    FutureEquivalent (orderedExactReadSystem (floatTickReadout F words)) () x y ↔
      ∑ i : Fin d, F.ticks (words i) * x i = ∑ i : Fin d, F.ticks (words i) * y i :=
  intDotReadout_futureEquivalent_iff (fun i => F.ticks (words i)) x y

noncomputable def floatTickReadout_crystal_equiv_range (F : VerificationKernel.Kernel.FloatFormat) {d : ℕ}
    (words : Fin d → ℕ) :
    CrystalState (orderedExactReadSystem (floatTickReadout F words)) () ≃
      Set.range (floatTickReadout F words) :=
  orderedExactRead_crystal_equiv_range (floatTickReadout F words)

/-- **Coarse IEEE-754 Grid Divisibility (`FloatFormat.word_grid_of_large` Bridge):**
Whenever every stored weight word has magnitude at least `2^(g + F.mantissaBits)`, EVERY realized
crystallized readout value in `Set.range (floatTickReadout F words)` is divisible by `2^g : ℤ`
(demonstrating a non-surjective discrete quantized lattice for `g ≥ 1` where `orderedExactRead`
crystallizes cleanly without surjectivity). -/
theorem floatTickReadout_dvd_of_large (F : VerificationKernel.Kernel.FloatFormat) {d g : ℕ}
    (words : Fin d → ℕ)
    (hlarge : ∀ i : Fin d, 2 ^ (g + F.mantissaBits) ≤ F.magnitude (words i))
    (s : Set.range (floatTickReadout F words)) :
    ((2 ^ g : ℕ) : ℤ) ∣ s.1 := by
  rcases s.2 with ⟨x, hx⟩
  rw [← hx]
  change ((2 ^ g : ℕ) : ℤ) ∣ ∑ i : Fin d, F.ticks (words i) * x i
  apply Finset.dvd_sum
  intro i _
  have hmag : 2 ^ g ∣ F.magnitude (words i) := F.word_grid_of_large (hlarge i)
  have hticks : ((2 ^ g : ℕ) : ℤ) ∣ F.ticks (words i) :=
    Int.ofNat_dvd_left.mpr (by simpa only [VerificationKernel.Kernel.FloatFormat.natAbs_ticks] using hmag)
  exact dvd_mul_of_dvd_left hticks (x i)

end DiscreteLatticeInstantiations

end DiscreteOrderedCrystallization

/-! ## Section 3: `MibAlgebra` Boundary Equality & Position-Dependent Chains (`#178` item 5) -/

section MibHardening

open scoped BigOperators
open AtlasWhitebox.Crystallization.MibAlgebra

/-- **Dual Above-Seam Identity:** wherever `f ≥ 1`, `CPR - CMD = gridWidth x` identically. -/
theorem cpr_sub_cmd_eq_width_of_ge_one {n : ℕ} (x f : Fin (n + 1) → ℝ)
    (hge : ∀ j : Fin (n + 1), 1 ≤ f j) :
    cpr x f - cmd x f = gridWidth x := by
  unfold cpr cmd trapezoidIntegral
  rw [← Finset.sum_sub_distrib]
  have hterm : ∀ i : Fin n,
      (x i.succ - x i.castSucc) * ((f i.castSucc + f i.succ) / 2) -
        (x i.succ - x i.castSucc) * ((|1 - f i.castSucc| + |1 - f i.succ|) / 2) =
      x i.succ - x i.castSucc := by
    intro i
    have h0 : |1 - f i.castSucc| = f i.castSucc - 1 := by
      rw [abs_of_nonpos (by linarith [hge i.castSucc])]
      ring
    have h1 : |1 - f i.succ| = f i.succ - 1 := by
      rw [abs_of_nonpos (by linarith [hge i.succ])]
      ring
    rw [h0, h1]
    ring
  simp_rw [hterm]
  exact sum_grid_steps x

/-- **Exact Boundary Equality Characterization for `CMD ≥ |CPR - W|` (`#178` item 5):**
On ANY monotone grid `x : Fin (n + 1) → ℝ`, equality `cmd x f = |cpr x f - gridWidth x|` holds
**if and only if** `f` stays on one side of `1` across EVERY positive-width interval
(`(∀ i, x i.castSucc < x i.succ → f i.castSucc ≤ 1 ∧ f i.succ ≤ 1)` OR
`(∀ i, x i.castSucc < x i.succ → 1 ≤ f i.castSucc ∧ 1 ≤ f i.succ)`). -/
theorem cmd_eq_abs_cpr_sub_width_iff {n : ℕ} (x f : Fin (n + 1) → ℝ)
    (hmono : ∀ i : Fin n, x i.castSucc ≤ x i.succ) :
    cmd x f = |cpr x f - gridWidth x| ↔
      (∀ i : Fin n, x i.castSucc < x i.succ → f i.castSucc ≤ 1 ∧ f i.succ ≤ 1) ∨
      (∀ i : Fin n, x i.castSucc < x i.succ → 1 ≤ f i.castSucc ∧ 1 ≤ f i.succ) := by
  have hcmd_nonneg : 0 ≤ cmd x f := by
    unfold cmd trapezoidIntegral
    apply Finset.sum_nonneg
    intro i _
    exact mul_nonneg (sub_nonneg.mpr (hmono i))
      (div_nonneg (add_nonneg (abs_nonneg _) (abs_nonneg _)) (by norm_num))
  have hdiff : gridWidth x - cpr x f =
      ∑ i : Fin n, (x i.succ - x i.castSucc) * (((1 - f i.castSucc) + (1 - f i.succ)) / 2) := by
    rw [← sum_grid_steps x]
    unfold cpr trapezoidIntegral
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => by ring
  have hsub_eq : cmd x f - (gridWidth x - cpr x f) =
      ∑ i : Fin n, ((x i.succ - x i.castSucc) / 2) *
        ((|1 - f i.castSucc| - (1 - f i.castSucc)) + (|1 - f i.succ| - (1 - f i.succ))) := by
    rw [hdiff]
    unfold cmd trapezoidIntegral
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => by ring
  have hadd_eq : cmd x f + (gridWidth x - cpr x f) =
      ∑ i : Fin n, ((x i.succ - x i.castSucc) / 2) *
        ((|1 - f i.castSucc| + (1 - f i.castSucc)) + (|1 - f i.succ| + (1 - f i.succ))) := by
    rw [hdiff]
    unfold cmd trapezoidIntegral
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => by ring
  have hle_iff : cmd x f = gridWidth x - cpr x f ↔
      ∀ i : Fin n, x i.castSucc < x i.succ → f i.castSucc ≤ 1 ∧ f i.succ ≤ 1 := by
    have hnn : ∀ i ∈ (Finset.univ : Finset (Fin n)),
        0 ≤ ((x i.succ - x i.castSucc) / 2) *
          ((|1 - f i.castSucc| - (1 - f i.castSucc)) + (|1 - f i.succ| - (1 - f i.succ))) := by
      intro i _
      exact mul_nonneg (div_nonneg (sub_nonneg.mpr (hmono i)) (by norm_num))
        (add_nonneg (sub_nonneg.mpr (le_abs_self _)) (sub_nonneg.mpr (le_abs_self _)))
    rw [← sub_eq_zero, hsub_eq, Finset.sum_eq_zero_iff_of_nonneg hnn]
    constructor
    · intro hall i hlt
      have hi := hall i (Finset.mem_univ i)
      have hdx : 0 < (x i.succ - x i.castSucc) / 2 := by linarith
      have hsum0 : (|1 - f i.castSucc| - (1 - f i.castSucc)) +
          (|1 - f i.succ| - (1 - f i.succ)) = 0 :=
        (mul_eq_zero.mp hi).resolve_left (ne_of_gt hdx)
      have ha : 0 ≤ |1 - f i.castSucc| - (1 - f i.castSucc) := sub_nonneg.mpr (le_abs_self _)
      have hb : 0 ≤ |1 - f i.succ| - (1 - f i.succ) := sub_nonneg.mpr (le_abs_self _)
      have ha0 : |1 - f i.castSucc| = 1 - f i.castSucc := by linarith
      have hb0 : |1 - f i.succ| = 1 - f i.succ := by linarith
      exact ⟨by linarith [abs_nonneg (1 - f i.castSucc)],
        by linarith [abs_nonneg (1 - f i.succ)]⟩
    · intro hall i _
      rcases eq_or_lt_of_le (hmono i) with heq | hlt
      · rw [heq, sub_self, zero_div, zero_mul]
      · rcases hall i hlt with ⟨h1, h2⟩
        rw [abs_of_nonneg (sub_nonneg.mpr h1), abs_of_nonneg (sub_nonneg.mpr h2)]
        ring
  have hge_iff : cmd x f = -(gridWidth x - cpr x f) ↔
      ∀ i : Fin n, x i.castSucc < x i.succ → 1 ≤ f i.castSucc ∧ 1 ≤ f i.succ := by
    have hnn : ∀ i ∈ (Finset.univ : Finset (Fin n)),
        0 ≤ ((x i.succ - x i.castSucc) / 2) *
          ((|1 - f i.castSucc| + (1 - f i.castSucc)) + (|1 - f i.succ| + (1 - f i.succ))) := by
      intro i _
      have ha : 0 ≤ |1 - f i.castSucc| + (1 - f i.castSucc) := by linarith [neg_le_abs (1 - f i.castSucc)]
      have hb : 0 ≤ |1 - f i.succ| + (1 - f i.succ) := by linarith [neg_le_abs (1 - f i.succ)]
      exact mul_nonneg (div_nonneg (sub_nonneg.mpr (hmono i)) (by norm_num)) (add_nonneg ha hb)
    have hrew : cmd x f = -(gridWidth x - cpr x f) ↔ cmd x f + (gridWidth x - cpr x f) = 0 := by
      constructor <;> intro h <;> linarith
    rw [hrew, hadd_eq, Finset.sum_eq_zero_iff_of_nonneg hnn]
    constructor
    · intro hall i hlt
      have hi := hall i (Finset.mem_univ i)
      have hdx : 0 < (x i.succ - x i.castSucc) / 2 := by linarith
      have hsum0 : (|1 - f i.castSucc| + (1 - f i.castSucc)) +
          (|1 - f i.succ| + (1 - f i.succ)) = 0 :=
        (mul_eq_zero.mp hi).resolve_left (ne_of_gt hdx)
      have ha : 0 ≤ |1 - f i.castSucc| + (1 - f i.castSucc) := by linarith [neg_le_abs (1 - f i.castSucc)]
      have hb : 0 ≤ |1 - f i.succ| + (1 - f i.succ) := by linarith [neg_le_abs (1 - f i.succ)]
      have ha0 : |1 - f i.castSucc| = -(1 - f i.castSucc) := by linarith
      have hb0 : |1 - f i.succ| = -(1 - f i.succ) := by linarith
      exact ⟨by linarith [abs_nonneg (1 - f i.castSucc)],
        by linarith [abs_nonneg (1 - f i.succ)]⟩
    · intro hall i _
      rcases eq_or_lt_of_le (hmono i) with heq | hlt
      · rw [heq, sub_self, zero_div, zero_mul]
      · rcases hall i hlt with ⟨h1, h2⟩
        rw [abs_of_nonpos (by linarith), abs_of_nonpos (by linarith)]
        ring
  have habs_iff : cmd x f = |cpr x f - gridWidth x| ↔
      cmd x f = gridWidth x - cpr x f ∨ cmd x f = -(gridWidth x - cpr x f) := by
    rw [abs_sub_comm]
    rcases le_total 0 (gridWidth x - cpr x f) with hpos | hneg
    · rw [abs_of_nonneg hpos]
      constructor
      · exact Or.inl
      · rintro (h | h)
        · exact h
        · linarith
    · rw [abs_of_nonpos hneg]
      constructor
      · exact Or.inr
      · rintro (h | h)
        · linarith
        · exact h
  rw [habs_iff, hle_iff, hge_iff]

/-- **Strictly-Increasing Grid Corollary:**
On any strictly increasing grid with `n ≥ 1`, `CMD = |CPR - W|` holds **if and only if**
`f` is globally `≤ 1` or globally `≥ 1` across all grid nodes. -/
theorem cmd_eq_abs_cpr_sub_width_strictMono_iff {n : ℕ} (hn : 0 < n)
    (x f : Fin (n + 1) → ℝ) (hstrict : ∀ i : Fin n, x i.castSucc < x i.succ) :
    cmd x f = |cpr x f - gridWidth x| ↔
      (∀ j : Fin (n + 1), f j ≤ 1) ∨ (∀ j : Fin (n + 1), 1 ≤ f j) := by
  rw [cmd_eq_abs_cpr_sub_width_iff x f (fun i => le_of_lt (hstrict i))]
  have hcover : ∀ P : Fin (n + 1) → Prop,
      (∀ i : Fin n, x i.castSucc < x i.succ → P i.castSucc ∧ P i.succ) ↔ ∀ j : Fin (n + 1), P j := by
    intro P
    constructor
    · intro h j
      by_cases hj : j.val < n
      · exact (h ⟨j.val, hj⟩ (hstrict ⟨j.val, hj⟩)).1
      · have hjlast : j = (⟨n - 1, by omega⟩ : Fin n).succ := by
          apply Fin.ext
          change j.val = (n - 1) + 1
          omega
        rw [hjlast]
        exact (h ⟨n - 1, by omega⟩ (hstrict ⟨n - 1, by omega⟩)).2
    · intro h i _
      exact ⟨h i.castSucc, h i.succ⟩
  rw [hcover (fun j => f j ≤ 1), hcover (fun j => 1 ≤ f j)]

/-- Clean per-source content split without unused `[Fintype ι] [DecidableEq ι]` constraints
(`#178` item 5). -/
theorem content_eq_restoration_add_mixed_general {ι V : Type*} [AddCommGroup V]
    (proj : V →+ ℝ) (σ₀ : ℝ) (w_clean w_cor w_live : ι → V) (s : ι) :
    proj (w_live s - w_cor s) / σ₀ =
      proj (w_clean s - w_cor s) / σ₀ + proj (w_live s - w_clean s) / σ₀ := by
  rw [← add_div, ← map_add]
  congr 2
  abel

/-- Apply a list of **position-dependent** layer transforms `f : Pos → α → α` independently at
each token position (generalizing `MibAlgebra.evalPositionwiseChain` to cover positional encodings
and RoPE). -/
def evalPosDepChain {Pos α : Type*} : List (Pos → α → α) → (Pos → α) → (Pos → α)
  | [], x => x
  | f :: fs, x => evalPosDepChain fs (fun p => f p (x p))

/-- **Generalized `I8` Position-Dependent Chain Validity Law:**
When clean and corrupted streams agree at read position `rp`, ANY composition of position-dependent
maps (with zero cross-position attention hops) produces identical states at `rp`. -/
theorem posDepChain_invariant {Pos α : Type*} :
    ∀ (fs : List (Pos → α → α)) (x y : Pos → α) (rp : Pos),
      x rp = y rp → evalPosDepChain fs x rp = evalPosDepChain fs y rp
  | [], _, _, _, h => h
  | f :: fs, x, y, rp, h =>
      posDepChain_invariant fs (fun p => f p (x p)) (fun p => f p (y p)) rp (congrArg (f rp) h)

theorem posDepChain_margin_zero {Pos α : Type*} (readout : α → ℝ)
    (fs : List (Pos → α → α)) (x y : Pos → α) (rp : Pos) (h : x rp = y rp) :
    readout (evalPosDepChain fs x rp) - readout (evalPosDepChain fs y rp) = 0 := by
  rw [posDepChain_invariant fs x y rp h, sub_self]

/-- On position-uniform layers, `evalPosDepChain` recovers `MibAlgebra.evalPositionwiseChain`
identically. -/
theorem evalPosDepChain_const_eq {Pos α : Type*} :
    ∀ (fs : List (α → α)) (x : Pos → α),
      evalPosDepChain (fs.map fun f _ => f) x = evalPositionwiseChain fs x
  | [], _ => rfl
  | f :: fs, x => evalPosDepChain_const_eq fs (fun p => f (x p))

end MibHardening

end AtlasWhitebox.DecisionContracts.CoreHardeningExtensions
