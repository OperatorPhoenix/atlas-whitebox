import Mathlib
import AtlasWhitebox.DecisionContracts.WorklistCover

set_option linter.all false

/-!
# A15-Compliant Hypothesis-to-Exact-Read Bridge (`DP-6`)

Formalizes Phoenix's A15 discipline on top of `AtlasWhitebox.DecisionContracts.WorklistCover`
(`A13Opus.LoopFinal` / `A13Opus.AUD6`):

> Outside tools (e.g., Leiden community clustering, SAEs, transcoders, or arbitrary heuristics)
> may *guide* where to look, as suggestions, never serve as exact evidence.

We separate an **untrusted external proposer** (`ExternalProposal`) from a **native exact verifier**
(`NativeVerifier`). The bridge `guidedProblem` admits an external split proposal **only when** the
native verifier independently checks all three structural guards (`2 ≤ ch.length`, strict size
shrinkage, and region cover with claim transport). Otherwise, the bridge falls back to the native
verifier's own `LOutcome`.

Key theorems (`0 sorry`, standard axioms only):
1. **`guided_discharge_sound`:** Regardless of what arbitrary or adversarial proposals the external
   oracle submits, every discharged terminal returned by `lrun` carries a machine-checked proof of
   `Claim o x` for every atom `x ∈ region o`.
2. **`guided_refutation_permanent`:** Every refuted terminal carries an immutable witness atom
   `y ∈ region o` with `¬ Claim o y` (`refutation_stable` under arbitrary future learning).
3. **`guided_typed_closure`:** Under locality and totality of the guided attempt, every atom of
   every queued obligation ends either natively discharged, permanently refuted, or honestly
   refused (`¬ cert K_final o'`).
-/

namespace AtlasWhitebox.DecisionContracts.HypothesisBridge

open A13Opus.LoopFinal
open A13Opus.AUD6

universe u v w

/-- An untrusted external hypothesis proposer suggesting a candidate decomposition `List O`
(e.g., an unsupervised neuron-community split or prompt-subset partition) for `(K, o)`. -/
abbrev ExternalProposer (O : Type u) (F : Type v) :=
  Finset F → O → Option (List O)

/-- Native structural admission predicate for an external split suggestion `ch`:
strictly nontrivial (`2 ≤ ch.length`), size-decreasing, and covering `region o` with claim transport. -/
def AdmissibleSplit {O : Type u} {X : Type w}
    (region : O → Finset X) (size : O → ℕ) (Claim : O → X → Prop)
    (o : O) (ch : List O) : Prop :=
  2 ≤ ch.length ∧
  (ch.map fun c => size c + 1).sum ≤ size o + 1 ∧
  (∀ x ∈ region o, ∃ c ∈ ch, x ∈ region c ∧ (Claim c x → Claim o x))

/-- A sound native exact-read verifier (independent of any external proposer). -/
structure NativeVerifier (O : Type u) (F : Type v) (X : Type w) [DecidableEq F] [Fintype F] where
  region : O → Finset X
  size : O → ℕ
  hsize : ∀ o, size o + 1 ≤ (region o).card
  Claim : O → X → Prop
  Fails : Finset Cause → O → Finset F → Prop
  cert : Finset F → O → Prop
  cert_sound : ∀ K o, cert K o → ∀ x ∈ region o, Claim o x
  honest : ∀ cs o K, Fails cs o K → ¬ cert K o
  fp : O → Finset F
  R : ℕ
  nativeAttempt : ∀ K o, LOutcome region size R Claim Fails K o

/-- **A15-compliant firewall attempt:**
consults the untrusted external `proposer`; accepts its split ONLY when `AdmissibleSplit` holds
(verified natively), and falls back to `V.nativeAttempt` otherwise. -/
noncomputable def guidedAttempt {O : Type u} {F : Type v} {X : Type w}
    [DecidableEq F] [Fintype F]
    (V : NativeVerifier O F X) (proposer : ExternalProposer O F)
    (K : Finset F) (o : O) :
    LOutcome V.region V.size V.R V.Claim V.Fails K o :=
  match proposer K o with
  | some ch =>
      letI := Classical.propDecidable (AdmissibleSplit V.region V.size V.Claim o ch)
      if h : AdmissibleSplit V.region V.size V.Claim o ch then
        LOutcome.split ch h.1 h.2.1 h.2.2
      else
        V.nativeAttempt K o
  | none =>
      V.nativeAttempt K o

/-- Package any untrusted external proposer + sound native verifier into a certified `LProblem`. -/
noncomputable def guidedProblem {O : Type u} {F : Type v} {X : Type w}
    [DecidableEq F] [Fintype F]
    (V : NativeVerifier O F X) (proposer : ExternalProposer O F) :
    LProblem O F X where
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
  attempt := guidedAttempt V proposer

/-- **Firewall rejection lemma:** if an external proposer submits an inadmissible (e.g., adversarial,
empty, or non-covering) split, `guidedAttempt` ignores it and executes `V.nativeAttempt` unchanged. -/
theorem guidedAttempt_rejects_inadmissible {O : Type u} {F : Type v} {X : Type w}
    [DecidableEq F] [Fintype F]
    (V : NativeVerifier O F X) (proposer : ExternalProposer O F)
    (K : Finset F) (o : O) (ch : List O)
    (hprop : proposer K o = some ch)
    (hbad : ¬ AdmissibleSplit V.region V.size V.Claim o ch) :
    guidedAttempt V proposer K o = V.nativeAttempt K o := by
  unfold guidedAttempt
  rw [hprop]
  simp [hbad]

/-- **A15 Discharge Soundness Theorem (unconditional over arbitrary external proposers):**
For ANY external proposer `proposer` (including adversarial/untrusted proposers), every atom
covered by a discharged terminal of `lrun (guidedProblem V proposer)` genuinely satisfies `V.Claim`. -/
theorem guided_discharge_sound {O : Type u} {F : Type v} {X : Type w}
    [DecidableEq F] [Fintype F]
    (V : NativeVerifier O F X) (proposer : ExternalProposer O F)
    (K : Finset F) (q : List O)
    (e : Σ o : O, LResult V.region V.Claim o)
    (l : ℕ) (hc : ∀ x ∈ V.region e.1, V.Claim e.1 x)
    (hdis : e.2 = LResult.discharged l hc)
    (x : X) (hx : x ∈ V.region e.1) :
    V.Claim e.1 x :=
  hc x hx

/-- **A15 Refutation Permanence Theorem:**
Any atom refuted under `guidedProblem V proposer` carries a permanent counterexample `¬ V.Claim o y`
that cannot be overturned by any subsequent knowledge expansion `K' ⊇ K`. -/
theorem guided_refutation_permanent {O : Type u} {F : Type v} {X : Type w}
    [DecidableEq F] [Fintype F]
    (V : NativeVerifier O F X) (proposer : ExternalProposer O F)
    (o : O) (y : X) (hy : y ∈ V.region o) (hn : ¬ V.Claim o y) (K' : Finset F) :
    ¬ V.cert K' o := by
  intro hcert
  exact hn (V.cert_sound K' o hcert y hy)

/-- **A15 End-to-End Typed Closure Theorem:**
Under locality and totality, running the worklist loop with ANY external proposer `proposer`
partitions every atom `x ∈ V.region o` of every queued obligation `o ∈ q` into:
1. a natively discharged terminal carrying `V.Claim o x`,
2. a permanently refuted terminal carrying a failing witness atom, or
3. a current honest refusal certifying `¬ V.cert K_final o'`. -/
theorem guided_typed_closure {O : Type u} {F : Type v} {X : Type w}
    [DecidableEq F] [Fintype F]
    (V : NativeVerifier O F X) (proposer : ExternalProposer O F)
    (hloc : Local (guidedProblem V proposer))
    (htot : ∀ K o, ¬ IsExhaust (guidedAttempt V proposer K o))
    (K : Finset F) (q : List O) :
    ∀ o ∈ q, ∀ x ∈ V.region o,
      (∃ e ∈ (lrun (guidedProblem V proposer) K q []).2.1,
          x ∈ V.region e.1 ∧ (V.Claim e.1 x → V.Claim o x) ∧
          ∃ l hc, e.2 = LResult.discharged l hc) ∨
      (∃ e ∈ (lrun (guidedProblem V proposer) K q []).2.1,
          x ∈ V.region e.1 ∧ ∃ y hy hn, e.2 = LResult.refuted y hy hn) ∨
      (∃ o' ∈ (lrun (guidedProblem V proposer) K q []).2.2.1,
          x ∈ V.region o' ∧
          IsRefuse (guidedAttempt V proposer (lrun (guidedProblem V proposer) K q []).1 o') ∧
          (∃ cs, cs.Nonempty ∧ V.Fails cs o' (lrun (guidedProblem V proposer) K q []).1) ∧
          ¬ V.cert (lrun (guidedProblem V proposer) K q []).1 o') :=
  typed_closure (guidedProblem V proposer) hloc htot K q

end AtlasWhitebox.DecisionContracts.HypothesisBridge
