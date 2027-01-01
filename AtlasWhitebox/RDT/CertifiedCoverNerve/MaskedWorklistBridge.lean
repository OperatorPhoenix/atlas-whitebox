import Mathlib
import AtlasWhitebox.DecisionContracts.WorklistCover
import AtlasWhitebox.DecisionContracts.CoreHardeningExtensions

/-!
# Masked-Oracle `WorklistCover` Bridge (`CoreHardeningExtensions`)

Instantiates a concrete footprint-local Lipschitz ball-cover `NativeVerifier`
(`CoverOblig`, `coverNativeVerifier`), proves `NativeLocal` and `NativeTotal`
(`coverNativeVerifier_local`, `coverNativeVerifier_total`), and transfers unconditional locality,
totality, `lrun`-backed discharge soundness, and 3-way typed closure under arbitrary untrusted
external cover-refinement proposers.
-/

namespace AtlasWhitebox.RDT.CertifiedCoverNerve
open AtlasWhitebox.DecisionContracts

set_option autoImplicit false

open Finset Metric
open AtlasWhitebox.DecisionContracts.HypothesisBridge
open AtlasWhitebox.DecisionContracts.CoreHardeningExtensions
open A13Opus.LoopFinal
open A13Opus.AUD6

section MaskedWorklistBridge

/-- A finite ball-cover verification obligation over discrete atoms `X` embedded into a normed
space `E` via `embed : X → E`. -/
structure CoverOblig (X E Y : Type*) [NormedAddCommGroup E] (embed : X → E) where
  atoms : Finset X
  hne : atoms.Nonempty
  center : E
  radius : ℝ
  hball : ∀ x ∈ atoms, embed x ∈ Metric.closedBall center radius
  targetLabel : Y

private lemma coverOblig_cert_sound
    {X E Y F : Type} [NormedAddCommGroup E] [DecidableEq F]
    {embed : X → E} {D : E → Y} {M : Y → E → ℝ}
    (hD : ∀ y : Y, ∀ z : E, 0 < M y z → D z = y)
    {lipBound : F → ℝ} (hlip_nn : ∀ f : F, 0 ≤ lipBound f)
    {validLip : F → CoverOblig X E Y embed → Prop}
    (hvalid_sound : ∀ f o, validLip f o →
      ∀ z ∈ Metric.closedBall o.center o.radius,
        |M o.targetLabel z - M o.targetLabel o.center| ≤ lipBound f * ‖z - o.center‖)
    {S : Finset F} {o : CoverOblig X E Y embed}
    (h : ∃ f ∈ S, validLip f o ∧ lipBound f * o.radius < M o.targetLabel o.center) :
    ∀ x ∈ o.atoms, D (embed x) = o.targetLabel := fun x hx => by
  rcases h with ⟨f, _, hv, hcert⟩
  have hball := o.hball x hx
  have hnorm : ‖embed x - o.center‖ ≤ o.radius := by simpa [Metric.mem_closedBall, dist_eq_norm] using hball
  have hdev := le_trans (hvalid_sound f o hv (embed x) hball) (mul_le_mul_of_nonneg_left hnorm (hlip_nn f))
  exact hD o.targetLabel (embed x) (by linarith [(abs_le.mp hdev).1])

/-- **Concrete Footprint-Local Lipschitz Ball-Cover `NativeVerifier`.** -/
noncomputable def coverNativeVerifier
    {X E Y F : Type} [NormedAddCommGroup E] [DecidableEq F] [Fintype F]
    (embed : X → E) (D : E → Y) (M : Y → E → ℝ)
    (hD : ∀ y : Y, ∀ z : E, 0 < M y z → D z = y)
    (lipBound : F → ℝ) (hlip_nn : ∀ f : F, 0 ≤ lipBound f)
    (validLip : F → CoverOblig X E Y embed → Prop)
    (hvalid_sound : ∀ f o, validLip f o →
      ∀ z ∈ Metric.closedBall o.center o.radius,
        |M o.targetLabel z - M o.targetLabel o.center| ≤ lipBound f * ‖z - o.center‖)
    (fp : CoverOblig X E Y embed → Finset F) :
    NativeVerifier (CoverOblig X E Y embed) F X where
  region := fun o => o.atoms
  size := fun o => o.atoms.card - 1
  hsize := fun o => by have hpos : 1 ≤ o.atoms.card := o.hne.card_pos; omega
  Claim := fun o x => D (embed x) = o.targetLabel
  Fails := fun cs o K =>
    cs = {Cause.variation} ∧
      ¬ (∃ f ∈ K ∩ fp o, validLip f o ∧ lipBound f * o.radius < M o.targetLabel o.center)
  cert := fun K o =>
    ∃ f ∈ K ∩ fp o, validLip f o ∧ lipBound f * o.radius < M o.targetLabel o.center
  cert_sound := fun _ _ h => coverOblig_cert_sound hD hlip_nn hvalid_sound h
  honest := fun _ _ _ hF => hF.2
  fp := fp
  R := 0
  nativeAttempt := fun K o =>
    letI := Classical.propDecidable
      (∃ f ∈ K ∩ fp o, validLip f o ∧ lipBound f * o.radius < M o.targetLabel o.center)
    if h : ∃ f ∈ K ∩ fp o, validLip f o ∧ lipBound f * o.radius < M o.targetLabel o.center then
      LOutcome.discharge 0 (coverOblig_cert_sound hD hlip_nn hvalid_sound h)
    else
      LOutcome.refuse {Cause.variation} (Finset.singleton_nonempty Cause.variation) ⟨rfl, h⟩

/-- **`coverNativeVerifier` Is Unconditionally `NativeLocal`.** -/
theorem coverNativeVerifier_local
    {X E Y F : Type} [NormedAddCommGroup E] [DecidableEq F] [Fintype F]
    (embed : X → E) (D : E → Y) (M : Y → E → ℝ)
    (hD : ∀ y : Y, ∀ z : E, 0 < M y z → D z = y)
    (lipBound : F → ℝ) (hlip_nn : ∀ f : F, 0 ≤ lipBound f)
    (validLip : F → CoverOblig X E Y embed → Prop)
    (hvalid_sound : ∀ f o, validLip f o →
      ∀ z ∈ Metric.closedBall o.center o.radius,
        |M o.targetLabel z - M o.targetLabel o.center| ≤ lipBound f * ‖z - o.center‖)
    (fp : CoverOblig X E Y embed → Finset F) :
    NativeLocal (coverNativeVerifier embed D M hD lipBound hlip_nn validLip hvalid_sound fp) := by
  intro K o f hf href
  have hmem : (insert f K) ∩ fp o = K ∩ fp o := insert_inter_eq_of_notMem hf
  change IsRefuse ((coverNativeVerifier embed D M hD lipBound hlip_nn validLip hvalid_sound fp).nativeAttempt K o) at href
  change IsRefuse ((coverNativeVerifier embed D M hD lipBound hlip_nn validLip hvalid_sound fp).nativeAttempt (insert f K) o)
  unfold coverNativeVerifier at href ⊢; dsimp only at href ⊢
  by_cases hK : ∃ f ∈ K ∩ fp o, validLip f o ∧ lipBound f * o.radius < M o.targetLabel o.center
  · simp only [hK, ↓reduceDIte, IsRefuse] at href
  · have hK' : ¬ (∃ f_1 ∈ insert f K ∩ fp o, validLip f_1 o ∧ lipBound f_1 * o.radius < M o.targetLabel o.center) := by
      rwa [hmem]
    simp only [hK', ↓reduceDIte, IsRefuse]

/-- **`coverNativeVerifier` Is Unconditionally `NativeTotal`.** -/
theorem coverNativeVerifier_total
    {X E Y F : Type} [NormedAddCommGroup E] [DecidableEq F] [Fintype F]
    (embed : X → E) (D : E → Y) (M : Y → E → ℝ)
    (hD : ∀ y : Y, ∀ z : E, 0 < M y z → D z = y)
    (lipBound : F → ℝ) (hlip_nn : ∀ f : F, 0 ≤ lipBound f)
    (validLip : F → CoverOblig X E Y embed → Prop)
    (hvalid_sound : ∀ f o, validLip f o →
      ∀ z ∈ Metric.closedBall o.center o.radius,
        |M o.targetLabel z - M o.targetLabel o.center| ≤ lipBound f * ‖z - o.center‖)
    (fp : CoverOblig X E Y embed → Finset F) :
    NativeTotal (coverNativeVerifier embed D M hD lipBound hlip_nn validLip hvalid_sound fp) := by
  intro K o; unfold coverNativeVerifier; dsimp only; split_ifs <;> simp [IsExhaust]

/-- **Unconditional Locality of Masked-Oracle Cover Refinement.** -/
theorem cover_maskedGuidedProblem_local
    {X E Y F : Type} [NormedAddCommGroup E] [DecidableEq F] [Fintype F]
    (embed : X → E) (D : E → Y) (M : Y → E → ℝ)
    (hD : ∀ y : Y, ∀ z : E, 0 < M y z → D z = y)
    (lipBound : F → ℝ) (hlip_nn : ∀ f : F, 0 ≤ lipBound f)
    (validLip : F → CoverOblig X E Y embed → Prop)
    (hvalid_sound : ∀ f o, validLip f o →
      ∀ z ∈ Metric.closedBall o.center o.radius,
        |M o.targetLabel z - M o.targetLabel o.center| ≤ lipBound f * ‖z - o.center‖)
    (fp : CoverOblig X E Y embed → Finset F)
    (proposer : ExternalProposer (CoverOblig X E Y embed) F) :
    Local (maskedGuidedProblem
      (coverNativeVerifier embed D M hD lipBound hlip_nn validLip hvalid_sound fp) proposer) :=
  maskedGuidedProblem_local _ proposer
    (coverNativeVerifier_local embed D M hD lipBound hlip_nn validLip hvalid_sound fp)

/-- **Unconditional Totality of Masked-Oracle Cover Refinement.** -/
theorem cover_maskedGuidedAttempt_total
    {X E Y F : Type} [NormedAddCommGroup E] [DecidableEq F] [Fintype F]
    (embed : X → E) (D : E → Y) (M : Y → E → ℝ)
    (hD : ∀ y : Y, ∀ z : E, 0 < M y z → D z = y)
    (lipBound : F → ℝ) (hlip_nn : ∀ f : F, 0 ≤ lipBound f)
    (validLip : F → CoverOblig X E Y embed → Prop)
    (hvalid_sound : ∀ f o, validLip f o →
      ∀ z ∈ Metric.closedBall o.center o.radius,
        |M o.targetLabel z - M o.targetLabel o.center| ≤ lipBound f * ‖z - o.center‖)
    (fp : CoverOblig X E Y embed → Finset F)
    (proposer : ExternalProposer (CoverOblig X E Y embed) F) :
    ∀ K o, ¬ IsExhaust (maskedGuidedAttempt
      (coverNativeVerifier embed D M hD lipBound hlip_nn validLip hvalid_sound fp) proposer K o) :=
  maskedGuidedAttempt_total _ proposer
    (coverNativeVerifier_total embed D M hD lipBound hlip_nn validLip hvalid_sound fp)

/-- **Unconditional `lrun`-Backed Soundness of Masked-Oracle Cover Refinement.** -/
theorem cover_masked_lrun_all_discharged_sound
    {X E Y F : Type} [NormedAddCommGroup E] [DecidableEq F] [Fintype F]
    (embed : X → E) (D : E → Y) (M : Y → E → ℝ)
    (hD : ∀ y : Y, ∀ z : E, 0 < M y z → D z = y)
    (lipBound : F → ℝ) (hlip_nn : ∀ f : F, 0 ≤ lipBound f)
    (validLip : F → CoverOblig X E Y embed → Prop)
    (hvalid_sound : ∀ f o, validLip f o →
      ∀ z ∈ Metric.closedBall o.center o.radius,
        |M o.targetLabel z - M o.targetLabel o.center| ≤ lipBound f * ‖z - o.center‖)
    (fp : CoverOblig X E Y embed → Finset F)
    (proposer : ExternalProposer (CoverOblig X E Y embed) F)
    (K : Finset F) (q : List (CoverOblig X E Y embed))
    (hpend : (lrun (maskedGuidedProblem
      (coverNativeVerifier embed D M hD lipBound hlip_nn validLip hvalid_sound fp) proposer)
      K q []).2.2.1 = [])
    (hdis : ∀ e ∈ (lrun (maskedGuidedProblem
      (coverNativeVerifier embed D M hD lipBound hlip_nn validLip hvalid_sound fp) proposer)
      K q []).2.1, ∃ l hc, e.2 = LResult.discharged l hc) :
    ∀ o ∈ q, ∀ x ∈ o.atoms, D (embed x) = o.targetLabel :=
  masked_lrun_all_discharged_sound _ proposer K q hpend hdis

/-- **Unconditional 3-Way Typed Closure for Masked-Oracle Cover Refinement.** -/
theorem cover_masked_guided_typed_closure
    {X E Y F : Type} [NormedAddCommGroup E] [DecidableEq F] [Fintype F]
    (embed : X → E) (D : E → Y) (M : Y → E → ℝ)
    (hD : ∀ y : Y, ∀ z : E, 0 < M y z → D z = y)
    (lipBound : F → ℝ) (hlip_nn : ∀ f : F, 0 ≤ lipBound f)
    (validLip : F → CoverOblig X E Y embed → Prop)
    (hvalid_sound : ∀ f o, validLip f o →
      ∀ z ∈ Metric.closedBall o.center o.radius,
        |M o.targetLabel z - M o.targetLabel o.center| ≤ lipBound f * ‖z - o.center‖)
    (fp : CoverOblig X E Y embed → Finset F)
    (proposer : ExternalProposer (CoverOblig X E Y embed) F)
    (K : Finset F) (q : List (CoverOblig X E Y embed)) :
    let V := coverNativeVerifier embed D M hD lipBound hlip_nn validLip hvalid_sound fp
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
  masked_guided_typed_closure _ proposer
    (coverNativeVerifier_local embed D M hD lipBound hlip_nn validLip hvalid_sound fp)
    (coverNativeVerifier_total embed D M hD lipBound hlip_nn validLip hvalid_sound fp) K q

end MaskedWorklistBridge

end AtlasWhitebox.RDT.CertifiedCoverNerve
