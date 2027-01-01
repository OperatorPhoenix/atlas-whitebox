import AtlasWhitebox.DecisionContracts.NormalizedQuadricImage
import AtlasWhitebox.Attention.AttentionIntrinsicGauge

/-! # Observability of a terminal RMS-normalized residual from vocabulary odds

Only the specified token-to-reference ratios need to be observed. A full-rank
contrast roster removes the softmax row offset, and the positive-offset RMS
inverse then recovers the unnormalized residual.
-/

namespace AtlasWhitebox.DecisionContracts.VocabularyOddsObservability

open AtlasWhitebox.Attention.AttentionIntrinsicGauge
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity

variable {E V : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [Fintype V] [Nonempty V]

noncomputable def terminalProb (U : V → E →ₗ[ℝ] ℝ) (G : E →ₗ[ℝ] E)
    (D eps : ℝ) (x : E) : V → ℝ :=
  rowSoftmax (fun _ : Unit => fun i : V => U i (G (normVec D eps x))) ()

/-- The logarithm of a token-to-reference odds ratio is exactly a stored row contrast. -/
theorem log_odds_eq_contrast (U : V → E →ₗ[ℝ] ℝ) (G : E →ₗ[ℝ] E)
    (D eps : ℝ) (x : E) (i ref : V) :
    Real.log (terminalProb U G D eps x i / terminalProb U G D eps x ref) =
      U i (G (normVec D eps x)) - U ref (G (normVec D eps x)) := by
  unfold terminalProb
  rw [Real.log_div (rowSoftmax_pos ..).ne' (rowSoftmax_pos ..).ne',
    log_rowSoftmax, log_rowSoftmax]
  ring

/-- Recover the real residual from a separating set of vocabulary odds ratios. -/
theorem odds_roster_eq_iff (U : V → E →ₗ[ℝ] ℝ) (ref : V) (roster : Finset V)
    (hU : ∀ a b : E, (∀ i ∈ roster, U i a - U ref a = U i b - U ref b) → a = b)
    (G : E ≃ₗ[ℝ] E) (D eps : ℝ) (hD : 0 < D) (heps : 0 < eps) (x y : E) :
    (∀ i ∈ roster, terminalProb U G D eps x i / terminalProb U G D eps x ref =
      terminalProb U G D eps y i / terminalProb U G D eps y ref) ↔ x = y := by
  constructor
  · intro h
    have he : normVec D eps x = normVec D eps y := by
      apply G.injective
      apply hU
      intro i hi
      have hlog := congrArg Real.log (h i hi)
      rw [log_odds_eq_contrast, log_odds_eq_contrast] at hlog
      exact hlog
    exact ((normVec_eq_iff_radial_source hD heps x _).mp he).2.trans
      ((normVec_eq_iff_radial_source hD heps y _).mp rfl).2.symm
  · rintro rfl i _
    rfl

/-- A separating vocabulary contrast map makes the full next-token law injective. -/
theorem terminalProb_injective (U : V → E →ₗ[ℝ] ℝ) (ref : V)
    (hU : Function.Injective (fun x : E => fun i => U i x - U ref x))
    (G : E ≃ₗ[ℝ] E) (D eps : ℝ) (hD : 0 < D) (heps : 0 < eps) :
    Function.Injective (terminalProb U (G : E →ₗ[ℝ] E) D eps) := by
  intro x y he
  apply (odds_roster_eq_iff U ref Finset.univ (fun a b h => hU (funext (fun i => h i (Finset.mem_univ _))))
    G D eps hD heps x y).mp
  intro i _
  rw [he]

end AtlasWhitebox.DecisionContracts.VocabularyOddsObservability

