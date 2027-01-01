import Mathlib
import SequenceOptim.Editing.LoRAMergedCircuitInvariance
import AtlasWhitebox.Emergence.AutoregressiveResponseRDT
import AtlasWhitebox.Emergence.StochasticQIFResponseQuotient
import AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge
import AtlasWhitebox.Emergence.EndToEndMicroToMacroStability.DepthLDriftBounds
import AtlasWhitebox.Emergence.EndToEndMicroToMacroStability.SoftmaxTVLipschitz

/-!
# End-to-End Micro-to-Macro Stability: Master 4-Grain Composition & Firewalled Zero-Drift Corollary

Autoregressive Softmax policies (`softmaxARPolicy`), master trajectory/pattern and QIF
$g$-vulnerability stability bounds, the unified 4-grain composition theorem chaining depth-`L`
weight defects through Softmax TV to `T`-token patterns and QIF leakage, and the firewalled
`W_down` LoRA exact zero-macro-drift corollary.
-/

namespace AtlasWhitebox.Emergence.EndToEndMicroToMacroStability

set_option autoImplicit false

open scoped BigOperators Matrix
open Finset Matrix
open AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
open SequenceOptim.Editing.LoRAMergedCircuitInvariance
open AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge
open VerificationKernel.Foundations.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.Emergence.AutoregressiveResponseRDT
open VerificationKernel.Foundations.Emergence.StochasticQIFResponseQuotient
open AtlasWhitebox.Emergence.StochasticQIFResponseQuotient

noncomputable section

section MasterFourGrainComposition

/-- Autoregressive Softmax policy induced by next-token logit generator `Z` at inverse temperature `β`. -/
def softmaxARPolicy {V : Type*} [Fintype V] (β : ℝ)
    (Z : (t : ℕ) → (Fin t → V) → V → ℝ) : ARPolicy V :=
  fun t h => softmax β (Z t h)

theorem softmaxARPolicy_isValid {V : Type*} [Fintype V] [Nonempty V] (β : ℝ)
    (Z : (t : ℕ) → (Fin t → V) → V → ℝ) :
    IsValidARPolicy (softmaxARPolicy β Z) :=
  fun t h => softmax_isProbDist β (Z t h)

/-- **Master Micro-to-Macro Trajectory & Coarse-Pattern Stability Bound:**
Given any uniform step-wise logit perturbation bound `‖Z t h - Z' t h‖_∞ ≤ Δ_z` at inverse
temperature `β ≥ 0`, across ANY horizon `T : ℕ` and ANY coarse response-pattern event
`B : Finset (Fin T → V)`:
1. Every next-token Softmax TV shift is `≤ (β / 2) * Δ_z`;
2. Full `T`-token trajectory TV distance is `≤ T * ((β / 2) * Δ_z)`;
3. Every coarse response-pattern event probability drifts by at most `T * ((β / 2) * Δ_z)`! -/
theorem master_micro_to_macro_trajectory_and_pattern_bound {V : Type*} [Fintype V] [Nonempty V]
    {β Δ_z : ℝ} (hβ : 0 ≤ β)
    (Z Z' : (t : ℕ) → (Fin t → V) → V → ℝ)
    (hΔ : ∀ (t : ℕ) (h : Fin t → V) (v : V), |Z t h v - Z' t h v| ≤ Δ_z) (T : ℕ) :
    let P := softmaxARPolicy β Z
    let Q := softmaxARPolicy β Z'
    (∀ (t : ℕ) (h : Fin t → V), tvDist (P t h) (Q t h) ≤ (β / 2) * Δ_z) ∧
      tvDist (trajProb P T) (trajProb Q T) ≤ (T : ℝ) * ((β / 2) * Δ_z) ∧
      ∀ B : Finset (Fin T → V),
        |∑ y ∈ B, trajProb P T y - ∑ y ∈ B, trajProb Q T y| ≤ (T : ℝ) * ((β / 2) * Δ_z) := by
  intro P Q
  classical
  have hstep : ∀ (t : ℕ) (h : Fin t → V), tvDist (P t h) (Q t h) ≤ (β / 2) * Δ_z := fun t h =>
    le_trans (softmax_tvDist_le_half_beta_linf hβ (Z t h) (Z' t h))
      (mul_le_mul_of_nonneg_left (linfNorm_le_of_forall (hΔ t h)) (by linarith))
  have htraj : tvDist (trajProb P T) (trajProb Q T) ≤ (T : ℝ) * ((β / 2) * Δ_z) :=
    autoregressive_tv_uniform_step_bound (softmaxARPolicy_isValid β Z)
      (softmaxARPolicy_isValid β Z') hstep T
  exact ⟨hstep, htraj, fun B => le_trans
    (abs_event_prob_sub_le_tvDist (trajProb_isProbDist (softmaxARPolicy_isValid β Z) T)
      (trajProb_isProbDist (softmaxARPolicy_isValid β Z') T) B) htraj⟩

/-- **Master Micro-to-Macro QIF $g$-Vulnerability Stability Bound (`StochasticQIFResponseQuotient` Bridge):**
Under uniform logit perturbation `|Z x t h v - Z' x t h v| ≤ Δ_z` at inverse temperature `β ≥ 0`,
both raw `T`-token trajectory AND arbitrary coarse response-pattern quotient `π` posterior
$g$-vulnerabilities drift by at most **`Mg * T * β * Δ_z`** (exact factor cancellation
`2 * Mg * T * (β / 2 * Δ_z) = Mg * T * β * Δ_z`)! -/
theorem master_micro_to_macro_qif_stability {X V Q_pat W : Type*}
    [Fintype X] [Fintype V] [Nonempty V] [Fintype Q_pat] [Fintype W] [Nonempty W]
    [DecidableEq Q_pat]
    {μ : X → ℝ} (hμ : IsProbDist μ) {β Δ_z : ℝ} (hβ : 0 ≤ β)
    (Z Z' : X → (t : ℕ) → (Fin t → V) → V → ℝ)
    (hΔ : ∀ (x : X) (t : ℕ) (h : Fin t → V) (v : V), |Z x t h v - Z' x t h v| ≤ Δ_z)
    {T : ℕ} (π : (Fin T → V) → Q_pat)
    (g : W → X → ℝ) {Mg : ℝ} (hMg0 : 0 ≤ Mg) (hMg : ∀ w x, |g w x| ≤ Mg) :
    let P : X → ARPolicy V := fun x => softmaxARPolicy β (Z x)
    let Q : X → ARPolicy V := fun x => softmaxARPolicy β (Z' x)
    |postGVuln μ (arTrajChannel P T) g - postGVuln μ (arTrajChannel Q T) g| ≤
        Mg * (T : ℝ) * β * Δ_z ∧
      |postGVuln μ (arPatternChannel P T π) g - postGVuln μ (arPatternChannel Q T π) g| ≤
        Mg * (T : ℝ) * β * Δ_z := by
  intro P Q
  have hstep : ∀ (x : X) (t : ℕ) (h : Fin t → V), tvDist (P x t h) (Q x t h) ≤ (β / 2) * Δ_z :=
    fun x => (master_micro_to_macro_trajectory_and_pattern_bound hβ (Z x) (Z' x) (hΔ x) T).1
  have hqif := autoregressive_qif_uniform_step_drift_bound hμ
    (fun x => softmaxARPolicy_isValid β (Z x))
    (fun x => softmaxARPolicy_isValid β (Z' x))
    π g hMg0 hMg hstep
  rwa [show 2 * Mg * ((T : ℝ) * ((β / 2) * Δ_z)) = Mg * (T : ℝ) * β * Δ_z by ring] at hqif

/-- **THE MASTER 4-GRAIN MICRO-TO-MACRO STABILITY THEOREM (Weights → Depth-`L` Hidden/Logits → Softmax TV → `T`-Token Patterns & QIF Leakage):**
Chains ALL FOUR GRAINS from raw depth-`L` layerwise weight-perturbation defects `{eps ℓ}`:
- **Grain 1 (Depth-`L` Residual Stack + Readout Logits):**
  `linfDist (Z x t h) (Z' x t h) ≤ Δ_z := L_out * (∏ ℓ, (1 + Lip ℓ)) * (δ₀ + ∑ ℓ, eps ℓ)`;
- **Grain 2 (Token-Level Softmax TV):**
  `tvDist (P x t h) (Q x t h) ≤ (β / 2) * Δ_z`;
- **Grain 3 (Macro `T`-Token Trajectory TV & Coarse Pattern Probability Drift):**
  `tvDist (trajProb (P x) T) (trajProb (Q x) T) ≤ T * (β / 2) * Δ_z` AND
  `∀ B, |∑ y ∈ B, trajProb (P x) T y - ∑ y ∈ B, trajProb (Q x) T y| ≤ T * (β / 2) * Δ_z`;
- **Grain 4 (Adversarial QIF $g$-Vulnerability Drift, Raw & Pattern Quotient):**
  `|V_g(μ, arTrajChannel P T) - V_g(μ, arTrajChannel Q T)| ≤ Mg * T * β * Δ_z` AND
  `|V_g(μ, arPatternChannel P T π) - V_g(μ, arPatternChannel Q T π)| ≤ Mg * T * β * Δ_z`! -/
theorem master_micro_to_macro_4grain_stability
    {E X V Q_pat W : Type*} [NormedAddCommGroup E]
    [Fintype X] [Fintype V] [Nonempty V] [Fintype Q_pat] [Fintype W] [Nonempty W]
    [DecidableEq Q_pat]
    {L : ℕ} (f f' : Fin L → (E → E)) (Lip eps : Fin L → ℝ)
    (hLip : ∀ ℓ, 0 ≤ Lip ℓ) (heps_nn : ∀ ℓ, 0 ≤ eps ℓ)
    (hL : ∀ (ℓ : Fin L) (x y : E), ‖f ℓ x - f ℓ y‖ ≤ Lip ℓ * ‖x - y‖)
    (heps : ∀ (ℓ : Fin L) (y : E), ‖f' ℓ y - f ℓ y‖ ≤ eps ℓ)
    (readout : E → V → ℝ) {L_out : ℝ} (hLout : 0 ≤ L_out)
    (hread : ∀ (a b : E) (v : V), |readout a v - readout b v| ≤ L_out * ‖a - b‖)
    (emb emb' : X → (t : ℕ) → (Fin t → V) → E) {δ₀ : ℝ}
    (hδ : ∀ (x : X) (t : ℕ) (h : Fin t → V), ‖emb' x t h - emb x t h‖ ≤ δ₀)
    {β : ℝ} (hβ : 0 ≤ β) {μ : X → ℝ} (hμ : IsProbDist μ)
    {T : ℕ} (π : (Fin T → V) → Q_pat)
    (g : W → X → ℝ) {Mg : ℝ} (hMg0 : 0 ≤ Mg) (hMg : ∀ w x, |g w x| ≤ Mg) :
    let Δ_z : ℝ := L_out * ((∏ ℓ : Fin L, (1 + Lip ℓ)) * (δ₀ + ∑ ℓ : Fin L, eps ℓ))
    let Z : X → (t : ℕ) → (Fin t → V) → V → ℝ :=
      fun x t h => readout (resStackEval f (emb x t h))
    let Z' : X → (t : ℕ) → (Fin t → V) → V → ℝ :=
      fun x t h => readout (resStackEval f' (emb' x t h))
    let P : X → ARPolicy V := fun x => softmaxARPolicy β (Z x)
    let Q : X → ARPolicy V := fun x => softmaxARPolicy β (Z' x)
    (∀ (x : X) (t : ℕ) (h : Fin t → V), linfDist (Z x t h) (Z' x t h) ≤ Δ_z) ∧
    (∀ (x : X) (t : ℕ) (h : Fin t → V), tvDist (P x t h) (Q x t h) ≤ (β / 2) * Δ_z) ∧
    (∀ (x : X), tvDist (trajProb (P x) T) (trajProb (Q x) T) ≤ (T : ℝ) * ((β / 2) * Δ_z) ∧
      ∀ B : Finset (Fin T → V),
        |∑ y ∈ B, trajProb (P x) T y - ∑ y ∈ B, trajProb (Q x) T y| ≤
          (T : ℝ) * ((β / 2) * Δ_z)) ∧
    (|postGVuln μ (arTrajChannel P T) g - postGVuln μ (arTrajChannel Q T) g| ≤
        Mg * (T : ℝ) * β * Δ_z ∧
      |postGVuln μ (arPatternChannel P T π) g - postGVuln μ (arPatternChannel Q T π) g| ≤
        Mg * (T : ℝ) * β * Δ_z) := by
  intro Δ_z Z Z' P Q
  have hΔ_pt : ∀ (x : X) (t : ℕ) (h : Fin t → V) (v : V), |Z x t h v - Z' x t h v| ≤ Δ_z :=
    fun x t h v => by
      have hst := depth_L_residual_drift_uniform_product f f' Lip eps hLip heps_nn hL heps (hδ x t h)
      have hr := hread (resStackEval f (emb x t h)) (resStackEval f' (emb' x t h)) v
      rw [norm_sub_rev] at hr
      exact le_trans hr (mul_le_mul_of_nonneg_left hst hLout)
  have h23 := fun x => master_micro_to_macro_trajectory_and_pattern_bound hβ (Z x) (Z' x) (hΔ_pt x) T
  exact ⟨fun x t h => linfNorm_le_of_forall (hΔ_pt x t h),
    fun x => (h23 x).1, fun x => ⟨(h23 x).2.1, (h23 x).2.2⟩,
    master_micro_to_macro_qif_stability hμ hβ Z Z' hΔ_pt π g hMg0 hMg⟩

/-- **Firewalled End-to-End Zero-Drift Corollary (`LoRAMergedCircuitInvariance` × `AutoregressiveResponseRDT` × `StochasticQIFResponseQuotient`):**
Whenever a rank-`r` `W_down` LoRA `(scale, B, A)` obeys the white-box readout firewall
`∀ v : V, Bᵀ *ᵥ (W_out v) = 0`, EVERY grain of the end-to-end pipeline experiences **EXACT ZERO
DRIFT**:
1. Exact `0` logit difference across all `(x, t, h, v)`;
2. Exact `0` trajectory TV distance and `0` coarse pattern probability drift across all `T, B`;
3. Exact `0` raw and coarse-pattern QIF $g$-vulnerability drift across all `(μ, π, g)`! -/
theorem firewalled_end_to_end_zero_macro_drift
    {X V Q_pat W : Type*}
    [Fintype X] [Fintype V] [Nonempty V] [Fintype Q_pat] [Fintype W] [Nonempty W]
    [DecidableEq Q_pat]
    {m n p r : ℕ} (ψ : ℝ → ℝ)
    (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ)
    (scale : ℝ) (B : Matrix (Fin p) (Fin r) ℝ) (A : Matrix (Fin r) (Fin m) ℝ)
    (W_out : V → (Fin p → ℝ)) (hfw : ∀ v : V, Bᵀ.mulVec (W_out v) = 0)
    (feat : X → (t : ℕ) → (Fin t → V) → (Fin n → ℝ))
    (β : ℝ) (μ : X → ℝ) {T : ℕ} (π : (Fin T → V) → Q_pat) (g : W → X → ℝ) :
    let Z : X → (t : ℕ) → (Fin t → V) → V → ℝ :=
      fun x t h v => dotProduct (W_out v) (gluMatrix ψ Wg Wu Wd (feat x t h))
    let Z' : X → (t : ℕ) → (Fin t → V) → V → ℝ :=
      fun x t h v => dotProduct (W_out v) (gluMatrix ψ Wg Wu (loraMerged Wd scale B A) (feat x t h))
    let P : X → ARPolicy V := fun x => softmaxARPolicy β (Z x)
    let Q : X → ARPolicy V := fun x => softmaxARPolicy β (Z' x)
    (∀ x t h, linfDist (Z x t h) (Z' x t h) = 0) ∧
    (∀ x, tvDist (arTrajChannel P T x) (arTrajChannel Q T x) = 0) ∧
    (∀ x (E_pat : Finset (Fin T → V)),
      ∑ y ∈ E_pat, trajProb (P x) T y = ∑ y ∈ E_pat, trajProb (Q x) T y) ∧
    postGVuln μ (arTrajChannel P T) g = postGVuln μ (arTrajChannel Q T) g ∧
    postGVuln μ (arPatternChannel P T π) g = postGVuln μ (arPatternChannel Q T π) g := by
  intro Z Z' P Q
  have hZ_eq : Z' = Z := funext fun x => funext fun t => funext fun h => funext fun v =>
    (pearceMatrix_loraWd_firewall Wg Wu Wd scale B A (hfw v)).2.1 ψ (feat x t h)
  have hPQ : Q = P := by dsimp only [P, Q]; rw [hZ_eq]
  exact ⟨fun x t h => by rw [hZ_eq, linfDist_self],
    fun x => by rw [hPQ, AutoregressiveResponseRDT.tvDist_self],
    fun x E_pat => by rw [hPQ], by rw [hPQ], by rw [hPQ]⟩

end MasterFourGrainComposition

end
end AtlasWhitebox.Emergence.EndToEndMicroToMacroStability
