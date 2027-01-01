import Mathlib
import AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall
import SequenceOptim.Training.TrainingRDTBifurcationBarriers
import AtlasWhitebox.Emergence.ChainOfThoughtRDTExpansion
import AtlasWhitebox.Emergence.AutoregressiveResponseRDT

/-!
# Smooth-Loss to Sharp-Emergence Dichotomy

Formalizes both mechanisms turning smooth cross-entropy loss into sharp behavioral transitions:
(A) continuous compositional trajectory slope amplification (`compositional_trajectory_slope_amplification`,
`compositional_slope_exceeds_any_threshold`, `compositional_cliff_ratio`,
`autoregressive_exact_match_bernoulli_and_tv_bridge`), and (B) genuine discontinuous topological
Čech-nerve bifurcation under everywhere-differentiable `ceLoss` (`smooth_ceLoss_genuine_rdt_bifurcation`),
plus the CoT horizon-vs-width bridge (`cot_width_vs_horizon_emergence_bridge`).
-/

set_option autoImplicit false

namespace AtlasWhitebox.Training.ScaleCapacityEmergenceLaw

open scoped BigOperators
open Finset Filter Topology
open AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall
open AtlasWhitebox.RDT.HigherHomologyRDTBettiWall
open AtlasWhitebox.RDT.RDTRealizabilityHierarchy
open SequenceOptim.Training.TrainingRDTBifurcationBarriers
open AtlasWhitebox.Emergence.ChainOfThoughtRDTExpansion
open VerificationKernel.Foundations.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.Emergence.AutoregressiveResponseRDT
open VerificationKernel.Foundations.Emergence.StochasticQIFResponseQuotient
open EconomicNetworks.Foundations.FiniteChannelQIFCore

noncomputable section

section SmoothLossToSharpEmergence

/-- Exact `T`-step compositional trajectory success probability `(1 - ε)^T`. -/
def trajSuccess (ε : ℝ) (T : ℕ) : ℝ :=
  (1 - ε) ^ T

/-- Critical per-token error `ε_{1/2}(T) = 1 - (1 / 2)^{1 / T}` where `trajSuccess = 1 / 2`. -/
def halfSuccessErr (T : ℕ) : ℝ :=
  1 - (1 / 2 : ℝ) ^ ((1 : ℝ) / (T : ℝ))

/-- At `ε = halfSuccessErr T` (`T ≥ 1`), `T`-step trajectory reliability equals `1 / 2`. -/
theorem trajSuccess_halfSuccessErr {T : ℕ} (hT : 1 ≤ T) :
    trajSuccess (halfSuccessErr T) T = (1 : ℝ) / 2 := by
  unfold trajSuccess halfSuccessErr
  have hT_ne : (T : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  rw [show 1 - (1 - (1 / 2 : ℝ) ^ ((1 : ℝ) / (T : ℝ))) = (1 / 2 : ℝ) ^ ((1 : ℝ) / (T : ℝ)) by ring,
    ← Real.rpow_natCast, ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 1 / 2),
    one_div_mul_cancel hT_ne, Real.rpow_one]

/-- Exact chain-rule derivative `d/ds (1 - ε(s))^T = -T (1 - ε(s))^{T-1} ε'(s)`. -/
theorem trajSuccess_hasDerivAt (T : ℕ) {ε : ℝ → ℝ} {s ε' : ℝ}
    (hd : HasDerivAt ε ε' s) :
    HasDerivAt (fun t => trajSuccess (ε t) T)
      (-(T : ℝ) * (1 - ε s) ^ (T - 1) * ε') s :=
  (((hasDerivAt_const s (1 : ℝ)).sub hd).pow T).congr_deriv (by dsimp; ring)

/-- **Compositional Trajectory Slope Amplification (Mechanism A):**
At `ε(s) = halfSuccessErr T` with `ε'(s) = -v` (`v > 0`), `trajSuccess` has positive slope
`T * (1/2)^{(T-1)/T} * v ≥ (T / 2) * v`. -/
theorem compositional_trajectory_slope_amplification {T : ℕ} (hT : 1 ≤ T)
    {ε : ℝ → ℝ} {s v : ℝ} (hv : 0 < v)
    (hε : ε s = halfSuccessErr T) (hd : HasDerivAt ε (-v) s) :
    HasDerivAt (fun t => trajSuccess (ε t) T)
        ((T : ℝ) * ((1 / 2 : ℝ) ^ ((1 : ℝ) / (T : ℝ))) ^ (T - 1) * v) s ∧
      ((T : ℝ) / 2) * v ≤
        (T : ℝ) * ((1 / 2 : ℝ) ^ ((1 : ℝ) / (T : ℝ))) ^ (T - 1) * v := by
  set r : ℝ := (1 / 2 : ℝ) ^ ((1 : ℝ) / (T : ℝ))
  have h1sub : 1 - ε s = r := by rw [hε]; unfold halfSuccessErr; ring
  have hderiv : HasDerivAt (fun t => trajSuccess (ε t) T) ((T : ℝ) * r ^ (T - 1) * v) s := by
    have h := trajSuccess_hasDerivAt T hd; rw [h1sub] at h; exact h.congr_deriv (by ring)
  have hr_pos : 0 < r := Real.rpow_pos_of_pos (by norm_num) _
  have hr_le1 : r ≤ 1 := Real.rpow_le_one (by norm_num) (by norm_num) (by positivity)
  have hr_pow : r ^ T = (1 : ℝ) / 2 := by simpa [r, trajSuccess, halfSuccessErr] using trajSuccess_halfSuccessErr hT
  have hT_split : r ^ T = r ^ (T - 1) * r := by conv_lhs => rw [show T = (T - 1) + 1 by omega, pow_succ]
  have hhalf_le : (1 : ℝ) / 2 ≤ r ^ (T - 1) := by
    linarith [mul_le_mul_of_nonneg_left hr_le1 (pow_nonneg hr_pos.le (T - 1))]
  have hT_pos : (0 : ℝ) < (T : ℝ) := by exact_mod_cast hT
  exact ⟨hderiv, by linarith [mul_le_mul_of_nonneg_left hhalf_le (mul_pos hT_pos hv).le]⟩

/-- For any target slope `M` and fixed `v > 0`, some horizon `T ≥ 1` yields `M < (T / 2) * v`. -/
theorem compositional_slope_exceeds_any_threshold (M : ℝ) {v : ℝ} (hv : 0 < v) :
    ∃ T : ℕ, 1 ≤ T ∧ M < ((T : ℝ) / 2) * v := by
  obtain ⟨N, hN⟩ := exists_nat_gt (2 * M / v)
  refine ⟨N + 1, by omega, ?_⟩
  have hN_lt : 2 * M / v < ((N + 1 : ℕ) : ℝ) := lt_trans hN (by exact_mod_cast Nat.lt_succ_self N)
  linarith [(div_lt_iff₀ hv).mp hN_lt]

/-- Exponential sharpness ratio across smooth error separation `ε₂ < ε₁ < 1`. -/
theorem compositional_cliff_ratio {ε₁ ε₂ : ℝ} (hlt : ε₂ < ε₁) (hε₁ : ε₁ < 1) (T : ℕ) :
    trajSuccess ε₁ T / trajSuccess ε₂ T = ((1 - ε₁) / (1 - ε₂)) ^ T ∧
      0 < (1 - ε₁) / (1 - ε₂) ∧ (1 - ε₁) / (1 - ε₂) < 1 := by
  unfold trajSuccess; rw [div_pow]
  have h2 : 0 < 1 - ε₂ := by linarith
  exact ⟨rfl, div_pos (by linarith) h2, (div_lt_one h2).mpr (by linarith)⟩

/-- Elementary Bernoulli inequality `1 - T * ε ≤ (1 - ε)^T` for `0 ≤ ε ≤ 1`. -/
theorem bernoulli_one_sub_pow_ge {ε : ℝ} (hε0 : 0 ≤ ε) (hε1 : ε ≤ 1) :
    ∀ T : ℕ, 1 - (T : ℝ) * ε ≤ (1 - ε) ^ T
  | 0 => by simp
  | T + 1 => by
    have hm := mul_le_mul_of_nonneg_right (bernoulli_one_sub_pow_ge hε0 hε1 T) (show 0 ≤ 1 - ε by linarith)
    have hsq : 0 ≤ (T : ℝ) * ε ^ 2 := by positivity
    rw [pow_succ]
    linarith [show (1 - (T : ℝ) * ε) * (1 - ε) = 1 - ((T + 1 : ℕ) : ℝ) * ε + (T : ℝ) * ε ^ 2 by push_cast; ring]

/-- **Autoregressive TV & Bernoulli Trajectory Bridge:** Uniform per-step TV `≤ ε` caps `T`-step
trajectory TV and every coarse pattern shift by `T * ε`. -/
theorem autoregressive_exact_match_bernoulli_and_tv_bridge
    {V P : Type*} [Fintype V] {Ppol Qpol : ARPolicy V} {T : ℕ} {ε : ℝ}
    (hP : IsValidARPolicy Ppol) (hQ : IsValidARPolicy Qpol)
    (hε0 : 0 ≤ ε) (hε1 : ε ≤ 1)
    (hstep : ∀ (t : ℕ) (h : Fin t → V), tvDist (Ppol t h) (Qpol t h) ≤ ε)
    (π : (Fin T → V) → P) (B : P → Prop) [DecidablePred B] :
    1 - (T : ℝ) * ε ≤ trajSuccess ε T ∧
      tvDist (trajProb Ppol T) (trajProb Qpol T) ≤ (T : ℝ) * ε ∧
      |∑ y ∈ Finset.univ.filter (fun y => B (π y)), trajProb Ppol T y -
          ∑ y ∈ Finset.univ.filter (fun y => B (π y)), trajProb Qpol T y| ≤ (T : ℝ) * ε := by
  classical
  have htv := autoregressive_tv_uniform_step_bound hP hQ hstep T
  have hpat := abs_event_prob_sub_le_tvDist (trajProb_isProbDist hP T) (trajProb_isProbDist hQ T)
    (Finset.univ.filter (fun y : Fin T → V => B (π y)))
  exact ⟨bernoulli_one_sub_pow_ge hε0 hε1 T, htv, le_trans hpat htv⟩

private lemma smooth_bifurcation_nerve_jump :
    let f : ℝ → ℝ → Fin 2 → ℝ := fun t x c => if c = 0 then 0 else t - x
    let K : Set ℝ := Set.Icc (0 : ℝ) (1 / 2 : ℝ)
    let U : Fin 1 → Set ℝ := fun _ => Set.Icc (0 : ℝ) (1 / 2 : ℝ)
    (∀ x ∈ K, x ∈ strictWinnerSet f (-1) 0) ∧
    (∀ x ∈ K, x ∈ strictWinnerSet f 1 1) ∧
    ¬ (CechDecisionSimplex f (-1) K U 1 Finset.univ ↔ CechDecisionSimplex f 1 K U 1 Finset.univ) ∧
    nerveEulerChar (fun i : Fin 1 => K ∩ strictWinnerSet f (-1) 1 ∩ U i) = 0 ∧
    nerveEulerChar (fun i : Fin 1 => K ∩ strictWinnerSet f 1 1 ∩ U i) = 1 := by
  intro f K U
  have hm1 : ∀ x ∈ K, x ∈ strictWinnerSet f (-1) 0 := fun x hx j hj => by
    fin_cases j; exact (hj rfl).elim; simp only [f]; change -1 - x < 0; linarith [hx.1]
  have hp1 : ∀ x ∈ K, x ∈ strictWinnerSet f 1 1 := fun x hx j hj => by
    fin_cases j; simp only [f]; change 0 < 1 - x; linarith [hx.2]; exact (hj rfl).elim
  have hnot : ¬ CechDecisionSimplex f (-1) K U 1 Finset.univ := fun ⟨x, ⟨hxK, hx1⟩, _⟩ =>
    absurd (strictWinnerSet_unique hx1 (hm1 x hxK)) (by decide)
  have hyes : CechDecisionSimplex f 1 K U 1 Finset.univ :=
    ⟨0, ⟨⟨⟨le_rfl, by norm_num⟩, hp1 0 ⟨le_rfl, by norm_num⟩⟩, by simp [U]⟩⟩
  have hchi0 : nerveEulerChar (fun i : Fin 1 => K ∩ strictWinnerSet f (-1) 1 ∩ U i) = 0 := by
    rw [nerveEulerChar_eq_sum_simplices]
    refine Finset.sum_eq_zero fun S hS => ?_
    simp only [nerveNonemptySimplices, Finset.mem_filter] at hS
    obtain ⟨i₀, hi₀⟩ := hS.2.1; obtain ⟨x, hx⟩ := hS.2.2
    have hxi := Set.mem_iInter₂.mp hx i₀ hi₀
    exact absurd (strictWinnerSet_unique hxi.1.2 (hm1 x hxi.1.1)) (by decide)
  have hchi1 : nerveEulerChar (fun i : Fin 1 => K ∩ strictWinnerSet f 1 1 ∩ U i) = 1 :=
    nerveEulerChar_cone_one (0 : Fin 1)
      ⟨0, ⟨⟨le_rfl, by norm_num⟩, hp1 0 ⟨le_rfl, by norm_num⟩⟩, by simp [U]⟩
      fun _ _ => ⟨0, Set.mem_iInter₂.mpr fun _ _ => ⟨⟨⟨le_rfl, by norm_num⟩, hp1 0 ⟨le_rfl, by norm_num⟩⟩, by simp [U]⟩⟩
  exact ⟨hm1, hp1, fun h => hnot (h.mpr hyes), hchi0, hchi1⟩

/-- **Genuine Discontinuous Topological RDT Bifurcation Under Smooth `ceLoss` (Mechanism B):**
Exhibits an everywhere-differentiable logit family whose Čech decision simplex flips, Euler
characteristic jumps `0 → 1`, and continuous homotopy hits `topTwoMargin = 0` with `log 2 ≤ ceLoss`. -/
theorem smooth_ceLoss_genuine_rdt_bifurcation :
    ∃ (f : ℝ → ℝ → Fin 2 → ℝ) (K : Set ℝ) (U : Fin 1 → Set ℝ),
      (∀ x c, Differentiable ℝ (fun t => f t x c)) ∧
      (∀ x y, Differentiable ℝ (fun t => ceLoss (f t x) y)) ∧
      (∀ x ∈ K, ∃ c, x ∈ strictWinnerSet f (-1) c) ∧
      (∀ x ∈ K, ∃ c, x ∈ strictWinnerSet f 1 c) ∧
      ¬ (CechDecisionSimplex f (-1) K U 1 Finset.univ ↔ CechDecisionSimplex f 1 K U 1 Finset.univ) ∧
      nerveEulerChar (fun i : Fin 1 => K ∩ strictWinnerSet f (-1) 1 ∩ U i) = 0 ∧
      nerveEulerChar (fun i : Fin 1 => K ∩ strictWinnerSet f 1 1 ∩ U i) = 1 ∧
      nerveEulerChar (fun i : Fin 1 => K ∩ strictWinnerSet f (-1) 1 ∩ U i) ≠
        nerveEulerChar (fun i : Fin 1 => K ∩ strictWinnerSet f 1 1 ∩ U i) ∧
      (∃ s ∈ Set.Icc (0 : ℝ) 1, ∃ x ∈ K,
        topTwoMargin (f (2 * s - 1) x) (by norm_num) = 0 ∧
        ∀ y : Fin 2, Real.log 2 ≤ ceLoss (f (2 * s - 1) x) y) := by
  let f : ℝ → ℝ → Fin 2 → ℝ := fun t x c => if c = 0 then 0 else t - x
  let K : Set ℝ := Set.Icc (0 : ℝ) (1 / 2 : ℝ)
  let U : Fin 1 → Set ℝ := fun _ => Set.Icc (0 : ℝ) (1 / 2 : ℝ)
  have hf_diff : ∀ x c, Differentiable ℝ (fun t => f t x c) := fun x c => by
    fin_cases c <;> simp [f, differentiable_const]
  have hce_diff : ∀ x y, Differentiable ℝ (fun t => ceLoss (f t x) y) := fun x y => by
    have hsum_eq : (fun t => ∑ j : Fin 2, Real.exp (f t x j)) = fun t => Real.exp 0 + Real.exp (t - x) :=
      funext fun t => by rw [Fin.sum_univ_two]; simp [f]
    have hsum_diff : Differentiable ℝ (fun t => ∑ j : Fin 2, Real.exp (f t x j)) :=
      hsum_eq ▸ (differentiable_const _).add ((differentiable_id.sub (differentiable_const x)).exp)
    exact (hsum_diff.log fun t => (by rw [Fin.sum_univ_two]; positivity : 0 < ∑ j : Fin 2, Real.exp (f t x j)).ne').sub
      (hf_diff x y)
  obtain ⟨hm1, hp1, hdiff, hchi0, hchi1⟩ := smooth_bifurcation_nerve_jump
  have h0_all : ∀ x ∈ K, ∃ c, x ∈ strictWinnerSet f (-1) c := fun x hx => ⟨0, hm1 x hx⟩
  have h1_all : ∀ x ∈ K, ∃ c, x ∈ strictWinnerSet f 1 c := fun x hx => ⟨1, hp1 x hx⟩
  have hbar := mandatory_cech_nerve_bifurcation_barrier (by norm_num) f (fun s => 2 * s - 1) K U
    (fun x _ c => ((hf_diff x c).continuous.comp ((continuous_const.mul continuous_id).sub continuous_const)).continuousOn)
    (by rw [show (2 : ℝ) * 0 - 1 = -1 by norm_num]; exact h0_all)
    (by rw [show (2 : ℝ) * 1 - 1 = 1 by norm_num]; exact h1_all)
    ⟨1, Finset.univ, by rw [show (2 : ℝ) * 0 - 1 = -1 by norm_num, show (2 : ℝ) * 1 - 1 = 1 by norm_num]; exact hdiff⟩
  exact ⟨f, K, U, hf_diff, hce_diff, h0_all, h1_all, hdiff, hchi0, hchi1, by rw [hchi0, hchi1]; norm_num, hbar⟩

/-- **Bridge to `ChainOfThoughtRDTExpansion`:** Single-step 1-layer ReLU emulation of `T`-step
dyadic 1-bit CoT requires exponential width `2^T - 1 ≤ m + 1`. -/
theorem cot_width_vs_horizon_emergence_bridge {T m : ℕ} (hT : 1 ≤ T)
    (c u : ℝ) (a w b : Fin m → ℝ)
    (hmatch : ∀ k : Fin (2 ^ T),
      let out := (arRollout dyadicCoTStep dyadicCoTPolicy T (dyadicMid T k.val)) ⟨T - 1, by omega⟩
      (out = true → 0 < relu1DSkip c u a w b (dyadicMid T k.val)) ∧
      (out = false → relu1DSkip c u a w b (dyadicMid T k.val) < 0)) :
    2 ^ T - 1 ≤ m + 1 :=
  cot_exponential_relu_width_separation hT c u a w b hmatch

end SmoothLossToSharpEmergence

end

end AtlasWhitebox.Training.ScaleCapacityEmergenceLaw
