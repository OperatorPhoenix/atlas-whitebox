import Mathlib

/-!
# Multi-Step Steered Rollout: Transient Basin Snap-Back vs. Persistent Lock-In

Defines `transientRollout` and `persistentRollout` for autoregressive contractive dynamics, proves
exponential basin snap-back and margin recovery under transient steering, establishes Banach-fixed-point
convergence to a shifted attractor under persistent steering, proves the exact `(1 - ρ)⁻¹` geometric
amplification formula and lock-in threshold, and exhibits a sharp transient-vs-persistent witness.
-/

namespace AtlasWhitebox.Editing.SecondOrderPearceNullspaceControl

set_option autoImplicit false

open Filter Topology Metric

noncomputable section

section MultiStepRollout

variable {E : Type*} [NormedAddCommGroup E]

/-- Transient (step-1-only) steered rollout: inject `u` once at `t = 0`, then iterate unsteered `step`. -/
def transientRollout (step : E → E) (x₀ u : E) (t : ℕ) : E :=
  step^[t] (x₀ + u)

/-- Persistent steered rollout: inject `u` at every autoregressive step `z ↦ step z + u`. -/
def persistentRollout (step : E → E) (u x₀ : E) (t : ℕ) : E :=
  (fun z => step z + u)^[t] x₀

private theorem tendsto_of_geom_decay {f : ℕ → E} {xStar : E} {ρ C : ℝ}
    (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (hdec : ∀ t : ℕ, ‖f t - xStar‖ ≤ ρ ^ t * C) :
    Tendsto f atTop (nhds xStar) := by
  have hbound : Tendsto (fun t : ℕ => ρ ^ t * C) atTop (nhds 0) := by
    simpa only [zero_mul] using (tendsto_pow_atTop_nhds_zero_of_lt_one hρ0 hρ1).mul_const C
  exact tendsto_iff_norm_sub_tendsto_zero.mpr (squeeze_zero (fun _ => norm_nonneg _) hdec hbound)

/-- **Basin Invariance & Exponential Decay Under Transient Steering:**
If `step` fixes `xStar` and is `ρ`-contractive (`0 ≤ ρ < 1`) on `closedBall xStar R`, then ANY
transiently nudged state `x₀ + u ∈ closedBall xStar R` remains trapped inside the basin and decays
exponentially toward `xStar` at rate `ρ^t`! -/
theorem transient_rollout_mem_basin_and_exp_decay (step : E → E) (xStar : E)
    (hfix : step xStar = xStar) {R ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hcontr : ∀ x ∈ Metric.closedBall xStar R, ∀ y ∈ Metric.closedBall xStar R,
      ‖step x - step y‖ ≤ ρ * ‖x - y‖)
    {x₀ u : E} (hinit : x₀ + u ∈ Metric.closedBall xStar R) :
    ∀ t : ℕ,
      transientRollout step x₀ u t ∈ Metric.closedBall xStar R ∧
        ‖transientRollout step x₀ u t - xStar‖ ≤ ρ ^ t * ‖x₀ + u - xStar‖ := by
  have hinit_le : ‖x₀ + u - xStar‖ ≤ R := by simpa [Metric.mem_closedBall, dist_eq_norm] using hinit
  have hxStar_mem : xStar ∈ Metric.closedBall xStar R := Metric.mem_closedBall_self (le_trans (norm_nonneg _) hinit_le)
  intro t
  induction t with
  | zero => simp [transientRollout, hinit]
  | succ k ih =>
    unfold transientRollout at ih ⊢; rw [Function.iterate_succ_apply']
    have hstep : ‖step (step^[k] (x₀ + u)) - xStar‖ ≤ ρ * ‖step^[k] (x₀ + u) - xStar‖ := by
      simpa only [hfix] using hcontr (step^[k] (x₀ + u)) ih.1 xStar hxStar_mem
    have hdecay : ‖step (step^[k] (x₀ + u)) - xStar‖ ≤ ρ ^ (k + 1) * ‖x₀ + u - xStar‖ := calc
      ‖step (step^[k] (x₀ + u)) - xStar‖ ≤ ρ * ‖step^[k] (x₀ + u) - xStar‖ := hstep
      _ ≤ ρ * (ρ ^ k * ‖x₀ + u - xStar‖) := mul_le_mul_of_nonneg_left ih.2 hρ0
      _ = ρ ^ (k + 1) * ‖x₀ + u - xStar‖ := by rw [pow_succ']; ring
    refine ⟨?_, hdecay⟩
    rw [Metric.mem_closedBall, dist_eq_norm]
    exact hdecay.trans ((mul_le_mul (pow_le_one₀ hρ0 hρ1.le) hinit_le (norm_nonneg _) zero_le_one).trans (one_mul R).le)

/-- **Exact Exponential Basin Snap-Back (`Tendsto` to `xStar`):**
Any transient steering impulse inside the contractive basin converges to the unsteered attractor
`xStar` as `t → ∞`! -/
theorem transient_rollout_exponential_snapback (step : E → E) (xStar : E)
    (hfix : step xStar = xStar) {R ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hcontr : ∀ x ∈ Metric.closedBall xStar R, ∀ y ∈ Metric.closedBall xStar R,
      ‖step x - step y‖ ≤ ρ * ‖x - y‖)
    {x₀ u : E} (hinit : x₀ + u ∈ Metric.closedBall xStar R) :
    (∀ t : ℕ, ‖transientRollout step x₀ u t - xStar‖ ≤ ρ ^ t * ‖x₀ + u - xStar‖) ∧
      Tendsto (fun t : ℕ => transientRollout step x₀ u t) atTop (nhds xStar) :=
  have hdec := fun t => (transient_rollout_mem_basin_and_exp_decay step xStar hfix hρ0 hρ1 hcontr hinit t).2
  ⟨hdec, tendsto_of_geom_decay hρ0 hρ1 hdec⟩

/-- **Transient Snap-Back Margin Recovery:**
If the unsteered attractor `xStar` carries positive `L`-Lipschitz margin `0 < M xStar`, then
for EVERY step `t` with `ρ^t * ‖x₀ + u - xStar‖ < M xStar / L`, the transiently steered trajectory
strictly recovers `0 < M (transientRollout step x₀ u t)`! -/
theorem transient_snapback_margin_recovery (step : E → E) (xStar : E)
    (hfix : step xStar = xStar) {R ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hcontr : ∀ x ∈ Metric.closedBall xStar R, ∀ y ∈ Metric.closedBall xStar R,
      ‖step x - step y‖ ≤ ρ * ‖x - y‖)
    {x₀ u : E} (hinit : x₀ + u ∈ Metric.closedBall xStar R)
    {M : E → ℝ} {L : ℝ} (hL : 0 < L)
    (hLip : ∀ a b : E, |M a - M b| ≤ L * ‖a - b‖)
    {t : ℕ} (ht : ρ ^ t * ‖x₀ + u - xStar‖ < M xStar / L) :
    0 < M (transientRollout step x₀ u t) := by
  have hdev := (hLip _ _).trans (mul_le_mul_of_nonneg_left
    (transient_rollout_mem_basin_and_exp_decay step xStar hfix hρ0 hρ1 hcontr hinit t).2 hL.le)
  linarith [(abs_le.mp hdev).1, (lt_div_iff₀ hL).mp ht]

/-- **Persistent Steering Unique Shifted Attractor & Convergence (Banach Fixed Point):**
For any globally `ρ`-contractive `step : E → E` (`0 ≤ ρ < 1`) on a Banach space `E`, persistent
steering `z ↦ step z + u` has a UNIQUE shifted fixed point `xStar_u` (`step xStar_u + u = xStar_u`)
to which `persistentRollout step u x₀ t` converges at rate `ρ^t` from every initial state `x₀`! -/
theorem persistent_rollout_unique_attractor_and_convergence [CompleteSpace E]
    (step : E → E) {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hcontr : ∀ x y : E, ‖step x - step y‖ ≤ ρ * ‖x - y‖) (u : E) :
    ∃ xStar_u : E,
      step xStar_u + u = xStar_u ∧
      (∀ z : E, step z + u = z → z = xStar_u) ∧
      ∀ x₀ : E,
        (∀ t : ℕ, ‖persistentRollout step u x₀ t - xStar_u‖ ≤ ρ ^ t * ‖x₀ - xStar_u‖) ∧
          Tendsto (fun t : ℕ => persistentRollout step u x₀ t) atTop (nhds xStar_u) := by
  let g : E → E := fun z => step z + u
  have hg_contr : ∀ a b : E, ‖g a - g b‖ ≤ ρ * ‖a - b‖ := fun a b => by
    rw [show g a - g b = step a - step b by dsimp only [g]; abel]; exact hcontr a b
  have hContr_g : ContractingWith ⟨ρ, hρ0⟩ g :=
    ⟨hρ1, LipschitzWith.of_dist_le_mul fun a b => by
      rw [dist_eq_norm, dist_eq_norm]; exact hg_contr a b⟩
  obtain ⟨xStar_u, hfix, _, _⟩ := hContr_g.exists_fixedPoint 0 (edist_ne_top 0 (g 0))
  have huniq : ∀ z : E, g z = z → z = xStar_u := fun z hz => by
    have hle : ‖z - xStar_u‖ ≤ ρ * ‖z - xStar_u‖ := by
      have h := hg_contr z xStar_u; rw [hz, hfix] at h; exact h
    exact sub_eq_zero.mp (norm_eq_zero.mp (by nlinarith [norm_nonneg (z - xStar_u)]))
  refine ⟨xStar_u, hfix, huniq, fun x₀ => ?_⟩
  have hdec : ∀ t : ℕ, ‖persistentRollout step u x₀ t - xStar_u‖ ≤ ρ ^ t * ‖x₀ - xStar_u‖ := fun t => by
    induction t with
    | zero => simp [persistentRollout]
    | succ k ih =>
      unfold persistentRollout at ih ⊢; rw [Function.iterate_succ_apply']
      have hstep : ‖g (g^[k] x₀) - xStar_u‖ ≤ ρ * ‖g^[k] x₀ - xStar_u‖ := by
        have h := hg_contr (g^[k] x₀) xStar_u; rw [hfix] at h; exact h
      calc ‖g (g^[k] x₀) - xStar_u‖ ≤ ρ * ‖g^[k] x₀ - xStar_u‖ := hstep
        _ ≤ ρ * (ρ ^ k * ‖x₀ - xStar_u‖) := mul_le_mul_of_nonneg_left ih hρ0
        _ = ρ ^ (k + 1) * ‖x₀ - xStar_u‖ := by rw [pow_succ']; ring
  exact ⟨hdec, tendsto_of_geom_decay hρ0 hρ1 hdec⟩

/-- **Exact Closed-Form Geometric Amplification of Persistent Steering (`step(z) = ρ • z + c`):**
Under persistent steering `u`, the trajectory obeys:
`persistentRollout (fun z => ρ • z + c) u x₀ t = ρ^t • (x₀ - x*) + x* + ((1 - ρ^t) / (1 - ρ)) • u`,
amplifying the steady-state displacement by the exact geometric multiplier `1 / (1 - ρ)`! -/
theorem persistent_linear_contraction_exact_formula [NormedSpace ℝ E]
    {ρ : ℝ} (hρ1 : ρ < 1) (c u x₀ : E) (t : ℕ) :
    persistentRollout (fun z => ρ • z + c) u x₀ t =
      ρ ^ t • (x₀ - (1 - ρ)⁻¹ • c) + (1 - ρ)⁻¹ • c + ((1 - ρ ^ t) / (1 - ρ)) • u := by
  have h1ρ : 1 - ρ ≠ 0 := (sub_pos.mpr hρ1).ne'
  induction t with
  | zero => simp [persistentRollout]
  | succ k ih =>
    unfold persistentRollout at ih ⊢; rw [Function.iterate_succ_apply', ih]; dsimp only
    have hc_coeff : ρ * (1 - ρ)⁻¹ + 1 = (1 - ρ)⁻¹ := by field_simp [h1ρ]; ring
    have hu_coeff : ρ * ((1 - ρ ^ k) / (1 - ρ)) + 1 = (1 - ρ ^ (k + 1)) / (1 - ρ) := by
      rw [pow_succ']; field_simp [h1ρ]; ring
    rw [smul_add, smul_add, smul_smul, smul_smul, smul_smul, ← pow_succ']
    calc ρ ^ (k + 1) • (x₀ - (1 - ρ)⁻¹ • c) + (ρ * (1 - ρ)⁻¹) • c +
          (ρ * ((1 - ρ ^ k) / (1 - ρ))) • u + c + u
        = ρ ^ (k + 1) • (x₀ - (1 - ρ)⁻¹ • c) + (ρ * (1 - ρ)⁻¹ + 1) • c +
          (ρ * ((1 - ρ ^ k) / (1 - ρ)) + 1) • u := by rw [add_smul, add_smul, one_smul, one_smul]; abel
      _ = ρ ^ (k + 1) • (x₀ - (1 - ρ)⁻¹ • c) + (1 - ρ)⁻¹ • c + ((1 - ρ ^ (k + 1)) / (1 - ρ)) • u := by
          rw [hc_coeff, hu_coeff]

/-- Exact convergence of persistent steering on `step(z) = ρ • z + c` to the `(1 - ρ)⁻¹`-amplified
attractor `(1 - ρ)⁻¹ • c + (1 - ρ)⁻¹ • u`. -/
theorem persistent_linear_contraction_tendsto_shifted [NormedSpace ℝ E]
    {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (c u x₀ : E) :
    Tendsto (fun t : ℕ => persistentRollout (fun z => ρ • z + c) u x₀ t) atTop
      (nhds ((1 - ρ)⁻¹ • c + (1 - ρ)⁻¹ • u)) := by
  have hpow := tendsto_pow_atTop_nhds_zero_of_lt_one hρ0 hρ1
  have hterm1 : Tendsto (fun t : ℕ => ρ ^ t • (x₀ - (1 - ρ)⁻¹ • c)) atTop (nhds 0) := by
    simpa only [zero_smul] using hpow.smul_const (x₀ - (1 - ρ)⁻¹ • c)
  have hcoeff : Tendsto (fun t : ℕ => (1 - ρ ^ t) / (1 - ρ)) atTop (nhds (1 - ρ)⁻¹) := by
    simpa only [sub_zero, one_div] using ((tendsto_const_nhds (x := (1 : ℝ))).sub hpow).div_const (1 - ρ)
  have hsum := (hterm1.add (tendsto_const_nhds (x := (1 - ρ)⁻¹ • c))).add (hcoeff.smul_const u)
  simp only [zero_add] at hsum
  exact hsum.congr fun t => (persistent_linear_contraction_exact_formula hρ1 c u x₀ t).symm

/-- **Persistent Lock-In Threshold (`(1 - ρ)`-Fold Smaller Amplitude Than Single-Step Flip!):**
For linear readout `⟨w_target, z⟩ + b` on `step(z) = ρ • z + c` (`0 ≤ ρ < 1`), persistent steering
by `α • s` (`⟨w_target, s⟩ > 0`) permanently locks in `0 < ⟨w_target, persistentRollout ... t⟩ + b`
for all sufficiently large `t` whenever `α > (1 - ρ) * (-⟨w_target, x*⟩ - b) / ⟨w_target, s⟩`! -/
theorem persistent_linear_contraction_lockin_threshold [InnerProductSpace ℝ E]
    {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (c w_target s x₀ : E) (b α : ℝ)
    (hgain : 0 < inner ℝ w_target s)
    (hamp : (1 - ρ) * (-inner ℝ w_target ((1 - ρ)⁻¹ • c) - b) / inner ℝ w_target s < α) :
    ∀ᶠ t in atTop,
      0 < inner ℝ w_target (persistentRollout (fun z => ρ • z + c) (α • s) x₀ t) + b := by
  have h1ρ : 0 < 1 - ρ := sub_pos.mpr hρ1
  have hlim_val : Tendsto (fun t : ℕ => inner ℝ w_target (persistentRollout (fun z => ρ • z + c) (α • s) x₀ t) + b)
      atTop (nhds (inner ℝ w_target ((1 - ρ)⁻¹ • c + (1 - ρ)⁻¹ • (α • s)) + b)) :=
    ((continuous_const.inner continuous_id).add continuous_const).continuousAt.tendsto.comp
      (persistent_linear_contraction_tendsto_shifted hρ0 hρ1 c (α • s) x₀)
  have hlim_pos : 0 < inner ℝ w_target ((1 - ρ)⁻¹ • c + (1 - ρ)⁻¹ • (α • s)) + b := by
    rw [inner_add_right, real_inner_smul_right, real_inner_smul_right, real_inner_smul_right]
    have hmul := mul_lt_mul_of_pos_left ((div_lt_iff₀ hgain).mp hamp) (inv_pos.mpr h1ρ)
    rw [← mul_assoc, inv_mul_cancel₀ h1ρ.ne', one_mul, real_inner_smul_right] at hmul
    linarith
  exact hlim_val.eventually (Ioi_mem_nhds hlim_pos)

/-- **Sharp Transient Snap-Back vs. Persistent Lock-In Separation Witness:**
On `step(z) = (1/2) • z` on `ℝ`, with decision margin `M(z) = z - 3/2` (unsteered attractor `0`
has `M(0) = -3/2 < 0`), steering impulse `u = 1` at `x₀ = 0`:
1. **Transient (step-1-only) rollout** stays strictly negative for ALL `t` and snaps back to `0`
   (`M(transientRollout t) → -3/2 < 0`);
2. **Persistent rollout** at the EXACT SAME `u = 1` converges to `2`, crossing `3/2` and locking
   in strictly positive `0 < M(persistentRollout t)` for all `t ≥ 3`! -/
theorem transient_vs_persistent_sharp_separation :
    let step : ℝ → ℝ := fun z => (1 / 2 : ℝ) * z
    let M : ℝ → ℝ := fun z => z - 3 / 2
    (∀ t : ℕ, M (transientRollout step 0 1 t) < 0) ∧
    Tendsto (fun t : ℕ => M (transientRollout step 0 1 t)) atTop (nhds (-(3 / 2 : ℝ))) ∧
    (∀ t : ℕ, 3 ≤ t → 0 < M (persistentRollout step 1 0 t)) ∧
    Tendsto (fun t : ℕ => M (persistentRollout step 1 0 t)) atTop (nhds (1 / 2 : ℝ)) := by
  intro step M
  have htr_eq : ∀ t : ℕ, transientRollout step 0 1 t = (1 / 2 : ℝ) ^ t := fun t => by
    induction t with
    | zero => simp [transientRollout]
    | succ k ih => unfold transientRollout at ih ⊢; rw [Function.iterate_succ_apply', ih, pow_succ']
  have hper_eq : ∀ t : ℕ, persistentRollout step 1 0 t = 2 * (1 - (1 / 2 : ℝ) ^ t) := fun t => by
    have h := persistent_linear_contraction_exact_formula (E := ℝ) (by norm_num : (1 / 2 : ℝ) < 1) 0 1 0 t
    rw [show (fun z : ℝ => (1 / 2 : ℝ) • z + 0) = step from funext fun z => by simp [step, smul_eq_mul]] at h
    rw [h]; simp only [smul_eq_mul, mul_one]; ring
  have hpow := tendsto_pow_atTop_nhds_zero_of_lt_one (r := (1 / 2 : ℝ)) (by norm_num) (by norm_num)
  have hlim_tr : Tendsto (fun t : ℕ => (1 / 2 : ℝ) ^ t - 3 / 2) atTop (nhds (-(3 / 2 : ℝ))) := by
    simpa only [zero_sub] using hpow.sub (tendsto_const_nhds (x := (3 / 2 : ℝ)))
  have hlim_per : Tendsto (fun t : ℕ => 2 * (1 - (1 / 2 : ℝ) ^ t) - 3 / 2) atTop (nhds (1 / 2 : ℝ)) := by
    simpa only [show (2 : ℝ) * (1 - 0) - 3 / 2 = 1 / 2 by norm_num] using
      (((tendsto_const_nhds (x := (1 : ℝ))).sub hpow).const_mul 2).sub (tendsto_const_nhds (x := (3 / 2 : ℝ)))
  refine ⟨fun t => by dsimp only [M]; rw [htr_eq t]; linarith [pow_le_one₀ (n := t) (a := (1 / 2 : ℝ)) (by norm_num) (by norm_num)],
    hlim_tr.congr fun t => by dsimp only [M]; rw [htr_eq t],
    fun t ht => by
      dsimp only [M]; rw [hper_eq t]
      have hle : (1 / 2 : ℝ) ^ t ≤ (1 / 2 : ℝ) ^ 3 := pow_le_pow_of_le_one (by norm_num) (by norm_num) ht
      norm_num at hle; linarith,
    hlim_per.congr fun t => by dsimp only [M]; rw [hper_eq t]⟩

end MultiStepRollout

end
end AtlasWhitebox.Editing.SecondOrderPearceNullspaceControl
