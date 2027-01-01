import Mathlib
import SequenceOptim.Training.ChinchillaScalingComputeOptimality
import AtlasWhitebox.Training.ScaleCapacityEmergenceLaw.CapacityInducedEmergence
import AtlasWhitebox.Training.ScaleCapacityEmergenceLaw.SmoothLossToSharpEmergence

/-!
# Compute-Optimal Emergence Scaling Threshold

Power-law per-token error `ε(N) = C N^{-α}`, Bernoulli emergence scale `N*(T, δ) = (C T / δ)^{1/α}`,
exact sharp biconditional `exact_emergence_scale_iff`, converse exponential failure wall
`emergence_failure_wall_below_scale`, two-sided sandwich `emergence_threshold_sandwich`, horizon
scaling, Chinchilla compute-budget bridge (`chinchilla_compute_for_emergence_threshold`), and
non-vacuity witness (`scale_capacity_emergence_nonvacuous_witness`).
-/

set_option autoImplicit false

namespace AtlasWhitebox.Training.ScaleCapacityEmergenceLaw

open AtlasWhitebox.Superposition.TropicalPiecewiseLinearRegions
open AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall
open SequenceOptim.Training.ChinchillaScalingComputeOptimality

noncomputable section

section EmergenceScalingThreshold

/-- Smooth power-law per-token error curve `ε(N) = C * N^{-α}`. -/
def powerLawErr (C α N : ℝ) : ℝ :=
  C * N ^ (-α)

/-- Bernoulli critical parameter scale `N*(T, δ) = (C * T / δ)^{1 / α}`. -/
def emergenceScaleThreshold (C α δ : ℝ) (T : ℕ) : ℝ :=
  (C * (T : ℝ) / δ) ^ (1 / α)

/-- Exact sharp `iff` emergence scale `N_exact*(T, δ) = (C / (1 - (1 - δ)^{1 / T}))^{1 / α}`. -/
def exactEmergenceScale (C α δ : ℝ) (T : ℕ) : ℝ :=
  (C / (1 - (1 - δ) ^ ((1 : ℝ) / (T : ℝ)))) ^ (1 / α)

/-- Exponential lower-bound failure wall `N_fail(T, δ) = (C * T / (-log (1 - δ)))^{1 / α}`. -/
def failureWallScale (C α δ : ℝ) (T : ℕ) : ℝ :=
  (C * (T : ℝ) / (-Real.log (1 - δ))) ^ (1 / α)

/-- Elementary exponential upper bound `(1 - ε)^T ≤ exp(-T * ε)` for `ε ≤ 1`. -/
theorem one_sub_pow_le_exp {ε : ℝ} (hε1 : ε ≤ 1) (T : ℕ) :
    (1 - ε) ^ T ≤ Real.exp (-(T : ℝ) * ε) := by
  calc (1 - ε) ^ T ≤ (Real.exp (-ε)) ^ T :=
        pow_le_pow_left₀ (by linarith) (by linarith [Real.add_one_le_exp (-ε)]) T
    _ = Real.exp ((T : ℝ) * (-ε)) := (Real.exp_nat_mul (-ε) T).symm
    _ = Real.exp (-(T : ℝ) * ε) := by ring_nf

/-- Exact power-law inversion equivalence: `powerLawErr C α N ≤ r ↔ (C / r)^{1 / α} ≤ N`. -/
theorem powerLawErr_le_iff_scale_ge {C α N r : ℝ}
    (hC : 0 < C) (hα : 0 < α) (hr : 0 < r) (hN : 0 < N) :
    powerLawErr C α N ≤ r ↔ (C / r) ^ (1 / α) ≤ N := by
  unfold powerLawErr
  have hCr : 0 < C / r := div_pos hC hr
  rw [Real.rpow_neg hN.le, ← div_eq_mul_inv, div_le_iff₀ (Real.rpow_pos_of_pos hN α), ← div_le_iff₀' hr]
  refine ⟨fun h => ?_, fun h => ?_⟩
  · have hpow := Real.rpow_le_rpow hCr.le h (by positivity : (0 : ℝ) ≤ 1 / α)
    rwa [← Real.rpow_mul hN.le, mul_one_div_cancel hα.ne', Real.rpow_one] at hpow
  · have hpow := Real.rpow_le_rpow (Real.rpow_pos_of_pos hCr _).le h hα.le
    rwa [← Real.rpow_mul hCr.le, one_div_mul_cancel hα.ne', Real.rpow_one] at hpow

/-- Strict power-law inversion equivalence: `r < powerLawErr C α N ↔ N < (C / r)^{1 / α}`. -/
theorem powerLawErr_gt_iff_scale_lt {C α N r : ℝ}
    (hC : 0 < C) (hα : 0 < α) (hr : 0 < r) (hN : 0 < N) :
    r < powerLawErr C α N ↔ N < (C / r) ^ (1 / α) := by
  rw [← not_le, ← not_le]
  exact not_congr (powerLawErr_le_iff_scale_ge hC hα hr hN)

/-- Strict antitone decay of `powerLawErr C α N` in parameter scale `N > 0`. -/
theorem powerLawErr_strictAnti_N {C α N₁ N₂ : ℝ}
    (hC : 0 < C) (hα : 0 < α) (hN₁ : 0 < N₁) (hlt : N₁ < N₂) :
    powerLawErr C α N₂ < powerLawErr C α N₁ := by
  unfold powerLawErr
  rw [Real.rpow_neg hN₁.le, Real.rpow_neg (lt_trans hN₁ hlt).le, ← div_eq_mul_inv, ← div_eq_mul_inv]
  exact div_lt_div_of_pos_left hC (Real.rpow_pos_of_pos hN₁ α) (Real.rpow_lt_rpow hN₁.le hlt hα)

/-- **Emergence Scaling Threshold Sufficiency (`N ≥ (C T / δ)^{1/α}`):**
Guarantees `0 < ε(N) ≤ δ/T ≤ 1`, `T * ε(N) ≤ δ`, and `1 - δ ≤ trajSuccess (ε(N)) T`. -/
theorem emergence_scale_threshold_sufficient {C α δ N : ℝ} {T : ℕ}
    (hC : 0 < C) (hα : 0 < α) (hδ0 : 0 < δ) (hδ1 : δ ≤ 1) (hT : 1 ≤ T)
    (hN : emergenceScaleThreshold C α δ T ≤ N) :
    0 < powerLawErr C α N ∧
      powerLawErr C α N ≤ δ / (T : ℝ) ∧
      powerLawErr C α N ≤ 1 ∧
      (T : ℝ) * powerLawErr C α N ≤ δ ∧
      1 - δ ≤ trajSuccess (powerLawErr C α N) T := by
  have hT_pos : (0 : ℝ) < (T : ℝ) := by exact_mod_cast hT
  have hN_pos : 0 < N := lt_of_lt_of_le (Real.rpow_pos_of_pos (div_pos (mul_pos hC hT_pos) hδ0) _) hN
  have herr_pos : 0 < powerLawErr C α N := mul_pos hC (Real.rpow_pos_of_pos hN_pos _)
  have herr_le : powerLawErr C α N ≤ δ / (T : ℝ) := by
    rw [powerLawErr_le_iff_scale_ge hC hα (div_pos hδ0 hT_pos) hN_pos,
      show C / (δ / (T : ℝ)) = C * (T : ℝ) / δ by field_simp [hT_pos.ne', hδ0.ne']]
    exact hN
  have herr_le1 : powerLawErr C α N ≤ 1 :=
    le_trans herr_le ((div_le_one hT_pos).mpr (le_trans hδ1 (by exact_mod_cast hT)))
  have hT_mul : (T : ℝ) * powerLawErr C α N ≤ δ := by
    simpa [mul_div_cancel₀ δ hT_pos.ne'] using mul_le_mul_of_nonneg_left herr_le hT_pos.le
  exact ⟨herr_pos, herr_le, herr_le1, hT_mul,
    by unfold trajSuccess; linarith [bernoulli_one_sub_pow_ge herr_pos.le herr_le1 T]⟩

/-- **Sharp Exact Biconditional (`1 - δ ≤ (1 - ε(N))^T ↔ N ≥ N_exact*`).** -/
theorem exact_emergence_scale_iff {C α δ N : ℝ} {T : ℕ}
    (hC : 0 < C) (hα : 0 < α) (hδ0 : 0 < δ) (hδ1 : δ < 1) (hT : 1 ≤ T)
    (hN0 : 0 < N) (herr1 : powerLawErr C α N ≤ 1) :
    1 - δ ≤ trajSuccess (powerLawErr C α N) T ↔ exactEmergenceScale C α δ T ≤ N := by
  have hT_pos : (0 : ℝ) < (T : ℝ) := by exact_mod_cast hT
  have h1δ_pos : 0 < 1 - δ := by linarith
  have hcrit_pos : 0 < 1 - (1 - δ) ^ ((1 : ℝ) / (T : ℝ)) := by
    linarith [Real.rpow_lt_one h1δ_pos.le (show 1 - δ < 1 by linarith) (by positivity : (0 : ℝ) < 1 / (T : ℝ))]
  have hstep1 : 1 - δ ≤ trajSuccess (powerLawErr C α N) T ↔
      (1 - δ) ^ ((1 : ℝ) / (T : ℝ)) ≤ 1 - powerLawErr C α N := by
    unfold trajSuccess
    refine ⟨fun h => ?_, fun h => ?_⟩
    · have hpow := Real.rpow_le_rpow h1δ_pos.le h (by positivity : (0 : ℝ) ≤ 1 / (T : ℝ))
      rwa [← Real.rpow_natCast, ← Real.rpow_mul (by linarith), mul_one_div_cancel hT_pos.ne',
        Real.rpow_one] at hpow
    · have hpow := Real.rpow_le_rpow (Real.rpow_pos_of_pos h1δ_pos _).le h hT_pos.le
      rwa [← Real.rpow_mul h1δ_pos.le, one_div_mul_cancel hT_pos.ne', Real.rpow_one,
        Real.rpow_natCast] at hpow
  rw [hstep1, show ((1 - δ) ^ ((1 : ℝ) / (T : ℝ)) ≤ 1 - powerLawErr C α N ↔
      powerLawErr C α N ≤ 1 - (1 - δ) ^ ((1 : ℝ) / (T : ℝ))) from ⟨fun h => by linarith, fun h => by linarith⟩]
  exact powerLawErr_le_iff_scale_ge hC hα hcrit_pos hN0

/-- **Converse Emergence Failure Wall (`N < N_fail(T, δ) ⇒ (1 - ε(N))^T < 1 - δ`).** -/
theorem emergence_failure_wall_below_scale {C α δ N : ℝ} {T : ℕ}
    (hC : 0 < C) (hα : 0 < α) (hδ0 : 0 < δ) (hδ1 : δ < 1) (hT : 1 ≤ T)
    (hN0 : 0 < N) (herr1 : powerLawErr C α N ≤ 1)
    (hN_lt : N < failureWallScale C α δ T) :
    trajSuccess (powerLawErr C α N) T < 1 - δ := by
  have hT_pos : (0 : ℝ) < (T : ℝ) := by exact_mod_cast hT
  have h1δ_pos : 0 < 1 - δ := by linarith
  have hneglog_pos : 0 < -Real.log (1 - δ) := by linarith [Real.log_neg h1δ_pos (by linarith : 1 - δ < 1)]
  have herr_gt : (-Real.log (1 - δ)) / (T : ℝ) < powerLawErr C α N := by
    rw [powerLawErr_gt_iff_scale_lt hC hα (div_pos hneglog_pos hT_pos) hN0,
      show C / ((-Real.log (1 - δ)) / (T : ℝ)) = C * (T : ℝ) / (-Real.log (1 - δ)) by
        field_simp [hT_pos.ne', hneglog_pos.ne']]
    exact hN_lt
  have hT_gt : -Real.log (1 - δ) < (T : ℝ) * powerLawErr C α N := by
    simpa [mul_div_cancel₀ _ hT_pos.ne'] using mul_lt_mul_of_pos_left herr_gt hT_pos
  have hexp_lt : Real.exp (-(T : ℝ) * powerLawErr C α N) < 1 - δ := by
    simpa [Real.exp_log h1δ_pos] using Real.exp_lt_exp.mpr (show -(T : ℝ) * powerLawErr C α N < Real.log (1 - δ) by linarith)
  exact lt_of_le_of_lt (one_sub_pow_le_exp herr1 T) hexp_lt

/-- **Tight Two-Sided Scale Sandwich (`N_fail ≤ N_exact* ≤ N*`).** -/
theorem emergence_threshold_sandwich {C α δ : ℝ} {T : ℕ}
    (hC : 0 < C) (hα : 0 < α) (hδ0 : 0 < δ) (hδ1 : δ < 1) (hT : 1 ≤ T) :
    failureWallScale C α δ T ≤ exactEmergenceScale C α δ T ∧
      exactEmergenceScale C α δ T ≤ emergenceScaleThreshold C α δ T := by
  have hT_pos : (0 : ℝ) < (T : ℝ) := by exact_mod_cast hT
  have h1δ_pos : 0 < 1 - δ := by linarith
  have hneglog_pos : 0 < -Real.log (1 - δ) := by linarith [Real.log_neg h1δ_pos (by linarith : 1 - δ < 1)]
  set ε₀ : ℝ := 1 - (1 - δ) ^ ((1 : ℝ) / (T : ℝ))
  have hε₀_pos : 0 < ε₀ := by linarith [Real.rpow_lt_one h1δ_pos.le (by linarith : 1 - δ < 1) (by positivity : (0 : ℝ) < 1 / (T : ℝ))]
  have hε₀_le1 : ε₀ ≤ 1 := by linarith [Real.rpow_nonneg h1δ_pos.le ((1 : ℝ) / (T : ℝ))]
  have hpow_eq : (1 - ε₀) ^ T = 1 - δ := by
    rw [show 1 - ε₀ = (1 - δ) ^ ((1 : ℝ) / (T : ℝ)) by dsimp [ε₀]; ring,
      ← Real.rpow_natCast, ← Real.rpow_mul h1δ_pos.le, one_div_mul_cancel hT_pos.ne', Real.rpow_one]
  have hε₀_le_neglog : ε₀ ≤ (-Real.log (1 - δ)) / (T : ℝ) := by
    have hlog := Real.log_le_log h1δ_pos (hpow_eq ▸ one_sub_pow_le_exp hε₀_le1 T)
    rw [Real.log_exp] at hlog; exact (le_div_iff₀ hT_pos).mpr (by linarith)
  have hδT_le_ε₀ : δ / (T : ℝ) ≤ ε₀ := by
    have hδT_le1 : δ / (T : ℝ) ≤ 1 := (div_le_one hT_pos).mpr (le_trans hδ1.le (by exact_mod_cast hT))
    have hbern := bernoulli_one_sub_pow_ge (div_nonneg hδ0.le hT_pos.le) hδT_le1 T
    rw [mul_div_cancel₀ δ hT_pos.ne'] at hbern
    have hpow := Real.rpow_le_rpow h1δ_pos.le hbern (by positivity : (0 : ℝ) ≤ 1 / (T : ℝ))
    rw [← Real.rpow_natCast, ← Real.rpow_mul (by linarith), mul_one_div_cancel hT_pos.ne', Real.rpow_one] at hpow
    dsimp [ε₀]; linarith
  refine ⟨Real.rpow_le_rpow (by positivity) ?_ (by positivity),
    Real.rpow_le_rpow (by positivity) ?_ (by positivity)⟩
  · rw [show C * (T : ℝ) / (-Real.log (1 - δ)) = C / ((-Real.log (1 - δ)) / (T : ℝ)) by field_simp [hT_pos.ne', hneglog_pos.ne']]
    exact div_le_div_of_nonneg_left hC.le hε₀_pos hε₀_le_neglog
  · rw [show C * (T : ℝ) / δ = C / (δ / (T : ℝ)) by field_simp [hT_pos.ne', hδ0.ne']]
    exact div_le_div_of_nonneg_left hC.le (div_pos hδ0 hT_pos) hδT_le_ε₀

/-- **Horizon & Tolerance Scaling Laws of `emergenceScaleThreshold`.** -/
theorem emergenceScaleThreshold_horizon_scaling {C α δ : ℝ} (hC : 0 < C) (hα : 0 < α)
    (hδ : 0 < δ) :
    (∀ (k T : ℕ), 1 ≤ k → 1 ≤ T →
      emergenceScaleThreshold C α δ (k * T) =
        (k : ℝ) ^ (1 / α) * emergenceScaleThreshold C α δ T) ∧
    (∀ {T₁ T₂ : ℕ}, 1 ≤ T₁ → T₁ < T₂ →
      emergenceScaleThreshold C α δ T₁ < emergenceScaleThreshold C α δ T₂) ∧
    (∀ {δ₁ δ₂ : ℝ} {T : ℕ}, 0 < δ₁ → δ₁ < δ₂ → 1 ≤ T →
      emergenceScaleThreshold C α δ₂ T < emergenceScaleThreshold C α δ₁ T) := by
  refine ⟨fun k T _ _ => ?_, fun _ hlt => ?_, fun {δ₁ δ₂ T} hδ₁ hlt hT => ?_⟩
  · unfold emergenceScaleThreshold
    rw [show C * ((k * T : ℕ) : ℝ) / δ = (k : ℝ) * (C * (T : ℝ) / δ) by push_cast; ring,
      Real.mul_rpow (by positivity) (by positivity)]
  · exact Real.rpow_lt_rpow (by positivity)
      (div_lt_div_of_pos_right (mul_lt_mul_of_pos_left (by exact_mod_cast hlt) hC) hδ) (by positivity)
  · have hT_pos : (0 : ℝ) < (T : ℝ) := by exact_mod_cast hT
    exact Real.rpow_lt_rpow (div_nonneg (mul_nonneg hC.le hT_pos.le) (lt_trans hδ₁ hlt).le)
      (div_lt_div_of_pos_left (mul_pos hC hT_pos) hδ₁ hlt) (by positivity)

/-- **Compute-Optimal Emergence Compute Budget (Bridge to `ChinchillaScalingComputeOptimality`):**
Achieving `emergenceScaleThreshold ≤ chinchillaOptN` is equivalent to exceeding the explicit
Chinchilla compute budget `κ ((β_c B)/(α_c A))^{1/β_c} (C T / δ)^{(α_c + β_c)/(α β_c)} ≤ C_comp`. -/
theorem chinchilla_compute_for_emergence_threshold
    {A B α_c β_c κ C_comp C α δ : ℝ} {T : ℕ}
    (hA : 0 < A) (hB : 0 < B) (hαc : 0 < α_c) (hβc : 0 < β_c)
    (hκ : 0 < κ) (hCcomp : 0 < C_comp)
    (hC : 0 < C) (hα : 0 < α) (hδ0 : 0 < δ) (hδ1 : δ ≤ 1) (hT : 1 ≤ T) :
    (emergenceScaleThreshold C α δ T ≤ chinchillaOptN A B α_c β_c κ C_comp ↔
      κ * ((β_c * B) / (α_c * A)) ^ (1 / β_c) *
          (C * (T : ℝ) / δ) ^ ((α_c + β_c) / (α * β_c)) ≤ C_comp) ∧
    (κ * ((β_c * B) / (α_c * A)) ^ (1 / β_c) *
        (C * (T : ℝ) / δ) ^ ((α_c + β_c) / (α * β_c)) ≤ C_comp →
      1 - δ ≤ trajSuccess (powerLawErr C α (chinchillaOptN A B α_c β_c κ C_comp)) T) := by
  have hT_pos : (0 : ℝ) < (T : ℝ) := by exact_mod_cast hT
  have hαβ : 0 < α_c + β_c := by linarith
  have hCTδ : 0 < C * (T : ℝ) / δ := div_pos (mul_pos hC hT_pos) hδ0
  have h1 : 0 < α_c * A := mul_pos hαc hA
  have h2 : 0 < β_c * B := mul_pos hβc hB
  have hLHS_pos : 0 < emergenceScaleThreshold C α δ T := Real.rpow_pos_of_pos hCTδ _
  have hRHS_pos : 0 < chinchillaOptN A B α_c β_c κ C_comp := chinchillaOptN_pos hA hB hαc hβc hκ hCcomp
  have hBud_pos : 0 < κ * ((β_c * B) / (α_c * A)) ^ (1 / β_c) * (C * (T : ℝ) / δ) ^ ((α_c + β_c) / (α * β_c)) :=
    mul_pos (mul_pos hκ (Real.rpow_pos_of_pos (div_pos h2 h1) _)) (Real.rpow_pos_of_pos hCTδ _)
  have hiff : emergenceScaleThreshold C α δ T ≤ chinchillaOptN A B α_c β_c κ C_comp ↔
      κ * ((β_c * B) / (α_c * A)) ^ (1 / β_c) * (C * (T : ℝ) / δ) ^ ((α_c + β_c) / (α * β_c)) ≤ C_comp := by
    rw [← Real.log_le_log_iff hLHS_pos hRHS_pos, ← Real.log_le_log_iff hBud_pos hCcomp]
    unfold emergenceScaleThreshold chinchillaOptN
    rw [Real.log_rpow hCTδ,
      Real.log_mul (Real.rpow_pos_of_pos (div_pos h1 h2) _).ne' (Real.rpow_pos_of_pos (div_pos hCcomp hκ) _).ne',
      Real.log_rpow (div_pos h1 h2), Real.log_rpow (div_pos hCcomp hκ),
      Real.log_div h1.ne' h2.ne', Real.log_div hCcomp.ne' hκ.ne',
      Real.log_mul (mul_pos hκ (Real.rpow_pos_of_pos (div_pos h2 h1) _)).ne' (Real.rpow_pos_of_pos hCTδ _).ne',
      Real.log_mul hκ.ne' (Real.rpow_pos_of_pos (div_pos h2 h1) _).ne',
      Real.log_rpow (div_pos h2 h1), Real.log_div h2.ne' h1.ne', Real.log_rpow hCTδ]
    have hmul_iff : ∀ x y : ℝ, x ≤ y ↔ ((α_c + β_c) / β_c) * x ≤ ((α_c + β_c) / β_c) * y := fun x y =>
      (mul_le_mul_iff_right₀ (div_pos hαβ hβc)).symm
    rw [hmul_iff]
    have hL : ((α_c + β_c) / β_c) * (1 / α * Real.log (C * (T : ℝ) / δ)) =
        (α_c + β_c) / (α * β_c) * Real.log (C * (T : ℝ) / δ) := by field_simp [hα.ne', hβc.ne']
    have hR : ((α_c + β_c) / β_c) * (1 / (α_c + β_c) * (Real.log (α_c * A) - Real.log (β_c * B)) +
          β_c / (α_c + β_c) * (Real.log C_comp - Real.log κ)) =
        Real.log C_comp - (Real.log κ + 1 / β_c * (Real.log (β_c * B) - Real.log (α_c * A))) := by
      field_simp [hαβ.ne', hβc.ne']; ring
    rw [hL, hR]; exact ⟨fun h => by linarith, fun h => by linarith⟩
  exact ⟨hiff, fun hcomp => (emergence_scale_threshold_sufficient hC hα hδ0 hδ1 hT (hiff.mpr hcomp)).2.2.2.2⟩

/-- **Non-Vacuity Witness:** Instantiates `d = 2, m ∈ {1, 2}` and `C = 1, α = 1/2, δ = 1/2, T = 4`,
verifying `emergenceScaleThreshold = 64`, reliability `≥ 1/2` at `N = 64`, and `< 1/2` at `N = 16`. -/
theorem scale_capacity_emergence_nonvacuous_witness :
    zaslavskySum 1 2 = 2 ∧
    zaslavskySum 2 2 = 4 ∧
    emergenceScaleThreshold 1 (1 / 2) (1 / 2) 4 = 64 ∧
    (1 : ℝ) / 2 ≤ trajSuccess (powerLawErr 1 (1 / 2) 64) 4 ∧
    trajSuccess (powerLawErr 1 (1 / 2) 16) 4 < (1 : ℝ) / 2 := by
  have hz := scale_capacity_2d_phase_transition_witness
  have hthresh : emergenceScaleThreshold 1 (1 / 2) (1 / 2) 4 = 64 := by
    unfold emergenceScaleThreshold
    rw [show (1 : ℝ) * ((4 : ℕ) : ℝ) / (1 / 2 : ℝ) = 8 by norm_num,
      show (1 : ℝ) / (1 / 2 : ℝ) = (2 : ℕ) by norm_num, Real.rpow_natCast]; norm_num
  have hsucc : (1 : ℝ) / 2 ≤ trajSuccess (powerLawErr 1 (1 / 2) 64) 4 := by
    have h := (emergence_scale_threshold_sufficient (C := 1) (α := 1 / 2) (δ := 1 / 2) (N := 64) (T := 4)
      one_pos (by norm_num) (by norm_num) (by norm_num) (by omega) (by rw [hthresh])).2.2.2.2
    linarith
  have hfail : trajSuccess (powerLawErr 1 (1 / 2) 16) 4 < (1 : ℝ) / 2 := by
    have herr16 : powerLawErr 1 (1 / 2) 16 = (1 : ℝ) / 4 := by
      unfold powerLawErr
      rw [Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 16), one_mul,
        show (16 : ℝ) = (4 : ℝ) ^ (2 : ℕ) by norm_num, ← Real.rpow_natCast,
        ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 4)]; norm_num
    rw [herr16]; unfold trajSuccess; norm_num
  exact ⟨hz.1, hz.2.1, hthresh, hsucc, hfail⟩

end EmergenceScalingThreshold

end

end AtlasWhitebox.Training.ScaleCapacityEmergenceLaw
