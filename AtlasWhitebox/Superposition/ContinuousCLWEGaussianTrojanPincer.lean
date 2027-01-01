import Mathlib

/-!
# Continuous `cLWE` Gaussian Smoothing & Ornstein–Uhlenbeck "No Free Continuous Trojan" Pincer

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) extending `BonamiBecknerNoiseAndTrojanPincer` from the discrete Boolean
cube `{±1}^n` to **continuous embedding spaces `ℝ^d`**, directly addressing Bruna–Regev–Song–Tang
(2021) continuous Learning With Errors (`cLWE`) "pancake" backdoors and Goldwasser–Kim–Vaikuntanathan–Zamir
(2022) undetectable continuous triggers:

1. **Exact Symmetric Antipodal & Nyquist Annihilation of Continuous `cLWE` Pancakes (`CT1`):**
   - `cos_symmetric_antipodal_smoothing`: `1/2 (cos(θ + δ) + cos(θ - δ)) = cos(δ) cos(θ)`.
   - `nyquist_antipodal_probe_annihilates_clwe`: a 2-point symmetric perturbation of directional
     phase `δ = π / 2` (`t = π / (2 Γ)` for frequency `Γ`) annihilates any continuous `cLWE` wave
     to **identically `0`**, while preserving low-frequency semantic modes!
2. **Super-Exponential Gaussian Fourier Smoothing Pincer (`CT2`):**
   - `gaussian_fourier_pincer_clwe`: for any continuous Fourier / trigonometric spectrum with
     squared frequencies `freqSq k ≥ 0`, Gaussian embedding smoothing at scale `σ ≥ 0` attenuates
     every `cLWE` mode with `freqSq k ≥ Γ²` by **`exp(-σ² Γ²)` (super-exponential in `Γ`!)**:
     `∑_k exp(-σ² freqSq_k) E_k ≤ E_{< Γ²} + exp(-σ² Γ²) E_{≥ Γ²}`.
   - `low_freq_gaussian_retention_lower_bound`: any low-frequency semantic mode `0 ≤ freqSq ≤ Ω²`
     retains at least `1 - σ² Ω²` of its spectral energy (proved calculus-free via `Real.add_one_le_exp`).
3. **Continuous Ornstein–Uhlenbeck / Hermite Degree-`d` Pincer (`CT3`):**
   - `ou_hermite_no_free_trojan_pincer` & `stealth_hermite_detector_exponential_collapse`:
     under norm-preserving Ornstein–Uhlenbeck embedding smoothing `x ↦ ρ x + √(1 - ρ²) z`
     (`0 ≤ ρ ≤ 1`, scaling degree-`m` Hermite polynomials by `ρ^m`), any continuous backdoor
     detector orthogonal to degree-`≤ d` multivariate polynomials (the exact condition required to
     evade degree-`≤ d` white-box Taylor/gradient/moment audits!) suffers exponential variance
     collapse `≤ ρ^{2(d+1)} * totalVar`!
-/

set_option autoImplicit false

namespace AtlasWhitebox.Superposition.ContinuousCLWEGaussianTrojanPincer

open scoped BigOperators
open Finset

/-! ## Section 1: Antipodal & Nyquist Annihilation of Continuous `cLWE` Waves (`CT1`) -/

section AntipodalCosineSmoothing

/-- **Exact Symmetric Antipodal Cosine Smoothing Identity (`CT1`):**
averaging `cos` at `θ ± δ` multiplies amplitude by `cos δ` without phase distortion. -/
theorem cos_symmetric_antipodal_smoothing (θ δ : ℝ) :
    (Real.cos (θ + δ) + Real.cos (θ - δ)) / 2 = Real.cos δ * Real.cos θ := by
  rw [Real.cos_add, Real.cos_sub]
  ring

/-- **Exact Nyquist Annihilation of a Continuous `cLWE` Wave:**
at directional phase step `δ = π / 2` (`t = π / (2 Γ)`), the 2-point symmetric average of
`cos(⟨ω, x⟩ + φ)` vanishes identically (`= 0`) for every `θ = ⟨ω, x⟩ + φ ∈ ℝ`! -/
theorem nyquist_antipodal_probe_annihilates_clwe (θ : ℝ) :
    (Real.cos (θ + Real.pi / 2) + Real.cos (θ - Real.pi / 2)) / 2 = 0 := by
  rw [cos_symmetric_antipodal_smoothing, Real.cos_pi_div_two, zero_mul]

/-- General `cLWE` wave `a cos(θ) + b sin(θ)` symmetric smoothing multiplier (`cos δ`). -/
theorem trig_wave_symmetric_antipodal_smoothing (a b θ δ : ℝ) :
    ((a * Real.cos (θ + δ) + b * Real.sin (θ + δ)) +
     (a * Real.cos (θ - δ) + b * Real.sin (θ - δ))) / 2 =
      Real.cos δ * (a * Real.cos θ + b * Real.sin θ) := by
  rw [Real.cos_add, Real.cos_sub, Real.sin_add, Real.sin_sub]
  ring

end AntipodalCosineSmoothing

/-! ## Section 2: Super-Exponential Gaussian Smoothing Collapse of `cLWE` Pancakes (`CT2`) -/

section GaussianFourierPincer

/-- **Super-Exponential Gaussian Fourier Pincer (`CT2`):**
under continuous Gaussian embedding noise `N(0, σ² I_d)` (whose spectral energy multiplier at
squared frequency `‖ω_k‖₂² = freqSq k` is `exp(-σ² freqSq k)`), every high-frequency `cLWE`
pancake mode (`freqSq k ≥ Γ²`) collapses by **`exp(-σ² Γ²)`**! -/
theorem gaussian_fourier_pincer_clwe {K : ℕ}
    (σ Γ : ℝ) (_hσ : 0 ≤ σ)
    (freqSq energy : Fin K → ℝ)
    (hfreq : ∀ k : Fin K, 0 ≤ freqSq k)
    (he : ∀ k : Fin K, 0 ≤ energy k) :
    (∑ k : Fin K, Real.exp (-(σ ^ 2 * freqSq k)) * energy k) ≤
      (∑ k ∈ Finset.univ.filter (fun k => freqSq k < Γ ^ 2), energy k) +
      Real.exp (-(σ ^ 2 * Γ ^ 2)) *
        (∑ k ∈ Finset.univ.filter (fun k => Γ ^ 2 ≤ freqSq k), energy k) := by
  have hsplit := (Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Fin K))
    (fun k : Fin K => freqSq k < Γ ^ 2)
    (fun k : Fin K => Real.exp (-(σ ^ 2 * freqSq k)) * energy k)).symm
  rw [hsplit]
  have hnot : Finset.univ.filter (fun k : Fin K => ¬(freqSq k < Γ ^ 2)) =
      Finset.univ.filter (fun k : Fin K => Γ ^ 2 ≤ freqSq k) := by
    ext k
    simp [not_lt]
  rw [hnot, Finset.mul_sum]
  refine add_le_add ?_ ?_
  · refine Finset.sum_le_sum fun k _ => ?_
    have hexp_le_one : Real.exp (-(σ ^ 2 * freqSq k)) ≤ 1 := by
      rw [← Real.exp_zero]
      exact Real.exp_le_exp.mpr (by nlinarith [sq_nonneg σ, hfreq k])
    calc Real.exp (-(σ ^ 2 * freqSq k)) * energy k
        ≤ 1 * energy k := mul_le_mul_of_nonneg_right hexp_le_one (he k)
      _ = energy k := one_mul _
  · refine Finset.sum_le_sum fun k hk => ?_
    have hk_ge : Γ ^ 2 ≤ freqSq k := (Finset.mem_filter.mp hk).2
    have hexp_le : Real.exp (-(σ ^ 2 * freqSq k)) ≤ Real.exp (-(σ ^ 2 * Γ ^ 2)) := by
      refine Real.exp_le_exp.mpr ?_
      have hmul : σ ^ 2 * Γ ^ 2 ≤ σ ^ 2 * freqSq k :=
        mul_le_mul_of_nonneg_left hk_ge (sq_nonneg σ)
      linarith
    exact mul_le_mul_of_nonneg_right hexp_le (he k)

/-- **Pure `cLWE` High-Frequency Collapse Corollary:**
if a continuous trigger has zero Fourier energy below frequency `Γ` (`lowFreqEnergy = 0`), Gaussian
smoothing at scale `σ` attenuates its total energy by `≤ exp(-σ² Γ²)`! -/
theorem pure_clwe_pancake_superexponential_collapse {K : ℕ}
    (σ Γ : ℝ) (hσ : 0 ≤ σ)
    (freqSq energy : Fin K → ℝ)
    (hfreq : ∀ k : Fin K, 0 ≤ freqSq k)
    (he : ∀ k : Fin K, 0 ≤ energy k)
    (hstealth : (∑ k ∈ Finset.univ.filter (fun k => freqSq k < Γ ^ 2), energy k) = 0) :
    (∑ k : Fin K, Real.exp (-(σ ^ 2 * freqSq k)) * energy k) ≤
      Real.exp (-(σ ^ 2 * Γ ^ 2)) * (∑ k : Fin K, energy k) := by
  have hp := gaussian_fourier_pincer_clwe σ Γ hσ freqSq energy hfreq he
  rw [hstealth, zero_add] at hp
  refine hp.trans (mul_le_mul_of_nonneg_left ?_ (Real.exp_pos _).le)
  exact Finset.sum_le_univ_sum_of_nonneg he

/-- **Semantic Low-Frequency Retention Lower Bound (Calculus-Free):**
for any low-frequency semantic feature with `0 ≤ freqSq ≤ Ω²`, Gaussian smoothing at scale `σ`
retains at least `(1 - σ² Ω²)` of its spectral energy! -/
theorem low_freq_gaussian_retention_lower_bound
    (σ Ω freqSq : ℝ) (hfreq_lo : 0 ≤ freqSq) (hfreq_hi : freqSq ≤ Ω ^ 2) :
    1 - σ ^ 2 * Ω ^ 2 ≤ Real.exp (-(σ ^ 2 * freqSq)) := by
  have h1 : 1 - σ ^ 2 * freqSq ≤ Real.exp (-(σ ^ 2 * freqSq)) := by
    have h := Real.add_one_le_exp (-(σ ^ 2 * freqSq))
    linarith
  have h2 : σ ^ 2 * freqSq ≤ σ ^ 2 * Ω ^ 2 :=
    mul_le_mul_of_nonneg_left hfreq_hi (sq_nonneg σ)
  have _ := hfreq_lo
  linarith

end GaussianFourierPincer

/-! ## Section 3: Continuous Ornstein–Uhlenbeck / Hermite Degree-`d` Pincer (`CT3`) -/

section OrnsteinUhlenbeckHermitePincer

/-- **Continuous Ornstein–Uhlenbeck Hermite Pincer (`CT3`):**
under norm-preserving Ornstein–Uhlenbeck smoothing `U_ρ` (`0 ≤ ρ ≤ 1`, which scales degree-`deg m`
multivariate Hermite polynomials by `ρ^{deg m}`), total smoothed variance is trapped between
degree-`≤ d` polynomial white-box visibility and `ρ^{2(d+1)}` high-degree decay! -/
theorem ou_hermite_no_free_trojan_pincer {M : ℕ}
    (ρ : ℝ) (d : ℕ) (hρ0 : 0 ≤ ρ) (hρ1 : ρ ≤ 1)
    (deg : Fin M → ℕ) (c : Fin M → ℝ) :
    (∑ m : Fin M, (ρ ^ (deg m)) ^ 2 * (c m) ^ 2) ≤
      (∑ m ∈ Finset.univ.filter (fun m => deg m ≤ d), (c m) ^ 2) +
      ρ ^ (2 * (d + 1)) * (∑ m ∈ Finset.univ.filter (fun m => d < deg m), (c m) ^ 2) := by
  have hsplit := (Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Fin M))
    (fun m : Fin M => deg m ≤ d)
    (fun m : Fin M => (ρ ^ (deg m)) ^ 2 * (c m) ^ 2)).symm
  rw [hsplit]
  have hnot : Finset.univ.filter (fun m : Fin M => ¬(deg m ≤ d)) =
      Finset.univ.filter (fun m : Fin M => d < deg m) := by
    ext m
    simp [not_le]
  rw [hnot, Finset.mul_sum]
  refine add_le_add ?_ ?_
  · refine Finset.sum_le_sum fun m _ => ?_
    have hpow1 : (ρ ^ (deg m)) ^ 2 ≤ 1 := by
      rw [← pow_mul]
      exact pow_le_one₀ hρ0 hρ1
    calc (ρ ^ (deg m)) ^ 2 * (c m) ^ 2
        ≤ 1 * (c m) ^ 2 := mul_le_mul_of_nonneg_right hpow1 (sq_nonneg _)
      _ = (c m) ^ 2 := one_mul _
  · refine Finset.sum_le_sum fun m hm => ?_
    have hgt : d + 1 ≤ deg m := Nat.succ_le_of_lt (Finset.mem_filter.mp hm).2
    have hpow_hi : (ρ ^ (deg m)) ^ 2 ≤ ρ ^ (2 * (d + 1)) := by
      have hrew : (ρ ^ (deg m)) ^ 2 = ρ ^ (2 * deg m) := by ring
      rw [hrew]
      exact pow_le_pow_of_le_one hρ0 hρ1 (by omega)
    exact mul_le_mul_of_nonneg_right hpow_hi (sq_nonneg _)

/-- **Stealthed Continuous Trigger Exponential Collapse:**
if all Hermite moments of degree `≤ d` vanish (`hermiteLowDegVar = 0`, so all degree-`≤ d`
polynomial/gradient white-box probes see zero signal), Ornstein–Uhlenbeck smoothing collapses
variance by at most `ρ^{2(d+1)}`! -/
theorem stealth_hermite_detector_exponential_collapse {M : ℕ}
    (ρ : ℝ) (d : ℕ) (hρ0 : 0 ≤ ρ) (hρ1 : ρ ≤ 1)
    (deg : Fin M → ℕ) (c : Fin M → ℝ)
    (hstealth : (∑ m ∈ Finset.univ.filter (fun m => deg m ≤ d), (c m) ^ 2) = 0) :
    (∑ m : Fin M, (ρ ^ (deg m)) ^ 2 * (c m) ^ 2) ≤
      ρ ^ (2 * (d + 1)) * (∑ m : Fin M, (c m) ^ 2) := by
  have hp := ou_hermite_no_free_trojan_pincer ρ d hρ0 hρ1 deg c
  rw [hstealth, zero_add] at hp
  refine hp.trans (mul_le_mul_of_nonneg_left ?_ (pow_nonneg hρ0 _))
  exact Finset.sum_le_univ_sum_of_nonneg fun _ => sq_nonneg _

end OrnsteinUhlenbeckHermitePincer

end AtlasWhitebox.Superposition.ContinuousCLWEGaussianTrojanPincer
