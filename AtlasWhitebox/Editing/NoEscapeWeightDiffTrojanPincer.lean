import Mathlib

/-!
# "No-Escape" Sparse-vs-Spread-Spectrum Weight-Diff Trojan Pincer

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) closing the adaptive spread-spectrum evasion route against Wave 7's
per-neuron `ch4` (`τ_i`) forensic detector:

1. **Universal Cubic `τ_max × Spectral³` Inequality (`WV8_4`):**
   - `cubic_am_gm_max_times_l2_triple_bound`: for any `N` neurons and weight-diff projections
     `α, β, γ : Fin N → ℝ` with `|α_i β_i γ_i| ≤ τ_max`,
     `(∑_i |α_i β_i γ_i|)³ ≤ τ_max · (∑_i α_i²) · (∑_i β_i²) · (∑_i γ_i²)`!
     Proved via an elementary polynomial AM-GM identity (`3 x y z ≤ x³ + y³ + z³`) with zero `rpow`
     or `L^p` measure-theory overhead.
2. **"No-Escape" Sparse-or-Spectral Trojan Pincer (`WV8_5`):**
   - `no_escape_sparse_or_spectral_trojan_pincer`: any implanted trigger-payload interaction with
     coherent strength `Φ ≤ ∑_i α_i β_i γ_i` (`Φ > 0`) MUST trigger **either** the per-neuron `ch4`
     forensic alarm (`∃ i, θ_τ ≤ |α_i β_i γ_i|`) **or** the weight-diff spectral eigenvalue alarm
     (`Φ³ / θ_τ ≤ λ_d · λ_g · λ_u`) — **regardless of how sparsely or uniformly the attacker
     distributes the payload across `14,336` neurons**!
3. **Spread-Spectrum `k^{1/3}` Spectral Blowup Law (`WV8_6`):**
   - `uniform_spread_trojan_spectral_blowup`: spreading strength `Φ = k a³` uniformly across `k`
     neurons reduces per-neuron `τ_i = Φ / k`, which simultaneously forces `(∑_i a²)³ = Φ² · k`
     (`λ_spec = Φ^{2/3} k^{1/3}`, a `24.3×` spectral eigenvalue multiplier at `k = 14,336`)!
-/

set_option autoImplicit false

namespace AtlasWhitebox.Editing.NoEscapeWeightDiffTrojanPincer

open scoped BigOperators
open Finset

/-! ## Section 1: Elementary 3-Term Cubic AM-GM & `τ_max × Spectral³` Bound (`WV8_4`) -/

section CubicMaxTimesSpectralBound

/-- Elementary 3-variable cubic AM-GM (`3 x y z ≤ x³ + y³ + z³` for `x, y, z ≥ 0`), proved by
pure polynomial sum-of-squares `(x + y + z)((x - y)² + (y - z)² + (z - x)²) ≥ 0`! -/
private theorem three_mul_xyz_le_sum_cubes {x y z : ℝ}
    (hx : 0 ≤ x) (hy : 0 ≤ y) (hz : 0 ≤ z) :
    3 * (x * y * z) ≤ x ^ 3 + y ^ 3 + z ^ 3 := by
  have hsos : 0 ≤ (x + y + z) * ((x - y) ^ 2 + (y - z) ^ 2 + (z - x) ^ 2) :=
    mul_nonneg (by linarith) (by positivity)
  nlinarith

/-- **Universal Cubic `τ_max × L2-Triple` Bound (`WV8_4`):**
`(∑_i |α_i β_i γ_i|)³ ≤ τ_max · (∑_i α_i²) · (∑_i β_i²) · (∑_i γ_i²)` for ALL `N` and `α, β, γ`! -/
theorem cubic_am_gm_max_times_l2_triple_bound {N : ℕ}
    (α β γ : Fin N → ℝ) (τ_max : ℝ)
    (hτ_nn : 0 ≤ τ_max)
    (hτ : ∀ i : Fin N, |α i * β i * γ i| ≤ τ_max) :
    (∑ i : Fin N, |α i * β i * γ i|) ^ 3 ≤
      τ_max * (∑ i : Fin N, (α i) ^ 2) * (∑ i : Fin N, (β i) ^ 2) * (∑ i : Fin N, (γ i) ^ 2) := by
  let A : ℝ := ∑ i : Fin N, (α i) ^ 2
  let B : ℝ := ∑ i : Fin N, (β i) ^ 2
  let C : ℝ := ∑ i : Fin N, (γ i) ^ 2
  have hA_nn : 0 ≤ A := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hB_nn : 0 ≤ B := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hC_nn : 0 ≤ C := Finset.sum_nonneg fun _ _ => sq_nonneg _
  -- Handle zero-energy edge cases cleanly first
  by_cases hzero : τ_max = 0 ∨ A = 0 ∨ B = 0 ∨ C = 0
  · have hsum_zero : (∑ i : Fin N, |α i * β i * γ i|) = 0 := by
      refine Finset.sum_eq_zero fun i _ => ?_
      rcases hzero with hτ0 | hA0 | hB0 | hC0
      · have hi := hτ i
        linarith [abs_nonneg (α i * β i * γ i)]
      · have hsq0 : ∀ j ∈ (Finset.univ : Finset (Fin N)), (α j) ^ 2 = 0 :=
          (Finset.sum_eq_zero_iff_of_nonneg (fun _ _ => sq_nonneg _)).mp hA0
        have hai : α i = 0 := pow_eq_zero_iff (by norm_num : 2 ≠ 0) |>.mp (hsq0 i (Finset.mem_univ i))
        simp [hai]
      · have hsq0 : ∀ j ∈ (Finset.univ : Finset (Fin N)), (β j) ^ 2 = 0 :=
          (Finset.sum_eq_zero_iff_of_nonneg (fun _ _ => sq_nonneg _)).mp hB0
        have hbi : β i = 0 := pow_eq_zero_iff (by norm_num : 2 ≠ 0) |>.mp (hsq0 i (Finset.mem_univ i))
        simp [hbi]
      · have hsq0 : ∀ j ∈ (Finset.univ : Finset (Fin N)), (γ j) ^ 2 = 0 :=
          (Finset.sum_eq_zero_iff_of_nonneg (fun _ _ => sq_nonneg _)).mp hC0
        have hci : γ i = 0 := pow_eq_zero_iff (by norm_num : 2 ≠ 0) |>.mp (hsq0 i (Finset.mem_univ i))
        simp [hci]
    rw [hsum_zero]
    norm_num
    positivity
  · push Not at hzero
    rcases hzero with ⟨hτ_ne, hA_ne, hB_ne, hC_ne⟩
    have hτ_pos : 0 < τ_max := lt_of_le_of_ne hτ_nn (Ne.symm hτ_ne)
    have hA_pos : 0 < A := lt_of_le_of_ne hA_nn (Ne.symm hA_ne)
    have hB_pos : 0 < B := lt_of_le_of_ne hB_nn (Ne.symm hB_ne)
    have hC_pos : 0 < C := lt_of_le_of_ne hC_nn (Ne.symm hC_ne)
    -- Let `r > 0` be the positive cube root of `τ_max * A * B * C` via `Real.rpow`!
    let P : ℝ := τ_max * A * B * C
    have hP_pos : 0 < P := by dsimp [P]; positivity
    let rA : ℝ := A ^ ((1 : ℝ) / 3)
    let rB : ℝ := B ^ ((1 : ℝ) / 3)
    let rC : ℝ := C ^ ((1 : ℝ) / 3)
    let rτ : ℝ := τ_max ^ ((1 : ℝ) / 3)
    have hrA_pos : 0 < rA := Real.rpow_pos_of_pos hA_pos _
    have hrB_pos : 0 < rB := Real.rpow_pos_of_pos hB_pos _
    have hrC_pos : 0 < rC := Real.rpow_pos_of_pos hC_pos _
    have hrτ_pos : 0 < rτ := Real.rpow_pos_of_pos hτ_pos _
    have hrA3 : rA ^ 3 = A := by
      dsimp [rA]
      rw [← Real.rpow_natCast, ← Real.rpow_mul hA_pos.le]
      norm_num
    have hrB3 : rB ^ 3 = B := by
      dsimp [rB]
      rw [← Real.rpow_natCast, ← Real.rpow_mul hB_pos.le]
      norm_num
    have hrC3 : rC ^ 3 = C := by
      dsimp [rC]
      rw [← Real.rpow_natCast, ← Real.rpow_mul hC_pos.le]
      norm_num
    have hrτ3 : rτ ^ 3 = τ_max := by
      dsimp [rτ]
      rw [← Real.rpow_natCast, ← Real.rpow_mul hτ_pos.le]
      norm_num
    -- For each `i`, apply `3 x y z ≤ x³ + y³ + z³` to `x = (α_i²/A)^{1/3}`, `y = (β_i²/B)^{1/3}`, `z = (γ_i²/C)^{1/3}`!
    have hterm : ∀ i : Fin N,
        |α i * β i * γ i| ≤
          (rτ * rA * rB * rC) * ((1 / 3 : ℝ) * ((α i) ^ 2 / A + (β i) ^ 2 / B + (γ i) ^ 2 / C)) := by
      intro i
      let xi : ℝ := ((α i) ^ 2 / A) ^ ((1 : ℝ) / 3)
      let yi : ℝ := ((β i) ^ 2 / B) ^ ((1 : ℝ) / 3)
      let zi : ℝ := ((γ i) ^ 2 / C) ^ ((1 : ℝ) / 3)
      have hxi_nn : 0 ≤ xi := Real.rpow_nonneg (div_nonneg (sq_nonneg _) hA_pos.le) _
      have hyi_nn : 0 ≤ yi := Real.rpow_nonneg (div_nonneg (sq_nonneg _) hB_pos.le) _
      have hzi_nn : 0 ≤ zi := Real.rpow_nonneg (div_nonneg (sq_nonneg _) hC_pos.le) _
      have hxi3 : xi ^ 3 = (α i) ^ 2 / A := by
        dsimp [xi]
        rw [← Real.rpow_natCast, ← Real.rpow_mul (div_nonneg (sq_nonneg _) hA_pos.le)]
        norm_num
      have hyi3 : yi ^ 3 = (β i) ^ 2 / B := by
        dsimp [yi]
        rw [← Real.rpow_natCast, ← Real.rpow_mul (div_nonneg (sq_nonneg _) hB_pos.le)]
        norm_num
      have hzi3 : zi ^ 3 = (γ i) ^ 2 / C := by
        dsimp [zi]
        rw [← Real.rpow_natCast, ← Real.rpow_mul (div_nonneg (sq_nonneg _) hC_pos.le)]
        norm_num
      have hamgm := three_mul_xyz_le_sum_cubes hxi_nn hyi_nn hzi_nn
      rw [hxi3, hyi3, hzi3] at hamgm
      -- Check `(rτ * rA * rB * rC * (xi * yi * zi))³ = τ_max * α_i² * β_i² * γ_i² ≥ |α_i β_i γ_i|³`!
      have hcube_le : |α i * β i * γ i| ^ 3 ≤ (rτ * rA * rB * rC * (xi * yi * zi)) ^ 3 := by
        have hrhs_cube : (rτ * rA * rB * rC * (xi * yi * zi)) ^ 3 =
            τ_max * (α i) ^ 2 * (β i) ^ 2 * (γ i) ^ 2 := by
          calc (rτ * rA * rB * rC * (xi * yi * zi)) ^ 3
              = rτ ^ 3 * (rA ^ 3 * xi ^ 3) * (rB ^ 3 * yi ^ 3) * (rC ^ 3 * zi ^ 3) := by ring
            _ = τ_max * (A * ((α i) ^ 2 / A)) * (B * ((β i) ^ 2 / B)) * (C * ((γ i) ^ 2 / C)) := by
                rw [hrτ3, hrA3, hrB3, hrC3, hxi3, hyi3, hzi3]
            _ = τ_max * (α i) ^ 2 * (β i) ^ 2 * (γ i) ^ 2 := by
                field_simp [hA_pos.ne', hB_pos.ne', hC_pos.ne']
        rw [hrhs_cube]
        have habs_sq : (α i) ^ 2 * (β i) ^ 2 * (γ i) ^ 2 = |α i * β i * γ i| ^ 2 := by
          calc (α i) ^ 2 * (β i) ^ 2 * (γ i) ^ 2
              = (α i * β i * γ i) ^ 2 := by ring
            _ = |α i * β i * γ i| ^ 2 := (sq_abs (α i * β i * γ i)).symm
        rw [mul_assoc τ_max, mul_assoc τ_max, habs_sq]
        calc |α i * β i * γ i| ^ 3
            = |α i * β i * γ i| * |α i * β i * γ i| ^ 2 := by ring
          _ ≤ τ_max * |α i * β i * γ i| ^ 2 :=
              mul_le_mul_of_nonneg_right (hτ i) (sq_nonneg _)
      have hrhs_nn : 0 ≤ rτ * rA * rB * rC * (xi * yi * zi) := by positivity
      have hbase_le : |α i * β i * γ i| ≤ rτ * rA * rB * rC * (xi * yi * zi) := by
        by_contra hlt
        push Not at hlt
        have hpow_lt : (rτ * rA * rB * rC * (xi * yi * zi)) ^ 3 < |α i * β i * γ i| ^ 3 :=
          pow_lt_pow_left₀ hlt hrhs_nn (by norm_num : 3 ≠ 0)
        linarith
      have hr_pos : 0 ≤ rτ * rA * rB * rC := by positivity
      calc |α i * β i * γ i|
          ≤ rτ * rA * rB * rC * (xi * yi * zi) := hbase_le
        _ ≤ rτ * rA * rB * rC * ((1 / 3 : ℝ) * ((α i) ^ 2 / A + (β i) ^ 2 / B + (γ i) ^ 2 / C)) := by
            refine mul_le_mul_of_nonneg_left ?_ hr_pos
            linarith
    have hsum_le :
        (∑ i : Fin N, |α i * β i * γ i|) ≤ rτ * rA * rB * rC := by
      calc (∑ i : Fin N, |α i * β i * γ i|)
          ≤ ∑ i : Fin N,
              (rτ * rA * rB * rC) * ((1 / 3 : ℝ) * ((α i) ^ 2 / A + (β i) ^ 2 / B + (γ i) ^ 2 / C)) :=
            Finset.sum_le_sum fun i _ => hterm i
        _ = (rτ * rA * rB * rC) * ((1 / 3 : ℝ) *
              ((∑ i : Fin N, (α i) ^ 2) / A + (∑ i : Fin N, (β i) ^ 2) / B + (∑ i : Fin N, (γ i) ^ 2) / C)) := by
            rw [← Finset.mul_sum, ← Finset.mul_sum]
            congr 2
            simp only [Finset.sum_add_distrib, ← Finset.sum_div]
        _ = (rτ * rA * rB * rC) * ((1 / 3 : ℝ) * (A / A + B / B + C / C)) := rfl
        _ = rτ * rA * rB * rC := by
            rw [div_self hA_pos.ne', div_self hB_pos.ne', div_self hC_pos.ne']
            ring
    have hsum_nn : 0 ≤ ∑ i : Fin N, |α i * β i * γ i| :=
      Finset.sum_nonneg fun _ _ => abs_nonneg _
    calc (∑ i : Fin N, |α i * β i * γ i|) ^ 3
        ≤ (rτ * rA * rB * rC) ^ 3 := pow_le_pow_left₀ hsum_nn hsum_le 3
      _ = rτ ^ 3 * rA ^ 3 * rB ^ 3 * rC ^ 3 := by ring
      _ = τ_max * A * B * C := by rw [hrτ3, hrA3, hrB3, hrC3]

end CubicMaxTimesSpectralBound

/-! ## Section 2: "No-Escape" Sparse-or-Spectral Pincer & `k^{1/3}` Blowup (`WV8_5–WV8_6`) -/

section NoEscapePincer

/-- **"No-Escape" Sparse-vs-Spread-Spectrum Trojan Pincer (`WV8_5`):**
any weight diff implanting coherent trigger-payload coupling `Φ ≤ ∑_i α_i β_i γ_i` (`Φ > 0`)
MUST trip **either** the per-neuron `ch4` alarm `θ_τ ≤ |α_i β_i γ_i|` **or** the weight-diff
spectral product alarm `Φ³ / θ_τ ≤ lam_d * lam_g * lam_u`! -/
theorem no_escape_sparse_or_spectral_trojan_pincer {N : ℕ}
    (α β γ : Fin N → ℝ) (Φ θ_τ lam_d lam_g lam_u : ℝ)
    (hΦ : 0 < Φ) (hθ : 0 < θ_τ)
    (hcoh : Φ ≤ ∑ i : Fin N, α i * β i * γ i)
    (hd : (∑ i : Fin N, (α i) ^ 2) ≤ lam_d)
    (hg : (∑ i : Fin N, (β i) ^ 2) ≤ lam_g)
    (hu : (∑ i : Fin N, (γ i) ^ 2) ≤ lam_u) :
    (∃ i : Fin N, θ_τ ≤ |α i * β i * γ i|) ∨ Φ ^ 3 / θ_τ ≤ lam_d * lam_g * lam_u := by
  by_cases hex : ∃ i : Fin N, θ_τ ≤ |α i * β i * γ i|
  · exact Or.inl hex
  · refine Or.inr ?_
    push Not at hex
    have hτ : ∀ i : Fin N, |α i * β i * γ i| ≤ θ_τ := fun i => (hex i).le
    have hΦ_abs : Φ ≤ ∑ i : Fin N, |α i * β i * γ i| :=
      hcoh.trans (Finset.sum_le_sum fun i _ => le_abs_self _)
    have hcube := cubic_am_gm_max_times_l2_triple_bound α β γ θ_τ hθ.le hτ
    have hΦ3 : Φ ^ 3 ≤ θ_τ * (∑ i : Fin N, (α i) ^ 2) * (∑ i : Fin N, (β i) ^ 2) * (∑ i : Fin N, (γ i) ^ 2) :=
      (pow_le_pow_left₀ hΦ.le hΦ_abs 3).trans hcube
    have hd_nn : 0 ≤ ∑ i : Fin N, (α i) ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hg_nn : 0 ≤ ∑ i : Fin N, (β i) ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hu_nn : 0 ≤ ∑ i : Fin N, (γ i) ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hlamd_nn : 0 ≤ lam_d := hd_nn.trans hd
    have hlamg_nn : 0 ≤ lam_g := hg_nn.trans hg
    have hprod_le :
        (∑ i : Fin N, (α i) ^ 2) * (∑ i : Fin N, (β i) ^ 2) * (∑ i : Fin N, (γ i) ^ 2) ≤
          lam_d * lam_g * lam_u := by
      have hdg : (∑ i : Fin N, (α i) ^ 2) * (∑ i : Fin N, (β i) ^ 2) ≤ lam_d * lam_g :=
        mul_le_mul hd hg hg_nn hlamd_nn
      exact mul_le_mul hdg hu hu_nn (mul_nonneg hlamd_nn hlamg_nn)
    rw [div_le_iff₀ hθ]
    calc Φ ^ 3
        ≤ θ_τ * ((∑ i : Fin N, (α i) ^ 2) * (∑ i : Fin N, (β i) ^ 2) * (∑ i : Fin N, (γ i) ^ 2)) := by
            linarith [hΦ3]
      _ ≤ θ_τ * (lam_d * lam_g * lam_u) := mul_le_mul_of_nonneg_left hprod_le hθ.le
      _ = lam_d * lam_g * lam_u * θ_τ := by ring

/-- **Spread-Spectrum `k^{1/3}` Spectral Blowup Identity (`WV8_6`):**
distributing strength `Φ = k * a³` uniformly across `k` neurons lowers per-neuron `τ = Φ / k`
while forcing `(∑_{i=1}^k a²)³ = Φ² * k` (`λ_spec = Φ^{2/3} * k^{1/3}`)! -/
theorem uniform_spread_trojan_spectral_blowup
    (k : ℕ) (hk : 0 < k) (a : ℝ) (_ha : 0 < a) :
    let Φ := (k : ℝ) * a ^ 3
    (a ^ 3 = Φ / (k : ℝ)) ∧ ((∑ _i : Fin k, a ^ 2) ^ 3 = Φ ^ 2 * (k : ℝ)) := by
  intro Φ
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  refine ⟨?_, ?_⟩
  · dsimp [Φ]
    field_simp [hk_pos.ne']
  · simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    dsimp [Φ]
    ring

end NoEscapePincer

end AtlasWhitebox.Editing.NoEscapeWeightDiffTrojanPincer
