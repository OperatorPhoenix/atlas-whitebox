import Mathlib
import AtlasWhitebox.Emergence.SharpEntropyContinuity
import AtlasWhitebox.Emergence.MultiscaleCausalEmergenceOfCoT.MirageAndAttentionCeiling
import VerificationKernel.Kernel.Semantics.ChannelScoreModulus

/-!
# Sharp entropy continuity II: converses, refinements and the exact CE 2.0 moduli

Companion to `SharpEntropyContinuity`. Headline: the sharp TV continuity of CE 2.0 causal
primitives, `|CP T₁ - CP T₂| ≤ qaryEntropy n (min δ (1 - 1/n)) / log n` with factor `1`, attained
for every `δ`; the rows are coupled maximally (Sason, IEEE TIT 59, 2013) and
`I(X; Y₁) - I(X; Y₂) ≤ H(Y₁ | Y₂)` is bounded by Fano's inequality (Cover–Thomas, Thm. 2.10.1).

## Main results
* `causalPrimitives_tv_continuity_sharp`, `abs_causalPrimitives_sub_le_qaryEntropy_avg` (average
  row TV), `causalPrimitives_tv_modulus_isGreatest` (exact modulus of CP),
  `ce2_section_mirage_hoel_bound_sharp`, `ce2_two_sections_mirage_bound_sharp`,
  `cotDeltaCP_le_scratchpad_dobrushin_ceiling_sharp`: the factor `2` and the Hölder rate removed.
* Tools: `sum_mul_log_le_mul_log_sum` (marginalisation), `rows_add_cols_mul_log_le` (unnormalised
  `I(A; B) ≥ 0`), `fano_columns` (Fano), `maxCoupling` (marginals, diagonal mass `1 - TV`).
* Converses: `causalPrimitives_qary_bound_fails_past_threshold`,
  `ce2_section_mirage_qary_fails_past_threshold` (the owned chain of `non_lumpable_emergence_mirage`),
  `shannonEnt_sub_le_qaryEntropy_needs_normalisation`.
* `qaryEntropy_min_lt_holder_rate` (strictly below the `4 √(2n) √δ` of `shannonEnt_continuity_tv`
  for `δ > 0`), `abs_shannonEnt_sub_le_qaryEntropy_of_support`, `degeneracy_tv_modulus_isGreatest`.

## Scope and what is not claimed
* Natural logarithms; `tvDist` is `AutoregressiveResponseRDT.tvDist`; CE 2.0 quantities are the
  uniform-intervention ones of `CE2Primitives`.
* The coupling-and-Fano argument is the standard one; only finite real arrays are handled, and no
  information-theory library (random variables, conditional entropy as an object) is built.

Machine-checked, `0 sorry`, standard axioms only (`propext`, `Classical.choice`, `Quot.sound`); NO DATA / `law` extent.
-/

set_option autoImplicit false

namespace AtlasWhitebox.Emergence.SharpEntropyContinuity

open scoped BigOperators
open Finset
open VerificationKernel.Foundations.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.Emergence.StochasticQIFResponseQuotient
open VerificationKernel.Foundations.Emergence.SharpEntropyContinuity
open VerificationKernel.Foundations.Emergence.StochasticQIFResponseQuotient
open VerificationKernel.Foundations.Emergence.CausalEmergenceMultiscaleRDT
open AtlasWhitebox.Emergence.CausalEmergenceMultiscaleRDT
open AtlasWhitebox.Emergence.ApproximateStochasticLumpabilityCE2

/-! ## Section 1: The hypotheses cannot be dropped -/

section Converses

/-- **The threshold cannot be dropped from `causalPrimitives_tv_continuity_qary`.** On `Bool`
at `δ = 1` the uncapped bound is `2 qaryEntropy 2 1 / log 2 = 0`, while the identity channel
(`CP = 1`) and the uniform-row channel (`CP = 0`) have row TV `1/2 ≤ 1`. -/
theorem causalPrimitives_qary_bound_fails_past_threshold :
    ∃ T₁ T₂ : Bool → Bool → ℝ, IsStochasticChannel T₁ ∧ IsStochasticChannel T₂ ∧
      (∀ x, tvDist (T₁ x) (T₂ x) ≤ 1) ∧
      2 * Real.qaryEntropy (Fintype.card Bool) 1 / Real.log (Fintype.card Bool : ℝ) <
        |causalPrimitives T₁ - causalPrimitives T₂| := by
  have hu : IsProbDist (fun _ : Bool => (1 : ℝ) / 2) := ⟨fun _ => by norm_num, by norm_num⟩
  refine ⟨idChannel Bool, fun _ _ => 1 / 2, idChannel_isStochasticChannel, fun _ => hu,
    fun x => tvDist_le_one (idChannel_isStochasticChannel x) hu, ?_⟩
  have h1 : causalPrimitives (idChannel Bool) = 1 :=
    (causalPrimitives_eq_one_of_perm (Equiv.refl Bool) (by simp)).2.2
  have h0 : causalPrimitives (fun _ _ : Bool => (1 : ℝ) / 2) = 0 :=
    causalPrimitives_eq_zero_of_const_rows (fun _ => 1 / 2) (by simp)
  rw [h1, h0, Real.qaryEntropy_one, Fintype.card_bool]
  norm_num

/-- **The defect threshold cannot be dropped from `ce2_section_mirage_hoel_bound_qary`.** On the
owned 4-state chain of `non_lumpable_emergence_mirage` (section `false ↦ 0, true ↦ 2`) the defect is
`1 > 1 - 1/2`, the uncapped bound `2 qaryEntropy 2 1 / log 2` is `0`, and `|ΔCP| = 1`, which is
exactly the capped sharp bound of `ce2_section_mirage_hoel_bound_sharp` (attained here). -/
theorem ce2_section_mirage_qary_fails_past_threshold :
    let T_micro : Fin 4 → Fin 4 → ℝ := fun x y =>
      if x = 0 ∨ x = 3 then (if y = 0 then 1 else 0) else (if y = 2 then 1 else 0)
    let π : Fin 4 → Bool := fun x => decide (2 ≤ x.val)
    let σ : Bool → Fin 4 := fun b => if b then 2 else 0
    (∀ q : Bool, π (σ q) = q) ∧
    lumpabilityDefect π (channelComp T_micro (detGarbling π)) = 1 ∧
    2 * Real.qaryEntropy (Fintype.card Bool)
        (lumpabilityDefect π (channelComp T_micro (detGarbling π))) /
        Real.log (Fintype.card Bool : ℝ) <
      |causalPrimitives (sectionKernel π T_micro σ) -
        causalPrimitives (hoelMacroKernel π T_micro)| ∧
    |causalPrimitives (sectionKernel π T_micro σ) - causalPrimitives (hoelMacroKernel π T_micro)| =
      Real.qaryEntropy (Fintype.card Bool) (min (lumpabilityDefect π (channelComp T_micro
        (detGarbling π))) (1 - 1 / (Fintype.card Bool : ℝ))) / Real.log (Fintype.card Bool : ℝ) := by
  intro T_micro π σ
  obtain ⟨hTm, -, hsec0, hsec2, -, hcp_fake, -, hfib, htv1, -⟩ := non_lumpable_emergence_mirage
  have hσ : ∀ q : Bool, π (σ q) = q := by decide
  have hK := channelComp_isStochasticChannel hTm (detGarbling_isStochasticChannel π)
  have hdef : lumpabilityDefect π (channelComp T_micro (detGarbling π)) = 1 := by
    refine le_antisymm ((lumpabilityDefect_le_iff π _ zero_le_one).mpr
      fun s₁ s₂ _ => tvDist_le_one (hK s₁) (hK s₂)) ?_
    have h := tvDist_le_lumpabilityDefect π (channelComp T_micro (detGarbling π)) hfib
    rwa [htv1] at h
  have hsk : sectionKernel π T_micro σ = fun a b : Bool => if b = a then (1 : ℝ) else 0 := by
    funext a b
    cases a
    · exact hsec0 b
    · exact hsec2 b
  have hhoel := non_lumpable_mirage_hoel_cp_eq_zero
  refine ⟨hσ, hdef, ?_, ?_⟩
  · rw [hsk, hcp_fake, hhoel, hdef, Real.qaryEntropy_one, Fintype.card_bool]; norm_num
  · rw [hsk, hcp_fake, hhoel, hdef, min_eq_right (by norm_num), qaryEntropy_one_sub_inv_eq_log
      (by simp), div_self (Real.log_pos (by norm_num)).ne']; norm_num

/-- **The normalisation of `p` cannot be dropped from `shannonEnt_sub_le_qaryEntropy`.** On
`Fin 2`, `p = (1/3, 1/3)` (total mass `2/3`) and `q = δ_0` are at TV distance `1/2`, yet
`H(p) - H(q) = (2/3) log 3 > log 2 = qaryEntropy 2 (1/2)`. -/
theorem shannonEnt_sub_le_qaryEntropy_needs_normalisation :
    Real.qaryEntropy (Fintype.card (Fin 2))
        (tvDist (fun _ : Fin 2 => (1 : ℝ) / 3) (fun x => if x = 0 then (1 : ℝ) else 0)) <
      shannonEnt (fun _ : Fin 2 => (1 : ℝ) / 3) -
        shannonEnt (fun x : Fin 2 => if x = 0 then (1 : ℝ) else 0) := by
  have htv : tvDist (fun _ : Fin 2 => (1 : ℝ) / 3) (fun x => if x = 0 then (1 : ℝ) else 0) =
      2⁻¹ := by
    unfold tvDist; simp [Fin.sum_univ_two]; norm_num
  have hHp : shannonEnt (fun _ : Fin 2 => (1 : ℝ) / 3) = 2 / 3 * Real.log 3 := by
    unfold shannonEnt; simp; ring
  rw [htv, hHp, shannonEnt_dirac, Fintype.card_fin, Real.qaryEntropy_two, Real.binEntropy_two_inv,
    sub_zero]
  have h8 : Real.log 8 = 3 * Real.log 2 := by
    rw [show (8 : ℝ) = 2 ^ 3 by norm_num, Real.log_pow]; norm_num
  have h9 : Real.log 9 = 2 * Real.log 3 := by
    rw [show (9 : ℝ) = 3 ^ 2 by norm_num, Real.log_pow]; norm_num
  have hlt : Real.log 8 < Real.log 9 := Real.log_lt_log (by norm_num) (by norm_num)
  linarith

end Converses

/-! ## Section 2: The sharp rate against the Hölder rate -/

section HolderComparison

/-- `-t log t ≤ 2 √t` on `[0, 1]`. -/
theorem neg_mul_log_le_two_sqrt {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 1) :
    -(t * Real.log t) ≤ 2 * Real.sqrt t := by
  rcases h0.eq_or_lt with rfl | hpos
  · simp
  · set s := Real.sqrt t with hs_def
    have hs : 0 < s := Real.sqrt_pos.mpr hpos
    have hs1 : s ≤ 1 := Real.sqrt_le_one.mpr h1
    have ht : t = s * s := (Real.mul_self_sqrt h0).symm
    have hlogt : Real.log t = 2 * Real.log s := by rw [hs_def, Real.log_sqrt h0]; ring
    have hneg : -(Real.log s * s) ≤ 1 := by
      have := abs_lt.mp (Real.abs_log_mul_self_lt s hs hs1); linarith
    calc -(t * Real.log t) = 2 * s * (-(Real.log s * s)) := by rw [hlogt, ht]; ring
      _ ≤ 2 * s * 1 := mul_le_mul_of_nonneg_left hneg (by positivity)
      _ = 2 * s := by ring

/-- `-(1 - t) log (1 - t) ≤ t` for `t < 1`. -/
theorem neg_one_sub_mul_log_one_sub_le {t : ℝ} (h1 : t < 1) :
    -((1 - t) * Real.log (1 - t)) ≤ t := by
  have hpos : 0 < 1 - t := by linarith
  have h := Real.one_sub_inv_le_log_of_pos hpos
  have hmul := mul_le_mul_of_nonneg_left h hpos.le
  rw [mul_sub, mul_one, mul_inv_cancel₀ hpos.ne'] at hmul
  linarith

/-- **The sharp rate is strictly below the Hölder rate.** For `n ≥ 2` and `δ > 0`,
`qaryEntropy n (min δ (1 - 1/n)) < 4 √(2n) √δ`, the rate of `shannonEnt_continuity_tv`. -/
theorem qaryEntropy_min_lt_holder_rate {n : ℕ} (hn : 2 ≤ n) {δ : ℝ} (hδ : 0 < δ) :
    Real.qaryEntropy n (min δ (1 - 1 / (n : ℝ))) <
      4 * Real.sqrt (2 * (n : ℝ)) * Real.sqrt δ := by
  have hn' : (2 : ℝ) ≤ n := by exact_mod_cast hn
  set t := min δ (1 - 1 / (n : ℝ)) with ht_def
  have ht0 : 0 ≤ t := le_min hδ.le (one_sub_inv_mem hn).1
  have ht1 : t < 1 := (min_le_right _ _).trans_lt (one_sub_inv_mem hn).2
  have htδ : t ≤ δ := min_le_left _ _
  have hst : Real.sqrt t ≤ Real.sqrt δ := Real.sqrt_le_sqrt htδ
  have hsδ : 0 < Real.sqrt δ := Real.sqrt_pos.mpr hδ
  have ht_le_sqrt : t ≤ Real.sqrt t := by
    have h := Real.sqrt_le_sqrt ht1.le
    rw [Real.sqrt_one] at h
    calc t = Real.sqrt t * Real.sqrt t := (Real.mul_self_sqrt ht0).symm
      _ ≤ Real.sqrt t * 1 := mul_le_mul_of_nonneg_left h (Real.sqrt_nonneg t)
      _ = Real.sqrt t := mul_one _
  have hsn : 1 ≤ Real.sqrt (n : ℝ) := by
    rw [show (1 : ℝ) = Real.sqrt 1 from Real.sqrt_one.symm]; exact Real.sqrt_le_sqrt (by linarith)
  have hlogn : Real.log ((n : ℝ) - 1) ≤ 2 * Real.sqrt (n : ℝ) := by
    have h1 : Real.log ((n : ℝ) - 1) ≤ Real.log n := Real.log_le_log (by linarith) (by linarith)
    have h2 : Real.log n = 2 * Real.log (Real.sqrt n) := by
      rw [Real.log_sqrt (by linarith)]; ring
    have h3 := Real.log_le_sub_one_of_pos (Real.sqrt_pos.mpr (by linarith : (0 : ℝ) < n))
    linarith
  have hlog_nn : 0 ≤ Real.log ((n : ℝ) - 1) := Real.log_nonneg (by linarith)
  have hA : t * Real.log ((n : ℝ) - 1) ≤ Real.sqrt t * (2 * Real.sqrt (n : ℝ)) :=
    mul_le_mul ht_le_sqrt hlogn hlog_nn (Real.sqrt_nonneg t)
  have hB := neg_mul_log_le_two_sqrt ht0 ht1.le
  have hC := neg_one_sub_mul_log_one_sub_le ht1
  have hq : Real.qaryEntropy n t ≤ Real.sqrt t * (2 * Real.sqrt (n : ℝ) + 3) := by
    rw [qaryEntropy_eq_mul_log_add_binEntropy, binEntropy_eq_neg_mul_log]
    nlinarith
  have hs2 : (1.4 : ℝ) ≤ Real.sqrt 2 := by
    rw [show (1.4 : ℝ) = Real.sqrt (1.4 ^ 2) from (Real.sqrt_sq (by norm_num)).symm]
    exact Real.sqrt_le_sqrt (by norm_num)
  have hkey : 2 * Real.sqrt (n : ℝ) + 3 < 4 * Real.sqrt 2 * Real.sqrt (n : ℝ) := by nlinarith
  rw [Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 2)]
  calc Real.qaryEntropy n t ≤ Real.sqrt t * (2 * Real.sqrt (n : ℝ) + 3) := hq
    _ ≤ Real.sqrt δ * (2 * Real.sqrt (n : ℝ) + 3) :=
        mul_le_mul_of_nonneg_right hst (by positivity)
    _ < Real.sqrt δ * (4 * Real.sqrt 2 * Real.sqrt (n : ℝ)) := mul_lt_mul_of_pos_left hkey hsδ
    _ = 4 * (Real.sqrt 2 * Real.sqrt (n : ℝ)) * Real.sqrt δ := by ring

end HolderComparison

/-! ## Section 3: Support refinement and the exact modulus of degeneracy -/

section Refinements

/-- **Support-size refinement of the sharp bound.** If `p` and `q` vanish outside a finite set
`S`, then `|H(p) - H(q)| ≤ qaryEntropy |S| (TV(p, q))`. -/
theorem abs_shannonEnt_sub_le_qaryEntropy_of_support {X : Type*} [Fintype X] {p q : X → ℝ}
    (hp : IsProbDist p) (hq : IsProbDist q) (S : Finset X)
    (hS : ∀ x ∉ S, p x = 0 ∧ q x = 0) :
    |shannonEnt p - shannonEnt q| ≤ Real.qaryEntropy S.card (tvDist p q) := by
  have hsum : ∀ f : X → ℝ, (∀ x ∉ S, f x = 0) → ∑ x : S, f x = ∑ x, f x := fun f hf => by
    rw [Finset.sum_coe_sort S f]
    exact Finset.sum_subset (Finset.subset_univ S) fun x _ hx => hf x hx
  have hp' : IsProbDist (fun x : S => p x) :=
    ⟨fun x => hp.1 x, by rw [hsum p fun x hx => (hS x hx).1]; exact hp.2⟩
  have hq' : IsProbDist (fun x : S => q x) :=
    ⟨fun x => hq.1 x, by rw [hsum q fun x hx => (hS x hx).2]; exact hq.2⟩
  have hH : ∀ f : X → ℝ, (∀ x ∉ S, f x = 0) → shannonEnt (fun x : S => f x) = shannonEnt f :=
    fun f hf => by
      unfold shannonEnt
      rw [hsum (fun x => f x * Real.log (f x)) fun x hx => by rw [hf x hx, zero_mul]]
  have hTV : tvDist (fun x : S => p x) (fun x : S => q x) = tvDist p q := by
    unfold tvDist
    rw [hsum (fun x => |p x - q x|) fun x hx => by
      rw [(hS x hx).1, (hS x hx).2, sub_zero, abs_zero]]
  have h := abs_shannonEnt_sub_le_qaryEntropy hp' hq'
  rwa [hH p fun x hx => (hS x hx).1, hH q fun x hx => (hS x hx).2, hTV, Fintype.card_coe] at h

/-- The mean effect of a constant-row channel is its row. -/
theorem meanEffect_const_rows {X : Type*} [Fintype X] [Nonempty X] (p : X → ℝ) :
    meanEffect (fun _ : X => p) = p := funext fun y => by
  have hn_pos : (0 : ℝ) < Fintype.card X := by exact_mod_cast Fintype.card_pos
  unfold meanEffect
  rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  field_simp

/-- **Exact modulus of continuity of CE 2.0 degeneracy in row TV.** For `n = |X| ≥ 2` and
`δ ≥ 0`, the largest `|Deg T₁ - Deg T₂|` over stochastic channels with all row TVs `≤ δ` is
exactly `qaryEntropy n (min δ (1 - 1/n)) / log n`, attained by two constant-row channels. -/
theorem degeneracy_tv_modulus_isGreatest {X : Type*} [Fintype X] (hn : 2 ≤ Fintype.card X)
    {δ : ℝ} (hδ : 0 ≤ δ) :
    IsGreatest {d : ℝ | ∃ T₁ T₂ : X → X → ℝ, IsStochasticChannel T₁ ∧ IsStochasticChannel T₂ ∧
        (∀ x, tvDist (T₁ x) (T₂ x) ≤ δ) ∧ d = |degeneracy T₁ - degeneracy T₂|}
      (Real.qaryEntropy (Fintype.card X) (min δ (1 - 1 / (Fintype.card X : ℝ))) /
        Real.log (Fintype.card X : ℝ)) := by
  classical
  have hne : Nonempty X := Fintype.card_pos_iff.mp (by omega)
  obtain ⟨x₀⟩ := hne
  haveI : Nonempty X := ⟨x₀⟩
  have hn' : (2 : ℝ) ≤ (Fintype.card X : ℝ) := by exact_mod_cast hn
  obtain ⟨hthr0, hthr1⟩ := one_sub_inv_mem hn
  set ε := min δ (1 - 1 / (Fintype.card X : ℝ)) with hε
  have h0 : 0 ≤ ε := le_min hδ hthr0
  have h1 : ε ≤ 1 := (min_le_right _ _).trans hthr1.le
  have hlog_pos : 0 < Real.log (Fintype.card X : ℝ) := Real.log_pos (by linarith)
  set w : X → ℝ := fun x => if x = x₀ then 1 - ε else ε / ((Fintype.card X : ℝ) - 1) with hw
  set e : X → ℝ := fun x => if x = x₀ then (1 : ℝ) else 0 with he
  refine ⟨⟨fun _ => e, fun _ => w, fun _ => dirac_isProbDist x₀,
    fun _ => qaryWitness_isProbDist hn x₀ h0 h1, fun _ => ?_, ?_⟩, ?_⟩
  · rw [tvDist_symm, hw, he, qaryWitness_tvDist_eq hn x₀ h0]; exact min_le_left _ _
  · have hgap := qaryWitness_entropy_gap_eq hn x₀ h0
    have hH0 : shannonEnt e = 0 := shannonEnt_dirac x₀
    rw [← hw, ← he, hH0, sub_zero] at hgap
    unfold degeneracy
    rw [meanEffect_const_rows, meanEffect_const_rows, hH0, hgap, zero_div, sub_zero,
      show (1 : ℝ) - (1 - Real.qaryEntropy (Fintype.card X) ε / Real.log (Fintype.card X : ℝ)) =
        Real.qaryEntropy (Fintype.card X) ε / Real.log (Fintype.card X : ℝ) by ring,
      abs_of_nonneg (div_nonneg (Real.qaryEntropy_nonneg h0 h1) hlog_pos.le)]
  · rintro d ⟨T₁, T₂, hT₁, hT₂, hδ', rfl⟩
    exact degeneracy_tv_continuity_qary_min hT₁ hT₂ hn hδ'

end Refinements

/-! ## Section 4: Generic entropy inequalities on finite arrays -/

section EntropyInequalities

end EntropyInequalities

/-! ## Section 5: The maximal coupling -/

section MaximalCoupling

end MaximalCoupling

/-! ## Section 6: Sharp continuity of CE 2.0 causal primitives (factor 1, average TV) -/

section SharpCausalPrimitives

/-- **Sharp section-mirage law.** For every micro kernel, coarse-graining `π` with `|Q| ≥ 2` and
section `σ`, `|CP(T_σ) - CP(T̄_Hoel)| ≤ qaryEntropy |Q| (min ε (1 - 1/|Q|)) / log |Q|` with
`ε = lumpabilityDefect π K_macro` (factor `1`). -/
theorem ce2_section_mirage_hoel_bound_sharp {S Q : Type*} [Fintype S] [Nonempty S]
    [Fintype Q] [DecidableEq Q] (π : S → Q) {T_micro : S → S → ℝ}
    (hTm : IsStochasticChannel T_micro) (σ : Q → S) (hσ : ∀ q : Q, π (σ q) = q)
    (hn : 2 ≤ Fintype.card Q) :
    |causalPrimitives (sectionKernel π T_micro σ) -
      causalPrimitives (hoelMacroKernel π T_micro)| ≤
      Real.qaryEntropy (Fintype.card Q)
          (min (lumpabilityDefect π (channelComp T_micro (detGarbling π)))
            (1 - 1 / (Fintype.card Q : ℝ))) / Real.log (Fintype.card Q : ℝ) := by
  have hsurj : Function.Surjective π := fun q => ⟨σ q, hσ q⟩
  refine causalPrimitives_tv_continuity_sharp (sectionKernel_isStochasticChannel π hTm σ)
    (hoelMacroKernel_isStochasticChannel hsurj hTm) hn fun q => ?_
  have hle := hoelFiberAvg_tvDist_le_defect π (channelComp T_micro (detGarbling π)) (σ q)
  rw [hσ q] at hle
  exact hle

/-- **Sharp two-section sensitivity law.** Two sections of `π` differ in CE 2.0 causal primitives
by at most `qaryEntropy |Q| (min ε (1 - 1/|Q|)) / log |Q|`, `ε = lumpabilityDefect π K_macro`. -/
theorem ce2_two_sections_mirage_bound_sharp {S Q : Type*} [Fintype S] [Nonempty S]
    [Fintype Q] [DecidableEq Q] (π : S → Q) {T_micro : S → S → ℝ}
    (hTm : IsStochasticChannel T_micro) (σ₁ σ₂ : Q → S) (hσ₁ : ∀ q : Q, π (σ₁ q) = q)
    (hσ₂ : ∀ q : Q, π (σ₂ q) = q) (hn : 2 ≤ Fintype.card Q) :
    |causalPrimitives (sectionKernel π T_micro σ₁) -
      causalPrimitives (sectionKernel π T_micro σ₂)| ≤
      Real.qaryEntropy (Fintype.card Q)
          (min (lumpabilityDefect π (channelComp T_micro (detGarbling π)))
            (1 - 1 / (Fintype.card Q : ℝ))) / Real.log (Fintype.card Q : ℝ) :=
  causalPrimitives_tv_continuity_sharp (sectionKernel_isStochasticChannel π hTm σ₁)
    (sectionKernel_isStochasticChannel π hTm σ₂) hn fun q =>
    tvDist_le_lumpabilityDefect π (channelComp T_micro (detGarbling π))
      ((hσ₁ q).trans (hσ₂ q).symm)

end SharpCausalPrimitives

/-! ## Section 7: Sharp-rate Dobrushin ceiling on chain-of-thought causal emergence -/

section CoTCeiling

open AtlasWhitebox.Emergence.MultiscaleCausalEmergenceOfCoT
open AtlasWhitebox.Emergence.ChainOfThoughtRDTExpansion

/-- **Sharp-rate within-prompt Dobrushin ceiling on CoT causal emergence.** For every stochastic
CoT system `(q, ans)` (`1 ≤ |P|`, `2 ≤ |A|`),
`cotDeltaCP q ans ≤ ((1/|P|) ∑_p qaryEntropy |A| (min τ_p (1 - 1/|A|))) / log |A|` with
`τ_p = cotScratchpadDobrushin ans p`; this replaces the rate `4 √(2|A|) √τ_p` of
`cotDeltaCP_le_scratchpad_dobrushin_ceiling` (strictly smaller whenever `τ_p > 0`, by
`qaryEntropy_min_lt_holder_rate`). -/
theorem cotDeltaCP_le_scratchpad_dobrushin_ceiling_sharp
    {P C A : Type*} [Fintype P] [Fintype C] [Fintype A] [Nonempty C]
    {q : P → C → ℝ} (hq : IsStochasticChannel q)
    {ans : P × C → A → ℝ} (hans : IsStochasticChannel ans)
    (hP : 1 ≤ Fintype.card P) (hA : 2 ≤ Fintype.card A) :
    cotDeltaCP q ans ≤
      ((1 / (Fintype.card P : ℝ)) * ∑ p : P, Real.qaryEntropy (Fintype.card A)
          (min (cotScratchpadDobrushin ans p) (1 - 1 / (Fintype.card A : ℝ)))) /
        Real.log (Fintype.card A : ℝ) := by
  have hlogA : 0 < Real.log (Fintype.card A : ℝ) :=
    Real.log_pos (by exact_mod_cast (show 1 < Fintype.card A by omega))
  have hmarg := cotMarginal_isStochasticChannel hq hans
  have hmi_p : ∀ p : P, cotCondMI q ans p ≤ Real.qaryEntropy (Fintype.card A)
      (min (cotScratchpadDobrushin ans p) (1 - 1 / (Fintype.card A : ℝ))) := fun p => by
    rw [← cotCondMI_eq_ent_gap hq hans p]
    have hrow : ∀ c : C, shannonEnt (cotMarginal q ans p) - shannonEnt (ans (p, c)) ≤
        Real.qaryEntropy (Fintype.card A)
          (min (cotScratchpadDobrushin ans p) (1 - 1 / (Fintype.card A : ℝ))) := fun c => by
      have htv : tvDist (cotMarginal q ans p) (ans (p, c)) ≤ cotScratchpadDobrushin ans p := by
        rw [tvDist_symm]; exact tvDist_cotRow_marginal_le_scratchpadDobrushin hq ans p c
      exact (le_abs_self _).trans
        (abs_shannonEnt_sub_le_qaryEntropy_min (hmarg p) (hans (p, c)) hA htv)
    rw [show shannonEnt (cotMarginal q ans p) - ∑ c : C, q p c * shannonEnt (ans (p, c)) =
        ∑ c : C, q p c * (shannonEnt (cotMarginal q ans p) - shannonEnt (ans (p, c))) by
      rw [Finset.sum_congr rfl fun c _ => mul_sub _ _ _, Finset.sum_sub_distrib, ← Finset.sum_mul,
        (hq p).2, one_mul]]
    calc ∑ c : C, q p c * (shannonEnt (cotMarginal q ans p) - shannonEnt (ans (p, c)))
        ≤ ∑ c : C, q p c * Real.qaryEntropy (Fintype.card A)
            (min (cotScratchpadDobrushin ans p) (1 - 1 / (Fintype.card A : ℝ))) :=
          Finset.sum_le_sum fun c _ => mul_le_mul_of_nonneg_left (hrow c) ((hq p).1 c)
      _ = _ := by rw [← Finset.sum_mul, (hq p).2, one_mul]
  rw [cotDeltaCP_eq_avg_cotCondMI_div_log hq hans]
  exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left
    (Finset.sum_le_sum fun p _ => hmi_p p) (by positivity)) hlogA.le

/-- The hypotheses of `cotDeltaCP_le_scratchpad_dobrushin_ceiling_sharp` are jointly satisfiable. -/
theorem cotDeltaCP_ceiling_sharp_hypotheses_satisfiable :
    IsStochasticChannel (fun (_ : Unit) (_ : Unit) => (1 : ℝ)) ∧
      IsStochasticChannel (fun (_ : Unit × Unit) (_ : Bool) => (1 : ℝ) / 2) ∧
      1 ≤ Fintype.card Unit ∧ 2 ≤ Fintype.card Bool :=
  ⟨fun _ => ⟨fun _ => zero_le_one, by simp⟩, fun _ => ⟨fun _ => by norm_num, by norm_num⟩,
    by simp, by simp⟩

end CoTCeiling

end AtlasWhitebox.Emergence.SharpEntropyContinuity
