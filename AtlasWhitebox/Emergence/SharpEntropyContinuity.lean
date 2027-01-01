import Mathlib
import AtlasWhitebox.Emergence.ApproximateStochasticLumpabilityCE2
import SequenceOptim.Attention.LongContextAttentionDilution
import VerificationKernel.Kernel.Semantics.EntropyContinuity

/-!
# Sharp entropy continuity in total variation and sharp-rate CE 2.0 continuity

For probability vectors `p, q` on a finite set `X` of size `n`,
`|H(p) - H(q)| ≤ TV(p, q) log (n - 1) + h(TV(p, q)) = Real.qaryEntropy n (TV(p, q))`,
and the bound is attained for every value of the TV distance. This is the classical sharp
Fannes–Audenaert inequality (M. Fannes, CMP 31, 1973, gave the first, non-sharp, quantum form;
K. M. R. Audenaert, J. Phys. A 40, 2007, the sharp quantum form; Z. Zhang, IEEE TIT 53, 2007, and
S.-W. Ho and R. W. Yeung, IEEE TIT 56, 2010, the classical sharp form; I. Sason, IEEE TIT 59, 2013,
the maximal-coupling view). The proof is elementary: split `p = m + a`, `q = m + b` with
`m = min p q`, bound `H(p)` above by subadditivity of `-t log t`, `H(q)` below by its weighted
concavity, and bound the excess part by `LongContextAttentionDilution.gibbs_sum_le` on `n - 1`
points.

## Main results
* `shannonEnt_sub_le_qaryEntropy`, `abs_shannonEnt_sub_le_qaryEntropy`: the sharp bound, with no
  hypothesis on `n`. It generalises `LongContextAttentionDilution.fano_entropy_le` (the case
  `q = δ_{x₀}`) and supersedes the Hölder rate of `shannonEnt_continuity_tv`.
* `qaryWitness_tvDist_eq`, `qaryWitness_entropy_gap_eq` (transported from
  `fano_entropy_attained`), `qaryEntropy_continuity_attained`, `qaryEntropy_bound_is_optimal`,
  `entropy_gap_at_tv_isGreatest`: attainment at every `ε ∈ [0, 1]` by
  `(1 - ε) δ_{x₀} + ε · uniform(X \ {x₀})` against `δ_{x₀}`; `qaryEntropy_tvDist_dirac_eq_fano_bound`:
  at `q = δ_{x₀}` the bound is exactly that of `fano_entropy_le`.
* `abs_shannonEnt_sub_le_qaryEntropy_min`, `entropy_tv_modulus_isGreatest`: the exact modulus of
  continuity `δ ↦ qaryEntropy n (min δ (1 - 1/n))` of Shannon entropy in TV.
* CE 2.0 (Hoel et al., `arXiv:2503.13395`) at the sharp rate, replacing `√δ` by
  `qaryEntropy n δ`: `determinism_tv_continuity_qary`, `degeneracy_tv_continuity_qary_min`,
  `causalPrimitives_tv_continuity_qary`, `ce2_section_mirage_hoel_bound_qary`,
  `ce2_two_sections_mirage_bound_qary_min` (each `_min` form holds for every radius).
* Sharpness of the corollaries: `determinism_idChannel_sub_qarySymmetricChannel` (equality for every
  `ε`), `determinism_tv_modulus_isGreatest` (the exact modulus of determinism),
  `determinism_qary_bound_fails_past_threshold` (the hypothesis `δ ≤ 1 - 1/n` cannot be dropped),
  and `ce2_section_mirage_qary_hypotheses_attainable` (non-vacuity at every defect in `[0, 1/2]`).

## Scope and what is not claimed
* Natural logarithms throughout; `tvDist` is `AutoregressiveResponseRDT.tvDist = (1/2) ∑ |p - q|`.
* The causal-primitives and section-mirage bounds here carry the factor `2` of the triangle
  inequality `|ΔCP| ≤ |ΔDet| + |ΔDeg|` and are loose by that factor: the companion module
  `SharpEntropyContinuityModuli` proves them without it (`causalPrimitives_tv_continuity_sharp`),
  and that bound is attained.
* `qaryWitness_entropy_gap_eq` is stated for `ε ≥ 0` only (negative `ε` is not a TV value).
* Classical (commutative) entropy only; no quantum statement is made.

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

/-! ## Section 1: Bridges to Mathlib's entropy functions and to the Fano file -/

section Bridges

end Bridges

/-! ## Section 2: Pointwise inequalities for `t log t` -/

section Pointwise

/-- Superadditivity of `t log t` on `[0, ∞)`, i.e. subadditivity of `-t log t`. -/
theorem mul_log_add_mul_log_le {x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) :
    x * Real.log x + y * Real.log y ≤ (x + y) * Real.log (x + y) := by
  have h1 : x * Real.log x ≤ x * Real.log (x + y) := by
    rcases hx.eq_or_lt with rfl | hxpos
    · simp
    · exact mul_le_mul_of_nonneg_left (Real.log_le_log hxpos (by linarith)) hxpos.le
  have h2 : y * Real.log y ≤ y * Real.log (x + y) := by
    rcases hy.eq_or_lt with rfl | hypos
    · simp
    · exact mul_le_mul_of_nonneg_left (Real.log_le_log hypos (by linarith)) hypos.le
  have h3 := add_mul x y (Real.log (x + y))
  linarith

/-- `b log b ≤ b log ε` for `0 ≤ b ≤ ε`. -/
theorem mul_log_le_mul_log_of_le {b ε : ℝ} (hb : 0 ≤ b) (hbε : b ≤ ε) :
    b * Real.log b ≤ b * Real.log ε := by
  rcases hb.eq_or_lt with rfl | hbpos
  · simp
  · exact mul_le_mul_of_nonneg_left (Real.log_le_log hbpos hbε) hbpos.le

end Pointwise

/-! ## Section 3: The sharp continuity bound -/

section SharpBound

/-- **Sharp one-sided entropy continuity (Fannes–Audenaert / Zhang classical form).**
For probability vectors `p, q` on a finite set `X` with `n = |X|`,
`H(p) - H(q) ≤ TV(p, q) log (n - 1) + h(TV(p, q)) = qaryEntropy n (TV(p, q))`.
No lower bound on `n` is needed: when `TV(p, q) > 0` the proof itself produces two distinct
points. -/
theorem shannonEnt_sub_le_qaryEntropy {X : Type*} [Fintype X] {p q : X → ℝ}
    (hp : IsProbDist p) (hq : IsProbDist q) :
    shannonEnt p - shannonEnt q ≤ Real.qaryEntropy (Fintype.card X) (tvDist p q) := by
  classical
  set ε := tvDist p q with hε_def
  have hε0 : 0 ≤ ε := tvDist_nonneg p q
  have hε1 : ε ≤ 1 := tvDist_le_one hp hq
  obtain ⟨m, hm⟩ : ∃ m : X → ℝ, ∀ x, m x = min (p x) (q x) := ⟨_, fun _ => rfl⟩
  obtain ⟨a, ha⟩ : ∃ a : X → ℝ, ∀ x, a x = p x - m x := ⟨_, fun _ => rfl⟩
  obtain ⟨b, hb⟩ : ∃ b : X → ℝ, ∀ x, b x = q x - m x := ⟨_, fun _ => rfl⟩
  have hm0 : ∀ x, 0 ≤ m x := fun x => by rw [hm]; exact le_min (hp.1 x) (hq.1 x)
  have ha0 : ∀ x, 0 ≤ a x := fun x => by rw [ha, hm]; exact sub_nonneg.2 (min_le_left _ _)
  have hb0 : ∀ x, 0 ≤ b x := fun x => by rw [hb, hm]; exact sub_nonneg.2 (min_le_right _ _)
  have hab : ∀ x, a x = 0 ∨ b x = 0 := fun x => by
    rcases le_total (p x) (q x) with h | h
    · left; rw [ha, hm, min_eq_left h, sub_self]
    · right; rw [hb, hm, min_eq_right h, sub_self]
  have hapb : ∀ x, a x + b x = |p x - q x| := fun x => by
    rw [ha, hb, hm]
    rcases le_total (p x) (q x) with h | h
    · rw [min_eq_left h, abs_of_nonpos (by linarith)]; ring
    · rw [min_eq_right h, abs_of_nonneg (by linarith)]; ring
  have hpm : ∀ x, p x = m x + a x := fun x => by rw [ha]; ring
  have hqm : ∀ x, q x = m x + b x := fun x => by rw [hb]; ring
  have hsums : ∑ x, a x = ε ∧ ∑ x, b x = ε := by
    have h1 : ∑ x, (a x + b x) = 2 * ε := by
      rw [Finset.sum_congr rfl fun x _ => hapb x, hε_def]; unfold tvDist; ring
    have h2 : ∑ x, (a x - b x) = 0 := by
      rw [Finset.sum_congr rfl fun x _ => show a x - b x = p x - q x by
        rw [hpm x, hqm x]; ring, Finset.sum_sub_distrib, hp.2, hq.2, sub_self]
    rw [Finset.sum_add_distrib] at h1
    rw [Finset.sum_sub_distrib] at h2
    constructor <;> linarith
  obtain ⟨hsa, hsb⟩ := hsums
  have hsm : ∑ x, m x = 1 - ε := by
    have h := hp.2
    rw [Finset.sum_congr rfl fun x _ => hpm x, Finset.sum_add_distrib, hsa] at h
    linarith
  -- upper bound on `H(p)` by subadditivity of `-t log t`
  have hHp : shannonEnt p ≤ -(∑ x, m x * Real.log (m x)) - ∑ x, a x * Real.log (a x) := by
    have hsup := Finset.sum_le_sum fun x (_ : x ∈ (Finset.univ : Finset X)) =>
      mul_log_add_mul_log_le (hm0 x) (ha0 x)
    rw [Finset.sum_add_distrib] at hsup
    have hrw : ∑ x, p x * Real.log (p x) = ∑ x, (m x + a x) * Real.log (m x + a x) :=
      Finset.sum_congr rfl fun x _ => by rw [hpm x]
    unfold shannonEnt
    linarith
  -- lower bound on `H(q)` by concavity of `-t log t` with weights `1 - ε, ε`
  have hHq : -(∑ x, m x * Real.log (m x)) - (∑ x, b x * Real.log (b x)) - Real.binEntropy ε ≤
      shannonEnt q := by
    have hrw : ∑ x, q x * Real.log (q x) = ∑ x, (m x + b x) * Real.log (m x + b x) :=
      Finset.sum_congr rfl fun x _ => by rw [hqm x]
    rcases hε0.eq_or_lt with hε0' | hεpos
    · have hbz : ∀ x, b x = 0 := fun x =>
        (Finset.sum_eq_zero_iff_of_nonneg fun y _ => hb0 y).mp (hsb.trans hε0'.symm) x
          (Finset.mem_univ x)
      have hrw' : ∑ x, q x * Real.log (q x) = ∑ x, m x * Real.log (m x) :=
        Finset.sum_congr rfl fun x _ => by rw [hqm x, hbz x, add_zero]
      have hb' : ∑ x, b x * Real.log (b x) = 0 :=
        Finset.sum_eq_zero fun x _ => by rw [hbz x, zero_mul]
      unfold shannonEnt
      rw [hrw', hb', ← hε0', Real.binEntropy_zero]
      linarith
    · rcases hε1.eq_or_lt with hε1' | hεlt1
      · have hmz : ∀ x, m x = 0 := fun x =>
          (Finset.sum_eq_zero_iff_of_nonneg fun y _ => hm0 y).mp (by rw [hsm, hε1', sub_self]) x
            (Finset.mem_univ x)
        have hrw' : ∑ x, q x * Real.log (q x) = ∑ x, b x * Real.log (b x) :=
          Finset.sum_congr rfl fun x _ => by rw [hqm x, hmz x, zero_add]
        have hm' : ∑ x, m x * Real.log (m x) = 0 :=
          Finset.sum_eq_zero fun x _ => by rw [hmz x, zero_mul]
        unfold shannonEnt
        rw [hrw', hm', hε1', Real.binEntropy_one]
        linarith
      · have hcav := Finset.sum_le_sum fun x (_ : x ∈ (Finset.univ : Finset X)) =>
          mul_log_add_le_of_weights (hm0 x) (hb0 x) hεpos hεlt1
        rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_add_distrib] at hcav
        have e1 : ∑ x, m x * Real.log (1 - ε) = (1 - ε) * Real.log (1 - ε) := by
          rw [← Finset.sum_mul, hsm]
        have e2 : ∑ x, b x * Real.log ε = ε * Real.log ε := by
          rw [← Finset.sum_mul, hsb]
        rw [e1, e2] at hcav
        unfold shannonEnt
        rw [binEntropy_eq_neg_mul_log]
        linarith
  -- the excess `a` lives on at most `n - 1` points
  have hA : -(∑ x, a x * Real.log (a x)) ≤
      -(ε * Real.log ε) + ε * Real.log ((Fintype.card X : ℝ) - 1) := by
    rcases hε0.eq_or_lt with hε0' | hεpos
    · have haz : ∀ x, a x = 0 := fun x =>
        (Finset.sum_eq_zero_iff_of_nonneg fun y _ => ha0 y).mp (hsa.trans hε0'.symm) x
          (Finset.mem_univ x)
      have ha' : ∑ x, a x * Real.log (a x) = 0 :=
        Finset.sum_eq_zero fun x _ => by rw [haz x, zero_mul]
      rw [ha', ← hε0']; simp
    · obtain ⟨x₀, hx₀⟩ : ∃ x₀, 0 < b x₀ := by
        by_contra hcon
        have : ∑ x, b x ≤ 0 := Finset.sum_nonpos fun x _ => not_lt.mp fun h => hcon ⟨x, h⟩
        linarith
      obtain ⟨x₁, hx₁⟩ : ∃ x₁, 0 < a x₁ := by
        by_contra hcon
        have : ∑ x, a x ≤ 0 := Finset.sum_nonpos fun x _ => not_lt.mp fun h => hcon ⟨x, h⟩
        linarith
      have ha_x₀ : a x₀ = 0 := (hab x₀).resolve_right hx₀.ne'
      have hne : x₁ ≠ x₀ := fun h => by rw [h, ha_x₀] at hx₁; exact lt_irrefl 0 hx₁
      have hcard : 1 < Fintype.card X := Fintype.one_lt_card_iff.mpr ⟨x₁, x₀, hne⟩
      have hN1_pos : (0 : ℝ) < (Fintype.card X : ℝ) - 1 := by
        have : (2 : ℝ) ≤ (Fintype.card X : ℝ) := by exact_mod_cast hcard
        linarith
      have hcard_erase : ((Finset.univ.erase x₀).card : ℝ) = (Fintype.card X : ℝ) - 1 := by
        rw [Finset.card_erase_of_mem (Finset.mem_univ x₀), Finset.card_univ,
          Nat.cast_sub (by omega : 1 ≤ Fintype.card X), Nat.cast_one]
      set r : ℝ := ε / ((Fintype.card X : ℝ) - 1) with hr_def
      have hr_pos : 0 < r := div_pos hεpos hN1_pos
      have hg := VerificationKernel.Foundations.Attention.LongContextAttentionDilution.gibbs_sum_le
        (Finset.univ.erase x₀) a (fun _ => r) (fun x _ => ha0 x) (fun _ _ => hr_pos)
      have hsa' : ∑ x ∈ Finset.univ.erase x₀, a x = ε := by
        rw [← hsa, ← Finset.add_sum_erase _ _ (Finset.mem_univ x₀), ha_x₀, zero_add]
      have hsal : ∑ x ∈ Finset.univ.erase x₀, a x * Real.log (a x) =
          ∑ x, a x * Real.log (a x) := by
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ x₀), ha_x₀, zero_mul, zero_add]
      have hsr : ∑ _x ∈ Finset.univ.erase x₀, r = ε := by
        rw [Finset.sum_const, nsmul_eq_mul, hcard_erase, hr_def]
        field_simp
      have hsrl : ∑ x ∈ Finset.univ.erase x₀, a x * Real.log r =
          ε * (Real.log ε - Real.log ((Fintype.card X : ℝ) - 1)) := by
        rw [← Finset.sum_mul, hsa', hr_def, Real.log_div hεpos.ne' hN1_pos.ne']
      rw [hsrl, hsal, hsr, hsa', sub_self] at hg
      linarith
  -- the deficit `b` has `∑ b log b ≤ ε log ε`
  have hB : ∑ x, b x * Real.log (b x) ≤ ε * Real.log ε := by
    have hble : ∀ x, b x ≤ ε := fun x =>
      hsb ▸ Finset.single_le_sum (fun y _ => hb0 y) (Finset.mem_univ x)
    have h := Finset.sum_le_sum fun x (_ : x ∈ (Finset.univ : Finset X)) =>
      mul_log_le_mul_log_of_le (hb0 x) (hble x)
    rwa [← Finset.sum_mul, hsb] at h
  rw [qaryEntropy_eq_mul_log_add_binEntropy]
  linarith

/-- **Sharp entropy continuity (Fannes–Audenaert / Zhang classical form).**
`|H(p) - H(q)| ≤ qaryEntropy n (TV(p, q)) = TV log (n - 1) + h(TV)` for all probability vectors
`p, q` on a finite set of size `n`. -/
theorem abs_shannonEnt_sub_le_qaryEntropy {X : Type*} [Fintype X] {p q : X → ℝ}
    (hp : IsProbDist p) (hq : IsProbDist q) :
    |shannonEnt p - shannonEnt q| ≤ Real.qaryEntropy (Fintype.card X) (tvDist p q) := by
  rw [abs_le]
  constructor
  · have h := shannonEnt_sub_le_qaryEntropy hq hp
    rw [tvDist_symm] at h
    linarith
  · exact shannonEnt_sub_le_qaryEntropy hp hq

end SharpBound

/-! ## Section 4: Attainment for every `ε`, optimality and the exact modulus -/

section Attainment

/-- **Optimality of the sharp bound.** For `n = |X| ≥ 2` and every `ε ∈ [0, 1]` there are
probability vectors at TV distance exactly `ε` whose entropies differ by exactly
`qaryEntropy n ε`. -/
theorem qaryEntropy_bound_is_optimal {X : Type*} [Fintype X] (hn : 2 ≤ Fintype.card X)
    {ε : ℝ} (h0 : 0 ≤ ε) (h1 : ε ≤ 1) :
    ∃ p q : X → ℝ, IsProbDist p ∧ IsProbDist q ∧ tvDist p q = ε ∧
      |shannonEnt p - shannonEnt q| = Real.qaryEntropy (Fintype.card X) ε := by
  classical
  have : Nonempty X := Fintype.card_pos_iff.mp (by omega)
  obtain ⟨x₀⟩ := this
  refine ⟨_, _, qaryWitness_isProbDist hn x₀ h0 h1, dirac_isProbDist x₀,
    qaryWitness_tvDist_eq hn x₀ h0, ?_⟩
  rw [qaryWitness_entropy_gap_eq hn x₀ h0, abs_of_nonneg (Real.qaryEntropy_nonneg h0 h1)]

/-- **Exact value of the extremal problem at fixed TV.** For `n ≥ 2` and `ε ∈ [0, 1]`,
`qaryEntropy n ε` is the greatest entropy gap over pairs of distributions at TV distance `ε`. -/
theorem entropy_gap_at_tv_isGreatest {X : Type*} [Fintype X] (hn : 2 ≤ Fintype.card X)
    {ε : ℝ} (h0 : 0 ≤ ε) (h1 : ε ≤ 1) :
    IsGreatest {d : ℝ | ∃ p q : X → ℝ, IsProbDist p ∧ IsProbDist q ∧ tvDist p q = ε ∧
        d = |shannonEnt p - shannonEnt q|} (Real.qaryEntropy (Fintype.card X) ε) := by
  refine ⟨?_, ?_⟩
  · obtain ⟨p, q, hp, hq, htv, hgap⟩ := qaryEntropy_bound_is_optimal hn h0 h1
    exact ⟨p, q, hp, hq, htv, hgap.symm⟩
  · rintro d ⟨p, q, hp, hq, rfl, rfl⟩
    exact abs_shannonEnt_sub_le_qaryEntropy hp hq

/-- **Sharp bound with no restriction on the TV radius.** If `TV(p, q) ≤ δ` then
`|H(p) - H(q)| ≤ qaryEntropy n (min δ (1 - 1/n))`. Below the threshold `1 - 1/n` this is the
sharp bound at `δ` (by monotonicity of `qaryEntropy n` on `[0, 1 - 1/n]`); above it, it is
the trivial bound `log n = qaryEntropy n (1 - 1/n)`. -/
theorem abs_shannonEnt_sub_le_qaryEntropy_min {X : Type*} [Fintype X] {p q : X → ℝ}
    (hp : IsProbDist p) (hq : IsProbDist q) (hn : 2 ≤ Fintype.card X) {δ : ℝ}
    (hδ : tvDist p q ≤ δ) :
    |shannonEnt p - shannonEnt q| ≤
      Real.qaryEntropy (Fintype.card X) (min δ (1 - 1 / (Fintype.card X : ℝ))) := by
  have hn' : (2 : ℝ) ≤ (Fintype.card X : ℝ) := by exact_mod_cast hn
  have hthr : 0 ≤ 1 - 1 / (Fintype.card X : ℝ) := by
    rw [sub_nonneg, div_le_one (by linarith)]; linarith
  have ht0 := tvDist_nonneg p q
  by_cases ht : tvDist p q ≤ 1 - 1 / (Fintype.card X : ℝ)
  · refine (abs_shannonEnt_sub_le_qaryEntropy hp hq).trans ?_
    exact (Real.qaryEntropy_strictMonoOn hn).monotoneOn ⟨ht0, ht⟩
      ⟨le_min (ht0.trans hδ) hthr, min_le_right _ _⟩ (le_min hδ ht)
  · push Not at ht
    rw [min_eq_right (by linarith), qaryEntropy_one_sub_inv_eq_log hn]
    have hn1 : 1 ≤ Fintype.card X := by omega
    rw [abs_le]
    constructor <;> linarith [shannonEnt_nonneg hp, shannonEnt_nonneg hq,
      shannonEnt_le_log_card hp hn1, shannonEnt_le_log_card hq hn1]

/-- **Exact modulus of continuity of Shannon entropy in TV.** For `n = |X| ≥ 2` and `δ ≥ 0`,
the largest entropy gap over pairs of distributions with `TV ≤ δ` is exactly
`qaryEntropy n (min δ (1 - 1/n))` (which equals `log n` once `δ ≥ 1 - 1/n`). -/
theorem entropy_tv_modulus_isGreatest {X : Type*} [Fintype X] (hn : 2 ≤ Fintype.card X)
    {δ : ℝ} (hδ : 0 ≤ δ) :
    IsGreatest {d : ℝ | ∃ p q : X → ℝ, IsProbDist p ∧ IsProbDist q ∧ tvDist p q ≤ δ ∧
        d = |shannonEnt p - shannonEnt q|}
      (Real.qaryEntropy (Fintype.card X) (min δ (1 - 1 / (Fintype.card X : ℝ)))) := by
  have hn' : (2 : ℝ) ≤ (Fintype.card X : ℝ) := by exact_mod_cast hn
  have hthr0 : 0 ≤ 1 - 1 / (Fintype.card X : ℝ) := by
    rw [sub_nonneg, div_le_one (by linarith)]; linarith
  have hthr1 : 1 - 1 / (Fintype.card X : ℝ) ≤ 1 := by
    have : 0 ≤ 1 / (Fintype.card X : ℝ) := by positivity
    linarith
  refine ⟨?_, ?_⟩
  · obtain ⟨p, q, hp, hq, htv, hgap⟩ := qaryEntropy_bound_is_optimal hn
      (le_min hδ hthr0) ((min_le_right _ _).trans hthr1)
    exact ⟨p, q, hp, hq, htv.le.trans (min_le_left _ _), hgap.symm⟩
  · rintro d ⟨p, q, hp, hq, htv, rfl⟩
    exact abs_shannonEnt_sub_le_qaryEntropy_min hp hq hn htv

/-- **Attainment for every `ε` (the spec's combined form).** For `n = |X| ≥ 2`, `x₀ : X` and
`ε ≥ 0`, the witness `p_ε` and `q = δ_{x₀}` satisfy `TV(p_ε, q) = ε` and
`H(p_ε) - H(q) = qaryEntropy n ε`. -/
theorem qaryEntropy_continuity_attained {X : Type*} [Fintype X] [DecidableEq X]
    (hn : 2 ≤ Fintype.card X) (x₀ : X) {ε : ℝ} (h0 : 0 ≤ ε) :
    tvDist (fun x => if x = x₀ then 1 - ε else ε / ((Fintype.card X : ℝ) - 1))
        (fun x => if x = x₀ then (1 : ℝ) else 0) = ε ∧
      shannonEnt (fun x => if x = x₀ then 1 - ε else ε / ((Fintype.card X : ℝ) - 1)) -
        shannonEnt (fun x => if x = x₀ then (1 : ℝ) else 0) = Real.qaryEntropy (Fintype.card X) ε :=
  ⟨qaryWitness_tvDist_eq hn x₀ h0, qaryWitness_entropy_gap_eq hn x₀ h0⟩

/-- TV distance to a Dirac vector: `TV(p, δ_{x₀}) = 1 - p x₀`. -/
theorem tvDist_dirac_eq {X : Type*} [Fintype X] [DecidableEq X] {p : X → ℝ}
    (hp : IsProbDist p) (x₀ : X) :
    tvDist p (fun x => if x = x₀ then (1 : ℝ) else 0) = 1 - p x₀ := by
  have hrest : ∀ x ∈ Finset.univ.erase x₀,
      |p x - (if x = x₀ then (1 : ℝ) else 0)| = p x := fun x hx => by
    rw [if_neg (Finset.ne_of_mem_erase hx), sub_zero, abs_of_nonneg (hp.1 x)]
  have hsum := hp.2
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ x₀)] at hsum
  have hrest_nn : 0 ≤ ∑ x ∈ Finset.univ.erase x₀, p x := Finset.sum_nonneg fun x _ => hp.1 x
  unfold tvDist
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ x₀), Finset.sum_congr rfl hrest]
  simp only [↓reduceIte]
  rw [abs_of_nonpos (by linarith : p x₀ - 1 ≤ 0)]
  linarith

/-- **Fano's ceiling is the Dirac case of the sharp bound.** At `q = δ_{x₀}` the right side
`qaryEntropy n (TV(p, q))` of `shannonEnt_sub_le_qaryEntropy` is exactly the right side
`h(p x₀) + (1 - p x₀) log (n - 1)` of `LongContextAttentionDilution.fano_entropy_le`. -/
theorem qaryEntropy_tvDist_dirac_eq_fano_bound {X : Type*} [Fintype X] [DecidableEq X]
    {p : X → ℝ} (hp : IsProbDist p) (x₀ : X) :
    Real.qaryEntropy (Fintype.card X) (tvDist p (fun x => if x = x₀ then (1 : ℝ) else 0)) =
      VerificationKernel.Foundations.Attention.LongContextAttentionDilution.binaryEntropy (p x₀) +
        (1 - p x₀) * Real.log ((Fintype.card X : ℝ) - 1) := by
  rw [tvDist_dirac_eq hp x₀, qaryEntropy_eq_mul_log_add_binEntropy, Real.binEntropy_one_sub,
    binaryEntropy_eq_binEntropy]
  ring

end Attainment

/-! ## Section 5: CE 2.0 corollaries at the sharp rate -/

section CausalEmergence

/-- **Sharp TV continuity of CE 2.0 determinism, any radius.** If every row pair satisfies
`TV(T₁ q, T₂ q) ≤ δ` then `|Det T₁ - Det T₂| ≤ qaryEntropy n (min δ (1 - 1/n)) / log n`. -/
theorem determinism_tv_continuity_qary_min {Q : Type*} [Fintype Q]
    {T₁ T₂ : Q → Q → ℝ} (hT₁ : IsStochasticChannel T₁) (hT₂ : IsStochasticChannel T₂)
    (hn : 2 ≤ Fintype.card Q) {δ : ℝ} (hδ : ∀ q : Q, tvDist (T₁ q) (T₂ q) ≤ δ) :
    |determinism T₁ - determinism T₂| ≤
      Real.qaryEntropy (Fintype.card Q) (min δ (1 - 1 / (Fintype.card Q : ℝ))) /
        Real.log (Fintype.card Q : ℝ) := by
  have hn1 : 1 ≤ Fintype.card Q := by omega
  have hn_pos : (0 : ℝ) < (Fintype.card Q : ℝ) := by exact_mod_cast hn1
  have hlog_pos : 0 < Real.log (Fintype.card Q : ℝ) :=
    Real.log_pos (by exact_mod_cast (show 1 < Fintype.card Q by omega))
  set B := Real.qaryEntropy (Fintype.card Q) (min δ (1 - 1 / (Fintype.card Q : ℝ)))
  have hmre : |meanRowEnt T₁ - meanRowEnt T₂| ≤ B := by
    have hdiff : meanRowEnt T₁ - meanRowEnt T₂ =
        (1 / (Fintype.card Q : ℝ)) * ∑ q : Q, (shannonEnt (T₁ q) - shannonEnt (T₂ q)) := by
      unfold meanRowEnt; rw [← mul_sub, ← Finset.sum_sub_distrib]
    rw [hdiff, abs_mul, abs_of_pos (one_div_pos.mpr hn_pos)]
    calc (1 / (Fintype.card Q : ℝ)) * |∑ q : Q, (shannonEnt (T₁ q) - shannonEnt (T₂ q))|
        ≤ (1 / (Fintype.card Q : ℝ)) * ∑ q : Q, |shannonEnt (T₁ q) - shannonEnt (T₂ q)| :=
          mul_le_mul_of_nonneg_left (Finset.abs_sum_le_sum_abs _ _) (by positivity)
      _ ≤ (1 / (Fintype.card Q : ℝ)) * ∑ _q : Q, B :=
          mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun q _ =>
            abs_shannonEnt_sub_le_qaryEntropy_min (hT₁ q) (hT₂ q) hn (hδ q)) (by positivity)
      _ = B := by rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]; field_simp
  unfold determinism
  rw [show (1 - meanRowEnt T₁ / Real.log (Fintype.card Q : ℝ)) -
        (1 - meanRowEnt T₂ / Real.log (Fintype.card Q : ℝ)) =
      -(meanRowEnt T₁ - meanRowEnt T₂) / Real.log (Fintype.card Q : ℝ) by ring,
    abs_div, abs_neg, abs_of_pos hlog_pos]
  exact div_le_div_of_nonneg_right hmre hlog_pos.le

/-- **Sharp TV continuity of CE 2.0 determinism** (the form with `δ ≤ 1 - 1/n`):
`|Det T₁ - Det T₂| ≤ qaryEntropy n δ / log n`. -/
theorem determinism_tv_continuity_qary {Q : Type*} [Fintype Q]
    {T₁ T₂ : Q → Q → ℝ} (hT₁ : IsStochasticChannel T₁) (hT₂ : IsStochasticChannel T₂)
    (hn : 2 ≤ Fintype.card Q) {δ : ℝ} (hδ1 : δ ≤ 1 - 1 / (Fintype.card Q : ℝ))
    (hδ : ∀ q : Q, tvDist (T₁ q) (T₂ q) ≤ δ) :
    |determinism T₁ - determinism T₂| ≤
      Real.qaryEntropy (Fintype.card Q) δ / Real.log (Fintype.card Q : ℝ) := by
  have h := determinism_tv_continuity_qary_min hT₁ hT₂ hn hδ
  rwa [min_eq_left hδ1] at h

/-- **Sharp TV continuity of CE 2.0 degeneracy, any radius.** If every row pair satisfies
`TV(T₁ q, T₂ q) ≤ δ` then `|Deg T₁ - Deg T₂| ≤ qaryEntropy n (min δ (1 - 1/n)) / log n`. -/
theorem degeneracy_tv_continuity_qary_min {Q : Type*} [Fintype Q]
    {T₁ T₂ : Q → Q → ℝ} (hT₁ : IsStochasticChannel T₁) (hT₂ : IsStochasticChannel T₂)
    (hn : 2 ≤ Fintype.card Q) {δ : ℝ} (hδ : ∀ q : Q, tvDist (T₁ q) (T₂ q) ≤ δ) :
    |degeneracy T₁ - degeneracy T₂| ≤
      Real.qaryEntropy (Fintype.card Q) (min δ (1 - 1 / (Fintype.card Q : ℝ))) /
        Real.log (Fintype.card Q : ℝ) := by
  have hn1 : 1 ≤ Fintype.card Q := by omega
  have hlog_pos : 0 < Real.log (Fintype.card Q : ℝ) :=
    Real.log_pos (by exact_mod_cast (show 1 < Fintype.card Q by omega))
  have hme := abs_shannonEnt_sub_le_qaryEntropy_min (meanEffect_isProbDist hT₁ hn1)
    (meanEffect_isProbDist hT₂ hn1) hn (tvDist_meanEffect_le hn1 T₁ T₂ hδ)
  unfold degeneracy
  rw [show (1 - shannonEnt (meanEffect T₁) / Real.log (Fintype.card Q : ℝ)) -
        (1 - shannonEnt (meanEffect T₂) / Real.log (Fintype.card Q : ℝ)) =
      -(shannonEnt (meanEffect T₁) - shannonEnt (meanEffect T₂)) / Real.log (Fintype.card Q : ℝ)
        by ring,
    abs_div, abs_neg, abs_of_pos hlog_pos]
  exact div_le_div_of_nonneg_right hme hlog_pos.le

/-- **Sharp-rate TV continuity of CE 2.0 causal primitives, any radius.**
`|CP T₁ - CP T₂| ≤ 2 qaryEntropy n (min δ (1 - 1/n)) / log n`. -/
theorem causalPrimitives_tv_continuity_qary_min {Q : Type*} [Fintype Q]
    {T₁ T₂ : Q → Q → ℝ} (hT₁ : IsStochasticChannel T₁) (hT₂ : IsStochasticChannel T₂)
    (hn : 2 ≤ Fintype.card Q) {δ : ℝ} (hδ : ∀ q : Q, tvDist (T₁ q) (T₂ q) ≤ δ) :
    |causalPrimitives T₁ - causalPrimitives T₂| ≤
      2 * Real.qaryEntropy (Fintype.card Q) (min δ (1 - 1 / (Fintype.card Q : ℝ))) /
        Real.log (Fintype.card Q : ℝ) := by
  have hdet := determinism_tv_continuity_qary_min hT₁ hT₂ hn hδ
  have hdeg := degeneracy_tv_continuity_qary_min hT₁ hT₂ hn hδ
  unfold causalPrimitives
  have htri : |(determinism T₁ - degeneracy T₁) - (determinism T₂ - degeneracy T₂)| ≤
      |determinism T₁ - determinism T₂| + |degeneracy T₁ - degeneracy T₂| := by
    rw [show (determinism T₁ - degeneracy T₁) - (determinism T₂ - degeneracy T₂) =
        (determinism T₁ - determinism T₂) + (-(degeneracy T₁ - degeneracy T₂)) by ring]
    exact (abs_add_le _ _).trans_eq (by rw [abs_neg])
  have hsum : ∀ B L : ℝ, B / L + B / L = 2 * B / L := fun B L => by ring
  linarith [hsum (Real.qaryEntropy (Fintype.card Q) (min δ (1 - 1 / (Fintype.card Q : ℝ))))
    (Real.log (Fintype.card Q : ℝ))]

/-- **Sharp-rate TV continuity of CE 2.0 causal primitives** (the form with `δ ≤ 1 - 1/n`):
`|CP T₁ - CP T₂| ≤ 2 qaryEntropy n δ / log n`. -/
theorem causalPrimitives_tv_continuity_qary {Q : Type*} [Fintype Q]
    {T₁ T₂ : Q → Q → ℝ} (hT₁ : IsStochasticChannel T₁) (hT₂ : IsStochasticChannel T₂)
    (hn : 2 ≤ Fintype.card Q) {δ : ℝ} (hδ1 : δ ≤ 1 - 1 / (Fintype.card Q : ℝ))
    (hδ : ∀ q : Q, tvDist (T₁ q) (T₂ q) ≤ δ) :
    |causalPrimitives T₁ - causalPrimitives T₂| ≤
      2 * Real.qaryEntropy (Fintype.card Q) δ / Real.log (Fintype.card Q : ℝ) := by
  have h := causalPrimitives_tv_continuity_qary_min hT₁ hT₂ hn hδ
  rwa [min_eq_left hδ1] at h

/-- **Sharp-rate section-mirage law, any defect.** For every micro kernel, coarse-graining
`π` with `|Q| ≥ 2` and section `σ`, `|CP(T_σ) - CP(T̄_Hoel)| ≤ 2 qaryEntropy n (min ε (1 - 1/n)) / log n`
with `ε = lumpabilityDefect π K_macro`. -/
theorem ce2_section_mirage_hoel_bound_qary_min {S Q : Type*} [Fintype S] [Nonempty S]
    [Fintype Q] [DecidableEq Q] (π : S → Q) {T_micro : S → S → ℝ}
    (hTm : IsStochasticChannel T_micro) (σ : Q → S) (hσ : ∀ q : Q, π (σ q) = q)
    (hn : 2 ≤ Fintype.card Q) :
    |causalPrimitives (sectionKernel π T_micro σ) -
      causalPrimitives (hoelMacroKernel π T_micro)| ≤
      2 * Real.qaryEntropy (Fintype.card Q)
          (min (lumpabilityDefect π (channelComp T_micro (detGarbling π)))
            (1 - 1 / (Fintype.card Q : ℝ))) / Real.log (Fintype.card Q : ℝ) := by
  have hsurj : Function.Surjective π := fun q => ⟨σ q, hσ q⟩
  refine causalPrimitives_tv_continuity_qary_min (sectionKernel_isStochasticChannel π hTm σ)
    (hoelMacroKernel_isStochasticChannel hsurj hTm) hn fun q => ?_
  have hle := hoelFiberAvg_tvDist_le_defect π (channelComp T_micro (detGarbling π)) (σ q)
  rw [hσ q] at hle
  exact hle

/-- **Sharp-rate quantitative CE 2.0 section-mirage law.** If
`ε = lumpabilityDefect π K_macro ≤ 1 - 1/|Q|` then
`|CP(T_σ) - CP(T̄_Hoel)| ≤ 2 qaryEntropy |Q| ε / log |Q|` for every section `σ`. -/
theorem ce2_section_mirage_hoel_bound_qary {S Q : Type*} [Fintype S] [Nonempty S]
    [Fintype Q] [DecidableEq Q] (π : S → Q) {T_micro : S → S → ℝ}
    (hTm : IsStochasticChannel T_micro) (σ : Q → S) (hσ : ∀ q : Q, π (σ q) = q)
    (hn : 2 ≤ Fintype.card Q)
    (hε : lumpabilityDefect π (channelComp T_micro (detGarbling π)) ≤
      1 - 1 / (Fintype.card Q : ℝ)) :
    |causalPrimitives (sectionKernel π T_micro σ) -
      causalPrimitives (hoelMacroKernel π T_micro)| ≤
      2 * Real.qaryEntropy (Fintype.card Q)
          (lumpabilityDefect π (channelComp T_micro (detGarbling π))) /
        Real.log (Fintype.card Q : ℝ) := by
  have h := ce2_section_mirage_hoel_bound_qary_min π hTm σ hσ hn
  rwa [min_eq_left hε] at h

/-- **Sharp-rate two-section sensitivity law, any defect.** Two sections of `π` differ in CE 2.0
causal primitives by at most `2 qaryEntropy n (min ε (1 - 1/n)) / log n`. -/
theorem ce2_two_sections_mirage_bound_qary_min {S Q : Type*} [Fintype S] [Nonempty S]
    [Fintype Q] [DecidableEq Q] (π : S → Q) {T_micro : S → S → ℝ}
    (hTm : IsStochasticChannel T_micro) (σ₁ σ₂ : Q → S) (hσ₁ : ∀ q : Q, π (σ₁ q) = q)
    (hσ₂ : ∀ q : Q, π (σ₂ q) = q) (hn : 2 ≤ Fintype.card Q) :
    |causalPrimitives (sectionKernel π T_micro σ₁) -
      causalPrimitives (sectionKernel π T_micro σ₂)| ≤
      2 * Real.qaryEntropy (Fintype.card Q)
          (min (lumpabilityDefect π (channelComp T_micro (detGarbling π)))
            (1 - 1 / (Fintype.card Q : ℝ))) / Real.log (Fintype.card Q : ℝ) :=
  causalPrimitives_tv_continuity_qary_min (sectionKernel_isStochasticChannel π hTm σ₁)
    (sectionKernel_isStochasticChannel π hTm σ₂) hn fun q =>
    tvDist_le_lumpabilityDefect π (channelComp T_micro (detGarbling π))
      ((hσ₁ q).trans (hσ₂ q).symm)

end CausalEmergence

/-! ## Section 6: Sharpness and non-vacuity of the CE 2.0 corollaries -/

section Sharpness

/-- The identity channel has determinism `1`. -/
theorem determinism_idChannel {X : Type*} [Fintype X] [DecidableEq X] :
    determinism (idChannel X) = 1 := by
  have h : ∀ x : X, shannonEnt (idChannel X x) = 0 := fun x => shannonEnt_dirac x
  unfold determinism meanRowEnt
  rw [Finset.sum_eq_zero fun x _ => h x, mul_zero, zero_div, sub_zero]

/-- **The determinism bound is attained for every `ε ≥ 0`:** the identity channel and the
`n`-ary symmetric channel have row TV exactly `ε` and `Det(id) - Det(T_ε) = qaryEntropy n ε / log n`. -/
theorem determinism_idChannel_sub_qarySymmetricChannel {X : Type*} [Fintype X] [DecidableEq X]
    (hn : 2 ≤ Fintype.card X) {ε : ℝ} (h0 : 0 ≤ ε) :
    determinism (idChannel X) - determinism (qarySymmetricChannel X ε) =
      Real.qaryEntropy (Fintype.card X) ε / Real.log (Fintype.card X : ℝ) := by
  rw [determinism_idChannel, determinism_qarySymmetricChannel hn h0]; ring

/-- **Exact modulus of continuity of CE 2.0 determinism in row TV.** For `n = |X| ≥ 2` and
`δ ≥ 0`, the largest `|Det T₁ - Det T₂|` over stochastic channels with all row TVs `≤ δ` is
exactly `qaryEntropy n (min δ (1 - 1/n)) / log n`. -/
theorem determinism_tv_modulus_isGreatest {X : Type*} [Fintype X] (hn : 2 ≤ Fintype.card X)
    {δ : ℝ} (hδ : 0 ≤ δ) :
    IsGreatest {d : ℝ | ∃ T₁ T₂ : X → X → ℝ, IsStochasticChannel T₁ ∧ IsStochasticChannel T₂ ∧
        (∀ x, tvDist (T₁ x) (T₂ x) ≤ δ) ∧ d = |determinism T₁ - determinism T₂|}
      (Real.qaryEntropy (Fintype.card X) (min δ (1 - 1 / (Fintype.card X : ℝ))) /
        Real.log (Fintype.card X : ℝ)) := by
  classical
  have hn' : (2 : ℝ) ≤ (Fintype.card X : ℝ) := by exact_mod_cast hn
  have hthr0 : 0 ≤ 1 - 1 / (Fintype.card X : ℝ) := by
    rw [sub_nonneg, div_le_one (by linarith)]; linarith
  have hthr1 : 1 - 1 / (Fintype.card X : ℝ) ≤ 1 := by
    have : 0 ≤ 1 / (Fintype.card X : ℝ) := by positivity
    linarith
  have h0 : 0 ≤ min δ (1 - 1 / (Fintype.card X : ℝ)) := le_min hδ hthr0
  have h1 : min δ (1 - 1 / (Fintype.card X : ℝ)) ≤ 1 := (min_le_right _ _).trans hthr1
  have hlog_pos : 0 < Real.log (Fintype.card X : ℝ) := Real.log_pos (by linarith)
  refine ⟨⟨idChannel X, qarySymmetricChannel X (min δ (1 - 1 / (Fintype.card X : ℝ))),
    idChannel_isStochasticChannel, qarySymmetricChannel_isStochasticChannel hn h0 h1,
    fun x => ?_, ?_⟩, ?_⟩
  · rw [tvDist_idChannel_qarySymmetricChannel hn h0 x]; exact min_le_left _ _
  · rw [determinism_idChannel_sub_qarySymmetricChannel hn h0,
      abs_of_nonneg (div_nonneg (Real.qaryEntropy_nonneg h0 h1) hlog_pos.le)]
  · rintro d ⟨T₁, T₂, hT₁, hT₂, hδ', rfl⟩
    exact determinism_tv_continuity_qary_min hT₁ hT₂ hn hδ'

/-- **The threshold `δ ≤ 1 - 1/n` cannot be dropped from `determinism_tv_continuity_qary`.**
For every `n ≥ 2` and every `δ ∈ (1 - 1/n, 1]` the uncapped bound `qaryEntropy n δ / log n`
fails: the identity channel and the uniform-row channel have row TV `1 - 1/n ≤ δ` and
`|ΔDet| = 1`. -/
theorem determinism_qary_bound_fails_past_threshold {X : Type*} [Fintype X]
    (hn : 2 ≤ Fintype.card X) {δ : ℝ} (hδ : 1 - 1 / (Fintype.card X : ℝ) < δ) (hδ1 : δ ≤ 1) :
    ∃ T₁ T₂ : X → X → ℝ, IsStochasticChannel T₁ ∧ IsStochasticChannel T₂ ∧
      (∀ x, tvDist (T₁ x) (T₂ x) ≤ δ) ∧
      Real.qaryEntropy (Fintype.card X) δ / Real.log (Fintype.card X : ℝ) <
        |determinism T₁ - determinism T₂| := by
  classical
  have hn' : (2 : ℝ) ≤ (Fintype.card X : ℝ) := by exact_mod_cast hn
  have hthr0 : 0 ≤ 1 - 1 / (Fintype.card X : ℝ) := by
    rw [sub_nonneg, div_le_one (by linarith)]; linarith
  have hthr1 : 1 - 1 / (Fintype.card X : ℝ) ≤ 1 := by
    have : 0 ≤ 1 / (Fintype.card X : ℝ) := by positivity
    linarith
  have hlog_pos : 0 < Real.log (Fintype.card X : ℝ) := Real.log_pos (by linarith)
  refine ⟨idChannel X, qarySymmetricChannel X (1 - 1 / (Fintype.card X : ℝ)),
    idChannel_isStochasticChannel, qarySymmetricChannel_isStochasticChannel hn hthr0 hthr1,
    fun x => ?_, ?_⟩
  · rw [tvDist_idChannel_qarySymmetricChannel hn hthr0 x]; exact hδ.le
  · rw [determinism_idChannel_sub_qarySymmetricChannel hn hthr0, qaryEntropy_one_sub_inv_eq_log hn,
      div_self hlog_pos.ne', abs_one, div_lt_one hlog_pos]
    have hlt := Real.qaryEntropy_strictAntiOn hn ⟨le_refl _, hthr1⟩ ⟨hδ.le, hδ1⟩ hδ
    rwa [qaryEntropy_one_sub_inv_eq_log hn] at hlt

/-- One-leak micro chain on `Fin 3`: states `0` and `2` are absorbing, state `1` stays with
probability `1 - ε` and leaks to `2` with probability `ε`. -/
noncomputable def leakChain (ε : ℝ) : Fin 3 → Fin 3 → ℝ := fun x y =>
  if x = 1 then (if y = 1 then 1 - ε else if y = 2 then ε else 0) else (if y = x then 1 else 0)

/-- The coarse-graining `{0, 1} ↦ false`, `2 ↦ true`. -/
def leakFiber : Fin 3 → Bool := fun x => decide (x = 2)

/-- The section `false ↦ 0, true ↦ 2` of `leakFiber`. -/
def leakSection : Bool → Fin 3 := fun b => if b then 2 else 0

/-- **Non-vacuity of the sharp section-mirage law at every defect level `ε ∈ [0, 1/2]`.** The
one-leak chain satisfies every hypothesis of `ce2_section_mirage_hoel_bound_qary` with
`lumpabilityDefect = ε` exactly. -/
theorem ce2_section_mirage_qary_hypotheses_attainable {ε : ℝ} (h0 : 0 ≤ ε) (h1 : ε ≤ 1 / 2) :
    IsStochasticChannel (leakChain ε) ∧ (∀ q : Bool, leakFiber (leakSection q) = q) ∧
      2 ≤ Fintype.card Bool ∧
      lumpabilityDefect leakFiber (channelComp (leakChain ε) (detGarbling leakFiber)) = ε ∧
      lumpabilityDefect leakFiber (channelComp (leakChain ε) (detGarbling leakFiber)) ≤
        1 - 1 / (Fintype.card Bool : ℝ) := by
  have hcases : ∀ s : Fin 3, s = 0 ∨ s = 1 ∨ s = 2 := by decide
  have hT : IsStochasticChannel (leakChain ε) := fun x => by
    refine ⟨fun y => ?_, ?_⟩
    · unfold leakChain; split_ifs <;> linarith
    · rcases hcases x with rfl | rfl | rfl <;> simp [leakChain, Fin.sum_univ_three]
  set K := channelComp (leakChain ε) (detGarbling leakFiber) with hK
  have hK0 : K 0 = fun b => if b = false then 1 else 0 := funext fun b => by
    cases b <;> simp [hK, channelComp, detGarbling, leakChain, leakFiber, Fin.sum_univ_three]
  have hK1 : K 1 = fun b => if b = false then 1 - ε else ε := funext fun b => by
    cases b <;> simp [hK, channelComp, detGarbling, leakChain, leakFiber, Fin.sum_univ_three]
  have htv01 : tvDist (K 0) (K 1) = ε := by
    rw [hK0, hK1]; unfold tvDist
    simp only [Fintype.sum_bool, Bool.true_eq_false, ↓reduceIte]
    rw [show (1 : ℝ) - (1 - ε) = ε by ring, show (0 : ℝ) - ε = -ε by ring, abs_neg,
      abs_of_nonneg h0]
    ring
  have hdef : lumpabilityDefect leakFiber K = ε := by
    refine le_antisymm ((lumpabilityDefect_le_iff leakFiber K h0).mpr fun s₁ s₂ hfib => ?_) ?_
    · rcases hcases s₁ with rfl | rfl | rfl <;> rcases hcases s₂ with rfl | rfl | rfl
      · rw [tvDist_self]; exact h0
      · exact htv01.le
      · exact absurd hfib (by decide)
      · rw [tvDist_symm]; exact htv01.le
      · rw [tvDist_self]; exact h0
      · exact absurd hfib (by decide)
      · exact absurd hfib (by decide)
      · exact absurd hfib (by decide)
      · rw [tvDist_self]; exact h0
    · have h := tvDist_le_lumpabilityDefect leakFiber K (show leakFiber 0 = leakFiber 1 by decide)
      rwa [htv01] at h
  refine ⟨hT, by decide, by simp, hdef, ?_⟩
  rw [hdef, Fintype.card_bool]
  norm_num
  linarith

end Sharpness

end AtlasWhitebox.Emergence.SharpEntropyContinuity
