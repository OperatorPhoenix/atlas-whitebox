import Mathlib
import AtlasWhitebox.Emergence.AutoregressiveResponseRDT
import AtlasWhitebox.Emergence.StochasticQIFResponseQuotient
import AtlasWhitebox.Hodge.DobrushinHodgeRankCollapse
import AtlasWhitebox.Emergence.CausalEmergenceMultiscaleRDT.CE2Primitives

/-!
# Causal Emergence 2.0 Multiscale RDT: Dobrushin–Hodge Ceiling & Non-Lumpable Mirage

Elementary Hölder-`1/2` continuity of `-t log t` and TV entropy continuity
`|H(p) - H(q)| ≤ 4 √(2 |X|) √(TV(p, q))`, the quantitative Dobrushin–Hodge ceiling on CE 2.0
(`CP(T) ≤ (4 √(2 |X|) / log |X|) √(τ(T))` and its softmax–Hodge specialization via
`DobrushinHodgeRankCollapse`), and the explicit 4-state `non_lumpable_emergence_mirage`
obstruction showing apparent `CP = 1` with irreducible `≥ 1/2` TV dynamical loss.
-/

set_option autoImplicit false

namespace AtlasWhitebox.Emergence.CausalEmergenceMultiscaleRDT
open VerificationKernel.Foundations.Emergence.CausalEmergenceMultiscaleRDT
open VerificationKernel.Foundations.Emergence.StochasticQIFResponseQuotient
open AtlasWhitebox.Attention AtlasWhitebox.Hodge

open scoped BigOperators
open Finset
open VerificationKernel.Foundations.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.Emergence.AutoregressiveResponseRDT
open VerificationKernel.Foundations.Emergence.StochasticQIFResponseQuotient
open AtlasWhitebox.Emergence.StochasticQIFResponseQuotient
open AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge

section DobrushinHodgeCeilingAndMirage

/-- **Elementary Hölder-`1/2` Continuity of `-t log t` on `[0, 1]` (`abs_negMulLog_sub_le_four_sqrt`):**
For ALL `u, v ∈ [0, 1]`, `|(-u log u) - (-v log v)| ≤ 4 √|u - v|`! -/
theorem abs_negMulLog_sub_le_four_sqrt {u v : ℝ} (hu0 : 0 ≤ u) (hu1 : u ≤ 1)
    (hv0 : 0 ≤ v) (hv1 : v ≤ 1) :
    |-(u * Real.log u) - -(v * Real.log v)| ≤ 4 * Real.sqrt |u - v| := by
  let g₁ : ℝ → ℝ := fun t => 4 * Real.sqrt t + t * Real.log t
  let g₂ : ℝ → ℝ := fun t => 4 * Real.sqrt t - t * Real.log t
  have hderiv₁ : ∀ t ∈ Set.Ioo (0 : ℝ) 1,
      HasDerivAt g₁ (4 * (1 / (2 * Real.sqrt t)) + (Real.log t + 1)) t := fun t ht =>
    ((Real.hasDerivAt_sqrt ht.1.ne').const_mul 4).add (Real.hasDerivAt_mul_log ht.1.ne')
  have hderiv₂ : ∀ t ∈ Set.Ioo (0 : ℝ) 1,
      HasDerivAt g₂ (4 * (1 / (2 * Real.sqrt t)) - (Real.log t + 1)) t := fun t ht =>
    ((Real.hasDerivAt_sqrt ht.1.ne').const_mul 4).sub (Real.hasDerivAt_mul_log ht.1.ne')
  have hg₁_mono : MonotoneOn g₁ (Set.Icc 0 1) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc 0 1)
      ((continuous_const.mul Real.continuous_sqrt).add Real.continuous_mul_log).continuousOn
      (fun t ht => by rw [interior_Icc] at ht; exact (hderiv₁ t ht).differentiableAt.differentiableWithinAt) ?_
    intro t ht
    rw [interior_Icc] at ht
    rw [(hderiv₁ t ht).deriv]
    have hs_pos : 0 < Real.sqrt t := Real.sqrt_pos.mpr ht.1
    have hlog_eq : Real.log t = -2 * Real.log (1 / Real.sqrt t) := by
      conv_lhs => rw [← Real.sq_sqrt ht.1.le]
      rw [Real.log_pow, one_div, Real.log_inv]; ring
    have hlog_ub := Real.log_le_sub_one_of_pos (one_div_pos.mpr hs_pos)
    have h4 : 4 * (1 / (2 * Real.sqrt t)) = 2 * (1 / Real.sqrt t) := by
      field_simp [hs_pos.ne']; ring
    rw [h4, hlog_eq]; linarith
  have hg₂_mono : MonotoneOn g₂ (Set.Icc 0 1) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc 0 1)
      ((continuous_const.mul Real.continuous_sqrt).sub Real.continuous_mul_log).continuousOn
      (fun t ht => by rw [interior_Icc] at ht; exact (hderiv₂ t ht).differentiableAt.differentiableWithinAt) ?_
    intro t ht
    rw [interior_Icc] at ht
    rw [(hderiv₂ t ht).deriv]
    have hs_pos : 0 < Real.sqrt t := Real.sqrt_pos.mpr ht.1
    have hinv : 1 ≤ 1 / Real.sqrt t := (one_le_div hs_pos).mpr (Real.sqrt_le_one.mpr ht.2.le)
    have hlog_le : Real.log t ≤ 0 := Real.log_nonpos ht.1.le ht.2.le
    have h4 : 4 * (1 / (2 * Real.sqrt t)) = 2 * (1 / Real.sqrt t) := by
      field_simp [hs_pos.ne']; ring
    rw [h4]; linarith
  have hord : ∀ {a b : ℝ}, 0 ≤ a → a ≤ b → b ≤ 1 →
      |-(a * Real.log a) - -(b * Real.log b)| ≤ 4 * Real.sqrt (b - a) := by
    intro a b ha hab hb
    have h1 := hg₁_mono ⟨ha, le_trans hab hb⟩ ⟨le_trans ha hab, hb⟩ hab
    have h2 := hg₂_mono ⟨ha, le_trans hab hb⟩ ⟨le_trans ha hab, hb⟩ hab
    dsimp only [g₁, g₂] at h1 h2
    have hsqrt_sub : Real.sqrt b - Real.sqrt a ≤ Real.sqrt (b - a) := by
      refine (Real.le_sqrt (sub_nonneg.mpr (Real.sqrt_le_sqrt hab)) (by linarith)).mpr ?_
      have hmul : a ≤ Real.sqrt a * Real.sqrt b := by
        simpa [Real.mul_self_sqrt ha] using
          mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt hab) (Real.sqrt_nonneg a)
      nlinarith [Real.sq_sqrt ha, Real.sq_sqrt (le_trans ha hab)]
    rw [abs_le]; constructor <;> linarith
  rcases le_total u v with huv | hvu
  · simpa [abs_sub_comm u v, abs_of_nonneg (sub_nonneg.mpr huv)] using hord hu0 huv hv1
  · rw [abs_sub_comm (-(u * Real.log u)), abs_of_nonneg (sub_nonneg.mpr hvu)]
    exact hord hv0 hvu hu1

/-- **Quantitative TV Continuity of Shannon Entropy (`shannonEnt_continuity_tv`):**
For ANY two probability distributions `p, q` on a finite space `X`,
`|H(p) - H(q)| ≤ 4 √(2 |X|) · √(TV(p, q))`! -/
theorem shannonEnt_continuity_tv {X : Type*} [Fintype X] {p q : X → ℝ}
    (hp : IsProbDist p) (hq : IsProbDist q) :
    |shannonEnt p - shannonEnt q| ≤
      4 * Real.sqrt (2 * (Fintype.card X : ℝ)) * Real.sqrt (tvDist p q) := by
  have hp1 : ∀ x : X, p x ≤ 1 := fun x =>
    le_trans (Finset.single_le_sum (fun y _ => hp.1 y) (Finset.mem_univ x)) hp.2.le
  have hq1 : ∀ x : X, q x ≤ 1 := fun x =>
    le_trans (Finset.single_le_sum (fun y _ => hq.1 y) (Finset.mem_univ x)) hq.2.le
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset X)
    (fun _ => (1 : ℝ)) (fun x => Real.sqrt |p x - q x|)
  have hsq_eq : ∑ x : X, (Real.sqrt |p x - q x|) ^ 2 = 2 * tvDist p q := by
    unfold tvDist; rw [Finset.sum_congr rfl fun _ _ => Real.sq_sqrt (abs_nonneg _)]; ring
  have hcs' : (∑ x : X, Real.sqrt |p x - q x|) ^ 2 ≤ (Fintype.card X : ℝ) * (2 * tvDist p q) := by
    simpa only [one_mul, one_pow, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one,
      hsq_eq] using hcs
  have hsum_sqrt_le : ∑ x : X, Real.sqrt |p x - q x| ≤
      Real.sqrt (2 * (Fintype.card X : ℝ)) * Real.sqrt (tvDist p q) := by
    rw [← Real.sqrt_mul (by positivity), show 2 * (Fintype.card X : ℝ) * tvDist p q =
      (Fintype.card X : ℝ) * (2 * tvDist p q) by ring]
    exact (Real.le_sqrt (Finset.sum_nonneg fun _ _ => Real.sqrt_nonneg _)
      (mul_nonneg (Nat.cast_nonneg _) (mul_nonneg (by norm_num) (tvDist_nonneg p q)))).mpr hcs'
  unfold shannonEnt
  rw [show -∑ x : X, p x * Real.log (p x) - -∑ x : X, q x * Real.log (q x) =
      ∑ x : X, (-(p x * Real.log (p x)) - -(q x * Real.log (q x))) by
    rw [Finset.sum_sub_distrib, Finset.sum_neg_distrib, Finset.sum_neg_distrib]]
  calc |∑ x : X, (-(p x * Real.log (p x)) - -(q x * Real.log (q x)))|
      ≤ ∑ x : X, |-(p x * Real.log (p x)) - -(q x * Real.log (q x))| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ x : X, 4 * Real.sqrt |p x - q x| :=
        Finset.sum_le_sum fun x _ => abs_negMulLog_sub_le_four_sqrt (hp.1 x) (hp1 x) (hq.1 x) (hq1 x)
    _ = 4 * ∑ x : X, Real.sqrt |p x - q x| := (Finset.mul_sum _ _ _).symm
    _ ≤ 4 * (Real.sqrt (2 * (Fintype.card X : ℝ)) * Real.sqrt (tvDist p q)) :=
        mul_le_mul_of_nonneg_left hsum_sqrt_le (by norm_num)
    _ = 4 * Real.sqrt (2 * (Fintype.card X : ℝ)) * Real.sqrt (tvDist p q) := by ring

/-- Every row `T x` lies within `dobrushinCoeff T` TV distance of the uniform mean effect `meanEffect T`. -/
theorem tvDist_row_meanEffect_le_dobrushin {X : Type*} [Fintype X] [Nonempty X]
    (T : X → X → ℝ) (x : X) :
    tvDist (T x) (meanEffect T) ≤ DobrushinHodgeRankCollapse.dobrushinCoeff T := by
  have hn_pos : (0 : ℝ) < (Fintype.card X : ℝ) := by exact_mod_cast Fintype.card_pos (α := X)
  have hpt : ∀ y : X,
      |T x y - meanEffect T y| ≤ (1 / (Fintype.card X : ℝ)) * ∑ x' : X, |T x y - T x' y| := fun y => by
    have hdiff : T x y - meanEffect T y = (1 / (Fintype.card X : ℝ)) * ∑ x' : X, (T x y - T x' y) := by
      unfold meanEffect; rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
      field_simp [hn_pos.ne']
    rw [hdiff, abs_mul, abs_of_pos (one_div_pos.mpr hn_pos)]
    exact mul_le_mul_of_nonneg_left (Finset.abs_sum_le_sum_abs _ _) (by positivity)
  unfold tvDist
  calc (1 / 2 : ℝ) * ∑ y : X, |T x y - meanEffect T y|
      ≤ (1 / 2 : ℝ) * ∑ y : X, (1 / (Fintype.card X : ℝ)) * ∑ x' : X, |T x y - T x' y| :=
        mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun y _ => hpt y) (by norm_num)
    _ = (1 / (Fintype.card X : ℝ)) * ∑ x' : X, DobrushinHodgeRankCollapse.tvDist (T x) (T x') := by
        rw [← Finset.mul_sum, Finset.sum_comm]
        unfold DobrushinHodgeRankCollapse.tvDist
        rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
        exact Finset.sum_congr rfl fun _ _ => by ring
    _ ≤ (1 / (Fintype.card X : ℝ)) * ∑ _x' : X, DobrushinHodgeRankCollapse.dobrushinCoeff T :=
        mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun x' _ =>
          DobrushinHodgeRankCollapse.tvDist_le_dobrushinCoeff T x x') (by positivity)
    _ = DobrushinHodgeRankCollapse.dobrushinCoeff T := by
        rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]; field_simp [hn_pos.ne']

/-- **Quantitative Dobrushin Ceiling on Causal Emergence 2.0 (`causalPrimitives_le_dobrushin_ceiling`):**
For EVERY stochastic channel `T` on a finite space `X` (`|X| ≥ 2`),
`CP(T) ≤ (4 √(2 |X|) / log |X|) · √(dobrushinCoeff T)` — proving rank-1 Dobrushin collapse
(`τ(T) → 0`) forces `CP(T) → 0` at every scale! -/
theorem causalPrimitives_le_dobrushin_ceiling {X : Type*} [Fintype X] [Nonempty X]
    {T : X → X → ℝ} (hT : IsStochasticChannel T) (hn : 2 ≤ Fintype.card X) :
    causalPrimitives T ≤
      (4 * Real.sqrt (2 * (Fintype.card X : ℝ)) / Real.log (Fintype.card X : ℝ)) *
        Real.sqrt (DobrushinHodgeRankCollapse.dobrushinCoeff T) := by
  have hn1 : 1 ≤ Fintype.card X := by omega
  have hn_pos : (0 : ℝ) < (Fintype.card X : ℝ) := by exact_mod_cast hn1
  have hlog_pos : 0 < Real.log (Fintype.card X : ℝ) :=
    Real.log_pos (by exact_mod_cast (show 1 < Fintype.card X by omega))
  have hme := meanEffect_isProbDist hT hn1
  set B := 4 * Real.sqrt (2 * (Fintype.card X : ℝ)) *
      Real.sqrt (DobrushinHodgeRankCollapse.dobrushinCoeff T)
  have hrow_diff : ∀ x : X, shannonEnt (meanEffect T) - shannonEnt (T x) ≤ B := fun x => by
    have hcont := shannonEnt_continuity_tv hme (hT x)
    have htv : tvDist (meanEffect T) (T x) ≤ DobrushinHodgeRankCollapse.dobrushinCoeff T := by
      rw [tvDist_symm]; exact tvDist_row_meanEffect_le_dobrushin T x
    have hmul := mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt htv)
      (by positivity : (0 : ℝ) ≤ 4 * Real.sqrt (2 * (Fintype.card X : ℝ)))
    linarith [le_abs_self (shannonEnt (meanEffect T) - shannonEnt (T x))]
  have hmi_le : shannonEnt (meanEffect T) - meanRowEnt T ≤ B := by
    have hrew : shannonEnt (meanEffect T) - meanRowEnt T =
        (1 / (Fintype.card X : ℝ)) * ∑ x : X, (shannonEnt (meanEffect T) - shannonEnt (T x)) := by
      unfold meanRowEnt; rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
      field_simp [hn_pos.ne']
    rw [hrew]
    calc (1 / (Fintype.card X : ℝ)) * ∑ x : X, (shannonEnt (meanEffect T) - shannonEnt (T x))
        ≤ (1 / (Fintype.card X : ℝ)) * ∑ _x : X, B :=
          mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun x _ => hrow_diff x) (by positivity)
      _ = B := by rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]; field_simp [hn_pos.ne']
  rw [causalPrimitives_eq_mi_div_log, div_mul_eq_mul_div]
  exact div_le_div_of_nonneg_right hmi_le hlog_pos.le

/-- **Birkhoff–Dobrushin–Hodge Ceiling on Softmax Causal Emergence 2.0
(`causalPrimitives_softmax_hodge_ceiling`):**
Wired directly to `DobrushinHodgeRankCollapse.dobrushin_rowSoftmaxTemp_le_tanh_hodge`: for EVERY
temperature `β ≥ 0` and EVERY logit matrix `L : X → X → ℝ` (`|X| ≥ 2`),
`CP(rowSoftmaxTemp β L) ≤ (4 √(2 |X|) / log |X|) · √(tanh(β Ω(L) / 4))`! -/
theorem causalPrimitives_softmax_hodge_ceiling {X : Type*} [Fintype X] [Nonempty X]
    {β : ℝ} (hβ : 0 ≤ β) (L : X → X → ℝ) (hn : 2 ≤ Fintype.card X) :
    causalPrimitives (rowSoftmaxTemp β L) ≤
      (4 * Real.sqrt (2 * (Fintype.card X : ℝ)) / Real.log (Fintype.card X : ℝ)) *
        Real.sqrt (Real.tanh (β * DobrushinHodgeRankCollapse.hodgeOscillation L / 4)) := by
  have hstoch : IsStochasticChannel (rowSoftmaxTemp β L) := fun x =>
    ⟨fun y => (AttentionIntrinsicGauge.rowSoftmax_pos (fun i k => β * L i k) x y).le,
     AttentionIntrinsicGauge.rowSoftmax_sum_one (fun i k => β * L i k) x⟩
  have hlog_pos : 0 < Real.log (Fintype.card X : ℝ) :=
    Real.log_pos (by exact_mod_cast (show 1 < Fintype.card X by omega))
  exact le_trans (causalPrimitives_le_dobrushin_ceiling hstoch hn)
    (mul_le_mul_of_nonneg_left
      (Real.sqrt_le_sqrt (DobrushinHodgeRankCollapse.dobrushin_rowSoftmaxTemp_le_tanh_hodge β hβ L).1)
      (by positivity))

/-- Zero 4-cycle Hodge oscillation (`Ω(L) = 0`) annihilates softmax causal emergence (`CP = 0`). -/
theorem causalPrimitives_softmax_zero_of_hodge_zero {X : Type*} [Fintype X] [Nonempty X]
    {β : ℝ} (hβ : 0 ≤ β) (L : X → X → ℝ) (hn : 2 ≤ Fintype.card X)
    (hΩ : DobrushinHodgeRankCollapse.hodgeOscillation L = 0) :
    causalPrimitives (rowSoftmaxTemp β L) = 0 := by
  have hstoch : IsStochasticChannel (rowSoftmaxTemp β L) := fun x =>
    ⟨fun y => (AttentionIntrinsicGauge.rowSoftmax_pos (fun i k => β * L i k) x y).le,
     AttentionIntrinsicGauge.rowSoftmax_sum_one (fun i k => β * L i k) x⟩
  have h0 := (causalPrimitives_mem_Icc hstoch hn).1
  have hle := causalPrimitives_softmax_hodge_ceiling hβ L hn
  rw [hΩ, mul_zero, zero_div, Real.tanh_zero, Real.sqrt_zero, mul_zero] at hle
  linarith

/-- **Non-Lumpable Emergence Mirage Obstruction (`non_lumpable_emergence_mirage`):**
Explicit 4-state Markov chain `T_micro` (`0 ↦ 0, 1 ↦ 2, 2 ↦ 2, 3 ↦ 0`) under the non-lumpable
coarse map `π(0) = π(1) = false`, `π(2) = π(3) = true`:
1. The representative-section macro model `T_fake = id` (induced identically by section
   `false ↦ 0, true ↦ 2`: `K_macro 0 = T_fake (π 0)` and `K_macro 2 = T_fake (π 2)`) inflates
   apparent causal primitives from `CP(T_micro) = 1/2` to **`CP(T_fake) = 1`** (`ΔCP_fake = +1/2`);
2. YET the true macro continuation kernel `K_macro = channelComp T_micro (detGarbling π)` is
   **strictly non-lumpable** (`π 0 = π 1 = false` with `tvDist (K_macro 0) (K_macro 1) = 1`),
   `T_fake` itself suffers maximal TV error `tvDist (K_macro 1) (T_fake (π 1)) = 1`, AND
3. By `AutoregressiveResponseRDT.non_lumpable_forces_positive_tv_loss`, EVERY macro Markov kernel
   `Kbar : Bool → Bool → ℝ` incurs an **irreducible `≥ 1 / 2` worst-case TV dynamical error
   (`CMD > 0`)** — unmasking `CP = 1` as a non-lumpable emergence mirage! -/
theorem non_lumpable_emergence_mirage :
    let T_micro : Fin 4 → Fin 4 → ℝ := fun x y =>
      if x = 0 ∨ x = 3 then (if y = 0 then 1 else 0) else (if y = 2 then 1 else 0)
    let π : Fin 4 → Bool := fun x => decide (2 ≤ x.val)
    let K_macro : Fin 4 → Bool → ℝ := channelComp T_micro (detGarbling π)
    let T_fake : Bool → Bool → ℝ := fun a b => if b = a then 1 else 0
    IsStochasticChannel T_micro ∧
    IsStochasticChannel T_fake ∧
    (∀ b : Bool, K_macro 0 b = T_fake (π 0) b) ∧
    (∀ b : Bool, K_macro 2 b = T_fake (π 2) b) ∧
    causalPrimitives T_micro = (1 : ℝ) / 2 ∧
    causalPrimitives T_fake = 1 ∧
    causalPrimitives T_fake - causalPrimitives T_micro = (1 : ℝ) / 2 ∧
    π 0 = π 1 ∧
    tvDist (K_macro 0) (K_macro 1) = 1 ∧
    tvDist (K_macro 1) (T_fake (π 1)) = 1 ∧
    ¬ IsProbLumpable π K_macro ∧
    ∀ Kbar : Bool → Bool → ℝ,
      (1 : ℝ) / 2 ≤ max (tvDist (K_macro 0) (Kbar (π 0))) (tvDist (K_macro 1) (Kbar (π 1))) := by
  intro T_micro π K_macro T_fake
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hlog4 : Real.log (4 : ℝ) = 2 * Real.log 2 := by
    rw [show (4 : ℝ) = 2 ^ (2 : ℕ) by norm_num, Real.log_pow]; norm_num
  have hTm : IsStochasticChannel T_micro := fun x =>
    ⟨fun y => by dsimp only [T_micro]; split_ifs <;> norm_num, by fin_cases x <;> simp [T_micro]⟩
  have hTf : IsStochasticChannel T_fake := fun a =>
    ⟨fun b => by cases a <;> cases b <;> norm_num [T_fake], by cases a <;> simp [T_fake]⟩
  have hdet_m : determinism T_micro = 1 := by
    have hmre : meanRowEnt T_micro = 0 := by
      unfold meanRowEnt
      rw [Finset.sum_eq_zero fun x _ => by
        fin_cases x
        · simpa [T_micro] using shannonEnt_dirac (0 : Fin 4)
        · simpa [T_micro] using shannonEnt_dirac (2 : Fin 4)
        · simpa [T_micro] using shannonEnt_dirac (2 : Fin 4)
        · simpa [T_micro] using shannonEnt_dirac (0 : Fin 4), mul_zero]
    unfold determinism; rw [hmre, zero_div, sub_zero]
  have hdeg_m : degeneracy T_micro = (1 : ℝ) / 2 := by
    have hme_ent : shannonEnt (meanEffect T_micro) = Real.log 2 := by
      have h0 : meanEffect T_micro 0 = (1 : ℝ) / 2 := by
        unfold meanEffect; rw [Fin.sum_univ_four]; simp [T_micro]; norm_num
      have h1 : meanEffect T_micro 1 = 0 := by
        unfold meanEffect; rw [Fin.sum_univ_four]; simp [T_micro]
      have h2 : meanEffect T_micro 2 = (1 : ℝ) / 2 := by
        unfold meanEffect; rw [Fin.sum_univ_four]; simp [T_micro]; norm_num
      have h3 : meanEffect T_micro 3 = 0 := by
        unfold meanEffect; rw [Fin.sum_univ_four]; simp [T_micro]
      unfold shannonEnt
      rw [Fin.sum_univ_four, h0, h1, h2, h3]
      simp only [zero_mul, add_zero, one_div, Real.log_inv]; ring
    unfold degeneracy
    rw [hme_ent, Fintype.card_fin, show ((4 : ℕ) : ℝ) = 4 by norm_num, hlog4]
    field_simp [hlog2_pos.ne']; ring
  have hcp_m : causalPrimitives T_micro = (1 : ℝ) / 2 := by unfold causalPrimitives; linarith
  have hcp_fake : causalPrimitives T_fake = 1 :=
    (causalPrimitives_eq_one_of_perm (Equiv.refl Bool) (by simp)).2.2
  have hfib : π 0 = π 1 := by decide
  have hK0 : ∀ b : Bool, K_macro 0 b = if b = false then 1 else 0 := fun b => by
    unfold K_macro channelComp detGarbling; cases b <;> simp [T_micro, π, Fin.sum_univ_four]
  have hK1 : ∀ b : Bool, K_macro 1 b = if b = true then 1 else 0 := fun b => by
    unfold K_macro channelComp detGarbling; cases b <;> simp [T_micro, π, Fin.sum_univ_four]
  have hK2 : ∀ b : Bool, K_macro 2 b = if b = true then 1 else 0 := fun b => by
    unfold K_macro channelComp detGarbling; cases b <;> simp [T_micro, π, Fin.sum_univ_four]
  have hsec0 : ∀ b : Bool, K_macro 0 b = T_fake (π 0) b := fun b => by
    rw [hK0 b]; cases b <;> simp [T_fake, π]
  have hsec2 : ∀ b : Bool, K_macro 2 b = T_fake (π 2) b := fun b => by
    rw [hK2 b]; cases b <;> simp [T_fake, π]
  have htv1 : tvDist (K_macro 0) (K_macro 1) = 1 := by
    unfold tvDist; simp only [Fintype.sum_bool, hK0, hK1]; norm_num
  have htv_fake1 : tvDist (K_macro 1) (T_fake (π 1)) = 1 := by
    have hTf1 : T_fake (π 1) = K_macro 0 := funext fun b => by rw [← hfib, ← hsec0 b]
    rw [hTf1, tvDist_symm, htv1]
  have hnotlump : ¬ IsProbLumpable π K_macro := fun hlump => by
    have heq := hlump 0 1 hfib false; rw [hK0 false, hK1 false] at heq; norm_num at heq
  have herr : ∀ Kbar : Bool → Bool → ℝ,
      (1 : ℝ) / 2 ≤ max (tvDist (K_macro 0) (Kbar (π 0))) (tvDist (K_macro 1) (Kbar (π 1))) :=
    fun Kbar => by
      have hfl := non_lumpable_forces_positive_tv_loss π K_macro Kbar hfib
      rw [htv1] at hfl; linarith
  exact ⟨hTm, hTf, hsec0, hsec2, hcp_m, hcp_fake, by linarith,
    hfib, htv1, htv_fake1, hnotlump, herr⟩

end DobrushinHodgeCeilingAndMirage

end AtlasWhitebox.Emergence.CausalEmergenceMultiscaleRDT
