import Mathlib
import AtlasWhitebox.Emergence.ChainOfThoughtRDTExpansion
import AtlasWhitebox.Emergence.MultiscaleCausalEmergenceOfCoT.RectangularPinsker

/-!
# 3-Scale CoT Causal Path and Zero-Emergence Characterization of Epiphenomenal CoT

Defines the 3-scale Chain-of-Thought causal path `(Baseline → Prompt-Only Erased → Full (Prompt, CoT))`
with incremental causal emergence `cotDeltaCP = cotFullCP - cotPromptCP`, proves exact telescoping
conservation and the Pinsker lower bound, and characterizes epiphenomenal CoT and global erasure
lumpability (`CMD = 0`) via `cotDeltaCP = 0` and vanishing emergent complexity `EC = 0`.
-/

set_option autoImplicit false

namespace AtlasWhitebox.Emergence.MultiscaleCausalEmergenceOfCoT

open scoped BigOperators
open Finset
open VerificationKernel.Foundations.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.Emergence.StochasticQIFResponseQuotient
open VerificationKernel.Foundations.Emergence.StochasticQIFResponseQuotient
open VerificationKernel.Foundations.Emergence.CausalEmergenceMultiscaleRDT
open AtlasWhitebox.Emergence.CausalEmergenceMultiscaleRDT
open AtlasWhitebox.Emergence.ChainOfThoughtRDTExpansion

section CoTThreeScaleZeroEmergence

/-- Prompt-only (scratchpad-erased) CE 2.0 Causal Primitives `CP_prompt(q, ans)`. -/
noncomputable def cotPromptCP {P C A : Type*} [Fintype P] [Fintype C] [Fintype A]
    (q : P → C → ℝ) (ans : P × C → A → ℝ) : ℝ :=
  rectCP (cotMarginal q ans)

/-- Uniform-prompt expected conditional answer entropy `H(A | P, C)` along the full CoT channel. -/
noncomputable def cotFullCondEnt {P C A : Type*} [Fintype P] [Fintype C] [Fintype A]
    (q : P → C → ℝ) (ans : P × C → A → ℝ) : ℝ :=
  (1 / (Fintype.card P : ℝ)) * ∑ p : P, ∑ c : C, q p c * shannonEnt (ans (p, c))

/-- Full `(Prompt, CoT)` CE 2.0 Determinism `Det_full(q, ans) = 1 - H(A | P, C) / log |A|`. -/
noncomputable def cotFullDet {P C A : Type*} [Fintype P] [Fintype C] [Fintype A]
    (q : P → C → ℝ) (ans : P × C → A → ℝ) : ℝ :=
  1 - cotFullCondEnt q ans / Real.log (Fintype.card A : ℝ)

/-- Full `(Prompt, CoT)` CE 2.0 Causal Primitives `CP_full(q, ans) = Det_full - Deg_prompt`.
Because marginalizing over `C ~ q(p, ·)` preserves the uniform-prompt answer distribution
`rectMeanEffect (cotMarginal q ans)`, full and erased scales share the exact same degeneracy! -/
noncomputable def cotFullCP {P C A : Type*} [Fintype P] [Fintype C] [Fintype A]
    (q : P → C → ℝ) (ans : P × C → A → ℝ) : ℝ :=
  cotFullDet q ans - rectDeg (cotMarginal q ans)

/-- Unique incremental CE 2.0 Causal Emergence contributed by the CoT scratchpad:
`ΔCP_CoT(q, ans) = CP_full(q, ans) - CP_prompt(q, ans)`. -/
noncomputable def cotDeltaCP {P C A : Type*} [Fintype P] [Fintype C] [Fintype A]
    (q : P → C → ℝ) (ans : P × C → A → ℝ) : ℝ :=
  cotFullCP q ans - cotPromptCP q ans

/-- 3-Scale CoT Causal Path profile `[0, CP_prompt(q, ans), CP_full(q, ans)]` indexing
`(Baseline → Prompt-Only Erased → Full (Prompt, CoT))`. -/
noncomputable def cotScaleCP {P C A : Type*} [Fintype P] [Fintype C] [Fintype A]
    (q : P → C → ℝ) (ans : P × C → A → ℝ) : Fin 3 → ℝ :=
  ![0, cotPromptCP q ans, cotFullCP q ans]

/-- Exact entropy-gap identity linking `shannonEnt (cotMarginal q ans p)` to
`ChainOfThoughtRDTExpansion.cotCondMI q ans p`. -/
theorem cotCondMI_eq_ent_gap {P C A : Type*} [Fintype C] [Fintype A]
    {q : P → C → ℝ} (hq : IsStochasticChannel q)
    {ans : P × C → A → ℝ} (hans : IsStochasticChannel ans) (p : P) :
    shannonEnt (cotMarginal q ans p) - ∑ c : C, q p c * shannonEnt (ans (p, c)) =
      cotCondMI q ans p := by
  unfold shannonEnt cotCondMI
  have h1 : -(∑ a : A, cotMarginal q ans p a * Real.log (cotMarginal q ans p a)) =
      ∑ c : C, q p c * ∑ a : A, -(ans (p, c) a * Real.log (cotMarginal q ans p a)) := by
    have hrew : ∑ a : A, cotMarginal q ans p a * Real.log (cotMarginal q ans p a) =
        ∑ c : C, q p c * ∑ a : A, ans (p, c) a * Real.log (cotMarginal q ans p a) := by
      unfold cotMarginal
      calc ∑ a : A, (∑ c : C, q p c * ans (p, c) a) * Real.log (∑ c : C, q p c * ans (p, c) a)
          = ∑ a : A, ∑ c : C, q p c * (ans (p, c) a * Real.log (∑ c' : C, q p c' * ans (p, c') a)) :=
            Finset.sum_congr rfl fun a _ => by rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun c _ => by ring
        _ = ∑ c : C, ∑ a : A, q p c * (ans (p, c) a * Real.log (∑ c' : C, q p c' * ans (p, c') a)) :=
            Finset.sum_comm
        _ = ∑ c : C, q p c * ∑ a : A, ans (p, c) a * Real.log (∑ c' : C, q p c' * ans (p, c') a) :=
            Finset.sum_congr rfl fun c _ => (Finset.mul_sum _ _ _).symm
    rw [hrew, ← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl fun c _ => by rw [Finset.sum_neg_distrib, mul_neg]
  have h2 : -(∑ c : C, q p c * -(∑ a : A, ans (p, c) a * Real.log (ans (p, c) a))) =
      ∑ c : C, q p c * ∑ a : A, ans (p, c) a * Real.log (ans (p, c) a) := by simp [mul_neg]
  rw [sub_eq_add_neg, h1, h2, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [← mul_add, ← Finset.sum_add_distrib]
  rcases eq_or_lt_of_le ((hq p).1 c) with hq0 | hq_pos
  · rw [← hq0, zero_mul, zero_mul]
  · congr 1
    refine Finset.sum_congr rfl fun a _ => ?_
    rcases eq_or_lt_of_le ((hans (p, c)).1 a) with ha0 | ha_pos
    · rw [← ha0]; ring
    · have hm_pos : 0 < cotMarginal q ans p a := lt_of_lt_of_le (mul_pos hq_pos ha_pos) <|
        Finset.single_le_sum (fun c' _ => mul_nonneg ((hq p).1 c') ((hans (p, c')).1 a)) (Finset.mem_univ c)
      rw [Real.log_div ha_pos.ne' hm_pos.ne']; ring

/-- **Exact CoT CE 2.0 Gain Identity (`cotDeltaCP_eq_avg_cotCondMI_div_log`):**
`cotDeltaCP q ans` equals the uniform-prompt average of `ChainOfThoughtRDTExpansion.cotCondMI`
normalized by `log |A|`! -/
theorem cotDeltaCP_eq_avg_cotCondMI_div_log {P C A : Type*} [Fintype P] [Fintype C] [Fintype A]
    {q : P → C → ℝ} (hq : IsStochasticChannel q)
    {ans : P × C → A → ℝ} (hans : IsStochasticChannel ans) :
    cotDeltaCP q ans =
      ((1 / (Fintype.card P : ℝ)) * ∑ p : P, cotCondMI q ans p) / Real.log (Fintype.card A : ℝ) := by
  have hsub : cotDeltaCP q ans =
      (rectMeanRowEnt (cotMarginal q ans) - cotFullCondEnt q ans) / Real.log (Fintype.card A : ℝ) := by
    unfold cotDeltaCP cotFullCP cotFullDet cotPromptCP rectCP rectDet; ring
  rw [hsub]; congr 1
  unfold rectMeanRowEnt cotFullCondEnt
  rw [← mul_sub, ← Finset.sum_sub_distrib]
  exact congrArg _ (Finset.sum_congr rfl fun p _ => cotCondMI_eq_ent_gap hq hans p)

/-- **Quantitative Dimension-Free Pinsker Lower Bound on `cotDeltaCP` (`cotDeltaCP_ge_pinsker_tv_sq`):**
For EVERY stochastic CoT system `(q, ans)` (`1 ≤ |P|`, `2 ≤ |A|`),
`(1 / (|P| * log |A|)) * ∑_p ∑_c q(p, c) * TV(ans(p, c), cotMarginal q ans p)² ≤ cotDeltaCP q ans`! -/
theorem cotDeltaCP_ge_pinsker_tv_sq {P C A : Type*} [Fintype P] [Fintype C] [Fintype A]
    {q : P → C → ℝ} (hq : IsStochasticChannel q)
    {ans : P × C → A → ℝ} (hans : IsStochasticChannel ans)
    (hP : 1 ≤ Fintype.card P) (hA : 2 ≤ Fintype.card A) :
    ((1 / (Fintype.card P : ℝ)) *
      ∑ p : P, ∑ c : C, q p c * (tvDist (ans (p, c)) (cotMarginal q ans p)) ^ 2) /
        Real.log (Fintype.card A : ℝ) ≤
      cotDeltaCP q ans := by
  have hP_pos : (0 : ℝ) < (Fintype.card P : ℝ) := by exact_mod_cast hP
  have hlogA : 0 < Real.log (Fintype.card A : ℝ) :=
    Real.log_pos (by exact_mod_cast (show 1 < Fintype.card A by omega))
  have hmarg := cotMarginal_isStochasticChannel hq hans
  rw [cotDeltaCP_eq_avg_cotCondMI_div_log hq hans]
  refine div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun p _ => ?_) (by positivity)) hlogA.le
  refine Finset.sum_le_sum fun c _ => ?_
  rcases eq_or_lt_of_le ((hq p).1 c) with h0 | hc_pos
  · rw [← h0, zero_mul, zero_mul]
  · refine mul_le_mul_of_nonneg_left (tvDist_sq_le_klDiv (hans (p, c)) (hmarg p) fun a ha => ?_) hc_pos.le
    exact lt_of_lt_of_le (mul_pos hc_pos ha) <|
      Finset.single_le_sum (fun c' _ => mul_nonneg ((hq p).1 c') ((hans (p, c')).1 a)) (Finset.mem_univ c)

/-- Range & monotonicity laws for `cotDeltaCP` and `cotFullCP` (`0 ≤ cotPromptCP ≤ cotFullCP ≤ 1`
and `0 ≤ cotDeltaCP ≤ 1`). -/
theorem cotDeltaCP_mem_Icc {P C A : Type*} [Fintype P] [Fintype C] [Fintype A]
    {q : P → C → ℝ} (hq : IsStochasticChannel q)
    {ans : P × C → A → ℝ} (hans : IsStochasticChannel ans)
    (hP : 1 ≤ Fintype.card P) (hA : 2 ≤ Fintype.card A) :
    (0 ≤ cotDeltaCP q ans ∧ cotDeltaCP q ans ≤ 1) ∧
    (0 ≤ cotFullCP q ans ∧ cotFullCP q ans ≤ 1) ∧
    cotPromptCP q ans ≤ cotFullCP q ans := by
  have hP_pos : (0 : ℝ) < (Fintype.card P : ℝ) := by exact_mod_cast hP
  have hlogA : 0 < Real.log (Fintype.card A : ℝ) :=
    Real.log_pos (by exact_mod_cast (show 1 < Fintype.card A by omega))
  have hprompt := rectCP_mem_Icc (cotMarginal_isStochasticChannel hq hans) hP hA
  have hd0 : 0 ≤ cotDeltaCP q ans := le_trans
    (div_nonneg (mul_nonneg (by positivity) (Finset.sum_nonneg fun p _ =>
      Finset.sum_nonneg fun c _ => mul_nonneg ((hq p).1 c) (sq_nonneg _))) hlogA.le)
    (cotDeltaCP_ge_pinsker_tv_sq hq hans hP hA)
  have hfull_ent_nn : 0 ≤ cotFullCondEnt q ans :=
    mul_nonneg (by positivity) (Finset.sum_nonneg fun p _ => Finset.sum_nonneg fun c _ =>
      mul_nonneg ((hq p).1 c) (shannonEnt_nonneg (hans (p, c))))
  have hfull_le : cotFullCP q ans ≤ 1 := by
    unfold cotFullCP cotFullDet; linarith [div_nonneg hfull_ent_nn hlogA.le, hprompt.2.1.1]
  have hprompt_le_full : cotPromptCP q ans ≤ cotFullCP q ans := by unfold cotDeltaCP at hd0; linarith
  exact ⟨⟨hd0, by unfold cotDeltaCP cotPromptCP; linarith [hprompt.2.2.1]⟩,
    ⟨le_trans hprompt.2.2.1 hprompt_le_full, hfull_le⟩, hprompt_le_full⟩

/-- **3-Scale CoT Causal Path Conservation (`cot_three_scale_cp_conservation`):**
Along `cotScaleCP q ans = ![0, cotPromptCP, cotFullCP]`, the first increment is `cotPromptCP`, the
second increment is `cotDeltaCP`, and exact CE 2.0 telescoping conservation holds! -/
theorem cot_three_scale_cp_conservation {P C A : Type*} [Fintype P] [Fintype C] [Fintype A]
    (q : P → C → ℝ) (ans : P × C → A → ℝ) :
    deltaCP (cotScaleCP q ans) 0 = cotPromptCP q ans ∧
    deltaCP (cotScaleCP q ans) 1 = cotDeltaCP q ans ∧
    cotScaleCP q ans 0 + ∑ r : Fin 2, deltaCP (cotScaleCP q ans) r = cotFullCP q ans ∧
    cotPromptCP q ans + cotDeltaCP q ans = cotFullCP q ans :=
  ⟨by simp [deltaCP, cotScaleCP], by simp [deltaCP, cotScaleCP, cotDeltaCP],
   by simpa [cotScaleCP] using multiscale_cp_telescoping_conservation (cotScaleCP q ans),
   by unfold cotDeltaCP; ring⟩

/-- **Exact Zero-Emergence Characterization of Epiphenomenal CoT (`epiphenomenal_iff_cotDeltaCP_zero`):**
For ANY stochastic CoT system `(q, ans)` (`1 ≤ |P|`, `2 ≤ |A|`), the following three statements are
strictly equivalent:
1. `IsEpiphenomenalCoT q ans` (every supported scratchpad leaves the answer distribution unchanged);
2. `cotDeltaCP q ans = 0` (CoT contributes exact ZERO incremental CE 2.0 causal emergence!);
3. `cotDeltaCP q ans = 0` AND every supported scratchpad has zero erasure TV distance `tvDist = 0`! -/
theorem epiphenomenal_iff_cotDeltaCP_zero {P C A : Type*} [Fintype P] [Fintype C] [Fintype A]
    {q : P → C → ℝ} (hq : IsStochasticChannel q)
    {ans : P × C → A → ℝ} (hans : IsStochasticChannel ans)
    (hP : 1 ≤ Fintype.card P) (hA : 2 ≤ Fintype.card A) :
    (IsEpiphenomenalCoT q ans ↔ cotDeltaCP q ans = 0) ∧
    (IsEpiphenomenalCoT q ans ↔
      (cotDeltaCP q ans = 0 ∧
        ∀ (p : P) (c : C), 0 < q p c → tvDist (ans (p, c)) (cotMarginal q ans p) = 0)) := by
  have hP_pos : (0 : ℝ) < (Fintype.card P : ℝ) := by exact_mod_cast hP
  have hlogA : 0 < Real.log (Fintype.card A : ℝ) :=
    Real.log_pos (by exact_mod_cast (show 1 < Fintype.card A by omega))
  have hmain : IsEpiphenomenalCoT q ans ↔ cotDeltaCP q ans = 0 := by
    constructor
    · intro hepi
      rw [cotDeltaCP_eq_avg_cotCondMI_div_log hq hans,
        Finset.sum_eq_zero fun p _ => epiphenomenal_zero_cond_mi hq hepi p, mul_zero, zero_div]
    · intro hzero p c hc_pos a
      have hpin := cotDeltaCP_ge_pinsker_tv_sq hq hans hP hA
      rw [hzero] at hpin
      have hsum_le : ∑ p' : P, ∑ c' : C, q p' c' * (tvDist (ans (p', c')) (cotMarginal q ans p')) ^ 2 ≤ 0 := by
        have hmul := mul_le_mul_of_nonneg_right hpin hlogA.le
        rw [div_mul_cancel₀ _ hlogA.ne', zero_mul] at hmul
        nlinarith [one_div_pos.mpr hP_pos]
      have hterm_nn : ∀ p' : P, 0 ≤ ∑ c' : C, q p' c' * (tvDist (ans (p', c')) (cotMarginal q ans p')) ^ 2 :=
        fun p' => Finset.sum_nonneg fun c' _ => mul_nonneg ((hq p').1 c') (sq_nonneg _)
      have hsum_eq0 := le_antisymm hsum_le (Finset.sum_nonneg fun p' _ => hterm_nn p')
      have hp_eq0 := (Finset.sum_eq_zero_iff_of_nonneg fun p' _ => hterm_nn p').mp hsum_eq0 p (Finset.mem_univ p)
      have hc_eq0 := (Finset.sum_eq_zero_iff_of_nonneg fun c' _ =>
        mul_nonneg ((hq p).1 c') (sq_nonneg _)).mp hp_eq0 c (Finset.mem_univ c)
      have htv0 : tvDist (ans (p, c)) (cotMarginal q ans p) = 0 :=
        sq_eq_zero_iff.mp ((mul_eq_zero.mp hc_eq0).resolve_left hc_pos.ne')
      have habs_sum0 : ∑ a' : A, |ans (p, c) a' - cotMarginal q ans p a'| = 0 := by
        unfold tvDist at htv0; linarith
      exact sub_eq_zero.mp (abs_eq_zero.mp
        ((Finset.sum_eq_zero_iff_of_nonneg fun a' _ => abs_nonneg _).mp habs_sum0 a (Finset.mem_univ a)))
  exact ⟨hmain, ⟨fun hepi => ⟨hmain.mp hepi, fun p c hc => by rw [funext (hepi p c hc), tvDist_self]⟩,
    fun ⟨hz, _⟩ => hmain.mpr hz⟩⟩

/-- **Global Erasure Lumpability (`CMD = 0`) iff Universal Zero CoT Causal Emergence
(`erasure_lumpable_iff_forall_cotDeltaCP_zero`):**
Unites `ChainOfThoughtRDTExpansion.globally_epiphenomenal_iff_erasure_lumpable`,
`epiphenomenal_zero_erasure_tv_and_qif_gain`, and Hoel CE 2.0 `cotDeltaCP`:
The answer head `ans : P × C → A → ℝ` is dynamically lumpable under scratchpad erasure `Prod.fst`
**if and only if** `cotDeltaCP q ans = 0` for EVERY stochastic scratchpad generator `q` — and when
it holds, EVERY `q` incurs `0` erasure TV error and `0` QIF posterior $g$-vulnerability gain! -/
theorem erasure_lumpable_iff_forall_cotDeltaCP_zero
    {P C A W : Type*} [Fintype P] [Fintype C] [Fintype A] [Fintype W] [DecidableEq C] [Nonempty W]
    {ans : P × C → A → ℝ} (hans : IsStochasticChannel ans)
    (hP : 1 ≤ Fintype.card P) (hA : 2 ≤ Fintype.card A) :
    (IsProbLumpable (Prod.fst : P × C → P) ans ↔
      ∀ q : P → C → ℝ, IsStochasticChannel q → cotDeltaCP q ans = 0) ∧
    (IsProbLumpable (Prod.fst : P × C → P) ans →
      ∀ q : P → C → ℝ, IsStochasticChannel q →
        cotDeltaCP q ans = 0 ∧
        (∀ p c, tvDist (ans (p, c)) (cotMarginal q ans p) = 0) ∧
        (∀ (μ : P × C → ℝ) (g : W → (P × C) → ℝ),
          postGVuln μ ans g = postGVuln μ (fun pc => cotMarginal q ans pc.1) g)) := by
  have hiff : IsProbLumpable (Prod.fst : P × C → P) ans ↔
      ∀ q : P → C → ℝ, IsStochasticChannel q → cotDeltaCP q ans = 0 := by
    rw [(globally_epiphenomenal_iff_erasure_lumpable ans).1]
    exact ⟨fun hall q hq => (epiphenomenal_iff_cotDeltaCP_zero hq hans hP hA).1.mp (hall q hq),
      fun hall q hq => (epiphenomenal_iff_cotDeltaCP_zero hq hans hP hA).1.mpr (hall q hq)⟩
  refine ⟨hiff, fun hlump q hq => ?_⟩
  have hqif := epiphenomenal_zero_erasure_tv_and_qif_gain (W := W) hq hlump
  exact ⟨hiff.mp hlump q hq, hqif.1, hqif.2⟩

/-- **Epiphenomenal CoT Collapses Multiscale Emergent Complexity to Zero (`EC = 0`):**
Whenever `IsEpiphenomenalCoT q ans` holds with positive prompt-scale power `0 < cotPromptCP q ans`,
the normalized 2-scale `[Prompt, CoT]` apportionment collapses to `(1, 0)` and Hoel's Emergent
Complexity vanishes identically: `emergentComplexity 1 w = 0`! -/
theorem epiphenomenal_collapses_cot_emergent_complexity
    {P C A : Type*} [Fintype P] [Fintype C] [Fintype A]
    {q : P → C → ℝ} (hq : IsStochasticChannel q)
    {ans : P × C → A → ℝ} (hans : IsStochasticChannel ans)
    (hP : 1 ≤ Fintype.card P) (hA : 2 ≤ Fintype.card A)
    (hepi : IsEpiphenomenalCoT q ans) (hpos : 0 < cotPromptCP q ans) :
    let w : Fin 2 → ℝ := ![cotPromptCP q ans / cotFullCP q ans, cotDeltaCP q ans / cotFullCP q ans]
    IsProbDist w ∧
    w 0 = 1 ∧
    w 1 = 0 ∧
    emergentComplexity 1 w = 0 := by
  intro w
  have hd0 : cotDeltaCP q ans = 0 := (epiphenomenal_iff_cotDeltaCP_zero hq hans hP hA).1.mp hepi
  have hfull_eq : cotFullCP q ans = cotPromptCP q ans := by unfold cotDeltaCP at hd0; linarith
  have hw0 : w 0 = 1 := by simp [w, hfull_eq, div_self hpos.ne']
  have hw1 : w 1 = 0 := by simp [w, hd0]
  have hw_dirac : w = fun i : Fin 2 => if i = 0 then (1 : ℝ) else 0 := by
    funext i; fin_cases i <;> simp [hw0, hw1]
  refine ⟨⟨fun i => by fin_cases i <;> simp [hw0, hw1], by rw [Fin.sum_univ_two, hw0, hw1]; norm_num⟩,
    hw0, hw1, by rw [hw_dirac]; exact emergentComplexity_single_scale_zero (0 : Fin 2)⟩

end CoTThreeScaleZeroEmergence

end AtlasWhitebox.Emergence.MultiscaleCausalEmergenceOfCoT
