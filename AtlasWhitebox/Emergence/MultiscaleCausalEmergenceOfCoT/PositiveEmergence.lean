import Mathlib
import AtlasWhitebox.Emergence.MultiscaleCausalEmergenceOfCoT.ZeroEmergence

/-!
# Strictly Positive CoT Causal Emergence (`ΔCP_CoT > 0` and `EC > 0`)

Proves the quantitative faithfulness-to-CE 2.0 lower bound (`cotDeltaCP_lower_bound_of_faithful_pair`),
the sharp faithful-vs-epiphenomenal separation witness at identical prompt-only marginals
(`faithful_vs_epiphenomenal_cot_ce2_separation`), and the 3-scale dynamically lumpable reasoning
hierarchy witness `Fin 8 → Fin 4 → Bool` (`lumpable_cot_reasoning_hierarchy_witness`).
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

section StrictlyPositiveCoTEmergence

/-- **Quantitative Faithfulness-to-CE 2.0 Lower Bound (`cotDeltaCP_lower_bound_of_faithful_pair`):**
Whenever a stochastic CoT system `(q, ans)` (`1 ≤ |P|`, `2 ≤ |A|`) has two supported scratchpads
`c₁, c₂` at prompt `p` (`0 < q p c₁`, `0 < q p c₂`) whose answer distributions differ by TV
distance `≥ δ > 0`:
1. Erasure lumpability fails (`¬ IsProbLumpable Prod.fst ans`) and `¬ IsEpiphenomenalCoT q ans`;
2. EVERY prompt-only erased predictor incurs `≥ δ / 2` worst-case erasure TV error;
3. CoT achieves a **strictly positive, quantitative CE 2.0 emergence gain**:
   `min (q p c₁) (q p c₂) * δ ^ 2 / (4 * |P| * log |A|) ≤ cotDeltaCP q ans` and `0 < cotDeltaCP q ans`! -/
theorem cotDeltaCP_lower_bound_of_faithful_pair
    {P C A : Type*} [Fintype P] [Fintype C] [Fintype A]
    {q : P → C → ℝ} (hq : IsStochasticChannel q)
    {ans : P × C → A → ℝ} (hans : IsStochasticChannel ans)
    (hP : 1 ≤ Fintype.card P) (hA : 2 ≤ Fintype.card A)
    (p : P) (c₁ c₂ : C) {δ : ℝ}
    (hc1 : 0 < q p c₁) (hc2 : 0 < q p c₂) (hδpos : 0 < δ)
    (hδ : δ ≤ tvDist (ans (p, c₁)) (ans (p, c₂))) :
    ¬ IsProbLumpable (Prod.fst : P × C → P) ans ∧
    ¬ IsEpiphenomenalCoT q ans ∧
    (∀ ansBar : P → A → ℝ,
      (1 / 2 : ℝ) * δ ≤
        max (tvDist (ans (p, c₁)) (ansBar p)) (tvDist (ans (p, c₂)) (ansBar p))) ∧
    (min (q p c₁) (q p c₂) * δ ^ 2) / (4 * (Fintype.card P : ℝ) * Real.log (Fintype.card A : ℝ)) ≤
      cotDeltaCP q ans ∧
    0 < cotDeltaCP q ans := by
  have hP_pos : (0 : ℝ) < (Fintype.card P : ℝ) := by exact_mod_cast hP
  have hlogA : 0 < Real.log (Fintype.card A : ℝ) :=
    Real.log_pos (by exact_mod_cast (show 1 < Fintype.card A by omega))
  have hfloor := causally_faithful_cot_erasure_tv_floor ans p c₁ c₂ hδpos hδ
  have hinner : min (q p c₁) (q p c₂) * (δ ^ 2 / 4) ≤
      ∑ c : C, q p c * (tvDist (ans (p, c)) (cotMarginal q ans p)) ^ 2 := by
    have hstep : ∀ c : C, min (q p c₁) (q p c₂) ≤ q p c →
        (1 / 2 : ℝ) * δ ≤ tvDist (ans (p, c)) (cotMarginal q ans p) →
        min (q p c₁) (q p c₂) * (δ ^ 2 / 4) ≤
          ∑ c' : C, q p c' * (tvDist (ans (p, c')) (cotMarginal q ans p)) ^ 2 := fun c hmin htv =>
      le_trans (mul_le_mul hmin (by have := pow_le_pow_left₀ (by positivity) htv 2; linarith)
        (by positivity) ((hq p).1 c))
        (Finset.single_le_sum (fun c' _ => mul_nonneg ((hq p).1 c') (sq_nonneg _)) (Finset.mem_univ c))
    rcases le_max_iff.mp (hfloor.2 (cotMarginal q ans)) with h1 | h2
    · exact hstep c₁ (min_le_left _ _) h1
    · exact hstep c₂ (min_le_right _ _) h2
  have houter : min (q p c₁) (q p c₂) * (δ ^ 2 / 4) ≤
      ∑ p' : P, ∑ c : C, q p' c * (tvDist (ans (p', c)) (cotMarginal q ans p')) ^ 2 :=
    le_trans hinner (Finset.single_le_sum
      (f := fun p' => ∑ c : C, q p' c * (tvDist (ans (p', c)) (cotMarginal q ans p')) ^ 2)
      (fun p' _ => Finset.sum_nonneg fun c _ => mul_nonneg ((hq p').1 c) (sq_nonneg _))
      (Finset.mem_univ p))
  have hlb : (min (q p c₁) (q p c₂) * δ ^ 2) / (4 * (Fintype.card P : ℝ) * Real.log (Fintype.card A : ℝ)) ≤
      cotDeltaCP q ans := by
    rw [show (min (q p c₁) (q p c₂) * δ ^ 2) / (4 * (Fintype.card P : ℝ) * Real.log (Fintype.card A : ℝ)) =
      ((1 / (Fintype.card P : ℝ)) * (min (q p c₁) (q p c₂) * (δ ^ 2 / 4))) / Real.log (Fintype.card A : ℝ) by ring]
    exact le_trans (div_le_div_of_nonneg_right
      (mul_le_mul_of_nonneg_left houter (one_div_nonneg.mpr hP_pos.le)) hlogA.le)
      (cotDeltaCP_ge_pinsker_tv_sq hq hans hP hA)
  have hpos : 0 < cotDeltaCP q ans := lt_of_lt_of_le
    (div_pos (mul_pos (lt_min hc1 hc2) (sq_pos_of_pos hδpos)) (by positivity)) hlb
  exact ⟨hfloor.1, fun hepi => ne_of_gt hpos ((epiphenomenal_iff_cotDeltaCP_zero hq hans hP hA).1.mp hepi),
    hfloor.2, hlb, hpos⟩

/-- **Sharp Faithful vs. Epiphenomenal CoT CE 2.0 Separation Witness
(`faithful_vs_epiphenomenal_cot_ce2_separation`):**
On 2 prompts `P = Bool`, 1-bit CoT scratchpad `C = Bool`, and 4 answers `A = Fin 4` under uniform
scratchpad `q p c = 1 / 2`:
- **Faithful CoT (`ansFaith (p, c) = δ_{2p + c}`):**
  - Prompt-only erased `cotPromptCP = 1 / 2`, full `cotFullCP = 1`, exact **`cotDeltaCP = 1 / 2 > 0`**;
  - Balanced 2-scale apportionment `w_faith = ![1 / 2, 1 / 2]` achieves maximal
    **`emergentComplexity 1 w_faith = Real.log 2 > 0`**;
  - Strictly non-lumpable under scratchpad erasure with universal **`≥ 1 / 2` erasure TV floor**!
- **Epiphenomenal Twin (`ansEpi (p, c) = cotMarginal q ansFaith p`):**
  - Has the **EXACT SAME prompt-only marginal channel** (`cotPromptCP = 1 / 2`);
  - Satisfies `IsEpiphenomenalCoT q ansEpi` and `IsProbLumpable Prod.fst ansEpi` (`CMD = 0`);
  - Has exact **`cotDeltaCP = 0`**, **`emergentComplexity 1 w_epi = 0`**, `0` erasure TV error,
    and `0` QIF `postGVuln` gain! -/
theorem faithful_vs_epiphenomenal_cot_ce2_separation :
    let q : Bool → Bool → ℝ := fun _ _ => (1 : ℝ) / 2
    let ansFaith : Bool × Bool → Fin 4 → ℝ := fun pc a =>
      if a.val = (if pc.1 then 2 else 0) + (if pc.2 then 1 else 0) then 1 else 0
    let ansEpi : Bool × Bool → Fin 4 → ℝ := fun pc a => cotMarginal q ansFaith pc.1 a
    let wFaith : Fin 2 → ℝ :=
      ![cotPromptCP q ansFaith / cotFullCP q ansFaith,
        cotDeltaCP q ansFaith / cotFullCP q ansFaith]
    let wEpi : Fin 2 → ℝ :=
      ![cotPromptCP q ansEpi / cotFullCP q ansEpi,
        cotDeltaCP q ansEpi / cotFullCP q ansEpi]
    IsStochasticChannel q ∧
    IsStochasticChannel ansFaith ∧
    IsStochasticChannel ansEpi ∧
    (∀ p a, cotMarginal q ansFaith p a = cotMarginal q ansEpi p a) ∧
    cotPromptCP q ansFaith = (1 : ℝ) / 2 ∧
    cotFullCP q ansFaith = 1 ∧
    cotDeltaCP q ansFaith = (1 : ℝ) / 2 ∧
    emergentComplexity 1 wFaith = Real.log 2 ∧
    0 < emergentComplexity 1 wFaith ∧
    (¬ IsProbLumpable (Prod.fst : Bool × Bool → Bool) ansFaith ∧
      ∀ p : Bool, ∀ ansBar : Bool → Fin 4 → ℝ,
        (1 : ℝ) / 2 ≤ max (tvDist (ansFaith (p, false)) (ansBar p))
          (tvDist (ansFaith (p, true)) (ansBar p))) ∧
    IsEpiphenomenalCoT q ansEpi ∧
    IsProbLumpable (Prod.fst : Bool × Bool → Bool) ansEpi ∧
    cotPromptCP q ansEpi = (1 : ℝ) / 2 ∧
    cotDeltaCP q ansEpi = 0 ∧
    emergentComplexity 1 wEpi = 0 := by
  intro q ansFaith ansEpi wFaith wEpi
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hlog4 : Real.log (4 : ℝ) = 2 * Real.log 2 := by
    rw [show (4 : ℝ) = 2 ^ (2 : ℕ) by norm_num, Real.log_pow]; norm_num
  have hq : IsStochasticChannel q := fun _ => ⟨fun _ => by norm_num [q], by simp [q]⟩
  have hF : IsStochasticChannel ansFaith := fun ⟨p, c⟩ =>
    ⟨fun a => by dsimp only [ansFaith]; split_ifs <;> norm_num,
     by cases p <;> cases c <;> (rw [Fin.sum_univ_four]; simp [ansFaith])⟩
  have hmargF_val : ∀ (p : Bool) (a : Fin 4),
      cotMarginal q ansFaith p a =
        if p = false then (if a.val < 2 then (1 : ℝ) / 2 else 0)
        else (if 2 ≤ a.val then (1 : ℝ) / 2 else 0) := fun p a => by
    unfold cotMarginal; cases p <;> fin_cases a <;> (simp [q, ansFaith]; try norm_num)
  have hE : IsStochasticChannel ansEpi := fun ⟨p, _⟩ => cotMarginal_isStochasticChannel hq hF p
  have hmarg_eq : ∀ p a, cotMarginal q ansFaith p a = cotMarginal q ansEpi p a := fun p a => by
    change cotMarginal q ansFaith p a = ∑ c : Bool, q p c * cotMarginal q ansFaith p a
    rw [← Finset.sum_mul, (hq p).2, one_mul]
  have hmean_unif : rectMeanEffect (cotMarginal q ansFaith) =
      fun _ : Fin 4 => (1 : ℝ) / (Fintype.card (Fin 4) : ℝ) := by
    funext a; unfold rectMeanEffect; rw [Fintype.sum_bool, Fintype.card_bool, Fintype.card_fin]
    fin_cases a <;> (simp [hmargF_val]; norm_num)
  have hdeg_prompt : rectDeg (cotMarginal q ansFaith) = 0 := by
    unfold rectDeg
    rw [hmean_unif, shannonEnt_uniform (by simp), Fintype.card_fin,
      show ((4 : ℕ) : ℝ) = 4 by norm_num, hlog4, div_self (by positivity), sub_self]
  have hrow_marg : ∀ p : Bool, shannonEnt (cotMarginal q ansFaith p) = Real.log 2 := fun p => by
    unfold shannonEnt
    cases p <;> (rw [Fin.sum_univ_four]; simp only [hmargF_val]; norm_num; rw [one_div, Real.log_inv]; ring)
  have hmre_prompt : rectMeanRowEnt (cotMarginal q ansFaith) = Real.log 2 := by
    unfold rectMeanRowEnt; rw [Fintype.sum_bool, Fintype.card_bool, hrow_marg false, hrow_marg true]
    norm_num; ring
  have hcp_prompt : cotPromptCP q ansFaith = (1 : ℝ) / 2 := by
    unfold cotPromptCP rectCP rectDet
    rw [hmre_prompt, hdeg_prompt, Fintype.card_fin, show ((4 : ℕ) : ℝ) = 4 by norm_num, hlog4]
    field_simp [hlog2_pos.ne']; ring
  have hfull_cond0 : cotFullCondEnt q ansFaith = 0 := by
    have hrow0 : ∀ p c : Bool, shannonEnt (ansFaith (p, c)) = 0 := fun p c => by
      cases p <;> cases c
      · exact (by funext a; fin_cases a <;> simp [ansFaith] : ansFaith (false, false) = fun a => if a = 0 then 1 else 0) ▸ shannonEnt_dirac (0 : Fin 4)
      · exact (by funext a; fin_cases a <;> simp [ansFaith] : ansFaith (false, true) = fun a => if a = 1 then 1 else 0) ▸ shannonEnt_dirac (1 : Fin 4)
      · exact (by funext a; fin_cases a <;> simp [ansFaith] : ansFaith (true, false) = fun a => if a = 2 then 1 else 0) ▸ shannonEnt_dirac (2 : Fin 4)
      · exact (by funext a; fin_cases a <;> simp [ansFaith] : ansFaith (true, true) = fun a => if a = 3 then 1 else 0) ▸ shannonEnt_dirac (3 : Fin 4)
    unfold cotFullCondEnt
    rw [Finset.sum_eq_zero fun p _ => Finset.sum_eq_zero fun c _ => by rw [hrow0 p c, mul_zero], mul_zero]
  have hcp_full : cotFullCP q ansFaith = 1 := by
    unfold cotFullCP cotFullDet; rw [hfull_cond0, hdeg_prompt, zero_div, sub_zero, sub_zero]
  have hdelta_faith : cotDeltaCP q ansFaith = (1 : ℝ) / 2 := by unfold cotDeltaCP; linarith
  have hEC_faith : emergentComplexity 1 wFaith = Real.log 2 := by
    have hwF : wFaith = fun _ : Fin 2 => (1 : ℝ) / ((1 + 1 : ℕ) : ℝ) := by
      funext i; fin_cases i <;> simp [wFaith, hcp_prompt, hcp_full, hdelta_faith]
    rw [hwF]; simpa using emergentComplexity_uniform_eq_log 1
  have htv_faith : ∀ p : Bool, tvDist (ansFaith (p, false)) (ansFaith (p, true)) = 1 := fun p => by
    unfold tvDist; cases p <;> (rw [Fin.sum_univ_four]; simp [ansFaith]; norm_num)
  have hlumpE : IsProbLumpable (Prod.fst : Bool × Bool → Bool) ansEpi := fun _ _ hfst _ => by
    dsimp only [ansEpi]; rw [hfst]
  have hepiE : IsEpiphenomenalCoT q ansEpi := (globally_epiphenomenal_iff_erasure_lumpable ansEpi).1.mp hlumpE q hq
  have hcp_promptE : cotPromptCP q ansEpi = (1 : ℝ) / 2 := by
    unfold cotPromptCP; rw [show cotMarginal q ansEpi = cotMarginal q ansFaith from funext fun p => funext fun a => (hmarg_eq p a).symm]; exact hcp_prompt
  exact ⟨hq, hF, hE, hmarg_eq, hcp_prompt, hcp_full, hdelta_faith, hEC_faith,
    by rw [hEC_faith]; exact hlog2_pos,
    ⟨(causally_faithful_cot_erasure_tv_floor ansFaith false false true zero_lt_one (le_of_eq (htv_faith false).symm)).1,
     fun p ansBar => by simpa using (causally_faithful_cot_erasure_tv_floor ansFaith p false true zero_lt_one (le_of_eq (htv_faith p).symm)).2 ansBar⟩,
    hepiE, hlumpE, hcp_promptE,
    (epiphenomenal_iff_cotDeltaCP_zero hq hE (by simp) (by simp)).1.mp hepiE,
    (epiphenomenal_collapses_cot_emergent_complexity hq hE (by simp) (by simp) hepiE (by linarith)).2.2.2⟩

/-- **Explicit 3-Scale Dynamically Lumpable CoT Reasoning Hierarchy (`Fin 8 → Fin 4 → Bool`):**
Constructs a concrete 3-scale dynamically lumpable (`CMD = 0`) CoT reasoning hierarchy unifying
**BOTH** CE 2.0 emergence mechanisms across the CoT stack:
- **Scale 0 (`Fin 8`, noisy raw-token micro-state `T_micro`):** 2-way phrasing ambiguity PLUS
  2-to-1 reasoning-path degeneracy: `Det = 2 / 3`, `Deg = 1 / 3`, `CP = 1 / 3`;
- **Scale 1 (`Fin 4`, CoT scratchpad reasoning scale `T_cot` via `π_cot x = x / 2`):**
  Strictly dynamically lumpable (`IsProbLumpable`, `CMD = 0`); absorbs ALL intra-block token
  ambiguity so **`Det` jumps `2 / 3 → 1`**, `Deg = 1 / 2`, **`CP = 1 / 2`**, delivering
  strictly positive scratchpad emergence **`ΔCP_0 = +1 / 6 > 0`**!
- **Scale 2 (`Bool`, final-answer macro scale `T_ans` via `π_ans x = decide (2 ≤ x.val)`):**
  Strictly dynamically lumpable (`IsProbLumpable`, `CMD = 0`); eliminates reasoning-path
  degeneracy so **`Deg` drops `1 / 2 → 0`**, `Det = 1`, **`CP = 1`**, delivering
  strictly positive macro emergence **`ΔCP_1 = +1 / 2 > 0`**!
- **Multiscale Conservation & Positive Emergent Complexity:**
  `w = ![1 / 3, 1 / 6, 1 / 2]`, `cp 0 + ∑ deltaCP = 1`, and **`0 < emergentComplexity 2 w ≤ log 3`**! -/
theorem lumpable_cot_reasoning_hierarchy_witness :
    let T_micro : Fin 8 → Fin 8 → ℝ := fun x y =>
      if x.val < 4 then (if y.val < 2 then (1 : ℝ) / 2 else 0)
      else (if y.val = 4 ∨ y.val = 5 then (1 : ℝ) / 2 else 0)
    let π_cot : Fin 8 → Fin 4 := fun x => ⟨x.val / 2, by omega⟩
    let T_cot : Fin 4 → Fin 4 → ℝ := fun x y =>
      if x.val < 2 then (if y = 0 then 1 else 0) else (if y = 2 then 1 else 0)
    let π_ans : Fin 4 → Bool := fun x => decide (2 ≤ x.val)
    let T_ans : Bool → Bool → ℝ := fun a b => if b = a then 1 else 0
    let cp : Fin 3 → ℝ := ![causalPrimitives T_micro, causalPrimitives T_cot, causalPrimitives T_ans]
    let w : Fin 3 → ℝ := ![cp 0, deltaCP cp 0, deltaCP cp 1]
    IsStochasticChannel T_micro ∧
    IsStochasticChannel T_cot ∧
    IsStochasticChannel T_ans ∧
    IsProbLumpable π_cot (channelComp T_micro (detGarbling π_cot)) ∧
    (∀ x y, channelComp T_micro (detGarbling π_cot) x y = T_cot (π_cot x) y) ∧
    IsProbLumpable π_ans (channelComp T_cot (detGarbling π_ans)) ∧
    (∀ x b, channelComp T_cot (detGarbling π_ans) x b = T_ans (π_ans x) b) ∧
    determinism T_micro = (2 : ℝ) / 3 ∧
    degeneracy T_micro = (1 : ℝ) / 3 ∧
    causalPrimitives T_micro = (1 : ℝ) / 3 ∧
    determinism T_cot = 1 ∧
    degeneracy T_cot = (1 : ℝ) / 2 ∧
    causalPrimitives T_cot = (1 : ℝ) / 2 ∧
    causalPrimitives T_ans = 1 ∧
    IsProbDist w ∧
    (∀ i : Fin 3, 0 < w i) ∧
    cp 0 + ∑ r : Fin 2, deltaCP cp r = 1 ∧
    0 < emergentComplexity 2 w ∧
    emergentComplexity 2 w ≤ Real.log 3 := by
  intro T_micro π_cot T_cot π_ans T_ans cp w
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hlog8 : Real.log (8 : ℝ) = 3 * Real.log 2 := by
    rw [show (8 : ℝ) = 2 ^ (3 : ℕ) by norm_num, Real.log_pow]; norm_num
  have h42 := lumpable_emergence_via_degeneracy_collapse
  have hTm : IsStochasticChannel T_micro := fun x =>
    ⟨fun y => by fin_cases x <;> fin_cases y <;> norm_num [T_micro],
     by fin_cases x <;> (rw [Fin.sum_univ_eight]; simp [T_micro]; norm_num)⟩
  have hfac1 : ∀ x y, channelComp T_micro (detGarbling π_cot) x y = T_cot (π_cot x) y := fun x y => by
    unfold channelComp detGarbling
    fin_cases x <;> fin_cases y <;> (rw [Fin.sum_univ_eight]; simp [T_micro, T_cot, π_cot]; try norm_num)
  have hdet_m : determinism T_micro = (2 : ℝ) / 3 := by
    have hrow : ∀ x : Fin 8, shannonEnt (T_micro x) = Real.log 2 := fun x => by
      unfold shannonEnt; fin_cases x <;> (rw [Fin.sum_univ_eight]; simp only [T_micro]; norm_num; rw [one_div, Real.log_inv]; ring)
    have hmre : meanRowEnt T_micro = Real.log 2 := by
      unfold meanRowEnt; rw [Finset.sum_congr rfl (fun x _ => hrow x)]; simp
    unfold determinism; rw [hmre, Fintype.card_fin, show ((8 : ℕ) : ℝ) = 8 by norm_num, hlog8]
    field_simp [hlog2_pos.ne']; ring
  have hdeg_m : degeneracy T_micro = (1 : ℝ) / 3 := by
    have hme_val : ∀ y : Fin 8, meanEffect T_micro y =
        if y.val = 0 ∨ y.val = 1 ∨ y.val = 4 ∨ y.val = 5 then (1 : ℝ) / 4 else 0 := fun y => by
      unfold meanEffect; fin_cases y <;> (rw [Fin.sum_univ_eight]; simp [T_micro]; try norm_num)
    have hme_ent : shannonEnt (meanEffect T_micro) = 2 * Real.log 2 := by
      unfold shannonEnt; rw [Fin.sum_univ_eight]; simp only [hme_val]; norm_num
      have hlog4 : Real.log (4 : ℝ) = 2 * Real.log 2 := by
        rw [show (4 : ℝ) = 2 ^ (2 : ℕ) by norm_num, Real.log_pow]; norm_num
      rw [one_div, Real.log_inv, hlog4]; ring
    unfold degeneracy; rw [hme_ent, Fintype.card_fin, show ((8 : ℕ) : ℝ) = 8 by norm_num, hlog8]
    field_simp [hlog2_pos.ne']; ring
  have hcp_m : causalPrimitives T_micro = (1 : ℝ) / 3 := by unfold causalPrimitives; linarith
  have hcp_cot : causalPrimitives T_cot = (1 : ℝ) / 2 := h42.2.2.2.2.2.2.1
  have hcp_ans : causalPrimitives T_ans = 1 := h42.2.2.2.2.2.2.2.2.2.1
  have hw0 : w 0 = 1 / 3 := by simp [w, cp, hcp_m]
  have hw1 : w 1 = 1 / 6 := by simp [w, deltaCP, cp, hcp_m, hcp_cot]; norm_num
  have hw2 : w 2 = 1 / 2 := by simp [w, deltaCP, cp, hcp_cot, hcp_ans]; norm_num
  have hpos : ∀ i : Fin 3, 0 < w i := fun i => by
    fin_cases i
    · change 0 < w 0; rw [hw0]; norm_num
    · change 0 < w 1; rw [hw1]; norm_num
    · change 0 < w 2; rw [hw2]; norm_num
  have hprob : IsProbDist w := ⟨fun i => (hpos i).le, by rw [Fin.sum_univ_three, hw0, hw1, hw2]; norm_num⟩
  have hEC_pos : 0 < emergentComplexity 2 w := by
    unfold emergentComplexity shannonEnt; rw [Fin.sum_univ_three, hw0, hw1, hw2]
    nlinarith [Real.log_neg (by norm_num : (0 : ℝ) < 1 / 3) (by norm_num),
      Real.log_neg (by norm_num : (0 : ℝ) < 1 / 6) (by norm_num),
      Real.log_neg (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num)]
  exact ⟨hTm, h42.1, h42.2.1, (lumpable_iff_continuation_factors π_cot _).mpr ⟨T_cot, hfac1⟩,
    hfac1, h42.2.2.1, h42.2.2.2.1, hdet_m, hdeg_m, hcp_m, h42.2.2.2.2.1, h42.2.2.2.2.2.1,
    hcp_cot, hcp_ans, hprob, hpos, by rw [multiscale_cp_telescoping_conservation cp]; simpa [cp] using hcp_ans,
    hEC_pos, by simpa using (emergentComplexity_bounds hprob).2⟩

end StrictlyPositiveCoTEmergence

end AtlasWhitebox.Emergence.MultiscaleCausalEmergenceOfCoT
