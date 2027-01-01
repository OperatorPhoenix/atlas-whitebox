import Mathlib
import AtlasWhitebox.Hodge.DobrushinHodgeRankCollapse
import AtlasWhitebox.Emergence.MultiscaleCausalEmergenceOfCoT.PositiveEmergence

/-!
# Post-Hoc Rationalization Mirage and Dobrushin–Hodge Attention-Collapse Ceiling

Proves the parametric post-hoc rationalization mirage obstruction (`general_posthoc_rationalization_mirage_floor`)
and explicit XOR CoT mirage witness (`posthoc_rationalization_ce2_mirage_witness`), then bounds
`cotDeltaCP` by within-prompt scratchpad Dobrushin sensitivity and softmax 4-cycle Hodge oscillation
`Ω(L p)` (`cotDeltaCP_attention_hodge_ceiling`, `cotDeltaCP_attention_zero_of_hodge_zero`, and
`cot_self_attention_and_readout_hodge_collapse`).
-/

set_option autoImplicit false

namespace AtlasWhitebox.Emergence.MultiscaleCausalEmergenceOfCoT
open AtlasWhitebox.Attention AtlasWhitebox.Hodge

open scoped BigOperators
open Finset
open VerificationKernel.Foundations.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.Emergence.StochasticQIFResponseQuotient
open VerificationKernel.Foundations.Emergence.StochasticQIFResponseQuotient
open VerificationKernel.Foundations.Emergence.CausalEmergenceMultiscaleRDT
open AtlasWhitebox.Emergence.CausalEmergenceMultiscaleRDT
open AtlasWhitebox.Emergence.ChainOfThoughtRDTExpansion
open AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge

section FakeReasoningMirageAndAttentionCollapse

/-- Within-prompt Dobrushin scratchpad sensitivity `τ_C(ans, p) = max_{c₁, c₂} TV(ans(p, c₁), ans(p, c₂))`. -/
noncomputable def cotScratchpadDobrushin {P C A : Type*} [Fintype C] [Fintype A] [Nonempty C]
    (ans : P × C → A → ℝ) (p : P) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty fun c₁ : C =>
    Finset.univ.sup' Finset.univ_nonempty fun c₂ : C =>
      tvDist (ans (p, c₁)) (ans (p, c₂))

/-- **Parametric Post-Hoc Rationalization Mirage Obstruction
(`general_posthoc_rationalization_mirage_floor`):**
Suppose a post-hoc evaluator replaces the full CoT head `ans` with a representative-section
prompt-only model `T_fake : P → A → ℝ` that matches `ans` on a cherry-picked scratchpad `c₁`
(`ans (p, c₁) = T_fake p`), while an alternate scratchpad `c₂` at the same prompt shifts the answer
by `δ ≤ tvDist (ans (p, c₁)) (ans (p, c₂))` (`0 < δ`). Then:
1. Erasure lumpability FAILS (`¬ IsProbLumpable Prod.fst ans`);
2. The fake model `T_fake` itself suffers counterfactual TV error `≥ δ` on `(p, c₂)`;
3. **EVERY** prompt-only erased predictor `ansBar : P → A → ℝ` incurs an irreducible **`≥ δ / 2`**
   erasure TV error floor;
4. Whenever both `c₁` and `c₂` carry positive support under `q`, true CoT causal emergence is
   strictly positive (`0 < cotDeltaCP q ans`)! -/
theorem general_posthoc_rationalization_mirage_floor
    {P C A : Type*} [Fintype P] [Fintype C] [Fintype A]
    {q : P → C → ℝ} (hq : IsStochasticChannel q)
    {ans : P × C → A → ℝ} (hans : IsStochasticChannel ans)
    (hP : 1 ≤ Fintype.card P) (hA : 2 ≤ Fintype.card A)
    (T_fake : P → A → ℝ) (p : P) (c₁ c₂ : C) {δ : ℝ}
    (hsec : ∀ a : A, ans (p, c₁) a = T_fake p a)
    (hδpos : 0 < δ) (hδ : δ ≤ tvDist (ans (p, c₁)) (ans (p, c₂))) :
    ¬ IsProbLumpable (Prod.fst : P × C → P) ans ∧
    δ ≤ tvDist (ans (p, c₂)) (T_fake p) ∧
    (∀ ansBar : P → A → ℝ,
      (1 / 2 : ℝ) * δ ≤
        max (tvDist (ans (p, c₁)) (ansBar p)) (tvDist (ans (p, c₂)) (ansBar p))) ∧
    (0 < q p c₁ → 0 < q p c₂ → 0 < cotDeltaCP q ans) := by
  have hfloor := causally_faithful_cot_erasure_tv_floor ans p c₁ c₂ hδpos hδ
  exact ⟨hfloor.1, by rw [← funext hsec, tvDist_symm]; exact hδ, hfloor.2,
    fun hc1 hc2 => (cotDeltaCP_lower_bound_of_faithful_pair hq hans hP hA p c₁ c₂ hc1 hc2 hδpos hδ).2.2.2.2⟩

/-- **Explicit Post-Hoc Rationalization CE 2.0 Mirage Witness
(`posthoc_rationalization_ce2_mirage_witness`):**
Concrete XOR CoT system `P = Bool, C = Bool, A = Bool`, uniform scratchpad `q p c = 1 / 2`,
true answer head `ans_true (p, c) = δ_{xor p c}`:
1. True prompt-only marginal `cotMarginal q ans_true` is uniform `(1 / 2, 1 / 2)` on every prompt,
   giving true prompt-only **`cotPromptCP = 0`**, full **`cotFullCP = 1`**, and **`cotDeltaCP = 1`**;
2. The representative-section post-hoc model `T_fake p = δ_p` (coupled identically on scratchpad
   `c = false`: `∀ p a, ans_true (p, false) a = T_fake p a`) inflates apparent prompt-only causal
   primitives to **`rectCP T_fake = 1`** (a maximal `+1` CE 2.0 mirage!);
3. YET `ans_true` is strictly non-lumpable (`¬ IsProbLumpable Prod.fst ans_true`), `T_fake` itself
   incurs maximal counterfactual error `tvDist (ans_true (p, true)) (T_fake p) = 1` on EVERY prompt,
   and EVERY prompt-only erased predictor suffers an irreducible **`≥ 1 / 2` TV error floor** on
   EVERY prompt! -/
theorem posthoc_rationalization_ce2_mirage_witness :
    let q : Bool → Bool → ℝ := fun _ _ => (1 : ℝ) / 2
    let ansTrue : Bool × Bool → Bool → ℝ := fun pc a => if a = xor pc.1 pc.2 then 1 else 0
    let T_fake : Bool → Bool → ℝ := fun p a => if a = p then 1 else 0
    IsStochasticChannel q ∧
    IsStochasticChannel ansTrue ∧
    IsStochasticChannel T_fake ∧
    (∀ p a, ansTrue (p, false) a = T_fake p a) ∧
    cotPromptCP q ansTrue = 0 ∧
    cotFullCP q ansTrue = 1 ∧
    cotDeltaCP q ansTrue = 1 ∧
    rectCP T_fake = 1 ∧
    rectCP T_fake - cotPromptCP q ansTrue = 1 ∧
    ¬ IsProbLumpable (Prod.fst : Bool × Bool → Bool) ansTrue ∧
    (∀ p : Bool, tvDist (ansTrue (p, true)) (T_fake p) = 1) ∧
    (∀ p : Bool, ∀ ansBar : Bool → Bool → ℝ,
      (1 : ℝ) / 2 ≤ max (tvDist (ansTrue (p, false)) (ansBar p))
        (tvDist (ansTrue (p, true)) (ansBar p))) := by
  intro q ansTrue T_fake
  have hq : IsStochasticChannel q := fun _ => ⟨fun _ => by norm_num [q], by simp [q]⟩
  have hA_stoch : IsStochasticChannel ansTrue := fun ⟨p, c⟩ =>
    ⟨fun a => by dsimp only [ansTrue]; split_ifs <;> norm_num, by cases p <;> cases c <;> simp [ansTrue]⟩
  have hTf : IsStochasticChannel T_fake := fun p =>
    ⟨fun a => by cases p <;> cases a <;> norm_num [T_fake], by cases p <;> simp [T_fake]⟩
  have hsec : ∀ p a, ansTrue (p, false) a = T_fake p a := fun p a => by cases p <;> cases a <;> simp [ansTrue, T_fake]
  have hmarg_const : cotMarginal q ansTrue = fun _ _ : Bool => (1 : ℝ) / 2 := by
    funext p a; unfold cotMarginal; cases p <;> cases a <;> (simp [q, ansTrue]; try norm_num)
  have hprompt0 : cotPromptCP q ansTrue = 0 := by
    unfold cotPromptCP; rw [hmarg_const]
    exact causalPrimitives_eq_zero_of_const_rows (fun _ : Bool => (1 : ℝ) / 2) (by simp)
  have hdeg0 : rectDeg (cotMarginal q ansTrue) = 0 := by
    rw [hmarg_const]
    have hme : rectMeanEffect (fun _ _ : Bool => (1 : ℝ) / 2) = fun _ : Bool => (1 : ℝ) / (Fintype.card Bool : ℝ) := by
      funext a; unfold rectMeanEffect; rw [Fintype.sum_bool, Fintype.card_bool]; norm_num
    unfold rectDeg
    rw [hme, shannonEnt_uniform (by simp), Fintype.card_bool, show ((2 : ℕ) : ℝ) = 2 by norm_num,
      div_self (Real.log_pos (by norm_num : (1 : ℝ) < 2)).ne', sub_self]
  have hcond0 : cotFullCondEnt q ansTrue = 0 := by
    unfold cotFullCondEnt
    rw [Finset.sum_eq_zero fun p _ => Finset.sum_eq_zero fun c _ => by
      rw [show shannonEnt (ansTrue (p, c)) = 0 by simpa [ansTrue] using shannonEnt_dirac (xor p c), mul_zero], mul_zero]
  have hfull1 : cotFullCP q ansTrue = 1 := by
    unfold cotFullCP cotFullDet; rw [hcond0, hdeg0, zero_div, sub_zero, sub_zero]
  have hdelta1 : cotDeltaCP q ansTrue = 1 := by unfold cotDeltaCP; linarith
  have hfake1 : rectCP T_fake = 1 := (causalPrimitives_eq_one_of_perm (Equiv.refl Bool) (by simp)).2.2
  have htv_pair : ∀ p : Bool, tvDist (ansTrue (p, false)) (ansTrue (p, true)) = 1 := fun p => by
    unfold tvDist; cases p <;> (rw [Fintype.sum_bool]; simp [ansTrue]; norm_num)
  exact ⟨hq, hA_stoch, hTf, hsec, hprompt0, hfull1, hdelta1, hfake1, by linarith,
    (causally_faithful_cot_erasure_tv_floor ansTrue false false true zero_lt_one (le_of_eq (htv_pair false).symm)).1,
    fun p => by rw [← funext (hsec p), tvDist_symm]; exact htv_pair p,
    fun p ansBar => by simpa using (causally_faithful_cot_erasure_tv_floor ansTrue p false true zero_lt_one (le_of_eq (htv_pair p).symm)).2 ansBar⟩

/-- Every scratchpad row `ans (p, c)` lies within `cotScratchpadDobrushin ans p` TV distance of
the prompt-only marginal `cotMarginal q ans p`. -/
theorem tvDist_cotRow_marginal_le_scratchpadDobrushin
    {P C A : Type*} [Fintype C] [Fintype A] [Nonempty C]
    {q : P → C → ℝ} (hq : IsStochasticChannel q)
    (ans : P × C → A → ℝ) (p : P) (c : C) :
    tvDist (ans (p, c)) (cotMarginal q ans p) ≤ cotScratchpadDobrushin ans p := by
  have hpt : ∀ a : A, |ans (p, c) a - cotMarginal q ans p a| ≤
      ∑ c' : C, q p c' * |ans (p, c) a - ans (p, c') a| := fun a => by
    have hdiff : ans (p, c) a - cotMarginal q ans p a = ∑ c' : C, q p c' * (ans (p, c) a - ans (p, c') a) := by
      unfold cotMarginal
      rw [Finset.sum_congr rfl (fun c' _ => mul_sub _ _ _), Finset.sum_sub_distrib, ← Finset.sum_mul, (hq p).2, one_mul]
    rw [hdiff]
    calc |∑ c' : C, q p c' * (ans (p, c) a - ans (p, c') a)|
        ≤ ∑ c' : C, |q p c' * (ans (p, c) a - ans (p, c') a)| := Finset.abs_sum_le_sum_abs _ _
      _ = ∑ c' : C, q p c' * |ans (p, c) a - ans (p, c') a| :=
          Finset.sum_congr rfl fun c' _ => by rw [abs_mul, abs_of_nonneg ((hq p).1 c')]
  have hle_sup : ∀ c' : C, tvDist (ans (p, c)) (ans (p, c')) ≤ cotScratchpadDobrushin ans p := fun c' =>
    le_trans (Finset.le_sup' (fun c₂ : C => tvDist (ans (p, c)) (ans (p, c₂))) (Finset.mem_univ c'))
      (Finset.le_sup' (fun c₁ : C => Finset.univ.sup' Finset.univ_nonempty fun c₂ : C => tvDist (ans (p, c₁)) (ans (p, c₂)))
        (Finset.mem_univ c))
  unfold tvDist
  calc (1 / 2 : ℝ) * ∑ a : A, |ans (p, c) a - cotMarginal q ans p a|
      ≤ (1 / 2 : ℝ) * ∑ a : A, ∑ c' : C, q p c' * |ans (p, c) a - ans (p, c') a| :=
        mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun a _ => hpt a) (by norm_num)
    _ = ∑ c' : C, q p c' * tvDist (ans (p, c)) (ans (p, c')) := by
        rw [Finset.sum_comm, Finset.mul_sum]; unfold tvDist
        exact Finset.sum_congr rfl fun c' _ => by rw [← Finset.mul_sum]; ring
    _ ≤ ∑ c' : C, q p c' * cotScratchpadDobrushin ans p :=
        Finset.sum_le_sum fun c' _ => mul_le_mul_of_nonneg_left (hle_sup c') ((hq p).1 c')
    _ = cotScratchpadDobrushin ans p := by rw [← Finset.sum_mul, (hq p).2, one_mul]

/-- **Within-Prompt Dobrushin Ceiling on CoT Causal Emergence
(`cotDeltaCP_le_scratchpad_dobrushin_ceiling`):**
For EVERY stochastic CoT system `(q, ans)` (`1 ≤ |P|`, `2 ≤ |A|`, `[Nonempty C]`):
`cotDeltaCP q ans ≤ (4 √(2 |A|) / log |A|) · (1 / |P|) ∑_p √(cotScratchpadDobrushin ans p)`. -/
theorem cotDeltaCP_le_scratchpad_dobrushin_ceiling
    {P C A : Type*} [Fintype P] [Fintype C] [Fintype A] [Nonempty C]
    {q : P → C → ℝ} (hq : IsStochasticChannel q)
    {ans : P × C → A → ℝ} (hans : IsStochasticChannel ans)
    (hP : 1 ≤ Fintype.card P) (hA : 2 ≤ Fintype.card A) :
    cotDeltaCP q ans ≤
      (4 * Real.sqrt (2 * (Fintype.card A : ℝ)) / Real.log (Fintype.card A : ℝ)) *
        ((1 / (Fintype.card P : ℝ)) * ∑ p : P, Real.sqrt (cotScratchpadDobrushin ans p)) := by
  have hP_pos : (0 : ℝ) < (Fintype.card P : ℝ) := by exact_mod_cast hP
  have hlogA : 0 < Real.log (Fintype.card A : ℝ) :=
    Real.log_pos (by exact_mod_cast (show 1 < Fintype.card A by omega))
  have hmarg := cotMarginal_isStochasticChannel hq hans
  have hmi_p : ∀ p : P, cotCondMI q ans p ≤
      4 * Real.sqrt (2 * (Fintype.card A : ℝ)) * Real.sqrt (cotScratchpadDobrushin ans p) := fun p => by
    rw [← cotCondMI_eq_ent_gap hq hans p]
    have hrow : ∀ c : C, shannonEnt (cotMarginal q ans p) - shannonEnt (ans (p, c)) ≤
        4 * Real.sqrt (2 * (Fintype.card A : ℝ)) * Real.sqrt (cotScratchpadDobrushin ans p) := fun c => by
      have hcont := shannonEnt_continuity_tv (hmarg p) (hans (p, c))
      have htv : tvDist (cotMarginal q ans p) (ans (p, c)) ≤ cotScratchpadDobrushin ans p := by
        rw [tvDist_symm]; exact tvDist_cotRow_marginal_le_scratchpadDobrushin hq ans p c
      have hmul := mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt htv)
        (by positivity : (0 : ℝ) ≤ 4 * Real.sqrt (2 * (Fintype.card A : ℝ)))
      linarith [le_abs_self (shannonEnt (cotMarginal q ans p) - shannonEnt (ans (p, c)))]
    have hrew : shannonEnt (cotMarginal q ans p) - ∑ c : C, q p c * shannonEnt (ans (p, c)) =
        ∑ c : C, q p c * (shannonEnt (cotMarginal q ans p) - shannonEnt (ans (p, c))) := by
      rw [Finset.sum_congr rfl (fun c _ => mul_sub _ _ _), Finset.sum_sub_distrib, ← Finset.sum_mul, (hq p).2, one_mul]
    rw [hrew]
    calc ∑ c : C, q p c * (shannonEnt (cotMarginal q ans p) - shannonEnt (ans (p, c)))
        ≤ ∑ c : C, q p c * (4 * Real.sqrt (2 * (Fintype.card A : ℝ)) * Real.sqrt (cotScratchpadDobrushin ans p)) :=
          Finset.sum_le_sum fun c _ => mul_le_mul_of_nonneg_left (hrow c) ((hq p).1 c)
      _ = 4 * Real.sqrt (2 * (Fintype.card A : ℝ)) * Real.sqrt (cotScratchpadDobrushin ans p) := by
          rw [← Finset.sum_mul, (hq p).2, one_mul]
  rw [cotDeltaCP_eq_avg_cotCondMI_div_log hq hans]
  have hsum : (1 / (Fintype.card P : ℝ)) * ∑ p : P, cotCondMI q ans p ≤
      (4 * Real.sqrt (2 * (Fintype.card A : ℝ))) *
        ((1 / (Fintype.card P : ℝ)) * ∑ p : P, Real.sqrt (cotScratchpadDobrushin ans p)) :=
    calc (1 / (Fintype.card P : ℝ)) * ∑ p : P, cotCondMI q ans p
        ≤ (1 / (Fintype.card P : ℝ)) * ∑ p : P, (4 * Real.sqrt (2 * (Fintype.card A : ℝ)) *
            Real.sqrt (cotScratchpadDobrushin ans p)) :=
          mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun p _ => hmi_p p) (by positivity)
      _ = _ := by rw [← Finset.mul_sum]; ring
  simpa only [div_mul_eq_mul_div] using div_le_div_of_nonneg_right hsum hlogA.le

/-- **Attention-Routed CoT Dobrushin–Hodge Ceiling (`cotDeltaCP_attention_hodge_ceiling`):**
Suppose at each prompt `p : P`, the CoT answer head `ans (p, c)` is routed through a temperature-`β`
softmax CoT attention kernel `rowSoftmaxTemp β (L p) : C → C → ℝ` followed by ANY downstream
stochastic readout `V p : C → A → ℝ`:
`ans (p, c) = channelComp (rowSoftmaxTemp β (L p)) (V p) c`.
Then:
`cotDeltaCP q ans ≤ (4 √(2 |A|) / log |A|) · (1 / |P|) ∑_p √(tanh(β Ω(L p) / 4))`! -/
theorem cotDeltaCP_attention_hodge_ceiling
    {P C A : Type*} [Fintype P] [Fintype C] [Fintype A] [Nonempty C]
    {q : P → C → ℝ} (hq : IsStochasticChannel q)
    {β : ℝ} (hβ : 0 ≤ β)
    (L : P → C → C → ℝ) {V : P → C → A → ℝ} (hV : ∀ p : P, IsStochasticChannel (V p))
    (hP : 1 ≤ Fintype.card P) (hA : 2 ≤ Fintype.card A) :
    let ans : P × C → A → ℝ := fun pc => channelComp (rowSoftmaxTemp β (L pc.1)) (V pc.1) pc.2
    IsStochasticChannel ans ∧
    cotDeltaCP q ans ≤
      (4 * Real.sqrt (2 * (Fintype.card A : ℝ)) / Real.log (Fintype.card A : ℝ)) *
        ((1 / (Fintype.card P : ℝ)) *
          ∑ p : P, Real.sqrt (Real.tanh (β * DobrushinHodgeRankCollapse.hodgeOscillation (L p) / 4))) := by
  intro ans
  have hP_pos : (0 : ℝ) < (Fintype.card P : ℝ) := by exact_mod_cast hP
  have hlogA : 0 < Real.log (Fintype.card A : ℝ) :=
    Real.log_pos (by exact_mod_cast (show 1 < Fintype.card A by omega))
  have hA_stoch : ∀ p : P, IsStochasticChannel (rowSoftmaxTemp β (L p)) := fun p c =>
    ⟨fun c' => (AttentionIntrinsicGauge.rowSoftmax_pos (fun i k => β * L p i k) c c').le,
     AttentionIntrinsicGauge.rowSoftmax_sum_one (fun i k => β * L p i k) c⟩
  have hans : IsStochasticChannel ans := fun ⟨p, c⟩ =>
    ⟨fun a => Finset.sum_nonneg fun c' _ => mul_nonneg ((hA_stoch p c).1 c') ((hV p c').1 a),
     by unfold ans channelComp; rw [Finset.sum_comm]
        rw [Finset.sum_congr rfl fun c' _ => by rw [← Finset.mul_sum, (hV p c').2, mul_one], (hA_stoch p c).2]⟩
  have hdob_le : ∀ p : P, cotScratchpadDobrushin ans p ≤
      Real.tanh (β * DobrushinHodgeRankCollapse.hodgeOscillation (L p) / 4) := fun p =>
    le_trans
      (Finset.sup'_le _ _ fun c₁ _ => Finset.sup'_le _ _ fun c₂ _ =>
        le_trans
          (StochasticQIFResponseQuotient.tvDist_channelComp_le
            (rowSoftmaxTemp β (L p)) (fun _ => rowSoftmaxTemp β (L p) c₂) (hV p) c₁)
          (DobrushinHodgeRankCollapse.tvDist_le_dobrushinCoeff (rowSoftmaxTemp β (L p)) c₁ c₂))
      (DobrushinHodgeRankCollapse.dobrushin_rowSoftmaxTemp_le_tanh_hodge β hβ (L p)).1
  refine ⟨hans, le_trans (cotDeltaCP_le_scratchpad_dobrushin_ceiling hq hans hP hA) ?_⟩
  exact mul_le_mul_of_nonneg_left
    (mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun p _ => Real.sqrt_le_sqrt (hdob_le p)) (by positivity))
    (by positivity)

/-- **Zero-Hodge Attention Collapse Forces Epiphenomenal CoT
(`cotDeltaCP_attention_zero_of_hodge_zero`):**
Whenever every prompt's CoT attention logit matrix has zero 4-cycle Hodge oscillation
(`∀ p, hodgeOscillation (L p) = 0`), attention rank collapse annihilates CoT causal emergence
(`cotDeltaCP q ans = 0`), forces `IsEpiphenomenalCoT q ans` for EVERY `q`, AND forces global
scratchpad erasure lumpability `IsProbLumpable Prod.fst ans` (`CMD = 0`)! -/
theorem cotDeltaCP_attention_zero_of_hodge_zero
    {P C A : Type*} [Fintype P] [Fintype C] [Fintype A] [DecidableEq C] [Nonempty C]
    {β : ℝ} (hβ : 0 ≤ β)
    (L : P → C → C → ℝ) {V : P → C → A → ℝ} (hV : ∀ p : P, IsStochasticChannel (V p))
    (hP : 1 ≤ Fintype.card P) (hA : 2 ≤ Fintype.card A)
    (hΩ : ∀ p : P, DobrushinHodgeRankCollapse.hodgeOscillation (L p) = 0) :
    let ans : P × C → A → ℝ := fun pc => channelComp (rowSoftmaxTemp β (L pc.1)) (V pc.1) pc.2
    (∀ q : P → C → ℝ, IsStochasticChannel q →
      cotDeltaCP q ans = 0 ∧ IsEpiphenomenalCoT q ans) ∧
    IsProbLumpable (Prod.fst : P × C → P) ans := by
  intro ans
  have hall : ∀ q : P → C → ℝ, IsStochasticChannel q →
      cotDeltaCP q ans = 0 ∧ IsEpiphenomenalCoT q ans := fun q hq => by
    have hceil := cotDeltaCP_attention_hodge_ceiling hq hβ L hV hP hA
    have hsum0 : ∑ p : P, Real.sqrt (Real.tanh (β * DobrushinHodgeRankCollapse.hodgeOscillation (L p) / 4)) = 0 :=
      Finset.sum_eq_zero fun p _ => by rw [hΩ p, mul_zero, zero_div, Real.tanh_zero, Real.sqrt_zero]
    have hc := hceil.2; rw [hsum0, mul_zero, mul_zero] at hc
    have heq0 : cotDeltaCP q ans = 0 := le_antisymm hc (cotDeltaCP_mem_Icc hq hceil.1 hP hA).1.1
    exact ⟨heq0, (epiphenomenal_iff_cotDeltaCP_zero hq hceil.1 hP hA).1.mpr heq0⟩
  exact ⟨hall, (globally_epiphenomenal_iff_erasure_lumpable ans).1.mpr fun q hq => (hall q hq).2⟩

/-- **Joint CoT Self-Attention & Readout Dobrushin–Hodge Collapse Bridge
(`cot_self_attention_and_readout_hodge_collapse`):**
Directly wires `CausalEmergenceMultiscaleRDT.causalPrimitives_softmax_hodge_ceiling` on EVERY
prompt's square CoT self-attention matrix `rowSoftmaxTemp β (L p)` together with
`cotDeltaCP_attention_hodge_ceiling` on the attention-routed CoT answer head `ans`:
vanishing 4-cycle Hodge oscillation `Ω(L p) → 0` (or `β → 0`) simultaneously crushes BOTH internal
CoT self-attention `CP(rowSoftmaxTemp β (L p))` AND end-to-end CoT emergence `cotDeltaCP q ans`! -/
theorem cot_self_attention_and_readout_hodge_collapse
    {P C A : Type*} [Fintype P] [Fintype C] [Fintype A] [Nonempty C]
    {q : P → C → ℝ} (hq : IsStochasticChannel q)
    {β : ℝ} (hβ : 0 ≤ β)
    (L : P → C → C → ℝ) {V : P → C → A → ℝ} (hV : ∀ p : P, IsStochasticChannel (V p))
    (hP : 1 ≤ Fintype.card P) (hC : 2 ≤ Fintype.card C) (hA : 2 ≤ Fintype.card A) :
    let ans : P × C → A → ℝ := fun pc => channelComp (rowSoftmaxTemp β (L pc.1)) (V pc.1) pc.2
    (∀ p : P,
      causalPrimitives (rowSoftmaxTemp β (L p)) ≤
        (4 * Real.sqrt (2 * (Fintype.card C : ℝ)) / Real.log (Fintype.card C : ℝ)) *
          Real.sqrt (Real.tanh (β * DobrushinHodgeRankCollapse.hodgeOscillation (L p) / 4))) ∧
    cotDeltaCP q ans ≤
      (4 * Real.sqrt (2 * (Fintype.card A : ℝ)) / Real.log (Fintype.card A : ℝ)) *
        ((1 / (Fintype.card P : ℝ)) *
          ∑ p : P, Real.sqrt (Real.tanh (β * DobrushinHodgeRankCollapse.hodgeOscillation (L p) / 4))) :=
  ⟨fun p => causalPrimitives_softmax_hodge_ceiling hβ (L p) hC,
   (cotDeltaCP_attention_hodge_ceiling hq hβ L hV hP hA).2⟩

end FakeReasoningMirageAndAttentionCollapse

end AtlasWhitebox.Emergence.MultiscaleCausalEmergenceOfCoT
