import Mathlib
import AtlasWhitebox.Emergence.AutoregressiveResponseRDT
import AtlasWhitebox.Emergence.StochasticQIFResponseQuotient

/-!
# Chain-of-Thought RDT Expansion: Causal Faithfulness vs. Epiphenomenal Rationalization Dichotomy

Stochastic CoT marginal channel (`cotMarginal`), epiphenomenal CoT predicate (`IsEpiphenomenalCoT`),
conditional scratchpad-to-answer mutual information (`cotCondMI`), exact equivalence with
erasure dynamical lumpability (`IsProbLumpable Prod.fst ans`), zero erasure TV / QIF / MI gain
under epiphenomenality, irreducible `≥ δ/2` erasure TV floor under causal faithfulness, and
the sharp 2-scratchpad separation witness.
-/

set_option autoImplicit false

namespace AtlasWhitebox.Emergence.ChainOfThoughtRDTExpansion

open scoped BigOperators
open Finset
open VerificationKernel.Foundations.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.Emergence.AutoregressiveResponseRDT
open VerificationKernel.Foundations.Emergence.StochasticQIFResponseQuotient
open AtlasWhitebox.Emergence.StochasticQIFResponseQuotient

section CoTCausalFaithfulnessDichotomy

/-- Marginalized CoT answer channel `P(a | p) = ∑_c q(p, c) * ans(p, c, a)`. -/
def cotMarginal {P C A : Type*} [Fintype C]
    (q : P → C → ℝ) (ans : P × C → A → ℝ) (p : P) (a : A) : ℝ :=
  ∑ c : C, q p c * ans (p, c) a

/-- Epiphenomenal CoT predicate: on the support of scratchpad generator `q`, every CoT chain `c`
yields the exact same answer distribution as the prompt-only marginal `cotMarginal q ans p`. -/
def IsEpiphenomenalCoT {P C A : Type*} [Fintype C]
    (q : P → C → ℝ) (ans : P × C → A → ℝ) : Prop :=
  ∀ (p : P) (c : C), 0 < q p c → ∀ a : A, ans (p, c) a = cotMarginal q ans p a

/-- Conditional scratchpad-to-answer mutual information `I(C; A | P = p)` (the exact CE 2.0 /
information-theoretic causal gain contributed by the scratchpad at prompt `p`). -/
noncomputable def cotCondMI {P C A : Type*} [Fintype C] [Fintype A]
    (q : P → C → ℝ) (ans : P × C → A → ℝ) (p : P) : ℝ :=
  ∑ c : C, q p c * ∑ a : A, ans (p, c) a * Real.log (ans (p, c) a / cotMarginal q ans p a)

/-- The marginalized CoT answer distribution `cotMarginal q ans` is a valid stochastic channel. -/
theorem cotMarginal_isStochasticChannel {P C A : Type*} [Fintype C] [Fintype A]
    {q : P → C → ℝ} {ans : P × C → A → ℝ}
    (hq : IsStochasticChannel q) (hans : IsStochasticChannel ans) :
    IsStochasticChannel (cotMarginal q ans) := fun p =>
  ⟨fun a => Finset.sum_nonneg fun c _ => mul_nonneg ((hq p).1 c) ((hans (p, c)).1 a), by
    unfold cotMarginal
    rw [Finset.sum_comm, Finset.sum_congr rfl fun c _ => by rw [← Finset.mul_sum, (hans (p, c)).2, mul_one],
      (hq p).2]⟩

/-- **Support-Level Epiphenomenality iff Support Erasure Lumpability:**
For any valid scratchpad generator `q`, `IsEpiphenomenalCoT q ans` holds **if and only if** `ans`
is constant across all scratchpads in `supp(q p)`! -/
theorem epiphenomenal_iff_support_lumpable {P C A : Type*} [Fintype C]
    {q : P → C → ℝ} (hq : IsStochasticChannel q) (ans : P × C → A → ℝ) :
    IsEpiphenomenalCoT q ans ↔
      ∀ (p : P) (c₁ c₂ : C), 0 < q p c₁ → 0 < q p c₂ → ∀ a : A, ans (p, c₁) a = ans (p, c₂) a := by
  refine ⟨fun hepi p c₁ c₂ h1 h2 a => by rw [hepi p c₁ h1 a, hepi p c₂ h2 a], fun hconst p c₀ hc₀ a => ?_⟩
  unfold cotMarginal
  have hterm : ∀ c : C, q p c * ans (p, c) a = q p c * ans (p, c₀) a := fun c =>
    (lt_or_eq_of_le ((hq p).1 c)).elim
      (fun hpos => by rw [hconst p c c₀ hpos hc₀ a])
      (fun hzero => by rw [← hzero, zero_mul, zero_mul])
  rw [Finset.sum_congr rfl (fun c _ => hterm c), ← Finset.sum_mul, (hq p).2, one_mul]

/-- **Global Epiphenomenality iff Erasure Dynamical Lumpability (`AutoregressiveResponseRDT` Bridge):**
The answer head `ans : P × C → A → ℝ` is dynamically lumpable under scratchpad erasure
`Prod.fst : P × C → P` **if and only if** it is epiphenomenal for EVERY scratchpad generator `q`,
**if and only if** `ans` factors losslessly through the prompt alone (`ans (p, c) = ansBar p`)! -/
theorem globally_epiphenomenal_iff_erasure_lumpable {P C A : Type*} [Fintype C] [DecidableEq C]
    (ans : P × C → A → ℝ) :
    (IsProbLumpable (Prod.fst : P × C → P) ans ↔
      ∀ q : P → C → ℝ, IsStochasticChannel q → IsEpiphenomenalCoT q ans) ∧
    (IsProbLumpable (Prod.fst : P × C → P) ans ↔
      ∃ ansBar : P → A → ℝ, ∀ (p : P) (c : C) (a : A), ans (p, c) a = ansBar p a) := by
  refine ⟨⟨fun hlump q hq => (epiphenomenal_iff_support_lumpable hq ans).mpr fun p c₁ c₂ _ _ a =>
      hlump (p, c₁) (p, c₂) rfl a, fun hall s₁ s₂ hfst a => ?_⟩, ?_⟩
  · rcases s₁ with ⟨p, c₁⟩; rcases s₂ with ⟨p₂, c₂⟩; dsimp only at hfst; subst hfst
    by_cases hceq : c₁ = c₂
    · subst hceq; rfl
    · let q : P → C → ℝ := fun _ c =>
        if c = c₁ then (1 / 2 : ℝ) else if c = c₂ then (1 / 2 : ℝ) else 0
      have hq : IsStochasticChannel q := fun _ =>
        ⟨fun c => by dsimp only [q]; split_ifs <;> norm_num, by
          dsimp only [q]
          rw [← Finset.sum_subset (Finset.subset_univ ({c₁, c₂} : Finset C)) fun c _ hc => by
            simp only [Finset.mem_insert, Finset.mem_singleton, not_or] at hc
            simp [hc.1, hc.2], Finset.sum_pair hceq]
          simp [Ne.symm hceq]; norm_num⟩
      exact (epiphenomenal_iff_support_lumpable hq ans).mp (hall q hq) p c₁ c₂
        (by simp [q]) (by simp [q, Ne.symm hceq]) a
  · rw [lumpable_iff_continuation_factors]
    exact ⟨fun ⟨ansBar, hfac⟩ => ⟨ansBar, fun p c a => hfac (p, c) a⟩,
      fun ⟨ansBar, hfac⟩ => ⟨ansBar, fun pc a => hfac pc.1 pc.2 a⟩⟩

/-- **Zero Erasure TV Loss & Zero QIF Gain for Epiphenomenal CoT (`StochasticQIFResponseQuotient`
Bridge):**
Whenever `ans` is dynamically lumpable under scratchpad erasure (`IsProbLumpable Prod.fst ans`):
1. For EVERY valid scratchpad generator `q`, every prompt `p`, and every scratchpad `c`, the
   erasure TV distance `tvDist (ans (p, c)) (cotMarginal q ans p) = 0` identically;
2. For EVERY prior `μ` on `P × C` and EVERY adversary gain matrix `g : W → (P × C) → ℝ`, the
   erased channel `pc ↦ cotMarginal q ans pc.1` has the **EXACT SAME posterior $g$-vulnerability**
   as the full CoT channel `ans` (`ΔV_g = 0`)! -/
theorem epiphenomenal_zero_erasure_tv_and_qif_gain
    {P C A W : Type*} [Fintype P] [Fintype C] [Fintype A] [Fintype W] [Nonempty W]
    {q : P → C → ℝ} (hq : IsStochasticChannel q)
    {ans : P × C → A → ℝ} (hlump : IsProbLumpable (Prod.fst : P × C → P) ans) :
    (∀ p c, tvDist (ans (p, c)) (cotMarginal q ans p) = 0) ∧
    (∀ (μ : P × C → ℝ) (g : W → (P × C) → ℝ),
      postGVuln μ ans g = postGVuln μ (fun pc => cotMarginal q ans pc.1) g) := by
  have heq_all : ∀ p c a, ans (p, c) a = cotMarginal q ans p a := fun p c a => by
    unfold cotMarginal
    rw [Finset.sum_congr rfl (fun c' _ => by rw [hlump (p, c') (p, c) rfl a]),
      ← Finset.sum_mul, (hq p).2, one_mul]
  refine ⟨fun p c => by rw [show ans (p, c) = cotMarginal q ans p from funext (heq_all p c), tvDist_self],
    fun μ g => Finset.sum_congr rfl fun a _ => congrArg _ (funext fun w =>
      Finset.sum_congr rfl fun pc _ => by rw [heq_all pc.1 pc.2 a])⟩

/-- **Zero Conditional Mutual Information / Zero CE 2.0 CoT Gain Under Epiphenomenality:**
Whenever `IsEpiphenomenalCoT q ans` holds, the conditional scratchpad-to-answer mutual information
`cotCondMI q ans p = 0` identically for EVERY prompt `p`! -/
theorem epiphenomenal_zero_cond_mi {P C A : Type*} [Fintype C] [Fintype A]
    {q : P → C → ℝ} (hq : IsStochasticChannel q)
    {ans : P × C → A → ℝ} (hepi : IsEpiphenomenalCoT q ans) (p : P) :
    cotCondMI q ans p = 0 := by
  unfold cotCondMI
  refine Finset.sum_eq_zero fun c _ => ?_
  rcases lt_or_eq_of_le ((hq p).1 c) with hpos | hzero
  · rw [Finset.sum_eq_zero fun a _ => by
      rw [hepi p c hpos a]
      by_cases h0 : cotMarginal q ans p a = 0
      · rw [h0, zero_mul]
      · rw [div_self h0, Real.log_one, mul_zero], mul_zero]
  · rw [← hzero, zero_mul]

/-- **Irreversible Erasure TV Floor for Causally Faithful CoT (`AutoregressiveResponseRDT` Bridge):**
Whenever a CoT answer head `ans` is **causally faithful** at prompt `p` — admitting two scratchpads
`c₁, c₂` whose answer distributions differ by TV distance `≥ δ > 0`:
1. Erasure dynamical lumpability FAILS (`¬ IsProbLumpable Prod.fst ans`);
2. **EVERY** prompt-only erased predictor `ansBar : P → A → ℝ` (including `cotMarginal q ans`!)
   incurs an irreducible worst-case TV error floor **`≥ δ / 2 > 0`**! -/
theorem causally_faithful_cot_erasure_tv_floor {P C A : Type*} [Fintype A]
    (ans : P × C → A → ℝ) (p : P) (c₁ c₂ : C) {δ : ℝ}
    (hδpos : 0 < δ) (hδ : δ ≤ tvDist (ans (p, c₁)) (ans (p, c₂))) :
    ¬ IsProbLumpable (Prod.fst : P × C → P) ans ∧
    ∀ ansBar : P → A → ℝ,
      (1 / 2 : ℝ) * δ ≤ max (tvDist (ans (p, c₁)) (ansBar p)) (tvDist (ans (p, c₂)) (ansBar p)) :=
  ⟨fun hlump => by
    rw [show ans (p, c₁) = ans (p, c₂) from funext fun a => hlump (p, c₁) (p, c₂) rfl a,
      tvDist_self] at hδ; linarith,
   fun ansBar => by
    linarith [non_lumpable_forces_positive_tv_loss (Prod.fst : P × C → P) ans ansBar
      (s₁ := (p, c₁)) (s₂ := (p, c₂)) rfl]⟩

/-- **Sharp Faithful vs. Epiphenomenal CoT Separation Witness:**
On a single prompt `P = Unit`, 1-bit scratchpad `C = Bool`, and 1-bit answer `A = Bool` under a
uniform scratchpad prior `q () c = 1 / 2`:
1. **Causally Faithful CoT (`ans_faith ((), c) a = 1_{a = c}`):** has scratchpad intervention TV
   `1`, forces worst-case erasure TV error `≥ 1 / 2` against EVERY prompt-only predictor, AND
   achieves Bayes vulnerability `1` vs. erased marginal `1 / 2` (strict `+1 / 2` QIF gain!);
2. **Epiphenomenal CoT (`ans_epi ((), c) a = 1 / 2`):** has the **EXACT SAME prompt-only marginal
   answer distribution** (`1 / 2, 1 / 2`), is dynamically lumpable under erasure (`0` TV error, `0`
   conditional MI), and achieves `0` QIF gain (`1 / 2 = 1 / 2`)! -/
theorem causally_faithful_vs_epiphenomenal_witness :
    let q : Unit → Bool → ℝ := fun _ _ => 1 / 2
    let ansFaith : Unit × Bool → Bool → ℝ := fun pc a => if pc.2 = a then 1 else 0
    let ansEpi : Unit × Bool → Bool → ℝ := fun _ _ => 1 / 2
    let μ : Unit × Bool → ℝ := fun _ => 1 / 2
    IsStochasticChannel q ∧
    IsStochasticChannel ansFaith ∧
    IsStochasticChannel ansEpi ∧
    (∀ a : Bool, cotMarginal q ansFaith () a = cotMarginal q ansEpi () a) ∧
    (¬ IsProbLumpable (Prod.fst : Unit × Bool → Unit) ansFaith ∧
      ∀ ansBar : Unit → Bool → ℝ,
        (1 / 2 : ℝ) ≤ max (tvDist (ansFaith ((), false)) (ansBar ()))
          (tvDist (ansFaith ((), true)) (ansBar ()))) ∧
    (postGVuln μ ansFaith bayesGain = 1 ∧
      postGVuln μ (fun pc => cotMarginal q ansFaith pc.1) bayesGain = 1 / 2) ∧
    (IsProbLumpable (Prod.fst : Unit × Bool → Unit) ansEpi ∧
      cotCondMI q ansEpi () = 0 ∧
      postGVuln μ ansEpi bayesGain = postGVuln μ (fun pc => cotMarginal q ansEpi pc.1) bayesGain) := by
  intro q ansFaith ansEpi μ
  have hq : IsStochasticChannel q := fun _ => ⟨fun _ => by norm_num [q], by simp [q]⟩
  have hF : IsStochasticChannel ansFaith := fun ⟨_, c⟩ =>
    ⟨fun a => by dsimp only [ansFaith]; split_ifs <;> norm_num, by cases c <;> simp [ansFaith]⟩
  have hE : IsStochasticChannel ansEpi := fun _ => ⟨fun _ => by norm_num [ansEpi], by simp [ansEpi]⟩
  have hmargF : ∀ a : Bool, cotMarginal q ansFaith () a = 1 / 2 := fun a => by
    cases a <;> simp [cotMarginal, q, ansFaith]
  have hmargE : ∀ a : Bool, cotMarginal q ansEpi () a = 1 / 2 := fun _ => by simp [cotMarginal, q, ansEpi]
  have htv : tvDist (ansFaith ((), false)) (ansFaith ((), true)) = 1 := by
    unfold tvDist; simp [ansFaith]; norm_num
  have hfaith_floor := causally_faithful_cot_erasure_tv_floor ansFaith () false true
    zero_lt_one (le_of_eq htv.symm)
  have hlumpE : IsProbLumpable (Prod.fst : Unit × Bool → Unit) ansEpi := fun _ _ _ _ => rfl
  have hepiE : IsEpiphenomenalCoT q ansEpi :=
    (globally_epiphenomenal_iff_erasure_lumpable ansEpi).1.mp hlumpE q hq
  have hqifF : postGVuln μ ansFaith bayesGain = 1 := by
    unfold postGVuln; rw [Fintype.sum_bool]
    have hsup : ∀ a : Bool, (Finset.univ : Finset (Unit × Bool)).sup' Finset.univ_nonempty
        (fun w => ∑ x : Unit × Bool, μ x * ansFaith x a * bayesGain w x) = 1 / 2 := fun a => by
      refine le_antisymm (Finset.sup'_le _ _ fun ⟨⟨⟩, b⟩ _ => ?_) (le_trans ?_ (Finset.le_sup'
        (fun w => ∑ x : Unit × Bool, μ x * ansFaith x a * bayesGain w x) (Finset.mem_univ ((), a))))
      · rw [Fintype.sum_prod_type, Fintype.sum_unique, Fintype.sum_bool]
        cases a <;> cases b <;> simp [μ, ansFaith, bayesGain]
      · rw [Fintype.sum_prod_type, Fintype.sum_unique, Fintype.sum_bool]
        cases a <;> simp [μ, ansFaith, bayesGain]
    rw [hsup false, hsup true]; norm_num
  have hqifM : postGVuln μ (fun pc => cotMarginal q ansFaith pc.1) bayesGain = 1 / 2 := by
    unfold postGVuln; rw [Fintype.sum_bool]
    have hsup : ∀ a : Bool, (Finset.univ : Finset (Unit × Bool)).sup' Finset.univ_nonempty
        (fun w => ∑ x : Unit × Bool, μ x * cotMarginal q ansFaith x.1 a * bayesGain w x) = 1 / 4 := fun a => by
      refine le_antisymm (Finset.sup'_le _ _ fun ⟨⟨⟩, b⟩ _ => ?_) (le_trans ?_ (Finset.le_sup'
        (fun w => ∑ x : Unit × Bool, μ x * cotMarginal q ansFaith x.1 a * bayesGain w x)
        (Finset.mem_univ ((), false))))
      · rw [Fintype.sum_prod_type, Fintype.sum_unique, Fintype.sum_bool]
        cases b <;> simp [μ, hmargF a, bayesGain] <;> norm_num
      · rw [Fintype.sum_prod_type, Fintype.sum_unique, Fintype.sum_bool]
        simp [μ, hmargF a, bayesGain]; norm_num
    rw [hsup false, hsup true]; norm_num
  exact ⟨hq, hF, hE, fun a => by rw [hmargF a, hmargE a],
    ⟨hfaith_floor.1, fun ansBar => by simpa using hfaith_floor.2 ansBar⟩,
    ⟨hqifF, hqifM⟩,
    ⟨hlumpE, epiphenomenal_zero_cond_mi hq hepiE (),
      (epiphenomenal_zero_erasure_tv_and_qif_gain hq hlumpE).2 μ bayesGain⟩⟩

end CoTCausalFaithfulnessDichotomy

end AtlasWhitebox.Emergence.ChainOfThoughtRDTExpansion
