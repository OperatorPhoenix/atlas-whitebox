import Mathlib
import AtlasWhitebox.Superposition.SparseSuperpositionExactRecovery.CoherenceInjectivity

/-!
# Exact JumpReLU Support Recovery + Zero-Error Gram-Inverse Debiasing

Defines Stage-2 Gram-inverse debiasing (`corrOn`, `debiasedOn`, `debiasedCoeff`) and proves exact
zero-error recovery on known supports, least-squares normal equations and Pythagorean optimality,
certified `ℓ₂` noise stability, end-to-end 2-stage JumpReLU + Gram-debiasing exact full recovery,
the exact dynamic-range corridor `iff`, and necessity of Stage-2 debiasing.
-/

namespace AtlasWhitebox.Superposition.SparseSuperpositionExactRecovery

set_option autoImplicit false

open scoped BigOperators Matrix
open Finset
open AtlasWhitebox.Superposition.SAEFeatureRecoveryObstruction

section GramDebiasing

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*}

/-- Restricted encoder correlation vector `D_Sᵀ y` on support `S`: `i ↦ ⟨D_i, y⟩`. -/
def corrOn (D : ι → E) (S : Finset ι) (y : E) : S → ℝ :=
  fun i => inner ℝ (D i.1) y

/-- Stage-2 Gram-debiased coefficients restricted to support `S`: `G_S⁻¹ (D_Sᵀ y)`. -/
noncomputable def debiasedOn [DecidableEq ι] (D : ι → E) (S : Finset ι) (y : E) : S → ℝ :=
  (subGram D S)⁻¹.mulVec (corrOn D S y)

/-- Full-space Gram-debiased coefficient vector: `G_S⁻¹ (D_Sᵀ y)` on `S`, and `0` outside `S`. -/
noncomputable def debiasedCoeff [DecidableEq ι] (D : ι → E) (S : Finset ι) (y : E) (i : ι) : ℝ :=
  if h : i ∈ S then debiasedOn D S y ⟨i, h⟩ else 0

theorem corrOn_sparseSignal_eq_subGram_mulVec (D : ι → E) (S : Finset ι) (c : ι → ℝ) :
    corrOn D S (sparseSignal D S c) = subGram D S *ᵥ (fun i : S => c i.1) := by
  funext i
  simp only [corrOn, sparseSignal, Matrix.mulVec, dotProduct, subGram, inner_sum]
  rw [← Finset.sum_coe_sort S (fun l => inner ℝ (D i.1) (c l • D l))]
  exact Finset.sum_congr rfl fun _ _ => by rw [real_inner_smul_right, mul_comm]

theorem corrOn_add (D : ι → E) (S : Finset ι) (y₁ y₂ : E) :
    corrOn D S (y₁ + y₂) = corrOn D S y₁ + corrOn D S y₂ :=
  funext fun i => by simp [corrOn, inner_add_right]

/-- **Exact Zero-Error Gram Debiasing on Known Support `S`:**
Whenever `(|S| - 1) μ < 1`, Gram-inverse debiasing `G_S⁻¹ (D_Sᵀ y)` recovers every coefficient
`c_i` on `S` with ZERO error (for arbitrary signed coefficients `c`), vanishes off `S`, and
reconstructs `y = sparseSignal D S c` with ZERO residual. -/
theorem gram_debiasing_exact_recovery [DecidableEq ι] {D : ι → E} {μ : ℝ}
    (S : Finset ι) (c : ι → ℝ)
    (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ)
    (hdom : ((S.card - 1 : ℕ) : ℝ) * μ < 1) :
    (∀ i ∈ S, debiasedCoeff D S (sparseSignal D S c) i = c i) ∧
      (∀ i ∉ S, debiasedCoeff D S (sparseSignal D S c) i = 0) ∧
      sparseSignal D S (debiasedCoeff D S (sparseSignal D S c)) = sparseSignal D S c := by
  have hinv := Matrix.nonsing_inv_mul (subGram D S) (subGram_isUnit_det S hunit hcoh hdom)
  have hdebiased : debiasedOn D S (sparseSignal D S c) = fun i : S => c i.1 := by
    unfold debiasedOn
    rw [corrOn_sparseSignal_eq_subGram_mulVec, Matrix.mulVec_mulVec, hinv, Matrix.one_mulVec]
  have hon : ∀ i ∈ S, debiasedCoeff D S (sparseSignal D S c) i = c i := fun i hi => by
    simp only [debiasedCoeff, hi, ↓reduceDIte, hdebiased]
  exact ⟨hon, fun i hi => by simp only [debiasedCoeff, hi, ↓reduceDIte],
    Finset.sum_congr rfl fun i hi => by rw [hon i hi]⟩

/-- **Exact Least-Squares Normal Equations for Arbitrary / Noisy Observations:**
The residual `y - sparseSignal D S (debiasedCoeff D S y)` is strictly orthogonal to every atom
`D_i` (`i ∈ S`). -/
theorem gram_debiasing_normal_equations [DecidableEq ι] {D : ι → E} {μ : ℝ}
    (S : Finset ι) (y : E)
    (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ)
    (hdom : ((S.card - 1 : ℕ) : ℝ) * μ < 1) :
    ∀ i ∈ S, inner ℝ (D i) (y - sparseSignal D S (debiasedCoeff D S y)) = 0 := by
  have hmul := Matrix.mul_nonsing_inv (subGram D S) (subGram_isUnit_det S hunit hcoh hdom)
  have hcorr : corrOn D S (sparseSignal D S (debiasedCoeff D S y)) = corrOn D S y := by
    rw [corrOn_sparseSignal_eq_subGram_mulVec,
      show (fun i : S => debiasedCoeff D S y i.1) = debiasedOn D S y from
        funext fun i => by simp [debiasedCoeff, i.2],
      debiasedOn, Matrix.mulVec_mulVec, hmul, Matrix.one_mulVec]
  intro i hi
  rw [inner_sub_right]
  have hi_eq := congrFun hcorr ⟨i, hi⟩
  simp only [corrOn] at hi_eq
  linarith

/-- **Pythagorean Least-Squares Optimality of Gram Debiasing:**
For ANY observation `y : E` and ANY alternative coefficient vector `w : ι → ℝ`,
`‖y - D_S w‖² = ‖y - D_S a_hat‖² + ‖D_S (w - a_hat)‖²`, certifying that `debiasedCoeff D S y` is
the unique global least-squares minimizer on `S`. -/
theorem gram_debiasing_pythagorean_optimality [DecidableEq ι] {D : ι → E} {μ : ℝ}
    (S : Finset ι) (y : E) (w : ι → ℝ)
    (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ)
    (hdom : ((S.card - 1 : ℕ) : ℝ) * μ < 1) :
    ‖y - sparseSignal D S w‖ ^ 2 =
      ‖y - sparseSignal D S (debiasedCoeff D S y)‖ ^ 2 +
        ‖sparseSignal D S (fun i => w i - debiasedCoeff D S y i)‖ ^ 2 := by
  let a_hat := debiasedCoeff D S y
  have hdiff : y - sparseSignal D S w =
      (y - sparseSignal D S a_hat) - sparseSignal D S (fun i => w i - a_hat i) := by
    unfold sparseSignal
    have hsub : (∑ l ∈ S, (w l - a_hat l) • D l) =
        (∑ l ∈ S, w l • D l) - ∑ l ∈ S, a_hat l • D l := by
      rw [← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun _ _ => sub_smul _ _ _
    rw [hsub]; abel
  have horth :
      inner ℝ (y - sparseSignal D S a_hat) (sparseSignal D S (fun i => w i - a_hat i)) = 0 := by
    change inner ℝ (y - sparseSignal D S a_hat) (∑ i ∈ S, (w i - a_hat i) • D i) = 0
    rw [inner_sum]
    exact Finset.sum_eq_zero fun i hi => by
      rw [real_inner_smul_right, real_inner_comm,
        gram_debiasing_normal_equations S y hunit hcoh hdom i hi, mul_zero]
  rw [hdiff, norm_sub_sq_real, horth]; ring

/-- **Certified `ℓ₂` Noise-Stability of Gram Debiasing:**
Under additive noise `y = sparseSignal D S c + η`,
`(1 - (|S| - 1) μ)² ∑_{i ∈ S} (a_hat_i - c_i)² ≤ ∑_{i ∈ S} ⟨D_i, η⟩²`. -/
theorem gram_debiasing_noisy_l2_bound [DecidableEq ι] {D : ι → E} {μ : ℝ}
    (S : Finset ι) (c : ι → ℝ) (η : E)
    (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ)
    (hdom : ((S.card - 1 : ℕ) : ℝ) * μ < 1) :
    (1 - ((S.card - 1 : ℕ) : ℝ) * μ) ^ 2 *
        (∑ i ∈ S, (debiasedCoeff D S (sparseSignal D S c + η) i - c i) ^ 2) ≤
      ∑ i ∈ S, (inner ℝ (D i) η) ^ 2 := by
  have hmul := Matrix.mul_nonsing_inv (subGram D S) (subGram_isUnit_det S hunit hcoh hdom)
  let e : S → ℝ := fun i => debiasedCoeff D S (sparseSignal D S c + η) i.1 - c i.1
  have he_eq : subGram D S *ᵥ e = corrOn D S η := by
    rw [show e = debiasedOn D S (sparseSignal D S c + η) - (fun i : S => c i.1) from
        funext fun i => by simp [e, debiasedCoeff],
      Matrix.mulVec_sub, debiasedOn, Matrix.mulVec_mulVec, hmul, Matrix.one_mulVec,
      corrOn_add, corrOn_sparseSignal_eq_subGram_mulVec, add_sub_cancel_left]
  have hquad := subGram_quad_lower_bound S e hunit hcoh
  rw [he_eq] at hquad
  have hcs : (e ⬝ᵥ corrOn D S η) ^ 2 ≤ (e ⬝ᵥ e) * (corrOn D S η ⬝ᵥ corrOn D S η) := by
    simpa only [dotProduct, sq] using
      Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset S) e (corrOn D S η)
  have he_nn : 0 ≤ e ⬝ᵥ e := Finset.sum_nonneg fun i _ => mul_self_nonneg (e i)
  have hsq_le : ((1 - ((S.card - 1 : ℕ) : ℝ) * μ) * (e ⬝ᵥ e)) ^ 2 ≤
      (e ⬝ᵥ e) * (corrOn D S η ⬝ᵥ corrOn D S η) :=
    le_trans (pow_le_pow_left₀ (mul_nonneg (by linarith) he_nn) hquad 2) hcs
  have hdot_e : e ⬝ᵥ e = ∑ i ∈ S, (debiasedCoeff D S (sparseSignal D S c + η) i - c i) ^ 2 := by
    rw [← Finset.sum_coe_sort S (fun i => (debiasedCoeff D S (sparseSignal D S c + η) i - c i) ^ 2)]
    simp only [dotProduct, e, sq]
  have hdot_η : corrOn D S η ⬝ᵥ corrOn D S η = ∑ i ∈ S, (inner ℝ (D i) η) ^ 2 := by
    rw [← Finset.sum_coe_sort S (fun i => (inner ℝ (D i) η) ^ 2)]
    simp only [dotProduct, corrOn, sq]
  rw [← hdot_e, ← hdot_η]
  by_cases hz : e ⬝ᵥ e = 0
  · rw [hz, mul_zero]; exact Finset.sum_nonneg fun i _ => mul_self_nonneg (corrOn D S η i)
  · exact le_of_mul_le_mul_right (by linarith [hsq_le]) (lt_of_le_of_ne he_nn (Ne.symm hz))

/-- Corollary: worst-case Euclidean noise bound
`(1 - (|S| - 1) μ)² ∑_{i ∈ S} (a_hat_i - c_i)² ≤ |S| ‖η‖²`. -/
theorem gram_debiasing_noisy_norm_bound [DecidableEq ι] {D : ι → E} {μ : ℝ}
    (S : Finset ι) (c : ι → ℝ) (η : E)
    (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ)
    (hdom : ((S.card - 1 : ℕ) : ℝ) * μ < 1) :
    (1 - ((S.card - 1 : ℕ) : ℝ) * μ) ^ 2 *
        (∑ i ∈ S, (debiasedCoeff D S (sparseSignal D S c + η) i - c i) ^ 2) ≤
      (S.card : ℝ) * ‖η‖ ^ 2 := by
  refine le_trans (gram_debiasing_noisy_l2_bound S c η hunit hcoh hdom) ?_
  calc ∑ i ∈ S, (inner ℝ (D i) η) ^ 2
      ≤ ∑ _i ∈ S, ‖η‖ ^ 2 := Finset.sum_le_sum fun i _ => by
        have hcs : |inner ℝ (D i) η| ≤ ‖η‖ := by
          simpa [hunit i] using abs_real_inner_le_norm (D i) η
        rw [← sq_abs]
        exact sq_le_sq' (by linarith [abs_nonneg (inner ℝ (D i) η)]) hcs
    _ = (S.card : ℝ) * ‖η‖ ^ 2 := by simp

/-- **End-to-End 2-Stage JumpReLU + Gram-Debiasing Exact Recovery (`SAEFeatureRecoveryObstruction` Bridge):**
For any nonnegative `k`-sparse signal `y = ∑ a_i D_i` supported on `S` with
`0 < c_min ≤ a_i ≤ c_max` on `S`, EVERY threshold `τ ∈ (|S| μ c_max, c_min - (|S| - 1) μ c_max)`
recovers:
1. the exact support `S_hat = jumpReLUSupport D τ y = S` (0 false positives, 0 false negatives),
2. the exact coefficient vector `a_hat = debiasedCoeff D S_hat y = a` (0 coefficient error), and
3. the exact signal `∑ a_hat_i D_i = y` (0 reconstruction error). -/
theorem jumprelu_debiasing_exact_full_recovery [Fintype ι] [DecidableEq ι] {D : ι → E}
    {μ c_min c_max τ : ℝ} {S : Finset ι} (a : ι → ℝ)
    (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ)
    (ha_off : ∀ i ∉ S, a i = 0)
    (ha_on : ∀ i ∈ S, c_min ≤ a i ∧ |a i| ≤ c_max)
    (hc_min_pos : 0 < c_min)
    (hlo : (S.card : ℝ) * μ * c_max < τ)
    (hhi : τ < c_min - ((S.card - 1 : ℕ) : ℝ) * μ * c_max) :
    let y := ∑ i : ι, a i • D i
    let S_hat := jumpReLUSupport D τ y
    let a_hat := debiasedCoeff D S_hat y
    S_hat = S ∧ a_hat = a ∧ (∑ i : ι, a_hat i • D i) = y := by
  intro y S_hat a_hat
  have hy_eq : y = sparseSignal D S a := (sparseSignal_eq_univ_sum D a ha_off).symm
  have hS_hat : S_hat = S := by
    dsimp only [S_hat]; rw [hy_eq]
    exact sae_jumprelu_exact_support_recovery hunit hcoh ha_on hlo hhi
  have hdom : ((S.card - 1 : ℕ) : ℝ) * μ < 1 := by
    by_cases hle1 : S.card ≤ 1
    · rw [show S.card - 1 = 0 by omega]; norm_num
    · obtain ⟨i₀, hi₀⟩ := Finset.card_pos.mp (by omega : 0 < S.card)
      have hcmin_le_cmax : c_min ≤ c_max :=
        le_trans (ha_on i₀ hi₀).1 (le_trans (le_abs_self (a i₀)) (ha_on i₀ hi₀).2)
      have hcmax_pos : 0 < c_max := lt_of_lt_of_le hc_min_pos hcmin_le_cmax
      obtain ⟨i, _, j, _, hij⟩ := Finset.one_lt_card.mp (by omega : 1 < S.card)
      have hμ_nn : 0 ≤ μ := le_trans (abs_nonneg _) (hcoh i j hij)
      have hS_nn : (0 : ℝ) ≤ (S.card : ℝ) := Nat.cast_nonneg S.card
      have hmul_lt : ((S.card - 1 : ℕ) : ℝ) * μ * c_max < 1 * c_max := by
        nlinarith [mul_nonneg hμ_nn hcmax_pos.le]
      exact lt_of_mul_lt_mul_right hmul_lt hcmax_pos.le
  have hdeb := gram_debiasing_exact_recovery S a hunit hcoh hdom
  have ha_hat : a_hat = a := by
    funext i; dsimp only [a_hat]; rw [hS_hat, hy_eq]
    by_cases hi : i ∈ S
    · exact hdeb.1 i hi
    · rw [hdeb.2.1 i hi, ha_off i hi]
  exact ⟨hS_hat, ha_hat, by rw [ha_hat]⟩

/-- **Exact Dynamic-Range Corridor `iff` (`(2k - 1) μ R < 1`):**
For nonempty `S` and `0 < c_min`, the JumpReLU recovery threshold window is nonempty iff
`(2 |S| - 1) μ (c_max / c_min) < 1`. -/
theorem jumprelu_dynamic_range_window_iff {S : Finset ι} (hS : S.Nonempty)
    (μ c_min c_max : ℝ) (hc_min_pos : 0 < c_min) :
    (∃ τ : ℝ, (S.card : ℝ) * μ * c_max < τ ∧ τ < c_min - ((S.card - 1 : ℕ) : ℝ) * μ * c_max) ↔
      (2 * (S.card : ℝ) - 1) * μ * (c_max / c_min) < 1 := by
  rw [sae_jumprelu_window_nonempty_iff hS μ c_min c_max, mul_div_assoc', div_lt_one hc_min_pos]

/-- **Necessity of Stage-2 Debiasing:**
Raw 1-step encoder correlation `⟨D_i, sparseSignal D S c⟩` equals `c_i` if and only if the
off-diagonal interference sum vanishes; in particular, for two active atoms `i ≠ j` with
`c_j ≠ 0` and `⟨D_i, D_j⟩ ≠ 0`, the raw 1-step estimate has strictly positive bias
`|c_j| * |⟨D_i, D_j⟩| > 0`. -/
theorem raw_correlation_bias_eq_zero_iff [DecidableEq ι] {D : ι → E} (S : Finset ι) (c : ι → ℝ)
    {i : ι} (hi : i ∈ S) (hunit : ‖D i‖ = 1) :
    inner ℝ (D i) (sparseSignal D S c) = c i ↔
      ∑ l ∈ S.erase i, c l * inner ℝ (D i) (D l) = 0 := by
  rw [encoder_true_preact_eq S c hi hunit]
  constructor <;> intro h <;> linarith

end GramDebiasing

end AtlasWhitebox.Superposition.SparseSuperpositionExactRecovery
