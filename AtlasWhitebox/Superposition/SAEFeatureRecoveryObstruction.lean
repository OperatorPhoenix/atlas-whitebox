import Mathlib
import AtlasWhitebox.Superposition.TopKRouterPolytope
import AtlasWhitebox.DecisionContracts.ControlFlipLaw
import VerificationKernel.Kernel.Algebra.CouplingGauge

/-!
# SAE Support Recovery, Welch Sparsity Ceiling & Algebraic Feature Absorption

Machine-checked, `0 sorry` formalization of sparse autoencoder (SAE) feature recovery and
feature absorption over arbitrary real inner-product spaces, bridged directly to
`AtlasWhitebox.Superposition.TopKRouterPolytope`, `AtlasWhitebox.DecisionContracts.ControlFlipLaw`, and
`VerificationKernel.Kernel.Algebra.CouplingGauge` (Tropp 2004; Chanin et al. `arXiv:2409.14507`;
Rajamanoharan et al. `arXiv:2407.14435`; Nelson–Karaletsos–Locatello `arXiv:2605.31245`;
Ivanitskiy–Jasper–King–Mixon `arXiv:2608.27540`):

1. **Coherent Encoder Pre-Activation Bounds:** `encoder_true_preact_lower`,
   `encoder_false_preact_abs_upper`, `encoder_true_false_gap_lower`.
2. **Exact Top-`k` & JumpReLU Support Recovery:** `sae_topk_exact_support_recovery`,
   `sae_topk_radius_ge`, `sae_topk_noisy_support_recovery`, `sae_jumprelu_exact_support_recovery`,
   `sae_jumprelu_window_nonempty_iff`, `sae_true_preact_controlFlip`.
3. **Sharpness & Welch Sparsity Ceiling:** `sae_coherence_threshold_sharp` (`∀ k ≥ 1` unit
   dictionary attaining `μ = 1 / (2k - 1)` tie), `welch_coherence_sq_ge`, `sae_welch_sparsity_ceiling`.
4. **Algebraic Feature Absorption:** `absorbed_sq_gap_identity`, `strict_l1_absorption_gap`,
   `feature_absorption_strictly_dominates_l0_and_l1`, `multi_atom_l1_absorption_strict`.

Extent: pure `NO DATA` / `law`.
-/

namespace AtlasWhitebox.Superposition.SAEFeatureRecoveryObstruction

open scoped BigOperators Matrix
open Finset
open AtlasWhitebox.Superposition.TopKRouterPolytope
open VerificationKernel.Foundations.DecisionContracts.ControlFlipLaw
open AtlasWhitebox.DecisionContracts.ControlFlipLaw

/-! ### 1. Coherent Sparse Signal Pre-Activation Bounds -/

section PreActivationBounds

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*}

/-- Every dictionary atom has unit Euclidean norm. -/
def IsUnitDict (D : ι → E) : Prop :=
  ∀ i : ι, ‖D i‖ = 1

/-- Pairwise mutual coherence bound `|⟨D_i, D_j⟩| ≤ μ` for all distinct atoms `i ≠ j`. -/
def MutualCoherence (D : ι → E) (μ : ℝ) : Prop :=
  ∀ i j : ι, i ≠ j → |inner ℝ (D i) (D j)| ≤ μ

/-- `k`-sparse signal `x = ∑_{l ∈ S} c_l • D_l`. -/
def sparseSignal (D : ι → E) (S : Finset ι) (c : ι → ℝ) : E :=
  ∑ l ∈ S, c l • D l

private theorem sum_abs_cross_le {D : ι → E} {T : Finset ι} {μ c_max : ℝ} {c : ι → ℝ} {i : ι}
    (hcoh : MutualCoherence D μ) (hc : ∀ l ∈ T, |c l| ≤ c_max) (hne : ∀ l ∈ T, i ≠ l) :
    ∑ l ∈ T, |c l * inner ℝ (D i) (D l)| ≤ (T.card : ℝ) * μ * c_max := by
  calc ∑ l ∈ T, |c l * inner ℝ (D i) (D l)|
      ≤ ∑ _l ∈ T, μ * c_max := Finset.sum_le_sum fun l hl => by
        rw [abs_mul, mul_comm]
        exact mul_le_mul (hcoh i l (hne l hl)) (hc l hl) (abs_nonneg _)
          (le_trans (abs_nonneg _) (hcoh i l (hne l hl)))
    _ = (T.card : ℝ) * μ * c_max := by simp [mul_assoc]

/-- Exact decomposition of an active atom's encoder pre-activation `⟨D_i, x⟩` into signal `c_i`
plus cross-atom interference over `S.erase i`. -/
theorem encoder_true_preact_eq [DecidableEq ι] {D : ι → E} (S : Finset ι) (c : ι → ℝ)
    {i : ι} (hi : i ∈ S) (hunit : ‖D i‖ = 1) :
    inner ℝ (D i) (sparseSignal D S c) =
      c i + ∑ l ∈ S.erase i, c l * inner ℝ (D i) (D l) := by
  unfold sparseSignal
  rw [inner_sum, ← Finset.add_sum_erase _ _ hi, real_inner_smul_right,
    real_inner_self_eq_norm_sq, hunit]
  simp only [one_pow, mul_one, real_inner_smul_right]

/-- Exact expansion of an inactive atom's encoder pre-activation `⟨D_j, x⟩`. -/
theorem encoder_false_preact_eq (D : ι → E) (S : Finset ι) (c : ι → ℝ) (j : ι) :
    inner ℝ (D j) (sparseSignal D S c) = ∑ l ∈ S, c l * inner ℝ (D j) (D l) := by
  unfold sparseSignal
  rw [inner_sum]
  exact Finset.sum_congr rfl fun _ _ => real_inner_smul_right _ _ _

/-- **Active-Atom Pre-Activation Lower Bound:**
For `i ∈ S`, `c_min - (|S| - 1) μ c_max ≤ ⟨D_i, x⟩`. -/
theorem encoder_true_preact_lower [DecidableEq ι] {D : ι → E} {S : Finset ι} {μ c_min c_max : ℝ}
    {c : ι → ℝ} (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ)
    (hc : ∀ l ∈ S, c_min ≤ c l ∧ |c l| ≤ c_max) {i : ι} (hi : i ∈ S) :
    c_min - ((S.card - 1 : ℕ) : ℝ) * μ * c_max ≤ inner ℝ (D i) (sparseSignal D S c) := by
  rw [encoder_true_preact_eq S c hi (hunit i)]
  have hbound : |∑ l ∈ S.erase i, c l * inner ℝ (D i) (D l)| ≤
      ((S.card - 1 : ℕ) : ℝ) * μ * c_max := by
    have h := le_trans (Finset.abs_sum_le_sum_abs _ _)
      (sum_abs_cross_le (T := S.erase i) (i := i) hcoh
        (fun l hl => (hc l (Finset.mem_erase.mp hl).2).2)
        (fun l hl => (Finset.mem_erase.mp hl).1.symm))
    rwa [Finset.card_erase_of_mem hi] at h
  linarith [(hc i hi).1, (abs_le.mp hbound).1]

/-- **Inactive-Atom Pre-Activation Upper Bound:**
For `j ∉ S`, `|⟨D_j, x⟩| ≤ |S| μ c_max`. -/
theorem encoder_false_preact_abs_upper {D : ι → E} {S : Finset ι} {μ c_max : ℝ} {c : ι → ℝ}
    (hcoh : MutualCoherence D μ) (hc : ∀ l ∈ S, |c l| ≤ c_max)
    {j : ι} (hj : j ∉ S) :
    |inner ℝ (D j) (sparseSignal D S c)| ≤ (S.card : ℝ) * μ * c_max := by
  rw [encoder_false_preact_eq]
  exact le_trans (Finset.abs_sum_le_sum_abs _ _)
    (sum_abs_cross_le hcoh hc fun l hl hEq => hj (hEq ▸ hl))

/-- **Pairwise True-vs-False Pre-Activation Gap Lower Bound:**
For nonempty `S`, `i ∈ S`, `j ∉ S`: `c_min - (2 |S| - 1) μ c_max ≤ ⟨D_i - D_j, x⟩`. -/
theorem encoder_true_false_gap_lower [DecidableEq ι] {D : ι → E} {S : Finset ι} (hS : S.Nonempty)
    {μ c_min c_max : ℝ} {c : ι → ℝ} (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ)
    (hc : ∀ l ∈ S, c_min ≤ c l ∧ |c l| ≤ c_max)
    {i j : ι} (hi : i ∈ S) (hj : j ∉ S) :
    c_min - (2 * (S.card : ℝ) - 1) * μ * c_max ≤ inner ℝ (D i - D j) (sparseSignal D S c) := by
  have htrue := encoder_true_preact_lower hunit hcoh hc hi
  have hfalse := (abs_le.mp (encoder_false_preact_abs_upper hcoh (fun l hl => (hc l hl).2) hj)).2
  rw [Nat.cast_sub (Finset.card_pos.mpr hS), Nat.cast_one] at htrue
  rw [inner_sub_left]
  linarith

end PreActivationBounds

/-! ### 2. Top-`k` & JumpReLU SAE Support Recovery (`TopKRouterPolytope` & `ControlFlipLaw` Bridges) -/

section SupportRecovery

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*}

/-- **Exact Top-`k` SAE Support Recovery (`TopKRouterPolytope` Bridge):**
Whenever `(2 |S| - 1) μ c_max < c_min`, `sparseSignal D S c ∈ TopKCone D S`. -/
theorem sae_topk_exact_support_recovery [DecidableEq ι] {D : ι → E} {S : Finset ι} (hS : S.Nonempty)
    {μ c_min c_max : ℝ} {c : ι → ℝ} (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ)
    (hc : ∀ l ∈ S, c_min ≤ c l ∧ |c l| ≤ c_max)
    (hthresh : (2 * (S.card : ℝ) - 1) * μ * c_max < c_min) :
    sparseSignal D S c ∈ TopKCone D S :=
  fun _ hi _ hj => lt_of_lt_of_le (by linarith) (encoder_true_false_gap_lower hS hunit hcoh hc hi hj)

/-- Lower bound on `TopKRouterPolytope.topKRadius` for a coherent `k`-sparse signal. -/
theorem sae_topk_radius_ge [Fintype ι] [DecidableEq ι] {D : ι → E} {S : Finset ι}
    (hwall : (wallPairs S).Nonempty) {μ c_min c_max : ℝ} {c : ι → ℝ}
    (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ)
    (hc : ∀ l ∈ S, c_min ≤ c l ∧ |c l| ≤ c_max)
    (hthresh : (2 * (S.card : ℝ) - 1) * μ * c_max < c_min) :
    (c_min - (2 * (S.card : ℝ) - 1) * μ * c_max) / 2 ≤
      topKRadius D S hwall (sparseSignal D S c) := by
  have hS : S.Nonempty := ((wallPairs_nonempty_iff S).mp hwall).1
  have hx := sae_topk_exact_support_recovery hS hunit hcoh hc hthresh
  rw [topKRadius, Finset.le_inf'_iff]
  intro p hp
  rw [mem_wallPairs_iff] at hp
  have hgap := encoder_true_false_gap_lower hS hunit hcoh hc hp.1 hp.2
  have hnorm_pos := wallNormal_norm_pos_of_mem_topKCone hx hp.1 hp.2
  have hnorm_le : ‖D p.1 - D p.2‖ ≤ 2 := by
    have := norm_sub_le (D p.1) (D p.2); rw [hunit p.1, hunit p.2] at this; linarith
  unfold wallDist
  rw [div_le_div_iff₀ (by norm_num : (0 : ℝ) < 2) hnorm_pos]
  nlinarith

/-- **Certified Noisy Top-`k` SAE Support Recovery (`TopKRouterPolytope` Ball Bridge):** -/
theorem sae_topk_noisy_support_recovery [Fintype ι] [DecidableEq ι] {D : ι → E} {S : Finset ι}
    (hwall : (wallPairs S).Nonempty) {μ c_min c_max : ℝ} {c : ι → ℝ} {η : E}
    (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ)
    (hc : ∀ l ∈ S, c_min ≤ c l ∧ |c l| ≤ c_max)
    (hthresh : (2 * (S.card : ℝ) - 1) * μ * c_max < c_min)
    (hη : ‖η‖ < (c_min - (2 * (S.card : ℝ) - 1) * μ * c_max) / 2) :
    sparseSignal D S c + η ∈ TopKCone D S :=
  mem_topKCone_of_norm_lt_topKRadius hwall
    (sae_topk_exact_support_recovery ((wallPairs_nonempty_iff S).mp hwall).1 hunit hcoh hc hthresh)
    (lt_of_lt_of_le hη (sae_topk_radius_ge hwall hunit hcoh hc hthresh))

/-- JumpReLU SAE active support: all atoms whose pre-activation strictly exceeds threshold `θ`. -/
noncomputable def jumpReLUSupport [Fintype ι] (D : ι → E) (θ : ℝ) (x : E) : Finset ι :=
  letI := Classical.decPred (fun i : ι => θ < inner ℝ (D i) x)
  Finset.univ.filter (fun i : ι => θ < inner ℝ (D i) x)

/-- **Exact JumpReLU SAE Support Recovery:** every `θ ∈ (k μ c_max, c_min - (k - 1) μ c_max)`
recovers `S` identically. -/
theorem sae_jumprelu_exact_support_recovery [Fintype ι] [DecidableEq ι] {D : ι → E} {S : Finset ι}
    {μ c_min c_max θ : ℝ} {c : ι → ℝ} (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ)
    (hc : ∀ l ∈ S, c_min ≤ c l ∧ |c l| ≤ c_max)
    (hθ_lo : (S.card : ℝ) * μ * c_max < θ)
    (hθ_hi : θ < c_min - ((S.card - 1 : ℕ) : ℝ) * μ * c_max) :
    jumpReLUSupport D θ (sparseSignal D S c) = S := by
  ext i
  simp only [jumpReLUSupport, Finset.mem_filter, Finset.mem_univ, true_and]
  exact ⟨fun hlt => by_contra fun hi => by
    linarith [(abs_le.mp (encoder_false_preact_abs_upper hcoh (fun l hl => (hc l hl).2) hi)).2],
    fun hi => lt_of_lt_of_le hθ_hi (encoder_true_preact_lower hunit hcoh hc hi)⟩

/-- **JumpReLU Threshold Window Nonemptiness `iff`:** -/
theorem sae_jumprelu_window_nonempty_iff {S : Finset ι} (hS : S.Nonempty) (μ c_min c_max : ℝ) :
    (∃ θ : ℝ, (S.card : ℝ) * μ * c_max < θ ∧ θ < c_min - ((S.card - 1 : ℕ) : ℝ) * μ * c_max) ↔
      (2 * (S.card : ℝ) - 1) * μ * c_max < c_min := by
  rw [Nat.cast_sub (Finset.card_pos.mpr hS), Nat.cast_one]
  exact ⟨fun ⟨_, hlo, hhi⟩ => by linarith,
    fun hlt => ⟨((S.card : ℝ) * μ * c_max + (c_min - ((S.card : ℝ) - 1) * μ * c_max)) / 2,
      by linarith, by linarith⟩⟩

/-- **`ControlFlipLaw` Bridge for Active-Atom Interference Fans:** -/
theorem sae_true_preact_controlFlip [DecidableEq ι] {D : ι → E} {S : Finset ι}
    {μ c_min c_max : ℝ} {c : ι → ℝ} (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ)
    (hc : ∀ l ∈ S, c_min ≤ c l ∧ |c l| ≤ c_max)
    (hpos_margin : ((S.card - 1 : ℕ) : ℝ) * μ * c_max < c_min) {i : ι} (hi : i ∈ S) :
    let f : ι → ℝ := fun l => c l * inner ℝ (D i) (D l)
    fanMargin S f = inner ℝ (D i) (sparseSignal D S c) ∧
      grossMass S f ≤ c_max + ((S.card - 1 : ℕ) : ℝ) * μ * c_max ∧
      (c_min - ((S.card - 1 : ℕ) : ℝ) * μ * c_max) /
        (c_max + ((S.card - 1 : ℕ) : ℝ) * μ * c_max) ≤ flipRadius S f := by
  intro f
  have hmargin_eq : fanMargin S f = inner ℝ (D i) (sparseSignal D S c) :=
    (encoder_false_preact_eq D S c i).symm
  have hM_ge : c_min - ((S.card - 1 : ℕ) : ℝ) * μ * c_max ≤ fanMargin S f :=
    hmargin_eq ▸ encoder_true_preact_lower hunit hcoh hc hi
  have hG_le : grossMass S f ≤ c_max + ((S.card - 1 : ℕ) : ℝ) * μ * c_max := by
    unfold grossMass
    rw [← Finset.add_sum_erase _ _ hi]
    have hfi : |f i| ≤ c_max := by
      simpa [f, real_inner_self_eq_norm_sq, hunit i] using (hc i hi).2
    have hrest := sum_abs_cross_le (T := S.erase i) (i := i) hcoh
      (fun l hl => (hc l (Finset.mem_erase.mp hl).2).2)
      (fun l hl => (Finset.mem_erase.mp hl).1.symm)
    rw [Finset.card_erase_of_mem hi] at hrest
    linarith
  have hG_pos := grossMass_pos_of_margin_pos (lt_of_lt_of_le (by linarith) hM_ge)
  have hden_pos : 0 < c_max + ((S.card - 1 : ℕ) : ℝ) * μ * c_max := lt_of_lt_of_le hG_pos hG_le
  refine ⟨hmargin_eq, hG_le, ?_⟩
  rw [flipRadius_eq_margin_div_grossMass, div_le_div_iff₀ hden_pos hG_pos]
  nlinarith

end SupportRecovery

/-! ### 3. Universal `∀ k ≥ 1` Sharpness Witness & Welch Oversubscription Sparsity Ceiling -/

section SharpnessAndWelch

/-- **Universal `∀ k ≥ 1` Coherence-Threshold Sharpness Witness:**
Constructs an explicit `(k + 1)`-atom unit dictionary in `EuclideanSpace ℝ (Fin (k + 1))` with
mutual coherence `μ = 1 / (2k - 1)` where `x = ∑_{l ∈ S} D_l` ties the false atom `D (Fin.last k)`,
proving `(2k - 1) μ < 1` is unimprovable for every `k ≥ 1`. -/
theorem sae_coherence_threshold_sharp (k : ℕ) (hk : 1 ≤ k) :
    ∃ (D : Fin (k + 1) → EuclideanSpace ℝ (Fin (k + 1))) (S : Finset (Fin (k + 1))),
      S.card = k ∧
      IsUnitDict D ∧
      MutualCoherence D (1 / (2 * (k : ℝ) - 1)) ∧
      (∑ l ∈ S, D l) ∉ TopKCone D S ∧
      ∀ θ : ℝ, jumpReLUSupport D θ (∑ l ∈ S, D l) ≠ S := by
  let μ : ℝ := 1 / (2 * (k : ℝ) - 1)
  have hk_real : (1 : ℝ) ≤ (k : ℝ) := Nat.one_le_cast.mpr hk
  have h2k_pos : (0 : ℝ) < 2 * (k : ℝ) - 1 := by linarith
  have hμ_pos : 0 < μ := div_pos zero_lt_one h2k_pos
  have hμ_mul : μ * (2 * (k : ℝ) - 1) = 1 := one_div_mul_cancel h2k_pos.ne'
  have hμ2_mul : μ ^ 2 * (2 * (k : ℝ) - 1) ^ 2 = 1 := by rw [← mul_pow, hμ_mul, one_pow]
  have h0_ne_last : (0 : Fin (k + 1)) ≠ Fin.last k := fun h => by
    have := congrArg Fin.val h; simp at this; omega
  let S : Finset (Fin (k + 1)) := Finset.univ.erase (Fin.last k)
  let s_bulk : Finset (Fin (k + 1)) := S.erase 0
  have hS_card : S.card = k := by simp [S]
  have h0_mem_S : (0 : Fin (k + 1)) ∈ S := Finset.mem_erase.mpr ⟨h0_ne_last, Finset.mem_univ _⟩
  have hbulk_card_real : (s_bulk.card : ℝ) = (k : ℝ) - 1 := by
    rw [Finset.card_erase_of_mem h0_mem_S, hS_card, Nat.cast_sub hk, Nat.cast_one]
  -- Algebraic feasibility of Gram coordinates `(r0, a, b)` for `d0, dk`.
  let q : ℝ := 1 - ((k : ℝ) - 1) * μ ^ 2
  have hq_pos : 0 < q := by
    have hmul : q * (2 * (k : ℝ) - 1) ^ 2 = 4 * (k : ℝ) ^ 2 - 5 * (k : ℝ) + 2 := by
      dsimp [q]; linear_combination -((k : ℝ) - 1) * hμ2_mul
    nlinarith [sq_pos_of_pos h2k_pos]
  let r0 : ℝ := Real.sqrt q
  have hr0_pos : 0 < r0 := Real.sqrt_pos.mpr hq_pos
  have hr0_sq : r0 ^ 2 = q := Real.sq_sqrt hq_pos.le
  let a : ℝ := (μ + ((k : ℝ) - 1) * μ ^ 2) / r0
  let b_sq : ℝ := q - a ^ 2
  have hbsq_nonneg : 0 ≤ b_sq := by
    have hqb : q * b_sq = (1 - μ - 2 * ((k : ℝ) - 1) * μ ^ 2) * (1 + μ) := by
      have har : a ^ 2 * q = (μ + ((k : ℝ) - 1) * μ ^ 2) ^ 2 := by
        dsimp [a]; rw [div_pow, hr0_sq, div_mul_cancel₀ _ hq_pos.ne']
      dsimp [b_sq]; linear_combination -har
    have hfac : (1 - μ - 2 * ((k : ℝ) - 1) * μ ^ 2) * (2 * (k : ℝ) - 1) ^ 2 =
        4 * ((k : ℝ) - 1) ^ 2 := by
      linear_combination -(2 * (k : ℝ) - 1) * hμ_mul - 2 * ((k : ℝ) - 1) * hμ2_mul
    have hfac_nn : 0 ≤ 1 - μ - 2 * ((k : ℝ) - 1) * μ ^ 2 := by
      nlinarith [sq_pos_of_pos h2k_pos, sq_nonneg ((k : ℝ) - 1)]
    nlinarith [mul_nonneg hfac_nn (show 0 ≤ 1 + μ by linarith)]
  let b : ℝ := Real.sqrt b_sq
  have hb_sq : b ^ 2 = b_sq := Real.sq_sqrt hbsq_nonneg
  -- Orthonormal frame `e` and orthogonal decomposition `bulkSum ⊥ e 0 ⊥ e (Fin.last k)`.
  let e : Fin (k + 1) → EuclideanSpace ℝ (Fin (k + 1)) := fun i => EuclideanSpace.single i (1 : ℝ)
  have he_inner : ∀ i j, inner ℝ (e i) (e j) = if i = j then (1 : ℝ) else 0 := fun i j => by
    simp only [e, EuclideanSpace.inner_single_left, PiLp.single_apply, conj_trivial, one_mul]
  let bulkSum : EuclideanSpace ℝ (Fin (k + 1)) := ∑ l ∈ s_bulk, e l
  have hbulk_e : ∀ i, inner ℝ bulkSum (e i) = if i ∈ s_bulk then (1 : ℝ) else 0 := fun i => by
    dsimp [bulkSum]; rw [sum_inner]; simp_rw [he_inner]
    by_cases hi : i ∈ s_bulk
    · rw [Finset.sum_eq_single i (fun l _ h => if_neg h) (fun h => (h hi).elim)]; simp [hi]
    · rw [Finset.sum_eq_zero fun l hl => if_neg (fun (h : l = i) => hi (h ▸ hl))]; simp [hi]
  have hbulk_sq : inner ℝ bulkSum bulkSum = (k : ℝ) - 1 := by
    dsimp [bulkSum]; rw [inner_sum]
    rw [Finset.sum_congr rfl fun l hl => by simpa [hl] using hbulk_e l]
    simpa using hbulk_card_real
  have h0_nb : (0 : Fin (k + 1)) ∉ s_bulk := by simp [s_bulk]
  have hk_nb : Fin.last k ∉ s_bulk := by simp [s_bulk, S]
  have hlin_inner : ∀ c1 c2 c3 d1 d2 d3 : ℝ,
      inner ℝ (c1 • bulkSum + c2 • e 0 + c3 • e (Fin.last k))
        (d1 • bulkSum + d2 • e 0 + d3 • e (Fin.last k)) =
      c1 * d1 * ((k : ℝ) - 1) + c2 * d2 + c3 * d3 := by
    intro c1 c2 c3 d1 d2 d3
    have h1 := hbulk_e 0; have h2 := hbulk_e (Fin.last k); have h3 := he_inner 0 (Fin.last k)
    simp only [h0_nb, hk_nb, h0_ne_last, ↓reduceIte] at h1 h2 h3
    have h1' : inner ℝ (e 0) bulkSum = 0 := by rw [real_inner_comm, h1]
    have h2' : inner ℝ (e (Fin.last k)) bulkSum = 0 := by rw [real_inner_comm, h2]
    have h3' : inner ℝ (e (Fin.last k)) (e 0) = 0 := by rw [real_inner_comm, h3]
    simp only [inner_add_left, inner_add_right, real_inner_smul_left, real_inner_smul_right,
      hbulk_sq, h1, h2, h3, h1', h2', h3', he_inner 0 0, he_inner (Fin.last k) (Fin.last k),
      ↓reduceIte]
    ring
  have hlin_bulk : ∀ (c1 c2 c3 : ℝ) {l : Fin (k + 1)}, l ∈ s_bulk →
      inner ℝ (c1 • bulkSum + c2 • e 0 + c3 • e (Fin.last k)) (e l) = c1 := by
    intro c1 c2 c3 l hl
    have hl0 : (0 : Fin (k + 1)) ≠ l := fun h => h0_nb (h ▸ hl)
    have hlk : Fin.last k ≠ l := fun h => hk_nb (h ▸ hl)
    simp only [inner_add_left, real_inner_smul_left, hbulk_e l, he_inner 0 l,
      he_inner (Fin.last k) l, hl, hl0, hlk, ↓reduceIte]
    ring
  let d0 := (-μ) • bulkSum + r0 • e 0 + (0 : ℝ) • e (Fin.last k)
  let dk := μ • bulkSum + a • e 0 + b • e (Fin.last k)
  let D : Fin (k + 1) → EuclideanSpace ℝ (Fin (k + 1)) :=
    fun i => if i = 0 then d0 else if i = Fin.last k then dk else e i
  have hD0 : D 0 = d0 := by simp [D]
  have hDk : D (Fin.last k) = dk := by simp [D, h0_ne_last.symm]
  have hDl : ∀ l ∈ s_bulk, D l = e l := fun l hl => by
    simp [D, show l ≠ 0 from fun h => h0_nb (h ▸ hl), show l ≠ Fin.last k from fun h => hk_nb (h ▸ hl)]
  have hd0_sq : inner ℝ d0 d0 = 1 := by
    rw [hlin_inner]; linear_combination hr0_sq
  have hdk_sq : inner ℝ dk dk = 1 := by
    rw [hlin_inner]; linear_combination hb_sq
  have hdk_d0 : inner ℝ dk d0 = μ := by
    rw [hlin_inner]
    have har0 : a * r0 = μ + ((k : ℝ) - 1) * μ ^ 2 := by dsimp [a]; field_simp [hr0_pos.ne']
    linarith
  have hunit : IsUnitDict D := fun i => by
    have hsq : ‖D i‖ ^ 2 = 1 := by
      rw [← real_inner_self_eq_norm_sq]
      by_cases hi0 : i = 0
      · subst hi0; rw [hD0, hd0_sq]
      · by_cases hik : i = Fin.last k
        · subst hik; rw [hDk, hdk_sq]
        · have hb_mem : i ∈ s_bulk := by simp [s_bulk, S, hi0, hik]
          rw [hDl i hb_mem, he_inner i i, if_pos rfl]
    simpa [Real.sqrt_sq (norm_nonneg _)] using congrArg Real.sqrt hsq
  have hcoh : MutualCoherence D μ := fun i j hij => by
    by_cases hi0 : i = 0
    · subst hi0; rw [hD0]
      by_cases hjk : j = Fin.last k
      · subst hjk; rw [hDk, real_inner_comm, hdk_d0, abs_of_pos hμ_pos]
      · have hj : j ∈ s_bulk := by simp [s_bulk, S, hij.symm, hjk]
        rw [hDl j hj, hlin_bulk _ _ _ hj, abs_neg, abs_of_pos hμ_pos]
    · by_cases hik : i = Fin.last k
      · subst hik; rw [hDk]
        by_cases hj0 : j = 0
        · subst hj0; rw [hD0, hdk_d0, abs_of_pos hμ_pos]
        · have hj : j ∈ s_bulk := by simp [s_bulk, S, hj0, hij.symm]
          rw [hDl j hj, hlin_bulk _ _ _ hj, abs_of_pos hμ_pos]
      · have hi : i ∈ s_bulk := by simp [s_bulk, S, hi0, hik]
        rw [hDl i hi]
        by_cases hj0 : j = 0
        · subst hj0; rw [hD0, real_inner_comm, hlin_bulk _ _ _ hi, abs_neg, abs_of_pos hμ_pos]
        · by_cases hjk : j = Fin.last k
          · subst hjk; rw [hDk, real_inner_comm, hlin_bulk _ _ _ hi, abs_of_pos hμ_pos]
          · have hj : j ∈ s_bulk := by simp [s_bulk, S, hj0, hjk]
            rw [hDl j hj, he_inner]; simp [hij, hμ_pos.le]
  -- Evaluate `x = ∑_{l ∈ S} D l` against `D 0` and `D (Fin.last k)`: exact tie at `k μ`.
  have hx_d0 : inner ℝ (D 0) (∑ l ∈ S, D l) = 1 - ((k : ℝ) - 1) * μ := by
    rw [← Finset.add_sum_erase _ _ h0_mem_S, inner_add_right, hD0, hd0_sq, inner_sum,
      Finset.sum_congr rfl fun l hl => by rw [hDl l hl, hlin_bulk _ _ _ hl],
      Finset.sum_const, nsmul_eq_mul, hbulk_card_real]; ring
  have hx_dk : inner ℝ (D (Fin.last k)) (∑ l ∈ S, D l) = (k : ℝ) * μ := by
    rw [← Finset.add_sum_erase _ _ h0_mem_S, inner_add_right, hDk, hD0, hdk_d0, inner_sum,
      Finset.sum_congr rfl fun l hl => by rw [hDl l hl, hlin_bulk _ _ _ hl],
      Finset.sum_const, nsmul_eq_mul, hbulk_card_real]; ring
  have htie : inner ℝ (D 0) (∑ l ∈ S, D l) = inner ℝ (D (Fin.last k)) (∑ l ∈ S, D l) := by
    rw [hx_d0, hx_dk]
    exact mul_right_cancel₀ h2k_pos.ne' (by linear_combination -((k : ℝ) - 1) * hμ_mul - (k : ℝ) * hμ_mul)
  refine ⟨D, S, hS_card, hunit, hcoh, ?_, ?_⟩
  · intro hmem
    have hpos := hmem 0 h0_mem_S (Fin.last k) (by simp [S])
    rw [inner_sub_left] at hpos; linarith
  · intro θ hEq
    have h0_in : (0 : Fin (k + 1)) ∈ jumpReLUSupport D θ (∑ l ∈ S, D l) := hEq.symm ▸ h0_mem_S
    have hk_not : Fin.last k ∉ jumpReLUSupport D θ (∑ l ∈ S, D l) := by rw [hEq]; simp [S]
    simp only [jumpReLUSupport, Finset.mem_filter, Finset.mem_univ, true_and] at h0_in hk_not
    linarith

/-- **Eigenvalue-Free Welch Coherence Lower Bound via `CouplingGauge.coupling_fro`:**
For any `M > d > 0` unit columns `F : Matrix (Fin d) (Fin M) ℝ` with mutual coherence `μ`,
`(M - d) / (d (M - 1)) ≤ μ²`. -/
theorem welch_coherence_sq_ge {d M : ℕ} (hd : 0 < d) (hdM : d < M)
    (F : Matrix (Fin d) (Fin M) ℝ) {μ : ℝ}
    (hunit : ∀ j : Fin M, ∑ a : Fin d, (F a j) ^ 2 = 1)
    (hcoh : ∀ i j : Fin M, i ≠ j → |∑ a : Fin d, F a i * F a j| ≤ μ) :
    ((M : ℝ) - (d : ℝ)) / ((d : ℝ) * ((M : ℝ) - 1)) ≤ μ ^ 2 := by
  let G : Matrix (Fin M) (Fin M) ℝ := Fᵀ * F
  let S : Matrix (Fin d) (Fin d) ℝ := F * Fᵀ
  have htr_eq : (G * G).trace = (S * S).trace := by
    have hcf := VerificationKernel.Mechanics.Recovered.CouplingGauge.coupling_fro M M d Fᵀ F
    simpa [G, S, Matrix.transpose_mul, Matrix.transpose_transpose] using hcf
  have htrS : S.trace = (M : ℝ) := by
    simp only [S, Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply]
    rw [Finset.sum_comm]
    simp_rw [← sq, hunit]; simp
  have htrS2_ge_diag : ∑ a : Fin d, (S a a) ^ 2 ≤ (S * S).trace := by
    refine Finset.sum_le_sum fun a _ => ?_
    have hsym : ∀ b, S b a = S a b := fun b => by
      simp only [S, Matrix.mul_apply, Matrix.transpose_apply]
      exact Finset.sum_congr rfl fun _ _ => mul_comm _ _
    simpa [Matrix.mul_apply, sq] using Finset.single_le_sum
      (f := fun b => S a b * S b a) (fun b _ => by rw [hsym b, ← sq]; exact sq_nonneg _)
      (Finset.mem_univ a)
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  have hdiag_cs : ((M : ℝ) ^ 2) / (d : ℝ) ≤ ∑ a : Fin d, (S a a) ^ 2 := by
    rw [div_le_iff₀ hd_pos]
    have hcs := sq_sum_le_card_mul_sum_sq (s := (Finset.univ : Finset (Fin d))) (f := fun a => S a a)
    have hsum_eq : ∑ a : Fin d, S a a = (M : ℝ) := htrS
    rw [hsum_eq, Finset.card_univ, Fintype.card_fin, mul_comm] at hcs
    exact hcs
  have htrG2 : (G * G).trace = (M : ℝ) + ∑ i : Fin M, ∑ j ∈ Finset.univ.erase i, (G i j) ^ 2 := by
    have hG_sym : ∀ i j, G j i = G i j := fun i j => by
      simp only [G, Matrix.mul_apply, Matrix.transpose_apply]
      exact Finset.sum_congr rfl fun _ _ => mul_comm _ _
    have hG_diag : ∀ i, G i i = 1 := fun i => by
      simp only [G, Matrix.mul_apply, Matrix.transpose_apply, ← sq]; exact hunit i
    simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply]
    have hsplit : ∀ i : Fin M, ∑ j : Fin M, G i j * G j i =
        1 + ∑ j ∈ Finset.univ.erase i, (G i j) ^ 2 := fun i => by
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i), hG_diag i, mul_one]
      congr 1; exact Finset.sum_congr rfl fun j _ => by rw [hG_sym i j, sq]
    simp_rw [hsplit, Finset.sum_add_distrib]; simp
  have hoff_le : ∑ i : Fin M, ∑ j ∈ Finset.univ.erase i, (G i j) ^ 2 ≤
      (M : ℝ) * ((M : ℝ) - 1) * μ ^ 2 := by
    have hM1 : 1 ≤ M := by omega
    calc ∑ i : Fin M, ∑ j ∈ Finset.univ.erase i, (G i j) ^ 2
        ≤ ∑ i : Fin M, ∑ _j ∈ Finset.univ.erase i, μ ^ 2 :=
          Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j hj => by
            have habs : |G i j| ≤ μ := by
              simpa [G, Matrix.mul_apply, Matrix.transpose_apply] using
                hcoh i j (Finset.mem_erase.mp hj).1.symm
            rw [← sq_abs]; exact sq_le_sq' (by linarith [abs_nonneg (G i j)]) habs
      _ = (M : ℝ) * ((M : ℝ) - 1) * μ ^ 2 := by
          simp [Finset.card_erase_of_mem, Nat.cast_sub hM1, mul_assoc]
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr (by omega)
  have hM1_pos : (0 : ℝ) < (M : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (M : ℝ) := by exact_mod_cast (show 2 ≤ M by omega)
    linarith
  have hcomb : ((M : ℝ) ^ 2) / (d : ℝ) ≤ (M : ℝ) + (M : ℝ) * ((M : ℝ) - 1) * μ ^ 2 := by
    linarith [hdiag_cs, htrS2_ge_diag, htr_eq, htrG2, hoff_le]
  have hmul_d : (M : ℝ) ^ 2 ≤ (d : ℝ) * ((M : ℝ) + (M : ℝ) * ((M : ℝ) - 1) * μ ^ 2) := by
    rwa [div_le_iff₀ hd_pos, mul_comm] at hcomb
  rw [div_le_iff₀ (mul_pos hd_pos hM1_pos)]
  exact le_of_mul_le_mul_left (by linarith) hM_pos

/-- **Welch Oversubscription Sparsity Ceiling:** -/
theorem sae_welch_sparsity_ceiling {d M k : ℕ} (hd : 0 < d) (hdM : d < M) (hk : 1 ≤ k)
    (F : Matrix (Fin d) (Fin M) ℝ) {μ c_min c_max : ℝ}
    (hunit : ∀ j : Fin M, ∑ a : Fin d, (F a j) ^ 2 = 1)
    (hcoh : ∀ i j : Fin M, i ≠ j → |∑ a : Fin d, F a i * F a j| ≤ μ)
    (hcmax : 0 < c_max) (hthresh : (2 * (k : ℝ) - 1) * μ * c_max < c_min) :
    (2 * (k : ℝ) - 1) * Real.sqrt (((M : ℝ) - (d : ℝ)) / ((d : ℝ) * ((M : ℝ) - 1))) <
      c_min / c_max := by
  have hμ_nn : 0 ≤ μ := le_trans (abs_nonneg _) (hcoh ⟨0, by omega⟩ ⟨1, by omega⟩ (by simp))
  have hsqrt_le : Real.sqrt (((M : ℝ) - (d : ℝ)) / ((d : ℝ) * ((M : ℝ) - 1))) ≤ μ :=
    (Real.sqrt_le_sqrt (welch_coherence_sq_ge hd hdM F hunit hcoh)).trans_eq (Real.sqrt_sq hμ_nn)
  have h2k_pos : (0 : ℝ) < 2 * (k : ℝ) - 1 := by
    have : (1 : ℝ) ≤ (k : ℝ) := Nat.one_le_cast.mpr hk
    linarith
  exact lt_of_le_of_lt (mul_le_mul_of_nonneg_left hsqrt_le h2k_pos.le)
    ((lt_div_iff₀ hcmax).mpr hthresh)

end SharpnessAndWelch

/-! ### 4. Algebraic Feature-Absorption Theorem (`Chanin et al. 2409.14507`) -/

section FeatureAbsorption

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Absorbed activation `a_abs = ‖a_p • d_p + a_c • d_c‖`. -/
noncomputable def absorbedAct (a_p a_c : ℝ) (d_p d_c : E) : ℝ :=
  ‖a_p • d_p + a_c • d_c‖

/-- Absorbed unit dictionary atom `d_abs = (a_abs)⁻¹ • (a_p • d_p + a_c • d_c)`. -/
noncomputable def absorbedAtom (a_p a_c : ℝ) (d_p d_c : E) : E :=
  (absorbedAct a_p a_c d_p d_c)⁻¹ • (a_p • d_p + a_c • d_c)

/-- For unit vectors, `⟨d_p, d_c⟩ < 1` is equivalent to `d_p ≠ d_c`. -/
theorem inner_lt_one_iff_ne_of_unit {d_p d_c : E} (hp : ‖d_p‖ = 1) (hc : ‖d_c‖ = 1) :
    inner ℝ d_p d_c < 1 ↔ d_p ≠ d_c := by
  have hnorm_sub : ‖d_p - d_c‖ ^ 2 = 2 * (1 - inner ℝ d_p d_c) := by
    rw [norm_sub_sq_real, hp, hc]; ring
  exact ⟨fun hlt hEq => by subst hEq; rw [real_inner_self_eq_norm_sq, hp] at hlt; linarith,
    fun hne => by
      have : 0 < ‖d_p - d_c‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr (sub_ne_zero.mpr hne))
      linarith⟩

/-- **Exact Squared `L₁`-vs-Absorbed Gap Identity:**
`(a_p + a_c)² - ‖a_p • d_p + a_c • d_c‖² = 2 a_p a_c (1 - ⟨d_p, d_c⟩)`. -/
theorem absorbed_sq_gap_identity {d_p d_c : E} (hp : ‖d_p‖ = 1) (hc : ‖d_c‖ = 1) (a_p a_c : ℝ) :
    (a_p + a_c) ^ 2 - (absorbedAct a_p a_c d_p d_c) ^ 2 =
      2 * a_p * a_c * (1 - inner ℝ d_p d_c) := by
  unfold absorbedAct
  rw [norm_add_sq_real, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, hp, hc,
    mul_one, mul_one, sq_abs, sq_abs, real_inner_smul_left, real_inner_smul_right]
  ring

/-- Non-antipodal co-occurring unit atoms have strictly positive absorbed activation. -/
theorem absorbedAct_pos_of_inner_gt_neg_one {d_p d_c : E} (hp : ‖d_p‖ = 1) (hc : ‖d_c‖ = 1)
    {a_p a_c : ℝ} (hap : 0 < a_p) (hac : 0 < a_c) (hgt : -1 < inner ℝ d_p d_c) :
    0 < absorbedAct a_p a_c d_p d_c := by
  have hsq : 0 < (absorbedAct a_p a_c d_p d_c) ^ 2 := by
    have hid := absorbed_sq_gap_identity hp hc a_p a_c
    have hgt' : 0 < 1 + inner ℝ d_p d_c := by linarith
    nlinarith [sq_nonneg (a_p - a_c), mul_pos hap hac]
  exact (norm_nonneg (a_p • d_p + a_c • d_c)).lt_of_ne' (sq_pos_iff.mp hsq)

/-- Unit norm of the absorbed atom whenever `0 < a_abs`. -/
theorem absorbedAtom_norm_eq_one {d_p d_c : E} {a_p a_c : ℝ}
    (hpos : 0 < absorbedAct a_p a_c d_p d_c) :
    ‖absorbedAtom a_p a_c d_p d_c‖ = 1 := by
  unfold absorbedAtom
  unfold absorbedAct at hpos ⊢
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hpos), inv_mul_cancel₀ hpos.ne']

/-- **Zero Reconstruction Error:** `a_abs • d_abs = a_p • d_p + a_c • d_c` identically. -/
theorem absorbed_zero_reconstruction_error {d_p d_c : E} {a_p a_c : ℝ}
    (hpos : 0 < absorbedAct a_p a_c d_p d_c) :
    absorbedAct a_p a_c d_p d_c • absorbedAtom a_p a_c d_p d_c = a_p • d_p + a_c • d_c := by
  unfold absorbedAtom
  rw [smul_smul, mul_inv_cancel₀ hpos.ne', one_smul]

/-- **Strict `L₁` Absorption Gap:** `a_abs < a_p + a_c` whenever `⟨d_p, d_c⟩ < 1` and `a_p, a_c > 0`. -/
theorem strict_l1_absorption_gap {d_p d_c : E} (hp : ‖d_p‖ = 1) (hc : ‖d_c‖ = 1)
    (hlt : inner ℝ d_p d_c < 1) {a_p a_c : ℝ} (hap : 0 < a_p) (hac : 0 < a_c) :
    absorbedAct a_p a_c d_p d_c < a_p + a_c := by
  have hid := absorbed_sq_gap_identity hp hc a_p a_c
  have hsq_lt : (absorbedAct a_p a_c d_p d_c) ^ 2 < (a_p + a_c) ^ 2 := by
    nlinarith [mul_pos hap hac]
  have hnn : 0 ≤ absorbedAct a_p a_c d_p d_c := norm_nonneg _
  have hsqrt := Real.sqrt_lt_sqrt (sq_nonneg _) hsq_lt
  rwa [Real.sqrt_sq hnn, Real.sqrt_sq (by linarith)] at hsqrt

/-- Exact quantitative `L₁` savings formula. -/
theorem strict_l1_absorption_gap_exact {d_p d_c : E} (hp : ‖d_p‖ = 1) (hc : ‖d_c‖ = 1)
    {a_p a_c : ℝ} (hap : 0 < a_p) (hac : 0 < a_c) :
    (a_p + a_c) - absorbedAct a_p a_c d_p d_c =
      2 * a_p * a_c * (1 - inner ℝ d_p d_c) / ((a_p + a_c) + absorbedAct a_p a_c d_p d_c) := by
  have hnn : 0 ≤ absorbedAct a_p a_c d_p d_c := norm_nonneg _
  have hden_pos : 0 < (a_p + a_c) + absorbedAct a_p a_c d_p d_c := by linarith
  rw [eq_div_iff hden_pos.ne']
  linarith [absorbed_sq_gap_identity hp hc a_p a_c]

/-- **Algebraic Feature-Absorption Theorem (`Chanin et al. 2409.14507`):**
At zero reconstruction error, the single absorbed unit atom strictly beats clean parent–child
splitting on both `L₀` (`1 < 2`) and `L₁` (`a_abs < a_p + a_c`). -/
theorem feature_absorption_strictly_dominates_l0_and_l1 {d_p d_c : E} (hp : ‖d_p‖ = 1)
    (hc : ‖d_c‖ = 1) (hgt : -1 < inner ℝ d_p d_c) (hlt : inner ℝ d_p d_c < 1)
    {a_p a_c lam0 lam1 : ℝ} (hap : 0 < a_p) (hac : 0 < a_c)
    (hl0 : 0 ≤ lam0) (hl1 : 0 ≤ lam1) (hlpos : 0 < lam0 + lam1) :
    ‖absorbedAtom a_p a_c d_p d_c‖ = 1 ∧
      absorbedAct a_p a_c d_p d_c • absorbedAtom a_p a_c d_p d_c = a_p • d_p + a_c • d_c ∧
      absorbedAct a_p a_c d_p d_c < a_p + a_c ∧
      lam0 * 1 + lam1 * absorbedAct a_p a_c d_p d_c < lam0 * 2 + lam1 * (a_p + a_c) := by
  have hpos := absorbedAct_pos_of_inner_gt_neg_one hp hc hap hac hgt
  have hl1_lt := strict_l1_absorption_gap hp hc hlt hap hac
  refine ⟨absorbedAtom_norm_eq_one hpos, absorbed_zero_reconstruction_error hpos, hl1_lt, ?_⟩
  rcases eq_or_lt_of_le hl0 with rfl | hl0_pos
  · nlinarith
  · nlinarith

/-- **Multi-Atom Hierarchical Absorption Corollary:** -/
theorem multi_atom_l1_absorption_strict {ι : Type*} [DecidableEq ι] {D : ι → E} {S : Finset ι}
    {a : ι → ℝ} (hunit : ∀ i ∈ S, ‖D i‖ = 1) (ha : ∀ i ∈ S, 0 < a i)
    {p q : ι} (hp : p ∈ S) (hq : q ∈ S) (hdne : D p ≠ D q) :
    ‖∑ i ∈ S, a i • D i‖ < ∑ i ∈ S, a i := by
  have hq_mem : q ∈ S.erase p := Finset.mem_erase.mpr ⟨fun h => hdne (h ▸ rfl), hq⟩
  let T : Finset ι := (S.erase p).erase q
  rw [← Finset.add_sum_erase _ _ hp, ← Finset.add_sum_erase _ _ hq_mem, ← add_assoc,
    ← Finset.add_sum_erase _ _ hp, ← Finset.add_sum_erase _ _ hq_mem, ← add_assoc]
  have hlt_pair : ‖a p • D p + a q • D q‖ < a p + a q :=
    strict_l1_absorption_gap (hunit p hp) (hunit q hq)
      ((inner_lt_one_iff_ne_of_unit (hunit p hp) (hunit q hq)).mpr hdne) (ha p hp) (ha q hq)
  have hrest_le : ‖∑ i ∈ T, a i • D i‖ ≤ ∑ i ∈ T, a i :=
    (norm_sum_le _ _).trans_eq (Finset.sum_congr rfl fun i hi => by
      have hiS : i ∈ S := (Finset.mem_erase.mp (Finset.mem_erase.mp hi).2).2
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (ha i hiS), hunit i hiS, mul_one])
  exact (norm_add_le _ _).trans_lt (add_lt_add_of_lt_of_le hlt_pair hrest_le)

end FeatureAbsorption

end AtlasWhitebox.Superposition.SAEFeatureRecoveryObstruction
