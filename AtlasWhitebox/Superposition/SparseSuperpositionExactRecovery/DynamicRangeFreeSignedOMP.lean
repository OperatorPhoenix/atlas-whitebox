import Mathlib
import VerificationKernel.Kernel.Decisions.ContrastRead
import AtlasWhitebox.Superposition.SparseSuperpositionExactRecovery.GramDebiasing

/-!
# Dynamic-Range-Free Signed Orthogonal Matching Pursuit (`GramDebiasing` × `ContrastRead`)

Eliminates the `c_max / c_min` dynamic-range bottleneck of one-shot JumpReLU thresholding
(`jumprelu_dynamic_range_window_iff`: `(2 |S| - 1) μ (c_max / c_min) < 1`) by pairing
iterative Stage-2 Gram-inverse projection (`GramDebiasing`) with one-atom least-squares
projection (`VerificationKernel.Kernel.Decisions.ContrastRead`).

## Main Results
1. **Exact `ContrastRead` Bridge:** `debiasedCoeff_singleton_eq_contrastRead_alpha`,
   `gramResidual_singleton_eq_contrastRead`, `gramResidual_singleton_norm_sq_drop`, and
   the per-step residual energy decrease `gramResidual_insert_norm_sq_drop`.
2. **Exact Zero-Residual Characterization & Missed-Support Energy Sandwiches:**
   `gramResidual_zero_iff_support_subset`, `gramResidual_missed_support_energy_lower`, and
   `gramResidual_missed_support_energy_upper`.
3. **Dynamic-Range-Free Correlation Gap:** `gramResidual_missed_debias_coeff_bound`,
   `gramResidual_missed_debias_abs_le_max`, `omp_residual_correlation_gap_at_max`, and
   `omp_residual_correlation_gap` under the sharp condition `(2 |S| - 1) μ < 1` (independent
   of `c_max / c_min` and sign pattern).
4. **Exact `|S|`-Step Signed OMP Recovery (Arbitrary Tie-Breaking & Arbitrary Dynamic Range):**
   `omp_exact_support_recovery`, `omp_exact_coeff_recovery_on`, `omp_exact_coeff_recovery_off`,
   `omp_exact_full_coeff_recovery`, `omp_exact_residual_zero`,
   `omp_residual_ne_zero_before_support`, `omp_step_strict_energy_decrease`,
   `exists_valid_omp_selector`, and `jumprelu_window_empty_above_dynamic_range`.

Extent: pure `NO DATA` / `law`.
-/

namespace AtlasWhitebox.Superposition.SparseSuperpositionExactRecovery

set_option autoImplicit false

open scoped BigOperators Matrix
open Finset
open AtlasWhitebox.Superposition.SAEFeatureRecoveryObstruction
open VerificationKernel.Mechanics.Recovered

section DynamicRangeFreeSignedOMP

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*}

/-! ### 1. Definitions: Gram Residual & Greedy Signed OMP -/

/-- Orthogonal projection residual after Stage-2 Gram-inverse debiasing on support `K`:
`r_K(y) = y - D_K (G_K⁻¹ D_Kᵀ y)`. -/
noncomputable def gramResidual [DecidableEq ι] (D : ι → E) (K : Finset ι) (y : E) : E :=
  y - sparseSignal D K (debiasedCoeff D K y)

/-- Any tie-breaking-free greedy signed-OMP selection rule: chooses an atom maximizing
absolute correlation `|⟨D_j, r⟩|` with the current residual `r`. -/
def IsValidOMPSelector [Fintype ι] (D : ι → E) (sel : E → ι) : Prop :=
  ∀ (r : E) (j : ι), |inner ℝ (D j) r| ≤ |inner ℝ (D (sel r)) r|

/-- One step of signed Orthogonal Matching Pursuit: adjoin the atom chosen by `sel` on the
current Gram-debiased residual `gramResidual D K y`. -/
noncomputable def ompStep [DecidableEq ι] (D : ι → E) (sel : E → ι) (y : E) (K : Finset ι) :
    Finset ι :=
  insert (sel (gramResidual D K y)) K

/-- `t`-step signed Orthogonal Matching Pursuit support starting from `∅`. -/
noncomputable def ompSupport [DecidableEq ι] (D : ι → E) (sel : E → ι) (y : E) (t : ℕ) :
    Finset ι :=
  (ompStep D sel y)^[t] ∅

/-- Non-vacuity: every finite nonempty dictionary admits a valid greedy signed-OMP selector. -/
theorem exists_valid_omp_selector [Fintype ι] [Nonempty ι] (D : ι → E) :
    ∃ sel : E → ι, IsValidOMPSelector D sel := by
  classical
  have hne : (Finset.univ : Finset ι).Nonempty := Finset.univ_nonempty
  refine ⟨fun r => Classical.choose (Finset.exists_max_image Finset.univ (fun j => |inner ℝ (D j) r|) hne),
    fun r j => (Classical.choose_spec (Finset.exists_max_image Finset.univ
      (fun j => |inner ℝ (D j) r|) hne)).2 j (Finset.mem_univ j)⟩

/-! ### 2. Basic Residual Properties & Exact `ContrastRead` Bridge -/

theorem gramResidual_empty [DecidableEq ι] (D : ι → E) (y : E) :
    gramResidual D ∅ y = y := by
  simp [gramResidual, sparseSignal]

theorem debiasedCoeff_add [DecidableEq ι] (D : ι → E) (K : Finset ι) (y₁ y₂ : E) (i : ι) :
    debiasedCoeff D K (y₁ + y₂) i = debiasedCoeff D K y₁ i + debiasedCoeff D K y₂ i := by
  by_cases hi : i ∈ K
  · simp only [debiasedCoeff, hi, ↓reduceDIte, debiasedOn, corrOn_add, Matrix.mulVec_add,
      Pi.add_apply]
  · simp [debiasedCoeff, hi]

theorem gramResidual_add [DecidableEq ι] (D : ι → E) (K : Finset ι) (y₁ y₂ : E) :
    gramResidual D K (y₁ + y₂) = gramResidual D K y₁ + gramResidual D K y₂ := by
  unfold gramResidual sparseSignal
  have hsum :
      ∑ l ∈ K, debiasedCoeff D K (y₁ + y₂) l • D l =
        (∑ l ∈ K, debiasedCoeff D K y₁ l • D l) + ∑ l ∈ K, debiasedCoeff D K y₂ l • D l := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun l _ => by rw [debiasedCoeff_add, add_smul]
  rw [hsum]
  abel

/-- Normal equations restated directly for `gramResidual`. -/
theorem gramResidual_orthogonal [DecidableEq ι] {D : ι → E} {μ : ℝ} (K : Finset ι) (y : E)
    (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ)
    (hdom : ((K.card - 1 : ℕ) : ℝ) * μ < 1) {i : ι} (hi : i ∈ K) :
    inner ℝ (D i) (gramResidual D K y) = 0 :=
  gram_debiasing_normal_equations K y hunit hcoh hdom i hi

/-- **Exact Singleton `GramDebiasing` ↔ `ContrastRead.alpha` Identity:**
For any dictionary atom `D i₀` (unit, non-unit, or even zero), the 1-atom Gram-debiased
coefficient on `{i₀}` equals `ContrastRead.alpha y (D i₀) = ⟨y, D i₀⟩ / ‖D i₀‖²`. -/
theorem debiasedCoeff_singleton_eq_contrastRead_alpha [DecidableEq ι] (D : ι → E) (i₀ : ι) (y : E) :
    debiasedCoeff D {i₀} y i₀ = ContrastRead.alpha y (D i₀) := by
  have hmem : i₀ ∈ ({i₀} : Finset ι) := Finset.mem_singleton_self i₀
  simp only [debiasedCoeff, hmem, ↓reduceDIte, debiasedOn]
  by_cases h0 : D i₀ = 0
  · have hcorr : corrOn D {i₀} y = 0 := by
      funext a
      have ha : a.1 = i₀ := Finset.mem_singleton.mp a.2
      simp [corrOn, ha, h0]
    rw [hcorr, Matrix.mulVec_zero, Pi.zero_apply, h0, ContrastRead.alpha, inner_zero_right, zero_div]
  · have hnorm_ne : ‖D i₀‖ ^ 2 ≠ 0 := pow_ne_zero 2 (norm_ne_zero_iff.mpr h0)
    let B : Matrix ({i₀} : Finset ι) ({i₀} : Finset ι) ℝ := fun _ _ => (‖D i₀‖ ^ 2)⁻¹
    have hmul : subGram D {i₀} * B = 1 := by
      ext a b
      have ha : a.1 = i₀ := Finset.mem_singleton.mp a.2
      have hb : b.1 = i₀ := Finset.mem_singleton.mp b.2
      have hab : a = b := Subtype.ext (ha.trans hb.symm)
      subst hab
      rw [Matrix.mul_apply, Matrix.one_apply_eq]
      have huniv : (Finset.univ : Finset ({i₀} : Finset ι)) = {a} := by
        ext k
        simp only [Finset.mem_univ, Finset.mem_singleton, true_iff]
        exact Subtype.ext ((Finset.mem_singleton.mp k.2).trans ha.symm)
      rw [huniv, Finset.sum_singleton]
      simp only [subGram, B, ha, real_inner_self_eq_norm_sq]
      exact mul_inv_cancel₀ hnorm_ne
    have hinv : (subGram D {i₀})⁻¹ = B := Matrix.inv_eq_right_inv hmul
    rw [hinv]
    simp only [Matrix.mulVec, dotProduct, B]
    have huniv : (Finset.univ : Finset ({i₀} : Finset ι)) = {⟨i₀, hmem⟩} := by
      ext k
      simp only [Finset.mem_univ, Finset.mem_singleton, true_iff]
      exact Subtype.ext (Finset.mem_singleton.mp k.2)
    rw [huniv, Finset.sum_singleton]
    simp only [corrOn, ContrastRead.alpha, real_inner_comm (D i₀) y, div_eq_inv_mul]

/-- **Exact Singleton Residual Bridge to `ContrastRead`:**
`gramResidual D {i₀} y = y - ContrastRead.alpha y (D i₀) • D i₀`. -/
theorem gramResidual_singleton_eq_contrastRead [DecidableEq ι] (D : ι → E) (i₀ : ι) (y : E) :
    gramResidual D {i₀} y = y - ContrastRead.alpha y (D i₀) • D i₀ := by
  simp only [gramResidual, sparseSignal, Finset.sum_singleton,
    debiasedCoeff_singleton_eq_contrastRead_alpha]

/-- **Exact Singleton Energy Drop (`ContrastRead.ols_excess` Bridge):**
`‖gramResidual D {i₀} y‖² = ‖y‖² - (ContrastRead.alpha y (D i₀))² ‖D i₀‖²`. -/
theorem gramResidual_singleton_norm_sq_drop [DecidableEq ι] (D : ι → E) (i₀ : ι) (y : E) :
    ‖gramResidual D {i₀} y‖ ^ 2 =
      ‖y‖ ^ 2 - (ContrastRead.alpha y (D i₀)) ^ 2 * ‖D i₀‖ ^ 2 := by
  rw [gramResidual_singleton_eq_contrastRead]
  have hex := ContrastRead.ols_excess y (D i₀) 0
  simp only [zero_smul, sub_zero, zero_sub, neg_sq] at hex
  linarith

/-- **Per-Step Residual Energy Drop (`ContrastRead.ols_excess` × `gram_debiasing_pythagorean_optimality`):**
Adjoining any unit atom `i ∉ K` drops squared residual energy by at least `⟨D_i, r_K⟩²`. -/
theorem gramResidual_insert_norm_sq_drop [DecidableEq ι] {D : ι → E} {μ : ℝ} (K : Finset ι) (y : E)
    {i : ι} (hi : i ∉ K) (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ)
    (hdom : (((insert i K).card - 1 : ℕ) : ℝ) * μ < 1) :
    ‖gramResidual D (insert i K) y‖ ^ 2 ≤
      ‖gramResidual D K y‖ ^ 2 - (inner ℝ (D i) (gramResidual D K y)) ^ 2 := by
  let rK := gramResidual D K y
  let α := ContrastRead.alpha rK (D i)
  let w : ι → ℝ := fun l => if l = i then α else debiasedCoeff D K y l
  have hsig : sparseSignal D (insert i K) w =
      α • D i + sparseSignal D K (debiasedCoeff D K y) := by
    unfold sparseSignal
    rw [Finset.sum_insert hi]
    simp only [w, ↓reduceIte]
    congr 1
    exact Finset.sum_congr rfl fun l hl => by
      have hne : l ≠ i := fun hEq => hi (hEq ▸ hl)
      simp [hne]
  have hdiff : y - sparseSignal D (insert i K) w = rK - α • D i := by
    rw [hsig]
    simp only [rK, gramResidual]
    abel
  have hpyth := gram_debiasing_pythagorean_optimality (insert i K) y w hunit hcoh hdom
  have hle : ‖gramResidual D (insert i K) y‖ ^ 2 ≤ ‖rK - α • D i‖ ^ 2 := by
    have hnn : 0 ≤ ‖sparseSignal D (insert i K)
        (fun l => w l - debiasedCoeff D (insert i K) y l)‖ ^ 2 := sq_nonneg _
    rw [hdiff] at hpyth
    change ‖y - sparseSignal D (insert i K) (debiasedCoeff D (insert i K) y)‖ ^ 2 ≤ _
    linarith
  have hex := ContrastRead.ols_excess rK (D i) 0
  simp only [zero_smul, sub_zero, zero_sub, neg_sq] at hex
  have hα : α = inner ℝ (D i) rK := by
    simp [α, ContrastRead.alpha, hunit i, real_inner_comm]
  have heq : ‖rK - α • D i‖ ^ 2 = ‖rK‖ ^ 2 - (inner ℝ (D i) rK) ^ 2 := by
    have h1 : ‖D i‖ ^ 2 = 1 := by rw [hunit i]; norm_num
    rw [h1, mul_one] at hex
    rw [← hα]
    linarith
  exact hle.trans heq.le

/-! ### 3. Zero-Residual Characterization & Missed-Support Energy Sandwiches -/

private theorem dom_of_subset {S T : Finset ι} {μ : ℝ} (hST : S ⊆ T) (hμ : 0 ≤ μ)
    (hdom : ((T.card - 1 : ℕ) : ℝ) * μ < 1) :
    ((S.card - 1 : ℕ) : ℝ) * μ < 1 := by
  have hcard : ((S.card - 1 : ℕ) : ℝ) ≤ ((T.card - 1 : ℕ) : ℝ) :=
    Nat.cast_le.mpr (Nat.sub_le_sub_right (Finset.card_le_card hST) 1)
  nlinarith

private theorem sparseSignal_split [DecidableEq ι] (D : ι → E) {S K : Finset ι} (hKS : K ⊆ S)
    (c : ι → ℝ) :
    sparseSignal D S c = sparseSignal D K c + sparseSignal D (S \ K) c := by
  unfold sparseSignal
  have hunion : K ∪ (S \ K) = S := Finset.union_sdiff_of_subset hKS
  have hdisj : Disjoint K (S \ K) := disjoint_sdiff_self_right
  rw [← hunion, Finset.sum_union hdisj, hunion]

/-- On any superset `K ⊇ S`, Gram-debiased residual vanishes identically. -/
theorem gramResidual_eq_zero_of_subset [DecidableEq ι] {D : ι → E} {μ : ℝ} {S K : Finset ι}
    (hSK : S ⊆ K) (c : ι → ℝ) (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ)
    (hdomK : ((K.card - 1 : ℕ) : ℝ) * μ < 1) :
    gramResidual D K (sparseSignal D S c) = 0 := by
  let c_ext : ι → ℝ := fun i => if i ∈ S then c i else 0
  have hsig : sparseSignal D S c = sparseSignal D K c_ext := by
    unfold sparseSignal
    rw [← Finset.sum_subset hSK (fun i _ hi => by simp [c_ext, hi])]
    exact Finset.sum_congr rfl fun i hi => by simp [c_ext, hi]
  rw [hsig, gramResidual, (gram_debiasing_exact_recovery K c_ext hunit hcoh hdomK).2.2, sub_self]

/-- For `K ⊆ S`, `gramResidual D K (sparseSignal D S c)` depends only on the missed support `S \ K`:
the already-selected atoms `K` cancel out completely by Gram-debiasing exactness. -/
theorem gramResidual_eq_missed_support [DecidableEq ι] {D : ι → E} {μ : ℝ} {S K : Finset ι}
    (hKS : K ⊆ S) (c : ι → ℝ) (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ)
    (hdomK : ((K.card - 1 : ℕ) : ℝ) * μ < 1) :
    gramResidual D K (sparseSignal D S c) = gramResidual D K (sparseSignal D (S \ K) c) := by
  rw [sparseSignal_split D hKS c, gramResidual_add,
    gramResidual_eq_zero_of_subset Finset.Subset.rfl c hunit hcoh hdomK, zero_add]

/-- **Exact Zero-Residual Stopping Law:**
Under `(|S ∪ K| - 1) μ < 1` and nonzero active coefficients on `S`, the Gram-debiased residual
`gramResidual D K (sparseSignal D S c)` vanishes if and only if `S ⊆ K`. -/
theorem gramResidual_zero_iff_support_subset [DecidableEq ι] {D : ι → E} {μ : ℝ} (S K : Finset ι)
    (c : ι → ℝ) (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ) (hμ : 0 ≤ μ)
    (hdom : (((S ∪ K).card - 1 : ℕ) : ℝ) * μ < 1) (hc_nz : ∀ i ∈ S, c i ≠ 0) :
    gramResidual D K (sparseSignal D S c) = 0 ↔ S ⊆ K := by
  constructor
  · intro hzero i hi
    by_contra hiK
    let a_hat := debiasedCoeff D K (sparseSignal D S c)
    let d : ι → ℝ := fun l => (if l ∈ S then c l else 0) - (if l ∈ K then a_hat l else 0)
    have hsig_S : sparseSignal D S c = sparseSignal D (S ∪ K) (fun l => if l ∈ S then c l else 0) := by
      unfold sparseSignal
      rw [← Finset.sum_subset Finset.subset_union_left (fun l _ hl => by simp [hl])]
      exact Finset.sum_congr rfl fun l hl => by simp [hl]
    have hsig_K : sparseSignal D K a_hat =
        sparseSignal D (S ∪ K) (fun l => if l ∈ K then a_hat l else 0) := by
      unfold sparseSignal
      rw [← Finset.sum_subset Finset.subset_union_right (fun l _ hl => by simp [hl])]
      exact Finset.sum_congr rfl fun l hl => by simp [hl]
    have hsig_d : sparseSignal D (S ∪ K) d = gramResidual D K (sparseSignal D S c) := by
      rw [gramResidual]
      change sparseSignal D (S ∪ K) d = sparseSignal D S c - sparseSignal D K a_hat
      rw [hsig_S, hsig_K]
      unfold sparseSignal
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun l _ => by simp [d, sub_smul]
    have hgersh := (gram_submatrix_gershgorin_bounds (S ∪ K) d hunit hcoh).1
    rw [hsig_d, hzero, norm_zero, zero_pow two_ne_zero] at hgersh
    have hsum_zero : ∑ l ∈ S ∪ K, (d l) ^ 2 = 0 :=
      le_antisymm (by nlinarith) (Finset.sum_nonneg fun _ _ => sq_nonneg _)
    have hdi_sq : (d i) ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun l _ => sq_nonneg (d l)).mp hsum_zero i
        (Finset.mem_union_left K hi)
    have hdi : d i = 0 := sq_eq_zero_iff.mp hdi_sq
    simp only [d, hi, hiK, ↓reduceIte, sub_zero] at hdi
    exact hc_nz i hi hdi
  · intro hSK
    exact gramResidual_eq_zero_of_subset hSK c hunit hcoh
      (dom_of_subset Finset.subset_union_right hμ hdom)

/-- **Missed-Support Energy Lower Sandwich:**
For `K ⊆ S` with `(|S| - 1) μ < 1`,
`(1 - (|S| - 1) μ) ∑_{j ∈ S \ K} c_j² ≤ ‖gramResidual D K (sparseSignal D S c)‖²`. -/
theorem gramResidual_missed_support_energy_lower [DecidableEq ι] {D : ι → E} {μ : ℝ}
    {S K : Finset ι} (hKS : K ⊆ S) (c : ι → ℝ)
    (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ)
    (hdom : ((S.card - 1 : ℕ) : ℝ) * μ < 1) :
    (1 - ((S.card - 1 : ℕ) : ℝ) * μ) * (∑ j ∈ S \ K, (c j) ^ 2) ≤
      ‖gramResidual D K (sparseSignal D S c)‖ ^ 2 := by
  let a_hat := debiasedCoeff D K (sparseSignal D S c)
  let e : ι → ℝ := fun l => c l - if l ∈ K then a_hat l else 0
  have hsig_K : sparseSignal D K a_hat = sparseSignal D S (fun l => if l ∈ K then a_hat l else 0) := by
    unfold sparseSignal
    rw [← Finset.sum_subset hKS (fun l _ hl => by simp [hl])]
    exact Finset.sum_congr rfl fun l hl => by simp [hl]
  have hres_eq : gramResidual D K (sparseSignal D S c) = sparseSignal D S e := by
    rw [gramResidual, hsig_K]
    unfold sparseSignal
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun l _ => by simp [e, sub_smul]
  have hsum_le : ∑ j ∈ S \ K, (c j) ^ 2 ≤ ∑ l ∈ S, (e l) ^ 2 := by
    calc ∑ j ∈ S \ K, (c j) ^ 2
        = ∑ j ∈ S \ K, (e j) ^ 2 := Finset.sum_congr rfl fun j hj => by
            have hjK : j ∉ K := (Finset.mem_sdiff.mp hj).2
            simp [e, hjK]
      _ ≤ ∑ l ∈ S, (e l) ^ 2 :=
            Finset.sum_le_sum_of_subset_of_nonneg Finset.sdiff_subset fun _ _ _ => sq_nonneg _
  rw [hres_eq]
  exact le_trans
    (mul_le_mul_of_nonneg_left hsum_le (by linarith))
    (gram_submatrix_gershgorin_bounds S e hunit hcoh).1

/-- **Missed-Support Energy Upper Sandwich:**
For `K ⊆ S` with `0 ≤ μ` and `(|S| - 1) μ < 1`,
`‖gramResidual D K (sparseSignal D S c)‖² ≤ (1 + (|S \ K| - 1) μ) ∑_{j ∈ S \ K} c_j²`. -/
theorem gramResidual_missed_support_energy_upper [DecidableEq ι] {D : ι → E} {μ : ℝ}
    {S K : Finset ι} (hKS : K ⊆ S) (c : ι → ℝ)
    (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ) (hμ : 0 ≤ μ)
    (hdom : ((S.card - 1 : ℕ) : ℝ) * μ < 1) :
    ‖gramResidual D K (sparseSignal D S c)‖ ^ 2 ≤
      (1 + (((S \ K).card - 1 : ℕ) : ℝ) * μ) * (∑ j ∈ S \ K, (c j) ^ 2) := by
  have hdomK : ((K.card - 1 : ℕ) : ℝ) * μ < 1 := dom_of_subset hKS hμ hdom
  have hpyth := gram_debiasing_pythagorean_optimality K (sparseSignal D S c) c hunit hcoh hdomK
  have hle_miss : ‖gramResidual D K (sparseSignal D S c)‖ ^ 2 ≤
      ‖sparseSignal D S c - sparseSignal D K c‖ ^ 2 := by
    have hnn : 0 ≤ ‖sparseSignal D K
        (fun i => c i - debiasedCoeff D K (sparseSignal D S c) i)‖ ^ 2 := sq_nonneg _
    change ‖sparseSignal D S c - sparseSignal D K (debiasedCoeff D K (sparseSignal D S c))‖ ^ 2 ≤ _
    linarith
  have hdiff : sparseSignal D S c - sparseSignal D K c = sparseSignal D (S \ K) c := by
    rw [sparseSignal_split D hKS c, add_sub_cancel_left]
  rw [hdiff] at hle_miss
  exact hle_miss.trans (gram_submatrix_gershgorin_bounds (S \ K) c hunit hcoh).2

/-! ### 4. Dynamic-Range-Free Correlation Gap & Exact `|S|`-Step Signed OMP Recovery -/

private theorem sum_abs_cross_le_local {D : ι → E} {T : Finset ι} {μ M : ℝ} {v : ι → ℝ} {i : ι}
    (hcoh : MutualCoherence D μ) (hv : ∀ l ∈ T, |v l| ≤ M) (hne : ∀ l ∈ T, i ≠ l) :
    ∑ l ∈ T, |v l * inner ℝ (D i) (D l)| ≤ (T.card : ℝ) * μ * M := by
  calc ∑ l ∈ T, |v l * inner ℝ (D i) (D l)|
      ≤ ∑ _l ∈ T, μ * M := Finset.sum_le_sum fun l hl => by
        rw [abs_mul, mul_comm]
        exact mul_le_mul (hcoh i l (hne l hl)) (hv l hl) (abs_nonneg _)
          (le_trans (abs_nonneg _) (hcoh i l (hne l hl)))
    _ = (T.card : ℝ) * μ * M := by simp [mul_assoc]

/-- **Uniform `ℓ_∞` Bound on Debiased Projection Coefficients of the Missed Support:**
For `K ⊆ S`, `|c l| ≤ M` on `S \ K`, and `(|K| - 1) μ < 1`, every coefficient `b_i` of
`debiasedCoeff D K (sparseSignal D (S \ K) c)` satisfies
`(1 - (|K| - 1) μ) |b_i| ≤ |S \ K| μ M`. -/
theorem gramResidual_missed_debias_coeff_bound [DecidableEq ι] {D : ι → E} {μ M : ℝ}
    {S K : Finset ι} (c : ι → ℝ) (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ)
    (hdomK : ((K.card - 1 : ℕ) : ℝ) * μ < 1) (hc : ∀ l ∈ S \ K, |c l| ≤ M)
    {i : ι} (hi : i ∈ K) :
    (1 - ((K.card - 1 : ℕ) : ℝ) * μ) *
        |debiasedCoeff D K (sparseSignal D (S \ K) c) i| ≤
      ((S \ K).card : ℝ) * μ * M := by
  let y_miss := sparseSignal D (S \ K) c
  let b := debiasedCoeff D K y_miss
  have hK_ne : K.Nonempty := ⟨i, hi⟩
  obtain ⟨i₀, hi₀, hmax⟩ := Finset.exists_max_image K (fun l => |b l|) hK_ne
  have hnorm_eq := gram_debiasing_normal_equations K y_miss hunit hcoh hdomK i₀ hi₀
  have hcorr_eq : inner ℝ (D i₀) (sparseSignal D K b) = inner ℝ (D i₀) y_miss := by
    rw [inner_sub_right] at hnorm_eq
    linarith
  rw [encoder_true_preact_eq K b hi₀ (hunit i₀)] at hcorr_eq
  have hbi₀_eq : b i₀ = inner ℝ (D i₀) y_miss -
      ∑ l ∈ K.erase i₀, b l * inner ℝ (D i₀) (D l) := by
    linarith
  have hi₀_not_miss : i₀ ∉ S \ K := fun h => (Finset.mem_sdiff.mp h).2 hi₀
  have hmiss_bd : |inner ℝ (D i₀) y_miss| ≤ ((S \ K).card : ℝ) * μ * M :=
    encoder_false_preact_abs_upper hcoh hc hi₀_not_miss
  have hoff_bd : |∑ l ∈ K.erase i₀, b l * inner ℝ (D i₀) (D l)| ≤
      ((K.card - 1 : ℕ) : ℝ) * μ * |b i₀| := by
    have h := le_trans (Finset.abs_sum_le_sum_abs _ _)
      (sum_abs_cross_le_local (T := K.erase i₀) (i := i₀) hcoh
        (fun l hl => hmax l (Finset.mem_erase.mp hl).2)
        (fun l hl => (Finset.mem_erase.mp hl).1.symm))
    rwa [Finset.card_erase_of_mem hi₀] at h
  have htri : |b i₀| ≤ |inner ℝ (D i₀) y_miss| +
      |∑ l ∈ K.erase i₀, b l * inner ℝ (D i₀) (D l)| := by
    rw [hbi₀_eq]
    exact abs_sub _ _
  have hbd_max : (1 - ((K.card - 1 : ℕ) : ℝ) * μ) * |b i₀| ≤ ((S \ K).card : ℝ) * μ * M := by
    nlinarith
  exact le_trans (mul_le_mul_of_nonneg_left (hmax i hi) (by linarith)) hbd_max

/-- **Key Dynamic-Range Contraction Lemma:**
Whenever `K ⊆ S`, `0 ≤ μ`, and `(|S| - 1) μ < 1`, projecting the missed signal
`sparseSignal D (S \ K) c` onto `K` never amplifies its `ℓ_∞` scale:
`|debiasedCoeff D K (sparseSignal D (S \ K) c) i| ≤ M` for all `i ∈ K`, where `M` bounds
`|c l|` on `S \ K` alone (completely independent of `|c|` on `K`!). -/
theorem gramResidual_missed_debias_abs_le_max [DecidableEq ι] {D : ι → E} {μ M : ℝ}
    {S K : Finset ι} (hKS : K ⊆ S) (c : ι → ℝ)
    (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ) (hμ : 0 ≤ μ)
    (hdomS : ((S.card - 1 : ℕ) : ℝ) * μ < 1)
    (hM : 0 ≤ M) (hc : ∀ l ∈ S \ K, |c l| ≤ M) {i : ι} (hi : i ∈ K) :
    |debiasedCoeff D K (sparseSignal D (S \ K) c) i| ≤ M := by
  have hdomK : ((K.card - 1 : ℕ) : ℝ) * μ < 1 := dom_of_subset hKS hμ hdomS
  have hbd := gramResidual_missed_debias_coeff_bound c hunit hcoh hdomK hc hi
  have hK_pos : 1 ≤ K.card := Finset.card_pos.mpr ⟨i, hi⟩
  have hcard_split : (S \ K).card + (K.card - 1) = S.card - 1 := by
    have hsdiff : (S \ K).card = S.card - K.card := by
      rw [Finset.card_sdiff, Finset.inter_eq_left.mpr hKS]
    have hKle : K.card ≤ S.card := Finset.card_le_card hKS
    omega
  have hcard_real : ((S \ K).card : ℝ) + ((K.card - 1 : ℕ) : ℝ) = ((S.card - 1 : ℕ) : ℝ) := by
    exact_mod_cast hcard_split
  have hcoeff_le : ((S \ K).card : ℝ) * μ ≤ 1 - ((K.card - 1 : ℕ) : ℝ) * μ := by
    nlinarith
  have hmul_le : (1 - ((K.card - 1 : ℕ) : ℝ) * μ) *
      |debiasedCoeff D K (sparseSignal D (S \ K) c) i| ≤
      (1 - ((K.card - 1 : ℕ) : ℝ) * μ) * M :=
    le_trans hbd (by
      rw [mul_assoc]
      nlinarith)
  exact le_of_mul_le_mul_left hmul_le (by linarith)

/-- **Lower Bound on Maximal Missed-Atom Residual Correlation:**
For any `K ⊆ S`, any maximizer `i_star ∈ S \ K` of `|c|` over `S \ K`, and `(|S| - 1) μ < 1`,
`(1 - (|S| - 1) μ) |c_{i_star}| ≤ |⟨D_{i_star}, r_K⟩|`. -/
theorem omp_residual_max_corr_lower [DecidableEq ι] {D : ι → E} {μ : ℝ} {S K : Finset ι}
    (hKS : K ⊆ S) (c : ι → ℝ) (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ) (hμ : 0 ≤ μ)
    (hdomS : ((S.card - 1 : ℕ) : ℝ) * μ < 1)
    {i_star : ι} (hi_star : i_star ∈ S \ K) (hmax : ∀ i ∈ S \ K, |c i| ≤ |c i_star|) :
    (1 - ((S.card - 1 : ℕ) : ℝ) * μ) * |c i_star| ≤
      |inner ℝ (D i_star) (gramResidual D K (sparseSignal D S c))| := by
  have hiS : i_star ∈ S := (Finset.mem_sdiff.mp hi_star).1
  have hi_not_K : i_star ∉ K := (Finset.mem_sdiff.mp hi_star).2
  have hdomK : ((K.card - 1 : ℕ) : ℝ) * μ < 1 := dom_of_subset hKS hμ hdomS
  let b := debiasedCoeff D K (sparseSignal D (S \ K) c)
  let e : ι → ℝ := fun l => if l ∈ K then -b l else c l
  have hrK_eq : gramResidual D K (sparseSignal D S c) = sparseSignal D S e := by
    rw [gramResidual_eq_missed_support hKS c hunit hcoh hdomK, gramResidual, sparseSignal_split D hKS e]
    have hK_part : sparseSignal D K e = -sparseSignal D K b := by
      unfold sparseSignal
      rw [← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl fun l hl => by simp [e, hl]
    have hSK_part : sparseSignal D (S \ K) e = sparseSignal D (S \ K) c := by
      unfold sparseSignal
      exact Finset.sum_congr rfl fun l hl => by
        have hlK : l ∉ K := (Finset.mem_sdiff.mp hl).2
        simp [e, hlK]
    rw [hK_part, hSK_part]
    abel
  have he_bd : ∀ l ∈ S, |e l| ≤ |c i_star| := fun l hl => by
    by_cases hlK : l ∈ K
    · simp only [e, hlK, ↓reduceIte, abs_neg]
      exact gramResidual_missed_debias_abs_le_max hKS c hunit hcoh hμ hdomS
        (abs_nonneg _) hmax hlK
    · simp only [e, hlK, ↓reduceIte]
      exact hmax l (Finset.mem_sdiff.mpr ⟨hl, hlK⟩)
  rw [hrK_eq, encoder_true_preact_eq S e hiS (hunit i_star)]
  have hei : e i_star = c i_star := by simp [e, hi_not_K]
  rw [hei]
  have hoff_bd : |∑ l ∈ S.erase i_star, e l * inner ℝ (D i_star) (D l)| ≤
      ((S.card - 1 : ℕ) : ℝ) * μ * |c i_star| := by
    have h := le_trans (Finset.abs_sum_le_sum_abs _ _)
      (sum_abs_cross_le_local (T := S.erase i_star) (i := i_star) hcoh
        (fun l hl => he_bd l (Finset.mem_erase.mp hl).2)
        (fun l hl => (Finset.mem_erase.mp hl).1.symm))
    rwa [Finset.card_erase_of_mem hiS] at h
  have hrev : |c i_star| - |∑ l ∈ S.erase i_star, e l * inner ℝ (D i_star) (D l)| ≤
      |c i_star + ∑ l ∈ S.erase i_star, e l * inner ℝ (D i_star) (D l)| := by
    have hsub := abs_sub_abs_le_abs_sub (c i_star)
      (-(∑ l ∈ S.erase i_star, e l * inner ℝ (D i_star) (D l)))
    rw [abs_neg, sub_neg_eq_add] at hsub
    exact hsub
  linarith

/-- **Dynamic-Range-Free Residual Correlation Gap (Pointwise Maximizer Form):**
For any `K ⊆ S`, any maximizer `i_star ∈ S \ K` of `|c|` over the missed support `S \ K`, and
any outside/already-selected index `j ∉ S \ K`, under `(2 |S| - 1) μ < 1` (with ZERO dependence
on `c_max / c_min` or coefficient signs!):
`|⟨D_j, r_K⟩| + (1 - (2 |S| - 1) μ) |c_{i_star}| ≤ |⟨D_{i_star}, r_K⟩|`. -/
theorem omp_residual_correlation_gap_at_max [DecidableEq ι] {D : ι → E} {μ : ℝ} {S K : Finset ι}
    (hKS : K ⊆ S) (c : ι → ℝ) (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ) (hμ : 0 ≤ μ)
    (hbound : (2 * (S.card : ℝ) - 1) * μ < 1)
    {i_star : ι} (hi_star : i_star ∈ S \ K) (hmax : ∀ i ∈ S \ K, |c i| ≤ |c i_star|)
    {j : ι} (hj : j ∉ S \ K) :
    |inner ℝ (D j) (gramResidual D K (sparseSignal D S c))| +
        (1 - (2 * (S.card : ℝ) - 1) * μ) * |c i_star| ≤
      |inner ℝ (D i_star) (gramResidual D K (sparseSignal D S c))| := by
  have hiS : i_star ∈ S := (Finset.mem_sdiff.mp hi_star).1
  have hS_pos : 1 ≤ S.card := Finset.card_pos.mpr ⟨i_star, hiS⟩
  have hS_sub : ((S.card - 1 : ℕ) : ℝ) = (S.card : ℝ) - 1 := by
    rw [Nat.cast_sub hS_pos, Nat.cast_one]
  have hdomS : ((S.card - 1 : ℕ) : ℝ) * μ < 1 := by
    have hS_ge1 : (1 : ℝ) ≤ (S.card : ℝ) := Nat.one_le_cast.mpr hS_pos
    rw [hS_sub]
    nlinarith
  have hdomK : ((K.card - 1 : ℕ) : ℝ) * μ < 1 := dom_of_subset hKS hμ hdomS
  have htrue_lower := omp_residual_max_corr_lower hKS c hunit hcoh hμ hdomS hi_star hmax
  let b := debiasedCoeff D K (sparseSignal D (S \ K) c)
  let e : ι → ℝ := fun l => if l ∈ K then -b l else c l
  have hrK_eq : gramResidual D K (sparseSignal D S c) = sparseSignal D S e := by
    rw [gramResidual_eq_missed_support hKS c hunit hcoh hdomK, gramResidual, sparseSignal_split D hKS e]
    have hK_part : sparseSignal D K e = -sparseSignal D K b := by
      unfold sparseSignal
      rw [← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl fun l hl => by simp [e, hl]
    have hSK_part : sparseSignal D (S \ K) e = sparseSignal D (S \ K) c := by
      unfold sparseSignal
      exact Finset.sum_congr rfl fun l hl => by
        have hlK : l ∉ K := (Finset.mem_sdiff.mp hl).2
        simp [e, hlK]
    rw [hK_part, hSK_part]
    abel
  have he_bd : ∀ l ∈ S, |e l| ≤ |c i_star| := fun l hl => by
    by_cases hlK : l ∈ K
    · simp only [e, hlK, ↓reduceIte, abs_neg]
      exact gramResidual_missed_debias_abs_le_max hKS c hunit hcoh hμ hdomS
        (abs_nonneg _) hmax hlK
    · simp only [e, hlK, ↓reduceIte]
      exact hmax l (Finset.mem_sdiff.mpr ⟨hl, hlK⟩)
  have hfalse_upper :
      |inner ℝ (D j) (gramResidual D K (sparseSignal D S c))| ≤
        (S.card : ℝ) * μ * |c i_star| := by
    by_cases hjK : j ∈ K
    · rw [gramResidual_orthogonal K (sparseSignal D S c) hunit hcoh hdomK hjK, abs_zero]
      exact mul_nonneg (mul_nonneg (Nat.cast_nonneg _) hμ) (abs_nonneg _)
    · have hjS : j ∉ S := fun hjS => hj (Finset.mem_sdiff.mpr ⟨hjS, hjK⟩)
      rw [hrK_eq]
      exact encoder_false_preact_abs_upper hcoh he_bd hjS
  rw [hS_sub] at htrue_lower
  linarith

/-- **Dynamic-Range-Free Residual Correlation Gap (Existential Form):**
For any proper subset `K ⊂ S` under `(2 |S| - 1) μ < 1`, there exists an unselected active atom
`i_star ∈ S \ K` achieving `max_{i ∈ S \ K} |c i|` whose absolute correlation with `r_K`
exceeds every `j ∉ S \ K` by at least `(1 - (2 |S| - 1) μ) |c i_star|`. -/
theorem omp_residual_correlation_gap [Fintype ι] [DecidableEq ι] {D : ι → E} {μ : ℝ}
    {S K : Finset ι} (hKS : K ⊂ S) (c : ι → ℝ)
    (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ) (hμ : 0 ≤ μ)
    (hbound : (2 * (S.card : ℝ) - 1) * μ < 1) :
    let hSK : (S \ K).Nonempty := Finset.sdiff_nonempty.mpr hKS.2
    let rK := gramResidual D K (sparseSignal D S c)
    ∃ i_star ∈ S \ K,
      |c i_star| = (S \ K).sup' hSK (fun i => |c i|) ∧
      ∀ j : ι, j ∉ S \ K →
        |inner ℝ (D j) rK| + (1 - (2 * (S.card : ℝ) - 1) * μ) * |c i_star| ≤
          |inner ℝ (D i_star) rK| := by
  intro hSK rK
  obtain ⟨i_star, hi_star, hsup⟩ := Finset.exists_mem_eq_sup' hSK (fun i => |c i|)
  refine ⟨i_star, hi_star, hsup.symm, fun j hj => ?_⟩
  have hmax : ∀ i ∈ S \ K, |c i| ≤ |c i_star| := fun i hi => by
    rw [← hsup]
    exact Finset.le_sup' (fun l => |c l|) hi
  exact omp_residual_correlation_gap_at_max hKS.subset c hunit hcoh hμ hbound hi_star hmax hj

/-- **Single-Step Greedy Selection Guarantee:**
Whenever `K ⊂ S` and `(2 |S| - 1) μ < 1`, ANY valid greedy signed-OMP selector `sel` picks
an unselected true atom `sel (gramResidual D K (sparseSignal D S c)) ∈ S \ K`. -/
theorem ompStep_mem_sdiff_of_ssubset [Fintype ι] [DecidableEq ι] {D : ι → E} {μ : ℝ}
    {S K : Finset ι} (hKS : K ⊂ S) (c : ι → ℝ) (sel : E → ι)
    (hsel : IsValidOMPSelector D sel)
    (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ) (hμ : 0 ≤ μ)
    (hbound : (2 * (S.card : ℝ) - 1) * μ < 1) (hc_nz : ∀ i ∈ S, c i ≠ 0) :
    sel (gramResidual D K (sparseSignal D S c)) ∈ S \ K := by
  obtain ⟨i_star, hi_star, _, hgap⟩ :=
    omp_residual_correlation_gap hKS c hunit hcoh hμ hbound
  by_contra hnot
  have hle := hgap (sel (gramResidual D K (sparseSignal D S c))) hnot
  have hsel_ge := hsel (gramResidual D K (sparseSignal D S c)) i_star
  have hci_pos : 0 < |c i_star| := abs_pos.mpr (hc_nz i_star (Finset.mem_sdiff.mp hi_star).1)
  have hmargin_pos : 0 < (1 - (2 * (S.card : ℝ) - 1) * μ) * |c i_star| :=
    mul_pos (by linarith) hci_pos
  linarith

private theorem ompSupport_invariant [Fintype ι] [DecidableEq ι] {D : ι → E} {μ : ℝ}
    (S : Finset ι) (c : ι → ℝ) (sel : E → ι)
    (hsel : IsValidOMPSelector D sel)
    (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ) (hμ : 0 ≤ μ)
    (hbound : (2 * (S.card : ℝ) - 1) * μ < 1) (hc_nz : ∀ i ∈ S, c i ≠ 0) :
    ∀ t : ℕ, t ≤ S.card →
      ompSupport D sel (sparseSignal D S c) t ⊆ S ∧
      (ompSupport D sel (sparseSignal D S c) t).card = t := by
  intro t
  induction t with
  | zero =>
    intro _
    simp [ompSupport]
  | succ t ih =>
    intro ht
    obtain ⟨hsub, hcard⟩ := ih (Nat.le_of_succ_le ht)
    have hssub : ompSupport D sel (sparseSignal D S c) t ⊂ S :=
      Finset.ssubset_iff_subset_ne.mpr ⟨hsub, fun hEq => by
        have hce := congrArg Finset.card hEq; omega⟩
    have hmem := ompStep_mem_sdiff_of_ssubset hssub c sel hsel hunit hcoh hμ hbound hc_nz
    have hmemS : sel (gramResidual D (ompSupport D sel (sparseSignal D S c) t)
        (sparseSignal D S c)) ∈ S := (Finset.mem_sdiff.mp hmem).1
    have hnotK : sel (gramResidual D (ompSupport D sel (sparseSignal D S c) t)
        (sparseSignal D S c)) ∉ ompSupport D sel (sparseSignal D S c) t :=
      (Finset.mem_sdiff.mp hmem).2
    have hstep : ompSupport D sel (sparseSignal D S c) (t + 1) =
        insert (sel (gramResidual D (ompSupport D sel (sparseSignal D S c) t)
          (sparseSignal D S c))) (ompSupport D sel (sparseSignal D S c) t) := by
      simp [ompSupport, ompStep, Function.iterate_succ_apply']
    rw [hstep]
    exact ⟨Finset.insert_subset hmemS hsub, by rw [Finset.card_insert_of_notMem hnotK, hcard]⟩

/-- For every step `t ≤ |S|`, the signed-OMP support contains only true atoms (`K_t ⊆ S`). -/
theorem ompSupport_subset_of_le [Fintype ι] [DecidableEq ι] {D : ι → E} {μ : ℝ}
    (S : Finset ι) (c : ι → ℝ) (sel : E → ι) (hsel : IsValidOMPSelector D sel)
    (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ) (hμ : 0 ≤ μ)
    (hbound : (2 * (S.card : ℝ) - 1) * μ < 1) (hc_nz : ∀ i ∈ S, c i ≠ 0)
    {t : ℕ} (ht : t ≤ S.card) :
    ompSupport D sel (sparseSignal D S c) t ⊆ S :=
  (ompSupport_invariant S c sel hsel hunit hcoh hμ hbound hc_nz t ht).1

/-- For every step `t ≤ |S|`, signed OMP adds one fresh true atom per step (`|K_t| = t`). -/
theorem ompSupport_card_eq_of_le [Fintype ι] [DecidableEq ι] {D : ι → E} {μ : ℝ}
    (S : Finset ι) (c : ι → ℝ) (sel : E → ι) (hsel : IsValidOMPSelector D sel)
    (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ) (hμ : 0 ≤ μ)
    (hbound : (2 * (S.card : ℝ) - 1) * μ < 1) (hc_nz : ∀ i ∈ S, c i ≠ 0)
    {t : ℕ} (ht : t ≤ S.card) :
    (ompSupport D sel (sparseSignal D S c) t).card = t :=
  (ompSupport_invariant S c sel hsel hunit hcoh hμ hbound hc_nz t ht).2

/-- **Dynamic-Range-Free `|S|`-Step Signed OMP Exact Support Recovery:**
Under the sharp coherence threshold `(2 |S| - 1) μ < 1` — with ZERO hypothesis on sign pattern
or dynamic range `c_max / c_min` (e.g., `10^40`) — any valid greedy signed-OMP selector recovers
the exact support `S` in exactly `|S|` steps. -/
theorem omp_exact_support_recovery [Fintype ι] [DecidableEq ι] {D : ι → E} {μ : ℝ}
    (S : Finset ι) (c : ι → ℝ) (sel : E → ι) (hsel : IsValidOMPSelector D sel)
    (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ) (hμ : 0 ≤ μ)
    (hbound : (2 * (S.card : ℝ) - 1) * μ < 1) (hc_nz : ∀ i ∈ S, c i ≠ 0) :
    ompSupport D sel (sparseSignal D S c) S.card = S :=
  Finset.eq_of_subset_of_card_le
    (ompSupport_subset_of_le S c sel hsel hunit hcoh hμ hbound hc_nz le_rfl)
    (by rw [ompSupport_card_eq_of_le S c sel hsel hunit hcoh hμ hbound hc_nz le_rfl])

private theorem dom_S_of_two_S_bound {S : Finset ι} {μ : ℝ} (hμ : 0 ≤ μ)
    (hbound : (2 * (S.card : ℝ) - 1) * μ < 1) :
    ((S.card - 1 : ℕ) : ℝ) * μ < 1 := by
  by_cases h0 : S.card = 0
  · simp [h0]
  · have hpos : 1 ≤ S.card := Nat.pos_of_ne_zero h0
    have hge1 : (1 : ℝ) ≤ (S.card : ℝ) := Nat.one_le_cast.mpr hpos
    rw [Nat.cast_sub hpos, Nat.cast_one]
    nlinarith

/-- **Exact Active-Coefficient Recovery after `|S|` Steps of Signed OMP:**
Every active signed coefficient `c i` (`i ∈ S`) is recovered with ZERO error. -/
theorem omp_exact_coeff_recovery_on [Fintype ι] [DecidableEq ι] {D : ι → E} {μ : ℝ}
    (S : Finset ι) (c : ι → ℝ) (sel : E → ι) (hsel : IsValidOMPSelector D sel)
    (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ) (hμ : 0 ≤ μ)
    (hbound : (2 * (S.card : ℝ) - 1) * μ < 1) (hc_nz : ∀ i ∈ S, c i ≠ 0)
    {i : ι} (hi : i ∈ S) :
    debiasedCoeff D (ompSupport D sel (sparseSignal D S c) S.card)
      (sparseSignal D S c) i = c i := by
  rw [omp_exact_support_recovery S c sel hsel hunit hcoh hμ hbound hc_nz]
  exact (gram_debiasing_exact_recovery S c hunit hcoh (dom_S_of_two_S_bound hμ hbound)).1 i hi

/-- **Exact Off-Support Vanishing after `|S|` Steps of Signed OMP:**
Every inactive coefficient (`i ∉ S`) is identically zero. -/
theorem omp_exact_coeff_recovery_off [Fintype ι] [DecidableEq ι] {D : ι → E} {μ : ℝ}
    (S : Finset ι) (c : ι → ℝ) (sel : E → ι) (hsel : IsValidOMPSelector D sel)
    (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ) (hμ : 0 ≤ μ)
    (hbound : (2 * (S.card : ℝ) - 1) * μ < 1) (hc_nz : ∀ i ∈ S, c i ≠ 0)
    {i : ι} (hi : i ∉ S) :
    debiasedCoeff D (ompSupport D sel (sparseSignal D S c) S.card)
      (sparseSignal D S c) i = 0 := by
  rw [omp_exact_support_recovery S c sel hsel hunit hcoh hμ hbound hc_nz]
  exact (gram_debiasing_exact_recovery S c hunit hcoh (dom_S_of_two_S_bound hμ hbound)).2.1 i hi

/-- **Exact Full Coefficient Vector Recovery after `|S|` Steps of Signed OMP:**
When `c` vanishes off `S`, the debiased coefficient vector at step `|S|` equals `c` identically. -/
theorem omp_exact_full_coeff_recovery [Fintype ι] [DecidableEq ι] {D : ι → E} {μ : ℝ}
    (S : Finset ι) (c : ι → ℝ) (sel : E → ι) (hsel : IsValidOMPSelector D sel)
    (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ) (hμ : 0 ≤ μ)
    (hbound : (2 * (S.card : ℝ) - 1) * μ < 1)
    (hc_nz : ∀ i ∈ S, c i ≠ 0) (hc_off : ∀ i ∉ S, c i = 0) :
    debiasedCoeff D (ompSupport D sel (sparseSignal D S c) S.card)
      (sparseSignal D S c) = c := by
  funext i
  by_cases hi : i ∈ S
  · exact omp_exact_coeff_recovery_on S c sel hsel hunit hcoh hμ hbound hc_nz hi
  · rw [omp_exact_coeff_recovery_off S c sel hsel hunit hcoh hμ hbound hc_nz hi, hc_off i hi]

/-- **Zero Residual at Step `|S|`:** -/
theorem omp_exact_residual_zero [Fintype ι] [DecidableEq ι] {D : ι → E} {μ : ℝ}
    (S : Finset ι) (c : ι → ℝ) (sel : E → ι) (hsel : IsValidOMPSelector D sel)
    (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ) (hμ : 0 ≤ μ)
    (hbound : (2 * (S.card : ℝ) - 1) * μ < 1) (hc_nz : ∀ i ∈ S, c i ≠ 0) :
    gramResidual D (ompSupport D sel (sparseSignal D S c) S.card)
      (sparseSignal D S c) = 0 := by
  rw [omp_exact_support_recovery S c sel hsel hunit hcoh hμ hbound hc_nz]
  exact gramResidual_eq_zero_of_subset Finset.Subset.rfl c hunit hcoh
    (dom_S_of_two_S_bound hμ hbound)

/-- **Exact Early-Stopping Certificate (`t < |S|`):**
Before step `|S|`, the Gram-debiased residual is strictly nonzero; hence zero-residual stopping
halts at step `t = |S|` with neither early termination nor false atoms. -/
theorem omp_residual_ne_zero_before_support [Fintype ι] [DecidableEq ι] {D : ι → E} {μ : ℝ}
    (S : Finset ι) (c : ι → ℝ) (sel : E → ι) (hsel : IsValidOMPSelector D sel)
    (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ) (hμ : 0 ≤ μ)
    (hbound : (2 * (S.card : ℝ) - 1) * μ < 1) (hc_nz : ∀ i ∈ S, c i ≠ 0)
    {t : ℕ} (ht : t < S.card) :
    gramResidual D (ompSupport D sel (sparseSignal D S c) t) (sparseSignal D S c) ≠ 0 := by
  intro hzero
  have hsub := ompSupport_subset_of_le S c sel hsel hunit hcoh hμ hbound hc_nz ht.le
  have hcard := ompSupport_card_eq_of_le S c sel hsel hunit hcoh hμ hbound hc_nz ht.le
  have hunion : S ∪ ompSupport D sel (sparseSignal D S c) t = S :=
    Finset.union_eq_left.mpr hsub
  have hdom : (((S ∪ ompSupport D sel (sparseSignal D S c) t).card - 1 : ℕ) : ℝ) * μ < 1 := by
    rw [hunion]
    exact dom_S_of_two_S_bound hμ hbound
  have hSsub := (gramResidual_zero_iff_support_subset S
    (ompSupport D sel (sparseSignal D S c) t) c hunit hcoh hμ hdom hc_nz).mp hzero
  have hle := Finset.card_le_card hSsub
  omega

/-- **Strict Per-Step Residual Energy Decrease (`t < |S|`):**
Every signed-OMP step before completion strictly decreases squared residual energy. -/
theorem omp_step_strict_energy_decrease [Fintype ι] [DecidableEq ι] {D : ι → E} {μ : ℝ}
    (S : Finset ι) (c : ι → ℝ) (sel : E → ι) (hsel : IsValidOMPSelector D sel)
    (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ) (hμ : 0 ≤ μ)
    (hbound : (2 * (S.card : ℝ) - 1) * μ < 1) (hc_nz : ∀ i ∈ S, c i ≠ 0)
    {t : ℕ} (ht : t < S.card) :
    ‖gramResidual D (ompSupport D sel (sparseSignal D S c) (t + 1)) (sparseSignal D S c)‖ ^ 2 <
      ‖gramResidual D (ompSupport D sel (sparseSignal D S c) t) (sparseSignal D S c)‖ ^ 2 := by
  let y := sparseSignal D S c
  let K := ompSupport D sel y t
  have hsub : K ⊆ S := ompSupport_subset_of_le S c sel hsel hunit hcoh hμ hbound hc_nz ht.le
  have hcard : K.card = t := ompSupport_card_eq_of_le S c sel hsel hunit hcoh hμ hbound hc_nz ht.le
  have hssub : K ⊂ S := Finset.ssubset_iff_subset_ne.mpr ⟨hsub, fun hEq => by
    have hce := congrArg Finset.card hEq; omega⟩
  have hmem := ompStep_mem_sdiff_of_ssubset hssub c sel hsel hunit hcoh hμ hbound hc_nz
  let i_next := sel (gramResidual D K y)
  have hi_not_K : i_next ∉ K := (Finset.mem_sdiff.mp hmem).2
  have hsub_next : insert i_next K ⊆ S := Finset.insert_subset (Finset.mem_sdiff.mp hmem).1 hsub
  have hdom_next : (((insert i_next K).card - 1 : ℕ) : ℝ) * μ < 1 :=
    dom_of_subset hsub_next hμ (dom_S_of_two_S_bound hμ hbound)
  have hdrop := gramResidual_insert_norm_sq_drop K y hi_not_K hunit hcoh hdom_next
  have hSK : (S \ K).Nonempty := Finset.sdiff_nonempty.mpr hssub.2
  obtain ⟨i_star, hi_star, hsup⟩ := Finset.exists_mem_eq_sup' hSK (fun i => |c i|)
  have hmax : ∀ i ∈ S \ K, |c i| ≤ |c i_star| := fun i hi => by
    rw [← hsup]
    exact Finset.le_sup' (fun l => |c l|) hi
  have hdomS : ((S.card - 1 : ℕ) : ℝ) * μ < 1 := dom_S_of_two_S_bound hμ hbound
  have hlow := omp_residual_max_corr_lower hsub c hunit hcoh hμ hdomS hi_star hmax
  have hsel_ge := hsel (gramResidual D K y) i_star
  have hci_pos : 0 < |c i_star| := abs_pos.mpr (hc_nz i_star (Finset.mem_sdiff.mp hi_star).1)
  have hcorr_pos : 0 < |inner ℝ (D i_next) (gramResidual D K y)| :=
    lt_of_lt_of_le (mul_pos (by linarith) hci_pos) (hlow.trans hsel_ge)
  have hsq_pos : 0 < (inner ℝ (D i_next) (gramResidual D K y)) ^ 2 := by
    rw [← sq_abs]
    exact sq_pos_of_pos hcorr_pos
  have hstep : ompSupport D sel y (t + 1) = insert i_next K := by
    simp [ompSupport, ompStep, K, i_next, Function.iterate_succ_apply']
  rw [hstep]
  linarith

/-- **Explicit Separation from One-Shot JumpReLU Thresholding (`jumprelu_dynamic_range_window_iff`):**
Whenever `(2 |S| - 1) μ (c_max / c_min) ≥ 1`, no single-shot JumpReLU threshold window exists
(even when `(2 |S| - 1) μ < 1`, where signed OMP still recovers `S` and `c` with zero error). -/
theorem jumprelu_window_empty_above_dynamic_range {S : Finset ι} (hS : S.Nonempty)
    {μ c_min c_max : ℝ} (hc_min_pos : 0 < c_min)
    (hdyn : 1 ≤ (2 * (S.card : ℝ) - 1) * μ * (c_max / c_min)) :
    ¬ ∃ τ : ℝ, (S.card : ℝ) * μ * c_max < τ ∧
        τ < c_min - ((S.card - 1 : ℕ) : ℝ) * μ * c_max := by
  rw [jumprelu_dynamic_range_window_iff hS μ c_min c_max hc_min_pos]
  linarith

end DynamicRangeFreeSignedOMP

end AtlasWhitebox.Superposition.SparseSuperpositionExactRecovery
