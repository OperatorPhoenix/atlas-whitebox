import Mathlib
import AtlasWhitebox.Superposition.SuperpositionWelchInterference
import AtlasWhitebox.Superposition.SAEFeatureRecoveryObstruction

/-!
# Mutual-Coherence Gram Submatrix Gershgorin Bounds & `2k`-Sparse Injectivity

Defines restricted Gram matrices `subGram`, coefficient supports `coeffSupport`, and column
dictionaries `colDict`, and proves mutual-coherence Gershgorin/RIP bounds (`δ_s = (s - 1) μ`),
restricted Gram nonsingularity, quantitative `2k`-sparse stability, and Donoho–Elad `2k`-sparse
uniqueness in both inner-product and matrix forms.
-/

namespace AtlasWhitebox.Superposition.SparseSuperpositionExactRecovery

set_option autoImplicit false

open scoped BigOperators Matrix
open Finset
open AtlasWhitebox.Superposition.SuperpositionWelchInterference
open AtlasWhitebox.Superposition.SAEFeatureRecoveryObstruction

section CoherenceInjectivity

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*}

/-- Restricted Gram matrix `G_S` on a finite support `S : Finset ι`: `(G_S)_{i,j} = ⟨D_i, D_j⟩`. -/
def subGram (D : ι → E) (S : Finset ι) : Matrix S S ℝ :=
  fun i j => inner ℝ (D i.1) (D j.1)

/-- Support of a coefficient vector `a : ι → ℝ` (indices with `a i ≠ 0`). -/
noncomputable def coeffSupport [Fintype ι] (a : ι → ℝ) : Finset ι :=
  letI := Classical.decPred (fun i : ι => a i ≠ 0)
  Finset.univ.filter (fun i => a i ≠ 0)

theorem mem_coeffSupport [Fintype ι] {a : ι → ℝ} {i : ι} :
    i ∈ coeffSupport a ↔ a i ≠ 0 := by
  simp [coeffSupport]

theorem sparseSignal_eq_univ_sum [Fintype ι] (D : ι → E) {S : Finset ι} (a : ι → ℝ)
    (hoff : ∀ i ∉ S, a i = 0) :
    sparseSignal D S a = ∑ i : ι, a i • D i :=
  Finset.sum_subset (Finset.subset_univ S) fun i _ hi => by rw [hoff i hi, zero_smul]

/-- Exact quadratic-form identity: `‖sparseSignal D S v‖² = v_Sᵀ G_S v_S`. -/
theorem sparseSignal_norm_sq_eq_subGram_quad (D : ι → E) (S : Finset ι) (v : ι → ℝ) :
    ‖sparseSignal D S v‖ ^ 2 =
      (fun i : S => v i.1) ⬝ᵥ (subGram D S *ᵥ (fun i : S => v i.1)) := by
  rw [← real_inner_self_eq_norm_sq, sparseSignal, sum_inner]
  have hlhs :
      ∑ i ∈ S, inner ℝ (v i • D i) (∑ j ∈ S, v j • D j) =
        ∑ i ∈ S, ∑ j ∈ S, v i * (inner ℝ (D i) (D j) * v j) :=
    Finset.sum_congr rfl fun i _ => by
      rw [inner_sum]
      exact Finset.sum_congr rfl fun j _ => by
        rw [real_inner_smul_left, real_inner_smul_right]; ring
  rw [hlhs]
  simp only [dotProduct, Matrix.mulVec, subGram, Finset.mul_sum]
  rw [Finset.sum_coe_sort S (fun i => ∑ j : S, v i * (inner ℝ (D i) (D j.1) * v j.1))]
  exact Finset.sum_congr rfl fun i _ =>
    (Finset.sum_coe_sort S (fun j => v i * (inner ℝ (D i) (D j) * v j))).symm

/-- Exact diagonal + off-diagonal expansion of `‖sparseSignal D S v‖²` for unit atoms. -/
theorem sparseSignal_norm_sq_expand [DecidableEq ι] {D : ι → E} (hunit : IsUnitDict D)
    (S : Finset ι) (v : ι → ℝ) :
    ‖sparseSignal D S v‖ ^ 2 =
      (∑ i ∈ S, (v i) ^ 2) +
        ∑ i ∈ S, ∑ j ∈ S.erase i, v i * v j * inner ℝ (D i) (D j) := by
  rw [← real_inner_self_eq_norm_sq, sparseSignal, sum_inner]
  have hterm : ∀ i ∈ S,
      inner ℝ (v i • D i) (∑ j ∈ S, v j • D j) =
        (v i) ^ 2 + ∑ j ∈ S.erase i, v i * v j * inner ℝ (D i) (D j) := fun i hi => by
    rw [inner_sum, ← Finset.add_sum_erase _ _ hi, real_inner_smul_left, real_inner_smul_right,
      real_inner_self_eq_norm_sq, hunit i]
    congr 1
    · ring
    · exact Finset.sum_congr rfl fun j _ => by
        rw [real_inner_smul_left, real_inner_smul_right]; ring
  rw [Finset.sum_congr rfl hterm, Finset.sum_add_distrib]

/-- **Mutual-Coherence Gram Submatrix Gershgorin / RIP Bounds (`δ_s = (s - 1) μ`):**
For any unit dictionary `D` with mutual coherence `μ`, any finite support `S`, and any
coefficients `v`:
`(1 - (|S| - 1) μ) ∑_{i ∈ S} v_i² ≤ ‖∑_{i ∈ S} v_i D_i‖² ≤ (1 + (|S| - 1) μ) ∑_{i ∈ S} v_i²`. -/
theorem gram_submatrix_gershgorin_bounds [DecidableEq ι] {D : ι → E} {μ : ℝ}
    (S : Finset ι) (v : ι → ℝ)
    (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ) :
    (1 - ((S.card - 1 : ℕ) : ℝ) * μ) * (∑ i ∈ S, (v i) ^ 2) ≤ ‖sparseSignal D S v‖ ^ 2 ∧
      ‖sparseSignal D S v‖ ^ 2 ≤ (1 + ((S.card - 1 : ℕ) : ℝ) * μ) * (∑ i ∈ S, (v i) ^ 2) := by
  by_cases hS : S = ∅
  · subst hS; simp [sparseSignal]
  have hcard_ge1 : 1 ≤ S.card := Finset.card_pos.mpr (Finset.nonempty_iff_ne_empty.mpr hS)
  have hcard_cast : ((S.card - 1 : ℕ) : ℝ) = (S.card : ℝ) - 1 := by
    rw [Nat.cast_sub hcard_ge1, Nat.cast_one]
  rw [sparseSignal_norm_sq_expand hunit S v]
  have hstep1 :
      |∑ i ∈ S, ∑ j ∈ S.erase i, v i * v j * inner ℝ (D i) (D j)| ≤
        ∑ i ∈ S, ∑ j ∈ S.erase i, |v i * v j * inner ℝ (D i) (D j)| :=
    le_trans (Finset.abs_sum_le_sum_abs _ _)
      (Finset.sum_le_sum fun _ _ => Finset.abs_sum_le_sum_abs _ _)
  have hstep2 :
      ∑ i ∈ S, ∑ j ∈ S.erase i, |v i * v j * inner ℝ (D i) (D j)| ≤
        ∑ i ∈ S, ∑ j ∈ S.erase i, μ * (((v i) ^ 2 + (v j) ^ 2) / 2) := by
    refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j hj => ?_
    have hμ_ij : |inner ℝ (D i) (D j)| ≤ μ := hcoh i j (Finset.mem_erase.mp hj).1.symm
    have hamgm : |v i| * |v j| ≤ ((v i) ^ 2 + (v j) ^ 2) / 2 := by
      nlinarith [sq_nonneg (|v i| - |v j|), sq_abs (v i), sq_abs (v j)]
    calc |v i * v j * inner ℝ (D i) (D j)|
        = |inner ℝ (D i) (D j)| * (|v i| * |v j|) := by rw [abs_mul, abs_mul]; ring
      _ ≤ μ * (((v i) ^ 2 + (v j) ^ 2) / 2) :=
          mul_le_mul hμ_ij hamgm (mul_nonneg (abs_nonneg _) (abs_nonneg _))
            (le_trans (abs_nonneg _) hμ_ij)
  have hsum_eval :
      ∑ i ∈ S, ∑ j ∈ S.erase i, μ * (((v i) ^ 2 + (v j) ^ 2) / 2) =
        ((S.card - 1 : ℕ) : ℝ) * μ * (∑ i ∈ S, (v i) ^ 2) := by
    have hsplit : ∀ i ∈ S,
        ∑ j ∈ S.erase i, μ * (((v i) ^ 2 + (v j) ^ 2) / 2) =
          (μ / 2) * (((S.card : ℝ) - 1) * (v i) ^ 2 + ((∑ j ∈ S, (v j) ^ 2) - (v i) ^ 2)) :=
      fun i hi => by
        rw [Finset.sum_congr rfl (fun j _ => show μ * (((v i) ^ 2 + (v j) ^ 2) / 2) =
              (μ / 2) * ((v i) ^ 2 + (v j) ^ 2) by ring),
          ← Finset.mul_sum, Finset.sum_add_distrib, Finset.sum_const, Finset.card_erase_of_mem hi,
          nsmul_eq_mul, hcard_cast, Finset.sum_erase_eq_sub hi]
    rw [Finset.sum_congr rfl hsplit, ← Finset.mul_sum, Finset.sum_add_distrib,
      ← Finset.mul_sum, Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul, hcard_cast]
    ring
  have habs := abs_le.mp (le_trans hstep1 (le_trans hstep2 hsum_eval.le))
  constructor <;> linarith

/-- **Restricted Gram Quadratic-Form Lower Bound:**
`wᵀ G_S w ≥ (1 - (|S| - 1) μ) (wᵀ w)` for every vector `w : S → ℝ`. -/
theorem subGram_quad_lower_bound [DecidableEq ι] {D : ι → E} {μ : ℝ}
    (S : Finset ι) (w : S → ℝ)
    (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ) :
    (1 - ((S.card - 1 : ℕ) : ℝ) * μ) * (w ⬝ᵥ w) ≤ w ⬝ᵥ (subGram D S *ᵥ w) := by
  let v : ι → ℝ := fun i => if h : i ∈ S then w ⟨i, h⟩ else 0
  have hv_eq : (fun i : S => v i.1) = w := funext fun i => by simp [v, i.2]
  have hnorm_eq : ‖sparseSignal D S v‖ ^ 2 = w ⬝ᵥ (subGram D S *ᵥ w) := by
    rw [sparseSignal_norm_sq_eq_subGram_quad, hv_eq]
  have hsum_eq : ∑ i ∈ S, (v i) ^ 2 = w ⬝ᵥ w := by
    rw [← Finset.sum_coe_sort S (fun i => (v i) ^ 2)]
    exact Finset.sum_congr rfl fun i _ => by simp [v, i.2, sq]
  rw [← hnorm_eq, ← hsum_eq]
  exact (gram_submatrix_gershgorin_bounds S v hunit hcoh).1

/-- Under diagonal dominance `(|S| - 1) μ < 1`, the restricted Gram matrix `G_S` has trivial kernel
(`mulVec` is injective). -/
theorem subGram_mulVec_injective [DecidableEq ι] {D : ι → E} {μ : ℝ} (S : Finset ι)
    (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ)
    (hdom : ((S.card - 1 : ℕ) : ℝ) * μ < 1) :
    Function.Injective (subGram D S).mulVec := by
  intro w₁ w₂ hEq
  let u : S → ℝ := w₁ - w₂
  have hquad := subGram_quad_lower_bound S u hunit hcoh
  rw [show subGram D S *ᵥ u = 0 by simp [u, Matrix.mulVec_sub, hEq], dotProduct_zero] at hquad
  have hdot_ge : 0 ≤ u ⬝ᵥ u := Finset.sum_nonneg fun i _ => mul_self_nonneg (u i)
  have hdot_zero : ∑ i : S, (u i) ^ 2 = 0 := by
    simpa only [dotProduct, sq] using le_antisymm (by nlinarith : u ⬝ᵥ u ≤ 0) hdot_ge
  funext i
  exact sub_eq_zero.mp (sq_eq_zero_iff.mp
    ((Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg (u j)).mp hdot_zero i (Finset.mem_univ i)))

/-- **Strict Nonsingularity of Coherent Gram Submatrices:**
Whenever `(|S| - 1) μ < 1`, the restricted Gram matrix `G_S` is invertible (`IsUnit (subGram D S).det`). -/
theorem subGram_isUnit_det [DecidableEq ι] {D : ι → E} {μ : ℝ} (S : Finset ι)
    (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ)
    (hdom : ((S.card - 1 : ℕ) : ℝ) * μ < 1) :
    IsUnit (subGram D S).det := by
  have hinj : Function.Injective (Matrix.toLin' (subGram D S)) :=
    subGram_mulVec_injective S hunit hcoh hdom
  let e := LinearEquiv.ofBijective (Matrix.toLin' (subGram D S))
    ⟨hinj, LinearMap.injective_iff_surjective.mp hinj⟩
  let B : Matrix S S ℝ := Matrix.toLin'.symm e.symm.toLinearMap
  refine Matrix.isUnit_det_of_left_inverse (B := B) ?_
  apply Matrix.toLin'.injective
  rw [Matrix.toLin'_mul, Matrix.toLin'_one]
  refine LinearMap.ext fun v => ?_
  rw [LinearMap.comp_apply, Matrix.toLin'.apply_symm_apply]
  exact e.symm_apply_apply v

private theorem sub_eq_zero_off_union_coeffSupport [Fintype ι] [DecidableEq ι]
    (a b : ι → ℝ) {i : ι} (hi : i ∉ coeffSupport a ∪ coeffSupport b) : a i - b i = 0 := by
  have hna : a i = 0 := not_not.mp (mem_coeffSupport.not.mp fun h => hi (Finset.mem_union_left _ h))
  have hnb : b i = 0 := not_not.mp (mem_coeffSupport.not.mp fun h => hi (Finset.mem_union_right _ h))
  rw [hna, hnb, sub_self]

private theorem card_union_sub_one_le [Fintype ι] [DecidableEq ι] {k : ℕ} (a b : ι → ℝ)
    (hk : 1 ≤ k) (ha : (coeffSupport a).card ≤ k) (hb : (coeffSupport b).card ≤ k) :
    (((coeffSupport a ∪ coeffSupport b).card - 1 : ℕ) : ℝ) ≤ 2 * (k : ℝ) - 1 := by
  have hS_le : (coeffSupport a ∪ coeffSupport b).card ≤ 2 * k :=
    le_trans (Finset.card_union_le _ _) (by omega)
  have hcast : (((coeffSupport a ∪ coeffSupport b).card - 1 : ℕ) : ℝ) ≤ ((2 * k - 1 : ℕ) : ℝ) :=
    Nat.cast_le.mpr (Nat.sub_le_sub_right hS_le 1)
  rw [Nat.cast_sub (by omega : 1 ≤ 2 * k), Nat.cast_mul, Nat.cast_ofNat, Nat.cast_one] at hcast
  exact hcast

/-- **Quantitative `2k`-Sparse Stability Lower Bound:**
For any two `k`-sparse vectors `a, b` (`1 ≤ k`, `0 ≤ μ`),
`(1 - (2k - 1) μ) ∑_i (a_i - b_i)² ≤ ‖∑_i a_i D_i - ∑_i b_i D_i‖²`. -/
theorem sparse_difference_norm_sq_lower [Fintype ι] [DecidableEq ι] {D : ι → E} {μ : ℝ} {k : ℕ}
    (a b : ι → ℝ) (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ)
    (hμ : 0 ≤ μ) (hk : 1 ≤ k)
    (ha : (coeffSupport a).card ≤ k) (hb : (coeffSupport b).card ≤ k) :
    (1 - (2 * (k : ℝ) - 1) * μ) * (∑ i : ι, (a i - b i) ^ 2) ≤
      ‖(∑ i : ι, a i • D i) - (∑ i : ι, b i • D i)‖ ^ 2 := by
  let S : Finset ι := coeffSupport a ∪ coeffSupport b
  have hoff : ∀ i ∉ S, a i - b i = 0 := fun _ hi => sub_eq_zero_off_union_coeffSupport a b hi
  have hsig : (∑ i : ι, a i • D i) - (∑ i : ι, b i • D i) =
      sparseSignal D S (fun i => a i - b i) := by
    rw [← Finset.sum_sub_distrib]
    simp_rw [← sub_smul]
    exact (sparseSignal_eq_univ_sum D (fun i => a i - b i) hoff).symm
  have hsum : ∑ i : ι, (a i - b i) ^ 2 = ∑ i ∈ S, (a i - b i) ^ 2 :=
    (Finset.sum_subset (Finset.subset_univ S) fun i _ hi => by
      rw [hoff i hi, zero_pow two_ne_zero]).symm
  have hcoeff_le : 1 - (2 * (k : ℝ) - 1) * μ ≤ 1 - ((S.card - 1 : ℕ) : ℝ) * μ := by
    nlinarith [card_union_sub_one_le a b hk ha hb]
  rw [hsig, hsum]
  exact le_trans
    (mul_le_mul_of_nonneg_right hcoeff_le (Finset.sum_nonneg fun _ _ => sq_nonneg _))
    (gram_submatrix_gershgorin_bounds S (fun i => a i - b i) hunit hcoh).1

/-- **Donoho–Elad `2k`-Sparse Uniqueness / Injectivity Theorem (`(2k - 1) μ < 1`):**
In any unit dictionary `D` with mutual coherence `(2k - 1) μ < 1`, every `k`-sparse
representation is unique: `∑ a_i D_i = ∑ b_i D_i` with `|supp(a)|, |supp(b)| ≤ k` forces `a = b`. -/
theorem sparse_representation_unique_of_coherence [Fintype ι] [DecidableEq ι] {D : ι → E} {μ : ℝ}
    {k : ℕ} (a b : ι → ℝ) (hunit : IsUnitDict D) (hcoh : MutualCoherence D μ)
    (hk : 1 ≤ k) (hbound : (2 * (k : ℝ) - 1) * μ < 1)
    (ha : (coeffSupport a).card ≤ k) (hb : (coeffSupport b).card ≤ k)
    (heq : (∑ i : ι, a i • D i) = (∑ i : ι, b i • D i)) :
    a = b := by
  let S : Finset ι := coeffSupport a ∪ coeffSupport b
  have hoff : ∀ i ∉ S, a i - b i = 0 := fun _ hi => sub_eq_zero_off_union_coeffSupport a b hi
  have hsig_zero : sparseSignal D S (fun i => a i - b i) = 0 := by
    rw [sparseSignal_eq_univ_sum D (fun i => a i - b i) hoff]
    simp_rw [sub_smul, Finset.sum_sub_distrib, heq, sub_self]
  have hdom : ((S.card - 1 : ℕ) : ℝ) * μ < 1 := by
    by_cases hle1 : S.card ≤ 1
    · rw [show S.card - 1 = 0 by omega]; norm_num
    · obtain ⟨i, _, j, _, hij⟩ := Finset.one_lt_card.mp (by omega : 1 < S.card)
      have hμ_nn : 0 ≤ μ := le_trans (abs_nonneg _) (hcoh i j hij)
      nlinarith [card_union_sub_one_le a b hk ha hb]
  have hgersh := (gram_submatrix_gershgorin_bounds S (fun i => a i - b i) hunit hcoh).1
  rw [hsig_zero, norm_zero, zero_pow two_ne_zero] at hgersh
  have hsum_zero : ∑ i ∈ S, (a i - b i) ^ 2 = 0 :=
    le_antisymm (by nlinarith) (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  funext i
  by_cases hi : i ∈ S
  · exact sub_eq_zero.mp (sq_eq_zero_iff.mp
      ((Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg (a j - b j)).mp hsum_zero i hi))
  · exact sub_eq_zero.mp (hoff i hi)

/-- Column dictionary embedding a matrix `F : Matrix (Fin d) (Fin M) ℝ` into
`EuclideanSpace ℝ (Fin d)`. -/
def colDict {d M : ℕ} (F : Matrix (Fin d) (Fin M) ℝ) (j : Fin M) : EuclideanSpace ℝ (Fin d) :=
  WithLp.toLp 2 (fun a : Fin d => F a j)

theorem colDict_inner_eq_gram {d M : ℕ} (F : Matrix (Fin d) (Fin M) ℝ) (i j : Fin M) :
    inner ℝ (colDict F i) (colDict F j) = gram F i j := by
  simp only [colDict, gram, Matrix.mul_apply, Matrix.transpose_apply,
    EuclideanSpace.inner_eq_star_dotProduct, star_trivial, dotProduct]
  exact Finset.sum_congr rfl fun _ _ => mul_comm _ _

theorem colDict_isUnitDict {d M : ℕ} {F : Matrix (Fin d) (Fin M) ℝ}
    (hunit : IsUnitDictionary F) : IsUnitDict (colDict F) := fun j => by
  have hsq : ‖colDict F j‖ ^ 2 = 1 := by
    rw [← real_inner_self_eq_norm_sq, colDict_inner_eq_gram]; exact hunit j
  nlinarith [norm_nonneg (colDict F j)]

theorem colDict_mutualCoherence {d M : ℕ} {F : Matrix (Fin d) (Fin M) ℝ} {μ : ℝ}
    (hcoh : ∀ i j : Fin M, i ≠ j → |gram F i j| ≤ μ) : MutualCoherence (colDict F) μ :=
  fun i j hij => by rw [colDict_inner_eq_gram]; exact hcoh i j hij

theorem colDict_sum_eq_mulVec {d M : ℕ} (F : Matrix (Fin d) (Fin M) ℝ) (a : Fin M → ℝ) :
    ∑ i : Fin M, a i • colDict F i = WithLp.toLp 2 (F.mulVec a) := by
  ext r
  simp only [colDict, Matrix.mulVec, dotProduct]
  rw [WithLp.ofLp_sum]
  simp only [Finset.sum_apply, WithLp.ofLp_smul, Pi.smul_apply, smul_eq_mul]
  exact Finset.sum_congr rfl fun _ _ => mul_comm _ _

/-- **Matrix-Form Gram Submatrix Gershgorin Bounds (`SuperpositionWelchInterference` Bridge):**
For any unit-column matrix `F : Matrix (Fin d) (Fin M) ℝ` with mutual coherence `μ`, any vector `v`
supported on `S` satisfies
`(1 - (|S| - 1) μ) ∑_{i ∈ S} v_i² ≤ (F v)ᵀ (F v) ≤ (1 + (|S| - 1) μ) ∑_{i ∈ S} v_i²`. -/
theorem matrix_gram_gershgorin_bounds {d M : ℕ} (F : Matrix (Fin d) (Fin M) ℝ) {μ : ℝ}
    (S : Finset (Fin M)) (v : Fin M → ℝ)
    (hunit : IsUnitDictionary F)
    (hcoh : ∀ i j : Fin M, i ≠ j → |gram F i j| ≤ μ)
    (hoff : ∀ i ∉ S, v i = 0) :
    (1 - ((S.card - 1 : ℕ) : ℝ) * μ) * (∑ i ∈ S, (v i) ^ 2) ≤ (F.mulVec v) ⬝ᵥ (F.mulVec v) ∧
      (F.mulVec v) ⬝ᵥ (F.mulVec v) ≤ (1 + ((S.card - 1 : ℕ) : ℝ) * μ) * (∑ i ∈ S, (v i) ^ 2) := by
  have hnorm : ‖sparseSignal (colDict F) S v‖ ^ 2 = (F.mulVec v) ⬝ᵥ (F.mulVec v) := by
    rw [sparseSignal_eq_univ_sum (colDict F) v hoff, colDict_sum_eq_mulVec,
      ← real_inner_self_eq_norm_sq, EuclideanSpace.inner_eq_star_dotProduct]
    simp [star_trivial]
  rw [← hnorm]
  exact gram_submatrix_gershgorin_bounds S v (colDict_isUnitDict hunit)
    (colDict_mutualCoherence hcoh)

/-- **Matrix-Form `2k`-Sparse Injectivity (`SuperpositionWelchInterference` Bridge):**
For any unit-column matrix `F : Matrix (Fin d) (Fin M) ℝ` with coherence `(2k - 1) μ < 1`,
`F *ᵥ a = F *ᵥ b` with `|supp(a)|, |supp(b)| ≤ k` forces `a = b`. -/
theorem matrix_sparse_representation_unique {d M k : ℕ} (F : Matrix (Fin d) (Fin M) ℝ) {μ : ℝ}
    (a b : Fin M → ℝ) (hunit : IsUnitDictionary F)
    (hcoh : ∀ i j : Fin M, i ≠ j → |gram F i j| ≤ μ)
    (hk : 1 ≤ k) (hbound : (2 * (k : ℝ) - 1) * μ < 1)
    (ha : (coeffSupport a).card ≤ k) (hb : (coeffSupport b).card ≤ k)
    (heq : F.mulVec a = F.mulVec b) :
    a = b := by
  apply sparse_representation_unique_of_coherence (D := colDict F) (μ := μ) (k := k) a b
    (colDict_isUnitDict hunit) (colDict_mutualCoherence hcoh) hk hbound ha hb
  rw [colDict_sum_eq_mulVec, colDict_sum_eq_mulVec, heq]

end CoherenceInjectivity

end AtlasWhitebox.Superposition.SparseSuperpositionExactRecovery
