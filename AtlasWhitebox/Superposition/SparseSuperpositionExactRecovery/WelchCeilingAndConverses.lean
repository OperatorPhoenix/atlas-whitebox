import Mathlib
import AtlasWhitebox.Superposition.NeuralCollapseGeometry
import AtlasWhitebox.Superposition.SparseSuperpositionExactRecovery.CoherenceInjectivity

/-!
# Welch-Bound Maximum Sparsity Ceiling & Explicit Failure Converses

Composes `SuperpositionWelchInterference` with `2k`-sparse uniqueness to prove the sharp Welch
sparsity ceiling `(2k - 1)² (M - d) < d (M - 1)` and high-oversubscription `O(√d)` wall, constructs
the `signedSimplexETF` universal `∀ k ≥ 1` nonnegative `k`-sparse collision witness right at
`(2k - 1) μ = 1`, and proves universal oversubscribed and `k = 1` collinear collision converses.
-/

namespace AtlasWhitebox.Superposition.SparseSuperpositionExactRecovery

set_option autoImplicit false

open scoped BigOperators Matrix
open Finset
open AtlasWhitebox.Superposition.SuperpositionWelchInterference
open AtlasWhitebox.Superposition.SAEFeatureRecoveryObstruction
open AtlasWhitebox.Superposition.NeuralCollapseGeometry

section WelchCeilingAndConverses

/-- **Welch-Bound Maximum Sparsity Ceiling (`SuperpositionWelchInterference` Bridge):**
Any oversubscribed unit-column dictionary `F : Matrix (Fin d) (Fin M) ℝ` (`0 < d < M`) satisfying
the `2k`-sparse uniqueness condition `(2k - 1) μ < 1` (`1 ≤ k`) is capped by the Welch floor:
`(2k - 1) * welchBound d M < 1`, equivalently `(2k - 1)² (M - d) < d (M - 1)`. -/
theorem welch_uniqueness_sparsity_ceiling {d M k : ℕ} (F : Matrix (Fin d) (Fin M) ℝ) {μ : ℝ}
    (hd : 0 < d) (hM : d < M) (hk : 1 ≤ k)
    (hunit : IsUnitDictionary F)
    (hcoh : ∀ i j : Fin M, i ≠ j → |gram F i j| ≤ μ)
    (hbound : (2 * (k : ℝ) - 1) * μ < 1) :
    (2 * (k : ℝ) - 1) * welchBound d M < 1 ∧
      (2 * (k : ℝ) - 1) ^ 2 * ((M : ℝ) - (d : ℝ)) < (d : ℝ) * ((M : ℝ) - 1) := by
  obtain ⟨i, j, hij, hfloor⟩ := welch_coherence_abs_floor hd hM F hunit
  have h2k_pos : (0 : ℝ) < 2 * (k : ℝ) - 1 := by
    have : (1 : ℝ) ≤ (k : ℝ) := Nat.one_le_cast.mpr hk; linarith
  have hpart1 : (2 * (k : ℝ) - 1) * welchBound d M < 1 :=
    lt_of_le_of_lt (mul_le_mul_of_nonneg_left (le_trans hfloor (hcoh i j hij)) h2k_pos.le) hbound
  have hsq_lt : ((2 * (k : ℝ) - 1) * welchBound d M) ^ 2 < 1 := by
    nlinarith [mul_pos h2k_pos (welchBound_pos hd hM)]
  have hwb_sq : (welchBound d M) ^ 2 = welchSq d M := Real.sq_sqrt (welchSq_pos hd hM).le
  rw [mul_pow, hwb_sq] at hsq_lt
  have hden_pos : (0 : ℝ) < (d : ℝ) * ((M : ℝ) - 1) :=
    mul_pos (Nat.cast_pos.mpr hd) (by have : (1 : ℝ) < (M : ℝ) := Nat.one_lt_cast.mpr (by omega); linarith)
  unfold welchSq at hsq_lt
  rw [mul_div_assoc', div_lt_one hden_pos] at hsq_lt
  exact ⟨hpart1, hsq_lt⟩

/-- **High-Oversubscription `O(√d)` Welch Sparsity Wall (`M ≥ 2 d`):**
Whenever `M ≥ 2 d > 0`, `welchSq d M > 1 / (2 d)` and every coherence-certified `2k`-sparse
dictionary satisfies `(2k - 1)² < 2 d`. -/
theorem welch_high_oversubscription_sqrt_d_wall {d M k : ℕ} (F : Matrix (Fin d) (Fin M) ℝ) {μ : ℝ}
    (hd : 0 < d) (hM : 2 * d ≤ M) (hk : 1 ≤ k)
    (hunit : IsUnitDictionary F)
    (hcoh : ∀ i j : Fin M, i ≠ j → |gram F i j| ≤ μ)
    (hbound : (2 * (k : ℝ) - 1) * μ < 1) :
    1 / (2 * (d : ℝ)) < welchSq d M ∧ (2 * (k : ℝ) - 1) ^ 2 < 2 * (d : ℝ) := by
  have hceil := welch_uniqueness_sparsity_ceiling F hd (by omega : d < M) hk hunit hcoh hbound
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  have hM_ge : 2 * (d : ℝ) ≤ (M : ℝ) := by exact_mod_cast hM
  have hM1_pos : (0 : ℝ) < (M : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (M : ℝ) := by exact_mod_cast (show 2 ≤ M by omega)
    linarith
  have hwelch_gt : 1 / (2 * (d : ℝ)) < welchSq d M := by
    unfold welchSq
    rw [div_lt_div_iff₀ (mul_pos two_pos hd_pos) (mul_pos hd_pos hM1_pos)]
    nlinarith
  have h2k_sq_lt : (2 * (k : ℝ) - 1) ^ 2 < 2 * (d : ℝ) :=
    lt_of_mul_lt_mul_right
      (lt_trans hceil.2 (by nlinarith : (d : ℝ) * ((M : ℝ) - 1) < 2 * (d : ℝ) * ((M : ℝ) - (d : ℝ))))
      (by linarith : (0 : ℝ) ≤ (M : ℝ) - (d : ℝ))
  exact ⟨hwelch_gt, h2k_sq_lt⟩

/-- Signed Simplex ETF dictionary of `2k` unit atoms in the `(2k - 1)`-dimensional zero-sum
hyperplane of `ℝ^(2k)`, obtained by negating the second half of
`NeuralCollapseGeometry.canonicalSimplexETF (2 * k)`. -/
noncomputable def signedSimplexETF (k : ℕ) (i : Fin (2 * k)) : EuclideanSpace ℝ (Fin (2 * k)) :=
  if i.1 < k then canonicalSimplexETF (2 * k) i else -(canonicalSimplexETF (2 * k) i)

private theorem canonicalSimplexETF_coord_sum_zero {n : ℕ} (hn : 0 < n) (i : Fin n) :
    ∑ c : Fin n, (canonicalSimplexETF n i) c = 0 := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  unfold canonicalSimplexETF
  set s : ℝ := Real.sqrt ((n : ℝ) / ((n : ℝ) - 1))
  have hterm : ∀ c : Fin n,
      (s • (EuclideanSpace.single i (1 : ℝ) -
        ((n : ℝ)⁻¹) • ∑ j : Fin n, EuclideanSpace.single j (1 : ℝ))) c =
        s * ((if c = i then (1 : ℝ) else 0) - (n : ℝ)⁻¹) := fun c => by
    have hones : (∑ j : Fin n, EuclideanSpace.single j (1 : ℝ)) c = 1 := by
      change (WithLp.ofLp (∑ j : Fin n, EuclideanSpace.single j (1 : ℝ))) c = 1
      rw [WithLp.ofLp_sum, Finset.sum_apply]
      simp [PiLp.single_apply]
    change s * ((EuclideanSpace.single i (1 : ℝ)) c -
      (n : ℝ)⁻¹ * (∑ j : Fin n, EuclideanSpace.single j (1 : ℝ)) c) = _
    rw [hones, mul_one, PiLp.single_apply 2 ℝ i (1 : ℝ) c]
  rw [Finset.sum_congr rfl (fun c _ => hterm c), ← Finset.mul_sum, Finset.sum_sub_distrib,
    Finset.sum_ite_eq', if_pos (Finset.mem_univ i), Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul, mul_inv_cancel₀ hn_pos.ne', sub_self, mul_zero]

private theorem card_filter_lt_k (k : ℕ) :
    (Finset.univ.filter (fun i : Fin (2 * k) => i.1 < k)).card = k := by
  have hbij : Finset.univ.filter (fun i : Fin (2 * k) => i.1 < k) =
      Finset.univ.image (fun j : Fin k => (⟨j.1, by omega⟩ : Fin (2 * k))) := by
    ext i; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_image]
    exact ⟨fun hi => ⟨⟨i.1, hi⟩, Fin.ext rfl⟩, fun ⟨j, hj⟩ => hj ▸ j.2⟩
  rw [hbij, Finset.card_image_of_injective]
  · simp
  · intro _ _ h; have hv := congrArg Fin.val h; dsimp only at hv; exact Fin.ext hv

private theorem card_filter_ge_k (k : ℕ) :
    (Finset.univ.filter (fun i : Fin (2 * k) => k ≤ i.1)).card = k := by
  have hbij : Finset.univ.filter (fun i : Fin (2 * k) => k ≤ i.1) =
      Finset.univ.image (fun j : Fin k => (⟨k + j.1, by omega⟩ : Fin (2 * k))) := by
    ext i; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_image]
    exact ⟨fun hi => ⟨⟨i.1 - k, by omega⟩, Fin.ext (by dsimp only; omega)⟩,
      fun ⟨j, hj⟩ => by subst hj; dsimp only; omega⟩
  rw [hbij, Finset.card_image_of_injective]
  · simp
  · intro _ _ h; have hv := congrArg Fin.val h; dsimp only at hv; exact Fin.ext (by omega)

/-- **Exact `∀ k ≥ 1` Welch-Optimal Nonnegative `k`-Sparse Collision Witness at `(2k - 1) μ = 1`
(`NeuralCollapseGeometry` Simplex-ETF Bridge):**
For EVERY sparsity `k ≥ 1`, `signedSimplexETF k` consists of `2k` unit atoms living in the
`(2k - 1)`-dimensional zero-sum hyperplane, achieves exact equiangular Welch-optimal coherence
`|⟨D_i, D_j⟩| = 1 / (2k - 1) = welchBound (2k - 1) (2k)` (right at `(2k - 1) μ = 1`), and
admits TWO DISTINCT **nonnegative** `k`-sparse vectors `a, b ≥ 0` with disjoint supports of exact
cardinality `k` producing the IDENTICAL signal `∑ a_i D_i = ∑ b_i D_i`. -/
theorem simplex_etf_sharp_uniqueness_failure (k : ℕ) (hk : 1 ≤ k) :
    ∃ (a b : Fin (2 * k) → ℝ),
      IsUnitDict (signedSimplexETF k) ∧
      (∀ i j : Fin (2 * k), i ≠ j →
        |inner ℝ (signedSimplexETF k i) (signedSimplexETF k j)| = 1 / (2 * (k : ℝ) - 1)) ∧
      (∀ i : Fin (2 * k), ∑ c : Fin (2 * k), (signedSimplexETF k i) c = 0) ∧
      (∀ i : Fin (2 * k), 0 ≤ a i ∧ 0 ≤ b i) ∧
      (coeffSupport a).card = k ∧
      (coeffSupport b).card = k ∧
      Disjoint (coeffSupport a) (coeffSupport b) ∧
      a ≠ b ∧
      (∑ i : Fin (2 * k), a i • signedSimplexETF k i) =
        (∑ i : Fin (2 * k), b i • signedSimplexETF k i) := by
  have h2k : 2 ≤ 2 * k := by omega
  have hetf := canonicalSimplexETF_isSimplexETF h2k
  have h2k1_pos : (0 : ℝ) < 2 * (k : ℝ) - 1 := by
    have : (1 : ℝ) ≤ (k : ℝ) := Nat.one_le_cast.mpr hk; linarith
  have hunit : IsUnitDict (signedSimplexETF k) := fun i => by
    unfold signedSimplexETF; split_ifs
    · exact hetf.1 i
    · rw [norm_neg]; exact hetf.1 i
  have hcoh : ∀ i j : Fin (2 * k), i ≠ j →
      |inner ℝ (signedSimplexETF k i) (signedSimplexETF k j)| = 1 / (2 * (k : ℝ) - 1) :=
    fun i j hij => by
      have hinner_abs :
          |inner ℝ (signedSimplexETF k i) (signedSimplexETF k j)| =
            |inner ℝ (canonicalSimplexETF (2 * k) i) (canonicalSimplexETF (2 * k) j)| := by
        unfold signedSimplexETF; split_ifs <;> simp [inner_neg_left, inner_neg_right, abs_neg]
      rw [hinner_abs, hetf.2 i j hij]
      unfold simplexCoherence
      rw [show ((2 * k : ℕ) : ℝ) - 1 = 2 * (k : ℝ) - 1 by push_cast; ring,
        abs_neg, abs_of_pos (div_pos one_pos h2k1_pos)]
  have hcoord_sum : ∀ i : Fin (2 * k), ∑ c : Fin (2 * k), (signedSimplexETF k i) c = 0 := fun i => by
    unfold signedSimplexETF; split_ifs
    · exact canonicalSimplexETF_coord_sum_zero (by omega) i
    · simp_rw [show ∀ c : Fin (2 * k), (-(canonicalSimplexETF (2 * k) i)) c =
          -((canonicalSimplexETF (2 * k) i) c) from fun _ => rfl,
        Finset.sum_neg_distrib, canonicalSimplexETF_coord_sum_zero (by omega) i, neg_zero]
  let a : Fin (2 * k) → ℝ := fun i => if i.1 < k then 1 else 0
  let b : Fin (2 * k) → ℝ := fun i => if k ≤ i.1 then 1 else 0
  have hsupp_a : coeffSupport a = Finset.univ.filter (fun i : Fin (2 * k) => i.1 < k) := by
    ext i; simp [mem_coeffSupport, a]
  have hsupp_b : coeffSupport b = Finset.univ.filter (fun i : Fin (2 * k) => k ≤ i.1) := by
    ext i; simp [mem_coeffSupport, b]
  refine ⟨a, b, hunit, hcoh, hcoord_sum,
    fun i => by dsimp only [a, b]; constructor <;> split_ifs <;> norm_num,
    by rw [hsupp_a, card_filter_lt_k],
    by rw [hsupp_b, card_filter_ge_k],
    by rw [hsupp_a, hsupp_b, Finset.disjoint_filter]; intro _ _ _ _; omega,
    fun hEq => by
      have h0 := congrFun hEq ⟨0, by omega⟩
      have hlt : (0 : ℕ) < k := by omega
      have hnotge : ¬ k ≤ 0 := by omega
      simp [a, b, hlt, hnotge] at h0,
    sub_eq_zero.mp ?_⟩
  rw [← Finset.sum_sub_distrib]
  have hterm : ∀ i : Fin (2 * k),
      a i • signedSimplexETF k i - b i • signedSimplexETF k i =
        canonicalSimplexETF (2 * k) i := fun i => by
    dsimp only [a, b, signedSimplexETF]
    by_cases hi : i.1 < k
    · simp [hi, show ¬ k ≤ i.1 by omega]
    · simp [hi, show k ≤ i.1 by omega]
  simp_rw [hterm]
  exact canonicalSimplexETF_sum_zero h2k

/-- **Exact Welch Attainment of `signedSimplexETF k`:**
The squared mutual coherence `(1 / (2k - 1))²` of `signedSimplexETF k` equals the exact Welch
lower bound `welchSq (2k - 1) (2k)`. -/
theorem signedSimplexETF_coherence_eq_welch (k : ℕ) (hk : 1 ≤ k) :
    1 / (2 * (k : ℝ) - 1) = welchBound (2 * k - 1) (2 * k) := by
  have h2k1_pos : (0 : ℝ) < 2 * (k : ℝ) - 1 := by
    have : (1 : ℝ) ≤ (k : ℝ) := Nat.one_le_cast.mpr hk; linarith
  have hmatch := simplex_etf_matches_welchSq (by omega : 2 ≤ 2 * k)
  unfold simplexCoherence at hmatch
  rw [show ((2 * k : ℕ) : ℝ) - 1 = 2 * (k : ℝ) - 1 by push_cast; ring, neg_sq] at hmatch
  unfold welchBound
  rw [← hmatch, Real.sqrt_sq (div_nonneg zero_le_one h2k1_pos.le)]

/-- **Universal Oversubscribed Nonnegative Collision Converse (`SuperpositionWelchInterference` Bridge):**
For EVERY oversubscribed matrix `F : Matrix (Fin d) (Fin M) ℝ` (`d < M`), splitting a nonzero
kernel vector from `oversubscribed_exists_nonzero_kernel` into positive and negative parts yields
two distinct nonnegative vectors `a, b ≥ 0` with disjoint supports satisfying `F *ᵥ a = F *ᵥ b`. -/
theorem oversubscribed_nonnegative_collision {d M : ℕ} (F : Matrix (Fin d) (Fin M) ℝ)
    (hM : d < M) :
    ∃ (a b : Fin M → ℝ),
      (∀ i : Fin M, 0 ≤ a i ∧ 0 ≤ b i) ∧
      Disjoint (coeffSupport a) (coeffSupport b) ∧
      a ≠ b ∧
      F.mulVec a = F.mulVec b := by
  obtain ⟨α, hα_ne, hα_ker⟩ := oversubscribed_exists_nonzero_kernel hM F
  let a : Fin M → ℝ := fun i => max (α i) 0
  let b : Fin M → ℝ := fun i => max (-α i) 0
  have hsub : a - b = α := funext fun i => by
    dsimp only [Pi.sub_apply, a, b]
    rcases le_total 0 (α i) with h | h
    · rw [max_eq_left h, max_eq_right (neg_nonpos.mpr h), sub_zero]
    · rw [max_eq_right h, max_eq_left (neg_nonneg.mpr h)]; ring
  refine ⟨a, b, fun _ => ⟨le_max_right _ _, le_max_right _ _⟩,
    Finset.disjoint_left.mpr fun i ha hb => ?_,
    fun hEq => hα_ne (by rw [← hsub, hEq, sub_self]),
    sub_eq_zero.mp (by rw [← Matrix.mulVec_sub, hsub, hα_ker])⟩
  rw [mem_coeffSupport] at ha hb; dsimp only [a, b] at ha hb
  rcases le_total 0 (α i) with h | h
  · rw [max_eq_right (neg_nonpos.mpr h)] at hb; exact hb rfl
  · rw [max_eq_right h] at ha; exact ha rfl

/-- **Explicit Collinear `k = 1` Collision Witness:**
For EVERY `d ≥ 1` and `M ≥ 2`, there exists an explicit unit-column matrix
`F : Matrix (Fin d) (Fin M) ℝ` with collinear columns (`μ = 1`) and two distinct `1`-sparse
nonnegative vectors `a, b ≥ 0` satisfying `F *ᵥ a = F *ᵥ b`. -/
theorem collinear_k1_collision_witness {d M : ℕ} (hd : 0 < d) (hM : 2 ≤ M) :
    ∃ (F : Matrix (Fin d) (Fin M) ℝ) (a b : Fin M → ℝ),
      IsUnitDictionary F ∧
      (∀ i : Fin M, 0 ≤ a i ∧ 0 ≤ b i) ∧
      (coeffSupport a).card = 1 ∧
      (coeffSupport b).card = 1 ∧
      a ≠ b ∧
      F.mulVec a = F.mulVec b := by
  let F : Matrix (Fin d) (Fin M) ℝ := fun r _ => if r.1 = 0 then (1 : ℝ) else 0
  let i0 : Fin M := ⟨0, by omega⟩
  let i1 : Fin M := ⟨1, by omega⟩
  let a : Fin M → ℝ := Pi.single i0 (1 : ℝ)
  let b : Fin M → ℝ := Pi.single i1 (1 : ℝ)
  have hunit : IsUnitDictionary F := fun _ => by
    simp only [gram, Matrix.mul_apply, Matrix.transpose_apply, F]
    rw [Finset.sum_eq_single (⟨0, hd⟩ : Fin d)]
    · simp
    · intro r _ hr; simp [show r.1 ≠ 0 from fun hz => hr (Fin.ext hz)]
    · intro hnot; exact (hnot (Finset.mem_univ _)).elim
  have hsupp : ∀ j : Fin M, coeffSupport (Pi.single j (1 : ℝ)) = {j} := fun j => by
    ext i; simp only [mem_coeffSupport, Finset.mem_singleton, Pi.single_apply]
    by_cases h : i = j <;> simp [h]
  refine ⟨F, a, b, hunit,
    fun i => by dsimp only [a, b]; simp only [Pi.single_apply]; constructor <;> split_ifs <;> norm_num,
    by rw [hsupp i0, Finset.card_singleton],
    by rw [hsupp i1, Finset.card_singleton],
    fun hEq => by
      have h0 := congrFun hEq i0
      have h01 : i0 ≠ i1 := fun h => by have hv := congrArg Fin.val h; simp [i0, i1] at hv
      simp [a, b, h01] at h0,
    funext fun r => ?_⟩
  simp only [Matrix.mulVec, dotProduct, a, b, Pi.single_apply]
  rw [Finset.sum_eq_single i0 (fun _ _ hj => by simp [hj]) (fun h => (h (Finset.mem_univ _)).elim),
    Finset.sum_eq_single i1 (fun _ _ hj => by simp [hj]) (fun h => (h (Finset.mem_univ _)).elim)]
  simp [F]

end WelchCeilingAndConverses

end AtlasWhitebox.Superposition.SparseSuperpositionExactRecovery
