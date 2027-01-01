import AtlasWhitebox.Attention.AttentionSoftmaxPolytopeGeometry.SoftmaxLipschitz

namespace AtlasWhitebox.Attention.AttentionSoftmaxPolytopeGeometry
open VerificationKernel.Foundations.DecisionContracts
open VerificationKernel.Foundations.DecisionContracts
open AtlasWhitebox.DecisionContracts

open scoped BigOperators
open Finset Matrix
open VerificationKernel.Mechanics.Recovered.SoftmaxRemainder
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity

noncomputable section

/-! ### 3. Dobrushin Ergodicity & Multi-Layer Attention Rank-Collapse Contraction -/

section DobrushinContraction

variable {ι : Type*} [Fintype ι]

/-- Row-stochastic matrix predicate: nonnegative entries with every row summing to `1`. -/
def IsRowStochastic (A : Matrix ι ι ℝ) : Prop :=
  (∀ i j, 0 ≤ A i j) ∧ (∀ i, ∑ j, A i j = 1)

/-- Row-wise softmax attention matrix `A_{ij} = exp(L_{ij}) / ∑_k exp(L_{ik})`. -/
def rowSoftmax (L : Matrix ι ι ℝ) : Matrix ι ι ℝ :=
  Matrix.of fun i j => softmaxVec (L i) j

/-- Total variation distance `d_TV(p, q) = (1/2) ∑_j |p_j - q_j|`. -/
def tvDist (p q : ι → ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ j, |p j - q j|

/-- Overlap (minimum-mass) coefficient `∑_j min(p_j, q_j)`. -/
def overlap (p q : ι → ℝ) : ℝ :=
  ∑ j, min (p j) (q j)

/-- Exact TV-overlap duality: for any two unit-sum vectors `p, q`,
`(1/2) ∑_j |p_j - q_j| = 1 - ∑_j min(p_j, q_j)`. -/
theorem tvDist_eq_one_sub_overlap {p q : ι → ℝ} (hp : ∑ j, p j = 1) (hq : ∑ j, q j = 1) :
    tvDist p q = 1 - overlap p q := by
  unfold tvDist overlap
  have hpt : ∀ j, |p j - q j| = p j + q j - 2 * min (p j) (q j) := by
    intro j
    rcases le_total (p j) (q j) with h | h
    · rw [abs_of_nonpos (sub_nonpos.mpr h), min_eq_left h]; ring
    · rw [abs_of_nonneg (sub_nonneg.mpr h), min_eq_right h]; ring
  simp_rw [hpt]
  rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, hp, hq]
  ring

/-- Dobrushin ergodicity coefficient of a matrix `A`:
`τ(A) = (1/2) max_{i, i'} ∑_j |A_{ij} - A_{i'j}|`. -/
def dobrushin [Nonempty ι] (A : Matrix ι ι ℝ) : ℝ :=
  (1 / 2 : ℝ) * univ.sup' univ_nonempty (fun pq : ι × ι => ∑ j, |A pq.1 j - A pq.2 j|)

theorem tvDist_le_dobrushin [Nonempty ι] (A : Matrix ι ι ℝ) (i i' : ι) :
    tvDist (A i) (A i') ≤ dobrushin A := by
  unfold tvDist dobrushin
  have hle :
      (∑ j, |A i j - A i' j|) ≤
        univ.sup' univ_nonempty (fun pq : ι × ι => ∑ j, |A pq.1 j - A pq.2 j|) :=
    Finset.le_sup' (fun pq : ι × ι => ∑ j, |A pq.1 j - A pq.2 j|) (Finset.mem_univ (i, i'))
  linarith

theorem dobrushin_le_iff [Nonempty ι] (A : Matrix ι ι ℝ) (c : ℝ) :
    dobrushin A ≤ c ↔ ∀ i i' : ι, tvDist (A i) (A i') ≤ c := by
  constructor
  · intro h i i'
    exact (tvDist_le_dobrushin A i i').trans h
  · intro h
    unfold dobrushin
    have hsup :
        univ.sup' univ_nonempty (fun pq : ι × ι => ∑ j, |A pq.1 j - A pq.2 j|) ≤ 2 * c := by
      refine Finset.sup'_le _ _ fun pq _ => ?_
      have hpq := h pq.1 pq.2
      unfold tvDist at hpq
      linarith
    linarith

/-- Exact overlap formula for the Dobrushin ergodicity coefficient:
`τ(A) = 1 - min_{i, i'} ∑_j min(A_{ij}, A_{i'j})`. -/
theorem dobrushin_eq_one_sub_inf_overlap [Nonempty ι] {A : Matrix ι ι ℝ} (hA : IsRowStochastic A) :
    dobrushin A = 1 - univ.inf' univ_nonempty (fun pq : ι × ι => overlap (A pq.1) (A pq.2)) := by
  apply le_antisymm
  · rw [dobrushin_le_iff]
    intro i i'
    rw [tvDist_eq_one_sub_overlap (hA.2 i) (hA.2 i')]
    have hinf :
        univ.inf' univ_nonempty (fun pq : ι × ι => overlap (A pq.1) (A pq.2)) ≤
          overlap (A i) (A i') :=
      Finset.inf'_le (fun pq : ι × ι => overlap (A pq.1) (A pq.2)) (Finset.mem_univ (i, i'))
    linarith
  · have hle :
        1 - dobrushin A ≤
          univ.inf' univ_nonempty (fun pq : ι × ι => overlap (A pq.1) (A pq.2)) := by
      refine Finset.le_inf' _ _ fun pq _ => ?_
      have htv := tvDist_le_dobrushin A pq.1 pq.2
      rw [tvDist_eq_one_sub_overlap (hA.2 pq.1) (hA.2 pq.2)] at htv
      linarith
    linarith

theorem dobrushin_nonneg [Nonempty ι] (A : Matrix ι ι ℝ) : 0 ≤ dobrushin A := by
  obtain ⟨i₀⟩ := ‹Nonempty ι›
  have h0 : (0 : ℝ) ≤ tvDist (A i₀) (A i₀) := by
    unfold tvDist
    exact mul_nonneg (by norm_num) (Finset.sum_nonneg fun j _ => abs_nonneg _)
  exact h0.trans (tvDist_le_dobrushin A i₀ i₀)

theorem dobrushin_le_one [Nonempty ι] {A : Matrix ι ι ℝ} (hA : IsRowStochastic A) :
    dobrushin A ≤ 1 := by
  rw [dobrushin_le_iff]
  intro i i'
  rw [tvDist_eq_one_sub_overlap (hA.2 i) (hA.2 i')]
  have hnn : 0 ≤ overlap (A i) (A i') :=
    Finset.sum_nonneg fun j _ => le_min (hA.1 i j) (hA.1 i' j)
  linarith

/-- `τ(A) = 0` iff all rows of `A` are identical (rank-1 row-stochastic matrix). -/
theorem dobrushin_eq_zero_iff [Nonempty ι] (A : Matrix ι ι ℝ) :
    dobrushin A = 0 ↔ ∀ i i' j, A i j = A i' j := by
  constructor
  · intro h0 i i' j
    have htv : tvDist (A i) (A i') ≤ 0 := by
      rw [← h0]
      exact tvDist_le_dobrushin A i i'
    unfold tvDist at htv
    have hsum : ∑ k, |A i k - A i' k| = 0 :=
      le_antisymm (by linarith) (Finset.sum_nonneg fun k _ => abs_nonneg _)
    have hj : |A i j - A i' j| = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun k _ => abs_nonneg _).mp hsum j (Finset.mem_univ j)
    exact sub_eq_zero.mp (abs_eq_zero.mp hj)
  · intro heq
    apply le_antisymm _ (dobrushin_nonneg A)
    rw [dobrushin_le_iff]
    intro i i'
    unfold tvDist
    simp [heq i i']

/-- **Strict Contraction `< 1` under Positive Row Overlap:**
if every pair of rows `(i, i')` shares at least one strictly positive column `j`, then `τ(A) < 1`. -/
theorem dobrushin_lt_one_of_pos_overlap [Nonempty ι] {A : Matrix ι ι ℝ} (hA : IsRowStochastic A)
    (hov : ∀ i i' : ι, ∃ j : ι, 0 < A i j ∧ 0 < A i' j) :
    dobrushin A < 1 := by
  rw [dobrushin_eq_one_sub_inf_overlap hA]
  have hpos :
      0 < univ.inf' univ_nonempty (fun pq : ι × ι => overlap (A pq.1) (A pq.2)) := by
    rw [Finset.lt_inf'_iff]
    intro pq _
    obtain ⟨j, hj1, hj2⟩ := hov pq.1 pq.2
    exact Finset.sum_pos' (fun k _ => le_min (hA.1 pq.1 k) (hA.1 pq.2 k))
      ⟨j, Finset.mem_univ j, lt_min hj1 hj2⟩
  linarith

theorem rowSoftmax_isRowStochastic [Nonempty ι] (L : Matrix ι ι ℝ) :
    IsRowStochastic (rowSoftmax L) :=
  ⟨fun i j => le_of_lt (softmaxVec_pos (L i) j), fun i => softmaxVec_sum_one (L i)⟩

theorem rowSoftmax_pos [Nonempty ι] (L : Matrix ι ι ℝ) (i j : ι) :
    0 < rowSoftmax L i j :=
  softmaxVec_pos (L i) j

/-- **Every Finite-Logit Softmax Attention Matrix is a Strict Dobrushin Contraction (`τ < 1`).** -/
theorem rowSoftmax_dobrushin_lt_one [Nonempty ι] (L : Matrix ι ι ℝ) :
    dobrushin (rowSoftmax L) < 1 := by
  obtain ⟨j₀⟩ := ‹Nonempty ι›
  exact dobrushin_lt_one_of_pos_overlap (rowSoftmax_isRowStochastic L)
    (fun i i' => ⟨j₀, rowSoftmax_pos L i j₀, rowSoftmax_pos L i' j₀⟩)

/-! #### Universal Coupling / TV-Diameter Lemma & Submultiplicativity -/

/-- **Universal Coupling Inequality in Any Real Normed Space `E`:**
for any two unit-sum weight vectors `p, q : ι → ℝ`, any value map `V : ι → E`, and any pairwise
diameter bound `∀ j k, ‖V j - V k‖ ≤ D`,
`‖∑_j p_j • V_j - ∑_j q_j • V_j‖ ≤ d_TV(p, q) * D`. -/
theorem prob_diff_norm_le_tvDist_mul_diam {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {p q : ι → ℝ} (hp : ∑ j, p j = 1) (hq : ∑ j, q j = 1)
    (V : ι → E) {D : ℝ} (hD : ∀ j k : ι, ‖V j - V k‖ ≤ D) :
    ‖∑ j, p j • V j - ∑ j, q j • V j‖ ≤ tvDist p q * D := by
  let d : ι → ℝ := fun j => p j - q j
  let dp : ι → ℝ := fun j => max (d j) 0
  let dm : ι → ℝ := fun j => max (-d j) 0
  have hd_sub : ∀ j, dp j - dm j = d j := fun j => by
    dsimp [dp, dm]; rcases le_total 0 (d j) with h | h <;>
      simp [h, neg_nonpos.mpr, neg_nonneg.mpr]
  have hd_add : ∀ j, dp j + dm j = |d j| := fun j => by
    dsimp [dp, dm]; rcases le_total 0 (d j) with h | h
    · rw [max_eq_left h, max_eq_right (neg_nonpos.mpr h), add_zero, abs_of_nonneg h]
    · rw [max_eq_right h, max_eq_left (neg_nonneg.mpr h), zero_add, abs_of_nonpos h]
  have hsum_d : ∑ j, d j = 0 := by simp [d, Finset.sum_sub_distrib, hp, hq]
  have hsum_eq : ∑ j, dp j = ∑ j, dm j := by
    have : (∑ j, dp j) - ∑ j, dm j = 0 := by rw [← Finset.sum_sub_distrib]; simpa [hd_sub] using hsum_d
    linarith
  have hsum_add : (∑ j, dp j) + ∑ j, dm j = ∑ j, |d j| := by
    rw [← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun j _ => hd_add j
  have hsum_tv : ∑ j, dp j = tvDist p q := by unfold tvDist; linarith
  have hsum_dm_tv : ∑ j, dm j = tvDist p q := by linarith
  have htv_nn : 0 ≤ tvDist p q := hsum_tv ▸ Finset.sum_nonneg fun j _ => le_max_right _ _
  rcases eq_or_lt_of_le htv_nn with htv0 | htv_pos
  · have htv0' : tvDist p q = 0 := htv0.symm
    have hsum_abs0 : ∑ j, |d j| = 0 := by unfold tvDist at htv0'; linarith
    have hd0 : ∀ j, d j = 0 := fun j => abs_eq_zero.mp
      ((Finset.sum_eq_zero_iff_of_nonneg fun k _ => abs_nonneg _).mp hsum_abs0 j (Finset.mem_univ j))
    have hdiff0 : (∑ j, p j • V j) - ∑ j, q j • V j = 0 := by
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_eq_zero fun j _ => by rw [← sub_smul]; change d j • V j = 0; simp [hd0 j]
    rw [hdiff0, norm_zero, htv0', zero_mul]
  · have hdouble :
        tvDist p q • ((∑ j, p j • V j) - ∑ j, q j • V j) =
          ∑ j, ∑ k, (dp j * dm k) • (V j - V k) := by
      have hdiff_split : (∑ j, p j • V j) - ∑ j, q j • V j = (∑ j, dp j • V j) - ∑ k, dm k • V k := by
        rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl fun j _ => by rw [← sub_smul, ← sub_smul, hd_sub j]
      have hL : tvDist p q • ∑ j, dp j • V j = ∑ j, ∑ k, (dp j * dm k) • V j := by
        rw [← hsum_dm_tv, Finset.smul_sum]
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [smul_smul, Finset.sum_mul, Finset.sum_smul]
        exact Finset.sum_congr rfl fun k _ => by rw [mul_comm]
      have hR : tvDist p q • ∑ k, dm k • V k = ∑ j, ∑ k, (dp j * dm k) • V k := by
        rw [← hsum_tv, Finset.sum_smul]
        exact Finset.sum_congr rfl fun j _ => by rw [Finset.smul_sum]; simp_rw [smul_smul]
      rw [hdiff_split, smul_sub, hL, hR, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun j _ => by rw [← Finset.sum_sub_distrib]; simp_rw [smul_sub]
    have hnorm_le : tvDist p q * ‖∑ j, p j • V j - ∑ j, q j • V j‖ ≤ tvDist p q * (tvDist p q * D) := by
      have hlhs : tvDist p q * ‖∑ j, p j • V j - ∑ j, q j • V j‖ =
          ‖tvDist p q • (∑ j, p j • V j - ∑ j, q j • V j)‖ := by
        rw [norm_smul, Real.norm_of_nonneg htv_nn]
      rw [hlhs, hdouble]
      refine (norm_sum_le _ _).trans ((Finset.sum_le_sum fun j _ => norm_sum_le _ _).trans ?_)
      have hterm : ∑ j, ∑ k, ‖(dp j * dm k) • (V j - V k)‖ ≤ ∑ j, ∑ k, (dp j * dm k) * D :=
        Finset.sum_le_sum fun j _ => Finset.sum_le_sum fun k _ => by
          have hnn : 0 ≤ dp j * dm k := mul_nonneg (le_max_right _ _) (le_max_right _ _)
          rw [norm_smul, Real.norm_of_nonneg hnn]
          exact mul_le_mul_of_nonneg_left (hD j k) hnn
      refine hterm.trans_eq ?_
      rw [← hsum_tv, Finset.sum_mul]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [hsum_eq, Finset.sum_mul, Finset.mul_sum]
      exact Finset.sum_congr rfl fun k _ => by ring
    exact le_of_mul_le_mul_left hnorm_le htv_pos

theorem isRowStochastic_one [DecidableEq ι] : IsRowStochastic (1 : Matrix ι ι ℝ) := by
  refine ⟨fun i j => ?_, fun i => ?_⟩
  · by_cases h : i = j <;> simp [Matrix.one_apply, h]
  · simp [Matrix.one_apply]

theorem isRowStochastic_mul {A B : Matrix ι ι ℝ} (hA : IsRowStochastic A) (hB : IsRowStochastic B) :
    IsRowStochastic (A * B) := by
  refine ⟨fun i l => ?_, fun i => ?_⟩
  · rw [Matrix.mul_apply]
    exact Finset.sum_nonneg fun j _ => mul_nonneg (hA.1 i j) (hB.1 j l)
  · simp_rw [Matrix.mul_apply]
    rw [Finset.sum_comm]
    calc
      ∑ j, ∑ l, A i j * B j l = ∑ j, A i j * ∑ l, B j l :=
        Finset.sum_congr rfl fun j _ => (Finset.mul_sum _ _ _).symm
      _ = ∑ j, A i j * 1 := Finset.sum_congr rfl fun j _ => by rw [hB.2 j]
      _ = 1 := by simp [hA.2 i]

theorem isRowStochastic_pow [DecidableEq ι] {A : Matrix ι ι ℝ} (hA : IsRowStochastic A) :
    ∀ k : ℕ, IsRowStochastic (A ^ k)
  | 0 => by simpa using isRowStochastic_one
  | k + 1 => by
    rw [pow_succ]
    exact isRowStochastic_mul (isRowStochastic_pow hA k) hA

/-- **Exact Submultiplicativity of the Dobrushin Ergodicity Coefficient (`τ(A B) ≤ τ(A) τ(B)`):**
holds for every row-stochastic `A` and arbitrary real matrix `B`! -/
theorem dobrushin_mul_le [Nonempty ι] {A : Matrix ι ι ℝ} (hA : IsRowStochastic A)
    (B : Matrix ι ι ℝ) :
    dobrushin (A * B) ≤ dobrushin A * dobrushin B := by
  rw [dobrushin_le_iff]
  intro i i'
  -- Apply the universal coupling inequality in `PiLp 1 (fun _ : ι => ℝ)` (exact ℓ₁ norm!).
  let V : ι → PiLp 1 (fun _ : ι => ℝ) := fun j => WithLp.toLp 1 (B j)
  have hdiam : ∀ j k : ι, ‖V j - V k‖ ≤ 2 * dobrushin B := by
    intro j k
    have hnorm : ‖V j - V k‖ = ∑ l, |B j l - B k l| := by
      rw [PiLp.norm_eq_sum (p := (1 : ENNReal)) (by simp)]
      simp [V]
    rw [hnorm]
    have htv := tvDist_le_dobrushin B j k
    unfold tvDist at htv
    linarith
  have hcp := prob_diff_norm_le_tvDist_mul_diam (hA.2 i) (hA.2 i') V hdiam
  have hlhs :
      ‖∑ j, A i j • V j - ∑ j, A i' j • V j‖ = ∑ l, |(A * B) i l - (A * B) i' l| := by
    rw [PiLp.norm_eq_sum (p := (1 : ENNReal)) (by simp)]
    simp only [ENNReal.toReal_one, Real.rpow_one, one_div, inv_one, Real.norm_eq_abs]
    refine Finset.sum_congr rfl fun l _ => ?_
    simp [V, Matrix.mul_apply]
  rw [hlhs] at hcp
  have htvA : tvDist (A i) (A i') ≤ dobrushin A := tvDist_le_dobrushin A i i'
  have hBnn : 0 ≤ dobrushin B := dobrushin_nonneg B
  have h1 : tvDist ((A * B) i) ((A * B) i') ≤ tvDist (A i) (A i') * dobrushin B := by
    unfold tvDist at hcp ⊢
    linarith
  exact h1.trans (mul_le_mul_of_nonneg_right htvA hBnn)

/-- Exact power decay of the Dobrushin coefficient: `τ(A^L) ≤ τ(A)^L`. -/
theorem dobrushin_pow_le [Nonempty ι] [DecidableEq ι] {A : Matrix ι ι ℝ}
    (hA : IsRowStochastic A) :
    ∀ L : ℕ, dobrushin (A ^ L) ≤ (dobrushin A) ^ L
  | 0 => by
    rw [pow_zero, pow_zero]
    exact dobrushin_le_one isRowStochastic_one
  | L + 1 => by
    rw [pow_succ, pow_succ]
    exact (dobrushin_mul_le (isRowStochastic_pow hA L) A).trans
      (mul_le_mul_of_nonneg_right (dobrushin_pow_le hA L) (dobrushin_nonneg A))

/-! #### Exact Convex-Hull Diameter Contraction & Exponential Attention Rank-Collapse -/

/-- Value-tensor convex-hull diameter `diam(V) = max_{j, k} ‖V_j - V_k‖` in any normed space `E`. -/
def vecDiam [Nonempty ι] {E : Type*} [NormedAddCommGroup E] (V : ι → E) : ℝ :=
  univ.sup' univ_nonempty (fun pq : ι × ι => ‖V pq.1 - V pq.2‖)

theorem vecDiam_nonneg [Nonempty ι] {E : Type*} [NormedAddCommGroup E] (V : ι → E) :
    0 ≤ vecDiam V := by
  obtain ⟨i₀⟩ := ‹Nonempty ι›
  have h0 : (0 : ℝ) ≤ ‖V i₀ - V i₀‖ := norm_nonneg _
  exact h0.trans (Finset.le_sup' (fun pq : ι × ι => ‖V pq.1 - V pq.2‖) (Finset.mem_univ (i₀, i₀)))

/-- Linear application of an attention matrix `A` to token value vectors `V : ι → E`:
`(A V)_i = ∑_j A_{ij} • V_j`. -/
def matApply {E : Type*} [AddCommMonoid E] [Module ℝ E]
    (A : Matrix ι ι ℝ) (V : ι → E) (i : ι) : E :=
  ∑ j, A i j • V j

theorem matApply_mul {E : Type*} [AddCommGroup E] [Module ℝ E]
    (A B : Matrix ι ι ℝ) (V : ι → E) :
    matApply (A * B) V = matApply A (matApply B V) := by
  ext i
  unfold matApply
  simp_rw [Matrix.mul_apply, Finset.sum_smul, Finset.smul_sum, mul_smul]
  rw [Finset.sum_comm]

/-- **Pairwise Value-Difference Contraction:**
`∀ i i', ‖(A V)_i - (A V)_{i'}‖ ≤ τ(A) * diam(V)` in any real normed space `E`. -/
theorem matApply_diff_norm_le [Nonempty ι] {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {A : Matrix ι ι ℝ} (hA : IsRowStochastic A) (V : ι → E) (i i' : ι) :
    ‖matApply A V i - matApply A V i'‖ ≤ dobrushin A * vecDiam V := by
  have hD : ∀ j k : ι, ‖V j - V k‖ ≤ vecDiam V := fun j k =>
    Finset.le_sup' (fun pq : ι × ι => ‖V pq.1 - V pq.2‖) (Finset.mem_univ (j, k))
  have hcp := prob_diff_norm_le_tvDist_mul_diam (hA.2 i) (hA.2 i') V hD
  exact hcp.trans (mul_le_mul_of_nonneg_right (tvDist_le_dobrushin A i i') (vecDiam_nonneg V))

/-- **Exact Convex-Hull Diameter Contraction (`dobrushin_diam_contraction`):**
`diam(A V) ≤ τ(A) * diam(V)` for every row-stochastic matrix `A` and every `V : ι → E`. -/
theorem dobrushin_diam_contraction [Nonempty ι] {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {A : Matrix ι ι ℝ} (hA : IsRowStochastic A) (V : ι → E) :
    vecDiam (matApply A V) ≤ dobrushin A * vecDiam V :=
  Finset.sup'_le _ _ fun pq _ => matApply_diff_norm_le hA V pq.1 pq.2

/-- **Multi-Layer Power Contraction:** `diam(A^L V) ≤ τ(A)^L * diam(V)`. -/
theorem dobrushin_pow_diam_contraction [Nonempty ι] [DecidableEq ι]
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {A : Matrix ι ι ℝ} (hA : IsRowStochastic A) (V : ι → E) (L : ℕ) :
    vecDiam (matApply (A ^ L) V) ≤ (dobrushin A) ^ L * vecDiam V :=
  (dobrushin_diam_contraction (isRowStochastic_pow hA L) V).trans
    (mul_le_mul_of_nonneg_right (dobrushin_pow_le hA L) (vecDiam_nonneg V))

/-- **Arbitrary Layer-Sequence Contraction:** for any depth-`L` list of row-stochastic attention
matrices `As`, `diam(A_0 ⋯ A_{L-1} V) ≤ (∏_l τ(A_l)) * diam(V)`. -/
theorem dobrushin_chain_diam_contraction [Nonempty ι]
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (V : ι → E) :
    ∀ As : List (Matrix ι ι ℝ), (∀ A ∈ As, IsRowStochastic A) →
      vecDiam (As.foldr matApply V) ≤ (As.map dobrushin).prod * vecDiam V
  | [], _ => by simp
  | A :: As, hAs => by
    simp only [List.foldr_cons, List.map_cons, List.prod_cons]
    have hA : IsRowStochastic A := hAs A (List.mem_cons_self)
    have htail : ∀ B ∈ As, IsRowStochastic B := fun B hB => hAs B (List.mem_cons_of_mem A hB)
    calc
      vecDiam (matApply A (As.foldr matApply V))
        ≤ dobrushin A * vecDiam (As.foldr matApply V) := dobrushin_diam_contraction hA _
      _ ≤ dobrushin A * ((As.map dobrushin).prod * vecDiam V) :=
        mul_le_mul_of_nonneg_left (dobrushin_chain_diam_contraction V As htail) (dobrushin_nonneg A)
      _ = (dobrushin A * (As.map dobrushin).prod) * vecDiam V := by ring

/-- **Exponential Rank-1 Convergence across Pure-Attention Depth:**
whenever `IsRowStochastic A` and `τ(A) < 1`, `diam(A^L V) → 0` as `L → ∞`. -/
theorem dobrushin_pow_diam_tendsto_zero [Nonempty ι] [DecidableEq ι]
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {A : Matrix ι ι ℝ} (hA : IsRowStochastic A) (hlt : dobrushin A < 1) (V : ι → E) :
    Filter.Tendsto (fun L : ℕ => vecDiam (matApply (A ^ L) V)) Filter.atTop (nhds 0) := by
  have hpow : Filter.Tendsto (fun L : ℕ => (dobrushin A) ^ L * vecDiam V) Filter.atTop (nhds 0) := by
    have h0 := tendsto_pow_atTop_nhds_zero_of_lt_one (dobrushin_nonneg A) hlt
    simpa only [zero_mul] using h0.mul_const (vecDiam V)
  exact squeeze_zero (fun L => vecDiam_nonneg _)
    (fun L => dobrushin_pow_diam_contraction hA V L) hpow

/-- **Every Finite-Logit Softmax Attention Matrix Collapses Value Diameter Exponentially to `0`.** -/
theorem rowSoftmax_iterated_rank_collapse [Nonempty ι] [DecidableEq ι]
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (L : Matrix ι ι ℝ) (V : ι → E) :
    Filter.Tendsto (fun k : ℕ => vecDiam (matApply ((rowSoftmax L) ^ k) V)) Filter.atTop (nhds 0) :=
  dobrushin_pow_diam_tendsto_zero (rowSoftmax_isRowStochastic L) (rowSoftmax_dobrushin_lt_one L) V

/-- **Readout Logit Contraction Bridge (`ReadoutConvexity.logit`):**
after a row-stochastic attention layer `A`, token-to-token linear readout logit spread is
contracted by `‖a k‖ * τ(A) * diam(V)`. -/
theorem dobrushin_readout_logit_spread_le [Nonempty ι]
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {K : Type*}
    (a : K → E) (c : K → ℝ) (k : K) {A : Matrix ι ι ℝ} (hA : IsRowStochastic A)
    (V : ι → E) (i i' : ι) :
    |ReadoutConvexity.logit a c k (matApply A V i) -
        ReadoutConvexity.logit a c k (matApply A V i')| ≤
      ‖a k‖ * (dobrushin A * vecDiam V) := by
  unfold ReadoutConvexity.logit
  have hsub :
      (inner ℝ (a k) (matApply A V i) + c k) - (inner ℝ (a k) (matApply A V i') + c k) =
        inner ℝ (a k) (matApply A V i - matApply A V i') := by
    rw [inner_sub_right]
    ring
  rw [hsub]
  exact (abs_real_inner_le_norm (a k) (matApply A V i - matApply A V i')).trans
    (mul_le_mul_of_nonneg_left (matApply_diff_norm_le hA V i i') (norm_nonneg _))

end DobrushinContraction

end

end AtlasWhitebox.Attention.AttentionSoftmaxPolytopeGeometry
