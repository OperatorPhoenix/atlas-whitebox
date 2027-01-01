import SequenceOptim.Training.KLSoftmaxDuality.GibbsAndRLHF

/-!
# Information projection onto a prescribed categorical winner

For any finite positive reference weights, reduce all constraints q_i ≤ q_w to
one scalar threshold equation. Raising the desired coordinate to the threshold
and capping its competitors there yields an attained optimum after normalization.
For normalized weights the value is the KL distance to the specified winner
cone. Unnormalized weights also admit continuation penalties in KL control.
This uses the classical information-projection variational principle (Csiszár,
1975), specialized to simultaneous categorical comparisons.
-/

namespace AtlasWhitebox.DecisionContracts.MultiwayWinnerKL

open scoped BigOperators
open AlgebraicInference.Foundations.SoftmaxJacobian
open AlgebraicInference.Foundations.SoftmaxLipschitz
open AlgebraicInference.Foundations.DobrushinContraction
open SequenceOptim.Training.KLSoftmaxDuality

noncomputable section

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- The desired label's log increase must balance the total log decreases of
all rival weights above the cap. -/
def LevelEquation (a : ι → ℝ) (w : ι) (t : ℝ) : Prop :=
  t - Real.log (a w) = ∑ i ∈ Finset.univ.erase w, max (Real.log (a i) - t) 0

/-- Existence and uniqueness hold because the left side rises strictly while
the continuous sum of excesses on the right is nonincreasing. -/
theorem unique_pooling_level (a : ι → ℝ) (w : ι) : ∃! t : ℝ, LevelEquation a w t := by
  let g (t : ℝ) := ∑ i ∈ Finset.univ.erase w, max (Real.log (a i) - t) 0
  let l := Real.log (a w)
  let F (t : ℝ) := t - l - g t
  have hg : Antitone g := by
    intro s t h
    exact Finset.sum_le_sum fun i _ => max_le_max (sub_le_sub_left h _) le_rfl
  have hn t : 0 ≤ g t := Finset.sum_nonneg fun _ _ => le_max_right _ _
  have hab : l ≤ l + g l := le_add_of_nonneg_right (hn l)
  have hcont : Continuous F := by unfold F g; fun_prop
  have hinc : StrictMono F := by
    intro s t hst
    have h := hg hst.le
    dsimp [F]
    linarith
  have hlow : F l ≤ 0 := by dsimp [F]; linarith [hn l]
  have hhigh : 0 ≤ F (l + g l) := by dsimp [F]; linarith [hg hab]
  obtain ⟨t, _, ht⟩ := intermediate_value_Icc hab hcont.continuousOn ⟨hlow, hhigh⟩
  have iff_zero (s : ℝ) : LevelEquation a w s ↔ F s = 0 := sub_eq_zero.symm
  exact ⟨t, (iff_zero t).mpr ht, fun s hs => hinc.injective (((iff_zero s).mp hs).trans ht.symm)⟩

/-- Unnormalized winning weight after projection to the weak-order cone. -/
def pooledWeight (a : ι → ℝ) (w : ι) (t : ℝ) (i : ι) : ℝ :=
  if i = w then Real.exp t else min (a i) (Real.exp t)

/-- The explicit feasible optimizer. -/
def pooledLaw (a : ι → ℝ) (w : ι) (t : ℝ) (i : ι) : ℝ :=
  pooledWeight a w t i / ∑ j, pooledWeight a w t j

/-- **Capped geometric pooling.** The normalized clipped vector is feasible and
attains the least possible divergence. Competing policies can have zero masses. -/
theorem pooled_law_optimal (a : ι → ℝ) (ha : ∀ i, 0 < a i) (w : ι) (t : ℝ)
    (ht : LevelEquation a w t) :
    IsStrictProbVec (pooledLaw a w t) ∧ (∀ i, pooledLaw a w t i ≤ pooledLaw a w t w) ∧
    klDiv (pooledLaw a w t) a = -Real.log (∑ i, pooledWeight a w t i) ∧
    ∀ q : ι → ℝ, IsProbVec q → (∀ i, q i ≤ q w) →
      -Real.log (∑ i, pooledWeight a w t i) ≤ klDiv q a := by
  letI : Nonempty ι := ⟨w⟩
  let L (i : ι) := max (Real.log (a i) - t) 0
  let r (i : ι) := if i = w then t - Real.log (a w) else -L i
  let s := Finset.univ.erase w
  have hrow (i : ι) : a i * Real.exp (1 * r i) = pooledWeight a w t i := by
    rw [one_mul]
    by_cases hi : i = w
    · subst i; simp [r, pooledWeight, Real.exp_sub, Real.exp_log (ha w)]
      field_simp [(ha w).ne']
    · by_cases hc : Real.log (a i) ≤ t
      · have he := Real.exp_le_exp.mpr hc
        rw [Real.exp_log (ha i)] at he
        simp [r, hi, L, max_eq_right (sub_nonpos.mpr hc), min_eq_left he, pooledWeight]
      · have hgt := lt_of_not_ge hc
        have he := Real.exp_le_exp.mpr hgt.le
        rw [Real.exp_log (ha i)] at he
        simp [r, hi, L, max_eq_left (sub_nonneg.mpr hgt.le), neg_sub, Real.exp_sub,
          Real.exp_log (ha i), pooledWeight, min_eq_right he]
        field_simp [(ha i).ne']
  have hZ : tiltedPartition a 1 r = ∑ i, pooledWeight a w t i := Finset.sum_congr rfl fun i _ => hrow i
  have hzp := tiltedPartition_pos ha 1 r
  rw [hZ] at hzp
  have hstar : tiltedSoftmax a 1 r = pooledLaw a w t := by
    funext i
    simp only [tiltedSoftmax, pooledLaw, hZ, hrow]
  have hprob := tiltedSoftmax_isStrictProbVec ha 1 r
  rw [hstar] at hprob
  have hmax i : pooledLaw a w t i ≤ pooledLaw a w t w := by
    apply div_le_div_of_nonneg_right _ hzp.le
    by_cases hi : i = w
    · simp [hi]
    · simp [pooledWeight, hi]
  have hscore (q : ι → ℝ) :
      ∑ i, q i * r i = ∑ i ∈ s, (q w - q i) * L i := by
    rw [← Finset.add_sum_erase Finset.univ (fun i => q i * r i) (Finset.mem_univ w)]
    change q w * r w + ∑ i ∈ s, q i * r i = _
    have hsum : (∑ i ∈ s, q i * r i) = -(∑ i ∈ s, q i * L i) := by
      rw [← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl fun i hi => by simp [r, Finset.ne_of_mem_erase hi]
    rw [hsum]
    simp only [r, if_pos rfl]
    change t - Real.log (a w) = ∑ i ∈ s, L i at ht
    rw [ht, Finset.mul_sum, ← sub_eq_add_neg, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have hzero : (∑ i, pooledLaw a w t i * r i) = 0 := by
    rw [hscore]
    apply Finset.sum_eq_zero
    intro i hi
    by_cases hc : Real.log (a i) ≤ t
    · simp [L, max_eq_right (sub_nonpos.mpr hc)]
    · have he := Real.exp_le_exp.mpr (le_of_not_ge hc)
      rw [Real.exp_log (ha i)] at he
      simp [pooledLaw, pooledWeight, Finset.ne_of_mem_erase hi, min_eq_right he]
  have hid (q : ι → ℝ) (hq : IsProbVec q) := rlhf_kl_variational_identity hq ha r (β := 1) (by norm_num)
  refine ⟨hprob, hmax, ?_, ?_⟩
  · have h := hid _ hprob.toProbVec
    simp only [inv_one, one_mul, hzero, zero_sub, tiltedFreeEnergy, hZ, hstar, klDiv_self, sub_zero] at h
    linarith
  · intro q hq hwin
    have h := hid q hq
    simp only [inv_one, one_mul, tiltedFreeEnergy, hZ, hstar, hscore] at h
    have hex : 0 ≤ ∑ i ∈ s, (q w - q i) * L i :=
      Finset.sum_nonneg fun i _ => mul_nonneg (sub_nonneg.mpr (hwin i)) (le_max_right _ _)
    linarith [klDiv_nonneg hq hprob]

/-- Exact attained distance to a prescribed weak winner, using a sum over the
rival labels and one pooled mass for the desired label. -/
theorem multiway_winner_least_kl (a : ι → ℝ) (ha : ∀ i, 0 < a i) (w : ι) (t : ℝ)
    (ht : LevelEquation a w t) :
    IsLeast {d : ℝ | ∃ q : ι → ℝ, IsProbVec q ∧ (∀ i, q i ≤ q w) ∧ klDiv q a = d}
      (-Real.log (Real.exp t + ∑ i ∈ Finset.univ.erase w, min (a i) (Real.exp t))) := by
  obtain ⟨hprob, hwin, hval, hlower⟩ := pooled_law_optimal a ha w t ht
  have hsum : (∑ i, pooledWeight a w t i) =
      Real.exp t + ∑ i ∈ Finset.univ.erase w, min (a i) (Real.exp t) := by
    rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ w)]
    congr 1
    · simp [pooledWeight]
    · exact Finset.sum_congr rfl fun i hi => by simp [pooledWeight, Finset.ne_of_mem_erase hi]
  rw [← hsum]
  exact ⟨⟨_, hprob.toProbVec, hwin, hval⟩, fun _ ⟨q, hq, h, hd⟩ => hd ▸ hlower q hq h⟩

/-- The selected child alone incurs the continuation cost. Multiplying its
reference weight by Z integrates that continuation into the local KL problem. -/
def continuationWeights (p : ι → ℝ) (w : ι) (Z : ℝ) (i : ι) : ℝ :=
  p i * (if i = w then Z else 1)

private theorem continuation_kl (p q : ι → ℝ) (hp : ∀ i, 0 < p i) (hq : IsProbVec q)
    (w : ι) (Z : ℝ) (hZ : 0 < Z) :
    klDiv q (continuationWeights p w Z) = klDiv q p + q w * (-Real.log Z) := by
  have hterm (i : ι) : q i * Real.log (q i / continuationWeights p w Z i) =
      q i * Real.log (q i / p i) + (if i = w then q i * (-Real.log Z) else 0) := by
    by_cases hi : i = w
    · subst i; simp only [continuationWeights, ↓reduceIte]
      rcases eq_or_lt_of_le (hq.1 w) with hz | hz
      · rw [← hz]; simp
      · rw [← div_div, Real.log_div (div_pos hz (hp w)).ne' hZ.ne']; ring
    · simp [continuationWeights, hi]
  unfold klDiv
  rw [Finset.sum_congr rfl fun i _ => hterm i, Finset.sum_add_distrib]
  simp

/-- Possible conditional KL costs at a row, including the optimal continuation
only when the altered policy takes the prescribed token. -/
def pathStepCosts (row : (ι → ℝ) × ι) (S : Set ℝ) : Set ℝ :=
  {d | ∃ q : ι → ℝ, IsProbVec q ∧ (∀ i, q i ≤ q row.2) ∧
    ∃ c ∈ S, klDiv q row.1 + q row.2 * c = d}

/-- Exponentiated Bellman step using the unique multiway cap on continuation-adjusted weights. -/
def pathStepPartition (level : (ι → ℝ) → ι → ℝ) (row : (ι → ℝ) × ι) (Z : ℝ) : ℝ :=
  let a := continuationWeights row.1 row.2 Z
  Real.exp (level a row.2) + ∑ i ∈ Finset.univ.erase row.2, min (a i) (Real.exp (level a row.2))

private theorem path_step_law (level : (ι → ℝ) → ι → ℝ)
    (hlevel : ∀ a w, LevelEquation a w (level a w)) (row : (ι → ℝ) × ι)
    (hp : ∀ i, 0 < row.1 i) {S : Set ℝ} {Z : ℝ} (hZ : 0 < Z) (hS : IsLeast S (-Real.log Z)) :
    0 < pathStepPartition level row Z ∧
      IsLeast (pathStepCosts row S) (-Real.log (pathStepPartition level row Z)) := by
  let a := continuationWeights row.1 row.2 Z
  have ha i : 0 < a i := by
    by_cases h : i = row.2
    · simpa [a, continuationWeights, h] using mul_pos (hp row.2) hZ
    · simpa [a, continuationWeights, h] using hp i
  have he := multiway_winner_least_kl a ha row.2 (level a row.2) (hlevel a row.2)
  have hzpos : 0 < pathStepPartition level row Z :=
    add_pos_of_pos_of_nonneg (Real.exp_pos _) (Finset.sum_nonneg fun i _ => le_min (ha i).le (Real.exp_pos _).le)
  refine ⟨hzpos, ?_, ?_⟩
  · obtain ⟨q, hq, hwin, hd⟩ := he.1
    exact ⟨q, hq, hwin, _, hS.1, (continuation_kl row.1 q hp hq row.2 Z hZ).symm.trans hd⟩
  · rintro _ ⟨q, hq, hwin, c, hc, rfl⟩
    have hbound := he.2 ⟨q, hq, hwin, rfl⟩
    change -Real.log (pathStepPartition level row Z) ≤ klDiv q a at hbound
    rw [show klDiv q a = _ from continuation_kl row.1 q hp hq row.2 Z hZ] at hbound
    exact hbound.trans (add_le_add_right (mul_le_mul_of_nonneg_left (hS.2 hc) (hq.1 row.2)) _)

/-- **Prescribed finite-vocabulary path.** The target may change at each row.
The attained optimum of the entire reach-weighted path objective is computed by
the backward fold of the scalar cap, even when enforcing a later requirement
changes which earlier rival labels must pool with the desired token. -/
theorem multiway_path_partition_least (P : List ((ι → ℝ) × ι))
    (hP : ∀ row ∈ P, IsStrictProbVec row.1) (level : (ι → ℝ) → ι → ℝ)
    (hlevel : ∀ a w, LevelEquation a w (level a w)) :
    IsLeast (P.foldr pathStepCosts ({0} : Set ℝ)) (-Real.log (P.foldr (pathStepPartition level) 1)) := by
  suffices h : 0 < P.foldr (pathStepPartition level) 1 ∧
      IsLeast (P.foldr pathStepCosts ({0} : Set ℝ)) (-Real.log (P.foldr (pathStepPartition level) 1)) from h.2
  induction P with
  | nil => simp [IsLeast, lowerBounds]
  | cons r rs ih =>
    obtain ⟨hZ, hS⟩ := ih (fun i hi => hP i (by simp [hi]))
    exact path_step_law level hlevel r (hP r (by simp)).1 hZ hS

/-- The log pooling level selected by the existence and uniqueness theorem. -/
def poolingLevel (a : ι → ℝ) (w : ι) : ℝ := (unique_pooling_level a w).exists.choose

/-- Closed, attained value formula with no cap supplied by the caller. -/
theorem multiway_greedy_path_least (P : List ((ι → ℝ) × ι)) (hP : ∀ row ∈ P, IsStrictProbVec row.1) :
    IsLeast (P.foldr pathStepCosts ({0} : Set ℝ))
      (-Real.log (P.foldr (pathStepPartition poolingLevel) 1)) :=
  multiway_path_partition_least P hP poolingLevel (fun a w => (unique_pooling_level a w).exists.choose_spec)

end

end AtlasWhitebox.DecisionContracts.MultiwayWinnerKL
