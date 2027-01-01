import AtlasWhitebox.Emergence.AutoregressiveResponseRDT.TrajectoryTVCoupling
import AtlasWhitebox.Attention.AttentionSoftmaxPolytopeGeometry.DobrushinContraction

/-!
# Sharp total variation bounds for autoregressive trajectories

For finite history-dependent policies, a conditional TV budget `ε t` leaves at
least a fraction `1 - ε t` of the common prefix mass at time `t`. A single pair
of binary policies attains the resulting product bound at every horizon.

This is the finite-policy specialization of Theorem 2 in Abate, Redig and
Tkachev, *On the effect of perturbation of conditional probabilities in total
variation* (Statistics & Probability Letters 88, 2014), using half the ℓ¹ norm.
-/

namespace AtlasWhitebox.Emergence.SharpTrajectoryVariation

open scoped BigOperators
open VerificationKernel.Foundations.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.Attention.AttentionSoftmaxPolytopeGeometry (overlap tvDist_eq_one_sub_overlap)

private theorem overlap_eq_one_sub_variation {V : Type*} [Fintype V] {p q : V → ℝ}
    (hp : IsProbDist p) (hq : IsProbDist q) : overlap p q = 1 - tvDist p q := by
  have h : tvDist p q = 1 - overlap p q := tvDist_eq_one_sub_overlap hp.2 hq.2
  linarith

/-- Extending a prefix preserves at least the prefix-overlap-weighted conditional overlap. -/
theorem overlap_traj_succ_ge {V : Type*} [Fintype V] {P Q : ARPolicy V}
    (hP : IsValidARPolicy P) (hQ : IsValidARPolicy Q) (T : ℕ) :
    (∑ h : Fin T → V, min (trajProb P T h) (trajProb Q T h) * overlap (P T h) (Q T h)) ≤
      overlap (trajProb P (T + 1)) (trajProb Q (T + 1)) := by
  unfold overlap
  rw [Fintype.sum_equiv (finSuccEquivProd T V)
    (fun y => min (trajProb P (T + 1) y) (trajProb Q (T + 1) y))
    (fun z => min (trajProb P T z.1 * P T z.1 z.2) (trajProb Q T z.1 * Q T z.1 z.2))
    (fun _ => rfl), Fintype.sum_prod_type]
  refine Finset.sum_le_sum fun h _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun v _ => le_min ?_ ?_
  · exact mul_le_mul (min_le_left _ _) (min_le_left _ _)
      (le_min ((hP T h).1 v) ((hQ T h).1 v)) ((trajProb_isProbDist hP T).1 h)
  · exact mul_le_mul (min_le_right _ _) (min_le_right _ _)
      (le_min ((hP T h).1 v) ((hQ T h).1 v)) ((trajProb_isProbDist hQ T).1 h)

/-- A sharply attainable upper bound using per-time budgets for every conditional. -/
theorem trajectory_tv_le_one_sub_prod {V : Type*} [Fintype V] {P Q : ARPolicy V}
    (hP : IsValidARPolicy P) (hQ : IsValidARPolicy Q) (ε : ℕ → ℝ)
    (hε : ∀ t, ε t ∈ Set.Icc (0 : ℝ) 1)
    (hstep : ∀ t h, tvDist (P t h) (Q t h) ≤ ε t) (T : ℕ) :
    tvDist (trajProb P T) (trajProb Q T) ≤ 1 - ∏ t ∈ Finset.range T, (1 - ε t) := by
  have lower (n : ℕ) : (∏ t ∈ Finset.range n, (1 - ε t)) ≤ overlap (trajProb P n) (trajProb Q n) := by
    induction n with
    | zero =>
      rw [overlap_eq_one_sub_variation (trajProb_isProbDist hP 0) (trajProb_isProbDist hQ 0)]
      change _ ≤ 1 - tvDist (trajProb P 0) (trajProb P 0)
      simp [tvDist_self]
    | succ n ih =>
      rw [Finset.prod_range_succ]
      calc
        _ ≤ overlap (trajProb P n) (trajProb Q n) * (1 - ε n) :=
          mul_le_mul_of_nonneg_right ih (sub_nonneg.mpr (hε n).2)
        _ = ∑ h : Fin n → V, min (trajProb P n h) (trajProb Q n h) * (1 - ε n) :=
          Finset.sum_mul _ _ _
        _ ≤ ∑ h : Fin n → V, min (trajProb P n h) (trajProb Q n h) * overlap (P n h) (Q n h) := by
          refine Finset.sum_le_sum fun h _ => mul_le_mul_of_nonneg_left ?_ ?_
          · rw [overlap_eq_one_sub_variation (hP n h) (hQ n h)]
            exact sub_le_sub_left (hstep n h) 1
          · exact le_min ((trajProb_isProbDist hP n).1 h) ((trajProb_isProbDist hQ n).1 h)
        _ ≤ _ := overlap_traj_succ_ge hP hQ n
  have h := lower T
  rw [overlap_eq_one_sub_variation (trajProb_isProbDist hP T) (trajProb_isProbDist hQ T)] at h
  linarith

private def bernoulliPolicy (ε : ℕ → ℝ) : ARPolicy Bool :=
  fun t _ v => if v then 1 - ε t else ε t

private theorem bernoulliPolicy_valid {ε : ℕ → ℝ} (hε : ∀ t, ε t ∈ Set.Icc (0 : ℝ) 1) :
    IsValidARPolicy (bernoulliPolicy ε) := by
  intro t h
  refine ⟨?_, ?_⟩
  · intro v
    cases v
    · exact (hε t).1
    · exact sub_nonneg.mpr (hε t).2
  · simp [bernoulliPolicy]

private theorem bernoulli_all_true (ε : ℕ → ℝ) (n : ℕ) :
    trajProb (bernoulliPolicy ε) n (fun _ => true) = ∏ t ∈ Finset.range n, (1 - ε t) := by
  induction n with
  | zero => simp [trajProb]
  | succ n ih => simp [trajProb, bernoulliPolicy, ih, Finset.prod_range_succ]

/-- One pair attains every prescribed row budget and the trajectory envelope at every horizon. -/
theorem binary_trajectory_tv_attains_all_horizons (ε : ℕ → ℝ)
    (hε : ∀ t, ε t ∈ Set.Icc (0 : ℝ) 1) :
    ∃ P Q : ARPolicy Bool, IsValidARPolicy P ∧ IsValidARPolicy Q ∧
      (∀ t h, tvDist (P t h) (Q t h) = ε t) ∧
      ∀ T, tvDist (trajProb P T) (trajProb Q T) = 1 - ∏ t ∈ Finset.range T, (1 - ε t) := by
  let P := bernoulliPolicy (fun _ => 0)
  let Q := bernoulliPolicy ε
  have hP : IsValidARPolicy P := bernoulliPolicy_valid (fun _ => ⟨le_rfl, zero_le_one⟩)
  have hQ : IsValidARPolicy Q := bernoulliPolicy_valid hε
  have hrow (t : ℕ) (h : Fin t → Bool) : tvDist (P t h) (Q t h) = ε t := by
    simp [P, Q, bernoulliPolicy, tvDist, abs_of_nonneg (hε t).1]
    ring
  refine ⟨P, Q, hP, hQ, hrow, fun T => le_antisymm
    (trajectory_tv_le_one_sub_prod hP hQ ε hε (fun t h => (hrow t h).le) T) ?_⟩
  let y : Fin T → Bool := fun _ => true
  have hevent := abs_event_prob_sub_le_tvDist (trajProb_isProbDist hP T)
    (trajProb_isProbDist hQ T) ({y} : Finset (Fin T → Bool))
  simp only [Finset.sum_singleton] at hevent
  have hpoint := (le_abs_self (trajProb P T y - trajProb Q T y)).trans hevent
  simpa [P, Q, y, bernoulli_all_true] using hpoint

end AtlasWhitebox.Emergence.SharpTrajectoryVariation
