import SequenceOptim.Training.KLSoftmaxDuality.GibbsAndRLHF

/-!
# The KL cost of changing an event comparison

For a finite positive reference law, the least relative entropy needed to erase
an ordering of disjoint positive-mass events is attained by an exponential tilt.
The same law certifies all comparisons made on one joint distribution, including
sibling continuation events of a finite greedy trajectory.

The variational method is Csiszár's information projection (1975). For singleton
events, the scalar expression also occurs as an empirical mode error exponent
in Jain et al., *Sequential Community Mode Estimation*, Theorems 1–2 (2021).
-/

namespace AtlasWhitebox.DecisionContracts.KLEventDecisionRadius

open scoped BigOperators
open AlgebraicInference.Foundations.SoftmaxJacobian
open AlgebraicInference.Foundations.SoftmaxLipschitz
open AlgebraicInference.Foundations.DobrushinContraction
open SequenceOptim.Training.KLSoftmaxDuality

noncomputable section

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- Mass of a finite event under a law on outcomes. -/
def eventMass (q : ι → ℝ) (A : Finset ι) : ℝ := ∑ i ∈ A, q i

/-- The KL radius for protecting the strict order between events of masses a ≥ b > 0. -/
def comparisonRadius (a b : ℝ) : ℝ := -Real.log (1 - (Real.sqrt a - Real.sqrt b)^2)

private def signedReward (A B : Finset ι) (u : ℝ) (i : ι) : ℝ :=
  (if i ∈ B then u else 0) - (if i ∈ A then u else 0)

private theorem expectation_signedReward (q : ι → ℝ) (A B : Finset ι) (u : ℝ) :
    ∑ i, q i * signedReward A B u i = (eventMass q B - eventMass q A) * u := by
  simp only [signedReward, eventMass, mul_sub, mul_ite, mul_zero,
    Finset.sum_sub_distrib, Finset.sum_ite_mem_eq, ← Finset.sum_mul, sub_mul]

/-- **Attained KL radius.** Ties count as loss of strict order. The competitor
may put zero mass on individual outcomes. Within each event the optimizer keeps
the reference conditional proportions. -/
theorem event_comparison_least_kl (p : ι → ℝ) (hp : IsStrictProbVec p)
    (A B : Finset ι) (hAB : Disjoint A B)
    (hb : 0 < eventMass p B) (hle : eventMass p B ≤ eventMass p A) :
    IsLeast {d : ℝ | ∃ q : ι → ℝ, IsProbVec q ∧ eventMass q A ≤ eventMass q B ∧ klDiv q p = d}
      (comparisonRadius (eventMass p A) (eventMass p B)) := by
  have hnB : B.Nonempty := Finset.nonempty_of_ne_empty fun h => by simp [eventMass, h] at hb
  letI : Nonempty ι := ⟨hnB.choose⟩
  let x := Real.sqrt (eventMass p A)
  let y := Real.sqrt (eventMass p B)
  have hx : 0 < x := Real.sqrt_pos.mpr (hb.trans_le hle)
  have hy : 0 < y := Real.sqrt_pos.mpr hb
  have hx2 : x^2 = eventMass p A := Real.sq_sqrt (hb.trans_le hle).le
  have hy2 : y^2 = eventMass p B := Real.sq_sqrt hb.le
  let u := Real.log (x / y)
  have hu : 0 ≤ u := Real.log_nonneg ((one_le_div hy).mpr (Real.sqrt_le_sqrt hle))
  let r := signedReward A B u
  let Z := tiltedPartition p 1 r
  let qstar := tiltedSoftmax p 1 r
  have hstar : IsStrictProbVec qstar := tiltedSoftmax_isStrictProbVec hp.1 1 r
  have hpos : 0 < Z := tiltedPartition_pos hp.1 1 r
  have hplus : Real.exp u = x / y := Real.exp_log (div_pos hx hy)
  have hminus : Real.exp (-u) = y / x := by rw [Real.exp_neg, hplus, inv_div]
  have ha (i : ι) (hi : i ∈ A) : Real.exp (r i) = y / x := by
    simpa [r, signedReward, hi, Finset.disjoint_left.mp hAB hi] using hminus
  have hB (i : ι) (hi : i ∈ B) : Real.exp (r i) = x / y := by
    simpa [r, signedReward, hi, Finset.disjoint_right.mp hAB hi] using hplus
  have hpartTerm (i : ι) : p i * Real.exp (r i) =
      p i + (if i ∈ A then p i * (y / x - 1) else 0) +
            (if i ∈ B then p i * (x / y - 1) else 0) := by
    by_cases hi : i ∈ A
    · rw [ha i hi]; simp [hi, Finset.disjoint_left.mp hAB hi]; ring
    by_cases hj : i ∈ B
    · rw [hB i hj]; simp [hi, hj]; ring
    simp [r, signedReward, hi, hj]
  have hZ : Z = 1 - (x - y)^2 := by
    change (∑ i, p i * Real.exp (1 * r i)) = _
    simp only [one_mul]
    rw [Finset.sum_congr rfl fun i _ => hpartTerm i]
    simp only [Finset.sum_add_distrib, Finset.sum_ite_mem_eq, ← Finset.sum_mul, hp.2]
    change 1 + eventMass p A * (y / x - 1) + eventMass p B * (x / y - 1) = _
    rw [← hx2, ← hy2]
    field_simp [hx.ne', hy.ne']
    ring
  have hmass (S : Finset ι) (c : ℝ) (hc : ∀ i ∈ S, Real.exp (r i) = c) :
      eventMass qstar S = eventMass p S * c / Z := by
    unfold eventMass
    change (∑ i ∈ S, p i * Real.exp (1 * r i) / Z) = _
    simp only [one_mul, ← Finset.sum_div, Finset.sum_congr rfl fun i hi => congrArg (p i * ·) (hc i hi),
      Finset.sum_mul]
  have heq : eventMass qstar A = eventMass qstar B := by
    rw [hmass A _ ha, hmass B _ hB, ← hx2, ← hy2]
    field_simp [hx.ne', hy.ne']
  have hid (q : ι → ℝ) (hq : IsProbVec q) :
      (eventMass q B - eventMass q A) * u - klDiv q p =
        Real.log Z - klDiv q qstar := by
    have h := rlhf_kl_variational_identity hq hp.1 r (β := 1) (by norm_num)
    simpa only [r, expectation_signedReward, inv_one, one_mul, tiltedFreeEnergy] using h
  have hradius : comparisonRadius (eventMass p A) (eventMass p B) = -Real.log Z := by
    rw [hZ]; rfl
  rw [hradius]
  constructor
  · refine ⟨qstar, hstar.toProbVec, heq.le, ?_⟩
    have h := hid qstar hstar.toProbVec
    rw [heq, sub_self, zero_mul, klDiv_self] at h
    linarith
  · rintro _ ⟨q, hq, horder, rfl⟩
    linarith [hid q hq, klDiv_nonneg hq hstar, mul_nonneg (sub_nonneg.mpr horder) hu]

/-- A single whole-law budget preserves every strict event comparison exactly
when it is below every pair's radius. The comparison index may be infinite. -/
theorem strict_comparison_family_iff {τ : Type*} (p : ι → ℝ) (hp : IsStrictProbVec p)
    (A B : τ → Finset ι) (hAB : ∀ t, Disjoint (A t) (B t))
    (hb : ∀ t, 0 < eventMass p (B t)) (hle : ∀ t, eventMass p (B t) ≤ eventMass p (A t))
    (ε : ℝ) :
    (∀ q : ι → ℝ, IsProbVec q → klDiv q p ≤ ε → ∀ t, eventMass q (B t) < eventMass q (A t)) ↔
      ∀ t, ε < comparisonRadius (eventMass p (A t)) (eventMass p (B t)) := by
  have h t := event_comparison_least_kl p hp (A t) (B t) (hAB t) (hb t) (hle t)
  constructor
  · intro hsafe t
    by_contra! hbudget
    obtain ⟨q, hq, horder, hvalue⟩ := (h t).1
    exact (hsafe q hq (hvalue.trans_le hbudget) t).not_ge horder
  · intro hbudget q hq hcost t
    by_contra! horder
    exact ((hbudget t).trans_le ((h t).2 ⟨q, hq, horder, rfl⟩)).not_ge hcost

/-- The next-token cylinder at position t on a proposed finite path w. -/
def nextCylinder {V : Type*} [DecidableEq V] {n : ℕ} (trace : ι → Fin n → V)
    (w : Fin n → V) (t : Fin n) (v : V) : Finset ι :=
  Finset.univ.filter fun o => (∀ k : Fin n, k < t → trace o k = w k) ∧ trace o t = v

/-- Choose a strict greedy next token at every prefix of w under one trajectory law. -/
def strictGreedyPath {V : Type*} [DecidableEq V] {n : ℕ} (trace : ι → Fin n → V)
    (w : Fin n → V) (q : ι → ℝ) : Prop :=
  ∀ t j, j ≠ w t → eventMass q (nextCylinder trace w t j) < eventMass q (nextCylinder trace w t (w t))

/-- **Whole-trajectory KL warranty for greedy decisions.** All perturbed laws
with budget ε preserve every strict next-token choice exactly when each sibling
cylinder comparison has radius greater than ε. Trace maps allow multiple
outcomes to produce the same word. -/
theorem strict_greedy_path_kl_iff {V : Type*} [DecidableEq V] {n : ℕ}
    (trace : ι → Fin n → V) (w : Fin n → V) (p : ι → ℝ) (hp : IsStrictProbVec p)
    (hb : ∀ t j, j ≠ w t → 0 < eventMass p (nextCylinder trace w t j))
    (hle : ∀ t j, j ≠ w t → eventMass p (nextCylinder trace w t j) ≤
      eventMass p (nextCylinder trace w t (w t))) (ε : ℝ) :
    (∀ q : ι → ℝ, IsProbVec q → klDiv q p ≤ ε → strictGreedyPath trace w q) ↔
      ∀ t j, j ≠ w t → ε < comparisonRadius (eventMass p (nextCylinder trace w t (w t)))
        (eventMass p (nextCylinder trace w t j)) := by
  let I := (t : Fin n) × {j : V // j ≠ w t}
  let A (i : I) := nextCylinder trace w i.1 (w i.1)
  let B (i : I) := nextCylinder trace w i.1 i.2.val
  have disjoint (i : I) : Disjoint (A i) (B i) := by
    apply Finset.disjoint_left.mpr
    intro o hoA hoB
    have ha := (Finset.mem_filter.mp hoA).2.2
    have hb' := (Finset.mem_filter.mp hoB).2.2
    exact i.2.property (hb'.symm.trans ha)
  have hfamily := strict_comparison_family_iff p hp A B disjoint
    (fun i => hb _ _ i.2.property) (fun i => hle _ _ i.2.property) ε
  constructor
  · intro h t j hj
    exact hfamily.mp (fun q hq hcost i => h q hq hcost _ _ i.2.property) ⟨t, j, hj⟩
  · intro h q hq hcost t j hj
    exact hfamily.mpr (fun i => h _ _ i.2.property) q hq hcost ⟨t, j, hj⟩

/-- Factoring out the prefix probability s quantifies the cost discount for a
rare decision, even when its conditional token margin stays fixed. -/
theorem comparisonRadius_of_prefix_mass {s : ℝ} (hs : 0 ≤ s) (u v : ℝ) :
    comparisonRadius (s * u) (s * v) =
      -Real.log (1 - s * (Real.sqrt u - Real.sqrt v)^2) := by
  unfold comparisonRadius
  rw [Real.sqrt_mul hs, Real.sqrt_mul hs, ← mul_sub, mul_pow, Real.sq_sqrt hs]

end

end AtlasWhitebox.DecisionContracts.KLEventDecisionRadius
