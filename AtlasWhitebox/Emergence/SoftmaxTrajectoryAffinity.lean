import AtlasWhitebox.Emergence.EndToEndMicroToMacroStability.MasterFourGrainComposition

/-!
# Softmax logit oscillation and trajectory affinity

The Bhattacharyya coefficient of two distributions is the sum of their
pointwise geometric means. Centering the log likelihood ratio gives a sharp
one-step lower bound in terms of logit oscillation. Conditional affinities
compose along a shared prefix tree. The classical variation–affinity
inequality then bounds the TV distance of two full trajectory laws.
-/

namespace AtlasWhitebox.Emergence.SoftmaxTrajectoryAffinity

open scoped BigOperators
open VerificationKernel.Foundations.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.Emergence.EndToEndMicroToMacroStability
open AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge (softmax softmax_pos softmax_sum_one log_softmax)

/-- Bhattacharyya coefficient, also called Hellinger affinity. -/
noncomputable def affinity {V : Type*} [Fintype V] (p q : V → ℝ) : ℝ :=
  ∑ v, Real.sqrt (p v * q v)

private theorem centered_log_ratio {p q : ℝ} (hp : 0 < p) (hq : 0 < q) (c : ℝ) :
    q * Real.exp (-c) + p * Real.exp c =
      Real.sqrt (p * q) * (2 * Real.cosh ((Real.log q - Real.log p) / 2 - c)) := by
  have hs : Real.sqrt (p * q) = Real.exp ((Real.log p + Real.log q) / 2) := by
    rw [Real.exp_half, Real.exp_add, Real.exp_log hp, Real.exp_log hq]
  rw [hs, Real.cosh_eq]
  have hq' : Real.exp ((Real.log p + Real.log q) / 2) *
      Real.exp ((Real.log q - Real.log p) / 2 - c) = q * Real.exp (-c) := by
    rw [← Real.exp_add, show (Real.log p + Real.log q) / 2 +
      ((Real.log q - Real.log p) / 2 - c) = Real.log q + -c by ring,
      Real.exp_add, Real.exp_log hq]
  have hp' : Real.exp ((Real.log p + Real.log q) / 2) *
      Real.exp (-((Real.log q - Real.log p) / 2 - c)) = p * Real.exp c := by
    rw [← Real.exp_add, show (Real.log p + Real.log q) / 2 +
      -((Real.log q - Real.log p) / 2 - c) = Real.log p + c by ring,
      Real.exp_add, Real.exp_log hp]
  linarith

/-- The one-step overlap of square-root probabilities is at least the reciprocal
cosh of one quarter of the inverse-temperature-scaled logit oscillation. -/
theorem softmax_affinity_ge_inv_cosh {V : Type*} [Fintype V] [Nonempty V] {β : ℝ}
    (hβ : 0 ≤ β) (z z' : V → ℝ) :
    (Real.cosh (β * vecOsc (fun v => z' v - z v) / 4))⁻¹ ≤ affinity (softmax β z) (softmax β z') := by
  classical
  let d := fun v => z' v - z v
  let m := Finset.univ.inf' Finset.univ_nonempty d
  let M := Finset.univ.sup' Finset.univ_nonempty d
  let t := β * vecOsc d / 4
  let c := β * (M + m) / 4 +
    (Real.log (∑ v, Real.exp (β * z v)) - Real.log (∑ v, Real.exp (β * z' v))) / 2
  let p := softmax β z
  let q := softmax β z'
  have ht : 0 ≤ t := div_nonneg (mul_nonneg hβ (vecOsc_nonneg _)) (by norm_num)
  have hbound (v : V) : |(Real.log (q v) - Real.log (p v)) / 2 - c| ≤ t := by
    rw [show Real.log (q v) = _ from log_softmax β z' v, show Real.log (p v) = _ from log_softmax β z v]
    have hmin : m ≤ d v := Finset.inf'_le _ (Finset.mem_univ v)
    have hmax : d v ≤ M := Finset.le_sup' _ (Finset.mem_univ v)
    change _ ≤ β * (M - m) / 4
    dsimp only [d] at hmin hmax
    dsimp only [c]
    exact abs_le.mpr ⟨by nlinarith [mul_nonneg hβ (sub_nonneg.mpr hmin)],
      by nlinarith [mul_nonneg hβ (sub_nonneg.mpr hmax)]⟩
  have hpoint (v : V) :
      q v * Real.exp (-c) + p v * Real.exp c ≤ Real.sqrt (p v * q v) * (2 * Real.cosh t) := by
    rw [centered_log_ratio (softmax_pos β z v) (softmax_pos β z' v) c]
    have hcosh : Real.cosh ((Real.log (q v) - Real.log (p v)) / 2 - c) ≤ Real.cosh t :=
      Real.cosh_le_cosh.mpr (by simpa [abs_of_nonneg ht] using hbound v)
    exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hcosh (by norm_num)) (Real.sqrt_nonneg _)
  have hsum := Finset.sum_le_sum fun v (_ : v ∈ Finset.univ) => hpoint v
  rw [Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.sum_mul, ← Finset.sum_mul,
    show (∑ v, q v) = 1 from softmax_sum_one β z', show (∑ v, p v) = 1 from softmax_sum_one β z,
    one_mul, one_mul] at hsum
  change (Real.cosh t)⁻¹ ≤ ∑ v, Real.sqrt (p v * q v)
  apply (inv_le_iff_one_le_mul₀ (Real.cosh_pos t)).mpr
  have hc := Real.one_le_cosh c
  rw [Real.cosh_eq] at hc
  linarith

/-- Classical variation–affinity inequality for finite probability vectors. -/
theorem variation_sq_add_affinity_sq_le_one {V : Type*} [Fintype V] {p q : V → ℝ}
    (hp : IsProbDist p) (hq : IsProbDist q) : (tvDist p q)^2 + (affinity p q)^2 ≤ 1 := by
  let a := fun v => Real.sqrt (p v)
  let b := fun v => Real.sqrt (q v)
  have ha (v : V) : (a v)^2 = p v := Real.sq_sqrt (hp.1 v)
  have hb (v : V) : (b v)^2 = q v := Real.sq_sqrt (hq.1 v)
  have hab (v : V) : a v * b v = Real.sqrt (p v * q v) := (Real.sqrt_mul (hp.1 v) _).symm
  have hdiff (v : V) : |a v - b v| * (a v + b v) = |p v - q v| := by
    rw [← abs_of_nonneg (add_nonneg (Real.sqrt_nonneg (p v)) (Real.sqrt_nonneg (q v))) (a := a v + b v),
      ← abs_mul, ← ha v, ← hb v]
    congr 1
    ring
  have hm (v : V) : |a v - b v| ^ 2 = p v + q v - 2 * Real.sqrt (p v * q v) := by
    rw [sq_abs, ← hab v, ← ha v, ← hb v]
    ring
  have hplus (v : V) : (a v + b v) ^ 2 = p v + q v + 2 * Real.sqrt (p v * q v) := by
    rw [← hab v, ← ha v, ← hb v]
    ring
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun v => |a v - b v|) (fun v => a v + b v)
  simp_rw [hdiff, hm, hplus] at hcs
  rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_add_distrib,
    Finset.sum_add_distrib, ← Finset.mul_sum, hp.2, hq.2] at hcs
  unfold tvDist affinity
  nlinarith

/-- Opposing binary logit gaps attain the local affinity bound for every magnitude. -/
theorem binary_softmax_affinity_eq_inv_cosh {β δ : ℝ} (hβ : 0 ≤ β) (hδ : 0 ≤ δ) :
    let z : Fin 2 → ℝ := ![-(δ / 2), δ / 2]
    let z' : Fin 2 → ℝ := ![δ / 2, -(δ / 2)]
    affinity (softmax β z) (softmax β z') = (Real.cosh (β * δ / 2))⁻¹ := by
  intro z z'
  let t := β * δ / 2
  obtain ⟨hlinf, htv⟩ := softmax_tvDist_tanh_sharp_witness hβ hδ
  change linfDist z z' = δ at hlinf
  change tvDist (softmax β z) (softmax β z') = Real.tanh t at htv
  have hosc := vecOsc_le_two_mul_linfNorm (fun v => z' v - z v)
  change vecOsc (fun v => z' v - z v) ≤ 2 * linfDist z' z at hosc
  rw [linfDist_symm, hlinf] at hosc
  have hn := mul_nonneg hβ (vecOsc_nonneg (fun v => z' v - z v))
  have ht : 0 ≤ t := by dsimp [t]; positivity
  have hcosh : Real.cosh (β * vecOsc (fun v => z' v - z v) / 4) ≤ Real.cosh t := by
    apply Real.cosh_le_cosh.mpr
    rw [abs_of_nonneg (div_nonneg hn (by norm_num)), abs_of_nonneg ht]
    dsimp [t]
    nlinarith [mul_nonneg hβ (sub_nonneg.mpr hosc)]
  have lower := (inv_anti₀ (Real.cosh_pos _) hcosh).trans (softmax_affinity_ge_inv_cosh hβ z z')
  have hunit : (Real.tanh t)^2 + (Real.cosh t)⁻¹^2 = 1 := by
    rw [Real.tanh_eq_sinh_div_cosh]
    field_simp [(Real.cosh_pos t).ne']
    linarith [Real.cosh_sq_sub_sinh_sq t]
  have hcircle := variation_sq_add_affinity_sq_le_one (softmax_isProbDist β z) (softmax_isProbDist β z')
  rw [htv] at hcircle
  have hpos := inv_pos.mpr (Real.cosh_pos t)
  exact le_antisymm (by nlinarith [sq_nonneg (affinity (softmax β z) (softmax β z') - (Real.cosh t)⁻¹)]) lower

/-- Conditional affinities multiply as lower bounds even when rows depend on the full prefix. -/
theorem trajectory_affinity_ge_prod {V : Type*} [Fintype V] {P Q : ARPolicy V}
    (hP : IsValidARPolicy P) (hQ : IsValidARPolicy Q) (a : ℕ → ℝ) (ha : ∀ t, 0 ≤ a t)
    (hrow : ∀ t h, a t ≤ affinity (P t h) (Q t h)) (T : ℕ) :
    (∏ t ∈ Finset.range T, a t) ≤ affinity (trajProb P T) (trajProb Q T) := by
  induction T with
  | zero => simp [affinity, trajProb]
  | succ T ih =>
    rw [Finset.prod_range_succ]
    calc
      _ ≤ affinity (trajProb P T) (trajProb Q T) * a T := mul_le_mul_of_nonneg_right ih (ha T)
      _ = ∑ h : Fin T → V, Real.sqrt (trajProb P T h * trajProb Q T h) * a T := Finset.sum_mul _ _ _
      _ ≤ ∑ h : Fin T → V, Real.sqrt (trajProb P T h * trajProb Q T h) * affinity (P T h) (Q T h) :=
        Finset.sum_le_sum fun h _ => mul_le_mul_of_nonneg_left (hrow T h) (Real.sqrt_nonneg _)
      _ = affinity (trajProb P (T + 1)) (trajProb Q (T + 1)) := by
        unfold affinity
        rw [Fintype.sum_equiv (finSuccEquivProd T V)
          (fun y => Real.sqrt (trajProb P (T + 1) y * trajProb Q (T + 1) y))
          (fun z => Real.sqrt ((trajProb P T z.1 * P T z.1 z.2) * (trajProb Q T z.1 * Q T z.1 z.2)))
          (fun _ => rfl), Fintype.sum_prod_type]
        refine Finset.sum_congr rfl fun h _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun v _ => ?_
        rw [← Real.sqrt_mul (mul_nonneg ((trajProb_isProbDist hP T).1 h) ((trajProb_isProbDist hQ T).1 h))]
        congr 1
        ring

/-- A full trajectory variation bound under time-dependent scaled logit oscillation budgets. -/
theorem softmax_trajectory_variation_affinity_budget {V : Type*} [Fintype V] [Nonempty V]
    {β : ℝ} (hβ : 0 ≤ β) (Z Z' : (t : ℕ) → (Fin t → V) → V → ℝ) (b : ℕ → ℝ)
    (hb : ∀ t h, β * vecOsc (fun v => Z' t h v - Z t h v) ≤ b t) (T : ℕ) :
    (tvDist (trajProb (softmaxARPolicy β Z) T) (trajProb (softmaxARPolicy β Z') T))^2 +
      (∏ t ∈ Finset.range T, (Real.cosh (b t / 4))⁻¹)^2 ≤ 1 := by
  let P := softmaxARPolicy β Z
  let Q := softmaxARPolicy β Z'
  have hP : IsValidARPolicy P := softmaxARPolicy_isValid β Z
  have hQ : IsValidARPolicy Q := softmaxARPolicy_isValid β Z'
  let a := fun t => (Real.cosh (b t / 4))⁻¹
  have ha (t : ℕ) : 0 ≤ a t := inv_nonneg.mpr (Real.cosh_pos _).le
  have hrow (t : ℕ) (h : Fin t → V) : a t ≤ affinity (P t h) (Q t h) := by
    have h0 := mul_nonneg hβ (vecOsc_nonneg (fun v => Z' t h v - Z t h v))
    have ht := hb t h
    have hcosh : Real.cosh (β * vecOsc (fun v => Z' t h v - Z t h v) / 4) ≤ Real.cosh (b t / 4) := by
      apply Real.cosh_le_cosh.mpr
      rw [abs_of_nonneg (by linarith : 0 ≤ β * vecOsc (fun v => Z' t h v - Z t h v) / 4),
        abs_of_nonneg (by linarith : 0 ≤ b t / 4)]
      linarith
    exact (inv_anti₀ (Real.cosh_pos _) hcosh).trans (softmax_affinity_ge_inv_cosh hβ (Z t h) (Z' t h))
  have hh := trajectory_affinity_ge_prod hP hQ a ha hrow T
  have hn := Finset.prod_nonneg (s := Finset.range T) (fun t _ => ha t)
  have hsq := pow_le_pow_left₀ hn hh 2
  exact (add_le_add_right hsq _).trans
    (variation_sq_add_affinity_sq_le_one (trajProb_isProbDist hP T) (trajProb_isProbDist hQ T))

end AtlasWhitebox.Emergence.SoftmaxTrajectoryAffinity
