import AtlasWhitebox.Emergence.SoftmaxTrajectoryAffinity

/-!
# Optimal variation of two adaptive softmax draws

The local problem is a weighted positive-part divergence under a bound on
likelihood-ratio spread. Its positive binary optimizer depends on the incoming
prefix odds. This evaluates the two-step, zero-global-parameter case of the
adaptive bounded-range recurrence of Dong, Durfee and Rogers (ICML 2020).
-/

namespace AtlasWhitebox.Emergence.OptimalTwoStepVariation

open scoped BigOperators
open VerificationKernel.Foundations.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.Emergence.EndToEndMicroToMacroStability
open AtlasWhitebox.Emergence.SoftmaxTrajectoryAffinity
open AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge (softmax softmax_pos softmax_sum_one log_softmax)

private theorem sum_pos_part {V : Type*} [Fintype V] [DecidableEq V] (f : V → ℝ) :
    (∑ i, max (f i) 0) = ∑ i ∈ Finset.univ.filter (fun i => 0 ≤ f i), f i := by
  rw [Finset.sum_filter]
  exact Finset.sum_congr rfl fun i _ => by by_cases h : 0 ≤ f i <;> simp [h, le_of_not_ge]

/-- For any event, the cross-ratio bound on atoms persists after aggregation
over the event and its complement. -/
private theorem event_cross {V : Type*} [Fintype V] [DecidableEq V] {p q : V → ℝ}
    (hp : IsProbDist p) (hq : IsProbDist q) {K : ℝ}
    (hcross : ∀ i j, p i * q j ≤ K * q i * p j) (S : Finset V) :
    (∑ i ∈ S, p i) * (1 - ∑ i ∈ S, q i) ≤ K * (∑ i ∈ S, q i) * (1 - ∑ i ∈ S, p i) := by
  have hpc : 1 - (∑ i ∈ S, p i) = ∑ j ∈ Sᶜ, p j := by linarith [Finset.sum_add_sum_compl S p, hp.2]
  have hqc : 1 - (∑ i ∈ S, q i) = ∑ j ∈ Sᶜ, q j := by linarith [Finset.sum_add_sum_compl S q, hq.2]
  rw [hpc, hqc, Finset.mul_sum S q K, Finset.sum_mul, Finset.sum_mul]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [Finset.mul_sum, Finset.mul_sum]
  exact Finset.sum_le_sum fun j _ => hcross i j

/-- The weighted one-step hockey-stick divergence has a universal quadratic
upper envelope. Incoming masses are written as `s²,d²`. -/
theorem weighted_profile_upper {V : Type*} [Fintype V] {p q : V → ℝ}
    (hp : IsProbDist p) (hq : IsProbDist q) {r s d : ℝ} (hr : 1 < r)
    (hcross : ∀ i j, p i * q j ≤ r^2 * q i * p j) :
    (∑ i, max (s^2 * p i - d^2 * q i) 0) ≤ (r*s - d)^2 / (r^2 - 1) := by
  classical
  let S := Finset.univ.filter (fun i => 0 ≤ s^2 * p i - d^2 * q i)
  let x := ∑ i ∈ S, p i
  let y := ∑ i ∈ S, q i
  have hy : 0 ≤ y := Finset.sum_nonneg fun i _ => hq.1 i
  have hc : x * (1-y) ≤ r^2 * y * (1-x) := event_cross hp hq hcross S
  have hk : 0 < r^2 - 1 := by nlinarith
  let D := 1 + (r^2 - 1)*y
  have hD : 0 < D := by dsimp [D]; positivity
  have hxy : 0 ≤ r^2*y - x*D := by dsimp [D]; nlinarith only [hc]
  rw [sum_pos_part, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
  change s^2*x - d^2*y ≤ _
  apply (le_div_iff₀ hk).mpr
  apply (le_of_mul_le_mul_right (a := D) · hD)
  have hnn := mul_nonneg (mul_nonneg (sq_nonneg s) hk.le) hxy
  dsimp [D] at *
  nlinarith only [hnn, sq_nonneg (r*s - d*(1+(r^2-1)*y))]

private def twoMass (x y : ℝ) : Bool → ℝ := fun i => if i then x else y

/-- Every interior weighted problem attains the envelope with two strictly positive rows. -/
theorem weighted_profile_sharp (r s d : ℝ) (hr : 1 < r) (hs : 0 < s) (hd : 0 < d)
    (hlo : d < r*s) (hhi : s < r*d) :
    ∃ p q : Bool → ℝ, IsProbDist p ∧ IsProbDist q ∧ (∀ i, 0 < p i ∧ 0 < q i) ∧
      (∀ i j, p i * q j ≤ r^2 * q i * p j) ∧
      (∑ i, max (s^2*p i - d^2*q i) 0) = (r*s-d)^2 / (r^2-1) := by
  let k := r^2 - 1
  let u := r*s - d
  let v := r*d - s
  have hk : 0 < k := by dsimp [k]; nlinarith
  have hu : 0 < u := sub_pos.mpr hlo
  have hv : 0 < v := sub_pos.mpr hhi
  have hr0 : 0 < r := lt_trans zero_lt_one hr
  let p := twoMass (r*u/(s*k)) (v/(s*k))
  let q := twoMass (u/(d*k)) (r*v/(d*k))
  have hpos (i) : 0 < p i ∧ 0 < q i := by cases i <;> dsimp [p,q,twoMass] <;> constructor <;> positivity
  have hp : IsProbDist p := by
    refine ⟨fun i => (hpos i).1.le, ?_⟩
    simp [p, twoMass]
    field_simp [hs.ne', hk.ne']
    dsimp [u,v,k]; ring
  have hq : IsProbDist q := by
    refine ⟨fun i => (hpos i).2.le, ?_⟩
    simp [q, twoMass]
    field_simp [hd.ne', hk.ne']
    dsimp [u,v,k]; ring
  have heq : p true * q false = r^2*q true*p false := by dsimp [p,q,twoMass]; ring
  have hrr : 1 ≤ r^2 := by linarith [show 0 < r^2-1 from hk]
  have hown (i j) : q i * p j ≤ r^2 * q i * p j := by
    have hh := mul_le_mul_of_nonneg_right hrr (mul_nonneg ((hpos i).2.le) ((hpos j).1.le))
    linarith
  refine ⟨p,q,hp,hq,hpos,?_,?_⟩
  · intro i j
    cases i <;> cases j
    · simpa [mul_comm] using hown false false
    · calc p false*q true ≤ q false*p true := by nlinarith [heq, hown true false]
           _ ≤ _ := hown false true
    · exact heq.le
    · simpa [mul_comm] using hown true true
  · have htrue : s^2 * p true - d^2 * q true = u^2/k := by
      dsimp [p,q,twoMass]
      field_simp [hs.ne', hd.ne', hk.ne']
      dsimp [u]; ring
    have hfalse : s^2 * p false - d^2 * q false = -(v^2/k) := by
      dsimp [p,q,twoMass]
      field_simp [hs.ne', hd.ne', hk.ne']
      dsimp [v]; ring
    rw [Fintype.sum_bool, htrue, hfalse, max_eq_left (div_nonneg (sq_nonneg u) hk.le),
      max_eq_right (neg_nonpos.mpr (div_nonneg (sq_nonneg v) hk.le))]
    simp [u,k]

private theorem variation_as_positive_sum {V : Type*} [Fintype V] [Nonempty V] {p q : V → ℝ}
    (hp : IsProbDist p) (hq : IsProbDist q) :
    tvDist p q = ∑ i, max (p i - q i) 0 := by
  classical
  rw [tvDist_symm, tvDist_eq_sum_pos_part hq hp, sum_pos_part]
  simp only [sub_nonneg]

private theorem two_step_tv_eq {V : Type*} [Fintype V] [Nonempty V] {P Q : ARPolicy V}
    (hP : IsValidARPolicy P) (hQ : IsValidARPolicy Q) :
    tvDist (trajProb P 2) (trajProb Q 2) =
      ∑ i : V, ∑ j : V, max (P 0 Fin.elim0 i * P 1 (fun _ => i) j -
        Q 0 Fin.elim0 i * Q 1 (fun _ => i) j) 0 := by
  rw [variation_as_positive_sum (trajProb_isProbDist hP 2) (trajProb_isProbDist hQ 2)]
  let e : (Fin 2 → V) ≃ V × V := (finSuccEquivProd 1 V).trans ((Equiv.funUnique (Fin 1) V).prodCongr (Equiv.refl V))
  let g := fun z : V × V => max (P 0 Fin.elim0 z.1 * P 1 (fun _ => z.1) z.2 -
    Q 0 Fin.elim0 z.1 * Q 1 (fun _ => z.1) z.2) 0
  refine (Fintype.sum_equiv e _ g ?_).trans (Fintype.sum_prod_type g)
  intro y
  have hnil (z : Fin 0 → V) : z = Fin.elim0 := Subsingleton.elim _ _
  have hpre : (fun i : Fin 1 => y i.castSucc) = (fun _ : Fin 1 => y 0) := by
    funext i; fin_cases i; rfl
  simp [g,e, finSuccEquivProd, Equiv.funUnique, Equiv.piUnique, trajProb, hpre, hnil]

/-- On positive softmax rows, the projective likelihood-ratio spread is exactly
bounded by the oscillation of the additive logit change. -/
theorem softmax_cross_iff_osc {V : Type*} [Fintype V] [Nonempty V] (z z' : V → ℝ)
    (r : ℝ) (hr : 0 < r) :
    (∀ i j, softmax 1 z i * softmax 1 z' j ≤ r^4 * softmax 1 z' i * softmax 1 z j) ↔
      vecOsc (fun v => z' v - z v) ≤ 4*Real.log r := by
  classical
  let f := fun v => z' v - z v
  have local_iff (i j : V) :
      softmax 1 z i * softmax 1 z' j ≤ r^4 * softmax 1 z' i * softmax 1 z j ↔
        f j - f i ≤ 4 * Real.log r := by
    have hp := softmax_pos 1 z
    have hq := softmax_pos 1 z'
    rw [← Real.log_le_log_iff (mul_pos (hp i) (hq j)) (mul_pos (mul_pos (pow_pos hr _) (hq i)) (hp j)),
      Real.log_mul (hp i).ne' (hq j).ne', Real.log_mul (mul_pos (pow_pos hr _) (hq i)).ne' (hp j).ne',
      Real.log_mul (pow_pos hr _).ne' (hq i).ne', Real.log_pow]
    simp only [log_softmax, one_mul, f, Nat.cast_ofNat]
    constructor <;> intro h <;> linarith
  constructor
  · intro h
    obtain ⟨i, _, hi⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty f
    obtain ⟨j, _, hj⟩ := Finset.exists_mem_eq_sup' Finset.univ_nonempty f
    change Finset.univ.sup' Finset.univ_nonempty f - Finset.univ.inf' Finset.univ_nonempty f ≤ _
    rw [hj, hi]
    exact (local_iff i j).mp (h i j)
  · intro h i j
    apply (local_iff i j).mpr
    apply le_trans _ h
    exact sub_le_sub (Finset.le_sup' f (Finset.mem_univ j)) (Finset.inf'_le f (Finset.mem_univ i))

private theorem sum_quadratic_profile {V : Type*} [Fintype V] {p q : V → ℝ}
    (hp : IsProbDist p) (hq : IsProbDist q) (r : ℝ) :
    (∑ i, (r^2 * Real.sqrt (p i) - Real.sqrt (q i))^2) =
      r^4 + 1 - 2*r^2 * affinity p q := by
  have hterm (i) : (r^2 * Real.sqrt (p i) - Real.sqrt (q i))^2 =
      r^4 * p i + q i - 2*r^2 * Real.sqrt (p i * q i) := by
    rw [Real.sqrt_mul (hp.1 i)]
    nlinarith only [Real.sq_sqrt (hp.1 i), Real.sq_sqrt (hq.1 i),
      congrArg (r^4 * ·) (Real.sq_sqrt (hp.1 i))]
  simp_rw [hterm]
  rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hp.2, hq.2, mul_one]
  rfl

/-- Worst-case variation at depth two with identical per-prefix logit oscillation budgets. -/
theorem adaptive_two_step_upper {V : Type*} [Fintype V] [Nonempty V]
    (r : ℝ) (hr : 1 < r) (Z Z' : (t : ℕ) → (Fin t → V) → V → ℝ)
    (hb : ∀ t < 2, ∀ h, vecOsc (fun v => Z' t h v - Z t h v) ≤ 4 * Real.log r) :
    tvDist (trajProb (softmaxARPolicy 1 Z) 2) (trajProb (softmaxARPolicy 1 Z') 2) ≤
      (r^4 + 1 - 4*r^3/(1+r^2))/(r^4-1) := by
  let P := softmaxARPolicy 1 Z
  let Q := softmaxARPolicy 1 Z'
  let p := P 0 Fin.elim0
  let q := Q 0 Fin.elim0
  have hP := softmaxARPolicy_isValid 1 Z
  have hQ := softmaxARPolicy_isValid 1 Z'
  have hp : IsProbDist p := hP 0 Fin.elim0
  have hq : IsProbDist q := hQ 0 Fin.elim0
  have hr0 := lt_trans zero_lt_one hr
  have hr2 : 1 < r^2 := by nlinarith
  have hr4 : 0 < r^4-1 := by nlinarith [sq_nonneg (r^2-1)]
  have hcross (i : V) := (softmax_cross_iff_osc (Z 1 (fun _ => i)) (Z' 1 (fun _ => i)) r hr0).mpr
    (hb 1 (by decide) (fun _ => i))
  have hlocal (i : V) : (∑ j, max (p i * P 1 (fun _ => i) j - q i * Q 1 (fun _ => i) j) 0) ≤
      (r^2 * Real.sqrt (p i) - Real.sqrt (q i))^2 / (r^4-1) := by
    have h := weighted_profile_upper (s := Real.sqrt (p i)) (d := Real.sqrt (q i))
      (hP 1 (fun _ => i)) (hQ 1 (fun _ => i)) hr2 (by simpa [softmaxARPolicy, ← pow_mul] using hcross i)
    simpa [Real.sq_sqrt (hp.1 i), Real.sq_sqrt (hq.1 i), ← pow_mul, p, q, P, Q] using h
  have hosc := hb 0 (by decide) Fin.elim0
  let ω := vecOsc (fun v => Z' 0 Fin.elim0 v - Z 0 Fin.elim0 v)
  have hω : 0 ≤ ω := vecOsc_nonneg _
  have hlog : 0 ≤ Real.log r := Real.log_nonneg hr.le
  have hcosh : Real.cosh (ω/4) ≤ Real.cosh (Real.log r) := by
    apply Real.cosh_le_cosh.mpr
    rw [abs_of_nonneg (div_nonneg hω (by norm_num)), abs_of_nonneg hlog]
    change ω ≤ _ at hosc; linarith
  have ha : (Real.cosh (Real.log r))⁻¹ ≤ affinity p q :=
    (inv_anti₀ (Real.cosh_pos _) hcosh).trans (by
      simpa [ω,p,q,P,Q,softmaxARPolicy] using
        (softmax_affinity_ge_inv_cosh (β := 1) zero_le_one (Z 0 Fin.elim0) (Z' 0 Fin.elim0)))
  have hid : (Real.cosh (Real.log r))⁻¹ = 2*r/(1+r^2) := by
    rw [Real.cosh_eq, Real.exp_neg, Real.exp_log hr0]
    field_simp [hr0.ne']; ring
  rw [hid] at ha
  change tvDist (trajProb P 2) (trajProb Q 2) ≤ _
  rw [two_step_tv_eq hP hQ]
  refine (Finset.sum_le_sum fun i _ => hlocal i).trans ?_
  rw [← Finset.sum_div, sum_quadratic_profile hp hq]
  apply div_le_div_of_nonneg_right _ hr4.le
  have hh := mul_le_mul_of_nonneg_left ha (by positivity : 0 ≤ 2*r^2)
  have hre : 2*r^2*(2*r/(1+r^2)) = 4*r^3/(1+r^2) := by ring
  linarith

private theorem softmax_log_prob {V : Type*} [Fintype V] {p : V → ℝ} (hp : IsProbDist p)
    (hpos : ∀ i, 0 < p i) : softmax 1 (fun i => Real.log (p i)) = p := by
  funext i
  simp [softmax, Real.exp_log (hpos _), hp.2]

/-- Two positive binary conditional laws attain the optimum at every strictly positive budget. -/
theorem adaptive_two_step_sharp (r : ℝ) (hr : 1 < r) :
    ∃ Z Z' : (t : ℕ) → (Fin t → Bool) → Bool → ℝ,
      (∀ t < 2, ∀ h, vecOsc (fun v => Z' t h v - Z t h v) ≤ 4*Real.log r) ∧
      tvDist (trajProb (softmaxARPolicy 1 Z) 2) (trajProb (softmaxARPolicy 1 Z') 2) =
      (r^4 + 1 - 4*r^3/(1+r^2))/(r^4-1) := by
  classical
  let s := twoMass r 1
  let d := twoMass 1 r
  let D := 1+r^2
  let p := fun i => (s i)^2/D
  let q := fun i => (d i)^2/D
  have hr0 := lt_trans zero_lt_one hr
  have hr2 : 1 < r^2 := by nlinarith
  have hD : 0 < D := by dsimp [D]; positivity
  have hr4 : 0 < r^4-1 := by nlinarith [sq_nonneg (r^2-1)]
  have hs (i) : 0 < s i := by cases i <;> simp [s,twoMass,hr0]
  have hd (i) : 0 < d i := by cases i <;> simp [d,twoMass,hr0]
  have hpos (i) : 0 < p i ∧ 0 < q i := ⟨div_pos (pow_pos (hs i) _) hD, div_pos (pow_pos (hd i) _) hD⟩
  have hp : IsProbDist p := by
    refine ⟨fun i => (hpos i).1.le, ?_⟩
    rw [Fintype.sum_bool]
    change r^2/D + 1^2/D = 1
    rw [← add_div,one_pow,add_comm (r^2),div_self hD.ne']
  have hq : IsProbDist q := by
    refine ⟨fun i => (hpos i).2.le, ?_⟩
    rw [Fintype.sum_bool]
    change 1^2/D + r^2/D = 1
    rw [← add_div,one_pow,div_self hD.ne']
  have hcross0 (i j) : p i*q j ≤ r^4*q i*p j := by
    have hr8 : 1 ≤ r^8 := one_le_pow₀ hr.le
    cases i <;> cases j <;> simp only [p,q,s,d,twoMass, Bool.false_eq_true, ↓reduceIte, one_pow] <;>
      field_simp [hD.ne'] <;> nlinarith [mul_nonneg (sq_nonneg r) hr4.le]
  have hnext (i : Bool) := weighted_profile_sharp (r^2) (s i) (d i) hr2 (hs i) (hd i)
    (by cases i <;> dsimp [s,d,twoMass] <;> nlinarith [mul_pos hr0 (sub_pos.mpr hr2)])
    (by cases i <;> dsimp [s,d,twoMass] <;> nlinarith [mul_pos hr0 (sub_pos.mpr hr2)])
  choose a b hA hB hpos1 hcross1 hval using hnext
  let P : ARPolicy Bool := fun t h => if ht : t = 0 then p else a (h ⟨0,Nat.pos_of_ne_zero ht⟩)
  let Q : ARPolicy Bool := fun t h => if ht : t = 0 then q else b (h ⟨0,Nat.pos_of_ne_zero ht⟩)
  have hP : IsValidARPolicy P := by intro t h; by_cases ht : t=0 <;> simp [P,ht,hp,hA]
  have hQ : IsValidARPolicy Q := by intro t h; by_cases ht : t=0 <;> simp [Q,ht,hq,hB]
  have hstrict (t) (h : Fin t → Bool) (i) : 0 < P t h i ∧ 0 < Q t h i := by
    by_cases ht : t=0
    · simpa [P,Q,ht] using hpos i
    · simpa [P,Q,ht] using hpos1 (h ⟨0,Nat.pos_of_ne_zero ht⟩) i
  let Z := fun t (h : Fin t → Bool) i => Real.log (P t h i)
  let Z' := fun t (h : Fin t → Bool) i => Real.log (Q t h i)
  have hZ (t) (h : Fin t → Bool) : softmax 1 (Z t h) = P t h := softmax_log_prob (hP t h) (fun i => (hstrict t h i).1)
  have hZ' (t) (h : Fin t → Bool) : softmax 1 (Z' t h) = Q t h := softmax_log_prob (hQ t h) (fun i => (hstrict t h i).2)
  refine ⟨Z,Z',?_,?_⟩
  · intro t _ h
    apply (softmax_cross_iff_osc _ _ _ hr0).mp
    rw [hZ,hZ']
    by_cases ht : t = 0
    · simpa [P,Q,ht] using hcross0
    · simpa [P,Q,ht, ← pow_mul] using hcross1 (h ⟨0,Nat.pos_of_ne_zero ht⟩)
  · have h1 : softmaxARPolicy 1 Z = P := funext fun t => funext (hZ t)
    have h2 : softmaxARPolicy 1 Z' = Q := funext fun t => funext (hZ' t)
    rw [h1,h2,two_step_tv_eq hP hQ]
    change (∑ i, ∑ j, max (p i * a i j - q i * b i j) 0) = _
    have hnormalized i : (∑ j, max (p i * a i j - q i * b i j) 0) =
        ((r^2 * s i - d i)^2 / (r^4 - 1)) / D := by
      rw [← show (∑ j, max ((s i)^2 * a i j - (d i)^2 * b i j) 0) =
        (r^2 * s i - d i)^2 / (r^4 - 1) by simpa [← pow_mul] using hval i, Finset.sum_div]
      apply Finset.sum_congr rfl
      intro j _
      rw [← max_div_div_right hD.le, zero_div]
      congr 1
      dsimp [p,q]; ring
    rw [Finset.sum_congr rfl (fun i _ => hnormalized i)]
    simp only [Fintype.sum_bool,s,d,twoMass, ↓reduceIte, Bool.false_eq_true]
    dsimp [D]
    field_simp [hr4.ne', show 1+r^2 ≠ 0 from hD.ne']
    ring

/-- An exact finite witness with odds spread sixteen. -/
theorem adaptive_two_step_at_sixteen (P Q : ARPolicy Bool) (hP : IsValidARPolicy P) (hQ : IsValidARPolicy Q)
    (hp0 : ∀ h, P 0 h true = 4/5) (hq0 : ∀ h, Q 0 h true = 1/5)
    (hp1 : ∀ h : Fin 1 → Bool, P 1 h true = if h 0 then 14/15 else 8/15)
    (hq1 : ∀ h : Fin 1 → Bool, Q 1 h true = if h 0 then 7/15 else 1/15) :
    tvDist (trajProb P 2) (trajProb Q 2) = 53/75 := by
  have hf (R : ARPolicy Bool) (hR : IsValidARPolicy R) (t) (h : Fin t → Bool) :
      R t h false = 1 - R t h true := by
    have hsum := (hR t h).2
    rw [Fintype.sum_bool] at hsum
    linarith
  rw [two_step_tv_eq hP hQ]
  norm_num [Fintype.sum_bool,hf P hP,hf Q hQ,hp0,hq0,hp1,hq1,max_def]

end AtlasWhitebox.Emergence.OptimalTwoStepVariation
