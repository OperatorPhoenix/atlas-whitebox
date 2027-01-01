import Mathlib
import VerificationKernel.Kernel.Decisions.EditGauge

/-!
# Exact hidden width of a scalar quadratic SwiGLU write

For an exactly quadratic write, saturation on rays selects one sign half of the original
gate rows. The resulting bilinear form agrees on that chamber and hence everywhere.
The opposite chamber gives a second, disjoint representation.
-/

namespace AtlasWhitebox.SwiGLU.QuadraticNativeWidth

open Filter VerificationKernel.Mechanics.Recovered.EditGauge
open scoped Topology BigOperators

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

private theorem saturated_limit (a b : ℝ) :
    Tendsto (fun t : ℝ => a * b * Real.sigmoid (t * b)) atTop
      (𝓝 (if 0 < b then a * b else 0)) := by
  rcases lt_trichotomy b 0 with hn | rfl | hp
  · have h := Real.tendsto_sigmoid_atBot.comp ((tendsto_mul_const_atBot_of_neg hn).2 tendsto_id)
    simpa [hn.not_gt, Function.comp_def] using h.const_mul (a * b)
  · simp
  · have h := Real.tendsto_sigmoid_atTop.comp ((tendsto_mul_const_atTop_of_pos hp).2 tendsto_id)
    simpa [hp, Function.comp_def] using h.const_mul (a * b)

private theorem saturated_write {m : ℕ} (Q : QuadraticForm ℝ E)
    (g u : Fin m → Module.Dual ℝ E) (d : Fin m → ℝ)
    (h : ∀ x, ∑ j, d j * u j x * silu (g j x) = Q x) (x : E) :
    Q x = ∑ j, if 0 < g j x then d j * u j x * g j x else 0 := by
  have hs := tendsto_finsetSum Finset.univ (fun j _ => saturated_limit (d j * u j x) (g j x))
  have heq : (fun t : ℝ => ∑ j, d j * u j x * g j x * Real.sigmoid (t * g j x))
      =ᶠ[atTop] fun _ => Q x := by
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with t ht
    apply mul_left_cancel₀ (mul_ne_zero ht.ne' ht.ne') (a := t * t)
    rw [← smul_eq_mul (t*t) (Q x), ← Q.map_smul, ← h, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    simp only [map_smul, smul_eq_mul, silu, Real.sigmoid, div_eq_mul_inv]
    ring
  exact tendsto_nhds_unique (tendsto_const_nhds.congr' heq.symm) hs

private theorem sign_stabilizes {m : ℕ} (g : Fin m → Module.Dual ℝ E) (v x : E)
    (hv : ∀ j, g j ≠ 0 → g j v ≠ 0) :
    ∀ᶠ t : ℝ in atTop, ∀ j, (0 < g j (t • v + x)) ↔ (0 < g j v) := by
  apply eventually_all.mpr
  intro j
  by_cases hzero : g j = 0
  · simp [hzero]
  rcases lt_or_gt_of_ne (hv j hzero) with hn | hp
  · have hlim := (tendsto_mul_const_atBot_of_neg hn).2 (tendsto_id (α := ℝ))
    filter_upwards [hlim.eventually_lt_atBot (-(g j x))] with t ht
    simp only [map_add, map_smul, smul_eq_mul]
    dsimp at ht
    exact iff_of_false (by linarith) hn.not_gt
  · have hlim := (tendsto_mul_const_atTop_of_pos hp).2 (tendsto_id (α := ℝ))
    filter_upwards [hlim.eventually_gt_atTop (-(g j x))] with t ht
    simp only [map_add, map_smul, smul_eq_mul]
    dsimp at ht
    exact iff_of_true (by linarith) hp

private theorem quadratic_parallelogram (Q : QuadraticForm ℝ E) (v x : E) :
    Q (v + x) + Q (v + -x) = 2 * Q v + 2 * Q x := by
  have h := Q.polar_neg_right v x
  simp only [QuadraticMap.polar, QuadraticMap.map_neg] at h
  linarith

/-- Each open gate chamber of an exactly quadratic write selects original raw terms
which, after removing their sigmoid gates, reconstruct the quadratic on the whole space. -/
theorem chamber_reconstructs_quadratic {m : ℕ} (Q : QuadraticForm ℝ E)
    (g u : Fin m → Module.Dual ℝ E) (d : Fin m → ℝ)
    (h : ∀ x, ∑ j, d j * u j x * silu (g j x) = Q x)
    (v : E) (hv : ∀ j, g j ≠ 0 → g j v ≠ 0) (x : E) :
    Q x = ∑ j ∈ Finset.univ.filter (fun j => 0 < g j v), d j * u j x * g j x := by
  classical
  let s := Finset.univ.filter (fun j => 0 < g j v)
  let P : QuadraticForm ℝ E := ∑ j ∈ s, QuadraticMap.linMulLin (d j • u j) (g j)
  have peval (z : E) : P z = ∑ j ∈ s, d j * u j z * g j z := by
    simp [P, QuadraticMap.sum_apply, QuadraticMap.linMulLin_apply]
  have agree (z : E) (hz : ∀ j, (0 < g j z) ↔ (0 < g j v)) : Q z = P z := by
    rw [saturated_write Q g u d h, peval, Finset.sum_filter]
    apply Finset.sum_congr rfl
    intro j _
    simp only [hz j]
  have eventual (z : E) : ∀ᶠ t : ℝ in atTop, Q (t • v + z) = P (t • v + z) :=
    (sign_stabilizes g v z hv).mono fun _ => agree _
  obtain ⟨t, ht, ht', ht0⟩ := ((eventual x).and ((eventual (-x)).and (eventual 0))).exists
  simp only [add_zero] at ht0
  rw [← peval]
  linarith [quadratic_parallelogram Q (t • v) x, quadratic_parallelogram P (t • v) x]

/-- The smaller of two opposite raw chambers gives at most half the original width
in bilinear products. Dead, repeated, and canceling neurons are allowed. -/
theorem native_quadratic_pair_count (Q : QuadraticForm ℝ E) {m : ℕ}
    (g u : Fin m → Module.Dual ℝ E) (d : Fin m → ℝ)
    (h : ∀ x, ∑ j, d j * u j x * silu (g j x) = Q x) :
    ∃ (k : ℕ) (a b : Fin k → Module.Dual ℝ E),
      2 * k ≤ m ∧ ∀ x, Q x = ∑ j, a j x * b j x := by
  classical
  obtain ⟨v, hv⟩ := Module.Dual.exists_forall_ne_zero_of_forall_exists
    (fun j : {i : Fin m // g i ≠ 0} => g j) (by
      intro j
      by_contra! hz
      exact j.property (LinearMap.ext fun x => hz x))
  have hreg (j : Fin m) (hj : g j ≠ 0) : g j v ≠ 0 := hv ⟨j, hj⟩
  let active (w : E) := Finset.univ.filter (fun j => 0 < g j w)
  have hdis : Disjoint (active v) (active (-v)) := by
    apply Finset.disjoint_left.mpr
    intro j hj hn
    simp [active] at hj hn
    linarith
  have hcard : (active v).card + (active (-v)).card ≤ m := by
    rw [← Finset.card_union_of_disjoint hdis]
    exact (Finset.card_le_univ _).trans_eq (Fintype.card_fin m)
  have build (w : E) (hw : ∀ j, g j ≠ 0 → g j w ≠ 0) (hc : 2 * (active w).card ≤ m) :
      ∃ (k : ℕ) (a b : Fin k → Module.Dual ℝ E),
        2 * k ≤ m ∧ ∀ x, Q x = ∑ j, a j x * b j x := by
    let e := (active w).equivFin
    refine ⟨_, fun j => d (e.symm j) • u (e.symm j), fun j => g (e.symm j), hc, ?_⟩
    intro x
    rw [chamber_reconstructs_quadratic Q g u d h w hw x]
    change (∑ j ∈ active w, _) = _
    rw [← Finset.sum_coe_sort]
    exact Fintype.sum_equiv e _ _ (by simp [e])
  by_cases hc : 2 * (active v).card ≤ m
  · exact build v hreg hc
  · exact build (-v) (fun j hj => by simpa using hreg j hj) (by omega)

private theorem pad_family {ι V : Type*} [Fintype ι] [Zero V] (f : ι → V) {m : ℕ}
    (hm : Fintype.card ι ≤ m) :
    ∃ p : Fin m → V, ∀ F : V → ℝ, F 0 = 0 → ∑ j, F (p j) = ∑ i, F (f i) := by
  classical
  obtain ⟨r, rfl⟩ := Nat.exists_eq_add_of_le hm
  let e := Fintype.equivFin ι
  refine ⟨Fin.addCases (fun j => f (e.symm j)) (fun _ => 0), ?_⟩
  intro F hF
  rw [Fin.sum_univ_add]
  simp only [Fin.addCases_left, Fin.addCases_right, hF, Finset.sum_const_zero, add_zero]
  exact Fintype.sum_equiv e.symm _ _ fun _ => rfl

variable [FiniteDimensional ℝ E]

private theorem signature_bound (Q : QuadraticForm ℝ E) {k : ℕ}
    (a b : Fin k → Module.Dual ℝ E) (h : ∀ x, Q x = ∑ j, a j x * b j x) :
    max (sigPos Q) (sigNeg Q) ≤ k := by
  have dim_bound (V : Submodule ℝ E) (hn : ∀ x : V, x ≠ 0 → Q x ≠ 0) :
      Module.finrank ℝ V ≤ k := by
    let L : V →ₗ[ℝ] (Fin k → ℝ) := LinearMap.pi fun j => (a j).comp V.subtype
    have hi : Function.Injective L := by
      rw [injective_iff_map_eq_zero]
      intro x hx
      by_contra hx'
      apply hn x hx'
      rw [h]
      apply Finset.sum_eq_zero
      intro j _
      have hz : a j x = 0 := congr_fun hx j
      rw [hz, zero_mul]
    simpa using LinearMap.finrank_le_finrank_of_injective hi
  obtain ⟨P, hP, hp⟩ := exists_finrank_eq_sigPos_and_posDef Q
  obtain ⟨N, hN, hn⟩ := exists_finrank_eq_sigNeg_and_negDef Q
  rw [← hP, ← hN]
  exact max_le (dim_bound P (fun x hx => (hp x hx).ne'))
    (dim_bound N (fun x hx => ne_of_lt (by simpa using hn x hx)))

/-- Real bilinear atom rank, as in Arefin, Heidari, Rish and Rabusseau, Theorem 4.6.
Each pair of opposite-sign squares gives one product; unpaired squares use the same rule
with a zero coordinate on the other side. -/
theorem bilinear_width_iff (Q : QuadraticForm ℝ E) (k : ℕ) :
    (∃ a b : Fin k → Module.Dual ℝ E, ∀ x, Q x = ∑ j, a j x * b j x) ↔
      max (sigPos Q) (sigNeg Q) ≤ k := by
  classical
  constructor
  · rintro ⟨a, b, h⟩
    exact signature_bound Q a b h
  intro hk
  obtain ⟨w, hw, he⟩ := Q.equivalent_one_zero_neg_one_weighted_sum_squared
  obtain ⟨e⟩ := he
  let P := Finset.univ.filter (fun i => 0 < w i)
  let N := Finset.univ.filter (fun i => w i < 0)
  let L (i) : Module.Dual ℝ E := (LinearMap.proj i).comp e.toLinearEquiv.toLinearMap
  have hp : Fintype.card P ≤ k := by
    rw [Fintype.card_coe]
    have heq := QuadraticForm.sigPos_of_equiv_weightedSumSquares ⟨e⟩
    simpa [P, heq, Set.ncard_eq_toFinset_card'] using (le_max_left (sigPos Q) (sigNeg Q)).trans hk
  have hn : Fintype.card N ≤ k := by
    rw [Fintype.card_coe]
    have heq := QuadraticForm.sigNeg_of_equiv_weightedSumSquares ⟨e⟩
    simpa [N, heq, Set.ncard_eq_toFinset_card'] using (le_max_right (sigPos Q) (sigNeg Q)).trans hk
  obtain ⟨p, hp'⟩ := pad_family (fun j : P => L j) hp
  obtain ⟨n, hn'⟩ := pad_family (fun j : N => L j) hn
  refine ⟨fun j => p j + n j, fun j => p j - n j, ?_⟩
  intro x
  have hpos := hp' (fun f => (f x)^2) (by simp)
  have hneg := hn' (fun f => (f x)^2) (by simp)
  rw [Finset.sum_coe_sort P (fun i => (L i x)^2)] at hpos
  rw [Finset.sum_coe_sort N (fun i => (L i x)^2)] at hneg
  calc
    Q x = ∑ i, w i * ((L i) x)^2 := by
      rw [← e.map_app x, QuadraticMap.weightedSumSquares_apply]
      simp [L, pow_two]
    _ = (∑ i ∈ P, ((L i) x)^2) - ∑ i ∈ N, ((L i) x)^2 := by
      simp only [P, N, Finset.sum_filter, ← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl
      intro i _
      rcases hw i with hi | hi | hi <;> norm_num [hi]
    _ = ∑ j, ((p j + n j) x) * ((p j - n j) x) := by
      rw [← hpos, ← hneg, ← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl
      intro j _
      simp only [LinearMap.add_apply, LinearMap.sub_apply]
      ring

private theorem silu_difference (z : ℝ) : silu z - silu (-z) = z := by
  simp only [silu, neg_neg, Real.exp_neg]
  have he := Real.exp_pos z
  field_simp
  ring

/-- The minimum number of native bias-free SwiGLU neurons that implement a scalar
quadratic on the whole input space is twice the larger index of inertia. -/
theorem native_pure_quadratic_minimum_width (Q : QuadraticForm ℝ E) (m : ℕ) :
    (∃ (g u : Fin m → Module.Dual ℝ E) (d : Fin m → ℝ),
      ∀ x, ∑ j, d j * u j x * silu (g j x) = Q x) ↔
      2 * max (sigPos Q) (sigNeg Q) ≤ m := by
  classical
  constructor
  · rintro ⟨g, u, d, h⟩
    obtain ⟨k, a, b, hk, hab⟩ := native_quadratic_pair_count Q g u d h
    exact (Nat.mul_le_mul_left 2 (signature_bound Q a b hab)).trans hk
  intro hm
  let k := max (sigPos Q) (sigNeg Q)
  obtain ⟨a, b, h⟩ := (bilinear_width_iff Q k).2 le_rfl
  let W : Fin k ⊕ Fin k → Module.Dual ℝ E × Module.Dual ℝ E :=
    Sum.elim (fun j => (a j, b j)) (fun j => (-a j, -b j))
  have hc : Fintype.card (Fin k ⊕ Fin k) ≤ m := by simpa [two_mul, k] using hm
  obtain ⟨p, hp⟩ := pad_family W hc
  refine ⟨fun j => (p j).1, fun j => (p j).2, fun _ => 1, ?_⟩
  intro x
  simp only [one_mul]
  rw [hp (fun z => z.2 x * silu (z.1 x)) (by simp), Fintype.sum_sum_type, h, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro j _
  simp only [W, Sum.elim_inl, Sum.elim_inr, LinearMap.neg_apply]
  linear_combination (b j x) * silu_difference (a j x)

end AtlasWhitebox.SwiGLU.QuadraticNativeWidth
