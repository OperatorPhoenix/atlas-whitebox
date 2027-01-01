import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Topology.Algebra.InfiniteSum.Basic
import Mathlib.Tactic

/-!
# Separation of the sigmoid rates on a ray

Multiplication by the exponential at the smallest surviving rate isolates its coefficient.
This real-variable argument also applies when one positive rate is an integer multiple of
another. The signed form reads the combined up/down factors of antipodal SwiGLU gates.
See Konda, *Identifiability of LLaMA-style decoders*, Proposition B.9, for the gate measure
and quadratic invariant of a feed-forward sublayer.
-/

namespace AtlasWhitebox.SwiGLU.SigmoidTailSeparation

open Filter
open scoped BigOperators Topology

private theorem neg_exp_limit {a : ℝ} (ha : 0 < a) :
    Tendsto (fun t : ℝ => Real.exp (-(a * t))) atTop (𝓝 0) :=
  Real.tendsto_exp_neg_atTop_nhds_zero.comp ((tendsto_const_mul_atTop_of_pos ha).2 tendsto_id)

private theorem scaled_tail (m a c t : ℝ) :
    Real.exp (m * t) * (c / (1 + Real.exp (a * t))) =
      c * Real.exp ((m - a) * t) / (1 + Real.exp (-(a * t))) := by
  rw [sub_mul, Real.exp_sub, Real.exp_neg]
  have he := Real.exp_pos (a * t)
  field_simp
  ring

private theorem scaled_tail_limit {m a : ℝ} (c : ℝ) (ha : 0 < a) (hm : m ≤ a) :
    Tendsto (fun t : ℝ => Real.exp (m * t) * (c / (1 + Real.exp (a * t))))
      atTop (𝓝 (if m = a then c else 0)) := by
  simp only [scaled_tail]
  have hden : Tendsto (fun t : ℝ => 1 + Real.exp (-(a * t))) atTop (𝓝 1) := by
    simpa using (tendsto_const_nhds (x := (1 : ℝ))).add (neg_exp_limit ha)
  rcases hm.eq_or_lt with rfl | hlt
  · simp only [sub_self, zero_mul, Real.exp_zero, mul_one]
    simpa [Pi.div_def] using (tendsto_const_nhds (x := c)).div hden one_ne_zero
  · have hnum : Tendsto (fun t : ℝ => Real.exp ((m - a) * t)) atTop (𝓝 0) := by
      simpa only [← neg_mul, neg_sub] using neg_exp_limit (sub_pos.mpr hlt)
    simpa [hlt.ne, Pi.div_def, Pi.mul_def] using
      ((tendsto_const_nhds (x := c)).mul hnum).div hden one_ne_zero

/-- The constant and all coefficients of a vanishing finite sum of distinct positive
logistic tails are zero. It suffices to know the sum on the positive half-line. -/
theorem distinct_sigmoid_tail_rates {ι : Type*} [Fintype ι] (a c : ι → ℝ) (C : ℝ)
    (ha : ∀ i, 0 < a i) (hinj : Function.Injective a)
    (h : ∀ t : ℝ, 0 < t → C + ∑ i, c i / (1 + Real.exp (a i * t)) = 0) :
    C = 0 ∧ ∀ i, c i = 0 := by
  classical
  have hz : Tendsto (fun t : ℝ => ∑ i, c i / (1 + Real.exp (a i * t))) atTop (𝓝 0) := by
    have hterm (i : ι) : Tendsto (fun t : ℝ => c i / (1 + Real.exp (a i * t))) atTop (𝓝 0) := by
      simpa [(ha i).ne] using scaled_tail_limit (m := 0) (c i) (ha i) (ha i).le
    simpa using tendsto_finsetSum Finset.univ (fun i _ => hterm i)
  have hC : C = 0 := by
    have hsum := (tendsto_const_nhds (x := C)).add hz
    have heq : (fun t : ℝ => C + ∑ i, c i / (1 + Real.exp (a i * t))) =ᶠ[atTop] fun _ => 0 :=
      (eventually_gt_atTop (0 : ℝ)).mono h
    simpa using tendsto_nhds_unique hsum (tendsto_const_nhds.congr' heq.symm)
  refine ⟨hC, ?_⟩
  subst C
  simp only [zero_add] at h
  by_contra! hne
  let s := Finset.univ.filter (fun i => c i ≠ 0)
  obtain ⟨j, hj⟩ := hne
  have hs : s.Nonempty := ⟨j, Finset.mem_filter.mpr ⟨Finset.mem_univ j, hj⟩⟩
  obtain ⟨k, hk, hmin⟩ := s.exists_min_image a hs
  have hck : c k ≠ 0 := (Finset.mem_filter.mp hk).2
  have hterm (i : ι) :
      Tendsto (fun t : ℝ => Real.exp (a k * t) * (c i / (1 + Real.exp (a i * t))))
        atTop (𝓝 (if k = i then c i else 0)) := by
    by_cases hi : c i = 0
    · simp [hi]
    · have hm := hmin i (Finset.mem_filter.mpr ⟨Finset.mem_univ i, hi⟩)
      simpa [hinj.eq_iff] using scaled_tail_limit (c i) (ha i) hm
  have hsum := tendsto_finsetSum Finset.univ (fun i _ => hterm i)
  have heq : (fun t : ℝ => ∑ i, Real.exp (a k * t) * (c i / (1 + Real.exp (a i * t))))
      =ᶠ[atTop] fun _ => 0 := by
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with t ht
    rw [← Finset.mul_sum, h t ht, mul_zero]
  exact hck (by simpa using tendsto_nhds_unique hsum (tendsto_const_nhds.congr' heq.symm))

private theorem signed_term (b p n t : ℝ) (hb : b ≠ 0) :
    p * b / (1 + Real.exp (-(b * t))) - n * b / (1 + Real.exp (b * t)) =
    (if 0 < b then p * b else -(n * b)) + (-(p + n) * |b|) / (1 + Real.exp (|b| * t)) := by
  have he := Real.exp_pos (b * t)
  rcases lt_or_gt_of_ne hb with hlt | hgt
  · simp only [abs_of_neg hlt, if_neg hlt.not_gt, neg_mul, Real.exp_neg]
    field_simp
    ring
  · simp only [abs_of_pos hgt, if_pos hgt, Real.exp_neg]
    field_simp
    ring

/-- A signed gate pair contributes its sum of coefficients to the decaying tail,
independently of which gate sign has positive projection onto the chosen ray. -/
theorem signed_ray_coefficients {ι : Type*} [Fintype ι] (b p n : ι → ℝ)
    (hb : ∀ i, b i ≠ 0) (hinj : Function.Injective (fun i => |b i|))
    (h : ∀ t : ℝ, 0 < t → ∑ i, (p i * b i / (1 + Real.exp (-(b i * t))) -
      n i * b i / (1 + Real.exp (b i * t))) = 0) : ∀ i, p i + n i = 0 := by
  have hsum (t : ℝ) (ht : 0 < t) :
      (∑ i, if 0 < b i then p i * b i else -(n i * b i)) +
      (∑ i, -(p i + n i) * |b i| / (1 + Real.exp (|b i| * t))) = 0 := by
    rw [← Finset.sum_add_distrib]
    refine Eq.trans ?_ (h t ht)
    exact Finset.sum_congr rfl fun i _ => (signed_term (b i) (p i) (n i) t (hb i)).symm
  have hc := (distinct_sigmoid_tail_rates (fun i => |b i|) (fun i => -(p i + n i) * |b i|)
    _ (fun i => abs_pos.mpr (hb i)) hinj hsum).2
  intro i
  have hz := (mul_eq_zero.mp (hc i)).resolve_right (abs_ne_zero.mpr (hb i))
  exact neg_eq_zero.mp hz

end AtlasWhitebox.SwiGLU.SigmoidTailSeparation
