import AtlasWhitebox.DecisionContracts.BilinearBallWarranty

/-!
# Exact positivity of a dot product under two independent norm budgets

A row ball defines a cone of input directions at which every row is
positive. Testing a whole input ball amounts to finding a supporting
normal of that cone at its tangent direction.
-/

namespace AtlasWhitebox.DecisionContracts.BilinearBallSign

open AtlasWhitebox.DecisionContracts.BilinearBallWarranty
open VerificationKernel.Mechanics.Recovered.NormalizedReadBall VerificationKernel.Mechanics.Recovered.NormalizedReadSlice

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

private theorem chart_positive_iff (e v : V) (he : ‖e‖ = 1) (hv : inner ℝ e v = 0)
    (A t s k : ℝ) (hA : 0 < A) (hs : 0 ≤ s) (hk : 0 < k) (hk2 : k^2 = A^2-s^2) :
    (∀ w : V, ‖w-A • e‖ ≤ s → 0 < inner ℝ w (t • e+v)) ↔ s*‖v‖ < k*t := by
  let x := t • e+v
  have hin : inner ℝ (A • e) x = A*t := by
    dsimp only [x]
    rw [real_inner_smul_left, inner_add_right, real_inner_smul_right, real_inner_self_eq_norm_sq,
      he, hv]
    ring
  have hnorm : ‖x‖^2 = t^2+‖v‖^2 := orthogonal_sq _ _ _ he hv
  have hsq : (A*t)^2-(s*‖x‖)^2 = (k*t)^2-(s*‖v‖)^2 := by
    simp only [mul_pow, hnorm, hk2]
    ring
  have hroc : (∀ w : V, ‖w-A • e‖ ≤ s → 0 < inner ℝ w x) ↔ s*‖x‖ < A*t := by
    constructor
    · intro h
      obtain ⟨p, hp, hi⟩ := row_ball_minimizer (A • e) x s hs
      have hh := h (A • e+p) (by simpa using hp)
      rw [hi, hin] at hh
      linarith
    · intro h w hw
      have hb := (row_ball_threshold_iff (A • e) x s (A*t-s*‖x‖) hs).mpr
        (by rw [hin]) (w-A • e) hw
      rw [add_sub_cancel] at hb
      linarith
  rw [hroc]
  constructor
  · intro h
    have ht := (mul_pos_iff_of_pos_left hA).mp ((mul_nonneg hs (norm_nonneg _)).trans_lt h)
    apply (sq_lt_sq₀ (mul_nonneg hs (norm_nonneg _)) (mul_nonneg hk.le ht.le)).mp
    linarith [(sq_lt_sq₀ (mul_nonneg hs (norm_nonneg _)) (mul_nonneg hA.le ht.le)).mpr h]
  · intro h
    have ht := (mul_pos_iff_of_pos_left hk).mp ((mul_nonneg hs (norm_nonneg _)).trans_lt h)
    apply (sq_lt_sq₀ (mul_nonneg hs (norm_nonneg _)) (mul_nonneg hA.le ht.le)).mp
    linarith [(sq_lt_sq₀ (mul_nonneg hs (norm_nonneg _)) (mul_nonneg hk.le ht.le)).mpr h]

private theorem transverseDirection (e v u : V) (hv : inner ℝ e v = 0)
    (hu : ‖u‖ = 1) (heu : inner ℝ e u = 0) :
    ∃ d : V, ‖d‖ = 1 ∧ inner ℝ e d = 0 ∧ ‖v‖ • d = v := by
  by_cases hz : v = 0
  · exact ⟨u, hu, heu, by simp [hz]⟩
  have hn := norm_pos_iff.mpr hz
  refine ⟨‖v‖⁻¹ • v, ?_, ?_, ?_⟩
  · rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hn), inv_mul_cancel₀ hn.ne']
  · rw [real_inner_smul_right, hv, mul_zero]
  · rw [smul_smul, mul_inv_cancel₀ hn.ne', one_smul]

/-- The input ball lies inside the open positivity cone of the row ball
precisely when the tangent supporting plane clears the input radius. -/
theorem tangent_cone_iff (e v u : V) (he : ‖e‖ = 1) (hv : inner ℝ e v = 0)
    (hu : ‖u‖ = 1) (heu : inner ℝ e u = 0) (A μ r s : ℝ)
    (hA : 0 < A) (hr : 0 ≤ r) (hs : 0 ≤ s) :
    (∀ x w : V, ‖x-(μ • e+v)‖ ≤ r → ‖w-A • e‖ ≤ s → 0 < inner ℝ w x) ↔
      s < A ∧ A*r < Real.sqrt (A^2-s^2)*μ - s*‖v‖ := by
  by_cases hsa : s < A
  swap
  · simp only [hsa, false_and, iff_false]
    intro h
    have hw : ‖(0:V)-A • e‖ ≤ s := by
      simpa [norm_smul, he, Real.norm_eq_abs, abs_of_pos hA] using le_of_not_gt hsa
    simpa using h (μ • e+v) 0 (by simpa using hr) hw
  let k := Real.sqrt (A^2-s^2)
  have hsub : 0 < A^2 - s^2 := sub_pos.mpr ((sq_lt_sq₀ hs hA.le).mpr hsa)
  have hk : 0 < k := Real.sqrt_pos.mpr hsub
  have hk2 : k^2 = A^2-s^2 := Real.sq_sqrt hsub.le
  constructor
  · intro h
    obtain ⟨d, hd, hed, hdv⟩ := transverseDirection e v u hv hu heu
    let t := μ - r*k/A
    let b := ‖v‖ + r*s/A
    have hb0 : 0 ≤ b := by dsimp [b]; positivity
    have hbn : ‖b • d‖ = b := by rw [norm_smul, hd, mul_one, Real.norm_eq_abs, abs_of_nonneg hb0]
    have hbo : inner ℝ e (b • d) = 0 := by rw [real_inner_smul_right, hed, mul_zero]
    have hdelta : b • d - v = (r*s/A) • d := by
      dsimp only [b]
      rw [add_smul, hdv]
      abel
    have hdn : ‖(r*s/A) • d‖ = r*s/A := by
      rw [norm_smul, hd, mul_one, Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    have hdo : inner ℝ e ((r*s/A) • d) = 0 := by rw [real_inner_smul_right, hed, mul_zero]
    have hball : ‖t • e + b • d - (μ • e+v)‖ ≤ r := by
      rw [← sq_le_sq₀ (norm_nonneg _) hr, sub_chart, hdelta, orthogonal_sq _ _ _ he hdo, hdn]
      dsimp only [t]
      field_simp
      nlinarith only [show r^2*k^2 = r^2*(A^2-s^2) by rw [hk2]]
    have htan := (chart_positive_iff e (b • d) he hbo A t s k hA hs hk hk2).mp
      (fun w hw => h _ w hball hw)
    rw [hbn] at htan
    refine ⟨hsa, ?_⟩
    change A*r < k*μ-s*‖v‖
    dsimp only [b,t] at htan
    field_simp at htan
    apply (mul_lt_mul_iff_right₀ hA).mp
    nlinarith only [htan, show r*k^2 = r*(A^2-s^2) by rw [hk2]]
  · rintro ⟨_, hgap⟩ x w hx hw
    let t := inner ℝ e x
    let p := x-t • e
    obtain ⟨hp, hrep⟩ := chart e x he
    change inner ℝ e p = 0 at hp
    change t • e + p = x at hrep
    have hdelta : inner ℝ e (p-v) = 0 := by rw [inner_sub_right, hp, hv, sub_self]
    have hball := pow_le_pow_left₀ (norm_nonneg _) hx 2
    rw [← hrep, sub_chart, orthogonal_sq _ _ _ he hdelta] at hball
    have hnorm := norm_sub_norm_le p v
    have hbound : k*(μ-t)+s*‖p-v‖ ≤ A*r := by
      have hsquare : (k*(μ-t)+s*‖p-v‖)^2 ≤ (A*r)^2 := by
        have hball' := mul_le_mul_of_nonneg_left hball (sq_nonneg A)
        nlinarith only [hball', sq_nonneg (s*(μ-t)-k*‖p-v‖),
          show k^2*(μ-t)^2 = (A^2-s^2)*(μ-t)^2 by rw [hk2],
          show k^2*‖p-v‖^2 = (A^2-s^2)*‖p-v‖^2 by rw [hk2]]
      exact (le_abs_self _).trans ((sq_le_sq₀ (abs_nonneg _) (mul_nonneg hA.le hr)).mp
        (by rwa [sq_abs]))
    rw [← hrep]
    apply (chart_positive_iff e p he hp A t s k hA hs hk hk2).mpr _ w hw
    change A*r < k*μ-s*‖v‖ at hgap
    linarith [mul_le_mul_of_nonneg_left hnorm hs]

private theorem scalar_gram (A μ b r s : ℝ) (hA : 0 < A) (hb : 0 ≤ b)
    (hr : 0 ≤ r) (hs : 0 ≤ s) :
    let L := (A*μ)^2-A^2*r^2-(μ^2+b^2)*s^2
    (s < A ∧ A*r < Real.sqrt (A^2-s^2)*μ-s*b) ↔
      0 < A*μ ∧ 0 < L ∧ 4*r^2*s^2*(A^2*b^2) < L^2 := by
  dsimp only
  let L := (A*μ)^2-A^2*r^2-(μ^2+b^2)*s^2
  let j := 2*A*r*s*b
  have hj : 0 ≤ j := by dsimp [j]; positivity
  have hj2 : j^2 = 4*r^2*s^2*(A^2*b^2) := by dsimp [j]; ring
  have hsum : 0 ≤ A*r+s*b := by positivity
  have hid (hsa : s < A) :
      (Real.sqrt (A^2-s^2)*μ)^2 - (A*r+s*b)^2 = L-j := by
    rw [mul_pow, Real.sq_sqrt (sub_nonneg.mpr (pow_le_pow_left₀ hs hsa.le 2))]
    dsimp [L, j]
    ring
  change _ ↔ 0 < A*μ ∧ 0 < L ∧ _ < L^2
  rw [← hj2]
  constructor
  · rintro ⟨hsa, hg⟩
    have hh : A*r+s*b < Real.sqrt (A^2-s^2)*μ := by linarith
    have hpos := hsum.trans_lt hh
    have hmu := (mul_pos_iff_of_pos_left
      (Real.sqrt_pos.mpr (sub_pos.mpr ((sq_lt_sq₀ hs hA.le).mpr hsa)))).mp hpos
    have hsq := (sq_lt_sq₀ hsum hpos.le).mpr hh
    have hjl : j < L := by linarith [hid hsa]
    exact ⟨mul_pos hA hmu, hj.trans_lt hjl, (sq_lt_sq₀ hj (hj.trans hjl.le)).mpr hjl⟩
  · rintro ⟨hμ, hL, hquad⟩
    have hmu := (mul_pos_iff_of_pos_left hA).mp hμ
    have hsa : s < A := by
      by_contra! hn
      have hsq := mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hA.le hn 2) (sq_nonneg μ)
      dsimp [L] at hL
      nlinarith [sq_nonneg (A*r), sq_nonneg (b*s)]
    have hjl := (sq_lt_sq₀ hj hL.le).mp hquad
    have hh := (sq_lt_sq₀ hsum (mul_nonneg (Real.sqrt_nonneg _) hmu.le)).mp
      (show (A*r+s*b)^2 < (Real.sqrt (A^2-s^2)*μ)^2 by linarith [hid hsa])
    exact ⟨hsa, by linarith⟩

/-- Three strict rational comparisons suffice for sign robustness with
independent radii. The formulas are symmetric under swapping the two
centers and their radii. Equality permits an actual nonpositive pair. -/
theorem strict_sign_iff_gram (a x₀ u : V) (ha : a ≠ 0) (hu : ‖u‖ = 1)
    (hau : inner ℝ a u = 0) (r s : ℝ) (hr : 0 ≤ r) (hs : 0 ≤ s) :
    let B := ‖a‖^2
    let R := ‖x₀‖^2
    let P := inner ℝ a x₀
    let G := B*R-P^2
    let L := P^2-B*r^2-R*s^2
    (∀ x w : V, ‖x-x₀‖ ≤ r → ‖w-a‖ ≤ s → 0 < inner ℝ w x) ↔
      0 < P ∧ 0 < L ∧ 4*r^2*s^2*G < L^2 := by
  let A := ‖a‖
  have hA : 0 < A := norm_pos_iff.mpr ha
  let e := A⁻¹ • a
  have he : ‖e‖ = 1 := by
    dsimp only [e]
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hA)]
    exact inv_mul_cancel₀ hA.ne'
  have hae : A • e = a := by
    dsimp only [e]
    rw [smul_smul, mul_inv_cancel₀ hA.ne', one_smul]
  have heu : inner ℝ e u = 0 := by dsimp [e]; rw [real_inner_smul_left, hau, mul_zero]
  let μ := inner ℝ e x₀
  let v := x₀-μ • e
  obtain ⟨hv, hx⟩ := chart e x₀ he
  change inner ℝ e v = 0 at hv
  change μ • e + v = x₀ at hx
  have hP : inner ℝ a x₀ = A*μ := by nth_rw 1 [← hae]; rw [real_inner_smul_left]
  have hn := orthogonal_sq e v μ he hv
  rw [hx] at hn
  have hG : A^2*‖x₀‖^2 - (inner ℝ a x₀)^2 = A^2*‖v‖^2 := by rw [hP, hn]; ring
  have ht := tangent_cone_iff e v u he hv hu heu A μ r s hA hr hs
  rw [hx, hae] at ht
  dsimp only
  rw [ht]
  change _ ↔ 0 < inner ℝ a x₀ ∧ 0 < (inner ℝ a x₀)^2-A^2*r^2-‖x₀‖^2*s^2 ∧ _
  rw [hG, hP, hn]
  exact scalar_gram A μ ‖v‖ r s hA (norm_nonneg _) hr hs

end AtlasWhitebox.DecisionContracts.BilinearBallSign

