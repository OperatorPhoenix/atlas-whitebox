import VerificationKernel.Kernel.Decisions.NormalizedRead

/-!
# A sharp scalar test for an inner product on two balls

Both the linear read row and its input can vary. Optimizing the row on its ball
leaves a negative multiple of the input norm. On each oriented input slice its
largest available transverse norm realizes the smallest score. The resulting
one-variable test can be squared twice with explicit sign guards.
-/

namespace AtlasWhitebox.DecisionContracts.BilinearBallWarranty

open VerificationKernel.Mechanics.Recovered.NormalizedReadBall VerificationKernel.Mechanics.Recovered.NormalizedReadSlice

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- A row on the closed ball attains the negative support function at every input. -/
theorem row_ball_minimizer (a x : V) (s : ℝ) (hs : 0 ≤ s) :
    ∃ h : V, ‖h‖ ≤ s ∧ inner ℝ (a+h) x = inner ℝ a x - s*‖x‖ := by
  by_cases hz : x = 0
  · exact ⟨0, by simpa using hs, by simp [hz]⟩
  have hn := (norm_pos_iff.mpr hz).ne'
  let p := -(s / ‖x‖) • x
  have hp : ‖p‖ = s := by
    simp only [p, norm_smul, Real.norm_eq_abs, abs_neg,
      abs_of_nonneg (div_nonneg hs (norm_nonneg x)), div_mul_cancel₀ _ hn]
  have hi : inner ℝ p x = -s * ‖x‖ := by
    rw [show p = _ from rfl, real_inner_smul_left, real_inner_self_eq_norm_sq]
    field_simp [hn]
  exact ⟨p, hp.le, by rw [inner_add_left, hi]; ring⟩

/-- Worst-case score on one uncertain row for a fixed input. -/
theorem row_ball_threshold_iff (a x : V) (s c : ℝ) (hs : 0 ≤ s) :
    (∀ h : V, ‖h‖ ≤ s → c ≤ inner ℝ (a + h) x) ↔ c ≤ inner ℝ a x - s * ‖x‖ := by
  constructor
  · intro h
    obtain ⟨p, hp, hi⟩ := row_ball_minimizer a x s hs
    simpa only [hi] using h p hp
  · intro h p hp
    have hi := (neg_le_abs (inner ℝ p x)).trans ((abs_real_inner_le_norm p x).trans
      (mul_le_mul_of_nonneg_right hp (norm_nonneg _)))
    rw [inner_add_left]
    linarith

/-- All scores on the two balls meet the threshold exactly when the
one-dimensional lower envelope meets it on every admitted projection. -/
theorem two_ball_threshold_iff_slice (e v u : V) (he : ‖e‖ = 1) (hv : inner ℝ e v = 0)
    (hu : ‖u‖ = 1) (heu : inner ℝ e u = 0) (A μ r s c : ℝ) (hr : 0 ≤ r) (hs : 0 ≤ s) :
    (∀ x h : V, ‖x - (μ • e + v)‖ ≤ r → ‖h‖ ≤ s → c ≤ inner ℝ (A • e + h) x) ↔
      ∀ t : ℝ, (t-μ)^2 ≤ r^2 →
        c ≤ A*t - s * Real.sqrt (t^2 + (‖v‖ + Real.sqrt (r^2 - (t-μ)^2))^2) := by
  have hrow (t : ℝ) (w : V) (hw : inner ℝ e w = 0) :
      inner ℝ (A • e) (t • e + w) = A*t := by
    rw [real_inner_smul_left, inner_add_right, real_inner_smul_right,
      real_inner_self_eq_norm_sq, he, hw]
    ring
  have hnorm (t : ℝ) (w : V) (hw : inner ℝ e w = 0) :
      ‖t • e + w‖ = Real.sqrt (t^2 + ‖w‖^2) := by
    rw [← orthogonal_sq e w t he hw, Real.sqrt_sq (norm_nonneg _)]
  constructor
  · intro h t ht
    let z := upper ‖v‖ (radius r μ t)
    obtain ⟨w, hw, hn, hball⟩ := lift_slice e v u t μ r z he hv hu heu
      (upper_admitted r μ ‖v‖ t (norm_nonneg _) ht)
    have hb : ‖t • e + w - (μ • e + v)‖ ≤ r := by
      rw [sub_chart]
      nlinarith [norm_nonneg ((t-μ) • e + (w-v))]
    have hworst := (row_ball_threshold_iff (A • e) (t • e + w) s c hs).mp (fun a ha => h _ a hb ha)
    rwa [hrow t w hw, hnorm t w hw, hn] at hworst
  · intro h x a hx ha
    let t := inner ℝ e x
    let w := x - t • e
    obtain ⟨hw, hrep⟩ := chart e x he
    change inner ℝ e w = 0 at hw
    change t • e + w = x at hrep
    have hb : ‖(t-μ) • e + (w-v)‖^2 ≤ r^2 := by
      rw [← sub_chart, hrep]
      exact pow_le_pow_left₀ (norm_nonneg _) hx 2
    obtain ⟨ht, _, hupper⟩ := slice_bounds _ _ _ _ _ (source_admitted e v w t μ r he hv hw hb)
    have hh := h t ht
    have hle := Real.sqrt_le_sqrt (add_le_add (le_refl (t^2))
      (pow_le_pow_left₀ (norm_nonneg w) hupper 2))
    apply (row_ball_threshold_iff (A • e) x s c hs).mpr _ a ha
    rw [← hrep, hrow t w hw, hnorm t w hw]
    exact hh.trans (sub_le_sub_left (mul_le_mul_of_nonneg_left hle hs) _)

/-- The nested square-root test is a polynomial test on an interval.
The two signs retain the orientation information that squaring discards. -/
theorem two_ball_threshold_iff_quartic (e v u : V) (he : ‖e‖ = 1) (hv : inner ℝ e v = 0)
    (hu : ‖u‖ = 1) (heu : inner ℝ e u = 0) (A μ r s c : ℝ) (hr : 0 ≤ r) (hs : 0 ≤ s) :
    (∀ x h : V, ‖x - (μ • e + v)‖ ≤ r → ‖h‖ ≤ s → c ≤ inner ℝ (A • e + h) x) ↔
      ∀ t : ℝ, (t-μ)^2 ≤ r^2 →
        let D := r^2 - (t-μ)^2
        let H := A*t - c
        let Q := H^2 - s^2 * (t^2 + ‖v‖^2 + D)
        0 ≤ H ∧ 0 ≤ Q ∧ 4*s^4*‖v‖^2*D ≤ Q^2 := by
  rw [two_ball_threshold_iff_slice e v u he hv hu heu A μ r s c hr hs]
  apply forall_congr'
  intro t
  apply forall_congr'
  intro ht
  let D := r^2 - (t-μ)^2
  let H := A*t - c
  let Q := H^2 - s^2 * (t^2 + ‖v‖^2 + D)
  let R := Real.sqrt (t^2 + (‖v‖ + Real.sqrt D)^2)
  let J := 2*s^2*‖v‖*Real.sqrt D
  have hd : 0 ≤ D := sub_nonneg.mpr ht
  have hD := Real.sq_sqrt hd
  have hR : R^2 = t^2 + (‖v‖ + Real.sqrt D)^2 := Real.sq_sqrt (by positivity)
  have hsq : (s*R)^2 = H^2 - Q + J := by
    dsimp only [Q, J]
    rw [mul_pow, hR, add_sq, hD]
    ring
  have hJ : J^2 = 4*s^4*‖v‖^2*D := by
    dsimp only [J]
    simp only [mul_pow, hD]
    ring
  have hJ0 : 0 ≤ J := by dsimp [J]; positivity
  have hsr : 0 ≤ s*R := mul_nonneg hs (Real.sqrt_nonneg _)
  change c ≤ A*t - s*R ↔ 0 ≤ H ∧ 0 ≤ Q ∧ 4*s^4*‖v‖^2*D ≤ Q^2
  constructor
  · intro h
    have hh : s*R ≤ H := by dsimp [H]; linarith
    have hq : J ≤ Q := by linarith [pow_le_pow_left₀ hsr hh 2]
    exact ⟨hsr.trans hh, hJ0.trans hq, hJ ▸ pow_le_pow_left₀ hJ0 hq 2⟩
  · rintro ⟨hh, hq, hquad⟩
    rw [← hJ] at hquad
    have hjq : J ≤ Q := (sq_le_sq₀ hJ0 hq).mp hquad
    have hle : s*R ≤ H := (sq_le_sq₀ hsr hh).mp (by linarith)
    dsimp only [H] at hle
    linarith

private theorem intervalDistance (lo hi s : ℝ) (hlh : lo ≤ hi) :
    ∃ k : ℝ, lo ≤ k ∧ k ≤ hi ∧
      |k-s| = max 0 (max (lo-s) (s-hi)) ∧
      ∀ z : ℝ, lo ≤ z → z ≤ hi → |k-s| ≤ |z-s| := by
  rcases le_total s lo with h | h
  · refine ⟨lo, le_refl _, hlh, ?_, ?_⟩
    · rw [abs_of_nonneg (sub_nonneg.mpr h), max_eq_left (by linarith : s-hi ≤ lo-s),
        max_eq_right (by linarith)]
    · intro z hz _
      rw [abs_of_nonneg (sub_nonneg.mpr h), abs_of_nonneg (by linarith)]
      linarith
  rcases le_total hi s with h' | h'
  · refine ⟨hi, hlh, le_refl _, ?_, ?_⟩
    · rw [abs_of_nonpos (sub_nonpos.mpr h'), max_eq_right (by linarith : lo-s ≤ s-hi),
        max_eq_right (by linarith)]
      ring
    · intro z _ hz
      rw [abs_of_nonpos (sub_nonpos.mpr h'), abs_of_nonpos (by linarith)]
      linarith
  · exact ⟨s, h, h', by simp [h, h'], by simp⟩

/-- The exact minimum when both balls are centered on the same unit vector.
The last squared term measures how far the row radius lies outside the
interval of input norms on the boundary sphere. -/
theorem common_unit_minimum (e u : V) (he : ‖e‖ = 1) (hu : ‖u‖ = 1)
    (heu : inner ℝ e u = 0) (r s : ℝ) (hr : 0 ≤ r) (hs : 0 ≤ s) :
    let d := max 0 (max (|1-r| - s) (s - (1+r)))
    IsLeast {y : ℝ | ∃ x h : V, ‖x-e‖ ≤ r ∧ ‖h‖ ≤ s ∧ y = inner ℝ (e+h) x}
      ((1-r^2-s^2+d^2)/2) := by
  dsimp only
  have hlohi : |1-r| ≤ 1+r := abs_le.mpr ⟨by linarith, by linarith⟩
  obtain ⟨k, hlow, hhigh, hd, hmin⟩ := intervalDistance _ _ s hlohi
  rw [← hd, sq_abs]
  have hk : 0 ≤ k := (abs_nonneg _).trans hlow
  let t := (k^2 + 1 - r^2)/2
  have hlow2 := pow_le_pow_left₀ (abs_nonneg (1-r)) hlow 2
  rw [sq_abs] at hlow2
  have hhigh2 := pow_le_pow_left₀ hk hhigh 2
  have ht : |t-1| ≤ r := abs_le.mpr ⟨by dsimp [t]; nlinarith, by dsimp [t]; nlinarith⟩
  have ht2 := pow_le_pow_left₀ (abs_nonneg _) ht 2
  rw [sq_abs] at ht2
  let b := Real.sqrt (r^2-(t-1)^2)
  have hb : b^2 = r^2-(t-1)^2 := Real.sq_sqrt (sub_nonneg.mpr ht2)
  have hn : ‖b • u‖ = b := by
    rw [norm_smul, Real.norm_eq_abs, hu, mul_one, abs_of_nonneg (Real.sqrt_nonneg _)]
  have ho : inner ℝ e (b • u) = 0 := by rw [real_inner_smul_right, heu, mul_zero]
  let x := t • e + b • u
  have hx : ‖x-e‖ ≤ r := by
    have hrep : x-e = (t-1) • e + b • u := by dsimp [x]; rw [sub_smul, one_smul]; abel
    rw [hrep, ← sq_le_sq₀ (norm_nonneg _) hr, orthogonal_sq _ _ _ he ho, hn]
    linarith
  have hxk : ‖x‖ = k := by
    have hnorm : ‖x‖^2 = t^2 + b^2 := by
      dsimp only [x]
      rw [orthogonal_sq _ _ _ he ho, hn]
    nlinarith only [hnorm, hb, show 2*t = k^2+1-r^2 by dsimp [t]; ring,
      hk, norm_nonneg x, sq_nonneg (‖x‖-k)]
  have hinner : inner ℝ e x = t := by
    dsimp only [x]
    rw [inner_add_right, real_inner_smul_right, real_inner_self_eq_norm_sq, he, ho]
    ring
  constructor
  · obtain ⟨a, ha, hi⟩ := row_ball_minimizer e x s hs
    exact ⟨x, a, hx, ha, by rw [hi, hinner, hxk]; dsimp [t]; ring⟩
  · rintro y ⟨x', a, hx', ha, rfl⟩
    have hall := two_ball_threshold_iff_slice e (0 : V) u he (by simp) hu heu 1 1 r s
      ((1-r^2-s^2+(k-s)^2)/2) hr hs
    simp only [one_smul, add_zero, norm_zero, zero_add, one_mul] at hall
    apply hall.mpr _ x' a hx' ha
    intro z hz
    rw [Real.sq_sqrt (sub_nonneg.mpr hz)]
    let q := Real.sqrt (z^2+(r^2-(z-1)^2))
    have hq : 0 ≤ q := Real.sqrt_nonneg _
    have hq2 : q^2 = z^2+(r^2-(z-1)^2) := Real.sq_sqrt (by linarith [sq_nonneg z])
    have hzabs := (sq_le_sq₀ (abs_nonneg (z-1)) hr).mp (by rwa [sq_abs])
    obtain ⟨hza, hzb⟩ := abs_le.mp hzabs
    have hqa : |1-r| ≤ q := (sq_le_sq₀ (abs_nonneg _) hq).mp (by rw [sq_abs]; nlinarith)
    have hqb : q ≤ 1+r := (sq_le_sq₀ hq (by linarith : 0 ≤ 1+r)).mp (by nlinarith)
    have hcmp := pow_le_pow_left₀ (abs_nonneg _) (hmin q hqa hqb) 2
    simp only [sq_abs] at hcmp
    change _ ≤ z - s*q
    nlinarith only [hq2, hcmp]

/-- The worst score is strictly positive precisely below the equal-radius
transition. Attainment supplies an actual counterexample at equality. -/
theorem common_unit_positive_iff (e u : V) (he : ‖e‖ = 1) (hu : ‖u‖ = 1)
    (heu : inner ℝ e u = 0) (r : ℝ) (hr : 0 ≤ r) :
    (∀ x h : V, ‖x - e‖ ≤ r → ‖h‖ ≤ r → 0 < inner ℝ (e+h) x) ↔ 2*r^2 < 1 := by
  have h := common_unit_minimum e u he hu heu r r hr hr
  let d := max 0 (max (|1-r| - r) (r - (1+r)))
  change IsLeast _ ((1-r^2-r^2+d^2)/2) at h
  obtain ⟨x, a, hx, ha, hv⟩ := h.1
  constructor
  · intro hp
    have hpos := hv ▸ hp x a hx ha
    by_contra! hn
    have hh : 1 ≤ 2*r := by nlinarith [sq_nonneg (r-1/2), mul_nonneg hr (by linarith : 0 ≤ r)]
    have hle : |1-r| ≤ r := abs_le.mpr ⟨by linarith, by linarith⟩
    have hd : d = 0 := max_eq_left (max_le (sub_nonpos.mpr hle) (by linarith))
    rw [hd] at hpos
    nlinarith
  · intro hp x' a' hx' ha'
    have hle := h.2 (show inner ℝ (e+a') x' ∈ _ from ⟨x', a', hx', ha', rfl⟩)
    nlinarith [sq_nonneg d]

/-- In raw coordinates the ball-pair test only uses the Gram matrix of
the two centers. Rational Gram inputs produce a univariate polynomial
sign problem over the rationals even for irrational center norms. -/
theorem two_ball_threshold_iff_gram (a x₀ u : V) (ha : a ≠ 0)
    (hu : ‖u‖ = 1) (hau : inner ℝ a u = 0) (r s c : ℝ) (hr : 0 ≤ r) (hs : 0 ≤ s) :
    let B := ‖a‖^2
    let P := inner ℝ a x₀
    let G := B*‖x₀‖^2 - P^2
    (∀ x h : V, ‖x-x₀‖ ≤ r → ‖h‖ ≤ s → c ≤ inner ℝ (a+h) x) ↔
      ∀ z : ℝ, (z-P)^2 ≤ B*r^2 →
        let D := B*r^2 - (z-P)^2
        let H := z-c
        let Q := B*H^2 - s^2*(z^2+G+D)
        0 ≤ H ∧ 0 ≤ Q ∧ 4*s^4*G*D ≤ Q^2 := by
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
  dsimp only
  change (∀ x h : V, ‖x-x₀‖ ≤ r → ‖h‖ ≤ s → c ≤ inner ℝ (a+h) x) ↔ _
  have localTest := two_ball_threshold_iff_quartic e v u he hv hu heu A μ r s c hr hs
  rw [hx, hae] at localTest
  rw [localTest]
  change _ ↔ ∀ z : ℝ, (z-inner ℝ a x₀)^2 ≤ A^2*r^2 → _
  rw [hG, hP]
  let gram (z : ℝ) : Prop :=
    (z-A*μ)^2 ≤ A^2*r^2 →
    let D := A^2*r^2 - (z-A*μ)^2
    let Q := A^2*(z-c)^2-s^2*(z^2+A^2*‖v‖^2+D)
    0 ≤ z-c ∧ 0 ≤ Q ∧ 4*s^4*(A^2*‖v‖^2)*D ≤ Q^2
  let slice (t : ℝ) : Prop :=
    (t-μ)^2 ≤ r^2 →
    let D := r^2-(t-μ)^2
    let Q := (A*t-c)^2-s^2*(t^2+‖v‖^2+D)
    0 ≤ A*t-c ∧ 0 ≤ Q ∧ 4*s^4*‖v‖^2*D ≤ Q^2
  change (∀ t, slice t) ↔ ∀ z, gram z
  have equate (t : ℝ) : gram (A*t) ↔ slice t := by
    let D := r^2-(t-μ)^2
    let Q := (A*t-c)^2-s^2*(t^2+‖v‖^2+D)
    have hsq : (A*t-A*μ)^2 = A^2*(t-μ)^2 := by ring
    have hdiff : A^2*r^2 - A^2*(t-μ)^2 = A^2*D := by dsimp [D]; ring
    have hq : A^2*(A*t-c)^2-s^2*((A*t)^2+A^2*‖v‖^2+A^2*D) = A^2*Q := by dsimp [Q]; ring
    have hprod : 4*s^4*(A^2*‖v‖^2)*(A^2*D) = (A^2)^2*(4*s^4*‖v‖^2*D) := by ring
    dsimp only [gram, slice]
    rw [hsq, hdiff, hq, hprod, mul_pow (A^2) Q, mul_le_mul_iff_right₀ (by positivity : 0 < A^2),
      mul_le_mul_iff_right₀ (by positivity : 0 < (A^2)^2)]
    change (_ → _ ∧ 0 ≤ A^2*Q ∧ _) ↔ (_ → _ ∧ 0 ≤ Q ∧ _)
    rw [mul_nonneg_iff_of_pos_left (by positivity : 0 < A^2)]
  constructor
  · intro h z
    have hrep : A*(z/A) = z := by field_simp
    exact hrep ▸ (equate (z/A)).mpr (h _)
  · intro h t
    exact (equate t).mp (h _)

end AtlasWhitebox.DecisionContracts.BilinearBallWarranty
