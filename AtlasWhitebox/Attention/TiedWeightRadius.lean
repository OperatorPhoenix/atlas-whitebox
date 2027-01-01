import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Tactic

/-!
# Positive score comparisons under a shared weight edit

Both output vectors use the same bank of rows. For unit inputs, the sum
and difference directions are orthogonal. Their squared norms add to four,
which makes the norm-gap variation sharp in Frobenius norm.
-/

namespace AtlasWhitebox.Attention.TiedWeightRadius

noncomputable section
open scoped BigOperators

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {m : ℕ}

abbrev Output (m : ℕ) := EuclideanSpace ℝ (Fin m)

/-- Apply the same bank of linear reads to an input vector. -/
def read (M : Fin m → E) (x : E) : Output m :=
  WithLp.toLp 2 (fun i => inner ℝ (M i) x)

private theorem read_add (M : Fin m → E) (x y : E) : read M (x+y) = read M x + read M y := by
  ext i
  exact inner_add_right _ _ _

private theorem read_sub (M : Fin m → E) (x y : E) : read M (x-y) = read M x - read M y := by
  ext i
  exact inner_sub_right _ _ _

private theorem polar (M : Fin m → E) (q d : E) :
    ‖read M (q+d)‖^2 - ‖read M (q-d)‖^2 = 4*inner ℝ (read M q) (read M d) := by
  rw [read_add, read_sub, norm_add_sq_real, norm_sub_sq_real]
  ring

private theorem axes (q d : E) (hq : ‖q‖ = 1) (hd : ‖d‖ = 1) :
    inner ℝ (q+d) (q-d) = 0 ∧ ‖q+d‖^2 + ‖q-d‖^2 = 4 := by
  constructor
  · rw [inner_add_left, inner_sub_right, inner_sub_right, real_inner_self_eq_norm_sq,
      real_inner_self_eq_norm_sq, real_inner_comm d q, hq, hd]
    ring
  · rw [norm_add_sq_real, norm_sub_sq_real, hq, hd]
    ring

private def normal (a b : E) (u v : Output m) (i : Fin m) := (u i) • a + (v i) • b

private theorem normal_energy (a b : E) (hab : inner ℝ a b = 0) (u v : Output m) :
    (∑ i, ‖normal a b u v i‖^2) = ‖u‖^2*‖a‖^2 + ‖v‖^2*‖b‖^2 := by
  rw [EuclideanSpace.real_norm_sq_eq u, EuclideanSpace.real_norm_sq_eq v,
    Finset.sum_mul, Finset.sum_mul, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  simp [normal, norm_add_sq_real, real_inner_smul_left, real_inner_smul_right, hab,
    norm_smul, Real.norm_eq_abs, mul_pow]

private theorem paired (D : Fin m → E) (a b : E) (u v : Output m) :
    inner ℝ u (read D a) + inner ℝ v (read D b) =
      ∑ i, inner ℝ (normal a b u v i) (D i) := by
  rw [PiLp.inner_apply, PiLp.inner_apply, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  simp only [normal, inner_add_left, real_inner_smul_left, real_inner_comm a (D i),
    real_inner_comm b (D i), Real.inner_apply, read]

private theorem unitSupport (y : Output m) :
    ∃ u : Output m, ‖u‖ ≤ 1 ∧ inner ℝ u y = ‖y‖ := by
  by_cases hz : y = 0
  · exact ⟨0, by simp, by simp [hz]⟩
  have h := norm_pos_iff.mpr hz
  refine ⟨‖y‖⁻¹ • y, ?_, ?_⟩
  · rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr h), inv_mul_cancel₀ h.ne']
  · rw [real_inner_smul_left, real_inner_self_eq_norm_sq]
    field_simp

private theorem two_read_bound (D : Fin m → E) (a b : E) (hab : inner ℝ a b = 0)
    (hsum : ‖a‖^2+‖b‖^2 = 4) (ρ : ℝ) (hρ : 0 ≤ ρ) (hD : ∑ i, ‖D i‖^2 ≤ ρ^2) :
    ‖read D a‖ + ‖read D b‖ ≤ 2*ρ := by
  obtain ⟨u, hu, hpu⟩ := unitSupport (read D a)
  obtain ⟨v, hv, hpv⟩ := unitSupport (read D b)
  let N := normal a b u v
  have hN : ∑ i, ‖N i‖^2 ≤ 4 := by
    rw [show (∑ i, ‖N i‖^2) = _ from normal_energy a b hab u v, ← hsum]
    have h1 := mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (norm_nonneg u) hu 2) (sq_nonneg ‖a‖)
    have h2 := mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (norm_nonneg v) hv 2) (sq_nonneg ‖b‖)
    linarith
  let d' : PiLp 2 (fun _ : Fin m => E) := WithLp.toLp 2 D
  let n' : PiLp 2 (fun _ : Fin m => E) := WithLp.toLp 2 N
  have hd' : ‖d'‖ ≤ ρ := (sq_le_sq₀ (norm_nonneg _) hρ).mp (by
    rw [PiLp.norm_sq_eq_of_L2]; exact hD)
  have hn' : ‖n'‖ ≤ 2 := (sq_le_sq₀ (norm_nonneg _) (by norm_num)).mp (by
    rw [PiLp.norm_sq_eq_of_L2]; norm_num; exact hN)
  rw [← hpu, ← hpv, paired]
  change inner ℝ n' d' ≤ 2*ρ
  exact (real_inner_le_norm _ _).trans (mul_le_mul hn' hd' (norm_nonneg _) (by norm_num))

private theorem gap_bound (M W : Fin m → E) (q d : E) (hq : ‖q‖=1) (hd : ‖d‖=1)
    (ρ : ℝ) (hρ : 0 ≤ ρ) (hw : ∑ i, ‖W i-M i‖^2 ≤ ρ^2) :
    ‖read M (q+d)‖ - ‖read M (q-d)‖ - 2*ρ ≤ ‖read W (q+d)‖ - ‖read W (q-d)‖ := by
  let D := fun i => W i-M i
  obtain ⟨hab, hsum⟩ := axes q d hq hd
  have hbudget := two_read_bound D _ _ hab hsum ρ hρ hw
  have hdiff (x : E) : read D x = read W x - read M x := by ext i; exact inner_sub_left _ _ _
  rw [hdiff, hdiff] at hbudget
  have ha := norm_sub_norm_le (read M (q+d)) (read W (q+d))
  rw [norm_sub_rev] at ha
  have hb := norm_sub_norm_le (read W (q-d)) (read M (q-d))
  linarith

private theorem unitRadial (y ref : Output m) (href : ‖ref‖ = 1) :
    ∃ u : Output m, ‖u‖ = 1 ∧ ‖y‖ • u = y := by
  by_cases hz : y = 0
  · exact ⟨ref, href, by simp [hz]⟩
  have h := norm_pos_iff.mpr hz
  exact ⟨‖y‖⁻¹ • y, by rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr h),
    inv_mul_cancel₀ h.ne'], by rw [smul_smul, mul_inv_cancel₀ h.ne', one_smul]⟩

private theorem tie_witness (M : Fin m → E) (q d : E) (hq : ‖q‖ = 1) (hd : ‖d‖ = 1)
    (hg : 0 < ‖read M (q+d)‖ - ‖read M (q-d)‖) :
    ∃ W : Fin m → E, (∃ α β : Fin m → ℝ, ∀ i, W i-M i = α i • q + β i • d) ∧
      ∑ i, ‖W i-M i‖^2 = ((‖read M (q+d)‖ - ‖read M (q-d)‖)/2)^2 ∧
      inner ℝ (read W q) (read W d) = 0 := by
  let a := q+d
  let b := q-d
  obtain ⟨hab, hsum⟩ := axes q d hq hd
  change inner ℝ a b = 0 at hab
  change ‖a‖^2+‖b‖^2 = 4 at hsum
  change 0 < ‖read M a‖ - ‖read M b‖ at hg
  have hp : 0 < ‖read M a‖ := by linarith [norm_nonneg (read M b)]
  let u := ‖read M a‖⁻¹ • read M a
  have hu : ‖u‖ = 1 := by dsimp only [u]; rw [norm_smul, Real.norm_eq_abs,
    abs_of_pos (inv_pos.mpr hp), inv_mul_cancel₀ hp.ne']
  have hpu : ‖read M a‖ • u = read M a := by dsimp only [u]; rw [smul_smul, mul_inv_cancel₀ hp.ne', one_smul]
  obtain ⟨v,hv,hpv⟩ := unitRadial (read M b) u hu
  let t := (‖read M a‖-‖read M b‖)/4
  let N := normal a b u (-v)
  let W := fun i => M i - t • N i
  have hen := normal_energy a b hab u (-v)
  rw [hu, norm_neg, hv] at hen
  have hen' : ∑ i, ‖N i‖^2 = 4 := by simpa only [one_pow,one_mul,hsum] using hen
  refine ⟨W, ?_, ?_, ?_⟩
  · refine ⟨fun i => -t*(u i-v i), fun i => -t*(u i+v i), ?_⟩
    intro i
    change M i-t • (u i • (q+d) + (-v i) • (q-d)) - M i = _
    module
  · have hsingle (i : Fin m) : ‖W i - M i‖^2 = t^2 * ‖N i‖^2 := by
      have hh : W i - M i = -(t • N i) := by dsimp only [W]; abel
      rw [hh, norm_neg, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
    simp only [hsingle, ← Finset.mul_sum, hen']
    change t^2 * 4 = ((‖read M a‖ - ‖read M b‖)/2)^2
    dsimp only [t]
    ring
  · have hna (i : Fin m) : inner ℝ (N i) a = u i * ‖a‖^2 := by
      have hba : inner ℝ b a = 0 := (real_inner_comm _ _).trans hab
      simp [N, normal, inner_add_left, real_inner_smul_left, hba]
    have hnb (i : Fin m) : inner ℝ (N i) b = -(v i * ‖b‖^2) := by
      simp [N,normal,inner_add_left,real_inner_smul_left,hab]
    have hpW : read W a = (‖read M a‖-t*‖a‖^2) • u := by
      ext i
      change inner ℝ (M i - t • N i) a = (‖read M a‖-t*‖a‖^2)*u i
      have hi := congrArg (fun y : Output m => y i) hpu
      change ‖read M a‖ * u i = inner ℝ (M i) a at hi
      rw [inner_sub_left, real_inner_smul_left, hna, ← hi]
      ring
    have hnW : read W b = (‖read M b‖+t*‖b‖^2) • v := by
      ext i
      change inner ℝ (M i - t • N i) b = (‖read M b‖+t*‖b‖^2)*v i
      have hi := congrArg (fun y : Output m => y i) hpv
      change ‖read M b‖ * v i = inner ℝ (M i) b at hi
      rw [inner_sub_left, real_inner_smul_left, hnb, ← hi]
      ring
    have hc : ‖read M a‖-t*‖a‖^2 = ‖read M b‖+t*‖b‖^2 := by
      nlinarith only [show t*(‖a‖^2+‖b‖^2) = t*4 by rw [hsum],
        show 4*t = ‖read M a‖-‖read M b‖ by dsimp [t]; ring]
    have hw := polar W q d
    change ‖read W a‖^2-‖read W b‖^2 = _ at hw
    rw [hpW, hnW, hc, norm_smul _ u, hu, norm_smul _ v, hv] at hw
    linarith

/-- Exact positive-comparison radius for a single Frobenius-bounded edit
to the weight used for both input projections. -/
theorem strict_comparison_radius (M : Fin m → E) (q d : E) (hq : ‖q‖ = 1) (hd : ‖d‖ = 1)
    (ρ : ℝ) (hρ : 0 ≤ ρ) :
    (∀ W : Fin m → E, (∑ i, ‖W i-M i‖^2) ≤ ρ^2 → 0 < inner ℝ (read W q) (read W d)) ↔
      2*ρ < ‖read M (q+d)‖ - ‖read M (q-d)‖ := by
  constructor
  · intro h
    have hzero := h M (by simp [sq_nonneg])
    have hg : 0 < ‖read M (q+d)‖ - ‖read M (q-d)‖ := by
      have ht := polar M q d
      by_contra! hf
      linarith [pow_le_pow_left₀ (norm_nonneg _) (by linarith : ‖read M (q+d)‖ ≤ ‖read M (q-d)‖) 2]
    obtain ⟨W,_,hW,htie⟩ := tie_witness M q d hq hd hg
    by_contra! hb
    have hw := h W (hW.le.trans (pow_le_pow_left₀ (by linarith) (by linarith) 2))
    linarith
  · intro h W hw
    have hb := gap_bound M W q d hq hd ρ hρ hw
    have hsq := (sq_lt_sq₀ (norm_nonneg (read W (q-d))) (norm_nonneg (read W (q+d)))).mpr
      (show ‖read W (q-d)‖ < ‖read W (q+d)‖ by linarith)
    linarith [polar W q d]

/-- An edit reaches an exact tie at the critical radius and every edit
reaching that tie pays at least this squared Frobenius cost. -/
theorem nearest_tie (M : Fin m → E) (q d : E) (hq : ‖q‖ = 1) (hd : ‖d‖ = 1)
    (hpos : 0 < inner ℝ (read M q) (read M d)) :
    IsLeast {s : ℝ | ∃ W : Fin m → E, (∑ i, ‖W i-M i‖^2) = s ∧ inner ℝ (read W q) (read W d) = 0}
      (((‖read M (q+d)‖-‖read M (q-d)‖)/2)^2) := by
  have hg : 0 < ‖read M (q+d)‖ - ‖read M (q-d)‖ := by
    have ht := polar M q d
    by_contra! hf
    linarith [pow_le_pow_left₀ (norm_nonneg _) (by linarith : ‖read M (q+d)‖ ≤ ‖read M (q-d)‖) 2]
  obtain ⟨Z, _, hZ, hz⟩ := tie_witness M q d hq hd hg
  refine ⟨⟨Z, hZ, hz⟩, ?_⟩
  rintro s ⟨W, hW, htie⟩
  have hs : 0 ≤ s := hW ▸ Finset.sum_nonneg (fun i _ => sq_nonneg _)
  have hs2 := Real.sq_sqrt hs
  have hf : ¬ (2*Real.sqrt s < ‖read M (q+d)‖ - ‖read M (q-d)‖) := by
    intro h
    have hh := (strict_comparison_radius M q d hq hd _ (Real.sqrt_nonneg _)).mpr h W (by linarith)
    linarith
  exact hs2 ▸ pow_le_pow_left₀ (by linarith) (by linarith) 2

/-- The least-energy tie has a realizing edit with every row change in
the span of the two supplied inputs. -/
theorem two_direction_tie (M : Fin m → E) (q d : E) (hq : ‖q‖ = 1) (hd : ‖d‖ = 1)
    (hpos : 0 < inner ℝ (read M q) (read M d)) :
    ∃ (W : Fin m → E) (α β : Fin m → ℝ), (∀ i, W i-M i = α i • q+β i • d) ∧
      (∑ i, ‖W i-M i‖^2) = ((‖read M (q+d)‖-‖read M (q-d)‖)/2)^2 ∧
      inner ℝ (read W q) (read W d) = 0 := by
  have hg := ((sq_lt_sq₀ (norm_nonneg (read M (q-d))) (norm_nonneg (read M (q+d)))).mp
    (show ‖read M (q-d)‖^2 < ‖read M (q+d)‖^2 by linarith [polar M q d]))
  obtain ⟨W, ⟨α, β, hr⟩, he, hz⟩ := tie_witness M q d hq hd (sub_pos.mpr hg)
  exact ⟨W, α, β, hr, he, hz⟩

private theorem gap_polynomial (u v S p ρ : ℝ) (hu : 0 ≤ u) (hv : 0 ≤ v)
    (hρ : 0 ≤ ρ) (hd : u^2-v^2 = 4*p) (hs : u^2+v^2 = 2*S) :
    2*ρ < u-v ↔ 0 < p ∧ 2*ρ^2 < S ∧ ρ^2*(S-ρ^2) < p^2 := by
  let f := (u-v)^2-(2*ρ)^2
  let g := (u+v)^2-(2*ρ)^2
  have hfg : f ≤ g := by dsimp [f,g]; nlinarith [mul_nonneg hu hv]
  have hsum : f+g = 4*(S-2*ρ^2) := by dsimp [f,g]; nlinarith
  have hprod : f*g = 16*(p^2-ρ^2*(S-ρ^2)) := by
    calc f*g = (u^2-v^2)^2-8*ρ^2*(u^2+v^2)+16*ρ^4 := by dsimp [f,g]; ring
         _ = _ := by rw [hd, hs]; ring
  constructor
  · intro h
    have huv : v < u := by linarith
    have hp : 0 < p := by linarith [(sq_lt_sq₀ hv hu).mpr huv]
    have hf : 0 < f := sub_pos.mpr ((sq_lt_sq₀ (by linarith) (by linarith)).mpr h)
    have hp' := mul_pos hf (hf.trans_le hfg)
    exact ⟨hp, by linarith, by linarith⟩
  · rintro ⟨hp,hS,hp'⟩
    have huv := (sq_lt_sq₀ hv hu).mp (show v^2 < u^2 by linarith)
    have prod : 0 < f*g := by linarith
    have hf : 0 < f := by
      rcases mul_pos_iff.mp prod with h | h
      · exact h.1
      · linarith [h.1,h.2]
    exact (sq_lt_sq₀ (by linarith) (by linarith)).mp (sub_pos.mp hf)

private theorem scalar_read (M : Fin m → E) (z : ℝ) (x : E) :
    read M (z • x) = z • read M x := by ext i; exact real_inner_smul_right _ _ _

private theorem unit_gram (M : Fin m → E) (q d : E) (hq : ‖q‖ = 1) (hd : ‖d‖ = 1)
    (ρ : ℝ) (hρ : 0 ≤ ρ) :
    (∀ W : Fin m → E, (∑ i, ‖W i-M i‖^2) ≤ ρ^2 → 0 < inner ℝ (read W q) (read W d)) ↔
      let p := inner ℝ (read M q) (read M d)
      let S := ‖read M q‖^2 + ‖read M d‖^2
      0 < p ∧ 2*ρ^2 < S ∧ ρ^2*(S-ρ^2) < p^2 := by
  rw [strict_comparison_radius M q d hq hd ρ hρ]
  apply gap_polynomial _ _ _ _ _ (norm_nonneg _) (norm_nonneg _) hρ (polar M q d)
  rw [read_add, read_sub, norm_add_sq_real, norm_sub_sq_real]
  ring

/-- The strict comparison for arbitrary, unnormalized inputs needs just
three polynomial inequalities in raw Gram entries and the squared budget.
Zero inputs and zero output dimension are included. -/
theorem raw_gram_iff (M : Fin m → E) (q d : E) (ρ : ℝ) (hρ : 0 ≤ ρ) :
    let P := inner ℝ (read M q) (read M d)
    let K := ‖q‖^2*‖d‖^2
    let T := ‖read M q‖^2*‖d‖^2 + ‖read M d‖^2*‖q‖^2
    (∀ W : Fin m → E, (∑ i, ‖W i-M i‖^2) ≤ ρ^2 → 0 < inner ℝ (read W q) (read W d)) ↔
      0 < P ∧ 2*ρ^2*K < T ∧ ρ^2*(T-ρ^2*K) < P^2 := by
  have hz (W : Fin m → E) : read W 0 = 0 := by ext i; change inner ℝ _ (0:E) = 0; simp
  by_cases hq : q = 0
  · subst q
    simp only [hz, inner_zero_left, lt_self_iff_false, false_and, iff_false]
    intro h
    exact h M (by simp [sq_nonneg])
  by_cases hd : d = 0
  · subst d
    simp only [hz, inner_zero_right, lt_self_iff_false, false_and, iff_false]
    intro h
    exact h M (by simp [sq_nonneg])
  let a := ‖q‖
  let b := ‖d‖
  have ha : 0 < a := norm_pos_iff.mpr hq
  have hb : 0 < b := norm_pos_iff.mpr hd
  let u := a⁻¹ • q
  let v := b⁻¹ • d
  have hu : ‖u‖ = 1 := by dsimp only [u]; rw [norm_smul,Real.norm_eq_abs,abs_of_pos (inv_pos.mpr ha)]; exact inv_mul_cancel₀ ha.ne'
  have hv : ‖v‖ = 1 := by dsimp only [v]; rw [norm_smul,Real.norm_eq_abs,abs_of_pos (inv_pos.mpr hb)]; exact inv_mul_cancel₀ hb.ne'
  have hq' : a • u = q := by dsimp only [u]; rw [smul_smul, mul_inv_cancel₀ ha.ne', one_smul]
  have hd' : b • v = d := by dsimp only [v]; rw [smul_smul, mul_inv_cancel₀ hb.ne', one_smul]
  have hreadq (W : Fin m → E) : read W q = a • read W u := hq' ▸ scalar_read W a u
  have hreadd (W : Fin m → E) : read W d = b • read W v := hd' ▸ scalar_read W b v
  have hin (W : Fin m → E) : inner ℝ (read W q) (read W d) = (a*b)*inner ℝ (read W u) (read W v) := by
    rw [hreadq, hreadd, real_inner_smul_left, real_inner_smul_right]
    ring
  let K := a^2*b^2
  let S := ‖read M u‖^2+‖read M v‖^2
  have hK : 0 < K := by dsimp [K]; positivity
  have hT : ‖read M q‖^2*b^2 + ‖read M d‖^2*a^2 = S*K := by
    rw [hreadq, hreadd, norm_smul a, norm_smul b, Real.norm_eq_abs, Real.norm_eq_abs,
      abs_of_pos ha, abs_of_pos hb]
    dsimp [S,K]
    ring
  dsimp only
  change _ ↔ 0 < inner ℝ (read M q) (read M d) ∧ 2*ρ^2*K < _ ∧ ρ^2*(_-ρ^2*K) < _
  simp only [hin, mul_pos_iff_of_pos_left (mul_pos ha hb)]
  change _ ↔ _ ∧ 2*ρ^2*K < ‖read M q‖^2*b^2+‖read M d‖^2*a^2 ∧ _
  rw [hT, mul_lt_mul_iff_left₀ hK]
  have h1 : ρ^2*(S*K-ρ^2*K) = (ρ^2*(S-ρ^2))*K := by ring
  have h2 : ((a*b)*inner ℝ (read M u) (read M v))^2 = (inner ℝ (read M u) (read M v))^2*K := by dsimp [K];ring
  rw [h1, h2, mul_lt_mul_iff_left₀ hK]
  exact unit_gram M u v hu hv ρ hρ

private theorem radial_inner {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]
    (y u : F) (hu : ‖u‖ = 1) (hr : ‖y‖ • u = y) : inner ℝ u y = ‖y‖ := by
  calc inner ℝ u y = inner ℝ u (‖y‖ • u) := congrArg _ hr.symm
       _ = _ := by rw [real_inner_smul_right, real_inner_self_eq_norm_sq, hu]; ring

private theorem unique_support (y u v : Output m) (hy : 0 < ‖y‖) (hu : ‖u‖=1)
    (hv : ‖v‖=1) (hvy : ‖y‖ • v = y) (huy : inner ℝ u y = ‖y‖) : u = v := by
  have hi : inner ℝ u (‖y‖ • v) = ‖y‖ := by rw [hvy]; exact huy
  rw [real_inner_smul_right] at hi
  have huv : inner ℝ u v = 1 := by
    apply (mul_left_cancel₀ hy.ne')
    simpa using hi
  have hz := norm_sub_sq_real u v
  rw [hu, hv, huv] at hz
  exact sub_eq_zero.mp (norm_eq_zero.mp (by nlinarith))

private theorem tight_rows (M W : Fin m → E) (a b : E) (hab : inner ℝ a b = 0)
    (haxes : ‖a‖^2+‖b‖^2=4) (R : ℝ) (hR : 0 < R)
    (hgap : ‖read M a‖-‖read M b‖=2*R) (hmb : 0 < ‖read M b‖)
    (u v : Output m) (hu : ‖u‖=1) (hv : ‖v‖=1)
    (hpu : ‖read M a‖ • u = read M a) (hpv : ‖read M b‖ • v = read M b)
    (hw : ∑ i, ‖W i-M i‖^2 ≤ R^2) (htie : ‖read W a‖ = ‖read W b‖) :
    ∀ i, M i-W i = (R/2) • normal a b u (-v) i := by
  obtain ⟨z, hz, hzW⟩ := unitRadial (read W b) u hu
  let D := fun i => M i-W i
  let d' : PiLp 2 (fun _ : Fin m => E) := WithLp.toLp 2 D
  let n' : PiLp 2 (fun _ : Fin m => E) := WithLp.toLp 2 (normal a b u (-z))
  have hed : ‖d'‖^2 ≤ R^2 := by
    rw [PiLp.norm_sq_eq_of_L2]
    simpa only [d',D,norm_sub_rev] using hw
  have hd' := (sq_le_sq₀ (norm_nonneg d') hR.le).mp hed
  have hn2 : ‖n'‖^2 = 4 := by
    rw [PiLp.norm_sq_eq_of_L2]
    change (∑ i, ‖normal a b u (-z) i‖^2) = 4
    rw [normal_energy a b hab,hu,norm_neg,hz,one_pow,one_mul,one_mul,haxes]
  have hn' : ‖n'‖ = 2 := by nlinarith [norm_nonneg n']
  have hdiff (x : E) : read D x = read M x-read W x := by ext i; exact inner_sub_left _ _ _
  have hdot : inner ℝ n' d' = ‖read M a‖ - inner ℝ u (read W a) -
      inner ℝ z (read M b) + ‖read W b‖ := by
    change (∑ i, inner ℝ (normal a b u (-z) i) (D i)) = _
    rw [← paired, hdiff, hdiff, inner_neg_left, inner_sub_right, inner_sub_right,
      radial_inner _ u hu hpu, radial_inner _ z hz hzW]
    ring
  have hzle := real_inner_le_norm z (read M b)
  have hule := real_inner_le_norm u (read W a)
  rw [hu, one_mul, htie] at hule
  rw [hz, one_mul] at hzle
  have hle := (real_inner_le_norm n' d').trans (mul_le_mul_of_nonneg_left hd' (norm_nonneg _))
  rw [hn'] at hle
  have equality : inner ℝ n' d' = 2*R := by linarith
  have hzv := unique_support (read M b) z v hmb hz hv hpv (by linarith)
  have heq : d' = (R/2) • n' := by
    apply sub_eq_zero.mp
    apply norm_eq_zero.mp
    have hs := norm_sub_sq_real d' ((R/2) • n')
    rw [real_inner_smul_right, real_inner_comm n' d', equality, norm_smul, hn',
      Real.norm_eq_abs, abs_of_pos (by positivity)] at hs
    nlinarith [sq_nonneg ‖d'-(R/2) • n'‖]
  intro i
  have hi := congrArg (fun y : PiLp 2 (fun _ : Fin m => E) => y i) heq
  change M i-W i = (R/2) • normal a b u (-z) i at hi
  rwa [hzv] at hi

private theorem standard_directions (p n : Output m) (hp : 0 < ‖p‖) :
    ∃ u v : Output m, ‖u‖=1 ∧ ‖v‖=1 ∧ ‖p‖ • u=p ∧ ‖n‖ • v=n := by
  let u := ‖p‖⁻¹ • p
  have hu : ‖u‖ = 1 := by dsimp [u]; rw [norm_smul, Real.norm_eq_abs,
    abs_of_pos (inv_pos.mpr hp), inv_mul_cancel₀ hp.ne']
  obtain ⟨v,hv,hvn⟩ := unitRadial n u hu
  exact ⟨u,v,hu,hv,by dsimp [u]; rw [smul_smul,mul_inv_cancel₀ hp.ne',one_smul],hvn⟩

/-- When the image of the difference direction is nonzero, the boundary edit
that reaches a tie with least Frobenius energy is unique. -/
theorem nearest_tie_unique (M : Fin m → E) (q d : E) (hq : ‖q‖=1) (hd : ‖d‖=1)
    (hpos : 0 < inner ℝ (read M q) (read M d)) (hn : read M (q-d) ≠ 0) :
    let R := (‖read M (q+d)‖-‖read M (q-d)‖)/2
    ∀ W Z : Fin m → E, (∑ i, ‖W i-M i‖^2) ≤ R^2 → (∑ i, ‖Z i-M i‖^2) ≤ R^2 →
      inner ℝ (read W q) (read W d) = 0 → inner ℝ (read Z q) (read Z d) = 0 → W = Z := by
  let a := q+d
  let b := q-d
  let R := (‖read M a‖-‖read M b‖)/2
  obtain ⟨hab,haxes⟩ := axes q d hq hd
  have hgap : ‖read M b‖ < ‖read M a‖ := (sq_lt_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
    (by dsimp [a,b]; linarith [polar M q d])
  have hR : 0 < R := by dsimp [R]; linarith
  obtain ⟨u,v,hu,hv,hpu,hpv⟩ := standard_directions (read M a) (read M b) ((norm_nonneg _).trans_lt hgap)
  have form (W : Fin m → E) (hw : ∑ i, ‖W i-M i‖^2 ≤ R^2)
      (ht : inner ℝ (read W q) (read W d) = 0) :=
    tight_rows M W a b hab haxes R hR (by dsimp [R];ring) (norm_pos_iff.mpr hn) u v hu hv hpu hpv hw
      ((sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp (by dsimp [a,b]; linarith [polar W q d]))
  dsimp only
  intro W Z hw hz tw tz
  funext i
  exact sub_right_inj.mp ((form W hw tw i).trans (form Z hz tz i).symm)

private theorem collinear_coefficients (a b h : E) (u v : Output m) (γ : Fin m → ℝ)
    (hab : inner ℝ a b = 0) (ha : 0 < ‖a‖) (hb : 0 < ‖b‖) (hu : ‖u‖=1)
    (t : ℝ) (ht : 0 < t) (hform : ∀ i, -(γ i • h) = t • normal a b u (-v) i) :
    ∃ c : ℝ, v = c • u := by
  let g : Output m := WithLp.toLp 2 γ
  let c := -(inner ℝ h a)/(t*‖a‖^2)
  let e := inner ℝ h b/(t*‖b‖^2)
  have hba : inner ℝ b a = 0 := (real_inner_comm _ _).trans hab
  have hcu : u = c • g := by
    ext i
    have hi := congrArg (fun x : E => inner ℝ x a) (hform i)
    simp only [inner_neg_left,real_inner_smul_left,normal,inner_add_left,
      real_inner_self_eq_norm_sq,hba,mul_zero,add_zero] at hi
    change u i = (-(inner ℝ h a)/(t*‖a‖^2))*γ i
    field_simp
    nlinarith only [hi]
  have hev : v = e • g := by
    ext i
    have hi := congrArg (fun x : E => inner ℝ x b) (hform i)
    simp only [inner_neg_left,real_inner_smul_left,normal,inner_add_left,
      real_inner_self_eq_norm_sq,hab,mul_zero,zero_add,PiLp.neg_apply] at hi
    change v i = (inner ℝ h b/(t*‖b‖^2))*γ i
    field_simp
    nlinarith only [hi]
  have hc : c ≠ 0 := by
    intro h
    rw [h,zero_smul] at hcu
    simp [hcu] at hu
  exact ⟨e/c, by rw [hev,hcu,smul_smul,div_mul_cancel₀ _ hc]⟩

/-- Independent sum and difference output directions force the first failure
to have rank two. At the exact unrestricted radius, every rank-one update
still gives a strictly positive score. -/
theorem rank_one_positive_at_boundary (M : Fin m → E) (q d : E) (hq : ‖q‖=1) (hd : ‖d‖=1)
    (hpos : 0 < inner ℝ (read M q) (read M d))
    (hind : ¬ ∃ c : ℝ, read M (q-d) = c • read M (q+d)) :
    let R := (‖read M (q+d)‖-‖read M (q-d)‖)/2
    ∀ (h : E) (γ : Fin m → ℝ), (∑ i, ‖γ i • h‖^2) ≤ R^2 →
      let W := fun i => M i+γ i • h
      0 < inner ℝ (read W q) (read W d) := by
  let a := q+d
  let b := q-d
  let R := (‖read M a‖-‖read M b‖)/2
  have hgap : ‖read M b‖ < ‖read M a‖ := (sq_lt_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
    (by dsimp [a,b]; linarith [polar M q d])
  have hR : 0 < R := by dsimp [R]; linarith
  have hma := (norm_nonneg _).trans_lt hgap
  have hmb : 0 < ‖read M b‖ := norm_pos_iff.mpr (fun h => hind ⟨0, by simpa [b] using h⟩)
  obtain ⟨u,v,hu,hv,hpu,hpv⟩ := standard_directions (read M a) (read M b) hma
  obtain ⟨hab, haxes⟩ := axes q d hq hd
  dsimp only
  intro h γ he
  let W := fun i => M i+γ i • h
  change 0 < inner ℝ (read W q) (read W d)
  have hW : ∑ i, ‖W i-M i‖^2 ≤ R^2 := by simpa [W] using he
  have hl := gap_bound M W q d hq hd R hR.le hW
  have hwgap : ‖read W b‖ ≤ ‖read W a‖ := by
    change ‖read M a‖-‖read M b‖-2*R ≤ ‖read W a‖-‖read W b‖ at hl
    dsimp only [R] at hl
    linarith
  by_contra! hn
  have heq : ‖read W a‖ = ‖read W b‖ := by
    apply le_antisymm _ hwgap
    apply (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
    dsimp [a,b]
    linarith [polar W q d]
  have hf := tight_rows M W a b hab haxes R hR (by dsimp [R];ring) hmb u v hu hv hpu hpv hW heq
  have hnonzero (x : E) (hx : 0 < ‖read M x‖) : 0 < ‖x‖ := by
    apply norm_pos_iff.mpr
    rintro rfl
    have hh : read M (0:E) = 0 := by ext i; change inner ℝ _ (0:E) = 0; simp
    simp [hh] at hx
  obtain ⟨c, hc⟩ := collinear_coefficients a b h u v γ hab (hnonzero a hma)
    (hnonzero b hmb) hu (R/2) (by positivity) (fun i => by simpa [W] using hf i)
  apply hind
  refine ⟨(‖read M b‖*c)/‖read M a‖, ?_⟩
  calc read M (q-d) = ‖read M b‖ • v := hpv.symm
       _ = (‖read M b‖*c) • u := by rw [hc, smul_smul]
       _ = ((‖read M b‖*c)/‖read M a‖) • read M a := by
         conv_rhs => arg 2; rw [← hpu]
         rw [smul_smul,div_mul_cancel₀ _ hma.ne']

end
end AtlasWhitebox.Attention.TiedWeightRadius

