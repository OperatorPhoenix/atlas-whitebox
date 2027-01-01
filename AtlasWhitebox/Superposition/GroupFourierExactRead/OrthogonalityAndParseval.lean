import Mathlib
import AtlasWhitebox.Superposition.GroupFourierExactRead.CharactersAndBilinear

/-!
# Exact Discrete Fourier Orthogonality & Parseval on `ZMod p`

Proves complex and real character orthogonality (`sum_fourierExp_eq_zero`, `sum_cosChar_eq_zero`,
`sum_sinChar_eq_zero`, `sum_cosChar_mul_cosChar`, `sum_sinChar_mul_sinChar`,
`sum_cosChar_mul_sinChar`), zero-sum class-logit conservation, and the exact Parseval and
wrong-class `L²` energy identities for weighted Fourier modular-addition circuits.
-/

namespace AtlasWhitebox.Superposition.GroupFourierExactRead

set_option autoImplicit false

open scoped BigOperators
open Finset

section OrthogonalityAndParseval

/-- Complex Fourier character `e^{2π i k x / p}` on `ZMod p`. -/
noncomputable def fourierExp (p : ℕ) (k : ℕ) (x : ZMod p) : ℂ :=
  Complex.exp ((angle p k x : ℂ) * Complex.I)

theorem fourierExp_re (p k : ℕ) (x : ZMod p) : (fourierExp p k x).re = cosChar p k x :=
  Complex.exp_ofReal_mul_I_re (angle p k x)

theorem fourierExp_im (p k : ℕ) (x : ZMod p) : (fourierExp p k x).im = sinChar p k x :=
  Complex.exp_ofReal_mul_I_im (angle p k x)

theorem fourierExp_add {p : ℕ} [NeZero p] (k : ℕ) (x y : ZMod p) :
    fourierExp p k (x + y) = fourierExp p k x * fourierExp p k y := by
  apply Complex.ext
  · simp [Complex.mul_re, fourierExp_re, fourierExp_im, cosChar_add]
  · simp [Complex.mul_im, fourierExp_re, fourierExp_im, sinChar_add]; ring

/-- The complex character at `1 : ZMod p` differs from `1` whenever `p ∤ k`. -/
theorem fourierExp_one_ne_one {p : ℕ} [NeZero p] (k : ℕ) (hk : ¬ (p ∣ k)) :
    fourierExp p k 1 ≠ 1 := by
  intro h1
  have hp_pos : 0 < p := Nat.pos_of_ne_zero (NeZero.ne p)
  have hp_gt1 : 1 < p := by
    by_contra hle; have hp1 : p = 1 := by omega
    subst hp1; exact hk (one_dvd k)
  haveI : Fact (1 < p) := ⟨hp_gt1⟩
  unfold fourierExp at h1
  rcases Complex.exp_eq_one_iff.mp h1 with ⟨n, hn⟩
  have him := congrArg Complex.im hn
  simp [Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im, Complex.I_re, Complex.I_im] at him
  unfold angle at him
  rw [ZMod.val_one p, Nat.cast_one, mul_one] at him
  have hpR : (p : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne p)
  have hk_eq : (k : ℝ) = (n : ℝ) * (p : ℝ) := by
    have hdiv := congrArg (fun t => t * (p : ℝ)) him
    rw [div_mul_cancel₀ _ hpR] at hdiv
    exact mul_left_cancel₀ (mul_ne_zero two_ne_zero Real.pi_ne_zero) (by linarith)
  have hn_nn : 0 ≤ n := by
    have hp_posR : (0 : ℝ) < (p : ℝ) := Nat.cast_pos.mpr hp_pos
    have hk_nn : (0 : ℝ) ≤ (k : ℝ) := Nat.cast_nonneg k
    exact_mod_cast (by nlinarith : (0 : ℝ) ≤ (n : ℝ))
  have hk_nat : k = p * n.toNat := by
    have hcast : (k : ℝ) = ((p * n.toNat : ℕ) : ℝ) := by
      push_cast
      rw [show (n.toNat : ℝ) = (n : ℝ) by exact_mod_cast Int.toNat_of_nonneg hn_nn]
      linarith
    exact_mod_cast hcast
  exact hk ⟨n.toNat, hk_nat⟩

/-- **Discrete Character Orthogonality (Complex Form):**
For every frequency `k` with `¬ (p ∣ k)`, `∑_{x : ZMod p} e^{2π i k x / p} = 0`. -/
theorem sum_fourierExp_eq_zero {p : ℕ} [NeZero p] (k : ℕ) (hk : ¬ (p ∣ k)) :
    (∑ x : ZMod p, fourierExp p k x) = 0 := by
  let S : ℂ := ∑ x : ZMod p, fourierExp p k x
  have hshift : fourierExp p k 1 * S = S := by
    dsimp only [S]
    rw [Finset.mul_sum]
    simp_rw [← fourierExp_add]
    exact Fintype.sum_equiv (Equiv.addLeft (1 : ZMod p)) _ _ (fun _ => rfl)
  exact (mul_eq_zero.mp (by linear_combination hshift : (fourierExp p k 1 - 1) * S = 0)).resolve_left
    (sub_ne_zero.mpr (fourierExp_one_ne_one k hk))

/-- **Discrete Cosine Character Sum Vanishes (`¬ (p ∣ k)`):**
`∑_{x : ZMod p} cos(2π k x / p) = 0`. -/
theorem sum_cosChar_eq_zero {p : ℕ} [NeZero p] (k : ℕ) (hk : ¬ (p ∣ k)) :
    (∑ x : ZMod p, cosChar p k x) = 0 := by
  have h := congrArg Complex.re (sum_fourierExp_eq_zero k hk)
  rw [Complex.re_sum, Complex.zero_re] at h
  simpa only [fourierExp_re] using h

/-- **Discrete Sine Character Sum Vanishes Unconditionally (`∀ k : ℕ`):**
`∑_{x : ZMod p} sin(2π k x / p) = 0`. -/
theorem sum_sinChar_eq_zero {p : ℕ} [NeZero p] (k : ℕ) :
    (∑ x : ZMod p, sinChar p k x) = 0 := by
  by_cases hk : p ∣ k
  · exact Finset.sum_eq_zero fun x _ => sinChar_of_dvd hk x
  · have h := congrArg Complex.im (sum_fourierExp_eq_zero k hk)
    rw [Complex.im_sum, Complex.zero_im] at h
    simpa only [fourierExp_im] using h

private theorem angle_add_sub_eq (p : ℕ) {k m : ℕ} (hkm : m ≤ k) (x : ZMod p) :
    angle p (k + m) x = angle p k x + angle p m x ∧
      angle p (k - m) x = angle p k x - angle p m x := by
  unfold angle
  exact ⟨by push_cast; ring, by rw [Nat.cast_sub hkm]; ring⟩

private theorem sum_trig_orthogonality {p : ℕ} [NeZero p] (f : ℕ → ZMod p → ℝ)
    (hprod : ∀ a b : ℕ, b ≤ a → ∀ x : ZMod p,
      2 * (f a x * f b x) = cosChar p (a - b) x + cosChar p (a + b) x ∨
      2 * (f a x * f b x) = cosChar p (a - b) x - cosChar p (a + b) x)
    (hsign : ∀ a b : ℕ, b ≤ a →
      (∀ x : ZMod p, 2 * (f a x * f b x) = cosChar p (a - b) x + cosChar p (a + b) x) ∨
      (∀ x : ZMod p, 2 * (f a x * f b x) = cosChar p (a - b) x - cosChar p (a + b) x))
    {k m : ℕ} (hk0 : 0 < k) (hm0 : 0 < m) (hkp : 2 * k < p) (hmp : 2 * m < p) :
    (∑ x : ZMod p, f k x * f m x) = if k = m then (p : ℝ) / 2 else 0 := by
  have _ := hprod
  have hdouble : ∀ a b : ℕ, b ≤ a → 0 < a → 0 < b → 2 * a < p → 2 * b < p →
      2 * (∑ x : ZMod p, f a x * f b x) = if a = b then (p : ℝ) else 0 := by
    intro a b hba ha0 hb0 hap hbp
    have hadd0 : (∑ x : ZMod p, cosChar p (a + b) x) = 0 :=
      sum_cosChar_eq_zero (a + b) (Nat.not_dvd_of_pos_of_lt (by omega) (by omega))
    have hsub : (∑ x : ZMod p, cosChar p (a - b) x) = if a = b then (p : ℝ) else 0 := by
      by_cases hab : a = b
      · subst hab
        simp only [Nat.sub_self, cosChar_zero_freq, Finset.sum_const, Finset.card_univ,
          ZMod.card, nsmul_eq_mul, mul_one, ↓reduceIte]
      · rw [if_neg hab]
        exact sum_cosChar_eq_zero (a - b) (Nat.not_dvd_of_pos_of_lt (by omega) (by omega))
    rw [Finset.mul_sum]
    rcases hsign a b hba with hplus | hminus
    · simp_rw [hplus, Finset.sum_add_distrib, hadd0, add_zero, hsub]
    · simp_rw [hminus, Finset.sum_sub_distrib, hadd0, sub_zero, hsub]
  rcases le_total m k with hmk | hkm
  · have h := hdouble k m hmk hk0 hm0 hkp hmp
    split_ifs at h ⊢ <;> linarith
  · have h := hdouble m k hkm hm0 hk0 hmp hkp
    rw [Finset.sum_congr rfl fun _ _ => mul_comm (f k _) (f m _)]
    by_cases hEq : k = m
    · rw [if_pos hEq]; rw [if_pos hEq.symm] at h; linarith
    · rw [if_neg hEq]; rw [if_neg (Ne.symm hEq)] at h; linarith

/-- **Exact Cosine–Cosine Orthogonality on Nyquist Frequencies (`0 < k, m < p / 2`):**
`∑_{x : ZMod p} c_k(x) c_m(x) = (p / 2) δ_{k, m}`. -/
theorem sum_cosChar_mul_cosChar {p : ℕ} [NeZero p] {k m : ℕ}
    (hk0 : 0 < k) (hm0 : 0 < m) (hkp : 2 * k < p) (hmp : 2 * m < p) :
    (∑ x : ZMod p, cosChar p k x * cosChar p m x) = if k = m then (p : ℝ) / 2 else 0 := by
  have hlaw : ∀ a b : ℕ, b ≤ a → ∀ x : ZMod p,
      2 * (cosChar p a x * cosChar p b x) = cosChar p (a - b) x + cosChar p (a + b) x := by
    intro a b hba x
    rcases angle_add_sub_eq p hba x with ⟨h1, h2⟩
    unfold cosChar; rw [h1, h2, Real.cos_add, Real.cos_sub]; ring
  exact sum_trig_orthogonality (cosChar p) (fun a b hba x => Or.inl (hlaw a b hba x))
    (fun a b hba => Or.inl (hlaw a b hba)) hk0 hm0 hkp hmp

/-- **Exact Sine–Sine Orthogonality on Nyquist Frequencies (`0 < k, m < p / 2`):**
`∑_{x : ZMod p} s_k(x) s_m(x) = (p / 2) δ_{k, m}`. -/
theorem sum_sinChar_mul_sinChar {p : ℕ} [NeZero p] {k m : ℕ}
    (hk0 : 0 < k) (hm0 : 0 < m) (hkp : 2 * k < p) (hmp : 2 * m < p) :
    (∑ x : ZMod p, sinChar p k x * sinChar p m x) = if k = m then (p : ℝ) / 2 else 0 := by
  have hlaw : ∀ a b : ℕ, b ≤ a → ∀ x : ZMod p,
      2 * (sinChar p a x * sinChar p b x) = cosChar p (a - b) x - cosChar p (a + b) x := by
    intro a b hba x
    rcases angle_add_sub_eq p hba x with ⟨h1, h2⟩
    unfold cosChar sinChar; rw [h1, h2, Real.cos_add, Real.cos_sub]; ring
  exact sum_trig_orthogonality (sinChar p) (fun a b hba x => Or.inr (hlaw a b hba x))
    (fun a b hba => Or.inr (hlaw a b hba)) hk0 hm0 hkp hmp

/-- **Exact Cosine–Sine Orthogonality (Unconditional for ALL `k, m : ℕ`):**
`∑_{x : ZMod p} c_k(x) s_m(x) = 0` (by evenness of `c_k` and oddness of `s_m` under `x ↦ -x`). -/
theorem sum_cosChar_mul_sinChar {p : ℕ} [NeZero p] (k m : ℕ) :
    (∑ x : ZMod p, cosChar p k x * sinChar p m x) = 0 := by
  have hneg : (∑ x : ZMod p, cosChar p k x * sinChar p m x) =
      -(∑ x : ZMod p, cosChar p k x * sinChar p m x) := by
    rw [← Finset.sum_neg_distrib]
    exact Fintype.sum_equiv (Equiv.neg (ZMod p)) _ _ (fun x => by simp [cosChar_neg, sinChar_neg])
  linarith

/-! ### Exact Logit Sum, Correct Logit & Parseval Energy of Weighted Fourier Circuits -/

/-- Exact correct-class logit: `S(a, b, a + b) = ∑_{k ∈ F} w_k`. -/
theorem fourierLogit_correct (p : ℕ) (F : Finset ℕ) (w : ℕ → ℝ) (a b : ZMod p) :
    fourierLogit p F w a b (a + b) = ∑ k ∈ F, w k := by
  unfold fourierLogit; simp [sub_self, cosChar_zero]

/-- **Zero-Sum Class-Logit Conservation:**
Whenever no frequency in `F` is a multiple of `p` (`∀ k ∈ F, ¬ (p ∣ k)`), the sum of logits over
all `p` classes vanishes identically: `∑_c S(a, b, c) = 0`. -/
theorem fourierLogit_sum_all_eq_zero {p : ℕ} [NeZero p] (F : Finset ℕ)
    (hF : ∀ k ∈ F, ¬ (p ∣ k)) (w : ℕ → ℝ) (a b : ZMod p) :
    (∑ c : ZMod p, fourierLogit p F w a b c) = 0 := by
  unfold fourierLogit
  rw [Finset.sum_comm]
  refine Finset.sum_eq_zero fun k hk => ?_
  have hshift : (∑ c : ZMod p, cosChar p k (a + b - c)) = ∑ d : ZMod p, cosChar p k d :=
    Fintype.sum_equiv (Equiv.subLeft (a + b)) _ _ (fun _ => rfl)
  rw [← Finset.mul_sum, hshift, sum_cosChar_eq_zero k (hF k hk), mul_zero]

/-- **Exact Wrong-Class Logit Sum:**
`∑_{c ≠ a + b} S(a, b, c) = -(∑_{k ∈ F} w_k)`. -/
theorem fourierLogit_sum_wrong {p : ℕ} [NeZero p] (F : Finset ℕ)
    (hF : ∀ k ∈ F, ¬ (p ∣ k)) (w : ℕ → ℝ) (a b : ZMod p) :
    (∑ c ∈ Finset.univ.erase (a + b), fourierLogit p F w a b c) = -(∑ k ∈ F, w k) := by
  have hall := fourierLogit_sum_all_eq_zero F hF w a b
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ (a + b)), fourierLogit_correct] at hall
  linarith

/-- **Exact Parseval Energy Identity for Weighted Fourier Circuits (`0 < k < p / 2`):**
`∑_{c : ZMod p} S(a, b, c)² = (p / 2) * ∑_{k ∈ F} w_k²`. -/
theorem fourierLogit_parseval {p : ℕ} [NeZero p] (F : Finset ℕ)
    (hF : ∀ k ∈ F, 0 < k ∧ 2 * k < p) (w : ℕ → ℝ) (a b : ZMod p) :
    (∑ c : ZMod p, (fourierLogit p F w a b c) ^ 2) =
      ((p : ℝ) / 2) * ∑ k ∈ F, (w k) ^ 2 := by
  have hshift : (∑ c : ZMod p, (fourierLogit p F w a b c) ^ 2) =
      ∑ d : ZMod p, (∑ k ∈ F, w k * cosChar p k d) ^ 2 :=
    Fintype.sum_equiv (Equiv.subLeft (a + b)) _ _ (fun _ => rfl)
  rw [hshift]
  have hexpand : ∀ d : ZMod p, (∑ k ∈ F, w k * cosChar p k d) ^ 2 =
      ∑ k ∈ F, ∑ m ∈ F, (w k * w m) * (cosChar p k d * cosChar p m d) := fun d => by
    rw [sq, Finset.sum_mul]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun m _ => by ring
  simp_rw [hexpand]
  rw [Finset.sum_comm]
  have hinner : ∀ k ∈ F,
      (∑ d : ZMod p, ∑ m ∈ F, (w k * w m) * (cosChar p k d * cosChar p m d)) =
        ((p : ℝ) / 2) * (w k) ^ 2 := by
    intro k hk
    rw [Finset.sum_comm]
    have hterm : ∀ m ∈ F,
        (∑ d : ZMod p, (w k * w m) * (cosChar p k d * cosChar p m d)) =
          if k = m then ((p : ℝ) / 2) * (w k) ^ 2 else 0 := by
      intro m hm
      rw [← Finset.mul_sum,
        sum_cosChar_mul_cosChar (hF k hk).1 (hF m hm).1 (hF k hk).2 (hF m hm).2]
      by_cases hkm : k = m
      · subst hkm; simp; ring
      · simp [hkm]
    rw [Finset.sum_congr rfl hterm, Finset.sum_ite_eq F k, if_pos hk]
  rw [Finset.sum_congr rfl hinner, ← Finset.mul_sum]

/-- **Exact Wrong-Class `L²` Energy Identity:**
`∑_{c ≠ a + b} S(a, b, c)² = (p / 2) * ∑_{k ∈ F} w_k² - (∑_{k ∈ F} w_k)²`. -/
theorem fourierLogit_wrong_l2_energy {p : ℕ} [NeZero p] (F : Finset ℕ)
    (hF : ∀ k ∈ F, 0 < k ∧ 2 * k < p) (w : ℕ → ℝ) (a b : ZMod p) :
    (∑ c ∈ Finset.univ.erase (a + b), (fourierLogit p F w a b c) ^ 2) =
      ((p : ℝ) / 2) * (∑ k ∈ F, (w k) ^ 2) - (∑ k ∈ F, w k) ^ 2 := by
  have hP := fourierLogit_parseval F hF w a b
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ (a + b)), fourierLogit_correct] at hP
  linarith

end OrthogonalityAndParseval

end AtlasWhitebox.Superposition.GroupFourierExactRead
