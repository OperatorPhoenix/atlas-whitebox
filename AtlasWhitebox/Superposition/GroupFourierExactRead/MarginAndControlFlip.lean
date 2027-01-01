import Mathlib
import AtlasWhitebox.DecisionContracts.ControlFlipLaw
import AtlasWhitebox.Superposition.GroupFourierExactRead.OrthogonalityAndParseval

/-!
# Complete-Spectrum Uniform Margin, Sparse Variance & `ControlFlipLaw` Bridge

Proves exact complete-spectrum and Nyquist uniform margins, the wrong-class variance identity,
the Parseval × Cauchy–Schwarz worst-case deviation ceiling, the Morwani-style equiangularity
dichotomy, the sparse-spectrum interference lower bound, and the `ControlFlipLaw` zero-cancellation
optimality theorem (`CS = 1, κ = 1, r* = 1`) for positive-weight Fourier circuits.
-/

namespace AtlasWhitebox.Superposition.GroupFourierExactRead

set_option autoImplicit false

open scoped BigOperators
open Finset
open VerificationKernel.Foundations.DecisionContracts.ControlFlipLaw
open AtlasWhitebox.DecisionContracts.ControlFlipLaw

section MarginAndControlFlip

/-- **Exact Complete-Spectrum Zero-Interference Identity (`F = {1, …, p - 1}`, `w ≡ 1`):**
For EVERY `p ≥ 2` and EVERY wrong class `c ≠ a + b`,
`∑_{k=1}^{p-1} cos(2π k (a + b - c) / p) = -1` identically! -/
theorem complete_spectrum_wrong_eq_neg_one {p : ℕ} [NeZero p] (a b c : ZMod p)
    (hne : c ≠ a + b) :
    fourierLogit p (Finset.Ico 1 p) (fun _ => 1) a b c = -1 := by
  let d : ZMod p := a + b - c
  have hd_ne : d ≠ 0 := sub_ne_zero.mpr (Ne.symm hne)
  have hd_pos : 0 < d.val := Nat.pos_of_ne_zero fun h => hd_ne ((ZMod.val_eq_zero d).mp h)
  have hsum0 : (∑ x : ZMod p, cosChar p d.val x) = 0 :=
    sum_cosChar_eq_zero d.val (Nat.not_dvd_of_pos_of_lt hd_pos (ZMod.val_lt d))
  let e : Fin p ≃ ZMod p :=
    { toFun := fun k => (k.1 : ZMod p)
      invFun := fun x => ⟨x.val, ZMod.val_lt x⟩
      left_inv := fun k => Fin.ext (ZMod.val_natCast_of_lt k.2)
      right_inv := fun x => ZMod.natCast_zmod_val x }
  have hbij : (∑ x : ZMod p, cosChar p d.val x) = ∑ k ∈ Finset.range p, cosChar p k d := by
    rw [← Fin.sum_univ_eq_sum_range (fun k => cosChar p k d) p]
    refine (Fintype.sum_equiv e _ _ fun k => ?_).symm
    change cosChar p k.1 d = cosChar p d.val (k.1 : ZMod p)
    rw [cosChar_val_symm, ZMod.val_natCast_of_lt k.2]
  have hp_pos : 0 < p := Nat.pos_of_ne_zero (NeZero.ne p)
  have hunion : Finset.range p = insert 0 (Finset.Ico 1 p) := by
    ext k; simp only [Finset.mem_range, Finset.mem_insert, Finset.mem_Ico]; omega
  have hsplit : (∑ k ∈ Finset.range p, cosChar p k d) =
      1 + ∑ k ∈ Finset.Ico 1 p, cosChar p k d := by
    rw [hunion, Finset.sum_insert (by simp), cosChar_zero_freq]
  have hlogit : fourierLogit p (Finset.Ico 1 p) (fun _ => 1) a b c =
      ∑ k ∈ Finset.Ico 1 p, cosChar p k d := by unfold fourierLogit; simp [d]
  linarith

/-- **Exact Complete-Spectrum Uniform Margin (`M = p` against every wrong class):**
On `F = {1, …, p - 1}` with unit weights `w ≡ 1`, `S(a, b, a + b) = p - 1`, every wrong class
`c ≠ a + b` has `S(a, b, c) = -1`, and the uniform classification margin is identically `p`. -/
theorem complete_spectrum_uniform_margin {p : ℕ} [NeZero p] (a b c : ZMod p)
    (hne : c ≠ a + b) :
    fourierLogit p (Finset.Ico 1 p) (fun _ => 1) a b (a + b) = (p : ℝ) - 1 ∧
    fourierLogit p (Finset.Ico 1 p) (fun _ => 1) a b c = -1 ∧
    fourierLogit p (Finset.Ico 1 p) (fun _ => 1) a b (a + b) -
      fourierLogit p (Finset.Ico 1 p) (fun _ => 1) a b c = (p : ℝ) := by
  have hp1 : 1 ≤ p := Nat.succ_le_of_lt (Nat.pos_of_ne_zero (NeZero.ne p))
  have hcorr : fourierLogit p (Finset.Ico 1 p) (fun _ => 1) a b (a + b) = (p : ℝ) - 1 := by
    rw [fourierLogit_correct]; simp [Nat.cast_sub hp1]
  have hwrong := complete_spectrum_wrong_eq_neg_one a b c hne
  exact ⟨hcorr, hwrong, by linarith⟩

/-- **Exact Wrong-Class Variance Identity on Nyquist Frequencies (`0 < k < p / 2`):**
Let `W = ∑_{k ∈ F} w_k` and average wrong logit `μ_wrong = -W / (p - 1)`. Then:
`∑_{c ≠ a + b} (S(a, b, c) - μ_wrong)² = (p / 2) ∑_{k ∈ F} w_k² - (p / (p - 1)) W²`. -/
theorem fourierLogit_wrong_variance_eq {p : ℕ} [NeZero p] (hp : 1 < p) (F : Finset ℕ)
    (hF : ∀ k ∈ F, 0 < k ∧ 2 * k < p) (w : ℕ → ℝ) (a b : ZMod p) :
    let W := ∑ k ∈ F, w k
    (∑ c ∈ Finset.univ.erase (a + b), (fourierLogit p F w a b c + W / ((p : ℝ) - 1)) ^ 2) =
      ((p : ℝ) / 2) * (∑ k ∈ F, (w k) ^ 2) - (p : ℝ) / ((p : ℝ) - 1) * W ^ 2 := by
  intro W
  have hF_nd : ∀ k ∈ F, ¬ (p ∣ k) := fun k hk =>
    Nat.not_dvd_of_pos_of_lt (hF k hk).1 (by have := (hF k hk).2; omega)
  have hsum := fourierLogit_sum_wrong F hF_nd w a b
  have hl2 := fourierLogit_wrong_l2_energy F hF w a b
  have hcard : ((Finset.univ.erase (a + b) : Finset (ZMod p)).card : ℝ) = (p : ℝ) - 1 := by
    rw [Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ, ZMod.card,
      Nat.cast_sub (by omega : 1 ≤ p), Nat.cast_one]
  have hp1_ne : (p : ℝ) - 1 ≠ 0 := by
    have : (1 : ℝ) < (p : ℝ) := Nat.one_lt_cast.mpr hp; linarith
  have hsq : ∀ c : ZMod p, (fourierLogit p F w a b c + W / ((p : ℝ) - 1)) ^ 2 =
      (fourierLogit p F w a b c) ^ 2 +
        2 * (W / ((p : ℝ) - 1)) * fourierLogit p F w a b c +
        (W / ((p : ℝ) - 1)) ^ 2 := fun _ => by ring
  simp_rw [hsq, Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, nsmul_eq_mul]
  rw [hl2, hsum, hcard]
  dsimp only [W]; field_simp [hp1_ne]; ring

/-- **Complete Nyquist Spectrum Exact Equiangularity (Odd `p = 2m + 1`):**
With `F = {1, …, m}` (`2m + 1 = p`) and uniform weights `w ≡ 1`, EVERY wrong class `c ≠ a + b`
equals `-1/2` identically, giving uniform margin `p / 2`! -/
theorem nyquist_complete_wrong_eq_neg_half {p m : ℕ} [NeZero p] (hp : p = 2 * m + 1)
    (hm : 0 < m) (a b c : ZMod p) (hne : c ≠ a + b) :
    fourierLogit p (Finset.Ico 1 (m + 1)) (fun _ => 1) a b c = -(1 / 2 : ℝ) := by
  have hF : ∀ k ∈ Finset.Ico 1 (m + 1), 0 < k ∧ 2 * k < p := fun k hk => by
    simp only [Finset.mem_Ico] at hk; omega
  have hvar := fourierLogit_wrong_variance_eq (by omega : 1 < p) (Finset.Ico 1 (m + 1))
    hF (fun _ => 1) a b
  have hpR : (p : ℝ) = 2 * (m : ℝ) + 1 := by exact_mod_cast hp
  have hm_ne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  have hzero : (∑ x ∈ Finset.univ.erase (a + b),
      (fourierLogit p (Finset.Ico 1 (m + 1)) (fun _ => 1) a b x + (1 / 2 : ℝ)) ^ 2) = 0 := by
    dsimp only at hvar
    have hW : (∑ _k ∈ Finset.Ico 1 (m + 1), (1 : ℝ)) = (m : ℝ) := by simp [Nat.card_Ico]
    have hW2 : (∑ _k ∈ Finset.Ico 1 (m + 1), (1 : ℝ) ^ 2) = (m : ℝ) := by simp [Nat.card_Ico]
    have hW_div : (m : ℝ) / ((p : ℝ) - 1) = (1 / 2 : ℝ) := by rw [hpR]; field_simp [hm_ne]; ring
    rw [hW, hW2, hW_div] at hvar
    rw [hvar, hpR]; field_simp [hm_ne]; ring
  have hterm := (Finset.sum_eq_zero_iff_of_nonneg (fun _ _ => sq_nonneg _)).mp hzero c
    (Finset.mem_erase.mpr ⟨hne, Finset.mem_univ c⟩)
  linarith [sq_eq_zero_iff.mp hterm]

/-- Helper: if `∑_{j ∈ s} y_j = 0` on a finite set `s` of size `n ≥ 2`, then for every `j₀ ∈ s`,
`y_{j₀}² ≤ ((n - 1) / n) * ∑_{j ∈ s} y_j²` (zero-slack Cauchy–Schwarz deviation ceiling). -/
private theorem zero_sum_single_sq_le {α : Type*} [DecidableEq α] (s : Finset α)
    (y : α → ℝ) (hsum : ∑ j ∈ s, y j = 0) {j₀ : α} (hj₀ : j₀ ∈ s) (hcard : 2 ≤ s.card) :
    (y j₀) ^ 2 ≤ (((s.card : ℝ) - 1) / (s.card : ℝ)) * ∑ j ∈ s, (y j) ^ 2 := by
  have hy0 : y j₀ = -(∑ j ∈ s.erase j₀, y j) := by
    linarith [Finset.add_sum_erase s y hj₀]
  have hcs : (∑ j ∈ s.erase j₀, y j) ^ 2 ≤
      ((s.erase j₀).card : ℝ) * ∑ j ∈ s.erase j₀, (y j) ^ 2 := by
    simpa [nsmul_eq_mul] using Finset.sum_mul_sq_le_sq_mul_sq (s.erase j₀) (fun _ => (1 : ℝ)) y
  have hcard_er : ((s.erase j₀).card : ℝ) = (s.card : ℝ) - 1 := by
    rw [Finset.card_erase_of_mem hj₀, Nat.cast_sub (by omega : 1 ≤ s.card), Nat.cast_one]
  have hs_pos : (0 : ℝ) < (s.card : ℝ) := Nat.cast_pos.mpr (by omega)
  have hsum_sq : (∑ j ∈ s, (y j) ^ 2) = (y j₀) ^ 2 + ∑ j ∈ s.erase j₀, (y j) ^ 2 :=
    (Finset.add_sum_erase s (fun j => (y j) ^ 2) hj₀).symm
  have hmain : (y j₀) ^ 2 ≤ ((s.card : ℝ) - 1) * ∑ j ∈ s.erase j₀, (y j) ^ 2 := by
    rw [hy0, neg_sq, ← hcard_er]; exact hcs
  rw [hsum_sq, div_mul_eq_mul_div, le_div_iff₀ hs_pos]
  nlinarith

/-- **Sharp Sparse-Frequency Worst-Case Wrong-Logit Deviation Ceiling (Parseval × Cauchy–Schwarz):**
For ANY `p ≥ 3`, ANY Nyquist frequency subset `F`, ANY weights `w`, and EVERY wrong class `c ≠ a + b`,
`(S(a, b, c) + W / (p - 1))² ≤ ((p - 2) / (p - 1)) * ((p / 2) ∑ w_k² - (p / (p - 1)) W²)`,
hitting exact zero slack on the complete uniform Nyquist spectrum! -/
theorem fourierLogit_wrong_deviation_upper {p : ℕ} [NeZero p] (hp : 2 < p) (F : Finset ℕ)
    (hF : ∀ k ∈ F, 0 < k ∧ 2 * k < p) (w : ℕ → ℝ) (a b c : ZMod p) (hne : c ≠ a + b) :
    let W := ∑ k ∈ F, w k
    (fourierLogit p F w a b c + W / ((p : ℝ) - 1)) ^ 2 ≤
      (((p : ℝ) - 2) / ((p : ℝ) - 1)) *
        (((p : ℝ) / 2) * (∑ k ∈ F, (w k) ^ 2) - (p : ℝ) / ((p : ℝ) - 1) * W ^ 2) := by
  intro W
  have hF_nd : ∀ k ∈ F, ¬ (p ∣ k) := fun k hk =>
    Nat.not_dvd_of_pos_of_lt (hF k hk).1 (by have := (hF k hk).2; omega)
  let s : Finset (ZMod p) := Finset.univ.erase (a + b)
  let y : ZMod p → ℝ := fun x => fourierLogit p F w a b x + W / ((p : ℝ) - 1)
  have hcard_s : s.card = p - 1 := by simp [s, ZMod.card]
  have hp1_ne : (p : ℝ) - 1 ≠ 0 := by
    have : (1 : ℝ) < (p : ℝ) := Nat.one_lt_cast.mpr (by omega); linarith
  have hsum_y : ∑ x ∈ s, y x = 0 := by
    dsimp only [y, s]
    rw [Finset.sum_add_distrib, fourierLogit_sum_wrong F hF_nd w a b, Finset.sum_const,
      Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ, ZMod.card, nsmul_eq_mul,
      Nat.cast_sub (by omega : 1 ≤ p), Nat.cast_one]
    dsimp only [W]; field_simp [hp1_ne]; ring
  have hbound := zero_sum_single_sq_le s y hsum_y (Finset.mem_erase.mpr ⟨hne, Finset.mem_univ c⟩)
    (by omega : 2 ≤ s.card)
  have hvar := fourierLogit_wrong_variance_eq (by omega : 1 < p) F hF w a b
  have hcardR : (s.card : ℝ) = (p : ℝ) - 1 := by
    rw [hcard_s, Nat.cast_sub (by omega : 1 ≤ p), Nat.cast_one]
  rw [hcardR, show (p : ℝ) - 1 - 1 = (p : ℝ) - 2 by ring] at hbound
  change (y c) ^ 2 ≤ _
  rw [← hvar]; exact hbound

/-- **Exact Unit-Weight Wrong-Class Variance Formula:**
For unit weights `w ≡ 1` on any Nyquist subset `F` (`|F| = K`),
`∑_{c ≠ a + b} (S(c) + K / (p - 1))² = p * K * (p - 1 - 2 K) / (2 * (p - 1))`. -/
theorem unit_weight_wrong_variance_eq {p : ℕ} [NeZero p] (hp : 1 < p) (F : Finset ℕ)
    (hF : ∀ k ∈ F, 0 < k ∧ 2 * k < p) (a b : ZMod p) :
    (∑ c ∈ Finset.univ.erase (a + b),
        (fourierLogit p F (fun _ => 1) a b c + (F.card : ℝ) / ((p : ℝ) - 1)) ^ 2) =
      (p : ℝ) * (F.card : ℝ) * ((p : ℝ) - 1 - 2 * (F.card : ℝ)) / (2 * ((p : ℝ) - 1)) := by
  have hvar := fourierLogit_wrong_variance_eq hp F hF (fun _ => 1) a b
  have hp1_ne : (p : ℝ) - 1 ≠ 0 := by
    have : (1 : ℝ) < (p : ℝ) := Nat.one_lt_cast.mpr hp; linarith
  dsimp only at hvar
  simp only [Finset.sum_const, nsmul_eq_mul, mul_one, one_pow] at hvar
  rw [hvar]; field_simp [hp1_ne]

/-- **Exact Equiangularity Dichotomy (Morwani et al. ICLR 2024 Complete-Spectrum Necessity):**
For any nonempty Nyquist frequency subset `F` (`0 < F.card`) with unit weights `w ≡ 1`, EVERY wrong
class attains the uniform optimal logit `-|F| / (p - 1)` **if and only if** `2 * |F| = p - 1`
(the complete Nyquist spectrum!). -/
theorem equiangular_wrong_logits_iff_complete_nyquist {p : ℕ} [NeZero p] (hp : 1 < p)
    (F : Finset ℕ) (hF : ∀ k ∈ F, 0 < k ∧ 2 * k < p) (hne : F.Nonempty) (a b : ZMod p) :
    (∀ c : ZMod p, c ≠ a + b →
        fourierLogit p F (fun _ => 1) a b c = -((F.card : ℝ) / ((p : ℝ) - 1))) ↔
      2 * F.card = p - 1 := by
  have hvar := unit_weight_wrong_variance_eq hp F hF a b
  have hp_pos : (0 : ℝ) < (p : ℝ) := Nat.cast_pos.mpr (by omega)
  have hK_pos : (0 : ℝ) < (F.card : ℝ) := Nat.cast_pos.mpr hne.card_pos
  have hp1_pos : (0 : ℝ) < (p : ℝ) - 1 := by
    have : (1 : ℝ) < (p : ℝ) := Nat.one_lt_cast.mpr hp; linarith
  constructor
  · intro hunif
    have hzero : (∑ c ∈ Finset.univ.erase (a + b),
        (fourierLogit p F (fun _ => 1) a b c + (F.card : ℝ) / ((p : ℝ) - 1)) ^ 2) = 0 :=
      Finset.sum_eq_zero fun c hc => by rw [hunif c (Finset.ne_of_mem_erase hc)]; ring
    rw [hvar] at hzero
    have hnum0 := (div_eq_zero_iff.mp hzero).resolve_right (by positivity : 2 * ((p : ℝ) - 1) ≠ 0)
    have hfactor := (mul_eq_zero.mp hnum0).resolve_left (by positivity : (p : ℝ) * (F.card : ℝ) ≠ 0)
    have hcast : ((2 * F.card : ℕ) : ℝ) = ((p - 1 : ℕ) : ℝ) := by
      rw [Nat.cast_mul, Nat.cast_ofNat, Nat.cast_sub (by omega : 1 ≤ p), Nat.cast_one]; linarith
    exact_mod_cast hcast
  · intro hcomp c hne_c
    have hzero : (∑ x ∈ Finset.univ.erase (a + b),
        (fourierLogit p F (fun _ => 1) a b x + (F.card : ℝ) / ((p : ℝ) - 1)) ^ 2) = 0 := by
      rw [hvar]
      have hcast : ((2 * F.card : ℕ) : ℝ) = ((p - 1 : ℕ) : ℝ) := by exact_mod_cast hcomp
      rw [Nat.cast_mul, Nat.cast_ofNat, Nat.cast_sub (by omega : 1 ≤ p), Nat.cast_one] at hcast
      rw [show (p : ℝ) - 1 - 2 * (F.card : ℝ) = 0 by linarith, mul_zero, zero_div]
    have hterm := (Finset.sum_eq_zero_iff_of_nonneg (fun _ _ => sq_nonneg _)).mp hzero c
      (Finset.mem_erase.mpr ⟨hne_c, Finset.mem_univ c⟩)
    linarith [sq_eq_zero_iff.mp hterm]

/-- **Sparse-Spectrum Interference Lower Bound:**
Whenever a unit-weight Nyquist frequency set `F` is strictly incomplete (`0 < 2 * |F| < p - 1`),
there EXISTS a wrong class `c ≠ a + b` whose squared deviation from the uniform optimum is strictly
positive and at least `p * K * (p - 1 - 2K) / (2 * (p - 1)²) > 0`. -/
theorem fourierLogit_sparse_wrong_lower {p : ℕ} [NeZero p] (hp : 1 < p) (F : Finset ℕ)
    (hF : ∀ k ∈ F, 0 < k ∧ 2 * k < p) (hne : F.Nonempty) (hsparse : 2 * F.card < p - 1)
    (a b : ZMod p) :
    ∃ c : ZMod p, c ≠ a + b ∧
      0 < (p : ℝ) * (F.card : ℝ) * ((p : ℝ) - 1 - 2 * (F.card : ℝ)) / (2 * ((p : ℝ) - 1) ^ 2) ∧
      (p : ℝ) * (F.card : ℝ) * ((p : ℝ) - 1 - 2 * (F.card : ℝ)) / (2 * ((p : ℝ) - 1) ^ 2) ≤
        (fourierLogit p F (fun _ => 1) a b c + (F.card : ℝ) / ((p : ℝ) - 1)) ^ 2 := by
  have hp_pos : (0 : ℝ) < (p : ℝ) := Nat.cast_pos.mpr (by omega)
  have hK_pos : (0 : ℝ) < (F.card : ℝ) := Nat.cast_pos.mpr hne.card_pos
  have hp1_pos : (0 : ℝ) < (p : ℝ) - 1 := by
    have : (1 : ℝ) < (p : ℝ) := Nat.one_lt_cast.mpr hp; linarith
  have hgap_pos : (0 : ℝ) < (p : ℝ) - 1 - 2 * (F.card : ℝ) := by
    have hlt : ((2 * F.card : ℕ) : ℝ) < ((p - 1 : ℕ) : ℝ) := Nat.cast_lt.mpr hsparse
    rw [Nat.cast_mul, Nat.cast_ofNat, Nat.cast_sub (by omega : 1 ≤ p), Nat.cast_one] at hlt
    linarith
  let floorVal : ℝ :=
    (p : ℝ) * (F.card : ℝ) * ((p : ℝ) - 1 - 2 * (F.card : ℝ)) / (2 * ((p : ℝ) - 1) ^ 2)
  have hfloor_pos : 0 < floorVal := by positivity
  by_contra hnone
  push Not at hnone
  let s : Finset (ZMod p) := Finset.univ.erase (a + b)
  have hs_ne : s.Nonempty := Finset.card_pos.mp (by simp [s, ZMod.card]; omega)
  have hlt : (∑ c ∈ s, (fourierLogit p F (fun _ => 1) a b c + (F.card : ℝ) / ((p : ℝ) - 1)) ^ 2) <
      ((p : ℝ) - 1) * floorVal := by
    have h := Finset.sum_lt_sum_of_nonempty hs_ne fun c hc =>
      hnone c (Finset.ne_of_mem_erase hc) hfloor_pos
    rw [Finset.sum_const, nsmul_eq_mul,
      show (s.card : ℝ) = (p : ℝ) - 1 by simp [s, ZMod.card, Nat.cast_sub (by omega : 1 ≤ p)]] at h
    exact h
  have hvar := unit_weight_wrong_variance_eq hp F hF a b
  have hprod : ((p : ℝ) - 1) * floorVal =
      (p : ℝ) * (F.card : ℝ) * ((p : ℝ) - 1 - 2 * (F.card : ℝ)) / (2 * ((p : ℝ) - 1)) := by
    dsimp only [floorVal]; field_simp [ne_of_gt hp1_pos]
  linarith

/-! ### Exact `ControlFlipLaw` Zero-Cancellation Theorem (`CS = 1, κ = 1, r* = 1`) -/

/-- Per-frequency classification margin fan `f_k = w_k (1 - cos(2π k (a + b - c) / p))`. -/
noncomputable def fourierMarginFan (p : ℕ) (w : ℕ → ℝ) (a b c : ZMod p) (k : ℕ) : ℝ :=
  w k * (1 - cosChar p k (a + b - c))

/-- Exact decomposition of the classification margin `S(a, b, a + b) - S(a, b, c)` into the
per-frequency `ControlFlipLaw.fanMargin`. -/
theorem fourierMargin_eq_fanMargin (p : ℕ) (F : Finset ℕ) (w : ℕ → ℝ) (a b c : ZMod p) :
    fourierLogit p F w a b (a + b) - fourierLogit p F w a b c =
      fanMargin F (fourierMarginFan p w a b c) := by
  rw [fourierLogit_correct]
  unfold fourierLogit fanMargin fourierMarginFan
  rw [← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun _ _ => by ring

/-- Every positive-weight frequency contributes non-negatively to EVERY wrong-class margin. -/
theorem fourierMarginFan_nonneg (p : ℕ) (w : ℕ → ℝ) (a b c : ZMod p) {k : ℕ} (hw : 0 ≤ w k) :
    0 ≤ fourierMarginFan p w a b c k :=
  mul_nonneg hw (sub_nonneg.mpr (Real.cos_le_one _))

/-- Strictly positive margin certificate on prime modulus `p`: any single positive-weight frequency
`0 < k < p` strictly separates every wrong class `c ≠ a + b`! -/
theorem fourierMargin_pos_of_prime {p : ℕ} [NeZero p] (hp : Nat.Prime p)
    (F : Finset ℕ) (w : ℕ → ℝ) (hw : ∀ k ∈ F, 0 ≤ w k)
    {k₀ : ℕ} (hk₀ : k₀ ∈ F) (hw₀ : 0 < w k₀) (hk₀_pos : 0 < k₀) (hk₀_lt : k₀ < p)
    (a b c : ZMod p) (hne : c ≠ a + b) :
    0 < fanMargin F (fourierMarginFan p w a b c) := by
  let d : ZMod p := a + b - c
  have hd_ne : d ≠ 0 := sub_ne_zero.mpr (Ne.symm hne)
  have hd_pos : 0 < d.val := Nat.pos_of_ne_zero fun h => hd_ne ((ZMod.val_eq_zero d).mp h)
  have hnd : ¬ (p ∣ k₀ * d.val) := fun hdvd => by
    rcases hp.dvd_mul.mp hdvd with h1 | h2
    · exact Nat.not_dvd_of_pos_of_lt hk₀_pos hk₀_lt h1
    · exact Nat.not_dvd_of_pos_of_lt hd_pos (ZMod.val_lt d) h2
  have hcos_lt : cosChar p k₀ d < 1 := lt_of_le_of_ne (Real.cos_le_one _) fun hcos1 => by
    haveI : Fact (1 < p) := ⟨hp.one_lt⟩
    have hangle : angle p (k₀ * d.val) 1 = angle p k₀ d := by
      unfold angle; rw [ZMod.val_one p, Nat.cast_mul, Nat.cast_one, mul_one]; ring
    have hsin0 : sinChar p k₀ d = 0 := by
      have hsq := cosChar_sq_add_sinChar_sq p k₀ d
      rw [hcos1, one_pow] at hsq; exact sq_eq_zero_iff.mp (by linarith)
    refine fourierExp_one_ne_one (k₀ * d.val) hnd (Complex.ext ?_ ?_)
    · rw [fourierExp_re, Complex.one_re]; unfold cosChar; rw [hangle]; exact hcos1
    · rw [fourierExp_im, Complex.one_im]; unfold sinChar; rw [hangle]; exact hsin0
  exact Finset.sum_pos' (fun k hk => fourierMarginFan_nonneg p w a b c (hw k hk))
    ⟨k₀, hk₀, mul_pos hw₀ (sub_pos.mpr hcos_lt)⟩

/-- **Zero-Cancellation Optimality of Positive-Weight Fourier Circuits (`ControlFlipLaw` Bridge):**
For ANY modulus `p`, ANY frequency subset `F` with non-negative weights `w k ≥ 0`, and ANY wrong
class `c` with positive margin `M = fanMargin F (fourierMarginFan p w a b c) > 0`:
1. `classShare F fan = 1`, `kappa F fan = 1`, `flipRadius F fan = 1` (zero inter-frequency
   cancellation, theoretical optimum of `ControlFlipLaw`), AND
2. EVERY coordinatewise-relative perturbation `|δ_k| ≤ ε |f_k|` with `ε < 1` strictly preserves
   positive classification margin (`0 < M'`)! -/
theorem fourier_positive_weight_zero_cancellation (p : ℕ) (F : Finset ℕ) (w : ℕ → ℝ)
    (hw : ∀ k ∈ F, 0 ≤ w k) (a b c : ZMod p)
    (hpos : 0 < fanMargin F (fourierMarginFan p w a b c)) :
    let fan := fourierMarginFan p w a b c
    classShare F fan = 1 ∧
    kappa F fan = 1 ∧
    flipRadius F fan = 1 ∧
    (∀ ε : ℝ, ε < 1 → ∀ δ : ℕ → ℝ, AdmissibleRel F fan ε δ →
      0 < fanMargin F (fun k => fan k + δ k)) := by
  intro fan
  have hnn : ∀ k ∈ F, 0 ≤ fan k := fun k hk => fourierMarginFan_nonneg p w a b c (hw k hk)
  have hkap : kappa F fan = 1 := (kappa_eq_one_iff_nonneg hpos).mpr hnn
  have hrad : flipRadius F fan = 1 := (flipRadius_eq_one_iff_nonneg hpos).mpr hnn
  have hcs : classShare F fan = 1 := by
    linarith [kappa_eq_two_classShare_sub_one (ne_of_gt hpos)]
  exact ⟨hcs, hkap, hrad, fun ε hε δ hadm => no_flip_of_lt_flipRadius hpos (hrad.symm ▸ hε) hadm⟩

end MarginAndControlFlip

end AtlasWhitebox.Superposition.GroupFourierExactRead
