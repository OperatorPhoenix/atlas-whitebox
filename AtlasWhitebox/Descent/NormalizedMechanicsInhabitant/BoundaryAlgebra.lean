import Mathlib
import VerificationKernel.Mechanics.Core.Crystallization
import VerificationKernel.Kernel.Decisions.NormalizedRead
import AtlasWhitebox.Descent.MechanicsInhabitant

/-!
# Normalized mechanics inhabitant: exact algebraic boundary characterization

Hyperboloid eccentricity `kappa`, critical radius `critRadius`, signed threshold
`critThreshold`, the exact decision law `score_gt_iff_critThreshold` (and its
Hilbert-space lift `read_gt_iff_critThreshold`), global saturation, unbiased
scale invariance, and the radial scaling injectivity lemma `sqrt_scale_diff_inj`.
-/

namespace AtlasWhitebox.Descent.NormalizedMechanicsInhabitant

open VerificationKernel.Mechanics.Core
open VerificationKernel.Mechanics.Core.DeterministicSystem
open VerificationKernel.Mechanics.Recovered
open AtlasWhitebox.Descent.MechanicsInhabitant

noncomputable section

section BoundaryAlgebra

/-- Hyperboloid eccentricity parameter `κ = A² D / (c - b)² - 1`, strictly positive in the
active biased regime `0 < |c - b| < A * √D`. -/
def kappa (D A b c : ℝ) : ℝ :=
  A ^ 2 * D / (c - b) ^ 2 - 1

/-- Positive critical radius `√((D * eps + s²) / κ)`. -/
def critRadius (D eps A b c s : ℝ) : ℝ :=
  Real.sqrt ((D * eps + s ^ 2) / kappa D A b c)

/-- Signed critical linear-readout threshold as a function of orthogonal norm `s`:
`c < score D eps A b t s ↔ critThreshold D eps A b c s < t` in the active biased regime. -/
def critThreshold (D eps A b c s : ℝ) : ℝ :=
  if b < c then critRadius D eps A b c s else -critRadius D eps A b c s

theorem kappa_pos (D A b c : ℝ) (hD : 0 < D)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D) :
    0 < kappa D A b c := by
  have hsq_pos : 0 < (c - b) ^ 2 := sq_pos_of_ne_zero (abs_pos.mp hgap)
  have hsq_lt : (c - b) ^ 2 < A ^ 2 * D := by
    have h1 : |c - b| ^ 2 < (A * Real.sqrt D) ^ 2 :=
      sq_lt_sq' (by linarith [abs_nonneg (c - b)]) hact
    rwa [sq_abs, mul_pow, Real.sq_sqrt (le_of_lt hD)] at h1
  unfold kappa
  rwa [sub_pos, one_lt_div hsq_pos]

theorem critRadius_pos (D eps A b c s : ℝ) (hD : 0 < D) (heps : 0 < eps)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D) :
    0 < critRadius D eps A b c s :=
  Real.sqrt_pos.mpr (div_pos (by nlinarith [mul_pos hD heps, sq_nonneg s])
    (kappa_pos D A b c hD hgap hact))

theorem critRadius_sq (D eps A b c s : ℝ) (hD : 0 < D) (heps : 0 < eps)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D) :
    (critRadius D eps A b c s) ^ 2 = (D * eps + s ^ 2) / kappa D A b c :=
  Real.sq_sqrt (div_nonneg (by nlinarith [mul_pos hD heps, sq_nonneg s])
    (le_of_lt (kappa_pos D A b c hD hgap hact)))

theorem critRadius_strictMono_nonneg (D eps A b c s₁ s₂ : ℝ)
    (hD : 0 < D) (heps : 0 < eps)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D)
    (hs₁ : 0 ≤ s₁) (hlt : s₁ < s₂) :
    critRadius D eps A b c s₁ < critRadius D eps A b c s₂ := by
  have hk := kappa_pos D A b c hD hgap hact
  exact Real.sqrt_lt_sqrt
    (div_nonneg (by nlinarith [mul_pos hD heps, sq_nonneg s₁]) (le_of_lt hk))
    (div_lt_div_of_pos_right (by nlinarith) hk)

theorem critThreshold_inj_nonneg (D eps A b c s₁ s₂ : ℝ)
    (hD : 0 < D) (heps : 0 < eps)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D)
    (hs₁ : 0 ≤ s₁) (hs₂ : 0 ≤ s₂)
    (heq : critThreshold D eps A b c s₁ = critThreshold D eps A b c s₂) :
    s₁ = s₂ := by
  have hrad : critRadius D eps A b c s₁ = critRadius D eps A b c s₂ := by
    unfold critThreshold at heq; split_ifs at heq <;> linarith
  by_contra hne
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · exact ne_of_lt (critRadius_strictMono_nonneg D eps A b c s₁ s₂ hD heps hgap hact hs₁ hlt) hrad
  · exact ne_of_gt (critRadius_strictMono_nonneg D eps A b c s₂ s₁ hD heps hgap hact hs₂ hgt) hrad

/-- **Exact hyperboloid decision law in `(t, s)` slice coordinates:**
In the active biased regime `0 < |c - b| < A * √D`, the normalized read `score D eps A b t s`
exceeds `c` **if and only if** `critThreshold D eps A b c s < t`. -/
theorem score_gt_iff_critThreshold (D eps A b c t s : ℝ)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D) :
    c < NormalizedReadSlice.score D eps A b t s ↔
      critThreshold D eps A b c s < t := by
  have hscale_pos : 0 < Real.sqrt (eps + (t ^ 2 + s ^ 2) / D) :=
    NormalizedReadSlice.scale_pos D eps t s hD heps
  have hrad_nonneg : 0 ≤ eps + (t ^ 2 + s ^ 2) / D :=
    by linarith [div_nonneg (show 0 ≤ t ^ 2 + s ^ 2 by positivity) (le_of_lt hD)]
  have hscale_sq : (Real.sqrt (eps + (t ^ 2 + s ^ 2) / D)) ^ 2 = eps + (t ^ 2 + s ^ 2) / D :=
    Real.sq_sqrt hrad_nonneg
  have hk := kappa_pos D A b c hD hgap hact
  have hcr_pos := critRadius_pos D eps A b c s hD heps hgap hact
  have hcr_sq := critRadius_sq D eps A b c s hD heps hgap hact
  have hcb_ne : c - b ≠ 0 := abs_pos.mp hgap
  have hfac_pos : 0 < (c - b) ^ 2 / D := div_pos (sq_pos_of_ne_zero hcb_ne) hD
  have hident : (A * t) ^ 2 - (c - b) ^ 2 * (eps + (t ^ 2 + s ^ 2) / D) =
      ((c - b) ^ 2 / D) * (kappa D A b c * t ^ 2 - (D * eps + s ^ 2)) := by
    have hD_ne : D ≠ 0 := ne_of_gt hD
    unfold kappa; field_simp; ring
  have hquad_equiv : (c - b) ^ 2 * (eps + (t ^ 2 + s ^ 2) / D) < (A * t) ^ 2 ↔
      (D * eps + s ^ 2) / kappa D A b c < t ^ 2 := by
    rw [div_lt_iff₀ hk]; constructor <;> intro h <;> nlinarith only [hident, hfac_pos, h]
  have hquad_rev : (A * t) ^ 2 < (c - b) ^ 2 * (eps + (t ^ 2 + s ^ 2) / D) ↔
      t ^ 2 < (D * eps + s ^ 2) / kappa D A b c := by
    rw [lt_div_iff₀ hk]; constructor <;> intro h <;> nlinarith only [hident, hfac_pos, h]
  have hstep : c < NormalizedReadSlice.score D eps A b t s ↔
      (c - b) * Real.sqrt (eps + (t ^ 2 + s ^ 2) / D) < A * t := by
    unfold NormalizedReadSlice.score; rw [← sub_lt_iff_lt_add', lt_div_iff₀ hscale_pos]
  rw [hstep]; unfold critThreshold
  by_cases hbc : b < c
  · rw [if_pos hbc]
    have hL_pos : 0 < (c - b) * Real.sqrt (eps + (t ^ 2 + s ^ 2) / D) := mul_pos (sub_pos.mpr hbc) hscale_pos
    constructor
    · intro hlt
      have ht_pos : 0 < t := (mul_pos_iff_of_pos_left hA).mp (lt_trans hL_pos hlt)
      have hsq : ((c - b) * Real.sqrt (eps + (t ^ 2 + s ^ 2) / D)) ^ 2 < (A * t) ^ 2 :=
        sq_lt_sq' (by linarith) hlt
      rw [mul_pow, hscale_sq] at hsq
      have ht2 : (critRadius D eps A b c s) ^ 2 < t ^ 2 := hcr_sq ▸ hquad_equiv.mp hsq
      nlinarith only [ht2, ht_pos, hcr_pos, sq_nonneg (t - critRadius D eps A b c s)]
    · intro hlt
      have ht_pos : 0 < t := lt_trans hcr_pos hlt
      have hsq := hquad_equiv.mpr (hcr_sq ▸ sq_lt_sq' (by linarith) hlt)
      rw [← hscale_sq, ← mul_pow] at hsq
      have hAt_pos : 0 < A * t := mul_pos hA ht_pos
      nlinarith only [hsq, hAt_pos, hL_pos, sq_nonneg (A * t - (c - b) * Real.sqrt (eps + (t ^ 2 + s ^ 2) / D))]
  · rw [if_neg hbc]
    have hcb : c < b := lt_of_le_of_ne (not_lt.mp hbc) fun h => hcb_ne (sub_eq_zero.mpr h)
    have hR_pos : 0 < (b - c) * Real.sqrt (eps + (t ^ 2 + s ^ 2) / D) := mul_pos (sub_pos.mpr hcb) hscale_pos
    have hrewrite : (c - b) * Real.sqrt (eps + (t ^ 2 + s ^ 2) / D) < A * t ↔
        -(A * t) < (b - c) * Real.sqrt (eps + (t ^ 2 + s ^ 2) / D) := by constructor <;> intro h <;> linarith
    rw [hrewrite]
    by_cases ht : 0 ≤ t
    · exact ⟨fun _ => by linarith, fun _ => by nlinarith only [hR_pos, mul_nonneg (le_of_lt hA) ht]⟩
    · push Not at ht
      have hAu_pos : 0 < -(A * t) := by nlinarith only [hA, ht]
      have hRsq : ((b - c) * Real.sqrt (eps + (t ^ 2 + s ^ 2) / D)) ^ 2 =
          (c - b) ^ 2 * (eps + (t ^ 2 + s ^ 2) / D) := by rw [mul_pow, hscale_sq]; ring
      constructor
      · intro hlt
        have hsq : (-(A * t)) ^ 2 < ((b - c) * Real.sqrt (eps + (t ^ 2 + s ^ 2) / D)) ^ 2 :=
          sq_lt_sq' (by linarith) hlt
        rw [neg_sq, hRsq] at hsq
        have ht2 : t ^ 2 < (critRadius D eps A b c s) ^ 2 := hcr_sq ▸ hquad_rev.mp hsq
        nlinarith only [ht2, ht, hcr_pos, sq_nonneg (t + critRadius D eps A b c s)]
      · intro hlt
        have ht2 : t ^ 2 < (D * eps + s ^ 2) / kappa D A b c := by
          rw [← hcr_sq]
          have hneg : (-t) ^ 2 < (critRadius D eps A b c s) ^ 2 := sq_lt_sq' (by linarith) (by linarith)
          simpa using hneg
        have hsq' : (-(A * t)) ^ 2 < ((b - c) * Real.sqrt (eps + (t ^ 2 + s ^ 2) / D)) ^ 2 := by
          rw [neg_sq, hRsq]; exact hquad_rev.mpr ht2
        nlinarith only [hsq', hR_pos, hAu_pos, sq_nonneg ((b - c) * Real.sqrt (eps + (t ^ 2 + s ^ 2) / D) - -(A * t))]

/-- Exact hyperboloid decision law directly on any real inner product space `E`. -/
theorem read_gt_iff_critThreshold {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c : ℝ) (e x : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D) :
    c < NormalizedReadBall.read D eps A b e x ↔
      critThreshold D eps A b c ‖x - (inner ℝ e x) • e‖ < inner ℝ e x := by
  obtain ⟨hw, hrep⟩ := NormalizedReadBall.chart e x he
  have hread : NormalizedReadBall.read D eps A b e x =
      NormalizedReadSlice.score D eps A b (inner ℝ e x) ‖x - (inner ℝ e x) • e‖ := by
    conv_lhs => rw [← hrep]
    exact NormalizedReadBall.read_chart D eps A b (inner ℝ e x) e (x - (inner ℝ e x) • e) he hw
  rw [hread]
  exact score_gt_iff_critThreshold D eps A b c (inner ℝ e x) ‖x - (inner ℝ e x) • e‖ hD heps hA hgap hact

/-- Strict global saturation bound: because `eps > 0`, `|read x - b| < A * √D` strictly for every `x : E`. -/
theorem abs_read_sub_bias_lt {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b : ℝ) (e x : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1) :
    |NormalizedReadBall.read D eps A b e x - b| < A * Real.sqrt D := by
  have hrad_pos : 0 < eps + ‖x‖ ^ 2 / D := by linarith [div_nonneg (sq_nonneg ‖x‖) (le_of_lt hD)]
  have hscale_pos : 0 < Real.sqrt (eps + ‖x‖ ^ 2 / D) := Real.sqrt_pos.mpr hrad_pos
  have hcs : |inner ℝ e x| ≤ ‖x‖ := by simpa [he] using abs_real_inner_le_norm e x
  have hsq : (inner ℝ e x) ^ 2 < D * (eps + ‖x‖ ^ 2 / D) := by
    have hcs2 : (inner ℝ e x) ^ 2 ≤ ‖x‖ ^ 2 := by
      rw [← sq_abs]; exact sq_le_sq' (by linarith [abs_nonneg (inner ℝ e x), norm_nonneg x]) hcs
    have hD_ne : D ≠ 0 := ne_of_gt hD
    have hmul : D * (eps + ‖x‖ ^ 2 / D) = D * eps + ‖x‖ ^ 2 := by field_simp
    linarith [mul_pos hD heps]
  have habs_lt : |inner ℝ e x| < Real.sqrt D * Real.sqrt (eps + ‖x‖ ^ 2 / D) := by
    have hprod : (Real.sqrt D * Real.sqrt (eps + ‖x‖ ^ 2 / D)) ^ 2 = D * (eps + ‖x‖ ^ 2 / D) := by
      rw [mul_pow, Real.sq_sqrt (le_of_lt hD), Real.sq_sqrt (le_of_lt hrad_pos)]
    have hpos : 0 < Real.sqrt D * Real.sqrt (eps + ‖x‖ ^ 2 / D) := mul_pos (Real.sqrt_pos.mpr hD) hscale_pos
    have hsq' : |inner ℝ e x| ^ 2 < (Real.sqrt D * Real.sqrt (eps + ‖x‖ ^ 2 / D)) ^ 2 := by
      rw [sq_abs, hprod]; exact hsq
    nlinarith [sq_nonneg (Real.sqrt D * Real.sqrt (eps + ‖x‖ ^ 2 / D) - |inner ℝ e x|), abs_nonneg (inner ℝ e x)]
  unfold NormalizedReadBall.read
  rw [add_sub_cancel_left, abs_div, abs_mul, abs_of_pos hA, abs_of_pos hscale_pos, div_lt_iff₀ hscale_pos]
  linarith [mul_lt_mul_of_pos_left habs_lt hA]

/-- Scale-invariance at zero bias-threshold gap (`c = b`): the positive denominator cancels out. -/
theorem read_gt_bias_iff {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b : ℝ) (e x : E) (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) :
    b < NormalizedReadBall.read D eps A b e x ↔ 0 < inner ℝ e x := by
  have hscale_pos : 0 < Real.sqrt (eps + ‖x‖ ^ 2 / D) :=
    Real.sqrt_pos.mpr (by linarith [div_nonneg (sq_nonneg ‖x‖) (le_of_lt hD)])
  unfold NormalizedReadBall.read
  rw [lt_add_iff_pos_right, div_pos_iff_of_pos_right hscale_pos, mul_pos_iff_of_pos_left hA]

/-- Exact algebraic lemma powering 2-D crystallization under radial scaling:
if `√(a + u) - √(a + v) = √(4a + u) - √(4a + v)` with `a > 0` and `u, v ≥ 0`, then `u = v`. -/
theorem sqrt_scale_diff_inj {a u v : ℝ} (ha : 0 < a) (hu : 0 ≤ u) (hv : 0 ≤ v)
    (heq : Real.sqrt (a + u) - Real.sqrt (a + v) = Real.sqrt (4 * a + u) - Real.sqrt (4 * a + v)) :
    u = v := by
  have hsum_lt : Real.sqrt (a + u) + Real.sqrt (a + v) <
      Real.sqrt (4 * a + u) + Real.sqrt (4 * a + v) :=
    add_lt_add (Real.sqrt_lt_sqrt (by linarith) (by linarith)) (Real.sqrt_lt_sqrt (by linarith) (by linarith))
  have hprod1 : (Real.sqrt (a + u) - Real.sqrt (a + v)) * (Real.sqrt (a + u) + Real.sqrt (a + v)) = u - v := by
    nlinarith [Real.sq_sqrt (show 0 ≤ a + u by linarith), Real.sq_sqrt (show 0 ≤ a + v by linarith)]
  have hprod4 : (Real.sqrt (4 * a + u) - Real.sqrt (4 * a + v)) *
      (Real.sqrt (4 * a + u) + Real.sqrt (4 * a + v)) = u - v := by
    nlinarith [Real.sq_sqrt (show 0 ≤ 4 * a + u by linarith), Real.sq_sqrt (show 0 ≤ 4 * a + v by linarith)]
  rw [← heq] at hprod4
  by_contra hne
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · have := Real.sqrt_lt_sqrt (show 0 ≤ a + u by linarith) (show a + u < a + v by linarith); nlinarith
  · have := Real.sqrt_lt_sqrt (show 0 ≤ a + v by linarith) (show a + v < a + u by linarith); nlinarith

/-- Equivalence between `(⟪e, x⟫, ‖x_⊥‖)` equality and `(⟪e, x⟫, ‖x‖²)` equality. -/
theorem dot_perpNorm_eq_iff_dot_normSq_eq {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (e x y : E) (he : ‖e‖ = 1) :
    (inner ℝ e x = inner ℝ e y ∧ ‖x - (inner ℝ e x) • e‖ = ‖y - (inner ℝ e y) • e‖) ↔
      (inner ℝ e x = inner ℝ e y ∧ ‖x‖ ^ 2 = ‖y‖ ^ 2) := by
  obtain ⟨hwx, hrepx⟩ := NormalizedReadBall.chart e x he
  obtain ⟨hwy, hrepy⟩ := NormalizedReadBall.chart e y he
  have hxsq : ‖x‖ ^ 2 = (inner ℝ e x) ^ 2 + ‖x - (inner ℝ e x) • e‖ ^ 2 := by
    conv_lhs => rw [← hrepx]
    exact NormalizedReadSlice.orthogonal_sq e (x - (inner ℝ e x) • e) (inner ℝ e x) he hwx
  have hysq : ‖y‖ ^ 2 = (inner ℝ e y) ^ 2 + ‖y - (inner ℝ e y) • e‖ ^ 2 := by
    conv_lhs => rw [← hrepy]
    exact NormalizedReadSlice.orthogonal_sq e (y - (inner ℝ e y) • e) (inner ℝ e y) he hwy
  constructor
  · rintro ⟨hdot, hperp⟩; exact ⟨hdot, by rw [hxsq, hysq, hperp, hdot]⟩
  · rintro ⟨hdot, hnsq⟩
    have hpsq : ‖x - (inner ℝ e x) • e‖ ^ 2 = ‖y - (inner ℝ e y) • e‖ ^ 2 := by
      linarith [hxsq, hysq, congrArg (· ^ 2) hdot]
    refine ⟨hdot, ?_⟩
    nlinarith [sq_nonneg (‖x - (inner ℝ e x) • e‖ - ‖y - (inner ℝ e y) • e‖),
      norm_nonneg (x - (inner ℝ e x) • e), norm_nonneg (y - (inner ℝ e y) • e)]

end BoundaryAlgebra

end

end AtlasWhitebox.Descent.NormalizedMechanicsInhabitant
