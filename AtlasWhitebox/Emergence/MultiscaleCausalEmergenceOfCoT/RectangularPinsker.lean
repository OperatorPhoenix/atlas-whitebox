import Mathlib
import AtlasWhitebox.Emergence.CausalEmergenceMultiscaleRDT

/-!
# Rectangular Causal Emergence 2.0 Primitives and Dimension-Free Pinsker Inequality

Extends Hoel's Causal Emergence 2.0 primitives (`rectDet`, `rectDeg`, `rectCP`) to arbitrary
rectangular stochastic channels `K : X → Y → ℝ` (agreeing identically with `CausalEmergenceMultiscaleRDT`
on square channels), proves their `[0, 1]` range laws via Gibbs concavity, and establishes the
dimension-free elementary Pinsker inequality `(tvDist p m)² ≤ klDiv p m`.
-/

set_option autoImplicit false

namespace AtlasWhitebox.Emergence.MultiscaleCausalEmergenceOfCoT

open scoped BigOperators
open Finset
open VerificationKernel.Foundations.Emergence.AutoregressiveResponseRDT
open VerificationKernel.Foundations.Emergence.StochasticQIFResponseQuotient
open EconomicNetworks.Foundations.FiniteChannelQIFCore
open VerificationKernel.Foundations.Emergence.CausalEmergenceMultiscaleRDT
open AtlasWhitebox.Emergence.CausalEmergenceMultiscaleRDT

section CoTThreeScaleZeroEmergence

/-- Uniform-intervention mean effect distribution `E_F(y) = (1 / |X|) ∑_x K(x, y)` for a
rectangular stochastic channel `K : X → Y → ℝ`. -/
noncomputable def rectMeanEffect {X Y : Type*} [Fintype X] (K : X → Y → ℝ) (y : Y) : ℝ :=
  (1 / (Fintype.card X : ℝ)) * ∑ x : X, K x y

/-- Uniform average conditional row entropy `(1 / |X|) ∑_x H(K(x, ·))` for a rectangular channel. -/
noncomputable def rectMeanRowEnt {X Y : Type*} [Fintype X] [Fintype Y] (K : X → Y → ℝ) : ℝ :=
  (1 / (Fintype.card X : ℝ)) * ∑ x : X, shannonEnt (K x)

/-- Size-free CE 2.0 Determinism `Det(K) = 1 - rectMeanRowEnt(K) / log |Y|` for rectangular `K`. -/
noncomputable def rectDet {X Y : Type*} [Fintype X] [Fintype Y] (K : X → Y → ℝ) : ℝ :=
  1 - rectMeanRowEnt K / Real.log (Fintype.card Y : ℝ)

/-- Size-free CE 2.0 Degeneracy `Deg(K) = 1 - H(rectMeanEffect K) / log |Y|` for rectangular `K`. -/
noncomputable def rectDeg {X Y : Type*} [Fintype X] [Fintype Y] (K : X → Y → ℝ) : ℝ :=
  1 - shannonEnt (rectMeanEffect K) / Real.log (Fintype.card Y : ℝ)

/-- Size-free CE 2.0 Causal Primitives `CP(K) = Det(K) - Deg(K) = I(X_unif; Y) / log |Y|`. -/
noncomputable def rectCP {X Y : Type*} [Fintype X] [Fintype Y] (K : X → Y → ℝ) : ℝ :=
  rectDet K - rectDeg K

/-- Kullback–Leibler divergence `D_KL(p ‖ m) = ∑_a p(a) log(p(a) / m(a))` (natural logarithm). -/
noncomputable def klDiv {A : Type*} [Fintype A] (p m : A → ℝ) : ℝ :=
  ∑ a : A, p a * Real.log (p a / m a)

/-- Exact consistency: on square channels `X → X → ℝ`, rectangular `rectDet`, `rectDeg`, `rectCP`
agree identically with `CausalEmergenceMultiscaleRDT`'s `determinism`, `degeneracy`, and
`causalPrimitives`. -/
theorem rectCP_eq_causalPrimitives {X : Type*} [Fintype X] (T : X → X → ℝ) :
    rectDet T = determinism T ∧ rectDeg T = degeneracy T ∧ rectCP T = causalPrimitives T :=
  ⟨rfl, rfl, rfl⟩

theorem rectMeanEffect_isProbDist {X Y : Type*} [Fintype X] [Fintype Y] {K : X → Y → ℝ}
    (hK : IsStochasticChannel K) (hX : 1 ≤ Fintype.card X) :
    IsProbDist (rectMeanEffect K) := by
  have hX_pos : (0 : ℝ) < (Fintype.card X : ℝ) := by exact_mod_cast hX
  refine ⟨fun y => mul_nonneg (by positivity) (Finset.sum_nonneg fun x _ => (hK x).1 y), ?_⟩
  unfold rectMeanEffect
  rw [← Finset.mul_sum, Finset.sum_comm, Finset.sum_congr rfl (fun x _ => (hK x).2),
    Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one]
  field_simp [hX_pos.ne']

/-- General rectangular Gibbs / concavity inequality: `rectMeanRowEnt K ≤ shannonEnt (rectMeanEffect K)`. -/
theorem rectMeanRowEnt_le_shannonEnt_rectMeanEffect {X Y : Type*} [Fintype X] [Fintype Y]
    {K : X → Y → ℝ} (hK : IsStochasticChannel K) (hX : 1 ≤ Fintype.card X) :
    rectMeanRowEnt K ≤ shannonEnt (rectMeanEffect K) := by
  have hX_pos : (0 : ℝ) < (Fintype.card X : ℝ) := by exact_mod_cast hX
  have hme := rectMeanEffect_isProbDist hK hX
  have hrow : ∀ x : X,
      ∑ y : Y, K x y * Real.log (rectMeanEffect K y) ≤ ∑ y : Y, K x y * Real.log (K x y) := by
    intro x
    have hpt : ∀ y : Y,
        K x y * (Real.log (rectMeanEffect K y) - Real.log (K x y)) ≤ rectMeanEffect K y - K x y := by
      intro y
      rcases eq_or_lt_of_le ((hK x).1 y) with h0 | hpos
      · rw [← h0]; simp [hme.1 y]
      · have hme_pos : 0 < rectMeanEffect K y := mul_pos (by positivity) <|
          lt_of_lt_of_le hpos (Finset.single_le_sum (fun x' _ => (hK x').1 y) (Finset.mem_univ x))
        have hlog := Real.log_le_sub_one_of_pos (div_pos hme_pos hpos)
        rw [Real.log_div hme_pos.ne' hpos.ne'] at hlog
        have hmul := mul_le_mul_of_nonneg_left hlog hpos.le
        have hrhs : K x y * (rectMeanEffect K y / K x y - 1) = rectMeanEffect K y - K x y := by
          field_simp [hpos.ne']
        linarith
    have hsum := Finset.sum_le_sum fun y (_ : y ∈ Finset.univ) => hpt y
    have hlhs : ∑ y : Y, K x y * (Real.log (rectMeanEffect K y) - Real.log (K x y)) =
        (∑ y : Y, K x y * Real.log (rectMeanEffect K y)) - ∑ y : Y, K x y * Real.log (K x y) := by
      rw [← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun y _ => by ring
    have hrhs : ∑ y : Y, (rectMeanEffect K y - K x y) = 0 := by
      rw [Finset.sum_sub_distrib, hme.2, (hK x).2, sub_self]
    linarith
  have havg : (1 / (Fintype.card X : ℝ)) * ∑ x : X, ∑ y : Y, K x y * Real.log (rectMeanEffect K y) ≤
      (1 / (Fintype.card X : ℝ)) * ∑ x : X, ∑ y : Y, K x y * Real.log (K x y) :=
    mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun x _ => hrow x) (by positivity)
  have hlhs_eq : (1 / (Fintype.card X : ℝ)) * ∑ x : X, ∑ y : Y, K x y * Real.log (rectMeanEffect K y) =
      -shannonEnt (rectMeanEffect K) := by
    unfold shannonEnt rectMeanEffect
    rw [Finset.sum_comm, Finset.mul_sum, neg_neg]
    exact Finset.sum_congr rfl fun y _ => by rw [← Finset.sum_mul]; ring
  have hrhs_eq : (1 / (Fintype.card X : ℝ)) * ∑ x : X, ∑ y : Y, K x y * Real.log (K x y) =
      -rectMeanRowEnt K := by
    unfold rectMeanRowEnt shannonEnt; simp only [Finset.sum_neg_distrib]; ring
  linarith

theorem rectCP_eq_mi_div_log {X Y : Type*} [Fintype X] [Fintype Y] (K : X → Y → ℝ) :
    rectCP K = (shannonEnt (rectMeanEffect K) - rectMeanRowEnt K) / Real.log (Fintype.card Y : ℝ) := by
  unfold rectCP rectDet rectDeg; ring

/-- Range law for rectangular CE 2.0 primitives (`Det, Deg, CP ∈ [0, 1]`). -/
theorem rectCP_mem_Icc {X Y : Type*} [Fintype X] [Fintype Y] {K : X → Y → ℝ}
    (hK : IsStochasticChannel K) (hX : 1 ≤ Fintype.card X) (hY : 2 ≤ Fintype.card Y) :
    (0 ≤ rectDet K ∧ rectDet K ≤ 1) ∧
    (0 ≤ rectDeg K ∧ rectDeg K ≤ 1) ∧
    (0 ≤ rectCP K ∧ rectCP K ≤ 1) := by
  have hX_pos : (0 : ℝ) < (Fintype.card X : ℝ) := by exact_mod_cast hX
  have hY1 : 1 ≤ Fintype.card Y := by omega
  have hlogY : 0 < Real.log (Fintype.card Y : ℝ) :=
    Real.log_pos (by exact_mod_cast (show 1 < Fintype.card Y by omega))
  have hmre0 : 0 ≤ rectMeanRowEnt K :=
    mul_nonneg (by positivity) (Finset.sum_nonneg fun x _ => shannonEnt_nonneg (hK x))
  have hmre_le : rectMeanRowEnt K ≤ Real.log (Fintype.card Y : ℝ) := by
    unfold rectMeanRowEnt
    have hsum : ∑ x : X, shannonEnt (K x) ≤ (Fintype.card X : ℝ) * Real.log (Fintype.card Y : ℝ) :=
      calc ∑ x : X, shannonEnt (K x)
          ≤ ∑ _x : X, Real.log (Fintype.card Y : ℝ) :=
            Finset.sum_le_sum fun x _ => shannonEnt_le_log_card (hK x) hY1
        _ = (Fintype.card X : ℝ) * Real.log (Fintype.card Y : ℝ) := by simp
    have hmul := mul_le_mul_of_nonneg_left hsum (by positivity : (0 : ℝ) ≤ 1 / (Fintype.card X : ℝ))
    have heq : (1 / (Fintype.card X : ℝ)) * ((Fintype.card X : ℝ) * Real.log (Fintype.card Y : ℝ)) =
        Real.log (Fintype.card Y : ℝ) := by field_simp [hX_pos.ne']
    linarith
  have hme := rectMeanEffect_isProbDist hK hX
  have hdet : 0 ≤ rectDet K ∧ rectDet K ≤ 1 := by
    unfold rectDet
    exact ⟨by linarith [(div_le_one hlogY).mpr hmre_le], by linarith [div_nonneg hmre0 hlogY.le]⟩
  have hdeg : 0 ≤ rectDeg K ∧ rectDeg K ≤ 1 := by
    unfold rectDeg
    exact ⟨by linarith [(div_le_one hlogY).mpr (shannonEnt_le_log_card hme hY1)],
      by linarith [div_nonneg (shannonEnt_nonneg hme) hlogY.le]⟩
  have hcp0 : 0 ≤ rectCP K := by
    rw [rectCP_eq_mi_div_log]
    exact div_nonneg (by linarith [rectMeanRowEnt_le_shannonEnt_rectMeanEffect hK hX]) hlogY.le
  exact ⟨hdet, hdeg, ⟨hcp0, by unfold rectCP; linarith⟩⟩

private lemma sub_one_sub_log_ge_sq_div_two_of_le_one {t : ℝ} (ht0 : 0 < t) (ht1 : t ≤ 1) :
    (t - 1) ^ 2 / 2 ≤ t - 1 - Real.log t := by
  let f : ℝ → ℝ := fun s => s - 1 - Real.log s - (s - 1) ^ 2 / 2
  have hcont : ContinuousOn f (Set.Icc t 1) := fun s hs =>
    (((continuousAt_id.sub continuousAt_const).sub (Real.continuousAt_log (lt_of_lt_of_le ht0 hs.1).ne')).sub
      (((continuousAt_id.sub continuousAt_const).pow 2).div_const 2)).continuousWithinAt
  have hderiv : ∀ s ∈ Set.Ioo t 1, HasDerivAt f (1 - 1 / s - (s - 1)) s := fun s hs => by
    have h1 : HasDerivAt (fun x : ℝ => x - 1) 1 s := (hasDerivAt_id s).sub_const 1
    have h2 : HasDerivAt Real.log s⁻¹ s := Real.hasDerivAt_log (lt_trans ht0 hs.1).ne'
    have h3 : HasDerivAt (fun x : ℝ => (x - 1) ^ 2 / 2) (s - 1) s := by
      have hp : HasDerivAt (fun x : ℝ => (x - 1) ^ 2) (2 * (s - 1) ^ 1 * 1) s :=
        ((hasDerivAt_id s).sub_const 1).pow 2
      have hd := hp.div_const 2
      rwa [show (2 * (s - 1) ^ 1 * 1) / 2 = s - 1 by ring] at hd
    have hcomb : HasDerivAt (fun x : ℝ => (x - 1) - Real.log x - (x - 1) ^ 2 / 2) (1 - s⁻¹ - (s - 1)) s :=
      (h1.sub h2).sub h3
    simpa only [f, one_div] using hcomb
  have hanti : AntitoneOn f (Set.Icc t 1) := by
    refine antitoneOn_of_deriv_nonpos (convex_Icc t 1) hcont ?_ ?_
    · intro s hs; rw [interior_Icc] at hs; exact (hderiv s hs).differentiableAt.differentiableWithinAt
    · intro s hs; rw [interior_Icc] at hs
      have hs_pos : 0 < s := lt_trans ht0 hs.1
      rw [(hderiv s hs).deriv, show 1 - 1 / s - (s - 1) = -((s - 1) ^ 2) / s by field_simp [hs_pos.ne']; ring]
      exact div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr (sq_nonneg _)) hs_pos.le
  have hle : f 1 ≤ f t := hanti ⟨le_rfl, ht1⟩ ⟨ht1, le_rfl⟩ ht1
  simp only [f, sub_self, Real.log_one, zero_pow two_ne_zero, zero_div] at hle
  linarith

private lemma sub_one_sub_log_ge_sq_div_two_mul_of_one_le {t : ℝ} (ht1 : 1 ≤ t) :
    (t - 1) ^ 2 / (2 * t) ≤ t - 1 - Real.log t := by
  let g : ℝ → ℝ := fun s => s / 2 - s⁻¹ / 2 - Real.log s
  have hcont : ContinuousOn g (Set.Icc 1 t) := fun s hs =>
    have hs_pos : 0 < s := lt_of_lt_of_le zero_lt_one hs.1
    (((continuousAt_id.div_const 2).sub ((continuousAt_id.inv₀ hs_pos.ne').div_const 2)).sub
      (Real.continuousAt_log hs_pos.ne')).continuousWithinAt
  have hderiv : ∀ s ∈ Set.Ioo 1 t, HasDerivAt g (1 / 2 + 1 / (2 * s ^ 2) - 1 / s) s := fun s hs => by
    have hs_pos : 0 < s := lt_trans zero_lt_one hs.1
    have h1 : HasDerivAt (fun x : ℝ => x / 2) (1 / 2) s := (hasDerivAt_id s).div_const 2
    have h2 : HasDerivAt (fun x : ℝ => x⁻¹ / 2) (-(1 / (2 * s ^ 2))) s := by
      have hinv := (hasDerivAt_inv hs_pos.ne').div_const 2
      rwa [show -(s ^ 2)⁻¹ / 2 = -(1 / (2 * s ^ 2)) by field_simp [hs_pos.ne']] at hinv
    have h3 : HasDerivAt Real.log (1 / s) s := by simpa [one_div] using Real.hasDerivAt_log hs_pos.ne'
    have hcomb : HasDerivAt (fun x : ℝ => x / 2 - x⁻¹ / 2 - Real.log x) (1 / 2 - -(1 / (2 * s ^ 2)) - 1 / s) s :=
      (h1.sub h2).sub h3
    simpa only [g, sub_neg_eq_add] using hcomb
  have hmono : MonotoneOn g (Set.Icc 1 t) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc 1 t) hcont ?_ ?_
    · intro s hs; rw [interior_Icc] at hs; exact (hderiv s hs).differentiableAt.differentiableWithinAt
    · intro s hs; rw [interior_Icc] at hs
      have hs_pos : 0 < s := lt_trans zero_lt_one hs.1
      rw [(hderiv s hs).deriv, show 1 / 2 + 1 / (2 * s ^ 2) - 1 / s = (s - 1) ^ 2 / (2 * s ^ 2) by
        field_simp [hs_pos.ne']; ring]
      positivity
  have hle : g 1 ≤ g t := hmono ⟨le_rfl, ht1⟩ ⟨ht1, le_rfl⟩ ht1
  have ht_pos : 0 < t := lt_of_lt_of_le zero_lt_one ht1
  have hg1 : g 1 = 0 := by norm_num [g]
  have hgt : g t = t - 1 - Real.log t - (t - 1) ^ 2 / (2 * t) := by
    dsimp only [g]; field_simp [ht_pos.ne']; ring
  linarith

/-- **Dimension-Free Elementary Pinsker Inequality (`tvDist_sq_le_klDiv`):**
For ANY two probability distributions `p, m` on a finite space `A` with `supp(p) ⊆ supp(m)`,
`(tvDist p m) ^ 2 ≤ klDiv p m` (dimension-independent, zero `|A|` factor!). -/
theorem tvDist_sq_le_klDiv {A : Type*} [Fintype A] {p m : A → ℝ}
    (hp : IsProbDist p) (hm : IsProbDist m) (hsupp : ∀ a : A, 0 < p a → 0 < m a) :
    (tvDist p m) ^ 2 ≤ klDiv p m := by
  let φ : A → ℝ := fun a => p a * Real.log (p a / m a) + m a - p a
  have hpt : ∀ a : A, 0 ≤ φ a ∧ (p a - m a) ^ 2 ≤ 2 * max (p a) (m a) * φ a := by
    intro a
    rcases eq_or_lt_of_le (hp.1 a) with h0 | hp_pos
    · rw [show φ a = m a by simp [φ, ← h0], show max (p a) (m a) = m a by rw [← h0, max_eq_right (hm.1 a)], ← h0]
      exact ⟨hm.1 a, by nlinarith [hm.1 a]⟩
    · have hm_pos : 0 < m a := hsupp a hp_pos
      let t : ℝ := m a / p a
      have hφ_eq : φ a = p a * (t - 1 - Real.log t) := by
        dsimp only [φ, t]
        rw [Real.log_div hp_pos.ne' hm_pos.ne', Real.log_div hm_pos.ne' hp_pos.ne']
        field_simp [hp_pos.ne']; ring
      rcases le_total (m a) (p a) with hmp | hpm
      · have hineq := sub_one_sub_log_ge_sq_div_two_of_le_one (div_pos hm_pos hp_pos) ((div_le_one hp_pos).mpr hmp)
        rw [max_eq_left hmp, hφ_eq]
        refine ⟨mul_nonneg hp_pos.le (le_trans (by positivity) hineq), ?_⟩
        have hmul := mul_le_mul_of_nonneg_left hineq (by positivity : 0 ≤ 2 * p a ^ 2)
        have hlhs : 2 * p a ^ 2 * ((t - 1) ^ 2 / 2) = (p a - m a) ^ 2 := by
          dsimp only [t]; field_simp [hp_pos.ne']; ring
        linarith
      · have hineq := sub_one_sub_log_ge_sq_div_two_mul_of_one_le ((one_le_div hp_pos).mpr hpm)
        rw [max_eq_right hpm, hφ_eq]
        refine ⟨mul_nonneg hp_pos.le (le_trans (by positivity) hineq), ?_⟩
        have hmul := mul_le_mul_of_nonneg_left hineq (by positivity : 0 ≤ 2 * m a * p a)
        have hlhs : 2 * m a * p a * ((t - 1) ^ 2 / (2 * t)) = (p a - m a) ^ 2 := by
          dsimp only [t]; field_simp [hp_pos.ne', hm_pos.ne']; ring
        linarith
  have hsum_φ : ∑ a : A, φ a = klDiv p m := by
    unfold klDiv; dsimp only [φ]; rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, hm.2, hp.2]; ring
  have hkl0 : 0 ≤ klDiv p m := hsum_φ ▸ Finset.sum_nonneg fun a _ => (hpt a).1
  have hsum_abs : ∑ a : A, |p a - m a| ≤
      ∑ a : A, Real.sqrt (2 * max (p a) (m a)) * Real.sqrt (φ a) :=
    Finset.sum_le_sum fun a _ => by
      have hmax0 : 0 ≤ max (p a) (m a) := le_trans (hp.1 a) (le_max_left _ _)
      rw [← Real.sqrt_mul (by positivity)]
      exact (Real.le_sqrt (abs_nonneg _) (mul_nonneg (by positivity) (hpt a).1)).mpr
        (by rw [sq_abs]; exact (hpt a).2)
  have hsq1 : ∑ a : A, (Real.sqrt (2 * max (p a) (m a))) ^ 2 ≤ 4 := by
    calc ∑ a : A, (Real.sqrt (2 * max (p a) (m a))) ^ 2
        = ∑ a : A, 2 * max (p a) (m a) :=
          Finset.sum_congr rfl fun a _ => Real.sq_sqrt (by have := le_trans (hp.1 a) (le_max_left _ (m a)); positivity)
      _ ≤ ∑ a : A, 2 * (p a + m a) :=
          Finset.sum_le_sum fun a _ => by
            have : max (p a) (m a) ≤ p a + m a := max_le (by linarith [hm.1 a]) (by linarith [hp.1 a])
            linarith
      _ = 2 * ((∑ a : A, p a) + ∑ a : A, m a) := by rw [← Finset.mul_sum, Finset.sum_add_distrib]
      _ = 4 := by rw [hp.2, hm.2]; norm_num
  have hsq2 : ∑ a : A, (Real.sqrt (φ a)) ^ 2 = klDiv p m :=
    hsum_φ ▸ Finset.sum_congr rfl fun a _ => Real.sq_sqrt (hpt a).1
  have hsq_sum : (∑ a : A, |p a - m a|) ^ 2 ≤ 4 * klDiv p m :=
    calc (∑ a : A, |p a - m a|) ^ 2
        ≤ (∑ a : A, Real.sqrt (2 * max (p a) (m a)) * Real.sqrt (φ a)) ^ 2 :=
          pow_le_pow_left₀ (Finset.sum_nonneg fun _ _ => abs_nonneg _) hsum_abs 2
      _ ≤ (∑ a : A, (Real.sqrt (2 * max (p a) (m a))) ^ 2) * ∑ a : A, (Real.sqrt (φ a)) ^ 2 :=
          Finset.sum_mul_sq_le_sq_mul_sq _ _ _
      _ = (∑ a : A, (Real.sqrt (2 * max (p a) (m a))) ^ 2) * klDiv p m := by rw [hsq2]
      _ ≤ 4 * klDiv p m := mul_le_mul_of_nonneg_right hsq1 hkl0
  have htv_eq : ∑ a : A, |p a - m a| = 2 * tvDist p m := by unfold tvDist; ring
  rw [htv_eq] at hsq_sum; nlinarith

/-- Strict positivity / identity of KL divergence: `klDiv p m = 0 ↔ p = m`. -/
theorem klDiv_eq_zero_iff {A : Type*} [Fintype A] {p m : A → ℝ}
    (hp : IsProbDist p) (hm : IsProbDist m) (hsupp : ∀ a : A, 0 < p a → 0 < m a) :
    klDiv p m = 0 ↔ p = m := by
  constructor
  · intro hzero
    have hpin := tvDist_sq_le_klDiv hp hm hsupp
    rw [hzero] at hpin
    have hsum0 : ∑ a : A, |p a - m a| = 0 := by
      have htv0 : tvDist p m = 0 := by nlinarith [tvDist_nonneg p m]
      unfold tvDist at htv0; linarith
    funext a
    exact sub_eq_zero.mp (abs_eq_zero.mp
      ((Finset.sum_eq_zero_iff_of_nonneg fun a' _ => abs_nonneg _).mp hsum0 a (Finset.mem_univ a)))
  · rintro rfl
    exact Finset.sum_eq_zero fun a _ => by
      by_cases h0 : p a = 0 <;> simp [h0]

end CoTThreeScaleZeroEmergence

end AtlasWhitebox.Emergence.MultiscaleCausalEmergenceOfCoT
