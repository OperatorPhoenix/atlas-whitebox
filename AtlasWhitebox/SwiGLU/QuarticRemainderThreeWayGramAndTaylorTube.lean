import Mathlib
import VerificationKernel.Kernel.Decisions.NormalizedRead
import AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning
import AtlasWhitebox.SwiGLU.SpectralProductSwiGLUPruningWarranty
import AtlasWhitebox.SwiGLU.CoupledHadamardGramAndJacobianBounds
import AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability.OvercompleteKhatriRaoRecovery

/-!
# Sharp Quartic `silu` Split, 3-Way Coupled `Wd`-Hadamard-Gram & `O11 → P3` Taylor Tube Bridge

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) advancing both data-free `SwiGLU` pruning bounds and upstream multi-layer
prompt-ball reachability (`O11` into `P3` `NormalizedReadBall`):

1. **Sharp Global Quartic `silu` Remainder (`WV8_1`):**
   - `siluQuarticRem z := siluReal z - z / 2 - z ^ 2 / 4` is identically even on `ℝ` and satisfies
     the sharp global Maclaurin + quadratic envelope
     `-(min (z ^ 2 / 4) (z ^ 4 / 48)) ≤ siluReal z - z / 2 - z ^ 2 / 4 ≤ 0` for **all** `z ∈ ℝ`
     (`siluReal_quartic_remainder_global_bounds`), proved via global monotonicity of two odd
     hyperbolic auxiliaries whose derivatives are globally non-negative on `ℝ`.
2. **SVD-Free 3-Way Coupled `Wd (Gg ∘ Gg ∘ Gu) Wdᵀ` Cubic Ball Warranty (`WV8_2`):**
   - `swiglu_cubic_three_way_coupled_gram_sq_bound`: pulls the leading odd-in-`x` cubic `SwiGLU`
     tensor `(1/4) Wd ((Wg x) ⊙ (Wg x) ⊙ (Wu x))` through `Wd` signed cancellation inside the
     `m × m` PSD matrix `Wd (Gg ∘ Gg ∘ Gu) Wdᵀ` without ever allocating `n³`!
3. **Second-Order Local Taylor Tube Bridge into `P3` `NormalizedReadBall` (`WV8_3` — Discharging `O11`):**
   - `second_order_taylor_two_step_composition` & `local_taylor_tube_normalized_read_strict_certificate`:
     propagates an upstream Euclidean prompt ball `‖h - h₀‖ ≤ r₀` through local center-Jacobian +
     coupled-Hessian bounds `L₁ r + ½ H₂ r²` directly into `VerificationKernel.Mechanics.Recovered.NormalizedReadBall.strict_threshold_iff`!
-/

set_option autoImplicit false

namespace AtlasWhitebox.SwiGLU.QuarticRemainderThreeWayGramAndTaylorTube

open scoped BigOperators Matrix
open Finset Matrix
open VerificationKernel.Mechanics.Recovered.NormalizedReadSlice
open VerificationKernel.Mechanics.Recovered.NormalizedReadBall
open AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning
open AtlasWhitebox.SwiGLU.SpectralProductSwiGLUPruningWarranty
open AtlasWhitebox.SwiGLU.CoupledHadamardGramAndJacobianBounds
open AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability

/-! ## Section 1: Sharp Global Quartic `silu` Split (`WV8_1`) -/

section SharpQuarticSiluSplit

/-- Quartic `silu` remainder `silu(z) - z / 2 - z² / 4 = (z / 2) tanh(z / 2) - z² / 4`. -/
noncomputable def siluQuarticRem (z : ℝ) : ℝ :=
  siluReal z - z / 2 - z ^ 2 / 4

theorem siluReal_eq_half_add_quarter_sq_add_rem (z : ℝ) :
    siluReal z = (1 / 2 : ℝ) * z + (1 / 4 : ℝ) * z ^ 2 + siluQuarticRem z := by
  unfold siluQuarticRem
  ring

/-- `siluQuarticRem` is identically even (`siluQuarticRem (-z) = siluQuarticRem z`) on `ℝ`! -/
theorem siluQuarticRem_even (z : ℝ) :
    siluQuarticRem (-z) = siluQuarticRem z := by
  unfold siluQuarticRem siluReal
  have h1 : 0 < 1 + Real.exp (-z) := by linarith [Real.exp_pos (-z)]
  have h2 : 0 < 1 + Real.exp z := by linarith [Real.exp_pos z]
  have hexp_mul : Real.exp z * Real.exp (-z) = 1 := by
    rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  simp only [neg_neg, even_two.neg_pow]
  field_simp [h1.ne', h2.ne']
  linear_combination 8 * z * hexp_mul

/-- Auxiliary hyperbolic step 1: `e^t - e^{-t} ≤ t (e^t + e^{-t})` for all `t ≥ 0`. -/
private theorem sinh_two_le_mul_cosh_two (t : ℝ) (ht : 0 ≤ t) :
    Real.exp t - Real.exp (-t) ≤ t * (Real.exp t + Real.exp (-t)) := by
  let φ₁ : ℝ → ℝ := fun x => x * (Real.exp x + Real.exp (-x)) - (Real.exp x - Real.exp (-x))
  have hderiv : ∀ x : ℝ, HasDerivAt φ₁ (x * (Real.exp x - Real.exp (-x))) x := by
    intro x
    have hexp : HasDerivAt Real.exp (Real.exp x) x := Real.hasDerivAt_exp x
    have hneg : HasDerivAt (fun y : ℝ => Real.exp (-y)) (Real.exp (-x) * (-1)) x :=
      (hasDerivAt_neg x).exp
    have hsum : HasDerivAt (fun y : ℝ => Real.exp y + Real.exp (-y))
        (Real.exp x + Real.exp (-x) * (-1)) x := hexp.add hneg
    have hsub : HasDerivAt (fun y : ℝ => Real.exp y - Real.exp (-y))
        (Real.exp x - Real.exp (-x) * (-1)) x := hexp.sub hneg
    have hprod : HasDerivAt (fun y : ℝ => y * (Real.exp y + Real.exp (-y)))
        (1 * (Real.exp x + Real.exp (-x)) + x * (Real.exp x + Real.exp (-x) * (-1))) x :=
      (hasDerivAt_id' x).mul hsum
    have hfull := hprod.sub hsub
    have heq_d :
        (1 * (Real.exp x + Real.exp (-x)) + x * (Real.exp x + Real.exp (-x) * (-1))) -
          (Real.exp x - Real.exp (-x) * (-1)) = x * (Real.exp x - Real.exp (-x)) := by
      ring
    rwa [heq_d] at hfull
  have hdiff : Differentiable ℝ φ₁ := fun x => (hderiv x).differentiableAt
  have hnonneg : ∀ x : ℝ, 0 ≤ deriv φ₁ x := by
    intro x
    rw [(hderiv x).deriv]
    rcases le_total 0 x with hx | hx
    · have hle : Real.exp (-x) ≤ Real.exp x := Real.exp_le_exp.mpr (by linarith)
      exact mul_nonneg hx (by linarith)
    · have hle : Real.exp x ≤ Real.exp (-x) := Real.exp_le_exp.mpr (by linarith)
      exact mul_nonneg_of_nonpos_of_nonpos hx (by linarith)
  have hmono : Monotone φ₁ := monotone_of_deriv_nonneg hdiff hnonneg
  have h0 : φ₁ 0 ≤ φ₁ t := hmono ht
  dsimp [φ₁] at h0
  simp only [zero_mul, neg_zero, sub_self] at h0
  linarith

/-- Auxiliary hyperbolic step 2: `t - (e^t - e^{-t})/(e^t + e^{-t}) ≤ t³ / 3` for all `t ≥ 0`. -/
private theorem tanh_cubic_lower_bound (t : ℝ) (ht : 0 ≤ t) :
    t - (Real.exp t - Real.exp (-t)) / (Real.exp t + Real.exp (-t)) ≤ t ^ 3 / 3 := by
  let φ₂ : ℝ → ℝ := fun x =>
    x ^ 3 / 3 - x + (Real.exp x - Real.exp (-x)) / (Real.exp x + Real.exp (-x))
  have hderiv : ∀ x : ℝ, HasDerivAt φ₂
      (x ^ 2 - ((Real.exp x - Real.exp (-x)) / (Real.exp x + Real.exp (-x))) ^ 2) x := by
    intro x
    have hden_pos : 0 < Real.exp x + Real.exp (-x) :=
      add_pos (Real.exp_pos x) (Real.exp_pos (-x))
    have hexp : HasDerivAt Real.exp (Real.exp x) x := Real.hasDerivAt_exp x
    have hneg : HasDerivAt (fun y : ℝ => Real.exp (-y)) (Real.exp (-x) * (-1)) x :=
      (hasDerivAt_neg x).exp
    have hsum : HasDerivAt (fun y : ℝ => Real.exp y + Real.exp (-y))
        (Real.exp x + Real.exp (-x) * (-1)) x := hexp.add hneg
    have hsub : HasDerivAt (fun y : ℝ => Real.exp y - Real.exp (-y))
        (Real.exp x - Real.exp (-x) * (-1)) x := hexp.sub hneg
    have hquot : HasDerivAt (fun y : ℝ => (Real.exp y - Real.exp (-y)) / (Real.exp y + Real.exp (-y)))
        (((Real.exp x - Real.exp (-x) * (-1)) * (Real.exp x + Real.exp (-x)) -
          (Real.exp x - Real.exp (-x)) * (Real.exp x + Real.exp (-x) * (-1))) /
            (Real.exp x + Real.exp (-x)) ^ 2) x := hsub.div hsum hden_pos.ne'
    have hpow0 := (hasDerivAt_pow 3 x).div_const (3 : ℝ)
    have hpow_eq : ((3 : ℕ) : ℝ) * x ^ (3 - 1) / 3 = x ^ 2 := by
      norm_num
    rw [hpow_eq] at hpow0
    have hfull := (hpow0.sub (hasDerivAt_id' x)).add hquot
    have heq_d :
        (x ^ 2 - 1) +
          ((Real.exp x - Real.exp (-x) * (-1)) * (Real.exp x + Real.exp (-x)) -
            (Real.exp x - Real.exp (-x)) * (Real.exp x + Real.exp (-x) * (-1))) /
            (Real.exp x + Real.exp (-x)) ^ 2 =
        x ^ 2 - ((Real.exp x - Real.exp (-x)) / (Real.exp x + Real.exp (-x))) ^ 2 := by
      field_simp [hden_pos.ne']
      ring
    rwa [heq_d] at hfull
  have hdiff : Differentiable ℝ φ₂ := fun x => (hderiv x).differentiableAt
  have hnonneg : ∀ x : ℝ, 0 ≤ deriv φ₂ x := by
    intro x
    rw [(hderiv x).deriv]
    have hden_pos : 0 < Real.exp (|x|) + Real.exp (-|x|) :=
      add_pos (Real.exp_pos (|x|)) (Real.exp_pos (-|x|))
    have hstep1 := sinh_two_le_mul_cosh_two (|x|) (abs_nonneg x)
    have hnum_nn : 0 ≤ Real.exp (|x|) - Real.exp (-|x|) := by
      have hle : Real.exp (-|x|) ≤ Real.exp (|x|) :=
        Real.exp_le_exp.mpr (by linarith [abs_nonneg x])
      linarith
    have hdiv_le : (Real.exp (|x|) - Real.exp (-|x|)) / (Real.exp (|x|) + Real.exp (-|x|)) ≤ |x| :=
      (div_le_iff₀ hden_pos).mpr hstep1
    have hdiv_nn : 0 ≤ (Real.exp (|x|) - Real.exp (-|x|)) / (Real.exp (|x|) + Real.exp (-|x|)) :=
      div_nonneg hnum_nn hden_pos.le
    have hsq_abs : ((Real.exp (|x|) - Real.exp (-|x|)) / (Real.exp (|x|) + Real.exp (-|x|))) ^ 2 ≤ x ^ 2 := by
      have h := pow_le_pow_left₀ hdiv_nn hdiv_le 2
      rwa [sq_abs] at h
    have hsq_eq :
        ((Real.exp x - Real.exp (-x)) / (Real.exp x + Real.exp (-x))) ^ 2 =
          ((Real.exp (|x|) - Real.exp (-|x|)) / (Real.exp (|x|) + Real.exp (-|x|))) ^ 2 := by
      rcases le_total 0 x with hx | hx
      · rw [abs_of_nonneg hx]
      · rw [abs_of_nonpos hx, neg_neg]
        ring
    linarith
  have hmono : Monotone φ₂ := monotone_of_deriv_nonneg hdiff hnonneg
  have h0 : φ₂ 0 ≤ φ₂ t := hmono ht
  dsimp [φ₂] at h0
  norm_num at h0
  linarith

/-- **Sharp Global Quartic `silu` Remainder Bounds (`WV8_1`):**
for **ALL** `z ∈ ℝ`, `-(min (z² / 4) (z⁴ / 48)) ≤ siluReal z - z / 2 - z² / 4 ≤ 0`! -/
theorem siluReal_quartic_remainder_global_bounds (z : ℝ) :
    -(min (z ^ 2 / 4) (z ^ 4 / 48)) ≤ siluReal z - z / 2 - z ^ 2 / 4 ∧
      siluReal z - z / 2 - z ^ 2 / 4 ≤ 0 := by
  suffices hpos : ∀ u : ℝ, 0 ≤ u →
      -(min (u ^ 2 / 4) (u ^ 4 / 48)) ≤ siluQuarticRem u ∧ siluQuarticRem u ≤ 0 by
    rcases le_total 0 z with hz | hz
    · exact hpos z hz
    · have h := hpos (-z) (by linarith)
      rw [siluQuarticRem_even] at h
      have h2 : (-z) ^ 2 = z ^ 2 := by ring
      have h4 : (-z) ^ 4 = z ^ 4 := by ring
      rw [h2, h4] at h
      exact h
  intro u hu
  let t : ℝ := u / 2
  have ht : 0 ≤ t := by dsimp [t]; linarith
  have hden_t : 0 < Real.exp t + Real.exp (-t) := add_pos (Real.exp_pos t) (Real.exp_pos (-t))
  have h1_eu : 1 + Real.exp (-u) = Real.exp (-t) * (Real.exp t + Real.exp (-t)) := by
    rw [mul_add, ← Real.exp_add, ← Real.exp_add]
    have ht1 : -t + t = 0 := by ring
    have ht2 : -t + -t = -u := by dsimp [t]; ring
    rw [ht1, ht2, Real.exp_zero]
  have hsilu_tanh :
      siluReal u - u / 2 = t * ((Real.exp t - Real.exp (-t)) / (Real.exp t + Real.exp (-t))) := by
    unfold siluReal
    rw [h1_eu]
    have het_pos : 0 < Real.exp (-t) := Real.exp_pos (-t)
    have h_inv : Real.exp t * Real.exp (-t) = 1 := by
      rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
    field_simp [hden_t.ne', het_pos.ne']
    dsimp [t] at h_inv ⊢
    linear_combination -2 * u * h_inv
  have hrem_eq :
      siluQuarticRem u =
        t * (((Real.exp t - Real.exp (-t)) / (Real.exp t + Real.exp (-t))) - t) := by
    unfold siluQuarticRem
    rw [hsilu_tanh]
    dsimp [t]
    ring
  have hstep1 := sinh_two_le_mul_cosh_two t ht
  have htanh_le_t : (Real.exp t - Real.exp (-t)) / (Real.exp t + Real.exp (-t)) ≤ t :=
    (div_le_iff₀ hden_t).mpr hstep1
  have hupper : siluQuarticRem u ≤ 0 := by
    rw [hrem_eq]
    exact mul_nonpos_of_nonneg_of_nonpos ht (by linarith)
  have htanh_nn : 0 ≤ (Real.exp t - Real.exp (-t)) / (Real.exp t + Real.exp (-t)) := by
    refine div_nonneg ?_ hden_t.le
    have hle : Real.exp (-t) ≤ Real.exp t := Real.exp_le_exp.mpr (by linarith)
    linarith
  have hlow_quad : -(u ^ 2 / 4) ≤ siluQuarticRem u := by
    rw [hrem_eq]
    have hprod_nn : 0 ≤ t * ((Real.exp t - Real.exp (-t)) / (Real.exp t + Real.exp (-t))) :=
      mul_nonneg ht htanh_nn
    have htsq : t * t = u ^ 2 / 4 := by dsimp [t]; ring
    linarith
  have hstep2 := tanh_cubic_lower_bound t ht
  have hlow_quart : -(u ^ 4 / 48) ≤ siluQuarticRem u := by
    rw [hrem_eq]
    have hmul := mul_le_mul_of_nonneg_left hstep2 ht
    have ht4 : t * (t ^ 3 / 3) = u ^ 4 / 48 := by dsimp [t]; ring
    linarith
  refine ⟨?_, hupper⟩
  rcases le_total (u ^ 2 / 4) (u ^ 4 / 48) with hle | hle
  · rw [min_eq_left hle]; exact hlow_quad
  · rw [min_eq_right hle]; exact hlow_quart

end SharpQuarticSiluSplit

/-! ## Section 2: SVD-Free 3-Way Coupled `Wd (Gg ∘ Gg ∘ Gu) Wdᵀ` Cubic Warranty (`WV8_2`) -/

section ThreeWayCoupledHadamardGram

/-- **3-Way Coupled `Wd`-Hadamard-Gram Cubic Bound (`WV8_2`):**
pulls the cubic `SwiGLU` term `(1/4) Wd ((Wg x) ⊙ (Wg x) ⊙ (Wu x))` directly through the `m × m`
coupled PSD matrix `Wd * (Gg ∘ Gg ∘ Gu) * Wdᵀ` without allocating `n³`! -/
theorem swiglu_cubic_three_way_coupled_gram_sq_bound {p n m : ℕ}
    (Wg Wu : Matrix (Fin p) (Fin n) ℝ) (Wd : Matrix (Fin m) (Fin p) ℝ)
    (lam_cubic R : ℝ) (hlc : 0 ≤ lam_cubic) (_hR : 0 ≤ R)
    (hcubic_gram : ∀ z : Fin m → ℝ,
      (∑ k : Fin m, ∑ l : Fin m,
        z k * (∑ i : Fin p, ∑ j : Fin p,
          Wd k i * (((Wg * Wg.transpose) i j) ^ 2 * (Wu * Wu.transpose) i j) * Wd l j) * z l) ≤
        lam_cubic * (∑ k : Fin m, (z k) ^ 2))
    (x : Fin n → ℝ) (hx : vecL2 x ≤ R) :
    vecL2 (fun k => (1 / 4 : ℝ) * ∑ i : Fin p,
      Wd k i * ((∑ a : Fin n, Wg i a * x a) ^ 2 * (∑ b : Fin n, Wu i b * x b))) ^ 2 ≤
      (1 / 16 : ℝ) * lam_cubic * R ^ 6 := by
  have hx_sq : (∑ a : Fin n, (x a) ^ 2) ≤ R ^ 2 := by
    unfold vecL2 at hx
    have h := pow_le_pow_left₀ (Real.sqrt_nonneg _) hx 2
    rwa [Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)] at h
  let K₂ : Matrix (Fin n × Fin n) (Fin p) ℝ := khatriRao Wg.transpose Wg.transpose
  let K₃ : Matrix ((Fin n × Fin n) × Fin n) (Fin p) ℝ := khatriRao K₂ Wu.transpose
  let M : Matrix ((Fin n × Fin n) × Fin n) (Fin m) ℝ := K₃ * Wd.transpose
  have hK2tK2 : K₂.transpose * K₂ =
      Matrix.of (fun i j => ((Wg * Wg.transpose) i j) ^ 2) := by
    ext i j
    have hkr := khatriRao_gram_eq_hadamard Wg.transpose Wg.transpose i j
    simp only [Matrix.transpose_transpose, Matrix.of_apply] at hkr ⊢
    rw [hkr, sq]
  have hK3tK3 : K₃.transpose * K₃ =
      Matrix.of (fun i j => ((Wg * Wg.transpose) i j) ^ 2 * (Wu * Wu.transpose) i j) := by
    ext i j
    have hkr := khatriRao_gram_eq_hadamard K₂ Wu.transpose i j
    rw [hK2tK2] at hkr
    simp only [Matrix.transpose_transpose, Matrix.of_apply] at hkr ⊢
    exact hkr
  have hMtM_entry : ∀ k l : Fin m,
      (M.transpose * M) k l =
        ∑ i : Fin p, ∑ j : Fin p,
          Wd k i * (((Wg * Wg.transpose) i j) ^ 2 * (Wu * Wu.transpose) i j) * Wd l j := by
    intro k l
    have hMtM : M.transpose * M = Wd * (K₃.transpose * K₃) * Wd.transpose := by
      dsimp [M]
      rw [Matrix.transpose_mul, Matrix.transpose_transpose, ← Matrix.mul_assoc, Matrix.mul_assoc Wd]
    rw [hMtM, Matrix.mul_apply]
    have hexp :
        (∑ j : Fin p, (Wd * (K₃.transpose * K₃)) k j * Wd.transpose j l) =
          ∑ j : Fin p, ∑ i : Fin p,
            Wd k i * (((Wg * Wg.transpose) i j) ^ 2 * (Wu * Wu.transpose) i j) * Wd l j := by
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [Matrix.mul_apply, hK3tK3, Matrix.transpose_apply, Finset.sum_mul]
      refine Finset.sum_congr rfl fun i _ => ?_
      simp only [Matrix.of_apply]
    rw [hexp, Finset.sum_comm]
  have hM_gram : ∀ z : Fin m → ℝ,
      (∑ k : Fin m, ∑ l : Fin m, z k * (M.transpose * M) k l * z l) ≤
        lam_cubic * (∑ k : Fin m, (z k) ^ 2) := by
    intro z
    have heq :
        (∑ k : Fin m, ∑ l : Fin m, z k * (M.transpose * M) k l * z l) =
          ∑ k : Fin m, ∑ l : Fin m,
            z k * (∑ i : Fin p, ∑ j : Fin p,
              Wd k i * (((Wg * Wg.transpose) i j) ^ 2 * (Wu * Wu.transpose) i j) * Wd l j) * z l := by
      refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun l _ => ?_
      rw [hMtM_entry k l]
    rw [heq]
    exact hcubic_gram z
  let u_xxx : (Fin n × Fin n) × Fin n → ℝ := fun abc => (x abc.1.1 * x abc.1.2) * x abc.2
  have hdual := transpose_op_norm_sq_le_of_gram_le M lam_cubic hlc hM_gram u_xxx
  have hM_dot : ∀ k : Fin m,
      (∑ abc : (Fin n × Fin n) × Fin n, M abc k * u_xxx abc) =
        ∑ i : Fin p, Wd k i * ((∑ a : Fin n, Wg i a * x a) ^ 2 * (∑ b : Fin n, Wu i b * x b)) := by
    intro k
    have hK3_dot : ∀ i : Fin p,
        (∑ abc : (Fin n × Fin n) × Fin n, K₃ abc i * u_xxx abc) =
          (∑ a : Fin n, Wg i a * x a) ^ 2 * (∑ b : Fin n, Wu i b * x b) := by
      intro i
      dsimp [K₃, K₂, u_xxx, khatriRao]
      rw [Fintype.sum_prod_type]
      have hinner : ∀ ab : Fin n × Fin n,
          (∑ b : Fin n, (Wg i ab.1 * Wg i ab.2 * Wu i b) * (x ab.1 * x ab.2 * x b)) =
            (Wg i ab.1 * x ab.1) * (Wg i ab.2 * x ab.2) * (∑ b : Fin n, Wu i b * x b) := by
        intro ab
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun b _ => by ring
      simp_rw [hinner, ← Finset.sum_mul]
      congr 1
      rw [Fintype.sum_prod_type, sq, Finset.sum_mul]
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [Finset.mul_sum]
    calc (∑ abc : (Fin n × Fin n) × Fin n, M abc k * u_xxx abc)
        = ∑ abc : (Fin n × Fin n) × Fin n, (∑ i : Fin p, K₃ abc i * Wd k i) * u_xxx abc := by
            refine Finset.sum_congr rfl fun abc _ => ?_
            simp [M, Matrix.mul_apply]
      _ = ∑ abc : (Fin n × Fin n) × Fin n, ∑ i : Fin p, Wd k i * (K₃ abc i * u_xxx abc) := by
            refine Finset.sum_congr rfl fun abc _ => ?_
            rw [Finset.sum_mul]
            refine Finset.sum_congr rfl fun i _ => by ring
      _ = ∑ i : Fin p, ∑ abc : (Fin n × Fin n) × Fin n, Wd k i * (K₃ abc i * u_xxx abc) := Finset.sum_comm
      _ = ∑ i : Fin p, Wd k i * ((∑ a : Fin n, Wg i a * x a) ^ 2 * (∑ b : Fin n, Wu i b * x b)) := by
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [← Finset.mul_sum, hK3_dot i]
  have huxxx_norm : (∑ abc : (Fin n × Fin n) × Fin n, (u_xxx abc) ^ 2) ≤ R ^ 6 := by
    dsimp [u_xxx]
    rw [Fintype.sum_prod_type]
    have hprod_b : ∀ ab : Fin n × Fin n,
        (∑ b : Fin n, (x ab.1 * x ab.2 * x b) ^ 2) =
          (x ab.1 * x ab.2) ^ 2 * (∑ b : Fin n, (x b) ^ 2) := by
      intro ab
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun b _ => by ring
    simp_rw [hprod_b, ← Finset.sum_mul, Fintype.sum_prod_type, kron_self_norm_sq x]
    have hcube : ((∑ a : Fin n, (x a) ^ 2) ^ 2) * (∑ b : Fin n, (x b) ^ 2) =
        (∑ a : Fin n, (x a) ^ 2) ^ 3 := by ring
    rw [hcube]
    calc (∑ a : Fin n, (x a) ^ 2) ^ 3
        ≤ (R ^ 2) ^ 3 := pow_le_pow_left₀ (Finset.sum_nonneg fun _ _ => sq_nonneg _) hx_sq 3
      _ = R ^ 6 := by ring
  unfold vecL2
  rw [Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)]
  have hlhs_eq :
      (∑ k : Fin m, ((1 / 4 : ℝ) * ∑ i : Fin p,
        Wd k i * ((∑ a : Fin n, Wg i a * x a) ^ 2 * (∑ b : Fin n, Wu i b * x b))) ^ 2) =
      (1 / 16 : ℝ) * (∑ k : Fin m, (∑ abc : (Fin n × Fin n) × Fin n, M abc k * u_xxx abc) ^ 2) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [hM_dot k]
    ring
  rw [hlhs_eq]
  calc (1 / 16 : ℝ) * (∑ k : Fin m, (∑ abc : (Fin n × Fin n) × Fin n, M abc k * u_xxx abc) ^ 2)
      ≤ (1 / 16 : ℝ) * (lam_cubic * (∑ abc : (Fin n × Fin n) × Fin n, (u_xxx abc) ^ 2)) :=
        mul_le_mul_of_nonneg_left hdual (by norm_num)
    _ ≤ (1 / 16 : ℝ) * (lam_cubic * R ^ 6) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left huxxx_norm hlc) (by norm_num)
    _ = (1 / 16 : ℝ) * lam_cubic * R ^ 6 := by ring

end ThreeWayCoupledHadamardGram

/-! ## Section 3: Second-Order Taylor Tube Bridge into `P3` `NormalizedReadBall` (`WV8_3`) -/

section TaylorTubeNormalizedReadBridge

/-- **Two-Stage Second-Order Local Taylor Tube Composition:**
propagating `‖h - h₀‖ ≤ r₀` through two local center-Jacobian + Hessian-remainder stages
maps `B(h₀, r₀)` into `B(F₂(F₁(h₀)), r₂)` where `r₁ = L₁ r₀ + ½ H₁ r₀²` and `r₂ = L₂ r₁ + ½ H₂ r₁²`. -/
theorem second_order_taylor_two_step_composition
    {E : Type*} [NormedAddCommGroup E]
    (F₁ F₂ : E → E) (h₀ h₁ h₂ : E)
    (r₀ L₁ H₁ L₂ H₂ : ℝ)
    (_hr₀ : 0 ≤ r₀) (hL₁ : 0 ≤ L₁) (hH₁ : 0 ≤ H₁) (hL₂ : 0 ≤ L₂) (hH₂ : 0 ≤ H₂)
    (ht₁ : ∀ h : E, ‖h - h₀‖ ≤ r₀ → ‖F₁ h - h₁‖ ≤ L₁ * ‖h - h₀‖ + (1 / 2 : ℝ) * H₁ * ‖h - h₀‖ ^ 2)
    (ht₂ : ∀ z : E, ‖z - h₁‖ ≤ L₁ * r₀ + (1 / 2 : ℝ) * H₁ * r₀ ^ 2 →
      ‖F₂ z - h₂‖ ≤ L₂ * ‖z - h₁‖ + (1 / 2 : ℝ) * H₂ * ‖z - h₁‖ ^ 2) :
    let r₁ := L₁ * r₀ + (1 / 2 : ℝ) * H₁ * r₀ ^ 2
    let r₂ := L₂ * r₁ + (1 / 2 : ℝ) * H₂ * r₁ ^ 2
    ∀ h : E, ‖h - h₀‖ ≤ r₀ → ‖F₂ (F₁ h) - h₂‖ ≤ r₂ := by
  intro r₁ r₂ h hh
  have hd_nn : 0 ≤ ‖h - h₀‖ := norm_nonneg _
  have hd_sq : ‖h - h₀‖ ^ 2 ≤ r₀ ^ 2 := pow_le_pow_left₀ hd_nn hh 2
  have hr₁_bound : ‖F₁ h - h₁‖ ≤ r₁ := by
    calc ‖F₁ h - h₁‖
        ≤ L₁ * ‖h - h₀‖ + (1 / 2 : ℝ) * H₁ * ‖h - h₀‖ ^ 2 := ht₁ h hh
      _ ≤ L₁ * r₀ + (1 / 2 : ℝ) * H₁ * r₀ ^ 2 := by
          refine add_le_add (mul_le_mul_of_nonneg_left hh hL₁) ?_
          exact mul_le_mul_of_nonneg_left hd_sq (by positivity)
  have hd1_nn : 0 ≤ ‖F₁ h - h₁‖ := norm_nonneg _
  have hd1_sq : ‖F₁ h - h₁‖ ^ 2 ≤ r₁ ^ 2 := pow_le_pow_left₀ hd1_nn hr₁_bound 2
  calc ‖F₂ (F₁ h) - h₂‖
      ≤ L₂ * ‖F₁ h - h₁‖ + (1 / 2 : ℝ) * H₂ * ‖F₁ h - h₁‖ ^ 2 := ht₂ (F₁ h) hr₁_bound
    _ ≤ L₂ * r₁ + (1 / 2 : ℝ) * H₂ * r₁ ^ 2 := by
        refine add_le_add (mul_le_mul_of_nonneg_left hr₁_bound hL₂) ?_
        exact mul_le_mul_of_nonneg_left hd1_sq (by positivity)

/-- **Local Taylor Tube into `P3` `NormalizedReadBall.strict_threshold_iff` (`WV8_3` — `O11` Bridge):**
composes upstream second-order center-Jacobian + Hessian tube propagation `r_out = L₁ r₀ + ½ H₂ r₀²`
directly with `NormalizedReadBall.strict_threshold_iff` (`P3`) to certify strict normalized readout
thresholds across upstream prompt balls `‖h - h₀‖ ≤ r₀`! -/
theorem local_taylor_tube_normalized_read_strict_certificate
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (F : E → E) (h₀ e v u : E)
    (D eps A b r₀ L₁ H₂ mu c : ℝ)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 ≤ A)
    (_hr₀ : 0 ≤ r₀) (hL₁ : 0 ≤ L₁) (hH₂ : 0 ≤ H₂)
    (he : ‖e‖ = 1) (hv : inner ℝ e v = 0) (hu : ‖u‖ = 1) (heu : inner ℝ e u = 0)
    (htaylor : ∀ h : E, ‖h - h₀‖ ≤ r₀ →
      ‖F h - (mu • e + v)‖ ≤ L₁ * ‖h - h₀‖ + (1 / 2 : ℝ) * H₂ * ‖h - h₀‖ ^ 2)
    (henv : ∀ t : ℝ, (t - mu) ^ 2 ≤ (L₁ * r₀ + (1 / 2 : ℝ) * H₂ * r₀ ^ 2) ^ 2 →
      c < envelope D eps A b (L₁ * r₀ + (1 / 2 : ℝ) * H₂ * r₀ ^ 2) mu ‖v‖ t) :
    ∀ h : E, ‖h - h₀‖ ≤ r₀ → c < read D eps A b e (F h) := by
  let r_out : ℝ := L₁ * r₀ + (1 / 2 : ℝ) * H₂ * r₀ ^ 2
  have hball_all : ∀ x : E, ‖x - (mu • e + v)‖ ^ 2 ≤ r_out ^ 2 → c < read D eps A b e x :=
    (strict_threshold_iff D eps A b r_out mu c e v u hD heps hA he hv hu heu).mpr henv
  intro h hh
  have hd_nn : 0 ≤ ‖h - h₀‖ := norm_nonneg _
  have hd_sq : ‖h - h₀‖ ^ 2 ≤ r₀ ^ 2 := pow_le_pow_left₀ hd_nn hh 2
  have hFh : ‖F h - (mu • e + v)‖ ≤ r_out := by
    calc ‖F h - (mu • e + v)‖
        ≤ L₁ * ‖h - h₀‖ + (1 / 2 : ℝ) * H₂ * ‖h - h₀‖ ^ 2 := htaylor h hh
      _ ≤ L₁ * r₀ + (1 / 2 : ℝ) * H₂ * r₀ ^ 2 := by
          refine add_le_add (mul_le_mul_of_nonneg_left hh hL₁) ?_
          exact mul_le_mul_of_nonneg_left hd_sq (by positivity)
  have hFh_sq : ‖F h - (mu • e + v)‖ ^ 2 ≤ r_out ^ 2 :=
    pow_le_pow_left₀ (norm_nonneg _) hFh 2
  exact hball_all (F h) hFh_sq

end TaylorTubeNormalizedReadBridge

end AtlasWhitebox.SwiGLU.QuarticRemainderThreeWayGramAndTaylorTube
