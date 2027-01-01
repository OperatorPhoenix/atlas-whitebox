import AtlasWhitebox.DecisionContracts.ReadoutConvexity.PreNormConvexityDichotomy
import Mathlib.LinearAlgebra.QuadraticForm.Basic

/-!
# Composition and uniqueness of normalized linear maps

Successive positive-offset radial normalizations interleaved with linear maps have a linear
numerator and a single quadratic denominator. With the constant term fixed to one, a
nonzero numerator and its quadratic form are both identifiable from the function.
-/

namespace AtlasWhitebox.DecisionContracts.RadialLinearRealization

open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity

noncomputable section

private theorem sqrt_comp_scale (a b r : ℝ) (ha : 0 < a) (hb : 0 < b) (hr : 0 ≤ r) :
    Real.sqrt (b + (Real.sqrt a)⁻¹ ^ 2 * r) * Real.sqrt a = Real.sqrt (b * a + r) := by
  rw [← Real.sqrt_mul (by positivity), inv_pow, Real.sq_sqrt ha.le]
  congr 1
  field_simp

section Composition

variable {E F H : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F] [NormedAddCommGroup H] [NormedSpace ℝ H]

/-- Two linear stages with positive-offset normVec reduce to one radial denominator. -/
theorem two_normalized_linear_stages (A : E →ₗ[ℝ] F) (B : F →ₗ[ℝ] H)
    (D₁ D₂ e₁ e₂ : ℝ) (hD₁ : 0 < D₁) (hD₂ : 0 < D₂) (he₁ : 0 < e₁) (he₂ : 0 < e₂) (x : E) :
    B (normVec D₂ e₂ (A (normVec D₁ e₁ x))) =
    (Real.sqrt (e₂ * e₁ + e₂ * ‖x‖^2 / D₁ + ‖A x‖^2 / D₂))⁻¹ • B (A x) := by
  let a := e₁ + ‖x‖^2 / D₁
  have ha : 0 < a := by dsimp [a]; positivity
  let r := ‖A x‖ ^ 2 / D₂
  have hr : 0 ≤ r := by dsimp [r]; positivity
  have hc := sqrt_comp_scale a e₂ r ha he₂ hr
  simp only [normVec, normScale, map_smul, norm_smul, Real.norm_eq_abs, abs_inv,
    abs_of_nonneg (Real.sqrt_nonneg _), mul_pow, smul_smul]
  congr 1
  rw [← mul_inv]
  congr 1
  change Real.sqrt (e₂ + (Real.sqrt a)⁻¹ ^ 2 * ‖A x‖ ^ 2 / D₂) * Real.sqrt a = _
  rw [mul_div_assoc]
  exact hc.trans (by dsimp [a, r]; ring_nf)

end Composition

/-- Coefficients of a positive quadratic denominator and a linear numerator. -/
structure RadialForm (E F : Type*) [AddCommGroup E] [Module ℝ E] [AddCommGroup F] [Module ℝ F] where
  linear : E →ₗ[ℝ] F
  constant : ℝ
  quadratic : QuadraticForm ℝ E
  constant_pos : 0 < constant
  quadratic_nonneg : ∀ x, 0 ≤ quadratic x

namespace RadialForm

variable {E F H : Type*} [AddCommGroup E] [Module ℝ E] [AddCommGroup F] [Module ℝ F]
  [AddCommGroup H] [Module ℝ H]

def eval (f : RadialForm E F) (x : E) : F :=
  (Real.sqrt (f.constant + f.quadratic x))⁻¹ • f.linear x

def comp (g : RadialForm F H) (f : RadialForm E F) : RadialForm E H where
  linear := g.linear.comp f.linear
  constant := g.constant * f.constant
  quadratic := g.constant • f.quadratic + g.quadratic.comp f.linear
  constant_pos := mul_pos g.constant_pos f.constant_pos
  quadratic_nonneg x := add_nonneg (mul_nonneg g.constant_pos.le (f.quadratic_nonneg x))
    (g.quadratic_nonneg _)

/-- Composition keeps precisely the old quadratic scaled by the new constant and
the new quadratic pulled back by the old numerator. -/
theorem eval_comp (g : RadialForm F H) (f : RadialForm E F) (x : E) :
    (g.comp f).eval x = g.eval (f.eval x) := by
  let a := f.constant + f.quadratic x
  have ha : 0 < a := add_pos_of_pos_of_nonneg f.constant_pos (f.quadratic_nonneg x)
  have hc := sqrt_comp_scale a g.constant (g.quadratic (f.linear x)) ha g.constant_pos
    (g.quadratic_nonneg _)
  simp only [eval, comp, LinearMap.comp_apply, QuadraticMap.add_apply, QuadraticMap.smul_apply,
    QuadraticMap.comp_apply, QuadraticMap.map_smul, map_smul, smul_eq_mul, smul_smul, ← sq]
  congr 1
  rw [← mul_inv]
  congr 1
  dsimp [a] at hc
  convert hc.symm using 2
  ring

def identity : RadialForm E E where
  linear := LinearMap.id
  constant := 1
  quadratic := 0
  constant_pos := zero_lt_one
  quadratic_nonneg _ := le_rfl

def stack : List (RadialForm E E) → RadialForm E E
  | [] => identity
  | f :: rest => (stack rest).comp f

/-- The effective numerator and quadratic recurrence exactly evaluate every finite stack.
Stages are listed in execution order. -/
theorem eval_stack (stages : List (RadialForm E E)) (x : E) :
    (stack stages).eval x = stages.foldl (fun y f => f.eval y) x := by
  induction stages generalizing x with
  | nil => simp [stack, identity, eval]
  | cons f rest ih => simpa only [stack, eval_comp, List.foldl_cons] using ih (f.eval x)

end RadialForm

/-- A normVec followed by a linear map is a radial form with quadratic cost ‖x‖² / D. -/
def normLinear {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [AddCommGroup F] [Module ℝ F] (A : E →ₗ[ℝ] F) (D e : ℝ) (hD : 0 < D) (he : 0 < e) :
    RadialForm E F where
  linear := A
  constant := e
  quadratic := D⁻¹ • LinearMap.BilinMap.toQuadraticMap (innerₗ E)
  constant_pos := he
  quadratic_nonneg x := by
    change 0 ≤ D⁻¹ * inner ℝ x x
    rw [real_inner_self_eq_norm_sq]
    positivity

theorem normLinear_eval {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [AddCommGroup F] [Module ℝ F] (A : E →ₗ[ℝ] F) (D e : ℝ) (hD : 0 < D) (he : 0 < e) (x : E) :
    (normLinear A D e hD he).eval x = A (normVec D e x) := by
  simp only [normLinear, RadialForm.eval, normVec, normScale, map_smul, QuadraticMap.smul_apply,
    LinearMap.BilinMap.toQuadraticMap_apply, innerₗ_apply_apply, real_inner_self_eq_norm_sq,
    smul_eq_mul, div_eq_inv_mul]

section Uniqueness

variable {E F : Type*} [AddCommGroup E] [Module ℝ E] [NormedAddCommGroup F] [NormedSpace ℝ F]

private theorem squared_norm_cross {u v : ℝ} (hu : 0 < u) (hv : 0 < v) {a b : F}
    (h : (Real.sqrt u)⁻¹ • a = (Real.sqrt v)⁻¹ • b) :
    ‖a‖ ^ 2 * v = ‖b‖ ^ 2 * u := by
  have hn := congrArg (fun z : F => ‖z‖ ^ 2) h
  simp only [norm_smul, Real.norm_eq_abs, abs_inv, abs_of_nonneg (Real.sqrt_nonneg _),
    mul_pow, inv_pow, Real.sq_sqrt hu.le, Real.sq_sqrt hv.le] at hn
  field_simp at hn
  nlinarith

private theorem quadratic_parallelogram (Q : QuadraticForm ℝ E) (x y : E) :
    Q (x + y) + Q (x - y) = 2 * Q x + 2 * Q y := by
  obtain ⟨B, hB⟩ := Q.exists_companion
  rw [sub_eq_add_neg, hB, hB, Q.map_neg, map_neg]
  ring

/-- A nonzero linear numerator identifies the quadratic form even on its kernel.
The argument needs only the two scales x and 2x on every ray. -/
theorem radial_realization_unique (A B : E →ₗ[ℝ] F) (Q R : QuadraticForm ℝ E)
    (hQ : ∀ x, 0 ≤ Q x) (hR : ∀ x, 0 ≤ R x)
    (h : ∀ x, (Real.sqrt (1 + Q x))⁻¹ • A x = (Real.sqrt (1 + R x))⁻¹ • B x) :
    A = B ∧ (A ≠ 0 → Q = R) := by
  have cross (x : E) : ‖A x‖ ^ 2 * (1 + R x) = ‖B x‖ ^ 2 * (1 + Q x) :=
    squared_norm_cross (by linarith [hQ x]) (by linarith [hR x]) (h x)
  have local_eq (x : E) : ‖A x‖ ^ 2 = ‖B x‖ ^ 2 ∧ (A x ≠ 0 → Q x = R x) := by
    have h₁ := cross x
    have h₂ := cross ((2 : ℝ) • x)
    simp only [map_smul, norm_smul, Real.norm_eq_abs, Q.map_smul, R.map_smul, smul_eq_mul,
      abs_of_pos (by norm_num : (0 : ℝ) < 2)] at h₂
    have hn : ‖A x‖ ^ 2 = ‖B x‖ ^ 2 := by linarith only [h₁, h₂]
    refine ⟨hn, fun hx => ?_⟩
    rw [← hn] at h₁
    have hp : 0 < ‖A x‖ ^ 2 := pow_pos (norm_pos_iff.mpr hx) _
    linarith only [mul_left_cancel₀ hp.ne' h₁]
  have hab : A = B := by
    ext x
    by_cases hx : A x = 0
    · have hn := (local_eq x).1
      rw [hx, norm_zero, zero_pow (by decide)] at hn
      have hz : ‖B x‖ = 0 := by nlinarith
      rw [hx, norm_eq_zero.mp hz]
    · have heq := h x
      rw [(local_eq x).2 hx] at heq
      have hr : 0 < 1 + R x := by linarith [hR x]
      exact (smul_right_inj (inv_ne_zero (Real.sqrt_pos.mpr hr).ne')).mp heq
  refine ⟨hab, fun ha => ?_⟩
  obtain ⟨y, hy⟩ : ∃ y, A y ≠ 0 := by
    by_contra! hn
    exact ha (LinearMap.ext hn)
  ext x
  by_cases hx : A x = 0
  · have hplus := (local_eq (x + y)).2 (by simpa [hx] using hy)
    have hminus := (local_eq (x - y)).2 (by simpa [hx] using hy)
    linarith only [quadratic_parallelogram Q x y, quadratic_parallelogram R x y,
      hplus, hminus, (local_eq y).2 hy]
  · exact (local_eq x).2 hx

end Uniqueness
end
end AtlasWhitebox.DecisionContracts.RadialLinearRealization
