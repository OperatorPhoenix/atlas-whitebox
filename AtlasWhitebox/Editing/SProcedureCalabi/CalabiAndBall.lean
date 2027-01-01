import Mathlib
import AtlasWhitebox.Editing.SProcedureCalabi.SLemmaFinsler
import AtlasWhitebox.Editing.IndefiniteNullConeControl.SylvesterAndLoRAFirewall
import VerificationKernel.Kernel.Consumer.QuadraticResponse.CompleteQuadraticAndContact
import VerificationKernel.Kernel.Consumer.TwoContrastSteering

/-!
# Calabi's theorem, the S-lemma on a ball, trust-region optimality, and the two-contrast converses

Setting. `V` is a real vector space and `f g : QuadraticForm ℝ V`; "positive definite" is
`QuadraticMap.PosDef`. `E` is a real inner product space, `A : E →ₗ[ℝ] E` is a linear operator, and
`quadReadout A g κ x = ⟪x, A x⟫ + 2 * ⟪g, x⟫ + κ` is the quadratic readout margin. This module is
stage 2 of the S-procedure development; it uses the stage-1 module
`AtlasWhitebox.Editing.SProcedureCalabi.SLemmaFinsler` (`s_lemma`, `s_lemma_homogeneous`,
`finsler_lemma`, `yuan_alternative`, `homogenize`), the operator vocabulary of
`AtlasWhitebox.Editing.IndefiniteNullConeControl` (`weightedSumOp`, `IsPosDefOn`, `IsNegDefOn`,
`IsStrictDefiniteOn`), and the certificate theorems of
`VerificationKernel.Mechanics.Recovered.CompleteQuadraticCondition`.

## Main results

Calabi's theorem, on a real vector space with `3 ≤ finrank ℝ V`:

* `calabi_common_zero`: if `g x = g y = 0` and `f x > 0 > f y`, then `f` and `g` have a common
  nonzero zero.
* `calabi` (Calabi 1964): `f` and `g` have no common nonzero zero iff `a • f + b • g` is positive
  definite for some real `a`, `b`.

Quadratic readouts on a ball, in any real inner product space:

* `quadReadout_ball_threshold_iff` (the S-lemma on a ball): for `r > 0`, `c ≤ quadReadout A g κ` on
  `closedBall x₀ r` iff `c ≤ quadReadout A g κ x + μ * (‖x - x₀‖ ^ 2 - r ^ 2)` for all `x`, for some
  `μ ≥ 0`. Neither symmetry of `A` nor finite dimension is assumed.
* `trust_region_isMinOn_iff` (Gay 1981; Moré and Sorensen 1983): for symmetric `A`, `r > 0` and
  `‖xs‖ ≤ r`, `xs` minimizes `quadReadout A g κ` on `closedBall 0 r` iff some `μ ≥ 0` satisfies
  `A xs + g = -(μ • xs)`, `μ * (r ^ 2 - ‖xs‖ ^ 2) = 0` and `0 ≤ ⟪d, A d⟫ + μ * ‖d‖ ^ 2` for all `d`.

Two contrasts `H 0, H 1 : E →ₗ[ℝ] E` on a subspace `S`, through the forms `s ↦ ⟪s, H j s⟫`
restricted to `S` (`restrictQuadForm`):

* `two_contrast_null_cone_iff`: if `3 ≤ finrank ℝ S`, a nonzero `s ∈ S` with `⟪s, H j s⟫ = 0` for
  both `j` exists iff no real combination `weightedSumOp univ lam H` is strictly definite on `S`.
  This is the converse of `simultaneous_null_cone_sylvester_obstruction` for two contrasts.
* `two_contrast_nonneg_cone_iff`: if `S` is finite-dimensional, a nonzero `s ∈ S` with
  `0 ≤ ⟪s, H j s⟫` for both `j` exists iff no nonnegative combination is negative definite on `S`
  (the converse of `simultaneous_nonneg_cone_sylvester_obstruction` for two contrasts).
* `two_contrast_all_alpha_steering_iff`: for symmetric `H j` and
  `S' = W_protᗮ ⊓ ⨅ j, (span {H j x})ᗮ` with `3 ≤ finrank ℝ S'`, a nonzero `s ∈ S'` with
  `⟪x + α • s, H j (x + α • s)⟫ = ⟪x, H j x⟫` for both `j` and all real `α` exists iff no real
  combination is strictly definite on `S'` (the converse of
  `simultaneous_pearce_collateral_sylvester_obstruction` for two contrasts).
* `two_contrast_s_lemma_iff` and `two_contrast_finsler_iff`: the S-lemma (any subspace, with a
  Slater point) and Finsler's lemma (finite-dimensional subspace) for the restricted forms.

Except in the steering form, no symmetry of `H j` is assumed, since `s ↦ ⟪s, H s⟫` is a quadratic
form for every linear `H`.

Certificates for one quadratic constraint:

* `psd_sum_squares`: a positive semidefinite quadratic form on a finite-dimensional real vector
  space `W` is a sum of `finrank ℝ W` squares of linear functionals.
* `one_constraint_certificate_complete`: on a finite-dimensional `V`, under a Slater point
  `0 < g x₀`, the quadratic function `f` is nonnegative wherever `g` is iff
  `f x = lam * g x + ∑ a, (L a x + e a) ^ 2` with `lam ≥ 0`, linear `L a` and at most
  `finrank ℝ V + 1` squares. The converse direction is proved with
  `CompleteQuadraticCondition.complete_certificate` (unit weights, reads `L a x + e a`, one priced
  constraint), so this is the certificate shape that theorem accepts.
* `sector_certificate_complete`: for `L > 0`, a quadratic function of `(d, v)` is nonnegative on the
  finite gain sector `{∃ k ∈ [0, L], v = k * d + r}` iff it equals
  `σ * ((v - r) * (L * d - (v - r))) + ∑ i : Fin 3, (p i * d + q i * v + e i) ^ 2` with `σ ≥ 0`. The
  sector form is the one of `CompleteQuadraticCondition.finite_sector_iff`.

Sharpness witnesses:

* `calabi_fails_dim_two` (`x 0 ^ 2 - x 1 ^ 2` and `x 0 * x 1` on `Fin 2 → ℝ`),
  `calabi_fails_three_forms` (the same two forms and `x 2 ^ 2` on `Fin 3 → ℝ`) and
  `calabi_fails_infinite_dim` (the stage-1 forms `finslerCounterF`, `finslerCounterG` on `ℕ →₀ ℝ`).
* `two_contrast_null_cone_fails_dim_two`: the symmetric operators `diagOp ![1, -1]` and `swapOp` on
  `EuclideanSpace ℝ (Fin 2)` have no common nonzero null vector and no strictly definite
  combination.
* `trust_region_fails_without_symmetry` (the rotation `rotOp`), `ball_threshold_fails_zero_radius`
  (`r = 0`) and `sector_certificate_fails_zero_gain` (`L = 0`).
* `one_constraint_certificate_fails_of_not_finiteDimensional` and
  `one_constraint_certificate_fails_infinite_dim`: on a space that is not finite-dimensional, a
  positive definite form with the constraint `g = 1` has no certificate with finitely many squares.

## Method

`calabi_common_zero` follows Calabi. Let `β = polar g x y`. If `β = 0`, `g` vanishes on the span of
`x` and `y`, and a real root of `t ↦ f (t • x + y)` is the common zero
(`common_zero_of_null_plane`). If `β ≠ 0`, a vector outside `span {x, y}` (it exists because
`3 ≤ finrank ℝ V`, `exists_not_mem_span_pair`) is corrected to a vector `z` with
`polar g z x = polar g z y = 0`, so that `g (a • x + b • y + c • z) = a * b * β + c ^ 2 * g z`. If
`g z = 0`, a null plane through `z` reduces to the first case. Otherwise the curve
`s ↦ (1 - s) ^ 2 • x + (κ * s ^ 2) • y + (s * (1 - s)) • z` with `κ = -g z / β` lies in the zero set
of `g` and avoids `0` for `0 < s < 1`, and `f` changes sign along it, so the intermediate value
theorem on `[0, 1]` gives the common zero. `calabi` then applies `finsler_lemma` to `f` or `-f`.

`quadReadout_ball_threshold_iff` is `s_lemma` with the constraint `r ^ 2 - ‖x - x₀‖ ^ 2` and the
Slater point `x₀`. `trust_region_isMinOn_iff` takes the multiplier of the ball S-lemma at
`c = quadReadout A g κ xs`; then `xs` minimizes `quadReadout A g κ + μ * ‖·‖ ^ 2` on all of `E`, and
a scalar argument along the lines `xs + t • d` (`linear_coeff_eq_zero_of_forall`) gives stationarity
and the semidefiniteness of `A + μ`. No compactness and no Lagrange multiplier rule is used.

The two-contrast results apply `calabi`, `yuan_alternative`, `s_lemma_homogeneous` and
`finsler_lemma` to the restricted forms; the obstruction directions are the package theorems.
`one_constraint_certificate_complete` takes the multiplier of `s_lemma`, shows that the
homogenization of `f - lam * g` is positive semidefinite on `V × ℝ` (`homogenize_nonneg`),
diagonalizes it with `QuadraticForm.equivalent_weightedSumSquares`, takes square roots of the
nonnegative weights (`psd_sum_squares`), and restricts to the slice `t = 1`.

## References

* E. Calabi, Linear systems of real quadratic forms, Proc. AMS 15 (1964) 844-846.
* P. Finsler, Über das Vorkommen definiter und semidefiniter Formen in Scharen quadratischer Formen,
  Comment. Math. Helv. 9 (1937) 188-192.
* M. R. Hestenes, Pairs of quadratic forms, Linear Algebra Appl. 1 (1968) 397-407.
* V. A. Yakubovich, S-procedure in nonlinear control theory, Vestnik Leningrad Univ. 1 (1971) 62-77.
* F. Uhlig, A recurring theorem about pairs of quadratic forms and extensions: a survey, Linear
  Algebra Appl. 25 (1979) 219-237.
* D. M. Gay, Computing optimal locally constrained steps, SIAM J. Sci. Stat. Comput. 2 (1981)
  186-197.
* J. J. Moré and D. C. Sorensen, Computing a trust region step, SIAM J. Sci. Stat. Comput. 4 (1983)
  553-572.
* I. Pólik and T. Terlaky, A survey of the S-lemma, SIAM Review 49 (2007) 371-418.

## Limits

* `calabi` concerns two forms and needs `3 ≤ finrank ℝ V`, which also forces finite dimension.
  `calabi_fails_dim_two`, `calabi_fails_three_forms` and `calabi_fails_infinite_dim` show that none
  of these three conditions can be dropped. For the operator form `two_contrast_null_cone_iff`,
  `two_contrast_null_cone_fails_dim_two` shows that the dimension hypothesis cannot be dropped; the
  three-contrast and infinite-dimensional failures are proved here only for quadratic forms. The
  nonnegative-cone converse also concerns two contrasts; stage 1's `yuan_fails_for_three_forms` is a
  three-form counterexample, stated there for quadratic forms on `ℝ × ℝ`.
* Every multiplier, combination and certificate here is shown to exist; none is computed, and no
  bound on the magnitude of multipliers or coefficients is given. `trust_region_isMinOn_iff`
  characterizes minimizers; it does not assert that one exists.
* The certificate results need a Slater point. Without one, stage 1's `s_lemma_slater_needed` and
  `s_lemma_homogeneous_slater_needed` apply. With two or more constraints the linear S-procedure is
  not complete (stage 1's `s_procedure_two_constraints_lossy`), so the completeness of the
  certificate language is proved for one quadratic constraint only. It says nothing about learning
  or computing a certificate.
* `two_contrast_finsler_iff` and `two_contrast_nonneg_cone_iff` assume finite dimension, as do
  `finsler_lemma` and `yuan_alternative`, which fail on `ℕ →₀ ℝ` (stage 1).
  `one_constraint_certificate_complete` assumes finite dimension, and
  `one_constraint_certificate_fails_of_not_finiteDimensional` shows that this cannot be dropped. The
  ball S-lemma, `trust_region_isMinOn_iff` and `two_contrast_s_lemma_iff` hold in every real inner
  product space.
-/

set_option autoImplicit false

namespace AtlasWhitebox.Editing.SProcedureCalabi
open VerificationKernel.Foundations.Editing.SProcedureCalabi
open VerificationKernel.Foundations.Editing.IndefiniteNullConeControl

open QuadraticMap

section Calabi

variable {V : Type*} [AddCommGroup V] [Module ℝ V]

/-! ### Sharpness of Calabi's theorem -/

/-- Calabi's theorem fails in dimension two. On `Fin 2 → ℝ`, `f x = x 0 ^ 2 - x 1 ^ 2` and
`g x = x 0 * x 1` have no common nonzero zero, but no real combination `a • f + b • g` is positive
definite. -/
theorem calabi_fails_dim_two :
    ∃ f g : QuadraticForm ℝ (Fin 2 → ℝ), (∀ x, f x = 0 → g x = 0 → x = 0) ∧
      ¬ ∃ a b : ℝ, (a • f + b • g).PosDef := by
  let p : QuadraticForm ℝ (Fin 2 → ℝ) := linMulLin (LinearMap.proj 0) (LinearMap.proj 0)
  let q : QuadraticForm ℝ (Fin 2 → ℝ) := linMulLin (LinearMap.proj 1) (LinearMap.proj 1)
  let r : QuadraticForm ℝ (Fin 2 → ℝ) := linMulLin (LinearMap.proj 0) (LinearMap.proj 1)
  have hp : ∀ x, p x = x 0 * x 0 := fun _ => rfl
  have hq : ∀ x, q x = x 1 * x 1 := fun _ => rfl
  have hr : ∀ x, r x = x 0 * x 1 := fun _ => rfl
  refine ⟨p - q, r, fun x hf hg => ?_, ?_⟩
  · rw [QuadraticMap.sub_apply, hp, hq] at hf
    rw [hr] at hg
    have h4 : (x 0 * x 0) * (x 0 * x 0) = 0 := by
      calc (x 0 * x 0) * (x 0 * x 0) = (x 0 * x 0) * (x 1 * x 1) := by rw [sub_eq_zero.mp hf]
        _ = (x 0 * x 1) * (x 0 * x 1) := by ring
        _ = 0 := by rw [hg, mul_zero]
    have h0 : x 0 = 0 := mul_self_eq_zero.mp (mul_self_eq_zero.mp h4)
    have h1 : x 1 = 0 := mul_self_eq_zero.mp (by rw [← sub_eq_zero.mp hf, h0, mul_zero])
    funext i
    fin_cases i
    · exact h0
    · exact h1
  · rintro ⟨a, b, hpd⟩
    have e0 := hpd ![1, 0] (fun h => by simpa using congrFun h 0)
    have e1 := hpd ![0, 1] (fun h => by simpa using congrFun h 1)
    simp only [QuadraticMap.add_apply, QuadraticMap.smul_apply, QuadraticMap.sub_apply, hp, hq,
      hr, smul_eq_mul] at e0 e1
    norm_num at e0 e1
    linarith

/-- Calabi's theorem is a statement about two forms. On `Fin 3 → ℝ`, the three forms
`x 0 ^ 2 - x 1 ^ 2`, `x 0 * x 1` and `x 2 ^ 2` have no common nonzero zero, but no real combination
of them is positive definite. -/
theorem calabi_fails_three_forms :
    ∃ f g h : QuadraticForm ℝ (Fin 3 → ℝ), (∀ x, f x = 0 → g x = 0 → h x = 0 → x = 0) ∧
      ¬ ∃ a b c : ℝ, (a • f + b • g + c • h).PosDef := by
  let p : QuadraticForm ℝ (Fin 3 → ℝ) := linMulLin (LinearMap.proj 0) (LinearMap.proj 0)
  let q : QuadraticForm ℝ (Fin 3 → ℝ) := linMulLin (LinearMap.proj 1) (LinearMap.proj 1)
  let r : QuadraticForm ℝ (Fin 3 → ℝ) := linMulLin (LinearMap.proj 0) (LinearMap.proj 1)
  let u : QuadraticForm ℝ (Fin 3 → ℝ) := linMulLin (LinearMap.proj 2) (LinearMap.proj 2)
  have hp : ∀ x, p x = x 0 * x 0 := fun _ => rfl
  have hq : ∀ x, q x = x 1 * x 1 := fun _ => rfl
  have hr : ∀ x, r x = x 0 * x 1 := fun _ => rfl
  have hu : ∀ x, u x = x 2 * x 2 := fun _ => rfl
  refine ⟨p - q, r, u, fun x hf hg hh => ?_, ?_⟩
  · rw [QuadraticMap.sub_apply, hp, hq] at hf
    rw [hr] at hg
    rw [hu] at hh
    have h4 : (x 0 * x 0) * (x 0 * x 0) = 0 := by
      calc (x 0 * x 0) * (x 0 * x 0) = (x 0 * x 0) * (x 1 * x 1) := by rw [sub_eq_zero.mp hf]
        _ = (x 0 * x 1) * (x 0 * x 1) := by ring
        _ = 0 := by rw [hg, mul_zero]
    have h0 : x 0 = 0 := mul_self_eq_zero.mp (mul_self_eq_zero.mp h4)
    have h1 : x 1 = 0 := mul_self_eq_zero.mp (by rw [← sub_eq_zero.mp hf, h0, mul_zero])
    have h2 : x 2 = 0 := mul_self_eq_zero.mp hh
    funext i
    fin_cases i
    · exact h0
    · exact h1
    · exact h2
  · rintro ⟨a, b, c, hpd⟩
    have e0 := hpd ![1, 0, 0] (fun h => by simpa using congrFun h 0)
    have e1 := hpd ![0, 1, 0] (fun h => by simpa using congrFun h 1)
    simp only [QuadraticMap.add_apply, QuadraticMap.smul_apply, QuadraticMap.sub_apply, hp, hq,
      hr, hu, smul_eq_mul] at e0 e1
    simp at e0 e1
    linarith

end Calabi

/-! ### Quadratic readouts on a ball: the S-lemma and trust-region optimality -/

section Ball

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The quadratic readout margin `quadReadout A g κ x = ⟪x, A x⟫ + 2 * ⟪g, x⟫ + κ`. -/
noncomputable def quadReadout (A : E →ₗ[ℝ] E) (g : E) (κ : ℝ) (x : E) : ℝ :=
  inner ℝ x (A x) + 2 * inner ℝ g x + κ

/-- `quadReadout A g κ` as a quadratic function `Q x + ℓ x + κ`, with `Q = opQuadForm A` and
`ℓ = 2 ⟪g, ·⟫`. -/
theorem quadReadout_eq (A : E →ₗ[ℝ] E) (g : E) (κ : ℝ) (x : E) :
    quadReadout A g κ x = opQuadForm A x + ((2 : ℝ) • innerₗ E g) x + κ := by
  simp [quadReadout, opQuadForm_apply]

/-- The ball constraint as a quadratic function:
`-‖x‖ ^ 2 + 2 ⟪x₀, x⟫ + (r ^ 2 - ‖x₀‖ ^ 2) = r ^ 2 - ‖x - x₀‖ ^ 2`. -/
theorem ball_constraint_eq (x₀ x : E) (r : ℝ) :
    (-normSqForm) x + ((2 : ℝ) • innerₗ E x₀) x + (r ^ 2 - ‖x₀‖ ^ 2) = r ^ 2 - ‖x - x₀‖ ^ 2 := by
  rw [QuadraticMap.neg_apply, normSqForm_apply, norm_sub_sq_real]
  simp [real_inner_comm]
  ring

omit [InnerProductSpace ℝ E] in
/-- Membership in a closed ball, squared: for `0 ≤ r`,
`x ∈ closedBall x₀ r ↔ ‖x - x₀‖ ^ 2 ≤ r ^ 2`. -/
theorem mem_closedBall_iff_sq {x₀ x : E} {r : ℝ} (hr : 0 ≤ r) :
    x ∈ Metric.closedBall x₀ r ↔ ‖x - x₀‖ ^ 2 ≤ r ^ 2 := by
  rw [Metric.mem_closedBall, dist_eq_norm, sq_le_sq₀ (norm_nonneg _) hr]

/-- The S-lemma on a ball, in any real inner product space. For `r > 0`, `c ≤ quadReadout A g κ`
on the closed ball `B(x₀, r)` iff `c ≤ quadReadout A g κ x + μ * (‖x - x₀‖ ^ 2 - r ^ 2)` for all
`x`, for some `μ ≥ 0`. Neither symmetry of `A` nor finite dimension is assumed. -/
theorem quadReadout_ball_threshold_iff (A : E →ₗ[ℝ] E) (g x₀ : E) (κ c : ℝ) {r : ℝ}
    (hr : 0 < r) :
    (∀ x ∈ Metric.closedBall x₀ r, c ≤ quadReadout A g κ x) ↔
      ∃ μ : ℝ, 0 ≤ μ ∧ ∀ x : E, c ≤ quadReadout A g κ x + μ * (‖x - x₀‖ ^ 2 - r ^ 2) := by
  constructor
  · intro h
    have hslater : ∃ x', 0 < (-normSqForm) x' + ((2 : ℝ) • innerₗ E x₀) x' + (r ^ 2 - ‖x₀‖ ^ 2) :=
      ⟨x₀, by
        rw [ball_constraint_eq, sub_self, norm_zero, zero_pow two_ne_zero, sub_zero]
        exact pow_pos hr 2⟩
    obtain ⟨lam, hlam, hle⟩ := (s_lemma (opQuadForm A) (-normSqForm) ((2 : ℝ) • innerₗ E g)
      ((2 : ℝ) • innerₗ E x₀) (κ - c) (r ^ 2 - ‖x₀‖ ^ 2) hslater).mp fun x hx => by
        rw [ball_constraint_eq] at hx
        have := h x ((mem_closedBall_iff_sq hr.le).mpr (by linarith))
        rw [quadReadout_eq] at this
        linarith
    refine ⟨lam, hlam, fun x => ?_⟩
    have := hle x
    rw [ball_constraint_eq] at this
    rw [quadReadout_eq]
    linarith
  · rintro ⟨μ, hμ, h⟩ x hx
    have hx' := (mem_closedBall_iff_sq hr.le).mp hx
    have := h x
    nlinarith [mul_nonneg hμ (sub_nonneg.mpr hx')]

/-- Expansion of `quadReadout` around a point, for symmetric `A`:
`quadReadout A g κ (xs + d) = quadReadout A g κ xs + 2 * ⟪d, A xs + g⟫ + ⟪d, A d⟫`. -/
theorem quadReadout_add (A : E →ₗ[ℝ] E) (hA : A.IsSymmetric) (g : E) (κ : ℝ) (xs d : E) :
    quadReadout A g κ (xs + d) =
      quadReadout A g κ xs + 2 * inner ℝ d (A xs + g) + inner ℝ d (A d) := by
  have h1 : inner ℝ xs (A d) = inner ℝ d (A xs) := by
    rw [← hA xs d, real_inner_comm]
  have h2 : inner ℝ g d = inner ℝ d g := real_inner_comm _ _
  simp only [quadReadout, map_add, inner_add_left, inner_add_right]
  rw [h1, h2]
  ring

/-- A scalar lemma: if `0 ≤ 2 * t * b + t ^ 2 * a` for every real `t`, then `b = 0` and `0 ≤ a`. -/
theorem linear_coeff_eq_zero_of_forall {a b : ℝ} (h : ∀ t : ℝ, 0 ≤ 2 * t * b + t ^ 2 * a) :
    b = 0 ∧ 0 ≤ a := by
  have ha : 0 ≤ a := by
    have h1 := h 1
    have h2 := h (-1)
    nlinarith
  refine ⟨?_, ha⟩
  by_contra hb
  have hpos : 0 < a + 1 := by linarith
  have h3 := h (-b / (a + 1))
  have key : 2 * (-b / (a + 1)) * b + (-b / (a + 1)) ^ 2 * a
      = -(b ^ 2 * (a + 2)) / (a + 1) ^ 2 := by
    field_simp
    ring
  rw [key] at h3
  have hb2 : 0 < b ^ 2 * (a + 2) :=
    mul_pos (lt_of_le_of_ne (sq_nonneg b) (Ne.symm (pow_ne_zero 2 hb))) (by linarith)
  have : -(b ^ 2 * (a + 2)) / (a + 1) ^ 2 < 0 :=
    div_neg_of_neg_of_pos (by linarith) (by positivity)
  linarith

/-- Trust-region optimality (Gay 1981; Moré and Sorensen 1983), in any real inner product space.
Let `A` be symmetric, `r > 0` and `‖xs‖ ≤ r`. Then `xs` minimizes `quadReadout A g κ` on the
closed ball `B(0, r)` iff some `μ ≥ 0` satisfies `A xs + g = -(μ • xs)`,
`μ * (r ^ 2 - ‖xs‖ ^ 2) = 0` and `0 ≤ ⟪d, A d⟫ + μ * ‖d‖ ^ 2` for every `d`. -/
theorem trust_region_isMinOn_iff (A : E →ₗ[ℝ] E) (hA : A.IsSymmetric) (g : E) (κ : ℝ) {r : ℝ}
    (hr : 0 < r) {xs : E} (hxs : ‖xs‖ ≤ r) :
    IsMinOn (quadReadout A g κ) (Metric.closedBall 0 r) xs ↔
      ∃ μ : ℝ, 0 ≤ μ ∧ A xs + g = -(μ • xs) ∧ μ * (r ^ 2 - ‖xs‖ ^ 2) = 0 ∧
        ∀ d : E, 0 ≤ inner ℝ d (A d) + μ * ‖d‖ ^ 2 := by
  have hxs2 : ‖xs‖ ^ 2 ≤ r ^ 2 := pow_le_pow_left₀ (norm_nonneg _) hxs 2
  constructor
  · intro hmin
    obtain ⟨μ, hμ, hcert⟩ := (quadReadout_ball_threshold_iff A g 0 κ (quadReadout A g κ xs) hr).mp
      fun x hx => isMinOn_iff.mp hmin x hx
    simp only [sub_zero] at hcert
    have hslack : μ * (r ^ 2 - ‖xs‖ ^ 2) = 0 := by
      have := hcert xs
      nlinarith [mul_nonneg hμ (sub_nonneg.mpr hxs2)]
    have hglob : ∀ d : E, ∀ t : ℝ,
        0 ≤ 2 * t * inner ℝ d (A xs + g + μ • xs) + t ^ 2 * (inner ℝ d (A d) + μ * ‖d‖ ^ 2) := by
      intro d t
      have h1 := hcert (xs + t • d)
      rw [quadReadout_add A hA, norm_add_sq_real] at h1
      have e1 : inner ℝ (t • d) (A xs + g) = t * inner ℝ d (A xs + g) := real_inner_smul_left _ _ _
      have e2 : inner ℝ (t • d) (A (t • d)) = t ^ 2 * inner ℝ d (A d) := by
        rw [map_smul, real_inner_smul_left, real_inner_smul_right]
        ring
      have e3 : inner ℝ xs (t • d) = t * inner ℝ d xs := by
        rw [real_inner_smul_right, real_inner_comm]
      have e4 : ‖t • d‖ ^ 2 = t ^ 2 * ‖d‖ ^ 2 := by
        rw [norm_smul, mul_pow, Real.norm_eq_abs, sq_abs]
      have e5 : inner ℝ d (A xs + g + μ • xs) = inner ℝ d (A xs + g) + μ * inner ℝ d xs := by
        rw [inner_add_right, real_inner_smul_right]
      rw [e1, e2, e3, e4] at h1
      rw [e5]
      nlinarith
    obtain ⟨hw0, -⟩ := linear_coeff_eq_zero_of_forall (hglob (A xs + g + μ • xs))
    have hw : A xs + g + μ • xs = 0 := inner_self_eq_zero.mp hw0
    refine ⟨μ, hμ, ?_, hslack, fun d => (linear_coeff_eq_zero_of_forall (hglob d)).2⟩
    rw [eq_neg_iff_add_eq_zero]
    exact hw
  · rintro ⟨μ, hμ, hstat, hslack, hpsd⟩
    refine isMinOn_iff.mpr fun x hx => ?_
    have hx2 : ‖x‖ ^ 2 ≤ r ^ 2 := by
      rw [mem_closedBall_zero_iff] at hx
      exact pow_le_pow_left₀ (norm_nonneg _) hx 2
    have hxd : xs + (x - xs) = x := by abel
    have hexp := quadReadout_add A hA g κ xs (x - xs)
    rw [hxd, hstat, inner_neg_right, real_inner_smul_right] at hexp
    have hn := norm_add_sq_real xs (x - xs)
    rw [hxd] at hn
    have h1 := hpsd (x - xs)
    have hc : inner ℝ xs (x - xs) = inner ℝ (x - xs) xs := real_inner_comm _ _
    nlinarith [mul_nonneg hμ (sub_nonneg.mpr hx2)]

end Ball

/-! ### Exact two-contrast converses of the simultaneous Sylvester obstructions -/

section TwoContrast

open VerificationKernel.Foundations.Editing.IndefiniteNullConeControl
open AtlasWhitebox.Editing.IndefiniteNullConeControl

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The S-lemma in operator form on a subspace `S` of any dimension (no symmetry assumed). If
`0 < ⟪s₀, H 1 s₀⟫` for some `s₀ ∈ S`, then `0 ≤ ⟪s, H 0 s⟫` at every `s ∈ S` with
`0 ≤ ⟪s, H 1 s⟫` iff `μ * ⟪s, H 1 s⟫ ≤ ⟪s, H 0 s⟫` for all `s ∈ S`, for some `μ ≥ 0`. -/
theorem two_contrast_s_lemma_iff (S : Submodule ℝ E) (H : Fin 2 → (E →ₗ[ℝ] E))
    (hslater : ∃ s₀ ∈ S, 0 < inner ℝ s₀ (H 1 s₀)) :
    (∀ s ∈ S, 0 ≤ inner ℝ s (H 1 s) → 0 ≤ inner ℝ s (H 0 s)) ↔
      ∃ μ : ℝ, 0 ≤ μ ∧ ∀ s ∈ S, μ * inner ℝ s (H 1 s) ≤ inner ℝ s (H 0 s) := by
  obtain ⟨s₀, hs₀, hpos⟩ := hslater
  have key := s_lemma_homogeneous (restrictQuadForm (H 0) S) (restrictQuadForm (H 1) S)
    ⟨⟨s₀, hs₀⟩, by rw [restrictQuadForm_apply]; exact hpos⟩
  simp only [restrictQuadForm_apply] at key
  constructor
  · intro h
    obtain ⟨μ, hμ, hle⟩ := key.mp fun x hx => h x x.2 hx
    exact ⟨μ, hμ, fun s hs => hle ⟨s, hs⟩⟩
  · rintro ⟨μ, hμ, hle⟩ s hs h1
    nlinarith [hle s hs, mul_nonneg hμ h1]

/-- Finsler's lemma in operator form on a finite-dimensional subspace `S` (no symmetry assumed).
`0 < ⟪s, H 0 s⟫` at every nonzero `s ∈ S` with `⟪s, H 1 s⟫ = 0` iff
`weightedSumOp univ ![1, μ] H` is positive definite on `S` for some real `μ`. -/
theorem two_contrast_finsler_iff (S : Submodule ℝ E) [FiniteDimensional ℝ S]
    (H : Fin 2 → (E →ₗ[ℝ] E)) :
    (∀ s ∈ S, s ≠ 0 → inner ℝ s (H 1 s) = 0 → 0 < inner ℝ s (H 0 s)) ↔
      ∃ μ : ℝ, IsPosDefOn (weightedSumOp Finset.univ ![1, μ] H) S := by
  constructor
  · intro h
    obtain ⟨μ, hμ⟩ := (finsler_lemma (restrictQuadForm (H 0) S) (restrictQuadForm (H 1) S)).mp
      fun x hx h1 => by
        rw [restrictQuadForm_apply] at h1 ⊢
        exact h x x.2 (fun h0 => hx ((Submodule.coe_eq_zero).mp h0)) h1
    refine ⟨μ, fun u hu hu0 => ?_⟩
    have h1 := hμ ⟨u, hu⟩ fun h => hu0 (congrArg Subtype.val h)
    have h2 := restrictQuadForm_pencil_apply H S 1 μ ⟨u, hu⟩
    simp only [QuadraticMap.add_apply, QuadraticMap.smul_apply, smul_eq_mul, one_mul] at h1 h2
    linarith
  · rintro ⟨μ, hμ⟩ s hs hs0 h1
    have h2 := hμ s hs hs0
    rw [weightedSumOp_quadForm_eq, Fin.sum_univ_two] at h2
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one, one_mul] at h2
    rw [h1, mul_zero, add_zero] at h2
    exact h2

/-- Exact converse of `simultaneous_nonneg_cone_sylvester_obstruction` for two contrasts, on a
finite-dimensional subspace `S` of any dimension (no symmetry assumed). A nonzero `s ∈ S` with
`0 ≤ ⟪s, H j s⟫` for both `j` exists iff no nonnegative combination `weightedSumOp univ lam H` is
negative definite on `S`. -/
theorem two_contrast_nonneg_cone_iff (S : Submodule ℝ E) [FiniteDimensional ℝ S]
    (H : Fin 2 → (E →ₗ[ℝ] E)) :
    (∃ s ∈ S, s ≠ 0 ∧ ∀ j, 0 ≤ inner ℝ s (H j s)) ↔
      ¬ ∃ lam : Fin 2 → ℝ, (∀ j, 0 ≤ lam j) ∧ IsNegDefOn (weightedSumOp Finset.univ lam H) S := by
  constructor
  · rintro ⟨s, hs, hs0, hnn⟩ ⟨lam, hlam, hneg⟩
    exact hs0 (simultaneous_nonneg_cone_sylvester_obstruction Finset.univ H S lam
      (fun j _ => hlam j) hneg hs fun j _ => hnn j)
  · intro hno
    by_contra hcon
    apply hno
    obtain ⟨a, b, ha, hb, hpd⟩ := (yuan_alternative (-restrictQuadForm (H 0) S)
      (-restrictQuadForm (H 1) S)).mp fun s hs => by
        by_contra hboth
        rw [not_or, not_lt, not_lt, QuadraticMap.neg_apply, QuadraticMap.neg_apply, neg_nonpos,
          neg_nonpos] at hboth
        refine hcon ⟨s, s.2, fun h => hs ((Submodule.coe_eq_zero).mp h), fun j => ?_⟩
        fin_cases j
        · simpa [restrictQuadForm_apply] using hboth.1
        · simpa [restrictQuadForm_apply] using hboth.2
    refine ⟨![a, b], fun j => by fin_cases j <;> simpa, fun u hu hu0 => ?_⟩
    have h1 := hpd ⟨u, hu⟩ fun h => hu0 (congrArg Subtype.val h)
    have h2 := restrictQuadForm_pencil_apply H S a b ⟨u, hu⟩
    simp only [QuadraticMap.add_apply, QuadraticMap.smul_apply, QuadraticMap.neg_apply,
      smul_eq_mul] at h1 h2
    linarith

end TwoContrast

/-! ### Completeness of the one-constraint certificate language -/

section Certificate

/-- A positive semidefinite quadratic form on a finite-dimensional real vector space `W` is a sum
of `finrank ℝ W` squares of linear functionals. -/
theorem psd_sum_squares {W : Type*} [AddCommGroup W] [Module ℝ W] [FiniteDimensional ℝ W]
    (P : QuadraticForm ℝ W) (hP : ∀ z, 0 ≤ P z) :
    ∃ L : Fin (Module.finrank ℝ W) → W →ₗ[ℝ] ℝ, ∀ z, P z = ∑ i, (L i z) ^ 2 := by
  obtain ⟨w, ⟨e⟩⟩ := QuadraticForm.equivalent_weightedSumSquares P
  have hw : ∀ i, 0 ≤ w i := by
    intro i
    have h1 := hP (e.symm (Pi.single i 1))
    rw [← e.map_app (e.symm (Pi.single i 1))] at h1
    simpa [weightedSumSquares_apply, Pi.single_apply] using h1
  refine ⟨fun i => Real.sqrt (w i) • ((LinearMap.proj i).comp e.toLinearEquiv.toLinearMap),
    fun z => ?_⟩
  rw [← e.map_app z, weightedSumSquares_apply]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [LinearMap.smul_apply, LinearMap.comp_apply, LinearMap.proj_apply, smul_eq_mul]
  rw [mul_pow, Real.sq_sqrt (hw i)]
  have hez : e.toLinearEquiv z = e z := rfl
  simp only [LinearEquiv.coe_coe, hez]
  ring

/-- `psd_sum_squares` with the number of squares given by any `n = finrank ℝ W`. -/
theorem psd_sum_squares_of_finrank_eq {W : Type*} [AddCommGroup W] [Module ℝ W]
    [FiniteDimensional ℝ W] (P : QuadraticForm ℝ W) (hP : ∀ z, 0 ≤ P z) {n : ℕ}
    (hn : Module.finrank ℝ W = n) :
    ∃ L : Fin n → W →ₗ[ℝ] ℝ, ∀ z, P z = ∑ i, (L i z) ^ 2 := by
  subst hn
  exact psd_sum_squares P hP

variable {V : Type*} [AddCommGroup V] [Module ℝ V]

/-- If the quadratic function `Q + ℓ + c` is nonnegative on all of `V`, then its homogenization
is positive semidefinite on `V × ℝ`. -/
theorem homogenize_nonneg (Q : QuadraticForm ℝ V) (ℓ : V →ₗ[ℝ] ℝ) (c : ℝ)
    (h : ∀ x, 0 ≤ Q x + ℓ x + c) (z : V × ℝ) : 0 ≤ homogenize Q ℓ c z := by
  obtain ⟨x, t⟩ := z
  have hoff : ∀ s : ℝ, s ≠ 0 → 0 ≤ homogenize Q ℓ c (x, s) := fun s hs => by
    rw [homogenize_apply_of_ne _ _ _ _ hs]
    exact mul_nonneg (sq_nonneg s) (h _)
  by_cases ht : t = 0
  · subst ht
    have hQ : 0 ≤ Q x := nonneg_of_forall_pos_quadratic (B := ℓ x) (C := c) fun s hs => by
      have := hoff s hs.ne'
      rw [homogenize_apply] at this
      linarith
    rw [homogenize_apply]
    simpa using hQ
  · exact hoff t ht

/-- The one-constraint certificate with exactly `n = finrank ℝ V + 1` affine squares. Under a Slater
point, if `f = Qf + ℓf + cf` is nonnegative wherever `g = Qg + ℓg + cg` is, then
`f x = lam * g x + ∑ a, (L a x + e a) ^ 2` for some `lam ≥ 0`, linear `L a` and reals `e a`. -/
theorem one_constraint_certificate_exact [FiniteDimensional ℝ V] (Qf Qg : QuadraticForm ℝ V)
    (ℓf ℓg : V →ₗ[ℝ] ℝ) (cf cg : ℝ) (hslater : ∃ x₀, 0 < Qg x₀ + ℓg x₀ + cg)
    (h : ∀ x, 0 ≤ Qg x + ℓg x + cg → 0 ≤ Qf x + ℓf x + cf) {n : ℕ}
    (hn : Module.finrank ℝ V + 1 = n) :
    ∃ lam : ℝ, 0 ≤ lam ∧ ∃ (L : Fin n → V →ₗ[ℝ] ℝ) (e : Fin n → ℝ),
      ∀ x, Qf x + ℓf x + cf = lam * (Qg x + ℓg x + cg) + ∑ a, (L a x + e a) ^ 2 := by
  obtain ⟨lam, hlam, hle⟩ := (s_lemma Qf Qg ℓf ℓg cf cg hslater).mp h
  have hp : ∀ x, 0 ≤ (Qf - lam • Qg) x + (ℓf - lam • ℓg) x + (cf - lam * cg) := fun x => by
    simp only [QuadraticMap.sub_apply, QuadraticMap.smul_apply, LinearMap.sub_apply,
      LinearMap.smul_apply, smul_eq_mul]
    linarith [hle x]
  have hfin : Module.finrank ℝ (V × ℝ) = n := by
    rw [Module.finrank_prod, Module.finrank_self]
    exact hn
  obtain ⟨L, hL⟩ := psd_sum_squares_of_finrank_eq _ (homogenize_nonneg _ _ _ hp) hfin
  refine ⟨lam, hlam, fun a => (L a).comp (LinearMap.inl ℝ V ℝ), fun a => L a (0, 1), fun x => ?_⟩
  have h1 := hL (x, 1)
  rw [homogenize_apply_one] at h1
  have hsplit : ∀ a, L a (x, 1) = (L a).comp (LinearMap.inl ℝ V ℝ) x + L a (0, 1) := fun a => by
    rw [LinearMap.comp_apply, LinearMap.inl_apply, ← map_add, Prod.mk_add_mk, add_zero, zero_add]
  simp only [hsplit] at h1
  simp only [QuadraticMap.sub_apply, QuadraticMap.smul_apply, LinearMap.sub_apply,
    LinearMap.smul_apply, smul_eq_mul] at h1
  linarith

/-- Completeness of the one-constraint certificate language, on a finite-dimensional real vector
space. Under a Slater point `0 < g x₀`, `f = Qf + ℓf + cf` is nonnegative wherever
`g = Qg + ℓg + cg` is iff `f x = lam * g x + ∑ a, (L a x + e a) ^ 2` for some `lam ≥ 0`, some
`m ≤ finrank ℝ V + 1`, linear functionals `L a` and reals `e a`. The converse direction is
proved with the package's `CompleteQuadraticCondition.complete_certificate`. -/
theorem one_constraint_certificate_complete [FiniteDimensional ℝ V] (Qf Qg : QuadraticForm ℝ V)
    (ℓf ℓg : V →ₗ[ℝ] ℝ) (cf cg : ℝ) (hslater : ∃ x₀, 0 < Qg x₀ + ℓg x₀ + cg) :
    (∀ x, 0 ≤ Qg x + ℓg x + cg → 0 ≤ Qf x + ℓf x + cf) ↔
      ∃ lam : ℝ, 0 ≤ lam ∧ ∃ (m : ℕ) (L : Fin m → V →ₗ[ℝ] ℝ) (e : Fin m → ℝ),
        m ≤ Module.finrank ℝ V + 1 ∧
          ∀ x, Qf x + ℓf x + cf = lam * (Qg x + ℓg x + cg) + ∑ a, (L a x + e a) ^ 2 := by
  constructor
  · intro h
    obtain ⟨lam, hlam, L, e, hid⟩ :=
      one_constraint_certificate_exact Qf Qg ℓf ℓg cf cg hslater h rfl
    exact ⟨lam, hlam, _, L, e, le_refl _, hid⟩
  · rintro ⟨lam, hlam, m, L, e, -, hid⟩ x hx
    refine VerificationKernel.Mechanics.Recovered.CompleteQuadraticCondition.complete_certificate
      (Finset.univ : Finset (Fin m)) (Finset.univ : Finset Unit) (∅ : Finset Unit)
      (fun _ => 1) (fun a => L a x + e a) (fun _ => Qg x + ℓg x + cg) (fun _ => lam)
      (fun _ => 0) (fun _ => 0) (Qf x + ℓf x + cf) ?_ (fun _ _ => zero_le_one) (fun _ _ => hx)
      (fun _ _ => hlam) (fun _ _ => rfl)
    rw [hid x]
    simp
    ring

/-- Completeness of the sector certificate. For `L > 0`, a quadratic function of `(d, v)` is
nonnegative on the finite gain sector `{∃ k ∈ [0, L], v = k * d + r}` iff it equals
`σ * ((v - r) * (L * d - (v - r)))` plus three squares of affine forms, for some `σ ≥ 0`. The sector
form is the one of `CompleteQuadraticCondition.finite_sector_iff`. -/
theorem sector_certificate_complete (L r a₁ a₂ a₃ b₁ b₂ c : ℝ) (hL : 0 < L) :
    (∀ d v : ℝ, (∃ k : ℝ, 0 ≤ k ∧ k ≤ L ∧ v = k * d + r) →
        0 ≤ a₁ * d ^ 2 + a₂ * d * v + a₃ * v ^ 2 + b₁ * d + b₂ * v + c) ↔
      ∃ σ : ℝ, 0 ≤ σ ∧ ∃ p q e : Fin 3 → ℝ, ∀ d v : ℝ,
        a₁ * d ^ 2 + a₂ * d * v + a₃ * v ^ 2 + b₁ * d + b₂ * v + c =
          σ * ((v - r) * (L * d - (v - r))) + ∑ i, (p i * d + q i * v + e i) ^ 2 := by
  let Qf : QuadraticForm ℝ (ℝ × ℝ) :=
    a₁ • linMulLin (LinearMap.fst ℝ ℝ ℝ) (LinearMap.fst ℝ ℝ ℝ)
      + a₂ • linMulLin (LinearMap.fst ℝ ℝ ℝ) (LinearMap.snd ℝ ℝ ℝ)
      + a₃ • linMulLin (LinearMap.snd ℝ ℝ ℝ) (LinearMap.snd ℝ ℝ ℝ)
  let ℓf : ℝ × ℝ →ₗ[ℝ] ℝ := b₁ • LinearMap.fst ℝ ℝ ℝ + b₂ • LinearMap.snd ℝ ℝ ℝ
  let Qg : QuadraticForm ℝ (ℝ × ℝ) :=
    L • linMulLin (LinearMap.fst ℝ ℝ ℝ) (LinearMap.snd ℝ ℝ ℝ)
      - linMulLin (LinearMap.snd ℝ ℝ ℝ) (LinearMap.snd ℝ ℝ ℝ)
  let ℓg : ℝ × ℝ →ₗ[ℝ] ℝ := (-(L * r)) • LinearMap.fst ℝ ℝ ℝ + (2 * r) • LinearMap.snd ℝ ℝ ℝ
  have hf : ∀ d v : ℝ, Qf (d, v) + ℓf (d, v) + c
      = a₁ * d ^ 2 + a₂ * d * v + a₃ * v ^ 2 + b₁ * d + b₂ * v + c := by
    intro d v
    simp [Qf, ℓf]
    ring
  have hg : ∀ d v : ℝ, Qg (d, v) + ℓg (d, v) + -r ^ 2 = (v - r) * (L * d - (v - r)) := by
    intro d v
    simp [Qg, ℓg]
    ring
  constructor
  · intro h
    have hslater : ∃ x₀, 0 < Qg x₀ + ℓg x₀ + -r ^ 2 := ⟨(2 / L, r + 1), by
      rw [hg]
      have hL2 : L * (2 / L) = 2 := by field_simp
      rw [hL2]
      norm_num⟩
    obtain ⟨σ, hσ, Lf, e, hid⟩ := one_constraint_certificate_exact Qf Qg ℓf ℓg c (-r ^ 2) hslater
      (fun x hx => by
        obtain ⟨d, v⟩ := x
        rw [hg] at hx
        rw [hf]
        exact h d v
          ((VerificationKernel.Mechanics.Recovered.CompleteQuadraticCondition.finite_sector_iff d v r L
            hL.le).mpr hx))
      (n := 3) (by simp)
    refine ⟨σ, hσ, fun i => Lf i (1, 0), fun i => Lf i (0, 1), e, fun d v => ?_⟩
    have hdv := hid (d, v)
    rw [hf, hg] at hdv
    rw [hdv]
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    have hlin : Lf i (d, v) = d * Lf i (1, 0) + v * Lf i (0, 1) := by
      have hsum : ((d, v) : ℝ × ℝ) = d • ((1 : ℝ), (0 : ℝ)) + v • ((0 : ℝ), (1 : ℝ)) := by simp
      rw [hsum, map_add, map_smul, map_smul, smul_eq_mul, smul_eq_mul]
    rw [hlin]
    ring
  · rintro ⟨σ, hσ, p, q, e, hid⟩ d v hsec
    have hg0 := (VerificationKernel.Mechanics.Recovered.CompleteQuadraticCondition.finite_sector_iff d v r L
      hL.le).mp hsec
    rw [hid d v]
    have hsq : 0 ≤ ∑ i, (p i * d + q i * v + e i) ^ 2 :=
      Finset.sum_nonneg fun i _ => sq_nonneg _
    nlinarith [mul_nonneg hσ hg0]

end Certificate

/-! ### Sharpness of the hypotheses -/

section Sharpness

open AtlasWhitebox.Editing.IndefiniteNullConeControl

/-- Calabi's theorem fails on an infinite-dimensional space. On the space `ℕ →₀ ℝ` of finitely
supported sequences, `finslerCounterF` and `finslerCounterG` have no common nonzero zero, but no
real combination of them is positive definite. (`calabi` assumes `3 ≤ finrank ℝ V`, which forces
finite dimension.) -/
theorem calabi_fails_infinite_dim :
    ∃ f g : QuadraticForm ℝ (ℕ →₀ ℝ), (∀ x, f x = 0 → g x = 0 → x = 0) ∧
      ¬ ∃ a b : ℝ, (a • f + b • g).PosDef := by
  refine ⟨finslerCounterF, finslerCounterG, fun x hf hg => ?_, ?_⟩
  · by_contra hx
    have := finslerCounter_pos_on_null x hx hg
    rw [hf] at this
    exact lt_irrefl 0 this
  · rintro ⟨a, b, hpd⟩
    have hF1 : finslerCounterF (Finsupp.single 0 1) = 1 := by
      rw [finslerCounterF_apply, coordSum_single]
      norm_num
    have hG1 : finslerCounterG (Finsupp.single 0 1) = 0 := by
      simp [finslerCounterG, invWeightBilin_single]
    have h1 := hpd (Finsupp.single 0 1) (by simp)
    rw [QuadraticMap.add_apply, QuadraticMap.smul_apply, QuadraticMap.smul_apply, smul_eq_mul,
      smul_eq_mul, hF1, hG1] at h1
    have ha : 0 < a := by linarith
    refine finslerCounter_not_posDef (b / a) fun x hx => ?_
    have h2 := hpd x hx
    rw [QuadraticMap.add_apply, QuadraticMap.smul_apply, QuadraticMap.smul_apply, smul_eq_mul,
      smul_eq_mul] at h2
    rw [QuadraticMap.add_apply, QuadraticMap.smul_apply, smul_eq_mul]
    have e : finslerCounterF x + b / a * finslerCounterG x
        = (a * finslerCounterF x + b * finslerCounterG x) / a := by
      field_simp
    rw [e]
    exact div_pos h2 ha

/-- The rotation `(s 0, s 1) ↦ (s 1, -s 0)` on `EuclideanSpace ℝ (Fin 2)`. -/
noncomputable def rotOp : EuclideanSpace ℝ (Fin 2) →ₗ[ℝ] EuclideanSpace ℝ (Fin 2) where
  toFun x := WithLp.toLp 2 ![x 1, -x 0]
  map_add' x y := by
    ext i
    fin_cases i <;> simp
    ring
  map_smul' c x := by
    ext i
    fin_cases i <;> simp

/-- `⟪x, rotOp x⟫ = 0`. -/
theorem rotOp_inner_self (x : EuclideanSpace ℝ (Fin 2)) : inner ℝ x (rotOp x) = 0 := by
  rw [PiLp.inner_apply, Fin.sum_univ_two]
  simp [rotOp]
  ring

/-- Symmetry cannot be dropped from `trust_region_isMinOn_iff`. For the rotation `rotOp`, `g = 0`
and `κ = 0`, the readout `quadReadout rotOp 0 0` vanishes identically, so `xs = (1, 0)` minimizes
it on the closed unit ball; but no `μ` satisfies the conclusion of `trust_region_isMinOn_iff`, since
`rotOp xs = (0, -1)` is not a multiple of `xs`. -/
theorem trust_region_fails_without_symmetry :
    ∃ (A : EuclideanSpace ℝ (Fin 2) →ₗ[ℝ] EuclideanSpace ℝ (Fin 2)) (xs : EuclideanSpace ℝ (Fin 2)),
      ‖xs‖ ≤ 1 ∧ IsMinOn (quadReadout A 0 0) (Metric.closedBall 0 1) xs ∧
        ¬ ∃ μ : ℝ, 0 ≤ μ ∧ A xs + 0 = -(μ • xs) ∧ μ * (1 ^ 2 - ‖xs‖ ^ 2) = 0 ∧
          ∀ d, 0 ≤ inner ℝ d (A d) + μ * ‖d‖ ^ 2 := by
  refine ⟨rotOp, WithLp.toLp 2 ![1, 0], ?_, ?_, ?_⟩
  · rw [EuclideanSpace.norm_eq, Fin.sum_univ_two]
    simp
  · refine isMinOn_iff.mpr fun x _ => ?_
    simp [quadReadout, rotOp_inner_self]
  · rintro ⟨μ, -, hstat, -⟩
    have := congrArg (fun v : EuclideanSpace ℝ (Fin 2) => v 1) hstat
    simp [rotOp] at this

/-- The hypothesis `0 < r` of `quadReadout_ball_threshold_iff` cannot be relaxed to `r = 0`. On `ℝ`
with `A = 0`, `g = 1 / 2` and `κ = 0`, the readout is `x`, which is `0` on the one-point ball
`closedBall 0 0`; but `x + μ * x ^ 2` is negative at `x = -1 / (μ + 1)` for every `μ ≥ 0`. -/
theorem ball_threshold_fails_zero_radius :
    (∀ x ∈ Metric.closedBall (0 : ℝ) 0, (0 : ℝ) ≤ quadReadout (0 : ℝ →ₗ[ℝ] ℝ) (1 / 2) 0 x) ∧
      ¬ ∃ μ : ℝ, 0 ≤ μ ∧ ∀ x : ℝ,
        0 ≤ quadReadout (0 : ℝ →ₗ[ℝ] ℝ) (1 / 2) 0 x + μ * (‖x - 0‖ ^ 2 - 0 ^ 2) := by
  have hq : ∀ x : ℝ, quadReadout (0 : ℝ →ₗ[ℝ] ℝ) (1 / 2) 0 x = x := by
    intro x
    simp [quadReadout]
    ring
  refine ⟨fun x hx => ?_, ?_⟩
  · rw [Metric.mem_closedBall, dist_zero_right, norm_le_zero_iff] at hx
    rw [hq, hx]
  · rintro ⟨μ, hμ, h⟩
    have h1 := h (-1 / (μ + 1))
    rw [hq, sub_zero, Real.norm_eq_abs, sq_abs] at h1
    have hpos : 0 < μ + 1 := by linarith
    have e : -1 / (μ + 1) + μ * ((-1 / (μ + 1)) ^ 2 - 0 ^ 2) = -1 / (μ + 1) ^ 2 := by
      field_simp
      ring
    rw [e] at h1
    have : -1 / (μ + 1) ^ 2 < 0 := div_neg_of_neg_of_pos (by norm_num) (by positivity)
    linarith

/-- The hypothesis `0 < L` of `sector_certificate_complete` cannot be relaxed to `L = 0`. With
`L = r = 0` the sector is the line `v = 0`, on which `v` vanishes; but `v` has no certificate
`σ * ((v - 0) * (0 * d - (v - 0))) + ∑ i, (p i * d + q i * v + e i) ^ 2` with `σ ≥ 0`. -/
theorem sector_certificate_fails_zero_gain :
    (∀ d v : ℝ, (∃ k : ℝ, 0 ≤ k ∧ k ≤ 0 ∧ v = k * d + 0) →
        0 ≤ 0 * d ^ 2 + 0 * d * v + 0 * v ^ 2 + 0 * d + 1 * v + 0) ∧
      ¬ ∃ σ : ℝ, 0 ≤ σ ∧ ∃ p q e : Fin 3 → ℝ, ∀ d v : ℝ,
        0 * d ^ 2 + 0 * d * v + 0 * v ^ 2 + 0 * d + 1 * v + 0 =
          σ * ((v - 0) * (0 * d - (v - 0))) + ∑ i, (p i * d + q i * v + e i) ^ 2 := by
  refine ⟨fun d v ⟨k, hk0, hk, hv⟩ => ?_, ?_⟩
  · have : k = 0 := le_antisymm hk hk0
    subst this
    simp [hv]
  · rintro ⟨σ, hσ, p, q, e, h⟩
    have h1 := h 0 (-1 / (σ + 1))
    have hsq : 0 ≤ ∑ i, (p i * 0 + q i * (-1 / (σ + 1)) + e i) ^ 2 :=
      Finset.sum_nonneg fun i _ => sq_nonneg _
    have hpos : 0 < σ + 1 := by linarith
    have e1 : σ * ((-1 / (σ + 1) - 0) * (0 * 0 - (-1 / (σ + 1) - 0))) = -σ / (σ + 1) ^ 2 := by
      field_simp
      ring
    have e2 : 0 * (0 : ℝ) ^ 2 + 0 * 0 * (-1 / (σ + 1)) + 0 * (-1 / (σ + 1)) ^ 2 + 0 * 0
        + 1 * (-1 / (σ + 1)) + 0 = -(σ + 1) / (σ + 1) ^ 2 := by
      field_simp
      ring
    rw [e1, e2] at h1
    have : -(σ + 1) / (σ + 1) ^ 2 < -σ / (σ + 1) ^ 2 :=
      div_lt_div_of_pos_right (by linarith) (by positivity)
    linarith

/-- On a real vector space that is not finite-dimensional, finitely many linear functionals have a
common nonzero zero. -/
theorem exists_ne_zero_forall_eq_zero {V : Type*} [AddCommGroup V] [Module ℝ V]
    (hV : ¬ FiniteDimensional ℝ V) {m : ℕ} (L : Fin m → V →ₗ[ℝ] ℝ) :
    ∃ x : V, x ≠ 0 ∧ ∀ a, L a x = 0 := by
  by_contra hcon
  apply hV
  refine Module.Finite.of_injective (LinearMap.pi L) fun x y hxy => ?_
  by_contra hne
  apply hcon
  refine ⟨x - y, sub_ne_zero.mpr hne, fun a => ?_⟩
  have := congrFun hxy a
  rw [LinearMap.pi_apply, LinearMap.pi_apply] at this
  rw [map_sub, this, sub_self]

/-- The finite-dimension hypothesis of `one_constraint_certificate_complete` cannot be dropped. Let
`V` be a real vector space that is not finite-dimensional and `Q` a positive definite form on it.
Take `f = Q + 0 + 0` and the constraint `g = 0 + 0 + 1`. Then `g` has a Slater point and `f` is
nonnegative wherever `g` is, but no `lam ≥ 0` and finitely many affine squares give
`f x = lam * g x + ∑ a, (L a x + e a) ^ 2`. -/
theorem one_constraint_certificate_fails_of_not_finiteDimensional {V : Type*} [AddCommGroup V]
    [Module ℝ V] (hV : ¬ FiniteDimensional ℝ V) (Q : QuadraticForm ℝ V) (hQ : Q.PosDef) :
    (∃ x₀ : V, 0 < (0 : QuadraticForm ℝ V) x₀ + (0 : V →ₗ[ℝ] ℝ) x₀ + 1) ∧
      (∀ x : V, 0 ≤ (0 : QuadraticForm ℝ V) x + (0 : V →ₗ[ℝ] ℝ) x + 1 →
        0 ≤ Q x + (0 : V →ₗ[ℝ] ℝ) x + 0) ∧
      ¬ ∃ lam : ℝ, 0 ≤ lam ∧ ∃ (m : ℕ) (L : Fin m → V →ₗ[ℝ] ℝ) (e : Fin m → ℝ),
        ∀ x, Q x + (0 : V →ₗ[ℝ] ℝ) x + 0 =
          lam * ((0 : QuadraticForm ℝ V) x + (0 : V →ₗ[ℝ] ℝ) x + 1) + ∑ a, (L a x + e a) ^ 2 := by
  have hQnn : ∀ x, 0 ≤ Q x := fun x => by
    rcases eq_or_ne x 0 with rfl | hx
    · simp
    · exact (hQ x hx).le
  refine ⟨⟨0, by simp⟩, fun x _ => by simpa using hQnn x, ?_⟩
  rintro ⟨lam, hlam, m, L, e, hid⟩
  have hid' : ∀ x, Q x = lam + ∑ a, (L a x + e a) ^ 2 := fun x => by
    have := hid x
    simpa using this
  have h0 := hid' 0
  simp only [map_zero, zero_add] at h0
  have hsum : 0 ≤ ∑ a, e a ^ 2 := Finset.sum_nonneg fun a _ => sq_nonneg _
  have hlam0 : lam = 0 := by linarith
  have hs : ∑ a, e a ^ 2 = 0 := by linarith
  have he : ∀ a, e a = 0 := fun a =>
    pow_eq_zero_iff two_ne_zero |>.mp
      ((Finset.sum_eq_zero_iff_of_nonneg fun a _ => sq_nonneg (e a)).mp hs a (Finset.mem_univ a))
  obtain ⟨x, hx0, hLx⟩ := exists_ne_zero_forall_eq_zero hV L
  have hx := hid' x
  simp only [hLx, he, hlam0, add_zero, zero_add] at hx
  have hpos := hQ x hx0
  simp at hx
  linarith

/-- `ℕ →₀ ℝ` is not finite-dimensional over `ℝ`. -/
theorem not_finiteDimensional_finsupp_nat : ¬ FiniteDimensional ℝ (ℕ →₀ ℝ) := by
  intro h
  have := Module.rank_lt_aleph0 ℝ (ℕ →₀ ℝ)
  rw [rank_finsupp_self] at this
  simp at this

/-- The form `x ↦ x 0 * x 0 + finslerCounterG x` is positive definite on `ℕ →₀ ℝ`. -/
theorem finslerCounter_shift_posDef :
    (linMulLin (Finsupp.lapply 0) (Finsupp.lapply 0) + finslerCounterG :
      QuadraticForm ℝ (ℕ →₀ ℝ)).PosDef := by
  intro x hx
  rw [QuadraticMap.add_apply, linMulLin_apply]
  simp only [Finsupp.lapply_apply]
  have hG := finslerCounterG_nonneg x
  by_contra hle
  rw [not_lt] at hle
  have hG0 : finslerCounterG x = 0 := le_antisymm (by nlinarith [mul_self_nonneg (x 0)]) hG
  have hx0 : x 0 * x 0 = 0 := le_antisymm (by linarith) (mul_self_nonneg _)
  apply hx
  rw [finslerCounterG_eq_zero hG0, mul_self_eq_zero.mp hx0, Finsupp.single_zero]

/-- A positive definite form `Q` on `ℕ →₀ ℝ` such that for no `lam ≥ 0`, no finite family of linear
functionals `L a` and no reals `e a` does `Q x = lam + ∑ a, (L a x + e a) ^ 2` hold for all `x`. -/
theorem one_constraint_certificate_fails_infinite_dim :
    ∃ Q : QuadraticForm ℝ (ℕ →₀ ℝ), Q.PosDef ∧
      ¬ ∃ lam : ℝ, 0 ≤ lam ∧ ∃ (m : ℕ) (L : Fin m → (ℕ →₀ ℝ) →ₗ[ℝ] ℝ) (e : Fin m → ℝ),
        ∀ x, Q x = lam + ∑ a, (L a x + e a) ^ 2 := by
  refine ⟨_, finslerCounter_shift_posDef, ?_⟩
  rintro ⟨lam, hlam, m, L, e, hid⟩
  refine (one_constraint_certificate_fails_of_not_finiteDimensional
    not_finiteDimensional_finsupp_nat _ finslerCounter_shift_posDef).2.2
    ⟨lam, hlam, m, L, e, fun x => ?_⟩
  simpa using hid x

end Sharpness

end AtlasWhitebox.Editing.SProcedureCalabi
