import Mathlib
import VerificationKernel.Kernel.Consumer.DefiniteQuadraticPencil

/-!
# The S-procedure for one quadratic constraint: Yakubovich's S-lemma, Finsler's lemma and Yuan's alternative

Setting. `V` is a real vector space. Every quadratic object is a Mathlib quadratic form
`QuadraticForm ℝ V` (that is, `QuadraticMap ℝ V ℝ`). An inhomogeneous quadratic function is written
out as `x ↦ Q x + ℓ x + c` with `Q : QuadraticForm ℝ V`, `ℓ : V →ₗ[ℝ] ℝ` and `c : ℝ`. "Positive
definite" is `QuadraticMap.PosDef`: `0 < Q x` for every `x ≠ 0`.

## Main results

The engine is an elementary two-root inequality, `two_point_nonneg`: if `g x < 0 < g y` and `f` is
nonnegative at the two real zeros of `t ↦ g (x + t • y)`, then `0 ≤ g y * f x - f y * g x`. It
needs no convexity of the joint range (Dines) and no separation theorem.

Results on an arbitrary real vector space (no finiteness, no topology):

* `s_lemma_homogeneous`: if `0 < g x₀` for some `x₀`, then `0 ≤ g x → 0 ≤ f x` for all `x` iff
  `lam * g ≤ f` pointwise for some `lam ≥ 0`.
* `s_lemma` (Yakubovich's S-lemma): the same equivalence for inhomogeneous quadratic functions
  `Qf + ℓf + cf` and `Qg + ℓg + cg`, under a Slater point `0 < Qg x₀ + ℓg x₀ + cg`.
* `s_lemma_zero_gap`: zero duality gap for one quadratic constraint. If `γ ≤ f` on `{g ≥ 0}`,
  then `γ ≤ f - lam * g` on all of `V` for some `lam ≥ 0`.
* `finsler_nonstrict_of_indefinite`: if `g` takes both signs, then `0 ≤ f` on the zero set of
  `g` iff `0 ≤ f + μ * g` everywhere for some real `μ`.
* `yuan_nonstrict` (Yuan's lemma, non-strict form): at every `x`, `0 ≤ f x` or `0 ≤ g x`, iff
  `0 ≤ a * f + b * g` everywhere for some `a, b ≥ 0` with `a + b = 1`.

Results on a finite-dimensional real vector space:

* `finsler_lemma` (Finsler): `0 < f x` at every nonzero zero `x` of `g` iff `f + μ • g` is
  positive definite for some real `μ`.
* `yuan_alternative` (Yuan): at every nonzero `x`, `0 < f x` or `0 < g x`, iff `a • f + b • g`
  is positive definite for some `a, b ≥ 0`.
* `s_lemma_strict`: `0 < f x` at every nonzero `x` with `0 ≤ g x` iff `f - lam • g` is positive
  definite for some `lam ≥ 0`. No Slater point is assumed.

Sharpness witnesses:

* `s_lemma_slater_needed` (scalar form, `g = -x²`, `f = x`) and
  `s_lemma_homogeneous_slater_needed` (`g = -x₀²`, `f = x₀ x₁` on `ℝ × ℝ`): without a Slater point
  the S-lemma fails, in the inhomogeneous and in the homogeneous form.
* `s_procedure_two_constraints_lossy`: with two constraints `x ≥ 0` and `1 - x ≥ 0`, which have a
  common Slater point, `x - x² ≥ 0` holds on the feasible set but no certificate
  `l₁ x + l₂ (1 - x) ≤ x - x²` with `l₁, l₂ ≥ 0` exists.
* `finsler_nonstrict_fails`: for the semidefinite `g = x²` and `f = x y`, `f ≥ 0` on the zero set
  of `g`, but no `f + μ g` is nonnegative. So `finsler_nonstrict_of_indefinite` needs
  indefiniteness, and `finsler_lemma` needs its strict hypothesis.
* `yuan_fails_for_three_forms`: three forms on `ℝ × ℝ` such that one of them is positive at
  every nonzero point, while no real combination of the three is positive definite.
* `finsler_lemma_fails_infinite_dim`, `yuan_alternative_fails_infinite_dim` and
  `s_lemma_strict_fails_infinite_dim`: on the space `ℕ →₀ ℝ` of finitely supported sequences take
  `g x = ∑ i, (i : ℝ)⁻¹ * x i ^ 2` (`finslerCounterG`) and `f x = 2 * x 0 * ∑ i, x i - x 0 ^ 2`
  (`finslerCounterF`). Then the hypotheses of the three finite-dimensional statements hold and
  their conclusions fail.

## Method

`s_lemma_homogeneous` takes `lam = ⨅ (y : {y // 0 < g y}), f y / g y`; the two-root inequality
gives `f x / g x ≤ lam` when `g x < 0`. `s_lemma` homogenizes on `V × ℝ` (`homogenize`, with
`homogenize Q ℓ c (x, t) = Q x + ℓ x * t + c * t ^ 2`). The hypothesis transfers to the slices
`t ≠ 0` by scaling. It reaches the slice `t = 0` along the line through the Slater point
`(x₀, 1)` (`nonneg_of_slater_line`), using an elementary scalar limit
(`nonneg_of_forall_pos_quadratic`).

The finite-dimensional results transport `V` to `EuclideanSpace ℝ (Fin n)` by a linear
equivalence. There, a quadratic form is continuous (`quadForm_continuous`) and the unit sphere is
compact. This yields a uniform margin `ε ‖x‖² ≤ f x` on any closed cone on which `f` is positive
off the origin (`exists_pos_mul_norm_sq_le`), and a bound `|f x| ≤ M ‖x‖²`
(`exists_abs_le_mul_norm_sq`). Finsler's lemma then has two cases:

* `g` indefinite: apply `finsler_nonstrict_of_indefinite` to `f - ε ‖·‖²`.
* `g` semidefinite: use the compactness margin directly.

Yuan's alternative applies `s_lemma_homogeneous` to `(f - ε ‖·‖², -g)`. The non-strict
`yuan_nonstrict` applies it to `(f, -g)`, after extending `0 ≤ f` from `{g < 0}` to `{g ≤ 0}` along
a line (`nonneg_of_slater_line`); it needs no topology.

## References

* V. A. Yakubovich, S-procedure in nonlinear control theory, Vestnik Leningrad Univ. 1 (1971)
  62-77.
* P. Finsler, Über das Vorkommen definiter und semidefiniter Formen in Scharen quadratischer
  Formen, Comment. Math. Helv. 9 (1937) 188-192.
* Y. Yuan, On a subproblem of trust region algorithms for constrained optimization, Math.
  Programming 47 (1990) 53-63.
* L. L. Dines, On the mapping of quadratic forms, Bull. AMS 47 (1941) 494-498.
* I. Pólik and T. Terlaky, A survey of the S-lemma, SIAM Review 49 (2007) 371-418.

## Limits

* One constraint only. `s_procedure_two_constraints_lossy` shows that the linear S-procedure is
  not complete for two constraints.
* Without a Slater point, `s_lemma` and `s_lemma_homogeneous` fail (the two witnesses above).
  `s_lemma_strict` needs no Slater point, but it uses finite dimension.
* `finsler_lemma`, `yuan_alternative` and `s_lemma_strict` assume `FiniteDimensional ℝ V`, and the
  witnesses on `ℕ →₀ ℝ` show that this hypothesis cannot be dropped. The S-lemma statements,
  `finsler_nonstrict_of_indefinite` and `yuan_nonstrict` hold on every real vector space.
* The multipliers are shown to exist. They are not computed. Nothing here concerns the
  semidefinite-programming form of the certificates or sums-of-squares decompositions.
-/

set_option autoImplicit false

namespace AtlasWhitebox.Editing.SProcedureCalabi
open VerificationKernel.Foundations.Editing.SProcedureCalabi

open QuadraticMap

/-! ### The two-root inequality -/

/-- A scalar limit: if `0 ≤ A + s * B + s ^ 2 * C` for every `s > 0`, then `0 ≤ A`. -/
theorem nonneg_of_forall_pos_quadratic {A B C : ℝ}
    (h : ∀ s : ℝ, 0 < s → 0 ≤ A + s * B + s ^ 2 * C) : 0 ≤ A := by
  refine le_of_not_gt fun hA => ?_
  have hM : 0 < |B| + |C| + 1 := by positivity
  obtain ⟨s, hs0, hs1, hs2⟩ : ∃ s : ℝ, 0 < s ∧ s ≤ 1 ∧ s * (2 * (|B| + |C| + 1)) ≤ -A := by
    refine ⟨min 1 (-A / (2 * (|B| + |C| + 1))),
      lt_min one_pos (div_pos (by linarith) (by linarith)), min_le_left _ _, ?_⟩
    calc min 1 (-A / (2 * (|B| + |C| + 1))) * (2 * (|B| + |C| + 1))
        ≤ -A / (2 * (|B| + |C| + 1)) * (2 * (|B| + |C| + 1)) :=
          mul_le_mul_of_nonneg_right (min_le_right _ _) (by positivity)
      _ = -A := div_mul_cancel₀ _ (by positivity)
  have h1 := h s hs0
  have hB : s * B ≤ s * |B| := mul_le_mul_of_nonneg_left (le_abs_self B) hs0.le
  have hC : s ^ 2 * C ≤ s * |C| := by
    calc s ^ 2 * C ≤ s ^ 2 * |C| := mul_le_mul_of_nonneg_left (le_abs_self C) (sq_nonneg s)
      _ ≤ s * |C| := by
        have hss : s ^ 2 ≤ s := by nlinarith
        exact mul_le_mul_of_nonneg_right hss (abs_nonneg C)
  nlinarith

section General

variable {V : Type*} [AddCommGroup V] [Module ℝ V]

/-! ### The homogeneous S-lemma and the non-strict Finsler lemma -/

/-- Homogeneous S-lemma, on any real vector space. If `g` is positive somewhere, then `f` is
nonnegative wherever `g` is nonnegative iff `lam * g x ≤ f x` for all `x`, for some `lam ≥ 0`. -/
theorem s_lemma_homogeneous (f g : QuadraticForm ℝ V) (hslater : ∃ x₀, 0 < g x₀) :
    (∀ x, 0 ≤ g x → 0 ≤ f x) ↔ ∃ lam : ℝ, 0 ≤ lam ∧ ∀ x, lam * g x ≤ f x := by
  constructor
  · intro h
    obtain ⟨x₀, hx₀⟩ := hslater
    haveI : Nonempty {y : V // 0 < g y} := ⟨⟨x₀, hx₀⟩⟩
    have hbdd : BddBelow (Set.range fun y : {y : V // 0 < g y} => f y / g y) :=
      ⟨0, by rintro _ ⟨y, rfl⟩; exact div_nonneg (h y y.2.le) y.2.le⟩
    refine ⟨⨅ y : {y : V // 0 < g y}, f y / g y,
      le_ciInf fun y => div_nonneg (h y y.2.le) y.2.le, fun x => ?_⟩
    rcases lt_trichotomy (g x) 0 with hx | hx | hx
    · have hle : f x / g x ≤ ⨅ y : {y : V // 0 < g y}, f y / g y := by
        refine le_ciInf fun y => ?_
        have key := two_point_nonneg f g hx y.2 fun t ht => h _ ht.ge
        have hy := y.2
        have e : f y / g y - f x / g x = (g y * f x - f y * g x) / (-(g x) * g y) := by
          have := hx.ne
          have := hy.ne'
          field_simp
          ring
        have hden : 0 < -(g x) * g y := mul_pos (neg_pos.mpr hx) hy
        have : 0 ≤ f y / g y - f x / g x := by rw [e]; exact div_nonneg key hden.le
        linarith
      have := mul_le_mul_of_nonpos_right hle hx.le
      rw [div_mul_cancel₀ _ hx.ne] at this
      exact this
    · rw [hx, mul_zero]
      exact h x hx.ge
    · have hle : (⨅ y : {y : V // 0 < g y}, f y / g y) ≤ f x / g x := ciInf_le hbdd ⟨x, hx⟩
      have := mul_le_mul_of_nonneg_right hle hx.le
      rw [div_mul_cancel₀ _ hx.ne'] at this
      exact this
  · rintro ⟨lam, hlam, h⟩ x hx
    exact le_trans (mul_nonneg hlam hx) (h x)

/-! ### Yakubovich's S-lemma for inhomogeneous quadratic functions -/

/-- Closure along a direction `w` with `0 < G w`. Suppose `0 ≤ G z`, and suppose
`0 < G u → 0 ≤ F u` for every `u = z + s • w` with `s ≠ 0`. Then `0 ≤ F z`. -/
theorem nonneg_of_slater_line {W : Type*} [AddCommGroup W] [Module ℝ W]
    (F G : QuadraticForm ℝ W) {z w : W} (hw : 0 < G w) (hz : 0 ≤ G z)
    (h : ∀ s : ℝ, s ≠ 0 → 0 < G (z + s • w) → 0 ≤ F (z + s • w)) : 0 ≤ F z := by
  rcases le_total 0 (polar G z w) with hP | hP
  · refine nonneg_of_forall_pos_quadratic (B := polar F z w) (C := F w) fun s hs => ?_
    have hG : 0 < G (z + s • w) := by
      rw [quadForm_line]
      nlinarith [mul_nonneg hs.le hP, mul_pos (pow_pos hs 2) hw]
    have := h s hs.ne' hG
    rwa [quadForm_line] at this
  · refine nonneg_of_forall_pos_quadratic (B := -polar F z w) (C := F w) fun s hs => ?_
    have hG : 0 < G (z + (-s) • w) := by
      rw [quadForm_line, neg_sq]
      nlinarith [mul_nonneg hs.le (neg_nonneg.mpr hP), mul_pos (pow_pos hs 2) hw]
    have := h (-s) (neg_ne_zero.mpr hs.ne') hG
    rw [quadForm_line, neg_sq] at this
    linarith

/-- The homogenization of the quadratic function `x ↦ Q x + ℓ x + c`: the quadratic form
`(x, t) ↦ Q x + ℓ x * t + c * t ^ 2` on `V × ℝ`. -/
noncomputable def homogenize (Q : QuadraticForm ℝ V) (ℓ : V →ₗ[ℝ] ℝ) (c : ℝ) :
    QuadraticForm ℝ (V × ℝ) :=
  Q.comp (LinearMap.fst ℝ V ℝ) + linMulLin (ℓ.comp (LinearMap.fst ℝ V ℝ)) (LinearMap.snd ℝ V ℝ)
    + c • linMulLin (LinearMap.snd ℝ V ℝ) (LinearMap.snd ℝ V ℝ)

/-- Evaluation of the homogenization: `homogenize Q ℓ c (x, t) = Q x + ℓ x * t + c * t ^ 2`. -/
theorem homogenize_apply (Q : QuadraticForm ℝ V) (ℓ : V →ₗ[ℝ] ℝ) (c : ℝ) (x : V) (t : ℝ) :
    homogenize Q ℓ c (x, t) = Q x + ℓ x * t + c * t ^ 2 := by
  simp [homogenize, pow_two]

/-- On the slice `t = 1` the homogenization is the quadratic function itself. -/
theorem homogenize_apply_one (Q : QuadraticForm ℝ V) (ℓ : V →ₗ[ℝ] ℝ) (c : ℝ) (x : V) :
    homogenize Q ℓ c (x, 1) = Q x + ℓ x + c := by
  simp [homogenize_apply]

/-- On a slice `t ≠ 0`, `homogenize Q ℓ c (x, t) = t ^ 2 * (Q (t⁻¹ • x) + ℓ (t⁻¹ • x) + c)`. -/
theorem homogenize_apply_of_ne (Q : QuadraticForm ℝ V) (ℓ : V →ₗ[ℝ] ℝ) (c : ℝ) (x : V) {t : ℝ}
    (ht : t ≠ 0) :
    homogenize Q ℓ c (x, t) = t ^ 2 * (Q (t⁻¹ • x) + ℓ (t⁻¹ • x) + c) := by
  rw [homogenize_apply, QuadraticMap.map_smul, LinearMap.map_smul, smul_eq_mul, smul_eq_mul]
  field_simp

/-- Yakubovich's S-lemma, on any real vector space. Let `f = Qf + ℓf + cf` and
`g = Qg + ℓg + cg` be quadratic functions, and let `g` have a Slater point, `0 < g x₀`. Then
`f` is nonnegative wherever `g` is nonnegative iff `lam * g x ≤ f x` for all `x`, for some
`lam ≥ 0`. -/
theorem s_lemma (Qf Qg : QuadraticForm ℝ V) (ℓf ℓg : V →ₗ[ℝ] ℝ) (cf cg : ℝ)
    (hslater : ∃ x₀, 0 < Qg x₀ + ℓg x₀ + cg) :
    (∀ x, 0 ≤ Qg x + ℓg x + cg → 0 ≤ Qf x + ℓf x + cf) ↔
      ∃ lam : ℝ, 0 ≤ lam ∧ ∀ x, lam * (Qg x + ℓg x + cg) ≤ Qf x + ℓf x + cf := by
  constructor
  · intro h
    obtain ⟨x₀, hx₀⟩ := hslater
    have hG1 : 0 < homogenize Qg ℓg cg (x₀, 1) := by rwa [homogenize_apply_one]
    have hoff : ∀ z : V × ℝ, z.2 ≠ 0 → 0 ≤ homogenize Qg ℓg cg z →
        0 ≤ homogenize Qf ℓf cf z := by
      rintro ⟨x, t⟩ ht hG
      simp only at ht
      rw [homogenize_apply_of_ne _ _ _ _ ht] at hG ⊢
      have ht2 : 0 < t ^ 2 := by positivity
      exact mul_nonneg ht2.le (h _ ((mul_nonneg_iff_of_pos_left ht2).mp hG))
    have hall : ∀ z, 0 ≤ homogenize Qg ℓg cg z → 0 ≤ homogenize Qf ℓf cf z := by
      intro z hz
      by_cases ht : z.2 = 0
      · refine nonneg_of_slater_line _ _ hG1 hz fun s hs hGs => hoff _ ?_ hGs.le
        simp [ht, hs]
      · exact hoff z ht hz
    obtain ⟨lam, hlam, hle⟩ := (s_lemma_homogeneous _ _ ⟨_, hG1⟩).mp hall
    refine ⟨lam, hlam, fun x => ?_⟩
    have := hle (x, 1)
    rwa [homogenize_apply_one, homogenize_apply_one] at this
  · rintro ⟨lam, hlam, h⟩ x hx
    exact le_trans (mul_nonneg hlam hx) (h x)

/-- Zero duality gap for one quadratic constraint, on any real vector space. Under a Slater
point for `g`, if `γ ≤ f x` whenever `0 ≤ g x`, then `γ ≤ f x - lam * g x` for all `x`, for some
`lam ≥ 0`. -/
theorem s_lemma_zero_gap (Qf Qg : QuadraticForm ℝ V) (ℓf ℓg : V →ₗ[ℝ] ℝ) (cf cg : ℝ)
    (hslater : ∃ x₀, 0 < Qg x₀ + ℓg x₀ + cg) (γ : ℝ)
    (hγ : ∀ x, 0 ≤ Qg x + ℓg x + cg → γ ≤ Qf x + ℓf x + cf) :
    ∃ lam : ℝ, 0 ≤ lam ∧ ∀ x, γ ≤ Qf x + ℓf x + cf - lam * (Qg x + ℓg x + cg) := by
  obtain ⟨lam, hlam, h⟩ := (s_lemma Qf Qg ℓf ℓg (cf - γ) cg hslater).mp fun x hx => by
    linarith [hγ x hx]
  exact ⟨lam, hlam, fun x => by linarith [h x]⟩

/-! ### Yuan's lemma in its non-strict form -/

/-- One case of the non-strict Yuan lemma, on any real vector space. If at every `x` one of
`f x`, `g x` is nonnegative, and `g x₀ < 0` for some `x₀`, then `0 ≤ f x + lam * g x` for all `x`,
for some `lam ≥ 0`. -/
theorem yuan_nonstrict_aux (f g : QuadraticForm ℝ V) (h : ∀ x, 0 ≤ f x ∨ 0 ≤ g x)
    (hg : ∃ x₀, g x₀ < 0) : ∃ lam : ℝ, 0 ≤ lam ∧ ∀ x, 0 ≤ f x + lam * g x := by
  obtain ⟨x₀, hx₀⟩ := hg
  have hw : 0 < (-g) x₀ := by
    rw [QuadraticMap.neg_apply]
    linarith
  have hyp : ∀ x, 0 ≤ (-g) x → 0 ≤ f x := by
    intro x hx
    rw [QuadraticMap.neg_apply] at hx
    rcases (neg_nonneg.mp hx).lt_or_eq with hlt | heq
    · exact (h x).resolve_right (not_le.mpr hlt)
    · refine nonneg_of_slater_line f (-g) hw (by rw [QuadraticMap.neg_apply, heq, neg_zero])
        fun s _ hs => ?_
      rw [QuadraticMap.neg_apply] at hs
      exact (h _).resolve_right (not_le.mpr (by linarith))
  obtain ⟨lam, hlam, hle⟩ := (s_lemma_homogeneous f (-g) ⟨x₀, hw⟩).mp hyp
  refine ⟨lam, hlam, fun x => ?_⟩
  have := hle x
  rw [QuadraticMap.neg_apply] at this
  linarith

/-- Yuan's lemma in its non-strict form, on any real vector space. At every `x`, `f x` or `g x`
is nonnegative, iff `0 ≤ a * f x + b * g x` for all `x`, for some `a, b ≥ 0` with `a + b = 1`. -/
theorem yuan_nonstrict (f g : QuadraticForm ℝ V) :
    (∀ x, 0 ≤ f x ∨ 0 ≤ g x) ↔
      ∃ a b : ℝ, 0 ≤ a ∧ 0 ≤ b ∧ a + b = 1 ∧ ∀ x, 0 ≤ a * f x + b * g x := by
  constructor
  · intro h
    by_cases hg : ∃ x₀, g x₀ < 0
    · obtain ⟨lam, hlam, hle⟩ := yuan_nonstrict_aux f g h hg
      have h1 : 0 < 1 + lam := by linarith
      refine ⟨1 / (1 + lam), lam / (1 + lam), by positivity, by positivity, by field_simp,
        fun x => ?_⟩
      have e : 1 / (1 + lam) * f x + lam / (1 + lam) * g x = (f x + lam * g x) / (1 + lam) := by
        field_simp
      rw [e]
      exact div_nonneg (hle x) h1.le
    · by_cases hf : ∃ x₀, f x₀ < 0
      · obtain ⟨lam, hlam, hle⟩ := yuan_nonstrict_aux g f (fun x => (h x).symm) hf
        have h1 : 0 < 1 + lam := by linarith
        refine ⟨lam / (1 + lam), 1 / (1 + lam), by positivity, by positivity,
          by field_simp; ring, fun x => ?_⟩
        have e : lam / (1 + lam) * f x + 1 / (1 + lam) * g x
            = (g x + lam * f x) / (1 + lam) := by
          field_simp
          ring
        rw [e]
        exact div_nonneg (hle x) h1.le
      · refine ⟨1, 0, zero_le_one, le_refl 0, by norm_num, fun x => ?_⟩
        have := not_lt.mp fun h' => hf ⟨x, h'⟩
        linarith
  · rintro ⟨a, b, ha, hb, hab, h⟩ x
    by_contra hcon
    rw [not_or, not_le, not_le] at hcon
    have hx := h x
    rcases le_total (f x) (g x) with hfg | hfg
    · nlinarith [mul_le_mul_of_nonneg_left hfg ha]
    · nlinarith [mul_le_mul_of_nonneg_left hfg hb]

end General

/-! ### Compactness on a finite-dimensional inner product space -/

section InnerProduct

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

variable [FiniteDimensional ℝ E]

/-- One case of Yuan's alternative on a finite-dimensional real inner product space: if
`g x₀ < 0` for some `x₀`, then `f + μ • g` is positive definite for some `μ ≥ 0`. -/
theorem yuan_aux_core (f g : QuadraticForm ℝ E) (h : ∀ x, x ≠ 0 → 0 < f x ∨ 0 < g x)
    (hg : ∃ x₀, g x₀ < 0) : ∃ μ : ℝ, 0 ≤ μ ∧ (f + μ • g).PosDef := by
  obtain ⟨ε, hε, hεf⟩ := exists_pos_mul_norm_sq_le f (C := {x | g x ≤ 0})
    (isClosed_le (quadForm_continuous g) continuous_const)
    (fun x hx t => by
      simp only [Set.mem_setOf_eq, QuadraticMap.map_smul, smul_eq_mul] at hx ⊢
      exact mul_nonpos_of_nonneg_of_nonpos (mul_self_nonneg t) hx)
    (fun x hx hx0 => (h x hx0).resolve_right (not_lt.mpr hx))
  obtain ⟨x₀, hx₀⟩ := hg
  obtain ⟨lam, hlam, hle⟩ := (s_lemma_homogeneous (f - ε • normSqForm) (-g)
    ⟨x₀, by rw [QuadraticMap.neg_apply]; linarith⟩).mp (fun x hx => by
      rw [QuadraticMap.neg_apply] at hx
      rw [QuadraticMap.sub_apply, QuadraticMap.smul_apply, smul_eq_mul, normSqForm_apply]
      have := hεf x (show g x ≤ 0 by linarith)
      linarith)
  refine ⟨lam, hlam, fun x hx0 => ?_⟩
  have h1 := hle x
  rw [QuadraticMap.sub_apply, QuadraticMap.smul_apply, QuadraticMap.neg_apply, smul_eq_mul,
    normSqForm_apply] at h1
  rw [QuadraticMap.add_apply, QuadraticMap.smul_apply, smul_eq_mul]
  have : 0 < ‖x‖ ^ 2 := by
    have := norm_pos_iff.mpr hx0
    positivity
  nlinarith

/-- Yuan's alternative (forward direction) on a finite-dimensional real inner product space. -/
theorem yuan_core (f g : QuadraticForm ℝ E) (h : ∀ x, x ≠ 0 → 0 < f x ∨ 0 < g x) :
    ∃ a b : ℝ, 0 ≤ a ∧ 0 ≤ b ∧ (a • f + b • g).PosDef := by
  by_cases hg : ∃ x₀, g x₀ < 0
  · obtain ⟨μ, hμ, hpd⟩ := yuan_aux_core f g h hg
    refine ⟨1, μ, zero_le_one, hμ, fun x hx => ?_⟩
    have := hpd x hx
    rw [QuadraticMap.add_apply, QuadraticMap.smul_apply, smul_eq_mul] at this
    rw [QuadraticMap.add_apply, QuadraticMap.smul_apply, QuadraticMap.smul_apply, smul_eq_mul,
      smul_eq_mul]
    linarith
  · by_cases hf : ∃ x₀, f x₀ < 0
    · obtain ⟨μ, hμ, hpd⟩ := yuan_aux_core g f (fun x hx => (h x hx).symm) hf
      refine ⟨μ, 1, hμ, zero_le_one, fun x hx => ?_⟩
      have := hpd x hx
      rw [QuadraticMap.add_apply, QuadraticMap.smul_apply, smul_eq_mul] at this
      rw [QuadraticMap.add_apply, QuadraticMap.smul_apply, QuadraticMap.smul_apply, smul_eq_mul,
        smul_eq_mul]
      linarith
    · refine ⟨1, 1, zero_le_one, zero_le_one, fun x hx => ?_⟩
      have hf' : 0 ≤ f x := not_lt.mp fun h' => hf ⟨x, h'⟩
      have hg' : 0 ≤ g x := not_lt.mp fun h' => hg ⟨x, h'⟩
      rw [QuadraticMap.add_apply, QuadraticMap.smul_apply, QuadraticMap.smul_apply, smul_eq_mul,
        smul_eq_mul]
      rcases h x hx with h1 | h1 <;> linarith

end InnerProduct

/-! ### Finsler's lemma, Yuan's alternative and the strict S-lemma in finite dimension -/

section FiniteDimensional

variable {V : Type*} [AddCommGroup V] [Module ℝ V] [FiniteDimensional ℝ V]

/-- Yuan's alternative, on a finite-dimensional real vector space. At every nonzero `x`, `f x` or
`g x` is positive, iff `a • f + b • g` is positive definite for some `a, b ≥ 0`. -/
theorem yuan_alternative (f g : QuadraticForm ℝ V) :
    (∀ x, x ≠ 0 → 0 < f x ∨ 0 < g x) ↔ ∃ a b : ℝ, 0 ≤ a ∧ 0 ≤ b ∧ (a • f + b • g).PosDef := by
  constructor
  · intro h
    let e : V ≃ₗ[ℝ] EuclideanSpace ℝ (Fin (Module.finrank ℝ V)) :=
      LinearEquiv.ofFinrankEq _ _ (by simp)
    obtain ⟨a, b, ha, hb, hpd⟩ := yuan_core (f.comp e.symm.toLinearMap)
      (g.comp e.symm.toLinearMap) (fun y hy => h _ (by simpa using hy))
    refine ⟨a, b, ha, hb, fun x hx => ?_⟩
    have := hpd (e x) (by simpa using hx)
    simpa using this
  · rintro ⟨a, b, ha, hb, hpd⟩ x hx
    have h1 := hpd x hx
    rw [QuadraticMap.add_apply, QuadraticMap.smul_apply, QuadraticMap.smul_apply, smul_eq_mul,
      smul_eq_mul] at h1
    by_contra hcon
    rw [not_or, not_lt, not_lt] at hcon
    nlinarith [mul_nonpos_of_nonneg_of_nonpos ha hcon.1, mul_nonpos_of_nonneg_of_nonpos hb hcon.2]

/-- Strict S-lemma, on a finite-dimensional real vector space, with no Slater point. `f` is
positive at every nonzero `x` with `0 ≤ g x` iff `f - lam • g` is positive definite for some
`lam ≥ 0`. -/
theorem s_lemma_strict (f g : QuadraticForm ℝ V) :
    (∀ x, x ≠ 0 → 0 ≤ g x → 0 < f x) ↔ ∃ lam : ℝ, 0 ≤ lam ∧ (f - lam • g).PosDef := by
  constructor
  · intro h
    by_cases hs : ∃ x₀, 0 < g x₀
    · obtain ⟨x₀, hx₀⟩ := hs
      obtain ⟨a, b, ha, hb, hpd⟩ := (yuan_alternative f (-g)).mp fun x hx => by
        by_cases hgx : 0 ≤ g x
        · exact Or.inl (h x hx hgx)
        · right
          rw [QuadraticMap.neg_apply]
          linarith [not_le.mp hgx]
      have hx₀0 : x₀ ≠ 0 := by
        rintro rfl
        simp at hx₀
      have ha0 : 0 < a := by
        rcases ha.lt_or_eq with ha' | ha'
        · exact ha'
        · exfalso
          have := hpd x₀ hx₀0
          rw [← ha', QuadraticMap.add_apply, QuadraticMap.smul_apply, QuadraticMap.smul_apply,
            QuadraticMap.neg_apply, smul_eq_mul, smul_eq_mul, zero_mul, zero_add] at this
          nlinarith [mul_nonneg hb hx₀.le]
      refine ⟨b / a, div_nonneg hb ha, fun x hx => ?_⟩
      have h1 := hpd x hx
      rw [QuadraticMap.add_apply, QuadraticMap.smul_apply, QuadraticMap.smul_apply,
        QuadraticMap.neg_apply, smul_eq_mul, smul_eq_mul] at h1
      rw [QuadraticMap.sub_apply, QuadraticMap.smul_apply, smul_eq_mul]
      have e : f x - b / a * g x = (a * f x + b * -g x) / a := by
        field_simp
        ring
      rw [e]
      exact div_pos h1 ha0
    · have hg : ∀ x, g x ≤ 0 := fun x => not_lt.mp fun h' => hs ⟨x, h'⟩
      obtain ⟨μ, hμ⟩ := (finsler_lemma f g).mp fun x hx hgx => h x hx hgx.ge
      refine ⟨max (-μ) 0, le_max_right _ _, fun x hx => ?_⟩
      have h1 := hμ x hx
      rw [QuadraticMap.add_apply, QuadraticMap.smul_apply, smul_eq_mul] at h1
      rw [QuadraticMap.sub_apply, QuadraticMap.smul_apply, smul_eq_mul]
      have hm : -μ ≤ max (-μ) 0 := le_max_left _ _
      nlinarith [hg x]
  · rintro ⟨lam, hlam, hpd⟩ x hx hgx
    have h1 := hpd x hx
    rw [QuadraticMap.sub_apply, QuadraticMap.smul_apply, smul_eq_mul] at h1
    nlinarith [mul_nonneg hlam hgx]

end FiniteDimensional

/-! ### Sharpness witnesses -/

/-- Without a Slater point the S-lemma fails. For `g x = -x ^ 2` and `f x = x` on `ℝ`, `f` is
nonnegative wherever `g` is (only at `x = 0`), but no `lam ≥ 0` gives `lam * g ≤ f`. -/
theorem s_lemma_slater_needed :
    (∀ x : ℝ, 0 ≤ -x ^ 2 → 0 ≤ x) ∧ ¬ ∃ lam : ℝ, 0 ≤ lam ∧ ∀ x : ℝ, lam * (-x ^ 2) ≤ x := by
  refine ⟨fun x hx => ?_, ?_⟩
  · have : x = 0 := by nlinarith [sq_nonneg x]
    simp [this]
  · rintro ⟨lam, hlam, h⟩
    have h1 := h (-1 / (lam + 1))
    have hpos : 0 < lam + 1 := by linarith
    have : lam * (-(-1 / (lam + 1)) ^ 2) = -lam / (lam + 1) ^ 2 := by field_simp
    rw [this, div_le_div_iff₀ (by positivity) hpos] at h1
    nlinarith

/-- Without a Slater point the homogeneous S-lemma fails. On `ℝ × ℝ` take `g (u, v) = -u ^ 2` and
`f (u, v) = u * v`: `f` is nonnegative wherever `g` is, but no `lam ≥ 0` gives `lam * g ≤ f`. -/
theorem s_lemma_homogeneous_slater_needed :
    ∃ f g : QuadraticForm ℝ (ℝ × ℝ), (∀ x, 0 ≤ g x → 0 ≤ f x) ∧
      ¬ ∃ lam : ℝ, 0 ≤ lam ∧ ∀ x, lam * g x ≤ f x := by
  refine ⟨linMulLin (LinearMap.fst ℝ ℝ ℝ) (LinearMap.snd ℝ ℝ ℝ),
    -linMulLin (LinearMap.fst ℝ ℝ ℝ) (LinearMap.fst ℝ ℝ ℝ), fun x hx => ?_, ?_⟩
  · rw [QuadraticMap.neg_apply, linMulLin_apply] at hx
    rw [linMulLin_apply]
    have h0 : x.1 = 0 := mul_self_eq_zero.mp
      (le_antisymm (by simpa using hx) (mul_self_nonneg _))
    simp [h0]
  · rintro ⟨lam, hlam, h⟩
    have h1 := h (1, -lam - 1)
    rw [QuadraticMap.neg_apply, linMulLin_apply, linMulLin_apply] at h1
    simp only [LinearMap.fst_apply, LinearMap.snd_apply] at h1
    linarith

/-- With two constraints the linear S-procedure is lossy, even with a common Slater point. The
constraints `x ≥ 0` and `1 - x ≥ 0` hold strictly at `x = 1/2`, and `x - x ^ 2 ≥ 0` on the
feasible set, but no `l₁, l₂ ≥ 0` give `l₁ * x + l₂ * (1 - x) ≤ x - x ^ 2` for all `x`. -/
theorem s_procedure_two_constraints_lossy :
    (∃ x₀ : ℝ, 0 < x₀ ∧ 0 < 1 - x₀) ∧ (∀ x : ℝ, 0 ≤ x → 0 ≤ 1 - x → 0 ≤ x - x ^ 2) ∧
      ¬ ∃ l₁ l₂ : ℝ, 0 ≤ l₁ ∧ 0 ≤ l₂ ∧ ∀ x : ℝ, l₁ * x + l₂ * (1 - x) ≤ x - x ^ 2 := by
  refine ⟨⟨1 / 2, by norm_num, by norm_num⟩, fun x h0 h1 => by nlinarith, ?_⟩
  rintro ⟨l₁, l₂, h1, h2, h⟩
  have := h (l₁ + l₂ + 2)
  nlinarith

/-- The strict hypothesis of Finsler's lemma cannot be relaxed to `0 ≤ f` on the zero set of a
semidefinite `g`. For `g (x, y) = x ^ 2` and `f (x, y) = x * y`, `f = 0` on the zero set of `g`,
but `x * y + μ * x ^ 2` takes a negative value for every real `μ`. -/
theorem finsler_nonstrict_fails :
    (∀ x y : ℝ, x ^ 2 = 0 → 0 ≤ x * y) ∧ ¬ ∃ μ : ℝ, ∀ x y : ℝ, 0 ≤ x * y + μ * x ^ 2 := by
  refine ⟨fun x y h => ?_, ?_⟩
  · have : x = 0 := by simpa using h
    simp [this]
  · rintro ⟨μ, h⟩
    have := h 1 (-μ - 1)
    nlinarith

/-- Yuan's alternative is a statement about two forms. On `ℝ × ℝ` take
`f₁ = v ^ 2 - u ^ 2`, `f₂ = 3 u ^ 2 - 3 v ^ 2 - 8 u v` and `f₃ = 3 u ^ 2 - 3 v ^ 2 + 8 u v`. At every
nonzero point one of them is positive, but no real combination `a • f₁ + b • f₂ + c • f₃` is
positive definite, since each combination takes opposite values at `(1, 0)` and `(0, 1)`. -/
theorem yuan_fails_for_three_forms :
    ∃ f₁ f₂ f₃ : QuadraticForm ℝ (ℝ × ℝ), (∀ x, x ≠ 0 → 0 < f₁ x ∨ 0 < f₂ x ∨ 0 < f₃ x) ∧
      ¬ ∃ a b c : ℝ, (a • f₁ + b • f₂ + c • f₃).PosDef := by
  let p : QuadraticForm ℝ (ℝ × ℝ) := linMulLin (LinearMap.fst ℝ ℝ ℝ) (LinearMap.fst ℝ ℝ ℝ)
  let q : QuadraticForm ℝ (ℝ × ℝ) := linMulLin (LinearMap.snd ℝ ℝ ℝ) (LinearMap.snd ℝ ℝ ℝ)
  let r : QuadraticForm ℝ (ℝ × ℝ) := linMulLin (LinearMap.fst ℝ ℝ ℝ) (LinearMap.snd ℝ ℝ ℝ)
  have hp : ∀ u v : ℝ, p (u, v) = u * u := fun _ _ => rfl
  have hq : ∀ u v : ℝ, q (u, v) = v * v := fun _ _ => rfl
  have hr : ∀ u v : ℝ, r (u, v) = u * v := fun _ _ => rfl
  refine ⟨q - p, (3 : ℝ) • p - (3 : ℝ) • q - (8 : ℝ) • r, (3 : ℝ) • p - (3 : ℝ) • q + (8 : ℝ) • r,
    ?_, ?_⟩
  · rintro ⟨u, v⟩ hx
    simp only [QuadraticMap.sub_apply, QuadraticMap.add_apply, QuadraticMap.smul_apply, hp, hq,
      hr, smul_eq_mul]
    by_contra hcon
    simp only [not_or, not_lt] at hcon
    obtain ⟨h1, h2, h3⟩ := hcon
    have huv : u * u = v * v := by linarith
    have hr0 : u * v = 0 := by nlinarith
    have h4 : (u * u) * (u * u) = 0 := by
      calc (u * u) * (u * u) = (u * u) * (v * v) := by rw [huv]
        _ = (u * v) * (u * v) := by ring
        _ = 0 := by rw [hr0, mul_zero]
    have hu : u = 0 := mul_self_eq_zero.mp (mul_self_eq_zero.mp h4)
    have hv : v = 0 := mul_self_eq_zero.mp (by rw [← huv, hu, mul_zero])
    exact hx (by rw [hu, hv]; rfl)
  · rintro ⟨a, b, c, hpd⟩
    have h1 := hpd (1, 0) (by simp)
    have h2 := hpd (0, 1) (by simp)
    simp only [QuadraticMap.sub_apply, QuadraticMap.add_apply, QuadraticMap.smul_apply, hp, hq,
      hr, smul_eq_mul] at h1 h2
    nlinarith

/-! ### Finite dimension cannot be dropped

On the space `ℕ →₀ ℝ` of finitely supported real sequences take
`g x = ∑ i, (i : ℝ)⁻¹ * x i ^ 2` (the term `i = 0` vanishes, since `(0 : ℝ)⁻¹ = 0` in Lean) and
`f x = 2 * x 0 * ∑ i, x i - x 0 ^ 2 = x 0 ^ 2 + 2 * x 0 * ∑ (i ≥ 1), x i`. The zero set of `g` is the line
through the first basis vector, where `f` is positive. But `f + μ • g` is not positive definite
for any real `μ`: it equals `μ` at the second basis vector, and `μ / n - 1` at `e₀ - eₙ`. -/

/-- The bilinear form `(x, y) ↦ ∑ i, (i : ℝ)⁻¹ * x i * y i` on `ℕ →₀ ℝ`. -/
noncomputable def invWeightBilin : (ℕ →₀ ℝ) →ₗ[ℝ] (ℕ →₀ ℝ) →ₗ[ℝ] ℝ :=
  Finsupp.lsum ℝ fun i => LinearMap.smulRight LinearMap.id (((i : ℝ)⁻¹) • Finsupp.lapply i)

/-- `invWeightBilin (single i a) y = a * ((i : ℝ)⁻¹ * y i)`. -/
theorem invWeightBilin_single (i : ℕ) (a : ℝ) (y : ℕ →₀ ℝ) :
    invWeightBilin (Finsupp.single i a) y = a * ((i : ℝ)⁻¹ * y i) := by
  simp [invWeightBilin]

/-- `invWeightBilin x y` as a finite sum over the support of `x`. -/
theorem invWeightBilin_apply (x y : ℕ →₀ ℝ) :
    invWeightBilin x y = x.sum fun i a => a * ((i : ℝ)⁻¹ * y i) := by
  simp [invWeightBilin, Finsupp.lsum_apply, Finsupp.sum]

/-- The coordinate sum `x ↦ ∑ i, x i` on `ℕ →₀ ℝ`. -/
noncomputable def coordSum : (ℕ →₀ ℝ) →ₗ[ℝ] ℝ := Finsupp.lsum ℝ fun _ => LinearMap.id

/-- `coordSum (single i a) = a`. -/
theorem coordSum_single (i : ℕ) (a : ℝ) : coordSum (Finsupp.single i a) = a := by
  simp [coordSum]

/-- The constraint form `x ↦ ∑ i, (i : ℝ)⁻¹ * x i ^ 2` of the infinite-dimensional witness. -/
noncomputable def finslerCounterG : QuadraticForm ℝ (ℕ →₀ ℝ) :=
  LinearMap.BilinMap.toQuadraticMap invWeightBilin

/-- The objective form `x ↦ 2 * x 0 * ∑ i, x i - x 0 ^ 2` of the infinite-dimensional witness. -/
noncomputable def finslerCounterF : QuadraticForm ℝ (ℕ →₀ ℝ) :=
  (2 : ℝ) • linMulLin (Finsupp.lapply 0) coordSum - linMulLin (Finsupp.lapply 0) (Finsupp.lapply 0)

/-- Evaluation of `finslerCounterF`. -/
theorem finslerCounterF_apply (x : ℕ →₀ ℝ) :
    finslerCounterF x = 2 * (x 0 * coordSum x) - x 0 * x 0 := by
  simp [finslerCounterF]

/-- Evaluation of `finslerCounterG` as a finite sum over the support. -/
theorem finslerCounterG_apply (x : ℕ →₀ ℝ) :
    finslerCounterG x = x.sum fun i a => a * ((i : ℝ)⁻¹ * x i) :=
  invWeightBilin_apply x x

/-- Each summand of `finslerCounterG x` is nonnegative. -/
theorem finslerCounterG_term_nonneg (x : ℕ →₀ ℝ) (i : ℕ) : 0 ≤ x i * ((i : ℝ)⁻¹ * x i) := by
  have : 0 ≤ (i : ℝ)⁻¹ := by positivity
  nlinarith [mul_self_nonneg (x i)]

/-- `finslerCounterG` is positive semidefinite. -/
theorem finslerCounterG_nonneg (x : ℕ →₀ ℝ) : 0 ≤ finslerCounterG x := by
  rw [finslerCounterG_apply]
  exact Finset.sum_nonneg fun i _ => finslerCounterG_term_nonneg x i

/-- The zero set of `finslerCounterG` is the line through the first basis vector. -/
theorem finslerCounterG_eq_zero {x : ℕ →₀ ℝ} (h : finslerCounterG x = 0) :
    x = Finsupp.single 0 (x 0) := by
  rw [finslerCounterG_apply, Finsupp.sum] at h
  have hterm :=
    (Finset.sum_eq_zero_iff_of_nonneg fun i _ => finslerCounterG_term_nonneg x i).mp h
  ext i
  by_cases hi : i = 0
  · subst hi
    simp
  · rw [Finsupp.single_apply, if_neg (Ne.symm hi)]
    by_contra hxi
    have hi' : (i : ℝ)⁻¹ ≠ 0 := inv_ne_zero (Nat.cast_ne_zero.mpr hi)
    exact mul_ne_zero hxi (mul_ne_zero hi' hxi) (hterm i (Finsupp.mem_support_iff.mpr hxi))

/-- `finslerCounterF` is positive at every nonzero zero of `finslerCounterG`. -/
theorem finslerCounter_pos_on_null (x : ℕ →₀ ℝ) (hx : x ≠ 0) (hg : finslerCounterG x = 0) :
    0 < finslerCounterF x := by
  have hx' := finslerCounterG_eq_zero hg
  have h0 : x 0 ≠ 0 := by
    intro h
    apply hx
    rw [hx', h, Finsupp.single_zero]
  rw [hx', finslerCounterF_apply, coordSum_single, Finsupp.single_eq_same]
  have := mul_self_pos.mpr h0
  linarith

/-- No member `finslerCounterF + μ • finslerCounterG` of the pencil is positive definite. -/
theorem finslerCounter_not_posDef (μ : ℝ) : ¬ (finslerCounterF + μ • finslerCounterG).PosDef := by
  intro hpd
  rcases le_or_gt μ 0 with hμ | hμ
  · have h1 := hpd (Finsupp.single 1 1) (by simp)
    rw [QuadraticMap.add_apply, QuadraticMap.smul_apply, smul_eq_mul, finslerCounterF_apply] at h1
    have hG : finslerCounterG (Finsupp.single 1 1) = 1 := by
      simp [finslerCounterG, invWeightBilin_single]
    rw [hG] at h1
    simp at h1
    linarith
  · obtain ⟨n, hn⟩ := exists_nat_gt μ
    have hn0 : n ≠ 0 := by
      rintro rfl
      simp at hn
      linarith
    have hnpos : (0 : ℝ) < n := by exact_mod_cast Nat.pos_of_ne_zero hn0
    have hx0 : Finsupp.single 0 (1 : ℝ) - Finsupp.single n 1 ≠ 0 := by
      intro h
      have := congrArg (fun y : ℕ →₀ ℝ => y 0) h
      simp [Ne.symm hn0] at this
    have hF : finslerCounterF (Finsupp.single 0 (1 : ℝ) - Finsupp.single n 1) = -1 := by
      rw [finslerCounterF_apply, map_sub, coordSum_single, coordSum_single]
      simp [Ne.symm hn0]
    have hG : finslerCounterG (Finsupp.single 0 (1 : ℝ) - Finsupp.single n 1) = (n : ℝ)⁻¹ := by
      simp [finslerCounterG, invWeightBilin_single, hn0, Ne.symm hn0]
    have h1 := hpd _ hx0
    rw [QuadraticMap.add_apply, QuadraticMap.smul_apply, smul_eq_mul, hF, hG] at h1
    have : μ * (n : ℝ)⁻¹ < 1 := by
      rw [← div_eq_mul_inv, div_lt_one hnpos]
      exact hn
    linarith

/-- Finsler's lemma fails on the infinite-dimensional space `ℕ →₀ ℝ`. -/
theorem finsler_lemma_fails_infinite_dim :
    ∃ f g : QuadraticForm ℝ (ℕ →₀ ℝ), (∀ x, x ≠ 0 → g x = 0 → 0 < f x) ∧
      ¬ ∃ μ : ℝ, (f + μ • g).PosDef :=
  ⟨finslerCounterF, finslerCounterG, finslerCounter_pos_on_null,
    fun ⟨μ, hμ⟩ => finslerCounter_not_posDef μ hμ⟩

/-- Yuan's alternative fails on the infinite-dimensional space `ℕ →₀ ℝ`. -/
theorem yuan_alternative_fails_infinite_dim :
    ∃ f g : QuadraticForm ℝ (ℕ →₀ ℝ), (∀ x, x ≠ 0 → 0 < f x ∨ 0 < g x) ∧
      ¬ ∃ a b : ℝ, 0 ≤ a ∧ 0 ≤ b ∧ (a • f + b • g).PosDef := by
  refine ⟨finslerCounterF, finslerCounterG, fun x hx => ?_, ?_⟩
  · rcases (finslerCounterG_nonneg x).lt_or_eq with h | h
    · exact Or.inr h
    · exact Or.inl (finslerCounter_pos_on_null x hx h.symm)
  · rintro ⟨a, b, ha, hb, hpd⟩
    rcases ha.lt_or_eq with ha' | ha'
    · refine finslerCounter_not_posDef (b / a) fun x hx => ?_
      have h1 := hpd x hx
      rw [QuadraticMap.add_apply, QuadraticMap.smul_apply, QuadraticMap.smul_apply, smul_eq_mul,
        smul_eq_mul] at h1
      rw [QuadraticMap.add_apply, QuadraticMap.smul_apply, smul_eq_mul]
      have e : finslerCounterF x + b / a * finslerCounterG x
          = (a * finslerCounterF x + b * finslerCounterG x) / a := by
        field_simp
      rw [e]
      exact div_pos h1 ha'
    · have h1 := hpd (Finsupp.single 0 1) (by simp)
      have hG : finslerCounterG (Finsupp.single 0 1) = 0 := by
        simp [finslerCounterG, invWeightBilin_single]
      rw [QuadraticMap.add_apply, QuadraticMap.smul_apply, QuadraticMap.smul_apply, smul_eq_mul,
        smul_eq_mul, hG, ← ha'] at h1
      simp at h1

/-- The strict S-lemma fails on the infinite-dimensional space `ℕ →₀ ℝ`. -/
theorem s_lemma_strict_fails_infinite_dim :
    ∃ f g : QuadraticForm ℝ (ℕ →₀ ℝ), (∀ x, x ≠ 0 → 0 ≤ g x → 0 < f x) ∧
      ¬ ∃ lam : ℝ, 0 ≤ lam ∧ (f - lam • g).PosDef := by
  refine ⟨finslerCounterF, -finslerCounterG, fun x hx hgx => ?_, ?_⟩
  · rw [QuadraticMap.neg_apply] at hgx
    exact finslerCounter_pos_on_null x hx
      (le_antisymm (by linarith) (finslerCounterG_nonneg x))
  · rintro ⟨lam, -, hpd⟩
    refine finslerCounter_not_posDef lam fun x hx => ?_
    have h1 := hpd x hx
    rw [QuadraticMap.sub_apply, QuadraticMap.smul_apply, QuadraticMap.neg_apply,
      smul_eq_mul] at h1
    rw [QuadraticMap.add_apply, QuadraticMap.smul_apply, smul_eq_mul]
    linarith

end AtlasWhitebox.Editing.SProcedureCalabi
