import Mathlib
import AtlasWhitebox.DecisionContracts.ReadoutConvexity.ShellLipschitzAndDominance
import VerificationKernel.Kernel.Decisions.EditGauge
import AtlasWhitebox.Editing.PostTrainingSwiGLUDiffDecomposition

/-!
# Sharp Dunkl–Williams Law for RMSNorm with `ε` and Depth-Uniform Pre-RMSNorm Damping

Machine-checked, `0 sorry`, standard axioms only (`propext`, `Classical.choice`, `Quot.sound`); NO DATA / `law` extent.

**Literature.** Dunkl & Williams (*Amer. Math. Monthly* 71, 1964) and Kirk & Smiley (*ibid.*, 1964):
in a real inner-product space `‖x/‖x‖ - y/‖y‖‖ ≤ 2‖x - y‖/(‖x‖ + ‖y‖)`, with `2` optimal. RMSNorm is
Zhang & Sennrich (NeurIPS 2019); the pre-LN residual form is Xiong et al. (ICML 2020); Lipschitz
analyses of normalization layers include Kim, Papamakarios & Mnih (ICML 2021). The `ε`-regularized
two-point law below appears not to be formalized elsewhere.

**Results** (`σ(x) = √(ε + ‖x‖²/D)` is `normScale`, `ν(x) = σ(x)⁻¹ • x` is `normVec`):
1. `dw_core`, `radial_dunkl_williams`: `‖a⁻¹x - b⁻¹y‖ ≤ 2‖x - y‖/(a + b)` whenever the scales are
   co-monotone with the normalized radii; hence Dunkl–Williams for every radial map `x ↦ x/s(‖x‖)`
   with `s` and `r/s(r)` nondecreasing (e.g. `dw_shifted_norm_projection` for `x/(‖x‖ + c)`).
2. `dw_exact_two_point_identity_and_radial_damping`: `‖νx - νy‖² = (g‖x‖ - g‖y‖)² + 2(‖x‖‖y‖ - ⟪x,y⟫)/(σxσy)`,
   the exact radial gap of `g(t) = t/σ(t)`, and radial damping by `ε/min σ³`.
3. `dw_normVec_dunkl_williams` (headline): `‖νx - νy‖ ≤ 2‖x - y‖/(σx + σy)`, an equality on every
   sphere (`dw_normVec_eq_on_spheres`), strictly sharper than the owned `normVec_two_point_lipschitz`
   whenever `‖x‖ ≠ ‖y‖` (`dw_strictly_improves_two_point_lipschitz`).
4. `dw_unit_projection`: classical Dunkl–Williams on any real inner-product space with no nonzero
   hypotheses (Lean's `0⁻¹ = 0`); it sharpens the owned `unit_projection_inverse_norm_damping` (`2/‖h‖`).
5. `dw_normVec_global_lipschitz_sharp_iff`: on a nontrivial space `ν` is `L`-Lipschitz iff `1/√ε ≤ L`.
6. `prenorm_residual_step_sphere`: the corrected multilayer step. The block need only be Lipschitz and
   prune-bounded on the unit sphere, and the damping factor is the sharp `2L/(‖h‖ + ‖h'‖)`. The owned
   `multilayer_rmsnorm_residual_step_bound` asks this of all vectors, which no SwiGLU neuron satisfies
   (item 8).
7. `discrete_gronwall_exp`, `prenorm_depth_product_law`: `e_N ≤ exp(Σ a/ρ)(e_0 + Σ B)`; the stack law
   `prenorm_stack_damping_sphere` and the depth-uniform `prenorm_stack_damping_geometric` under
   geometric growth `‖h_l‖ ≥ ρ₀ q^l`.
8. `swiglu_unit_sphere_hypotheses_nonvacuous`: a unit SwiGLU neuron is `3`-Lipschitz and bounded by `1`
   on the sphere, yet neither globally Lipschitz nor globally bounded. `swiglu_mlp_ball_lipschitz`
   and `swiglu_mlp_ball_bound` give every SwiGLU MLP explicit ball constants, used in
   `prenorm_residual_step_sphere_swiglu_mlp` (pruning any neuron subset).

**Witnesses** (non-vacuity and sharpness): `dw_normVec_antipodal`, `dw_unit_projection_constant_sharp`,
`dw_radial_damping_needs_pos_eps`, `dw_global_lipschitz_sharp_iff_needs_nontrivial`,
`prenorm_residual_step_sphere_needs_nonzero`, `prenorm_depth_product_law_doubling`,
`prenorm_depth_product_law_needs_nonneg_start`, `prenorm_stack_damping_geometric_nonvacuous`.

**Scope; NOT claimed.** The pre-norm block is `h ↦ h + F(h/‖h‖)` (or `h + F(ν h)`), the gain absorbed
into `F`; no attention and no mean-centering (LayerNorm). The stack laws bound the gap between two runs
from any starts; they do not show that residual norms grow (geometric growth is a hypothesis). The SwiGLU
constants `3` and `R²` are not claimed sharp. The companion `DunklWilliamsPreNormDampingBall` holds the
`ε > 0` step and stack laws (no nonvanishing hypothesis), the ball-wise sharp constant `1/σ_min` and the
Dunkl–Williams funnel screen.
-/

set_option autoImplicit false

namespace AtlasWhitebox.SwiGLU.DunklWilliamsPreNormDamping

open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open scoped BigOperators
open Finset

section Core

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The polynomial core of every Dunkl–Williams bound here: the deficit equals
`2ab(a-b)²(t+pq) + (a-b)(bp-aq)(2ab(p+q) + (a+b)(bp+aq))`, nonnegative once `t ≥ -pq` and the scales
are co-monotone with the normalized radii. -/
theorem dw_polynomial_core {a b p q t : ℝ} (ha : 0 < a) (hb : 0 < b) (hp : 0 ≤ p) (hq : 0 ≤ q)
    (ht : -(p * q) ≤ t) (hco : 0 ≤ (a - b) * (b * p - a * q)) :
    (a + b) ^ 2 * (b ^ 2 * p ^ 2 - 2 * (a * b) * t + a ^ 2 * q ^ 2) ≤
      4 * (a * b) ^ 2 * (p ^ 2 - 2 * t + q ^ 2) := by
  have hid : 4 * (a * b) ^ 2 * (p ^ 2 - 2 * t + q ^ 2) -
      (a + b) ^ 2 * (b ^ 2 * p ^ 2 - 2 * (a * b) * t + a ^ 2 * q ^ 2) =
      2 * (a * b) * (a - b) ^ 2 * (t + p * q) +
        (a - b) * (b * p - a * q) * (2 * (a * b) * (p + q) + (a + b) * (b * p + a * q)) := by ring
  have h1 : 0 ≤ 2 * (a * b) * (a - b) ^ 2 * (t + p * q) :=
    mul_nonneg (mul_nonneg (by positivity) (sq_nonneg _)) (by linarith)
  have h2 : 0 ≤ (a - b) * (b * p - a * q) * (2 * (a * b) * (p + q) + (a + b) * (b * p + a * q)) :=
    mul_nonneg hco (by positivity)
  linarith

/-- **Dunkl–Williams core.** For scales `a, b > 0` co-monotone with the radii
(`(a - b)(b‖x‖ - a‖y‖) ≥ 0`: `a - b` and `‖x‖/a - ‖y‖/b` never have opposite signs),
`‖a⁻¹ • x - b⁻¹ • y‖ ≤ 2‖x - y‖/(a + b)`. -/
theorem dw_core {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (x y : E)
    (hco : 0 ≤ (a - b) * (b * ‖x‖ - a * ‖y‖)) :
    ‖a⁻¹ • x - b⁻¹ • y‖ ≤ 2 * ‖x - y‖ / (a + b) := by
  have hab : 0 < a * b := mul_pos ha hb
  have hrew : a⁻¹ • x - b⁻¹ • y = (a * b)⁻¹ • (b • x - a • y) := by
    rw [smul_sub, smul_smul, smul_smul, show (a * b)⁻¹ * b = a⁻¹ by field_simp,
      show (a * b)⁻¹ * a = b⁻¹ by field_simp]
  have hsq : ‖b • x - a • y‖ ^ 2 =
      b ^ 2 * ‖x‖ ^ 2 - 2 * (a * b) * inner ℝ x y + a ^ 2 * ‖y‖ ^ 2 := by
    rw [norm_sub_sq_real, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_pos ha,
      abs_of_pos hb, real_inner_smul_left, real_inner_smul_right]; ring
  have ht : -(‖x‖ * ‖y‖) ≤ inner ℝ x y := by
    linarith [abs_real_inner_le_norm x y, neg_abs_le (inner ℝ x y)]
  have hpoly := dw_polynomial_core ha hb (norm_nonneg x) (norm_nonneg y) ht hco
  rw [← hsq, show ‖x‖ ^ 2 - 2 * inner ℝ x y + ‖y‖ ^ 2 = ‖x - y‖ ^ 2 from
    (norm_sub_sq_real x y).symm] at hpoly
  have hlin : (a + b) * ‖b • x - a • y‖ ≤ 2 * (a * b) * ‖x - y‖ := by
    refine (pow_le_pow_iff_left₀ (by positivity) (by positivity) two_ne_zero).mp ?_
    rw [mul_pow, mul_pow, mul_pow]; nlinarith [hpoly]
  rw [hrew, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hab), inv_mul_le_iff₀ hab,
    mul_div_assoc', le_div_iff₀ (by positivity)]
  nlinarith [hlin]

/-- **Dunkl–Williams for radial rescalings.** If `s > 0` on `[0, ∞)` and both `s` and `r ↦ r/s(r)`
are nondecreasing (written `s p * q ≤ s q * p` for `q ≤ p`), then on every real inner-product space
`‖x/s(‖x‖) - y/s(‖y‖)‖ ≤ 2‖x - y‖/(s‖x‖ + s‖y‖)`. -/
theorem radial_dunkl_williams (s : ℝ → ℝ) (hpos : ∀ r, 0 ≤ r → 0 < s r)
    (hmono : ∀ p q, 0 ≤ q → q ≤ p → s q ≤ s p)
    (hratio : ∀ p q, 0 ≤ q → q ≤ p → s p * q ≤ s q * p) (x y : E) :
    ‖(s ‖x‖)⁻¹ • x - (s ‖y‖)⁻¹ • y‖ ≤ 2 * ‖x - y‖ / (s ‖x‖ + s ‖y‖) := by
  refine dw_core (hpos _ (norm_nonneg x)) (hpos _ (norm_nonneg y)) x y ?_
  rcases le_total ‖y‖ ‖x‖ with h | h
  · exact mul_nonneg (sub_nonneg.mpr (hmono _ _ (norm_nonneg y) h))
      (sub_nonneg.mpr (hratio _ _ (norm_nonneg y) h))
  · exact mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr (hmono _ _ (norm_nonneg x) h))
      (sub_nonpos.mpr (hratio _ _ (norm_nonneg x) h))

/-- The shifted-norm normalization `x ↦ x/(‖x‖ + c)` obeys Dunkl–Williams with denominator
`‖x‖ + ‖y‖ + 2c`. -/
theorem dw_shifted_norm_projection {c : ℝ} (hc : 0 < c) (x y : E) :
    ‖(‖x‖ + c)⁻¹ • x - (‖y‖ + c)⁻¹ • y‖ ≤ 2 * ‖x - y‖ / (‖x‖ + ‖y‖ + 2 * c) := by
  have h := radial_dunkl_williams (fun r => r + c) (fun r hr => by linarith)
    (fun p q _ h => by linarith) (fun p q _ h => by nlinarith) x y
  rwa [show ‖x‖ + ‖y‖ + 2 * c = (‖x‖ + c) + (‖y‖ + c) by ring]

omit [InnerProductSpace ℝ E] in
theorem normScale_mono {D eps : ℝ} (hD : 0 < D) {x y : E} (h : ‖y‖ ≤ ‖x‖) :
    normScale D eps y ≤ normScale D eps x :=
  Real.sqrt_le_sqrt (add_le_add_right (div_le_div_of_nonneg_right
    (pow_le_pow_left₀ (norm_nonneg y) h 2) hD.le) eps)

omit [InnerProductSpace ℝ E] in
/-- The normalized radius `g(t) = t/σ(t)` is nondecreasing: `σ(x)‖y‖ ≤ σ(y)‖x‖` when `‖y‖ ≤ ‖x‖`. -/
theorem normScale_cross {D eps : ℝ} (hD : 0 < D) (heps : 0 ≤ eps) {x y : E} (h : ‖y‖ ≤ ‖x‖) :
    normScale D eps x * ‖y‖ ≤ normScale D eps y * ‖x‖ := by
  have hdiff : (normScale D eps y * ‖x‖) ^ 2 - (normScale D eps x * ‖y‖) ^ 2 =
      eps * (‖x‖ ^ 2 - ‖y‖ ^ 2) := by
    rw [mul_pow, mul_pow, normScale_sq hD heps x, normScale_sq hD heps y]; ring
  have hsq : ‖y‖ ^ 2 ≤ ‖x‖ ^ 2 := pow_le_pow_left₀ (norm_nonneg y) h 2
  refine (sq_le_sq₀ (mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg y))
    (mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg x))).mp ?_
  show (normScale D eps x * ‖y‖) ^ 2 ≤ (normScale D eps y * ‖x‖) ^ 2
  linarith [mul_nonneg heps (sub_nonneg.mpr hsq)]

omit [InnerProductSpace ℝ E] in
theorem normScale_comono {D eps : ℝ} (hD : 0 < D) (heps : 0 ≤ eps) (x y : E) :
    0 ≤ (normScale D eps x - normScale D eps y) *
      (normScale D eps y * ‖x‖ - normScale D eps x * ‖y‖) := by
  rcases le_total ‖y‖ ‖x‖ with h | h
  · exact mul_nonneg (sub_nonneg.mpr (normScale_mono hD h))
      (sub_nonneg.mpr (normScale_cross hD heps h))
  · exact mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr (normScale_mono hD h))
      (sub_nonpos.mpr (normScale_cross hD heps h))

/-- **Headline: sharp Dunkl–Williams law for RMSNorm with `ε`.** For `D, ε > 0` and all `x, y`,
`‖ν(x) - ν(y)‖ ≤ 2‖x - y‖/(σ(x) + σ(y))`. It improves the owned `normVec_two_point_lipschitz`
(`1/min σ`), and the constant `2` is attained on every sphere. -/
theorem dw_normVec_dunkl_williams {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps) (x y : E) :
    ‖normVec D eps x - normVec D eps y‖ ≤
      2 * ‖x - y‖ / (normScale D eps x + normScale D eps y) :=
  dw_core (normScale_pos hD heps x) (normScale_pos hD heps y) x y (normScale_comono hD heps.le x y)

/-- **Equality on every sphere:** if `‖x‖ = ‖y‖` the Dunkl–Williams bound is an equality, so `2`
cannot be lowered on any sphere (e.g. `y = -x`). -/
theorem dw_normVec_eq_on_spheres {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps) {x y : E}
    (h : ‖x‖ = ‖y‖) :
    ‖normVec D eps x - normVec D eps y‖ =
      2 * ‖x - y‖ / (normScale D eps x + normScale D eps y) := by
  have hs : normScale D eps x = normScale D eps y := by unfold normScale; rw [h]
  have hpos := normScale_pos hD heps y
  unfold normVec
  rw [hs, ← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hpos)]
  field_simp
  ring

/-- The antipodal witness: `‖ν(x) - ν(-x)‖ = 2‖x - -x‖/(σ(x) + σ(-x))`. -/
theorem dw_normVec_antipodal {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps) (x : E) :
    ‖normVec D eps x - normVec D eps (-x)‖ =
      2 * ‖x - -x‖ / (normScale D eps x + normScale D eps (-x)) :=
  dw_normVec_eq_on_spheres hD heps (norm_neg x).symm

omit [InnerProductSpace ℝ E] in
/-- **Strict improvement:** whenever `‖x‖ ≠ ‖y‖`, `2‖x - y‖/(σx + σy) < ‖x - y‖/min(σx, σy)`. -/
theorem dw_strictly_improves_two_point_lipschitz {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    {x y : E} (h : ‖x‖ ≠ ‖y‖) :
    2 * ‖x - y‖ / (normScale D eps x + normScale D eps y) <
      ‖x - y‖ / min (normScale D eps x) (normScale D eps y) := by
  have ha := normScale_pos hD heps x
  have hb := normScale_pos hD heps y
  have hxy : 0 < ‖x - y‖ := norm_pos_iff.mpr (fun he => h (by rw [sub_eq_zero.mp he]))
  have hne : normScale D eps x ≠ normScale D eps y := by
    intro he
    have h2 : ‖x‖ ^ 2 = ‖y‖ ^ 2 := by
      have := congrArg (· ^ 2) he
      simp only [normScale_sq hD heps.le] at this
      field_simp at this; linarith
    have h3 : ‖x‖ = ‖y‖ := by
      nlinarith [norm_nonneg x, norm_nonneg y, sq_nonneg (‖x‖ - ‖y‖), sq_nonneg (‖x‖ + ‖y‖)]
    exact h h3
  rw [div_lt_div_iff₀ (by positivity) (lt_min ha hb)]
  rcases lt_or_gt_of_ne hne with hlt | hlt
  · rw [min_eq_left hlt.le]; nlinarith
  · rw [min_eq_right hlt.le]; nlinarith

/-- The exact two-point identity `‖νx - νy‖² = (‖x‖/σx - ‖y‖/σy)² + 2(‖x‖‖y‖ - ⟪x,y⟫)/(σxσy)`. -/
theorem dw_exact_two_point_identity {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps) (x y : E) :
    ‖normVec D eps x - normVec D eps y‖ ^ 2 =
      (‖x‖ / normScale D eps x - ‖y‖ / normScale D eps y) ^ 2 +
        2 * (‖x‖ * ‖y‖ - inner ℝ x y) / (normScale D eps x * normScale D eps y) := by
  have ha := normScale_pos hD heps x
  have hb := normScale_pos hD heps y
  unfold normVec
  rw [norm_sub_sq_real, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
    abs_of_pos (inv_pos.mpr ha), abs_of_pos (inv_pos.mpr hb), real_inner_smul_left,
    real_inner_smul_right]
  field_simp
  ring

omit [InnerProductSpace ℝ E] in
/-- The exact radial gap `g(a) - g(b) = ε(a² - b²)/(σ_aσ_b(aσ_b + bσ_a))` of `g(t) = t/σ(t)`. -/
theorem dw_radial_gap {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps) (x y : E) :
    ‖x‖ / normScale D eps x - ‖y‖ / normScale D eps y =
      eps * (‖x‖ ^ 2 - ‖y‖ ^ 2) / (normScale D eps x * normScale D eps y *
        (‖x‖ * normScale D eps y + ‖y‖ * normScale D eps x)) := by
  have ha := normScale_pos hD heps x
  have hb := normScale_pos hD heps y
  have hkey : (‖x‖ * normScale D eps y - ‖y‖ * normScale D eps x) *
      (‖x‖ * normScale D eps y + ‖y‖ * normScale D eps x) = eps * (‖x‖ ^ 2 - ‖y‖ ^ 2) := by
    have h2 : (‖x‖ * normScale D eps y - ‖y‖ * normScale D eps x) *
        (‖x‖ * normScale D eps y + ‖y‖ * normScale D eps x) =
        ‖x‖ ^ 2 * normScale D eps y ^ 2 - ‖y‖ ^ 2 * normScale D eps x ^ 2 := by ring
    rw [h2, normScale_sq hD heps.le x, normScale_sq hD heps.le y]; ring
  have hx0 := mul_nonneg (norm_nonneg x) hb.le
  have hy0 := mul_nonneg (norm_nonneg y) ha.le
  rcases (add_nonneg hx0 hy0).eq_or_lt with h0 | hpos
  · have hx : ‖x‖ = 0 := by
      rcases mul_eq_zero.mp (show ‖x‖ * normScale D eps y = 0 by linarith) with h | h
      · exact h
      · exact absurd h hb.ne'
    have hy : ‖y‖ = 0 := by
      rcases mul_eq_zero.mp (show ‖y‖ * normScale D eps x = 0 by linarith) with h | h
      · exact h
      · exact absurd h ha.ne'
    rw [hx, hy]; simp
  · rw [← hkey, mul_div_mul_right _ _ hpos.ne', div_sub_div _ _ ha.ne' hb.ne']
    ring

omit [InnerProductSpace ℝ E] in
/-- Radial damping: `|g‖x‖ - g‖y‖| ≤ ε|‖x‖ - ‖y‖|/min(σx, σy)³`. -/
theorem dw_radial_damping {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps) (x y : E) :
    |‖x‖ / normScale D eps x - ‖y‖ / normScale D eps y| ≤
      eps * |‖x‖ - ‖y‖| / (min (normScale D eps x) (normScale D eps y)) ^ 3 := by
  rw [dw_radial_gap hD heps x y]
  set a := normScale D eps x
  set b := normScale D eps y
  have ha : 0 < a := normScale_pos hD heps x
  have hb : 0 < b := normScale_pos hD heps y
  have hm : 0 < min a b := lt_min ha hb
  have hma : min a b ≤ a := min_le_left _ _
  have hmb : min a b ≤ b := min_le_right _ _
  have hx0 := mul_nonneg (norm_nonneg x) hb.le
  have hy0 := mul_nonneg (norm_nonneg y) ha.le
  have hrhs : 0 ≤ eps * |‖x‖ - ‖y‖| / (min a b) ^ 3 := by positivity
  rcases (add_nonneg hx0 hy0).eq_or_lt with h0 | hpos
  · rw [← h0, mul_zero, div_zero, abs_zero]; exact hrhs
  · have hden : 0 < a * b * (‖x‖ * b + ‖y‖ * a) := mul_pos (mul_pos ha hb) hpos
    rw [abs_div, abs_of_pos hden, abs_mul, abs_of_pos heps, sq_sub_sq, abs_mul,
      abs_of_nonneg (add_nonneg (norm_nonneg x) (norm_nonneg y)),
      div_le_div_iff₀ hden (pow_pos hm 3)]
    have h1 : (min a b) ^ 2 ≤ a * b := by nlinarith [mul_le_mul hma hmb hm.le ha.le]
    have h2 : (‖x‖ + ‖y‖) * min a b ≤ ‖x‖ * b + ‖y‖ * a := by
      nlinarith [mul_le_mul_of_nonneg_left hmb (norm_nonneg x),
        mul_le_mul_of_nonneg_left hma (norm_nonneg y)]
    have h3 : (‖x‖ + ‖y‖) * (min a b) ^ 3 ≤ a * b * (‖x‖ * b + ‖y‖ * a) := by
      have := mul_le_mul h1 h2 (by positivity) (by positivity)
      nlinarith [this]
    have h4 := mul_le_mul_of_nonneg_left h3 (mul_nonneg heps.le (abs_nonneg (‖x‖ - ‖y‖)))
    nlinarith [h4]

/-- **Exact two-point geometry and radial damping of RMSNorm with `ε`** (statement 1 of the plan):
the squared distance splits into a radial part `(g‖x‖ - g‖y‖)²` and an angular part
`2(‖x‖‖y‖ - ⟪x,y⟫)/(σxσy)`; the radial gap is exactly `ε(‖x‖² - ‖y‖²)/(σxσy(‖x‖σy + ‖y‖σx))`, so
radial perturbations are damped by `ε/min σ³`. -/
theorem dw_exact_two_point_identity_and_radial_damping {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (x y : E) :
    ‖normVec D eps x - normVec D eps y‖ ^ 2 =
        (‖x‖ / normScale D eps x - ‖y‖ / normScale D eps y) ^ 2 +
          2 * (‖x‖ * ‖y‖ - inner ℝ x y) / (normScale D eps x * normScale D eps y) ∧
      ‖x‖ / normScale D eps x - ‖y‖ / normScale D eps y =
        eps * (‖x‖ ^ 2 - ‖y‖ ^ 2) / (normScale D eps x * normScale D eps y *
          (‖x‖ * normScale D eps y + ‖y‖ * normScale D eps x)) ∧
      |‖x‖ / normScale D eps x - ‖y‖ / normScale D eps y| ≤
        eps * |‖x‖ - ‖y‖| / (min (normScale D eps x) (normScale D eps y)) ^ 3 :=
  ⟨dw_exact_two_point_identity hD heps x y, dw_radial_gap hD heps x y,
    dw_radial_damping hD heps x y⟩

/-- A real function continuous at `0` and below `c` there stays below `c` at some `η ∈ (0, δ₀]`. -/
theorem exists_pos_lt_of_continuousAt {f : ℝ → ℝ} (hf : ContinuousAt f 0) {c : ℝ} (h0 : f 0 < c)
    {δ₀ : ℝ} (hδ₀ : 0 < δ₀) : ∃ η, 0 < η ∧ η ≤ δ₀ ∧ f η < c := by
  obtain ⟨δ, hδ, hδ'⟩ := Metric.continuousAt_iff.mp hf (c - f 0) (by linarith)
  have hη : 0 < min (δ / 2) δ₀ := lt_min (half_pos hδ) hδ₀
  refine ⟨min (δ / 2) δ₀, hη, min_le_right _ _, ?_⟩
  have hd : dist (min (δ / 2) δ₀) 0 < δ := by
    rw [Real.dist_eq, sub_zero, abs_of_pos hη]
    exact lt_of_le_of_lt (min_le_left _ _) (half_lt_self hδ)
  have h1 := hδ' hd
  rw [Real.dist_eq] at h1
  linarith [le_abs_self (f (min (δ / 2) δ₀) - f 0)]

/-- **Sharp global Lipschitz constant of RMSNorm with `ε`:** on a nontrivial real inner-product space,
`ν` is `L`-Lipschitz iff `1/√ε ≤ L`. The `←` direction is the owned `normVec_global_lipschitz`; the `→`
direction uses the antipodal pairs `±t•v̂`, whose ratio `1/σ(t)` tends to `1/√ε` (never attained). -/
theorem dw_normVec_global_lipschitz_sharp_iff [Nontrivial E] {D eps : ℝ} (hD : 0 < D)
    (heps : 0 < eps) (L : ℝ) :
    (∀ x y : E, ‖normVec D eps x - normVec D eps y‖ ≤ L * ‖x - y‖) ↔ 1 / Real.sqrt eps ≤ L := by
  have hse : 0 < Real.sqrt eps := Real.sqrt_pos.mpr heps
  constructor
  · intro H
    obtain ⟨v, hv⟩ := exists_ne (0 : E)
    have hu : ‖‖v‖⁻¹ • v‖ = 1 := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr (norm_nonneg v)),
        inv_mul_cancel₀ (norm_ne_zero_iff.mpr hv)]
    have hbound : ∀ t : ℝ, 0 < t → 1 ≤ L * Real.sqrt (eps + t ^ 2 / D) := by
      intro t ht
      have hxn : ‖t • (‖v‖⁻¹ • v)‖ = t := by
        rw [norm_smul, Real.norm_eq_abs, abs_of_pos ht, hu, mul_one]
      have hyn : ‖-(t • (‖v‖⁻¹ • v))‖ = t := by rw [norm_neg, hxn]
      have heq := dw_normVec_eq_on_spheres hD heps (hxn.trans hyn.symm)
      have hs : normScale D eps (t • (‖v‖⁻¹ • v)) = Real.sqrt (eps + t ^ 2 / D) := by
        unfold normScale; rw [hxn]
      have hs' : normScale D eps (-(t • (‖v‖⁻¹ • v))) = Real.sqrt (eps + t ^ 2 / D) := by
        unfold normScale; rw [hyn]
      have hd : ‖t • (‖v‖⁻¹ • v) - -(t • (‖v‖⁻¹ • v))‖ = 2 * t := by
        rw [sub_neg_eq_add, ← two_smul ℝ, norm_smul, hxn, Real.norm_two]
      have H1 := H (t • (‖v‖⁻¹ • v)) (-(t • (‖v‖⁻¹ • v)))
      rw [heq, hs, hs', hd] at H1
      have hσ : 0 < Real.sqrt (eps + t ^ 2 / D) := Real.sqrt_pos.mpr (by positivity)
      rw [div_le_iff₀ (by positivity)] at H1
      nlinarith
    by_contra hlt'
    have hlt := not_le.mp hlt'
    have hL : L * Real.sqrt (eps + (0 : ℝ) ^ 2 / D) < 1 := by
      rw [show eps + (0 : ℝ) ^ 2 / D = eps by ring]
      rwa [lt_div_iff₀ hse] at hlt
    have hcont : ContinuousAt (fun t : ℝ => L * Real.sqrt (eps + t ^ 2 / D)) 0 := by fun_prop
    obtain ⟨η, hη, -, hη'⟩ := exists_pos_lt_of_continuousAt hcont hL one_pos
    exact absurd (hbound η hη) (not_le.mpr hη')
  · intro hL x y
    calc ‖normVec D eps x - normVec D eps y‖ ≤ ‖x - y‖ / Real.sqrt eps :=
          normVec_global_lipschitz hD heps x y
      _ = 1 / Real.sqrt eps * ‖x - y‖ := by ring
      _ ≤ L * ‖x - y‖ := mul_le_mul_of_nonneg_right hL (norm_nonneg _)

end Core

section Classical

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

theorem norm_inv_norm_smul_self {h : E} (hh : h ≠ 0) : ‖‖h‖⁻¹ • h‖ = 1 := by
  rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr (norm_nonneg h)),
    inv_mul_cancel₀ (norm_ne_zero_iff.mpr hh)]

/-- **Classical Dunkl–Williams (`ε = 0`), hypothesis-free:** on any real inner-product space,
`‖x/‖x‖ - y/‖y‖‖ ≤ 2‖x - y‖/(‖x‖ + ‖y‖)` for all `x, y` (with `0⁻¹ = 0` a zero argument reads `1 ≤ 2`
or `0 ≤ 0`). -/
theorem dw_unit_projection (x y : E) :
    ‖‖x‖⁻¹ • x - ‖y‖⁻¹ • y‖ ≤ 2 * ‖x - y‖ / (‖x‖ + ‖y‖) := by
  rcases eq_or_ne x 0 with rfl | hx
  · rcases eq_or_ne y 0 with rfl | hy
    · simp
    · simp only [norm_zero, inv_zero, zero_smul, zero_sub, norm_neg, zero_add]
      rw [norm_inv_norm_smul_self hy, mul_div_assoc, div_self (norm_ne_zero_iff.mpr hy)]
      norm_num
  · rcases eq_or_ne y 0 with rfl | hy
    · simp only [norm_zero, inv_zero, zero_smul, sub_zero, add_zero]
      rw [norm_inv_norm_smul_self hx, mul_div_assoc, div_self (norm_ne_zero_iff.mpr hx)]
      norm_num
    · exact dw_core (norm_pos_iff.mpr hx) (norm_pos_iff.mpr hy) x y
        (by rw [mul_comm ‖y‖ ‖x‖, sub_self, mul_zero])

/-- **Classical Dunkl–Williams** in the collided form (the nonzero hypotheses do no work, see
`dw_unit_projection`). It sharpens the owned `unit_projection_inverse_norm_damping` (`Fin d`, `2/‖h‖`)
and holds on every real inner-product space. -/
theorem dw_unit_projection_classical {x y : E} (_hx : x ≠ 0) (_hy : y ≠ 0) :
    ‖‖x‖⁻¹ • x - ‖y‖⁻¹ • y‖ ≤ 2 * ‖x - y‖ / (‖x‖ + ‖y‖) :=
  dw_unit_projection x y

/-- The owned asymmetric `2/‖h‖` damping, recovered on every real inner-product space. -/
theorem dw_unit_projection_asymmetric {h : E} (hh : h ≠ 0) (h' : E) :
    ‖‖h'‖⁻¹ • h' - ‖h‖⁻¹ • h‖ ≤ 2 * ‖h' - h‖ / ‖h‖ :=
  (dw_unit_projection h' h).trans (div_le_div_of_nonneg_left (by positivity) (norm_pos_iff.mpr hh)
    (le_add_of_nonneg_left (norm_nonneg h')))

/-- **Sharpness of the constant `2`:** for any `c < 2` the antipodal pair `x, -x` violates
`‖x/‖x‖ - y/‖y‖‖ ≤ c‖x - y‖/(‖x‖ + ‖y‖)`. -/
theorem dw_unit_projection_constant_sharp {x : E} (hx : x ≠ 0) {c : ℝ} (hc : c < 2) :
    c * ‖x - -x‖ / (‖x‖ + ‖-x‖) < ‖‖x‖⁻¹ • x - ‖-x‖⁻¹ • -x‖ := by
  have hn : 0 < ‖x‖ := norm_pos_iff.mpr hx
  have h1 : ‖x - -x‖ = 2 * ‖x‖ := by rw [sub_neg_eq_add, ← two_smul ℝ x, norm_smul, Real.norm_two]
  have h2 : ‖‖x‖⁻¹ • x - ‖-x‖⁻¹ • -x‖ = 2 := by
    rw [norm_neg, smul_neg, sub_neg_eq_add, ← two_smul ℝ, norm_smul, norm_inv_norm_smul_self hx,
      Real.norm_two, mul_one]
  rw [h1, h2, norm_neg, show c * (2 * ‖x‖) / (‖x‖ + ‖x‖) = c by field_simp; ring]
  exact hc

end Classical

section Step

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Corrected pre-RMSNorm residual step** (statement 6 of the plan): if the kept block is `L`-Lipschitz
on the unit sphere and within `B` of the full block there, then for `h, h' ≠ 0`,
`‖(h' + F_kept(ĥ')) - (h + F_full(ĥ))‖ ≤ (1 + 2L/(‖h‖ + ‖h'‖))‖h' - h‖ + B`. It replaces the owned
`multilayer_rmsnorm_residual_step_bound`, whose all-vectors hypotheses no SwiGLU neuron satisfies
(`swiglu_unit_sphere_hypotheses_nonvacuous`) and whose factor is `2L/‖h‖`. -/
theorem prenorm_residual_step_sphere (F_full F_kept : E → E) {L B : ℝ} (hL : 0 ≤ L)
    (hLip : ∀ u u' : E, ‖u‖ = 1 → ‖u'‖ = 1 → ‖F_kept u' - F_kept u‖ ≤ L * ‖u' - u‖)
    (hPrune : ∀ u : E, ‖u‖ = 1 → ‖F_kept u - F_full u‖ ≤ B) {h h' : E} (hh : h ≠ 0)
    (hh' : h' ≠ 0) :
    ‖(h' + F_kept (‖h'‖⁻¹ • h')) - (h + F_full (‖h‖⁻¹ • h))‖ ≤
      (1 + 2 * L / (‖h‖ + ‖h'‖)) * ‖h' - h‖ + B := by
  have hsplit : (h' + F_kept (‖h'‖⁻¹ • h')) - (h + F_full (‖h‖⁻¹ • h)) =
      ((h' - h) + (F_kept (‖h‖⁻¹ • h) - F_full (‖h‖⁻¹ • h))) +
        (F_kept (‖h'‖⁻¹ • h') - F_kept (‖h‖⁻¹ • h)) := by abel
  have h1 := hPrune _ (norm_inv_norm_smul_self hh)
  have h2 := (hLip _ _ (norm_inv_norm_smul_self hh) (norm_inv_norm_smul_self hh')).trans
    (mul_le_mul_of_nonneg_left (dw_unit_projection h' h) hL)
  have h3 := norm_add_le (h' - h) (F_kept (‖h‖⁻¹ • h) - F_full (‖h‖⁻¹ • h))
  have h4 : (1 + 2 * L / (‖h‖ + ‖h'‖)) * ‖h' - h‖ + B =
      ‖h' - h‖ + B + L * (2 * ‖h' - h‖ / (‖h'‖ + ‖h‖)) := by rw [add_comm ‖h'‖ ‖h‖]; ring
  rw [hsplit]
  linarith [norm_add_le ((h' - h) + (F_kept (‖h‖⁻¹ • h) - F_full (‖h‖⁻¹ • h)))
    (F_kept (‖h'‖⁻¹ • h') - F_kept (‖h‖⁻¹ • h))]

end Step

section Depth

/-- **Discrete Grönwall law, exponential form:** if `e_{l+1} ≤ (1 + c_l)e_l + B_l` with `c_l, B_l ≥ 0` for
`l < N` and `e_0 ≥ 0`, then `e_N ≤ exp(Σ_{l<N} c_l)(e_0 + Σ_{l<N} B_l)`. -/
theorem discrete_gronwall_exp (N : ℕ) (e c B : ℕ → ℝ) (hc : ∀ l < N, 0 ≤ c l)
    (hB : ∀ l < N, 0 ≤ B l) (he0 : 0 ≤ e 0)
    (hstep : ∀ l < N, e (l + 1) ≤ (1 + c l) * e l + B l) :
    e N ≤ Real.exp (∑ l ∈ range N, c l) * (e 0 + ∑ l ∈ range N, B l) := by
  have key : ∀ n, n ≤ N →
      e n ≤ Real.exp (∑ l ∈ range n, c l) * (e 0 + ∑ l ∈ range n, B l) := by
    intro n
    induction n with
    | zero => intro _; simp
    | succ n ih =>
      intro hn
      have hnN : n < N := hn
      have ih' := ih hnN.le
      have hS : 0 ≤ e 0 + ∑ l ∈ range n, B l :=
        add_nonneg he0 (sum_nonneg fun l hl => hB l (lt_trans (mem_range.mp hl) hnN))
      have hC : 0 ≤ ∑ l ∈ range n, c l :=
        sum_nonneg fun l hl => hc l (lt_trans (mem_range.mp hl) hnN)
      have hcn := hc n hnN
      have hBn := hB n hnN
      have hexp1 : 1 + c n ≤ Real.exp (c n) := by linarith [Real.add_one_le_exp (c n)]
      have hX : 0 ≤ Real.exp (∑ l ∈ range n, c l) * (e 0 + ∑ l ∈ range n, B l) :=
        mul_nonneg (Real.exp_pos _).le hS
      have h1 := mul_le_mul_of_nonneg_left ih' (show 0 ≤ 1 + c n by linarith)
      have h2 := mul_le_mul_of_nonneg_right hexp1 hX
      have hone : 1 ≤ Real.exp (∑ l ∈ range n, c l) * Real.exp (c n) := by
        rw [← Real.exp_add]; exact Real.one_le_exp (by linarith)
      have h3 := mul_le_mul_of_nonneg_right hone hBn
      rw [sum_range_succ, sum_range_succ, Real.exp_add]
      nlinarith [hstep n hnN]
  exact key N le_rfl

/-- **Depth product law** (statement 7 of the plan): `e_{l+1} ≤ (1 + a_l/ρ_l)e_l + B_l` with `a, B, e_0 ≥ 0`
and `ρ > 0` gives `e_N ≤ exp(Σ_{l<N} a_l/ρ_l)(e_0 + Σ_{l<N} B_l)`, uniform in `N` when `Σ a/ρ < ∞`. -/
theorem prenorm_depth_product_law (N : ℕ) (e a ρ B : ℕ → ℝ) (ha : ∀ l, 0 ≤ a l)
    (hρ : ∀ l, 0 < ρ l) (hB : ∀ l, 0 ≤ B l) (he0 : 0 ≤ e 0)
    (hstep : ∀ l < N, e (l + 1) ≤ (1 + a l / ρ l) * e l + B l) :
    e N ≤ Real.exp (∑ l ∈ Finset.range N, a l / ρ l) * (e 0 + ∑ l ∈ Finset.range N, B l) :=
  discrete_gronwall_exp N e (fun l => a l / ρ l) B (fun l _ => div_nonneg (ha l) (hρ l).le)
    (fun l _ => hB l) he0 hstep

theorem geometric_inverse_sum_le {q : ℝ} (hq : 1 < q) (N : ℕ) :
    ∑ l ∈ range N, (q ^ l)⁻¹ ≤ q / (q - 1) := by
  have hq0 : 0 < q := by linarith
  have h := geom_sum_Ico_le_of_lt_one (m := 0) (n := N) (inv_nonneg.mpr hq0.le)
    (inv_lt_one_of_one_lt₀ hq)
  rw [← range_eq_Ico, pow_zero] at h
  calc ∑ l ∈ range N, (q ^ l)⁻¹ = ∑ l ∈ range N, q⁻¹ ^ l := by simp only [inv_pow]
    _ ≤ 1 / (1 - q⁻¹) := h
    _ = q / (q - 1) := by field_simp

end Depth

section Stack

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Stack law (sphere form):** two pre-norm runs `h, h'` through full and kept blocks meeting the
corrected sphere hypotheses stay within `exp(Σ_l 2L_l/(‖h_l‖ + ‖h'_l‖))(‖h'_0 - h_0‖ + Σ_l B_l)`. -/
theorem prenorm_stack_damping_sphere (N : ℕ) (h h' : ℕ → E) (F_full F_kept : ℕ → E → E)
    (L B : ℕ → ℝ) (hL : ∀ l, 0 ≤ L l)
    (hLip : ∀ l (u u' : E), ‖u‖ = 1 → ‖u'‖ = 1 → ‖F_kept l u' - F_kept l u‖ ≤ L l * ‖u' - u‖)
    (hPrune : ∀ l (u : E), ‖u‖ = 1 → ‖F_kept l u - F_full l u‖ ≤ B l)
    (hrun : ∀ l, h (l + 1) = h l + F_full l (‖h l‖⁻¹ • h l))
    (hrun' : ∀ l, h' (l + 1) = h' l + F_kept l (‖h' l‖⁻¹ • h' l))
    (hne : ∀ l < N, h l ≠ 0) (hne' : ∀ l < N, h' l ≠ 0) :
    ‖h' N - h N‖ ≤ Real.exp (∑ l ∈ range N, 2 * L l / (‖h l‖ + ‖h' l‖)) *
      (‖h' 0 - h 0‖ + ∑ l ∈ range N, B l) := by
  refine discrete_gronwall_exp N (fun l => ‖h' l - h l‖) (fun l => 2 * L l / (‖h l‖ + ‖h' l‖)) B
    (fun l _ => div_nonneg (by linarith [hL l]) (by positivity))
    (fun l hl => le_trans (norm_nonneg _) (hPrune l _ (norm_inv_norm_smul_self (hne l hl))))
    (norm_nonneg _) (fun l hl => ?_)
  rw [hrun l, hrun' l]
  exact prenorm_residual_step_sphere (F_full l) (F_kept l) (hL l) (hLip l) (hPrune l)
    (hne l hl) (hne' l hl)

/-- **Depth-uniform damping under geometric growth:** if `L_l ≤ L_max` and the full run grows as
`‖h_l‖ ≥ ρ₀q^l` (`q > 1`), then at every depth `N`,
`‖h'_N - h_N‖ ≤ exp(2L_max q/(ρ₀(q - 1)))(‖h'_0 - h_0‖ + Σ_l B_l)`: perturbations do not compound. -/
theorem prenorm_stack_damping_geometric (N : ℕ) (h h' : ℕ → E) (F_full F_kept : ℕ → E → E)
    (L B : ℕ → ℝ) (hL : ∀ l, 0 ≤ L l)
    (hLip : ∀ l (u u' : E), ‖u‖ = 1 → ‖u'‖ = 1 → ‖F_kept l u' - F_kept l u‖ ≤ L l * ‖u' - u‖)
    (hPrune : ∀ l (u : E), ‖u‖ = 1 → ‖F_kept l u - F_full l u‖ ≤ B l)
    (hrun : ∀ l, h (l + 1) = h l + F_full l (‖h l‖⁻¹ • h l))
    (hrun' : ∀ l, h' (l + 1) = h' l + F_kept l (‖h' l‖⁻¹ • h' l))
    (hne' : ∀ l < N, h' l ≠ 0) {Lmax ρ₀ q : ℝ} (hLmax0 : 0 ≤ Lmax) (hLmax : ∀ l, L l ≤ Lmax)
    (hρ₀ : 0 < ρ₀) (hq : 1 < q) (hgrow : ∀ l < N, ρ₀ * q ^ l ≤ ‖h l‖) :
    ‖h' N - h N‖ ≤ Real.exp (2 * Lmax / ρ₀ * (q / (q - 1))) *
      (‖h' 0 - h 0‖ + ∑ l ∈ range N, B l) := by
  have hq0 : 0 < q := by linarith
  have hpos : ∀ l < N, 0 < ‖h l‖ := fun l hl => lt_of_lt_of_le (by positivity) (hgrow l hl)
  have hne : ∀ l < N, h l ≠ 0 := fun l hl => norm_pos_iff.mp (hpos l hl)
  have hmain := prenorm_stack_damping_sphere N h h' F_full F_kept L B hL hLip hPrune hrun hrun'
    hne hne'
  have hBsum : 0 ≤ ‖h' 0 - h 0‖ + ∑ l ∈ range N, B l := add_nonneg (norm_nonneg _)
    (sum_nonneg fun l hl => le_trans (norm_nonneg _)
      (hPrune l _ (norm_inv_norm_smul_self (hne l (mem_range.mp hl)))))
  have hsum : ∑ l ∈ range N, 2 * L l / (‖h l‖ + ‖h' l‖) ≤ 2 * Lmax / ρ₀ * (q / (q - 1)) := by
    calc ∑ l ∈ range N, 2 * L l / (‖h l‖ + ‖h' l‖)
        ≤ ∑ l ∈ range N, 2 * Lmax / ρ₀ * (q ^ l)⁻¹ := by
          refine sum_le_sum fun l hl => ?_
          have hl' := mem_range.mp hl
          rw [show 2 * Lmax / ρ₀ * (q ^ l)⁻¹ = 2 * Lmax / (ρ₀ * q ^ l) by field_simp]
          exact div_le_div₀ (by positivity) (by linarith [hLmax l]) (by positivity)
            (le_trans (hgrow l hl') (le_add_of_nonneg_right (norm_nonneg _)))
      _ = 2 * Lmax / ρ₀ * ∑ l ∈ range N, (q ^ l)⁻¹ := by rw [mul_sum]
      _ ≤ 2 * Lmax / ρ₀ * (q / (q - 1)) :=
          mul_le_mul_of_nonneg_left (geometric_inverse_sum_le hq N) (by positivity)
  exact hmain.trans (mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr hsum) hBsum)

end Stack

section SwiGLUWitness

open VerificationKernel.Mechanics.Recovered.EditGauge
open AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning
open AtlasWhitebox.Editing.PostTrainingSwiGLUDiffDecomposition

variable {U : Type*} [NormedAddCommGroup U] [InnerProductSpace ℝ U]

/-- `EditGauge.swigluWrite` with its gate written through the owned `siluReal` (the definitions agree). -/
theorem swigluWrite_eq (w u d x : U) :
    swigluWrite w u d x = (siluReal (inner ℝ w x) * inner ℝ u x) • d := rfl

theorem siluReal_ge_half {t : ℝ} (ht : 0 ≤ t) : t / 2 ≤ siluReal t := by
  unfold siluReal
  have h1 : Real.exp (-t) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
  exact div_le_div_of_nonneg_left ht (by positivity) (by linarith)

/-- On the ball `‖x‖ ≤ R` a SwiGLU neuron is `3R‖w‖‖u‖‖d‖`-Lipschitz (from the owned `|silu z| ≤ |z|`
and the owned global `2`-Lipschitz bound on `silu`). -/
theorem swiglu_ball_lipschitz (w u d : U) {R : ℝ} {x x' : U} (hx : ‖x‖ ≤ R) (hx' : ‖x'‖ ≤ R) :
    ‖swigluWrite w u d x' - swigluWrite w u d x‖ ≤ 3 * R * (‖w‖ * ‖u‖ * ‖d‖) * ‖x' - x‖ := by
  have hR : 0 ≤ R := (norm_nonneg x).trans hx
  rw [swigluWrite_eq, swigluWrite_eq, ← sub_smul, norm_smul, Real.norm_eq_abs]
  have h1 : |siluReal (inner ℝ w x')| ≤ ‖w‖ * R := (siluReal_abs_le_abs _).trans
    ((abs_real_inner_le_norm w x').trans (mul_le_mul_of_nonneg_left hx' (norm_nonneg w)))
  have h2 : |inner ℝ u x' - inner ℝ u x| ≤ ‖u‖ * ‖x' - x‖ := by
    rw [← inner_sub_right]; exact abs_real_inner_le_norm u (x' - x)
  have h3 : |siluReal (inner ℝ w x') - siluReal (inner ℝ w x)| ≤ 2 * (‖w‖ * ‖x' - x‖) :=
    (siluReal_global_two_lipschitz _ _).trans (mul_le_mul_of_nonneg_left
      (by rw [← inner_sub_right]; exact abs_real_inner_le_norm w (x' - x)) two_pos.le)
  have h4 : |inner ℝ u x| ≤ ‖u‖ * R :=
    (abs_real_inner_le_norm u x).trans (mul_le_mul_of_nonneg_left hx (norm_nonneg u))
  have hsplit : siluReal (inner ℝ w x') * inner ℝ u x' - siluReal (inner ℝ w x) * inner ℝ u x =
      siluReal (inner ℝ w x') * (inner ℝ u x' - inner ℝ u x) +
        (siluReal (inner ℝ w x') - siluReal (inner ℝ w x)) * inner ℝ u x := by ring
  have hb : |siluReal (inner ℝ w x') * inner ℝ u x' - siluReal (inner ℝ w x) * inner ℝ u x| ≤
      3 * R * (‖w‖ * ‖u‖) * ‖x' - x‖ := by
    rw [hsplit]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul]
    have h5 := mul_le_mul h1 h2 (abs_nonneg _) (mul_nonneg (norm_nonneg w) hR)
    have h6 := mul_le_mul h3 h4 (abs_nonneg _) (by positivity)
    linarith
  calc |siluReal (inner ℝ w x') * inner ℝ u x' - siluReal (inner ℝ w x) * inner ℝ u x| * ‖d‖
      ≤ 3 * R * (‖w‖ * ‖u‖) * ‖x' - x‖ * ‖d‖ := mul_le_mul_of_nonneg_right hb (norm_nonneg d)
    _ = 3 * R * (‖w‖ * ‖u‖ * ‖d‖) * ‖x' - x‖ := by ring

/-- On the ball `‖x‖ ≤ R` a SwiGLU neuron writes at most `R²‖w‖‖u‖‖d‖`. -/
theorem swiglu_ball_bound (w u d : U) {R : ℝ} {x : U} (hx : ‖x‖ ≤ R) :
    ‖swigluWrite w u d x‖ ≤ R ^ 2 * (‖w‖ * ‖u‖ * ‖d‖) := by
  have hR : 0 ≤ R := (norm_nonneg x).trans hx
  rw [swigluWrite_eq, norm_smul, Real.norm_eq_abs, abs_mul]
  have h1 : |siluReal (inner ℝ w x)| ≤ ‖w‖ * R := (siluReal_abs_le_abs _).trans
    ((abs_real_inner_le_norm w x).trans (mul_le_mul_of_nonneg_left hx (norm_nonneg w)))
  have h4 : |inner ℝ u x| ≤ ‖u‖ * R :=
    (abs_real_inner_le_norm u x).trans (mul_le_mul_of_nonneg_left hx (norm_nonneg u))
  calc |siluReal (inner ℝ w x)| * |inner ℝ u x| * ‖d‖ ≤ (‖w‖ * R) * (‖u‖ * R) * ‖d‖ :=
        mul_le_mul_of_nonneg_right (mul_le_mul h1 h4 (abs_nonneg _)
          (mul_nonneg (norm_nonneg w) hR)) (norm_nonneg d)
    _ = R ^ 2 * (‖w‖ * ‖u‖ * ‖d‖) := by ring

/-- A SwiGLU MLP (any finite neuron set) is `3R Σ‖w_j‖‖u_j‖‖d_j‖`-Lipschitz on the ball `‖x‖ ≤ R`. -/
theorem swiglu_mlp_ball_lipschitz {J : Type*} (s : Finset J) (w u d : J → U) {R : ℝ} {x x' : U}
    (hx : ‖x‖ ≤ R) (hx' : ‖x'‖ ≤ R) :
    ‖∑ j ∈ s, swigluWrite (w j) (u j) (d j) x' - ∑ j ∈ s, swigluWrite (w j) (u j) (d j) x‖ ≤
      3 * R * (∑ j ∈ s, ‖w j‖ * ‖u j‖ * ‖d j‖) * ‖x' - x‖ := by
  rw [← sum_sub_distrib, mul_sum, sum_mul]
  exact (norm_sum_le _ _).trans
    (sum_le_sum fun j _ => swiglu_ball_lipschitz (w j) (u j) (d j) hx hx')

/-- A SwiGLU MLP writes at most `R² Σ‖w_j‖‖u_j‖‖d_j‖` on the ball `‖x‖ ≤ R`. -/
theorem swiglu_mlp_ball_bound {J : Type*} (s : Finset J) (w u d : J → U) {R : ℝ} {x : U}
    (hx : ‖x‖ ≤ R) :
    ‖∑ j ∈ s, swigluWrite (w j) (u j) (d j) x‖ ≤ R ^ 2 * ∑ j ∈ s, ‖w j‖ * ‖u j‖ * ‖d j‖ := by
  rw [mul_sum]
  exact (norm_sum_le _ _).trans (sum_le_sum fun j _ => swiglu_ball_bound (w j) (u j) (d j) hx)

theorem swiglu_zero (w u d : U) : swigluWrite w u d 0 = 0 := by
  rw [swigluWrite_eq, inner_zero_right, inner_zero_right, mul_zero, zero_smul]

theorem swiglu_ray_eq (w u d : U) (hw : ‖w‖ = 1) (t : ℝ) :
    swigluWrite w u d (t • w) = (siluReal t * (t * inner ℝ u w)) • d := by
  rw [swigluWrite_eq, real_inner_smul_right, real_inner_smul_right, real_inner_self_eq_norm_sq, hw,
    one_pow, mul_one]

theorem swiglu_shift_eq (w u d : U) (hw : ‖w‖ = 1) (hu : ‖u‖ = 1) (hc : inner ℝ u w = 0)
    (t : ℝ) : swigluWrite w u d (t • w + u) = siluReal t • d := by
  have hc' : inner ℝ w u = 0 := by rw [real_inner_comm]; exact hc
  rw [swigluWrite_eq, inner_add_right, inner_add_right, real_inner_smul_right, real_inner_smul_right,
    real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq, hw, hu, hc, hc']
  norm_num

/-- **The corrected hypotheses are met; the old ones are not** (statement 8 of the plan): a unit SwiGLU
neuron `x ↦ silu⟪w,x⟫⟪u,x⟫ • d` is `3`-Lipschitz and bounded by `1` on the unit sphere (the hypotheses
of `prenorm_residual_step_sphere`, pruning it to `0`), but neither globally Lipschitz nor globally
bounded, which the owned `multilayer_rmsnorm_residual_step_bound` would require. -/
theorem swiglu_unit_sphere_hypotheses_nonvacuous (w u d : U) (hw : ‖w‖ = 1) (hu : ‖u‖ = 1)
    (hd : ‖d‖ = 1) :
    (∀ x x' : U, ‖x‖ = 1 → ‖x'‖ = 1 →
      ‖swigluWrite w u d x' - swigluWrite w u d x‖ ≤ 3 * ‖x' - x‖) ∧
    (∀ x : U, ‖x‖ = 1 → ‖(0 : U) - swigluWrite w u d x‖ ≤ 1) ∧
    (¬ ∃ L : ℝ, ∀ x x' : U, ‖swigluWrite w u d x' - swigluWrite w u d x‖ ≤ L * ‖x' - x‖) ∧
    (¬ ∃ B : ℝ, ∀ x : U, ‖(0 : U) - swigluWrite w u d x‖ ≤ B) := by
  refine ⟨fun x x' hx hx' => ?_, fun x hx => ?_, ?_, ?_⟩
  · simpa [hw, hu, hd] using swiglu_ball_lipschitz w u d hx.le hx'.le
  · simpa [hw, hu, hd] using swiglu_ball_bound w u d hx.le
  · rintro ⟨L, hL⟩
    by_cases hc : inner ℝ u w = 0
    · have h1 := hL ((2 * (|L| + 1)) • w) ((2 * (|L| + 1)) • w + u)
      rw [swiglu_shift_eq w u d hw hu hc, swiglu_ray_eq w u d hw, hc, mul_zero, mul_zero, zero_smul,
        sub_zero, add_sub_cancel_left, hu, mul_one, norm_smul, hd, mul_one, Real.norm_eq_abs] at h1
      have h2 := siluReal_ge_half (show (0 : ℝ) ≤ 2 * (|L| + 1) by positivity)
      linarith [le_abs_self (siluReal (2 * (|L| + 1))), le_abs_self L]
    · have hc0 : 0 < |inner ℝ u w| := abs_pos.mpr hc
      set t : ℝ := 2 * (|L| + 1) / |inner ℝ u w| with ht_def
      have ht : 0 < t := by positivity
      have htc : t * |inner ℝ u w| = 2 * (|L| + 1) := by rw [ht_def]; field_simp
      have h1 := hL 0 (t • w)
      have hs := siluReal_ge_half ht.le
      have hspos : 0 < siluReal t := lt_of_lt_of_le (by positivity) hs
      rw [swiglu_ray_eq w u d hw, swiglu_zero, sub_zero, sub_zero, norm_smul, norm_smul, hd, hw,
        mul_one, mul_one, Real.norm_eq_abs, Real.norm_eq_abs, abs_mul, abs_mul, abs_of_pos hspos,
        abs_of_pos ht] at h1
      have h3 := mul_le_mul_of_nonneg_right hs (mul_nonneg ht.le (abs_nonneg (inner ℝ u w)))
      nlinarith [le_abs_self L]
  · rintro ⟨B, hB⟩
    by_cases hc : inner ℝ u w = 0
    · have h1 := hB ((2 * (|B| + 1)) • w + u)
      rw [swiglu_shift_eq w u d hw hu hc, zero_sub, norm_neg, norm_smul, hd, mul_one,
        Real.norm_eq_abs] at h1
      have h2 := siluReal_ge_half (show (0 : ℝ) ≤ 2 * (|B| + 1) by positivity)
      linarith [le_abs_self (siluReal (2 * (|B| + 1))), le_abs_self B]
    · have hc0 : 0 < |inner ℝ u w| := abs_pos.mpr hc
      set t : ℝ := 2 * (|B| + 1) / |inner ℝ u w| + 1 with ht_def
      have ht : 1 ≤ t := by
        rw [ht_def]; linarith [show 0 ≤ 2 * (|B| + 1) / |inner ℝ u w| by positivity]
      have htc : t * |inner ℝ u w| = 2 * (|B| + 1) + |inner ℝ u w| := by rw [ht_def]; field_simp
      have h1 := hB (t • w)
      have hs := siluReal_ge_half (show 0 ≤ t by linarith)
      have hspos : 0 < siluReal t := lt_of_lt_of_le (by linarith) hs
      rw [swiglu_ray_eq w u d hw, zero_sub, norm_neg, norm_smul, hd, mul_one, Real.norm_eq_abs,
        abs_mul, abs_mul, abs_of_pos hspos, abs_of_pos (by linarith : (0 : ℝ) < t)] at h1
      have h3 := mul_le_mul_of_nonneg_right hs (mul_nonneg (by linarith : (0 : ℝ) ≤ t)
        (abs_nonneg (inner ℝ u w)))
      nlinarith [le_abs_self B, mul_le_mul_of_nonneg_right ht (abs_nonneg (inner ℝ u w))]

/-- **Non-vacuity of the corrected step for real SwiGLU MLPs:** pruning any neuron set `P` from an MLP
on `s ∪ P` meets the sphere hypotheses with `L = 3Σ_s‖w‖‖u‖‖d‖` and `B = Σ_P‖w‖‖u‖‖d‖`. -/
theorem prenorm_residual_step_sphere_swiglu_mlp {J : Type*} (s P : Finset J) (w u d : J → U)
    {h h' : U} (hh : h ≠ 0) (hh' : h' ≠ 0) :
    ‖(h' + ∑ j ∈ s, swigluWrite (w j) (u j) (d j) (‖h'‖⁻¹ • h')) -
        (h + (∑ j ∈ s, swigluWrite (w j) (u j) (d j) (‖h‖⁻¹ • h) +
          ∑ j ∈ P, swigluWrite (w j) (u j) (d j) (‖h‖⁻¹ • h)))‖ ≤
      (1 + 2 * (3 * ∑ j ∈ s, ‖w j‖ * ‖u j‖ * ‖d j‖) / (‖h‖ + ‖h'‖)) * ‖h' - h‖ +
        ∑ j ∈ P, ‖w j‖ * ‖u j‖ * ‖d j‖ := by
  refine prenorm_residual_step_sphere
    (fun x => ∑ j ∈ s, swigluWrite (w j) (u j) (d j) x + ∑ j ∈ P, swigluWrite (w j) (u j) (d j) x)
    (fun x => ∑ j ∈ s, swigluWrite (w j) (u j) (d j) x) (by positivity)
    (fun v v' hv hv' => ?_) (fun v hv => ?_) hh hh'
  · have h1 := swiglu_mlp_ball_lipschitz s w u d hv.le hv'.le
    rwa [mul_one] at h1
  · show ‖∑ j ∈ s, swigluWrite (w j) (u j) (d j) v -
      (∑ j ∈ s, swigluWrite (w j) (u j) (d j) v + ∑ j ∈ P, swigluWrite (w j) (u j) (d j) v)‖ ≤ _
    rw [sub_add_cancel_left, norm_neg]
    have h1 := swiglu_mlp_ball_bound P w u d hv.le
    rwa [one_pow, one_mul] at h1

end SwiGLUWitness

section Witnesses

/-- Dropping `0 < ε` breaks the radial damping conjunct: at `D = 1, ε = -1, x = 2, y = 3` its right
side is negative. -/
theorem dw_radial_damping_needs_pos_eps :
    ¬ (|‖(2 : ℝ)‖ / normScale 1 (-1) (2 : ℝ) - ‖(3 : ℝ)‖ / normScale 1 (-1) (3 : ℝ)| ≤
      -1 * |‖(2 : ℝ)‖ - ‖(3 : ℝ)‖| /
        (min (normScale 1 (-1) (2 : ℝ)) (normScale 1 (-1) (3 : ℝ))) ^ 3) := by
  intro h
  have h2 : 0 < normScale 1 (-1) (2 : ℝ) := by
    unfold normScale; exact Real.sqrt_pos.mpr (by norm_num)
  have h3 : 0 < normScale 1 (-1) (3 : ℝ) := by
    unfold normScale; exact Real.sqrt_pos.mpr (by norm_num)
  have hneg : -1 * |‖(2 : ℝ)‖ - ‖(3 : ℝ)‖| /
      (min (normScale 1 (-1) (2 : ℝ)) (normScale 1 (-1) (3 : ℝ))) ^ 3 < 0 :=
    div_neg_of_neg_of_pos (by norm_num) (pow_pos (lt_min h2 h3) 3)
  linarith [abs_nonneg (‖(2 : ℝ)‖ / normScale 1 (-1) (2 : ℝ) - ‖(3 : ℝ)‖ / normScale 1 (-1) (3 : ℝ))]

/-- Dropping `[Nontrivial E]` breaks the sharp-constant law: on the zero space every map is
`0`-Lipschitz, while `1/√1 ≤ 0` is false. -/
theorem dw_global_lipschitz_sharp_iff_needs_nontrivial :
    (∀ x y : EuclideanSpace ℝ (Fin 0), ‖normVec 1 1 x - normVec 1 1 y‖ ≤ 0 * ‖x - y‖) ∧
      ¬ (1 / Real.sqrt 1 ≤ (0 : ℝ)) := by
  refine ⟨fun x y => ?_, by norm_num⟩
  rw [Subsingleton.elim x y, sub_self, norm_zero, zero_mul]

/-- Dropping `h ≠ 0` breaks the corrected step: `F(v) = 3(1 - |v|)` vanishes on the unit sphere of `ℝ`
(so `L = B = 0`), yet at `h = 0, h' = 1` the left side is `2 > 1`. -/
theorem prenorm_residual_step_sphere_needs_nonzero :
    (∀ u u' : ℝ, ‖u‖ = 1 → ‖u'‖ = 1 → ‖3 * (1 - |u'|) - 3 * (1 - |u|)‖ ≤ 0 * ‖u' - u‖) ∧
      (1 + 2 * 0 / (‖(0 : ℝ)‖ + ‖(1 : ℝ)‖)) * ‖(1 : ℝ) - 0‖ + 0 <
        ‖((1 : ℝ) + 3 * (1 - |‖(1 : ℝ)‖⁻¹ • (1 : ℝ)|)) -
          ((0 : ℝ) + 3 * (1 - |‖(0 : ℝ)‖⁻¹ • (0 : ℝ)|))‖ := by
  refine ⟨fun u u' hu hu' => ?_, by norm_num⟩
  rw [Real.norm_eq_abs] at hu hu'
  rw [hu, hu']; simp

/-- Must-pass instance of the depth law (`a = ρ = 1, B = 0, e_l = 2^l`): `2^N ≤ e^N`. -/
theorem prenorm_depth_product_law_doubling (N : ℕ) : (2 : ℝ) ^ N ≤ Real.exp N := by
  have h := prenorm_depth_product_law N (fun l => (2 : ℝ) ^ l) (fun _ => 1) (fun _ => 1)
    (fun _ => 0) (fun _ => zero_le_one) (fun _ => one_pos) (fun _ => le_rfl) (by positivity)
    (fun l _ => le_of_eq (by ring))
  simpa using h

/-- Dropping `0 ≤ e_0` breaks the depth law: `e_l = -2^l` satisfies every step with `a = ρ = 1, B = 0`,
yet `e_1 = -2 > -e = exp(1)·e_0`. -/
theorem prenorm_depth_product_law_needs_nonneg_start :
    (∀ l : ℕ, -(2 : ℝ) ^ (l + 1) ≤ (1 + 1 / 1) * -(2 : ℝ) ^ l + 0) ∧
      ¬ (-(2 : ℝ) ^ 1 ≤
        Real.exp (∑ _l ∈ range 1, (1 : ℝ) / 1) * (-(2 : ℝ) ^ 0 + ∑ _l ∈ range 1, (0 : ℝ))) := by
  refine ⟨fun l => le_of_eq (by ring), fun h => ?_⟩
  have he : (2 : ℝ) < Real.exp 1 := by
    have := Real.add_one_lt_exp (one_ne_zero (α := ℝ)); linarith
  norm_num at h
  linarith

/-- Non-vacuity of `prenorm_stack_damping_geometric` with a nonzero Lipschitz constant: in `ℝ` the blocks
`F_l(u) = 2^l + u` (`L = 1`, `B = 0`) drive `h_l = 2^l + l` and `h'_l = 2^l + l + 1`, which meet every hypothesis
(growth `‖h_l‖ ≥ 2^l`), and the law gives `‖h'_N - h_N‖ ≤ e⁴` at every depth. -/
theorem prenorm_stack_damping_geometric_nonvacuous (N : ℕ) :
    ‖((2 : ℝ) ^ N + N + 1) - (2 ^ N + N)‖ ≤ Real.exp (2 * 1 / 1 * (2 / (2 - 1))) *
      (‖((2 : ℝ) ^ 0 + (0 : ℕ) + 1) - (2 ^ 0 + (0 : ℕ))‖ + ∑ _l ∈ range N, (0 : ℝ)) := by
  have hpos : ∀ l : ℕ, (0 : ℝ) < 2 ^ l + l := fun l => by positivity
  have hunit : ∀ z : ℝ, 0 < z → ‖z‖⁻¹ • z = 1 := fun z hz => by
    rw [smul_eq_mul, Real.norm_of_nonneg hz.le, inv_mul_cancel₀ hz.ne']
  refine prenorm_stack_damping_geometric N (fun l => (2 : ℝ) ^ l + l) (fun l => (2 : ℝ) ^ l + l + 1)
    (fun l u => (2 : ℝ) ^ l + u) (fun l u => (2 : ℝ) ^ l + u) (fun _ => 1) (fun _ => 0)
    (fun _ => zero_le_one) (fun l u u' _ _ => by simp) (fun l u _ => by simp)
    (fun l => ?_) (fun l => ?_) (fun l _ => (by linarith [hpos l] : (0 : ℝ) < 2 ^ l + l + 1).ne')
    zero_le_one (fun _ => le_rfl) one_pos one_lt_two (fun l _ => ?_)
  · rw [hunit _ (hpos l)]; push_cast; ring
  · rw [hunit _ (by linarith [hpos l])]; push_cast; ring
  · rw [one_mul, Real.norm_of_nonneg (hpos l).le]; linarith [(Nat.cast_nonneg l : (0 : ℝ) ≤ l)]

end Witnesses

end AtlasWhitebox.SwiGLU.DunklWilliamsPreNormDamping
