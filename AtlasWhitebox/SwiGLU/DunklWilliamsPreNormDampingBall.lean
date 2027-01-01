import Mathlib
import AtlasWhitebox.SwiGLU.DunklWilliamsPreNormDamping
import AtlasWhitebox.DecisionContracts.ReadoutConvexity.BiasedPreNormBallDominance

/-!
# RMSNorm with `ε`: `ε`-Stack Damping, the Ball-Wise Sharp Lipschitz Constant and the Dunkl–Williams Funnel

Machine-checked, `0 sorry`, standard axioms only (`propext`, `Classical.choice`, `Quot.sound`); NO DATA / `law` extent.

Companion of `DunklWilliamsPreNormDamping` (same namespace), built on its sharp Dunkl–Williams law
`‖ν(x) - ν(y)‖ ≤ 2‖x - y‖/(σ(x) + σ(y))` (Dunkl & Williams 1964; RMSNorm of Zhang & Sennrich 2019).

**Results.**
1. `prenorm_eps_residual_step`, `prenorm_eps_stack_damping`: the pre-norm step and stack laws with
   RMSNorm `ν = normVec D ε` in front of each block (`ε > 0`). The block hypotheses live on the ball
   `‖u‖ ≤ √D` containing the image of `ν`; the damping factor is `2L/(σ(h) + σ(h'))`, and no state need
   be nonzero. `prenorm_eps_swiglu_stack_damping` instantiates it for SwiGLU MLP stacks that prune any
   neuron subsets (data-free pruning certificate across depth).
2. `normVec_ball_two_point_le` and `normVec_ball_lipschitz_sharp_iff`: on a ball `B(x₀, r)` (`r > 0`) with
   a unit direction orthogonal to `x₀`, `ν` is `L`-Lipschitz iff `1/σ_min ≤ L`, with
   `σ_min = sigmaMin D ε ‖x₀‖ r`. So the isotropic constant of the owned funnel screen is the exact local
   Lipschitz constant (equal-norm tangential pairs near the closest point to `0` approach it). Concrete
   case: `normVec_ball_lipschitz_sharp_plane` (constant exactly `2/√5`). The orthogonal direction is
   needed: in `ℝ`, on a ball inside `(0, ∞)`, only radial pairs exist and the exact constant is the
   radial `ε/σ_min³` (`normVec_ball_lipschitz_sharp_iff_one_dim`, `normVec_ball_lipschitz_one_dim`).
   This is a dimension dichotomy for the local Lipschitz constant of RMSNorm. For balls containing `0`
   no orthogonal direction is needed (`normVec_ball_lipschitz_sharp_iff_of_norm_le`), and the sharp
   global constant `1/√ε` is never attained (`normVec_global_lipschitz_strict`).
3. `prenorm_step_angular_drift_dw`, `prenorm_cumulative_angular_drift_dw` and
   `prenorm_cumulative_angular_drift_inv_radius_dw`: the angular-drift laws of `ResidualDepthDynamics`
   with `B_ℓ/min σ` replaced by `2B_ℓ/(σ(x_{ℓ+1}) + σ(x_ℓ))`, and `√D·B/R` by `2√D·B_ℓ/(R_{ℓ+1} + R_ℓ)`.
4. `dw_funnel_ball_margin_screen`: the funnel screen with deduction `‖a_s - a_j‖·2r/(σ(x₀) + σ_min)`,
   never weaker than the owned `funnel_ball_margin_screen` (`dw_funnel_deduction_le_funnel`). On the
   owned radial family (`D = ε = 1`, `x₀ = 2e`, `r = 3/2`) it evaluates to exactly the bias `b`
   (`radial_ball_dw_funnel_screen_eq`), so it certifies every `b > 0`; the owned funnel certifies only
   `b > 1/√5` (`radial_ball_dw_strictly_beats_funnel`), and the owned exact envelope `b > -1/√5`.
5. Equality and attainment: `dw_normVec_eq_iff` (for `ε > 0` the Dunkl–Williams bound is an equality
   exactly on spheres `‖x‖ = ‖y‖`, strict elsewhere, via `dw_core_strict`); `dw_unit_projection_eq_iff`
   (classical case: equal norms or opposite directions); `prenorm_residual_step_sphere_attained` (the
   corrected step bound is an equality for `F_kept = L • id`, `F_full = (L + B) • id`, `h' = -h`); and
   `dw_normVec_comp_contraction` (the law survives any linear contraction in front of RMSNorm, e.g. the
   mean-centering of LayerNorm). `dw_normVec_dunkl_williams_needs_pos_eps`: the law fails for `ε = -1`.

**NOT claimed.** The ball iff needs a direction orthogonal to `x₀` (dimension `≥ 2`); in dimension one only
balls inside `(0, ∞)` are treated (a ball containing `0` is not). The improved funnel is a sufficient
screen, not the exact envelope of `BiasedPreNormBallDominance`.
-/

set_option autoImplicit false

namespace AtlasWhitebox.SwiGLU.DunklWilliamsPreNormDamping

open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity
open scoped BigOperators
open Finset

section EpsDamping

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

theorem normVec_norm_le_sqrt {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps) (x : E) :
    ‖normVec D eps x‖ ≤ Real.sqrt D := by
  rw [← Real.sqrt_sq (norm_nonneg (normVec D eps x))]
  exact Real.sqrt_le_sqrt (normVec_norm_sq_lt_D hD heps x).le

/-- **The `ε > 0` step:** with RMSNorm `ν` in front of the block and hypotheses only on the ball
`‖u‖ ≤ √D` containing every `ν(h)`, `‖(h' + F_kept(νh')) - (h + F_full(νh))‖ ≤
(1 + 2L/(σ(h) + σ(h')))‖h' - h‖ + B` for all `h, h'`. -/
theorem prenorm_eps_residual_step {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (F_full F_kept : E → E) {L B : ℝ} (hL : 0 ≤ L)
    (hLip : ∀ u u' : E, ‖u‖ ≤ Real.sqrt D → ‖u'‖ ≤ Real.sqrt D →
      ‖F_kept u' - F_kept u‖ ≤ L * ‖u' - u‖)
    (hPrune : ∀ u : E, ‖u‖ ≤ Real.sqrt D → ‖F_kept u - F_full u‖ ≤ B) (h h' : E) :
    ‖(h' + F_kept (normVec D eps h')) - (h + F_full (normVec D eps h))‖ ≤
      (1 + 2 * L / (normScale D eps h + normScale D eps h')) * ‖h' - h‖ + B := by
  have hsplit : (h' + F_kept (normVec D eps h')) - (h + F_full (normVec D eps h)) =
      ((h' - h) + (F_kept (normVec D eps h) - F_full (normVec D eps h))) +
        (F_kept (normVec D eps h') - F_kept (normVec D eps h)) := by abel
  have h1 := hPrune _ (normVec_norm_le_sqrt hD heps h)
  have h2 := (hLip _ _ (normVec_norm_le_sqrt hD heps h) (normVec_norm_le_sqrt hD heps h')).trans
    (mul_le_mul_of_nonneg_left (dw_normVec_dunkl_williams hD heps h' h) hL)
  have h3 := norm_add_le (h' - h) (F_kept (normVec D eps h) - F_full (normVec D eps h))
  have h4 : (1 + 2 * L / (normScale D eps h + normScale D eps h')) * ‖h' - h‖ + B =
      ‖h' - h‖ + B + L * (2 * ‖h' - h‖ / (normScale D eps h' + normScale D eps h)) := by
    rw [add_comm (normScale D eps h') (normScale D eps h)]; ring
  rw [hsplit]
  linarith [norm_add_le ((h' - h) + (F_kept (normVec D eps h) - F_full (normVec D eps h)))
    (F_kept (normVec D eps h') - F_kept (normVec D eps h))]

/-- **Stack law with RMSNorm `ε > 0`:** blocks read `ν(h_l)` and need their hypotheses only on the
ball `‖u‖ ≤ √D`; then `‖h'_N - h_N‖ ≤ exp(Σ_l 2L_l/(σ(h_l) + σ(h'_l)))(‖h'_0 - h_0‖ + Σ_l B_l)`. -/
theorem prenorm_eps_stack_damping {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps) (N : ℕ)
    (h h' : ℕ → E) (F_full F_kept : ℕ → E → E) (L B : ℕ → ℝ) (hL : ∀ l, 0 ≤ L l)
    (hLip : ∀ l (u u' : E), ‖u‖ ≤ Real.sqrt D → ‖u'‖ ≤ Real.sqrt D →
      ‖F_kept l u' - F_kept l u‖ ≤ L l * ‖u' - u‖)
    (hPrune : ∀ l (u : E), ‖u‖ ≤ Real.sqrt D → ‖F_kept l u - F_full l u‖ ≤ B l)
    (hrun : ∀ l, h (l + 1) = h l + F_full l (normVec D eps (h l)))
    (hrun' : ∀ l, h' (l + 1) = h' l + F_kept l (normVec D eps (h' l))) :
    ‖h' N - h N‖ ≤
      Real.exp (∑ l ∈ range N, 2 * L l / (normScale D eps (h l) + normScale D eps (h' l))) *
        (‖h' 0 - h 0‖ + ∑ l ∈ range N, B l) := by
  refine discrete_gronwall_exp N (fun l => ‖h' l - h l‖)
    (fun l => 2 * L l / (normScale D eps (h l) + normScale D eps (h' l))) B
    (fun l _ => div_nonneg (by linarith [hL l])
      (add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)))
    (fun l _ => le_trans (norm_nonneg _) (hPrune l 0 (by rw [norm_zero]; exact Real.sqrt_nonneg _)))
    (norm_nonneg _) (fun l _ => ?_)
  rw [hrun l, hrun' l]
  exact prenorm_eps_residual_step hD heps (F_full l) (F_kept l) (hL l) (hLip l) (hPrune l) _ _

/-- The run hypotheses of the `ε`-stack laws are satisfiable for any blocks and any starts (the runs are
defined by recursion), so `prenorm_eps_stack_damping` and `prenorm_eps_swiglu_stack_damping` are never vacuous. -/
theorem prenorm_eps_runs_exist (D eps : ℝ) (F_full F_kept : ℕ → E → E) (h₀ h₀' : E) :
    ∃ h h' : ℕ → E, h 0 = h₀ ∧ h' 0 = h₀' ∧
      (∀ l, h (l + 1) = h l + F_full l (normVec D eps (h l))) ∧
      (∀ l, h' (l + 1) = h' l + F_kept l (normVec D eps (h' l))) :=
  ⟨fun n => Nat.rec (motive := fun _ => E) h₀ (fun l hl => hl + F_full l (normVec D eps hl)) n,
    fun n => Nat.rec (motive := fun _ => E) h₀' (fun l hl => hl + F_kept l (normVec D eps hl)) n,
    rfl, rfl, fun _ => rfl, fun _ => rfl⟩

section SwiGLUStack

open VerificationKernel.Mechanics.Recovered.EditGauge

/-- **Certified pruning of a deep pre-RMSNorm SwiGLU stack** (`ε > 0`): layer `l` keeps the neurons
`s l` and prunes `P l`; the pruned run stays within
`exp(Σ_l 6√D Σ_{s l}‖w‖‖u‖‖d‖/(σ(h_l) + σ(h'_l)))(‖h'_0 - h_0‖ + Σ_l D Σ_{P l}‖w‖‖u‖‖d‖)`. -/
theorem prenorm_eps_swiglu_stack_damping {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps) {J : Type*}
    (N : ℕ) (s P : ℕ → Finset J) (w u d : ℕ → J → E) (h h' : ℕ → E)
    (hrun : ∀ l, h (l + 1) = h l +
      (∑ j ∈ s l, swigluWrite (w l j) (u l j) (d l j) (normVec D eps (h l)) +
        ∑ j ∈ P l, swigluWrite (w l j) (u l j) (d l j) (normVec D eps (h l))))
    (hrun' : ∀ l, h' (l + 1) = h' l +
      ∑ j ∈ s l, swigluWrite (w l j) (u l j) (d l j) (normVec D eps (h' l))) :
    ‖h' N - h N‖ ≤
      Real.exp (∑ l ∈ range N, 2 * (3 * Real.sqrt D * ∑ j ∈ s l, ‖w l j‖ * ‖u l j‖ * ‖d l j‖) /
          (normScale D eps (h l) + normScale D eps (h' l))) *
        (‖h' 0 - h 0‖ + ∑ l ∈ range N, D * ∑ j ∈ P l, ‖w l j‖ * ‖u l j‖ * ‖d l j‖) := by
  refine prenorm_eps_stack_damping hD heps N h h'
    (fun l x => ∑ j ∈ s l, swigluWrite (w l j) (u l j) (d l j) x +
      ∑ j ∈ P l, swigluWrite (w l j) (u l j) (d l j) x)
    (fun l x => ∑ j ∈ s l, swigluWrite (w l j) (u l j) (d l j) x)
    (fun l => 3 * Real.sqrt D * ∑ j ∈ s l, ‖w l j‖ * ‖u l j‖ * ‖d l j‖)
    (fun l => D * ∑ j ∈ P l, ‖w l j‖ * ‖u l j‖ * ‖d l j‖) (fun l => by positivity)
    (fun l v v' hv hv' => swiglu_mlp_ball_lipschitz (s l) (w l) (u l) (d l) hv hv')
    (fun l v hv => ?_) hrun hrun'
  show ‖∑ j ∈ s l, swigluWrite (w l j) (u l j) (d l j) v -
    (∑ j ∈ s l, swigluWrite (w l j) (u l j) (d l j) v +
      ∑ j ∈ P l, swigluWrite (w l j) (u l j) (d l j) v)‖ ≤ _
  rw [sub_add_cancel_left, norm_neg]
  have h1 := swiglu_mlp_ball_bound (P l) (w l) (u l) (d l) hv
  rwa [Real.sq_sqrt hD.le] at h1

end SwiGLUStack

end EpsDamping

section Ball

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Two points of the ball `B(x₀, r)`: `‖ν(x) - ν(y)‖ ≤ ‖x - y‖/σ_min` (Dunkl–Williams with
`σ(x), σ(y) ≥ σ_min`; the owned funnel screen needs one of the points to be the center). -/
theorem normVec_ball_two_point_le {D eps r : ℝ} (hD : 0 < D) (heps : 0 < eps) {x₀ x y : E}
    (hx : ‖x - x₀‖ ≤ r) (hy : ‖y - x₀‖ ≤ r) :
    ‖normVec D eps x - normVec D eps y‖ ≤ ‖x - y‖ / sigmaMin D eps ‖x₀‖ r := by
  have hm := sigmaMin_pos hD heps ‖x₀‖ r
  have hsx := (sigmaMin_le_min_normScale eps hD hx).trans (min_le_left _ _)
  have hsy := (sigmaMin_le_min_normScale eps hD hy).trans (min_le_left _ _)
  refine (dw_normVec_dunkl_williams hD heps x y).trans ?_
  rw [div_le_div_iff₀ (by linarith) hm]
  nlinarith [mul_le_mul_of_nonneg_left (add_le_add hsx hsy) (norm_nonneg (x - y))]

theorem orthonormal_pair_norm_sq {e w : E} (he : ‖e‖ = 1) (hw : ‖w‖ = 1) (hew : inner ℝ e w = 0)
    (a b : ℝ) : ‖a • e + b • w‖ ^ 2 = a ^ 2 + b ^ 2 := by
  rw [norm_add_sq_real, norm_smul, norm_smul, real_inner_smul_left, real_inner_smul_right, hew,
    he, hw, Real.norm_eq_abs, Real.norm_eq_abs, mul_pow, mul_pow, sq_abs, sq_abs]; ring

/-- Equal-norm tangential pairs: for a unit `w ⊥ p`, `‖ν(p + ηw) - ν(p - ηw)‖ = 2|η|/√(ε + (‖p‖² + η²)/D)`. -/
theorem normVec_tangential_pair {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps) {p w : E}
    (hw : ‖w‖ = 1) (hwp : inner ℝ w p = 0) (η : ℝ) :
    ‖normVec D eps (p + η • w) - normVec D eps (p - η • w)‖ =
      2 * |η| / Real.sqrt (eps + (‖p‖ ^ 2 + η ^ 2) / D) := by
  have hpw : inner ℝ p w = 0 := by rw [real_inner_comm]; exact hwp
  have hn : ∀ s : ℝ, ‖p + s • w‖ ^ 2 = ‖p‖ ^ 2 + s ^ 2 := fun s => by
    rw [norm_add_sq_real, real_inner_smul_right, hpw, norm_smul, hw, Real.norm_eq_abs, mul_one,
      sq_abs]; ring
  have hσ : 0 < Real.sqrt (eps + (‖p‖ ^ 2 + η ^ 2) / D) := Real.sqrt_pos.mpr (by positivity)
  have h1 : normScale D eps (p + η • w) = Real.sqrt (eps + (‖p‖ ^ 2 + η ^ 2) / D) := by
    unfold normScale; rw [hn η]
  have h2 : normScale D eps (p - η • w) = Real.sqrt (eps + (‖p‖ ^ 2 + η ^ 2) / D) := by
    unfold normScale; rw [sub_eq_add_neg, ← neg_smul, hn (-η), neg_sq]
  unfold normVec
  rw [h1, h2, ← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hσ),
    show p + η • w - (p - η • w) = (2 * η) • w by rw [mul_smul, two_smul]; abel, norm_smul, hw,
    Real.norm_eq_abs, abs_mul, abs_two]
  field_simp

/-- **Sharp Lipschitz constant of RMSNorm on a ball:** for `r > 0` and a unit `w ⊥ x₀`, `ν` is
`L`-Lipschitz on `B(x₀, r)` iff `1/σ_min ≤ L`, `σ_min = sigmaMin D ε ‖x₀‖ r`. The bound is the
Dunkl–Williams law; sharpness uses pairs `(m + η)x̂₀ ± ηw` (`m = max(‖x₀‖ - r, 0)`) whose ratio
`1/√(ε + ((m + η)² + η²)/D)` tends to `1/σ_min` as `η → 0⁺`. -/
theorem normVec_ball_lipschitz_sharp_iff {D eps r : ℝ} (hD : 0 < D) (heps : 0 < eps) (hr : 0 < r)
    {x₀ w : E} (hw : ‖w‖ = 1) (hwx : inner ℝ w x₀ = 0) (L : ℝ) :
    (∀ x y : E, ‖x - x₀‖ ≤ r → ‖y - x₀‖ ≤ r →
        ‖normVec D eps x - normVec D eps y‖ ≤ L * ‖x - y‖) ↔
      1 / sigmaMin D eps ‖x₀‖ r ≤ L := by
  have hm := sigmaMin_pos hD heps ‖x₀‖ r
  refine ⟨fun H => ?_, fun hL x y hx hy => ?_⟩
  · by_contra hlt'
    have hLm : L * sigmaMin D eps ‖x₀‖ r < 1 := by
      have hlt := not_le.mp hlt'
      rwa [lt_div_iff₀ hm] at hlt
    suffices hex : ∃ p : E, ∃ η : ℝ, 0 < η ∧ inner ℝ w p = 0 ∧ ‖p + η • w - x₀‖ ≤ r ∧
        ‖p - η • w - x₀‖ ≤ r ∧ L * Real.sqrt (eps + (‖p‖ ^ 2 + η ^ 2) / D) < 1 by
      obtain ⟨p, η, hη, hwp, h1, h2, hlt⟩ := hex
      have hH := H _ _ h1 h2
      rw [normVec_tangential_pair hD heps hw hwp η,
        show p + η • w - (p - η • w) = (2 * η) • w by rw [mul_smul, two_smul]; abel, norm_smul, hw,
        Real.norm_eq_abs, abs_of_pos hη, abs_of_pos (by positivity : (0 : ℝ) < 2 * η)] at hH
      have hσ : 0 < Real.sqrt (eps + (‖p‖ ^ 2 + η ^ 2) / D) := Real.sqrt_pos.mpr (by positivity)
      rw [div_le_iff₀ hσ] at hH
      nlinarith
    rcases eq_or_ne x₀ 0 with rfl | hx0
    · have hsm : sigmaMin D eps ‖(0 : E)‖ r = Real.sqrt (eps + ((0 : ℝ) ^ 2 + 0 ^ 2) / D) := by
        unfold sigmaMin; rw [norm_zero, zero_sub, max_eq_right (by linarith)]; ring_nf
      have hcont : ContinuousAt (fun η : ℝ => L * Real.sqrt (eps + ((0 : ℝ) ^ 2 + η ^ 2) / D)) 0 := by
        fun_prop
      obtain ⟨η, hη, hηr, hlt⟩ := exists_pos_lt_of_continuousAt hcont (by rwa [← hsm]) hr
      have hb : ∀ s : ℝ, |s| ≤ r → ‖(0 : E) + s • w - 0‖ ≤ r := fun s hs => by
        rw [zero_add, sub_zero, norm_smul, hw, mul_one, Real.norm_eq_abs]; exact hs
      refine ⟨0, η, hη, inner_zero_right _, hb η (by rwa [abs_of_pos hη]), ?_, by simpa using hlt⟩
      rw [zero_sub, sub_zero, norm_neg, norm_smul, hw, mul_one, Real.norm_eq_abs, abs_of_pos hη]
      exact hηr
    · have hn0 : 0 < ‖x₀‖ := norm_pos_iff.mpr hx0
      set m := max (‖x₀‖ - r) 0 with hm_def
      set μ := ‖x₀‖ - m with hμ_def
      have hμpos : 0 < μ := by
        rw [hμ_def, hm_def]; rcases le_total (‖x₀‖ - r) 0 with h | h
        · rw [max_eq_right h]; linarith
        · rw [max_eq_left h]; linarith
      have hμr : μ ≤ r := by rw [hμ_def, hm_def]; linarith [le_max_left (‖x₀‖ - r) 0]
      have hm0 : 0 ≤ m := le_max_right _ _
      set e : E := ‖x₀‖⁻¹ • x₀ with he_def
      have he : ‖e‖ = 1 := by
        rw [he_def, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hn0), inv_mul_cancel₀ hn0.ne']
      have hx0e : x₀ = ‖x₀‖ • e := by rw [he_def, smul_smul, mul_inv_cancel₀ hn0.ne', one_smul]
      have hwe : inner ℝ w e = 0 := by rw [he_def, real_inner_smul_right, hwx, mul_zero]
      have hew : inner ℝ e w = 0 := by rw [real_inner_comm]; exact hwe
      have hsm : sigmaMin D eps ‖x₀‖ r = Real.sqrt (eps + ((m + 0) ^ 2 + 0 ^ 2) / D) := by
        unfold sigmaMin; rw [← hm_def]; ring_nf
      have hcont : ContinuousAt (fun η : ℝ => L * Real.sqrt (eps + ((m + η) ^ 2 + η ^ 2) / D)) 0 := by
        fun_prop
      obtain ⟨η, hη, hημ, hlt⟩ := exists_pos_lt_of_continuousAt hcont (by rwa [← hsm]) hμpos
      have hvec : ∀ s : ℝ, (m + η) • e + s • w - x₀ = (η - μ) • e + s • w := fun s => by
        conv_lhs => rw [hx0e]
        rw [hμ_def, sub_smul, sub_smul, add_smul]
        abel
      have hball : ∀ s : ℝ, s ^ 2 = η ^ 2 → ‖(m + η) • e + s • w - x₀‖ ≤ r := fun s hs => by
        rw [hvec s]
        have hsq : ‖(η - μ) • e + s • w‖ ^ 2 ≤ r ^ 2 := by
          rw [orthonormal_pair_norm_sq he hw hew, hs]
          nlinarith [mul_nonneg hη.le (sub_nonneg.mpr hημ), mul_le_mul hμr hμr hμpos.le hr.le]
        exact (pow_le_pow_iff_left₀ (norm_nonneg _) hr.le two_ne_zero).mp hsq
      have hpn : ‖(m + η) • e‖ = m + η := by
        rw [norm_smul, he, mul_one, Real.norm_eq_abs, abs_of_pos (by linarith)]
      refine ⟨(m + η) • e, η, hη, by rw [real_inner_smul_right, hwe, mul_zero], hball η rfl, ?_,
        by rwa [hpn]⟩
      have h2 := hball (-η) (neg_sq η)
      rwa [neg_smul, ← sub_eq_add_neg] at h2
  · refine (normVec_ball_two_point_le hD heps hx hy).trans ?_
    rw [div_eq_mul_one_div, mul_comm]
    exact mul_le_mul_of_nonneg_right hL (norm_nonneg _)

/-- **Balls containing `0`:** in any nontrivial space, for `r > 0` and `‖x₀‖ ≤ r`, `ν` is `L`-Lipschitz on
`B(x₀, r)` iff `1/σ_min ≤ L` (here `σ_min = √ε`); the radial pairs `(t•û, 0)` have ratio `1/σ(t) → 1/√ε`,
so no orthogonal direction is needed. -/
theorem normVec_ball_lipschitz_sharp_iff_of_norm_le [Nontrivial E] {D eps r : ℝ} (hD : 0 < D)
    (heps : 0 < eps) (hr : 0 < r) {x₀ : E} (h0 : ‖x₀‖ ≤ r) (L : ℝ) :
    (∀ x y : E, ‖x - x₀‖ ≤ r → ‖y - x₀‖ ≤ r →
        ‖normVec D eps x - normVec D eps y‖ ≤ L * ‖x - y‖) ↔
      1 / sigmaMin D eps ‖x₀‖ r ≤ L := by
  have hm := sigmaMin_pos hD heps ‖x₀‖ r
  refine ⟨fun H => ?_, fun hL x y hx hy => ?_⟩
  · have hsm : sigmaMin D eps ‖x₀‖ r = Real.sqrt (eps + (0 : ℝ) ^ 2 / D) := by
      unfold sigmaMin; rw [max_eq_right (by linarith)]
    obtain ⟨e, he, hx0e⟩ : ∃ e : E, ‖e‖ = 1 ∧ x₀ = ‖x₀‖ • e := by
      rcases eq_or_ne x₀ 0 with rfl | hx0
      · obtain ⟨v, hv⟩ := exists_ne (0 : E)
        exact ⟨‖v‖⁻¹ • v, norm_inv_norm_smul_self hv, by rw [norm_zero, zero_smul]⟩
      · exact ⟨‖x₀‖⁻¹ • x₀, norm_inv_norm_smul_self hx0, by
          rw [smul_smul, mul_inv_cancel₀ (norm_ne_zero_iff.mpr hx0), one_smul]⟩
    have hbound : ∀ t : ℝ, 0 < t → t ≤ r → 1 ≤ L * Real.sqrt (eps + t ^ 2 / D) := by
      intro t ht htr
      have hin : ‖t • e - x₀‖ ≤ r := by
        rw [hx0e, ← sub_smul, norm_smul, he, mul_one, Real.norm_eq_abs, abs_le]
        constructor <;> linarith [norm_nonneg x₀]
      have hz : ‖(0 : E) - x₀‖ ≤ r := by rw [zero_sub, norm_neg]; exact h0
      have H1 := H _ _ hin hz
      have hte : ‖t • e‖ = t := by rw [norm_smul, he, mul_one, Real.norm_eq_abs, abs_of_pos ht]
      have hσ : 0 < Real.sqrt (eps + t ^ 2 / D) := Real.sqrt_pos.mpr (by positivity)
      have hν0 : normVec D eps (0 : E) = 0 := by unfold normVec; rw [smul_zero]
      have hνt : ‖normVec D eps (t • e)‖ = t / Real.sqrt (eps + t ^ 2 / D) := by
        unfold normVec normScale
        rw [hte, norm_smul, hte, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hσ), inv_mul_eq_div]
      rw [hν0, sub_zero, sub_zero, hνt, hte, div_le_iff₀ hσ] at H1
      nlinarith
    by_contra hlt'
    have hLm : L * Real.sqrt (eps + (0 : ℝ) ^ 2 / D) < 1 := by
      have hlt := not_le.mp hlt'
      rwa [lt_div_iff₀ hm, hsm] at hlt
    have hcont : ContinuousAt (fun t : ℝ => L * Real.sqrt (eps + t ^ 2 / D)) 0 := by fun_prop
    obtain ⟨t, ht, htr, hlt⟩ := exists_pos_lt_of_continuousAt hcont hLm hr
    exact absurd (hbound t ht htr) (not_le.mpr hlt)
  · refine (normVec_ball_two_point_le hD heps hx hy).trans ?_
    rw [div_eq_mul_one_div, mul_comm]
    exact mul_le_mul_of_nonneg_right hL (norm_nonneg _)

/-- **The sharp global constant is never attained:** for `x ≠ y`, `‖ν(x) - ν(y)‖ < ‖x - y‖/√ε`
(Dunkl–Williams with `σ(x) + σ(y) > 2√ε` unless `x = y = 0`). -/
theorem normVec_global_lipschitz_strict {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps) {x y : E}
    (hxy : x ≠ y) :
    ‖normVec D eps x - normVec D eps y‖ < ‖x - y‖ / Real.sqrt eps := by
  have hse : 0 < Real.sqrt eps := Real.sqrt_pos.mpr heps
  have hge : ∀ z : E, Real.sqrt eps ≤ normScale D eps z := fun z =>
    Real.sqrt_le_sqrt (le_add_of_nonneg_right (by positivity))
  have hgt : ∀ z : E, z ≠ 0 → Real.sqrt eps < normScale D eps z := fun z hz =>
    Real.sqrt_lt_sqrt heps.le (lt_add_of_pos_right _ (by have := norm_pos_iff.mpr hz; positivity))
  have hsum : 2 * Real.sqrt eps < normScale D eps x + normScale D eps y := by
    rcases eq_or_ne x 0 with rfl | hx
    · linarith [hge (0 : E), hgt y (Ne.symm hxy)]
    · linarith [hgt x hx, hge y]
  have hd : 0 < ‖x - y‖ := norm_pos_iff.mpr (sub_ne_zero.mpr hxy)
  refine (dw_normVec_dunkl_williams hD heps x y).trans_lt ?_
  rw [div_lt_div_iff₀ (by linarith) hse]
  nlinarith

/-- Concrete case (`ℝ²`, `D = ε = 1`, ball `B((2, 0), 3/2)`): the best Lipschitz constant of `ν` on the
ball is exactly `2/√5` (also the non-vacuity witness of `normVec_ball_lipschitz_sharp_iff`). -/
theorem normVec_ball_lipschitz_sharp_plane (L : ℝ) :
    (∀ x y : EuclideanSpace ℝ (Fin 2),
        ‖x - (2 : ℝ) • EuclideanSpace.single (0 : Fin 2) (1 : ℝ)‖ ≤ 3 / 2 →
        ‖y - (2 : ℝ) • EuclideanSpace.single (0 : Fin 2) (1 : ℝ)‖ ≤ 3 / 2 →
        ‖normVec 1 1 x - normVec 1 1 y‖ ≤ L * ‖x - y‖) ↔ 2 / Real.sqrt 5 ≤ L := by
  have hw : ‖EuclideanSpace.single (1 : Fin 2) (1 : ℝ)‖ = 1 := by simp
  have hwx : inner ℝ (EuclideanSpace.single (1 : Fin 2) (1 : ℝ))
      ((2 : ℝ) • EuclideanSpace.single (0 : Fin 2) (1 : ℝ)) = 0 := by
    simp [EuclideanSpace.inner_single_left]
  have hn : ‖(2 : ℝ) • EuclideanSpace.single (0 : Fin 2) (1 : ℝ)‖ = 2 := by
    rw [norm_smul]; simp
  have hsig : sigmaMin 1 1 ‖(2 : ℝ) • EuclideanSpace.single (0 : Fin 2) (1 : ℝ)‖ (3 / 2) =
      Real.sqrt 5 / 2 := by
    unfold sigmaMin
    rw [hn, show max ((2 : ℝ) - 3 / 2) 0 = 1 / 2 by norm_num,
      show (1 : ℝ) + (1 / 2) ^ 2 / 1 = 5 / 4 by norm_num,
      Real.sqrt_div (by norm_num : (0 : ℝ) ≤ 5),
      show Real.sqrt 4 = 2 by rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]]
  rw [normVec_ball_lipschitz_sharp_iff one_pos one_pos (by norm_num) hw hwx L, hsig,
    show 1 / (Real.sqrt 5 / 2) = 2 / Real.sqrt 5 by field_simp]

/-- The orthogonal direction cannot be dropped: in `ℝ` on `B(2, 1)` (`D = ε = 1`) the radial damping
gives `ν` the Lipschitz constant `1/√2³ = ε/σ_min³`, strictly below `1/σ_min = 1/√2`. -/
theorem normVec_ball_lipschitz_one_dim :
    (∀ x y : ℝ, ‖x - 2‖ ≤ 1 → ‖y - 2‖ ≤ 1 →
      ‖normVec 1 1 x - normVec 1 1 y‖ ≤ 1 / Real.sqrt 2 ^ 3 * ‖x - y‖) ∧
    1 / Real.sqrt 2 ^ 3 < 1 / sigmaMin 1 1 ‖(2 : ℝ)‖ 1 := by
  have hs2 : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr two_pos
  have h3 : Real.sqrt 2 ^ 3 = 2 * Real.sqrt 2 := by
    rw [pow_succ, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
  have hsig : sigmaMin 1 1 ‖(2 : ℝ)‖ 1 = Real.sqrt 2 := by
    unfold sigmaMin; norm_num
  refine ⟨fun x y hx hy => ?_, ?_⟩
  · rw [Real.norm_eq_abs, abs_le] at hx hy
    have hg : ∀ z : ℝ, 0 < z → normVec 1 1 z = ‖z‖ / normScale 1 1 z := fun z hz => by
      unfold normVec; rw [smul_eq_mul, Real.norm_eq_abs, abs_of_pos hz, div_eq_inv_mul]
    have hσ : ∀ z : ℝ, 1 ≤ z → Real.sqrt 2 ≤ normScale 1 1 z := fun z hz => by
      unfold normScale
      exact Real.sqrt_le_sqrt (by rw [Real.norm_eq_abs, abs_of_pos (by linarith)]; nlinarith)
    have hmin : Real.sqrt 2 ≤ min (normScale 1 1 x) (normScale 1 1 y) :=
      le_min (hσ x (by linarith)) (hσ y (by linarith))
    rw [hg x (by linarith), hg y (by linarith), Real.norm_eq_abs]
    refine (dw_radial_damping one_pos one_pos x y).trans ?_
    rw [one_mul]
    calc |‖x‖ - ‖y‖| / min (normScale 1 1 x) (normScale 1 1 y) ^ 3
        ≤ ‖x - y‖ / Real.sqrt 2 ^ 3 := div_le_div₀ (norm_nonneg _) (abs_norm_sub_norm_le x y)
          (pow_pos hs2 3) (pow_le_pow_left₀ hs2.le hmin 3)
      _ = 1 / Real.sqrt 2 ^ 3 * ‖x - y‖ := by ring
  · rw [hsig, h3, div_lt_div_iff₀ (by positivity) hs2]
    linarith

end Ball

section OneDim

/-- **Exact one-dimensional constant:** on a ball `[x₀ - r, x₀ + r] ⊂ (0, ∞)` of `ℝ`, `ν` is `L`-Lipschitz
iff `ε/σ_min³ ≤ L`. Together with `normVec_ball_lipschitz_sharp_iff` this is the dimension dichotomy:
the local constant is `1/σ_min` when a tangential direction exists and the radial `ε/σ_min³` when not. -/
theorem normVec_ball_lipschitz_sharp_iff_one_dim {D eps r x₀ : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (hr : 0 < r) (hrx : r < x₀) (L : ℝ) :
    (∀ x y : ℝ, ‖x - x₀‖ ≤ r → ‖y - x₀‖ ≤ r →
        ‖normVec D eps x - normVec D eps y‖ ≤ L * ‖x - y‖) ↔
      eps / sigmaMin D eps ‖x₀‖ r ^ 3 ≤ L := by
  have hm : 0 < x₀ - r := by linarith
  have hsm : sigmaMin D eps ‖x₀‖ r = normScale D eps (x₀ - r) := by
    unfold sigmaMin normScale
    rw [Real.norm_of_nonneg (by linarith : (0 : ℝ) ≤ x₀), max_eq_left hm.le,
      Real.norm_of_nonneg hm.le]
  have hσm := normScale_pos hD heps (x₀ - r)
  have hg : ∀ t : ℝ, 0 < t → normVec D eps t = ‖t‖ / normScale D eps t := fun t ht => by
    unfold normVec; rw [smul_eq_mul, Real.norm_of_nonneg ht.le, div_eq_inv_mul]
  have hball : ∀ t : ℝ, ‖t - x₀‖ ≤ r → x₀ - r ≤ t := fun t ht => by
    rw [Real.norm_eq_abs, abs_le] at ht; linarith
  rw [hsm]
  constructor
  · intro H
    by_contra hlt'
    have hlt := not_le.mp hlt'
    have hσm' : normScale D eps (x₀ - r) = Real.sqrt (eps + (x₀ - r + 0) ^ 2 / D) := by
      unfold normScale; rw [Real.norm_of_nonneg hm.le, add_zero]
    have hcont : ContinuousAt (fun η : ℝ => L - eps * (2 * (x₀ - r) + η) /
        (Real.sqrt (eps + (x₀ - r + η) ^ 2 / D) * normScale D eps (x₀ - r) *
          ((x₀ - r + η) * normScale D eps (x₀ - r) +
            (x₀ - r) * Real.sqrt (eps + (x₀ - r + η) ^ 2 / D)))) 0 := by
      refine continuousAt_const.sub (ContinuousAt.div (by fun_prop) (by fun_prop) ?_)
      rw [← hσm']; positivity
    have h0 : L - eps * (2 * (x₀ - r) + 0) /
        (Real.sqrt (eps + (x₀ - r + 0) ^ 2 / D) * normScale D eps (x₀ - r) *
          ((x₀ - r + 0) * normScale D eps (x₀ - r) +
            (x₀ - r) * Real.sqrt (eps + (x₀ - r + 0) ^ 2 / D))) < 0 := by
      rw [← hσm', show eps * (2 * (x₀ - r) + 0) / (normScale D eps (x₀ - r) *
          normScale D eps (x₀ - r) * ((x₀ - r + 0) * normScale D eps (x₀ - r) +
            (x₀ - r) * normScale D eps (x₀ - r))) = eps / normScale D eps (x₀ - r) ^ 3 by
          field_simp; ring]
      linarith
    obtain ⟨η, hη, hη2r, hφ⟩ := exists_pos_lt_of_continuousAt hcont h0 (by linarith : 0 < 2 * r)
    have hS : normScale D eps (x₀ - r + η) = Real.sqrt (eps + (x₀ - r + η) ^ 2 / D) := by
      unfold normScale; rw [Real.norm_of_nonneg (by linarith)]
    have hgap := dw_radial_gap hD heps (x₀ - r + η) (x₀ - r)
    rw [Real.norm_of_nonneg (by linarith : (0 : ℝ) ≤ x₀ - r + η), Real.norm_of_nonneg hm.le,
      hS] at hgap
    have hval : ‖normVec D eps (x₀ - r + η) - normVec D eps (x₀ - r)‖ =
        η * (eps * (2 * (x₀ - r) + η) / (Real.sqrt (eps + (x₀ - r + η) ^ 2 / D) *
          normScale D eps (x₀ - r) * ((x₀ - r + η) * normScale D eps (x₀ - r) +
            (x₀ - r) * Real.sqrt (eps + (x₀ - r + η) ^ 2 / D)))) := by
      rw [hg _ (by linarith), hg _ hm, Real.norm_of_nonneg (by linarith : (0 : ℝ) ≤ x₀ - r + η),
        Real.norm_of_nonneg hm.le, hS, hgap, Real.norm_eq_abs,
        abs_of_nonneg (div_nonneg (mul_nonneg heps.le (by nlinarith)) (by positivity))]
      ring
    have hx : ‖x₀ - r + η - x₀‖ ≤ r := by rw [Real.norm_eq_abs, abs_le]; constructor <;> linarith
    have hy : ‖x₀ - r - x₀‖ ≤ r := by rw [Real.norm_eq_abs, abs_le]; constructor <;> linarith
    have H1 := H _ _ hx hy
    rw [hval, show x₀ - r + η - (x₀ - r) = η by ring, Real.norm_eq_abs, abs_of_pos hη] at H1
    nlinarith
  · intro hL x y hx hy
    have hxm := hball x hx
    have hym := hball y hy
    have hσge : ∀ t : ℝ, x₀ - r ≤ t → normScale D eps (x₀ - r) ≤ normScale D eps t := fun t ht =>
      normScale_mono hD (by rw [Real.norm_of_nonneg hm.le, Real.norm_of_nonneg (by linarith)]; exact ht)
    have hmin : normScale D eps (x₀ - r) ≤ min (normScale D eps x) (normScale D eps y) :=
      le_min (hσge x hxm) (hσge y hym)
    rw [hg x (by linarith), hg y (by linarith), Real.norm_eq_abs]
    refine (dw_radial_damping hD heps x y).trans ?_
    calc eps * |‖x‖ - ‖y‖| / min (normScale D eps x) (normScale D eps y) ^ 3
        ≤ eps * ‖x - y‖ / normScale D eps (x₀ - r) ^ 3 :=
          div_le_div₀ (by positivity) (mul_le_mul_of_nonneg_left (abs_norm_sub_norm_le x y) heps.le)
            (pow_pos hσm 3) (pow_le_pow_left₀ hσm.le hmin 3)
      _ = eps / normScale D eps (x₀ - r) ^ 3 * ‖x - y‖ := by ring
      _ ≤ L * ‖x - y‖ := mul_le_mul_of_nonneg_right hL (norm_nonneg _)

end OneDim

section AngularDrift

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Sharper angular drift per pre-norm layer:** `x_{ℓ+1} = x_ℓ + f_ℓ(ν(x_ℓ))` with `‖f_ℓ(ν(x_ℓ))‖ ≤ B_ℓ`
moves the normalized state by at most `2B_ℓ/(σ(x_{ℓ+1}) + σ(x_ℓ))`, improving the owned
`prenorm_step_angular_drift_le` (`B_ℓ/min σ`). -/
theorem prenorm_step_angular_drift_dw {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps) (x : ℕ → E)
    (f : ℕ → E → E) (B : ℕ → ℝ) (ℓ : ℕ) (hstep : x (ℓ + 1) = x ℓ + f ℓ (normVec D eps (x ℓ)))
    (hb : ‖f ℓ (normVec D eps (x ℓ))‖ ≤ B ℓ) :
    ‖normVec D eps (x (ℓ + 1)) - normVec D eps (x ℓ)‖ ≤
      2 * B ℓ / (normScale D eps (x (ℓ + 1)) + normScale D eps (x ℓ)) := by
  have hdiff : x (ℓ + 1) - x ℓ = f ℓ (normVec D eps (x ℓ)) := by rw [hstep]; abel
  refine (dw_normVec_dunkl_williams hD heps _ _).trans ?_
  rw [hdiff]
  exact div_le_div_of_nonneg_right (by linarith)
    (add_pos (normScale_pos hD heps _) (normScale_pos hD heps _)).le

/-- **Sharper cumulative angular drift** across `L` pre-norm layers:
`‖ν(x_L) - ν(x_0)‖ ≤ Σ_{ℓ<L} 2B_ℓ/(σ(x_{ℓ+1}) + σ(x_ℓ))` (the owned
`prenorm_cumulative_angular_drift_le` has `B_ℓ/min σ`). -/
theorem prenorm_cumulative_angular_drift_dw {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (x : ℕ → E) (f : ℕ → E → E) (B : ℕ → ℝ) (L : ℕ)
    (hstep : ∀ ℓ, x (ℓ + 1) = x ℓ + f ℓ (normVec D eps (x ℓ)))
    (hb : ∀ ℓ, ‖f ℓ (normVec D eps (x ℓ))‖ ≤ B ℓ) :
    ‖normVec D eps (x L) - normVec D eps (x 0)‖ ≤
      ∑ ℓ ∈ range L, 2 * B ℓ / (normScale D eps (x (ℓ + 1)) + normScale D eps (x ℓ)) := by
  induction L with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ]
    have h1 := prenorm_step_angular_drift_dw hD heps x f B n (hstep n) (hb n)
    have h2 := norm_add_le (normVec D eps (x n) - normVec D eps (x 0))
      (normVec D eps (x (n + 1)) - normVec D eps (x n))
    rw [show normVec D eps (x n) - normVec D eps (x 0) +
      (normVec D eps (x (n + 1)) - normVec D eps (x n)) =
        normVec D eps (x (n + 1)) - normVec D eps (x 0) by abel] at h2
    linarith

/-- Inverse-radius form: if `R_ℓ ≤ ‖x_ℓ‖` (`R_ℓ > 0`) for every `ℓ ≤ L`, the cumulative angular drift is at
most `Σ_{ℓ<L} 2√D·B_ℓ/(R_{ℓ+1} + R_ℓ)`. -/
theorem prenorm_cumulative_angular_drift_inv_radius_dw {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (x : ℕ → E) (f : ℕ → E → E) (B R : ℕ → ℝ) (L : ℕ)
    (hstep : ∀ ℓ, x (ℓ + 1) = x ℓ + f ℓ (normVec D eps (x ℓ)))
    (hb : ∀ ℓ, ‖f ℓ (normVec D eps (x ℓ))‖ ≤ B ℓ) (hR : ∀ ℓ ≤ L, 0 < R ℓ ∧ R ℓ ≤ ‖x ℓ‖) :
    ‖normVec D eps (x L) - normVec D eps (x 0)‖ ≤
      ∑ ℓ ∈ range L, 2 * Real.sqrt D * B ℓ / (R (ℓ + 1) + R ℓ) := by
  have hsD := Real.sqrt_pos.mpr hD
  have hσ : ∀ ℓ ≤ L, R ℓ / Real.sqrt D ≤ normScale D eps (x ℓ) := fun ℓ hℓ => by
    unfold normScale
    rw [Real.le_sqrt (by have := (hR ℓ hℓ).1; positivity) (by positivity), div_pow,
      Real.sq_sqrt hD.le]
    have := div_le_div_of_nonneg_right (pow_le_pow_left₀ (hR ℓ hℓ).1.le (hR ℓ hℓ).2 2) hD.le
    linarith
  refine (prenorm_cumulative_angular_drift_dw hD heps x f B L hstep hb).trans
    (sum_le_sum fun ℓ hℓ => ?_)
  have hl := mem_range.mp hℓ
  have hB0 : 0 ≤ B ℓ := le_trans (norm_nonneg _) (hb ℓ)
  have hR1 := (hR (ℓ + 1) hl).1
  have hR0 := (hR ℓ hl.le).1
  rw [show 2 * Real.sqrt D * B ℓ / (R (ℓ + 1) + R ℓ) =
    2 * B ℓ / (R (ℓ + 1) / Real.sqrt D + R ℓ / Real.sqrt D) by field_simp]
  exact div_le_div_of_nonneg_left (by positivity) (by positivity)
    (add_le_add (hσ (ℓ + 1) hl) (hσ ℓ hl.le))

end AngularDrift

section Equality

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Strict Dunkl–Williams core: strict co-monotonicity gives a strict inequality. -/
theorem dw_core_strict {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (x y : E)
    (hco : 0 < (a - b) * (b * ‖x‖ - a * ‖y‖)) :
    ‖a⁻¹ • x - b⁻¹ • y‖ < 2 * ‖x - y‖ / (a + b) := by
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
  have hpq : 0 < ‖x‖ + ‖y‖ := by
    rcases (add_nonneg (norm_nonneg x) (norm_nonneg y)).eq_or_lt with h0 | h0
    · have hx : ‖x‖ = 0 := by linarith [norm_nonneg x, norm_nonneg y]
      have hy : ‖y‖ = 0 := by linarith [norm_nonneg x, norm_nonneg y]
      rw [hx, hy] at hco; simp at hco
    · exact h0
  have hK : 0 < 2 * (a * b) * (‖x‖ + ‖y‖) + (a + b) * (b * ‖x‖ + a * ‖y‖) := by positivity
  have hid : 4 * (a * b) ^ 2 * (‖x‖ ^ 2 - 2 * inner ℝ x y + ‖y‖ ^ 2) -
      (a + b) ^ 2 * (b ^ 2 * ‖x‖ ^ 2 - 2 * (a * b) * inner ℝ x y + a ^ 2 * ‖y‖ ^ 2) =
      2 * (a * b) * (a - b) ^ 2 * (inner ℝ x y + ‖x‖ * ‖y‖) +
        (a - b) * (b * ‖x‖ - a * ‖y‖) *
          (2 * (a * b) * (‖x‖ + ‖y‖) + (a + b) * (b * ‖x‖ + a * ‖y‖)) := by ring
  have h1 : 0 ≤ 2 * (a * b) * (a - b) ^ 2 * (inner ℝ x y + ‖x‖ * ‖y‖) :=
    mul_nonneg (mul_nonneg (by positivity) (sq_nonneg _)) (by linarith)
  have h2 := mul_pos hco hK
  rw [← hsq, show ‖x‖ ^ 2 - 2 * inner ℝ x y + ‖y‖ ^ 2 = ‖x - y‖ ^ 2 from
    (norm_sub_sq_real x y).symm] at hid
  have hlin : (a + b) * ‖b • x - a • y‖ < 2 * (a * b) * ‖x - y‖ := by
    refine (pow_lt_pow_iff_left₀ (by positivity) (by positivity) two_ne_zero).mp ?_
    rw [mul_pow, mul_pow, mul_pow]; nlinarith [hid]
  rw [hrew, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hab), inv_mul_lt_iff₀ hab,
    mul_div_assoc', lt_div_iff₀ (by positivity)]
  nlinarith [hlin]

omit [InnerProductSpace ℝ E] in
theorem normScale_comono_strict {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps) {x y : E}
    (h : ‖x‖ ≠ ‖y‖) :
    0 < (normScale D eps x - normScale D eps y) *
      (normScale D eps y * ‖x‖ - normScale D eps x * ‖y‖) := by
  have key : ∀ p q : E, ‖q‖ < ‖p‖ → normScale D eps q < normScale D eps p ∧
      normScale D eps p * ‖q‖ < normScale D eps q * ‖p‖ := fun p q hpq => by
    have hsq : ‖q‖ ^ 2 < ‖p‖ ^ 2 := pow_lt_pow_left₀ hpq (norm_nonneg q) two_ne_zero
    refine ⟨Real.sqrt_lt_sqrt (by positivity) (by
      have := div_lt_div_of_pos_right hsq hD; linarith), ?_⟩
    have hdiff : (normScale D eps q * ‖p‖) ^ 2 - (normScale D eps p * ‖q‖) ^ 2 =
        eps * (‖p‖ ^ 2 - ‖q‖ ^ 2) := by
      rw [mul_pow, mul_pow, normScale_sq hD heps.le p, normScale_sq hD heps.le q]; ring
    refine (pow_lt_pow_iff_left₀ (mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg q))
      (mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg p)) two_ne_zero).mp ?_
    show (normScale D eps p * ‖q‖) ^ 2 < (normScale D eps q * ‖p‖) ^ 2
    nlinarith [mul_pos heps (sub_pos.mpr hsq)]
  rcases lt_or_gt_of_ne h with hlt | hlt
  · obtain ⟨h1, h2⟩ := key y x hlt
    exact mul_pos_of_neg_of_neg (by linarith) (by linarith)
  · obtain ⟨h1, h2⟩ := key x y hlt
    exact mul_pos (by linarith) (by linarith)

/-- **Equality case of the Dunkl–Williams law for RMSNorm:** for `ε > 0`,
`‖ν(x) - ν(y)‖ = 2‖x - y‖/(σ(x) + σ(y))` holds exactly when `‖x‖ = ‖y‖`; off the spheres it is strict. -/
theorem dw_normVec_eq_iff {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps) (x y : E) :
    ‖normVec D eps x - normVec D eps y‖ =
        2 * ‖x - y‖ / (normScale D eps x + normScale D eps y) ↔ ‖x‖ = ‖y‖ := by
  refine ⟨fun heq => ?_, fun h => dw_normVec_eq_on_spheres hD heps h⟩
  by_contra hne
  exact (ne_of_lt (dw_core_strict (normScale_pos hD heps x) (normScale_pos hD heps y) x y
    (normScale_comono_strict hD heps hne))) heq

/-- Dropping `0 < ε` breaks the Dunkl–Williams law (statement 2): at `D = 1, ε = -1, x = 1, y = 3/2` in `ℝ`,
`σ(1) = 0` so `ν(1) = 0`, and `2/√5 < 3/√5`. -/
theorem dw_normVec_dunkl_williams_needs_pos_eps :
    2 * ‖(1 : ℝ) - 3 / 2‖ / (normScale 1 (-1) (1 : ℝ) + normScale 1 (-1) (3 / 2 : ℝ)) <
      ‖normVec 1 (-1) (1 : ℝ) - normVec 1 (-1) (3 / 2 : ℝ)‖ := by
  have hs5 : 0 < Real.sqrt 5 := Real.sqrt_pos.mpr (by norm_num)
  have h1 : normScale 1 (-1) (1 : ℝ) = 0 := by unfold normScale; norm_num
  have h2 : normScale 1 (-1) (3 / 2 : ℝ) = Real.sqrt 5 / 2 := by
    unfold normScale
    rw [show (-1 : ℝ) + ‖(3 / 2 : ℝ)‖ ^ 2 / 1 = 5 / 4 by rw [Real.norm_eq_abs]; norm_num,
      Real.sqrt_div (by norm_num : (0 : ℝ) ≤ 5),
      show Real.sqrt 4 = 2 by rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]]
  have hL : ‖normVec 1 (-1) (1 : ℝ) - normVec 1 (-1) (3 / 2 : ℝ)‖ = 3 / Real.sqrt 5 := by
    unfold normVec
    rw [h1, h2, inv_zero, zero_smul, zero_sub, norm_neg, norm_smul, Real.norm_eq_abs,
      Real.norm_eq_abs, abs_of_pos (by positivity : (0 : ℝ) < (Real.sqrt 5 / 2)⁻¹),
      abs_of_pos (by norm_num : (0 : ℝ) < 3 / 2)]
    field_simp
  have hR : 2 * ‖(1 : ℝ) - 3 / 2‖ / (normScale 1 (-1) (1 : ℝ) + normScale 1 (-1) (3 / 2 : ℝ)) =
      2 / Real.sqrt 5 := by
    rw [h1, h2, zero_add, show (1 : ℝ) - 3 / 2 = -(1 / 2) by norm_num, norm_neg, Real.norm_eq_abs,
      abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)]
    field_simp
  rw [hL, hR]
  exact div_lt_div_of_pos_right (by norm_num) hs5

/-- **The corrected step bound is attained:** with `F_kept(v) = L • v`, `F_full(v) = (L + B) • v` (`L`-Lipschitz
and `B`-close on the sphere) and `h' = -h`, the inequality of `prenorm_residual_step_sphere` is an equality,
so neither `2L/(‖h‖ + ‖h'‖)` nor `B` can be lowered. -/
theorem prenorm_residual_step_sphere_attained {h : E} (hh : h ≠ 0) {L B : ℝ} (hL : 0 ≤ L)
    (hB : 0 ≤ B) :
    (∀ u u' : E, ‖u‖ = 1 → ‖u'‖ = 1 → ‖L • u' - L • u‖ ≤ L * ‖u' - u‖) ∧
    (∀ u : E, ‖u‖ = 1 → ‖L • u - (L + B) • u‖ ≤ B) ∧
    ‖(-h + L • (‖-h‖⁻¹ • -h)) - (h + (L + B) • (‖h‖⁻¹ • h))‖ =
      (1 + 2 * L / (‖h‖ + ‖-h‖)) * ‖-h - h‖ + B := by
  have hn : 0 < ‖h‖ := norm_pos_iff.mpr hh
  refine ⟨fun u u' _ _ => ?_, fun u hu => ?_, ?_⟩
  · rw [← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_nonneg hL]
  · rw [← sub_smul, norm_smul, hu, mul_one, Real.norm_eq_abs, show L - (L + B) = -B by ring, abs_neg,
      abs_of_nonneg hB]
  · have hvec : (-h + L • (‖-h‖⁻¹ • -h)) - (h + (L + B) • (‖h‖⁻¹ • h)) =
        (-(2 + (2 * L + B) * ‖h‖⁻¹)) • h := by
      rw [norm_neg]; module
    have hvec2 : -h - h = (-2 : ℝ) • h := by module
    rw [hvec, hvec2, norm_neg, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, abs_neg,
      abs_of_pos (by positivity), abs_neg, abs_two]
    field_simp
    ring

/-- Dunkl–Williams survives any linear contraction in front of RMSNorm, e.g. an orthogonal projection
such as LayerNorm's mean-centering (LayerNorm without gain is `ν ∘ P` with `D = d`). -/
theorem dw_normVec_comp_contraction {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps) (P : E →L[ℝ] E)
    (hP : ‖P‖ ≤ 1) (x y : E) :
    ‖normVec D eps (P x) - normVec D eps (P y)‖ ≤
      2 * ‖x - y‖ / (normScale D eps (P x) + normScale D eps (P y)) := by
  refine (dw_normVec_dunkl_williams hD heps (P x) (P y)).trans ?_
  have h1 : ‖P x - P y‖ ≤ ‖x - y‖ := by
    rw [← map_sub]
    exact (P.le_opNorm _).trans (mul_le_of_le_one_left (norm_nonneg _) hP)
  exact div_le_div_of_nonneg_right (by linarith)
    (add_pos (normScale_pos hD heps _) (normScale_pos hD heps _)).le


/-- **Equality case of classical Dunkl–Williams:** for nonzero `x, y` in a real inner-product space,
equality holds iff `‖x‖ = ‖y‖` or `x, y` point in opposite directions (`⟪x, y⟫ = -‖x‖‖y‖`); the deficit of
the squares is `2(‖x‖ - ‖y‖)²(⟪x,y⟫ + ‖x‖‖y‖)/(‖x‖‖y‖(‖x‖ + ‖y‖)²)`. -/
theorem dw_unit_projection_eq_iff {x y : E} (hx : x ≠ 0) (hy : y ≠ 0) :
    ‖‖x‖⁻¹ • x - ‖y‖⁻¹ • y‖ = 2 * ‖x - y‖ / (‖x‖ + ‖y‖) ↔
      ‖x‖ = ‖y‖ ∨ inner ℝ x y = -(‖x‖ * ‖y‖) := by
  have hp : 0 < ‖x‖ := norm_pos_iff.mpr hx
  have hq : 0 < ‖y‖ := norm_pos_iff.mpr hy
  have hL : ‖‖x‖⁻¹ • x - ‖y‖⁻¹ • y‖ ^ 2 = 2 - 2 * inner ℝ x y / (‖x‖ * ‖y‖) := by
    rw [norm_sub_sq_real, norm_inv_norm_smul_self hx, norm_inv_norm_smul_self hy,
      real_inner_smul_left, real_inner_smul_right]
    field_simp; ring
  have hdiff : (2 * ‖x - y‖ / (‖x‖ + ‖y‖)) ^ 2 - ‖‖x‖⁻¹ • x - ‖y‖⁻¹ • y‖ ^ 2 =
      2 * (‖x‖ - ‖y‖) ^ 2 * (inner ℝ x y + ‖x‖ * ‖y‖) / (‖x‖ * ‖y‖ * (‖x‖ + ‖y‖) ^ 2) := by
    rw [hL, div_pow, mul_pow, norm_sub_sq_real]; field_simp; ring
  have hden : 0 < ‖x‖ * ‖y‖ * (‖x‖ + ‖y‖) ^ 2 := by positivity
  have hnn : 0 ≤ 2 * ‖x - y‖ / (‖x‖ + ‖y‖) := by positivity
  constructor
  · intro h
    have h0 : 2 * (‖x‖ - ‖y‖) ^ 2 * (inner ℝ x y + ‖x‖ * ‖y‖) /
        (‖x‖ * ‖y‖ * (‖x‖ + ‖y‖) ^ 2) = 0 := by rw [← hdiff, h, sub_self]
    rcases mul_eq_zero.mp ((div_eq_zero_iff.mp h0).resolve_right hden.ne') with h1 | h1
    · left
      have h2 : (‖x‖ - ‖y‖) ^ 2 = 0 := by linarith
      exact sub_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp h2)
    · right; linarith
  · intro h
    have h0 : (2 * ‖x - y‖ / (‖x‖ + ‖y‖)) ^ 2 - ‖‖x‖⁻¹ • x - ‖y‖⁻¹ • y‖ ^ 2 = 0 := by
      rw [hdiff]
      rcases h with h | h
      · rw [h, sub_self]; simp
      · rw [h, neg_add_cancel, mul_zero, zero_div]
    exact (pow_left_inj₀ (norm_nonneg _) hnn two_ne_zero).mp (by linarith)

end Equality

section Funnel

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Dunkl–Williams funnel screen:** on `‖x - x₀‖ ≤ r` every pairwise normalized margin satisfies
`M(ν(x)) ≥ M(ν(x₀)) - ‖a_s - a_j‖·2r/(σ(x₀) + σ_min)`. -/
theorem dw_funnel_ball_margin_screen {K : Type*} {D eps r : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (a : K → E) (c : K → ℝ) (s j : K) {x x₀ : E} (hr : ‖x - x₀‖ ≤ r) :
    margin a c s j (normVec D eps x₀) -
      ‖a s - a j‖ * (2 * r / (normScale D eps x₀ + sigmaMin D eps ‖x₀‖ r)) ≤
    margin a c s j (normVec D eps x) := by
  have hm := sigmaMin_pos hD heps ‖x₀‖ r
  have hx0 := normScale_pos hD heps x₀
  have hsx := (sigmaMin_le_min_normScale eps hD hr).trans (min_le_left _ _)
  have hdrift : ‖normVec D eps x - normVec D eps x₀‖ ≤
      2 * r / (normScale D eps x₀ + sigmaMin D eps ‖x₀‖ r) :=
    (dw_normVec_dunkl_williams hD heps x x₀).trans (div_le_div₀ (by linarith [norm_nonneg (x - x₀)])
      (by linarith) (add_pos hx0 hm) (by linarith))
  have hcs : |margin a c s j (normVec D eps x) - margin a c s j (normVec D eps x₀)| ≤
      ‖a s - a j‖ * ‖normVec D eps x - normVec D eps x₀‖ := by
    rw [margin_sub_eq_inner]; exact abs_real_inner_le_norm _ _
  have hb := mul_le_mul_of_nonneg_left hdrift (norm_nonneg (a s - a j))
  linarith [neg_abs_le (margin a c s j (normVec D eps x) - margin a c s j (normVec D eps x₀))]

omit [InnerProductSpace ℝ E] in
/-- The Dunkl–Williams deduction never exceeds the owned funnel's: `2r/(σ(x₀) + σ_min) ≤ r/σ_min`. -/
theorem dw_funnel_deduction_le_funnel {D eps r : ℝ} (hD : 0 < D) (heps : 0 < eps) (hr : 0 ≤ r)
    (x₀ : E) :
    2 * r / (normScale D eps x₀ + sigmaMin D eps ‖x₀‖ r) ≤ r / sigmaMin D eps ‖x₀‖ r := by
  have hm := sigmaMin_pos hD heps ‖x₀‖ r
  have hs : sigmaMin D eps ‖x₀‖ r ≤ normScale D eps x₀ :=
    (sigmaMin_le_min_normScale eps hD (by rw [sub_self, norm_zero]; exact hr)).trans
      (min_le_left _ _)
  rw [div_le_div_iff₀ (by linarith) hm]
  nlinarith [mul_le_mul_of_nonneg_left hs hr]

/-- On the owned radial family (`D = ε = 1`, `x₀ = 2e`, `r = 3/2`, bias `b`) the Dunkl–Williams funnel
screen equals `b` exactly (the owned funnel screen is `b - 1/√5`, `radial_ball_funnel_screen_eq`). -/
theorem radial_ball_dw_funnel_screen_eq (e : E) (he : ‖e‖ = 1) (b : ℝ) :
    margin (fun k : Bool => if k then e else 0) (fun k : Bool => if k then b else 0)
        true false (normVec 1 1 ((2 : ℝ) • e)) -
      ‖e - 0‖ * (2 * (3 / 2 : ℝ) /
        (normScale 1 1 ((2 : ℝ) • e) + sigmaMin 1 1 ‖(2 : ℝ) • e‖ (3 / 2))) = b := by
  have hnorm2 : ‖(2 : ℝ) • e‖ = 2 := by
    rw [norm_smul, Real.norm_eq_abs, he, mul_one]; norm_num
  have hscale : normScale 1 1 ((2 : ℝ) • e) = Real.sqrt 5 := by
    unfold normScale; rw [hnorm2]; norm_num
  have hsig : sigmaMin 1 1 ‖(2 : ℝ) • e‖ (3 / 2) = Real.sqrt 5 / 2 := by
    unfold sigmaMin
    rw [hnorm2, show max ((2 : ℝ) - 3 / 2) 0 = 1 / 2 by norm_num,
      show (1 : ℝ) + (1 / 2) ^ 2 / 1 = 5 / 4 by norm_num,
      Real.sqrt_div (by norm_num : (0 : ℝ) ≤ 5),
      show Real.sqrt 4 = 2 by rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]]
  have hm : margin (fun k : Bool => if k then e else 0) (fun k : Bool => if k then b else 0)
      true false (normVec 1 1 ((2 : ℝ) • e)) = b + 2 / Real.sqrt 5 := by
    unfold margin logit normVec
    simp only [ite_true, Bool.false_eq_true, ite_false, inner_zero_left, zero_add, sub_zero]
    rw [hscale, real_inner_smul_right, real_inner_smul_right, real_inner_self_eq_norm_sq, he]
    ring
  rw [hm, hscale, hsig, sub_zero, he]
  have hsq5 : Real.sqrt 5 ≠ 0 := (Real.sqrt_pos.mpr (by norm_num : (0 : ℝ) < 5)).ne'
  field_simp
  ring

/-- On the radial family the Dunkl–Williams screen certifies the winner on the whole ball for every
bias `b > 0`. -/
theorem radial_ball_dw_funnel_certifies (e : E) (he : ‖e‖ = 1) {b : ℝ} (hb : 0 < b) {x : E}
    (hx : ‖x - (2 : ℝ) • e‖ ≤ 3 / 2) :
    0 < margin (fun k : Bool => if k then e else 0) (fun k : Bool => if k then b else 0) true false
      (normVec 1 1 x) := by
  have h1 := dw_funnel_ball_margin_screen one_pos one_pos (fun k : Bool => if k then e else 0)
    (fun k : Bool => if k then b else 0) true false hx
  have h2 := radial_ball_dw_funnel_screen_eq e he b
  simp only [ite_true, Bool.false_eq_true, ite_false] at h1 h2
  linarith

/-- **Strict separation from the owned funnel:** for `0 < b < 1/√5` the owned screen is negative
(`radial_ball_funnel_screen_neg`) while the Dunkl–Williams screen is positive. -/
theorem radial_ball_dw_strictly_beats_funnel (e : E) (he : ‖e‖ = 1) {b : ℝ} (hb0 : 0 < b)
    (hb : b < 1 / Real.sqrt 5) :
    margin (fun k : Bool => if k then e else 0) (fun k : Bool => if k then b else 0)
          true false (normVec 1 1 ((2 : ℝ) • e)) -
        ‖e - 0‖ * (3 / 2 : ℝ) / sigmaMin 1 1 ‖(2 : ℝ) • e‖ (3 / 2) < 0 ∧
      0 < margin (fun k : Bool => if k then e else 0) (fun k : Bool => if k then b else 0)
          true false (normVec 1 1 ((2 : ℝ) • e)) -
        ‖e - 0‖ * (2 * (3 / 2 : ℝ) /
          (normScale 1 1 ((2 : ℝ) • e) + sigmaMin 1 1 ‖(2 : ℝ) • e‖ (3 / 2))) :=
  ⟨radial_ball_funnel_screen_neg e he b hb, by rw [radial_ball_dw_funnel_screen_eq e he b]; exact hb0⟩

end Funnel

end AtlasWhitebox.SwiGLU.DunklWilliamsPreNormDamping
