import Mathlib
import AtlasWhitebox.SwiGLU.PreNormBlockExactComposition
import AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
import AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness
import AtlasWhitebox.RDT.CertifiedCoverNerve
import VerificationKernel.Kernel.Consumer.QuadraticSteeringForms

/-!
# Exact White-Box Geometry of Activation Steering: Pre-RMSNorm Radial Saturation, Orthogonal Zero-Collateral Projection, Quadratic Pearce Leakage & Certified Safe Corridors

Machine-checked (`0 sorry`, 3 standard axioms `[propext, Classical.choice, Quot.sound]`, pure
`NO DATA` general-law extent) white-box geometry of activation steering `x ↦ x + α • s` in real
inner-product spaces, wired directly to:
- `AtlasWhitebox.DecisionContracts.ReadoutConvexity` (`normScale`, `normVec`),
- `AtlasWhitebox.SwiGLU.PreNormBlockExactComposition` (`prenormGLUResidual`),
- `AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear` (`UnitSumGate`, `gatedAct`, `gluMLP`),
- `AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness` (`pearceOp`, `pearceOp_isSymmetric`,
  `inner_glu_even_eq_pearceOp`, `inner_prenorm_antipodal_eq_pearceOp`), and
- `AtlasWhitebox.RDT.CertifiedCoverNerve` (`lipschitz_margin_ball_slack_and_pos`).

### Literature Attribution (Honest Positioning, `#446`)
- **Activation Steering & Representation Engineering (`CONVERGENT_PRIOR_ART`):**
  - A. M. Turner et al. (`arXiv:2308.10248`) — Activation Addition;
  - A. Zou et al. (`arXiv:2310.01405`) — Representation Engineering;
  - N. Rimsky et al. (`arXiv:2312.06681`) — Contrastive Activation Addition (CAA);
  - You, Deng & Chen (ICML 2026, `arXiv:2602.08169`, *Spherical Steering*) and Aparin & Gaintseva
    (Jun 2026, *Angle–Norm Decomposition*) — spherical/norm geometry of steering;
  - Pearce et al. (ICLR 2025, `arXiv:2410.08417`) — bilinear MLP interaction matrices.
- **ATLAS Lean 4 Contribution (`GENUINELY_NOVEL` in Lean 4):**
  First `0 sorry` Lean 4 unification proving:
  1. **Pre-RMSNorm Radial Saturation Law (`Section 1`):** exact norm clamping
     `‖normVec D 0 (x + α • s)‖ = √D`, strict sphere cap `‖normVec D eps z‖ < √D` (`eps > 0`),
     exact algebraic projection identity along `ŝ = ‖s‖⁻¹ • s`, calculus-free `StrictMono` on ALL
     of `ℝ` whenever `D ε + ‖x_⊥‖² > 0`, exact two-sided `O(1 / α²)` saturation identity & bounds,
     and exact `Filter.Tendsto` vector convergence `normVec D eps (x + α • s) → √D • ŝ` as `α → ∞`.
  2. **Zero-Collateral Orthogonal Projection & Quadratic Pearce Leakage Law (`Section 2`):**
     orthogonal projection onto `Pᗮ` uniquely maximizes target margin gain per unit `‖s‖` with
     exact zero linear collateral, while exact SwiGLU / Pre-RMSNorm Pearce bilinear collateral obeys
     `2 α ⟨x, H_v s⟩ + α² ⟨s, H_v s⟩` (vanishing for all `α` iff `⟨x, H_v s⟩ = ⟨s, H_v s⟩ = 0`,
     or unconditionally for `s ∈ ker H_v`), paired with a concrete 2-D witness having **zero linear
     collateral yet nonzero quadratic Pearce collateral**!
  3. **Certified Safe Steering Corridor & Impossible-Steering Cone (`Section 3`):**
     exact flip threshold `α_flip`, `CertifiedCoverNerve`-backed Lipschitz safe corridor
     `(α_flip, α_max)` guaranteeing simultaneous target flip AND preservation of every protected
     off-target certified margin ball, exact linear safe interval `iff`, span zero-collateral
     impossibility, and conflicting-sign conic impossibility (`w_target = -∑ c_j w_prot_j`).

### Theorem Roster
1. **Section 1 — Pre-RMSNorm Radial Saturation Law:**
   `norm_unitDir`, `inner_unitDir_perpComponent`, `steered_orth_decomp`, `steered_norm_sq_split`,
   `rmsNorm_exact_norm_clamp`, `rmsNorm_eps_norm_lt_sqrt_dim`, `rmsNorm_eps_norm_le_sqrt_dim`,
   `rmsNorm_steered_projection_exact`, `rmsNorm_steered_projection_strictMono`,
   `rmsNorm_steered_saturation_exact_and_inv_sq_bounds`, `rmsNorm_steered_tendsto_ray_limit`,
   `rmsNorm_steered_norm_tendsto_sqrt_dim`.
2. **Section 2 — Zero-Collateral Orthogonal Projection & Quadratic Pearce Leakage Law:**
   `zero_linear_collateral_of_mem_orth`, `orth_proj_maximizes_zero_collateral_gain`,
   `orth_proj_unique_unit_maximizer`, `symOp_quadratic_shift_exact`,
   `symOp_quadratic_shift_zero_iff`, `symOp_ker_zero_collateral`,
   `pearce_quadratic_collateral_exact_and_zero_iff`, `pearce_ker_zero_collateral`,
   `glu_even_steered_collateral_eq_pearce`, `prenorm_antipodal_steered_collateral_eq_pearce`,
   `zero_linear_nonzero_quadratic_pearce_witness`.
3. **Section 3 — Certified Safe Steering Corridor & Impossible-Steering Cone:**
   `linear_target_flip_threshold_iff`, `safeSteeringRadius_pos`, `safeSteeringCeiling_pos`,
   `certified_safe_steering_corridor`, `certified_safe_steering_preserves_decisions`,
   `linear_safe_steering_constraint_iff`, `impossible_steering_in_protected_span`,
   `impossible_steering_conflicting_cone`.
-/

namespace AtlasWhitebox.Editing.SteeringVectorExactGeometry
open VerificationKernel.Foundations.Editing.SteeringVectorExactGeometry

set_option autoImplicit false

open scoped BigOperators
open Finset Filter Topology Metric
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
open AtlasWhitebox.SwiGLU.PreNormBlockExactComposition
open AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness
open AtlasWhitebox.RDT.CertifiedCoverNerve

noncomputable section

/-! ## Section 1: Pre-RMSNorm Radial Saturation Law -/

section PreRMSNormSaturation

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Unit steering direction `ŝ = ‖s‖⁻¹ • s`. -/
def unitDir (s : E) : E :=
  ‖s‖⁻¹ • s

/-- Orthogonal component `x_⊥ = x - ⟨ŝ, x⟩ • ŝ` of `x` perpendicular to steering vector `s`. -/
def perpComponent (x s : E) : E :=
  x - inner ℝ (unitDir s) x • unitDir s

theorem norm_unitDir {s : E} (hs : s ≠ 0) : ‖unitDir s‖ = 1 := by
  have hpos : 0 < ‖s‖ := norm_pos_iff.mpr hs
  unfold unitDir
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hpos), inv_mul_cancel₀ hpos.ne']

theorem inner_unitDir_perpComponent (x : E) {s : E} (hs : s ≠ 0) :
    inner ℝ (unitDir s) (perpComponent x s) = 0 := by
  unfold perpComponent
  rw [inner_sub_right, real_inner_smul_right, real_inner_self_eq_norm_sq, norm_unitDir hs]
  ring

theorem steered_orth_decomp (x : E) {s : E} (hs : s ≠ 0) (α : ℝ) :
    x + α • s = (inner ℝ (unitDir s) x + α * ‖s‖) • unitDir s + perpComponent x s := by
  have hpos : 0 < ‖s‖ := norm_pos_iff.mpr hs
  have hs_eq : s = ‖s‖ • unitDir s := by
    unfold unitDir
    rw [smul_smul, mul_inv_cancel₀ hpos.ne', one_smul]
  unfold perpComponent
  rw [add_smul, mul_smul, ← hs_eq]
  abel

theorem steered_norm_sq_split (x : E) {s : E} (hs : s ≠ 0) (α : ℝ) :
    ‖x + α • s‖ ^ 2 = (inner ℝ (unitDir s) x + α * ‖s‖) ^ 2 + ‖perpComponent x s‖ ^ 2 := by
  rw [steered_orth_decomp x hs α]
  have horth : inner ℝ ((inner ℝ (unitDir s) x + α * ‖s‖) • unitDir s) (perpComponent x s) = 0 := by
    rw [real_inner_smul_left, inner_unitDir_perpComponent x hs, mul_zero]
  have horth' : inner ℝ (perpComponent x s) ((inner ℝ (unitDir s) x + α * ‖s‖) • unitDir s) = 0 := by
    rw [real_inner_comm]; exact horth
  rw [← real_inner_self_eq_norm_sq, inner_add_left, inner_add_right, inner_add_right,
    horth, horth', add_zero, zero_add,
    real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq, norm_smul, Real.norm_eq_abs,
    norm_unitDir hs, mul_one, sq_abs]

/-- **Exact Pre-RMSNorm Norm Clamping (`eps = 0`):**
For every `D > 0` and every nonzero vector `z ≠ 0`, `‖normVec D 0 z‖ = √D` identically
(in particular `‖normVec D 0 (x + α • s)‖ = √D` whenever `x + α • s ≠ 0`). -/
theorem rmsNorm_exact_norm_clamp {D : ℝ} (hD : 0 < D) {z : E} (hz : z ≠ 0) :
    ‖normVec D 0 z‖ = Real.sqrt D := by
  have hzn : 0 < ‖z‖ := norm_pos_iff.mpr hz
  unfold normVec normScale
  rw [zero_add, Real.sqrt_div (sq_nonneg ‖z‖) D, Real.sqrt_sq hzn.le, norm_smul, Real.norm_eq_abs,
    abs_of_pos (inv_pos.mpr (div_pos hzn (Real.sqrt_pos.mpr hD)))]
  field_simp [hzn.ne', (Real.sqrt_pos.mpr hD).ne']

/-- **Strict Pre-RMSNorm Sphere Cap (`eps > 0`):**
For `D > 0` and `eps > 0`, `‖normVec D eps z‖ < √D` for EVERY `z : E`. -/
theorem rmsNorm_eps_norm_lt_sqrt_dim {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps) (z : E) :
    ‖normVec D eps z‖ < Real.sqrt D := by
  have hsc : 0 < normScale D eps z := by
    unfold normScale
    exact Real.sqrt_pos.mpr (by positivity)
  have hnorm_eq : ‖normVec D eps z‖ = ‖z‖ / normScale D eps z := by
    unfold normVec
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hsc), inv_mul_eq_div]
  rw [hnorm_eq, div_lt_iff₀ hsc]
  have hsq : ‖z‖ ^ 2 < (Real.sqrt D * normScale D eps z) ^ 2 := by
    rw [mul_pow, Real.sq_sqrt hD.le]
    unfold normScale
    rw [Real.sq_sqrt (by positivity)]
    have hmul : D * (eps + ‖z‖ ^ 2 / D) = D * eps + ‖z‖ ^ 2 := by
      field_simp [hD.ne']
    rw [hmul]
    nlinarith
  have hrhs_nn : 0 ≤ Real.sqrt D * normScale D eps z := by positivity
  nlinarith [norm_nonneg z, sq_nonneg (Real.sqrt D * normScale D eps z - ‖z‖)]

/-- Non-strict Pre-RMSNorm sphere cap `‖normVec D eps z‖ ≤ √D` for ALL `D > 0, eps ≥ 0, z : E`. -/
theorem rmsNorm_eps_norm_le_sqrt_dim {D eps : ℝ} (hD : 0 < D) (heps : 0 ≤ eps) (z : E) :
    ‖normVec D eps z‖ ≤ Real.sqrt D := by
  rcases eq_or_lt_of_le heps with rfl | hpos
  · by_cases hz : z = 0
    · subst hz
      unfold normVec
      rw [smul_zero, norm_zero]
      exact Real.sqrt_nonneg D
    · rw [rmsNorm_exact_norm_clamp hD hz]
  · exact (rmsNorm_eps_norm_lt_sqrt_dim hD hpos z).le

/-- **Exact Closed-Form Steered Projection Formula:**
Along steering direction `s ≠ 0` (`ŝ = ‖s‖⁻¹ • s`), writing `u = ⟨ŝ, x⟩ + α ‖s‖` and
`R_⊥² = D ε + ‖x_⊥‖²`:
`⟨ŝ, normVec D eps (x + α • s)⟩ = √D * u / √(u² + R_⊥²)`. -/
theorem rmsNorm_steered_projection_exact {D eps : ℝ} (hD : 0 < D) (heps : 0 ≤ eps)
    (x : E) {s : E} (hs : s ≠ 0) (α : ℝ) :
    inner ℝ (unitDir s) (normVec D eps (x + α • s)) =
      Real.sqrt D * (inner ℝ (unitDir s) x + α * ‖s‖) /
        Real.sqrt ((inner ℝ (unitDir s) x + α * ‖s‖) ^ 2 +
          (D * eps + ‖perpComponent x s‖ ^ 2)) := by
  set u : ℝ := inner ℝ (unitDir s) x + α * ‖s‖
  set Rsq : ℝ := D * eps + ‖perpComponent x s‖ ^ 2
  have hRsq_nn : 0 ≤ Rsq := add_nonneg (mul_nonneg hD.le heps) (sq_nonneg _)
  have hscale : normScale D eps (x + α • s) = Real.sqrt (u ^ 2 + Rsq) / Real.sqrt D := by
    unfold normScale
    rw [steered_norm_sq_split x hs α]
    have harg : eps + (u ^ 2 + ‖perpComponent x s‖ ^ 2) / D = (u ^ 2 + Rsq) / D := by
      dsimp only [Rsq]
      field_simp [hD.ne']
      ring
    rw [harg, Real.sqrt_div (add_nonneg (sq_nonneg u) hRsq_nn) D]
  have hinner : inner ℝ (unitDir s) (x + α • s) = u := by
    rw [steered_orth_decomp x hs α, inner_add_right, real_inner_smul_right,
      real_inner_self_eq_norm_sq, norm_unitDir hs, inner_unitDir_perpComponent x hs]
    ring
  unfold normVec
  rw [real_inner_smul_right, hinner, hscale]
  rcases eq_or_lt_of_le (add_nonneg (sq_nonneg u) hRsq_nn) with hzero | hpos
  · have hu0 : u = 0 := by nlinarith
    simp [hu0]
  · have hr_pos : 0 < Real.sqrt (u ^ 2 + Rsq) := Real.sqrt_pos.mpr hpos
    have hd_pos : 0 < Real.sqrt D := Real.sqrt_pos.mpr hD
    field_simp [hr_pos.ne', hd_pos.ne']

/-- Helper: `t ↦ t / √(t² + c)` is strictly increasing on all of `ℝ` whenever `c > 0`
(pure algebra, zero calculus!). -/
private theorem div_sqrt_sq_add_strictMono {c : ℝ} (hc : 0 < c) :
    StrictMono (fun t : ℝ => t / Real.sqrt (t ^ 2 + c)) := by
  have hpos_pair : ∀ a b : ℝ, 0 ≤ a → a < b →
      a / Real.sqrt (a ^ 2 + c) < b / Real.sqrt (b ^ 2 + c) := by
    intro a b ha hab
    have hra : 0 < Real.sqrt (a ^ 2 + c) := Real.sqrt_pos.mpr (by positivity)
    have hrb : 0 < Real.sqrt (b ^ 2 + c) := Real.sqrt_pos.mpr (by positivity)
    have hfa_nn : 0 ≤ a / Real.sqrt (a ^ 2 + c) := div_nonneg ha hra.le
    have hfb_nn : 0 ≤ b / Real.sqrt (b ^ 2 + c) := div_nonneg (by linarith) hrb.le
    have hsq : (a / Real.sqrt (a ^ 2 + c)) ^ 2 < (b / Real.sqrt (b ^ 2 + c)) ^ 2 := by
      rw [div_pow, div_pow, Real.sq_sqrt (by positivity), Real.sq_sqrt (by positivity),
        div_lt_div_iff₀ (by positivity) (by positivity)]
      have hsq_lt : a ^ 2 < b ^ 2 := by nlinarith
      nlinarith
    nlinarith [sq_nonneg (b / Real.sqrt (b ^ 2 + c) - a / Real.sqrt (a ^ 2 + c))]
  intro t₁ t₂ h12
  by_cases h1 : 0 ≤ t₁
  · exact hpos_pair t₁ t₂ h1 h12
  · by_cases h2 : 0 < t₂
    · have hra : 0 < Real.sqrt (t₁ ^ 2 + c) := Real.sqrt_pos.mpr (by positivity)
      have hrb : 0 < Real.sqrt (t₂ ^ 2 + c) := Real.sqrt_pos.mpr (by positivity)
      have hneg : t₁ / Real.sqrt (t₁ ^ 2 + c) < 0 := div_neg_of_neg_of_pos (not_le.mp h1) hra
      have hpos : 0 < t₂ / Real.sqrt (t₂ ^ 2 + c) := div_pos h2 hrb
      linarith
    · have hlt := hpos_pair (-t₂) (-t₁) (by linarith) (by linarith)
      have heq1 : (-t₁) ^ 2 = t₁ ^ 2 := by ring
      have heq2 : (-t₂) ^ 2 = t₂ ^ 2 := by ring
      rw [heq1, heq2, neg_div, neg_div] at hlt
      linarith

/-- **Strict Monotonicity of Steered Pre-RMSNorm Alignment (`StrictMono` on ALL of `ℝ`):**
Whenever `D * eps + ‖x_⊥‖² > 0` (i.e., `eps > 0` OR `x, s` are non-collinear),
`α ↦ ⟨ŝ, normVec D eps (x + α • s)⟩` is strictly increasing on all of `ℝ`! -/
theorem rmsNorm_steered_projection_strictMono {D eps : ℝ} (hD : 0 < D) (heps : 0 ≤ eps)
    (x : E) {s : E} (hs : s ≠ 0)
    (hnondeg : 0 < D * eps + ‖perpComponent x s‖ ^ 2) :
    StrictMono (fun α : ℝ => inner ℝ (unitDir s) (normVec D eps (x + α • s))) := by
  intro α₁ α₂ h12
  dsimp only
  rw [rmsNorm_steered_projection_exact hD heps x hs α₁,
    rmsNorm_steered_projection_exact hD heps x hs α₂]
  have hs_pos : 0 < ‖s‖ := norm_pos_iff.mpr hs
  have hu_lt : inner ℝ (unitDir s) x + α₁ * ‖s‖ < inner ℝ (unitDir s) x + α₂ * ‖s‖ := by
    nlinarith
  have hmono := div_sqrt_sq_add_strictMono hnondeg hu_lt
  have hmul := mul_lt_mul_of_pos_left hmono (Real.sqrt_pos.mpr hD)
  simpa only [mul_div_assoc] using hmul

/-- **Exact `O(1 / α²)` Radial Saturation Identity & Two-Sided Floor/Ceiling:**
For `u = ⟨ŝ, x⟩ + α ‖s‖ > 0` and `R_⊥² = D ε + ‖x_⊥‖² ≥ 0`, writing `r = √(u² + R_⊥²)`:
1. Exact saturation gap: `√D - ⟨ŝ, normVec D eps (x + α • s)⟩ = √D * R_⊥² / (r * (r + u))`;
2. `O(1 / α²)` upper bound: `≤ √D * R_⊥² / (2 * u²)`;
3. `O(1 / α²)` lower floor: `≥ √D * R_⊥² / (2 * (u² + R_⊥²))`! -/
theorem rmsNorm_steered_saturation_exact_and_inv_sq_bounds {D eps : ℝ} (hD : 0 < D)
    (heps : 0 ≤ eps) (x : E) {s : E} (hs : s ≠ 0) {α : ℝ}
    (hu : 0 < inner ℝ (unitDir s) x + α * ‖s‖) :
    let u := inner ℝ (unitDir s) x + α * ‖s‖
    let Rsq := D * eps + ‖perpComponent x s‖ ^ 2
    let r := Real.sqrt (u ^ 2 + Rsq)
    (Real.sqrt D - inner ℝ (unitDir s) (normVec D eps (x + α • s)) =
        Real.sqrt D * Rsq / (r * (r + u))) ∧
      (Real.sqrt D * Rsq / (2 * (u ^ 2 + Rsq)) ≤
        Real.sqrt D - inner ℝ (unitDir s) (normVec D eps (x + α • s))) ∧
      (Real.sqrt D - inner ℝ (unitDir s) (normVec D eps (x + α • s)) ≤
        Real.sqrt D * Rsq / (2 * u ^ 2)) := by
  intro u Rsq r
  have hRsq_nn : 0 ≤ Rsq := add_nonneg (mul_nonneg hD.le heps) (sq_nonneg _)
  have hu2R_pos : 0 < u ^ 2 + Rsq := by positivity
  have hr_pos : 0 < r := Real.sqrt_pos.mpr hu2R_pos
  have hr_sq : r ^ 2 = u ^ 2 + Rsq := Real.sq_sqrt hu2R_pos.le
  have hu_le_r : u ≤ r := by
    have h : u ^ 2 ≤ r ^ 2 := by linarith
    nlinarith [sq_nonneg (r - u)]
  have hexact : Real.sqrt D - inner ℝ (unitDir s) (normVec D eps (x + α • s)) =
      Real.sqrt D * Rsq / (r * (r + u)) := by
    rw [rmsNorm_steered_projection_exact hD heps x hs α]
    have hru_pos : 0 < r + u := by linarith
    have hdiff : r - u = Rsq / (r + u) := by
      rw [eq_div_iff hru_pos.ne']
      nlinarith
    calc
      Real.sqrt D - Real.sqrt D * u / r = Real.sqrt D * (r - u) / r := by
        field_simp [hr_pos.ne']
      _ = Real.sqrt D * (Rsq / (r + u)) / r := by rw [hdiff]
      _ = Real.sqrt D * Rsq / (r * (r + u)) := by field_simp [hr_pos.ne', hru_pos.ne']
  have hnum_nn : 0 ≤ Real.sqrt D * Rsq := mul_nonneg (Real.sqrt_nonneg D) hRsq_nn
  have hlo : Real.sqrt D * Rsq / (2 * (u ^ 2 + Rsq)) ≤ Real.sqrt D * Rsq / (r * (r + u)) := by
    apply div_le_div_of_nonneg_left hnum_nn (by positivity)
    nlinarith
  have hhi : Real.sqrt D * Rsq / (r * (r + u)) ≤ Real.sqrt D * Rsq / (2 * u ^ 2) := by
    apply div_le_div_of_nonneg_left hnum_nn (by positivity)
    nlinarith
  exact ⟨hexact, by linarith, by linarith⟩

/-- **Exact Asymptotic Vector Limit (`RMSNorm(x + α s) → √D · ŝ` as `α → +∞`):**
For EVERY `D > 0, eps ≥ 0, x : E, s ≠ 0`, `normVec D eps (x + α • s)` converges in norm to
`√D • unitDir s` as `α → +∞`! -/
theorem rmsNorm_steered_tendsto_ray_limit {D eps : ℝ} (hD : 0 < D) (heps : 0 ≤ eps)
    (x : E) {s : E} (hs : s ≠ 0) :
    Tendsto (fun α : ℝ => normVec D eps (x + α • s)) atTop (nhds (Real.sqrt D • unitDir s)) := by
  have hs_pos : 0 < ‖s‖ := norm_pos_iff.mpr hs
  set Rsq : ℝ := D * eps + ‖perpComponent x s‖ ^ 2
  have hRsq_nn : 0 ≤ Rsq := add_nonneg (mul_nonneg hD.le heps) (sq_nonneg _)
  let u : ℝ → ℝ := fun α => inner ℝ (unitDir s) x + α * ‖s‖
  have hu_atTop : Tendsto u atTop atTop :=
    tendsto_atTop_add_const_left atTop (inner ℝ (unitDir s) x)
      (tendsto_id.atTop_mul_const hs_pos)
  let bound : ℝ → ℝ := fun α =>
    Real.sqrt D * Rsq / (2 * (u α) ^ 2) + Real.sqrt D * ‖perpComponent x s‖ / u α
  have hbound_zero : Tendsto bound atTop (nhds 0) := by
    have h1 : Tendsto (fun α => Real.sqrt D * Rsq / (2 * (u α) ^ 2)) atTop (nhds 0) := by
      have hden : Tendsto (fun α => 2 * (u α) ^ 2) atTop atTop := by
        have hsq : Tendsto (fun α => (u α) ^ 2) atTop atTop :=
          (tendsto_pow_atTop (by norm_num : (2 : ℕ) ≠ 0)).comp hu_atTop
        exact Tendsto.const_mul_atTop (by norm_num : (0 : ℝ) < 2) hsq
      exact tendsto_const_nhds.div_atTop hden
    have h2 : Tendsto (fun α => Real.sqrt D * ‖perpComponent x s‖ / u α) atTop (nhds 0) :=
      tendsto_const_nhds.div_atTop hu_atTop
    simpa only [add_zero] using h1.add h2
  have hev : ∀ᶠ α in atTop, ‖normVec D eps (x + α • s) - Real.sqrt D • unitDir s‖ ≤ bound α := by
    filter_upwards [hu_atTop.eventually_gt_atTop (0 : ℝ)] with α hu_pos
    set r : ℝ := Real.sqrt ((u α) ^ 2 + Rsq)
    have hr_pos : 0 < r := Real.sqrt_pos.mpr (by positivity)
    have hu_le_r : u α ≤ r := by
      have h : (u α) ^ 2 ≤ r ^ 2 := by
        rw [Real.sq_sqrt (by positivity)]
        linarith
      nlinarith [sq_nonneg (r - u α)]
    have hscale : (normScale D eps (x + α • s))⁻¹ = Real.sqrt D / r := by
      unfold normScale
      rw [steered_norm_sq_split x hs α]
      have harg : eps + ((u α) ^ 2 + ‖perpComponent x s‖ ^ 2) / D = ((u α) ^ 2 + Rsq) / D := by
        dsimp only [Rsq]
        field_simp [hD.ne']
        ring
      rw [harg, Real.sqrt_div (by positivity) D, inv_div]
    have hdiff : normVec D eps (x + α • s) - Real.sqrt D • unitDir s =
        (Real.sqrt D * u α / r - Real.sqrt D) • unitDir s +
          (Real.sqrt D / r) • perpComponent x s := by
      unfold normVec
      rw [hscale, steered_orth_decomp x hs α, smul_add, smul_smul, sub_smul]
      have hmul : (Real.sqrt D / r) * u α = Real.sqrt D * u α / r := by ring
      rw [hmul]
      abel
    have hterm1 : ‖(Real.sqrt D * u α / r - Real.sqrt D) • unitDir s‖ ≤
        Real.sqrt D * Rsq / (2 * (u α) ^ 2) := by
      rw [norm_smul, Real.norm_eq_abs, norm_unitDir hs, mul_one, abs_sub_comm]
      have hsat := rmsNorm_steered_saturation_exact_and_inv_sq_bounds hD heps x hs hu_pos
      have hproj := rmsNorm_steered_projection_exact hD heps x hs α
      have hnn : 0 ≤ Real.sqrt D - Real.sqrt D * u α / r := by
        have h1 : Real.sqrt D * u α / r ≤ Real.sqrt D * r / r :=
          div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hu_le_r (Real.sqrt_nonneg D))
            hr_pos.le
        rw [mul_div_cancel_right₀ _ hr_pos.ne'] at h1
        linarith
      rw [abs_of_nonneg hnn]
      have hhi := hsat.2.2
      rw [hproj] at hhi
      exact hhi
    have hterm2 : ‖(Real.sqrt D / r) • perpComponent x s‖ ≤
        Real.sqrt D * ‖perpComponent x s‖ / u α := by
      rw [norm_smul, Real.norm_eq_abs,
        abs_of_nonneg (div_nonneg (Real.sqrt_nonneg D) hr_pos.le), div_mul_eq_mul_div]
      exact div_le_div_of_nonneg_left (mul_nonneg (Real.sqrt_nonneg D) (norm_nonneg _))
        hu_pos hu_le_r
    rw [hdiff]
    exact le_trans (norm_add_le _ _) (add_le_add hterm1 hterm2)
  have hnorm_zero : Tendsto (fun α => ‖normVec D eps (x + α • s) - Real.sqrt D • unitDir s‖)
      atTop (nhds 0) :=
    squeeze_zero' (Eventually.of_forall fun _ => norm_nonneg _) hev hbound_zero
  exact tendsto_iff_norm_sub_tendsto_zero.mpr hnorm_zero

/-- Exact norm convergence `‖normVec D eps (x + α • s)‖ → √D` as `α → +∞`. -/
theorem rmsNorm_steered_norm_tendsto_sqrt_dim {D eps : ℝ} (hD : 0 < D) (heps : 0 ≤ eps)
    (x : E) {s : E} (hs : s ≠ 0) :
    Tendsto (fun α : ℝ => ‖normVec D eps (x + α • s)‖) atTop (nhds (Real.sqrt D)) := by
  have hlim := (rmsNorm_steered_tendsto_ray_limit hD heps x hs).norm
  have hnorm : ‖Real.sqrt D • unitDir s‖ = Real.sqrt D := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (Real.sqrt_nonneg D), norm_unitDir hs, mul_one]
  rwa [hnorm] at hlim

end PreRMSNormSaturation

/-! ## Section 2: Zero-Collateral Orthogonal Projection & Quadratic Pearce Leakage Law -/

section ZeroCollateralAndPearceLeakage

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Exact Zero Linear Collateral on the Orthogonal Complement `Pᗮ`:**
For any protected direction `w ∈ P` and any steering vector `s ∈ Pᗮ`, linear readout along `w`
is identically invariant under `x ↦ x + α • s` for ALL `α : ℝ`! -/
theorem zero_linear_collateral_of_mem_orth (P : Submodule ℝ E) {w s : E}
    (hw : w ∈ P) (hs : s ∈ Pᗮ) (x : E) (α : ℝ) :
    inner ℝ w (x + α • s) = inner ℝ w x := by
  rw [inner_add_right, real_inner_smul_right,
    (Submodule.mem_orthogonal P s).mp hs w hw, mul_zero, add_zero]

/-- **Optimal Zero-Collateral Steering Projection:**
Given `w_target = w_par + w_perp` (`w_par ∈ P`, `w_perp ∈ Pᗮ`, `w_perp ≠ 0`), EVERY zero-collateral
steering vector `s ∈ Pᗮ` with `‖s‖ ≤ 1` satisfies `⟨w_target, s⟩ ≤ ‖w_perp‖`, attained at the
unit orthogonal projection `s* = unitDir w_perp`! -/
theorem orth_proj_maximizes_zero_collateral_gain (P : Submodule ℝ E)
    {w_target w_par w_perp : E} (hdecomp : w_target = w_par + w_perp)
    (hpar : w_par ∈ P) (hperp : w_perp ∈ Pᗮ) (hne : w_perp ≠ 0) :
    (∀ s ∈ Pᗮ, ‖s‖ ≤ 1 → inner ℝ w_target s ≤ ‖w_perp‖) ∧
      (unitDir w_perp ∈ Pᗮ ∧ ‖unitDir w_perp‖ = 1 ∧
        inner ℝ w_target (unitDir w_perp) = ‖w_perp‖) := by
  have hinner_eq : ∀ s ∈ Pᗮ, inner ℝ w_target s = inner ℝ w_perp s := by
    intro s hs
    rw [hdecomp, inner_add_left,
      (Submodule.mem_orthogonal P s).mp hs w_par hpar, zero_add]
  have hstar_mem : unitDir w_perp ∈ Pᗮ := Pᗮ.smul_mem _ hperp
  refine ⟨fun s hs hnorm => ?_, hstar_mem, norm_unitDir hne, ?_⟩
  · rw [hinner_eq s hs]
    calc
      inner ℝ w_perp s ≤ ‖w_perp‖ * ‖s‖ := real_inner_le_norm w_perp s
      _ ≤ ‖w_perp‖ * 1 := mul_le_mul_of_nonneg_left hnorm (norm_nonneg w_perp)
      _ = ‖w_perp‖ := mul_one _
  · rw [hinner_eq _ hstar_mem]
    unfold unitDir
    have hpos : 0 < ‖w_perp‖ := norm_pos_iff.mpr hne
    rw [real_inner_smul_right, real_inner_self_eq_norm_sq]
    field_simp [hpos.ne']

/-- **Strict Uniqueness of the Unit Zero-Collateral Maximizer (`s = unitDir w_perp`):**
Among all `s ∈ Pᗮ` with `‖s‖ ≤ 1`, `⟨w_target, s⟩ = ‖w_perp‖` holds **if and only if**
`s = unitDir w_perp`! -/
theorem orth_proj_unique_unit_maximizer (P : Submodule ℝ E)
    {w_target w_par w_perp : E} (hdecomp : w_target = w_par + w_perp)
    (hpar : w_par ∈ P) (hperp : w_perp ∈ Pᗮ) (hne : w_perp ≠ 0)
    {s : E} (hs : s ∈ Pᗮ) (hnorm : ‖s‖ ≤ 1) :
    inner ℝ w_target s = ‖w_perp‖ ↔ s = unitDir w_perp := by
  have hopt := (orth_proj_maximizes_zero_collateral_gain P hdecomp hpar hperp hne).2
  constructor
  · intro heq
    have hpos : 0 < ‖w_perp‖ := norm_pos_iff.mpr hne
    have hinner_perp : inner ℝ w_perp s = ‖w_perp‖ := by
      rw [hdecomp, inner_add_left,
        (Submodule.mem_orthogonal P s).mp hs w_par hpar, zero_add] at heq
      exact heq
    have hinner_star : inner ℝ (unitDir w_perp) s = 1 := by
      unfold unitDir
      rw [real_inner_smul_left, hinner_perp, inv_mul_cancel₀ hpos.ne']
    have hdiff_sq : ‖s - unitDir w_perp‖ ^ 2 ≤ 0 := by
      rw [← real_inner_self_eq_norm_sq, inner_sub_left, inner_sub_right, inner_sub_right,
        real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq, norm_unitDir hne,
        real_inner_comm (unitDir w_perp) s, hinner_star]
      have hs2 : ‖s‖ ^ 2 ≤ 1 := by nlinarith [norm_nonneg s]
      linarith
    have hzero : ‖s - unitDir w_perp‖ = 0 := by
      nlinarith [norm_nonneg (s - unitDir w_perp), sq_nonneg ‖s - unitDir w_perp‖]
    exact sub_eq_zero.mp (norm_eq_zero.mp hzero)
  · rintro rfl
    exact hopt.2.2

/-- **Kernel Firewall:** If `s ∈ ker H` (`H s = 0`), then quadratic collateral vanishes
identically for EVERY base state `x` and EVERY steering strength `α : ℝ`. -/
theorem symOp_ker_zero_collateral {H : E →ₗ[ℝ] E} (hH : H.IsSymmetric) {s : E} (hker : H s = 0)
    (x : E) (α : ℝ) :
    inner ℝ (x + α • s) (H (x + α • s)) = inner ℝ x (H x) := by
  have h := symOp_quadratic_shift_exact hH x s α
  rw [hker, inner_zero_right, inner_zero_right] at h
  linarith

/-- **Exact Quadratic Pearce Collateral Leakage Law (`CircuitIdentifiabilityUniqueness` Bridge):**
For ANY Pearce operator `H_v = pearceOp idx w u d v`:
1. `⟨x + α s, H_v(x + α s)⟩ - ⟨x, H_v x⟩ = 2 α ⟨x, H_v s⟩ + α² ⟨s, H_v s⟩`;
2. Zero quadratic collateral for all `α` holds **iff** `⟨x, H_v s⟩ = 0 ∧ ⟨s, H_v s⟩ = 0`. -/
theorem pearce_quadratic_collateral_exact_and_zero_iff {J : Type*} (idx : Finset J)
    (w u d : J → E) (v x s : E) :
    (∀ α : ℝ, inner ℝ (x + α • s) (pearceOp idx w u d v (x + α • s)) -
        inner ℝ x (pearceOp idx w u d v x) =
      2 * α * inner ℝ x (pearceOp idx w u d v s) +
        α ^ 2 * inner ℝ s (pearceOp idx w u d v s)) ∧
    ((∀ α : ℝ, inner ℝ (x + α • s) (pearceOp idx w u d v (x + α • s)) =
        inner ℝ x (pearceOp idx w u d v x)) ↔
      (inner ℝ x (pearceOp idx w u d v s) = 0 ∧
        inner ℝ s (pearceOp idx w u d v s) = 0)) :=
  ⟨fun α => symOp_quadratic_shift_exact (pearceOp_isSymmetric idx w u d v) x s α,
   symOp_quadratic_shift_zero_iff (pearceOp_isSymmetric idx w u d v) x s⟩

/-- Kernel firewall specialized to `pearceOp`: `pearceOp idx w u d v s = 0` eliminates quadratic
collateral across all `(x, α)`. -/
theorem pearce_ker_zero_collateral {J : Type*} (idx : Finset J) (w u d : J → E) (v : E)
    {s : E} (hker : pearceOp idx w u d v s = 0) (x : E) (α : ℝ) :
    inner ℝ (x + α • s) (pearceOp idx w u d v (x + α • s)) =
      inner ℝ x (pearceOp idx w u d v x) :=
  symOp_ker_zero_collateral (pearceOp_isSymmetric idx w u d v) hker x α

/-- **SwiGLU / Unit-Sum GLU Even-Part Steered Collateral Law (`SwiGLUEvenBilinear` Bridge):**
For EVERY `UnitSumGate ψ` (`SwiGLU`, `GeGLU`, `ReGLU`), steering `x ↦ x + α • s` shifts the
antipodal even-part readout along `v` by the exact Pearce quadratic collateral
`2 α ⟨x, H_v s⟩ + α² ⟨s, H_v s⟩`! -/
theorem glu_even_steered_collateral_eq_pearce {J : Type*} (idx : Finset J) {ψ : ℝ → ℝ}
    (hψ : UnitSumGate ψ) (w u d : J → E) (v x s : E) (α : ℝ) :
    inner ℝ v (gluMLP idx (gatedAct ψ) w u d (x + α • s) +
        gluMLP idx (gatedAct ψ) w u d (-(x + α • s))) -
      inner ℝ v (gluMLP idx (gatedAct ψ) w u d x + gluMLP idx (gatedAct ψ) w u d (-x)) =
      2 * α * inner ℝ x (pearceOp idx w u d v s) +
        α ^ 2 * inner ℝ s (pearceOp idx w u d v s) := by
  rw [inner_glu_even_eq_pearceOp idx hψ w u d v (x + α • s),
    inner_glu_even_eq_pearceOp idx hψ w u d v x]
  exact symOp_quadratic_shift_exact (pearceOp_isSymmetric idx w u d v) x s α

/-- **Pre-Norm Residual GLU Block Antipodal Steered Collateral Law (`PreNormBlockExactComposition` Bridge):**
For ANY Pre-Norm `UnitSumGate` residual block `B(z) = z + GLU(Γ (C z / σ(C z)))` (`D > 0, eps > 0`),
clearing the Pre-Norm squared-scale factor `(eps + ‖C z‖² / D)` isolates the exact steered Pearce
quadratic collateral `2 α ⟨Γ (C x), H_v (Γ (C s))⟩ + α² ⟨Γ (C s), H_v (Γ (C s))⟩`! -/
theorem prenorm_antipodal_steered_collateral_eq_pearce {J : Type*} {D eps : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (C Γ : E →ₗ[ℝ] E) (idx : Finset J) {ψ : ℝ → ℝ}
    (hψ : UnitSumGate ψ) (w u d : J → E) (v x s : E) (α : ℝ) :
    (eps + ‖C (x + α • s)‖ ^ 2 / D) *
        inner ℝ v (prenormGLUResidual D eps C Γ idx (gatedAct ψ) w u d (x + α • s) +
          prenormGLUResidual D eps C Γ idx (gatedAct ψ) w u d (-(x + α • s))) -
      (eps + ‖C x‖ ^ 2 / D) *
        inner ℝ v (prenormGLUResidual D eps C Γ idx (gatedAct ψ) w u d x +
          prenormGLUResidual D eps C Γ idx (gatedAct ψ) w u d (-x)) =
      2 * α * inner ℝ (Γ (C x)) (pearceOp idx w u d v (Γ (C s))) +
        α ^ 2 * inner ℝ (Γ (C s)) (pearceOp idx w u d v (Γ (C s))) := by
  have hpos1 : 0 < eps + ‖C (x + α • s)‖ ^ 2 / D := by positivity
  have hpos2 : 0 < eps + ‖C x‖ ^ 2 / D := by positivity
  rw [inner_prenorm_antipodal_eq_pearceOp hD heps.le C Γ idx hψ w u d v (x + α • s),
    inner_prenorm_antipodal_eq_pearceOp hD heps.le C Γ idx hψ w u d v x,
    ← mul_assoc, mul_inv_cancel₀ hpos1.ne', one_mul,
    ← mul_assoc, mul_inv_cancel₀ hpos2.ne', one_mul,
    map_add, map_smul, map_add, map_smul]
  exact symOp_quadratic_shift_exact (pearceOp_isSymmetric idx w u d v) (Γ (C x)) (Γ (C s)) α

/-- **Concrete Zero-Linear / Nonzero-Quadratic Pearce Leakage Witness:**
In `EuclideanSpace ℝ (Fin 2)`, choosing `w_prot = e₀` and orthogonal steering `s = e₁` gives
**EXACT ZERO linear collateral (`⟨w_prot, x + α s⟩ = ⟨w_prot, x⟩`)**, YET a single symmetric
SwiGLU/Pearce neuron (`w = u = e₁`, write `d = e₀`) leaks exact quadratic collateral `α² ≠ 0`
at `x = 0` for every `α ≠ 0`! -/
theorem zero_linear_nonzero_quadratic_pearce_witness :
    let e₀ : EuclideanSpace ℝ (Fin 2) := WithLp.toLp 2 ![1, 0]
    let e₁ : EuclideanSpace ℝ (Fin 2) := WithLp.toLp 2 ![0, 1]
    let w : Fin 1 → EuclideanSpace ℝ (Fin 2) := fun _ => e₁
    let u : Fin 1 → EuclideanSpace ℝ (Fin 2) := fun _ => e₁
    let d : Fin 1 → EuclideanSpace ℝ (Fin 2) := fun _ => e₀
    (∀ (x : EuclideanSpace ℝ (Fin 2)) (α : ℝ), inner ℝ e₀ (x + α • e₁) = inner ℝ e₀ x) ∧
      ∀ α : ℝ, α ≠ 0 →
        inner ℝ ((0 : EuclideanSpace ℝ (Fin 2)) + α • e₁)
          (pearceOp Finset.univ w u d e₀ ((0 : EuclideanSpace ℝ (Fin 2)) + α • e₁)) -
        inner ℝ (0 : EuclideanSpace ℝ (Fin 2))
          (pearceOp Finset.univ w u d e₀ 0) = α ^ 2 ∧
        α ^ 2 ≠ 0 := by
  intro e₀ e₁ w u d
  have h01 : inner ℝ e₀ e₁ = 0 := by
    rw [EuclideanSpace.inner_eq_star_dotProduct]
    simp [e₀, e₁, dotProduct, Fin.sum_univ_two]
  have h00 : inner ℝ e₀ e₀ = 1 := by
    rw [EuclideanSpace.inner_eq_star_dotProduct]
    simp [e₀, dotProduct, Fin.sum_univ_two]
  have h11 : inner ℝ e₁ e₁ = 1 := by
    rw [EuclideanSpace.inner_eq_star_dotProduct]
    simp [e₁, dotProduct, Fin.sum_univ_two]
  refine ⟨fun x α => by rw [inner_add_right, real_inner_smul_right, h01, mul_zero, add_zero], ?_⟩
  intro α hα
  rw [symOp_quadratic_shift_exact (pearceOp_isSymmetric Finset.univ w u d e₀) 0 e₁ α,
    inner_zero_left, mul_zero, zero_add, pearceOp_apply]
  simp only [Finset.univ_unique, Fin.default_eq_zero, Finset.sum_singleton, w, u, d,
    h00, h11, one_smul, inner_add_right, real_inner_smul_right]
  exact ⟨by ring, pow_ne_zero 2 hα⟩

end ZeroCollateralAndPearceLeakage

/-! ## Section 3: Certified Safe Steering Corridor & Impossible-Steering Cone -/

section SafeCorridorAndImpossibleCone

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Exact Linear Target Flip Threshold (`α_flip`):**
For `0 < ⟨w_target, s⟩`, `0 < ⟨w_target, x + α • s⟩ + b ↔ (-⟨w_target, x⟩ - b) / ⟨w_target, s⟩ < α`. -/
theorem linear_target_flip_threshold_iff {w_target x s : E} {b α : ℝ}
    (hgain : 0 < inner ℝ w_target s) :
    0 < inner ℝ w_target (x + α • s) + b ↔
      (-inner ℝ w_target x - b) / inner ℝ w_target s < α := by
  rw [inner_add_right, real_inner_smul_right, div_lt_iff₀ hgain]
  constructor <;> intro h <;> linarith

/-- Safe Lipschitz steering radius `r_safe = min_{j ∈ S_prot} (M_j(x) / L_j)` across a finite
nonempty family of protected off-target margins. -/
def safeSteeringRadius {ι : Type*} (S_prot : Finset ι) (hS : S_prot.Nonempty)
    (M : ι → E → ℝ) (L : ι → ℝ) (x : E) : ℝ :=
  S_prot.inf' hS (fun j => M j x / L j)

/-- Safe steering magnitude ceiling `α_max = r_safe / ‖s‖`. -/
def safeSteeringCeiling {ι : Type*} (S_prot : Finset ι) (hS : S_prot.Nonempty)
    (M : ι → E → ℝ) (L : ι → ℝ) (x s : E) : ℝ :=
  safeSteeringRadius S_prot hS M L x / ‖s‖

omit [NormedAddCommGroup E] [InnerProductSpace ℝ E] in
theorem safeSteeringRadius_pos {ι : Type*} (S_prot : Finset ι) (hS : S_prot.Nonempty)
    (M : ι → E → ℝ) (L : ι → ℝ) (x : E)
    (hL : ∀ j ∈ S_prot, 0 < L j) (hM0 : ∀ j ∈ S_prot, 0 < M j x) :
    0 < safeSteeringRadius S_prot hS M L x := by
  unfold safeSteeringRadius
  rw [Finset.lt_inf'_iff]
  intro j hj
  exact div_pos (hM0 j hj) (hL j hj)

omit [InnerProductSpace ℝ E] in
theorem safeSteeringCeiling_pos {ι : Type*} (S_prot : Finset ι) (hS : S_prot.Nonempty)
    (M : ι → E → ℝ) (L : ι → ℝ) (x : E) {s : E} (hs : s ≠ 0)
    (hL : ∀ j ∈ S_prot, 0 < L j) (hM0 : ∀ j ∈ S_prot, 0 < M j x) :
    0 < safeSteeringCeiling S_prot hS M L x s :=
  div_pos (safeSteeringRadius_pos S_prot hS M L x hL hM0) (norm_pos_iff.mpr hs)

/-- **Certified Safe Steering Corridor (`CertifiedCoverNerve` Bridge):**
For `α_flip < α` AND `|α| < α_max = safeSteeringCeiling S_prot hS M L x s`, the steered state
`x + α • s` simultaneously:
1. Flips the target linear readout strictly positive (`0 < ⟨w_target, x + α s⟩ + b`), AND
2. Remains strictly inside EVERY protected off-target Lipschitz margin ball (`∀ j ∈ S_prot, 0 < M j (x + α • s)`),
   certified directly via `CertifiedCoverNerve.lipschitz_margin_ball_slack_and_pos`! -/
theorem certified_safe_steering_corridor {ι : Type*} (w_target x : E) {s : E} (b : ℝ)
    (hs : s ≠ 0) (hgain : 0 < inner ℝ w_target s)
    (S_prot : Finset ι) (hS : S_prot.Nonempty)
    (M : ι → E → ℝ) (L : ι → ℝ)
    (hL : ∀ j ∈ S_prot, 0 < L j)
    (hLip : ∀ j ∈ S_prot, ∀ u v : E, |M j u - M j v| ≤ L j * ‖u - v‖)
    {α : ℝ}
    (hlo : (-inner ℝ w_target x - b) / inner ℝ w_target s < α)
    (hhi : |α| < safeSteeringCeiling S_prot hS M L x s) :
    0 < inner ℝ w_target (x + α • s) + b ∧
      ∀ j ∈ S_prot, 0 < M j (x + α • s) := by
  refine ⟨(linear_target_flip_threshold_iff hgain).mpr hlo, fun j hj => ?_⟩
  have hs_pos : 0 < ‖s‖ := norm_pos_iff.mpr hs
  have hr_lt : |α| * ‖s‖ < safeSteeringRadius S_prot hS M L x :=
    (lt_div_iff₀ hs_pos).mp hhi
  have hr_le_j : safeSteeringRadius S_prot hS M L x ≤ M j x / L j :=
    Finset.inf'_le (fun k => M k x / L k) hj
  have hcert : L j * (|α| * ‖s‖) < M j x := by
    have hlt := lt_of_lt_of_le hr_lt hr_le_j
    have hmul := (lt_div_iff₀ (hL j hj)).mp hlt
    linarith
  have hmem : x + α • s ∈ Metric.closedBall x (|α| * ‖s‖) := by
    rw [Metric.mem_closedBall, dist_eq_norm, add_sub_cancel_left, norm_smul, Real.norm_eq_abs]
  exact (lipschitz_margin_ball_slack_and_pos (hL j hj).le (hLip j hj) hcert (x + α • s) hmem).2

/-- Decision-preservation corollary of `certified_safe_steering_corridor`:
every protected off-target classifier `D_prot j` (`0 < M j z → D_prot j z = y_prot j`) retains
its exact label `y_prot j` at `x + α • s` throughout the entire corridor `(α_flip, α_max)`! -/
theorem certified_safe_steering_preserves_decisions {ι Y : Type*} (w_target x : E) {s : E} (b : ℝ)
    (hs : s ≠ 0) (hgain : 0 < inner ℝ w_target s)
    (S_prot : Finset ι) (hS : S_prot.Nonempty)
    (M : ι → E → ℝ) (L : ι → ℝ) (D_prot : ι → E → Y) (y_prot : ι → Y)
    (hL : ∀ j ∈ S_prot, 0 < L j)
    (hLip : ∀ j ∈ S_prot, ∀ u v : E, |M j u - M j v| ≤ L j * ‖u - v‖)
    (hD : ∀ j ∈ S_prot, ∀ z : E, 0 < M j z → D_prot j z = y_prot j)
    {α : ℝ}
    (hlo : (-inner ℝ w_target x - b) / inner ℝ w_target s < α)
    (hhi : |α| < safeSteeringCeiling S_prot hS M L x s) :
    0 < inner ℝ w_target (x + α • s) + b ∧
      ∀ j ∈ S_prot, D_prot j (x + α • s) = y_prot j := by
  have h := certified_safe_steering_corridor w_target x b hs hgain S_prot hS M L hL hLip hlo hhi
  exact ⟨h.1, fun j hj => hD j hj (x + α • s) (h.2 j hj)⟩

/-- **Exact Linear Protected Constraint Upper Bound (`iff`):**
When a protected linear constraint has negative steering inner product `⟨w_prot, s⟩ < 0`,
`0 < ⟨w_prot, x + α s⟩ + c ↔ α < (⟨w_prot, x⟩ + c) / (-⟨w_prot, s⟩)`. -/
theorem linear_safe_steering_constraint_iff {w_prot x s : E} {c α : ℝ}
    (hneg : inner ℝ w_prot s < 0) :
    0 < inner ℝ w_prot (x + α • s) + c ↔
      α < (inner ℝ w_prot x + c) / (-inner ℝ w_prot s) := by
  have hpos : 0 < -inner ℝ w_prot s := by linarith
  rw [inner_add_right, real_inner_smul_right, lt_div_iff₀ hpos]
  constructor <;> intro h <;> linarith

/-- **Span Zero-Collateral Impossibility:**
If `w_target` lies in the linear span of protected directions `{w_prot j | j ∈ S_prot}`, then
EVERY zero-collateral steering vector (`∀ j ∈ S_prot, ⟨w_prot j, s⟩ = 0`) achieves strictly zero
target gain (`⟨w_target, s⟩ = 0`)! -/
theorem impossible_steering_in_protected_span {ι : Type*} (S_prot : Finset ι)
    (w_prot : ι → E) (c : ι → ℝ) {w_target : E}
    (hspan : w_target = ∑ j ∈ S_prot, c j • w_prot j)
    {s : E} (hzero : ∀ j ∈ S_prot, inner ℝ (w_prot j) s = 0) :
    inner ℝ w_target s = 0 := by
  rw [hspan, sum_inner]
  refine Finset.sum_eq_zero fun j hj => ?_
  rw [real_inner_smul_left, hzero j hj, mul_zero]

/-- **Impossible-Steering Conflicting Cone Theorem:**
Whenever `w_target = -(∑ j ∈ S_prot, c j • w_prot j)` with `∀ j ∈ S_prot, 0 ≤ c j`, ANY steering
direction `s` achieving positive target gain (`0 < ⟨w_target, s⟩`) MUST strictly decrease at least
one protected margin (`∃ j ∈ S_prot, ⟨w_prot j, s⟩ < 0`, so `∀ α > 0, ⟨w_prot j, x + α • s⟩ < ⟨w_prot j, x⟩`)! -/
theorem impossible_steering_conflicting_cone {ι : Type*} (S_prot : Finset ι)
    (w_prot : ι → E) (c : ι → ℝ) (hc : ∀ j ∈ S_prot, 0 ≤ c j)
    {w_target : E} (hcone : w_target = -(∑ j ∈ S_prot, c j • w_prot j))
    (s : E) (hgain : 0 < inner ℝ w_target s) :
    ∃ j ∈ S_prot, inner ℝ (w_prot j) s < 0 ∧
      ∀ (x : E) {α : ℝ}, 0 < α → inner ℝ (w_prot j) (x + α • s) < inner ℝ (w_prot j) x := by
  have hneg_sum : ∑ j ∈ S_prot, c j * inner ℝ (w_prot j) s < 0 := by
    rw [hcone, inner_neg_left, sum_inner] at hgain
    have hrew : ∑ j ∈ S_prot, inner ℝ (c j • w_prot j) s =
        ∑ j ∈ S_prot, c j * inner ℝ (w_prot j) s :=
      Finset.sum_congr rfl fun j _ => real_inner_smul_left _ _ _
    linarith
  by_contra hall
  push Not at hall
  have hnonneg : 0 ≤ ∑ j ∈ S_prot, c j * inner ℝ (w_prot j) s := by
    refine Finset.sum_nonneg fun j hj => ?_
    have hj_ge : 0 ≤ inner ℝ (w_prot j) s := by
      by_contra hlt
      push Not at hlt
      rcases hall j hj hlt with ⟨x, α, hα, hge⟩
      rw [inner_add_right, real_inner_smul_right] at hge
      nlinarith
    exact mul_nonneg (hc j hj) hj_ge
  linarith

end SafeCorridorAndImpossibleCone

end
end AtlasWhitebox.Editing.SteeringVectorExactGeometry
