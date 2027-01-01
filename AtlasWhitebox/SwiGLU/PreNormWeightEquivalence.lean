import AtlasWhitebox.DecisionContracts.ReadoutConvexity.PreNormConvexityDichotomy
import VerificationKernel.Kernel.Decisions.EditGauge
import Mathlib.Analysis.Analytic.Uniqueness

/-!
# Identifying a native SwiGLU write at the residual interface

Positive-epsilon RMS normalization covers the open ball of radius √D. Finite SiLU writes
are analytic on each real line, so agreement on pre-normalized residuals determines every
write on the image of the fixed gain, including gains having a nontrivial kernel.
-/

namespace AtlasWhitebox.SwiGLU.PreNormWeightEquivalence

open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity VerificationKernel.Mechanics.Recovered.EditGauge Filter
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open scoped Topology BigOperators

variable {E ι ν : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable [Fintype ι] [Fintype ν]

/-- The inverse RMS scaling is finite everywhere strictly inside the normalization ball. -/
theorem normVec_range_eq_ball {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps) :
    Set.range (normVec (E := E) D eps) = Metric.ball 0 (Real.sqrt D) := by
  ext y
  rw [Metric.mem_ball, dist_zero_right]
  constructor
  · rintro ⟨x, rfl⟩
    have hs := normScale_pos hD heps x
    have heq := normScale_sq hD heps.le x
    have hsq := Real.sq_sqrt hD.le
    have hprod : D * (normScale D eps x)^2 = D * eps + ‖x‖^2 := by
      rw [heq]
      field_simp
    have hroot : 0 < Real.sqrt D := Real.sqrt_pos.mpr hD
    rw [normVec, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hs), ← div_eq_inv_mul]
    apply (div_lt_iff₀ hs).2
    nlinarith [show 0 ≤ ‖x‖ by positivity,
      show 0 ≤ Real.sqrt D * normScale D eps x by positivity,
      show ‖x‖^2 < (Real.sqrt D * normScale D eps x)^2 by
        rw [mul_pow, hsq, hprod]; linarith [mul_pos hD heps]]
  · intro hy
    have hgap : 0 < 1 - ‖y‖^2 / D := by
      have hsq := Real.sq_sqrt hD.le
      have hlt := sq_lt_sq' (by linarith [norm_nonneg y, Real.sqrt_pos.mpr hD]) hy
      exact sub_pos.mpr ((div_lt_one hD).2 (by linarith))
    let r := Real.sqrt (eps / (1 - ‖y‖^2 / D))
    have hr : 0 < r := Real.sqrt_pos.mpr (div_pos heps hgap)
    have hr2 : r^2 * (1 - ‖y‖^2 / D) = eps :=
      (eq_div_iff hgap.ne').mp (Real.sq_sqrt (div_pos heps hgap).le)
    have hs : normScale D eps (r • y) = r := by
      have h := normScale_sq hD heps.le (r • y)
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos hr, mul_pow] at h
      nlinarith [normScale_pos hD heps (r • y),
        show r^2 * ‖y‖^2 / D = r^2 * (‖y‖^2 / D) by ring]
    exact ⟨r • y, by simp [normVec, hs, smul_smul, hr.ne']⟩

private theorem analytic_ray (g u : ι → E →ₗ[ℝ] ℝ) (y : E) :
    AnalyticOnNhd ℝ (fun t : ℝ => ∑ i, u i (t • y) * silu (g i (t • y))) Set.univ := by
  intro t _
  apply Finset.analyticAt_fun_sum
  intro i _
  simp only [map_smul, smul_eq_mul, silu]
  apply AnalyticAt.mul
  · fun_prop
  apply AnalyticAt.div
  · fun_prop
  · fun_prop
  · positivity

/-- Arbitrary residual inputs identify a whole SiLU write exactly on the image of the
fixed normalization gain. The two neuron rosters may have different widths. -/
theorem prenorm_range_sensitive (g u : ι → E →ₗ[ℝ] ℝ) (g' u' : ν → E →ₗ[ℝ] ℝ)
    (Γ : E →ₗ[ℝ] E) (D eps : ℝ) (hD : 0 < D) (heps : 0 < eps) :
    (∀ x : E, ∑ i, u i (Γ (normVec D eps x)) * silu (g i (Γ (normVec D eps x))) =
      ∑ j, u' j (Γ (normVec D eps x)) * silu (g' j (Γ (normVec D eps x)))) ↔
    (∀ y ∈ LinearMap.range Γ, ∑ i, u i y * silu (g i y) = ∑ j, u' j y * silu (g' j y)) := by
  constructor
  · intro h y hy
    obtain ⟨v, rfl⟩ := hy
    have hsmall : ∀ᶠ t : ℝ in 𝓝 0, t • v ∈ Metric.ball (0 : E) (Real.sqrt D) := by
      apply (by fun_prop : Continuous (fun t : ℝ => t • v)).continuousAt.preimage_mem_nhds
      simpa using Metric.ball_mem_nhds (0 : E) (Real.sqrt_pos.mpr hD)
    have hagree : (fun t : ℝ => ∑ i, u i (t • Γ v) * silu (g i (t • Γ v))) =ᶠ[𝓝 0]
        (fun t : ℝ => ∑ j, u' j (t • Γ v) * silu (g' j (t • Γ v))) := by
      filter_upwards [hsmall] with t ht
      rw [← normVec_range_eq_ball hD heps] at ht
      obtain ⟨x, hx⟩ := ht
      simpa only [hx, map_smul] using h x
    have hid := (analytic_ray g u (Γ v)).eq_of_eventuallyEq (analytic_ray g' u' (Γ v)) hagree
    simpa using congrFun hid 1
  · exact fun h x => h _ ⟨normVec D eps x, rfl⟩

/-- An invertible fixed gain preserves identification of the write on its entire domain. -/
theorem prenorm_probe_completeness (g u : ι → E →ₗ[ℝ] ℝ) (g' u' : ν → E →ₗ[ℝ] ℝ)
    (Γ : E ≃ₗ[ℝ] E) (D eps : ℝ) (hD : 0 < D) (heps : 0 < eps) :
    (∀ x : E, ∑ i, u i (Γ (normVec D eps x)) * silu (g i (Γ (normVec D eps x))) =
      ∑ j, u' j (Γ (normVec D eps x)) * silu (g' j (Γ (normVec D eps x)))) ↔
    (∀ y, ∑ i, u i y * silu (g i y) = ∑ j, u' j y * silu (g' j y)) := by
  simpa using prenorm_range_sensitive g u g' u' Γ.toLinearMap D eps hD heps

/-- A fixed additive residual read cancels pointwise, including when the gain is singular. -/
theorem prenorm_residual_read_iff (skip : E → ℝ) (g u : ι → E →ₗ[ℝ] ℝ)
    (g' u' : ν → E →ₗ[ℝ] ℝ) (Γ : E →ₗ[ℝ] E) (D eps : ℝ) (hD : 0 < D) (heps : 0 < eps) :
    (∀ x : E, skip x + ∑ i, u i (Γ (normVec D eps x)) * silu (g i (Γ (normVec D eps x))) =
      skip x + ∑ j, u' j (Γ (normVec D eps x)) * silu (g' j (Γ (normVec D eps x)))) ↔
    (∀ y ∈ LinearMap.range Γ, ∑ i, u i y * silu (g i y) = ∑ j, u' j y * silu (g' j y)) := by
  simpa only [add_right_inj] using prenorm_range_sensitive g u g' u' Γ D eps hD heps

end AtlasWhitebox.SwiGLU.PreNormWeightEquivalence
