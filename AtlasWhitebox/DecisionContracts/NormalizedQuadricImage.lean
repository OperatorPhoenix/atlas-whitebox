import AtlasWhitebox.DecisionContracts.ReadoutConvexity.ShellLipschitzAndDominance

/-!
# Quadratic source regions in normalized coordinates

For positive normalization offset, a normalized state inside the open image ball
has one source on its ray. Transporting a translated quadratic inequality along
that ray leaves a single signed radical. For a centered homogeneous quadratic
constraint the radical disappears. The quadratic part may be indefinite.
-/

namespace AtlasWhitebox.DecisionContracts.ReadoutConvexity
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {D eps : ℝ}

/-- A positive rescaling of a candidate output has the required normalizing
scale exactly when its squared scale solves the radial inverse equation. -/
private theorem normScale_smul_eq_iff (hD : 0 < D) (heps : 0 < eps)
    {s : ℝ} (hs : 0 < s) (y : E) :
    normScale D eps (s • y) = s ↔ s ^ 2 * (1 - ‖y‖ ^ 2 / D) = eps := by
  have heq := normScale_sq hD heps.le (s • y)
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos hs, mul_pow] at heq
  have hpos := normScale_pos hD heps (s • y)
  rw [mul_sub, mul_one, ← mul_div_assoc]
  constructor
  · intro h
    rw [h] at heq
    linarith
  · intro h
    have he : normScale D eps (s • y) ^ 2 = s ^ 2 := by linarith
    nlinarith [sq_nonneg (normScale D eps (s • y) - s)]

/-- Exact inverse fiber, including the deleted boundary sphere. -/
theorem normVec_eq_iff_radial_source (hD : 0 < D) (heps : 0 < eps) (x y : E) :
    normVec D eps x = y ↔ ‖y‖ ^ 2 < D ∧
      x = Real.sqrt (eps / (1 - ‖y‖ ^ 2 / D)) • y := by
  let u := 1 - ‖y‖ ^ 2 / D
  constructor
  · intro h
    have hy : ‖y‖ ^ 2 < D := h ▸ normVec_norm_sq_lt_D hD heps x
    have hu : 0 < u := sub_pos.mpr ((div_lt_one hD).mpr hy)
    let s := normScale D eps x
    have hs : 0 < s := normScale_pos hD heps x
    have hxy : x = s • y := by
      rw [← h, normVec, smul_smul]
      simp [s, (normScale_pos hD heps x).ne']
    have heq : s ^ 2 * u = eps :=
      (normScale_smul_eq_iff hD heps hs y).mp (by rw [← hxy])
    have hroot : Real.sqrt (eps / u) = s := by
      rw [← heq, mul_div_cancel_right₀ _ hu.ne', Real.sqrt_sq hs.le]
    exact ⟨hy, hroot ▸ hxy⟩
  · rintro ⟨hy, hxy⟩
    have hu : 0 < u := sub_pos.mpr ((div_lt_one hD).mpr hy)
    let s := Real.sqrt (eps / u)
    have hs : 0 < s := Real.sqrt_pos.mpr (div_pos heps hu)
    have heq : s ^ 2 * u = eps := by
      rw [show s ^ 2 = eps / u from Real.sq_sqrt (div_pos heps hu).le,
        div_mul_cancel₀ _ hu.ne']
    change x = s • y at hxy
    rw [hxy, normVec, (normScale_smul_eq_iff hD heps hs y).mpr heq,
      smul_smul, inv_mul_cancel₀ hs.ne', one_smul]

/-- Exact normalized image of a translated quadratic inequality. -/
theorem normVec_image_affine_quadratic (Q : E → ℝ)
    (hQ : ∀ (a : ℝ) (x : E), Q (a • x) = a ^ 2 * Q x)
    (L : E →ₗ[ℝ] ℝ) (D eps b : ℝ) (hD : 0 < D) (heps : 0 < eps) :
    normVec D eps '' {x | Q x + L x ≤ b} =
      {y | ‖y‖ ^ 2 < D ∧ eps * Q y + Real.sqrt (eps * (1 - ‖y‖ ^ 2 / D)) * L y
        ≤ b * (1 - ‖y‖ ^ 2 / D)} := by
  ext y
  let u := 1 - ‖y‖ ^ 2 / D
  let s := Real.sqrt (eps / u)
  have transfer (hy : ‖y‖ ^ 2 < D) :
      Q (s • y) + L (s • y) ≤ b ↔
        eps * Q y + Real.sqrt (eps * u) * L y ≤ b * u := by
    have hu : 0 < u := sub_pos.mpr ((div_lt_one hD).mpr hy)
    have hs : s ^ 2 * u = eps := by
      rw [show s ^ 2 = eps / u from Real.sq_sqrt (div_pos heps hu).le,
        div_mul_cancel₀ _ hu.ne']
    have hroot : Real.sqrt (eps * u) = s * u := by
      rw [← hs, show s ^ 2 * u * u = (s * u) ^ 2 by ring,
        Real.sqrt_sq (mul_nonneg (Real.sqrt_nonneg _) hu.le)]
    rw [hQ, map_smul, smul_eq_mul, ← mul_le_mul_iff_left₀ hu, hroot, ← hs]
    ring_nf
  constructor
  · rintro ⟨x, hx, hxy⟩
    obtain ⟨hy, rfl⟩ := (normVec_eq_iff_radial_source hD heps x y).mp hxy
    exact ⟨hy, (transfer hy).mp hx⟩
  · rintro ⟨hy, hbound⟩
    exact ⟨s • y, (transfer hy).mpr hbound,
      (normVec_eq_iff_radial_source hD heps _ _).mpr ⟨hy, rfl⟩⟩

/-- Centered quadratic regions stay quadratic in the open image ball. -/
theorem normVec_image_quadratic (Q : E → ℝ)
    (hQ : ∀ (a : ℝ) (x : E), Q (a • x) = a ^ 2 * Q x)
    (D eps b : ℝ) (hD : 0 < D) (heps : 0 < eps) :
    normVec D eps '' {x | Q x ≤ b} =
      {y | ‖y‖ ^ 2 < D ∧ eps * Q y + b * (‖y‖ ^ 2 / D) ≤ b} := by
  simpa only [LinearMap.zero_apply, mul_zero, add_zero, mul_sub, mul_one,
    le_sub_iff_add_le] using
    normVec_image_affine_quadratic Q hQ 0 D eps b hD heps

end AtlasWhitebox.DecisionContracts.ReadoutConvexity

