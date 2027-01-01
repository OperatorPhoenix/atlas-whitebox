import AtlasWhitebox.Attention.PooledAttentionCompiler
import AtlasWhitebox.SwiGLU.PreNormBlockExactComposition.PreNormParity
import AtlasWhitebox.DecisionContracts.ReadoutConvexity.ShellLipschitzAndDominance

/-! # Certifying a pre-norm attention site on every internal residual state

For fixed cached keys, the coarsest group supporting every value intervention
is determined by finitely many contractions of the stored query weights and gains.
The residual need not be the image of an input prefix.
-/

namespace AtlasWhitebox.Attention.PreNormAddressCompiler

open scoped BigOperators
open AtlasWhitebox.SwiGLU.PreNormBlockExactComposition
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity
open VerificationKernel.Foundations.Emergence.StochasticQIFResponseQuotient
open EconomicNetworks.Foundations.FiniteChannelQIFCore
open AtlasWhitebox.Attention.AttentionIntrinsicGauge
open AtlasWhitebox.Attention.ReversibleAddressPooling

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- A finite pullback test on the stored operators is equivalent to a single
representative head that works for all residual states and all value assignments. -/
theorem prenorm_basis_iff_compiled_head {I K Z : Type*} [Fintype I] [Fintype K] [Nonempty K]
    [Fintype Z] [Nonempty Z] [DecidableEq Z] (e : Module.Basis I ℝ E)
    (D eps : ℝ) (hD : 0 < D) (heps : 0 < eps) (C Γ : E →ₗ[ℝ] E)
    (W : E →ₗ[ℝ] F) (b : F) (key : K → F)
    (π : K → Z) (r : Z → K) (hr : ∀ z, π (r z) = z) :
    let L := fun (x : E) (j : K) => inner ℝ (W (prenormVec D eps C Γ x) + b) (key j)
    (∀ j k, π j = π k → ∀ a : I, inner ℝ (W (Γ (C (e a)))) (key j - key k) = 0) ↔
      ∃ (offset : Z → ℝ) (R : Z → K → ℝ), IsStochasticChannel R ∧
        (∀ z j, π j ≠ z → R z j = 0) ∧ ∀ (v : K → ℝ) (x : E),
        (∑ j, rowSoftmax L x j * v j) =
          ∑ z, rowSoftmax (fun u a => L u (r a) + offset a) x z * (∑ j, R z j * v j) := by
  intro L
  rw [← exists_compiled_head_iff_fourCorner L π r hr]
  have corners (x y : E) (j k : K) : fourCorner L x y j k =
      (normScale D eps (C x))⁻¹ * inner ℝ (W (Γ (C x))) (key j - key k) -
      (normScale D eps (C y))⁻¹ * inner ℝ (W (Γ (C y))) (key j - key k) := by
    simp only [fourCorner, L, prenormVec_eq_inv_scale_smul, map_smul, inner_add_left,
      real_inner_smul_left, inner_sub_right]
    ring
  constructor
  · intro h x y j k hjk
    have vanishes (u : E) : inner ℝ (W (Γ (C u))) (key j - key k) = 0 := by
      conv_lhs => rw [← e.sum_repr u]
      simp only [map_sum, map_smul, sum_inner, real_inner_smul_left, h j k hjk,
        mul_zero, Finset.sum_const_zero]
    simp [corners, vanishes]
  · intro h j k hjk a
    have ht := h (e a) 0 j k hjk
    rw [corners] at ht
    simp only [map_zero, inner_zero_left, mul_zero, sub_zero] at ht
    exact (mul_eq_zero.mp ht).resolve_left (inv_ne_zero (normScale_pos hD heps _).ne')

/-- Exact attained change of a normalized key log-odds contrast on a residual ball.
The two optimizing residuals are antipodal in the pulled-back direction. -/
theorem prenorm_logodds_ball_oscillation (w : E) (D eps B : ℝ) (hD : 0 < D)
    (heps : 0 < eps) (hB : 0 ≤ B) :
    let f := fun (x : E) => inner ℝ x w / normScale D eps x
    IsGreatest {t : ℝ | ∃ x y : E, ‖x‖ ≤ B ∧ ‖y‖ ≤ B ∧ t = f x - f y}
      (2 * B * ‖w‖ / Real.sqrt (eps + B ^ 2 / D)) := by
  intro f
  let den := Real.sqrt (eps + B ^ 2 / D)
  have hden : 0 < den := Real.sqrt_pos.mpr (by positivity)
  have hbnd (x : E) (hx : ‖x‖ ≤ B) : ‖normVec D eps x‖ ≤ B / den := by
    have hs := normVec_norm_sq_le_shell hD heps hx
    have heq : (B / den)^2 = D * B^2 / (eps*D+B^2) := by
      rw [div_pow, show den^2 = eps + B^2/D from Real.sq_sqrt (by positivity)]
      field_simp
    rw [← heq] at hs
    nlinarith [norm_nonneg (normVec D eps x), div_nonneg hB hden.le]
  have hval (x : E) (hx : ‖x‖ ≤ B) : |f x| ≤ B * ‖w‖ / den := by
    calc
      |f x| = |inner ℝ (normVec D eps x) w| := by
        simp [f, normVec, real_inner_smul_left, div_eq_inv_mul]
      _ ≤ ‖normVec D eps x‖ * ‖w‖ := abs_real_inner_le_norm _ _
      _ ≤ (B/den) * ‖w‖ := mul_le_mul_of_nonneg_right (hbnd x hx) (norm_nonneg _)
      _ = _ := by ring
  constructor
  · by_cases hw : w = 0
    · exact ⟨0, 0, by simpa using hB, by simpa using hB, by simp [f, hw]⟩
    have hn := norm_pos_iff.mpr hw
    let x := (B / ‖w‖) • w
    have hnx : ‖x‖ = B := by
      rw [show ‖x‖ = ‖B / ‖w‖‖ * ‖w‖ from norm_smul _ _, Real.norm_eq_abs,
        abs_of_nonneg (div_nonneg hB hn.le), div_mul_cancel₀ _ hn.ne']
    have hdot : inner ℝ x w = B * ‖w‖ := by
      rw [show inner ℝ x w = (B / ‖w‖) * inner ℝ w w from real_inner_smul_left _ _ _,
        real_inner_self_eq_norm_sq]
      field_simp
    exact ⟨x, -x, hnx.le, by simpa [norm_neg] using hnx.le, by
      simp only [f, normScale, norm_neg, hnx, inner_neg_left, hdot]
      ring⟩
  · rintro t ⟨x, y, hx, hy, rfl⟩
    have hup := (abs_le.mp (hval x hx)).2
    have hlo := (abs_le.mp (hval y hy)).1
    change f x - f y ≤ 2 * B * ‖w‖ / den
    linarith [show 2 * B * ‖w‖ / den = 2 * (B * ‖w‖ / den) by ring]

end AtlasWhitebox.Attention.PreNormAddressCompiler
