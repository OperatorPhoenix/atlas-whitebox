import Mathlib
import AtlasWhitebox.Editing.SteeringVectorExactGeometry

/-!
# Truncated Top-`r` Pearce Spectral-Projection Residual Law

Defines top-`r` and tail orthogonal spectral projections (`topProj`, `tailProj`) and finite-rank
symmetric spectral operators (`spectralOp`). Proves Pythagorean splitting, monotone tail-norm decay,
Bessel inequality, exact quantitative collateral residual bounds under top-`r` mode removal, full-rank
annihilation, and the abstract commuting-projector residual law.
-/

namespace AtlasWhitebox.Editing.SecondOrderPearceNullspaceControl
open VerificationKernel.Foundations.Editing.SteeringVectorExactGeometry

set_option autoImplicit false

open scoped BigOperators
open Finset
open AtlasWhitebox.Editing.SteeringVectorExactGeometry

noncomputable section

section TruncatedSpectralResidual

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Top-`r` orthogonal spectral projection onto the first `r` eigenmodes of an orthonormal family `e`. -/
def topProj {N : ℕ} (e : Fin N → E) (r : ℕ) (x : E) : E :=
  ∑ k : Fin N, if k.1 < r then inner ℝ (e k) x • e k else 0

/-- Tail orthogonal spectral projection `P_{>r}(x) = x - topProj e r x` (removing top-`r` modes). -/
def tailProj {N : ℕ} (e : Fin N → E) (r : ℕ) (x : E) : E :=
  x - topProj e r x

/-- Finite-rank symmetric spectral operator `H(x) = ∑_k μ_k ⟨e_k, x⟩ e_k`. -/
def spectralOp {N : ℕ} (e : Fin N → E) (μ : Fin N → ℝ) : E →ₗ[ℝ] E :=
  ∑ k : Fin N, (μ k) • ((innerSL ℝ (e k)).toLinearMap.smulRight (e k))

theorem spectralOp_apply {N : ℕ} (e : Fin N → E) (μ : Fin N → ℝ) (x : E) :
    spectralOp e μ x = ∑ k : Fin N, (μ k * inner ℝ (e k) x) • e k := by
  simp only [spectralOp, LinearMap.sum_apply, LinearMap.smul_apply, LinearMap.smulRight_apply,
    ContinuousLinearMap.coe_coe, innerSL_apply_apply, smul_smul]

theorem spectralOp_isSymmetric {N : ℕ} (e : Fin N → E) (μ : Fin N → ℝ) :
    (spectralOp e μ).IsSymmetric := fun x y => by
  rw [spectralOp_apply, spectralOp_apply, sum_inner, inner_sum]
  exact Finset.sum_congr rfl fun k _ => by rw [real_inner_smul_left, real_inner_smul_right, real_inner_comm (e k) x]; ring

theorem inner_e_topProj {N : ℕ} {e : Fin N → E} (he : Orthonormal ℝ e) (r : ℕ) (x : E)
    (k : Fin N) :
    inner ℝ (e k) (topProj e r x) = if k.1 < r then inner ℝ (e k) x else 0 := by
  unfold topProj; rw [inner_sum, Finset.sum_eq_single k]
  · split_ifs
    · rw [real_inner_smul_right, real_inner_self_eq_norm_sq, he.1 k]; ring
    · exact inner_zero_right _
  · intro j _ hjk; split_ifs
    · rw [real_inner_smul_right, he.2 hjk.symm, mul_zero]
    · exact inner_zero_right _
  · intro h; exact absurd (Finset.mem_univ k) h

theorem inner_e_tailProj {N : ℕ} {e : Fin N → E} (he : Orthonormal ℝ e) (r : ℕ) (x : E)
    (k : Fin N) :
    inner ℝ (e k) (tailProj e r x) = if r ≤ k.1 then inner ℝ (e k) x else 0 := by
  unfold tailProj; rw [inner_sub_right, inner_e_topProj he r x k]
  by_cases hlt : k.1 < r
  · simp [hlt, not_le.mpr hlt]
  · simp [hlt, not_lt.mp hlt]

theorem inner_topProj_tailProj_zero {N : ℕ} {e : Fin N → E} (he : Orthonormal ℝ e) (r : ℕ)
    (x y : E) :
    inner ℝ (topProj e r x) (tailProj e r y) = 0 := by
  unfold topProj; rw [sum_inner]
  refine Finset.sum_eq_zero fun k _ => ?_
  split_ifs with hlt
  · rw [real_inner_smul_left, inner_e_tailProj he r y k]; simp [not_le.mpr hlt]
  · exact inner_zero_left _

theorem pythagorean_topProj_tailProj {N : ℕ} {e : Fin N → E} (he : Orthonormal ℝ e) (r : ℕ)
    (x : E) :
    ‖x‖ ^ 2 = ‖topProj e r x‖ ^ 2 + ‖tailProj e r x‖ ^ 2 := by
  conv_lhs => rw [show x = topProj e r x + tailProj e r x by unfold tailProj; abel]
  have horth := inner_topProj_tailProj_zero he r x x
  have horth' : inner ℝ (tailProj e r x) (topProj e r x) = 0 := by rw [real_inner_comm]; exact horth
  rw [← real_inner_self_eq_norm_sq, inner_add_left, inner_add_right, inner_add_right,
    horth, horth', add_zero, zero_add, real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq]

theorem tailProj_norm_le {N : ℕ} {e : Fin N → E} (he : Orthonormal ℝ e) (r : ℕ) (x : E) :
    ‖tailProj e r x‖ ≤ ‖x‖ := by
  have hsq : ‖tailProj e r x‖ ^ 2 ≤ ‖x‖ ^ 2 := by linarith [pythagorean_topProj_tailProj he r x, sq_nonneg ‖topProj e r x‖]
  nlinarith [norm_nonneg x, norm_nonneg (tailProj e r x), sq_nonneg (‖x‖ - ‖tailProj e r x‖)]

theorem tailProj_idempotent {N : ℕ} {e : Fin N → E} (he : Orthonormal ℝ e) (r : ℕ) (x : E) :
    tailProj e r (tailProj e r x) = tailProj e r x := by
  have htop0 : topProj e r (tailProj e r x) = 0 := by
    unfold topProj
    refine Finset.sum_eq_zero fun k _ => ?_
    split_ifs with hlt
    · rw [inner_e_tailProj he r x k]; simp [not_le.mpr hlt]
    · rfl
  change tailProj e r x - topProj e r (tailProj e r x) = tailProj e r x
  rw [htop0, sub_zero]

private theorem norm_sq_topProj {N : ℕ} {e : Fin N → E} (he : Orthonormal ℝ e) (r : ℕ) (x : E) :
    ‖topProj e r x‖ ^ 2 = ∑ k : Fin N, if k.1 < r then (inner ℝ (e k) x) ^ 2 else 0 := by
  rw [← real_inner_self_eq_norm_sq]
  change inner ℝ (∑ k : Fin N, if k.1 < r then inner ℝ (e k) x • e k else 0) (topProj e r x) = _
  rw [sum_inner]
  refine Finset.sum_congr rfl fun k _ => ?_
  split_ifs with hlt
  · rw [real_inner_smul_left, inner_e_topProj he r x k]; simp [hlt, sq]
  · exact inner_zero_left _

/-- **Monotone Non-Increasing Tail Norm in Truncation Rank `r` (`r₁ ≤ r₂ → ‖P_{>r₂} x‖² ≤ ‖P_{>r₁} x‖²`):**
Projecting out additional eigenmodes strictly cannot increase tail energy! -/
theorem tailProj_norm_sq_antitone {N : ℕ} {e : Fin N → E} (he : Orthonormal ℝ e)
    {r₁ r₂ : ℕ} (h12 : r₁ ≤ r₂) (x : E) :
    ‖tailProj e r₂ x‖ ^ 2 ≤ ‖tailProj e r₁ x‖ ^ 2 := by
  have htop_le : ‖topProj e r₁ x‖ ^ 2 ≤ ‖topProj e r₂ x‖ ^ 2 := by
    rw [norm_sq_topProj he r₁ x, norm_sq_topProj he r₂ x]
    refine Finset.sum_le_sum fun k _ => ?_
    split_ifs with h1 h2
    · exact le_rfl
    · exact absurd (lt_of_lt_of_le h1 h12) h2
    · exact sq_nonneg _
    · exact le_rfl
  linarith [pythagorean_topProj_tailProj he r₁ x, pythagorean_topProj_tailProj he r₂ x]

/-- Self-contained Bessel inequality on the tail modes `k ≥ r`:
`∑_{k ≥ r} ⟨e_k, x⟩² ≤ ‖P_{>r} x‖²`. -/
theorem tailProj_bessel_le_norm_sq {N : ℕ} {e : Fin N → E} (he : Orthonormal ℝ e) (r : ℕ)
    (x : E) :
    (∑ k : Fin N, if r ≤ k.1 then (inner ℝ (e k) x) ^ 2 else 0) ≤ ‖tailProj e r x‖ ^ 2 := by
  let v : E := ∑ k : Fin N, if r ≤ k.1 then inner ℝ (e k) x • e k else 0
  have hv_inner : inner ℝ (tailProj e r x) v = ∑ k : Fin N, if r ≤ k.1 then (inner ℝ (e k) x) ^ 2 else 0 := by
    dsimp only [v]; rw [inner_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    split_ifs with hge
    · rw [real_inner_smul_right, real_inner_comm (e k) (tailProj e r x), inner_e_tailProj he r x k]; simp [hge, sq]
    · exact inner_zero_right _
  have hv_sq : ‖v‖ ^ 2 = ∑ k : Fin N, if r ≤ k.1 then (inner ℝ (e k) x) ^ 2 else 0 := by
    rw [← real_inner_self_eq_norm_sq]; dsimp only [v]; rw [sum_inner]
    refine Finset.sum_congr rfl fun k _ => ?_
    split_ifs with hge
    · rw [real_inner_smul_left, inner_sum, Finset.sum_eq_single k]
      · simp only [hge, ↓reduceIte]; rw [real_inner_smul_right, real_inner_self_eq_norm_sq, he.1 k]; ring
      · intro j _ hjk; split_ifs
        · rw [real_inner_smul_right, he.2 hjk.symm, mul_zero]
        · exact inner_zero_right _
      · intro h; exact absurd (Finset.mem_univ k) h
    · exact inner_zero_left _
  have hnn : 0 ≤ ‖tailProj e r x - v‖ ^ 2 := sq_nonneg _
  rw [← real_inner_self_eq_norm_sq, inner_sub_left, inner_sub_right, inner_sub_right,
    real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq, real_inner_comm (tailProj e r x) v,
    hv_inner, hv_sq] at hnn
  linarith

/-- Exact annihilation of top-`r` modes under `spectralOp e μ (tailProj e r s)`. -/
theorem spectralOp_tailProj_eq {N : ℕ} {e : Fin N → E} (he : Orthonormal ℝ e) (μ : Fin N → ℝ)
    (r : ℕ) (s : E) :
    spectralOp e μ (tailProj e r s) =
      ∑ k : Fin N, if r ≤ k.1 then (μ k * inner ℝ (e k) s) • e k else 0 := by
  rw [spectralOp_apply]
  exact Finset.sum_congr rfl fun k _ => by rw [inner_e_tailProj he r s k]; split_ifs <;> simp

theorem spectralOp_tailProj_inner_eq {N : ℕ} {e : Fin N → E} (he : Orthonormal ℝ e)
    (μ : Fin N → ℝ) (r : ℕ) (x s : E) :
    inner ℝ x (spectralOp e μ (tailProj e r s)) =
      ∑ k : Fin N, if r ≤ k.1 then μ k * inner ℝ (e k) x * inner ℝ (e k) s else 0 := by
  rw [spectralOp_tailProj_eq he μ r s, inner_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  split_ifs
  · rw [real_inner_smul_right, real_inner_comm x (e k)]; ring
  · exact inner_zero_right _

theorem spectralOp_tailProj_quad_eq {N : ℕ} {e : Fin N → E} (he : Orthonormal ℝ e)
    (μ : Fin N → ℝ) (r : ℕ) (s : E) :
    inner ℝ (tailProj e r s) (spectralOp e μ (tailProj e r s)) =
      ∑ k : Fin N, if r ≤ k.1 then μ k * (inner ℝ (e k) s) ^ 2 else 0 := by
  rw [spectralOp_tailProj_inner_eq he μ r (tailProj e r s) s]
  refine Finset.sum_congr rfl fun k _ => ?_
  split_ifs with hge
  · rw [inner_e_tailProj he r s k]; simp [hge, sq]; ring
  · rfl

/-- Cross-term tail spectral bound: `|⟨x, H (P_{>r} s)⟩| ≤ σ ‖P_{>r} x‖ ‖P_{>r} s‖`. -/
theorem spectralOp_tail_inner_bound {N : ℕ} {e : Fin N → E} (he : Orthonormal ℝ e)
    (μ : Fin N → ℝ) (r : ℕ) {σ : ℝ} (hσ : 0 ≤ σ)
    (htail : ∀ k : Fin N, r ≤ k.1 → |μ k| ≤ σ) (x s : E) :
    |inner ℝ x (spectralOp e μ (tailProj e r s))| ≤
      σ * ‖tailProj e r x‖ * ‖tailProj e r s‖ := by
  let ax : Fin N → ℝ := fun k => if r ≤ k.1 then |inner ℝ (e k) x| else 0
  let bs : Fin N → ℝ := fun k => if r ≤ k.1 then |inner ℝ (e k) s| else 0
  have h1 : |inner ℝ x (spectralOp e μ (tailProj e r s))| ≤ σ * ∑ k : Fin N, ax k * bs k := by
    rw [spectralOp_tailProj_inner_eq he μ r x s, Finset.mul_sum]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun k _ => ?_)
    dsimp only [ax, bs]
    split_ifs with hge
    · rw [abs_mul, abs_mul, ← mul_assoc]
      exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (htail k hge) (abs_nonneg _)) (abs_nonneg _)
    · simp
  have hsq_le : ∀ z : E, (∑ k : Fin N, (if r ≤ k.1 then |inner ℝ (e k) z| else 0) ^ 2) ≤ ‖tailProj e r z‖ ^ 2 := fun z => by
    rw [show (∑ k : Fin N, (if r ≤ k.1 then |inner ℝ (e k) z| else 0) ^ 2) =
      ∑ k : Fin N, if r ≤ k.1 then (inner ℝ (e k) z) ^ 2 else 0 from
        Finset.sum_congr rfl fun k _ => by split_ifs <;> simp [sq_abs]]
    exact tailProj_bessel_le_norm_sq he r z
  have hcs_sq : (∑ k : Fin N, ax k * bs k) ^ 2 ≤ (‖tailProj e r x‖ * ‖tailProj e r s‖) ^ 2 := by
    rw [mul_pow]
    exact (Finset.sum_mul_sq_le_sq_mul_sq Finset.univ ax bs).trans
      (mul_le_mul (hsq_le x) (hsq_le s) (Finset.sum_nonneg fun _ _ => sq_nonneg _) (sq_nonneg _))
  have hsum_nn : 0 ≤ ∑ k : Fin N, ax k * bs k :=
    Finset.sum_nonneg fun k _ => by dsimp only [ax, bs]; split_ifs <;> positivity
  have hcs_le : ∑ k : Fin N, ax k * bs k ≤ ‖tailProj e r x‖ * ‖tailProj e r s‖ := by
    nlinarith [mul_nonneg (norm_nonneg (tailProj e r x)) (norm_nonneg (tailProj e r s)),
      sq_nonneg (‖tailProj e r x‖ * ‖tailProj e r s‖ - ∑ k : Fin N, ax k * bs k)]
  linarith [mul_le_mul_of_nonneg_left hcs_le hσ]

/-- Self-term tail spectral bound: `|⟨P_{>r} s, H (P_{>r} s)⟩| ≤ σ ‖P_{>r} s‖²`. -/
theorem spectralOp_tail_quad_bound {N : ℕ} {e : Fin N → E} (he : Orthonormal ℝ e)
    (μ : Fin N → ℝ) (r : ℕ) {σ : ℝ} (hσ : 0 ≤ σ)
    (htail : ∀ k : Fin N, r ≤ k.1 → |μ k| ≤ σ) (s : E) :
    |inner ℝ (tailProj e r s) (spectralOp e μ (tailProj e r s))| ≤
      σ * ‖tailProj e r s‖ ^ 2 := by
  rw [spectralOp_tailProj_quad_eq he μ r s]
  calc |∑ k : Fin N, if r ≤ k.1 then μ k * (inner ℝ (e k) s) ^ 2 else 0|
      ≤ ∑ k : Fin N, |if r ≤ k.1 then μ k * (inner ℝ (e k) s) ^ 2 else 0| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ k : Fin N, if r ≤ k.1 then σ * (inner ℝ (e k) s) ^ 2 else 0 := Finset.sum_le_sum fun k _ => by
        split_ifs with hge
        · rw [abs_mul, abs_of_nonneg (sq_nonneg (inner ℝ (e k) s))]
          exact mul_le_mul_of_nonneg_right (htail k hge) (sq_nonneg _)
        · simp
    _ = σ * ∑ k : Fin N, if r ≤ k.1 then (inner ℝ (e k) s) ^ 2 else 0 := by
        rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by split_ifs <;> ring
    _ ≤ σ * ‖tailProj e r s‖ ^ 2 := mul_le_mul_of_nonneg_left (tailProj_bessel_le_norm_sq he r s) hσ

private theorem combine_quadratic_residual {c₁ c₂ b₁ b₂ α : ℝ}
    (h1 : |c₁| ≤ b₁) (h2 : |c₂| ≤ b₂) :
    |2 * α * c₁ + α ^ 2 * c₂| ≤ 2 * |α| * b₁ + α ^ 2 * b₂ := by
  have ht1 : |2 * α * c₁| ≤ 2 * |α| * b₁ := by
    rw [abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    linarith [mul_le_mul_of_nonneg_left h1 (mul_nonneg (by norm_num : (0 : ℝ) ≤ 2) (abs_nonneg α))]
  have ht2 : |α ^ 2 * c₂| ≤ α ^ 2 * b₂ := by
    rw [abs_mul, abs_of_nonneg (sq_nonneg α)]; exact mul_le_mul_of_nonneg_left h2 (sq_nonneg α)
  exact (abs_add_le _ _).trans (add_le_add ht1 ht2)

/-- **Truncated Top-`r` Pearce Spectral-Projection Residual Law (Master Bound):**
Projecting out the top-`r` orthonormal eigenmodes of a symmetric Pearce operator `H = spectralOp e μ`
whose remaining eigenvalues satisfy `|μ_k| ≤ σ` (`k ≥ r`) bounds the steered quadratic collateral
by exact residual law:
`|⟨x + α P_{>r} s, H (x + α P_{>r} s)⟩ - ⟨x, H x⟩| ≤ 2 |α| σ ‖P_{>r} x‖ ‖P_{>r} s‖ + α² σ ‖P_{>r} s‖²`! -/
theorem truncated_pearce_collateral_residual_bound {N : ℕ} {e : Fin N → E} (he : Orthonormal ℝ e)
    (μ : Fin N → ℝ) (r : ℕ) {σ : ℝ} (hσ : 0 ≤ σ)
    (htail : ∀ k : Fin N, r ≤ k.1 → |μ k| ≤ σ) (x s : E) (α : ℝ) :
    |inner ℝ (x + α • tailProj e r s) (spectralOp e μ (x + α • tailProj e r s)) -
        inner ℝ x (spectralOp e μ x)| ≤
      2 * |α| * σ * ‖tailProj e r x‖ * ‖tailProj e r s‖ +
        α ^ 2 * σ * ‖tailProj e r s‖ ^ 2 := by
  rw [symOp_quadratic_shift_exact (spectralOp_isSymmetric e μ) x (tailProj e r s) α]
  have h := combine_quadratic_residual (α := α)
    (spectralOp_tail_inner_bound he μ r hσ htail x s) (spectralOp_tail_quad_bound he μ r hσ htail s)
  linarith

/-- **Monotone Collateral Ceiling Reduction as Truncation Rank `r` Increases:**
If `r₁ ≤ r₂` and `0 ≤ σ₂ ≤ σ₁`, then BOTH the cross-term and self-term spectral ceilings shrink
monotonically as more top eigenmodes are projected out! -/
theorem truncated_pearce_monotone_ceiling_reduction {N : ℕ} {e : Fin N → E} (he : Orthonormal ℝ e)
    {r₁ r₂ : ℕ} (h12 : r₁ ≤ r₂) {σ₁ σ₂ : ℝ} (hσ₂ : 0 ≤ σ₂) (hσ : σ₂ ≤ σ₁) (x s : E) (α : ℝ) :
    2 * |α| * σ₂ * ‖tailProj e r₂ x‖ * ‖tailProj e r₂ s‖ +
        α ^ 2 * σ₂ * ‖tailProj e r₂ s‖ ^ 2 ≤
      2 * |α| * σ₁ * ‖tailProj e r₁ x‖ * ‖tailProj e r₁ s‖ +
        α ^ 2 * σ₁ * ‖tailProj e r₁ s‖ ^ 2 := by
  have hx_le : ‖tailProj e r₂ x‖ ≤ ‖tailProj e r₁ x‖ := by
    nlinarith [tailProj_norm_sq_antitone he h12 x, norm_nonneg (tailProj e r₁ x),
      norm_nonneg (tailProj e r₂ x), sq_nonneg (‖tailProj e r₁ x‖ - ‖tailProj e r₂ x‖)]
  have hs_sq := tailProj_norm_sq_antitone he h12 s
  have hs_le : ‖tailProj e r₂ s‖ ≤ ‖tailProj e r₁ s‖ := by
    nlinarith [norm_nonneg (tailProj e r₁ s), norm_nonneg (tailProj e r₂ s),
      sq_nonneg (‖tailProj e r₁ s‖ - ‖tailProj e r₂ s‖)]
  have h1 := mul_le_mul_of_nonneg_left
    (mul_le_mul hσ (mul_le_mul hx_le hs_le (norm_nonneg _) (norm_nonneg _))
      (mul_nonneg (norm_nonneg _) (norm_nonneg _)) (le_trans hσ₂ hσ)) (show 0 ≤ 2 * |α| by positivity)
  have h2 := mul_le_mul_of_nonneg_left (mul_le_mul hσ hs_sq (sq_nonneg _) (le_trans hσ₂ hσ)) (sq_nonneg α)
  linarith

/-- **Exact Zero Collateral at Full Rank (`r = N`):**
Projecting out all `N` spectral modes completely annihilates quadratic collateral for every `(x, s, α)`. -/
theorem truncated_pearce_full_rank_zero {N : ℕ} {e : Fin N → E} (he : Orthonormal ℝ e)
    (μ : Fin N → ℝ) (x s : E) (α : ℝ) :
    inner ℝ (x + α • tailProj e N s) (spectralOp e μ (x + α • tailProj e N s)) =
      inner ℝ x (spectralOp e μ x) := by
  have hker : spectralOp e μ (tailProj e N s) = 0 := by
    rw [spectralOp_tailProj_eq he μ N s]
    exact Finset.sum_eq_zero fun k _ => by simp [not_le.mpr k.2]
  exact symOp_ker_zero_collateral (spectralOp_isSymmetric e μ) hker x α

/-- **Abstract Commuting Orthogonal-Projector Residual Law:**
For ANY symmetric operator `H` and ANY symmetric idempotent projector `P` commuting with `H`
(`H (P v) = P (H (P v))`) with tail operator bound `‖H (P v)‖ ≤ σ * ‖P v‖`, steering by `P s`
satisfies the exact same residual ceiling `2 |α| σ ‖P x‖ ‖P s‖ + α² σ ‖P s‖²`. -/
theorem abstract_tail_projection_collateral_bound {H P : E →ₗ[ℝ] E}
    (hH : H.IsSymmetric) (hP_sym : P.IsSymmetric)
    (hP_comm : ∀ v : E, H (P v) = P (H (P v)))
    {σ : ℝ} (hbound : ∀ v : E, ‖H (P v)‖ ≤ σ * ‖P v‖) (x s : E) (α : ℝ) :
    |inner ℝ (x + α • P s) (H (x + α • P s)) - inner ℝ x (H x)| ≤
      2 * |α| * σ * ‖P x‖ * ‖P s‖ + α ^ 2 * σ * ‖P s‖ ^ 2 := by
  rw [symOp_quadratic_shift_exact hH x (P s) α]
  have h1 : |inner ℝ x (H (P s))| ≤ σ * ‖P x‖ * ‖P s‖ := by
    rw [hP_comm s, ← hP_sym x (H (P s))]
    calc |inner ℝ (P x) (H (P s))| ≤ ‖P x‖ * ‖H (P s)‖ := abs_real_inner_le_norm _ _
      _ ≤ ‖P x‖ * (σ * ‖P s‖) := mul_le_mul_of_nonneg_left (hbound s) (norm_nonneg _)
      _ = σ * ‖P x‖ * ‖P s‖ := by ring
  have h2 : |inner ℝ (P s) (H (P s))| ≤ σ * ‖P s‖ ^ 2 := calc
    |inner ℝ (P s) (H (P s))| ≤ ‖P s‖ * ‖H (P s)‖ := abs_real_inner_le_norm _ _
    _ ≤ ‖P s‖ * (σ * ‖P s‖) := mul_le_mul_of_nonneg_left (hbound s) (norm_nonneg _)
    _ = σ * ‖P s‖ ^ 2 := by ring
  linarith [combine_quadratic_residual (α := α) h1 h2]

end TruncatedSpectralResidual

end
end AtlasWhitebox.Editing.SecondOrderPearceNullspaceControl
