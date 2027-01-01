import Mathlib
import AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge
import AtlasWhitebox.Emergence.AutoregressiveResponseRDT

/-!
# End-to-End Micro-to-Macro Stability: Exact Sharp Softmax-to-TV Lipschitz Lemma

Finite-vocabulary `ℓ∞` norm/distance (`linfNorm`, `linfDist`), vector oscillation (`vecOsc`),
elementary `tanh t ≤ t`, Scheffé's positive-part TV identity, the calculus-free exact nonlinear
bound `tvDist (softmax β z₁) (softmax β z₂) ≤ tanh (β * vecOsc (z₂ - z₁) / 4)`, the sharp linear
Lipschitz bound `(β / 2) * linfDist z₁ z₂`, and its exact sharpness witness on `Fin 2`.
-/

namespace AtlasWhitebox.Emergence.EndToEndMicroToMacroStability

set_option autoImplicit false

open scoped BigOperators
open Finset
open AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge
open VerificationKernel.Foundations.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.Emergence.AutoregressiveResponseRDT

noncomputable section

section SoftmaxTVLipschitz

variable {V : Type*} [Fintype V] [Nonempty V]

/-- Finite-vocabulary `ℓ∞` norm `‖z‖_∞ = max_{v ∈ V} |z v|`. -/
def linfNorm (z : V → ℝ) : ℝ :=
  (Finset.univ : Finset V).sup' Finset.univ_nonempty (fun v => |z v|)

/-- Finite-vocabulary `ℓ∞` distance `‖z₁ - z₂‖_∞ = max_{v ∈ V} |z₁ v - z₂ v|`. -/
def linfDist (z₁ z₂ : V → ℝ) : ℝ :=
  linfNorm (fun v => z₁ v - z₂ v)

/-- Vector oscillation (span) `osc(z) = max_v z v - min_v z v`. -/
def vecOsc (z : V → ℝ) : ℝ :=
  (Finset.univ : Finset V).sup' Finset.univ_nonempty z -
    (Finset.univ : Finset V).inf' Finset.univ_nonempty z

theorem linfNorm_nonneg (z : V → ℝ) : 0 ≤ linfNorm z := by
  obtain ⟨v₀⟩ := ‹Nonempty V›
  exact le_trans (abs_nonneg (z v₀))
    (Finset.le_sup' (fun v : V => |z v|) (Finset.mem_univ v₀))

theorem le_linfNorm (z : V → ℝ) (v : V) : |z v| ≤ linfNorm z :=
  Finset.le_sup' (fun w : V => |z w|) (Finset.mem_univ v)

theorem linfNorm_le_of_forall {z : V → ℝ} {M : ℝ} (h : ∀ v : V, |z v| ≤ M) :
    linfNorm z ≤ M :=
  Finset.sup'_le _ _ fun v _ => h v

theorem linfDist_nonneg (z₁ z₂ : V → ℝ) : 0 ≤ linfDist z₁ z₂ :=
  linfNorm_nonneg _

theorem linfDist_self (z : V → ℝ) : linfDist z z = 0 :=
  le_antisymm (linfNorm_le_of_forall fun _ => by simp) (linfDist_nonneg z z)

theorem linfDist_symm (z₁ z₂ : V → ℝ) : linfDist z₁ z₂ = linfDist z₂ z₁ :=
  Finset.sup'_congr Finset.univ_nonempty rfl fun _ _ => abs_sub_comm _ _

theorem vecOsc_nonneg (z : V → ℝ) : 0 ≤ vecOsc z := by
  unfold vecOsc
  obtain ⟨v₀⟩ := ‹Nonempty V›
  linarith [Finset.inf'_le z (Finset.mem_univ v₀), Finset.le_sup' z (Finset.mem_univ v₀)]

theorem vecOsc_le_two_mul_linfNorm (z : V → ℝ) : vecOsc z ≤ 2 * linfNorm z := by
  unfold vecOsc
  obtain ⟨vMax, _, hMax⟩ := Finset.exists_mem_eq_sup' (Finset.univ_nonempty : (Finset.univ : Finset V).Nonempty) z
  obtain ⟨vMin, _, hMin⟩ := Finset.exists_mem_eq_inf' (Finset.univ_nonempty : (Finset.univ : Finset V).Nonempty) z
  rw [hMax, hMin]
  linarith [(abs_le.mp (le_linfNorm z vMax)).2, (abs_le.mp (le_linfNorm z vMin)).1]

/-- Elementary hyperbolic tangent linear bound: `Real.tanh t ≤ t` for every `t ≥ 0`. -/
theorem tanh_le_self_of_nonneg {t : ℝ} (ht : 0 ≤ t) : Real.tanh t ≤ t := by
  let f : ℝ → ℝ := fun u => u * (Real.exp u + Real.exp (-u)) - (Real.exp u - Real.exp (-u))
  have hf_deriv : ∀ u : ℝ, HasDerivAt f (u * (Real.exp u - Real.exp (-u))) u := fun u => by
    have h2 : HasDerivAt (fun x : ℝ => Real.exp (-x)) (Real.exp (-u) * (-1)) u :=
      (Real.hasDerivAt_exp (-u)).comp u (hasDerivAt_neg u)
    have hsub : HasDerivAt f
        ((1 * (Real.exp u + Real.exp (-u)) + u * (Real.exp u + Real.exp (-u) * (-1))) -
          (Real.exp u - Real.exp (-u) * (-1))) u :=
      ((hasDerivAt_id u).mul ((Real.hasDerivAt_exp u).add h2)).sub
        ((Real.hasDerivAt_exp u).sub h2)
    have heq : (1 * (Real.exp u + Real.exp (-u)) + u * (Real.exp u + Real.exp (-u) * (-1))) -
        (Real.exp u - Real.exp (-u) * (-1)) = u * (Real.exp u - Real.exp (-u)) := by ring
    rwa [heq] at hsub
  have hf_diff : Differentiable ℝ f := fun u => (hf_deriv u).differentiableAt
  have hf_mono : MonotoneOn f (Set.Ici (0 : ℝ)) :=
    monotoneOn_of_deriv_nonneg (convex_Ici 0) hf_diff.continuous.continuousOn
      hf_diff.differentiableOn fun u hu => by
        rw [interior_Ici, Set.mem_Ioi] at hu
        rw [(hf_deriv u).deriv]
        exact mul_nonneg (le_of_lt hu) (sub_nonneg.mpr (Real.exp_le_exp.mpr (by linarith)))
  have hft : 0 ≤ f t := by simpa [f] using hf_mono Set.self_mem_Ici ht ht
  have hden_pos : 0 < Real.exp t + Real.exp (-t) := add_pos (Real.exp_pos t) (Real.exp_pos (-t))
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq,
    div_div_div_cancel_right₀ (by norm_num : (2 : ℝ) ≠ 0), div_le_iff₀ hden_pos]
  dsimp only [f] at hft; linarith

omit [Nonempty V] in
/-- Standard Scheffé positive-part identity for total variation distance on finite probability
distributions: `tvDist p q = ∑_{v : p v ≤ q v} (q v - p v)`. -/
theorem tvDist_eq_sum_pos_part [DecidableEq V] {p q : V → ℝ} (hp : IsProbDist p) (hq : IsProbDist q)
    [DecidablePred (fun v : V => p v ≤ q v)] :
    tvDist p q = ∑ v ∈ Finset.univ.filter (fun v : V => p v ≤ q v), (q v - p v) := by
  let S : Finset V := Finset.univ.filter (fun v : V => p v ≤ q v)
  have hsplit_diff : (∑ v ∈ S, (q v - p v)) + (∑ v ∈ Sᶜ, (q v - p v)) = 0 := by
    rw [Finset.sum_add_sum_compl, Finset.sum_sub_distrib, hq.2, hp.2, sub_self]
  have hS : ∑ v ∈ S, |p v - q v| = ∑ v ∈ S, (q v - p v) :=
    Finset.sum_congr rfl fun v hv => by
      rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.mpr (Finset.mem_filter.mp hv).2)]
  have hSc : ∑ v ∈ Sᶜ, |p v - q v| = -(∑ v ∈ Sᶜ, (q v - p v)) := by
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun v hv => ?_
    rw [abs_of_nonneg (sub_nonneg.mpr (not_le.mp (by simpa [S] using hv)).le)]; ring
  unfold tvDist
  rw [(Finset.sum_add_sum_compl S (fun v => |p v - q v|)).symm, hS, hSc]
  linarith

/-- Every inverse-temperature `softmax β z` is a valid probability distribution (`IsProbDist`). -/
theorem softmax_isProbDist (β : ℝ) (z : V → ℝ) : IsProbDist (softmax β z) :=
  ⟨fun v => (softmax_pos β z v).le, softmax_sum_one β z⟩

/-- **Exact Sharp Nonlinear Softmax-to-TV Oscillation Bound (`TV ≤ tanh (β * osc(z₂ - z₁) / 4)`):**
For ANY finite vocabulary `V`, ANY `β ≥ 0`, and ANY logit vectors `z₁, z₂ : V → ℝ`:
`tvDist (softmax β z₁) (softmax β z₂) ≤ Real.tanh (β * vecOsc (fun v => z₂ v - z₁ v) / 4)`!
Proved elementarily from the exact nonnegative factorization `(A e^t - (1 - A) e^{-t})² ≥ 0`. -/
theorem softmax_tvDist_le_tanh_osc {β : ℝ} (hβ : 0 ≤ β) (z₁ z₂ : V → ℝ) :
    tvDist (softmax β z₁) (softmax β z₂) ≤
      Real.tanh (β * vecOsc (fun v => z₂ v - z₁ v) / 4) := by
  classical
  let p : V → ℝ := softmax β z₁
  let q : V → ℝ := softmax β z₂
  let Δ : V → ℝ := fun v => z₂ v - z₁ v
  let M : ℝ := (Finset.univ : Finset V).sup' Finset.univ_nonempty Δ
  let m : ℝ := (Finset.univ : Finset V).inf' Finset.univ_nonempty Δ
  let ω : ℝ := M - m
  let c : ℝ := (M + m) / 2
  let Δ' : V → ℝ := fun v => Δ v - c
  let t : ℝ := β * ω / 4
  have hω_nn : 0 ≤ ω := vecOsc_nonneg Δ
  have ht_nn : 0 ≤ t := by positivity
  have hΔ'_bounds : ∀ v : V, -(ω / 2) ≤ Δ' v ∧ Δ' v ≤ ω / 2 := fun v =>
    ⟨by dsimp only [Δ', ω, c]; linarith [Finset.inf'_le Δ (Finset.mem_univ v)],
     by dsimp only [Δ', ω, c]; linarith [Finset.le_sup' Δ (Finset.mem_univ v)]⟩
  have hq_tilt : ∀ v : V,
      q v = (p v * Real.exp (β * Δ' v)) / (∑ j : V, p j * Real.exp (β * Δ' j)) := fun v => by
    have hterm : ∀ j : V, p j * Real.exp (β * Δ' j) =
        (Real.exp (-(β * c)) / (∑ k : V, Real.exp (β * z₁ k))) * Real.exp (β * z₂ j) := fun j => by
      dsimp only [p, softmax, Δ', Δ]
      have hexp : Real.exp (β * z₁ j) * Real.exp (β * (z₂ j - z₁ j - c)) =
          Real.exp (-(β * c)) * Real.exp (β * z₂ j) := by
        rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
      rw [div_mul_eq_mul_div, hexp, div_mul_eq_mul_div]
    simp_rw [hterm]
    rw [← Finset.mul_sum,
      mul_div_mul_left _ _ (div_pos (Real.exp_pos _) (softmax_denom_pos β z₁)).ne']
    rfl
  let S : Finset V := Finset.univ.filter (fun v : V => p v ≤ q v)
  let A : ℝ := ∑ v ∈ S, p v
  let U : ℝ := ∑ v ∈ S, p v * Real.exp (β * Δ' v)
  let W : ℝ := ∑ v ∈ Sᶜ, p v * Real.exp (β * Δ' v)
  have hA_nn : 0 ≤ A := Finset.sum_nonneg fun v _ => (softmax_pos β z₁ v).le
  have hAc_eq : ∑ v ∈ Sᶜ, p v = 1 - A := by
    linarith [Finset.sum_add_sum_compl S p, softmax_sum_one β z₁]
  have h1A_nn : 0 ≤ 1 - A := by
    rw [← hAc_eq]; exact Finset.sum_nonneg fun v _ => (softmax_pos β z₁ v).le
  have hUW_eq : U + W = ∑ j : V, p j * Real.exp (β * Δ' j) := Finset.sum_add_sum_compl S _
  have hUW_pos : 0 < U + W := by
    rw [hUW_eq]
    exact Finset.sum_pos (fun v _ => mul_pos (softmax_pos β z₁ v) (Real.exp_pos _)) Finset.univ_nonempty
  have hU_le : U ≤ A * Real.exp (2 * t) := by
    dsimp only [U, A]; rw [Finset.sum_mul]
    exact Finset.sum_le_sum fun v _ => mul_le_mul_of_nonneg_left
      (Real.exp_le_exp.mpr (by dsimp only [t]; nlinarith [(hΔ'_bounds v).2])) (softmax_pos β z₁ v).le
  have hW_ge : (1 - A) * Real.exp (-(2 * t)) ≤ W := by
    dsimp only [W]; rw [← hAc_eq, Finset.sum_mul]
    exact Finset.sum_le_sum fun v _ => mul_le_mul_of_nonneg_left
      (Real.exp_le_exp.mpr (by dsimp only [t]; nlinarith [(hΔ'_bounds v).1])) (softmax_pos β z₁ v).le
  have htv_eq : tvDist p q = U / (U + W) - A := by
    have hqS : ∑ v ∈ S, q v = U / (U + W) := by
      rw [Finset.sum_congr rfl fun v _ => by rw [hq_tilt v, ← hUW_eq], ← Finset.sum_div]
    rw [tvDist_eq_sum_pos_part (softmax_isProbDist β z₁) (softmax_isProbDist β z₂),
      Finset.sum_sub_distrib, hqS]
  have hD_pos : 0 < A * Real.exp (2 * t) + (1 - A) * Real.exp (-(2 * t)) := by
    have he1 := Real.exp_pos (2 * t); have he2 := Real.exp_pos (-(2 * t))
    by_cases hA0 : A = 0
    · rw [hA0]; linarith
    · have hA_pos : 0 < A := lt_of_le_of_ne hA_nn (Ne.symm hA0); nlinarith
  have hstep1 : U / (U + W) ≤
      (A * Real.exp (2 * t)) / (A * Real.exp (2 * t) + (1 - A) * Real.exp (-(2 * t))) := by
    rw [div_le_div_iff₀ hUW_pos hD_pos]
    have hcross := mul_le_mul hU_le hW_ge (mul_nonneg h1A_nn (Real.exp_pos _).le)
      (mul_nonneg hA_nn (Real.exp_pos _).le)
    linarith
  have hstep2 :
      (A * Real.exp (2 * t)) / (A * Real.exp (2 * t) + (1 - A) * Real.exp (-(2 * t))) - A ≤
        Real.tanh t := by
    rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq,
      div_div_div_cancel_right₀ (by norm_num : (2 : ℝ) ≠ 0)]
    have hcosh_pos : 0 < Real.exp t + Real.exp (-t) := add_pos (Real.exp_pos t) (Real.exp_pos (-t))
    have hsub : (A * Real.exp (2 * t)) / (A * Real.exp (2 * t) + (1 - A) * Real.exp (-(2 * t))) - A =
        (A * (1 - A) * (Real.exp (2 * t) - Real.exp (-(2 * t)))) /
          (A * Real.exp (2 * t) + (1 - A) * Real.exp (-(2 * t))) := by
      field_simp [hD_pos.ne']; ring
    rw [hsub, div_le_div_iff₀ hD_pos hcosh_pos]
    have he2 : Real.exp (2 * t) = Real.exp t * Real.exp t := by rw [← Real.exp_add]; congr 1; ring
    have hem2 : Real.exp (-(2 * t)) = Real.exp (-t) * Real.exp (-t) := by
      rw [← Real.exp_add]; congr 1; ring
    have hident :
        (Real.exp t - Real.exp (-t)) * (A * Real.exp (2 * t) + (1 - A) * Real.exp (-(2 * t))) -
          A * (1 - A) * (Real.exp (2 * t) - Real.exp (-(2 * t))) * (Real.exp t + Real.exp (-t)) =
        (Real.exp t - Real.exp (-t)) * (A * Real.exp t - (1 - A) * Real.exp (-t)) ^ 2 := by
      rw [he2, hem2]; ring
    have hnn := mul_nonneg (sub_nonneg.mpr (Real.exp_le_exp.mpr (by linarith : -t ≤ t)))
      (sq_nonneg (A * Real.exp t - (1 - A) * Real.exp (-t)))
    linarith
  rw [htv_eq]
  exact le_trans (sub_le_sub_right hstep1 A) hstep2

/-- **Sharp Linear Oscillation Softmax-to-TV Bound (`TV ≤ (β / 4) * osc(z₂ - z₁)`).** -/
theorem softmax_tvDist_le_quarter_beta_osc {β : ℝ} (hβ : 0 ≤ β) (z₁ z₂ : V → ℝ) :
    tvDist (softmax β z₁) (softmax β z₂) ≤
      (β / 4) * vecOsc (fun v => z₂ v - z₁ v) := by
  have h1 := softmax_tvDist_le_tanh_osc hβ z₁ z₂
  have h2 := tanh_le_self_of_nonneg (show 0 ≤ β * vecOsc (fun v => z₂ v - z₁ v) / 4 from
    div_nonneg (mul_nonneg hβ (vecOsc_nonneg _)) (by norm_num))
  linarith

/-- **Exact Sharp Softmax-to-TV Lipschitz Lemma (`TV(softmax β z₁, softmax β z₂) ≤ (β / 2) ‖z₁ - z₂‖_∞`):**
For ANY finite vocabulary `V`, ANY `β ≥ 0`, and ANY logit vectors `z₁, z₂ : V → ℝ`, the
total variation distance between Softmax distributions is bounded by `(β / 2) * linfDist z₁ z₂`! -/
theorem softmax_tvDist_le_half_beta_linf {β : ℝ} (hβ : 0 ≤ β) (z₁ z₂ : V → ℝ) :
    tvDist (softmax β z₁) (softmax β z₂) ≤ (β / 2) * linfDist z₁ z₂ := by
  have h1 := softmax_tvDist_le_quarter_beta_osc hβ z₁ z₂
  have hosc : vecOsc (fun v => z₂ v - z₁ v) ≤ 2 * linfDist z₁ z₂ := by
    have h := vecOsc_le_two_mul_linfNorm (fun v => z₂ v - z₁ v)
    rwa [show linfNorm (fun v => z₂ v - z₁ v) = linfDist z₁ z₂ from linfDist_symm z₂ z₁] at h
  have hmul := mul_le_mul_of_nonneg_left hosc (by linarith : 0 ≤ β / 4)
  linarith

/-- **Exact Sharpness Witness for Softmax-to-TV (`TV = tanh(β δ / 2)` at `‖z₁ - z₂‖_∞ = δ`):**
On `Fin 2`, `z₁ = ![-δ/2, δ/2]` and `z₂ = ![δ/2, -δ/2]` (`δ ≥ 0`) have `linfDist z₁ z₂ = δ` and
attain `tvDist (softmax β z₁) (softmax β z₂) = Real.tanh (β * δ / 2)` identically — certifying
that BOTH the nonlinear `tanh(β osc / 4)` bound AND the infinitesimal Lipschitz constant `β / 2`
are **exact and unimprovable**! -/
theorem softmax_tvDist_tanh_sharp_witness {β δ : ℝ} (hβ : 0 ≤ β) (hδ : 0 ≤ δ) :
    let z₁ : Fin 2 → ℝ := ![-(δ / 2), δ / 2]
    let z₂ : Fin 2 → ℝ := ![δ / 2, -(δ / 2)]
    linfDist z₁ z₂ = δ ∧
      tvDist (softmax β z₁) (softmax β z₂) = Real.tanh (β * δ / 2) := by
  intro z₁ z₂
  have hlinf : linfDist z₁ z₂ = δ := by
    refine le_antisymm (linfNorm_le_of_forall fun i => ?_) ?_
    · fin_cases i
      · change |z₁ 0 - z₂ 0| ≤ δ
        simp only [z₁, z₂, Matrix.cons_val_zero]
        rw [show -(δ / 2) - δ / 2 = -δ by ring, abs_neg, abs_of_nonneg hδ]
      · change |z₁ 1 - z₂ 1| ≤ δ
        simp only [z₁, z₂, Matrix.cons_val_one, Matrix.cons_val_zero]
        rw [show δ / 2 - -(δ / 2) = δ by ring, abs_of_nonneg hδ]
    · have h0 := le_linfNorm (fun v => z₁ v - z₂ v) 0
      simp only [z₁, z₂, Matrix.cons_val_zero] at h0
      rwa [show -(δ / 2) - δ / 2 = -δ by ring, abs_neg, abs_of_nonneg hδ] at h0
  have htv : tvDist (softmax β z₁) (softmax β z₂) = Real.tanh (β * δ / 2) := by
    unfold tvDist softmax
    rw [Fin.sum_univ_two, Fin.sum_univ_two, Fin.sum_univ_two]
    simp only [z₁, z₂, Matrix.cons_val_zero, Matrix.cons_val_one]
    rw [show β * -(δ / 2) = -(β * δ / 2) by ring, show β * (δ / 2) = β * δ / 2 by ring]
    set t := β * δ / 2
    have ht_nn : 0 ≤ t := by positivity
    have hden_pos : 0 < Real.exp t + Real.exp (-t) := add_pos (Real.exp_pos t) (Real.exp_pos (-t))
    have hge : Real.exp (-t) ≤ Real.exp t := Real.exp_le_exp.mpr (by linarith)
    rw [add_comm (Real.exp (-t)) (Real.exp t),
      show Real.exp (-t) / (Real.exp t + Real.exp (-t)) - Real.exp t / (Real.exp t + Real.exp (-t)) =
        -((Real.exp t - Real.exp (-t)) / (Real.exp t + Real.exp (-t))) by field_simp [hden_pos.ne']; ring,
      show Real.exp t / (Real.exp t + Real.exp (-t)) - Real.exp (-t) / (Real.exp t + Real.exp (-t)) =
        (Real.exp t - Real.exp (-t)) / (Real.exp t + Real.exp (-t)) by field_simp [hden_pos.ne'],
      abs_neg, abs_of_nonneg (div_nonneg (sub_nonneg.mpr hge) hden_pos.le),
      Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq,
      div_div_div_cancel_right₀ (by norm_num : (2 : ℝ) ≠ 0)]
    ring
  exact ⟨hlinf, htv⟩

end SoftmaxTVLipschitz

end
end AtlasWhitebox.Emergence.EndToEndMicroToMacroStability
