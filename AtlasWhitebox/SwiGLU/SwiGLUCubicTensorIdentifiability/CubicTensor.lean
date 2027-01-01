import Mathlib
import AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
import AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness
import AtlasWhitebox.SwiGLU.PreNormBlockExactComposition

/-!
# SwiGLU Degree-3 Odd-Part Cubic Tensor and Single-Neuron `w_g ↔ w_u` Swap Breaking

Defines the asymmetric degree-3 cubic form of a bias-free SwiGLU MLP,
`swigluCubicForm s w u d v x = (1/4) ∑_{j ∈ s} ⟨v, d_j⟩ ⟨w_j, x⟩² ⟨u_j, x⟩`,
proves its local `t → 0` Taylor extraction from the odd part and quadratic-subtracted residual of
SwiGLU (including through bias-free Pre-Norm residual blocks with `D > 0, ε > 0`, where the limit
carries the factor `(Real.sqrt eps)⁻¹ ^ 3 = ε^{-3/2}`), and proves for a single neuron with
`⟨v, d⟩ ≠ 0` that `swigluCubicForm` breaks `w_g ↔ w_u` swap symmetry if and only if
`w ≠ 0 ∧ u ≠ 0 ∧ w ≠ u`.
-/

set_option autoImplicit false

namespace AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability
open VerificationKernel.Foundations.DecisionContracts
open AtlasWhitebox.DecisionContracts

open scoped BigOperators
open Finset Filter Topology
open AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
open AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness
open AtlasWhitebox.SwiGLU.PreNormBlockExactComposition

noncomputable section

section DiscoveryBCubicTensor

variable {J E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Asymmetric cubic tensor (`swigluCubicForm`):**
the degree-3 odd-part scalar cubic form of a bias-free SwiGLU MLP along readout `v`:
`T_v(x) = (1/4) ∑_{j ∈ s} ⟨v, d_j⟩ ⟨w_j, x⟩² ⟨u_j, x⟩`. -/
def swigluCubicForm (s : Finset J) (w u d : J → E) (v x : E) : ℝ :=
  (1 / 4 : ℝ) * ∑ j ∈ s, inner ℝ v (d j) * (inner ℝ (w j) x) ^ 2 * inner ℝ (u j) x

/-- Degree-3 odd homogeneity: `T_v(α • x) = α³ T_v(x)`. -/
theorem swigluCubicForm_smul (s : Finset J) (w u d : J → E) (v x : E) (α : ℝ) :
    swigluCubicForm s w u d v (α • x) = α ^ 3 * swigluCubicForm s w u d v x := by
  unfold swigluCubicForm
  rw [← mul_assoc, mul_comm (α ^ 3) (1 / 4 : ℝ), mul_assoc]
  congr 1; rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [real_inner_smul_right, real_inner_smul_right]; ring

/-- `EditGauge` per-neuron rescaling invariance of `swigluCubicForm`:
`(u_j, d_j) ↦ (α_j • u_j, α_j⁻¹ • d_j)` (`α_j ≠ 0`) leaves `T_v(x)` identically unchanged. -/
theorem swigluCubicForm_gauge_invariant (s : Finset J) (w u d : J → E) (α : J → ℝ)
    (hα : ∀ j ∈ s, α j ≠ 0) (v x : E) :
    swigluCubicForm s w (fun j => α j • u j) (fun j => (α j)⁻¹ • d j) v x =
      swigluCubicForm s w u d v x := by
  unfold swigluCubicForm
  congr 1
  refine Finset.sum_congr rfl fun j hj => ?_
  rw [real_inner_smul_right, real_inner_smul_left]
  field_simp [hα j hj]

/-- Neuron-permutation invariance of `swigluCubicForm`. -/
theorem swigluCubicForm_perm_invariant [Fintype J] (w u d : J → E) (σ : Equiv.Perm J) (v x : E) :
    swigluCubicForm Finset.univ (w ∘ σ) (u ∘ σ) (d ∘ σ) v x =
      swigluCubicForm Finset.univ w u d v x := by
  unfold swigluCubicForm
  congr 1
  exact Equiv.sum_comp σ (fun j => inner ℝ v (d j) * (inner ℝ (w j) x) ^ 2 * inner ℝ (u j) x)

/-- Derivative of the logistic sigmoid `σ(z) = (1 + exp(-z))⁻¹`:
`σ'(z) = σ(z) * (1 - σ(z))`, specializing at `z = 0` to `σ'(0) = 1 / 4`. -/
theorem hasDerivAt_sigmoid (z : ℝ) :
    HasDerivAt sigmoid (sigmoid z * (1 - sigmoid z)) z := by
  have hden : 0 < 1 + Real.exp (-z) := by positivity
  have h1 : HasDerivAt (fun t : ℝ => 1 + Real.exp (-t)) (-Real.exp (-z)) z := by
    simpa [mul_neg_one] using ((Real.hasDerivAt_exp (-z)).comp z (hasDerivAt_id z).neg).const_add 1
  have hinv := h1.inv hden.ne'
  rwa [show -(-Real.exp (-z)) / (1 + Real.exp (-z)) ^ 2 = sigmoid z * (1 - sigmoid z) by
    unfold sigmoid; field_simp [hden.ne']; ring] at hinv

theorem hasDerivAt_sigmoid_zero : HasDerivAt sigmoid (1 / 4 : ℝ) 0 := by
  have h := hasDerivAt_sigmoid 0
  rw [unitSumGate_zero unitSumGate_sigmoid] at h
  convert h using 1; norm_num

/-- **Local quadratic limit extraction (`g(t) / t² → (1/2) ⟨x, H_v x⟩`):**
for a bias-free SwiGLU MLP `g(t) = ⟨v, gluMLP s (gatedAct sigmoid) w u d (t • x)⟩`,
`g(t) / t²` converges to `(1/2) ⟨x, pearceOp s w u d v x⟩` as `t → 0, t ≠ 0`. -/
theorem swiglu_quad_div_sq_tendsto_pearce (s : Finset J) (w u d : J → E) (v x : E) :
    Filter.Tendsto
      (fun t : ℝ => inner ℝ v (gluMLP s (gatedAct sigmoid) w u d (t • x)) / t ^ 2)
      (nhdsWithin 0 ({0} : Set ℝ)ᶜ)
      (nhds ((1 / 2 : ℝ) * inner ℝ x (pearceOp s w u d v x))) := by
  have htarget : (1 / 2 : ℝ) * inner ℝ x (pearceOp s w u d v x) =
      ∑ j ∈ s, inner ℝ v (d j) * (inner ℝ (w j) x * inner ℝ (u j) x) *
        sigmoid (0 * inner ℝ (w j) x) := by
    rw [← inner_bilinearMLP_eq_pearceOp]
    unfold bilinearMLP bilinearUnit
    rw [inner_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [real_inner_smul_right, zero_mul, unitSumGate_zero unitSumGate_sigmoid]; ring
  rw [htarget]
  have hsig_cont : Continuous sigmoid :=
    continuous_iff_continuousAt.mpr fun z => (hasDerivAt_sigmoid z).continuousAt
  refine (tendsto_finsetSum s fun j _ => tendsto_const_nhds.mul
    ((hsig_cont.comp (continuous_id.mul continuous_const)).continuousAt.tendsto.mono_left
      nhdsWithin_le_nhds)).congr' ?_
  filter_upwards [self_mem_nhdsWithin] with t ht
  have ht0 : t ≠ 0 := ht
  unfold gluMLP VerificationKernel.Mechanics.Recovered.EditGauge.gluWrite gatedAct
  rw [inner_sum, Finset.sum_div]
  refine Finset.sum_congr rfl fun j _ => ?_
  dsimp only [Function.comp_apply, Pi.mul_apply, id_eq]
  rw [real_inner_smul_right, real_inner_smul_right, real_inner_smul_right, mul_comm t]
  field_simp [ht0]

/-- **Local cubic-tensor extraction from the SwiGLU odd part (`g_odd(t) / t³ → T_v(x)`):**
for a bias-free SwiGLU MLP, dividing the antisymmetric odd part
`(⟨v, GLU(t • x) - GLU(-(t • x))⟩ / 2)` by `t³` converges as `t → 0, t ≠ 0` to the
asymmetric cubic form `swigluCubicForm s w u d v x = (1/4) ∑ ⟨v, d_j⟩ ⟨w_j, x⟩² ⟨u_j, x⟩`. -/
theorem swiglu_odd_div_cube_tendsto_cubicForm (s : Finset J) (w u d : J → E) (v x : E) :
    Filter.Tendsto
      (fun t : ℝ =>
        (inner ℝ v (gluMLP s (gatedAct sigmoid) w u d (t • x) -
            gluMLP s (gatedAct sigmoid) w u d (-(t • x))) / 2) / t ^ 3)
      (nhdsWithin 0 ({0} : Set ℝ)ᶜ)
      (nhds (swigluCubicForm s w u d v x)) := by
  have htarget : swigluCubicForm s w u d v x =
      ∑ j ∈ s, inner ℝ v (d j) * (inner ℝ (w j) x * inner ℝ (u j) x) *
        (inner ℝ (w j) x / 4) := by
    unfold swigluCubicForm; rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [htarget]
  have hlim : Filter.Tendsto
      (fun t : ℝ => ∑ j ∈ s, inner ℝ v (d j) * (inner ℝ (w j) x * inner ℝ (u j) x) *
        ((sigmoid (t * inner ℝ (w j) x) - sigmoid 0) / t))
      (nhdsWithin 0 ({0} : Set ℝ)ᶜ)
      (nhds (∑ j ∈ s, inner ℝ v (d j) * (inner ℝ (w j) x * inner ℝ (u j) x) *
        (inner ℝ (w j) x / 4))) := by
    refine tendsto_finsetSum s fun j _ => tendsto_const_nhds.mul ?_
    have h0 : HasDerivAt sigmoid (1 / 4 : ℝ) (0 * inner ℝ (w j) x) := by
      simpa using hasDerivAt_sigmoid_zero
    have hcomp : HasDerivAt (sigmoid ∘ fun t : ℝ => t * inner ℝ (w j) x)
        ((1 / 4 : ℝ) * inner ℝ (w j) x) 0 :=
      h0.comp (0 : ℝ) (by simpa using (hasDerivAt_id (0 : ℝ)).mul_const (inner ℝ (w j) x))
    rw [show inner ℝ (w j) x / 4 = (1 / 4 : ℝ) * inner ℝ (w j) x by ring]
    exact hcomp.tendsto_slope_zero.congr fun t => by simp [smul_eq_mul, div_eq_inv_mul]
  refine hlim.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with t ht
  rw [glu_odd_eq s unitSumGate_sigmoid]
  unfold gluOddMLP gluOddWrite oddGateFactor
  rw [inner_sum, Finset.sum_div, Finset.sum_div]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [real_inner_smul_right, real_inner_smul_right, real_inner_smul_right,
    unitSumGate_zero unitSumGate_sigmoid]
  field_simp [ht]

/-- **Residual local Taylor extraction (`(g(t) - (1/2) t² Q(x)) / t³ → T_v(x)`):**
subtracting the quadratic Pearce term `(1/2) t² ⟨x, H_v x⟩` from the single-sided
SwiGLU readout `g(t)` isolates the odd part identically, so `(g(t) - (1/2) t² Q(x)) / t³`
converges as `t → 0, t ≠ 0` to `swigluCubicForm s w u d v x`. -/
theorem swiglu_residual_div_cube_tendsto_cubicForm (s : Finset J) (w u d : J → E) (v x : E) :
    Filter.Tendsto
      (fun t : ℝ =>
        (inner ℝ v (gluMLP s (gatedAct sigmoid) w u d (t • x)) -
          (1 / 2 : ℝ) * t ^ 2 * inner ℝ x (pearceOp s w u d v x)) / t ^ 3)
      (nhdsWithin 0 ({0} : Set ℝ)ᶜ)
      (nhds (swigluCubicForm s w u d v x)) := by
  refine (swiglu_odd_div_cube_tendsto_cubicForm s w u d v x).congr fun t => ?_
  have heven := inner_glu_even_eq_pearceOp s unitSumGate_sigmoid w u d v (t • x)
  rw [map_smul, real_inner_smul_left, real_inner_smul_right, inner_add_right] at heven
  rw [inner_sub_right]
  congr 1; linarith

/-- **Local cubic extraction through a bias-free Pre-Norm residual SwiGLU block:**
for a bias-free Pre-RMSNorm / Pre-LayerNorm SwiGLU residual block
`B(x) = x + GLU(Γ (C x / √(ε + ‖C x‖² / D)))` with `D > 0` and `ε > 0`, subtracting the linear
skip `t ⟨v, x⟩` from the antisymmetric probe `⟨v, B(t • x) - B(-(t • x))⟩ / 2` and dividing by
`t³` converges locally as `t → 0, t ≠ 0` to
`(Real.sqrt eps)⁻¹ ^ 3 * swigluCubicForm s w u d v (Γ (C x))`. -/
theorem prenorm_swiglu_odd_div_cube_tendsto_cubicForm {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (C Γ : E →ₗ[ℝ] E) (s : Finset J) (w u d : J → E) (v x : E) :
    Filter.Tendsto
      (fun t : ℝ =>
        (inner ℝ v (prenormGLUResidual D eps C Γ s (gatedAct sigmoid) w u d (t • x) -
            prenormGLUResidual D eps C Γ s (gatedAct sigmoid) w u d (-(t • x))) / 2 -
          t * inner ℝ v x) / t ^ 3)
      (nhdsWithin 0 ({0} : Set ℝ)ᶜ)
      (nhds ((Real.sqrt eps)⁻¹ ^ 3 * swigluCubicForm s w u d v (Γ (C x)))) := by
  let r : ℝ → ℝ := fun t => (ReadoutConvexity.normScale D eps (C (t • x)))⁻¹
  have hr_pos : ∀ t : ℝ, 0 < r t := fun t => by
    dsimp only [r, ReadoutConvexity.normScale]
    exact inv_pos.mpr (Real.sqrt_pos.mpr (by positivity))
  have hpre_smul : ∀ t : ℝ, prenormVec D eps C Γ (t • x) = (t * r t) • Γ (C x) := fun t => by
    unfold prenormVec ReadoutConvexity.normVec
    dsimp only [r]
    rw [map_smul, map_smul, map_smul, smul_smul, mul_comm t]
  have hpre_neg : ∀ t : ℝ, prenormVec D eps C Γ (-(t • x)) = -((t * r t) • Γ (C x)) := fun t => by
    rw [← hpre_smul t]; unfold prenormVec; rw [map_neg, normVec_neg, map_neg]
  have hr_tend : Filter.Tendsto r (nhdsWithin 0 ({0} : Set ℝ)ᶜ) (nhds (Real.sqrt eps)⁻¹) := by
    have hcont : Continuous r := by
      dsimp only [r, ReadoutConvexity.normScale]
      have harg : Continuous fun t : ℝ => eps + ‖C (t • x)‖ ^ 2 / D := by
        have heq : (fun t : ℝ => eps + ‖C (t • x)‖ ^ 2 / D) = fun t : ℝ => eps + ‖t • C x‖ ^ 2 / D :=
          funext fun t => by rw [map_smul]
        rw [heq]
        exact continuous_const.add ((((continuous_id.smul continuous_const).norm).pow 2).div_const D)
      exact (Real.continuous_sqrt.comp harg).inv₀ fun t =>
        (Real.sqrt_pos.mpr (by positivity)).ne'
    have hr0 : r 0 = (Real.sqrt eps)⁻¹ := by simp [r, ReadoutConvexity.normScale]
    rw [← hr0]; exact hcont.continuousAt.tendsto.mono_left nhdsWithin_le_nhds
  have htr_tend : Filter.Tendsto (fun t : ℝ => t * r t)
      (nhdsWithin 0 ({0} : Set ℝ)ᶜ) (nhdsWithin 0 ({0} : Set ℝ)ᶜ) :=
    tendsto_nhdsWithin_iff.mpr
      ⟨by simpa using (continuous_id.continuousAt.tendsto.mono_left nhdsWithin_le_nhds).mul hr_tend,
       by filter_upwards [self_mem_nhdsWithin] with t ht; exact mul_ne_zero ht (hr_pos t).ne'⟩
  refine ((hr_tend.pow 3).mul
    ((swiglu_odd_div_cube_tendsto_cubicForm s w u d v (Γ (C x))).comp htr_tend)).congr' ?_
  filter_upwards [self_mem_nhdsWithin] with t ht
  dsimp only [Function.comp_apply]
  unfold prenormGLUResidual
  rw [hpre_smul t, hpre_neg t]
  have hdiff :
      (t • x + gluMLP s (gatedAct sigmoid) w u d ((t * r t) • Γ (C x))) -
        (-(t • x) + gluMLP s (gatedAct sigmoid) w u d (-((t * r t) • Γ (C x)))) =
      (2 * t) • x + (gluMLP s (gatedAct sigmoid) w u d ((t * r t) • Γ (C x)) -
        gluMLP s (gatedAct sigmoid) w u d (-((t * r t) • Γ (C x)))) := by
    rw [two_mul, add_smul]; abel
  rw [hdiff, inner_add_right, real_inner_smul_right]
  have hrt : r t ≠ 0 := (hr_pos t).ne'
  field_simp [ht, hrt]; ring

/-- **Single-neuron `w_g ↔ w_u` swap-breaking characterization (`↔`):**
while `pearceOp` is invariant under `w ↔ u` (`pearceOp_swap_w_u`), `swigluCubicForm` for a single
neuron `(w, u, d)` with `⟨v, d⟩ ≠ 0` is swap-invariant **if and only if `w = 0 ∨ u = 0 ∨ w = u`**. -/
theorem swigluCubicForm_swap_eq_iff {w u d v : E} (hc : inner ℝ v d ≠ 0) :
    (∀ x : E,
      swigluCubicForm ({()} : Finset Unit) (fun _ => w) (fun _ => u) (fun _ => d) v x =
      swigluCubicForm ({()} : Finset Unit) (fun _ => u) (fun _ => w) (fun _ => d) v x) ↔
    w = 0 ∨ u = 0 ∨ w = u := by
  constructor
  · intro hEq; by_contra hnot; push Not at hnot
    obtain ⟨hw0, hu0, hwu⟩ := hnot
    have hdiff_zero : ∀ x : E, inner ℝ w x * inner ℝ u x * (inner ℝ w x - inner ℝ u x) = 0 := by
      intro x
      have hx := hEq x
      simp only [swigluCubicForm, Finset.sum_singleton] at hx
      exact (mul_eq_zero.mp (show (1 / 4 : ℝ) * inner ℝ v d *
        (inner ℝ w x * inner ℝ u x * (inner ℝ w x - inner ℝ u x)) = 0 by linarith)).resolve_left
        (mul_ne_zero (by norm_num) hc)
    by_cases hcol : ∃ t : ℝ, w = t • u
    · obtain ⟨t, rfl⟩ := hcol
      have ht0 : t ≠ 0 := fun h => hw0 (by rw [h, zero_smul])
      have ht1 : t ≠ 1 := fun h => hwu (by rw [h, one_smul])
      have hval := hdiff_zero u
      rw [real_inner_smul_left, real_inner_self_eq_norm_sq] at hval
      exact mul_ne_zero (mul_ne_zero ht0 (sub_ne_zero.mpr ht1))
        (pow_ne_zero 3 (sq_pos_of_pos (norm_pos_iff.mpr hu0)).ne') (by linarith)
    · have hwn : 0 < ‖w‖ := norm_pos_iff.mpr hw0
      let p : E := u - (inner ℝ u w / ‖w‖ ^ 2) • w
      have hp_ne : p ≠ 0 := fun hp0 => by
        let c : ℝ := inner ℝ u w / ‖w‖ ^ 2
        have hu_eq : u = c • w := sub_eq_zero.mp hp0
        have hcne : c ≠ 0 := fun h0 => hu0 (by rw [hu_eq, h0, zero_smul])
        exact hcol ⟨c⁻¹, by rw [hu_eq, smul_smul, inv_mul_cancel₀ hcne, one_smul]⟩
      have hpn : 0 < ‖p‖ := norm_pos_iff.mpr hp_ne
      have hwp : inner ℝ w p = 0 := by
        simp only [p, inner_sub_right, real_inner_smul_right, real_inner_self_eq_norm_sq,
          real_inner_comm u w]; field_simp [hwn.ne']; ring
      have hup : inner ℝ u p = ‖p‖ ^ 2 := by
        have hdecomp : u = p + (inner ℝ u w / ‖w‖ ^ 2) • w := by dsimp only [p]; abel
        rw [hdecomp, inner_add_left, real_inner_self_eq_norm_sq, real_inner_smul_left, hwp,
          mul_zero, add_zero]
      let x : E := w + ((2 * ‖w‖ ^ 2 - inner ℝ u w) / ‖p‖ ^ 2) • p
      have hwx : inner ℝ w x = ‖w‖ ^ 2 := by
        simp only [x, inner_add_right, real_inner_self_eq_norm_sq, real_inner_smul_right, hwp,
          mul_zero, add_zero]
      have hux : inner ℝ u x = 2 * ‖w‖ ^ 2 := by
        simp only [x, inner_add_right, real_inner_smul_right, hup]; field_simp [hpn.ne']; ring
      have hval := hdiff_zero x
      rw [hwx, hux] at hval
      nlinarith [sq_pos_of_pos hwn, sq_pos_of_pos (sq_pos_of_pos hwn)]
  · rintro (rfl | rfl | rfl) x <;> unfold swigluCubicForm <;> simp

/-- **Single-neuron `w_g ↔ w_u` separation theorem:**
for a single neuron with `⟨v, d⟩ ≠ 0` and `w ≠ 0, u ≠ 0, w ≠ u`, `pearceOp` is identically
invariant under `w ↔ u`, while `swigluCubicForm` strictly distinguishes `(w, u)` from `(u, w)`. -/
theorem pearceOp_swap_invariant_cubicForm_breaks {w u d v : E}
    (hc : inner ℝ v d ≠ 0) (hw : w ≠ 0) (hu : u ≠ 0) (hwu : w ≠ u) :
    pearceOp ({()} : Finset Unit) (fun _ => w) (fun _ => u) (fun _ => d) v =
      pearceOp ({()} : Finset Unit) (fun _ => u) (fun _ => w) (fun _ => d) v ∧
    ∃ x : E,
      swigluCubicForm ({()} : Finset Unit) (fun _ => w) (fun _ => u) (fun _ => d) v x ≠
      swigluCubicForm ({()} : Finset Unit) (fun _ => u) (fun _ => w) (fun _ => d) v x := by
  refine ⟨pearceOp_swap_w_u _ _ _ _ _, ?_⟩
  by_contra hno; push Not at hno
  rcases (swigluCubicForm_swap_eq_iff hc).mp hno with rfl | rfl | rfl <;> contradiction

end DiscoveryBCubicTensor

end

end AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability
