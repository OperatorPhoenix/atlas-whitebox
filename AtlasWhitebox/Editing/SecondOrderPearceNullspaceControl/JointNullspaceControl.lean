import Mathlib
import AtlasWhitebox.Editing.SteeringVectorExactGeometry
import AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness
import SequenceOptim.Editing.LoRAMergedCircuitInvariance

/-!
# Joint First+Second-Order Pearce Nullspace Steering (`P_linᗮ ∩ ⋂_j ker(H_j)`)

Defines `jointSafeSubspace` and `jointPearceSafeSubspace`, proves simultaneous exact zero linear,
Pearce quadratic, and UnitSumGate GLU even-part collateral, proves optimality and strict uniqueness
of `unitDir (proj_{S_safe} w_target)`, and establishes white-box LoRA firewall invariance of the
Pearce nullspace.
-/

namespace AtlasWhitebox.Editing.SecondOrderPearceNullspaceControl

set_option autoImplicit false

open scoped BigOperators
open Finset Matrix
open AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
open AtlasWhitebox.SwiGLU.PreNormBlockExactComposition
open AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness
open AtlasWhitebox.Editing.SteeringVectorExactGeometry
open SequenceOptim.Editing.LoRAMergedCircuitInvariance

noncomputable section

section JointNullspaceControl

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Joint first+second-order safe steering subspace `P_linᗮ ∩ ⋂_{j ∈ S_quad} ker(H_j)`. -/
def jointSafeSubspace (P_lin : Submodule ℝ E) {κ : Type*} (S_quad : Finset κ)
    (H : κ → (E →ₗ[ℝ] E)) : Submodule ℝ E :=
  P_linᗮ ⊓ (⨅ j ∈ S_quad, LinearMap.ker (H j))

/-- Joint linear + Pearce quadratic safe steering subspace `P_linᗮ ∩ ⋂_{j ∈ S_quad} ker(pearceOp v_j)`. -/
def jointPearceSafeSubspace (P_lin : Submodule ℝ E) {J κ : Type*} (idx : Finset J)
    (w u d : J → E) (S_quad : Finset κ) (v : κ → E) : Submodule ℝ E :=
  jointSafeSubspace P_lin S_quad (fun j => pearceOp idx w u d (v j))

theorem mem_jointSafeSubspace_iff (P_lin : Submodule ℝ E) {κ : Type*} (S_quad : Finset κ)
    (H : κ → (E →ₗ[ℝ] E)) (s : E) :
    s ∈ jointSafeSubspace P_lin S_quad H ↔ s ∈ P_linᗮ ∧ ∀ j ∈ S_quad, H j s = 0 := by
  unfold jointSafeSubspace; simp only [Submodule.mem_inf, Submodule.mem_iInf, LinearMap.mem_ker]

/-- **Exact Zero First- AND Second-Order Collateral on `jointSafeSubspace`:**
For EVERY `s ∈ P_linᗮ ∩ ⋂_{j ∈ S_quad} ker(H_j)`, EVERY base state `x : E`, and EVERY `α : ℝ`:
1. Exact zero linear collateral on `P_lin`;
2. Exact zero quadratic collateral for every symmetric `H j` (`j ∈ S_quad`)! -/
theorem jointSafeSubspace_zero_first_and_second_order (P_lin : Submodule ℝ E) {κ : Type*}
    (S_quad : Finset κ) (H : κ → (E →ₗ[ℝ] E)) (hSym : ∀ j ∈ S_quad, (H j).IsSymmetric)
    {s : E} (hs : s ∈ jointSafeSubspace P_lin S_quad H) (x : E) (α : ℝ) :
    (∀ w_p ∈ P_lin, inner ℝ w_p (x + α • s) = inner ℝ w_p x) ∧
      (∀ j ∈ S_quad, inner ℝ (x + α • s) (H j (x + α • s)) = inner ℝ x (H j x)) := by
  rcases (mem_jointSafeSubspace_iff P_lin S_quad H s).mp hs with ⟨hlin, hquad⟩
  exact ⟨fun w_p hw => zero_linear_collateral_of_mem_orth P_lin hw hlin x α,
    fun j hj => symOp_ker_zero_collateral (hSym j hj) (hquad j hj) x α⟩

/-- **Exact Zero Linear, Pearce Quadratic & SwiGLU Even-Part Collateral on `jointPearceSafeSubspace`:**
Bridges directly to `SwiGLUEvenBilinear` and `SteeringVectorExactGeometry`: every
`s ∈ jointPearceSafeSubspace` eliminates linear collateral on `P_lin`, Pearce quadratic collateral,
AND antipodal even-part collateral for EVERY `UnitSumGate ψ` (`SwiGLU`, `GeGLU`, `ReGLU`)! -/
theorem jointPearceSafeSubspace_zero_glu_and_linear_collateral (P_lin : Submodule ℝ E)
    {J κ : Type*} (idx : Finset J) (w u d : J → E) (S_quad : Finset κ) (v : κ → E)
    {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    {s : E} (hs : s ∈ jointPearceSafeSubspace P_lin idx w u d S_quad v) (x : E) (α : ℝ) :
    (∀ w_p ∈ P_lin, inner ℝ w_p (x + α • s) = inner ℝ w_p x) ∧
      (∀ j ∈ S_quad,
        inner ℝ (x + α • s) (pearceOp idx w u d (v j) (x + α • s)) =
          inner ℝ x (pearceOp idx w u d (v j) x)) ∧
      (∀ j ∈ S_quad,
        inner ℝ (v j) (gluMLP idx (gatedAct ψ) w u d (x + α • s) +
            gluMLP idx (gatedAct ψ) w u d (-(x + α • s))) =
          inner ℝ (v j) (gluMLP idx (gatedAct ψ) w u d x +
            gluMLP idx (gatedAct ψ) w u d (-x))) := by
  rcases (mem_jointSafeSubspace_iff P_lin S_quad (fun j => pearceOp idx w u d (v j)) s).mp hs with
    ⟨hlin, hquad⟩
  refine ⟨fun w_p hw => zero_linear_collateral_of_mem_orth P_lin hw hlin x α,
    fun j hj => pearce_ker_zero_collateral idx w u d (v j) (hquad j hj) x α, fun j hj => ?_⟩
  have hglu := glu_even_steered_collateral_eq_pearce idx hψ w u d (v j) x s α
  rw [hquad j hj, inner_zero_right, inner_zero_right] at hglu; linarith

/-- **Optimal Unit Second-Order Safe Steerer (`s* = unitDir w_safe`):**
Given `w_target = w_blocked + w_safe` with `w_safe ∈ S_safe` and `w_blocked ∈ S_safeᗮ`
(`w_safe ≠ 0`), EVERY unit steerer `s ∈ S_safe` (`‖s‖ ≤ 1`) obeys `⟨w_target, s⟩ ≤ ‖w_safe‖`,
attained at `s* = unitDir w_safe ∈ S_safe`! -/
theorem jointSafeSubspace_optimal_unit_steerer (P_lin : Submodule ℝ E) {κ : Type*}
    (S_quad : Finset κ) (H : κ → (E →ₗ[ℝ] E))
    {w_target w_blocked w_safe : E} (hdecomp : w_target = w_blocked + w_safe)
    (hS : w_safe ∈ jointSafeSubspace P_lin S_quad H)
    (hB : w_blocked ∈ (jointSafeSubspace P_lin S_quad H)ᗮ) (hne : w_safe ≠ 0) :
    (∀ s ∈ jointSafeSubspace P_lin S_quad H, ‖s‖ ≤ 1 → inner ℝ w_target s ≤ ‖w_safe‖) ∧
      (unitDir w_safe ∈ jointSafeSubspace P_lin S_quad H ∧
        ‖unitDir w_safe‖ = 1 ∧ inner ℝ w_target (unitDir w_safe) = ‖w_safe‖) := by
  set S_safe := jointSafeSubspace P_lin S_quad H
  have hinner_eq : ∀ s ∈ S_safe, inner ℝ w_target s = inner ℝ w_safe s := fun s hs => by
    rw [hdecomp, inner_add_left, real_inner_comm s w_blocked,
      (Submodule.mem_orthogonal S_safe w_blocked).mp hB s hs, zero_add]
  have hstar_mem : unitDir w_safe ∈ S_safe := S_safe.smul_mem _ hS
  refine ⟨fun s hs hnorm => ?_, hstar_mem, norm_unitDir hne, ?_⟩
  · rw [hinner_eq s hs]
    exact (real_inner_le_norm w_safe s).trans (by simpa only [mul_one] using mul_le_mul_of_nonneg_left hnorm (norm_nonneg w_safe))
  · rw [hinner_eq _ hstar_mem]; unfold unitDir
    rw [real_inner_smul_right, real_inner_self_eq_norm_sq]
    field_simp [(norm_pos_iff.mpr hne).ne']

/-- **Strict Uniqueness of the Unit Second-Order Safe Maximizer (`↔ s = unitDir w_safe`).** -/
theorem jointSafeSubspace_unique_unit_steerer (P_lin : Submodule ℝ E) {κ : Type*}
    (S_quad : Finset κ) (H : κ → (E →ₗ[ℝ] E))
    {w_target w_blocked w_safe : E} (hdecomp : w_target = w_blocked + w_safe)
    (hS : w_safe ∈ jointSafeSubspace P_lin S_quad H)
    (hB : w_blocked ∈ (jointSafeSubspace P_lin S_quad H)ᗮ) (hne : w_safe ≠ 0)
    {s : E} (hs : s ∈ jointSafeSubspace P_lin S_quad H) (hnorm : ‖s‖ ≤ 1) :
    inner ℝ w_target s = ‖w_safe‖ ↔ s = unitDir w_safe := by
  set S_safe := jointSafeSubspace P_lin S_quad H
  have hopt := (jointSafeSubspace_optimal_unit_steerer P_lin S_quad H hdecomp hS hB hne).2
  refine ⟨fun heq => ?_, fun h => h ▸ hopt.2.2⟩
  have hinner_safe : inner ℝ w_safe s = ‖w_safe‖ := by
    rwa [hdecomp, inner_add_left, real_inner_comm s w_blocked,
      (Submodule.mem_orthogonal S_safe w_blocked).mp hB s hs, zero_add] at heq
  have hinner_star : inner ℝ (unitDir w_safe) s = 1 := by
    unfold unitDir; rw [real_inner_smul_left, hinner_safe, inv_mul_cancel₀ (norm_pos_iff.mpr hne).ne']
  have hdiff_sq : ‖s - unitDir w_safe‖ ^ 2 ≤ 0 := by
    rw [← real_inner_self_eq_norm_sq, inner_sub_left, inner_sub_right, inner_sub_right,
      real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq, norm_unitDir hne,
      real_inner_comm (unitDir w_safe) s, hinner_star]
    nlinarith [norm_nonneg s]
  exact sub_eq_zero.mp (norm_eq_zero.mp (by nlinarith [norm_nonneg (s - unitDir w_safe), sq_nonneg ‖s - unitDir w_safe‖]))

/-- **Constructive Finite-Dimensional Existence of the Optimal Second-Order Safe Steerer:**
On any finite-dimensional real inner-product space `E`, `S_safe` has a canonical orthogonal
projection `w_safe = S_safe.starProjection w_target`; whenever `w_safe ≠ 0`, `unitDir w_safe` is
the unique optimal unit second-order safe steering vector! -/
theorem jointSafeSubspace_finiteDim_optimal_exists [FiniteDimensional ℝ E]
    (P_lin : Submodule ℝ E) {κ : Type*} (S_quad : Finset κ) (H : κ → (E →ₗ[ℝ] E))
    (w_target : E)
    (hne : (jointSafeSubspace P_lin S_quad H).starProjection w_target ≠ 0) :
    let S_safe := jointSafeSubspace P_lin S_quad H
    let w_safe := S_safe.starProjection w_target
    w_safe ∈ S_safe ∧
      (∀ s ∈ S_safe, ‖s‖ ≤ 1 → inner ℝ w_target s ≤ ‖w_safe‖) ∧
      unitDir w_safe ∈ S_safe ∧
      ‖unitDir w_safe‖ = 1 ∧
      inner ℝ w_target (unitDir w_safe) = ‖w_safe‖ := by
  intro S_safe w_safe
  have hS := Submodule.starProjection_apply_mem S_safe w_target
  have hopt := jointSafeSubspace_optimal_unit_steerer P_lin S_quad H
    (by abel : w_target = (w_target - w_safe) + w_safe) hS
    (Submodule.sub_starProjection_mem_orthogonal w_target) hne
  exact ⟨hS, hopt.1, hopt.2.1, hopt.2.2.1, hopt.2.2.2⟩

/-- **White-Box LoRA Firewall Preserves Second-Order Pearce Nullspace (`LoRAMergedCircuitInvariance` Bridge):**
If a rank-`r` `W_down` LoRA `(B, A)` satisfies `Bᵀ *ᵥ v = 0`, then the merged Pearce bilinear
operator is IDENTICAL to the base Pearce operator, so every vector `s` in the base Pearce
nullspace (`H_v *ᵥ s = 0`) remains strictly in the merged Pearce nullspace! -/
theorem lora_firewalled_pearce_nullspace_invariant {m n p r : ℕ}
    (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ)
    (scale : ℝ) (B : Matrix (Fin p) (Fin r) ℝ) (A : Matrix (Fin r) (Fin m) ℝ)
    {v : Fin p → ℝ} (hker : Bᵀ.mulVec v = 0) (s : Fin n → ℝ) :
    (pearceMatrix Wg Wu (loraMerged Wd scale B A) v).mulVec s = 0 ↔
      (pearceMatrix Wg Wu Wd v).mulVec s = 0 := by
  have hpm := (pearceMatrix_loraWd_firewall Wg Wu Wd scale B A hker).1
  change pearceMatrix Wg Wu (loraMerged Wd scale B A) v = pearceMatrix Wg Wu Wd v at hpm
  rw [hpm]

end JointNullspaceControl

end
end AtlasWhitebox.Editing.SecondOrderPearceNullspaceControl
