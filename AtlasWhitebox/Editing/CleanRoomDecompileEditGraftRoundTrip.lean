import Mathlib
import AlgebraicInference.Compilers.SubcircuitMicroNetDistillation
import AtlasWhitebox.Editing.ConstructiveRDTPruneAndGraftBridge
import AlgebraicInference.Compilers.TropicalMaxMinZeroSlabCompiler

/-!
# Clean-Room Datasheet Edit & Dual Standalone `Binary32` Micro-Net / Host Slot-Graft Round-Trip

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) closing the full `Read → Decompile → Clean-Room Edit → Dual Deploy`
round-trip without `T5/T6`'s `0.01√D` linearization restriction:

1. **Exact Commutativity Between Standalone `(r + 1)`-Width Micro-Net Edit and Host Slot-Graft (`ENS33`):**
   - `cleanroom_quadratic_edit_micronet_host_commutes`: installing a `2 r_ed`-neuron antipodal
     `SwiGLU` datasheet edit `w_comp j = Fin.snoc (α j) 0` inside the `(r + 1)`-wide standalone
     micro-net evaluates the **exact same** post-`RMSNorm` quadratic write
     `(∑_j λ_j ⟨w_amb j, (1 / rms_amb) • x⟩²) • d_patch` as slot-grafting the lifted ambient
     directions `w_amb j = ∑_s α_{j,s} q_s` into vacated slots of the `D`-wide host block.
2. **Dual-Deployment Protected `BallCover` Strict-Winner Preservation (`ENS34`):**
   - `dual_deployment_protected_cover_strictWinner`: whenever the clean-room edit functional `Q`
     vanishes on protected cover balls (`Q x = 0`) and deployment discrepancy `ε_err` stays below
     `coverStabilityRadius / 2`, both the standalone `Binary32` micro-executable and the grafted
     host block strictly preserve `IsStrictWinner` across every protected ball.
3. **Dual-Deployment Active-Cone Certified Target Winner Flip (`ENS35`):**
   - `dual_deployment_active_cone_certified_flip`: whenever `Q x ≥ τ > 0` across `closedBall c_act r_act`,
     patch contrast satisfies `d_patch y_new - d_patch y ≥ α > 0`, and `B_def + 2 * ε_err < τ * α`,
     the clean-room edit provably flips the strict winner to `y_new` across the entire active ball.
4. **Zero-Slab Tropical `ReLU` Polytope Cone Edit Without Outside Leakage (`ENS36`):**
   - `tropical_relu_cone_edit_zero_outside` & `tropical_relu_cone_edit_ge_tau_inside`: the compiled
     pure-`ReLU` polytope cone gate `reluMax2 (S_con.inf' hS (fun j => ℓ j x - θ j)) 0` vanishes
     identically (`= 0`) whenever any half-space fails (`∃ j ∈ S_con, ℓ j x ≤ θ j`) while achieving
     `≥ τ` whenever every half-space clears `θ j + τ`.
-/

set_option autoImplicit false

namespace AtlasWhitebox.Editing.CleanRoomDecompileEditGraftRoundTrip

open scoped BigOperators
open Finset Metric
open AlgebraicInference.Foundations.MarginBallCore
open AlgebraicInference.Foundations.OverlapGraphAndSeparationWall
open AlgebraicInference.Compilers.SemanticCircuitRecompilation
open AlgebraicInference.Compilers.SubcircuitMicroNetDistillation
open AlgebraicInference.Foundations.LocalBallTubePipeline
open AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning
open AtlasWhitebox.Editing.ZeroInterferenceSwiGLUMerging
open AtlasWhitebox.Editing.NonlinearSwiGLULEACESubspaceFirewall
open AtlasWhitebox.Editing.ConstructiveRDTPruneAndGraftBridge
open AlgebraicInference.Compilers.TropicalMaxMinZeroSlabCompiler

noncomputable section

/-! ## Section 1: Micro-Net Edit ↔ Host Slot-Graft Exact Commutativity (`ENS33`) -/

section MicroNetHostCommutativity

/-- **Exact Commutativity Between `(r + 1)`-Width Micro-Net Antipodal Edit and Ambient Host Graft (`ENS33`):**
evaluating `2 r_ed` antipodal `SwiGLU` edit neurons `(±Fin.snoc (α j) 0, ±λ_j Fin.snoc (α j) 0)`
after the micro-net's `(r + 1)`-dimensional `RMSNorm` produces the exact same output delta as the
ambient `D`-dimensional quadratic graft `(∑_j λ_j ⟨w_amb j, (1 / rms_amb) • x⟩²) * d_patch o`
across every `x : E`. -/
theorem cleanroom_quadratic_edit_micronet_host_commutes
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {D r r_ed m : ℕ} (hD : 0 < D) (q : Fin r → E) (horth : Orthonormal ℝ q)
    (α : Fin r_ed → Fin r → ℝ) (lam : Fin r_ed → ℝ) (d_patch : Fin m → ℝ)
    (ε : ℝ) (hε : 0 < ε) (x : E) (o : Fin m) :
    let z := compressedRMSVec q x
    let ratio := (D : ℝ) / ((r + 1 : ℕ) : ℝ)
    let gain_comp := Real.sqrt ratio
    let eps_comp := ratio * ε
    let rms_comp := Real.sqrt (eps_comp + (∑ k : Fin (r + 1), (z k) ^ 2) / ((r + 1 : ℕ) : ℝ))
    let rms_amb := Real.sqrt (ε + ‖x‖ ^ 2 / (D : ℝ))
    let g_micro : Fin r_ed → ℝ := fun j =>
      ∑ k : Fin (r + 1),
        (Fin.snoc (α j) (0 : ℝ) : Fin (r + 1) → ℝ) k * (gain_comp * z k / rms_comp)
    let w_amb : Fin r_ed → E := fun j => ∑ s : Fin r, α j s • q s
    (∑ j : Fin r_ed,
      d_patch o * (siluReal (g_micro j) * (lam j * g_micro j) +
        siluReal (-(g_micro j)) * (-(lam j * g_micro j)))) =
      (∑ j : Fin r_ed, lam j * (inner ℝ (w_amb j) ((1 / rms_amb) • x)) ^ 2) * d_patch o := by
  intro z ratio gain_comp eps_comp rms_comp rms_amb g_micro w_amb
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun j _ => ?_
  have hread := standard_rmsnorm_width_reduction_readout_exact hD q horth (α j) ε hε x
  dsimp only at hread
  have hg_eq : g_micro j = inner ℝ (w_amb j) ((1 / rms_amb) • x) := hread
  have hanti := antipodal_swiglu_pair_pure_quadratic (g_micro j)
  have hquad : siluReal (g_micro j) * (lam j * g_micro j) +
      siluReal (-(g_micro j)) * (-(lam j * g_micro j)) = lam j * (g_micro j) ^ 2 := by
    linear_combination lam j * hanti
  rw [hquad, hg_eq]
  ring

end MicroNetHostCommutativity

/-! ## Section 2: Protected-Ball Winner Preservation & Active-Cone Flip (`ENS34–ENS35`) -/

section DualDeploymentWarranties

/-- **Dual-Deployment Protected `BallCover` Strict-Winner Preservation (`ENS34`):**
when the clean-room edit `Q` vanishes on every protected ball (`Q x = 0`) and deployment rounding /
tail pruning error `ε_err` stays below `coverStabilityRadius / 2`, every protected ball strictly
retains its original `C.label i` winner. -/
theorem dual_deployment_protected_cover_strictWinner
    {E Y I : Type*} [NormedAddCommGroup E] [Fintype Y] [DecidableEq Y]
    {s_base s_patched : Y → E → ℝ} {Q : E → ℝ} {d_patch : Y → ℝ}
    {C : BallCover E Y I} {S_prot : Finset I} (hS : S_prot.Nonempty)
    (hy : ∀ y : Y, (Finset.univ.erase y).Nonempty)
    {L_s ε_err : ℝ} (hL : 0 ≤ L_s)
    (hLip : ∀ c : Y, ∀ x₁ x₂ : E, |s_base c x₁ - s_base c x₂| ≤ L_s * ‖x₁ - x₂‖)
    (hzero : ∀ i ∈ S_prot, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i), Q x = 0)
    (herr : ∀ i ∈ S_prot, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i), ∀ c : Y,
      |s_patched c x - (s_base c x + Q x * d_patch c)| ≤ ε_err)
    (hbudget : ε_err <
      coverStabilityRadius (fun j => winnerMargin s_base (C.label j) (hy (C.label j)))
        (2 * L_s) C S_prot hS / 2) :
    ∀ i ∈ S_prot, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i),
      IsStrictWinner s_patched (C.label i) x := by
  have herr_prot : ∀ i ∈ S_prot, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i), ∀ c : Y,
      |s_patched c x - s_base c x| ≤ ε_err := fun i hi x hx c => by
    have he := herr i hi x hx c
    rw [hzero i hi x hx, zero_mul, add_zero] at he
    exact he
  exact b32_quantized_tree_cover_strictWinner hS hy hL hLip herr_prot hbudget

/-- **Dual-Deployment Active-Cone Certified Target Winner Flip (`ENS35`):**
inside an active ball `closedBall c_act r_act` where `Q x ≥ τ > 0`, contrast satisfies
`d_patch y_new - d_patch y ≥ α > 0` for all `y ≠ y_new`, base deficit is at most `B_def`, and
`B_def + 2 * ε_err < τ * α`, the deployed network certifies `IsStrictWinner s_patched y_new x`. -/
theorem dual_deployment_active_cone_certified_flip
    {E Y : Type*} [NormedAddCommGroup E] [DecidableEq Y]
    {s_base s_patched : Y → E → ℝ} {Q : E → ℝ} {d_patch : Y → ℝ}
    {c_act : E} {r_act τ α B_def ε_err : ℝ} {y_new : Y}
    (hτ : 0 < τ) (hα : 0 < α)
    (hcone : ∀ x ∈ Metric.closedBall c_act r_act, τ ≤ Q x)
    (hpatch : ∀ y : Y, y ≠ y_new → α ≤ d_patch y_new - d_patch y)
    (hdef : ∀ x ∈ Metric.closedBall c_act r_act, ∀ y : Y, y ≠ y_new →
      s_base y x - s_base y_new x ≤ B_def)
    (herr : ∀ x ∈ Metric.closedBall c_act r_act, ∀ c : Y,
      |s_patched c x - (s_base c x + Q x * d_patch c)| ≤ ε_err)
    (hflip : B_def + 2 * ε_err < τ * α) :
    ∀ x ∈ Metric.closedBall c_act r_act, IsStrictWinner s_patched y_new x := by
  intro x hx y hy
  have hQx : τ ≤ Q x := hcone x hx
  have hpy : α ≤ d_patch y_new - d_patch y := hpatch y hy
  have hgain : τ * α ≤ Q x * (d_patch y_new - d_patch y) := by
    calc τ * α
        ≤ τ * (d_patch y_new - d_patch y) := mul_le_mul_of_nonneg_left hpy hτ.le
      _ ≤ Q x * (d_patch y_new - d_patch y) :=
          mul_le_mul_of_nonneg_right hQx (le_trans hα.le hpy)
  have hgain_exp : Q x * (d_patch y_new - d_patch y) =
      Q x * d_patch y_new - Q x * d_patch y := by ring
  have hd := hdef x hx y hy
  have he_new := (abs_le.mp (herr x hx y_new)).1
  have he_old := (abs_le.mp (herr x hx y)).2
  linarith

end DualDeploymentWarranties

/-! ## Section 3: Zero-Slab Tropical `ReLU` Polytope Cone Edit (`ENS36`) -/

section TropicalPolytopeConeEdit

/-- **Zero-Leakage Outside Support for Tropical `ReLU` Polytope Cone Edits (`ENS36a`):**
whenever at least one half-space constraint fails (`∃ j ∈ S_con, ℓ j x ≤ θ j`), the compiled
pure-`ReLU` cone gate `reluMax2 (S_con.inf' hS (fun j => ℓ j x - θ j)) 0` vanishes identically. -/
theorem tropical_relu_cone_edit_zero_outside
    {E J : Type*} (S_con : Finset J) (hS : S_con.Nonempty)
    (ℓ : J → E → ℝ) (θ : J → ℝ) (x : E)
    (hout : ∃ j ∈ S_con, ℓ j x ≤ θ j) :
    reluMax2 (S_con.inf' hS (fun j => ℓ j x - θ j)) 0 = 0 := by
  rw [reluMax2_eq_max]
  obtain ⟨j₀, hj₀, hle⟩ := hout
  have hinf : S_con.inf' hS (fun j => ℓ j x - θ j) ≤ 0 :=
    le_trans (Finset.inf'_le (fun j => ℓ j x - θ j) hj₀) (by linarith)
  exact max_eq_right hinf

/-- **Certified Interior Activation for Tropical `ReLU` Polytope Cone Edits (`ENS36b`):**
whenever every half-space clears its threshold by at least `τ ≥ 0` (`∀ j ∈ S_con, θ j + τ ≤ ℓ j x`),
the compiled pure-`ReLU` cone gate evaluates to at least `τ`. -/
theorem tropical_relu_cone_edit_ge_tau_inside
    {E J : Type*} (S_con : Finset J) (hS : S_con.Nonempty)
    (ℓ : J → E → ℝ) (θ : J → ℝ) (x : E) (τ : ℝ) (_hτ : 0 ≤ τ)
    (hin : ∀ j ∈ S_con, θ j + τ ≤ ℓ j x) :
    τ ≤ reluMax2 (S_con.inf' hS (fun j => ℓ j x - θ j)) 0 := by
  rw [reluMax2_eq_max]
  have hinf : τ ≤ S_con.inf' hS (fun j => ℓ j x - θ j) := by
    rw [Finset.le_inf'_iff]
    intro j hj
    linarith [hin j hj]
  exact le_trans hinf (le_max_left _ 0)

end TropicalPolytopeConeEdit

end

end AtlasWhitebox.Editing.CleanRoomDecompileEditGraftRoundTrip
