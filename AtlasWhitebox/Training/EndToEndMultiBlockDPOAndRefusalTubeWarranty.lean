import Mathlib
import VerificationKernel.Kernel.Decisions.NormalizedRead
import AtlasWhitebox.SwiGLU.HuberCappedSiluAndMultiLayerRadiusLaw
import SequenceOptim.Training.KLSoftmaxDuality.DPOHodge
import SequenceOptim.Training.NonCommutativePostTrainingAndDPORewardWarranty

/-!
# Whole-Block (`GQA + RoPE + SwiGLU`) Huber-Simplex Tube & End-to-End Multi-Block DPO Warranty

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) uniting Attention (`WV8_17`), Huber-capped `SwiGLU` multi-layer tubes
(`WV9_7–WV9_9`), `NormalizedReadBall` (`P3`), and Softmax-quotient DPO preference warranties
(`WV9_11–WV9_12`):

1. **Whole-Block (`Attention + SwiGLU`) Huber-Simplex Step Bound (`WV10_7`):**
   - `whole_block_gqa_swiglu_huber_simplex_step_bound`: for a complete Transformer block
     `F_blk(h₀ + δ) - F_blk(h₀) - J_blk δ = η_attn(δ) + η_mlp(δ)` where Attention nonlinearity is
     both locally quadratic (`½ H_attn ‖δ‖²`) and globally simplex-capped (`C_attn ‖δ‖`), and
     `SwiGLU` nonlinearity is Huber-capped (`min(½ H_mlp ‖δ‖², C_mlp ‖δ‖)`), proves both the
     split Huber sum bound AND subadditivity into `min(½ (H_attn + H_mlp) ‖δ‖², (C_attn + C_mlp) ‖δ‖)`
     — inheriting global `O(r₀)` depth scaling (`WV9_8`) across full Attention+MLP stacks!
2. **End-to-End `Fin L` Telescoped Multi-Block Post-`RMSNorm` DPO Ball Warranty (`WV10_8`):**
   - `telescoped_multiblock_post_rmsnorm_dpo_preference_warranty`: composes the `Fin L` telescoped
     suffix-operator tube `r_hid = P(0) r₀ + ∑_{l < L} P(l + 1) ρ_l` through final `RMSNorm`
     (`L_norm`) directly into `dpo_preference_ranking_ball_iff` (`WV9_12`), certifying strict DPO
     implicit-reward preference preservation across `L` full blocks!
3. **End-to-End `Fin L` Telescoped Multi-Block `P3` `NormalizedReadBall` Certificate (`WV10_9`):**
   - `telescoped_multiblock_p3_normalized_read_strict_certificate`: composes the `Fin L` telescoped
     Huber-Simplex tube directly into `NormalizedReadBall.strict_threshold_iff` (`P3`)!
-/

set_option autoImplicit false

namespace AtlasWhitebox.Training.EndToEndMultiBlockDPOAndRefusalTubeWarranty

open scoped BigOperators
open Finset
open VerificationKernel.Mechanics.Recovered.NormalizedReadBall
open VerificationKernel.Mechanics.Recovered.NormalizedReadSlice
open AtlasWhitebox.SwiGLU.HuberCappedSiluAndMultiLayerRadiusLaw
open SequenceOptim.Training.NonCommutativePostTrainingAndDPORewardWarranty

/-! ## Section 1: Whole-Block (`Attention + SwiGLU`) Huber-Simplex Step Law (`WV10_7`) -/

section WholeBlockHuberSimplexStep

/-- **Whole-Block (`Attention + SwiGLU`) Huber-Simplex Step Bound (`WV10_7`):**
proves both the tight split Huber bound and combined Huber subadditivity across Attention + MLP! -/
theorem whole_block_gqa_swiglu_huber_simplex_step_bound
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (F_blk : E → E) (J_blk : E →ₗ[ℝ] E) (η_attn η_mlp : E → E)
    (h₀ δ : E) (H_attn C_attn H_mlp C_mlp : ℝ)
    (hdecomp : F_blk (h₀ + δ) - F_blk h₀ - J_blk δ = η_attn δ + η_mlp δ)
    (hattn_q : ‖η_attn δ‖ ≤ (1 / 2 : ℝ) * H_attn * ‖δ‖ ^ 2)
    (hattn_l : ‖η_attn δ‖ ≤ C_attn * ‖δ‖)
    (hmlp_q : ‖η_mlp δ‖ ≤ (1 / 2 : ℝ) * H_mlp * ‖δ‖ ^ 2)
    (hmlp_l : ‖η_mlp δ‖ ≤ C_mlp * ‖δ‖) :
    ‖F_blk (h₀ + δ) - F_blk h₀ - J_blk δ‖ ≤
        min ((1 / 2 : ℝ) * H_attn * ‖δ‖ ^ 2) (C_attn * ‖δ‖) +
          min ((1 / 2 : ℝ) * H_mlp * ‖δ‖ ^ 2) (C_mlp * ‖δ‖) ∧
      min ((1 / 2 : ℝ) * H_attn * ‖δ‖ ^ 2) (C_attn * ‖δ‖) +
          min ((1 / 2 : ℝ) * H_mlp * ‖δ‖ ^ 2) (C_mlp * ‖δ‖) ≤
        min ((1 / 2 : ℝ) * (H_attn + H_mlp) * ‖δ‖ ^ 2) ((C_attn + C_mlp) * ‖δ‖) := by
  refine ⟨?_, ?_⟩
  · rw [hdecomp]
    calc ‖η_attn δ + η_mlp δ‖
        ≤ ‖η_attn δ‖ + ‖η_mlp δ‖ := norm_add_le _ _
      _ ≤ min ((1 / 2 : ℝ) * H_attn * ‖δ‖ ^ 2) (C_attn * ‖δ‖) +
            min ((1 / 2 : ℝ) * H_mlp * ‖δ‖ ^ 2) (C_mlp * ‖δ‖) :=
          add_le_add (le_min hattn_q hattn_l) (le_min hmlp_q hmlp_l)
  · refine le_min ?_ ?_
    · have h1 := min_le_left ((1 / 2 : ℝ) * H_attn * ‖δ‖ ^ 2) (C_attn * ‖δ‖)
      have h2 := min_le_left ((1 / 2 : ℝ) * H_mlp * ‖δ‖ ^ 2) (C_mlp * ‖δ‖)
      linarith
    · have h1 := min_le_right ((1 / 2 : ℝ) * H_attn * ‖δ‖ ^ 2) (C_attn * ‖δ‖)
      have h2 := min_le_right ((1 / 2 : ℝ) * H_mlp * ‖δ‖ ^ 2) (C_mlp * ‖δ‖)
      linarith

end WholeBlockHuberSimplexStep

/-! ## Section 2: End-to-End Multi-Block DPO & `P3` Normalized-Read Warranties (`WV10_8–9`) -/

section EndToEndMultiBlockDPOWarranty

/-- **End-to-End `Fin L` Telescoped Multi-Block Post-`RMSNorm` DPO Preference Warranty (`WV10_8`):**
composes `Fin L` telescoped suffix-operator bounds through final `RMSNorm` (`L_norm`) directly into
`dpo_preference_ranking_ball_iff` (`WV9_12`)! -/
theorem telescoped_multiblock_post_rmsnorm_dpo_preference_warranty
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (L : ℕ) (J : Fin L → E →ₗ[ℝ] E) (δ : Fin (L + 1) → E) (ρ : Fin L → ℝ)
    (herr : ∀ l : Fin L, ‖δ l.succ - J l (δ l.castSucc)‖ ≤ ρ l)
    (P : ℕ → ℝ) (hP_nn : ∀ k, 0 ≤ P k)
    (hP : ∀ k (v : E),
      ‖((List.ofFn (fun l : Fin L => J l)).drop k |>.foldr (fun f acc => acc.comp f) LinearMap.id) v‖ ≤
        P k * ‖v‖)
    (Ψ_norm : E → E) (h_L w_diff : E) (L_norm c_ref r₀ : ℝ)
    (hL_nn : 0 ≤ L_norm) (_hr₀ : 0 ≤ r₀) (hδ₀ : ‖δ 0‖ ≤ r₀)
    (hΨ_lip : ∀ v : E, ‖Ψ_norm (h_L + v) - Ψ_norm h_L‖ ≤ L_norm * ‖v‖)
    (hbudget : ‖w_diff‖ * (L_norm * (P 0 * r₀ + ∑ l : Fin L, P (l.val + 1) * ρ l)) <
      inner ℝ w_diff (Ψ_norm h_L) - c_ref) :
    0 < inner ℝ w_diff (Ψ_norm (h_L + δ (Fin.last L))) - c_ref := by
  let r_hid : ℝ := P 0 * r₀ + ∑ l : Fin L, P (l.val + 1) * ρ l
  have htele := telescoped_huber_multiblock_tube_bound L J δ ρ herr P hP_nn hP
  have hδL_le : ‖δ (Fin.last L)‖ ≤ r_hid := by
    dsimp [r_hid]
    have hp0 : P 0 * ‖δ 0‖ ≤ P 0 * r₀ := mul_le_mul_of_nonneg_left hδ₀ (hP_nn 0)
    linarith
  have hrhid_nn : 0 ≤ r_hid := (norm_nonneg _).trans hδL_le
  have hrad_nn : 0 ≤ L_norm * r_hid := mul_nonneg hL_nn hrhid_nn
  have hnorm_dist : ‖Ψ_norm (h_L + δ (Fin.last L)) - Ψ_norm h_L‖ ≤ L_norm * r_hid :=
    (hΨ_lip (δ (Fin.last L))).trans (mul_le_mul_of_nonneg_left hδL_le hL_nn)
  have hall := (dpo_preference_ranking_ball_iff w_diff (Ψ_norm h_L) c_ref (L_norm * r_hid) hrad_nn).mpr hbudget
  exact hall (Ψ_norm (h_L + δ (Fin.last L))) hnorm_dist

/-- **End-to-End `Fin L` Telescoped Multi-Block `P3` `NormalizedReadBall` Certificate (`WV10_9`):**
composes arbitrary-depth `Fin L` telescoped suffix-operator tubes directly into
`NormalizedReadBall.strict_threshold_iff` (`P3`)! -/
theorem telescoped_multiblock_p3_normalized_read_strict_certificate
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (L : ℕ) (J : Fin L → E →ₗ[ℝ] E) (δ : Fin (L + 1) → E) (ρ : Fin L → ℝ)
    (herr : ∀ l : Fin L, ‖δ l.succ - J l (δ l.castSucc)‖ ≤ ρ l)
    (P : ℕ → ℝ) (hP_nn : ∀ k, 0 ≤ P k)
    (hP : ∀ k (w : E),
      ‖((List.ofFn (fun l : Fin L => J l)).drop k |>.foldr (fun f acc => acc.comp f) LinearMap.id) w‖ ≤
        P k * ‖w‖)
    (e v u : E) (D eps A b r₀ mu c : ℝ)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 ≤ A) (_hr₀ : 0 ≤ r₀)
    (he : ‖e‖ = 1) (hv : inner ℝ e v = 0) (hu : ‖u‖ = 1) (heu : inner ℝ e u = 0)
    (hδ₀ : ‖δ 0‖ ≤ r₀)
    (henv : ∀ t : ℝ, (t - mu) ^ 2 ≤ (P 0 * r₀ + ∑ l : Fin L, P (l.val + 1) * ρ l) ^ 2 →
      c < envelope D eps A b (P 0 * r₀ + ∑ l : Fin L, P (l.val + 1) * ρ l) mu ‖v‖ t) :
    c < read D eps A b e (mu • e + v + δ (Fin.last L)) := by
  let r_hid : ℝ := P 0 * r₀ + ∑ l : Fin L, P (l.val + 1) * ρ l
  have htele := telescoped_huber_multiblock_tube_bound L J δ ρ herr P hP_nn hP
  have hδL_le : ‖δ (Fin.last L)‖ ≤ r_hid := by
    dsimp [r_hid]
    have hp0 : P 0 * ‖δ 0‖ ≤ P 0 * r₀ := mul_le_mul_of_nonneg_left hδ₀ (hP_nn 0)
    linarith
  have hball_all : ∀ x : E, ‖x - (mu • e + v)‖ ^ 2 ≤ r_hid ^ 2 → c < read D eps A b e x :=
    (strict_threshold_iff D eps A b r_hid mu c e v u hD heps hA he hv hu heu).mpr henv
  have hsub : (mu • e + v + δ (Fin.last L)) - (mu • e + v) = δ (Fin.last L) := by abel
  have hsq : ‖(mu • e + v + δ (Fin.last L)) - (mu • e + v)‖ ^ 2 ≤ r_hid ^ 2 := by
    rw [hsub]
    exact pow_le_pow_left₀ (norm_nonneg _) hδL_le 2
  exact hball_all (mu • e + v + δ (Fin.last L)) hsq

end EndToEndMultiBlockDPOWarranty

end AtlasWhitebox.Training.EndToEndMultiBlockDPOAndRefusalTubeWarranty
