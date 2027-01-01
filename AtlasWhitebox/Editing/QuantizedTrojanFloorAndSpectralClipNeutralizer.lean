import Mathlib
import AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning
import AtlasWhitebox.Editing.NoEscapeWeightDiffTrojanPincer

/-!
# Post-Quantization Deadzone-vs-Survival Trojan Pincer & Certified Surgical Neutralizer

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) completing the `No-Escape` Trojan Pincer (`WV8_4–WV8_6`) across
hardware/low-bit quantization (`INT8`, `INT4`, deadzone RNE) and **certified surgical neutralization**:

1. **Quantization-Deadzone Annihilation of Sub-Floor Spread Trojans (`WV10_13`):**
   - `deadzone_quantizer_annihilates_subfloor_spread_trojan`: for any deadzone quantizer `Q`
     (`|w| < Δ_q / 2 → Q w = 0`), if an adaptive spread-spectrum attacker dilutes per-entry gate
     weights below `Δ_q / 2` to hide inside quantization rounding steps, **quantization itself
     annihilates `100%` of the trojan (`SwiGLU_{Q(ΔW)}(x) = 0` for all `x`)**!
2. **Post-Quantization Surviving-Payload No-Escape Pincer (`WV10_14`):**
   - `post_quantization_surviving_trojan_no_escape_pincer`: conversely, **any** trojan whose
     coherent cubic trigger payload `Φ_surv ≥ 0` survives quantization `Q` MUST satisfy
     `(∃ i, θ_τ ≤ |α̂_i β̂_i γ̂_i|) ∨ Φ_surv³ / θ_τ ≤ λ̂_d λ̂_g λ̂_u` directly on the quantized
     weight-diff Grams `qWd * qWdᵀ`, `qWgᵀ * qWg`, `qWuᵀ * qWu`!
3. **Joint Slot-Zeroing + Rank-1 Spectral-Projection Trojan Neutralizer (`WV10_15`):**
   - `joint_slot_and_spectral_trojan_neutralizer_exact_zero_and_benign_invariance`: zeroing
     sparse-flagged slots `S_flag` AND projecting unflagged gate rows orthogonal to the unit
     trigger direction `v_g` (`Wg_i - ⟨Wg_i, v_g⟩ v_g`) collapses the `SwiGLU` response along
     every trigger multiple `t · v_g` (`t ∈ ℝ`) to **identically `0` across all `k` neurons** while
     preserving **exact `0.0` drift** on every benign activation `x ⊥ v_g` outside `S_flag`!
-/

set_option autoImplicit false

namespace AtlasWhitebox.Editing.QuantizedTrojanFloorAndSpectralClipNeutralizer

open scoped BigOperators Matrix
open Finset Matrix
open AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning
open AtlasWhitebox.Editing.NoEscapeWeightDiffTrojanPincer

/-! ## Section 1: Deadzone Annihilation vs. Post-Quantization Survival Pincer (`WV10_13–14`) -/

section QuantizedTrojanPincer

/-- **Quantization-Deadzone Annihilation Law (`WV10_13`):**
if `|dWg i j| < Δ_q / 2` entrywise under deadzone quantizer `Q`, `SwiGLU_{Q(ΔW)}(x) = 0` everywhere! -/
theorem deadzone_quantizer_annihilates_subfloor_spread_trojan
    {k n m : ℕ}
    (Q : ℝ → ℝ) (Δ_q : ℝ)
    (hdead : ∀ w : ℝ, |w| < Δ_q / 2 → Q w = 0)
    (dWg dWu : Fin k → Fin n → ℝ) (dWd : Fin m → Fin k → ℝ)
    (hsub : ∀ (i : Fin k) (j : Fin n), |dWg i j| < Δ_q / 2)
    (x : Fin n → ℝ) (o : Fin m) :
    (∑ i : Fin k, Q (dWd o i) *
      (siluReal (vecDot (fun j => Q (dWg i j)) x) * vecDot (fun j => Q (dWu i j)) x)) = 0 := by
  have hsilu0 : siluReal 0 = 0 := by
    unfold siluReal
    simp
  refine Finset.sum_eq_zero fun i _ => ?_
  have hdot0 : vecDot (fun j => Q (dWg i j)) x = 0 := by
    unfold vecDot
    refine Finset.sum_eq_zero fun j _ => ?_
    dsimp only
    rw [hdead (dWg i j) (hsub i j), zero_mul]
  rw [hdot0, hsilu0, zero_mul, mul_zero]

/-- Squared L2 norm of `M.mulVec v` equals quadratic form `vᵀ (Mᵀ * M) v`. -/
private theorem sum_sq_mulVec_eq_quad_gram {r c : ℕ}
    (M : Matrix (Fin r) (Fin c) ℝ) (v : Fin c → ℝ) :
    (∑ i : Fin r, ((M.mulVec v) i) ^ 2) = ∑ j : Fin c, v j * ((Mᵀ * M).mulVec v) j := by
  have hlhs :
      (∑ i : Fin r, ((M.mulVec v) i) ^ 2) =
        ∑ i : Fin r, ∑ j : Fin c, ∑ l : Fin c, M i j * M i l * v j * v l := by
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [Matrix.mulVec, dotProduct]
    rw [sq, Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun l _ => by ring
  have hrhs :
      (∑ j : Fin c, v j * ((Mᵀ * M).mulVec v) j) =
        ∑ j : Fin c, ∑ l : Fin c, ∑ i : Fin r, M i j * M i l * v j * v l := by
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [Matrix.mulVec, dotProduct, Matrix.mul_apply, Matrix.transpose_apply]
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun l _ => ?_
    rw [Finset.sum_mul, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => by ring
  rw [hlhs, hrhs, Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Finset.sum_comm]

/-- **Post-Quantization Surviving-Payload No-Escape Pincer (`WV10_14`):**
any post-quantization diff `(qWg, qWu, qWd)` with surviving coherent payload `Φ_surv ≥ 0` on unit
vectors `d, g, u` MUST trip either the per-neuron `θ_τ` alarm or `Φ_surv³ / θ_τ ≤ lam_d * lam_g * lam_u`! -/
theorem post_quantization_surviving_trojan_no_escape_pincer
    {k n m : ℕ}
    (Q : ℝ → ℝ)
    (dWg dWu : Matrix (Fin k) (Fin n) ℝ)
    (dWd : Matrix (Fin m) (Fin k) ℝ)
    (d : Fin m → ℝ) (g u : Fin n → ℝ)
    (hd : ∑ o : Fin m, (d o) ^ 2 = 1)
    (hg : ∑ j : Fin n, (g j) ^ 2 = 1)
    (hu : ∑ j : Fin n, (u j) ^ 2 = 1)
    (lam_d lam_g lam_u Φ_surv θ_τ : ℝ)
    (hΦ_nn : 0 ≤ Φ_surv) (hθ_pos : 0 < θ_τ)
    (hspec_d : let qWd : Matrix (Fin m) (Fin k) ℝ := fun o i => Q (dWd o i)
      ∀ v : Fin m → ℝ, (∑ o : Fin m, v o * ((qWd * qWdᵀ).mulVec v) o) ≤ lam_d * (∑ o : Fin m, (v o) ^ 2))
    (hspec_g : let qWg : Matrix (Fin k) (Fin n) ℝ := fun i j => Q (dWg i j)
      ∀ v : Fin n → ℝ, (∑ j : Fin n, v j * ((qWgᵀ * qWg).mulVec v) j) ≤ lam_g * (∑ j : Fin n, (v j) ^ 2))
    (hspec_u : let qWu : Matrix (Fin k) (Fin n) ℝ := fun i j => Q (dWu i j)
      ∀ v : Fin n → ℝ, (∑ j : Fin n, v j * ((qWuᵀ * qWu).mulVec v) j) ≤ lam_u * (∑ j : Fin n, (v j) ^ 2))
    (hpayload : let qWg : Matrix (Fin k) (Fin n) ℝ := fun i j => Q (dWg i j)
      let qWu : Matrix (Fin k) (Fin n) ℝ := fun i j => Q (dWu i j)
      let qWd : Matrix (Fin m) (Fin k) ℝ := fun o i => Q (dWd o i)
      Φ_surv ≤ ∑ i : Fin k, |((qWdᵀ.mulVec d) i) * ((qWg.mulVec g) i) * ((qWu.mulVec u) i)|) :
    let qWg : Matrix (Fin k) (Fin n) ℝ := fun i j => Q (dWg i j)
    let qWu : Matrix (Fin k) (Fin n) ℝ := fun i j => Q (dWu i j)
    let qWd : Matrix (Fin m) (Fin k) ℝ := fun o i => Q (dWd o i)
    (∃ i : Fin k, θ_τ ≤ |((qWdᵀ.mulVec d) i) * ((qWg.mulVec g) i) * ((qWu.mulVec u) i)|) ∨
      Φ_surv ^ 3 / θ_τ ≤ lam_d * lam_g * lam_u := by
  intro qWg qWu qWd
  let α : Fin k → ℝ := fun i => (qWdᵀ.mulVec d) i
  let β : Fin k → ℝ := fun i => (qWg.mulVec g) i
  let γ : Fin k → ℝ := fun i => (qWu.mulVec u) i
  have hα_le : (∑ i : Fin k, (α i) ^ 2) ≤ lam_d := by
    dsimp [α]
    rw [sum_sq_mulVec_eq_quad_gram qWdᵀ d, Matrix.transpose_transpose]
    have hd1 := hspec_d d
    rw [hd, mul_one] at hd1
    exact hd1
  have hβ_le : (∑ i : Fin k, (β i) ^ 2) ≤ lam_g := by
    dsimp [β]
    rw [sum_sq_mulVec_eq_quad_gram qWg g]
    have hg1 := hspec_g g
    rw [hg, mul_one] at hg1
    exact hg1
  have hγ_le : (∑ i : Fin k, (γ i) ^ 2) ≤ lam_u := by
    dsimp [γ]
    rw [sum_sq_mulVec_eq_quad_gram qWu u]
    have hu1 := hspec_u u
    rw [hu, mul_one] at hu1
    exact hu1
  by_cases hex : ∃ i : Fin k, θ_τ ≤ |α i * β i * γ i|
  · exact Or.inl hex
  · refine Or.inr ?_
    push Not at hex
    have hτ : ∀ i : Fin k, |α i * β i * γ i| ≤ θ_τ := fun i => (hex i).le
    have hcube := cubic_am_gm_max_times_l2_triple_bound α β γ θ_τ hθ_pos.le hτ
    have hΦ3 : Φ_surv ^ 3 ≤
        θ_τ * (∑ i : Fin k, (α i) ^ 2) * (∑ i : Fin k, (β i) ^ 2) * (∑ i : Fin k, (γ i) ^ 2) :=
      (pow_le_pow_left₀ hΦ_nn hpayload 3).trans hcube
    have hd_nn : 0 ≤ ∑ i : Fin k, (α i) ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hg_nn : 0 ≤ ∑ i : Fin k, (β i) ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hu_nn : 0 ≤ ∑ i : Fin k, (γ i) ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hld_nn : 0 ≤ lam_d := hd_nn.trans hα_le
    have hlg_nn : 0 ≤ lam_g := hg_nn.trans hβ_le
    have hprod :
        (∑ i : Fin k, (α i) ^ 2) * (∑ i : Fin k, (β i) ^ 2) * (∑ i : Fin k, (γ i) ^ 2) ≤
          lam_d * lam_g * lam_u :=
      mul_le_mul (mul_le_mul hα_le hβ_le hg_nn hld_nn) hγ_le hu_nn (mul_nonneg hld_nn hlg_nn)
    rw [div_le_iff₀ hθ_pos]
    calc Φ_surv ^ 3
        ≤ θ_τ * ((∑ i : Fin k, (α i) ^ 2) * (∑ i : Fin k, (β i) ^ 2) * (∑ i : Fin k, (γ i) ^ 2)) := by
            linarith [hΦ3]
      _ ≤ θ_τ * (lam_d * lam_g * lam_u) := mul_le_mul_of_nonneg_left hprod hθ_pos.le
      _ = lam_d * lam_g * lam_u * θ_τ := by ring

end QuantizedTrojanPincer

/-! ## Section 2: Certified Joint Slot-Zeroing + Rank-1 Spectral-Projection Neutralizer (`WV10_15`) -/

section CertifiedTrojanNeutralizer

/-- **Certified Joint Slot-Zeroing + Rank-1 Spectral-Projection Neutralizer (`WV10_15`):**
annihilates all trigger multiples `t · v_g` (`= 0`) across both sparse-flagged and rank-1 spread
neurons while preserving exact `0.0` drift on orthogonal benign inputs `vecDot x v_g = 0`! -/
theorem joint_slot_and_spectral_trojan_neutralizer_exact_zero_and_benign_invariance
    {k n m : ℕ}
    (S_flag : Finset (Fin k))
    (Wg Wu : Fin k → Fin n → ℝ) (Wd : Fin m → Fin k → ℝ)
    (v_g : Fin n → ℝ) (hv_unit : vecDot v_g v_g = 1) :
    let Wg_neut : Fin k → Fin n → ℝ :=
      fun i j => if i ∈ S_flag then 0 else Wg i j - vecDot (Wg i) v_g * v_g j
    (∀ (t : ℝ) (o : Fin m),
      ∑ i : Fin k, Wd o i *
        (siluReal (vecDot (Wg_neut i) (fun j => t * v_g j)) * vecDot (Wu i) (fun j => t * v_g j)) = 0) ∧
    (∀ (x : Fin n → ℝ), vecDot x v_g = 0 → ∀ i ∉ S_flag,
      siluReal (vecDot (Wg_neut i) x) * vecDot (Wu i) x =
        siluReal (vecDot (Wg i) x) * vecDot (Wu i) x) := by
  intro Wg_neut
  have hsilu0 : siluReal 0 = 0 := by
    unfold siluReal
    simp
  refine ⟨?_, ?_⟩
  · intro t o
    refine Finset.sum_eq_zero fun i _ => ?_
    have hdot0 : vecDot (Wg_neut i) (fun j => t * v_g j) = 0 := by
      dsimp [Wg_neut]
      by_cases hi : i ∈ S_flag
      · simp [hi, vecDot]
      · simp only [hi, ↓reduceIte]
        have hexp :
            vecDot (fun j => Wg i j - vecDot (Wg i) v_g * v_g j) (fun j => t * v_g j) =
              t * vecDot (Wg i) v_g - t * vecDot (Wg i) v_g * vecDot v_g v_g := by
          unfold vecDot
          simp_rw [sub_mul, Finset.sum_sub_distrib, Finset.mul_sum]
          congr 1
          · refine Finset.sum_congr rfl fun j _ => by ring
          · refine Finset.sum_congr rfl fun j _ => ?_
            rw [← Finset.mul_sum]
            ring
        rw [hexp, hv_unit]
        ring
    rw [hdot0, hsilu0, zero_mul, mul_zero]
  · intro x hx_orth i hi_not
    have hv_orth : vecDot v_g x = 0 := by
      have hcomm : vecDot v_g x = vecDot x v_g := by
        unfold vecDot
        exact Finset.sum_congr rfl fun j _ => mul_comm _ _
      rw [hcomm, hx_orth]
    have hdot_eq : vecDot (Wg_neut i) x = vecDot (Wg i) x := by
      dsimp [Wg_neut]
      simp only [hi_not, ↓reduceIte]
      have hexp :
          vecDot (fun j => Wg i j - vecDot (Wg i) v_g * v_g j) x =
            vecDot (Wg i) x - vecDot (Wg i) v_g * vecDot v_g x := by
        unfold vecDot
        simp_rw [sub_mul, Finset.sum_sub_distrib, Finset.mul_sum]
        congr 1
        refine Finset.sum_congr rfl fun j _ => by ring
      rw [hexp, hv_orth, mul_zero, sub_zero]
    rw [hdot_eq]

end CertifiedTrojanNeutralizer

end AtlasWhitebox.Editing.QuantizedTrojanFloorAndSpectralClipNeutralizer
