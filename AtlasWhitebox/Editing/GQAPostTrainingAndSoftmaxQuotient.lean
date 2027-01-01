import Mathlib

/-!
# Grouped-Query Attention (`GQA`) Post-Training Differential & Softmax Shift-Quotient Unembedding

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) completing whole-block `Instruct − Base` Transformer model diffing
alongside `PostTrainingSwiGLUDiffDecomposition`:

1. **Grouped-Query Attention (`GQA`) 3-Channel `OV` & Group-Broadcast Laws (`GQ1`):**
   - `gqa_ov_three_channel_diff`: for `H` query heads mapped to `G` shared KV groups via
     `grp : Fin H → Fin G` (e.g., `H = 32, G = 8` in `Llama-3.1-8B`), the head-summed `OV`
     post-training differential decomposes identically into:
       (1) `∑_h dWO_h * WV_{grp(h)}` (*head-specific output specialization on base KV*),
       (2) `∑_h WO_h * dWV_{grp(h)}` (*value-edit broadcast through base output heads*), and
       (3) `∑_h dWO_h * dWV_{grp(h)}` (*emergent `OV` cross-circuit*).
   - `gqa_kv_group_broadcast_grouping`: proves `∑_h WO_h * dWV_{grp(h)} = ∑_g (∑_{grp(h)=g} WO_h) * dWV_g`,
     demonstrating how every KV-group value edit `dWV_g` couples all `H / G` query heads in group `g`!
2. **RoPE `2 × 2` Euclidean Norm Invariance & `QK` Bilinear Differential (`GQ2`):**
   - `rope2d_norm_invariance`: exact `2 × 2` Rotary Position Embedding rotation preserves squared
     Euclidean norm (`(q₀ cos θ - q₁ sin θ)² + (q₀ sin θ + q₁ cos θ)² = q₀² + q₁²`), so spectral
     operator bounds on `dWQ` and `dWK` hold uniformly across all sequence positions!
   - `gqa_qk_bilinear_three_channel_diff`: exact 3-channel bilinear `QK` routing-score differential.
3. **Softmax Shift-Quotient Unembedding & Glitch-Mode Pythagorean Law (`GQ3`):**
   - `softmax_shift_margin_invariance` & `softmax_shift_prob_invariance`: subtracting any scalar
     `c` (specifically `c = ⟨w̄_U, h⟩`, row-centering `W_U ↦ (I - (1/V) 1 1ᵀ) W_U`) leaves **all
     pairwise logit margins AND all Softmax probabilities identically unchanged**!
   - `centered_logits_pythagorean_bias`: `∑_v (z_v)² = ∑_v (z_v - μ)² + V * μ²`, proving that
     uncentered `lm_head` projections strictly inflate squared norm by the non-semantic Softmax
     gauge mode `V * ⟨w̄_U, h⟩²` (responsible for anomalous-norm BPE glitch tokens in raw readout scans)!
-/

set_option autoImplicit false

namespace AtlasWhitebox.Editing.GQAPostTrainingAndSoftmaxQuotient

open scoped BigOperators Matrix
open Finset Matrix

/-! ## Section 1: Grouped-Query Attention (`GQA`) `OV` Differential & Group Broadcast (`GQ1`) -/

section GQAOVDifferential

/-- **Exact 3-Channel `GQA` `OV` Differential (`GQ1`):**
decomposes `∑_h (WO_h + dWO_h)(WV_{grp(h)} + dWV_{grp(h)}) - ∑_h WO_h WV_{grp(h)}` with zero residual. -/
theorem gqa_ov_three_channel_diff {H G d : ℕ}
    (grp : Fin H → Fin G)
    (WO dWO : Fin H → Matrix (Fin d) (Fin d) ℝ)
    (WV dWV : Fin G → Matrix (Fin d) (Fin d) ℝ) :
    (∑ h : Fin H, (WO h + dWO h) * (WV (grp h) + dWV (grp h))) -
      (∑ h : Fin H, WO h * WV (grp h)) =
    (∑ h : Fin H, dWO h * WV (grp h)) +
      (∑ h : Fin H, WO h * dWV (grp h)) +
      (∑ h : Fin H, dWO h * dWV (grp h)) := by
  have hexp : ∀ h : Fin H,
      (WO h + dWO h) * (WV (grp h) + dWV (grp h)) =
        WO h * WV (grp h) + dWO h * WV (grp h) + WO h * dWV (grp h) + dWO h * dWV (grp h) := by
    intro h
    simp only [Matrix.add_mul, Matrix.mul_add]
    abel
  simp_rw [hexp, Finset.sum_add_distrib]
  abel

/-- **GQA Shared-KV Group Broadcast Law:**
an edit `dWV g` to KV group `g` acts simultaneously through the summed base output projection
`∑_{grp(h) = g} WO_h` of all query heads sharing group `g`! -/
theorem gqa_kv_group_broadcast_grouping {H G d : ℕ}
    (grp : Fin H → Fin G)
    (WO : Fin H → Matrix (Fin d) (Fin d) ℝ)
    (dWV : Fin G → Matrix (Fin d) (Fin d) ℝ) :
    (∑ h : Fin H, WO h * dWV (grp h)) =
      ∑ g : Fin G, (∑ h ∈ Finset.univ.filter (fun h => grp h = g), WO h) * dWV g := by
  calc (∑ h : Fin H, WO h * dWV (grp h))
      = ∑ h : Fin H, ∑ g : Fin G, (if grp h = g then WO h * dWV g else 0) := by
          refine Finset.sum_congr rfl fun h _ => ?_
          simp
    _ = ∑ g : Fin G, ∑ h : Fin H, (if grp h = g then WO h * dWV g else 0) := Finset.sum_comm
    _ = ∑ g : Fin G, (∑ h ∈ Finset.univ.filter (fun h => grp h = g), WO h) * dWV g := by
          refine Finset.sum_congr rfl fun g _ => ?_
          rw [Finset.sum_mul, ← Finset.sum_filter]

end GQAOVDifferential

/-! ## Section 2: Position-Uniform `RoPE` Norm Invariance & `QK` Differential (`GQ2`) -/

section RoPEAndQKDifferential

/-- **Exact `2 × 2` RoPE Rotation Norm Invariance (`GQ2`):**
rotary angle `θ` preserves squared Euclidean norm identically for all `θ, q₀, q₁ ∈ ℝ`. -/
theorem rope2d_norm_invariance (θ q0 q1 : ℝ) :
    (q0 * Real.cos θ - q1 * Real.sin θ) ^ 2 + (q0 * Real.sin θ + q1 * Real.cos θ) ^ 2 =
      q0 ^ 2 + q1 ^ 2 := by
  linear_combination (q0 ^ 2 + q1 ^ 2) * Real.cos_sq_add_sin_sq θ

/-- **Exact 3-Channel `GQA` `QK` Attention-Score Differential:**
for any RoPE-rotated query `q + dq` and shared-group key `k + dk`, the attention dot product
shifts by `⟨dq, k⟩ + ⟨q, dk⟩ + ⟨dq, dk⟩`. -/
theorem gqa_qk_bilinear_three_channel_diff {d_h : ℕ}
    (q dq k dk : Fin d_h → ℝ) :
    (∑ j : Fin d_h, (q j + dq j) * (k j + dk j)) - (∑ j : Fin d_h, q j * k j) =
      (∑ j : Fin d_h, dq j * k j) +
      (∑ j : Fin d_h, q j * dk j) +
      (∑ j : Fin d_h, dq j * dk j) := by
  rw [← Finset.sum_sub_distrib]
  repeat rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => by ring

end RoPEAndQKDifferential

/-! ## Section 3: Softmax Shift-Quotient Unembedding & Glitch-Mode Elimination (`GQ3`) -/

section SoftmaxShiftQuotient

/-- **Pairwise Logit-Margin Shift Invariance:**
subtracting common mode `c` preserves all token log-odds differences identically. -/
theorem softmax_shift_margin_invariance {V : ℕ} (z : Fin V → ℝ) (c : ℝ) (v1 v2 : Fin V) :
    (z v1 - c) - (z v2 - c) = z v1 - z v2 := by
  ring

/-- **Exact Softmax Probability Shift Invariance:**
shifting every logit by `-c` leaves every Softmax probability unchanged! -/
theorem softmax_shift_prob_invariance {V : ℕ} (z : Fin V → ℝ) (c : ℝ) (v0 : Fin V) :
    Real.exp (z v0 - c) / (∑ v : Fin V, Real.exp (z v - c)) =
      Real.exp (z v0) / (∑ v : Fin V, Real.exp (z v)) := by
  have hexp : ∀ v : Fin V, Real.exp (z v - c) = Real.exp (z v) * Real.exp (-c) := by
    intro v
    rw [sub_eq_add_neg, Real.exp_add]
  simp_rw [hexp, ← Finset.sum_mul]
  exact mul_div_mul_right (Real.exp (z v0)) (∑ v : Fin V, Real.exp (z v)) (Real.exp_ne_zero (-c))

/-- **Pythagorean Common-Mode Bias Decomposition (`GQ3`):**
centering logits `z ↦ z - μ` (`μ = (1/V) ∑_v z_v`, realized in weight space by row-centering
`W_U ↦ W_U - 1 w̄_Uᵀ`) strictly strips the non-semantic Softmax gauge energy `V * μ²`! -/
theorem centered_logits_pythagorean_bias {V : ℕ} (hV : 0 < V) (z : Fin V → ℝ) :
    let mu : ℝ := (∑ v : Fin V, z v) / (V : ℝ)
    (∑ v : Fin V, (z v) ^ 2) = (∑ v : Fin V, (z v - mu) ^ 2) + (V : ℝ) * mu ^ 2 := by
  intro mu
  have hV_ne : (V : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hV.ne'
  have hsum_z : (∑ v : Fin V, z v) = (V : ℝ) * mu := by
    dsimp [mu]
    field_simp [hV_ne]
  have hexpand : (∑ v : Fin V, (z v - mu) ^ 2) =
      (∑ v : Fin V, (z v) ^ 2) - 2 * mu * (∑ v : Fin V, z v) + (V : ℝ) * mu ^ 2 := by
    calc (∑ v : Fin V, (z v - mu) ^ 2)
        = ∑ v : Fin V, ((z v) ^ 2 - 2 * mu * z v + mu ^ 2) := by
            refine Finset.sum_congr rfl fun v _ => by ring
      _ = (∑ v : Fin V, ((z v) ^ 2 - 2 * mu * z v)) + ∑ _v : Fin V, mu ^ 2 :=
            Finset.sum_add_distrib
      _ = (∑ v : Fin V, (z v) ^ 2) - (∑ v : Fin V, 2 * mu * z v) + (V : ℝ) * mu ^ 2 := by
            rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_fin, nsmul_eq_mul]
      _ = (∑ v : Fin V, (z v) ^ 2) - 2 * mu * (∑ v : Fin V, z v) + (V : ℝ) * mu ^ 2 := by
            have hms : (∑ v : Fin V, 2 * mu * z v) = 2 * mu * (∑ v : Fin V, z v) := by
              simpa [mul_assoc] using (Finset.mul_sum (Finset.univ : Finset (Fin V)) z (2 * mu)).symm
            rw [hms]
  rw [hexpand, hsum_z]
  ring

end SoftmaxShiftQuotient

end AtlasWhitebox.Editing.GQAPostTrainingAndSoftmaxQuotient
