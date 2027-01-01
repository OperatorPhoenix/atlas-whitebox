import AtlasWhitebox.Attention.AttentionFeatureFiber

/-! Completion of an unmeasured attention row from its normalized ratios
and a saturated centered score border. -/

namespace AtlasWhitebox.Attention.BorderedAttentionRows

open scoped BigOperators Matrix

theorem normalized_three_key_row_from_ratios (p q : Fin 3 → ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (hs : p 0 + p 1 + p 2 = 1) (ht : q 0 + q 1 + q 2 = 1)
    (h0 : p 0 / p 1 = q 0 / q 1) (h2 : p 2 / p 1 = q 2 / q 1) : p = q := by
  have hc0 := (div_eq_div_iff (hp 1).ne' (hq 1).ne').mp h0
  have hc2 := (div_eq_div_iff (hp 1).ne' (hq 1).ne').mp h2
  have h1 : p 1 = q 1 := by
    linear_combination q 1 * hs - p 1 * ht - hc0 - hc2
  rw [h1] at hc0 hc2
  have hzero := mul_right_cancel₀ (hq 1).ne' hc0
  have htwo := mul_right_cancel₀ (hq 1).ne' hc2
  funext i
  fin_cases i <;> assumption

/-- Two candidate rows share the self/anchor ratio from the fresh-query
border. A compatible saturated score rectangle forces the variable/anchor
ratio and hence all three probabilities. -/
theorem row_unique_of_saturated_log_odds_border {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ)
    (u : Fin m → ℝ) (v : Fin n → ℝ) (a : ℝ) (p q : Fin 3 → ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (hs : p 0 + p 1 + p 2 = 1) (ht : q 0 + q 1 + q 2 = 1)
    (hself : p 2 / p 1 = q 2 / q 1)
    (hr : ∀ z ∈ ({p,q} : Finset (Fin 3 → ℝ)),
      (Matrix.of (Fin.cons (Fin.cons (Real.log (z 0 / z 1) - a) (u ᵥ* A))
        (fun i => Fin.cons ((A *ᵥ v) i) (A i)))).rank ≤ A.rank) : p = q := by
  have hcorner (z) (hz : z ∈ ({p,q} : Finset (Fin 3 → ℝ))) :=
    (AttentionFeatureFiber.saturated_bordered_corner A u v (Real.log (z 0/z 1)-a)).mp (hr z hz)
  apply normalized_three_key_row_from_ratios p q hp hq hs ht _ hself
  apply Real.log_injOn_pos (div_pos (hp 0) (hp 1)) (div_pos (hq 0) (hq 1))
  linarith [hcorner p (by simp), hcorner q (by simp)]

end AtlasWhitebox.Attention.BorderedAttentionRows
