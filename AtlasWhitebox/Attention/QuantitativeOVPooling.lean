import AtlasWhitebox.Attention.ProjectedValuePooling

/-! # Quantitative separation of trained attention outputs under value pooling -/

namespace AtlasWhitebox.Attention.ProjectedValuePooling

open scoped BigOperators

/-- A single two-coordinate minor of three projected values certifies the affine-independence
premise needed to identify the entire attention row from the head's residual write. -/
theorem three_values_independent_of_minor {D : Type*} (V : Fin 3 → D → ℝ) (x y : D)
    (det : (V 0 x - V 2 x)*(V 1 y - V 2 y) - (V 1 x - V 2 x)*(V 0 y - V 2 y) ≠ 0) :
    AffineIndependent ℝ V := by
  rw [affineIndependent_iff_of_fintype]
  intro w hw hv j
  rw [Finset.weightedVSub_eq_linear_combination _ hw] at hv
  rw [Fin.sum_univ_three] at hw hv
  have coord (c : D) : w 0 * (V 0 c - V 2 c) + w 1 * (V 1 c - V 2 c) = 0 := by
    have e := congrFun hv c
    change w 0 * V 0 c + w 1 * V 1 c + w 2 * V 2 c = 0 at e
    linear_combination e - (V 2 c) * hw
  have h0 : w 0 = 0 := by
    apply (mul_eq_zero.mp ?_).resolve_right det
    linear_combination (V 1 y - V 2 y) * coord x - (V 1 x - V 2 x) * coord y
  have h1 : w 1 = 0 := by
    apply (mul_eq_zero.mp ?_).resolve_right det
    linear_combination (V 0 x - V 2 x) * coord y - (V 0 y - V 2 y) * coord x
  fin_cases j <;> simp_all

private theorem conditional_residual_bound {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (a b m t c : ℝ) (ht : 0 ≤ t) (ht' : t ≤ 1) (u v : E)
    (h : ∀ s z : ℝ, max |s| |z| ≤ c * ‖s • u + z • v‖) :
    |a - t*(a+b)| ≤ c * ‖(a-m*t) • u + (b-m*(1-t)) • v‖ := by
  let B := c * ‖(a-m*t) • u + (b-m*(1-t)) • v‖
  obtain ⟨ha, hb⟩ := max_le_iff.mp (h (a-m*t) (b-m*(1-t)))
  change |a - t*(a+b)| ≤ B
  calc
    |a - t*(a+b)| = |(1-t)*(a-m*t) - t*(b-m*(1-t))| := by congr 1; ring
    _ ≤ |(1-t)*(a-m*t)| + |t*(b-m*(1-t))| := abs_sub _ _
    _ = (1-t)*|a-m*t| + t*|b-m*(1-t)| := by
      rw [abs_mul, abs_mul, abs_of_nonneg (sub_nonneg.mpr ht'), abs_of_nonneg ht]
    _ ≤ (1-t)*B + t*B := add_le_add (mul_le_mul_of_nonneg_left ha (sub_nonneg.mpr ht'))
      (mul_le_mul_of_nonneg_left hb ht)
    _ = B := by ring

/-- Any common within-group fraction, even with two freely chosen coarse group masses,
incurs enough residual-write error to explain the determinant of the fine probabilities. -/
theorem two_row_write_error_floor {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (a b a' b' m m' t c c' : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) (ha' : 0 ≤ a') (hb' : 0 ≤ b')
    (ht : 0 ≤ t) (ht' : t ≤ 1) (hc : 0 ≤ c) (hc' : 0 ≤ c') (u v u' v' : E)
    (h : ∀ s z : ℝ, max |s| |z| ≤ c * ‖s • u + z • v‖)
    (h' : ∀ s z : ℝ, max |s| |z| ≤ c' * ‖s • u' + z • v'‖) :
    let d := ‖(a - m*t) • u + (b - m*(1-t)) • v‖
    let d' := ‖(a' - m'*t) • u' + (b' - m'*(1-t)) • v'‖
    |a*b' - a'*b| ≤ (c*(a'+b') + c'*(a+b)) * max d d' := by
  intro d d'
  have h₀ := conditional_residual_bound a b m t c ht ht' u v h
  have h₁ := conditional_residual_bound a' b' m' t c' ht ht' u' v' h'
  have h₀' : |a - t*(a+b)| ≤ c * max d d' :=
    h₀.trans (mul_le_mul_of_nonneg_left (le_max_left d d') hc)
  have h₁' : |a' - t*(a'+b')| ≤ c' * max d d' :=
    h₁.trans (mul_le_mul_of_nonneg_left (le_max_right d d') hc')
  calc
    |a*b' - a'*b| = |(a - t*(a+b))*(a'+b') - (a' - t*(a'+b'))*(a+b)| := by congr 1; ring
    _ ≤ |(a - t*(a+b))*(a'+b')| + |(a' - t*(a'+b'))*(a+b)| := abs_sub _ _
    _ = |a-t*(a+b)| * (a'+b') + |a'-t*(a'+b')| * (a+b) := by
      rw [abs_mul, abs_mul, abs_of_nonneg (add_nonneg ha hb), abs_of_nonneg (add_nonneg ha' hb')]
    _ ≤ (c*max d d')*(a'+b') + (c'*max d d')*(a+b) := add_le_add
      (mul_le_mul_of_nonneg_right h₀' (add_nonneg ha' hb'))
      (mul_le_mul_of_nonneg_right h₁' (add_nonneg ha hb))
    _ = _ := by ring

end AtlasWhitebox.Attention.ProjectedValuePooling
