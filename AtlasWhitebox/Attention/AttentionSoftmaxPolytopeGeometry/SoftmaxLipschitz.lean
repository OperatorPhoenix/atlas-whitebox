import AtlasWhitebox.Attention.AttentionSoftmaxPolytopeGeometry.SoftmaxJacobian

namespace AtlasWhitebox.Attention.AttentionSoftmaxPolytopeGeometry
open VerificationKernel.Foundations.DecisionContracts
open AtlasWhitebox.DecisionContracts

open scoped BigOperators
open Finset Matrix
open VerificationKernel.Mechanics.Recovered.SoftmaxRemainder
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity

noncomputable section

/-! ### 2. Sharp Softmax `ℓ₁`-vs-Oscillation (`1/2`) & `ℓ₁`-vs-`ℓ∞` (`1`) Lipschitz Law -/

section SoftmaxLipschitz

variable {ι : Type*} [Fintype ι]

/-- Vector softmax `softmaxVec z i = exp(z i) / ∑_j exp(z j)`. -/
def softmaxVec (z : ι → ℝ) (i : ι) : ℝ :=
  Real.exp (z i) / ∑ j, Real.exp (z j)

theorem softmaxVec_denom_pos [Nonempty ι] (z : ι → ℝ) : 0 < ∑ j, Real.exp (z j) := by
  obtain ⟨i₀⟩ := ‹Nonempty ι›
  exact Finset.sum_pos' (fun j _ => (Real.exp_pos (z j)).le)
    ⟨i₀, Finset.mem_univ i₀, Real.exp_pos (z i₀)⟩

theorem softmaxVec_pos [Nonempty ι] (z : ι → ℝ) (i : ι) : 0 < softmaxVec z i :=
  div_pos (Real.exp_pos (z i)) (softmaxVec_denom_pos z)

theorem softmaxVec_sum_one [Nonempty ι] (z : ι → ℝ) : ∑ i, softmaxVec z i = 1 := by
  unfold softmaxVec
  rw [← Finset.sum_div]
  exact div_self (ne_of_gt (softmaxVec_denom_pos z))

theorem softmaxVec_isStrictProbVec [Nonempty ι] (z : ι → ℝ) : IsStrictProbVec (softmaxVec z) :=
  ⟨softmaxVec_pos z, softmaxVec_sum_one z⟩

theorem softmaxVec_isProbVec [Nonempty ι] (z : ι → ℝ) : IsProbVec (softmaxVec z) :=
  (softmaxVec_isStrictProbVec z).toProbVec

theorem softmaxVec_shift (z : ι → ℝ) (c : ℝ) :
    softmaxVec (fun i => z i + c) = softmaxVec z := by
  ext i
  unfold softmaxVec
  have hsum : (∑ j, Real.exp (z j + c)) = (∑ j, Real.exp (z j)) * Real.exp c := by
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun j _ => Real.exp_add (z j) c
  rw [Real.exp_add, hsum, mul_div_mul_right _ _ (Real.exp_ne_zero c)]

/-- **Exact Directional Derivative of Softmax along `t ↦ z + t • v`:**
`d/dt (softmaxVec (z + t • v) i) = (softmaxJacobian (softmaxVec (z + t • v)) v) i`. -/
theorem hasDerivAt_softmaxVec_path [Nonempty ι] (z v : ι → ℝ) (i : ι) (t : ℝ) :
    HasDerivAt (fun s : ℝ => softmaxVec (fun j => z j + s * v j) i)
      (softmaxJacobian (softmaxVec (fun j => z j + t * v j)) v i) t := by
  have hexp : ∀ j : ι,
      HasDerivAt (fun s : ℝ => Real.exp (z j + s * v j))
        (Real.exp (z j + t * v j) * v j) t := by
    intro j
    have hlin : HasDerivAt (fun s : ℝ => z j + s * v j) (v j) t := by
      have h1 : HasDerivAt (fun s : ℝ => s * v j) (1 * v j) t :=
        (hasDerivAt_id t).mul_const (v j)
      simpa using h1.const_add (z j)
    exact hlin.exp
  have hden :
      HasDerivAt (fun s : ℝ => ∑ j : ι, Real.exp (z j + s * v j))
        (∑ j : ι, Real.exp (z j + t * v j) * v j) t :=
    HasDerivAt.fun_sum fun j _ => hexp j
  have hZne : (∑ j : ι, Real.exp (z j + t * v j)) ≠ 0 :=
    ne_of_gt (softmaxVec_denom_pos (fun j => z j + t * v j))
  have hq : HasDerivAt (fun s : ℝ => softmaxVec (fun j => z j + s * v j) i)
      ((Real.exp (z i + t * v i) * v i * ∑ j, Real.exp (z j + t * v j) -
          Real.exp (z i + t * v i) * ∑ j, Real.exp (z j + t * v j) * v j) /
        (∑ j, Real.exp (z j + t * v j)) ^ 2) t :=
    (hexp i).div hden hZne
  refine hq.congr_deriv ?_
  rw [softmaxJacobian_eq_diag_sub_outer]
  unfold softmaxVec
  set Z := ∑ j : ι, Real.exp (z j + t * v j)
  have hsum_div :
      (∑ j : ι, Real.exp (z j + t * v j) / Z * v j) =
        (∑ j : ι, Real.exp (z j + t * v j) * v j) / Z := by
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [hsum_div]
  field_simp [hZne]

/-- **Sharp Softmax `ℓ₁`-vs-Oscillation Contraction (`1/2`-Lipschitz):**
for every nonempty finite `ι` and every `z, z' : ι → ℝ` with `m ≤ z' i - z i ≤ M`,
`∑_i |softmax z' i - softmax z i| ≤ (1 / 2) * (M - m)`. -/
theorem softmax_l1_le_half_span [Nonempty ι] (z z' : ι → ℝ) {m M : ℝ}
    (hlo : ∀ i, m ≤ z' i - z i) (hhi : ∀ i, z' i - z i ≤ M) :
    ∑ i, |softmaxVec z' i - softmaxVec z i| ≤ (1 / 2 : ℝ) * (M - m) := by
  obtain ⟨i₀⟩ := ‹Nonempty ι›
  have hmM : m ≤ M := (hlo i₀).trans (hhi i₀)
  let s : ι → ℝ := fun i => if softmaxVec z i ≤ softmaxVec z' i then 1 else -1
  let v : ι → ℝ := fun i => z' i - z i
  let g : ℝ → ℝ := fun t => ∑ i, s i * softmaxVec (fun j => z j + t * v j) i
  let g' : ℝ → ℝ := fun t => ∑ i, s i * softmaxJacobian (softmaxVec (fun j => z j + t * v j)) v i
  have hderiv : ∀ t : ℝ, HasDerivAt g (g' t) t := fun t =>
    HasDerivAt.fun_sum fun i _ => (hasDerivAt_softmaxVec_path z v i t).const_mul (s i)
  obtain ⟨c, _, hc⟩ := exists_hasDerivAt_eq_slope g g' (by norm_num : (0 : ℝ) < 1)
    (fun t _ => (hderiv t).continuousAt.continuousWithinAt) (fun t _ => hderiv t)
  have hgap : g 1 - g 0 = ∑ i, |softmaxVec z' i - softmaxVec z i| := by
    have hz0 : (fun j => z j + (0 : ℝ) * v j) = z := by ext j; ring
    have hz1 : (fun j => z j + (1 : ℝ) * v j) = z' := by ext j; dsimp [v]; ring
    simp only [g, hz0, hz1, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    dsimp [s]
    split_ifs with hle
    · rw [abs_of_nonneg (sub_nonneg.mpr hle)]; ring
    · rw [abs_of_neg (sub_neg.mpr (lt_of_not_ge hle))]; ring
  have hslope : ∑ i, |softmaxVec z' i - softmaxVec z i| = g' c := by
    simpa [hgap] using hc.symm
  rw [hslope]
  have hle_abs : g' c ≤ ∑ i, |softmaxJacobian (softmaxVec (fun j => z j + c * v j)) v i| := by
    refine Finset.sum_le_sum fun i _ => ?_
    have hsabs : |s i| = 1 := by dsimp [s]; split_ifs <;> norm_num
    simpa [abs_mul, hsabs] using le_abs_self (s i * softmaxJacobian (softmaxVec (fun j => z j + c * v j)) v i)
  exact hle_abs.trans (softmaxJacobian_l1_le_half_span
    (softmaxVec_isProbVec (fun j => z j + c * v j)) v hmM hlo hhi)

/-- Oscillation form: `‖softmax z' - softmax z‖₁ ≤ (1 / 2) * osc (z' - z)`. -/
theorem softmax_l1_le_half_osc [Nonempty ι] (z z' : ι → ℝ) :
    ∑ i, |softmaxVec z' i - softmaxVec z i| ≤ (1 / 2 : ℝ) * osc (fun i => z' i - z i) :=
  softmax_l1_le_half_span z z'
    (fun i => Finset.inf'_le (fun j => z' j - z j) (Finset.mem_univ i))
    (fun i => Finset.le_sup' (fun j => z' j - z j) (Finset.mem_univ i))

/-- `ℓ∞` Lipschitz corollary: `|z' i - z i| ≤ R` implies `‖softmax z' - softmax z‖₁ ≤ R`. -/
theorem softmax_l1_le_linf [Nonempty ι] (z z' : ι → ℝ) {R : ℝ}
    (hR : ∀ i, |z' i - z i| ≤ R) :
    ∑ i, |softmaxVec z' i - softmaxVec z i| ≤ R := by
  have h := softmax_l1_le_half_span z z'
    (fun i => (abs_le.mp (hR i)).1) (fun i => (abs_le.mp (hR i)).2)
  linarith

/-! #### Exact Boundary Sharpness (`1/2` for `osc`, `1` for `ℓ∞`) -/

/-- Closed-form 2-coordinate softmax `ℓ₁` displacement along `![t, 0]` (`t ≥ 0`):
`‖softmax ![t, 0] - softmax ![0, 0]‖₁ = tanh (t / 2)`. -/
theorem softmax_fin2_l1_eq_tanh_half {t : ℝ} (ht : 0 ≤ t) :
    ∑ i : Fin 2, |softmaxVec ![t, 0] i - softmaxVec ![0, 0] i| = Real.tanh (t / 2) := by
  unfold softmaxVec
  simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_fin_one,
    Real.exp_zero]
  have h1 : (1 : ℝ) + 1 = 2 := by norm_num
  rw [h1]
  have hege : 1 ≤ Real.exp t := Real.one_le_exp ht
  have hden : 0 < Real.exp t + 1 := by positivity
  have hdiff0 : Real.exp t / (Real.exp t + 1) - 1 / 2 = (Real.exp t - 1) / (2 * (Real.exp t + 1)) := by
    field_simp; ring
  have hdiff1 : 1 / (Real.exp t + 1) - 1 / 2 = -((Real.exp t - 1) / (2 * (Real.exp t + 1))) := by
    field_simp; ring
  rw [hdiff0, hdiff1, abs_neg, abs_of_nonneg (div_nonneg (by linarith) (by positivity))]
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
  have hden2 : Real.exp (t / 2) + Real.exp (-(t / 2)) ≠ 0 := by positivity
  have hmul : Real.exp (t / 2) * Real.exp (-(t / 2)) = 1 := by
    rw [← Real.exp_add]; simp
  have hsq : Real.exp (t / 2) * Real.exp (t / 2) = Real.exp t := by
    rw [← Real.exp_add]; congr 1; ring
  have hden_ne : Real.exp t + 1 ≠ 0 := ne_of_gt hden
  field_simp
  rw [← hsq]
  have hring :
      (Real.exp (t / 2) * Real.exp (t / 2) - 1) * (1 + 1) *
          (Real.exp (t / 2) + Real.exp (-(t / 2))) -
        2 * (Real.exp (t / 2) * Real.exp (t / 2) + 1) *
          (Real.exp (t / 2) - Real.exp (-(t / 2))) =
        4 * Real.exp (t / 2) * (Real.exp (t / 2) * Real.exp (-(t / 2)) - 1) := by ring
  rw [hmul, sub_self, mul_zero] at hring
  linarith

/-- **Sharpness of the `1/2` Oscillation Constant:**
for EVERY `L < 1 / 2`, there exists `t > 0` with `osc (![t, 0] - ![0, 0]) = t` such that
`L * t < ‖softmax ![t, 0] - softmax ![0, 0]‖₁`. -/
theorem softmax_half_osc_sharp {L : ℝ} (hL : L < 1 / 2) :
    ∃ t : ℝ, 0 < t ∧
      osc (fun i : Fin 2 => (![t, 0] : Fin 2 → ℝ) i - (![0, 0] : Fin 2 → ℝ) i) = t ∧
      L * t < ∑ i : Fin 2, |softmaxVec ![t, 0] i - softmaxVec ![0, 0] i| := by
  have htanh0 : HasDerivAt Real.tanh 1 ((0 : ℝ) / 2) := by
    have h : HasDerivAt (fun x : ℝ => Real.sinh x / Real.cosh x)
        ((Real.cosh 0 * Real.cosh 0 - Real.sinh 0 * Real.sinh 0) / Real.cosh 0 ^ 2) 0 :=
      (Real.hasDerivAt_sinh 0).div (Real.hasDerivAt_cosh 0) (by simp)
    have h1 : HasDerivAt (fun x : ℝ => Real.sinh x / Real.cosh x) 1 0 := by simpa using h
    simpa [zero_div] using h1.congr_of_eventuallyEq (Filter.Eventually.of_forall Real.tanh_eq_sinh_div_cosh)
  have hderiv : HasDerivAt (fun s : ℝ => Real.tanh (s / 2)) (1 / 2) 0 := by
    have hc := htanh0.comp (0 : ℝ) (by simpa using (hasDerivAt_id (0 : ℝ)).div_const (2 : ℝ))
    simpa [Function.comp_def] using hc
  have hev : ∀ᶠ t : ℝ in nhdsWithin 0 (Set.Ioi 0),
      L < t⁻¹ • (Real.tanh ((0 + t) / 2) - Real.tanh (0 / 2)) :=
    hderiv.tendsto_slope_zero_right.eventually (Ioi_mem_nhds hL)
  haveI : (nhdsWithin (0 : ℝ) (Set.Ioi 0)).NeBot := nhdsWithin_Ioi_neBot le_rfl
  obtain ⟨t, hgt, ht_pos⟩ := (hev.and self_mem_nhdsWithin).exists
  refine ⟨t, ht_pos, ?_, ?_⟩
  · have hfun : (fun i : Fin 2 => (![t, 0] : Fin 2 → ℝ) i - (![0, 0] : Fin 2 → ℝ) i) = ![t, 0] := by
      ext i; fin_cases i <;> simp
    rw [osc, hfun]
    have hsup : (univ : Finset (Fin 2)).sup' univ_nonempty ![t, 0] = t :=
      le_antisymm (Finset.sup'_le _ _ fun i _ => by fin_cases i <;> simp [ht_pos.le])
        (Finset.le_sup' ![t, 0] (Finset.mem_univ (0 : Fin 2)))
    have hinf : (univ : Finset (Fin 2)).inf' univ_nonempty ![t, 0] = 0 :=
      le_antisymm (Finset.inf'_le ![t, 0] (Finset.mem_univ (1 : Fin 2)))
        (Finset.le_inf' _ _ fun i _ => by fin_cases i <;> simp [ht_pos.le])
    rw [hsup, hinf, sub_zero]
  · simp only [zero_add, zero_div, Real.tanh_zero, sub_zero, smul_eq_mul] at hgt
    rw [softmax_fin2_l1_eq_tanh_half ht_pos.le]
    have hmul := mul_lt_mul_of_pos_right hgt ht_pos
    rwa [inv_mul_eq_div, div_mul_cancel₀ _ ht_pos.ne'] at hmul

/-- **Sharpness of the `1` `ℓ∞` Constant:**
for EVERY `L < 1`, there exists `t > 0` with `|![t, -t] i - ![0, 0] i| = t` such that
`L * t < ‖softmax ![t, -t] - softmax ![0, 0]‖₁`. -/
theorem softmax_linf_sharp {L : ℝ} (hL : L < 1) :
    ∃ t : ℝ, 0 < t ∧
      (∀ i : Fin 2, |(![t, -t] : Fin 2 → ℝ) i - (![0, 0] : Fin 2 → ℝ) i| = t) ∧
      L * t < ∑ i : Fin 2, |softmaxVec ![t, -t] i - softmaxVec ![0, 0] i| := by
  obtain ⟨s, hs, _, hgt⟩ := softmax_half_osc_sharp (L := L / 2) (by linarith)
  refine ⟨s / 2, half_pos hs, ?_, ?_⟩
  · intro i
    fin_cases i
    · simp [abs_of_pos (half_pos hs)]
    · simp [abs_of_pos (half_pos hs)]
  · have hshift : softmaxVec ![s / 2, -(s / 2)] = softmaxVec ![s, 0] := by
      have harg : (fun i : Fin 2 => (![s / 2, -(s / 2)] : Fin 2 → ℝ) i + s / 2) = ![s, 0] := by
        ext i; fin_cases i <;> simp
      rw [← harg, softmaxVec_shift]
    rw [hshift]
    linarith

end SoftmaxLipschitz

end

end AtlasWhitebox.Attention.AttentionSoftmaxPolytopeGeometry
