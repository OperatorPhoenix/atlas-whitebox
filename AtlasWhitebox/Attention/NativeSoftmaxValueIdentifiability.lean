import AtlasWhitebox.Attention.AttentionIntrinsicGauge

/-! # Identifying native fixed-key softmax rows from their projected values

This is the normalized attention specialization of sign-vector injectivity for
exponential maps (Müller et al., arXiv:1311.5493). The two queries use the same
address bias. A counterexample may require a particular choice of that bias.
-/

namespace AtlasWhitebox.Attention.NativeSoftmaxValueIdentifiability

open scoped BigOperators
open AtlasWhitebox.Attention.AttentionIntrinsicGauge

private theorem positive_exp_step (h f : ℝ) (hz : h = 0 ↔ f = 0) (hp : 0 < h ↔ 0 < f) :
    ∃ w : ℝ, 0 < w ∧ w * Real.exp f = w + h := by
  by_cases hf : f = 0
  · exact ⟨1, zero_lt_one, by simp [hf, hz.mpr hf]⟩
  have he : Real.exp f - 1 ≠ 0 := sub_ne_zero.mpr (fun hh => hf (Real.exp_injective (hh.trans Real.exp_zero.symm)))
  refine ⟨h / (Real.exp f - 1), ?_, ?_⟩
  · by_cases pos : 0 < f
    · exact div_pos (hp.mpr pos) (sub_pos.mpr (Real.one_lt_exp_iff.mpr pos))
    · have hneg : h < 0 := lt_of_le_of_ne (le_of_not_gt (fun hh => pos (hp.mp hh)))
        (fun hh => hf (hz.mp hh))
      exact div_pos_of_neg_of_neg hneg (sub_neg.mpr (Real.exp_lt_one_iff.mpr
        (lt_of_le_of_ne (le_of_not_gt pos) hf)))
  · field_simp
    ring

/-- Complete finite sign obstruction for row identifiability at all common address biases.
Keys and projected values are fixed. Equality means equality of the attention rows,
so unobservable translations of the query are allowed. -/
theorem uniform_bias_identifiability_iff_no_sign_witness {K D E : Type*} [Fintype K] [Nonempty K]
    [Fintype D] [AddCommGroup E] [Module ℝ E] (key : K → D → ℝ) (v : K → E) :
    let A := fun (b : K → ℝ) (q : D → ℝ) =>
      rowSoftmax (fun u j => b j + ∑ a, u a * key j a) q
    (∀ (b : K → ℝ) (q q' : D → ℝ), (∑ j, A b q j • v j) = (∑ j, A b q' j • v j) →
      A b q = A b q') ↔ ¬ ∃ (h : K → ℝ) (d : D → ℝ) (s : ℝ), h ≠ 0 ∧
        (∑ j, h j) = 0 ∧ (∑ j, h j • v j) = 0 ∧
        ∀ j, (h j = 0 ↔ s + ∑ a, d a * key j a = 0) ∧ (0 < h j ↔ 0 < s + ∑ a, d a * key j a) := by
  classical
  intro A
  constructor
  · intro identify
    rintro ⟨h, d, s, hne, hmass, hvalues, hsign⟩
    let dot := fun j : K => ∑ a, d a * key j a
    choose w hwpos he using fun j => positive_exp_step (h j) (s + dot j) (hsign j).1 (hsign j).2
    let S := ∑ j, w j
    have hS : 0 < S := Finset.sum_pos (fun j _ => hwpos j) Finset.univ_nonempty
    let b := fun j => Real.log (w j)
    have h₀ (j : K) : A b 0 j = w j / S := by
      simp [A, rowSoftmax, b, S, Real.exp_log (hwpos _)]
    have hnum (j : K) : Real.exp (b j + dot j) = (w j + h j) / Real.exp s := by
      apply (eq_div_iff (Real.exp_pos _).ne').mpr
      rw [← Real.exp_add, show b j + dot j + s = b j + (s + dot j) by ring,
        Real.exp_add, show Real.exp (b j) = w j from Real.exp_log (hwpos j), he j]
    have h₁ (j : K) : A b d j = (w j + h j) / S := by
      change Real.exp (b j + dot j) / (∑ k, Real.exp (b k + dot k)) = _
      simp_rw [hnum]
      rw [← Finset.sum_div, Finset.sum_add_distrib, hmass, add_zero]
      exact div_div_div_cancel_right₀ (Real.exp_pos _).ne' _ _
    have hv : (∑ j, (A b d j) • v j) = ∑ j, (A b 0 j) • v j := by
      simp_rw [h₁, h₀, div_eq_inv_mul, mul_smul, add_smul]
      rw [← Finset.smul_sum, ← Finset.smul_sum, Finset.sum_add_distrib, hvalues, add_zero]
    have eqs := identify b d 0 hv
    apply hne
    funext j
    have hh := congrFun eqs j
    rw [h₁, h₀, div_left_inj' hS.ne'] at hh
    change h j = 0
    linarith
  · intro noWitness b q q' hout
    by_contra different
    let p := A b q
    let p' := A b q'
    let h := fun j => p j - p' j
    let d := fun a => q a - q' a
    let L := fun (u : D → ℝ) (j : K) => b j + ∑ a, u a * key j a
    let z := fun u => Real.log (∑ k, Real.exp (L u k))
    let s := z q' - z q
    apply noWitness
    refine ⟨h, d, s, ?_, ?_, ?_, fun j => ?_⟩
    · intro zero
      apply different
      funext j
      exact sub_eq_zero.mp (congrFun zero j)
    · dsimp only [h]
      rw [Finset.sum_sub_distrib, show ∑ j, p j = 1 from rowSoftmax_sum_one L q,
        show ∑ j, p' j = 1 from rowSoftmax_sum_one L q', sub_self]
    · simp only [h, sub_smul, Finset.sum_sub_distrib]
      exact sub_eq_zero.mpr hout
    · have he : s + ∑ a, d a * key j a = Real.log (p j) - Real.log (p' j) := by
        rw [show Real.log (p j) = L q j - z q from log_rowSoftmax L q j,
          show Real.log (p' j) = L q' j - z q' from log_rowSoftmax L q' j]
        simp only [d, s, L, sub_mul, Finset.sum_sub_distrib]
        ring
      have hp : 0 < p j := rowSoftmax_pos L q j
      have hp' : 0 < p' j := rowSoftmax_pos L q' j
      rw [he]
      change (p j - p' j = 0 ↔ _) ∧ (0 < p j - p' j ↔ _)
      simp only [sub_eq_zero, sub_pos]
      exact ⟨⟨congrArg Real.log, Real.log_injOn_pos hp hp'⟩, (Real.log_lt_log_iff hp' hp).symm⟩

end AtlasWhitebox.Attention.NativeSoftmaxValueIdentifiability
