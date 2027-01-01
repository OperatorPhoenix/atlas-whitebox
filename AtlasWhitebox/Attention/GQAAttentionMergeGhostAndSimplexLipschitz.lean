import Mathlib

/-!
# `GQA` Attention Merge Ghost Law & Sequence-Length-Independent Softmax Perturbation Warranty

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) extending data-free certification and zero-ghost merging from `SwiGLU`
MLPs to full **Grouped-Query Attention (`GQA` + `Softmax`)** across arbitrary sequence lengths `T`:

1. **`GQA` Linear-Merge `QK` Routing Ghost Witness (`WV8_16`):**
   - `gqa_linear_merge_qk_routing_ghost_witness`: even when two task `QK` adapters `(dq₁, dk₁)` and
     `(dq₂, dk₂)` each produce `0` standalone logit shift AND are mutually orthogonal (`dq₁ ⊥ dq₂`,
     `dk₁ ⊥ dk₂`), linearly adding them spawns a strictly nonzero cross-task routing ghost
     `⟨dq₁ + dq₂, dk₁ + dk₂⟩ = 2 ≠ 0` inside `Softmax`!
2. **Sequence-Length-Independent (`O(1)` in `T`) Softmax Logit-Shift Bound (`WV8_17`):**
   - `attention_simplex_logit_perturbation_tv_bound`: for **ANY** context length `T ≥ 1` (`T = 1`
     or `T = 128,000`), if pre-Softmax attention logits perturb uniformly by `|z'_s - z_s| ≤ ε` and
     value vectors satisfy `‖v_s‖ ≤ M_v`, then the entire `Softmax`-weighted attention output shifts
     by at most `(exp(2ε) - 1) * M_v` — **completely independent of sequence length `T`** (zero
     `√T` blowup, proved in pure algebra without calculus)!
3. **Disjoint-Head `GQA` Zero-Ghost Merge Warranty (`WV8_18`):**
   - `gqa_disjoint_kv_group_graft_zero_ghost`: grafting two `GQA` task head sets onto disjoint head
     partitions `H₁ ∩ H₂ = ∅` eliminates cross-task `OV` interference identically!
-/

set_option autoImplicit false

namespace AtlasWhitebox.Attention.GQAAttentionMergeGhostAndSimplexLipschitz

open scoped BigOperators Matrix
open Finset Matrix

/-! ## Section 1: Linear `QK` Merge Routing Ghost Witness (`WV8_16`) -/

section QKLinearMergeGhost

/-- **Orthogonal `QK` Adapters Still Spawn Linear-Merge Routing Ghosts (`WV8_16`):**
`dq₁ = ![1, 0], dk₁ = ![0, 1]` and `dq₂ = ![0, 1], dk₂ = ![1, 0]` have `0` standalone score and
are pairwise orthogonal (`dq₁ · dq₂ = dk₁ · dk₂ = 0`), yet `(dq₁ + dq₂) · (dk₁ + dk₂) = 2 ≠ 0`! -/
theorem gqa_linear_merge_qk_routing_ghost_witness :
    ∃ (dq1 dk1 dq2 dk2 : Fin 2 → ℝ),
      (∑ j : Fin 2, dq1 j * dk1 j = 0) ∧
      (∑ j : Fin 2, dq2 j * dk2 j = 0) ∧
      (∑ j : Fin 2, dq1 j * dq2 j = 0) ∧
      (∑ j : Fin 2, dk1 j * dk2 j = 0) ∧
      (∑ j : Fin 2, (dq1 j + dq2 j) * (dk1 j + dk2 j) ≠ 0) := by
  refine ⟨![1, 0], ![0, 1], ![0, 1], ![1, 0], ?_, ?_, ?_, ?_, ?_⟩
  · simp [Fin.sum_univ_two]
  · simp [Fin.sum_univ_two]
  · simp [Fin.sum_univ_two]
  · simp [Fin.sum_univ_two]
  · simp [Fin.sum_univ_two]

end QKLinearMergeGhost

/-! ## Section 2: Sequence-Length-Independent (`O(1)` in `T`) Softmax Perturbation Law (`WV8_17`) -/

section SequenceLengthIndependentSoftmax

/-- **Sequence-Length-Independent Softmax Attention Perturbation Bound (`WV8_17`, Calculus-Free):**
for **EVERY** context length `T > 0`, uniform logit perturbation `|z'_s - z_s| ≤ ε` shifts the
`Softmax`-weighted value sum by at most `(exp(2ε) - 1) * M_v` with **zero `T` dependence**! -/
theorem attention_simplex_logit_perturbation_tv_bound
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {T : ℕ} (hT : 0 < T)
    (z z' : Fin T → ℝ) (v : Fin T → E)
    (ε M_v : ℝ) (hε : 0 ≤ ε) (_hM : 0 ≤ M_v)
    (hshift : ∀ s : Fin T, |z' s - z s| ≤ ε)
    (hv : ∀ s : Fin T, ‖v s‖ ≤ M_v) :
    let Z := ∑ t : Fin T, Real.exp (z t)
    let Z' := ∑ t : Fin T, Real.exp (z' t)
    ‖(∑ s : Fin T, (Real.exp (z' s) / Z') • v s) -
      (∑ s : Fin T, (Real.exp (z s) / Z) • v s)‖ ≤
      (Real.exp (2 * ε) - 1) * M_v := by
  intro Z Z'
  haveI : Nonempty (Fin T) := Fin.pos_iff_nonempty.mp hT
  have hZ_pos : 0 < Z :=
    Finset.sum_pos (fun t _ => Real.exp_pos (z t)) Finset.univ_nonempty
  have hZ'_pos : 0 < Z' :=
    Finset.sum_pos (fun t _ => Real.exp_pos (z' t)) Finset.univ_nonempty
  -- Pointwise exponential sandwich `exp(-ε) exp(z_s) ≤ exp(z'_s) ≤ exp(ε) exp(z_s)`
  have hexp_lo : ∀ s : Fin T, Real.exp (-ε) * Real.exp (z s) ≤ Real.exp (z' s) := by
    intro s
    rw [← Real.exp_add]
    exact Real.exp_le_exp.mpr (by linarith [(abs_le.mp (hshift s)).1])
  have hexp_hi : ∀ s : Fin T, Real.exp (z' s) ≤ Real.exp ε * Real.exp (z s) := by
    intro s
    rw [← Real.exp_add]
    exact Real.exp_le_exp.mpr (by linarith [(abs_le.mp (hshift s)).2])
  -- Partition-function sandwich `exp(-ε) Z ≤ Z' ≤ exp(ε) Z`
  have hZ_lo : Real.exp (-ε) * Z ≤ Z' := by
    dsimp [Z, Z']
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun t _ => hexp_lo t
  have hZ_hi : Z' ≤ Real.exp ε * Z := by
    dsimp [Z, Z']
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun t _ => hexp_hi t
  -- Ratio bounds `exp(-2ε) α_s ≤ α'_s ≤ exp(2ε) α_s` for every token `s : Fin T`!
  have hweight_diff : ∀ s : Fin T,
      |Real.exp (z' s) / Z' - Real.exp (z s) / Z| ≤
        (Real.exp (2 * ε) - 1) * (Real.exp (z s) / Z) := by
    intro s
    have hα_pos : 0 < Real.exp (z s) / Z := div_pos (Real.exp_pos (z s)) hZ_pos
    have he_neg_pos : 0 < Real.exp (-ε) := Real.exp_pos (-ε)
    have he_pos : 0 < Real.exp ε := Real.exp_pos ε
    have h_upper : Real.exp (z' s) / Z' ≤ Real.exp (2 * ε) * (Real.exp (z s) / Z) := by
      have h1 : Real.exp (z' s) / Z' ≤ (Real.exp ε * Real.exp (z s)) / (Real.exp (-ε) * Z) := by
        exact div_le_div₀ (mul_nonneg he_pos.le (Real.exp_pos (z s)).le)
          (hexp_hi s) (mul_pos he_neg_pos hZ_pos) hZ_lo
      have h2 : (Real.exp ε * Real.exp (z s)) / (Real.exp (-ε) * Z) =
          Real.exp (2 * ε) * (Real.exp (z s) / Z) := by
        have hexp2 : Real.exp ε / Real.exp (-ε) = Real.exp (2 * ε) := by
          rw [← Real.exp_sub]
          congr 1
          ring
        calc (Real.exp ε * Real.exp (z s)) / (Real.exp (-ε) * Z)
            = (Real.exp ε / Real.exp (-ε)) * (Real.exp (z s) / Z) := (div_mul_div_comm _ _ _ _).symm
          _ = Real.exp (2 * ε) * (Real.exp (z s) / Z) := by rw [hexp2]
      exact h1.trans_eq h2
    have h_lower : Real.exp (-(2 * ε)) * (Real.exp (z s) / Z) ≤ Real.exp (z' s) / Z' := by
      have h1 : (Real.exp (-ε) * Real.exp (z s)) / (Real.exp ε * Z) ≤ Real.exp (z' s) / Z' := by
        exact div_le_div₀ (Real.exp_pos (z' s)).le (hexp_lo s) hZ'_pos hZ_hi
      have h2 : (Real.exp (-ε) * Real.exp (z s)) / (Real.exp ε * Z) =
          Real.exp (-(2 * ε)) * (Real.exp (z s) / Z) := by
        have hexp2 : Real.exp (-ε) / Real.exp ε = Real.exp (-(2 * ε)) := by
          rw [← Real.exp_sub]
          congr 1
          ring
        calc (Real.exp (-ε) * Real.exp (z s)) / (Real.exp ε * Z)
            = (Real.exp (-ε) / Real.exp ε) * (Real.exp (z s) / Z) := (div_mul_div_comm _ _ _ _).symm
          _ = Real.exp (-(2 * ε)) * (Real.exp (z s) / Z) := by rw [hexp2]
      exact h2.symm.trans_le h1
    -- Use `1 - exp(-2ε) ≤ exp(2ε) - 1` since `exp(2ε) + exp(-2ε) - 2 ≥ 0`!
    have hsym_exp : 1 - Real.exp (-(2 * ε)) ≤ Real.exp (2 * ε) - 1 := by
      have hprod : Real.exp ε * Real.exp (-ε) = 1 := by
        rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
      have he2_pos : Real.exp (2 * ε) = (Real.exp ε) ^ 2 := by
        rw [sq, ← Real.exp_add]
        congr 1; ring
      have he2_neg : Real.exp (-(2 * ε)) = (Real.exp (-ε)) ^ 2 := by
        rw [sq, ← Real.exp_add]
        congr 1; ring
      have hsos : 0 ≤ (Real.exp ε - Real.exp (-ε)) ^ 2 := sq_nonneg _
      nlinarith
    refine abs_le.mpr ⟨?_, ?_⟩
    · have hmul := mul_le_mul_of_nonneg_right hsym_exp hα_pos.le
      linarith
    · linarith
  -- Sum over `s : Fin T` using triangle inequality and `∑_s α_s = 1`!
  have hsum_sub :
      (∑ s : Fin T, (Real.exp (z' s) / Z') • v s) -
        (∑ s : Fin T, (Real.exp (z s) / Z) • v s) =
        ∑ s : Fin T, ((Real.exp (z' s) / Z' - Real.exp (z s) / Z) • v s) := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun s _ => (sub_smul _ _ _).symm
  rw [hsum_sub]
  have hsum_alpha : (∑ s : Fin T, Real.exp (z s) / Z) = 1 := by
    rw [← Finset.sum_div]
    exact div_self hZ_pos.ne'
  have hexp2_ge_one : 0 ≤ Real.exp (2 * ε) - 1 := by
    have h1 : (1 : ℝ) ≤ Real.exp (2 * ε) := Real.one_le_exp (by linarith)
    linarith
  calc ‖∑ s : Fin T, ((Real.exp (z' s) / Z' - Real.exp (z s) / Z) • v s)‖
      ≤ ∑ s : Fin T, ‖(Real.exp (z' s) / Z' - Real.exp (z s) / Z) • v s‖ := norm_sum_le _ _
    _ = ∑ s : Fin T, |Real.exp (z' s) / Z' - Real.exp (z s) / Z| * ‖v s‖ := by
        refine Finset.sum_congr rfl fun s _ => ?_
        rw [norm_smul, Real.norm_eq_abs]
    _ ≤ ∑ s : Fin T, ((Real.exp (2 * ε) - 1) * (Real.exp (z s) / Z)) * M_v := by
        refine Finset.sum_le_sum fun s _ => ?_
        exact mul_le_mul (hweight_diff s) (hv s) (norm_nonneg _)
          (mul_nonneg hexp2_ge_one (div_nonneg (Real.exp_pos _).le hZ_pos.le))
    _ = (Real.exp (2 * ε) - 1) * (∑ s : Fin T, Real.exp (z s) / Z) * M_v := by
        rw [← Finset.sum_mul, ← Finset.mul_sum]
    _ = (Real.exp (2 * ε) - 1) * M_v := by
        rw [hsum_alpha, mul_one]

end SequenceLengthIndependentSoftmax

/-! ## Section 3: Disjoint-Head `GQA` Zero-Ghost Merge Warranty (`WV8_18`) -/

section DisjointHeadGQAMerge

/-- **Disjoint-Head `GQA` `OV` Zero-Ghost Merge Identity (`WV8_18`):**
assigning Task 1 and Task 2 to disjoint query-head subsets `H₁ ∩ H₂ = ∅` with unused heads zeroed
(`WO h = 0` outside `H₁ ∪ H₂`) separates `∑_h WO_h WV_{grp(h)}` additively with zero ghost terms! -/
theorem gqa_disjoint_kv_group_graft_zero_ghost {H G d : ℕ}
    (grp : Fin H → Fin G)
    (H₁ H₂ : Finset (Fin H)) (hdisj : Disjoint H₁ H₂)
    (WO : Fin H → Matrix (Fin d) (Fin d) ℝ)
    (WV : Fin G → Matrix (Fin d) (Fin d) ℝ)
    (hzero_out : ∀ h : Fin H, h ∉ H₁ ∪ H₂ → WO h = 0) :
    (∑ h : Fin H, WO h * WV (grp h)) =
      (∑ h ∈ H₁, WO h * WV (grp h)) + (∑ h ∈ H₂, WO h * WV (grp h)) := by
  ext a b
  simp only [Matrix.sum_apply, Matrix.add_apply]
  let term : Fin H → ℝ := fun h => (WO h * WV (grp h)) a b
  have hsplit := (Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Fin H))
    (fun h : Fin H => h ∈ H₁ ∪ H₂) term).symm
  dsimp [term] at hsplit
  rw [hsplit]
  have hfilt : Finset.univ.filter (fun h : Fin H => h ∈ H₁ ∪ H₂) = H₁ ∪ H₂ := by
    ext h
    simp
  rw [hfilt, Finset.sum_union hdisj]
  have hrest :
      (∑ h ∈ Finset.univ.filter (fun h => ¬(h ∈ H₁ ∪ H₂)), (WO h * WV (grp h)) a b) = 0 := by
    refine Finset.sum_eq_zero fun h hh => ?_
    have hnot : h ∉ H₁ ∪ H₂ := (Finset.mem_filter.mp hh).2
    rw [hzero_out h hnot, Matrix.zero_mul, Matrix.zero_apply]
  linarith

end DisjointHeadGQAMerge

end AtlasWhitebox.Attention.GQAAttentionMergeGhostAndSimplexLipschitz
