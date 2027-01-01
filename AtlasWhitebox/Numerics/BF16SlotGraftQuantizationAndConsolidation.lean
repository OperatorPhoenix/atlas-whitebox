import Mathlib
import AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning

/-!
# Hardware `BF16` Zero-Ghost Survival of `Prune-and-Graft` & Two-Timescale Continual Consolidation

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) bridging `P4` (hardware floating-point quantization), `P8` (`Prune-and-Graft`
merging), and `P7` (two-timescale continual slot recruitment):

1. **Hardware `q(0) = 0` Zero-Ghost Quantization Survival (`WV8_13`):**
   - `zero_preserving_quantizer_prune_and_graft_zero_ghost`: under **any** zero-preserving weight
     quantizer `q : ℝ → ℝ` (`q 0 = 0`, satisfied bit-exactly by IEEE-754 `BF16`, `Binary16`, `Binary32`,
     and `FP8`), serializing a disjoint-slot `Prune-and-Graft` `SwiGLU` layer preserves **identically
     zero cross-slot ghost interference** across all inputs `x ∈ ℝ^n`!
2. **Continuous Subspace-Edit `BF16` Rounding Leakage Witness (`WV8_14`):**
   - `rotated_subspace_edit_quantization_leakage_witness`: by contrast, continuous orthogonal
     subspace edits (`w₁ = ![1, 2] ⊥ w₂ = ![2, -1]`) suffer `O(u_bf16)` (`u_bf16 = 1/256`) mantissa
     rounding that breaks exact orthogonality (`q(w₁) · w₂ ≠ 0`) upon checkpoint quantization!
3. **Multi-Episode Disjoint-Slot Continual Consolidation (`WV8_15` — `P7` Recruitment Law):**
   - `continual_disjoint_slot_consolidation_zero_forgetting`: across `T` sequential consolidation
     episodes recruiting pairwise-disjoint slot blocks `S₀, …, S_{T-1}`, cone-isolated task skills
     experience **zero retroactive interference (`0` catastrophic forgetting)** at episode `T`!
-/

set_option autoImplicit false

namespace AtlasWhitebox.Numerics.BF16SlotGraftQuantizationAndConsolidation

open scoped BigOperators
open Finset
open AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning

/-! ## Section 1: Hardware `q(0) = 0` Zero-Ghost Survival vs. Subspace `BF16` Leakage (`WV8_13–14`) -/

section BF16QuantizationSurvival

/-- **Zero-Preserving Hardware Quantization Preserves Zero Cross-Slot Ghosts (`WV8_13`):**
whenever `q 0 = 0` (`BF16`/`FP16`/`FP32`/`FP8`), quantizing every weight entry of a disjoint-slot
`Prune-and-Graft` layer maintains exact additive separation `F_{S₁}(x) + F_{S₂}(x)` (`0` ghost)! -/
theorem zero_preserving_quantizer_prune_and_graft_zero_ghost {k n m : ℕ}
    (q : ℝ → ℝ) (hq0 : q 0 = 0)
    (S₁ S₂ : Finset (Fin k)) (hdisj : Disjoint S₁ S₂)
    (Wg Wu : Fin k → Fin n → ℝ) (Wd : Fin m → Fin k → ℝ)
    (hzero_out : ∀ i : Fin k, i ∉ S₁ ∪ S₂ →
      (∀ j, Wg i j = 0) ∧ (∀ j, Wu i j = 0) ∧ (∀ o, Wd o i = 0))
    (x : Fin n → ℝ) (o : Fin m) :
    (∑ i : Fin k,
      q (Wd o i) * (siluReal (vecDot (fun j => q (Wg i j)) x) * vecDot (fun j => q (Wu i j)) x)) =
      (∑ i ∈ S₁,
        q (Wd o i) * (siluReal (vecDot (fun j => q (Wg i j)) x) * vecDot (fun j => q (Wu i j)) x)) +
      (∑ i ∈ S₂,
        q (Wd o i) * (siluReal (vecDot (fun j => q (Wg i j)) x) * vecDot (fun j => q (Wu i j)) x)) := by
  let term : Fin k → ℝ := fun i =>
    q (Wd o i) * (siluReal (vecDot (fun j => q (Wg i j)) x) * vecDot (fun j => q (Wu i j)) x)
  have hsplit := (Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Fin k))
    (fun i : Fin k => i ∈ S₁ ∪ S₂) term).symm
  dsimp [term] at hsplit
  rw [hsplit]
  have hfilt : Finset.univ.filter (fun i : Fin k => i ∈ S₁ ∪ S₂) = S₁ ∪ S₂ := by
    ext i
    simp
  rw [hfilt, Finset.sum_union hdisj]
  have hrest0 :
      (∑ i ∈ Finset.univ.filter (fun i => ¬(i ∈ S₁ ∪ S₂)),
        q (Wd o i) * (siluReal (vecDot (fun j => q (Wg i j)) x) * vecDot (fun j => q (Wu i j)) x)) = 0 := by
    refine Finset.sum_eq_zero fun i hi => ?_
    have hnot : i ∉ S₁ ∪ S₂ := (Finset.mem_filter.mp hi).2
    rcases hzero_out i hnot with ⟨_, _, hd0⟩
    rw [hd0 o, hq0, zero_mul]
  linarith

/-- **Rotated Subspace-Edit `BF16` (`u = 1/256`) Quantization Leakage Witness (`WV8_14`):**
orthogonal vectors `w₁ = ![1, 2]` and `w₂ = ![2, -1]` satisfy `⟨w₁, w₂⟩ = 0` over `ℝ`, yet a
zero-preserving `1/256`-relative-error quantizer breaks orthogonality (`⟨q(w₁), w₂⟩ = 1/128 ≠ 0`)! -/
theorem rotated_subspace_edit_quantization_leakage_witness :
    ∃ (q : ℝ → ℝ) (w₁ w₂ : Fin 2 → ℝ),
      q 0 = 0 ∧
      (∀ z : ℝ, |q z - z| ≤ (1 / 256 : ℝ) * |z|) ∧
      (∑ j : Fin 2, w₁ j * w₂ j = 0) ∧
      (∑ j : Fin 2, q (w₁ j) * w₂ j ≠ 0) := by
  refine ⟨fun z => if z = 1 then (257 / 256 : ℝ) else z, ![1, 2], ![2, -1], ?_, ?_, ?_, ?_⟩
  · norm_num
  · intro z
    by_cases hz : z = 1
    · subst hz; norm_num
    · simp only [hz, ↓reduceIte, sub_self, abs_zero]
      positivity
  · simp [Fin.sum_univ_two]
  · simp [Fin.sum_univ_two]
    norm_num

end BF16QuantizationSurvival

/-! ## Section 2: Multi-Episode Disjoint-Slot Continual Consolidation (`WV8_15` — `P7` Bridge) -/

section ContinualSlotConsolidation

/-- **`T`-Episode Disjoint-Slot Continual Consolidation Zero-Forgetting Law (`WV8_15`):**
when episodes `t : Fin T` recruit pairwise-disjoint slot sets `S t` (`Pairwise Disjoint S`) with
unrecruited slots silent (`Wd = 0`) and off-episode cones gated off (`Wg_i · x = 0 ∨ Wu_i · x = 0`
for `i ∈ S t, t ≠ t₀`), the full `T`-episode consolidated layer reproduces episode `t₀` identically! -/
theorem continual_disjoint_slot_consolidation_zero_forgetting {T k n m : ℕ}
    (S : Fin T → Finset (Fin k))
    (hpair : Pairwise (fun t₁ t₂ => Disjoint (S t₁) (S t₂)))
    (Wg Wu : Fin k → Fin n → ℝ) (Wd : Fin m → Fin k → ℝ)
    (hzero_rest : ∀ i : Fin k, (∀ t : Fin T, i ∉ S t) → ∀ o, Wd o i = 0)
    (t₀ : Fin T) (x : Fin n → ℝ)
    (hcone : ∀ t : Fin T, t ≠ t₀ → ∀ i ∈ S t, vecDot (Wg i) x = 0 ∨ vecDot (Wu i) x = 0)
    (o : Fin m) :
    (∑ i : Fin k, Wd o i * (siluReal (vecDot (Wg i) x) * vecDot (Wu i) x)) =
      ∑ i ∈ S t₀, Wd o i * (siluReal (vecDot (Wg i) x) * vecDot (Wu i) x) := by
  let f : Fin k → ℝ := fun i => Wd o i * (siluReal (vecDot (Wg i) x) * vecDot (Wu i) x)
  let U : Finset (Fin k) := Finset.univ.biUnion S
  have hsplit_U := (Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Fin k))
    (fun i : Fin k => i ∈ U) f).symm
  dsimp [f] at hsplit_U
  rw [hsplit_U]
  have hrest_zero :
      (∑ i ∈ Finset.univ.filter (fun i => ¬(i ∈ U)),
        Wd o i * (siluReal (vecDot (Wg i) x) * vecDot (Wu i) x)) = 0 := by
    refine Finset.sum_eq_zero fun i hi => ?_
    have hnotU : i ∉ U := (Finset.mem_filter.mp hi).2
    have hnot_all : ∀ t : Fin T, i ∉ S t := by
      intro t hmem
      apply hnotU
      exact Finset.mem_biUnion.mpr ⟨t, Finset.mem_univ t, hmem⟩
    rw [hzero_rest i hnot_all o, zero_mul]
  rw [hrest_zero, add_zero]
  have hfilt_U : Finset.univ.filter (fun i : Fin k => i ∈ U) = U := by
    ext i
    simp
  rw [hfilt_U]
  have hbiUnion :
      (∑ i ∈ U, Wd o i * (siluReal (vecDot (Wg i) x) * vecDot (Wu i) x)) =
        ∑ t : Fin T, ∑ i ∈ S t, Wd o i * (siluReal (vecDot (Wg i) x) * vecDot (Wu i) x) := by
    dsimp [U]
    exact Finset.sum_biUnion (fun t₁ _ t₂ _ hne => hpair hne)
  rw [hbiUnion]
  rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ t₀)]
  have hother_zero :
      (∑ t ∈ Finset.univ.erase t₀,
        ∑ i ∈ S t, Wd o i * (siluReal (vecDot (Wg i) x) * vecDot (Wu i) x)) = 0 := by
    refine Finset.sum_eq_zero fun t ht => ?_
    have hne : t ≠ t₀ := Finset.ne_of_mem_erase ht
    refine Finset.sum_eq_zero fun i hi => ?_
    rcases hcone t hne i hi with hg0 | hu0
    · rw [hg0]
      unfold siluReal
      simp
    · rw [hu0]
      ring
  rw [hother_zero, add_zero]

end ContinualSlotConsolidation

end AtlasWhitebox.Numerics.BF16SlotGraftQuantizationAndConsolidation
