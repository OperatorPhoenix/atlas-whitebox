import Mathlib
import AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning
import AtlasWhitebox.SwiGLU.SpectralProductSwiGLUPruningWarranty

/-!
# Zero-Interference Shape-Preserving `SwiGLU` Model Merging ("Prune-and-Graft")

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) resolving why linear weight merging (`Task Arithmetic`, `TIES`, `DARE`,
`MergeKit`) suffers cross-task ghost interference on `SwiGLU` layers, and proving a lossless-shape
**Prune-and-Graft** alternative:

1. **Exact Two-Task Linear Merge Ghost Interference (`MG1`):**
   - `linear_merge_bilinear_ghost_cross_terms` & `linear_merge_trilinear_ghost_decomposition`:
     linearly adding two task deltas `(dg1, du1, dd1)` and `(dg2, du2, dd2)` onto `(wg, wu, d)`
     does **not** evaluate `F_base + ΔF_1 + ΔF_2`; it creates cross-task bilinear/trilinear ghost
     channels (`dg1 * du2 + dg2 * du1`, `dd1 * A_2 + dd2 * A_1`, etc.) where Task 1's gates fire
     Task 2's values and readouts!
   - `orthogonal_readouts_nonlinear_merge_ghost_witness`: proves that even when Task 1 and Task 2
     have **strictly orthogonal input directions AND strictly orthogonal output readout vectors**
     (`e₀ = ![1, 0]` vs. `e₁ = ![0, 1]`), linearly merging them on a shared `SwiGLU` neuron slot
     still produces strictly non-zero `silu` cross-task interference!
2. **Shape-Preserving Disjoint-Slot "Prune-and-Graft" Zero-Interference Warranty (`MG2`):**
   - `disjoint_three_way_finset_sum`: exact 3-way disjoint index partition sum law.
   - `prune_and_graft_swiglu_zero_ghost` & `prune_and_graft_base_drift_eq_pruned_tail`:
     vacating `P = S₁ ∪ S₂` low-impact tail neuron slots in the base `SwiGLU` layer (certified by
     `SpectralProductSwiGLUPruningWarranty`) and grafting Task 1's neurons into `S₁` and Task 2's
     neurons into `S₂` inside the **exact same `(k, d_in)` tensor shape** achieves:
     - **Identically `0` cross-task ghost interference** across all `x ∈ ℝ^n` and all `silu` orders:
       `F_merged(x) = F_kept(x) + F_graft1(x) + F_graft2(x)`, and
     - **Exact base-drift equivalence:** `vecL2(F_merged(x) - (F_base(x) + F_graft1(x) + F_graft2(x)))`
       equals `vecL2(F_pruned_tail(x))`, bounded directly by the Khatri–Rao Hadamard-Gram certificate!
-/

set_option autoImplicit false

namespace AtlasWhitebox.Editing.ZeroInterferenceSwiGLUMerging

open scoped BigOperators
open Finset
open AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning

/-! ## Section 1: Exact Cross-Task Ghost Terms in Linear `SwiGLU` Weight Merging (`MG1`) -/

section LinearMergeGhostInterference

/-- **Bilinear Gate-Up Linear Merge Ghost Identity (`MG1`):**
merging `(dg1, du1)` and `(dg2, du2)` additively produces the spurious cross-task product
`dg1 * du2 + dg2 * du1`. -/
theorem linear_merge_bilinear_ghost_cross_terms (wg wu dg1 du1 dg2 du2 : ℝ) :
    (wg + dg1 + dg2) * (wu + du1 + du2) -
      (wg * wu + ((wg + dg1) * (wu + du1) - wg * wu) + ((wg + dg2) * (wu + du2) - wg * wu)) =
    dg1 * du2 + dg2 * du1 := by
  ring

/-- **Full Trilinear Gate-Up-Down Linear Merge Ghost Identity:**
linearly adding `(dg1, du1, dd1)` and `(dg2, du2, dd2)` creates 9 cross-task ghost products
coupling Task 1's gates/values/readouts with Task 2's gates/values/readouts. -/
theorem linear_merge_trilinear_ghost_decomposition
    (d dd1 dd2 wg dg1 dg2 wu du1 du2 : ℝ) :
    let base := d * (wg * wu)
    let delta1 := (d + dd1) * ((wg + dg1) * (wu + du1)) - base
    let delta2 := (d + dd2) * ((wg + dg2) * (wu + du2)) - base
    (d + dd1 + dd2) * ((wg + dg1 + dg2) * (wu + du1 + du2)) - (base + delta1 + delta2) =
      dd1 * (dg2 * wu + wg * du2 + dg2 * du2) +
      dd2 * (dg1 * wu + wg * du1 + dg1 * du1) +
      (d + dd1 + dd2) * (dg1 * du2 + dg2 * du1) := by
  intro base delta1 delta2
  dsimp [base, delta1, delta2]
  ring

/-- **Orthogonal Readouts Do Not Prevent Linear `SwiGLU` Merge Ghost Interference:**
Task 1 (`dg1 = du1 = d1 = ![1, 0]`) and Task 2 (`dg2 = du2 = d2 = ![0, 1]`) have strictly
orthogonal input features AND strictly orthogonal output readouts (`![1, 0] · ![0, 1] = 0`),
yet merging them additively on a shared `SwiGLU` neuron slot produces `siluReal 2 * 2 ≠ siluReal 1 * 1`
along output coordinate `0` at input `x = ![1, 1]`! -/
theorem orthogonal_readouts_nonlinear_merge_ghost_witness :
    let d1 : Fin 2 → ℝ := ![1, 0]
    let d2 : Fin 2 → ℝ := ![0, 1]
    vecDot d1 d2 = 0 ∧
      (d1 0 + d2 0) * (siluReal 2 * 2) ≠ d1 0 * (siluReal 1 * 1) + d2 0 * (siluReal 1 * 1) := by
  refine ⟨?_, ?_⟩
  · simp [vecDot, Fin.sum_univ_two]
  · simp only [Matrix.cons_val_zero, add_zero, one_mul, zero_mul]
    unfold siluReal
    intro hEq
    have h1_pos : 0 < 1 + Real.exp (-1 : ℝ) := by linarith [Real.exp_pos (-1 : ℝ)]
    have h2_pos : 0 < 1 + Real.exp (-2 : ℝ) := by linarith [Real.exp_pos (-2 : ℝ)]
    have hexp_lt : Real.exp (-2 : ℝ) < Real.exp (-1 : ℝ) := Real.exp_lt_exp.mpr (by norm_num)
    field_simp [h1_pos.ne', h2_pos.ne'] at hEq
    have hexp2_pos : 0 < Real.exp (-2 : ℝ) := Real.exp_pos (-2 : ℝ)
    linarith

end LinearMergeGhostInterference

/-! ## Section 2: Shape-Preserving Disjoint-Slot "Prune-and-Graft" Warranty (`MG2`) -/

section PruneAndGraftWarranty

/-- **Three-Way Disjoint Slot Partition Sum Identity (`MG2`):**
partitioning `S₀ ∪ S₁ ∪ S₂` into pairwise disjoint neuron subsets eliminates all cross-slot
interaction identically. -/
theorem disjoint_three_way_finset_sum {k : ℕ}
    (S0 S1 S2 : Finset (Fin k))
    (h01 : Disjoint S0 S1) (h02 : Disjoint S0 S2) (h12 : Disjoint S1 S2)
    (f0 f1 f2 : Fin k → ℝ) :
    (∑ i ∈ S0 ∪ S1 ∪ S2,
      (if i ∈ S0 then f0 i else if i ∈ S1 then f1 i else f2 i)) =
      (∑ i ∈ S0, f0 i) + (∑ i ∈ S1, f1 i) + (∑ i ∈ S2, f2 i) := by
  have h0_12 : Disjoint S0 (S1 ∪ S2) := Finset.disjoint_union_right.mpr ⟨h01, h02⟩
  rw [Finset.union_assoc, Finset.sum_union h0_12, Finset.sum_union h12]
  have hs0 : (∑ i ∈ S0, (if i ∈ S0 then f0 i else if i ∈ S1 then f1 i else f2 i)) =
      ∑ i ∈ S0, f0 i :=
    Finset.sum_congr rfl fun i hi => if_pos hi
  have hs1 : (∑ i ∈ S1, (if i ∈ S0 then f0 i else if i ∈ S1 then f1 i else f2 i)) =
      ∑ i ∈ S1, f1 i := by
    refine Finset.sum_congr rfl fun i hi => ?_
    have hi0 : i ∉ S0 := Finset.disjoint_right.mp h01 hi
    rw [if_neg hi0, if_pos hi]
  have hs2 : (∑ i ∈ S2, (if i ∈ S0 then f0 i else if i ∈ S1 then f1 i else f2 i)) =
      ∑ i ∈ S2, f2 i := by
    refine Finset.sum_congr rfl fun i hi => ?_
    have hi0 : i ∉ S0 := Finset.disjoint_right.mp h02 hi
    have hi1 : i ∉ S1 := Finset.disjoint_right.mp h12 hi
    rw [if_neg hi0, if_neg hi1]
  rw [hs0, hs1, hs2, add_assoc]

/-- **Prune-and-Graft Zero-Ghost Nonlinear `SwiGLU` Identity:**
when `Finset.univ = S_kept ∪ S₁ ∪ S₂` is a pairwise disjoint partition of the `k` neuron slots
(keeping base neurons on `S_kept`, grafting Task 1 on `S₁`, and grafting Task 2 on `S₂`), the
full `k`-neuron nonlinear `SwiGLU` layer evaluates `F_kept(x) + F_graft1(x) + F_graft2(x)` with
**identically zero cross-task ghost interference** at every `x ∈ ℝ^n`! -/
theorem prune_and_graft_swiglu_zero_ghost {k n m : ℕ}
    (S_kept S1 S2 : Finset (Fin k))
    (hcov : S_kept ∪ S1 ∪ S2 = Finset.univ)
    (h01 : Disjoint S_kept S1) (h02 : Disjoint S_kept S2) (h12 : Disjoint S1 S2)
    (wg_b wu_b wg1 wu1 wg2 wu2 : Fin k → Fin n → ℝ)
    (wd_b wd1 wd2 : Fin m → Fin k → ℝ)
    (x : Fin n → ℝ) (o : Fin m) :
    let wg_m : Fin k → Fin n → ℝ := fun i => if i ∈ S_kept then wg_b i else if i ∈ S1 then wg1 i else wg2 i
    let wu_m : Fin k → Fin n → ℝ := fun i => if i ∈ S_kept then wu_b i else if i ∈ S1 then wu1 i else wu2 i
    let wd_m : Fin m → Fin k → ℝ := fun o' i => if i ∈ S_kept then wd_b o' i else if i ∈ S1 then wd1 o' i else wd2 o' i
    (∑ i : Fin k, wd_m o i * (siluReal (vecDot (wg_m i) x) * vecDot (wu_m i) x)) =
      (∑ i ∈ S_kept, wd_b o i * (siluReal (vecDot (wg_b i) x) * vecDot (wu_b i) x)) +
      (∑ i ∈ S1, wd1 o i * (siluReal (vecDot (wg1 i) x) * vecDot (wu1 i) x)) +
      (∑ i ∈ S2, wd2 o i * (siluReal (vecDot (wg2 i) x) * vecDot (wu2 i) x)) := by
  intro wg_m wu_m wd_m
  rw [← hcov]
  have hpoint : ∀ i : Fin k,
      wd_m o i * (siluReal (vecDot (wg_m i) x) * vecDot (wu_m i) x) =
        if i ∈ S_kept then wd_b o i * (siluReal (vecDot (wg_b i) x) * vecDot (wu_b i) x)
        else if i ∈ S1 then wd1 o i * (siluReal (vecDot (wg1 i) x) * vecDot (wu1 i) x)
        else wd2 o i * (siluReal (vecDot (wg2 i) x) * vecDot (wu2 i) x) := by
    intro i
    dsimp [wg_m, wu_m, wd_m]
    by_cases h0 : i ∈ S_kept
    · simp [h0]
    · by_cases h1 : i ∈ S1 <;> simp [h0, h1]
  simp_rw [hpoint]
  exact disjoint_three_way_finset_sum S_kept S1 S2 h01 h02 h12 _ _ _

/-- **Exact Base-Fidelity Error Equivalence (`Prune-and-Graft` ↔ Khatri–Rao Tail Bound):**
the `L₂` deviation of the merged layer from the ideal interference-free sum
`F_base(x) + F_graft1(x) + F_graft2(x)` equals the `L₂` norm of the vacated base tail `P = S₁ ∪ S₂`
(`0` contribution from `S₁` or `S₂` task magnitudes!), directly inheriting the Khatri–Rao Hadamard-Gram
ball certificate on `P`! -/
theorem prune_and_graft_base_drift_eq_pruned_tail {k n m : ℕ}
    (S_kept S1 S2 : Finset (Fin k))
    (hcov : S_kept ∪ S1 ∪ S2 = Finset.univ)
    (h01 : Disjoint S_kept S1) (h02 : Disjoint S_kept S2) (h12 : Disjoint S1 S2)
    (wg_b wu_b wg1 wu1 wg2 wu2 : Fin k → Fin n → ℝ)
    (wd_b wd1 wd2 : Fin m → Fin k → ℝ)
    (x : Fin n → ℝ) :
    let wg_m : Fin k → Fin n → ℝ := fun i => if i ∈ S_kept then wg_b i else if i ∈ S1 then wg1 i else wg2 i
    let wu_m : Fin k → Fin n → ℝ := fun i => if i ∈ S_kept then wu_b i else if i ∈ S1 then wu1 i else wu2 i
    let wd_m : Fin m → Fin k → ℝ := fun o' i => if i ∈ S_kept then wd_b o' i else if i ∈ S1 then wd1 o' i else wd2 o' i
    vecL2 (fun o =>
      (∑ i : Fin k, wd_m o i * (siluReal (vecDot (wg_m i) x) * vecDot (wu_m i) x)) -
      ((∑ i : Fin k, wd_b o i * (siluReal (vecDot (wg_b i) x) * vecDot (wu_b i) x)) +
       (∑ i ∈ S1, wd1 o i * (siluReal (vecDot (wg1 i) x) * vecDot (wu1 i) x)) +
       (∑ i ∈ S2, wd2 o i * (siluReal (vecDot (wg2 i) x) * vecDot (wu2 i) x)))) =
    vecL2 (fun o =>
      ∑ i ∈ S1 ∪ S2, wd_b o i * (siluReal (vecDot (wg_b i) x) * vecDot (wu_b i) x)) := by
  intro wg_m wu_m wd_m
  have h0_12 : Disjoint S_kept (S1 ∪ S2) := Finset.disjoint_union_right.mpr ⟨h01, h02⟩
  have hbase_split : ∀ o : Fin m,
      (∑ i : Fin k, wd_b o i * (siluReal (vecDot (wg_b i) x) * vecDot (wu_b i) x)) =
        (∑ i ∈ S_kept, wd_b o i * (siluReal (vecDot (wg_b i) x) * vecDot (wu_b i) x)) +
        (∑ i ∈ S1 ∪ S2, wd_b o i * (siluReal (vecDot (wg_b i) x) * vecDot (wu_b i) x)) := by
    intro o
    rw [← hcov, Finset.union_assoc, Finset.sum_union h0_12]
  have hdiff : ∀ o : Fin m,
      (∑ i : Fin k, wd_m o i * (siluReal (vecDot (wg_m i) x) * vecDot (wu_m i) x)) -
      ((∑ i : Fin k, wd_b o i * (siluReal (vecDot (wg_b i) x) * vecDot (wu_b i) x)) +
       (∑ i ∈ S1, wd1 o i * (siluReal (vecDot (wg1 i) x) * vecDot (wu1 i) x)) +
       (∑ i ∈ S2, wd2 o i * (siluReal (vecDot (wg2 i) x) * vecDot (wu2 i) x))) =
      -(∑ i ∈ S1 ∪ S2, wd_b o i * (siluReal (vecDot (wg_b i) x) * vecDot (wu_b i) x)) := by
    intro o
    have hmg := prune_and_graft_swiglu_zero_ghost S_kept S1 S2 hcov h01 h02 h12
      wg_b wu_b wg1 wu1 wg2 wu2 wd_b wd1 wd2 x o
    dsimp only at hmg
    rw [hmg, hbase_split o]
    ring
  unfold vecL2
  congr 1
  refine Finset.sum_congr rfl fun o _ => ?_
  dsimp only
  rw [hdiff o, neg_sq]

end PruneAndGraftWarranty

end AtlasWhitebox.Editing.ZeroInterferenceSwiGLUMerging
