import Mathlib
import AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning

/-!
# Head-Conditioned Cross-Sublayer Routing (`G1` Single-Checkpoint Law) & Real Subcircuit Slot Transplant

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) resolving why static single-layer `SwiGLU` co-activation kernels look
nearly isotropic (`1.14–1.27×` in Wave 6) and proving gauge-invariant head-conditioned cross-sublayer
routing + zero-ghost subcircuit transplant:

1. **Isotropic Head-Sum Erasure Law (`WV8_7`):**
   - `isotropic_head_sum_erases_block_routing` & `disjoint_two_head_block_erasure_witness`:
     when upstream attention head subspaces satisfy Parseval resolution `∑_h O_h O_hᵀ = c I_d`,
     summing the head-conditioned bilinear routing scores `wgᵀ (O_h O_hᵀ) wu` across all heads
     collapses identically to `c ⟨wg, wu⟩`, erasing `100%`-localized head-to-neuron circuit blocks!
2. **`O(d_h)` Value-Basis & Softmax-Quotient Gauge Invariance (`WV8_8`):**
   - `head_conditioned_routing_value_orth_and_softmax_quotient_invariant`:
     the head-to-slot-to-margin routing tensor `(wgᵀ (WO WV)(WO WV)ᵀ wu) · ((w_U(v₁) - w_U(v₂))ᵀ wd)`
     is strictly invariant under both internal head rotations `WV ↦ R_v WV, WO ↦ WO R_vᵀ` (`R_vᵀ R_v = I`)
     AND Softmax common-mode unembedding shifts `W_U ↦ W_U - 1 μᵀ`!
3. **Extracted Post-Training Subcircuit Slot Transplant (`WV8_9`):**
   - `transplanted_subcircuit_zero_ghost_and_margin_shift`: transplanting an `r_s`-neuron extracted
     `Instruct` subcircuit (`<|eot_id|>` / `<|python_tag|>` `Dir 1`) onto vacated tail slots `P`
     (`|P| = r_s`) of `Base` evaluates `F_base_kept(x) + F_subcircuit(x)` identically (`0` ghost)!
-/

set_option autoImplicit false

namespace AtlasWhitebox.Attention.HeadConditionedCrossSublayerRouting

open scoped BigOperators Matrix
open Finset Matrix
open AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning

/-! ## Section 1: Isotropic Head-Sum Erasure vs. Per-Head Circuit Localization (`WV8_7`) -/

section IsotropicHeadSumErasure

/-- **Isotropic Head-Sum Erasure Identity (`WV8_7`):**
if `∑_h O_h O_hᵀ = c • 1`, summing head-conditioned bilinear routing across all `H` heads collapses
identically to the unconditioned inner product `c * ⟨wg, wu⟩`! -/
theorem isotropic_head_sum_erases_block_routing {H d d_h : ℕ}
    (O : Fin H → Matrix (Fin d) (Fin d_h) ℝ) (c : ℝ)
    (hiso : (∑ h : Fin H, O h * (O h).transpose) = c • (1 : Matrix (Fin d) (Fin d) ℝ))
    (wg wu : Fin d → ℝ) :
    (∑ h : Fin H, ∑ m : Fin d_h, (∑ a : Fin d, O h a m * wg a) * (∑ b : Fin d, O h b m * wu b)) =
      c * (∑ a : Fin d, wg a * wu a) := by
  have hhead : ∀ h : Fin H,
      (∑ m : Fin d_h, (∑ a : Fin d, O h a m * wg a) * (∑ b : Fin d, O h b m * wu b)) =
        ∑ a : Fin d, ∑ b : Fin d, wg a * (O h * (O h).transpose) a b * wu b := by
    intro h
    have hexp : ∀ m : Fin d_h,
        (∑ a : Fin d, O h a m * wg a) * (∑ b : Fin d, O h b m * wu b) =
          ∑ a : Fin d, ∑ b : Fin d, wg a * (O h a m * O h b m) * wu b := by
      intro m
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun b _ => by ring
    simp_rw [hexp]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun b _ => ?_
    simp only [Matrix.mul_apply, Matrix.transpose_apply]
    rw [Finset.mul_sum, Finset.sum_mul]
  simp_rw [hhead]
  rw [Finset.sum_comm]
  have hswap :
      (∑ a : Fin d, ∑ h : Fin H, ∑ b : Fin d, wg a * (O h * (O h).transpose) a b * wu b) =
        ∑ a : Fin d, ∑ b : Fin d, wg a * (∑ h : Fin H, O h * (O h).transpose) a b * wu b := by
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun b _ => ?_
    simp only [Matrix.sum_apply]
    rw [Finset.mul_sum, Finset.sum_mul]
  rw [hswap, hiso]
  simp only [Matrix.smul_apply, Matrix.one_apply, smul_eq_mul]
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun a _ => ?_
  have hinner :
      (∑ b : Fin d, wg a * (c * if a = b then (1 : ℝ) else 0) * wu b) = c * (wg a * wu a) := by
    have hite : ∀ b : Fin d,
        wg a * (c * if a = b then (1 : ℝ) else 0) * wu b =
          if b = a then c * (wg a * wu a) else 0 := by
      intro b
      by_cases hab : a = b
      · subst hab; simp; ring
      · have hba : b ≠ a := Ne.symm hab
        simp [hab, hba]
    simp_rw [hite]
    simp
  exact hinner

/-- Concrete 2-head witness where Head 0 routes exclusively to Neuron 0 (`score = 1, 0`) and Head 1
routes exclusively to Neuron 1 (`score = 0, 1`), yet their head-summed scores are identical (`1 = 1`)! -/
theorem disjoint_two_head_block_erasure_witness :
    let O : Fin 2 → Matrix (Fin 2) (Fin 1) ℝ :=
      fun h => if h = 0 then Matrix.of (fun a _ => if a = 0 then 1 else 0)
               else Matrix.of (fun a _ => if a = 1 then 1 else 0)
    let w0 : Fin 2 → ℝ := ![1, 0]
    let w1 : Fin 2 → ℝ := ![0, 1]
    (∑ m : Fin 1, (∑ a : Fin 2, O 0 a m * w0 a) ^ 2) = 1 ∧
      (∑ m : Fin 1, (∑ a : Fin 2, O 0 a m * w1 a) ^ 2) = 0 ∧
      (∑ h : Fin 2, ∑ m : Fin 1, (∑ a : Fin 2, O h a m * w0 a) ^ 2) =
        (∑ h : Fin 2, ∑ m : Fin 1, (∑ a : Fin 2, O h a m * w1 a) ^ 2) := by
  norm_num [Fin.sum_univ_two, Fin.sum_univ_one]

end IsotropicHeadSumErasure

/-! ## Section 2: `O(d_h)` Value-Basis & Softmax-Quotient Gauge Invariance (`WV8_8`) -/

section GaugeInvariantCrossRouting

/-- **Head-to-SwiGLU-to-Unembedding Gauge Invariance (`WV8_8`):**
rotating a head's internal value space by any `R_v` with `R_vᵀ * R_v = 1` (`WO ↦ WO R_vᵀ`,
`WV ↦ R_v WV`) AND shifting `W_U` by any common-mode vector `μ` leaves every head-conditioned
routing score identically unchanged! -/
theorem head_conditioned_routing_value_orth_and_softmax_quotient_invariant {d d_h V : ℕ}
    (WO : Matrix (Fin d) (Fin d_h) ℝ) (WV : Matrix (Fin d_h) (Fin d) ℝ)
    (R_v : Matrix (Fin d_h) (Fin d_h) ℝ) (horth : R_v.transpose * R_v = 1)
    (WU : Matrix (Fin V) (Fin d) ℝ) (μ wg wu wd : Fin d → ℝ) (v₁ v₂ : Fin V) :
    let O₁ := WO * WV
    let O₂ := (WO * R_v.transpose) * (R_v * WV)
    (∑ m : Fin d, (∑ a : Fin d, O₂ a m * wg a) * (∑ b : Fin d, O₂ b m * wu b)) *
      (∑ c : Fin d, ((WU v₁ c - μ c) - (WU v₂ c - μ c)) * wd c) =
    (∑ m : Fin d, (∑ a : Fin d, O₁ a m * wg a) * (∑ b : Fin d, O₁ b m * wu b)) *
      (∑ c : Fin d, (WU v₁ c - WU v₂ c) * wd c) := by
  intro O₁ O₂
  have hO : O₂ = O₁ := by
    dsimp [O₁, O₂]
    rw [Matrix.mul_assoc WO R_v.transpose (R_v * WV), ← Matrix.mul_assoc R_v.transpose R_v WV,
      horth, Matrix.one_mul]
  rw [hO]
  congr 1
  refine Finset.sum_congr rfl fun c _ => by ring

end GaugeInvariantCrossRouting

/-! ## Section 3: Zero-Ghost Extracted Subcircuit Slot Transplant (`WV8_9`) -/

section SubcircuitSlotTransplant

/-- **Exact Subcircuit Slot Transplant Identity (`WV8_9`):**
transplanting an `r_s`-neuron subcircuit `(Wg_sub, Wu_sub, Wd_sub)` extracted from `Instruct` onto
vacated tail slots `P` of `Base` via injection `idx : Fin r_s ↪ Fin k` (`range(idx) = P`) evaluates
`F_base_kept(x) + F_subcircuit(x)` identically (`0` cross-slot ghost interference)! -/
theorem transplanted_subcircuit_zero_ghost_and_margin_shift {k n m r_s : ℕ}
    (P : Finset (Fin k)) (idx : Fin r_s ↪ Fin k)
    (hmem : ∀ j : Fin r_s, idx j ∈ P)
    (hsurj : ∀ i ∈ P, ∃ j : Fin r_s, idx j = i)
    (Wg_b Wu_b : Fin k → Fin n → ℝ) (Wd_b : Fin m → Fin k → ℝ)
    (Wg_sub Wu_sub : Fin r_s → Fin n → ℝ) (Wd_sub : Fin m → Fin r_s → ℝ)
    (Wg_tx Wu_tx : Fin k → Fin n → ℝ) (Wd_tx : Fin m → Fin k → ℝ)
    (hkept : ∀ i ∉ P, Wg_tx i = Wg_b i ∧ Wu_tx i = Wu_b i ∧ ∀ o, Wd_tx o i = Wd_b o i)
    (hgraft : ∀ j : Fin r_s, Wg_tx (idx j) = Wg_sub j ∧ Wu_tx (idx j) = Wu_sub j ∧ ∀ o, Wd_tx o (idx j) = Wd_sub o j)
    (x : Fin n → ℝ) (o : Fin m) :
    (∑ i : Fin k, Wd_tx o i * (siluReal (vecDot (Wg_tx i) x) * vecDot (Wu_tx i) x)) =
      (∑ i ∈ Finset.univ.filter (fun i => i ∉ P),
        Wd_b o i * (siluReal (vecDot (Wg_b i) x) * vecDot (Wu_b i) x)) +
      (∑ j : Fin r_s,
        Wd_sub o j * (siluReal (vecDot (Wg_sub j) x) * vecDot (Wu_sub j) x)) := by
  let term : Fin k → ℝ := fun i => Wd_tx o i * (siluReal (vecDot (Wg_tx i) x) * vecDot (Wu_tx i) x)
  have hsplit := (Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Fin k))
    (fun i : Fin k => i ∉ P) term).symm
  dsimp [term] at hsplit
  rw [hsplit]
  congr 1
  · refine Finset.sum_congr rfl fun i hi => ?_
    have hnot : i ∉ P := (Finset.mem_filter.mp hi).2
    rcases hkept i hnot with ⟨hg, hu, hd⟩
    rw [hg, hu, hd o]
  · have hfilt_P : Finset.univ.filter (fun i : Fin k => ¬(i ∉ P)) = P := by
      ext i
      simp
    rw [hfilt_P]
    have hmap_P : Finset.map idx Finset.univ = P := by
      ext i
      simp only [Finset.mem_map, Finset.mem_univ, true_and]
      exact ⟨fun ⟨j, hj⟩ => hj ▸ hmem j, hsurj i⟩
    rw [← hmap_P, Finset.sum_map]
    refine Finset.sum_congr rfl fun j _ => ?_
    rcases hgraft j with ⟨hg, hu, hd⟩
    rw [hg, hu, hd o]

end SubcircuitSlotTransplant

end AtlasWhitebox.Attention.HeadConditionedCrossSublayerRouting
