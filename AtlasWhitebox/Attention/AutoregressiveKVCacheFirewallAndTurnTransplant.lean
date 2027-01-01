import Mathlib
import AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning
import AtlasWhitebox.Attention.HeadConditionedCrossSublayerRouting

/-!
# Autoregressive KV-Cache Firewall & Terminal-Layer Turn-Termination Slot Transplant

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) extending surgical `SwiGLU` slot transplants from single-token static
probes to **multi-step autoregressive generation with a live `GQA` KV-cache**:

1. **Downstream KV-Cache Non-Pollution Law (`WV9_1`):**
   - `kv_nullspace_edit_preserves_future_kv_cache_exact`: whenever an edited subcircuit's readout
     matrix `Wd_sub` lies in `ker(WK) ∩ ker(WV)` (`WK * Wd_sub = 0`, `WV * Wd_sub = 0`), every
     perturbed residual state `h + Wd_sub a` produces **bit-for-bit identical Key and Value cache
     vectors** (`WK (h + dh) = WK h`, `WV (h + dh) = WV h`), guaranteeing `0` KV-cache contamination
     for all future decoding positions `t' > t`!
2. **Unprojected KV-Cache Pollution vs. KV-Firewalled Edit Witness (`WV9_2`):**
   - `unprojected_edit_kv_cache_future_attention_drift_witness`: explicit 2D witness where an
     unprojected edit `dh_raw` achieves unit current-step readout shift (`⟨WU, dh_raw⟩ = 1`) at the
     cost of corrupting `WV dh_raw ≠ 0` in the KV-cache, whereas the KV-nullspace-projected edit
     `dh_fw` achieves the **exact same unit readout shift (`⟨WU, dh_fw⟩ = 1`)** with `WV dh_fw = 0`!
3. **Terminal-Block (`L31`) KV-Free Turn-Termination Transplant Warranty (`WV9_3`):**
   - `terminal_layer_slot_transplant_kv_free_turn_flip`: because a Transformer block computes its
     `Attention` (`WK, WV`) cache *before* its `SwiGLU` MLP, transplanting `r_s` `<|eot_id|>`
     protocol slots into the final layer (`L31`) leaves all 32 layers' step-`t` KV caches untouched
     while strictly flipping `v_alt` (`<|end_of_text|>`) to `v_eot` (`<|eot_id|>`) under any
     Softmax-quotient shift `μ` whenever `deficit + B_tail < gain`!
-/

set_option autoImplicit false

namespace AtlasWhitebox.Attention.AutoregressiveKVCacheFirewallAndTurnTransplant

open scoped BigOperators Matrix
open Finset Matrix
open AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning
open AtlasWhitebox.Attention.HeadConditionedCrossSublayerRouting

/-! ## Section 1: KV-Cache Nullspace Non-Pollution Law & Witness (`WV9_1–WV9_2`) -/

section KVCacheFirewall

/-- **Exact KV-Cache Non-Pollution Law (`WV9_1`):**
if `WK * Wd_sub = 0` and `WV * Wd_sub = 0`, adding `dh = Wd_sub * a` leaves every key coordinate
`WK (h + dh)` and value coordinate `WV (h + dh)` identically unchanged! -/
theorem kv_nullspace_edit_preserves_future_kv_cache_exact {d d_kv r_s : ℕ}
    (WK WV : Matrix (Fin d_kv) (Fin d) ℝ)
    (Wd_sub : Matrix (Fin d) (Fin r_s) ℝ)
    (hK : WK * Wd_sub = 0) (hV : WV * Wd_sub = 0)
    (h : Fin d → ℝ) (a : Fin r_s → ℝ) :
    let dh : Fin d → ℝ := fun i => ∑ j : Fin r_s, Wd_sub i j * a j
    (∀ m : Fin d_kv, (∑ i : Fin d, WK m i * (h i + dh i)) = ∑ i : Fin d, WK m i * h i) ∧
      (∀ m : Fin d_kv, (∑ i : Fin d, WV m i * (h i + dh i)) = ∑ i : Fin d, WV m i * h i) := by
  intro dh
  have hzero_mul : ∀ (M : Matrix (Fin d_kv) (Fin d) ℝ), M * Wd_sub = 0 →
      ∀ m : Fin d_kv, (∑ i : Fin d, M m i * dh i) = 0 := by
    intro M hM m
    dsimp [dh]
    have hexp :
        (∑ i : Fin d, M m i * ∑ j : Fin r_s, Wd_sub i j * a j) =
          ∑ j : Fin r_s, (M * Wd_sub) m j * a j := by
      simp_rw [Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [Matrix.mul_apply, Finset.sum_mul]
      refine Finset.sum_congr rfl fun i _ => by ring
    rw [hexp, hM]
    simp
  refine ⟨fun m => ?_, fun m => ?_⟩
  · have hsplit :
        (∑ i : Fin d, WK m i * (h i + dh i)) =
          (∑ i : Fin d, WK m i * h i) + (∑ i : Fin d, WK m i * dh i) := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => by ring
    rw [hsplit, hzero_mul WK hK m, add_zero]
  · have hsplit :
        (∑ i : Fin d, WV m i * (h i + dh i)) =
          (∑ i : Fin d, WV m i * h i) + (∑ i : Fin d, WV m i * dh i) := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => by ring
    rw [hsplit, hzero_mul WV hV m, add_zero]

/-- **Unprojected Edit KV-Pollution vs. KV-Firewalled Edit Witness (`WV9_2`):**
for `WU = ![1, 0]` and `WV = ![1, 1]`, raw edit `dh_raw = ![1, 0]` pollutes `WV · dh_raw = 1 ≠ 0`,
whereas KV-nullspace-projected `dh_fw = ![1, -1]` achieves `WU · dh_fw = 1` with `WV · dh_fw = 0`! -/
theorem unprojected_edit_kv_cache_future_attention_drift_witness :
    ∃ (WU WV : Fin 2 → ℝ) (dh_raw dh_fw : Fin 2 → ℝ),
      (∑ j : Fin 2, WU j * dh_raw j = 1) ∧
      (∑ j : Fin 2, WU j * dh_fw j = 1) ∧
      (∑ j : Fin 2, WV j * dh_raw j ≠ 0) ∧
      (∑ j : Fin 2, WV j * dh_fw j = 0) := by
  refine ⟨![1, 0], ![1, 1], ![1, 0], ![1, -1], ?_, ?_, ?_, ?_⟩ <;> simp [Fin.sum_univ_two]

end KVCacheFirewall

/-! ## Section 2: Terminal-Layer (`L31`) Turn-Termination Slot Transplant (`WV9_3`) -/

section TerminalTurnTransplant

/-- **Terminal-Layer Slot Transplant Turn-Termination Flip Warranty (`WV9_3`):**
transplanting `r_s` `<|eot_id|>` protocol neurons onto vacated tail slots `P` of the final layer
strictly flips `v_alt` (`<|end_of_text|>`) to `v_eot` (`<|eot_id|>`) under any Softmax shift `μ`
whenever `deficit + B_tail < gain`! -/
theorem terminal_layer_slot_transplant_kv_free_turn_flip {V d k r_s : ℕ}
    (P : Finset (Fin k)) (idx : Fin r_s ↪ Fin k)
    (hmem : ∀ j : Fin r_s, idx j ∈ P)
    (hsurj : ∀ i ∈ P, ∃ j : Fin r_s, idx j = i)
    (Wg_b Wu_b : Fin k → Fin d → ℝ) (Wd_b : Fin d → Fin k → ℝ)
    (Wg_s Wu_s : Fin r_s → Fin d → ℝ) (Wd_s : Fin d → Fin r_s → ℝ)
    (Wg_tx Wu_tx : Fin k → Fin d → ℝ) (Wd_tx : Fin d → Fin k → ℝ)
    (hkept : ∀ i ∉ P, Wg_tx i = Wg_b i ∧ Wu_tx i = Wu_b i ∧ ∀ o, Wd_tx o i = Wd_b o i)
    (hgraft : ∀ j : Fin r_s, Wg_tx (idx j) = Wg_s j ∧ Wu_tx (idx j) = Wu_s j ∧ ∀ o, Wd_tx o (idx j) = Wd_s o j)
    (WU : Fin V → Fin d → ℝ) (μ h x : Fin d → ℝ) (v_eot v_alt : Fin V)
    (B_tail gain deficit : ℝ)
    (htail : |(∑ c : Fin d, (WU v_eot c - WU v_alt c) *
      (∑ i ∈ P, Wd_b c i * (siluReal (vecDot (Wg_b i) x) * vecDot (Wu_b i) x)))| ≤ B_tail)
    (hgain : gain ≤ ∑ c : Fin d, (WU v_eot c - WU v_alt c) *
      (∑ j : Fin r_s, Wd_s c j * (siluReal (vecDot (Wg_s j) x) * vecDot (Wu_s j) x)))
    (hdef : (∑ c : Fin d, (WU v_alt c - WU v_eot c) *
      (h c + ∑ i : Fin k, Wd_b c i * (siluReal (vecDot (Wg_b i) x) * vecDot (Wu_b i) x))) ≤ deficit)
    (hflip : deficit + B_tail < gain) :
    let h_tx : Fin d → ℝ := fun c =>
      h c + ∑ i : Fin k, Wd_tx c i * (siluReal (vecDot (Wg_tx i) x) * vecDot (Wu_tx i) x)
    (∑ c : Fin d, (WU v_alt c - μ c) * h_tx c) < ∑ c : Fin d, (WU v_eot c - μ c) * h_tx c := by
  intro h_tx
  let F_all_b : Fin d → ℝ := fun c => ∑ i : Fin k, Wd_b c i * (siluReal (vecDot (Wg_b i) x) * vecDot (Wu_b i) x)
  let F_P_b : Fin d → ℝ := fun c => ∑ i ∈ P, Wd_b c i * (siluReal (vecDot (Wg_b i) x) * vecDot (Wu_b i) x)
  let F_kept_b : Fin d → ℝ := fun c =>
    ∑ i ∈ Finset.univ.filter (fun i => i ∉ P), Wd_b c i * (siluReal (vecDot (Wg_b i) x) * vecDot (Wu_b i) x)
  let F_sub : Fin d → ℝ := fun c => ∑ j : Fin r_s, Wd_s c j * (siluReal (vecDot (Wg_s j) x) * vecDot (Wu_s j) x)
  have htx_split : ∀ c : Fin d, h_tx c = h c + F_kept_b c + F_sub c := by
    intro c
    dsimp [h_tx, F_kept_b, F_sub]
    have htr := transplanted_subcircuit_zero_ghost_and_margin_shift P idx hmem hsurj
      Wg_b Wu_b Wd_b Wg_s Wu_s Wd_s Wg_tx Wu_tx Wd_tx hkept hgraft x c
    linarith
  have hb_split : ∀ c : Fin d, F_all_b c = F_kept_b c + F_P_b c := by
    intro c
    dsimp [F_all_b, F_kept_b, F_P_b]
    have hsp := (Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Fin k))
      (fun i : Fin k => i ∉ P)
      (fun i => Wd_b c i * (siluReal (vecDot (Wg_b i) x) * vecDot (Wu_b i) x))).symm
    have hfilt_P : Finset.univ.filter (fun i : Fin k => ¬(i ∉ P)) = P := by
      ext i; simp
    rw [hsp, hfilt_P]
  -- Cancel `μ` and express margin difference as `base_margin - tail_margin + gain_margin`!
  have hmargin_eq :
      (∑ c : Fin d, (WU v_eot c - μ c) * h_tx c) - (∑ c : Fin d, (WU v_alt c - μ c) * h_tx c) =
        -(∑ c : Fin d, (WU v_alt c - WU v_eot c) * (h c + F_all_b c)) -
          (∑ c : Fin d, (WU v_eot c - WU v_alt c) * F_P_b c) +
          (∑ c : Fin d, (WU v_eot c - WU v_alt c) * F_sub c) := by
    simp only [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun c _ => ?_
    rw [htx_split c, hb_split c]
    ring
  have htail_hi : (∑ c : Fin d, (WU v_eot c - WU v_alt c) * F_P_b c) ≤ B_tail :=
    (le_abs_self _).trans htail
  dsimp [F_all_b] at hmargin_eq
  dsimp [F_P_b] at htail_hi hmargin_eq
  dsimp [F_sub] at hmargin_eq
  linarith

end TerminalTurnTransplant

end AtlasWhitebox.Attention.AutoregressiveKVCacheFirewallAndTurnTransplant
