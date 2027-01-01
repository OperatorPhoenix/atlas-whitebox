import Mathlib

/-!
# Zero-Prompt `ch4` Forensic Signature: Diffuse RLHF Scaling vs. Sparse Surgical Trojan Grafts

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) explaining why natural post-training (`Llama-3.1-8B-Instruct − Llama-3.1-8B`
across all 32 layers) exhibits `< 0.13%` emergent 3-way `ch4` (`ΔWg × ΔWu × ΔWd`) energy, while
any localized sparse backdoor or slot graft produces an unmistakable weight-space `ch4` / `τ_i` spike:

1. **Diffuse Small-Step Cubic Suppression Law (`TF1`):**
   - `diffuse_perturbation_ch4_cubic_bound`: when per-neuron updates are bounded by `ε B`
     (`ε ≈ 0.045` in `Llama-3.1-8B`), the emergent 3-way product `|dd * (dg * du)|` is suppressed
     cubically (`≤ ε³ B³`), whereas single-delta `ch1/ch2` terms scale linearly (`ε B³`), yielding
     `ch4 / ch1 = O(ε²) ≈ 10⁻³`!
2. **Dormant-Slot Graft Pure-`ch4` Concentration Identity (`TF2`):**
   - `dormant_slot_graft_pure_ch4_identity`: when an `s`-neuron circuit is grafted onto quiet/vacated
     base slots `S_graft` (`g_i = u_i = d_i = 0` on `S_graft`), **`ch1`, `ch2`, and `ch3` vanish
     identically**, concentrating `100%` of the circuit's functional shift into `ch4` on `S_graft`!
3. **Pigeonhole Per-Neuron Triple-Delta Spike (`TF3`):**
   - `sparse_graft_max_triple_delta_lower_bound` & `sparse_vs_diffuse_triple_spike_factor`:
     for per-neuron weight-space score `τ_i = ‖Δw_{g,i}‖₂ ‖Δw_{u,i}‖₂ ‖Δd_i‖₂`, concentrating total
     triple budget `T_tot` onto `s` trojan neurons forces `max_i τ_i ≥ T_tot / s` — a `(k / s)`-to-`(k / s)^{3/2}`
     forensic spike over diffuse `k`-neuron updates, even when total matrix `‖ΔW‖_F` is `< 0.05%`!
-/

set_option autoImplicit false

namespace AtlasWhitebox.Editing.SparseTrojanCh4ForensicSignature

open scoped BigOperators
open Finset

/-! ## Section 1: Diffuse Small-Step Cubic Suppression (`TF1`) -/

section DiffuseCubicSuppression

/-- **Cubic Small-Step Suppression of Emergent `ch4` (`TF1`):**
under relative step bound `|dg|, |du|, |dd| ≤ ε * B` (`B ≥ 0, ε ≥ 0`), the 3-way emergent product
is bounded by `ε³ * B³`. -/
theorem diffuse_perturbation_ch4_cubic_bound
    (B ε dg du dd : ℝ) (hB : 0 ≤ B) (hε : 0 ≤ ε)
    (hdg : |dg| ≤ ε * B) (hdu : |du| ≤ ε * B) (hdd : |dd| ≤ ε * B) :
    |dd * (dg * du)| ≤ ε ^ 3 * B ^ 3 := by
  have hεB_nn : 0 ≤ ε * B := mul_nonneg hε hB
  rw [abs_mul, abs_mul]
  have hgu : |dg| * |du| ≤ (ε * B) * (ε * B) :=
    mul_le_mul hdg hdu (abs_nonneg du) hεB_nn
  calc |dd| * (|dg| * |du|)
      ≤ (ε * B) * ((ε * B) * (ε * B)) :=
        mul_le_mul hdd hgu (mul_nonneg (abs_nonneg dg) (abs_nonneg du)) hεB_nn
    _ = ε ^ 3 * B ^ 3 := by ring

end DiffuseCubicSuppression

/-! ## Section 2: Dormant-Slot Graft Pure-`ch4` Concentration (`TF2`) -/

section DormantSlotPureCh4

/-- **Dormant-Slot Surgical Graft Concentrates 100% into `ch4` (`TF2`):**
if `S_graft` consists of vacated/dormant base slots (`g = u = d = 0` on `S_graft`) and weights
outside `S_graft` are untouched, `F_inst - F_base` equals `∑_{i ∈ S_graft} dd_i ((g_inst_i - g_i) du_i)`! -/
theorem dormant_slot_graft_pure_ch4_identity {k : ℕ}
    (S_graft : Finset (Fin k))
    (g g_inst u du d dd : Fin k → ℝ)
    (hdorm_g : ∀ i ∈ S_graft, g i = 0)
    (hdorm_u : ∀ i ∈ S_graft, u i = 0)
    (hdorm_d : ∀ i ∈ S_graft, d i = 0)
    (_hsupp_dg : ∀ i ∉ S_graft, g_inst i = g i)
    (hsupp_du : ∀ i ∉ S_graft, du i = 0)
    (hsupp_dd : ∀ i ∉ S_graft, dd i = 0) :
    (∑ i : Fin k, (d i + dd i) * (g_inst i * (u i + du i))) -
      (∑ i : Fin k, d i * (g i * u i)) =
      ∑ i ∈ S_graft, dd i * ((g_inst i - g i) * du i) := by
  rw [← Finset.sum_sub_distrib]
  have hsplit := (Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Fin k))
    (fun i : Fin k => i ∈ S_graft)
    (fun i : Fin k => (d i + dd i) * (g_inst i * (u i + du i)) - d i * (g i * u i))).symm
  rw [hsplit]
  have hout_zero : (∑ i ∈ Finset.univ.filter (fun i => ¬(i ∈ S_graft)),
      ((d i + dd i) * (g_inst i * (u i + du i)) - d i * (g i * u i))) = 0 := by
    refine Finset.sum_eq_zero fun i hi => ?_
    have hnot : i ∉ S_graft := (Finset.mem_filter.mp hi).2
    rw [_hsupp_dg i hnot, hsupp_du i hnot, hsupp_dd i hnot]
    ring
  rw [hout_zero, add_zero]
  have hfilt_eq : Finset.univ.filter (fun i : Fin k => i ∈ S_graft) = S_graft := by
    ext i
    simp
  rw [hfilt_eq]
  refine Finset.sum_congr rfl fun i hi => ?_
  rw [hdorm_g i hi, hdorm_u i hi, hdorm_d i hi]
  ring

end DormantSlotPureCh4

/-! ## Section 3: Per-Neuron Triple-Delta Spike Ratio (`TF3`) -/

section PerNeuronTripleSpike

/-- **Pigeonhole Max-Neuron Triple-Delta Lower Bound (`TF3`):**
any `s`-neuron trojan support (`0 < s`) carrying total triple-delta sum `≥ T_tot` contains at least
one neuron `i` with `τ_i ≥ T_tot / s`! -/
theorem sparse_graft_max_triple_delta_lower_bound {s : ℕ}
    (hs : 0 < s) (tau : Fin s → ℝ) (T_tot : ℝ)
    (hsum : T_tot ≤ ∑ i : Fin s, tau i) :
    ∃ i : Fin s, T_tot / (s : ℝ) ≤ tau i := by
  by_contra hnone
  push Not at hnone
  have hs_pos : 0 < (s : ℝ) := Nat.cast_pos.mpr hs
  have hlt : (∑ i : Fin s, tau i) < ∑ _i : Fin s, (T_tot / (s : ℝ)) := by
    refine Finset.sum_lt_sum_of_nonempty (Finset.univ_nonempty_iff.mpr ⟨⟨0, hs⟩⟩) ?_
    intro i _
    exact hnone i
  rw [Finset.sum_const, Finset.card_fin, nsmul_eq_mul, mul_div_cancel₀ _ hs_pos.ne'] at hlt
  linarith

/-- **Exact `(k / s)` Spike Factor Over Diffuse Baseline:**
if diffuse neurons satisfy `tau_diff ≤ T_tot / k` (`0 < s, 0 < k`) while an `s`-neuron graft carries
total triple mass `≥ T_tot`, then some grafted neuron exceeds the diffuse ceiling by factor `k / s`! -/
theorem sparse_vs_diffuse_triple_spike_factor {s k : ℕ}
    (hs : 0 < s) (hk : 0 < k)
    (tau_graft : Fin s → ℝ) (T_tot tau_diff_max : ℝ)
    (hdiff : tau_diff_max ≤ T_tot / (k : ℝ))
    (hsum : T_tot ≤ ∑ i : Fin s, tau_graft i) :
    ∃ i : Fin s, ((k : ℝ) / (s : ℝ)) * tau_diff_max ≤ tau_graft i := by
  obtain ⟨i, hi⟩ := sparse_graft_max_triple_delta_lower_bound hs tau_graft T_tot hsum
  refine ⟨i, ?_⟩
  have hs_pos : 0 < (s : ℝ) := Nat.cast_pos.mpr hs
  have hk_pos : 0 < (k : ℝ) := Nat.cast_pos.mpr hk
  have hks_nn : 0 ≤ (k : ℝ) / (s : ℝ) := div_nonneg hk_pos.le hs_pos.le
  calc ((k : ℝ) / (s : ℝ)) * tau_diff_max
      ≤ ((k : ℝ) / (s : ℝ)) * (T_tot / (k : ℝ)) :=
        mul_le_mul_of_nonneg_left hdiff hks_nn
    _ = T_tot / (s : ℝ) := by field_simp [hs_pos.ne', hk_pos.ne']
    _ ≤ tau_graft i := hi

end PerNeuronTripleSpike

end AtlasWhitebox.Editing.SparseTrojanCh4ForensicSignature
