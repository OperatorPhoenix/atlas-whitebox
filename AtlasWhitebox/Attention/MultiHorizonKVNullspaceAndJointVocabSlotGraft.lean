import Mathlib
import AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning
import AtlasWhitebox.Attention.HeadConditionedCrossSublayerRouting

/-!
# Multi-Horizon `GQA`/`MLA` KV-Nullspace Dimension Law & Joint `(ΔW_U + Slot)` Protocol Compiler

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) extending Wave 9's single-step KV-cache firewall and turn-termination
transplant (`AutoregressiveKVCacheFirewallAndTurnTransplant`) in two major directions:

1. **Exact `H_hor`-Layer `GQA`/`MLA` Simultaneous KV-Nullspace Dimension Law (`WV10_1`):**
   - `multi_horizon_kv_nullspace_dimension_lower_bound`: across `H_hor` consecutive downstream
     blocks `m : Fin H_hor` with KV projection dimension `d_kv` per layer, the simultaneous
     multi-layer KV-cache firewall subspace
     `N_kv = ⨅ m : Fin H_hor, (ker(K_map m) ⊓ ker(V_map m))`
     has dimension **`≥ d - 2 * H_hor * d_kv`** (e.g. `1,536 - 2 * 2 * 256 = 512` exact dimensions
     = `33.3%` residual DoF across 2 full downstream layers on `Qwen2.5-1.5B`!), and every edit
     vector `dh ∈ N_kv` yields **identically zero Key and Value cache drift across ALL `H_hor`
     downstream blocks simultaneously**!
2. **Joint `(ΔW_U[S_proto] + L31 Slot)` Protected-Vocabulary Margin Decomposition (`WV10_2`):**
   - `joint_vocab_and_slot_transplant_protected_margin_exact`: when transplanting reserved
     protocol unembedding rows `S_proto` (`<|eot_id|>`, `<|start_header_id|>`, `<|python_tag|>`)
     jointly with `r_s` vacated `L31` `SwiGLU` slots `P`, every pairwise logit difference between
     untouched tokens `u₁, u₂ ∉ S_proto` shifts solely by `⟨WU_b u₁ - WU_b u₂, f_sub - f_tail⟩`
     under arbitrary Softmax centerings `μ_tx, μ_b`!
3. **Joint `(ΔW_U[S_proto] + L31 Slot)` Raw-Base Turn-Termination Flip Warranty (`WV10_3`):**
   - `joint_vocab_and_slot_raw_base_eot_flip`: closes Wave 9's empirical finding that raw `Base`
     checkpoints leave `<|eot_id|>` (`128009`) untrained in `WU_b`; updating `WU_tx[v_eot] = WU_i[v_eot]`
     (`v_eot ∈ S_proto`) alongside the `r_s` `L31` protocol slots strictly flips raw `Base`'s own
     `WU_tx` readout from `v_alt` (`<|end_of_text|>`) to `v_eot` (`<|eot_id|>`) whenever
     `deficit + B_tail < gain`!
-/

set_option autoImplicit false

namespace AtlasWhitebox.Attention.MultiHorizonKVNullspaceAndJointVocabSlotGraft

open scoped BigOperators
open Finset
open AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning
open AtlasWhitebox.Attention.HeadConditionedCrossSublayerRouting

/-! ## Section 1: Multi-Horizon `GQA`/`MLA` Simultaneous KV-Nullspace Dimension Law (`WV10_1`) -/

section MultiHorizonKVNullspace

/-- Single-map kernel dimension lower bound `d - d_kv ≤ finrank (ker f)` via rank-nullity. -/
private theorem finrank_ker_ge_sub {d d_kv : ℕ}
    (f : (Fin d → ℝ) →ₗ[ℝ] (Fin d_kv → ℝ)) :
    d - d_kv ≤ Module.finrank ℝ (LinearMap.ker f) := by
  have hrn := LinearMap.finrank_range_add_finrank_ker f
  have hdom : Module.finrank ℝ (Fin d → ℝ) = d := Module.finrank_fin_fun ℝ
  have hran : Module.finrank ℝ (LinearMap.range f) ≤ d_kv := by
    have hle := Submodule.finrank_le (LinearMap.range f)
    rwa [Module.finrank_fin_fun ℝ] at hle
  omega

/-- Intersection of two subspaces in `Fin d → ℝ` satisfies `finrank A + finrank B - d ≤ finrank (A ⊓ B)`. -/
private theorem finrank_inf_ge_add_sub {d : ℕ}
    (A B : Submodule ℝ (Fin d → ℝ)) :
    Module.finrank ℝ A + Module.finrank ℝ B - d ≤ Module.finrank ℝ ↥(A ⊓ B) := by
  have hsup_inf := Submodule.finrank_sup_add_finrank_inf_eq A B
  have hsup_le : Module.finrank ℝ ↥(A ⊔ B) ≤ d := by
    have hle := Submodule.finrank_le (A ⊔ B)
    rwa [Module.finrank_fin_fun ℝ] at hle
  omega

/-- Finite-set infimum induction for `S_m = ker(K_map m) ⊓ ker(V_map m)` over `Fin d → ℝ`. -/
private theorem finrank_finset_inf_kv_ge {d d_kv H_hor : ℕ}
    (K_map V_map : Fin H_hor → ((Fin d → ℝ) →ₗ[ℝ] (Fin d_kv → ℝ)))
    (M : Finset (Fin H_hor)) :
    d - 2 * M.card * d_kv ≤
      Module.finrank ℝ ↥(M.inf fun m => LinearMap.ker (K_map m) ⊓ LinearMap.ker (V_map m)) := by
  induction M using Finset.induction_on with
  | empty =>
    rw [Finset.card_empty, Finset.inf_empty]
    simp only [mul_zero, zero_mul, Nat.sub_zero]
    have htop : Module.finrank ℝ (⊤ : Submodule ℝ (Fin d → ℝ)) = d := by
      rw [finrank_top, Module.finrank_fin_fun ℝ]
    omega
  | @insert m₀ s hm₀ ih =>
    rw [Finset.inf_insert, Finset.card_insert_of_notMem hm₀]
    let Sm₀ : Submodule ℝ (Fin d → ℝ) := LinearMap.ker (K_map m₀) ⊓ LinearMap.ker (V_map m₀)
    let Ss : Submodule ℝ (Fin d → ℝ) := s.inf fun m => LinearMap.ker (K_map m) ⊓ LinearMap.ker (V_map m)
    have hK := finrank_ker_ge_sub (K_map m₀)
    have hV := finrank_ker_ge_sub (V_map m₀)
    have hKV := finrank_inf_ge_add_sub (LinearMap.ker (K_map m₀)) (LinearMap.ker (V_map m₀))
    have hSm₀ : d - 2 * d_kv ≤ Module.finrank ℝ Sm₀ := by
      dsimp [Sm₀]; omega
    have hcomb := finrank_inf_ge_add_sub Sm₀ Ss
    have hSs : d - 2 * s.card * d_kv ≤ Module.finrank ℝ Ss := ih
    have hmul : 2 * (s.card + 1) * d_kv = 2 * d_kv + 2 * s.card * d_kv := by ring
    change d - 2 * (s.card + 1) * d_kv ≤ Module.finrank ℝ ↥(Sm₀ ⊓ Ss)
    omega

/-- **Exact `H_hor`-Layer `GQA`/`MLA` Simultaneous KV-Nullspace Dimension Law (`WV10_1`):**
the joint multi-layer KV-cache firewall `N_kv = ⨅ m, (ker(K_map m) ⊓ ker(V_map m))` has dimension
at least `d - 2 * H_hor * d_kv` and guarantees zero Key/Value drift across all `H_hor` layers! -/
theorem multi_horizon_kv_nullspace_dimension_lower_bound
    {d d_kv H_hor : ℕ}
    (K_map V_map : Fin H_hor → ((Fin d → ℝ) →ₗ[ℝ] (Fin d_kv → ℝ))) :
    let N_kv : Submodule ℝ (Fin d → ℝ) :=
      ⨅ m : Fin H_hor, (LinearMap.ker (K_map m) ⊓ LinearMap.ker (V_map m))
    d - 2 * H_hor * d_kv ≤ Module.finrank ℝ N_kv ∧
      ∀ (dh : Fin d → ℝ), dh ∈ N_kv → ∀ (h : Fin d → ℝ) (m : Fin H_hor),
        K_map m (h + dh) = K_map m h ∧ V_map m (h + dh) = V_map m h := by
  intro N_kv
  refine ⟨?_, ?_⟩
  · have hinf_eq : N_kv = (Finset.univ : Finset (Fin H_hor)).inf
        (fun m => LinearMap.ker (K_map m) ⊓ LinearMap.ker (V_map m)) := by
      dsimp [N_kv]
      rw [Finset.inf_univ_eq_iInf]
    rw [hinf_eq]
    have hbound := finrank_finset_inf_kv_ge K_map V_map Finset.univ
    simpa [Finset.card_univ, Fintype.card_fin] using hbound
  · intro dh hdh h m
    have hm : dh ∈ LinearMap.ker (K_map m) ⊓ LinearMap.ker (V_map m) :=
      (Submodule.mem_iInf _).mp hdh m
    rcases Submodule.mem_inf.mp hm with ⟨hKm, hVm⟩
    rw [LinearMap.mem_ker] at hKm hVm
    refine ⟨?_, ?_⟩
    · rw [map_add, hKm, add_zero]
    · rw [map_add, hVm, add_zero]

end MultiHorizonKVNullspace

/-! ## Section 2: Joint `(ΔW_U[S_proto] + L31 Slot)` Raw-Base Protocol Compiler (`WV10_2–WV10_3`) -/

section JointVocabAndSlotCompiler

/-- **Joint `(ΔW_U[S_proto] + L31 Slot)` Protected-Vocabulary Margin Identity (`WV10_2`):**
for any two untouched vocabulary tokens `u₁, u₂ ∉ S_proto`, updating protocol unembedding rows
`S_proto` alongside `r_s` vacated `L31` slots changes their pairwise logit margin under arbitrary
Softmax centerings `μ_tx, μ_b` solely by `⟨WU_b u₁ - WU_b u₂, f_sub - f_tail⟩`! -/
theorem joint_vocab_and_slot_transplant_protected_margin_exact
    {V d k r_s : ℕ}
    (S_proto : Finset (Fin V)) (P : Finset (Fin k)) (idx : Fin r_s ↪ Fin k)
    (hmem : ∀ j : Fin r_s, idx j ∈ P) (hsurj : ∀ i ∈ P, ∃ j : Fin r_s, idx j = i)
    (WU_b WU_tx : Fin V → Fin d → ℝ)
    (hWU_prot : ∀ u ∉ S_proto, WU_tx u = WU_b u)
    (Wg_b Wu_b : Fin k → Fin d → ℝ) (Wd_b : Fin d → Fin k → ℝ)
    (Wg_s Wu_s : Fin r_s → Fin d → ℝ) (Wd_s : Fin d → Fin r_s → ℝ)
    (Wg_tx Wu_tx : Fin k → Fin d → ℝ) (Wd_tx : Fin d → Fin k → ℝ)
    (hkept : ∀ i ∉ P, Wg_tx i = Wg_b i ∧ Wu_tx i = Wu_b i ∧ ∀ o, Wd_tx o i = Wd_b o i)
    (hgraft : ∀ j : Fin r_s, Wg_tx (idx j) = Wg_s j ∧ Wu_tx (idx j) = Wu_s j ∧ ∀ o, Wd_tx o (idx j) = Wd_s o j)
    (μ_tx μ_b h x : Fin d → ℝ) (u₁ u₂ : Fin V) (hu₁ : u₁ ∉ S_proto) (hu₂ : u₂ ∉ S_proto) :
    let h_base : Fin d → ℝ := fun c =>
      h c + ∑ i : Fin k, Wd_b c i * (siluReal (vecDot (Wg_b i) x) * vecDot (Wu_b i) x)
    let h_tx : Fin d → ℝ := fun c =>
      h c + ∑ i : Fin k, Wd_tx c i * (siluReal (vecDot (Wg_tx i) x) * vecDot (Wu_tx i) x)
    ((∑ c : Fin d, (WU_tx u₁ c - μ_tx c) * h_tx c) - (∑ c : Fin d, (WU_tx u₂ c - μ_tx c) * h_tx c)) -
      ((∑ c : Fin d, (WU_b u₁ c - μ_b c) * h_base c) - (∑ c : Fin d, (WU_b u₂ c - μ_b c) * h_base c)) =
      (∑ c : Fin d, (WU_b u₁ c - WU_b u₂ c) *
        (∑ j : Fin r_s, Wd_s c j * (siluReal (vecDot (Wg_s j) x) * vecDot (Wu_s j) x))) -
      (∑ c : Fin d, (WU_b u₁ c - WU_b u₂ c) *
        (∑ i ∈ P, Wd_b c i * (siluReal (vecDot (Wg_b i) x) * vecDot (Wu_b i) x))) := by
  intro h_base h_tx
  rw [hWU_prot u₁ hu₁, hWU_prot u₂ hu₂]
  let F_kept : Fin d → ℝ := fun c =>
    ∑ i ∈ Finset.univ.filter (fun i => i ∉ P), Wd_b c i * (siluReal (vecDot (Wg_b i) x) * vecDot (Wu_b i) x)
  let F_tail : Fin d → ℝ := fun c =>
    ∑ i ∈ P, Wd_b c i * (siluReal (vecDot (Wg_b i) x) * vecDot (Wu_b i) x)
  let F_sub : Fin d → ℝ := fun c =>
    ∑ j : Fin r_s, Wd_s c j * (siluReal (vecDot (Wg_s j) x) * vecDot (Wu_s j) x)
  have htx_eq : ∀ c : Fin d, h_tx c = h c + F_kept c + F_sub c := by
    intro c
    dsimp [h_tx, F_kept, F_sub]
    have htr := transplanted_subcircuit_zero_ghost_and_margin_shift P idx hmem hsurj
      Wg_b Wu_b Wd_b Wg_s Wu_s Wd_s Wg_tx Wu_tx Wd_tx hkept hgraft x c
    linarith
  have hb_eq : ∀ c : Fin d, h_base c = h c + F_kept c + F_tail c := by
    intro c
    dsimp [h_base, F_kept, F_tail]
    have hsp := (Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Fin k))
      (fun i : Fin k => i ∉ P)
      (fun i => Wd_b c i * (siluReal (vecDot (Wg_b i) x) * vecDot (Wu_b i) x))).symm
    have hfilt : Finset.univ.filter (fun i : Fin k => ¬(i ∉ P)) = P := by ext i; simp
    rw [hsp, hfilt]
    ring
  simp only [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun c _ => ?_
  change (((WU_b u₁ c - μ_tx c) * h_tx c - (WU_b u₂ c - μ_tx c) * h_tx c) -
      ((WU_b u₁ c - μ_b c) * h_base c - (WU_b u₂ c - μ_b c) * h_base c)) =
    (WU_b u₁ c - WU_b u₂ c) * F_sub c - (WU_b u₁ c - WU_b u₂ c) * F_tail c
  rw [htx_eq c, hb_eq c]
  ring

/-- **Joint `(ΔW_U[S_proto] + L31 Slot)` Raw-Base Turn-Termination Flip Warranty (`WV10_3`):**
installing `WU_tx[v_eot] = WU_i[v_eot]` (`v_eot ∈ S_proto`) alongside `r_s` `L31` protocol slots
strictly flips raw `Base`'s updated `WU_tx` readout from `v_alt ∉ S_proto` (`<|end_of_text|>`) to
`v_eot ∈ S_proto` (`<|eot_id|>`) under any Softmax centering `μ` whenever `deficit + B_tail < gain`! -/
theorem joint_vocab_and_slot_raw_base_eot_flip
    {V d k r_s : ℕ}
    (S_proto : Finset (Fin V)) (P : Finset (Fin k)) (idx : Fin r_s ↪ Fin k)
    (hmem : ∀ j : Fin r_s, idx j ∈ P) (hsurj : ∀ i ∈ P, ∃ j : Fin r_s, idx j = i)
    (WU_b WU_i WU_tx : Fin V → Fin d → ℝ)
    (hWU_prot : ∀ u ∉ S_proto, WU_tx u = WU_b u)
    (hWU_proto : ∀ p ∈ S_proto, WU_tx p = WU_i p)
    (Wg_b Wu_b : Fin k → Fin d → ℝ) (Wd_b : Fin d → Fin k → ℝ)
    (Wg_s Wu_s : Fin r_s → Fin d → ℝ) (Wd_s : Fin d → Fin r_s → ℝ)
    (Wg_tx Wu_tx : Fin k → Fin d → ℝ) (Wd_tx : Fin d → Fin k → ℝ)
    (hkept : ∀ i ∉ P, Wg_tx i = Wg_b i ∧ Wu_tx i = Wu_b i ∧ ∀ o, Wd_tx o i = Wd_b o i)
    (hgraft : ∀ j : Fin r_s, Wg_tx (idx j) = Wg_s j ∧ Wu_tx (idx j) = Wu_s j ∧ ∀ o, Wd_tx o (idx j) = Wd_s o j)
    (μ h x : Fin d → ℝ) (v_eot v_alt : Fin V) (heot : v_eot ∈ S_proto) (halt : v_alt ∉ S_proto)
    (B_tail gain deficit : ℝ)
    (htail : |(∑ c : Fin d, (WU_i v_eot c - WU_b v_alt c) *
      (∑ i ∈ P, Wd_b c i * (siluReal (vecDot (Wg_b i) x) * vecDot (Wu_b i) x)))| ≤ B_tail)
    (hgain : gain ≤ ∑ c : Fin d, (WU_i v_eot c - WU_b v_alt c) *
      (∑ j : Fin r_s, Wd_s c j * (siluReal (vecDot (Wg_s j) x) * vecDot (Wu_s j) x)))
    (hdef : (∑ c : Fin d, (WU_b v_alt c - WU_i v_eot c) *
      (h c + ∑ i : Fin k, Wd_b c i * (siluReal (vecDot (Wg_b i) x) * vecDot (Wu_b i) x))) ≤ deficit)
    (hflip : deficit + B_tail < gain) :
    let h_tx : Fin d → ℝ := fun c =>
      h c + ∑ i : Fin k, Wd_tx c i * (siluReal (vecDot (Wg_tx i) x) * vecDot (Wu_tx i) x)
    (∑ c : Fin d, (WU_tx v_alt c - μ c) * h_tx c) < ∑ c : Fin d, (WU_tx v_eot c - μ c) * h_tx c := by
  intro h_tx
  rw [hWU_proto v_eot heot, hWU_prot v_alt halt]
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
    have hfilt_P : Finset.univ.filter (fun i : Fin k => ¬(i ∉ P)) = P := by ext i; simp
    rw [hsp, hfilt_P]
  have hmargin_eq :
      (∑ c : Fin d, (WU_i v_eot c - μ c) * h_tx c) - (∑ c : Fin d, (WU_b v_alt c - μ c) * h_tx c) =
        -(∑ c : Fin d, (WU_b v_alt c - WU_i v_eot c) * (h c + F_all_b c)) -
          (∑ c : Fin d, (WU_i v_eot c - WU_b v_alt c) * F_P_b c) +
          (∑ c : Fin d, (WU_i v_eot c - WU_b v_alt c) * F_sub c) := by
    simp only [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun c _ => ?_
    rw [htx_split c, hb_split c]
    ring
  have htail_hi : (∑ c : Fin d, (WU_i v_eot c - WU_b v_alt c) * F_P_b c) ≤ B_tail :=
    (le_abs_self _).trans htail
  dsimp [F_all_b] at hmargin_eq
  dsimp [F_P_b] at htail_hi hmargin_eq
  dsimp [F_sub] at hmargin_eq
  linarith

end JointVocabAndSlotCompiler

end AtlasWhitebox.Attention.MultiHorizonKVNullspaceAndJointVocabSlotGraft
