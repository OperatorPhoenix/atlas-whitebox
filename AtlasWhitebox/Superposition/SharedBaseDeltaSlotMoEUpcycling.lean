import Mathlib
import AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning
import AtlasWhitebox.Attention.GQAAttentionMergeGhostAndSimplexLipschitz

/-!
# Shared-Base + Delta-Slot `MoE` Upcycling (`~7×` Compression) & `Top-K` Router Margin Stability

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) proving how `E` specialist `SwiGLU` fine-tunes (`Base + Δ_1, …, Base + Δ_E`)
collapse into **1 Shared Frozen Base Trunk + `E` Compact Delta-Slot Experts** without duplicating
the `96%` unchanged `Base` bulk:

1. **Exact Zero-Error Shared-Base + Dormant-Slot `MoE` Factorization (`WV9_13`):**
   - `dormant_slot_moe_upcycling_shared_base_exact`: when `E` specialists occupy vacated/dormant
     tail slots `S_exp` of `Base` (`Wd₀ = 0` on `S_exp`, `W_e = W₀` outside `S_exp`), for **ANY**
     affine/simplex router weights `∑_e α_e = 1`, the full `E`-expert `MoE`
     `∑_e α_e SwiGLU_{W_e}(x)` equals **one single evaluation of `Base|_{S_expᶜ}`** PLUS
     `∑_e α_e SwiGLU_{W_e|_{S_exp}}(x)` with **identically zero approximation error (`= 0`)**!
2. **General Dense-Diff `MoE` Simplex Approximation Bound (`WV9_14`):**
   - `general_diff_moe_shared_base_approximation_bound`: for arbitrary dense fine-tunes approximated
     by `f_trunk + ΔF_e` within `‖F_full_e - (f_trunk + ΔF_e)‖ ≤ ε`, the simplex-weighted `MoE`
     error never exceeds `ε` (`∑_e α_e = 1, α_e ≥ 0`)!
3. **`Top-K` Softmax Router Logit-Perturbation Margin Warranty (`WV9_15`):**
   - `topk_softmax_router_perturbation_margin_warranty`: composes `WV8_17` (`(exp(2ε_r) - 1) M_Δ`)
     directly with readout inner products to certify strict logit margin preservation under router
     logit perturbations `|z'_s - z_s| ≤ ε_r` across the active `K`-expert set!
-/

set_option autoImplicit false

namespace AtlasWhitebox.Superposition.SharedBaseDeltaSlotMoEUpcycling

open scoped BigOperators
open Finset
open AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning
open AtlasWhitebox.Attention.GQAAttentionMergeGhostAndSimplexLipschitz

/-! ## Section 1: Exact Dormant-Slot Shared-Base `MoE` Factorization (`WV9_13–WV9_14`) -/

section SharedBaseMoEUpcycling

/-- **Exact Shared-Base + Dormant-Slot `MoE` Equivalence (`WV9_13`):**
evaluates the `S_expᶜ` trunk **once** rather than `E_cnt` times whenever `∑_e α_e = 1`! -/
theorem dormant_slot_moe_upcycling_shared_base_exact {E_cnt k n m : ℕ}
    (S_exp : Finset (Fin k))
    (α : Fin E_cnt → ℝ) (hsum : (∑ e : Fin E_cnt, α e) = 1)
    (Wg₀ Wu₀ : Fin k → Fin n → ℝ) (Wd₀ : Fin m → Fin k → ℝ)
    (Wg_e Wu_e : Fin E_cnt → Fin k → Fin n → ℝ) (Wd_e : Fin E_cnt → Fin m → Fin k → ℝ)
    (_hdorm : ∀ i ∈ S_exp, ∀ o : Fin m, Wd₀ o i = 0)
    (hshared : ∀ e : Fin E_cnt, ∀ i ∉ S_exp,
      Wg_e e i = Wg₀ i ∧ Wu_e e i = Wu₀ i ∧ ∀ o : Fin m, Wd_e e o i = Wd₀ o i)
    (x : Fin n → ℝ) (o : Fin m) :
    (∑ e : Fin E_cnt, α e *
      (∑ i : Fin k, Wd_e e o i * (siluReal (vecDot (Wg_e e i) x) * vecDot (Wu_e e i) x))) =
    (∑ i ∈ Finset.univ.filter (fun i => i ∉ S_exp),
      Wd₀ o i * (siluReal (vecDot (Wg₀ i) x) * vecDot (Wu₀ i) x)) +
      ∑ e : Fin E_cnt, α e *
        (∑ i ∈ S_exp, Wd_e e o i * (siluReal (vecDot (Wg_e e i) x) * vecDot (Wu_e e i) x)) := by
  let trunk_val : ℝ :=
    ∑ i ∈ Finset.univ.filter (fun i => i ∉ S_exp),
      Wd₀ o i * (siluReal (vecDot (Wg₀ i) x) * vecDot (Wu₀ i) x)
  have hexp_split : ∀ e : Fin E_cnt,
      (∑ i : Fin k, Wd_e e o i * (siluReal (vecDot (Wg_e e i) x) * vecDot (Wu_e e i) x)) =
        trunk_val +
          ∑ i ∈ S_exp, Wd_e e o i * (siluReal (vecDot (Wg_e e i) x) * vecDot (Wu_e e i) x) := by
    intro e
    have hsp := (Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Fin k))
      (fun i : Fin k => i ∉ S_exp)
      (fun i => Wd_e e o i * (siluReal (vecDot (Wg_e e i) x) * vecDot (Wu_e e i) x))).symm
    rw [hsp]
    congr 1
    · refine Finset.sum_congr rfl fun i hi => ?_
      have hnot : i ∉ S_exp := (Finset.mem_filter.mp hi).2
      rcases hshared e i hnot with ⟨hg, hu, hd⟩
      rw [hg, hu, hd o]
    · have hfilt : Finset.univ.filter (fun i : Fin k => ¬(i ∉ S_exp)) = S_exp := by
        ext i; simp
      rw [hfilt]
  simp_rw [hexp_split, mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, hsum, one_mul]
  rfl

/-- **General Dense-Diff `MoE` Simplex Approximation Bound (`WV9_14`):**
convex-combination error across `E_cnt` approximated experts never exceeds per-expert bound `ε`! -/
theorem general_diff_moe_shared_base_approximation_bound
    {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V] {E_cnt : ℕ}
    (α : Fin E_cnt → ℝ)
    (hα_nn : ∀ e : Fin E_cnt, 0 ≤ α e)
    (hα_sum : (∑ e : Fin E_cnt, α e) = 1)
    (F_full F_shared ΔF : Fin E_cnt → V) (f_trunk : V)
    (hsh : ∀ e : Fin E_cnt, F_shared e = f_trunk + ΔF e)
    (ε : ℝ) (herr : ∀ e : Fin E_cnt, ‖F_full e - F_shared e‖ ≤ ε) :
    ‖(∑ e : Fin E_cnt, α e • F_full e) - (f_trunk + ∑ e : Fin E_cnt, α e • ΔF e)‖ ≤ ε := by
  have htrunk_sum : f_trunk + ∑ e : Fin E_cnt, α e • ΔF e = ∑ e : Fin E_cnt, α e • F_shared e := by
    have hf1 : f_trunk = (∑ e : Fin E_cnt, α e) • f_trunk := by rw [hα_sum, one_smul]
    rw [hf1, Finset.sum_smul, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun e _ => ?_
    rw [hsh e, smul_add]
  rw [htrunk_sum, ← Finset.sum_sub_distrib]
  have hsmul_sub :
      (∑ e : Fin E_cnt, (α e • F_full e - α e • F_shared e)) =
        ∑ e : Fin E_cnt, α e • (F_full e - F_shared e) := by
    refine Finset.sum_congr rfl fun e _ => (smul_sub _ _ _).symm
  rw [hsmul_sub]
  calc ‖∑ e : Fin E_cnt, α e • (F_full e - F_shared e)‖
      ≤ ∑ e : Fin E_cnt, ‖α e • (F_full e - F_shared e)‖ := norm_sum_le _ _
    _ = ∑ e : Fin E_cnt, α e * ‖F_full e - F_shared e‖ := by
        refine Finset.sum_congr rfl fun e _ => ?_
        rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hα_nn e)]
    _ ≤ ∑ e : Fin E_cnt, α e * ε :=
        Finset.sum_le_sum fun e _ => mul_le_mul_of_nonneg_left (herr e) (hα_nn e)
    _ = (∑ e : Fin E_cnt, α e) * ε := (Finset.sum_mul _ _ _).symm
    _ = ε := by rw [hα_sum, one_mul]

end SharedBaseMoEUpcycling

/-! ## Section 2: `Top-K` Softmax Router Perturbation Margin Warranty (`WV9_15`) -/

section TopKRouterMarginStability

/-- **`Top-K` Softmax Router Logit-Perturbation Margin Warranty (`WV9_15`):**
when active `Top-K` router logits shift by `|z'_s - z_s| ≤ ε_r` and delta-experts satisfy
`‖ΔF_s‖ ≤ M_Δ`, strict readout margin `0 < ⟨w_margin, f_shared + ∑_s Softmax(z')_s ΔF_s⟩` is
guaranteed whenever `‖w_margin‖ * ((exp(2ε_r) - 1) * M_Δ) < margin_0`! -/
theorem topk_softmax_router_perturbation_margin_warranty
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {K : ℕ} (hK : 0 < K)
    (z z' : Fin K → ℝ) (ΔF : Fin K → E)
    (f_shared w_margin : E)
    (ε_r M_Δ margin_0 : ℝ)
    (hε : 0 ≤ ε_r) (hM : 0 ≤ M_Δ)
    (hshift : ∀ s : Fin K, |z' s - z s| ≤ ε_r)
    (hΔ : ∀ s : Fin K, ‖ΔF s‖ ≤ M_Δ)
    (hbase : margin_0 ≤ inner ℝ w_margin
      (f_shared + ∑ s : Fin K, (Real.exp (z s) / (∑ t : Fin K, Real.exp (z t))) • ΔF s))
    (hbudget : ‖w_margin‖ * ((Real.exp (2 * ε_r) - 1) * M_Δ) < margin_0) :
    0 < inner ℝ w_margin
      (f_shared + ∑ s : Fin K, (Real.exp (z' s) / (∑ t : Fin K, Real.exp (z' t))) • ΔF s) := by
  let S_orig : E := ∑ s : Fin K, (Real.exp (z s) / (∑ t : Fin K, Real.exp (z t))) • ΔF s
  let S_pert : E := ∑ s : Fin K, (Real.exp (z' s) / (∑ t : Fin K, Real.exp (z' t))) • ΔF s
  have hdiff_norm : ‖S_pert - S_orig‖ ≤ (Real.exp (2 * ε_r) - 1) * M_Δ :=
    attention_simplex_logit_perturbation_tv_bound hK z z' ΔF ε_r M_Δ hε hM hshift hΔ
  have hcs : |inner ℝ w_margin (S_pert - S_orig)| ≤ ‖w_margin‖ * ‖S_pert - S_orig‖ :=
    abs_real_inner_le_norm w_margin (S_pert - S_orig)
  have hinner_diff :
      -(‖w_margin‖ * ((Real.exp (2 * ε_r) - 1) * M_Δ)) ≤ inner ℝ w_margin (S_pert - S_orig) := by
    have h1 : -(‖w_margin‖ * ‖S_pert - S_orig‖) ≤ inner ℝ w_margin (S_pert - S_orig) :=
      (abs_le.mp hcs).1
    have h2 : ‖w_margin‖ * ‖S_pert - S_orig‖ ≤ ‖w_margin‖ * ((Real.exp (2 * ε_r) - 1) * M_Δ) :=
      mul_le_mul_of_nonneg_left hdiff_norm (norm_nonneg w_margin)
    linarith
  have hlin :
      inner ℝ w_margin (f_shared + S_pert) =
        inner ℝ w_margin (f_shared + S_orig) + inner ℝ w_margin (S_pert - S_orig) := by
    have heq : f_shared + S_pert = (f_shared + S_orig) + (S_pert - S_orig) := by abel
    rw [heq, inner_add_right]
  dsimp [S_orig] at hbase hlin
  dsimp [S_pert] at hlin
  linarith

end TopKRouterMarginStability

end AtlasWhitebox.Superposition.SharedBaseDeltaSlotMoEUpcycling
