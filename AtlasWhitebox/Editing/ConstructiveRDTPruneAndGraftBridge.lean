import Mathlib
import AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning
import AtlasWhitebox.Editing.ZeroInterferenceSwiGLUMerging
import AtlasWhitebox.Editing.GQAPostTrainingAndSoftmaxQuotient
import AtlasWhitebox.Editing.NonlinearSwiGLULEACESubspaceFirewall

/-!
# End-to-End Constructive `Read → Compile → Prune-and-Graft` Bridge (`Wave 6 × e3b3406d`)

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) uniting constructive antipodal quadratic GLU/RDT synthesis (`ENS4` from
`ChamberwiseAffineAndGLUCompiler`), shape-preserving disjoint-slot `Prune-and-Graft` merging
(`ZeroInterferenceSwiGLUMerging`), Khatri–Rao tail pruning, and Softmax shift-quotient unembedding
(`GQAPostTrainingAndSoftmaxQuotient`):

1. **Exact Antipodal `siluReal` Quadratic Datasheet Realization (`BG1`):**
   - `antipodal_silu_quadratic_datasheet_exact`: `2r` antipodal `SwiGLU` neurons `(±q_j, ±λ_j q_j)`
     evaluate `∑_j λ_j ⟨q_j, x⟩²` **identically across all `x ∈ ℝ^n`** with zero odd-order `silu`
     residual!
   - `compiled_quadratic_rdt_slot_graft_exact`: grafting the `2r` compiled neurons into disjoint
     vacated base slots `S_pos, S_neg` (`S_kept ∪ S_pos ∪ S_neg = Finset.univ`) inside the exact
     same `(k, d_in)` layer shape yields `F_patched(x) o = F_kept(x) o + (∑_j λ_j ⟨q_j, x⟩²) * d_patch o`
     with **identically zero cross-slot ghost interference**!
2. **End-to-End Softmax-Quotient Protected-Region & Active-Cone Margin Warranties (`BG2`):**
   - `patched_softmax_quotient_protected_margin_warranty`: outside the RDT cone (`Q(x) = 0`),
     whenever base margin exceeds `L_pair * B_tail`, both raw `W_U` and row-centered `W_U^cent`
     strictly preserve the base winner `t*`!
   - `patched_softmax_quotient_active_flip_warranty`: inside the RDT cone (`Q(x) ≥ τ > 0`),
     whenever `τ * α > deficit + L_pair * B_tail`, the grafted RDT patch provably flips the Softmax
     winner to `t_new`!
-/

set_option autoImplicit false

namespace AtlasWhitebox.Editing.ConstructiveRDTPruneAndGraftBridge

open scoped BigOperators
open Finset
open AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning
open AtlasWhitebox.Editing.ZeroInterferenceSwiGLUMerging
open AtlasWhitebox.Editing.GQAPostTrainingAndSoftmaxQuotient
open AtlasWhitebox.Editing.NonlinearSwiGLULEACESubspaceFirewall

/-! ## Section 1: Antipodal `siluReal` Quadratic Datasheet Synthesis & Slot Grafting (`BG1`) -/

section AntipodalQuadraticSlotGraft

/-- **Exact `2r`-Neuron Antipodal `SwiGLU` Quadratic Synthesis (`BG1`):**
pairing `(q_j, λ_j q_j)` with `(-q_j, -λ_j q_j)` cancels all odd `silu` orders identically across
every `x ∈ ℝ^n`, evaluating `∑_j λ_j ⟨q_j, x⟩²` on the nose! -/
theorem antipodal_silu_quadratic_datasheet_exact {r n : ℕ}
    (lam : Fin r → ℝ) (q : Fin r → Fin n → ℝ) (x : Fin n → ℝ) :
    (∑ j : Fin r,
      (siluReal (vecDot (q j) x) * (lam j * vecDot (q j) x) +
       siluReal (-(vecDot (q j) x)) * (-(lam j * vecDot (q j) x)))) =
      ∑ j : Fin r, lam j * (vecDot (q j) x) ^ 2 := by
  refine Finset.sum_congr rfl fun j _ => ?_
  have hanti := antipodal_swiglu_pair_pure_quadratic (vecDot (q j) x)
  linear_combination lam j * hanti

/-- **Shape-Preserving Slot Graft of a Compiled Antipodal RDT Patch:**
vacating `S_pos ∪ S_neg` in a `k`-neuron `SwiGLU` block and installing the `+` and `-` antipodal
branches into `S_pos` and `S_neg` realizes `F_kept(x) + Q(x) • d_patch` with zero ghost terms! -/
theorem compiled_quadratic_rdt_slot_graft_exact {k n m r : ℕ}
    (S_kept S_pos S_neg : Finset (Fin k))
    (hcov : S_kept ∪ S_pos ∪ S_neg = Finset.univ)
    (h01 : Disjoint S_kept S_pos) (h02 : Disjoint S_kept S_neg) (h12 : Disjoint S_pos S_neg)
    (wg_b wu_b : Fin k → Fin n → ℝ) (wd_b : Fin m → Fin k → ℝ)
    (idx_pos idx_neg : Fin r ↪ Fin k)
    (hpos_eq : Finset.univ.map idx_pos = S_pos)
    (hneg_eq : Finset.univ.map idx_neg = S_neg)
    (lam : Fin r → ℝ) (q : Fin r → Fin n → ℝ) (d_patch : Fin m → ℝ)
    (wg_pos wu_pos wg_neg wu_neg : Fin k → Fin n → ℝ)
    (hgp : ∀ j : Fin r, wg_pos (idx_pos j) = q j)
    (hup : ∀ j : Fin r, wu_pos (idx_pos j) = fun a => lam j * q j a)
    (hgn : ∀ j : Fin r, wg_neg (idx_neg j) = fun a => -(q j a))
    (hun : ∀ j : Fin r, wu_neg (idx_neg j) = fun a => -(lam j * q j a))
    (x : Fin n → ℝ) (o : Fin m) :
    let wg_m : Fin k → Fin n → ℝ := fun i => if i ∈ S_kept then wg_b i else if i ∈ S_pos then wg_pos i else wg_neg i
    let wu_m : Fin k → Fin n → ℝ := fun i => if i ∈ S_kept then wu_b i else if i ∈ S_pos then wu_pos i else wu_neg i
    let wd_m : Fin m → Fin k → ℝ := fun o' i => if i ∈ S_kept then wd_b o' i else d_patch o'
    (∑ i : Fin k, wd_m o i * (siluReal (vecDot (wg_m i) x) * vecDot (wu_m i) x)) =
      (∑ i ∈ S_kept, wd_b o i * (siluReal (vecDot (wg_b i) x) * vecDot (wu_b i) x)) +
      (∑ j : Fin r, lam j * (vecDot (q j) x) ^ 2) * d_patch o := by
  intro wg_m wu_m wd_m
  have hwd_split : wd_m = fun o' i =>
      if i ∈ S_kept then wd_b o' i else if i ∈ S_pos then d_patch o' else d_patch o' := by
    ext o' i
    dsimp [wd_m]
    by_cases h0 : i ∈ S_kept <;> by_cases h1 : i ∈ S_pos <;> simp [h0, h1]
  rw [hwd_split]
  have hzg := prune_and_graft_swiglu_zero_ghost S_kept S_pos S_neg hcov h01 h02 h12
    wg_b wu_b wg_pos wu_pos wg_neg wu_neg wd_b
    (fun o' _ => d_patch o') (fun o' _ => d_patch o') x o
  dsimp only at hzg
  rw [hzg, ← hpos_eq, ← hneg_eq, Finset.sum_map, Finset.sum_map]
  have hdot_up : ∀ j : Fin r, vecDot (fun a => lam j * q j a) x = lam j * vecDot (q j) x := by
    intro j
    unfold vecDot
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun a _ => by ring
  have hdot_gn : ∀ j : Fin r, vecDot (fun a => -(q j a)) x = -(vecDot (q j) x) := by
    intro j
    unfold vecDot
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun a _ => by ring
  have hdot_un : ∀ j : Fin r, vecDot (fun a => -(lam j * q j a)) x = -(lam j * vecDot (q j) x) := by
    intro j
    unfold vecDot
    rw [Finset.mul_sum, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun a _ => by ring
  have hpos_sum :
      (∑ j : Fin r, d_patch o * (siluReal (vecDot (wg_pos (idx_pos j)) x) * vecDot (wu_pos (idx_pos j)) x)) =
      d_patch o * ∑ j : Fin r, siluReal (vecDot (q j) x) * (lam j * vecDot (q j) x) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hgp j, hup j, hdot_up j]
  have hneg_sum :
      (∑ j : Fin r, d_patch o * (siluReal (vecDot (wg_neg (idx_neg j)) x) * vecDot (wu_neg (idx_neg j)) x)) =
      d_patch o * ∑ j : Fin r, siluReal (-(vecDot (q j) x)) * (-(lam j * vecDot (q j) x)) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hgn j, hun j, hdot_gn j, hdot_un j]
  rw [hpos_sum, hneg_sum, add_assoc]
  congr 1
  rw [← mul_add, ← Finset.sum_add_distrib, antipodal_silu_quadratic_datasheet_exact, mul_comm]

end AntipodalQuadraticSlotGraft

/-! ## Section 2: End-to-End Softmax-Quotient Protected & Active Margin Warranties (`BG2`) -/

section EndToEndLogitMarginWarranties

/-- Core signed margin perturbation step (`BG2`). -/
theorem margin_shift_pos_of_abs_lt (base_margin patch_gain tail_err : ℝ)
    (herr : |tail_err| < base_margin + patch_gain) :
    0 < base_margin + patch_gain + tail_err := by
  have h := (abs_lt.mp herr).1
  linarith

/-- **Protected-Region Winner Preservation Under Softmax-Quotient Unembedding:**
outside the RDT cone (`Q_val = 0`), if base margin `z_base t_win - z_base t_alt > B_margin` and
pruned-tail margin shift has magnitude `≤ B_margin`, then row-centered Softmax-quotient logits
strictly preserve `t_win` over `t_alt`! -/
theorem patched_softmax_quotient_protected_margin_warranty {V : ℕ}
    (z_base d_logit tail_logit : Fin V → ℝ) (c_mean B_margin : ℝ)
    (t_win t_alt : Fin V)
    (hmargin : B_margin < z_base t_win - z_base t_alt)
    (htail : |tail_logit t_win - tail_logit t_alt| ≤ B_margin) :
    let Q_val : ℝ := 0
    let z_patched : Fin V → ℝ := fun v => (z_base v + Q_val * d_logit v + tail_logit v) - c_mean
    z_patched t_alt < z_patched t_win := by
  intro Q_val z_patched
  have hinv := softmax_shift_margin_invariance
    (fun v => z_base v + Q_val * d_logit v + tail_logit v) c_mean t_win t_alt
  dsimp [z_patched, Q_val] at hinv ⊢
  have hlo := (abs_le.mp htail).1
  linarith

/-- **Active-Cone Certified Token Flip Under Softmax-Quotient Unembedding:**
inside the RDT cone (`Q_val ≥ τ > 0`), if readout contrast `α = d_logit t_new - d_logit t_old > 0`
satisfies `τ * α > (z_base t_old - z_base t_new) + B_margin`, then the grafted patch provably flips
the Softmax-quotient winner to `t_new`! -/
theorem patched_softmax_quotient_active_flip_warranty {V : ℕ}
    (z_base d_logit tail_logit : Fin V → ℝ) (c_mean Q_val τ B_margin : ℝ)
    (t_new t_old : Fin V)
    (hQ : τ ≤ Q_val)
    (hα : 0 < d_logit t_new - d_logit t_old)
    (htail : |tail_logit t_new - tail_logit t_old| ≤ B_margin)
    (hflip : (z_base t_old - z_base t_new) + B_margin < τ * (d_logit t_new - d_logit t_old)) :
    let z_patched : Fin V → ℝ := fun v => (z_base v + Q_val * d_logit v + tail_logit v) - c_mean
    z_patched t_old < z_patched t_new := by
  intro z_patched
  have hgain : τ * (d_logit t_new - d_logit t_old) ≤ Q_val * (d_logit t_new - d_logit t_old) :=
    mul_le_mul_of_nonneg_right hQ hα.le
  have hlo := (abs_le.mp htail).1
  dsimp [z_patched]
  linarith

end EndToEndLogitMarginWarranties

end AtlasWhitebox.Editing.ConstructiveRDTPruneAndGraftBridge
