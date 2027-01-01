import Mathlib
import AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
import AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness
import AtlasWhitebox.Editing.IndefiniteNullConeControl

/-!
# Single-Neuron `(1+, 1-)` and Orthogonal `k`-Neuron `(k+, k-)` SwiGLU Balanced Signatures

A single non-collinear SwiGLU neuron `(w, u, d)` with nonzero readout weight `⟨v, d⟩ ≠ 0` and
strict Cauchy–Schwarz gap `|⟨w, u⟩| < ‖w‖ * ‖u‖` induces a symmetric Pearce bilinear operator
`pearceOp` with orthogonal bisector eigenvectors `b₊ = ‖u‖ • w + ‖w‖ • u`,
`b₋ = ‖u‖ • w - ‖w‖ • u` of strictly opposite-sign eigenvalues `λ₊ * λ₋ < 0`. For `k`
non-collinear neurons whose 2-planes `span {w_i, u_i}` are pairwise orthogonal (`horth`), this
lifts to `k`-dimensional orthogonal strictly positive-definite and strictly negative-definite
subspaces. Note: this signature result relies on the single-neuron or orthogonal-2-plane
hypothesis; sums of general non-orthogonal neurons can be positive-definite (e.g., `H = 3 I ≻ 0`).
-/

set_option autoImplicit false

namespace AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability
open VerificationKernel.Foundations.DecisionContracts
open AtlasWhitebox.DecisionContracts

open scoped BigOperators
open Finset
open AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
open AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness
open VerificationKernel.Foundations.Editing.IndefiniteNullConeControl
open AtlasWhitebox.Editing.IndefiniteNullConeControl

noncomputable section

section BalancedSignatureLaw

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Single-neuron SwiGLU `(1+, 1-)` balanced-signature law:**
for a single non-collinear SwiGLU neuron `(w, u, d)` with nonzero readout weight `c = ⟨v, d⟩ ≠ 0`
and strict Cauchy–Schwarz gap `|⟨w, u⟩| < ‖w‖ * ‖u‖`:
1. The norm-balanced bisectors `b₊ = ‖u‖ • w + ‖w‖ • u` and `b₋ = ‖u‖ • w - ‖w‖ • u` are both
   nonzero and orthogonal (`⟨b₊, b₋⟩ = 0`);
2. They are eigenvectors of `pearceOp` with eigenvalues
   `λ₊ = (c / 2) * (⟨w, u⟩ + ‖w‖ * ‖u‖)` and `λ₋ = (c / 2) * (⟨w, u⟩ - ‖w‖ * ‖u‖)`;
3. `λ₊ * λ₋ < 0` (strictly opposite signs);
4. `H` vanishes on `(span {w, u})ᗮ` and satisfies `IndefiniteNullConeControl.IsIndefiniteOn H ⊤`. -/
theorem single_neuron_balanced_signature {w u d v : E}
    (hc : inner ℝ v d ≠ 0) (hnc : |inner ℝ w u| < ‖w‖ * ‖u‖) :
    let H := pearceOp ({()} : Finset Unit) (fun _ => w) (fun _ => u) (fun _ => d) v
    let bp := ‖u‖ • w + ‖w‖ • u
    let bm := ‖u‖ • w - ‖w‖ • u
    let lp := (inner ℝ v d / 2) * (inner ℝ w u + ‖w‖ * ‖u‖)
    let lm := (inner ℝ v d / 2) * (inner ℝ w u - ‖w‖ * ‖u‖)
    bp ≠ 0 ∧ bm ≠ 0 ∧ inner ℝ bp bm = 0 ∧
      H bp = lp • bp ∧ H bm = lm • bm ∧ lp * lm < 0 ∧
      (∀ z : E, inner ℝ w z = 0 → inner ℝ u z = 0 → H z = 0) ∧
      IsIndefiniteOn H ⊤ := by
  intro H bp bm lp lm
  have hprod_pos : 0 < ‖w‖ * ‖u‖ := lt_of_le_of_lt (abs_nonneg _) hnc
  have hlt_plus : 0 < ‖w‖ * ‖u‖ + inner ℝ w u := by linarith [(abs_lt.mp hnc).1]
  have hlt_minus : 0 < ‖w‖ * ‖u‖ - inner ℝ w u := by linarith [(abs_lt.mp hnc).2]
  have hbp_sq : ‖bp‖ ^ 2 = 2 * (‖w‖ * ‖u‖) * (‖w‖ * ‖u‖ + inner ℝ w u) := by
    rw [← real_inner_self_eq_norm_sq]
    simp only [bp, inner_add_left, inner_add_right, real_inner_smul_left, real_inner_smul_right,
      real_inner_self_eq_norm_sq, real_inner_comm u w, norm_smul, Real.norm_eq_abs, mul_pow,
      sq_abs]; ring
  have hbm_sq : ‖bm‖ ^ 2 = 2 * (‖w‖ * ‖u‖) * (‖w‖ * ‖u‖ - inner ℝ w u) := by
    rw [← real_inner_self_eq_norm_sq]
    simp only [bm, inner_sub_left, inner_sub_right, real_inner_smul_left, real_inner_smul_right,
      real_inner_self_eq_norm_sq, real_inner_comm u w, norm_smul, Real.norm_eq_abs, mul_pow,
      sq_abs]; ring
  have hbp_ne : bp ≠ 0 := fun h0 => by
    rw [h0, norm_zero] at hbp_sq; nlinarith [mul_pos hprod_pos hlt_plus]
  have hbm_ne : bm ≠ 0 := fun h0 => by
    rw [h0, norm_zero] at hbm_sq; nlinarith [mul_pos hprod_pos hlt_minus]
  have horth : inner ℝ bp bm = 0 := by
    dsimp only [bp, bm]
    rw [inner_add_left, inner_sub_right, inner_sub_right]
    simp only [real_inner_smul_left, real_inner_smul_right, real_inner_self_eq_norm_sq,
      real_inner_comm u w, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]; ring
  have hH_apply : ∀ x : E, H x = (inner ℝ v d / 2) • (inner ℝ w x • u + inner ℝ u x • w) :=
    fun x => by simp [H, pearceOp_apply]
  have hH_bp : H bp = lp • bp := by
    have hwbp : inner ℝ w bp = ‖w‖ * (inner ℝ w u + ‖w‖ * ‖u‖) := by
      simp only [bp, inner_add_right, real_inner_smul_right, real_inner_self_eq_norm_sq]; ring
    have hubp : inner ℝ u bp = ‖u‖ * (inner ℝ w u + ‖w‖ * ‖u‖) := by
      simp only [bp, inner_add_right, real_inner_smul_right, real_inner_comm u w,
        real_inner_self_eq_norm_sq]; ring
    rw [hH_apply, hwbp, hubp]
    dsimp only [lp, bp]; module
  have hH_bm : H bm = lm • bm := by
    have hwbm : inner ℝ w bm = ‖w‖ * (‖w‖ * ‖u‖ - inner ℝ w u) := by
      simp only [bm, inner_sub_right, real_inner_smul_right, real_inner_self_eq_norm_sq]; ring
    have hubm : inner ℝ u bm = -(‖u‖ * (‖w‖ * ‖u‖ - inner ℝ w u)) := by
      simp only [bm, inner_sub_right, real_inner_smul_right, real_inner_comm u w,
        real_inner_self_eq_norm_sq]; ring
    rw [hH_apply, hwbm, hubm]
    dsimp only [lm, bm]; module
  have hprod_neg : lp * lm < 0 := by
    have hsq : 0 < (inner ℝ v d / 2) ^ 2 := sq_pos_of_ne_zero (div_ne_zero hc two_ne_zero)
    have hdiff : (inner ℝ w u + ‖w‖ * ‖u‖) * (inner ℝ w u - ‖w‖ * ‖u‖) < 0 := by nlinarith
    have heq : lp * lm = (inner ℝ v d / 2) ^ 2 *
        ((inner ℝ w u + ‖w‖ * ‖u‖) * (inner ℝ w u - ‖w‖ * ‖u‖)) := by dsimp only [lp, lm]; ring
    rw [heq]; exact mul_neg_of_pos_of_neg hsq hdiff
  have hker : ∀ z : E, inner ℝ w z = 0 → inner ℝ u z = 0 → H z = 0 := fun z hzw hzu => by
    rw [hH_apply, hzw, hzu]; simp
  have hind : IsIndefiniteOn H ⊤ := by
    have hq_bp : inner ℝ bp (H bp) = lp * ‖bp‖ ^ 2 := by
      rw [hH_bp, real_inner_smul_right, real_inner_self_eq_norm_sq]
    have hq_bm : inner ℝ bm (H bm) = lm * ‖bm‖ ^ 2 := by
      rw [hH_bm, real_inner_smul_right, real_inner_self_eq_norm_sq]
    have hbp_pos : 0 < ‖bp‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr hbp_ne)
    have hbm_pos : 0 < ‖bm‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr hbm_ne)
    rcases lt_or_gt_of_ne hc with hc_neg | hc_pos
    · exact ⟨⟨bm, Submodule.mem_top, by
        rw [hq_bm]; exact mul_pos (mul_pos_of_neg_of_neg (by linarith) (by linarith)) hbm_pos⟩,
        ⟨bp, Submodule.mem_top, by
        rw [hq_bp]; exact mul_neg_of_neg_of_pos (mul_neg_of_neg_of_pos (by linarith) (by linarith)) hbp_pos⟩⟩
    · exact ⟨⟨bp, Submodule.mem_top, by
        rw [hq_bp]; exact mul_pos (mul_pos (by linarith) (by linarith)) hbp_pos⟩,
        ⟨bm, Submodule.mem_top, by
        rw [hq_bm]; exact mul_neg_of_neg_of_pos (mul_neg_of_pos_of_neg (by linarith) (by linarith)) hbm_pos⟩⟩
  exact ⟨hbp_ne, hbm_ne, horth, hH_bp, hH_bm, hprod_neg, hker, hind⟩

private lemma quad_diag_on_orth_eig_span {k : ℕ} (H : E →ₗ[ℝ] E) (b : Fin k → E) (μ : Fin k → ℝ)
    (hb_orth : ∀ i j, i ≠ j → inner ℝ (b i) (b j) = 0)
    (hb_eig : ∀ i, H (b i) = μ i • b i)
    {z : E} (hz : z ∈ Submodule.span ℝ (Set.range b)) :
    ∃ α : Fin k → ℝ, z = ∑ i : Fin k, α i • b i ∧
      inner ℝ z (H z) = ∑ i : Fin k, μ i * (α i) ^ 2 * ‖b i‖ ^ 2 := by
  rw [Submodule.mem_span_range_iff_exists_fun] at hz
  obtain ⟨α, rfl⟩ := hz
  refine ⟨α, rfl, ?_⟩
  rw [map_sum, sum_inner]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [real_inner_smul_left, inner_sum, Finset.sum_eq_single i]
  · rw [map_smul, hb_eig i, smul_comm, real_inner_smul_right, real_inner_smul_right,
      real_inner_self_eq_norm_sq]; ring
  · intro j _ hji
    rw [map_smul, hb_eig j, smul_comm, real_inner_smul_right, real_inner_smul_right,
      hb_orth i j hji.symm, mul_zero, mul_zero]
  · intro hi; exact absurd (Finset.mem_univ i) hi

/-- **Orthogonal `k`-neuron SwiGLU `(k+, k-)` balanced-signature law:**
for `k : ℕ` non-collinear SwiGLU neurons `(w_i, u_i, d_i)` (`⟨v, d_i⟩ ≠ 0`,
`|⟨w_i, u_i⟩| < ‖w_i‖ ‖u_i‖`) spanning pairwise-orthogonal 2-planes (`horth`):
1. There exist `k` pairwise-orthogonal nonzero positive eigenvectors `p_i` (`⟨p_i, H p_i⟩ > 0`) and
   `k` pairwise-orthogonal nonzero negative eigenvectors `q_i` (`⟨q_i, H q_i⟩ < 0`), mutually
   orthogonal (`⟨p_i, q_j⟩ = 0` for all `i, j`);
2. `H` is strictly positive definite (`IsPosDefOn`) on the `k`-dim subspace `span (range p)` and
   strictly negative definite (`IsNegDefOn`) on the `k`-dim subspace `span (range q)` (which in
   particular implies indefiniteness on `⊤` whenever `1 ≤ k`). -/
theorem orthogonal_k_neuron_balanced_signature {k : ℕ}
    (w u d : Fin k → E) (v : E)
    (hc : ∀ i : Fin k, inner ℝ v (d i) ≠ 0)
    (hnc : ∀ i : Fin k, |inner ℝ (w i) (u i)| < ‖w i‖ * ‖u i‖)
    (horth : ∀ i j : Fin k, i ≠ j →
      inner ℝ (w i) (w j) = 0 ∧ inner ℝ (w i) (u j) = 0 ∧
      inner ℝ (u i) (w j) = 0 ∧ inner ℝ (u i) (u j) = 0) :
    let H := pearceOp (Finset.univ : Finset (Fin k)) w u d v
    ∃ (p q : Fin k → E) (μp μq : Fin k → ℝ),
      (∀ i, p i ≠ 0 ∧ q i ≠ 0) ∧
      (∀ i j, i ≠ j → inner ℝ (p i) (p j) = 0 ∧ inner ℝ (q i) (q j) = 0) ∧
      (∀ i j, inner ℝ (p i) (q j) = 0) ∧
      (∀ i, 0 < μp i ∧ H (p i) = μp i • p i ∧ 0 < inner ℝ (p i) (H (p i))) ∧
      (∀ i, μq i < 0 ∧ H (q i) = μq i • q i ∧ inner ℝ (q i) (H (q i)) < 0) ∧
      LinearIndependent ℝ p ∧ LinearIndependent ℝ q ∧
      Module.finrank ℝ (Submodule.span ℝ (Set.range p)) = k ∧
      Module.finrank ℝ (Submodule.span ℝ (Set.range q)) = k ∧
      IsPosDefOn H (Submodule.span ℝ (Set.range p)) ∧
      IsNegDefOn H (Submodule.span ℝ (Set.range q)) := by
  intro H
  let bp : Fin k → E := fun i => ‖u i‖ • w i + ‖w i‖ • u i
  let bm : Fin k → E := fun i => ‖u i‖ • w i - ‖w i‖ • u i
  let lp : Fin k → ℝ := fun i => (inner ℝ v (d i) / 2) * (inner ℝ (w i) (u i) + ‖w i‖ * ‖u i‖)
  let lm : Fin k → ℝ := fun i => (inner ℝ v (d i) / 2) * (inner ℝ (w i) (u i) - ‖w i‖ * ‖u i‖)
  let p : Fin k → E := fun i => if 0 < inner ℝ v (d i) then bp i else bm i
  let q : Fin k → E := fun i => if 0 < inner ℝ v (d i) then bm i else bp i
  let μp : Fin k → ℝ := fun i => if 0 < inner ℝ v (d i) then lp i else lm i
  let μq : Fin k → ℝ := fun i => if 0 < inner ℝ v (d i) then lm i else lp i
  have hsingle := fun i => single_neuron_balanced_signature (hc i) (hnc i)
  have hcross_zero : ∀ i j : Fin k, i ≠ j →
      inner ℝ (w j) (bp i) = 0 ∧ inner ℝ (u j) (bp i) = 0 ∧
      inner ℝ (w j) (bm i) = 0 ∧ inner ℝ (u j) (bm i) = 0 := fun i j hij => by
    have ho := horth j i hij.symm
    refine ⟨?_, ?_, ?_, ?_⟩ <;> simp only [bp, bm, inner_add_right, inner_sub_right,
      real_inner_smul_right, ho.1, ho.2.1, ho.2.2.1, ho.2.2.2, mul_zero, add_zero, sub_zero]
  have hH_bp : ∀ i : Fin k, H (bp i) = lp i • bp i := fun i => by
    rw [show H = pearceOp Finset.univ w u d v from rfl, pearceOp_apply, Finset.sum_eq_single i]
    · simpa [bp, lp, pearceOp_apply] using (hsingle i).2.2.2.1
    · intro j _ hji
      have hcr := hcross_zero i j hji.symm
      rw [hcr.1, hcr.2.1]; simp
    · intro hi; exact absurd (Finset.mem_univ i) hi
  have hH_bm : ∀ i : Fin k, H (bm i) = lm i • bm i := fun i => by
    rw [show H = pearceOp Finset.univ w u d v from rfl, pearceOp_apply, Finset.sum_eq_single i]
    · simpa [bm, lm, pearceOp_apply] using (hsingle i).2.2.2.2.1
    · intro j _ hji
      have hcr := hcross_zero i j hji.symm
      rw [hcr.2.2.1, hcr.2.2.2]; simp
    · intro hi; exact absurd (Finset.mem_univ i) hi
  have hne_pq : ∀ i, p i ≠ 0 ∧ q i ≠ 0 := fun i => by
    dsimp only [p, q]; split_ifs
    · exact ⟨(hsingle i).1, (hsingle i).2.1⟩
    · exact ⟨(hsingle i).2.1, (hsingle i).1⟩
  have hplane_orth : ∀ i j : Fin k, i ≠ j →
      inner ℝ (bp i) (bp j) = 0 ∧ inner ℝ (bp i) (bm j) = 0 ∧
      inner ℝ (bm i) (bp j) = 0 ∧ inner ℝ (bm i) (bm j) = 0 := fun i j hij => by
    have ho := horth i j hij
    refine ⟨?_, ?_, ?_, ?_⟩ <;> simp only [bp, bm, inner_add_left, inner_sub_left, inner_add_right,
      inner_sub_right, real_inner_smul_left, real_inner_smul_right, ho.1, ho.2.1, ho.2.2.1,
      ho.2.2.2, mul_zero, add_zero, sub_zero]
  have horth_pq_same : ∀ i j, i ≠ j → inner ℝ (p i) (p j) = 0 ∧ inner ℝ (q i) (q j) = 0 :=
    fun i j hij => by
      have hp := hplane_orth i j hij
      dsimp only [p, q]; split_ifs <;> exact ⟨by tauto, by tauto⟩
  have horth_p_q : ∀ i j, inner ℝ (p i) (q j) = 0 := fun i j => by
    by_cases hij : i = j
    · subst hij; dsimp only [p, q]; split_ifs
      · exact (hsingle i).2.2.1
      · rw [real_inner_comm]; exact (hsingle i).2.2.1
    · have hp := hplane_orth i j hij; dsimp only [p, q]; split_ifs <;> tauto
  have heig_p : ∀ i, 0 < μp i ∧ H (p i) = μp i • p i ∧ 0 < inner ℝ (p i) (H (p i)) := fun i => by
    have ⟨hlo, hhi⟩ := abs_lt.mp (hnc i)
    have hmu : 0 < μp i := by
      dsimp only [μp, lp, lm]; split_ifs with hpos
      · nlinarith
      · have hneg : inner ℝ v (d i) < 0 := lt_of_le_of_ne (not_lt.mp hpos) (hc i); nlinarith
    have hHp : H (p i) = μp i • p i := by dsimp only [p, μp]; split_ifs <;> [exact hH_bp i; exact hH_bm i]
    refine ⟨hmu, hHp, ?_⟩
    rw [hHp, real_inner_smul_right, real_inner_self_eq_norm_sq]
    exact mul_pos hmu (sq_pos_of_pos (norm_pos_iff.mpr (hne_pq i).1))
  have heig_q : ∀ i, μq i < 0 ∧ H (q i) = μq i • q i ∧ inner ℝ (q i) (H (q i)) < 0 := fun i => by
    have ⟨hlo, hhi⟩ := abs_lt.mp (hnc i)
    have hmu : μq i < 0 := by
      dsimp only [μq, lp, lm]; split_ifs with hpos
      · nlinarith
      · have hneg : inner ℝ v (d i) < 0 := lt_of_le_of_ne (not_lt.mp hpos) (hc i); nlinarith
    have hHq : H (q i) = μq i • q i := by dsimp only [q, μq]; split_ifs <;> [exact hH_bm i; exact hH_bp i]
    refine ⟨hmu, hHq, ?_⟩
    rw [hHq, real_inner_smul_right, real_inner_self_eq_norm_sq]
    exact mul_neg_of_neg_of_pos hmu (sq_pos_of_pos (norm_pos_iff.mpr (hne_pq i).2))
  have hposdef : IsPosDefOn H (Submodule.span ℝ (Set.range p)) := fun z hz hzne => by
    obtain ⟨α, rfl, hq⟩ := quad_diag_on_orth_eig_span H p μp
      (fun i j hij => (horth_pq_same i j hij).1) (fun i => (heig_p i).2.1) hz
    rw [hq]
    obtain ⟨i₀, hi₀⟩ : ∃ i, α i ≠ 0 := by
      by_contra h; push Not at h
      exact hzne (Finset.sum_eq_zero fun i _ => by rw [h i, zero_smul])
    exact Finset.sum_pos'
      (fun i _ => mul_nonneg (mul_nonneg (heig_p i).1.le (sq_nonneg _)) (sq_nonneg _))
      ⟨i₀, Finset.mem_univ i₀, mul_pos (mul_pos (heig_p i₀).1 (sq_pos_of_ne_zero hi₀))
        (sq_pos_of_pos (norm_pos_iff.mpr (hne_pq i₀).1))⟩
  have hnegdef : IsNegDefOn H (Submodule.span ℝ (Set.range q)) := fun z hz hzne => by
    obtain ⟨α, rfl, hq⟩ := quad_diag_on_orth_eig_span H q μq
      (fun i j hij => (horth_pq_same i j hij).2) (fun i => (heig_q i).2.1) hz
    rw [hq]
    obtain ⟨i₀, hi₀⟩ : ∃ i, α i ≠ 0 := by
      by_contra h; push Not at h
      exact hzne (Finset.sum_eq_zero fun i _ => by rw [h i, zero_smul])
    have hneg : 0 < ∑ i : Fin k, -(μq i * (α i) ^ 2 * ‖q i‖ ^ 2) :=
      Finset.sum_pos'
        (fun i _ => neg_nonneg.mpr <|
          mul_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonpos_of_nonneg (heig_q i).1.le (sq_nonneg _))
            (sq_nonneg _))
        ⟨i₀, Finset.mem_univ i₀, neg_pos.mpr <|
          mul_neg_of_neg_of_pos (mul_neg_of_neg_of_pos (heig_q i₀).1 (sq_pos_of_ne_zero hi₀))
            (sq_pos_of_pos (norm_pos_iff.mpr (hne_pq i₀).2))⟩
    rw [Finset.sum_neg_distrib] at hneg; linarith
  have hli_p : LinearIndependent ℝ p :=
    linearIndependent_of_ne_zero_of_inner_eq_zero (fun i => (hne_pq i).1)
      (fun i j hij => (horth_pq_same i j hij).1)
  have hli_q : LinearIndependent ℝ q :=
    linearIndependent_of_ne_zero_of_inner_eq_zero (fun i => (hne_pq i).2)
      (fun i j hij => (horth_pq_same i j hij).2)
  exact ⟨p, q, μp, μq, hne_pq, horth_pq_same, horth_p_q, heig_p, heig_q,
    hli_p, hli_q, by rw [finrank_span_eq_card hli_p, Fintype.card_fin],
    by rw [finrank_span_eq_card hli_q, Fintype.card_fin], hposdef, hnegdef⟩

end BalancedSignatureLaw

end

end AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability
