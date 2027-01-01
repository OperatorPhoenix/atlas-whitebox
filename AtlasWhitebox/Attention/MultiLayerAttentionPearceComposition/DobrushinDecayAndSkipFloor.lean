import AtlasWhitebox.Attention.MultiLayerAttentionPearceComposition.GaugeBoundsFirewall

namespace AtlasWhitebox.Attention.MultiLayerAttentionPearceComposition

set_option autoImplicit false

open scoped BigOperators Matrix
open Finset Matrix
open AtlasWhitebox.Attention.MultiLayerTransformerPathAlgebra
open AtlasWhitebox.Attention.AttentionToPearceCircuitRouting
open AtlasWhitebox.Attention.AttentionCircuitCompositionAlgebra
open AtlasWhitebox.Attention.AttentionSoftmaxPolytopeGeometry
open AtlasWhitebox.Hodge.DobrushinHodgeRankCollapse
open AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge
open AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
open AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness

/-! ## 3. Exponential Dobrushin–Hodge Decay of Deep Cross-Token Pearce Routing & Skip-Path Floor -/

section DobrushinDecayAndSkipFloor

variable {N d : Type*} [Fintype N] [Nonempty N] [DecidableEq N] [Fintype d] [DecidableEq d]

omit [DecidableEq N] [DecidableEq d] in
/-- Right-multiplication operator-norm bridge to `matRowDiam`:
if `‖Mᵀ *ᵥ u‖₂ ≤ g * ‖u‖₂` (`0 ≤ g`), then `matRowDiam (X * M) ≤ g * matRowDiam X`. -/
theorem matRowDiam_mul_right_le_of_opNorm (M : Matrix d d ℝ) {g : ℝ} (hg : 0 ≤ g)
    (hM : ∀ u : d → ℝ, ‖WithLp.toLp 2 (Mᵀ.mulVec u)‖ ≤ g * ‖WithLp.toLp 2 u‖)
    (X : Matrix N d ℝ) :
    matRowDiam (X * M) ≤ g * matRowDiam X := by
  have hrow : toRowVec (X * M) = fun m : N => WithLp.toLp 2 (Mᵀ.mulVec (X m)) := by
    funext m
    ext c
    simp only [toRowVec, Matrix.mul_apply, Matrix.mulVec, dotProduct, Matrix.transpose_apply]
    exact Finset.sum_congr rfl fun r _ => mul_comm (X m r) (M r c)
  unfold matRowDiam
  rw [hrow]
  exact vecDiam_mulVec_le Mᵀ hg hM (fun m => X m)

/-- **Query-to-Query Euclidean Contraction Along Any Virtual Path `S`:**
For softmax attention layers `A_ℓ = rowSoftmaxTemp (β ℓ) (Lmat ℓ)` (`0 ≤ β ℓ`),
`‖pathOutput A OV X₀ S p - pathOutput A OV X₀ S q‖₂ ≤ (∏_{ℓ ∈ S} tanh(β_ℓ Ω(L_ℓ) / 4) * g_ℓ) * matRowDiam X₀`. -/
theorem pathOutput_diff_norm_le_dobrushin_hodge {L : ℕ}
    (β : Fin L → ℝ) (hβ : ∀ ℓ, 0 ≤ β ℓ) (Lmat : Fin L → Matrix N N ℝ)
    (OV : Fin L → Matrix d d ℝ) (g : Fin L → ℝ) (hg : ∀ ℓ, 0 ≤ g ℓ)
    (hOV : ∀ (ℓ : Fin L) (X : Matrix N d ℝ), matRowDiam (X * OV ℓ) ≤ g ℓ * matRowDiam X)
    (X₀ : Matrix N d ℝ) (S : Finset (Fin L)) (p q : N) :
    let A := fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)
    ‖WithLp.toLp 2 (pathOutput A OV X₀ S p - pathOutput A OV X₀ S q)‖ ≤
      (∏ ℓ ∈ S, Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ) * matRowDiam X₀ := by
  intro A
  have hsub :
      WithLp.toLp 2 (pathOutput A OV X₀ S p - pathOutput A OV X₀ S q) =
        toRowVec (pathOutput A OV X₀ S) p - toRowVec (pathOutput A OV X₀ S) q := by
    ext c; rfl
  rw [hsub]
  have hle_diam :
      ‖toRowVec (pathOutput A OV X₀ S) p - toRowVec (pathOutput A OV X₀ S) q‖ ≤
        matRowDiam (pathOutput A OV X₀ S) := by
    unfold matRowDiam AttentionSoftmaxPolytopeGeometry.vecDiam
    exact Finset.le_sup'
      (fun ab : N × N => ‖toRowVec (pathOutput A OV X₀ S) ab.1 - toRowVec (pathOutput A OV X₀ S) ab.2‖)
      (Finset.mem_univ (p, q))
  exact le_trans hle_diam (virtualPath_diam_hodge_gain_bound β hβ Lmat OV g hg hOV X₀ S)

omit [DecidableEq d] in
private theorem abs_dot_mulVec_le (H : Matrix d d ℝ) {L_H : ℝ}
    (hH_op : ∀ u : d → ℝ, ‖WithLp.toLp 2 (H.mulVec u)‖ ≤ L_H * ‖WithLp.toLp 2 u‖)
    (a b : d → ℝ) :
    |a ⬝ᵥ H.mulVec b| ≤ L_H * ‖WithLp.toLp 2 a‖ * ‖WithLp.toLp 2 b‖ := by
  have hi : a ⬝ᵥ H.mulVec b = inner ℝ (WithLp.toLp 2 a) (WithLp.toLp 2 (H.mulVec b)) := by
    rw [EuclideanSpace.inner_eq_star_dotProduct, dotProduct_comm]; simp [star_trivial]
  rw [hi]
  have hcs := abs_real_inner_le_norm (WithLp.toLp 2 a) (WithLp.toLp 2 (H.mulVec b))
  have hmul := mul_le_mul_of_nonneg_left (hH_op b) (norm_nonneg (WithLp.toLp 2 a))
  linarith

/-- **MAIN THEOREM 3a — Exponential Dobrushin–Hodge Decay of Deep Cross-Path Bilinear Variation:**
For every pair of virtual paths `(S₁, S₂)` and every pair of query tokens `(p, q)`,
the cross-path bilinear variation obeys:
`|(Z_{S₁} p - Z_{S₁} q)ᵀ H (Z_{S₂} p - Z_{S₂} q)| ≤
  L_H * (∏_{ℓ ∈ S₁} tanh(β_ℓ Ω(L_ℓ) / 4) * g_ℓ) * (∏_{ℓ ∈ S₂} tanh(β_ℓ Ω(L_ℓ) / 4) * g_ℓ) * (matRowDiam X₀)²`. -/
theorem pathPair_cross_variation_dobrushin_hodge_decay {L : ℕ}
    (β : Fin L → ℝ) (hβ : ∀ ℓ, 0 ≤ β ℓ) (Lmat : Fin L → Matrix N N ℝ)
    (OV : Fin L → Matrix d d ℝ) (g : Fin L → ℝ) (hg : ∀ ℓ, 0 ≤ g ℓ)
    (hOV : ∀ (ℓ : Fin L) (X : Matrix N d ℝ), matRowDiam (X * OV ℓ) ≤ g ℓ * matRowDiam X)
    (H : Matrix d d ℝ) {L_H : ℝ} (hLH_nn : 0 ≤ L_H)
    (hH_op : ∀ u : d → ℝ, ‖WithLp.toLp 2 (H.mulVec u)‖ ≤ L_H * ‖WithLp.toLp 2 u‖)
    (X₀ : Matrix N d ℝ) (S₁ S₂ : Finset (Fin L)) (p q : N) :
    let A := fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)
    |(pathOutput A OV X₀ S₁ p - pathOutput A OV X₀ S₁ q) ⬝ᵥ
        H.mulVec (pathOutput A OV X₀ S₂ p - pathOutput A OV X₀ S₂ q)| ≤
      L_H *
        (∏ ℓ ∈ S₁, Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ) *
        (∏ ℓ ∈ S₂, Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ) *
        (matRowDiam X₀) ^ 2 := by
  intro A
  have h1 := pathOutput_diff_norm_le_dobrushin_hodge β hβ Lmat OV g hg hOV X₀ S₁ p q
  have h2 := pathOutput_diff_norm_le_dobrushin_hodge β hβ Lmat OV g hg hOV X₀ S₂ p q
  have hbase := abs_dot_mulVec_le H hH_op
    (pathOutput A OV X₀ S₁ p - pathOutput A OV X₀ S₁ q)
    (pathOutput A OV X₀ S₂ p - pathOutput A OV X₀ S₂ q)
  have hprod := mul_le_mul_of_nonneg_left
    (mul_le_mul h1 h2 (norm_nonneg _) (le_trans (norm_nonneg _) h1)) hLH_nn
  linarith

/-- **Exponential Decay in Total Active Depth `|S₁| + |S₂|`:**
Whenever every layer `ℓ ∈ S₁ ∪ S₂` satisfies `tanh(β_ℓ Ω(L_ℓ) / 4) * g_ℓ ≤ ρ`, the cross-path
bilinear variation decays as `L_H * ρ ^ (S₁.card + S₂.card) * (matRowDiam X₀)²`. -/
theorem pathPair_cross_variation_exp_decay_in_total_depth {L : ℕ}
    (β : Fin L → ℝ) (hβ : ∀ ℓ, 0 ≤ β ℓ) (Lmat : Fin L → Matrix N N ℝ)
    (OV : Fin L → Matrix d d ℝ) (g : Fin L → ℝ) (hg : ∀ ℓ, 0 ≤ g ℓ)
    (hOV : ∀ (ℓ : Fin L) (X : Matrix N d ℝ), matRowDiam (X * OV ℓ) ≤ g ℓ * matRowDiam X)
    (H : Matrix d d ℝ) {L_H ρ : ℝ} (hLH_nn : 0 ≤ L_H)
    (hH_op : ∀ u : d → ℝ, ‖WithLp.toLp 2 (H.mulVec u)‖ ≤ L_H * ‖WithLp.toLp 2 u‖)
    (X₀ : Matrix N d ℝ) (S₁ S₂ : Finset (Fin L))
    (hρ₁ : ∀ ℓ ∈ S₁, Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ ≤ ρ)
    (hρ₂ : ∀ ℓ ∈ S₂, Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ ≤ ρ)
    (p q : N) :
    let A := fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)
    |(pathOutput A OV X₀ S₁ p - pathOutput A OV X₀ S₁ q) ⬝ᵥ
        H.mulVec (pathOutput A OV X₀ S₂ p - pathOutput A OV X₀ S₂ q)| ≤
      L_H * ρ ^ (S₁.card + S₂.card) * (matRowDiam X₀) ^ 2 := by
  intro A
  have hbase := pathPair_cross_variation_dobrushin_hodge_decay β hβ Lmat OV g hg hOV H
    hLH_nn hH_op X₀ S₁ S₂ p q
  have hterm_nn : ∀ ℓ : Fin L, 0 ≤ Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ := fun ℓ =>
    mul_nonneg (le_trans (dobrushinCoeff_nonneg _)
      (dobrushin_rowSoftmaxTemp_le_tanh_hodge (β ℓ) (hβ ℓ) (Lmat ℓ)).1) (hg ℓ)
  have hpow : ∀ (S : Finset (Fin L)),
      (∀ ℓ ∈ S, Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ ≤ ρ) →
        ∏ ℓ ∈ S, Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ ≤ ρ ^ S.card := fun S hρS =>
    (Finset.prod_le_prod (fun ℓ _ => hterm_nn ℓ) hρS).trans_eq (Finset.prod_const ρ)
  have h1 := hpow S₁ hρ₁
  have h2 := hpow S₂ hρ₂
  have hprod_le :
      (∏ ℓ ∈ S₁, Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ) *
          (∏ ℓ ∈ S₂, Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ) ≤
        ρ ^ (S₁.card + S₂.card) := by
    rw [pow_add]
    exact mul_le_mul h1 h2 (Finset.prod_nonneg fun ℓ _ => hterm_nn ℓ)
      ((Finset.prod_nonneg fun ℓ _ => hterm_nn ℓ).trans h1)
  have hstep := mul_le_mul_of_nonneg_right
    (mul_le_mul_of_nonneg_left hprod_le hLH_nn) (sq_nonneg (matRowDiam X₀))
  linarith

omit [Nonempty N] in
/-- Convex-hull row-norm bound along any virtual path `S`:
`‖pathOutput A OV X₀ S p‖₂ ≤ (∏_{ℓ ∈ S} g ℓ) * R_X`. -/
theorem pathOutput_row_norm_le_prod {L : ℕ}
    {A : Fin L → Matrix N N ℝ} (hA : ∀ ℓ, IsRowStochastic (A ℓ))
    (OV : Fin L → Matrix d d ℝ) {g : Fin L → ℝ} (hg : ∀ ℓ, 0 ≤ g ℓ)
    (hOV_op : ∀ (ℓ : Fin L) (u : d → ℝ),
      ‖WithLp.toLp 2 ((OV ℓ)ᵀ.mulVec u)‖ ≤ g ℓ * ‖WithLp.toLp 2 u‖)
    (X₀ : Matrix N d ℝ) {R_X : ℝ} (hx : ∀ m : N, ‖WithLp.toLp 2 (X₀ m)‖ ≤ R_X)
    (S : Finset (Fin L)) (p : N) :
    ‖WithLp.toLp 2 (pathOutput A OV X₀ S p)‖ ≤ (∏ ℓ ∈ S, g ℓ) * R_X := by
  rw [pathOutput_row_eq_attnOut]
  exact attnOut_norm_le_of_isRowStochastic (pathAttn_isRowStochastic hA S) (pathOV OV S)ᵀ
    (Finset.prod_nonneg fun ℓ _ => hg ℓ) (pathOV_transpose_op_bound OV hg hOV_op S) X₀ hx p

/-- **MAIN THEOREM 3b — Raw Query-to-Query Cross-Path Pearce Difference Decay:**
For every virtual-path pair `(S₁, S₂)` and every pair of query positions `(p, q)`:
`|pathPairQuad A OV H X₀ S₁ S₂ p - pathPairQuad A OV H X₀ S₁ S₂ q| ≤
  L_H * R_X * matRowDiam X₀ * (∏_{S₁} g) * (∏_{S₂} g) *
    ((∏_{S₁} tanh(β_ℓ Ω(L_ℓ) / 4)) + (∏_{S₂} tanh(β_ℓ Ω(L_ℓ) / 4)))`.
At `L = 1` with `S₁ = S₂ = {0}`, this collapses with exact constant `2` to
`AttentionToPearceCircuitRouting.pureRoutedPearce_query_variance_dobrushin_hodge_decay`. -/
theorem pathPair_query_diff_dobrushin_hodge_decay {L : ℕ}
    (β : Fin L → ℝ) (hβ : ∀ ℓ, 0 ≤ β ℓ) (Lmat : Fin L → Matrix N N ℝ)
    (OV : Fin L → Matrix d d ℝ) (g : Fin L → ℝ) (hg : ∀ ℓ, 0 ≤ g ℓ)
    (hOV_op : ∀ (ℓ : Fin L) (u : d → ℝ),
      ‖WithLp.toLp 2 ((OV ℓ)ᵀ.mulVec u)‖ ≤ g ℓ * ‖WithLp.toLp 2 u‖)
    (H : Matrix d d ℝ) {L_H R_X : ℝ} (hLH_nn : 0 ≤ L_H)
    (hH_op : ∀ u : d → ℝ, ‖WithLp.toLp 2 (H.mulVec u)‖ ≤ L_H * ‖WithLp.toLp 2 u‖)
    (X₀ : Matrix N d ℝ) (hx : ∀ m : N, ‖WithLp.toLp 2 (X₀ m)‖ ≤ R_X)
    (S₁ S₂ : Finset (Fin L)) (p q : N) :
    let A := fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)
    |pathPairQuad A OV H X₀ S₁ S₂ p - pathPairQuad A OV H X₀ S₁ S₂ q| ≤
      L_H * R_X * matRowDiam X₀ * (∏ ℓ ∈ S₁, g ℓ) * (∏ ℓ ∈ S₂, g ℓ) *
        ((∏ ℓ ∈ S₁, Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4)) +
          ∏ ℓ ∈ S₂, Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4)) := by
  intro A
  have hstoch : ∀ ℓ, IsRowStochastic (A ℓ) := fun ℓ => rowSoftmaxTemp_isRowStochastic (β ℓ) (Lmat ℓ)
  have hOV_diam : ∀ (ℓ : Fin L) (X : Matrix N d ℝ), matRowDiam (X * OV ℓ) ≤ g ℓ * matRowDiam X :=
    fun ℓ X => matRowDiam_mul_right_le_of_opNorm (OV ℓ) (hg ℓ) (hOV_op ℓ) X
  set u₁ := pathOutput A OV X₀ S₁ p
  set u₂ := pathOutput A OV X₀ S₁ q
  set v₁ := pathOutput A OV X₀ S₂ p
  set v₂ := pathOutput A OV X₀ S₂ q
  have hsplit :
      pathPairQuad A OV H X₀ S₁ S₂ p - pathPairQuad A OV H X₀ S₁ S₂ q =
        (u₁ - u₂) ⬝ᵥ H.mulVec v₁ + u₂ ⬝ᵥ H.mulVec (v₁ - v₂) := by
    unfold pathPairQuad; rw [sub_dotProduct, Matrix.mulVec_sub, dotProduct_sub]; ring
  rw [hsplit]
  have hd1 := pathOutput_diff_norm_le_dobrushin_hodge β hβ Lmat OV g hg hOV_diam X₀ S₁ p q
  have hd2 := pathOutput_diff_norm_le_dobrushin_hodge β hβ Lmat OV g hg hOV_diam X₀ S₂ p q
  have hn1 := pathOutput_row_norm_le_prod hstoch OV hg hOV_op X₀ hx S₂ p
  have hn2 := pathOutput_row_norm_le_prod hstoch OV hg hOV_op X₀ hx S₁ q
  rw [Finset.prod_mul_distrib] at hd1 hd2
  have ht1 := mul_le_mul_of_nonneg_left
    (mul_le_mul hd1 hn1 (norm_nonneg _) (le_trans (norm_nonneg _) hd1)) hLH_nn
  have ht2 := mul_le_mul_of_nonneg_left
    (mul_le_mul hn2 hd2 (norm_nonneg _) (le_trans (norm_nonneg _) hn2)) hLH_nn
  linarith [abs_add_le ((u₁ - u₂) ⬝ᵥ H.mulVec v₁) (u₂ ⬝ᵥ H.mulVec (v₁ - v₂)),
    abs_dot_mulVec_le H hH_op (u₁ - u₂) v₁, abs_dot_mulVec_le H hH_op u₂ (v₁ - v₂)]

/-- **Hodge-Flat Multi-Layer Rank-1 Routing Collapse Corollary:**
Whenever ANY active layer `ℓ₁ ∈ S₁` and ANY active layer `ℓ₂ ∈ S₂` have zero 4-cycle Hodge
oscillation (`Ω(L_{ℓ₁}) = Ω(L_{ℓ₂}) = 0`), the cross-path Pearce readout `pathPairQuad` is
identically constant across all query tokens `p, q : N`! -/
theorem pathPair_constant_of_flat_layers {L : ℕ}
    (β : Fin L → ℝ) (hβ : ∀ ℓ, 0 ≤ β ℓ) (Lmat : Fin L → Matrix N N ℝ)
    (OV : Fin L → Matrix d d ℝ) (H : Matrix d d ℝ) (X₀ : Matrix N d ℝ)
    (S₁ S₂ : Finset (Fin L)) {ℓ₁ ℓ₂ : Fin L}
    (hmem₁ : ℓ₁ ∈ S₁) (hflat₁ : hodgeOscillation (Lmat ℓ₁) = 0)
    (hmem₂ : ℓ₂ ∈ S₂) (hflat₂ : hodgeOscillation (Lmat ℓ₂) = 0) (p q : N) :
    let A := fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)
    pathPairQuad A OV H X₀ S₁ S₂ p = pathPairQuad A OV H X₀ S₁ S₂ q := by
  intro A
  have hr1 := virtualPath_rankOne_of_any_flat_layer β hβ Lmat S₁ hmem₁ hflat₁ p q
  have hr2 := virtualPath_rankOne_of_any_flat_layer β hβ Lmat S₂ hmem₂ hflat₂ p q
  have hu1 : pathOutput A OV X₀ S₁ p = pathOutput A OV X₀ S₁ q := by
    rw [pathOutput_row_eq_sum, pathOutput_row_eq_sum]
    exact Finset.sum_congr rfl fun j _ => by rw [hr1 j]
  have hu2 : pathOutput A OV X₀ S₂ p = pathOutput A OV X₀ S₂ q := by
    rw [pathOutput_row_eq_sum, pathOutput_row_eq_sum]
    exact Finset.sum_congr rfl fun k _ => by rw [hr2 k]
  unfold pathPairQuad
  rw [hu1, hu2]

omit [Nonempty N] in
/-- **Unattenuated Skip-Path `(∅, ∅)` Pearce Preservation:**
Unlike deep active paths (which decay exponentially in depth), the `(∅, ∅)` skip-path pair
preserves `H` and the raw token Pearce readout `X₀ i ⬝ᵥ H *ᵥ X₀ i` with zero attenuation. -/
theorem skip_path_pearce_unattenuated {L : ℕ} (A : Fin L → Matrix N N ℝ)
    (OV : Fin L → Matrix d d ℝ) (H : Matrix d d ℝ) (X₀ : Matrix N d ℝ) :
    pathPearce OV ∅ ∅ H = H ∧
      ∀ i : N, pathPairQuad A OV H X₀ ∅ ∅ i = X₀ i ⬝ᵥ H.mulVec (X₀ i) := by
  refine ⟨pathPearce_empty_empty OV H, fun i => ?_⟩
  unfold pathPairQuad
  rw [pathOutput_empty]

omit [DecidableEq N] [DecidableEq d] in
private theorem exists_pair_pearce_ge_of_diam_floor (X : Matrix N d ℝ) (H : Matrix d d ℝ)
    {μ_min m : ℝ} (hμ : 0 ≤ μ_min) (hm : 0 ≤ m) (hle : m ≤ matRowDiam X)
    (hpd : ∀ u : d → ℝ, μ_min * ‖WithLp.toLp 2 u‖ ^ 2 ≤ u ⬝ᵥ H.mulVec u) :
    ∃ p q : N, μ_min * m ^ 2 ≤ (X p - X q) ⬝ᵥ H.mulVec (X p - X q) := by
  obtain ⟨pq, _, hpq⟩ := Finset.exists_mem_eq_sup' (Finset.univ_nonempty :
    (Finset.univ : Finset (N × N)).Nonempty)
    (fun ab : N × N => ‖toRowVec X ab.1 - toRowVec X ab.2‖)
  refine ⟨pq.1, pq.2, ?_⟩
  have hdiam : ‖WithLp.toLp 2 (X pq.1 - X pq.2)‖ = matRowDiam X := by
    have hsub : WithLp.toLp 2 (X pq.1 - X pq.2) = toRowVec X pq.1 - toRowVec X pq.2 := by
      ext c; rfl
    rw [hsub]; exact hpq.symm
  have hsq : m ^ 2 ≤ ‖WithLp.toLp 2 (X pq.1 - X pq.2)‖ ^ 2 := by
    rw [hdiam]; nlinarith [matRowDiam_nonneg X]
  exact (mul_le_mul_of_nonneg_left hsq hμ).trans (hpd (X pq.1 - X pq.2))

/-- **MAIN THEOREM 3c — Positive-Definite Skip-Connection Pearce Anti-Collapse Floor:**
For any positive-definite Pearce operator `H` (`μ_min ‖u‖₂² ≤ uᵀ H u`, `0 ≤ μ_min`), whenever
`∏_ℓ (1 + tanh(β_ℓ Ω(L_ℓ) / 4) * g_ℓ) ≤ 2`, there exist query tokens `p, q : N` whose depth-`L`
stack representation separation measured in the Pearce quadratic form satisfies:
`μ_min * ((2 - ∏_ℓ (1 + tanh(β_ℓ Ω(L_ℓ) / 4) * g_ℓ)) * matRowDiam X₀)² ≤
  (stackOut A OV X₀ p - stackOut A OV X₀ q)ᵀ H (stackOut A OV X₀ p - stackOut A OV X₀ q)`. -/
theorem skip_connection_pearce_anti_collapse_floor {L : ℕ}
    (β : Fin L → ℝ) (hβ : ∀ ℓ, 0 ≤ β ℓ) (Lmat : Fin L → Matrix N N ℝ)
    (OV : Fin L → Matrix d d ℝ) (g : Fin L → ℝ) (hg : ∀ ℓ, 0 ≤ g ℓ)
    (hOV : ∀ (ℓ : Fin L) (X : Matrix N d ℝ), matRowDiam (X * OV ℓ) ≤ g ℓ * matRowDiam X)
    (H : Matrix d d ℝ) {μ_min : ℝ} (hμ : 0 ≤ μ_min)
    (hpd : ∀ u : d → ℝ, μ_min * ‖WithLp.toLp 2 u‖ ^ 2 ≤ u ⬝ᵥ H.mulVec u)
    (X₀ : Matrix N d ℝ)
    (hprod : ∏ ℓ : Fin L, (1 + Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ) ≤ 2) :
    let A := fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)
    ∃ p q : N,
      μ_min * ((2 - ∏ ℓ : Fin L, (1 + Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ)) *
          matRowDiam X₀) ^ 2 ≤
        (stackOut A OV X₀ p - stackOut A OV X₀ q) ⬝ᵥ
          H.mulVec (stackOut A OV X₀ p - stackOut A OV X₀ q) :=
  exists_pair_pearce_ge_of_diam_floor (stackOut (fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)) OV X₀) H
    hμ (mul_nonneg (by linarith) (matRowDiam_nonneg X₀))
    (skip_hodge_gain_anti_collapse_floor β hβ Lmat OV g hg hOV X₀) hpd

/-- **MAIN THEOREM 3d — Depth-Uniform `c / L` Pearce Anti-Collapse vs. Deep Exponential Cross-Path
Decay Dichotomy:**
Under `c / L` residual scaling (`1 ≤ L`, `c < log 2`, `g ℓ ≤ c / L`) with layer-wise contraction
bound `tanh(β_ℓ Ω(L_ℓ) / 4) * g_ℓ ≤ ρ` and strictly positive-definite bounded Pearce operator `H`
(`0 < μ_min`, `μ_min ‖u‖₂² ≤ uᵀ H u`, `‖H u‖₂ ≤ L_H ‖u‖₂`), the depth-uniform Pearce separation
floor holds for all `L ≥ 1` simultaneously with exponential decay of every deep virtual-path pair. -/
theorem skip_residual_scaling_uniform_pearce_floor {L : ℕ} (hL : 1 ≤ L)
    (β : Fin L → ℝ) (hβ : ∀ ℓ, 0 ≤ β ℓ) (Lmat : Fin L → Matrix N N ℝ)
    (OV : Fin L → Matrix d d ℝ) (g : Fin L → ℝ) (hg : ∀ ℓ, 0 ≤ g ℓ)
    (hOV : ∀ (ℓ : Fin L) (X : Matrix N d ℝ), matRowDiam (X * OV ℓ) ≤ g ℓ * matRowDiam X)
    {c ρ : ℝ} (hc_lt : c < Real.log 2)
    (hg_scale : ∀ ℓ : Fin L, g ℓ ≤ c / (L : ℝ))
    (hρ : ∀ ℓ : Fin L, Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ ≤ ρ)
    (H : Matrix d d ℝ) {μ_min L_H : ℝ} (hμ : 0 < μ_min) (hLH_nn : 0 ≤ L_H)
    (hpd : ∀ u : d → ℝ, μ_min * ‖WithLp.toLp 2 u‖ ^ 2 ≤ u ⬝ᵥ H.mulVec u)
    (hH_op : ∀ u : d → ℝ, ‖WithLp.toLp 2 (H.mulVec u)‖ ≤ L_H * ‖WithLp.toLp 2 u‖)
    (X₀ : Matrix N d ℝ) :
    let A := fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)
    0 < μ_min * (2 - Real.exp c) ^ 2 ∧
      (∃ p q : N,
        μ_min * ((2 - Real.exp c) * matRowDiam X₀) ^ 2 ≤
          (stackOut A OV X₀ p - stackOut A OV X₀ q) ⬝ᵥ
            H.mulVec (stackOut A OV X₀ p - stackOut A OV X₀ q)) ∧
      (∀ (S₁ S₂ : Finset (Fin L)) (p q : N),
        |(pathOutput A OV X₀ S₁ p - pathOutput A OV X₀ S₁ q) ⬝ᵥ
            H.mulVec (pathOutput A OV X₀ S₂ p - pathOutput A OV X₀ S₂ q)| ≤
          L_H * ρ ^ (S₁.card + S₂.card) * (matRowDiam X₀) ^ 2) := by
  intro A
  have hanti := skip_residual_scaling_uniform_anti_collapse hL β hβ Lmat OV g hg hOV hc_lt
    hg_scale (ρ := 1) (fun ℓ => by
      rw [Real.tanh_eq_sinh_div_cosh, div_le_one (Real.cosh_pos _)]
      have hsub : Real.cosh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) -
          Real.sinh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) =
          Real.exp (-(β ℓ * hodgeOscillation (Lmat ℓ) / 4)) := by
        rw [Real.cosh_eq, Real.sinh_eq]; ring
      linarith [Real.exp_pos (-(β ℓ * hodgeOscillation (Lmat ℓ) / 4))]) X₀
  exact ⟨mul_pos hμ (sq_pos_of_pos hanti.1),
    exists_pair_pearce_ge_of_diam_floor (stackOut A OV X₀) H hμ.le
      (mul_nonneg hanti.1.le (matRowDiam_nonneg X₀)) hanti.2.1 hpd,
    fun S₁ S₂ p q => pathPair_cross_variation_exp_decay_in_total_depth β hβ Lmat OV g hg hOV H
      hLH_nn hH_op X₀ S₁ S₂ (fun ℓ _ => hρ ℓ) (fun ℓ _ => hρ ℓ) p q⟩

omit [Fintype N] [Nonempty N] [DecidableEq N] [Fintype d] [DecidableEq d] in
/-- **Pure `NO DATA` Non-Vacuity Witness (Firewall + Positive-Definite Skip Floor):**
For every depth `L ≥ 1`, simultaneously exhibits a nontrivial multi-layer head-routing firewall
and a strictly positive depth-uniform Pearce anti-collapse floor. -/
theorem multilayer_attn_pearce_nonvacuous_witness {L : ℕ} (hL : 1 ≤ L) :
    (∃ (OV : Fin L → Matrix (Fin 2) (Fin 2) ℝ) (H : Matrix (Fin 2) (Fin 2) ℝ),
      H.IsSymm ∧ H ≠ 0 ∧ (∀ ℓ, OV ℓ ≠ 0) ∧ (∀ ℓ, H * (OV ℓ)ᵀ = 0) ∧
        (∀ S₁ S₂ : Finset (Fin L), (S₁ ≠ ∅ ∨ S₂ ≠ ∅) → pathPearce OV S₁ S₂ H = 0)) ∧
    (∃ (β : Fin L → ℝ) (Lmat : Fin L → Matrix (Fin 2) (Fin 2) ℝ)
      (OV : Fin L → Matrix (Fin 2) (Fin 2) ℝ) (H X₀ : Matrix (Fin 2) (Fin 2) ℝ) (p q : Fin 2),
      0 < (stackOut (fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)) OV X₀ p -
            stackOut (fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)) OV X₀ q) ⬝ᵥ
          H.mulVec (stackOut (fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)) OV X₀ p -
            stackOut (fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)) OV X₀ q)) := by
  constructor
  · let OV : Fin L → Matrix (Fin 2) (Fin 2) ℝ := fun _ => !![1, 0; 0, 0]
    let H : Matrix (Fin 2) (Fin 2) ℝ := !![0, 0; 0, 1]
    have hH : H.IsSymm := by ext i j; fin_cases i <;> fin_cases j <;> simp [H]
    have hH_ne : H ≠ 0 := fun h0 => by simpa [H] using congrFun (congrFun h0 1) 1
    have hOV_ne : ∀ ℓ, OV ℓ ≠ 0 := fun ℓ h0 => by simpa [OV] using congrFun (congrFun h0 0) 0
    have hker : ∀ ℓ, H * (OV ℓ)ᵀ = 0 := fun ℓ => by
      ext i j; fin_cases i <;> fin_cases j <;> simp [H, OV, Matrix.mul_apply, Fin.sum_univ_two]
    exact ⟨OV, H, hH, hH_ne, hOV_ne, hker,
      (multilayer_all_layer_firewall_invariance (N := Fin 2) OV H hH hker).1⟩
  · let β : Fin L → ℝ := fun _ => 0
    let Lmat : Fin L → Matrix (Fin 2) (Fin 2) ℝ := fun _ => 0
    let OV : Fin L → Matrix (Fin 2) (Fin 2) ℝ := fun _ => 0
    let H : Matrix (Fin 2) (Fin 2) ℝ := 1
    let X₀ : Matrix (Fin 2) (Fin 2) ℝ := !![1, 0; 0, 0]
    have hdiam_pos : 0 < matRowDiam X₀ := by
      refine lt_of_lt_of_le (norm_pos_iff.mpr fun h0 => ?_)
        (Finset.le_sup' (fun ab : Fin 2 × Fin 2 => ‖toRowVec X₀ ab.1 - toRowVec X₀ ab.2‖)
          (Finset.mem_univ (0, 1)))
      have hc : (toRowVec X₀ 0 - toRowVec X₀ 1) 0 = 0 := by rw [h0]; rfl
      simp [toRowVec, X₀] at hc
    have hc_lt : (1 / 2 : ℝ) < Real.log 2 := by
      have hexp : Real.exp (1 / 2 : ℝ) < 2 := by
        have h1 : Real.exp (1 / 2 : ℝ) ^ 2 < 2 ^ 2 := by
          rw [← Real.exp_nat_mul]; norm_num; linarith [Real.exp_one_lt_d9]
        nlinarith [Real.exp_pos (1 / 2 : ℝ)]
      simpa [Real.log_exp] using Real.log_lt_log (Real.exp_pos _) hexp
    have hOV_zero : ∀ (ℓ : Fin L) (X : Matrix (Fin 2) (Fin 2) ℝ),
        matRowDiam (X * OV ℓ) ≤ 0 * matRowDiam X := fun ℓ X =>
      matRowDiam_mul_right_le_of_opNorm (OV ℓ) le_rfl (fun u => by simp [OV]) X
    have hpd : ∀ u : Fin 2 → ℝ, (1 : ℝ) * ‖WithLp.toLp 2 u‖ ^ 2 ≤ u ⬝ᵥ H.mulVec u := fun u => by
      rw [one_mul, EuclideanSpace.norm_sq_eq]; simp [H, dotProduct, Real.norm_eq_abs, sq]
    have hmain := skip_residual_scaling_uniform_pearce_floor hL β (fun _ => le_rfl) Lmat OV
      (fun _ => 0) (fun _ => le_rfl) hOV_zero (c := 1 / 2) (ρ := 0) hc_lt
      (fun _ => by positivity) (fun _ => by simp [β]) H one_pos zero_le_one hpd
      (fun u => by simp [H]) X₀
    obtain ⟨p, q, hpq⟩ := hmain.2.1
    have hfloor_pos : 0 < (1 : ℝ) * ((2 - Real.exp (1 / 2 : ℝ)) * matRowDiam X₀) ^ 2 := by
      have : (1 : ℝ) * ((2 - Real.exp (1 / 2 : ℝ)) * matRowDiam X₀) ^ 2 =
          ((1 : ℝ) * (2 - Real.exp (1 / 2 : ℝ)) ^ 2) * (matRowDiam X₀) ^ 2 := by ring
      rw [this]; exact mul_pos hmain.1 (sq_pos_of_pos hdiam_pos)
    exact ⟨β, Lmat, OV, H, X₀, p, q, lt_of_lt_of_le hfloor_pos hpq⟩

end DobrushinDecayAndSkipFloor

end AtlasWhitebox.Attention.MultiLayerAttentionPearceComposition
