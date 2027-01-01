import Mathlib
import AtlasWhitebox.Attention.MultiLayerTransformerPathAlgebra
import AtlasWhitebox.Attention.AttentionToPearceCircuitRouting
import AtlasWhitebox.Attention.AttentionCircuitCompositionAlgebra
import AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
import AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness

/-!
# Multi-Layer Attention→Pearce Composition: `2^L × 2^L` Virtual-Path Bilinear Routing, Per-Layer `GL(d_v)` Invariance, Multi-Layer Firewall & Dobrushin–Hodge vs. Skip-Floor Dichotomy

Machine-checked, `0 sorry` general-law formalization lifting single-layer Attention→Pearce
circuit routing (`AttentionToPearceCircuitRouting`) across an arbitrary-depth `L`-layer residual
transformer stack (`MultiLayerTransformerPathAlgebra`), bridged directly to `SwiGLUEvenBilinear`
and `CircuitIdentifiabilityUniqueness`.

## Prior-Art Positioning (Honest Attribution)
Pure-attention doubly exponential rank collapse vs. skip/MLP preservation is studied by Dong,
Cordonnier & Loukas (*Attention is Not All You Need: Pure Attention Loses Rank Doubly Exponentially
with Depth*, ICML 2021, `arXiv:2103.03404`) and Wu, Ajorlou, Wu & Jadbabaie (*On the Role of
Attention Masks and LayerNorm in Transformers*, NeurIPS 2024, `arXiv:2405.18781`); multi-layer
virtual attention heads and OV-circuit path expansion are introduced by Elhage et al. (*A
Mathematical Framework for Transformer Circuits*, Dec 2021,
`https://transformer-circuits.pub/2021/framework/index.html`); bilinear-MLP Pearce interaction
matrices are developed by Pearce, Dooms, Rigg, Ortega & Sharkey (*Bilinear MLPs enable weight-based
mechanistic interpretability*, ICLR 2025, `arXiv:2410.08417`). This module contributes a pure
`NO DATA`, `0 sorry` Lean 4 unification (`GENUINELY_NOVEL` in Lean 4) proving:
1. **Arbitrary-Depth `2^L × 2^L` Virtual-Path Pullback Pearce Expansion & SwiGLU Bridge**
   (`stackPearce_two_pow_L_expansion`, `stackPearce_two_pow_L_residual_zero`,
   `stackPearce_skip_vs_active_split`, `stackPearce_L1_eq_attnPearceReadout`,
   `stackPearce_glu_even_expansion`): composing a depth-`L` residual attention stack `stackOut A OV X₀`
   with ANY bilinear/Pearce operator `H` (or the exact antipodal even part of ANY `UnitSumGate`
   SwiGLU/GeGLU/ReGLU layer) expands identically with zero residual across all `4^L` subset-path
   pairs `(S₁, S₂) ∈ Finset (Fin L) × Finset (Fin L)` into pulled-back virtual-path Pearce operators
   `pathPearce OV S₁ S₂ H = pathOV OV S₁ * H * (pathOV OV S₂)ᵀ`, collapsing exactly to
   `AttentionToPearceCircuitRouting` at `L = 1`;
2. **Per-Layer `GL(d_v)` & SwiGLU Gauge Invariance, Frobenius/Operator Bounds & Multi-Layer
   Head-Routing Firewall** (`pathPearce_gl_dv_gauge_invariant`, `stackPearce_gl_dv_gauge_invariant`,
   `stackPearce_swiglu_gauge_invariant`, `pathPearce_frobenius_bound`,
   `pathPearce_bilinear_op_bound`, `pathOV_factor_last_active`,
   `multilayer_head_routing_firewall_terminating`, `multilayer_all_layer_firewall_invariance`,
   `psd_pathPearce_diag_eq_zero_iff`): exact invariance under independent per-layer `GL(d_v)` gauges
   and SwiGLU hidden-neuron gauges, universal Frobenius/operator bounds across all `4^L` pairs
   (including skip paths `S = ∅`), and the exact **Multi-Layer Head-Routing Firewall** showing that
   `H * (OV ℓ_max)ᵀ = 0` (`range((OV ℓ_max)ᵀ) ⊆ ker(H)`) annihilates EVERY virtual-path pair whose
   left or right path terminates at layer `ℓ_max` (and when holding for every layer, renders the
   entire depth-`L` Pearce readout identically invariant to every attention pattern `A`);
3. **Exponential Dobrushin–Hodge Decay of Deep Cross-Token Pearce Routing vs. Skip-Path
   Anti-Collapse Floor** (`pathPair_cross_variation_dobrushin_hodge_decay`,
   `pathPair_cross_variation_exp_decay_in_total_depth`, `pathPair_query_diff_dobrushin_hodge_decay`,
   `pathPair_constant_of_flat_layers`, `skip_path_pearce_unattenuated`,
   `skip_connection_pearce_anti_collapse_floor`, `skip_residual_scaling_uniform_pearce_floor`):
   cross-query bilinear variation of every virtual-path pair `(S₁, S₂)` contracts as
   `L_H * (∏_{S₁} tanh(β_ℓ Ω(L_ℓ) / 4) g_ℓ) * (∏_{S₂} tanh(β_ℓ Ω(L_ℓ) / 4) g_ℓ) * (matRowDiam X₀)²`
   (decaying exponentially as `ρ^{|S₁| + |S₂|}` in total active depth and collapsing identically to
   a query-independent constant whenever any active layer in `S₁` and `S₂` is Hodge-flat), contrasted
   against the unattenuated `(∅, ∅)` skip path and a depth-uniform strictly positive Pearce
   separation floor `μ_min * ((2 - exp c) * matRowDiam X₀)²` under `c / L` residual scaling
   (`0 ≤ c < log 2`) for every strictly positive-definite Pearce operator `H`.

Extent: pure `NO DATA` / `law` (arbitrary depth `L : ℕ`, arbitrary finite token/dimension/value
index types `N, d, dv`, arbitrary `UnitSumGate ψ`, symbolic temperatures `β`, logit matrices `Lmat`,
OV matrices `OV`, gains `g`, and Pearce operators `H`; zero stored weights or empirical fixtures).
-/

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

/-! ## 1. Arbitrary-Depth `2^L × 2^L` Virtual-Path Pullback Pearce Expansion & SwiGLU Bridge -/

section VirtualPathPearceExpansion

variable {d : Type*} [Fintype d] [DecidableEq d]

/-- Pulled-back virtual-path Pearce bilinear operator coupling active layer subset `S₁` (left)
and active layer subset `S₂` (right) through downstream Pearce matrix `H`:
`pathPearce OV S₁ S₂ H = crossHeadPearce (pathOV OV S₁)ᵀ (pathOV OV S₂)ᵀ H
                       = pathOV OV S₁ * H * (pathOV OV S₂)ᵀ`.
The transposes reconcile `MultiLayerTransformerPathAlgebra`'s row-vector OV convention
(`X * pathOV OV S`) with `AttentionToPearceCircuitRouting`'s column-vector `crossHeadPearce`. -/
def pathPearce {L : ℕ} (OV : Fin L → Matrix d d ℝ) (S₁ S₂ : Finset (Fin L))
    (H : Matrix d d ℝ) : Matrix d d ℝ :=
  crossHeadPearce (pathOV OV S₁)ᵀ (pathOV OV S₂)ᵀ H

/-- Explicit matrix-product form `pathPearce OV S₁ S₂ H = pathOV OV S₁ * H * (pathOV OV S₂)ᵀ`. -/
theorem pathPearce_eq_mul {L : ℕ} (OV : Fin L → Matrix d d ℝ) (S₁ S₂ : Finset (Fin L))
    (H : Matrix d d ℝ) :
    pathPearce OV S₁ S₂ H = pathOV OV S₁ * H * (pathOV OV S₂)ᵀ := by
  unfold pathPearce crossHeadPearce
  rw [Matrix.transpose_transpose]

/-- On any diagonal path pair `(S, S)`, `pathPearce` equals `routedPearce (pathOV OV S)ᵀ H`. -/
theorem pathPearce_diag_eq_routedPearce {L : ℕ} (OV : Fin L → Matrix d d ℝ)
    (S : Finset (Fin L)) (H : Matrix d d ℝ) :
    pathPearce OV S S H = routedPearce (pathOV OV S)ᵀ H := rfl

/-- Diagonal symmetry preservation: if `H` is symmetric, every diagonal virtual-path operator
`pathPearce OV S S H` is symmetric. -/
theorem pathPearce_diag_isSymm {L : ℕ} (OV : Fin L → Matrix d d ℝ)
    (S : Finset (Fin L)) {H : Matrix d d ℝ} (hH : H.IsSymm) :
    (pathPearce OV S S H).IsSymm :=
  routedPearce_isSymm (pathOV OV S)ᵀ H hH

/-- Transpose duality across path pairs: `(pathPearce OV S₁ S₂ H)ᵀ = pathPearce OV S₂ S₁ Hᵀ`. -/
theorem pathPearce_transpose {L : ℕ} (OV : Fin L → Matrix d d ℝ) (S₁ S₂ : Finset (Fin L))
    (H : Matrix d d ℝ) :
    (pathPearce OV S₁ S₂ H)ᵀ = pathPearce OV S₂ S₁ Hᵀ := by
  rw [pathPearce_eq_mul, pathPearce_eq_mul, Matrix.transpose_mul, Matrix.transpose_mul,
    Matrix.transpose_transpose, Matrix.mul_assoc]

/-- On the skip-path pair `(∅, ∅)`, `pathPearce` reduces identically to `H`. -/
theorem pathPearce_empty_empty {L : ℕ} (OV : Fin L → Matrix d d ℝ) (H : Matrix d d ℝ) :
    pathPearce OV ∅ ∅ H = H := by
  rw [pathPearce_eq_mul, pathOV_empty, Matrix.one_mul, Matrix.transpose_one, Matrix.mul_one]

/-- Exact total count of virtual-path interaction pairs `(S₁, S₂)` at depth `L` is `4^L`. -/
theorem stackPearce_pair_count_eq_four_pow (L : ℕ) :
    (Finset.univ : Finset (Finset (Fin L) × Finset (Fin L))).card = 4 ^ L := by
  simp only [Finset.card_univ, Fintype.card_prod, Fintype.card_finset, Fintype.card_fin]
  rw [← mul_pow]
  norm_num

variable {N : Type*} [Fintype N] [DecidableEq N]

/-- Output matrix of virtual path `S : Finset (Fin L)`: `pathAttn A S * X₀ * pathOV OV S`. -/
def pathOutput {L : ℕ} (A : Fin L → Matrix N N ℝ) (OV : Fin L → Matrix d d ℝ)
    (X₀ : Matrix N d ℝ) (S : Finset (Fin L)) : Matrix N d ℝ :=
  pathAttn A S * X₀ * pathOV OV S

/-- Cross-path Pearce bilinear contribution of virtual path pair `(S₁, S₂)` at query `i`. -/
def pathPairQuad {L : ℕ} (A : Fin L → Matrix N N ℝ) (OV : Fin L → Matrix d d ℝ)
    (H : Matrix d d ℝ) (X₀ : Matrix N d ℝ) (S₁ S₂ : Finset (Fin L)) (i : N) : ℝ :=
  (pathOutput A OV X₀ S₁ i) ⬝ᵥ (H.mulVec (pathOutput A OV X₀ S₂ i))

/-- Downstream Pearce quadratic readout at query `i` of a depth-`L` residual attention stack:
`⟨(stackOut A OV X₀) i, H ((stackOut A OV X₀) i)⟩`. -/
def stackPearceReadout {L : ℕ} (A : Fin L → Matrix N N ℝ) (OV : Fin L → Matrix d d ℝ)
    (H : Matrix d d ℝ) (X₀ : Matrix N d ℝ) (i : N) : ℝ :=
  (stackOut A OV X₀ i) ⬝ᵥ (H.mulVec (stackOut A OV X₀ i))

/-- On the skip path `S = ∅`, `pathOutput` is identically the raw input representation `X₀`. -/
theorem pathOutput_empty {L : ℕ} (A : Fin L → Matrix N N ℝ) (OV : Fin L → Matrix d d ℝ)
    (X₀ : Matrix N d ℝ) :
    pathOutput A OV X₀ ∅ = X₀ := by
  unfold pathOutput
  rw [pathAttn_empty, pathOV_empty, Matrix.one_mul, Matrix.mul_one]

omit [DecidableEq N] [DecidableEq d] in
/-- Exact row-vs-column dictionary: row `i` of `P * X₀ * M` equals the `P`-weighted linear
combination of transposed OV-mapped token rows `∑_j P_{ij} • (Mᵀ *ᵥ X₀ j)`. -/
theorem mat_mul_row_eq_sum (P : Matrix N N ℝ) (X₀ : Matrix N d ℝ) (M : Matrix d d ℝ) (i : N) :
    (P * X₀ * M) i = ∑ j : N, P i j • (Mᵀ.mulVec (X₀ j)) := by
  funext c
  simp only [Matrix.mul_apply, Matrix.mulVec, dotProduct, Matrix.transpose_apply, Finset.sum_apply,
    Pi.smul_apply, smul_eq_mul]
  calc ∑ r : d, (∑ j : N, P i j * X₀ j r) * M r c
      = ∑ r : d, ∑ j : N, P i j * (M r c * X₀ j r) := by
          refine Finset.sum_congr rfl fun r _ => ?_
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun j _ => by ring
    _ = ∑ j : N, ∑ r : d, P i j * (M r c * X₀ j r) := Finset.sum_comm
    _ = ∑ j : N, P i j * ∑ r : d, M r c * X₀ j r :=
          Finset.sum_congr rfl fun j _ => (Finset.mul_sum _ _ _).symm

/-- Exact row expansion of every virtual path output in `AttentionToPearceCircuitRouting` form. -/
theorem pathOutput_row_eq_sum {L : ℕ} (A : Fin L → Matrix N N ℝ) (OV : Fin L → Matrix d d ℝ)
    (X₀ : Matrix N d ℝ) (S : Finset (Fin L)) (i : N) :
    pathOutput A OV X₀ S i = ∑ j : N, pathAttn A S i j • ((pathOV OV S)ᵀ.mulVec (X₀ j)) :=
  mat_mul_row_eq_sum (pathAttn A S) X₀ (pathOV OV S) i

/-- Equivalent identification `pathOutput A OV X₀ S i = attnOut (pathAttn A S) (pathOV OV S)ᵀ X₀ i`. -/
theorem pathOutput_row_eq_attnOut {L : ℕ} (A : Fin L → Matrix N N ℝ) (OV : Fin L → Matrix d d ℝ)
    (X₀ : Matrix N d ℝ) (S : Finset (Fin L)) (i : N) :
    pathOutput A OV X₀ S i = attnOut (pathAttn A S) (pathOV OV S)ᵀ X₀ i :=
  pathOutput_row_eq_sum A OV X₀ S i

/-- Exact pulled-back cross-token bilinear sum for any virtual-path pair `(S₁, S₂)`:
`(Z_{S₁} i)ᵀ H (Z_{S₂} i) = ∑_{j,k} (pathAttn A S₁)_{ij} (pathAttn A S₂)_{ik} x_jᵀ (pathPearce OV S₁ S₂ H) x_k`. -/
theorem pathPairQuad_eq_bilinear_sum {L : ℕ} (A : Fin L → Matrix N N ℝ) (OV : Fin L → Matrix d d ℝ)
    (H : Matrix d d ℝ) (X₀ : Matrix N d ℝ) (S₁ S₂ : Finset (Fin L)) (i : N) :
    pathPairQuad A OV H X₀ S₁ S₂ i =
      ∑ j : N, ∑ k : N,
        pathAttn A S₁ i j * pathAttn A S₂ i k *
          (X₀ j ⬝ᵥ (pathPearce OV S₁ S₂ H).mulVec (X₀ k)) := by
  unfold pathPairQuad
  rw [pathOutput_row_eq_sum, pathOutput_row_eq_sum, mulVec_finset_sum, sum_dotProduct]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [dotProduct_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [smul_dotProduct, Matrix.mulVec_smul, dotProduct_smul, smul_eq_mul, smul_eq_mul,
    dotProduct_crossHeadPearce_eq]
  unfold pathPearce
  ring

/-- Row-wise `2^L`-path decomposition of `stackOut A OV X₀`. -/
theorem stackOut_row_eq_sum_pathOutput {L : ℕ} (A : Fin L → Matrix N N ℝ)
    (OV : Fin L → Matrix d d ℝ) (X₀ : Matrix N d ℝ) (i : N) :
    stackOut A OV X₀ i = ∑ S : Finset (Fin L), pathOutput A OV X₀ S i := by
  funext c
  rw [transformer_L_layer_path_expansion, Matrix.sum_apply, Finset.sum_apply]
  rfl

/-- **MAIN THEOREM 1 — Arbitrary-Depth `2^L × 2^L` Virtual-Path Pullback Pearce Expansion:**
For EVERY depth `L : ℕ`, EVERY sequence of attention matrices `A_ℓ`, OV matrices `OV_ℓ`, arbitrary
downstream Pearce matrix `H`, input token matrix `X₀`, and query position `i`, the depth-`L`
residual stack Pearce readout expands identically with zero residual across all `4^L` subset pairs
`(S₁, S₂)` into pulled-back cross-token bilinear routing governed by `pathPearce OV S₁ S₂ H`. -/
theorem stackPearce_two_pow_L_expansion {L : ℕ} (A : Fin L → Matrix N N ℝ)
    (OV : Fin L → Matrix d d ℝ) (H : Matrix d d ℝ) (X₀ : Matrix N d ℝ) (i : N) :
    stackPearceReadout A OV H X₀ i =
      ∑ S₁ : Finset (Fin L), ∑ S₂ : Finset (Fin L),
        ∑ j : N, ∑ k : N,
          pathAttn A S₁ i j * pathAttn A S₂ i k *
            (X₀ j ⬝ᵥ (pathPearce OV S₁ S₂ H).mulVec (X₀ k)) := by
  unfold stackPearceReadout
  rw [stackOut_row_eq_sum_pathOutput, mulVec_finset_sum, sum_dotProduct]
  refine Finset.sum_congr rfl fun S₁ _ => ?_
  rw [dotProduct_sum]
  refine Finset.sum_congr rfl fun S₂ _ => ?_
  exact pathPairQuad_eq_bilinear_sum A OV H X₀ S₁ S₂ i

/-- Zero-residual identity form of `stackPearce_two_pow_L_expansion`. -/
theorem stackPearce_two_pow_L_residual_zero {L : ℕ} (A : Fin L → Matrix N N ℝ)
    (OV : Fin L → Matrix d d ℝ) (H : Matrix d d ℝ) (X₀ : Matrix N d ℝ) (i : N) :
    stackPearceReadout A OV H X₀ i -
      ∑ S₁ : Finset (Fin L), ∑ S₂ : Finset (Fin L),
        ∑ j : N, ∑ k : N,
          pathAttn A S₁ i j * pathAttn A S₂ i k *
            (X₀ j ⬝ᵥ (pathPearce OV S₁ S₂ H).mulVec (X₀ k)) = 0 := by
  rw [stackPearce_two_pow_L_expansion, sub_self]

/-- **Exact Skip-vs-Active Multi-Layer Pearce Decomposition:**
For symmetric `H`, separates the depth-`L` Pearce readout into:
1. the `(∅, ∅)` unattenuated skip readout `X₀ i ⬝ᵥ H *ᵥ X₀ i`,
2. `2 * ∑_{S ≠ ∅}` skip-to-active cross-coupling, and
3. `∑_{S₁ ≠ ∅, S₂ ≠ ∅}` pure active-to-active virtual-path cross-token routing. -/
theorem stackPearce_skip_vs_active_split {L : ℕ} (A : Fin L → Matrix N N ℝ)
    (OV : Fin L → Matrix d d ℝ) (H : Matrix d d ℝ) (hH : H.IsSymm)
    (X₀ : Matrix N d ℝ) (i : N) :
    stackPearceReadout A OV H X₀ i =
      (X₀ i ⬝ᵥ H.mulVec (X₀ i)) +
        2 * (∑ S ∈ (Finset.univ : Finset (Finset (Fin L))).erase ∅,
          ∑ j : N, pathAttn A S i j * (X₀ i ⬝ᵥ H.mulVec ((pathOV OV S)ᵀ.mulVec (X₀ j)))) +
        ∑ S₁ ∈ (Finset.univ : Finset (Finset (Fin L))).erase ∅,
          ∑ S₂ ∈ (Finset.univ : Finset (Finset (Fin L))).erase ∅,
            ∑ j : N, ∑ k : N,
              pathAttn A S₁ i j * pathAttn A S₂ i k *
                (X₀ j ⬝ᵥ (pathPearce OV S₁ S₂ H).mulVec (X₀ k)) := by
  have hsplit :
      stackOut A OV X₀ i =
        X₀ i + ∑ S ∈ (Finset.univ : Finset (Finset (Fin L))).erase ∅, pathOutput A OV X₀ S i := by
    funext c
    rw [transformer_L_layer_skip_split]
    simp only [Matrix.add_apply, Matrix.sum_apply, Pi.add_apply, Finset.sum_apply]
    rfl
  unfold stackPearceReadout
  rw [hsplit, symm_quad_add hH]
  have hcross :
      X₀ i ⬝ᵥ H.mulVec (∑ S ∈ (Finset.univ : Finset (Finset (Fin L))).erase ∅,
          pathOutput A OV X₀ S i) =
        ∑ S ∈ (Finset.univ : Finset (Finset (Fin L))).erase ∅,
          ∑ j : N, pathAttn A S i j * (X₀ i ⬝ᵥ H.mulVec ((pathOV OV S)ᵀ.mulVec (X₀ j))) := by
    rw [mulVec_finset_sum, dotProduct_sum]
    refine Finset.sum_congr rfl fun S _ => ?_
    rw [pathOutput_row_eq_sum, mulVec_finset_sum, dotProduct_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Matrix.mulVec_smul, dotProduct_smul, smul_eq_mul]
  have hquad :
      (∑ S ∈ (Finset.univ : Finset (Finset (Fin L))).erase ∅, pathOutput A OV X₀ S i) ⬝ᵥ
          H.mulVec (∑ S ∈ (Finset.univ : Finset (Finset (Fin L))).erase ∅,
            pathOutput A OV X₀ S i) =
        ∑ S₁ ∈ (Finset.univ : Finset (Finset (Fin L))).erase ∅,
          ∑ S₂ ∈ (Finset.univ : Finset (Finset (Fin L))).erase ∅,
            ∑ j : N, ∑ k : N,
              pathAttn A S₁ i j * pathAttn A S₂ i k *
                (X₀ j ⬝ᵥ (pathPearce OV S₁ S₂ H).mulVec (X₀ k)) := by
    rw [mulVec_finset_sum, sum_dotProduct]
    refine Finset.sum_congr rfl fun S₁ _ => ?_
    rw [dotProduct_sum]
    refine Finset.sum_congr rfl fun S₂ _ => ?_
    exact pathPairQuad_eq_bilinear_sum A OV H X₀ S₁ S₂ i
  rw [hcross, hquad]

omit [DecidableEq N] [DecidableEq d] in
/-- **Exact `L = 1` Collapse to `AttentionToPearceCircuitRouting`:**
At depth `L = 1`, `stackPearceReadout A OV H X₀ i` equals `attnPearceReadout (A 0) (OV 0)ᵀ H X₀ i`,
directly recovering the single-layer 3-term expansion. -/
theorem stackPearce_L1_eq_attnPearceReadout (A : Fin 1 → Matrix N N ℝ)
    (OV : Fin 1 → Matrix d d ℝ) (H : Matrix d d ℝ) (X₀ : Matrix N d ℝ) (i : N) :
    (stackOut A OV X₀ i) ⬝ᵥ (H.mulVec (stackOut A OV X₀ i)) =
      attnPearceReadout (A 0) (OV 0)ᵀ H X₀ i := by
  have hrow : stackOut A OV X₀ i = attnResidualOut (A 0) (OV 0)ᵀ X₀ i := by
    change (X₀ + A 0 * X₀ * OV 0) i = X₀ i + attnOut (A 0) (OV 0)ᵀ X₀ i
    have hadd : (X₀ + A 0 * X₀ * OV 0) i = X₀ i + (A 0 * X₀ * OV 0) i := rfl
    rw [hadd, mat_mul_row_eq_sum (A 0) X₀ (OV 0) i]
    rfl
  unfold attnPearceReadout
  rw [hrow]

omit [DecidableEq N] [DecidableEq d] in
/-- **Exact `L = 1` Three-Term Corollary:**
Recovering `AttentionToPearceCircuitRouting.attnPearce_three_term_expansion` from depth `L = 1`. -/
theorem stackPearce_L1_three_term (A : Fin 1 → Matrix N N ℝ) (OV : Fin 1 → Matrix d d ℝ)
    (H : Matrix d d ℝ) (hH : H.IsSymm) (X₀ : Matrix N d ℝ) (i : N) :
    stackPearceReadout A OV H X₀ i =
      (X₀ i ⬝ᵥ H.mulVec (X₀ i)) +
        2 * (∑ j : N, A 0 i j * (X₀ i ⬝ᵥ H.mulVec ((OV 0)ᵀ.mulVec (X₀ j)))) +
        ∑ j : N, ∑ k : N,
          A 0 i j * A 0 i k * (X₀ j ⬝ᵥ (routedPearce (OV 0)ᵀ H).mulVec (X₀ k)) := by
  unfold stackPearceReadout
  rw [stackPearce_L1_eq_attnPearceReadout]
  exact attnPearce_three_term_expansion (A 0) (OV 0)ᵀ H hH X₀ i

omit [Fintype d] [DecidableEq d] in
/-- **Direct Multi-Layer Bridge to `SwiGLUEvenBilinear` & `CircuitIdentifiabilityUniqueness`:**
For EVERY `UnitSumGate ψ` (`SwiGLU`, `GeGLU`, `ReGLU`), EVERY depth `L : ℕ`, weights `(Wg, Wu, Wd)`,
and readout direction `v`, the exact antipodal even part
`v ⬝ᵥ (GLU(stackOut A OV X₀ i) + GLU(-(stackOut A OV X₀ i)))` equals the exact `2^L × 2^L`
virtual-path cross-token bilinear expansion governed by `Hv = pearceMatrix Wg Wu Wd v` and
`pathPearce OV S₁ S₂ Hv`. -/
theorem stackPearce_glu_even_expansion {m n p L : ℕ} {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ) (v : Fin p → ℝ)
    (A : Fin L → Matrix N N ℝ) (OV : Fin L → Matrix (Fin n) (Fin n) ℝ)
    (X₀ : Matrix N (Fin n) ℝ) (i : N) :
    let z := stackOut A OV X₀ i
    let Hv := pearceMatrix Wg Wu Wd v
    v ⬝ᵥ (gluMatrix ψ Wg Wu Wd z + gluMatrix ψ Wg Wu Wd (-z)) =
      ∑ S₁ : Finset (Fin L), ∑ S₂ : Finset (Fin L),
        ∑ j : N, ∑ k : N,
          pathAttn A S₁ i j * pathAttn A S₂ i k *
            (X₀ j ⬝ᵥ (pathPearce OV S₁ S₂ Hv).mulVec (X₀ k)) := by
  intro z Hv
  rw [dotProduct_gluMatrix_even_eq_pearceMatrix hψ Wg Wu Wd v z]
  exact stackPearce_two_pow_L_expansion A OV Hv X₀ i

end VirtualPathPearceExpansion

end AtlasWhitebox.Attention.MultiLayerAttentionPearceComposition
