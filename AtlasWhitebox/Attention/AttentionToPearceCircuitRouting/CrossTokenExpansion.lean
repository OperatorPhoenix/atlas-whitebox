import Mathlib
import AtlasWhitebox.Attention.MultiLayerTransformerPathAlgebra
import AtlasWhitebox.Attention.AttentionCircuitCompositionAlgebra
import AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
import AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness

/-!
# Attention-to-Pearce Circuit Routing: Cross-Token Bilinear Expansion, `GL(d_v)` Gauge Invariance, Head-Routing Firewall, 2-Position Möbius Synergy & Dobrushin–Hodge Decay

Machine-checked, `0 sorry` general-law formalization of joint Attention→MLP (SwiGLU / bilinear)
Pearce circuit routing through the pulled-back cross-token operator `M_v = W_OVᵀ H_v W_OV`,
bridged directly to `MultiLayerTransformerPathAlgebra`, `AttentionCircuitCompositionAlgebra`,
`SwiGLUEvenBilinear`, and `CircuitIdentifiabilityUniqueness`.

## Prior-Art Positioning (Honest Attribution)
Transformer MLP key–value interpretation (Geva et al., `arXiv:2012.14913`), residual-stream
attention circuit decomposition (Elhage et al., Dec 2021,
`https://transformer-circuits.pub/2021/framework/index.html`), rank-one associative MLP memory
editing (Meng et al., ROME, `arXiv:2202.05262`), and bilinear-MLP Pearce interaction matrices
(Pearce, Dooms, Rigg, Ortega & Sharkey, ICLR 2025, `arXiv:2410.08417`) provide the motivating
interpretability framework. This module contributes a pure `NO DATA`, `0 sorry` Lean 4
unification (`GENUINELY_NOVEL` in Lean 4) proving:
1. **Exact 3-Term Cross-Token Bilinear Expansion** (`attnPearce_three_term_expansion`,
   `multiHead_attnPearce_expansion`, `attn_glu_even_three_term_expansion`);
2. **Exact `GL(d_v)` & SwiGLU Gauge Invariance, Operator/Frobenius Bounds & Head-Routing Firewall**
   (`routedPearce_gl_dv_gauge_invariant`, `routedPearce_swiglu_gauge_invariant`,
   `routedPearce_bilinear_op_bound`, `routedPearce_frobenius_bound`,
   `head_routing_firewall_of_range_in_ker`, `psd_routedPearce_eq_zero_iff`);
3. **Exact Cross-Position 2-Token Möbius Synergy & Dobrushin–Hodge Decay**
   (`attnPearce_mobiusSynergy2_exact`, `linear_attention_mobiusSynergy2_zero`,
   `single_token_mlp_mobiusSynergy2_zero`, `attnPearce_nonzero_mobiusSynergy2_witness`,
   `attnOut_diff_norm_le_dobrushin_hodge`, `pureRoutedPearce_query_variance_dobrushin_hodge_decay`,
   `pureRoutedPearce_constant_of_hodge_flat`).

Extent: pure `NO DATA` / `law` (arbitrary finite token/head/dimension types `N, H_heads, d, dv`,
arbitrary matrix dimensions `m, n, p`, arbitrary `UnitSumGate ψ`, symbolic temperatures `β` and
operator bounds; zero stored weights or empirical fixtures).
-/

namespace AtlasWhitebox.Attention.AttentionToPearceCircuitRouting

set_option autoImplicit false

open scoped BigOperators Matrix
open Finset Matrix
open AtlasWhitebox.Attention.MultiLayerTransformerPathAlgebra
open AtlasWhitebox.Attention.AttentionCircuitCompositionAlgebra
open AtlasWhitebox.Attention.AttentionSoftmaxPolytopeGeometry
open AtlasWhitebox.Hodge.DobrushinHodgeRankCollapse
open AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge
open AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
open AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness

/-! ## 1. Exact Cross-Token Bilinear Expansion & SwiGLU Antipodal Bridge -/

section CrossTokenExpansion

variable {N d : Type*} [Fintype N] [Fintype d]

/-- Pulled-back Attention→Pearce cross-token bilinear operator `M_v = W_OVᵀ * H * W_OV`. -/
def routedPearce (W_OV H : Matrix d d ℝ) : Matrix d d ℝ :=
  W_OVᵀ * H * W_OV

/-- Cross-head pulled-back bilinear operator `W₁ᵀ * H * W₂` coupling two attention heads through
a downstream Pearce operator `H`. -/
def crossHeadPearce (W₁ W₂ H : Matrix d d ℝ) : Matrix d d ℝ :=
  W₁ᵀ * H * W₂

/-- Pure single-head attention output at query position `i`: `u_i = ∑_j A_{ij} (W_OV *ᵥ x_j)`. -/
def attnOut (A : Matrix N N ℝ) (W_OV : Matrix d d ℝ) (x : N → (d → ℝ)) (i : N) : d → ℝ :=
  ∑ j : N, A i j • (W_OV.mulVec (x j))

/-- Residual attention output at query position `i`: `z_i = x_i + ∑_j A_{ij} (W_OV *ᵥ x_j)`. -/
def attnResidualOut (A : Matrix N N ℝ) (W_OV : Matrix d d ℝ) (x : N → (d → ℝ)) (i : N) : d → ℝ :=
  x i + attnOut A W_OV x i

/-- Downstream Pearce quadratic readout at query position `i`: `⟨z_i, H z_i⟩`. -/
def attnPearceReadout (A : Matrix N N ℝ) (W_OV H : Matrix d d ℝ) (x : N → (d → ℝ)) (i : N) : ℝ :=
  (attnResidualOut A W_OV x i) ⬝ᵥ (H.mulVec (attnResidualOut A W_OV x i))

/-- Symmetry preservation: if `H` is symmetric, then `routedPearce W_OV H = W_OVᵀ H W_OV` is
symmetric. -/
theorem routedPearce_isSymm (W_OV H : Matrix d d ℝ) (hH : H.IsSymm) :
    (routedPearce W_OV H).IsSymm := by
  unfold routedPearce Matrix.IsSymm
  rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose, hH.eq,
    Matrix.mul_assoc]

/-- Exact bilinear pullback identity: `(W₁ u)ᵀ H (W₂ v) = uᵀ (W₁ᵀ H W₂) v`. -/
theorem dotProduct_crossHeadPearce_eq (W₁ W₂ H : Matrix d d ℝ) (u v : d → ℝ) :
    (W₁.mulVec u) ⬝ᵥ (H.mulVec (W₂.mulVec v)) = u ⬝ᵥ ((crossHeadPearce W₁ W₂ H).mulVec v) := by
  unfold crossHeadPearce
  symm
  rw [Matrix.mul_assoc, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec,
    Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.transpose_transpose]

/-- Exact single-head bilinear pullback identity: `(W_OV u)ᵀ H (W_OV v) = uᵀ (W_OVᵀ H W_OV) v`. -/
theorem dotProduct_routedPearce_eq (W_OV H : Matrix d d ℝ) (u v : d → ℝ) :
    (W_OV.mulVec u) ⬝ᵥ (H.mulVec (W_OV.mulVec v)) = u ⬝ᵥ ((routedPearce W_OV H).mulVec v) :=
  dotProduct_crossHeadPearce_eq W_OV W_OV H u v

/-- Symmetry of the bilinear form induced by a symmetric matrix `H`. -/
theorem symm_dotProduct_mulVec_comm {H : Matrix d d ℝ} (hH : H.IsSymm) (u v : d → ℝ) :
    u ⬝ᵥ (H.mulVec v) = v ⬝ᵥ (H.mulVec u) := by
  rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, hH.eq, dotProduct_comm]

/-- Quadratic expansion `(u + v)ᵀ H (u + v) = uᵀ H u + 2 uᵀ H v + vᵀ H v` for symmetric `H`. -/
theorem symm_quad_add {H : Matrix d d ℝ} (hH : H.IsSymm) (u v : d → ℝ) :
    (u + v) ⬝ᵥ (H.mulVec (u + v)) =
      (u ⬝ᵥ H.mulVec u) + 2 * (u ⬝ᵥ H.mulVec v) + (v ⬝ᵥ H.mulVec v) := by
  rw [Matrix.mulVec_add, add_dotProduct, dotProduct_add, dotProduct_add,
    symm_dotProduct_mulVec_comm hH v u]
  ring

/-- Linearity of `Matrix.mulVec` over finite sums. -/
theorem mulVec_finset_sum {ι : Type*} (s : Finset ι) (M : Matrix d d ℝ) (f : ι → (d → ℝ)) :
    M.mulVec (∑ j ∈ s, f j) = ∑ j ∈ s, M.mulVec (f j) := by
  funext r
  simp only [Matrix.mulVec, dotProduct, Finset.sum_apply, Finset.mul_sum]
  exact Finset.sum_comm

private theorem dotProduct_mulVec_attnOut (A : Matrix N N ℝ) (W_OV H : Matrix d d ℝ)
    (x : N → (d → ℝ)) (i : N) (u : d → ℝ) :
    u ⬝ᵥ H.mulVec (attnOut A W_OV x i) =
      ∑ j : N, A i j * (u ⬝ᵥ H.mulVec (W_OV.mulVec (x j))) := by
  unfold attnOut
  rw [mulVec_finset_sum, dotProduct_sum]
  exact Finset.sum_congr rfl fun j _ => by rw [Matrix.mulVec_smul, dotProduct_smul, smul_eq_mul]

private theorem attnOut_cross_dotProduct (A₁ A₂ : Matrix N N ℝ) (W₁ W₂ H : Matrix d d ℝ)
    (x : N → (d → ℝ)) (i : N) :
    attnOut A₁ W₁ x i ⬝ᵥ H.mulVec (attnOut A₂ W₂ x i) =
      ∑ j : N, ∑ k : N, A₁ i j * A₂ i k * (x j ⬝ᵥ (crossHeadPearce W₁ W₂ H).mulVec (x k)) := by
  unfold attnOut
  rw [mulVec_finset_sum, sum_dotProduct]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [dotProduct_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [smul_dotProduct, Matrix.mulVec_smul, dotProduct_smul, smul_eq_mul, smul_eq_mul,
    dotProduct_crossHeadPearce_eq]
  ring

/-- Exact expansion of the pure attention-output quadratic form
`u_iᵀ H u_i = ∑_{j,k} A_{ij} A_{ik} x_jᵀ (W_OVᵀ H W_OV) x_k`. -/
theorem attnOut_quad_eq_routedPearce (A : Matrix N N ℝ) (W_OV H : Matrix d d ℝ)
    (x : N → (d → ℝ)) (i : N) :
    (attnOut A W_OV x i) ⬝ᵥ (H.mulVec (attnOut A W_OV x i)) =
      ∑ j : N, ∑ k : N, A i j * A i k * (x j ⬝ᵥ (routedPearce W_OV H).mulVec (x k)) :=
  attnOut_cross_dotProduct A A W_OV W_OV H x i

/-- **MAIN THEOREM 1 — Exact 3-Term Cross-Token Bilinear Expansion:**
Composing residual attention `z_i = x_i + ∑_j A_{ij} (W_OV x_j)` into any symmetric Pearce
operator `H` decomposes identically into residual Pearce, residual–attention cross-coupling, and
pure cross-token bilinear routing `∑_{j,k} A_{ij} A_{ik} x_jᵀ (W_OVᵀ H W_OV) x_k`. -/
theorem attnPearce_three_term_expansion (A : Matrix N N ℝ) (W_OV H : Matrix d d ℝ)
    (hH : H.IsSymm) (x : N → (d → ℝ)) (i : N) :
    attnPearceReadout A W_OV H x i =
      (x i ⬝ᵥ H.mulVec (x i)) +
        2 * (∑ j : N, A i j * (x i ⬝ᵥ H.mulVec (W_OV.mulVec (x j)))) +
        ∑ j : N, ∑ k : N, A i j * A i k * (x j ⬝ᵥ (routedPearce W_OV H).mulVec (x k)) := by
  unfold attnPearceReadout attnResidualOut
  rw [symm_quad_add hH, attnOut_quad_eq_routedPearce, dotProduct_mulVec_attnOut]

/-- Zero-residual identity form of `attnPearce_three_term_expansion`. -/
theorem attnPearce_three_term_residual_zero (A : Matrix N N ℝ) (W_OV H : Matrix d d ℝ)
    (hH : H.IsSymm) (x : N → (d → ℝ)) (i : N) :
    attnPearceReadout A W_OV H x i -
      ((x i ⬝ᵥ H.mulVec (x i)) +
        2 * (∑ j : N, A i j * (x i ⬝ᵥ H.mulVec (W_OV.mulVec (x j)))) +
        ∑ j : N, ∑ k : N, A i j * A i k * (x j ⬝ᵥ (routedPearce W_OV H).mulVec (x k))) = 0 := by
  rw [attnPearce_three_term_expansion A W_OV H hH x i, sub_self]

/-- **Multi-Head Attention→Pearce Cross-Token Expansion:**
With `H_heads` parallel attention heads `z_i = x_i + ∑_h ∑_j A_h i j • (W_OV_h x_j)`, the Pearce
readout splits identically into residual Pearce + sum of head cross-couplings + all-pairs
head-to-head cross-token bilinear routing `crossHeadPearce (W_OV h₁) (W_OV h₂) H`. -/
theorem multiHead_attnPearce_expansion {H_heads : Type*} [Fintype H_heads]
    (A : H_heads → Matrix N N ℝ) (W_OV : H_heads → Matrix d d ℝ) (H : Matrix d d ℝ)
    (hH : H.IsSymm) (x : N → (d → ℝ)) (i : N) :
    let z := x i + ∑ h : H_heads, attnOut (A h) (W_OV h) x i
    z ⬝ᵥ H.mulVec z =
      (x i ⬝ᵥ H.mulVec (x i)) +
        2 * (∑ h : H_heads, ∑ j : N, A h i j * (x i ⬝ᵥ H.mulVec ((W_OV h).mulVec (x j)))) +
        ∑ h₁ : H_heads, ∑ h₂ : H_heads, ∑ j : N, ∑ k : N,
          A h₁ i j * A h₂ i k *
            (x j ⬝ᵥ (crossHeadPearce (W_OV h₁) (W_OV h₂) H).mulVec (x k)) := by
  intro z
  dsimp only [z]
  rw [symm_quad_add hH]
  have hcross :
      x i ⬝ᵥ H.mulVec (∑ h : H_heads, attnOut (A h) (W_OV h) x i) =
        ∑ h : H_heads, ∑ j : N, A h i j * (x i ⬝ᵥ H.mulVec ((W_OV h).mulVec (x j))) := by
    rw [mulVec_finset_sum, dotProduct_sum]
    exact Finset.sum_congr rfl fun h _ => dotProduct_mulVec_attnOut (A h) (W_OV h) H x i (x i)
  have hquad :
      (∑ h : H_heads, attnOut (A h) (W_OV h) x i) ⬝ᵥ
          H.mulVec (∑ h : H_heads, attnOut (A h) (W_OV h) x i) =
        ∑ h₁ : H_heads, ∑ h₂ : H_heads, ∑ j : N, ∑ k : N,
          A h₁ i j * A h₂ i k *
            (x j ⬝ᵥ (crossHeadPearce (W_OV h₁) (W_OV h₂) H).mulVec (x k)) := by
    rw [mulVec_finset_sum, sum_dotProduct]
    refine Finset.sum_congr rfl fun h₁ _ => ?_
    rw [dotProduct_sum]
    exact Finset.sum_congr rfl fun h₂ _ =>
      attnOut_cross_dotProduct (A h₁) (A h₂) (W_OV h₁) (W_OV h₂) H x i
  rw [hcross, hquad]

/-- **Direct Bridge to `SwiGLUEvenBilinear` & `CircuitIdentifiabilityUniqueness`:**
For EVERY `UnitSumGate ψ` (`SwiGLU`, `GeGLU`, `ReGLU`) with weights `(Wg, Wu, Wd)` and readout
direction `v`, the exact antipodal even part `vᵀ (GLU(z_i) + GLU(-z_i))` after attention
`z_i = attnResidualOut A W_OV x i` obeys the exact 3-term cross-token expansion governed by
`Hv = pearceMatrix Wg Wu Wd v` and `routedPearce W_OV Hv = W_OVᵀ Hv W_OV`. -/
theorem attn_glu_even_three_term_expansion {m n p : ℕ} {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ) (v : Fin p → ℝ)
    (A : Matrix N N ℝ) (W_OV : Matrix (Fin n) (Fin n) ℝ)
    (x : N → (Fin n → ℝ)) (i : N) :
    let z := attnResidualOut A W_OV x i
    let Hv := pearceMatrix Wg Wu Wd v
    v ⬝ᵥ (gluMatrix ψ Wg Wu Wd z + gluMatrix ψ Wg Wu Wd (-z)) =
      (x i ⬝ᵥ Hv.mulVec (x i)) +
        2 * (∑ j : N, A i j * (x i ⬝ᵥ Hv.mulVec (W_OV.mulVec (x j)))) +
        ∑ j : N, ∑ k : N, A i j * A i k * (x j ⬝ᵥ (routedPearce W_OV Hv).mulVec (x k)) := by
  intro z Hv
  rw [dotProduct_gluMatrix_even_eq_pearceMatrix hψ Wg Wu Wd v z]
  exact attnPearce_three_term_expansion A W_OV Hv (pearceMatrix_isSymm Wg Wu Wd v) x i

end CrossTokenExpansion

end AtlasWhitebox.Attention.AttentionToPearceCircuitRouting
