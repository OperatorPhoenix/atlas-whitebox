import AtlasWhitebox.Attention.MultiLayerAttentionPearceComposition.VirtualPathPearceExpansion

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

/-! ## 2. Per-Layer `GL(d_v)` & SwiGLU Gauge Invariance, Norm Bounds & Multi-Layer Firewall -/

section GaugeBoundsFirewall

variable {d : Type*} [Fintype d] [DecidableEq d]

/-- **Per-Layer `GL(d_v)` Gauge Invariance Across All `4^L` Virtual-Path Pearce Operators:**
Replacing `(W_V ℓ, W_O ℓ) ↦ (W_V ℓ * G ℓ, Ginv ℓ * W_O ℓ)` with `∀ ℓ, G ℓ * Ginv ℓ = 1` leaves
EVERY virtual-path Pearce operator `pathPearce OV S₁ S₂ H` identically invariant. -/
theorem pathPearce_gl_dv_gauge_invariant {dv : Type*} [Fintype dv] [DecidableEq dv] {L : ℕ}
    (W_V : Fin L → Matrix d dv ℝ) (W_O : Fin L → Matrix dv d ℝ)
    (G Ginv : Fin L → Matrix dv dv ℝ) (hG : ∀ ℓ, G ℓ * Ginv ℓ = 1)
    (S₁ S₂ : Finset (Fin L)) (H : Matrix d d ℝ) :
    pathPearce (fun ℓ => ovCircuit (W_V ℓ * G ℓ) (Ginv ℓ * W_O ℓ)) S₁ S₂ H =
      pathPearce (fun ℓ => ovCircuit (W_V ℓ) (W_O ℓ)) S₁ S₂ H := by
  unfold pathPearce
  rw [pathOV_gl_dv_gauge_invariant W_V W_O G Ginv hG S₁,
    pathOV_gl_dv_gauge_invariant W_V W_O G Ginv hG S₂]

omit [DecidableEq d] in
/-- **Full Stack Per-Layer `GL(d_v)` Gauge Invariance of `stackPearceReadout`:**
Independent per-layer `GL(d_v)` transformations across all `L` layers leave the entire depth-`L`
Pearce readout identically unchanged. -/
theorem stackPearce_gl_dv_gauge_invariant {N dv : Type*} [Fintype N] [DecidableEq N]
    [Fintype dv] [DecidableEq dv] {L : ℕ}
    (A : Fin L → Matrix N N ℝ)
    (W_V : Fin L → Matrix d dv ℝ) (W_O : Fin L → Matrix dv d ℝ)
    (G Ginv : Fin L → Matrix dv dv ℝ) (hG : ∀ ℓ, G ℓ * Ginv ℓ = 1)
    (H : Matrix d d ℝ) (X₀ : Matrix N d ℝ) (i : N) :
    stackPearceReadout A (fun ℓ => ovCircuit (W_V ℓ * G ℓ) (Ginv ℓ * W_O ℓ)) H X₀ i =
      stackPearceReadout A (fun ℓ => ovCircuit (W_V ℓ) (W_O ℓ)) H X₀ i := by
  unfold stackPearceReadout
  rw [stackOut_gl_dv_gauge_invariant A W_V W_O G Ginv hG X₀]

omit [Fintype d] [DecidableEq d] in
/-- **Multi-Layer SwiGLU Hidden-Neuron Gauge Invariance:**
Per-neuron rescaling `(Wu_j, Wd_{·j}) ↦ (α_j Wu_j, α_j⁻¹ Wd_{·j})` (`α_j ≠ 0`) leaves
`pearceMatrix`, EVERY virtual-path operator `pathPearce OV S₁ S₂ H_v`, and the full depth-`L`
readout `stackPearceReadout` identically invariant. -/
theorem stackPearce_swiglu_gauge_invariant {N : Type*} [Fintype N] [DecidableEq N] {m n p L : ℕ}
    (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ)
    (α : Fin m → ℝ) (hα : ∀ j : Fin m, α j ≠ 0) (v : Fin p → ℝ)
    (A : Fin L → Matrix N N ℝ) (OV : Fin L → Matrix (Fin n) (Fin n) ℝ)
    (X₀ : Matrix N (Fin n) ℝ) (S₁ S₂ : Finset (Fin L)) (i : N) :
    let Wu' : Matrix (Fin m) (Fin n) ℝ := Matrix.of fun j c => α j * Wu j c
    let Wd' : Matrix (Fin p) (Fin m) ℝ := Matrix.of fun r j => (α j)⁻¹ * Wd r j
    pearceMatrix Wg Wu' Wd' v = pearceMatrix Wg Wu Wd v ∧
      pathPearce OV S₁ S₂ (pearceMatrix Wg Wu' Wd' v) =
        pathPearce OV S₁ S₂ (pearceMatrix Wg Wu Wd v) ∧
      stackPearceReadout A OV (pearceMatrix Wg Wu' Wd' v) X₀ i =
        stackPearceReadout A OV (pearceMatrix Wg Wu Wd v) X₀ i := by
  intro Wu' Wd'
  have hP : pearceMatrix Wg Wu' Wd' v = pearceMatrix Wg Wu Wd v :=
    (routedPearce_swiglu_gauge_invariant Wg Wu Wd α hα v
      (1 : Matrix (Fin 1) (Fin 1) ℝ) (1 : Matrix (Fin n) (Fin n) ℝ)
      (fun _ => 0) 0).1
  rw [hP]
  exact ⟨rfl, rfl, rfl⟩

omit [Fintype d] [DecidableEq d] in
/-- Submultiplicativity of the Frobenius norm `‖A * B‖_F ≤ ‖A‖_F * ‖B‖_F`. -/
theorem frobNorm_mul_le {r k c : Type*} [Fintype r] [Fintype k] [Fintype c]
    (A : Matrix r k ℝ) (B : Matrix k c ℝ) :
    frobNorm (A * B) ≤ frobNorm A * frobNorm B := by
  unfold frobNorm
  rw [← Real.sqrt_mul (frobNormSq_nonneg A)]
  exact Real.sqrt_le_sqrt (frobNormSq_mul_le A B)

omit [Fintype d] [DecidableEq d] in
/-- Transpose invariance of the Frobenius norm `‖Mᵀ‖_F = ‖M‖_F`. -/
theorem frobNorm_transpose {r c : Type*} [Fintype r] [Fintype c] (M : Matrix r c ℝ) :
    frobNorm Mᵀ = frobNorm M := by
  unfold frobNorm
  rw [frobNormSq_transpose]

/-- Left-multiplication Frobenius bound along any active path `S` (including `S = ∅`, with no
`√d` penalty!): `‖pathOV OV S * M‖_F ≤ (∏_{ℓ ∈ S} ‖OV ℓ‖_F) * ‖M‖_F`. -/
theorem frobNorm_pathOV_mul_le :
    ∀ {L : ℕ} (OV : Fin L → Matrix d d ℝ) (S : Finset (Fin L)) (M : Matrix d d ℝ),
      frobNorm (pathOV OV S * M) ≤ (∏ ℓ ∈ S, frobNorm (OV ℓ)) * frobNorm M
  | 0, OV, S, M => by
    have hS : S = ∅ := Finset.eq_empty_of_isEmpty S
    subst hS
    simp [pathOV]
  | L + 1, OV, S, M => by
    unfold pathOV
    split_ifs with hmem
    · rw [prod_fin_succ_of_mem (fun ℓ => frobNorm (OV ℓ)) hmem, Matrix.mul_assoc]
      have ih := frobNorm_pathOV_mul_le (fun i : Fin L => OV i.castSucc) (restrictInit S)
        (OV (Fin.last L) * M)
      have hmul := frobNorm_mul_le (OV (Fin.last L)) M
      have hprod_nn : 0 ≤ ∏ i ∈ restrictInit S, frobNorm (OV i.castSucc) :=
        Finset.prod_nonneg fun _ _ => Real.sqrt_nonneg _
      calc frobNorm (pathOV (fun i : Fin L => OV i.castSucc) (restrictInit S) *
              (OV (Fin.last L) * M))
          ≤ (∏ i ∈ restrictInit S, frobNorm (OV i.castSucc)) * frobNorm (OV (Fin.last L) * M) := ih
        _ ≤ (∏ i ∈ restrictInit S, frobNorm (OV i.castSucc)) *
              (frobNorm (OV (Fin.last L)) * frobNorm M) :=
            mul_le_mul_of_nonneg_left hmul hprod_nn
        _ = frobNorm (OV (Fin.last L)) * (∏ i ∈ restrictInit S, frobNorm (OV i.castSucc)) *
              frobNorm M := by ring
    · rw [prod_fin_succ_of_notMem (fun ℓ => frobNorm (OV ℓ)) hmem]
      exact frobNorm_pathOV_mul_le (fun i : Fin L => OV i.castSucc) (restrictInit S) M

/-- **Universal Frobenius Bound for Every Virtual-Path Pearce Operator (`4^L` Pairs):**
For ALL active layer subsets `S₁, S₂ : Finset (Fin L)` (including `S₁ = ∅` or `S₂ = ∅`),
`‖pathPearce OV S₁ S₂ H‖_F ≤ (∏_{ℓ ∈ S₁} ‖OV ℓ‖_F) * (∏_{ℓ ∈ S₂} ‖OV ℓ‖_F) * ‖H‖_F`. -/
theorem pathPearce_frobenius_bound {L : ℕ} (OV : Fin L → Matrix d d ℝ)
    (S₁ S₂ : Finset (Fin L)) (H : Matrix d d ℝ) :
    frobNorm (pathPearce OV S₁ S₂ H) ≤
      (∏ ℓ ∈ S₁, frobNorm (OV ℓ)) * (∏ ℓ ∈ S₂, frobNorm (OV ℓ)) * frobNorm H := by
  rw [pathPearce_eq_mul]
  have htr :
      frobNorm (pathOV OV S₁ * H * (pathOV OV S₂)ᵀ) =
        frobNorm (pathOV OV S₂ * (pathOV OV S₁ * H)ᵀ) := by
    rw [← frobNorm_transpose (pathOV OV S₁ * H * (pathOV OV S₂)ᵀ), Matrix.transpose_mul,
      Matrix.transpose_transpose]
  rw [htr]
  have h2 := frobNorm_pathOV_mul_le OV S₂ (pathOV OV S₁ * H)ᵀ
  rw [frobNorm_transpose] at h2
  have h1 := frobNorm_pathOV_mul_le OV S₁ H
  have hprod2_nn : 0 ≤ ∏ ℓ ∈ S₂, frobNorm (OV ℓ) :=
    Finset.prod_nonneg fun _ _ => Real.sqrt_nonneg _
  calc frobNorm (pathOV OV S₂ * (pathOV OV S₁ * H)ᵀ)
      ≤ (∏ ℓ ∈ S₂, frobNorm (OV ℓ)) * frobNorm (pathOV OV S₁ * H) := h2
    _ ≤ (∏ ℓ ∈ S₂, frobNorm (OV ℓ)) * ((∏ ℓ ∈ S₁, frobNorm (OV ℓ)) * frobNorm H) :=
        mul_le_mul_of_nonneg_left h1 hprod2_nn
    _ = (∏ ℓ ∈ S₁, frobNorm (OV ℓ)) * (∏ ℓ ∈ S₂, frobNorm (OV ℓ)) * frobNorm H := by ring

/-- Operator-norm composition along any virtual path `S : Finset (Fin L)` for `(pathOV OV S)ᵀ`. -/
theorem pathOV_transpose_op_bound :
    ∀ {L : ℕ} (OV : Fin L → Matrix d d ℝ) {L_OV : Fin L → ℝ}
      (_hLOV_nn : ∀ ℓ, 0 ≤ L_OV ℓ)
      (_hOV : ∀ (ℓ : Fin L) (u : d → ℝ),
        ‖WithLp.toLp 2 ((OV ℓ)ᵀ.mulVec u)‖ ≤ L_OV ℓ * ‖WithLp.toLp 2 u‖)
      (S : Finset (Fin L)) (u : d → ℝ),
      ‖WithLp.toLp 2 ((pathOV OV S)ᵀ.mulVec u)‖ ≤ (∏ ℓ ∈ S, L_OV ℓ) * ‖WithLp.toLp 2 u‖
  | 0, OV, L_OV, _, _, S, u => by
    have hS : S = ∅ := Finset.eq_empty_of_isEmpty S
    subst hS
    simp [pathOV]
  | L + 1, OV, L_OV, hLOV_nn, hOV, S, u => by
    unfold pathOV
    split_ifs with hmem
    · rw [prod_fin_succ_of_mem L_OV hmem, Matrix.transpose_mul, ← Matrix.mulVec_mulVec]
      have ih := pathOV_transpose_op_bound (fun i : Fin L => OV i.castSucc)
        (fun i => hLOV_nn i.castSucc) (fun i v => hOV i.castSucc v) (restrictInit S) u
      have hlast := hOV (Fin.last L) ((pathOV (fun i : Fin L => OV i.castSucc) (restrictInit S))ᵀ.mulVec u)
      calc ‖WithLp.toLp 2 ((OV (Fin.last L))ᵀ.mulVec
              ((pathOV (fun i : Fin L => OV i.castSucc) (restrictInit S))ᵀ.mulVec u))‖
          ≤ L_OV (Fin.last L) *
              ‖WithLp.toLp 2 ((pathOV (fun i : Fin L => OV i.castSucc) (restrictInit S))ᵀ.mulVec u)‖ := hlast
        _ ≤ L_OV (Fin.last L) * ((∏ i ∈ restrictInit S, L_OV i.castSucc) * ‖WithLp.toLp 2 u‖) :=
            mul_le_mul_of_nonneg_left ih (hLOV_nn (Fin.last L))
        _ = L_OV (Fin.last L) * (∏ i ∈ restrictInit S, L_OV i.castSucc) * ‖WithLp.toLp 2 u‖ := by ring
    · rw [prod_fin_succ_of_notMem L_OV hmem]
      exact pathOV_transpose_op_bound (fun i : Fin L => OV i.castSucc)
        (fun i => hLOV_nn i.castSucc) (fun i v => hOV i.castSucc v) (restrictInit S) u

/-- **Exact Bilinear Operator-Norm Bound for Every Virtual-Path Pearce Operator:**
`|uᵀ (pathPearce OV S₁ S₂ H) v| ≤ (∏_{S₁} L_OV) * (∏_{S₂} L_OV) * L_H * ‖u‖₂ * ‖v‖₂`. -/
theorem pathPearce_bilinear_op_bound {L : ℕ} (OV : Fin L → Matrix d d ℝ) (H : Matrix d d ℝ)
    {L_OV : Fin L → ℝ} {L_H : ℝ}
    (hLOV_nn : ∀ ℓ, 0 ≤ L_OV ℓ) (hLH_nn : 0 ≤ L_H)
    (hOV : ∀ (ℓ : Fin L) (u : d → ℝ),
      ‖WithLp.toLp 2 ((OV ℓ)ᵀ.mulVec u)‖ ≤ L_OV ℓ * ‖WithLp.toLp 2 u‖)
    (hH_op : ∀ u : d → ℝ, ‖WithLp.toLp 2 (H.mulVec u)‖ ≤ L_H * ‖WithLp.toLp 2 u‖)
    (S₁ S₂ : Finset (Fin L)) (u v : d → ℝ) :
    |u ⬝ᵥ (pathPearce OV S₁ S₂ H).mulVec v| ≤
      (∏ ℓ ∈ S₁, L_OV ℓ) * (∏ ℓ ∈ S₂, L_OV ℓ) * L_H *
        ‖WithLp.toLp 2 u‖ * ‖WithLp.toLp 2 v‖ := by
  unfold pathPearce
  rw [← dotProduct_crossHeadPearce_eq]
  have hinner :
      ((pathOV OV S₁)ᵀ.mulVec u) ⬝ᵥ (H.mulVec ((pathOV OV S₂)ᵀ.mulVec v)) =
        inner ℝ (WithLp.toLp 2 ((pathOV OV S₁)ᵀ.mulVec u))
          (WithLp.toLp 2 (H.mulVec ((pathOV OV S₂)ᵀ.mulVec v))) := by
    rw [EuclideanSpace.inner_eq_star_dotProduct, dotProduct_comm]
    simp [star_trivial]
  rw [hinner]
  have hcs := abs_real_inner_le_norm (WithLp.toLp 2 ((pathOV OV S₁)ᵀ.mulVec u))
    (WithLp.toLp 2 (H.mulVec ((pathOV OV S₂)ᵀ.mulVec v)))
  have h1 := pathOV_transpose_op_bound OV hLOV_nn hOV S₁ u
  have h2 := le_trans (hH_op ((pathOV OV S₂)ᵀ.mulVec v))
    (mul_le_mul_of_nonneg_left (pathOV_transpose_op_bound OV hLOV_nn hOV S₂ v) hLH_nn)
  have hprod :
      ‖WithLp.toLp 2 ((pathOV OV S₁)ᵀ.mulVec u)‖ *
          ‖WithLp.toLp 2 (H.mulVec ((pathOV OV S₂)ᵀ.mulVec v))‖ ≤
        ((∏ ℓ ∈ S₁, L_OV ℓ) * ‖WithLp.toLp 2 u‖) *
          (L_H * ((∏ ℓ ∈ S₂, L_OV ℓ) * ‖WithLp.toLp 2 v‖)) :=
    mul_le_mul h1 h2 (norm_nonneg _) (le_trans (norm_nonneg _) h1)
  have halg :
      ((∏ ℓ ∈ S₁, L_OV ℓ) * ‖WithLp.toLp 2 u‖) *
          (L_H * ((∏ ℓ ∈ S₂, L_OV ℓ) * ‖WithLp.toLp 2 v‖)) =
        (∏ ℓ ∈ S₁, L_OV ℓ) * (∏ ℓ ∈ S₂, L_OV ℓ) * L_H *
          ‖WithLp.toLp 2 u‖ * ‖WithLp.toLp 2 v‖ := by ring
  exact le_trans hcs (halg ▸ hprod)

/-- **Terminating-Layer Right-Factorization of `pathOV`:**
If `ℓ_max` is the last (highest-index) active layer of `S`, then `pathOV OV S` right-factors
through `OV ℓ_max`: `∃ Q, pathOV OV S = Q * OV ℓ_max`. -/
theorem pathOV_factor_last_active :
    ∀ {L : ℕ} (OV : Fin L → Matrix d d ℝ) (S : Finset (Fin L)) (ℓ_max : Fin L),
      ℓ_max ∈ S → (∀ ℓ ∈ S, ℓ ≤ ℓ_max) → ∃ Q : Matrix d d ℝ, pathOV OV S = Q * OV ℓ_max
  | 0, _, _, ℓ_max, _, _ => Fin.elim0 ℓ_max
  | L + 1, OV, S, ℓ_max, hmem, hmax => by
    refine Fin.lastCases ?_ (fun i => ?_) ℓ_max hmem hmax
    · intro hlast _
      refine ⟨pathOV (fun k : Fin L => OV k.castSucc) (restrictInit S), ?_⟩
      simp [pathOV, hlast]
    · intro hi_mem hi_max
      have hlast_not : Fin.last L ∉ S := by
        intro hlast_in
        have hle := hi_max (Fin.last L) hlast_in
        exact not_lt_of_ge hle (Fin.castSucc_lt_last i)
      have hi_restr : i ∈ restrictInit S := by
        simpa [restrictInit] using hi_mem
      have hi_restr_max : ∀ j ∈ restrictInit S, j ≤ i := by
        intro j hj
        have hjS : j.castSucc ∈ S := by simpa [restrictInit] using hj
        exact Fin.castSucc_le_castSucc_iff.mp (hi_max j.castSucc hjS)
      obtain ⟨Q, hQ⟩ := pathOV_factor_last_active (fun k : Fin L => OV k.castSucc)
        (restrictInit S) i hi_restr hi_restr_max
      refine ⟨Q, ?_⟩
      simp [pathOV, hlast_not, hQ]

/-- **MAIN THEOREM 2 — Multi-Layer Head-Routing Firewall (Terminating-Layer Annihilation):**
For any symmetric Pearce matrix `H`, if layer `ℓ_max` writes purely into `ker(H)` (`H * (OV ℓ_max)ᵀ = 0`),
then EVERY virtual-path pair `(S₁, S₂)` where EITHER `S₁` or `S₂` terminates at `ℓ_max` has:
1. identically vanishing pulled-back bilinear operator `pathPearce OV S₁ S₂ H = 0`, and
2. identically vanishing cross-token quadratic contribution `pathPairQuad A OV H X₀ S₁ S₂ i = 0`
for every attention stack `A`, token sequence `X₀`, and query position `i`! -/
theorem multilayer_head_routing_firewall_terminating {N : Type*} [Fintype N] [DecidableEq N]
    {L : ℕ} (OV : Fin L → Matrix d d ℝ) (H : Matrix d d ℝ) (hH : H.IsSymm)
    (ℓ_max : Fin L) (hker : H * (OV ℓ_max)ᵀ = 0)
    (S₁ S₂ : Finset (Fin L))
    (hterm : (ℓ_max ∈ S₁ ∧ ∀ ℓ ∈ S₁, ℓ ≤ ℓ_max) ∨ (ℓ_max ∈ S₂ ∧ ∀ ℓ ∈ S₂, ℓ ≤ ℓ_max)) :
    pathPearce OV S₁ S₂ H = 0 ∧
      ∀ (A : Fin L → Matrix N N ℝ) (X₀ : Matrix N d ℝ) (i : N),
        pathPairQuad A OV H X₀ S₁ S₂ i = 0 := by
  have hleft_ker : OV ℓ_max * H = 0 := by
    have htr := congrArg Matrix.transpose hker
    rw [Matrix.transpose_mul, Matrix.transpose_transpose, hH.eq, Matrix.transpose_zero] at htr
    exact htr
  have hM : pathPearce OV S₁ S₂ H = 0 := by
    rw [pathPearce_eq_mul]
    rcases hterm with ⟨hmem₁, hmax₁⟩ | ⟨hmem₂, hmax₂⟩
    · obtain ⟨Q, hQ⟩ := pathOV_factor_last_active OV S₁ ℓ_max hmem₁ hmax₁
      rw [hQ, Matrix.mul_assoc Q (OV ℓ_max) H, hleft_ker, Matrix.mul_zero, Matrix.zero_mul]
    · obtain ⟨Q, hQ⟩ := pathOV_factor_last_active OV S₂ ℓ_max hmem₂ hmax₂
      rw [hQ, Matrix.transpose_mul, Matrix.mul_assoc (pathOV OV S₁) H ((OV ℓ_max)ᵀ * Qᵀ),
        ← Matrix.mul_assoc H (OV ℓ_max)ᵀ Qᵀ, hker, Matrix.zero_mul, Matrix.mul_zero]
  refine ⟨hM, fun A X₀ i => ?_⟩
  rw [pathPairQuad_eq_bilinear_sum, hM]
  simp

/-- **All-Layer Multi-Layer Head-Routing Firewall (Complete Depth-`L` Readout Invariance):**
If EVERY layer `ℓ : Fin L` satisfies `H * (OV ℓ)ᵀ = 0` (`range((OV ℓ)ᵀ) ⊆ ker(H)`) for symmetric `H`,
then:
1. EVERY non-skip virtual-path pair `(S₁, S₂) ≠ (∅, ∅)` has `pathPearce OV S₁ S₂ H = 0`, and
2. for EVERY attention pattern sequence `A`, EVERY input `X₀`, and EVERY query `i`, the entire
   depth-`L` Pearce readout collapses identically to the skip term:
   `stackPearceReadout A OV H X₀ i = X₀ i ⬝ᵥ H *ᵥ X₀ i`! -/
theorem multilayer_all_layer_firewall_invariance {N : Type*} [Fintype N] [DecidableEq N]
    {L : ℕ} (OV : Fin L → Matrix d d ℝ) (H : Matrix d d ℝ) (hH : H.IsSymm)
    (hker_all : ∀ ℓ : Fin L, H * (OV ℓ)ᵀ = 0) :
    (∀ S₁ S₂ : Finset (Fin L), (S₁ ≠ ∅ ∨ S₂ ≠ ∅) → pathPearce OV S₁ S₂ H = 0) ∧
      (∀ (A : Fin L → Matrix N N ℝ) (X₀ : Matrix N d ℝ) (i : N),
        stackPearceReadout A OV H X₀ i = X₀ i ⬝ᵥ H.mulVec (X₀ i)) := by
  have hall_zero :
      ∀ S₁ S₂ : Finset (Fin L), (S₁ ≠ ∅ ∨ S₂ ≠ ∅) → pathPearce OV S₁ S₂ H = 0 := by
    intro S₁ S₂ hne
    rcases hne with hne₁ | hne₂
    · have hne₁' : S₁.Nonempty := Finset.nonempty_iff_ne_empty.mpr hne₁
      let ℓ_max := S₁.max' hne₁'
      exact (multilayer_head_routing_firewall_terminating (N := N) OV H hH ℓ_max (hker_all ℓ_max)
        S₁ S₂ (Or.inl ⟨Finset.max'_mem S₁ hne₁', fun ℓ hℓ => Finset.le_max' S₁ ℓ hℓ⟩)).1
    · have hne₂' : S₂.Nonempty := Finset.nonempty_iff_ne_empty.mpr hne₂
      let ℓ_max := S₂.max' hne₂'
      exact (multilayer_head_routing_firewall_terminating (N := N) OV H hH ℓ_max (hker_all ℓ_max)
        S₁ S₂ (Or.inr ⟨Finset.max'_mem S₂ hne₂', fun ℓ hℓ => Finset.le_max' S₂ ℓ hℓ⟩)).1
  refine ⟨hall_zero, fun A X₀ i => ?_⟩
  rw [stackPearce_two_pow_L_expansion, Finset.sum_eq_single (∅ : Finset (Fin L))]
  · rw [Finset.sum_eq_single (∅ : Finset (Fin L))]
    · rw [pathPearce_empty_empty, pathAttn_empty]
      simp [Matrix.one_apply]
    · intro S₂ _ hS₂; simp [hall_zero ∅ S₂ (Or.inr hS₂)]
    · intro h; exact (h (Finset.mem_univ ∅)).elim
  · intro S₁ _ hS₁
    exact Finset.sum_eq_zero fun S₂ _ => by simp [hall_zero S₁ S₂ (Or.inl hS₁)]
  · intro h; exact (h (Finset.mem_univ ∅)).elim

/-- **Sharp PSD Converse for Any Virtual Path `S`:**
For symmetric positive-semidefinite `H`, the diagonal pulled-back operator `pathPearce OV S S H`
vanishes **if and only if** `H * (pathOV OV S)ᵀ = 0` (`range((pathOV OV S)ᵀ) ⊆ ker(H)`). -/
theorem psd_pathPearce_diag_eq_zero_iff {L : ℕ} (OV : Fin L → Matrix d d ℝ)
    (S : Finset (Fin L)) (H : Matrix d d ℝ) (hH : H.IsSymm)
    (hpsd : ∀ u : d → ℝ, 0 ≤ u ⬝ᵥ H.mulVec u) :
    pathPearce OV S S H = 0 ↔ H * (pathOV OV S)ᵀ = 0 :=
  psd_routedPearce_eq_zero_iff (pathOV OV S)ᵀ H hH hpsd

end GaugeBoundsFirewall

end AtlasWhitebox.Attention.MultiLayerAttentionPearceComposition
