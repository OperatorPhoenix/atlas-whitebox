import Mathlib
import SequenceOptim.Attention.RoPEGaugeCommutant
import AtlasWhitebox.Attention.AttentionIntrinsicGauge
import AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
import AtlasWhitebox.Superposition.TopKRouterPolytope
import AtlasWhitebox.SwiGLU.FullBlockGaugeDescent.SymmetryLadder

/-!
# Unified Modern Transformer Block Gauge Invariance & RoPE DoF Collapse

Bundles a complete Pre-RMSNorm Multi-Head RoPE-Attention + SwiGLU / Top-`k` MoE Transformer block
(`ModernTransformerBlock`) together with its composite gauge group `FullBlockGauge`:
`(Q ∈ O(d), ((ℂˣ)^m)^h RoPE commutant, (GL(d_v))^h OV gauge, S_h head permutation,
  ((ℝˣ)^{d_ff} ⋊ S_{d_ff})^E SwiGLU gauge, (α > 0, shift c, S_E) MoE router gauge)`,
and proves exact residual-stream equivariance and end-to-end wrapped functional invariance.
-/

namespace AtlasWhitebox.SwiGLU.FullBlockGaugeDescent

open scoped BigOperators Matrix
open Finset
open SequenceOptim.Attention.RoPEGaugeCommutant
open AtlasWhitebox.Attention.AttentionIntrinsicGauge
open AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
open AtlasWhitebox.Superposition.TopKRouterPolytope

section FullTransformerBlock

/-! ### 2A. Multi-Head RoPE Commutant & Exact `4m² → 2m` DoF Collapse -/

theorem blockConformal_transpose {m : ℕ} (z : Fin m → ℂ) :
    (blockConformal z)ᵀ = blockConformal (fun a => star (z a)) := by
  ext ⟨a, r⟩ ⟨b, c⟩
  by_cases hab : a = b
  · subst hab; fin_cases r <;> fin_cases c <;> simp [blockConformal, conformal2]
  · simp [blockConformal, hab, Ne.symm hab]

theorem ropeMatrix_eq_blockConformal {m : ℕ} (θ : Fin m → ℝ) :
    ropeMatrix θ = blockConformal (fun a => ⟨Real.cos (θ a), Real.sin (θ a)⟩) := by
  ext ⟨a, r⟩ ⟨b, c⟩
  by_cases hab : a = b
  · subst hab; fin_cases r <;> fin_cases c <;> simp [ropeMatrix, rot2, blockConformal, conformal2]
  · simp [ropeMatrix, blockConformal, hab]

/-- Every block-conformal matrix commutes with EVERY rotary matrix `ropeMatrix θ` (at every
position and for arbitrary frequencies `θ`). -/
theorem blockConformal_comm_ropeMatrix {m : ℕ} (z : Fin m → ℂ) (θ : Fin m → ℝ) :
    blockConformal z * ropeMatrix θ = ropeMatrix θ * blockConformal z := by
  rw [ropeMatrix_eq_blockConformal, ← blockConformal_mul, ← blockConformal_mul, mul_comm]

/-- **Exact RoPE `QK` Commutant Invariance (`(ℂˣ)^m`):**
for ANY frequency vector `ω`, ANY complex-unit vector `u : Fin m → ℂˣ`, and ANY integer token
positions `p, k : ℤ`, replacing `(q, k)` by `(G q, (G⁻¹)ᵀ k)` with `G = blockConformal u` leaves
the RoPE query-key inner product `⟨R(p) q, R(k) x⟩` identically unchanged. -/
theorem rope_qk_blockConformal_invariant {m : ℕ} (ω : Fin m → ℝ) (u : Fin m → ℂˣ)
    (p k : ℤ) (q x : Fin m × Fin 2 → ℝ) :
    let R : ℤ → Matrix (Fin m × Fin 2) (Fin m × Fin 2) ℝ :=
      fun t => ropeMatrix (fun a => (t : ℝ) * ω a)
    let G := blockConformal (fun a => (u a : ℂ))
    let Ginv := blockConformal (fun a => ((u a)⁻¹ : ℂ))
    dotProduct (R p *ᵥ (G *ᵥ q)) (R k *ᵥ (Ginvᵀ *ᵥ x)) =
      dotProduct (R p *ᵥ q) (R k *ᵥ x) := by
  intro R G Ginv
  have hGp : R p * G = G * R p := (blockConformal_comm_ropeMatrix _ _).symm
  have hGk : R k * Ginvᵀ = Ginvᵀ * R k := by
    dsimp only [R, Ginv]; rw [blockConformal_transpose]
    exact (blockConformal_comm_ropeMatrix _ _).symm
  have hGGinv : Ginv * G = 1 := by
    dsimp only [G, Ginv]; rw [← blockConformal_mul]
    convert blockConformal_one (m := m); funext a; simp
  rw [Matrix.mulVec_mulVec, hGp, Matrix.mulVec_mulVec, hGk,
    ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec,
    ← Matrix.vecMul_transpose, Matrix.dotProduct_mulVec, Matrix.vecMul_vecMul,
    ← Matrix.dotProduct_mulVec, ← Matrix.transpose_mul, hGGinv,
    Matrix.transpose_one, Matrix.one_mulVec]

/-- **Multi-Head RoPE DoF Collapse (`h * 4m² → h * 2m`):**
directly composes `RoPEGaugeCommutant.matrix_finrank_eq` and `ropeCommutant_finrank` across all
`h` attention heads. -/
theorem multiHead_ropeCommutant_finrank_collapse (h m : ℕ) (ω : Fin h → Fin m → ℝ)
    (hsin : ∀ a p, Real.sin (ω a p) ≠ 0)
    (hcos : ∀ a p q, p ≠ q → Real.cos (ω a p) ≠ Real.cos (ω a q)) :
    Module.finrank ℝ (Fin h → Matrix (Fin m × Fin 2) (Fin m × Fin 2) ℝ) = h * (4 * m ^ 2) ∧
      Module.finrank ℝ (∀ a : Fin h, ropeCommutant (ω a)) = h * (2 * m) := by
  constructor <;> rw [Module.finrank_pi_fintype]
  · simp [matrix_finrank_eq]
  · simp [fun a => ropeCommutant_finrank (ω a) (hsin a) (hcos a)]

/-- **Multi-Head RoPE Unit Group Isomorphism `G_RoPE^h ≅ ((ℂˣ)^m)^h`:**
directly lifts `RoPEGaugeCommutant.ropeCommutantUnitsEquiv` to `h` heads. -/
noncomputable def multiHead_ropeCommutantUnitsEquiv (h m : ℕ) (ω : Fin h → Fin m → ℝ)
    (hsin : ∀ a p, Real.sin (ω a p) ≠ 0)
    (hcos : ∀ a p q, p ≠ q → Real.cos (ω a p) ≠ Real.cos (ω a q)) :
    (Fin h → Fin m → ℂˣ) ≃* (∀ a : Fin h, ropeCommutantUnits (ω a)) :=
  MulEquiv.piCongrRight fun a => ropeCommutantUnitsEquiv (ω a) (hsin a) (hcos a)

/-! ### 2B. Euclidean Isometry Bridge to `TopKRouterPolytope.RouterGauge` -/

/-- Lift an orthogonal matrix `Q ∈ O(d)` (`Qᵀ Q = 1`) to a `LinearIsometryEquiv` on
`EuclideanSpace ℝ (Fin d)` so `TopKRouterPolytope.RouterGauge` applies literally. -/
noncomputable def orthLinearIsometryEquiv {d : ℕ} (Q : Matrix (Fin d) (Fin d) ℝ)
    (hQ : Qᵀ * Q = 1) :
    EuclideanSpace ℝ (Fin d) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin d) :=
  let hQ' : Q * Qᵀ = 1 := mul_eq_one_comm.mp hQ
  { toLinearEquiv :=
      LinearEquiv.ofLinear
        { toFun := fun v => WithLp.toLp 2 (Q *ᵥ WithLp.ofLp v)
          map_add' := fun u v => by ext i; exact congrFun (Matrix.mulVec_add Q _ _) i
          map_smul' := fun r u => by ext i; exact congrFun (Matrix.mulVec_smul Q r _) i }
        { toFun := fun v => WithLp.toLp 2 (Qᵀ *ᵥ WithLp.ofLp v)
          map_add' := fun u v => by ext i; exact congrFun (Matrix.mulVec_add Qᵀ _ _) i
          map_smul' := fun r u => by ext i; exact congrFun (Matrix.mulVec_smul Qᵀ r _) i }
        (by ext v i; change (Q *ᵥ (Qᵀ *ᵥ WithLp.ofLp v)) i = _; rw [Matrix.mulVec_mulVec, hQ', Matrix.one_mulVec]; rfl)
        (by ext v i; change (Qᵀ *ᵥ (Q *ᵥ WithLp.ofLp v)) i = _; rw [Matrix.mulVec_mulVec, hQ, Matrix.one_mulVec]; rfl)
    norm_map' := fun v => by
      change ‖WithLp.toLp 2 (Q *ᵥ WithLp.ofLp v)‖ = ‖v‖
      have hnorm_sq : ∀ w : EuclideanSpace ℝ (Fin d), ‖w‖ ^ 2 = sqNorm (WithLp.ofLp w) := fun w => by
        rw [EuclideanSpace.norm_sq_eq]; unfold sqNorm dotProduct
        exact Finset.sum_congr rfl fun i _ => by rw [Real.norm_eq_abs, sq_abs, sq]
      have hsq : ‖WithLp.toLp 2 (Q *ᵥ WithLp.ofLp v)‖ ^ 2 = ‖v‖ ^ 2 := by
        rw [hnorm_sq, hnorm_sq, sqNorm_orthogonal Q hQ]
      nlinarith [norm_nonneg (WithLp.toLp 2 (Q *ᵥ WithLp.ofLp v)), norm_nonneg v] }

theorem inner_toLp_eq_dotProduct {d : ℕ} (u v : Fin d → ℝ) :
    inner ℝ (WithLp.toLp 2 u) (WithLp.toLp 2 v) = dotProduct u v := by
  rw [PiLp.inner_apply]; exact Finset.sum_congr rfl fun i _ => by simp [mul_comm]

/-- Construct a `TopKRouterPolytope.RouterGauge` on `EuclideanSpace ℝ (Fin d)` from `(α > 0, c, Q)`. -/
noncomputable def mkRouterGauge {d : ℕ} (α : ℝ) (hα : 0 < α) (c : Fin d → ℝ)
    (Q : Matrix (Fin d) (Fin d) ℝ) (hQ : Qᵀ * Q = 1) :
    RouterGauge (EuclideanSpace ℝ (Fin d)) :=
  ⟨α, hα, WithLp.toLp 2 c, orthLinearIsometryEquiv Q hQ⟩

/-- **Exact Top-`k` Cone & Wall-Distance Equivariance under `(α > 0, shift c, Q ∈ O(d), S_E)`:**
directly invokes `TopKRouterPolytope.RouterGauge.mem_topKCone_iff` and `RouterGauge.topKRadius_eq`
together with expert permutation `π_E : Equiv.Perm (Fin E)`. -/
theorem moeRouter_topKCone_equivariant {d E : ℕ} (W_r : Matrix (Fin E) (Fin d) ℝ)
    (S : Finset (Fin E)) (α : ℝ) (hα : 0 < α) (c : Fin d → ℝ)
    (Q : Matrix (Fin d) (Fin d) ℝ) (hQ : Qᵀ * Q = 1) (π_E : Equiv.Perm (Fin E))
    (x : Fin d → ℝ) :
    let W_r' : Fin E → EuclideanSpace ℝ (Fin d) :=
      fun e => WithLp.toLp 2 (α • (Q *ᵥ W_r (π_E⁻¹ e)) + c)
    let W_r0 : Fin E → EuclideanSpace ℝ (Fin d) := fun e => WithLp.toLp 2 (W_r e)
    WithLp.toLp 2 (Q *ᵥ x) ∈ TopKCone W_r' (S.map π_E.toEmbedding) ↔
      WithLp.toLp 2 x ∈ TopKCone W_r0 S := by
  intro W_r' W_r0
  let g := mkRouterGauge α hα c Q hQ
  have hactW : ∀ e : Fin E, W_r' (π_E e) = g.actW W_r0 e := fun e =>
    WithLp.toLp_injective 2 (by simp [W_r', W_r0, g, mkRouterGauge, RouterGauge.actW, orthLinearIsometryEquiv])
  have hperm : WithLp.toLp 2 (Q *ᵥ x) ∈ TopKCone W_r' (S.map π_E.toEmbedding) ↔
      g.actX (WithLp.toLp 2 x) ∈ TopKCone (g.actW W_r0) S := by
    change WithLp.toLp 2 (Q *ᵥ x) ∈ TopKCone W_r' (S.map π_E.toEmbedding) ↔
      WithLp.toLp 2 (Q *ᵥ x) ∈ TopKCone (g.actW W_r0) S
    rw [mem_topKCone_iff_logit_lt, mem_topKCone_iff_logit_lt]
    constructor
    · intro h i hi j hj
      have hj' : π_E j ∉ S.map π_E.toEmbedding := by
        intro hm; rcases Finset.mem_map.mp hm with ⟨k, hk, hkeq⟩
        exact hj (by rw [← π_E.injective hkeq]; exact hk)
      simpa only [hactW] using h (π_E i) (Finset.mem_map_of_mem _ hi) (π_E j) hj'
    · intro h i' hi' j' hj'
      rcases Finset.mem_map.mp hi' with ⟨i, hi, rfl⟩
      have hj : π_E⁻¹ j' ∉ S := fun hm => hj' (Finset.mem_map.mpr ⟨_, hm, π_E.apply_symm_apply j'⟩)
      have hlt := h i hi (π_E⁻¹ j') hj
      have hinv : π_E (π_E⁻¹ j') = j' := by simp
      rw [← hactW i, ← hactW (π_E⁻¹ j'), hinv] at hlt
      exact hlt
  rw [hperm]
  exact RouterGauge.mem_topKCone_iff g W_r0 S (WithLp.toLp 2 x)

/-- **Exact Wall-Distance Radius Invariance under `(α > 0, shift c, Q ∈ O(d))`**
directly via `TopKRouterPolytope.RouterGauge.topKRadius_eq`. -/
theorem moeRouter_topKRadius_invariant {d E : ℕ} (W_r : Matrix (Fin E) (Fin d) ℝ)
    (S : Finset (Fin E)) (hwall : (wallPairs S).Nonempty)
    (α : ℝ) (hα : 0 < α) (c : Fin d → ℝ)
    (Q : Matrix (Fin d) (Fin d) ℝ) (hQ : Qᵀ * Q = 1) (x : Fin d → ℝ) :
    let W_r' : Fin E → EuclideanSpace ℝ (Fin d) :=
      fun e => WithLp.toLp 2 (α • (Q *ᵥ W_r e) + c)
    let W_r0 : Fin E → EuclideanSpace ℝ (Fin d) := fun e => WithLp.toLp 2 (W_r e)
    topKRadius W_r' S hwall (WithLp.toLp 2 (Q *ᵥ x)) =
      topKRadius W_r0 S hwall (WithLp.toLp 2 x) :=
  RouterGauge.topKRadius_eq (mkRouterGauge α hα c Q hQ) (fun e => WithLp.toLp 2 (W_r e))
    S hwall (WithLp.toLp 2 x)

/-! ### 2C. Complete Modern Pre-RMSNorm Transformer Block & Composite Gauge Action -/

/-- A complete modern Pre-RMSNorm Multi-Head RoPE-Attention + SwiGLU / Top-`k` MoE Transformer block. -/
structure ModernTransformerBlock (d h m d_v d_ff E : ℕ) where
  eps_attn : ℝ
  c_attn : ℝ
  attn_scale : ℝ
  ω : Fin h → Fin m → ℝ
  W_Q : Fin h → Matrix (Fin m × Fin 2) (Fin d) ℝ
  W_K : Fin h → Matrix (Fin m × Fin 2) (Fin d) ℝ
  W_V : Fin h → Matrix (Fin d_v) (Fin d) ℝ
  W_O : Fin h → Matrix (Fin d) (Fin d_v) ℝ
  eps_ffn : ℝ
  c_ffn : ℝ
  W_g : Fin E → Matrix (Fin d_ff) (Fin d) ℝ
  W_u : Fin E → Matrix (Fin d_ff) (Fin d) ℝ
  W_d : Fin E → Matrix (Fin d) (Fin d_ff) ℝ
  W_r : Matrix (Fin E) (Fin d) ℝ
  router_temp : ℝ

/-- Composite gauge element acting simultaneously on every layer of a `ModernTransformerBlock`:
- `Q ∈ O(d)`: orthogonal residual-stream basis transformation (`Qᵀ Q = 1`);
- `u_rope : ((ℂˣ)^m)^h`: per-head distinct-frequency RoPE `QK` commutant;
- `M_ov : (GL(d_v))^h`: per-head invertible `OV` gauge;
- `π_h ∈ S_h`: attention head permutation;
- `α_ff : ((ℝˣ)^{d_ff})^E` and `π_ff : (S_{d_ff})^E`: per-expert SwiGLU rescaling + neuron permutation;
- `(α_r > 0, shift_r, π_E ∈ S_E)`: MoE router positive scaling, uniform shift, and expert permutation. -/
structure FullBlockGauge (d h m d_v d_ff E : ℕ) where
  Q : Matrix (Fin d) (Fin d) ℝ
  Q_orth : Qᵀ * Q = 1
  u_rope : Fin h → Fin m → ℂˣ
  M_ov : Fin h → (Matrix (Fin d_v) (Fin d_v) ℝ)ˣ
  π_h : Equiv.Perm (Fin h)
  α_ff : Fin E → Fin d_ff → ℝˣ
  π_ff : Fin E → Equiv.Perm (Fin d_ff)
  α_r : ℝ
  α_r_pos : 0 < α_r
  shift_r : Fin d → ℝ
  π_E : Equiv.Perm (Fin E)

/-- Auxiliary RoPE-rotated query logits for head `a` at integer positions `pos : Pos → ℤ`. -/
noncomputable def headLogits {d h m d_v d_ff E : ℕ} {Pos : Type*}
    (B : ModernTransformerBlock d h m d_v d_ff E) (pos : Pos → ℤ)
    (X_hat : Pos → Fin d → ℝ) (a : Fin h) (t s : Pos) : ℝ :=
  B.attn_scale *
    dotProduct
      (ropeMatrix (fun p => (pos t : ℝ) * B.ω a p) *ᵥ (B.W_Q a *ᵥ X_hat t))
      (ropeMatrix (fun p => (pos s : ℝ) * B.ω a p) *ᵥ (B.W_K a *ᵥ X_hat s))

/-- Single attention head output at token `t`. -/
noncomputable def headOutput {d h m d_v d_ff E : ℕ} {Pos : Type*} [Fintype Pos]
    (B : ModernTransformerBlock d h m d_v d_ff E) (pos : Pos → ℤ)
    (X_hat : Pos → Fin d → ℝ) (a : Fin h) (t : Pos) : Fin d → ℝ :=
  let A := rowSoftmax (headLogits B pos X_hat a)
  ∑ s : Pos, A t s • (B.W_O a *ᵥ (B.W_V a *ᵥ X_hat s))

/-- Pre-RMSNorm Multi-Head RoPE-Attention sublayer with residual connection. -/
noncomputable def mhaResidual {d h m d_v d_ff E : ℕ} {Pos : Type*} [Fintype Pos]
    (B : ModernTransformerBlock d h m d_v d_ff E) (pos : Pos → ℤ)
    (X : Pos → Fin d → ℝ) (t : Pos) : Fin d → ℝ :=
  let X_hat := fun s => rmsNormScalar B.eps_attn B.c_attn (X s)
  X t + ∑ a : Fin h, headOutput B pos X_hat a t

/-- Temperature-scaled softmax routing weights restricted to an active expert set `S : Finset (Fin E)`. -/
noncomputable def activeRouterWeight {d E : ℕ} (S : Finset (Fin E)) (τ : ℝ)
    (W_r : Matrix (Fin E) (Fin d) ℝ) (y : Fin d → ℝ) (e : Fin E) : ℝ :=
  Real.exp (dotProduct (W_r e) y / τ) / ∑ e' ∈ S, Real.exp (dotProduct (W_r e') y / τ)

/-- SwiGLU / Top-`k` MoE feed-forward sublayer on a single token given active expert set `S`. -/
noncomputable def moeFFN {d h m d_v d_ff E : ℕ}
    (B : ModernTransformerBlock d h m d_v d_ff E) (S : Finset (Fin E))
    (y_hat : Fin d → ℝ) : Fin d → ℝ :=
  ∑ e ∈ S,
    activeRouterWeight S B.router_temp B.W_r y_hat e •
      gluMatrix sigmoid (B.W_g e) (B.W_u e) (B.W_d e) y_hat

/-- Full Modern Transformer Block evaluation: Pre-RMSNorm RoPE-MHA + Residual + Pre-RMSNorm
SwiGLU/Top-`k` MoE + Residual (with per-token active expert sets `active : Pos → Finset (Fin E)`). -/
noncomputable def blockEval {d h m d_v d_ff E : ℕ} {Pos : Type*} [Fintype Pos]
    (B : ModernTransformerBlock d h m d_v d_ff E) (pos : Pos → ℤ)
    (active : Pos → Finset (Fin E)) (X : Pos → Fin d → ℝ) (t : Pos) : Fin d → ℝ :=
  let Y := mhaResidual B pos X t
  let Y_hat := rmsNormScalar B.eps_ffn B.c_ffn Y
  Y + moeFFN B (active t) Y_hat

/-- Action of `FullBlockGauge` on `ModernTransformerBlock`. -/
noncomputable def actFullBlockGauge {d h m d_v d_ff E : ℕ}
    (g : FullBlockGauge d h m d_v d_ff E) (B : ModernTransformerBlock d h m d_v d_ff E) :
    ModernTransformerBlock d h m d_v d_ff E where
  eps_attn := B.eps_attn
  c_attn := B.c_attn
  attn_scale := B.attn_scale
  ω := fun a => B.ω (g.π_h⁻¹ a)
  W_Q := fun a =>
    let b := g.π_h⁻¹ a
    blockConformal (fun p => (g.u_rope b p : ℂ)) * B.W_Q b * g.Qᵀ
  W_K := fun a =>
    let b := g.π_h⁻¹ a
    (blockConformal (fun p => ((g.u_rope b p)⁻¹ : ℂ)))ᵀ * B.W_K b * g.Qᵀ
  W_V := fun a =>
    let b := g.π_h⁻¹ a
    (g.M_ov b : Matrix (Fin d_v) (Fin d_v) ℝ) * B.W_V b * g.Qᵀ
  W_O := fun a =>
    let b := g.π_h⁻¹ a
    g.Q * B.W_O b * (↑(g.M_ov b)⁻¹ : Matrix (Fin d_v) (Fin d_v) ℝ)
  eps_ffn := B.eps_ffn
  c_ffn := B.c_ffn
  W_g := fun e => permMatrix (g.π_ff (g.π_E⁻¹ e)) * B.W_g (g.π_E⁻¹ e) * g.Qᵀ
  W_u := fun e =>
    let e₀ := g.π_E⁻¹ e
    permMatrix (g.π_ff e₀) * (Matrix.of fun i k => (g.α_ff e₀ i : ℝ) * B.W_u e₀ i k) * g.Qᵀ
  W_d := fun e =>
    let e₀ := g.π_E⁻¹ e
    g.Q * (Matrix.of fun r i => ((g.α_ff e₀ i : ℝ))⁻¹ * B.W_d e₀ r i) * (permMatrix (g.π_ff e₀))ᵀ
  W_r := Matrix.of fun e j => (g.α_r • (g.Q *ᵥ B.W_r (g.π_E⁻¹ e)) + g.shift_r) j
  router_temp := g.α_r * B.router_temp

theorem headLogits_fullGauge_equivariant {d h m d_v d_ff E : ℕ} {Pos : Type*}
    (g : FullBlockGauge d h m d_v d_ff E) (B : ModernTransformerBlock d h m d_v d_ff E)
    (pos : Pos → ℤ) (X_hat : Pos → Fin d → ℝ) (a : Fin h) (t s : Pos) :
    headLogits (actFullBlockGauge g B) pos (fun r => g.Q *ᵥ X_hat r) a t s =
      headLogits B pos X_hat (g.π_h⁻¹ a) t s := by
  unfold headLogits actFullBlockGauge; dsimp only; congr 1
  have hcancel : ∀ {α : Type} (A : Matrix α (Fin d) ℝ) (v : Fin d → ℝ),
      (A * g.Qᵀ) *ᵥ (g.Q *ᵥ v) = A *ᵥ v := fun A v => by
    rw [Matrix.mulVec_mulVec, Matrix.mul_assoc, g.Q_orth, Matrix.mul_one]
  rw [hcancel, hcancel, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec]
  exact rope_qk_blockConformal_invariant (B.ω (g.π_h⁻¹ a)) (g.u_rope (g.π_h⁻¹ a)) (pos t) (pos s)
    (B.W_Q (g.π_h⁻¹ a) *ᵥ X_hat t) (B.W_K (g.π_h⁻¹ a) *ᵥ X_hat s)

/-- **Attention-Weight & Intrinsic-Interaction Invariance under `FullBlockGauge`:**
each transformed head `a` computes the exact same `rowSoftmax` and `intrinsicInteraction` as
head `π_h⁻¹ a` of the original block. -/
theorem headAttention_fullGauge_equivariant {d h m d_v d_ff E : ℕ} {Pos : Type*} [Fintype Pos]
    (g : FullBlockGauge d h m d_v d_ff E) (B : ModernTransformerBlock d h m d_v d_ff E)
    (pos : Pos → ℤ) (X_hat : Pos → Fin d → ℝ) (a : Fin h) :
    rowSoftmax (headLogits (actFullBlockGauge g B) pos (fun r => g.Q *ᵥ X_hat r) a) =
      rowSoftmax (headLogits B pos X_hat (g.π_h⁻¹ a)) ∧
    intrinsicInteraction
        (rowSoftmax (headLogits (actFullBlockGauge g B) pos (fun r => g.Q *ᵥ X_hat r) a)) =
      intrinsicInteraction (rowSoftmax (headLogits B pos X_hat (g.π_h⁻¹ a))) := by
  have hL : headLogits (actFullBlockGauge g B) pos (fun r => g.Q *ᵥ X_hat r) a =
      headLogits B pos X_hat (g.π_h⁻¹ a) :=
    funext fun t => funext fun s => headLogits_fullGauge_equivariant g B pos X_hat a t s
  rw [hL]; exact ⟨rfl, rfl⟩

theorem headOutput_fullGauge_equivariant {d h m d_v d_ff E : ℕ} {Pos : Type*} [Fintype Pos]
    (g : FullBlockGauge d h m d_v d_ff E) (B : ModernTransformerBlock d h m d_v d_ff E)
    (pos : Pos → ℤ) (X_hat : Pos → Fin d → ℝ) (a : Fin h) (t : Pos) :
    headOutput (actFullBlockGauge g B) pos (fun r => g.Q *ᵥ X_hat r) a t =
      g.Q *ᵥ headOutput B pos X_hat (g.π_h⁻¹ a) t := by
  unfold headOutput
  rw [(headAttention_fullGauge_equivariant g B pos X_hat a).1, Matrix.mulVec_sum]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [Matrix.mulVec_smul]; congr 1
  dsimp only [actFullBlockGauge]
  rw [Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec]
  congr 1
  have hM : (↑(g.M_ov (g.π_h⁻¹ a))⁻¹ : Matrix (Fin d_v) (Fin d_v) ℝ) *
      (g.M_ov (g.π_h⁻¹ a) : Matrix (Fin d_v) (Fin d_v) ℝ) = 1 := by
    rw [← Units.val_mul, inv_mul_cancel, Units.val_one]
  simp only [Matrix.mul_assoc]
  rw [g.Q_orth, Matrix.mul_one]
  congr 2
  rw [← Matrix.mul_assoc, hM, Matrix.one_mul]

/-- **Multi-Head RoPE-Attention Sublayer `O(d)`-Equivariance under `FullBlockGauge`.** -/
theorem mhaResidual_fullGauge_equivariant {d h m d_v d_ff E : ℕ} {Pos : Type*} [Fintype Pos]
    (g : FullBlockGauge d h m d_v d_ff E) (B : ModernTransformerBlock d h m d_v d_ff E)
    (pos : Pos → ℤ) (X : Pos → Fin d → ℝ) (t : Pos) :
    mhaResidual (actFullBlockGauge g B) pos (fun r => g.Q *ᵥ X r) t =
      g.Q *ᵥ mhaResidual B pos X t := by
  unfold mhaResidual; dsimp only
  have hnorm : (fun s => rmsNormScalar (actFullBlockGauge g B).eps_attn (actFullBlockGauge g B).c_attn
      (g.Q *ᵥ X s)) = fun s => g.Q *ᵥ rmsNormScalar B.eps_attn B.c_attn (X s) :=
    funext fun s => rmsNormScalar_orthogonal_equivariant B.eps_attn B.c_attn g.Q g.Q_orth (X s)
  rw [hnorm, Matrix.mulVec_add, Matrix.mulVec_sum]; congr 1
  rw [Finset.sum_congr rfl fun a _ => headOutput_fullGauge_equivariant g B pos _ a t]
  exact Fintype.sum_equiv g.π_h⁻¹ _ _ fun _ => rfl

/-- **SwiGLU Expert Gauge Equivariance under `(Q ∈ O(d), α ∈ (ℝˣ)^{d_ff}, π ∈ S_{d_ff})`:**
wired directly to `SwiGLUEvenBilinear.gluMatrix_gauge_invariant`. -/
theorem swiglu_fullGauge_equivariant {d d_ff : ℕ}
    (Wg Wu : Matrix (Fin d_ff) (Fin d) ℝ) (Wd : Matrix (Fin d) (Fin d_ff) ℝ)
    (Q : Matrix (Fin d) (Fin d) ℝ) (hQ : Qᵀ * Q = 1)
    (α : Fin d_ff → ℝˣ) (π : Equiv.Perm (Fin d_ff)) (y : Fin d → ℝ) :
    gluMatrix sigmoid
        (permMatrix π * Wg * Qᵀ)
        (permMatrix π * (Matrix.of fun i k => (α i : ℝ) * Wu i k) * Qᵀ)
        (Q * (Matrix.of fun r i => ((α i : ℝ))⁻¹ * Wd r i) * (permMatrix π)ᵀ)
        (Q *ᵥ y) =
      Q *ᵥ gluMatrix sigmoid Wg Wu Wd y := by
  let Wu_s : Matrix (Fin d_ff) (Fin d) ℝ := Matrix.of fun i k => (α i : ℝ) * Wu i k
  let Wd_s : Matrix (Fin d) (Fin d_ff) ℝ := Matrix.of fun r i => ((α i : ℝ))⁻¹ * Wd r i
  have hmul : ∀ M : Matrix (Fin d_ff) (Fin d) ℝ,
      (permMatrix π * M * Qᵀ) *ᵥ (Q *ᵥ y) = permMatrix π *ᵥ (M *ᵥ y) := fun M => by
    rw [Matrix.mulVec_mulVec, Matrix.mul_assoc _ Qᵀ Q, hQ, Matrix.mul_one, ← Matrix.mulVec_mulVec]
  have hmid : (fun i : Fin d_ff =>
      gatedAct sigmoid (((permMatrix π * Wg * Qᵀ) *ᵥ (Q *ᵥ y)) i) *
        ((permMatrix π * Wu_s * Qᵀ) *ᵥ (Q *ᵥ y)) i) =
      permMatrix π *ᵥ (fun j : Fin d_ff => gatedAct sigmoid ((Wg *ᵥ y) j) * (Wu_s *ᵥ y) j) := by
    rw [hmul Wg, hmul Wu_s, permMatrix_mulVec, permMatrix_mulVec, permMatrix_mulVec]
  have hglu : gluMatrix sigmoid (permMatrix π * Wg * Qᵀ) (permMatrix π * Wu_s * Qᵀ)
      (Q * Wd_s * (permMatrix π)ᵀ) (Q *ᵥ y) = Q *ᵥ gluMatrix sigmoid Wg Wu_s Wd_s y := by
    unfold gluMatrix
    rw [hmid, Matrix.mulVec_mulVec, Matrix.mul_assoc (Q * Wd_s),
      permMatrix_orthogonal π, Matrix.mul_one, ← Matrix.mulVec_mulVec]
  rw [hglu, gluMatrix_gauge_invariant sigmoid Wg Wu Wd (fun i => (α i : ℝ))
    (fun i => Units.ne_zero (α i)) y]

theorem activeRouterWeight_fullGauge_equivariant {d E : ℕ} (S : Finset (Fin E))
    {τ : ℝ} (W_r : Matrix (Fin E) (Fin d) ℝ) (α : ℝ) (hα : 0 < α) (c : Fin d → ℝ)
    (Q : Matrix (Fin d) (Fin d) ℝ) (hQ : Qᵀ * Q = 1) (π_E : Equiv.Perm (Fin E))
    (y : Fin d → ℝ) (e : Fin E) :
    let W_r' : Matrix (Fin E) (Fin d) ℝ :=
      Matrix.of fun i j => (α • (Q *ᵥ W_r (π_E⁻¹ i)) + c) j
    activeRouterWeight (S.map π_E.toEmbedding) (α * τ) W_r' (Q *ᵥ y) (π_E e) =
      activeRouterWeight S τ W_r y e := by
  intro W_r'
  let shift : ℝ := dotProduct c (Q *ᵥ y) / (α * τ)
  have hlogit : ∀ i : Fin E,
      dotProduct (W_r' (π_E i)) (Q *ᵥ y) / (α * τ) = dotProduct (W_r i) y / τ + shift := fun i => by
    have hrow : W_r' (π_E i) = α • (Q *ᵥ W_r i) + c := by ext j; simp [W_r']
    rw [hrow, add_dotProduct, smul_dotProduct, smul_eq_mul,
      dotProduct_orthogonal Q hQ (W_r i) y, add_div, mul_div_mul_left _ _ hα.ne']
  unfold activeRouterWeight
  rw [Finset.sum_map]
  simp only [Equiv.toEmbedding_apply, hlogit, Real.exp_add, ← Finset.sum_mul]
  exact mul_div_mul_right _ _ (Real.exp_ne_zero shift)

/-- **SwiGLU / Top-`k` MoE Sublayer `O(d)`-Equivariance under `FullBlockGauge`.** -/
theorem moeFFN_fullGauge_equivariant {d h m d_v d_ff E : ℕ}
    (g : FullBlockGauge d h m d_v d_ff E) (B : ModernTransformerBlock d h m d_v d_ff E)
    (S : Finset (Fin E)) (y_hat : Fin d → ℝ) :
    moeFFN (actFullBlockGauge g B) (S.map g.π_E.toEmbedding) (g.Q *ᵥ y_hat) =
      g.Q *ᵥ moeFFN B S y_hat := by
  unfold moeFFN
  rw [Finset.sum_map, Matrix.mulVec_sum]
  refine Finset.sum_congr rfl fun e _ => ?_
  rw [Matrix.mulVec_smul]
  dsimp only [Equiv.toEmbedding_apply, actFullBlockGauge]
  have he : g.π_E⁻¹ (g.π_E e) = e := by simp
  rw [activeRouterWeight_fullGauge_equivariant S B.W_r g.α_r g.α_r_pos g.shift_r g.Q g.Q_orth g.π_E
    y_hat e, he]
  congr 1
  exact swiglu_fullGauge_equivariant (B.W_g e) (B.W_u e) (B.W_d e) g.Q g.Q_orth (g.α_ff e)
    (g.π_ff e) y_hat

/-- **Unified Full Modern Transformer Block `O(d)`-Equivariance (`modernTransformerBlock_fullGauge_equivariant`):**
under the simultaneous composite gauge
`(Q ∈ O(d), ((ℂˣ)^m)^h RoPE commutant, (GL(d_v))^h OV gauge, S_h head perm,
  ((ℝˣ)^{d_ff} ⋊ S_{d_ff})^E SwiGLU gauge, (α > 0, shift c, S_E) MoE router gauge)`,
the entire Pre-RMSNorm Multi-Head RoPE-Attention + SwiGLU / Top-`k` MoE Transformer block
satisfies exact residual-stream equivariance
`blockEval (g • B) pos (π_E ∘ active) (Q • X) = Q • blockEval B pos active X`. -/
theorem modernTransformerBlock_fullGauge_equivariant {d h m d_v d_ff E : ℕ}
    {Pos : Type*} [Fintype Pos]
    (g : FullBlockGauge d h m d_v d_ff E) (B : ModernTransformerBlock d h m d_v d_ff E)
    (pos : Pos → ℤ) (active : Pos → Finset (Fin E)) (X : Pos → Fin d → ℝ) (t : Pos) :
    blockEval (actFullBlockGauge g B) pos (fun r => (active r).map g.π_E.toEmbedding)
        (fun r => g.Q *ᵥ X r) t =
      g.Q *ᵥ blockEval B pos active X t := by
  unfold blockEval; dsimp only
  rw [mhaResidual_fullGauge_equivariant g B pos X t,
    show rmsNormScalar (actFullBlockGauge g B).eps_ffn (actFullBlockGauge g B).c_ffn
        (g.Q *ᵥ mhaResidual B pos X t) =
      g.Q *ᵥ rmsNormScalar B.eps_ffn B.c_ffn (mhaResidual B pos X t) from
      rmsNormScalar_orthogonal_equivariant B.eps_ffn B.c_ffn g.Q g.Q_orth _,
    moeFFN_fullGauge_equivariant g B (active t), ← Matrix.mulVec_add]

/-- A `ModernTransformerBlock` wrapped with input/output residual adapters `(E_in, E_out)`. -/
structure WrappedTransformerBlock (d_in d_out d h m d_v d_ff E : ℕ) where
  E_in : Matrix (Fin d) (Fin d_in) ℝ
  E_out : Matrix (Fin d_out) (Fin d) ℝ
  block : ModernTransformerBlock d h m d_v d_ff E

/-- End-to-end evaluation of a wrapped modern Transformer block. -/
noncomputable def wrappedBlockEval {d_in d_out d h m d_v d_ff E : ℕ}
    {Pos : Type*} [Fintype Pos]
    (W : WrappedTransformerBlock d_in d_out d h m d_v d_ff E) (pos : Pos → ℤ)
    (active : Pos → Finset (Fin E)) (X : Pos → Fin d_in → ℝ) (t : Pos) : Fin d_out → ℝ :=
  W.E_out *ᵥ blockEval W.block pos active (fun r => W.E_in *ᵥ X r) t

/-- Composite gauge action on a wrapped block (`E_in ↦ Q * E_in`, `E_out ↦ E_out * Qᵀ`). -/
noncomputable def actWrappedFullBlockGauge {d_in d_out d h m d_v d_ff E : ℕ}
    (g : FullBlockGauge d h m d_v d_ff E)
    (W : WrappedTransformerBlock d_in d_out d h m d_v d_ff E) :
    WrappedTransformerBlock d_in d_out d h m d_v d_ff E where
  E_in := g.Q * W.E_in
  E_out := W.E_out * g.Qᵀ
  block := actFullBlockGauge g W.block

/-- **Exact End-to-End Functional Invariance of a Complete Modern Transformer Block:**
the entire composite gauge group leaves `wrappedBlockEval` identically invariant! -/
theorem wrappedTransformerBlock_fullGauge_invariant {d_in d_out d h m d_v d_ff E : ℕ}
    {Pos : Type*} [Fintype Pos]
    (g : FullBlockGauge d h m d_v d_ff E)
    (W : WrappedTransformerBlock d_in d_out d h m d_v d_ff E)
    (pos : Pos → ℤ) (active : Pos → Finset (Fin E)) (X : Pos → Fin d_in → ℝ) (t : Pos) :
    wrappedBlockEval (actWrappedFullBlockGauge g W) pos
        (fun r => (active r).map g.π_E.toEmbedding) X t =
      wrappedBlockEval W pos active X t := by
  unfold wrappedBlockEval actWrappedFullBlockGauge; dsimp only
  have hin : (fun r => (g.Q * W.E_in) *ᵥ X r) = fun r => g.Q *ᵥ (W.E_in *ᵥ X r) :=
    funext fun r => (Matrix.mulVec_mulVec _ _ _).symm
  rw [hin, modernTransformerBlock_fullGauge_equivariant g W.block pos active
    (fun r => W.E_in *ᵥ X r) t, Matrix.mulVec_mulVec, Matrix.mul_assoc, g.Q_orth, Matrix.mul_one]

end FullTransformerBlock

end AtlasWhitebox.SwiGLU.FullBlockGaugeDescent
