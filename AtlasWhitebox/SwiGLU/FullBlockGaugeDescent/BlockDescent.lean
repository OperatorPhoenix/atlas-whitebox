import Mathlib
import AtlasWhitebox.Descent.DescentGaugeInhabitant
import AtlasWhitebox.SwiGLU.FullBlockGaugeDescent.BlockGaugeAction

/-!
# Finite Discrete Block-Gauge Subgroup and Čech Descent

Lowers the finite discrete Transformer block-gauge subgroup
`BlockDiscreteGauge d h d_ff E := SignFlipGauge d × PermGauge h × PermGauge d_ff × PermGauge E`
(order `2^d · h! · d_ff! · E!`) into `VerificationKernel.Mechanics.Descent`, constructing literal finite Čech
descent equivalences and inhabited descent data for both gauge-invariant wrapped-block readouts
and nontrivially `SignFlipGauge d`-equivariant residual-stream block maps.
-/

namespace AtlasWhitebox.SwiGLU.FullBlockGaugeDescent

open scoped BigOperators Matrix
open Finset CategoryTheory
open SequenceOptim.Attention.RoPEGaugeCommutant
open AtlasWhitebox.Descent.DescentGaugeInhabitant

section Wing2BlockDescent

/-- The finite discrete Transformer block gauge subgroup
`{±1}^d × S_h × S_{d_ff} × S_E`:
- `SignFlipGauge d` (`{±1}^d`, order `2^d`): residual-stream sign flips (the exact distinct-gain
  RMSNorm survivor from Section 1);
- `PermGauge h` (`S_h`, order `h!`): attention head permutations;
- `PermGauge d_ff` (`S_{d_ff}`, order `d_ff!`): SwiGLU hidden-neuron permutations;
- `PermGauge E` (`S_E`, order `E!`): MoE expert permutations. -/
abbrev BlockDiscreteGauge (d h d_ff E : ℕ) : Type :=
  SignFlipGauge d × PermGauge h × PermGauge d_ff × PermGauge E

/-- Exact order of `BlockDiscreteGauge d h d_ff E`: `2^d · h! · d_ff! · E!`. -/
theorem card_blockDiscreteGauge (d h d_ff E : ℕ) :
    Fintype.card (BlockDiscreteGauge d h d_ff E) =
      2 ^ d * Nat.factorial h * Nat.factorial d_ff * Nat.factorial E := by
  simp only [BlockDiscreteGauge, Fintype.card_prod, card_signFlipGauge_eq_two_pow,
    PermGauge, Fintype.card_perm, Fintype.card_fin]; ring

/-- Embed a discrete block-gauge element `g : BlockDiscreteGauge d h d_ff E` into the full
composite gauge `FullBlockGauge d h m d_v d_ff E`. -/
def discreteToFullBlockGauge {d h m d_v d_ff E : ℕ}
    (g : BlockDiscreteGauge d h d_ff E) : FullBlockGauge d h m d_v d_ff E where
  Q := signDiagMatrix g.1
  Q_orth := signDiagMatrix_orthogonal g.1
  u_rope := fun _ _ => 1
  M_ov := fun _ => 1
  π_h := g.2.1
  α_ff := fun _ _ => 1
  π_ff := fun _ => g.2.2.1
  α_r := 1
  α_r_pos := zero_lt_one
  shift_r := 0
  π_E := g.2.2.2

/-- Explicit action function of `BlockDiscreteGauge d h d_ff E` on `ModernTransformerBlock`. -/
def actDiscreteBlock {d h m d_v d_ff E : ℕ}
    (g : BlockDiscreteGauge d h d_ff E) (B : ModernTransformerBlock d h m d_v d_ff E) :
    ModernTransformerBlock d h m d_v d_ff E where
  eps_attn := B.eps_attn
  c_attn := B.c_attn
  attn_scale := B.attn_scale
  ω := fun a => B.ω (g.2.1⁻¹ a)
  W_Q := fun a => B.W_Q (g.2.1⁻¹ a) * signDiagMatrix g.1
  W_K := fun a => B.W_K (g.2.1⁻¹ a) * signDiagMatrix g.1
  W_V := fun a => B.W_V (g.2.1⁻¹ a) * signDiagMatrix g.1
  W_O := fun a => signDiagMatrix g.1 * B.W_O (g.2.1⁻¹ a)
  eps_ffn := B.eps_ffn
  c_ffn := B.c_ffn
  W_g := fun e => permMatrix g.2.2.1 * B.W_g (g.2.2.2⁻¹ e) * signDiagMatrix g.1
  W_u := fun e => permMatrix g.2.2.1 * B.W_u (g.2.2.2⁻¹ e) * signDiagMatrix g.1
  W_d := fun e => signDiagMatrix g.1 * B.W_d (g.2.2.2⁻¹ e) * (permMatrix g.2.2.1)ᵀ
  W_r := Matrix.of fun e j => (signDiagMatrix g.1 *ᵥ B.W_r (g.2.2.2⁻¹ e)) j
  router_temp := B.router_temp

private lemma signDiagMatrix_comm {d : ℕ} (σ τ : SignFlipGauge d) :
    signDiagMatrix σ * signDiagMatrix τ = signDiagMatrix τ * signDiagMatrix σ := by
  rw [← signDiagMatrix_mul, ← signDiagMatrix_mul, mul_comm]

/-- Direct `MulAction` of `BlockDiscreteGauge d h d_ff E` on `ModernTransformerBlock`
(all four factors commute, yielding an exact group action). -/
instance blockDiscreteGaugeAction {d h m d_v d_ff E : ℕ} :
    MulAction (BlockDiscreteGauge d h d_ff E) (ModernTransformerBlock d h m d_v d_ff E) where
  smul := actDiscreteBlock
  one_smul B := by
    change actDiscreteBlock 1 B = B
    cases B; unfold actDiscreteBlock; congr 1
    · funext a; simp [signDiagMatrix_one]
    · funext a; simp [signDiagMatrix_one]
    · funext a; simp [signDiagMatrix_one]
    · funext a; simp [signDiagMatrix_one]
    · funext e; simp [permMatrix_one, signDiagMatrix_one]
    · funext e; simp [permMatrix_one, signDiagMatrix_one]
    · funext e; simp [permMatrix_one, signDiagMatrix_one]
    · ext e j; simp [signDiagMatrix_one]
  mul_smul g₁ g₂ B := by
    change actDiscreteBlock (g₁ * g₂) B = actDiscreteBlock g₁ (actDiscreteBlock g₂ B)
    cases B; unfold actDiscreteBlock
    have hcomm := signDiagMatrix_comm g₁.1 g₂.1
    congr 1
    · funext a; simp only [Prod.fst_mul, Prod.snd_mul, mul_inv_rev, Equiv.Perm.mul_apply,
        signDiagMatrix_mul, hcomm, Matrix.mul_assoc]
    · funext a; simp only [Prod.fst_mul, Prod.snd_mul, mul_inv_rev, Equiv.Perm.mul_apply,
        signDiagMatrix_mul, hcomm, Matrix.mul_assoc]
    · funext a; simp only [Prod.fst_mul, Prod.snd_mul, mul_inv_rev, Equiv.Perm.mul_apply,
        signDiagMatrix_mul, hcomm, Matrix.mul_assoc]
    · funext a; simp only [Prod.fst_mul, Prod.snd_mul, mul_inv_rev, Equiv.Perm.mul_apply,
        signDiagMatrix_mul, Matrix.mul_assoc]
    · funext e; simp only [Prod.fst_mul, Prod.snd_mul, mul_inv_rev, Equiv.Perm.mul_apply,
        signDiagMatrix_mul, permMatrix_mul, hcomm, Matrix.mul_assoc]
    · funext e; simp only [Prod.fst_mul, Prod.snd_mul, mul_inv_rev, Equiv.Perm.mul_apply,
        signDiagMatrix_mul, permMatrix_mul, hcomm, Matrix.mul_assoc]
    · funext e; simp only [Prod.fst_mul, Prod.snd_mul, mul_inv_rev, Equiv.Perm.mul_apply,
        signDiagMatrix_mul, permMatrix_mul, Matrix.transpose_mul, Matrix.mul_assoc]
    · ext e j
      simp only [Prod.fst_mul, Prod.snd_mul, mul_inv_rev, Equiv.Perm.mul_apply,
        signDiagMatrix_mul, Matrix.of_apply]
      rw [← Matrix.mulVec_mulVec]; rfl

theorem discrete_smul_eq_actFullBlockGauge {d h m d_v d_ff E : ℕ}
    (g : BlockDiscreteGauge d h d_ff E) (B : ModernTransformerBlock d h m d_v d_ff E) :
    g • B = actFullBlockGauge (discreteToFullBlockGauge g) B := by
  change actDiscreteBlock g B = actFullBlockGauge (discreteToFullBlockGauge g) B
  cases B; unfold actDiscreteBlock actFullBlockGauge discreteToFullBlockGauge
  have hbc : blockConformal (fun _ : Fin m => (1 : ℂ)) = 1 := blockConformal_one
  congr 1
  · funext a; simp [signDiagMatrix_transpose, hbc]
  · funext a; simp [signDiagMatrix_transpose, hbc]
  · funext a; simp [signDiagMatrix_transpose]
  · funext a; simp
  · funext e; simp [signDiagMatrix_transpose]
  · funext e; simp only [signDiagMatrix_transpose, Units.val_one, one_mul]; congr 2
  · funext e; simp only [Units.val_one, inv_one, one_mul]; congr 2
  · ext e j; simp [Matrix.of_apply]
  · simp

/-- Explicit action function of `BlockDiscreteGauge d h d_ff E` on `WrappedTransformerBlock`. -/
def actDiscreteWrappedBlock {d_in d_out d h m d_v d_ff E : ℕ}
    (g : BlockDiscreteGauge d h d_ff E)
    (W : WrappedTransformerBlock d_in d_out d h m d_v d_ff E) :
    WrappedTransformerBlock d_in d_out d h m d_v d_ff E where
  E_in := signDiagMatrix g.1 * W.E_in
  E_out := W.E_out * signDiagMatrix g.1
  block := g • W.block

/-- Direct `MulAction` of `BlockDiscreteGauge d h d_ff E` on `WrappedTransformerBlock`. -/
instance wrappedBlockDiscreteGaugeAction {d_in d_out d h m d_v d_ff E : ℕ} :
    MulAction (BlockDiscreteGauge d h d_ff E)
      (WrappedTransformerBlock d_in d_out d h m d_v d_ff E) where
  smul := actDiscreteWrappedBlock
  one_smul W := by
    change actDiscreteWrappedBlock 1 W = W
    cases W; unfold actDiscreteWrappedBlock; congr 1
    · simp [signDiagMatrix_one]
    · simp [signDiagMatrix_one]
    · exact one_smul _ _
  mul_smul g₁ g₂ W := by
    change actDiscreteWrappedBlock (g₁ * g₂) W =
      actDiscreteWrappedBlock g₁ (actDiscreteWrappedBlock g₂ W)
    cases W; unfold actDiscreteWrappedBlock; congr 1
    · simp only [Prod.fst_mul, signDiagMatrix_mul, Matrix.mul_assoc]
    · simp only [Prod.fst_mul, signDiagMatrix_mul, signDiagMatrix_comm g₁.1 g₂.1, Matrix.mul_assoc]
    · exact mul_smul g₁ g₂ _

theorem wrapped_discrete_smul_eq_actFullBlockGauge {d_in d_out d h m d_v d_ff E : ℕ}
    (g : BlockDiscreteGauge d h d_ff E)
    (W : WrappedTransformerBlock d_in d_out d h m d_v d_ff E) :
    g • W = actWrappedFullBlockGauge (discreteToFullBlockGauge g) W := by
  change actDiscreteWrappedBlock g W = actWrappedFullBlockGauge (discreteToFullBlockGauge g) W
  cases W; unfold actDiscreteWrappedBlock actWrappedFullBlockGauge; dsimp only; congr 1
  · simp [discreteToFullBlockGauge, signDiagMatrix_transpose]
  · exact discrete_smul_eq_actFullBlockGauge g _

private lemma map_univ_perm {E : ℕ} (π : Equiv.Perm (Fin E)) :
    Finset.univ.map π.toEmbedding = Finset.univ := by
  ext e; simp only [Finset.mem_map, Finset.mem_univ, true_and, Equiv.toEmbedding_apply, iff_true]
  exact ⟨π⁻¹ e, π.apply_symm_apply e⟩

/-- **Discrete Block-Gauge Invariance for Dense / All-Active Wrapped Blocks (`active = univ`):**
since `Finset.univ.map π_E.toEmbedding = Finset.univ`, every `g ∈ BlockDiscreteGauge d h d_ff E`
leaves `wrappedBlockEval W pos (fun _ => Finset.univ)` strictly invariant! -/
theorem wrappedBlockEval_discrete_invariant {d_in d_out d h m d_v d_ff E : ℕ}
    {Pos : Type*} [Fintype Pos]
    (g : BlockDiscreteGauge d h d_ff E)
    (W : WrappedTransformerBlock d_in d_out d h m d_v d_ff E)
    (pos : Pos → ℤ) (X : Pos → Fin d_in → ℝ) (t : Pos) :
    wrappedBlockEval (g • W) pos (fun _ => Finset.univ) X t =
      wrappedBlockEval W pos (fun _ => Finset.univ) X t := by
  rw [wrapped_discrete_smul_eq_actFullBlockGauge]
  simpa only [discreteToFullBlockGauge, map_univ_perm] using
    wrappedTransformerBlock_fullGauge_invariant (discreteToFullBlockGauge g) W pos
      (fun _ => Finset.univ) X t

/-- Residual-stream output fiber carrying the **nontrivial** `SignFlipGauge d` action
`(g • f) X t = signDiagMatrix g.1 *ᵥ f (fun r => signDiagMatrix g.1 *ᵥ X r) t`
(exact conjugation by `signDiagMatrix g.1`!). -/
structure ResidualBlockMap (Pos : Type*) (d : ℕ) where
  fn : (Pos → Fin d → ℝ) → (Pos → Fin d → ℝ)

@[ext]
theorem ResidualBlockMap.ext {Pos : Type*} {d : ℕ} {f₁ f₂ : ResidualBlockMap Pos d}
    (h : f₁.fn = f₂.fn) : f₁ = f₂ := by
  cases f₁; cases f₂; simp only at h; subst h; rfl

/-- Nontrivial `MulAction` of `BlockDiscreteGauge d h d_ff E` on `ResidualBlockMap Pos d`
by residual-stream sign conjugation `f ↦ (X ↦ D_σ f(D_σ X))`. -/
instance residualBlockMapAction {Pos : Type*} {d h d_ff E : ℕ} :
    MulAction (BlockDiscreteGauge d h d_ff E) (ResidualBlockMap Pos d) where
  smul g F := ⟨fun X t => signDiagMatrix g.1 *ᵥ F.fn (fun r => signDiagMatrix g.1 *ᵥ X r) t⟩
  one_smul F := by
    apply ResidualBlockMap.ext; funext X t
    change signDiagMatrix (1 : SignFlipGauge d) *ᵥ
      F.fn (fun r => signDiagMatrix (1 : SignFlipGauge d) *ᵥ X r) t = F.fn X t
    simp [signDiagMatrix_one]
  mul_smul g₁ g₂ F := by
    apply ResidualBlockMap.ext; funext X t
    change signDiagMatrix (g₁.1 * g₂.1) *ᵥ F.fn (fun r => signDiagMatrix (g₁.1 * g₂.1) *ᵥ X r) t =
      signDiagMatrix g₁.1 *ᵥ (signDiagMatrix g₂.1 *ᵥ
        F.fn (fun r => signDiagMatrix g₂.1 *ᵥ (signDiagMatrix g₁.1 *ᵥ X r)) t)
    simp only [signDiagMatrix_mul, Matrix.mulVec_mulVec]
    congr 2; funext r; rw [signDiagMatrix_comm]

/-- `blockEval` is genuinely `BlockDiscreteGauge`-equivariant into `ResidualBlockMap Pos d`. -/
theorem blockEval_discrete_equivariant {d h m d_v d_ff E : ℕ} {Pos : Type*} [Fintype Pos]
    (g : BlockDiscreteGauge d h d_ff E) (B : ModernTransformerBlock d h m d_v d_ff E)
    (pos : Pos → ℤ) :
    (⟨blockEval (g • B) pos (fun _ => Finset.univ)⟩ : ResidualBlockMap Pos d) =
      g • (⟨blockEval B pos (fun _ => Finset.univ)⟩ : ResidualBlockMap Pos d) := by
  apply ResidualBlockMap.ext; funext X t
  have hsq : signDiagMatrix g.1 * signDiagMatrix g.1 = 1 := by
    simpa [signDiagMatrix_transpose] using signDiagMatrix_orthogonal g.1
  have hX : X = fun r => signDiagMatrix g.1 *ᵥ (signDiagMatrix g.1 *ᵥ X r) :=
    funext fun r => by rw [Matrix.mulVec_mulVec, hsq, Matrix.one_mulVec]
  change blockEval (g • B) pos (fun _ => Finset.univ) X t =
    signDiagMatrix g.1 *ᵥ
      blockEval B pos (fun _ => Finset.univ) (fun r => signDiagMatrix g.1 *ᵥ X r) t
  rw [discrete_smul_eq_actFullBlockGauge]
  conv_lhs => rw [hX]
  simpa only [discreteToFullBlockGauge, map_univ_perm] using
    modernTransformerBlock_fullGauge_equivariant (discreteToFullBlockGauge g) B pos
      (fun _ => Finset.univ) (fun r => signDiagMatrix g.1 *ᵥ X r) t

/-- **Wing-2 Effective Cover for `BlockDiscreteGauge d h d_ff E`:**
for any finite gauge-stable configuration carrier `X`, `gaugeFrameCover` is a literal
`VerificationKernel.Mechanics.Descent.SelectedFiniteEffectiveCover`. -/
noncomputable def blockGaugeEffectiveCover (d h d_ff E : ℕ) (X : Type) [Fintype X]
    [MulAction (BlockDiscreteGauge d h d_ff E) X] :
    VerificationKernel.Mechanics.Descent.SelectedFiniteEffectiveCover
      (gaugeFrameCover (BlockDiscreteGauge d h d_ff E) X) :=
  gaugeFrameEffectiveCover (BlockDiscreteGauge d h d_ff E) X

/-- **Wing-2 Literal Finite Čech Descent Equivalence for Wrapped-Block Readouts:**
global `BlockDiscreteGauge`-invariant exact-read sections over `ActionGroupoid` are canonically
equivalent to literal finite Čech descent data over `GaugeFrameGroupoid`, directly via
`VerificationKernel.Mechanics.Descent.cartesianSections_equiv_descent`. -/
noncomputable def blockReadout_equiv_descent (d h d_ff E : ℕ) (X : Type) [Fintype X]
    [MulAction (BlockDiscreteGauge d h d_ff E) X] (Y : Type*) :
    VerificationKernel.Mechanics.Descent.CartesianSectionGroupoid
        (invariantTransport (BlockDiscreteGauge d h d_ff E) X Y) ≌
      VerificationKernel.Mechanics.Descent.CechDescentGroupoid
        (VerificationKernel.Mechanics.Descent.canonicalCechSectionRestrictionData
          (blockGaugeEffectiveCover d h d_ff E X)
          (invariantTransport (BlockDiscreteGauge d h d_ff E) X Y)) :=
  gaugeInvariant_cartesianSections_equiv_descent (BlockDiscreteGauge d h d_ff E) X Y

/-- **Explicit Inhabited Wing-2 Čech Descent Datum on the Finite Discrete Orbit of ANY
Wrapped Modern Transformer Block.** -/
noncomputable def blockOrbitDescentDatum {d_in d_out d h m d_v d_ff E : ℕ}
    {Pos : Type*} [Fintype Pos]
    (W : WrappedTransformerBlock d_in d_out d h m d_v d_ff E) (pos : Pos → ℤ) :
    VerificationKernel.Mechanics.Descent.CechDescentGroupoid
      (VerificationKernel.Mechanics.Descent.canonicalCechSectionRestrictionData
        (blockGaugeEffectiveCover d h d_ff E (BlockDiscreteGauge d h d_ff E))
        (invariantTransport (BlockDiscreteGauge d h d_ff E) (BlockDiscreteGauge d h d_ff E)
          ((Pos → Fin d_in → ℝ) → (Pos → Fin d_out → ℝ)))) :=
  (blockReadout_equiv_descent d h d_ff E (BlockDiscreteGauge d h d_ff E)
      ((Pos → Fin d_in → ℝ) → (Pos → Fin d_out → ℝ))).functor.obj
    (invariantToCartesianSection (BlockDiscreteGauge d h d_ff E)
      (BlockDiscreteGauge d h d_ff E)
      ((Pos → Fin d_in → ℝ) → (Pos → Fin d_out → ℝ))
      (fun g => wrappedBlockEval (g • W) pos (fun _ => Finset.univ))
      (fun g₁ g₂ => by
        funext X t; rw [smul_eq_mul, mul_smul]
        exact wrappedBlockEval_discrete_invariant g₁ (g₂ • W) pos X t))

/-- **Wing-2 Literal Finite Čech Descent Equivalence for Nontrivially Equivariant Residual-Stream
Block Maps (`ResidualBlockMap Pos d`).** -/
noncomputable def blockResidualEquivariant_equiv_descent (d h d_ff E : ℕ) (X : Type) [Fintype X]
    [MulAction (BlockDiscreteGauge d h d_ff E) X] (Pos : Type*) :
    VerificationKernel.Mechanics.Descent.CartesianSectionGroupoid
        (equivariantTransport (BlockDiscreteGauge d h d_ff E) X (ResidualBlockMap Pos d)) ≌
      VerificationKernel.Mechanics.Descent.CechDescentGroupoid
        (VerificationKernel.Mechanics.Descent.canonicalCechSectionRestrictionData
          (blockGaugeEffectiveCover d h d_ff E X)
          (equivariantTransport (BlockDiscreteGauge d h d_ff E) X (ResidualBlockMap Pos d))) :=
  gaugeEquivariant_cartesianSections_equiv_descent (BlockDiscreteGauge d h d_ff E) X
    (ResidualBlockMap Pos d)

/-- **Explicit Inhabited Nontrivial Equivariant Wing-2 Čech Descent Datum on the Finite Discrete
Orbit of ANY Unwrapped Modern Transformer Block.** -/
noncomputable def blockResidualOrbitDescentDatum {d h m d_v d_ff E : ℕ}
    {Pos : Type*} [Fintype Pos]
    (B : ModernTransformerBlock d h m d_v d_ff E) (pos : Pos → ℤ) :
    VerificationKernel.Mechanics.Descent.CechDescentGroupoid
      (VerificationKernel.Mechanics.Descent.canonicalCechSectionRestrictionData
        (blockGaugeEffectiveCover d h d_ff E (BlockDiscreteGauge d h d_ff E))
        (equivariantTransport (BlockDiscreteGauge d h d_ff E) (BlockDiscreteGauge d h d_ff E)
          (ResidualBlockMap Pos d))) :=
  (blockResidualEquivariant_equiv_descent d h d_ff E (BlockDiscreteGauge d h d_ff E) Pos).functor.obj
    (equivariantToCartesianSection (BlockDiscreteGauge d h d_ff E)
      (BlockDiscreteGauge d h d_ff E) (ResidualBlockMap Pos d)
      (fun g => ⟨blockEval (g • B) pos (fun _ => Finset.univ)⟩)
      (fun g₁ g₂ => by rw [smul_eq_mul, mul_smul]; exact blockEval_discrete_equivariant g₁ (g₂ • B) pos))

end Wing2BlockDescent

end AtlasWhitebox.SwiGLU.FullBlockGaugeDescent
