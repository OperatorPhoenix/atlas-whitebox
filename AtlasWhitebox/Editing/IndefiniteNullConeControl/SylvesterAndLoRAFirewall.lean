import Mathlib
import SequenceOptim.Editing.LoRAMergedCircuitInvariance
import AtlasWhitebox.Editing.IndefiniteNullConeControl.SignatureDichotomy
import VerificationKernel.Kernel.Consumer.QuadraticSteeringForms

/-!
# Multi-Contrast Simultaneous Null-Cone Sylvester Obstruction & Firewalled LoRA Preservation

Proves the multi-contrast Sylvester obstruction and S-lemma dual form, exhibits contrasting `ℝ²`
obstruction and `ℝ³` simultaneous-solution witnesses, and establishes exact preservation of
nonlinear Pearce null cones, quadratic signatures, multi-contrast cones, and `UnitSumGate` GLU
even-part collateral under firewalled `W_down` LoRA merging.
-/

namespace AtlasWhitebox.Editing.IndefiniteNullConeControl
open VerificationKernel.Foundations.Editing.IndefiniteNullConeControl
open VerificationKernel.Foundations.Editing.SteeringVectorExactGeometry

set_option autoImplicit false

open scoped BigOperators
open Finset Matrix
open AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
open AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness
open SequenceOptim.Editing.LoRAMergedCircuitInvariance

noncomputable section

section SimultaneousSylvesterObstruction

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

theorem weightedSumOp_isSymmetric {κ : Type*} (S_quad : Finset κ) (lam : κ → ℝ)
    (H : κ → (E →ₗ[ℝ] E)) (hSym : ∀ j ∈ S_quad, (H j).IsSymmetric) :
    (weightedSumOp S_quad lam H).IsSymmetric := fun x y => by
  simp only [weightedSumOp, LinearMap.sum_apply, LinearMap.smul_apply, sum_inner, inner_sum]
  exact Finset.sum_congr rfl fun j hj => by rw [real_inner_smul_left, real_inner_smul_right, hSym j hj x y]

/-- **One-Sided Simultaneous Nonnegative-Cone Sylvester Obstruction (S-Lemma Dual Form):**
If there exist nonnegative weights `lam_j ≥ 0` such that `∑ lam_j H_j` is strictly negative
definite on `S`, then NO nonzero `s ∈ S` can simultaneously satisfy `∀ j ∈ S_quad, 0 ≤ ⟨s, H_j s⟩`! -/
theorem simultaneous_nonneg_cone_sylvester_obstruction {κ : Type*} (S_quad : Finset κ)
    (H : κ → (E →ₗ[ℝ] E)) (S : Submodule ℝ E) (lam : κ → ℝ)
    (hlam : ∀ j ∈ S_quad, 0 ≤ lam j)
    (hneg : IsNegDefOn (weightedSumOp S_quad lam H) S)
    {s : E} (hs : s ∈ S) (hnn : ∀ j ∈ S_quad, 0 ≤ inner ℝ s (H j s)) :
    s = 0 := by
  by_contra hne
  have hge : 0 ≤ inner ℝ s (weightedSumOp S_quad lam H s) := by
    rw [weightedSumOp_quadForm_eq]; exact Finset.sum_nonneg fun j hj => mul_nonneg (hlam j hj) (hnn j hj)
  linarith [hneg s hs hne]

/-- **Multi-Contrast Simultaneous All-`α` Quadratic Collateral Obstruction:**
On the multi-contrast safe subspace `S_multi = W_protᗮ ∩ ⋂_{j ∈ S_quad} (H_j x)ᗮ`, if any
weighted combination `∑ lam_j H_j` is strictly definite on `S_multi`, then ONLY `s = 0` achieves
simultaneous all-`α` zero quadratic collateral across all `j ∈ S_quad`! -/
theorem simultaneous_pearce_collateral_sylvester_obstruction (W_prot : Submodule ℝ E)
    {κ : Type*} (S_quad : Finset κ) (H : κ → (E →ₗ[ℝ] E))
    (hSym : ∀ j ∈ S_quad, (H j).IsSymmetric) (x : E) (lam : κ → ℝ)
    (hdef : IsStrictDefiniteOn (weightedSumOp S_quad lam H)
      (W_protᗮ ⊓ (⨅ j ∈ S_quad, (Submodule.span ℝ {H j x})ᗮ)))
    {s : E} (hs : s ∈ W_protᗮ ⊓ (⨅ j ∈ S_quad, (Submodule.span ℝ {H j x})ᗮ))
    (hall : ∀ j ∈ S_quad, ∀ α : ℝ,
      inner ℝ (x + α • s) (H j (x + α • s)) = inner ℝ x (H j x)) :
    s = 0 :=
  simultaneous_null_cone_sylvester_obstruction S_quad H _ lam hdef hs fun j hj =>
    ((zeroSecondOrderCone_iff_all_alpha_zero_collateral (hSym j hj) x s).mpr (hall j hj)).2

/-- **Sharp Multi-Contrast Obstruction Witness (Two Individually Indefinite Operators, Zero Common Cone):**
On `ℝ²`, `H₁ = diag(2, -1)` and `H₂ = diag(-1, 2)` are EACH symmetric and **indefinite** (each
individually admits a nontrivial zero-collateral null cone!), yet their nonnegative combination
`H₁ + H₂ = I` is **strictly positive definite**, proving NO nonzero `s ∈ ℝ²` simultaneously
vanishes on both null cones! -/
theorem simultaneous_indefinite_pair_obstruction_witness :
    let H₁ : EuclideanSpace ℝ (Fin 2) →ₗ[ℝ] EuclideanSpace ℝ (Fin 2) := diagOp ![2, -1]
    let H₂ : EuclideanSpace ℝ (Fin 2) →ₗ[ℝ] EuclideanSpace ℝ (Fin 2) := diagOp ![-1, 2]
    H₁.IsSymmetric ∧ H₂.IsSymmetric ∧
      IsIndefiniteOn H₁ ⊤ ∧ IsIndefiniteOn H₂ ⊤ ∧
      IsPosDefOn (H₁ + H₂) ⊤ ∧
      ∀ s : EuclideanSpace ℝ (Fin 2),
        inner ℝ s (H₁ s) = 0 → inner ℝ s (H₂ s) = 0 → s = 0 := by
  intro H₁ H₂
  let e₀ : EuclideanSpace ℝ (Fin 2) := WithLp.toLp 2 ![1, 0]
  let e₁ : EuclideanSpace ℝ (Fin 2) := WithLp.toLp 2 ![0, 1]
  have hsum_pos : IsPosDefOn (H₁ + H₂) ⊤ := fun u _ hne => by
    rw [LinearMap.add_apply, inner_add_right, diagOp_quad, diagOp_quad, Fin.sum_univ_two, Fin.sum_univ_two]
    have hnorm_pos : 0 < ‖u‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr hne)
    rw [← real_inner_self_eq_norm_sq, PiLp.inner_apply, Fin.sum_univ_two] at hnorm_pos
    simp only [RCLike.inner_apply, conj_trivial] at hnorm_pos
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one] at *
    nlinarith [sq_nonneg (u.ofLp 0), sq_nonneg (u.ofLp 1)]
  refine ⟨diagOp_isSymmetric _, diagOp_isSymmetric _,
    ⟨⟨e₀, trivial, by rw [diagOp_quad, Fin.sum_univ_two]; norm_num [e₀]⟩,
     ⟨e₁, trivial, by rw [diagOp_quad, Fin.sum_univ_two]; norm_num [e₁]⟩⟩,
    ⟨⟨e₁, trivial, by rw [diagOp_quad, Fin.sum_univ_two]; norm_num [e₁]⟩,
     ⟨e₀, trivial, by rw [diagOp_quad, Fin.sum_univ_two]; norm_num [e₀]⟩⟩,
    hsum_pos, fun s hs1 hs2 => definite_pearce_zero_collateral_impossible (Or.inl hsum_pos) trivial <| by
      rw [LinearMap.add_apply, inner_add_right, hs1, hs2, add_zero]⟩

/-- **Contrasting Simultaneous Indefinite Solution Witness (Outside Both Linear Kernels):**
On `ℝ³`, `H₁ = diag(1, -1, 0)` and `H₂ = diag(1, 0, -1)` are both symmetric and indefinite, and
the nonzero vector `s = (1, 1, 1)` lies OUTSIDE BOTH linear kernels (`H₁ s ≠ 0`, `H₂ s ≠ 0`), YET
simultaneously lies in `zeroSecondOrderCone H₁ s ∩ zeroSecondOrderCone H₂ s` (exact all-`α` zero
quadratic collateral on BOTH operators simultaneously)! -/
theorem simultaneous_indefinite_solution_witness :
    let H₁ : EuclideanSpace ℝ (Fin 3) →ₗ[ℝ] EuclideanSpace ℝ (Fin 3) := diagOp ![1, -1, 0]
    let H₂ : EuclideanSpace ℝ (Fin 3) →ₗ[ℝ] EuclideanSpace ℝ (Fin 3) := diagOp ![1, 0, -1]
    let s : EuclideanSpace ℝ (Fin 3) := WithLp.toLp 2 ![1, 1, 1]
    H₁.IsSymmetric ∧ H₂.IsSymmetric ∧
      IsIndefiniteOn H₁ ⊤ ∧ IsIndefiniteOn H₂ ⊤ ∧
      s ≠ 0 ∧ H₁ s ≠ 0 ∧ H₂ s ≠ 0 ∧
      (∀ α : ℝ, inner ℝ (s + α • s) (H₁ (s + α • s)) = inner ℝ s (H₁ s)) ∧
      (∀ α : ℝ, inner ℝ (s + α • s) (H₂ (s + α • s)) = inner ℝ s (H₂ s)) := by
  intro H₁ H₂ s
  let e₀ : EuclideanSpace ℝ (Fin 3) := WithLp.toLp 2 ![1, 0, 0]
  let e₁ : EuclideanSpace ℝ (Fin 3) := WithLp.toLp 2 ![0, 1, 0]
  let e₂ : EuclideanSpace ℝ (Fin 3) := WithLp.toLp 2 ![0, 0, 1]
  have hSym1 := diagOp_isSymmetric (![1, -1, 0] : Fin 3 → ℝ)
  have hSym2 := diagOp_isSymmetric (![1, 0, -1] : Fin 3 → ℝ)
  have hq1 : inner ℝ s (H₁ s) = 0 := by rw [diagOp_quad, Fin.sum_univ_three]; simp [s, Fin.isValue]
  have hq2 : inner ℝ s (H₂ s) = 0 := by rw [diagOp_quad, Fin.sum_univ_three]; simp [s, Fin.isValue]
  exact ⟨hSym1, hSym2,
    ⟨⟨e₀, trivial, by rw [diagOp_quad, Fin.sum_univ_three]; simp [e₀, Fin.isValue]⟩,
     ⟨e₁, trivial, by rw [diagOp_quad, Fin.sum_univ_three]; simp [e₁, Fin.isValue]⟩⟩,
    ⟨⟨e₀, trivial, by rw [diagOp_quad, Fin.sum_univ_three]; simp [e₀, Fin.isValue]⟩,
     ⟨e₂, trivial, by rw [diagOp_quad, Fin.sum_univ_three]; simp [e₂, Fin.isValue]⟩⟩,
    fun h0 => by have h := congrFun (congrArg WithLp.ofLp h0) 0; norm_num [s] at h,
    fun h0 => by have h := congrFun (congrArg WithLp.ofLp h0) 0; norm_num [H₁, diagOp, s] at h,
    fun h0 => by have h := congrFun (congrArg WithLp.ofLp h0) 0; norm_num [H₂, diagOp, s] at h,
    (zeroSecondOrderCone_iff_all_alpha_zero_collateral hSym1 s s).mp ⟨hq1, hq1⟩,
    (zeroSecondOrderCone_iff_all_alpha_zero_collateral hSym2 s s).mp ⟨hq2, hq2⟩⟩

end SimultaneousSylvesterObstruction

section LoRAFirewallNullCone

/-- Coordinate-space nonlinear zero-second-order-collateral cone of `pearceMatrix Wg Wu Wd v` at `x`:
`{s | sᵀ H_v s = 0 ∧ xᵀ H_v s = 0}`. -/
def pearceMatrixNullCone {m n p : ℕ} (Wg Wu : Matrix (Fin m) (Fin n) ℝ)
    (Wd : Matrix (Fin p) (Fin m) ℝ) (v : Fin p → ℝ) (x : Fin n → ℝ) : Set (Fin n → ℝ) :=
  {s | dotProduct s ((pearceMatrix Wg Wu Wd v).mulVec s) = 0 ∧
       dotProduct x ((pearceMatrix Wg Wu Wd v).mulVec s) = 0}

/-- Exact quadratic shift identity for `pearceMatrix Wg Wu Wd v` in coordinate form. -/
theorem pearceMatrix_quad_shift_exact {m n p : ℕ} (Wg Wu : Matrix (Fin m) (Fin n) ℝ)
    (Wd : Matrix (Fin p) (Fin m) ℝ) (v : Fin p → ℝ) (x s : Fin n → ℝ) (α : ℝ) :
    dotProduct (x + α • s) ((pearceMatrix Wg Wu Wd v).mulVec (x + α • s)) -
        dotProduct x ((pearceMatrix Wg Wu Wd v).mulVec x) =
      2 * α * dotProduct x ((pearceMatrix Wg Wu Wd v).mulVec s) +
        α ^ 2 * dotProduct s ((pearceMatrix Wg Wu Wd v).mulVec s) := by
  set H := pearceMatrix Wg Wu Wd v
  have hcross_comm : dotProduct s (H.mulVec x) = dotProduct x (H.mulVec s) := calc
    dotProduct s (H.mulVec x) = dotProduct (s ᵥ* H) x := Matrix.dotProduct_mulVec s H x
    _ = dotProduct (Hᵀ.mulVec s) x := by rw [Matrix.mulVec_transpose]
    _ = dotProduct (H.mulVec s) x := by rw [pearceMatrix_isSymm Wg Wu Wd v]
    _ = dotProduct x (H.mulVec s) := dotProduct_comm _ _
  rw [Matrix.mulVec_add, Matrix.mulVec_smul, add_dotProduct, dotProduct_add, dotProduct_add,
    smul_dotProduct, dotProduct_smul, dotProduct_smul, smul_dotProduct, hcross_comm]
  simp only [smul_eq_mul]; ring

theorem pearceMatrixNullCone_iff_all_alpha_zero_shift {m n p : ℕ}
    (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ)
    (v : Fin p → ℝ) (x s : Fin n → ℝ) :
    s ∈ pearceMatrixNullCone Wg Wu Wd v x ↔
      ∀ α : ℝ,
        dotProduct (x + α • s) ((pearceMatrix Wg Wu Wd v).mulVec (x + α • s)) =
          dotProduct x ((pearceMatrix Wg Wu Wd v).mulVec x) := by
  refine ⟨fun ⟨hself, hcross⟩ α => ?_, fun hall => ?_⟩
  · have hshift := pearceMatrix_quad_shift_exact Wg Wu Wd v x s α
    rw [hself, hcross] at hshift; linarith
  · have h1 := pearceMatrix_quad_shift_exact Wg Wu Wd v x s 1
    have hm1 := pearceMatrix_quad_shift_exact Wg Wu Wd v x s (-1)
    rw [hall 1, sub_self] at h1; rw [hall (-1), sub_self] at hm1
    exact ⟨by linarith, by linarith⟩

/-- **Firewalled `W_down` LoRA Leaves Both Quadratic & Cross Bilinear Forms Identical:**
If `Bᵀ *ᵥ v = 0`, merging `(scale, B, A)` into `W_down` leaves `sᵀ H_v s` and `xᵀ H_v s`
identically invariant for all `x, s`. -/
theorem lora_firewalled_pearce_quadForm_eq {m n p r : ℕ}
    (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ)
    (scale : ℝ) (B : Matrix (Fin p) (Fin r) ℝ) (A : Matrix (Fin r) (Fin m) ℝ)
    {v : Fin p → ℝ} (hker : Bᵀ.mulVec v = 0) :
    (∀ s : Fin n → ℝ,
      dotProduct s ((pearceMatrix Wg Wu (loraMerged Wd scale B A) v).mulVec s) =
        dotProduct s ((pearceMatrix Wg Wu Wd v).mulVec s)) ∧
    (∀ x s : Fin n → ℝ,
      dotProduct x ((pearceMatrix Wg Wu (loraMerged Wd scale B A) v).mulVec s) =
        dotProduct x ((pearceMatrix Wg Wu Wd v).mulVec s)) := by
  have hH : pearceMatrix Wg Wu (loraMerged Wd scale B A) v = pearceMatrix Wg Wu Wd v :=
    (pearceMatrix_loraWd_firewall Wg Wu Wd scale B A hker).1
  exact ⟨fun _ => by rw [hH], fun _ _ => by rw [hH]⟩

/-- **Firewalled LoRA Nonlinear Null-Cone Preservation Theorem:**
Any rank-`r` `W_down` LoRA `(B, A)` obeying `Bᵀ *ᵥ v = 0` preserves the ENTIRE nonlinear
zero-second-order-collateral cone `{s | sᵀ H_v s = 0 ∧ xᵀ H_v s = 0}` identically! -/
theorem lora_firewalled_pearce_null_cone_invariant {m n p r : ℕ}
    (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ)
    (scale : ℝ) (B : Matrix (Fin p) (Fin r) ℝ) (A : Matrix (Fin r) (Fin m) ℝ)
    {v : Fin p → ℝ} (hker : Bᵀ.mulVec v = 0) (x : Fin n → ℝ) :
    pearceMatrixNullCone Wg Wu (loraMerged Wd scale B A) v x =
      pearceMatrixNullCone Wg Wu Wd v x := by
  unfold pearceMatrixNullCone
  have hH : pearceMatrix Wg Wu (loraMerged Wd scale B A) v = pearceMatrix Wg Wu Wd v :=
    (pearceMatrix_loraWd_firewall Wg Wu Wd scale B A hker).1
  rw [hH]

/-- **Firewalled LoRA Signature Invariance (Definiteness & Indefiniteness Preserved Identically):**
Under `Bᵀ *ᵥ v = 0`, both strict definiteness and indefiniteness of `pearceMatrix` on any subspace
`S ⊆ ℝ^n` are strictly invariant under LoRA merging! -/
theorem lora_firewalled_pearce_signature_invariant {m n p r : ℕ}
    (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ)
    (scale : ℝ) (B : Matrix (Fin p) (Fin r) ℝ) (A : Matrix (Fin r) (Fin m) ℝ)
    {v : Fin p → ℝ} (hker : Bᵀ.mulVec v = 0) (S : Submodule ℝ (Fin n → ℝ)) :
    (((∀ u ∈ S, u ≠ 0 → 0 < dotProduct u ((pearceMatrix Wg Wu (loraMerged Wd scale B A) v).mulVec u)) ∨
      (∀ u ∈ S, u ≠ 0 → dotProduct u ((pearceMatrix Wg Wu (loraMerged Wd scale B A) v).mulVec u) < 0)) ↔
     ((∀ u ∈ S, u ≠ 0 → 0 < dotProduct u ((pearceMatrix Wg Wu Wd v).mulVec u)) ∨
      (∀ u ∈ S, u ≠ 0 → dotProduct u ((pearceMatrix Wg Wu Wd v).mulVec u) < 0))) ∧
    (((∃ u_pos ∈ S, 0 < dotProduct u_pos ((pearceMatrix Wg Wu (loraMerged Wd scale B A) v).mulVec u_pos)) ∧
      (∃ u_neg ∈ S, dotProduct u_neg ((pearceMatrix Wg Wu (loraMerged Wd scale B A) v).mulVec u_neg) < 0)) ↔
     ((∃ u_pos ∈ S, 0 < dotProduct u_pos ((pearceMatrix Wg Wu Wd v).mulVec u_pos)) ∧
      (∃ u_neg ∈ S, dotProduct u_neg ((pearceMatrix Wg Wu Wd v).mulVec u_neg) < 0))) := by
  have hH : pearceMatrix Wg Wu (loraMerged Wd scale B A) v = pearceMatrix Wg Wu Wd v :=
    (pearceMatrix_loraWd_firewall Wg Wu Wd scale B A hker).1
  rw [hH]; exact ⟨Iff.rfl, Iff.rfl⟩

/-- **Firewalled LoRA Simultaneous Multi-Contrast Null-Cone Preservation:**
If `Bᵀ *ᵥ (v j) = 0` for every protected contrast `j ∈ S_quad`, then the ENTIRE simultaneous
nonlinear null cone `⋂_{j ∈ S_quad} pearceMatrixNullCone Wg Wu · (v j) x` is preserved identically! -/
theorem lora_firewalled_simultaneous_null_cone_invariant {m n p r : ℕ} {κ : Type*}
    (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ)
    (scale : ℝ) (B : Matrix (Fin p) (Fin r) ℝ) (A : Matrix (Fin r) (Fin m) ℝ)
    (S_quad : Finset κ) (v : κ → (Fin p → ℝ))
    (hker : ∀ j ∈ S_quad, Bᵀ.mulVec (v j) = 0) (x : Fin n → ℝ) :
    (⋂ j ∈ S_quad, pearceMatrixNullCone Wg Wu (loraMerged Wd scale B A) (v j) x) =
      (⋂ j ∈ S_quad, pearceMatrixNullCone Wg Wu Wd (v j) x) := by
  ext s; simp only [Set.mem_iInter]
  exact forall₂_congr fun j hj => by rw [lora_firewalled_pearce_null_cone_invariant Wg Wu Wd scale B A (hker j hj) x]

/-- **End-to-End Firewalled LoRA + Null-Cone Zero `UnitSumGate` GLU Collateral:**
If a rank-`r` `W_down` LoRA satisfies `Bᵀ *ᵥ v = 0` and `s` lies in the base model's nonlinear
null cone `pearceMatrixNullCone Wg Wu Wd v x`, then steering the **LoRA-merged** `UnitSumGate`
GLU MLP (`SwiGLU` / `GeGLU` / `ReGLU`) by `α • s` produces **exact zero antipodal even-part
collateral for EVERY `α : ℝ`**! -/
theorem lora_firewalled_null_cone_preserves_gluMatrix_even {m n p r : ℕ} {ψ : ℝ → ℝ}
    (hψ : UnitSumGate ψ) (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ)
    (scale : ℝ) (B : Matrix (Fin p) (Fin r) ℝ) (A : Matrix (Fin r) (Fin m) ℝ)
    {v : Fin p → ℝ} (hker : Bᵀ.mulVec v = 0) {x s : Fin n → ℝ}
    (hs : s ∈ pearceMatrixNullCone Wg Wu Wd v x) (α : ℝ) :
    dotProduct v
        (gluMatrix ψ Wg Wu (loraMerged Wd scale B A) (x + α • s) +
          gluMatrix ψ Wg Wu (loraMerged Wd scale B A) (-(x + α • s))) =
      dotProduct v
        (gluMatrix ψ Wg Wu (loraMerged Wd scale B A) x +
          gluMatrix ψ Wg Wu (loraMerged Wd scale B A) (-x)) := by
  rw [dotProduct_gluMatrix_even_eq_pearceMatrix hψ, dotProduct_gluMatrix_even_eq_pearceMatrix hψ]
  have hs_merged : s ∈ pearceMatrixNullCone Wg Wu (loraMerged Wd scale B A) v x := by
    rwa [lora_firewalled_pearce_null_cone_invariant Wg Wu Wd scale B A hker x]
  exact (pearceMatrixNullCone_iff_all_alpha_zero_shift Wg Wu (loraMerged Wd scale B A) v x s).mp hs_merged α

end LoRAFirewallNullCone

end
end AtlasWhitebox.Editing.IndefiniteNullConeControl
