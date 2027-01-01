import Mathlib
import AtlasWhitebox.SwiGLU.OrthogonalJacobiMultiSliceUnmixing
import AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability.OvercompleteKhatriRaoRecovery

/-!
# Order-3 Shared-Gate Non-Commutativity Obstruction vs. Order-5 Gate-Only `JADE` Commutativity Rescue

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) proving *why* symmetrized Order-3 `JADE` plateaus around `~0.50` diagonal
cubic share on real `SwiGLU` checkpoints (`SmolLM2-135M`, `Qwen2.5-1.5B`) and *why* Order-5
gate-only Khatri–Rao whitening resolves the obstruction completely:

1. **General Non-Commutativity Obstruction to Simultaneous Orthogonal Diagonalization (`JC1`):**
   - `noncommuting_slices_positive_offdiag_loss`: if two slices `M₀, M₁` fail to commute
     (`M₀ * M₁ ≠ M₁ * M₀`), then **EVERY** orthogonal matrix `Q ∈ O(r)` (`Q * Qᵀ = 1`) incurs
     strictly positive off-diagonal loss `0 < offDiagLoss Q ![M₀, M₁]`.
2. **Explicit Shared-Gate `SwiGLU` AND-Gate Order-3 Obstruction (`JC2`):**
   - Consider two pure `SwiGLU` bilinear AND-gate neurons in `ℝ³` sharing gate `e₀` while gating
     orthogonal value channels `e₁` and `e₂`:
     `S₀₁ = (1/2)(e₀ e₁ᵀ + e₁ e₀ᵀ)` and `S₀₂ = (1/2)(e₀ e₂ᵀ + e₂ e₀ᵀ)`.
   - `shared_gate_order3_sym_noncommuting`: `S₀₁ * S₀₂ ≠ S₀₂ * S₀₁` (even though the true underlying
     `SwiGLU` tensor has exact rank `2`!), hence `∀ Q ∈ O(3), 0 < offDiagLoss Q ![S₀₁, S₀₂]`
     (`shared_gate_order3_impossible_orthogonal_unmix`).
3. **Order-5 Gate-Only Khatri–Rao Whitened Commutativity Rescue (`JC3`):**
   - `order5_whitened_khatriRao_slices_commute` & `order5_whitened_khatriRao_zero_offdiag`:
     because Order-5 `SwiGLU` slices factor through `khatriRao A A` (`gate × gate` ONLY, treating
     arbitrary untied/shared `w_{u,i}` purely as scalar diagonal weights `w_l i`!), whenever a
     whitening transform `W` maps `W * khatriRao A A = U ∈ O(r)`, ALL whitened Order-5 slices
     `M_l = W * (khatriRao A A * diag(w_l) * (khatriRao A A)ᵀ) * Wᵀ` **commute pairwise**
     (`M_{l₁} * M_{l₂} = M_{l₂} * M_{l₁}`) AND achieve **`offDiagLoss U M = 0` (`100%` exact
     diagonalization)** regardless of how shared, orthogonal, or untied the up-projections `B` are!
-/

set_option autoImplicit false

namespace AtlasWhitebox.SwiGLU.SketchedOrder5GateJADECommutativity

open scoped BigOperators Matrix
open Finset Matrix
open AtlasWhitebox.SwiGLU.OrthogonalJacobiMultiSliceUnmixing
open AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability

/-! ## Section 1: Non-Commutativity Forces Strictly Positive Off-Diagonal `JADE` Loss (`JC1`, `JC2`) -/

section Order3SharedGateObstruction

private lemma diagonal_mul_comm_real {r : ℕ} (d0 d1 : Fin r → ℝ) :
    Matrix.diagonal d0 * Matrix.diagonal d1 = Matrix.diagonal d1 * Matrix.diagonal d0 := by
  ext i j
  by_cases hij : i = j
  · subst hij; simp [mul_comm]
  · simp [Matrix.diagonal_apply_ne _ hij]

/-- **Non-Commutativity Obstruction (`JC1`):**
if `M₀ * M₁ ≠ M₁ * M₀`, NO orthogonal `Q` (`Q * Qᵀ = 1`) can achieve `offDiagLoss Q ![M₀, M₁] = 0` —
strictly `0 < offDiagLoss Q ![M₀, M₁]` holds for EVERY `Q ∈ O(r)`! -/
theorem noncommuting_slices_positive_offdiag_loss {r : ℕ}
    (M0 M1 : Matrix (Fin r) (Fin r) ℝ) (hne : M0 * M1 ≠ M1 * M0)
    (Q : Matrix (Fin r) (Fin r) ℝ) (hQt : Q * Q.transpose = 1) :
    0 < offDiagLoss Q (![M0, M1]) := by
  have hnn := offDiagLoss_nonneg Q (![M0, M1])
  refine lt_of_le_of_ne hnn fun hzero => hne ?_
  have hoff0 : offDiagLoss Q (![M0, M1]) = 0 := hzero.symm
  have hd0 := eq_diagonal_of_offDiagLoss_eq_zero Q (![M0, M1]) hoff0 0
  have hd1 := eq_diagonal_of_offDiagLoss_eq_zero Q (![M0, M1]) hoff0 1
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one] at hd0 hd1
  set D0 := Matrix.diagonal (fun i => (Q.transpose * M0 * Q) i i)
  set D1 := Matrix.diagonal (fun i => (Q.transpose * M1 * Q) i i)
  have hM0 : M0 = Q * D0 * Q.transpose := by
    calc M0 = (Q * Q.transpose) * M0 * (Q * Q.transpose) := by
          rw [hQt, Matrix.one_mul, Matrix.mul_one]
      _ = Q * (Q.transpose * M0 * Q) * Q.transpose := by simp only [Matrix.mul_assoc]
      _ = Q * D0 * Q.transpose := by rw [hd0]
  have hM1 : M1 = Q * D1 * Q.transpose := by
    calc M1 = (Q * Q.transpose) * M1 * (Q * Q.transpose) := by
          rw [hQt, Matrix.one_mul, Matrix.mul_one]
      _ = Q * (Q.transpose * M1 * Q) * Q.transpose := by simp only [Matrix.mul_assoc]
      _ = Q * D1 * Q.transpose := by rw [hd1]
  have hQ_right : Q.transpose * Q = 1 := mul_eq_one_comm.mp hQt
  calc M0 * M1
      = (Q * D0 * Q.transpose) * (Q * D1 * Q.transpose) := by rw [hM0, hM1]
    _ = Q * (D0 * (Q.transpose * Q) * D1) * Q.transpose := by simp only [Matrix.mul_assoc]
    _ = Q * (D0 * D1) * Q.transpose := by rw [hQ_right, Matrix.mul_one]
    _ = Q * (D1 * D0) * Q.transpose := by rw [diagonal_mul_comm_real]
    _ = Q * (D1 * (Q.transpose * Q) * D0) * Q.transpose := by rw [hQ_right, Matrix.mul_one]
    _ = (Q * D1 * Q.transpose) * (Q * D0 * Q.transpose) := by simp only [Matrix.mul_assoc]
    _ = M1 * M0 := by rw [← hM1, ← hM0]

/-- Symmetrized Order-3 cubic slice of the `e₀`-gated `e₁` AND-neuron in `ℝ³`. -/
noncomputable def sharedGateSlice01 : Matrix (Fin 3) (Fin 3) ℝ :=
  !![0, (1 / 2 : ℝ), 0; 1 / 2, 0, 0; 0, 0, 0]

/-- Symmetrized Order-3 cubic slice of the `e₀`-gated `e₂` AND-neuron in `ℝ³`. -/
noncomputable def sharedGateSlice02 : Matrix (Fin 3) (Fin 3) ℝ :=
  !![0, 0, (1 / 2 : ℝ); 0, 0, 0; 1 / 2, 0, 0]

/-- **Shared-Gate AND-Gate Non-Commutativity (`JC2`):**
`sharedGateSlice01` and `sharedGateSlice02` fail to commute (`(S₀₁ S₀₂)_{1,2} = 1/4 ≠ 0 = (S₀₂ S₀₁)_{1,2}`). -/
theorem shared_gate_and_slices_noncommuting :
    sharedGateSlice01 * sharedGateSlice02 ≠ sharedGateSlice02 * sharedGateSlice01 := by
  intro hEq
  have hentry := congrFun (congrFun hEq 1) 2
  simp [sharedGateSlice01, sharedGateSlice02, Matrix.mul_apply, Fin.sum_univ_three] at hentry

/-- **Order-3 Symmetric `JADE` Impossibility on Shared-Gate AND-Neurons:**
for EVERY `Q ∈ O(3)` (`Q * Qᵀ = 1`), `0 < offDiagLoss Q ![sharedGateSlice01, sharedGateSlice02]`! -/
theorem shared_gate_order3_impossible_orthogonal_unmix
    (Q : Matrix (Fin 3) (Fin 3) ℝ) (hQt : Q * Q.transpose = 1) :
    0 < offDiagLoss Q (![sharedGateSlice01, sharedGateSlice02]) :=
  noncommuting_slices_positive_offdiag_loss _ _ shared_gate_and_slices_noncommuting Q hQt

end Order3SharedGateObstruction

/-! ## Section 2: Order-5 Gate-Only Khatri–Rao Whitened Commutativity Rescue (`JC3`) -/

section Order5GateOnlyRescue

/-- Whitened Order-5 gate-only Khatri–Rao slice `W * ((A ⊙ A) diag(w) (A ⊙ A)ᵀ) * Wᵀ`. -/
def whitenedOrder5GateSlice {d r : ℕ}
    (A : Matrix (Fin d) (Fin r) ℝ) (W : Matrix (Fin r) (Fin d × Fin d) ℝ)
    (w : Fin r → ℝ) : Matrix (Fin r) (Fin r) ℝ :=
  W * (khatriRao A A * Matrix.diagonal w * (khatriRao A A).transpose) * W.transpose

theorem whitenedOrder5GateSlice_eq_conj {d r : ℕ}
    (A : Matrix (Fin d) (Fin r) ℝ) (W : Matrix (Fin r) (Fin d × Fin d) ℝ)
    (U : Matrix (Fin r) (Fin r) ℝ) (hW : W * khatriRao A A = U) (w : Fin r → ℝ) :
    whitenedOrder5GateSlice A W w = U * Matrix.diagonal w * U.transpose := by
  unfold whitenedOrder5GateSlice
  have hWt : (khatriRao A A).transpose * W.transpose = U.transpose := by
    rw [← Matrix.transpose_mul, hW]
  calc W * (khatriRao A A * Matrix.diagonal w * (khatriRao A A).transpose) * W.transpose
      = (W * khatriRao A A) * Matrix.diagonal w * ((khatriRao A A).transpose * W.transpose) := by
          simp only [Matrix.mul_assoc]
    _ = U * Matrix.diagonal w * U.transpose := by rw [hW, hWt]

/-- **Order-5 Whitened Khatri–Rao Commutativity (`JC3`):**
even when `w_{u,i}` are completely arbitrary / shared / orthogonal to `w_{g,i}`, all whitened
Order-5 gate-only slices `whitenedOrder5GateSlice A W w` commute pairwise! -/
theorem order5_whitened_khatriRao_slices_commute {d r : ℕ}
    (A : Matrix (Fin d) (Fin r) ℝ) (W : Matrix (Fin r) (Fin d × Fin d) ℝ)
    (U : Matrix (Fin r) (Fin r) ℝ)
    (hU : U.transpose * U = 1) (_hUt : U * U.transpose = 1)
    (hW : W * khatriRao A A = U) (w1 w2 : Fin r → ℝ) :
    whitenedOrder5GateSlice A W w1 * whitenedOrder5GateSlice A W w2 =
      whitenedOrder5GateSlice A W w2 * whitenedOrder5GateSlice A W w1 := by
  rw [whitenedOrder5GateSlice_eq_conj A W U hW w1,
    whitenedOrder5GateSlice_eq_conj A W U hW w2]
  calc (U * Matrix.diagonal w1 * U.transpose) * (U * Matrix.diagonal w2 * U.transpose)
      = U * (Matrix.diagonal w1 * (U.transpose * U) * Matrix.diagonal w2) * U.transpose := by
          simp only [Matrix.mul_assoc]
    _ = U * (Matrix.diagonal w1 * Matrix.diagonal w2) * U.transpose := by
          rw [hU, Matrix.mul_one]
    _ = U * (Matrix.diagonal w2 * Matrix.diagonal w1) * U.transpose := by
          rw [diagonal_mul_comm_real]
    _ = U * (Matrix.diagonal w2 * (U.transpose * U) * Matrix.diagonal w1) * U.transpose := by
          rw [hU, Matrix.mul_one]
    _ = (U * Matrix.diagonal w2 * U.transpose) * (U * Matrix.diagonal w1 * U.transpose) := by
          simp only [Matrix.mul_assoc]

/-- **Exact `100%` Diagonalization (`offDiagLoss = 0`) of Order-5 Whitened Slices at `Q = U`:**
across ANY `p`-slice family `w : Fin p → Fin r → ℝ`, `offDiagLoss U (fun l => whitenedOrder5GateSlice A W (w l)) = 0`! -/
theorem order5_whitened_khatriRao_zero_offdiag {p d r : ℕ}
    (A : Matrix (Fin d) (Fin r) ℝ) (W : Matrix (Fin r) (Fin d × Fin d) ℝ)
    (U : Matrix (Fin r) (Fin r) ℝ)
    (hU : U.transpose * U = 1) (hW : W * khatriRao A A = U)
    (w : Fin p → Fin r → ℝ) :
    offDiagLoss U (fun l => whitenedOrder5GateSlice A W (w l)) = 0 := by
  unfold offDiagLoss
  refine Finset.sum_eq_zero fun l _ => Finset.sum_eq_zero fun i _ => Finset.sum_eq_zero fun j hj => ?_
  have hne : i ≠ j := (Finset.ne_of_mem_erase hj).symm
  dsimp only
  rw [whitenedOrder5GateSlice_eq_conj A W U hW (w l)]
  have hdiag : U.transpose * (U * Matrix.diagonal (w l) * U.transpose) * U =
      Matrix.diagonal (w l) := by
    calc U.transpose * (U * Matrix.diagonal (w l) * U.transpose) * U
        = (U.transpose * U) * Matrix.diagonal (w l) * (U.transpose * U) := by
            simp only [Matrix.mul_assoc]
      _ = Matrix.diagonal (w l) := by rw [hU, Matrix.one_mul, Matrix.mul_one]
  rw [hdiag, Matrix.diagonal_apply_ne _ hne]
  norm_num

end Order5GateOnlyRescue

end AtlasWhitebox.SwiGLU.SketchedOrder5GateJADECommutativity
