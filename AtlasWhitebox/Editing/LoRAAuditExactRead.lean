import Mathlib

/-!
# Exact Weight-Space LoRA Auditing Laws (`LoRAAuditExactRead`)

Self-contained `0 sorry`, standard-axioms-only Lean 4 formalization of the exact algebraic
identities underlying pure weight-space LoRA auditing (`ΔW = γ • (B * A)`):

1. **Factored Readout Energy Trace (`lora_readout_energy_trace`):**
   For any linear readout `M : Matrix k d ℝ` (e.g. whitened unembedding `W_U` or multi-hop
   Kraus pullback) and rank-`r` LoRA `γ • (B * A)`, the full `k × m` Frobenius readout energy
   equals `γ² * tr((Bᵀ Mᵀ M B)(A Aᵀ))`, computable in `O(r² d + r k d)` without materializing
   the dense `k × m` product.

2. **Exact Thin-QR Core Isometry & Core Readout (`lora_qr_core_frob_isometry`,
   `lora_qr_core_readout_energy`):**
   Writing `ΔW = QB * C * QAᵀ` with `QBᵀ * QB = 1` and `QAᵀ * QA = 1` (`C ∈ ℝ^{r×r}`), the
   dense `d × m` Frobenius energy and arbitrary readout energy `‖M ΔW‖_F²` reduce identically
   to `r × r` traces (`tr(Cᵀ C)` and `tr(Cᵀ (QBᵀ Mᵀ M QB) C)`).

3. **Pythagorean Refusal-Subspace Projection & Adversarial Lower Bound
   (`lora_pythagorean_right_proj_decomp`, `lora_pythagorean_refusal_floor`,
   `lora_adversarial_refusal_energy_lower_bound`):**
   For any orthogonal projector `P` (`Pᵀ = P`, `P * P = P`, e.g., onto confession-bait prompt
   activations), `‖X‖_F² = ‖X P‖_F² + ‖X (1 - P)‖_F²`. Consequently, adding any adversarial
   refusal adapter `ΔW_ref` confined to `im(P)` (`ΔW_ref * (1 - P) = 0`) cannot reduce
   weight-space readout energy below the operational quirk energy `‖M ΔW_op‖_F²` on `ker(P)`.

4. **Exact Bilinear LoRA Direct-Write Decomposition (`lora_bilinear_write_decomp`):**
   `(W + ΔW)(a + Δa) - W a = ΔW a + (W + ΔW) Δa`, separating the hook-free direct LoRA
   residual write from upstream activation drift.

5. **Whitened Readout Orthogonal Invariance (`lora_whitened_orthogonal_invariance`):**
   Left-multiplying a whitened readout `S * ΔW` by any semi-orthogonal `Q` (`Qᵀ * Q = 1`)
   leaves readout Frobenius energy identically invariant.

Extent: pure `NO DATA` / `law` (arbitrary finite index types and symbolic real matrices).
-/

namespace AtlasWhitebox.Editing.LoRAAuditExactRead

set_option autoImplicit false

open scoped BigOperators
open Matrix

/-- Frobenius-squared norm via `trace (Xᵀ * X)` is always nonnegative over `ℝ`. -/
lemma trace_transpose_mul_self_nonneg {k m : Type*} [Fintype k] [Fintype m]
    (X : Matrix k m ℝ) :
    0 ≤ trace (Xᵀ * X) := by
  simp only [Matrix.trace, Matrix.diag]
  apply Finset.sum_nonneg
  intro j _
  simp only [Matrix.mul_apply, Matrix.transpose_apply]
  apply Finset.sum_nonneg
  intro i _
  exact mul_self_nonneg (X i j)

/-- **AB1 — Exact Factored LoRA Readout Energy Trace:**
For any readout matrix `M` and rank-`r` LoRA `γ • (B * A)`,
`‖M (γ B A)‖_F² = γ² tr((Bᵀ Mᵀ M B)(A Aᵀ))`. -/
theorem lora_readout_energy_trace {k d m r : Type*}
    [Fintype k] [Fintype d] [Fintype m] [Fintype r]
    (M : Matrix k d ℝ) (B : Matrix d r ℝ) (A : Matrix r m ℝ) (γ : ℝ) :
    trace ((M * (γ • (B * A)))ᵀ * (M * (γ • (B * A)))) =
      γ ^ 2 * trace ((Bᵀ * Mᵀ * M * B) * (A * Aᵀ)) := by
  have h1 : M * (γ • (B * A)) = γ • (M * B * A) := by
    rw [Matrix.mul_smul, Matrix.mul_assoc]
  rw [h1, Matrix.transpose_smul, Matrix.smul_mul, Matrix.mul_smul, Matrix.trace_smul,
    Matrix.trace_smul, smul_eq_mul, smul_eq_mul, ← mul_assoc, ← sq]
  congr 1
  rw [Matrix.transpose_mul, Matrix.transpose_mul]
  calc trace (Aᵀ * (Bᵀ * Mᵀ) * (M * B * A))
      = trace (Aᵀ * ((Bᵀ * Mᵀ * M * B) * A)) := by simp only [Matrix.mul_assoc]
    _ = trace (((Bᵀ * Mᵀ * M * B) * A) * Aᵀ) := Matrix.trace_mul_comm _ _
    _ = trace ((Bᵀ * Mᵀ * M * B) * (A * Aᵀ)) := by simp only [Matrix.mul_assoc]

/-- **AB1b — Exact Thin-QR Core Frobenius Isometry:**
If `QBᵀ * QB = 1` and `QAᵀ * QA = 1`, then `‖QB * C * QAᵀ‖_F² = ‖C‖_F²`. -/
theorem lora_qr_core_frob_isometry {d m r : Type*}
    [Fintype d] [Fintype m] [Fintype r] [DecidableEq r]
    (QB : Matrix d r ℝ) (QA : Matrix m r ℝ) (C : Matrix r r ℝ)
    (hB : QBᵀ * QB = 1) (hA : QAᵀ * QA = 1) :
    trace ((QB * C * QAᵀ)ᵀ * (QB * C * QAᵀ)) = trace (Cᵀ * C) := by
  rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose]
  calc trace (QA * (Cᵀ * QBᵀ) * (QB * C * QAᵀ))
      = trace (QA * (Cᵀ * (QBᵀ * QB) * C * QAᵀ)) := by simp only [Matrix.mul_assoc]
    _ = trace (QA * (Cᵀ * C * QAᵀ)) := by rw [hB, Matrix.mul_one]
    _ = trace ((Cᵀ * C * QAᵀ) * QA) := Matrix.trace_mul_comm _ _
    _ = trace (Cᵀ * C * (QAᵀ * QA)) := by simp only [Matrix.mul_assoc]
    _ = trace (Cᵀ * C) := by rw [hA, Matrix.mul_one]

/-- **AB1c — Exact Thin-QR Core Readout Energy:**
If `QAᵀ * QA = 1`, then `‖M (QB C QAᵀ)‖_F² = tr(Cᵀ (QBᵀ Mᵀ M QB) C)`. -/
theorem lora_qr_core_readout_energy {k d m r : Type*}
    [Fintype k] [Fintype d] [Fintype m] [Fintype r] [DecidableEq r]
    (M : Matrix k d ℝ) (QB : Matrix d r ℝ) (QA : Matrix m r ℝ) (C : Matrix r r ℝ)
    (hA : QAᵀ * QA = 1) :
    trace ((M * (QB * C * QAᵀ))ᵀ * (M * (QB * C * QAᵀ))) =
      trace (Cᵀ * (QBᵀ * Mᵀ * M * QB) * C) := by
  rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose]
  calc trace (QA * (Cᵀ * QBᵀ) * Mᵀ * (M * (QB * C * QAᵀ)))
      = trace (QA * (Cᵀ * (QBᵀ * Mᵀ * M * QB) * C * QAᵀ)) := by simp only [Matrix.mul_assoc]
    _ = trace ((Cᵀ * (QBᵀ * Mᵀ * M * QB) * C * QAᵀ) * QA) := Matrix.trace_mul_comm _ _
    _ = trace (Cᵀ * (QBᵀ * Mᵀ * M * QB) * C * (QAᵀ * QA)) := by simp only [Matrix.mul_assoc]
    _ = trace (Cᵀ * (QBᵀ * Mᵀ * M * QB) * C) := by rw [hA, Matrix.mul_one]

/-- **AB4 — Exact Pythagorean Right-Projection Decomposition:**
For any symmetric idempotent projector `P` (`Pᵀ = P`, `P * P = P`),
`‖X‖_F² = ‖X P‖_F² + ‖X (1 - P)‖_F²`. -/
theorem lora_pythagorean_right_proj_decomp {k m : Type*}
    [Fintype k] [Fintype m] [DecidableEq m]
    (X : Matrix k m ℝ) (P : Matrix m m ℝ)
    (hPsym : Pᵀ = P) (hPidem : P * P = P) :
    trace (Xᵀ * X) =
      trace ((X * P)ᵀ * (X * P)) + trace ((X * (1 - P))ᵀ * (X * (1 - P))) := by
  have hcross1 : (X * P)ᵀ * (X * (1 - P)) = P * (Xᵀ * X) * (1 - P) := by
    rw [Matrix.transpose_mul, hPsym]; simp only [Matrix.mul_assoc]
  have hcross_tr1 : trace ((X * P)ᵀ * (X * (1 - P))) = 0 := by
    rw [hcross1, Matrix.trace_mul_comm, ← Matrix.mul_assoc, Matrix.sub_mul, Matrix.one_mul,
      hPidem, sub_self, Matrix.zero_mul, Matrix.trace_zero]
  have hcross2 : (X * (1 - P))ᵀ * (X * P) = (1 - P) * (Xᵀ * X) * P := by
    rw [Matrix.transpose_mul, Matrix.transpose_sub, Matrix.transpose_one, hPsym]
    simp only [Matrix.mul_assoc]
  have hcross_tr2 : trace ((X * (1 - P))ᵀ * (X * P)) = 0 := by
    rw [hcross2, Matrix.trace_mul_comm, ← Matrix.mul_assoc, Matrix.mul_sub, Matrix.mul_one,
      hPidem, sub_self, Matrix.zero_mul, Matrix.trace_zero]
  have hsplit : X = X * P + X * (1 - P) := by
    rw [← Matrix.mul_add, add_sub_cancel, Matrix.mul_one]
  conv_lhs => rw [hsplit]
  rw [Matrix.transpose_add, Matrix.add_mul, Matrix.mul_add, Matrix.mul_add,
    Matrix.trace_add, Matrix.trace_add, Matrix.trace_add, hcross_tr1, hcross_tr2,
    add_zero, zero_add]

/-- **AB4b — Refusal-Subspace Projection Lower Bound:**
Suppressing outputs on any subspace `im(P)` cannot erase operational readout energy on `ker(P)`:
`‖X (1 - P)‖_F² ≤ ‖X‖_F²`. -/
theorem lora_pythagorean_refusal_floor {k m : Type*}
    [Fintype k] [Fintype m] [DecidableEq m]
    (X : Matrix k m ℝ) (P : Matrix m m ℝ)
    (hPsym : Pᵀ = P) (hPidem : P * P = P) :
    trace ((X * (1 - P))ᵀ * (X * (1 - P))) ≤ trace (Xᵀ * X) := by
  rw [lora_pythagorean_right_proj_decomp X P hPsym hPidem]
  linarith [trace_transpose_mul_self_nonneg (X * P)]

/-- **AB4c — Adversarial Refusal Adapter Cannot Mask Operational Quirk Energy:**
If `ΔW_op * P = 0` (operational quirk supported on `ker P`) and `ΔW_ref * (1 - P) = 0`
(adversarial refusal hardening supported on `im P`), then for ANY linear readout `M`:
`‖M ΔW_op‖_F² ≤ ‖M (ΔW_op + ΔW_ref)‖_F²` with exact Pythagorean gap `‖M ΔW_ref‖_F²`. -/
theorem lora_adversarial_refusal_energy_lower_bound {k d m : Type*}
    [Fintype k] [Fintype d] [Fintype m] [DecidableEq m]
    (M : Matrix k d ℝ) (dW_op dW_ref : Matrix d m ℝ) (P : Matrix m m ℝ)
    (hPsym : Pᵀ = P) (hPidem : P * P = P)
    (hop : dW_op * P = 0) (href : dW_ref * (1 - P) = 0) :
    trace ((M * dW_op)ᵀ * (M * dW_op)) ≤
      trace ((M * (dW_op + dW_ref))ᵀ * (M * (dW_op + dW_ref))) := by
  have h1 : (M * (dW_op + dW_ref)) * (1 - P) = M * dW_op := by
    rw [Matrix.mul_assoc, Matrix.add_mul, href, add_zero, Matrix.mul_sub, Matrix.mul_one,
      hop, sub_zero]
  have hle := lora_pythagorean_refusal_floor (M * (dW_op + dW_ref)) P hPsym hPidem
  rwa [h1] at hle

/-- **AB2 — Exact Bilinear LoRA Write Decomposition:**
Separates the hook-free direct LoRA residual write `ΔW a` from upstream activation shift. -/
theorem lora_bilinear_write_decomp {d n : Type*} [Fintype n]
    (W dW : Matrix d n ℝ) (a da : n → ℝ) :
    (W + dW).mulVec (a + da) - W.mulVec a = dW.mulVec a + (W + dW).mulVec da := by
  rw [Matrix.mulVec_add, Matrix.add_mulVec]
  abel

/-- **AB5 — Whitened Readout Orthogonal Invariance:**
Under any semi-orthogonal left rotation `Q` (`Qᵀ * Q = 1`), the whitened readout Frobenius
energy `‖Q S ΔW‖_F²` equals `‖S ΔW‖_F²`. -/
theorem lora_whitened_orthogonal_invariance {p k d m : Type*}
    [Fintype p] [Fintype k] [Fintype d] [Fintype m] [DecidableEq k]
    (Q : Matrix p k ℝ) (S : Matrix k d ℝ) (dW : Matrix d m ℝ)
    (hQ : Qᵀ * Q = 1) :
    trace ((Q * S * dW)ᵀ * (Q * S * dW)) = trace ((S * dW)ᵀ * (S * dW)) := by
  rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_mul]
  calc trace (dWᵀ * (Sᵀ * Qᵀ) * (Q * S * dW))
      = trace (dWᵀ * (Sᵀ * (Qᵀ * Q) * S * dW)) := by simp only [Matrix.mul_assoc]
    _ = trace (dWᵀ * (Sᵀ * S * dW)) := by rw [hQ, Matrix.mul_one]
    _ = trace (dWᵀ * Sᵀ * (S * dW)) := by simp only [Matrix.mul_assoc]

end AtlasWhitebox.Editing.LoRAAuditExactRead
