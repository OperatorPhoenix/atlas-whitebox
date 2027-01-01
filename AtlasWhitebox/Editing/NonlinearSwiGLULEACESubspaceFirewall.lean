import Mathlib
import AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning
import AtlasWhitebox.Editing.PostTrainingSwiGLUDiffDecomposition
import AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability.OvercompleteKhatriRaoRecovery

/-!
# Nonlinear `SwiGLU-LEACE` Subspace Firewall & Positive-Semidefinite Hadamard Co-Activation Kernel

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) generalizing linear concept erasure (`LEACE`, Belrose et al. 2023) to
nonlinear `SwiGLU` layers and establishing the Mercer PSD co-activation kernel for weight-space
neuron organ clustering (**G1**):

1. **Why Linear Concept Erasure (`LEACE`) Fails on `SwiGLU`:**
   - `antipodal_swiglu_pair_pure_quadratic`: two `SwiGLU` neurons with antipodal gates/ups `(±v, ±v)`
     evaluate `siluReal ⟨v, x⟩ * ⟨v, x⟩ + siluReal (-⟨v, x⟩) * (-⟨v, x⟩) = ⟨v, x⟩²` **identically
     across all `x ∈ ℝ^n`** (proved directly from `siluReal_antipodal_sub`)!
   - `linear_erasure_quadratic_swiglu_leakage`: this 2-neuron `SwiGLU` block has **identically zero
     odd/linear response** (`F(-x) = F(x)`, invisible to all linear probes and first-order Jacobians
     at `0`), yet extracts `F(![1, 0]) = 1 ≠ 0` quadratically!
2. **Complete All-Order `SwiGLU-LEACE` Subspace Firewall (`SL1`):**
   - `swiglu_projector_complete_nonlinear_invariance`: for ANY oblique or orthogonal projector `P`
     annihilating forbidden/sensitive subspace `S` (`P.mulVec s = 0`), projecting input weights
     `(Wg, Wu) ↦ (Wg * P, Wu * P)` guarantees `F_{Wg P, Wu P}(x + s) = F_{Wg P, Wu P}(x)` for
     **ALL `x ∈ ℝ^n` and ALL `s ∈ S`** across *every* nonlinear `silu` order simultaneously!
   - `swiglu_projector_preserves_image`: for every clean feature `x` in the complementary invariant
     image (`P.mulVec x = x`), `F_{Wg P, Wu P}(x) = F_{Wg, Wu}(x)` (`0` collateral capability loss!).
3. **Mercer PSD Theorem for the `k × k` Hadamard Co-Activation Kernel (`SL2`, Open Problem `G1`):**
   - `hadamard_coactivation_gram_psd`: proves `∀ z : Fin k → ℝ, 0 ≤ zᵀ ((Wg Wgᵀ) ∘ (Wu Wuᵀ)) z`
     via `khatriRao_gram_eq_hadamard`, certifying that `(Wg Wgᵀ) ∘ (Wu Wuᵀ)` is a valid positive
     semidefinite fourth-order co-activation kernel on all `k` neurons computable in `O(k² n)`
     straight from `.safetensors` weights!
-/

set_option autoImplicit false

namespace AtlasWhitebox.Editing.NonlinearSwiGLULEACESubspaceFirewall

open scoped BigOperators Matrix
open Finset Matrix
open AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning
open AtlasWhitebox.Editing.PostTrainingSwiGLUDiffDecomposition
open AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability

/-! ## Section 1: Exact Quadratic Leakage Under Zero Linear Response -/

section LinearLEACEQuadraticLeakage

/-- **Antipodal `SwiGLU` Pair Evaluates Pure Quadratic `z²` Identically:**
`siluReal z * z + siluReal (-z) * (-z) = z²` for EVERY `z ∈ ℝ` (not an approximation!). -/
theorem antipodal_swiglu_pair_pure_quadratic (z : ℝ) :
    siluReal z * z + siluReal (-z) * (-z) = z ^ 2 := by
  have hanti := siluReal_antipodal_sub z
  linear_combination z * hanti

/-- **Linear Probe Blindness vs. Quadratic `SwiGLU` Extraction:**
the 2-neuron `SwiGLU` circuit `F(x) = silu(x₀) x₀ + silu(-x₀)(-x₀)` has **zero odd/linear component**
(`F(-x) - F(x) = 0` for all `x`), yet evaluates `F(![1, 0]) = 1 ≠ 0`! -/
theorem linear_erasure_quadratic_swiglu_leakage :
    let F : (Fin 2 → ℝ) → ℝ := fun x =>
      siluReal (x 0) * (x 0) + siluReal (-(x 0)) * (-(x 0))
    (∀ x : Fin 2 → ℝ, F (fun j => -(x j)) - F x = 0) ∧ F (![1, 0]) = 1 := by
  intro F
  refine ⟨fun x => ?_, ?_⟩
  · dsimp [F]
    rw [antipodal_swiglu_pair_pure_quadratic (-(x 0)), antipodal_swiglu_pair_pure_quadratic (x 0)]
    ring
  · dsimp [F]
    rw [antipodal_swiglu_pair_pure_quadratic]
    norm_num

end LinearLEACEQuadraticLeakage

/-! ## Section 2: All-Order `SwiGLU-LEACE` Oblique Subspace Firewall (`SL1`) -/

section SwiGLUSubspaceFirewall

/-- **Complete All-Order Nonlinear `SwiGLU` Subspace Invariance (`SL1`):**
whenever `P.mulVec s = 0`, the weight-projected `SwiGLU` block `(Wg * P, Wu * P, Wd)` is strictly
invariant to `+ s` at EVERY input `x ∈ ℝ^n` and EVERY output coordinate `o`! -/
theorem swiglu_projector_complete_nonlinear_invariance {n k m : ℕ}
    (Wg Wu : Matrix (Fin k) (Fin n) ℝ) (Wd : Fin m → Fin k → ℝ)
    (P : Matrix (Fin n) (Fin n) ℝ)
    (x s : Fin n → ℝ) (hs : P.mulVec s = 0) (o : Fin m) :
    (∑ i : Fin k, Wd o i * (siluReal (((Wg * P).mulVec (x + s)) i) * (((Wu * P).mulVec (x + s)) i))) =
      (∑ i : Fin k, Wd o i * (siluReal (((Wg * P).mulVec x) i) * (((Wu * P).mulVec x) i))) := by
  have hg : (Wg * P).mulVec (x + s) = (Wg * P).mulVec x := by
    have hgs : (Wg * P).mulVec s = 0 := by rw [← Matrix.mulVec_mulVec, hs, Matrix.mulVec_zero]
    rw [Matrix.mulVec_add, hgs, add_zero]
  have hu : (Wu * P).mulVec (x + s) = (Wu * P).mulVec x := by
    have hus : (Wu * P).mulVec s = 0 := by rw [← Matrix.mulVec_mulVec, hs, Matrix.mulVec_zero]
    rw [Matrix.mulVec_add, hus, add_zero]
  rw [hg, hu]

/-- **Zero Collateral Capability Loss on Complementary Invariant Image (`P.mulVec x = x`):**
on every vector `x` fixed by oblique projector `P`, the firewalled `SwiGLU` block agrees bit-for-bit
with the unedited `SwiGLU` block! -/
theorem swiglu_projector_preserves_image {n k m : ℕ}
    (Wg Wu : Matrix (Fin k) (Fin n) ℝ) (Wd : Fin m → Fin k → ℝ)
    (P : Matrix (Fin n) (Fin n) ℝ)
    (x : Fin n → ℝ) (hx : P.mulVec x = x) (o : Fin m) :
    (∑ i : Fin k, Wd o i * (siluReal (((Wg * P).mulVec x) i) * (((Wu * P).mulVec x) i))) =
      (∑ i : Fin k, Wd o i * (siluReal ((Wg.mulVec x) i) * ((Wu.mulVec x) i))) := by
  have hg : (Wg * P).mulVec x = Wg.mulVec x := by rw [← Matrix.mulVec_mulVec, hx]
  have hu : (Wu * P).mulVec x = Wu.mulVec x := by rw [← Matrix.mulVec_mulVec, hx]
  rw [hg, hu]

end SwiGLUSubspaceFirewall

/-! ## Section 3: Mercer PSD Law for the Weight-Space Co-Activation Kernel (`SL2`, `G1`) -/

section HadamardCoActivationKernel

/-- **Positive Semidefiniteness of the `k × k` Hadamard Co-Activation Kernel (`SL2`):**
`zᵀ ((Wg Wgᵀ) ∘ (Wu Wuᵀ)) z = ‖(Wgᵀ ⊙ Wuᵀ) z‖₂² ≥ 0` for all `z : Fin k → ℝ`! -/
theorem hadamard_coactivation_gram_psd {k n : ℕ}
    (Wg Wu : Matrix (Fin k) (Fin n) ℝ) (z : Fin k → ℝ) :
    0 ≤ ∑ i : Fin k, ∑ j : Fin k,
      z i * ((Wg * Wg.transpose) i j * (Wu * Wu.transpose) i j) * z j := by
  let K : Matrix (Fin n × Fin n) (Fin k) ℝ := khatriRao Wg.transpose Wu.transpose
  have hEq : (∑ i : Fin k, ∑ j : Fin k,
      z i * ((Wg * Wg.transpose) i j * (Wu * Wu.transpose) i j) * z j) =
      ∑ ab : Fin n × Fin n, (∑ i : Fin k, K ab i * z i) ^ 2 := by
    have hkr_step : (∑ i : Fin k, ∑ j : Fin k,
        z i * ((Wg * Wg.transpose) i j * (Wu * Wu.transpose) i j) * z j) =
        ∑ i : Fin k, ∑ j : Fin k, z i * (K.transpose * K) i j * z j := by
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      have hkr := khatriRao_gram_eq_hadamard Wg.transpose Wu.transpose i j
      simp only [Matrix.transpose_transpose] at hkr
      rw [hkr]
    rw [hkr_step]
    simp only [Matrix.mul_apply, Matrix.transpose_apply, sq]
    calc (∑ i : Fin k, ∑ j : Fin k, z i * (∑ ab : Fin n × Fin n, K ab i * K ab j) * z j)
        = ∑ i : Fin k, ∑ j : Fin k, ∑ ab : Fin n × Fin n, (K ab i * z i) * (K ab j * z j) := by
            refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
            have hms := Finset.mul_sum (Finset.univ : Finset (Fin n × Fin n))
              (fun ab => K ab i * K ab j) (z i)
            have hsm := Finset.sum_mul (Finset.univ : Finset (Fin n × Fin n))
              (fun ab => z i * (K ab i * K ab j)) (z j)
            rw [hms, hsm]
            refine Finset.sum_congr rfl fun ab _ => by ring
      _ = ∑ i : Fin k, ∑ ab : Fin n × Fin n, ∑ j : Fin k, (K ab i * z i) * (K ab j * z j) := by
            refine Finset.sum_congr rfl fun i _ => Finset.sum_comm
      _ = ∑ ab : Fin n × Fin n, ∑ i : Fin k, ∑ j : Fin k, (K ab i * z i) * (K ab j * z j) :=
            Finset.sum_comm
      _ = ∑ ab : Fin n × Fin n, (∑ i : Fin k, K ab i * z i) * (∑ j : Fin k, K ab j * z j) := by
            refine Finset.sum_congr rfl fun ab _ => ?_
            rw [Finset.sum_mul]
            refine Finset.sum_congr rfl fun i _ => (Finset.mul_sum _ _ _).symm
  rw [hEq]
  exact Finset.sum_nonneg fun _ _ => sq_nonneg _

end HadamardCoActivationKernel

end AtlasWhitebox.Editing.NonlinearSwiGLULEACESubspaceFirewall
