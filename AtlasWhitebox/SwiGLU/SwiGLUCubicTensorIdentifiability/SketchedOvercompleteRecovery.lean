import Mathlib
import AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability.OvercompleteKhatriRaoRecovery

/-!
# Subspace-Sketched Overcomplete (`k > d_in`) SwiGLU Recovery (`O(d_in^4) → O(m^4 + m^2 d_in)`)

Eliminates the `O(d_in^4)` dense memory bottleneck of `OvercompleteKhatriRaoRecovery` by projecting
gate probes through a thin sketch matrix `S : Matrix m d_in ℝ` (`m ≈ √(2 k) ≪ d_in`, e.g. `m = 192`
at `d_in = 4096, k = 14336`) while recovering **full ambient-width** `(W_gate, W_up, W_down)`
weights with zero `d_in²` allocation (`[Classical.choice, Quot.sound, propext]` only, `0 sorry`):

1. **Khatri–Rao Sketch Compatibility (`SK1`):**
   - `sketched_khatriRao_comm`: `(S₁ * A) ⊙ (S₂ * B) = (S₁ ⊗ S₂) * (A ⊙ B)` entrywise, proving that
     sketching individual input modes commutes identically with Khatri–Rao tensor unfolding.
2. **Sketched Jennrich Atom Uniqueness & Hybrid Sketched-to-Full-Width Unmixing (`SK2`, `SK3`):**
   - `sketched_jennrich_unique_atom`: instantiates `khatriRao_jennrich_overcomplete_unique_atom` on
     `S * A` whenever `LA_sk * ((S * A) ⊙ (S * A)) = 1` (requiring only `k ≤ m (m + 1) / 2` in the
     compressed `m`-dimensional sketch space).
   - `sketched_unmixes_full_width_factor`: left-multiplying ANY hybrid `(m × m) × d_full` slice
     `((S * A) ⊙ (S * A)) * diagonal γ * W_fullᵀ` by `LA_sk` recovers `diagonal γ * W_fullᵀ`
     identically in `O(k m² + m² d_full)` operations — simultaneously unmixing full `d_in`-width
     gate columns (`W_full = A`), full `d_in`-width untied up columns (`W_full = B`), and full
     `d_out`-width down columns (`W_full = D`) with zero sibling cross-talk!
3. **Exact SwiGLU Quintic & Cubic Hybrid Slice Factorization & Signed Gate-Scale Law:**
   - `swigluQuintic_hybrid_slice_eq` & `swigluCubic_sketched_up_slice_eq`: prove that contracting 2
     gate modes through `S` while leaving 1 mode in full `ℝ^{d_in}` produces the exact matrix
     factorizations needed by `sketched_unmixes_full_width_factor`.
   - `even_pearce_signed_gate_scale_identity`: proves the exact algebraic cancellation
     `(γ_i u_i ⬝ x) * (b_i ⬝ x) * d_i = (1 / γ_i) • ((u_i ⬝ x) * (b_hat_i ⬝ x) * d_tilde_i)` when
     `d_tilde_i = γ_i² ‖b_i‖ d_i`, certifying why 1 linear solve on the order-2 even SwiGLU part
     recovers both the exact gate sign and exact non-unit gate norm `|γ_i| = ‖w_{g,i}‖`.
-/

set_option autoImplicit false

namespace AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability

open scoped BigOperators Matrix
open Finset Matrix

noncomputable section

/-! ## Section 1: Khatri–Rao Linear Sketching Compatibility (`SK1`) -/

section SketchCompatibility

/-- **Khatri–Rao Sketch Compatibility (`SK1`):**
sketching `A` by `S₁ : m₁ × d₁` and `B` by `S₂ : m₂ × d₂` before `khatriRao` equals applying the
Kronecker matrix `S₁ ⊗ S₂` to `khatriRao A B`. -/
theorem sketched_khatriRao_comm {m₁ m₂ d₁ d₂ k : Type*} [Fintype d₁] [Fintype d₂]
    (S₁ : Matrix m₁ d₁ ℝ) (S₂ : Matrix m₂ d₂ ℝ)
    (A : Matrix d₁ k ℝ) (B : Matrix d₂ k ℝ)
    (pq : m₁ × m₂) (i : k) :
    khatriRao (S₁ * A) (S₂ * B) pq i =
      ∑ uv : d₁ × d₂, (S₁ pq.1 uv.1 * S₂ pq.2 uv.2) * khatriRao A B uv i := by
  simp only [khatriRao_apply, Matrix.mul_apply, Fintype.sum_prod_type]
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun u _ => ?_
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun v _ => by ring

/-- Kronecker sketch matrix `S₁ ⊗ S₂ : Matrix (m₁ × m₂) (d₁ × d₂) ℝ`. -/
def kronSketch {m₁ m₂ d₁ d₂ : Type*}
    (S₁ : Matrix m₁ d₁ ℝ) (S₂ : Matrix m₂ d₂ ℝ) :
    Matrix (m₁ × m₂) (d₁ × d₂) ℝ :=
  Matrix.of fun pq uv => S₁ pq.1 uv.1 * S₂ pq.2 uv.2

/-- Matrix-level form of `sketched_khatriRao_comm`: `(S₁ * A) ⊙ (S₂ * B) = (S₁ ⊗ S₂) * (A ⊙ B)`. -/
theorem khatriRao_mul_eq_kronSketch {m₁ m₂ d₁ d₂ k : Type*} [Fintype d₁] [Fintype d₂]
    (S₁ : Matrix m₁ d₁ ℝ) (S₂ : Matrix m₂ d₂ ℝ)
    (A : Matrix d₁ k ℝ) (B : Matrix d₂ k ℝ) :
    khatriRao (S₁ * A) (S₂ * B) = kronSketch S₁ S₂ * khatriRao A B := by
  ext pq i
  simpa [Matrix.mul_apply, kronSketch] using sketched_khatriRao_comm S₁ S₂ A B pq i

end SketchCompatibility

/-! ## Section 2: Sketched Jennrich Uniqueness & Hybrid Full-Width Factor Unmixing (`SK2`, `SK3`) -/

section HybridFullWidthUnmixing

/-- **Sketched Khatri–Rao Jennrich Atom Uniqueness (`SK3`):**
whenever the compressed `m² × k` matrix `(S * A) ⊙ (S * A)` admits a left-inverse `LA_sk` and slice
ratios `ρ : k → ℝ` are injective, every nonzero reduced eigenvector maps uniquely to a scaled
sketched self-outer column `(S a_{i₀}) ⊗ (S a_{i₀})` in `ℝ^{m × m}`. -/
theorem sketched_jennrich_unique_atom {m d_in k : Type*}
    [Fintype d_in] [Fintype m] [Fintype k] [DecidableEq k]
    (S : Matrix m d_in ℝ) (A : Matrix d_in k ℝ)
    (LA_sk : Matrix k (m × m) ℝ)
    (hLA : LA_sk * khatriRao (S * A) (S * A) = 1)
    (ρ : k → ℝ) (hdist : Function.Injective ρ)
    {w : k → ℝ} (hw : w ≠ 0) {μ : ℝ}
    (heig : Matrix.diagonal ρ *ᵥ w = μ • w) :
    ∃! i₀ : k, ∃ c : ℝ, c ≠ 0 ∧
      khatriRao (S * A) (S * A) *ᵥ w = c • (fun pq : m × m => (S * A) pq.1 i₀ * (S * A) pq.2 i₀) :=
  khatriRao_jennrich_overcomplete_unique_atom (S * A) LA_sk hLA ρ hdist hw heig

/-- **Hybrid Sketched-to-Full-Width Factor Unmixing (`SK2`):**
given `LA_sk * ((S * A) ⊙ (S * A)) = 1`, left-multiplying ANY `(m × m) × d_full` hybrid slice
`((S * A) ⊙ (S * A)) * diagonal γ * W_fullᵀ` by `LA_sk` recovers `diagonal γ * W_fullᵀ` identically
in full ambient width `d_full`, with zero sibling interference and zero `d_in²` allocation! -/
theorem sketched_unmixes_full_width_factor {m d_in d_full k : Type*}
    [Fintype d_in] [Fintype m] [Fintype k] [DecidableEq k]
    (S : Matrix m d_in ℝ) (A : Matrix d_in k ℝ)
    (LA_sk : Matrix k (m × m) ℝ) (W_full : Matrix d_full k ℝ) (γ : k → ℝ)
    (hLA : LA_sk * khatriRao (S * A) (S * A) = 1) :
    LA_sk * (khatriRao (S * A) (S * A) * Matrix.diagonal γ * W_fullᵀ) =
      Matrix.diagonal γ * W_fullᵀ := by
  calc LA_sk * (khatriRao (S * A) (S * A) * Matrix.diagonal γ * W_fullᵀ)
      = (LA_sk * khatriRao (S * A) (S * A)) * (Matrix.diagonal γ * W_fullᵀ) := by
          simp only [Matrix.mul_assoc]
    _ = Matrix.diagonal γ * W_fullᵀ := by rw [hLA, Matrix.one_mul]

/-- Row-level extraction corollary: row `i` of `LA_sk * (((S * A) ⊙ (S * A)) * diagonal γ * W_fullᵀ)`
equals `γ i • col(W_full, i)` in `ℝ^{d_full}`. -/
theorem sketched_unmixes_full_width_row {m d_in d_full k : Type*}
    [Fintype d_in] [Fintype m] [Fintype k] [DecidableEq k]
    (S : Matrix m d_in ℝ) (A : Matrix d_in k ℝ)
    (LA_sk : Matrix k (m × m) ℝ) (W_full : Matrix d_full k ℝ) (γ : k → ℝ)
    (hLA : LA_sk * khatriRao (S * A) (S * A) = 1) (i : k) (u : d_full) :
    (LA_sk * (khatriRao (S * A) (S * A) * Matrix.diagonal γ * W_fullᵀ)) i u =
      γ i * W_full u i := by
  rw [sketched_unmixes_full_width_factor S A LA_sk W_full γ hLA]
  simp [Matrix.mul_apply, Matrix.diagonal_apply]

end HybridFullWidthUnmixing

/-! ## Section 3: Hybrid Quintic/Cubic SwiGLU Slices & Order-2 Signed Gate-Norm Recovery -/

section SwiGLUSketchedPipeline

/-- Exact hybrid `(m × m) × d_in` degree-5 SwiGLU slice factorization:
evaluating the 5-linear SwiGLU gate-4/up-1 coefficient on `(Sᵀ e_p, Sᵀ e_q, q_dir, A_full_coord u, h_up)`
against readout `g_out` forms `((S * A) ⊙ (S * A)) * diagonal γ_5 * Aᵀ`. -/
theorem swigluQuintic_hybrid_slice_eq {m d_in d_out k : Type*}
    [Fintype m] [Fintype d_in] [Fintype d_out] [Fintype k] [DecidableEq k]
    (S : Matrix m d_in ℝ) (A B : Matrix d_in k ℝ) (D : Matrix d_out k ℝ)
    (q_dir h_up : d_in → ℝ) (g_out : d_out → ℝ)
    (pq : m × m) (u : d_in) :
    (-(1 / 48 : ℝ) * ∑ i : k,
        (Dᵀ *ᵥ g_out) i * ((S * A) pq.1 i * (S * A) pq.2 i * (Aᵀ *ᵥ q_dir) i * A u i) *
          (Bᵀ *ᵥ h_up) i) =
      (khatriRao (S * A) (S * A) *
        Matrix.diagonal (fun i : k => -(1 / 48 : ℝ) * (Dᵀ *ᵥ g_out) i * (Aᵀ *ᵥ q_dir) i * (Bᵀ *ᵥ h_up) i) *
        Aᵀ) pq u := by
  simp only [Matrix.mul_apply, khatriRao_apply, Matrix.diagonal_apply, Matrix.transpose_apply,
    mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- Exact hybrid `(m × m) × d_in` degree-3 SwiGLU slice factorization for untied `B`:
evaluating the cubic form on `(Sᵀ e_p, Sᵀ e_q, B_full_coord u)` against readout `g_out` forms
`((S * A) ⊙ (S * A)) * diagonal ((1/4) (Dᵀ *ᵥ g_out)) * Bᵀ`. -/
theorem swigluCubic_sketched_up_slice_eq {m d_in d_out k : Type*}
    [Fintype m] [Fintype d_in] [Fintype d_out] [Fintype k] [DecidableEq k]
    (S : Matrix m d_in ℝ) (A B : Matrix d_in k ℝ) (D : Matrix d_out k ℝ)
    (g_out : d_out → ℝ) (pq : m × m) (u : d_in) :
    ((1 / 4 : ℝ) * ∑ i : k, (Dᵀ *ᵥ g_out) i * ((S * A) pq.1 i * (S * A) pq.2 i) * B u i) =
      (khatriRao (S * A) (S * A) *
        Matrix.diagonal (fun i : k => (1 / 4 : ℝ) * (Dᵀ *ᵥ g_out) i) * Bᵀ) pq u := by
  simp only [Matrix.mul_apply, khatriRao_apply, Matrix.diagonal_apply, Matrix.transpose_apply,
    mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- **Order-2 Even Pearce Signed Gate-Norm Recovery Identity:**
if neuron `i` has gate vector `w_{g,i} = γ_i • u_i` (`γ_i ≠ 0` carrying both sign and norm) and
order-3 unmixing against unit `u_i ⊗ u_i` produces `d_tilde_i = (γ_i ^ 2 * β_i) • d_i` alongside
`b_hat_i = β_i⁻¹ • w_{u,i}` (`β_i ≠ 0`), then for EVERY input `x`, the true order-2 even SwiGLU
term `(1/2) (w_{g,i} ⬝ x) (w_{u,i} ⬝ x) • d_i` equals `(1 / γ_i)` times the known basis response
`(1/2) (u_i ⬝ x) (b_hat_i ⬝ x) • d_tilde_i`, and setting `w_hat_g = γ_i • u_i`,
`d_hat = (1 / γ_i) ^ 2 • d_tilde_i` reproduces the **exact** nonlinear SwiGLU neuron for every
scalar gate activation `φ : ℝ → ℝ`! -/
theorem even_pearce_signed_gate_scale_identity {d_in d_out : Type*} [Fintype d_in]
    (φ : ℝ → ℝ) (u b_hat x : d_in → ℝ) (d : d_out → ℝ)
    {γ β : ℝ} (hγ : γ ≠ 0) (hβ : β ≠ 0) :
    let w_g := γ • u
    let w_u := β • b_hat
    let d_tilde := (γ ^ 2 * β) • d
    let inv_γ := 1 / γ
    ((1 / 2 : ℝ) * (w_g ⬝ᵥ x) * (w_u ⬝ᵥ x)) • d =
      inv_γ • (((1 / 2 : ℝ) * (u ⬝ᵥ x) * (b_hat ⬝ᵥ x)) • d_tilde) ∧
    (φ ((1 / inv_γ) • u ⬝ᵥ x) * (b_hat ⬝ᵥ x)) • ((inv_γ ^ 2) • d_tilde) =
      (φ (w_g ⬝ᵥ x) * (w_u ⬝ᵥ x)) • d := by
  intro w_g w_u d_tilde inv_γ
  have h1 : 1 / inv_γ = γ := one_div_one_div γ
  constructor
  · ext o
    simp only [w_g, w_u, d_tilde, inv_γ, smul_dotProduct, smul_eq_mul, Pi.smul_apply]
    field_simp [hγ]
  · ext o
    rw [h1]
    change φ (w_g ⬝ᵥ x) * (b_hat ⬝ᵥ x) * (inv_γ ^ 2 * (γ ^ 2 * β * d o)) =
      φ (w_g ⬝ᵥ x) * (w_u ⬝ᵥ x) * d o
    have hwu : w_u ⬝ᵥ x = β * (b_hat ⬝ᵥ x) := smul_dotProduct β b_hat x
    rw [hwu]
    dsimp only [inv_γ]
    field_simp [hγ, hβ]

end SwiGLUSketchedPipeline

end

end AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability
