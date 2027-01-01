import AtlasWhitebox.DecisionContracts.ReadoutConvexity.PreNormConvexityDichotomy
import AtlasWhitebox.SwiGLU.ThreeRadicalCertificate

/-!
# Certifying literal-token moment probes across simultaneous square roots

Eliminating a radical from an integer polynomial replaces U+tV by U²-aV².
Applying this at each root proves a common minor nonzero from every signed
specialization modulo one prime, including when the real radicals are dependent.
-/

namespace AtlasWhitebox.SwiGLU.LiteralTokenGateProbes

open MvPolynomial
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open scoped BigOperators

/-- A split-prime certificate works for any finite number of radicals, with arbitrary dependencies
among their square classes. The same integer polynomial is tested on every modular branch. -/
theorem finite_signed_radical_branches {n : ℕ} (P : MvPolynomial (Fin n) ℤ) (a : Fin n → ℤ)
    {p : ℕ} [Fact p.Prime] (s : Fin n → ZMod p) (x : Fin n → ℝ)
    (hs : ∀ i, s i ^ 2 = (a i : ZMod p)) (hx : ∀ i, x i ^ 2 = (a i : ℝ))
    (h : ∀ b : Fin n → Bool, eval₂Hom (Int.castRingHom (ZMod p))
      (fun i => if b i then s i else -s i) P ≠ 0) :
    eval₂Hom (Int.castRingHom ℝ) x P ≠ 0 :=
  ThreeRadicalCertificate.all_signs_certificate P a s x hs hx h

/-- Specialization to the first RMS radicals for the three literal input tokens. -/
theorem all_signed_radical_branches (P : MvPolynomial (Fin 3) ℤ) (a : Fin 3 → ℤ)
    {p : ℕ} [Fact p.Prime] (s : Fin 3 → ZMod p) (x : Fin 3 → ℝ)
    (hs : ∀ i, s i ^ 2 = (a i : ZMod p)) (hx : ∀ i, x i ^ 2 = (a i : ℝ))
    (h : ∀ b : Fin 3 → Bool, eval₂Hom (Int.castRingHom (ZMod p))
      (fun i => if b i then s i else -s i) P ≠ 0) :
    eval₂Hom (Int.castRingHom ℝ) x P ≠ 0 := finite_signed_radical_branches P a s x hs hx h

open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity

/-- The post-attention linear gain sees the algebraic direction up to a common positive factor. -/
theorem hard_attention_direction {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (A Γ : E →ₗ[ℝ] E) (D eps : ℝ) (hD : 0 < D) (he : 0 < eps) (x : E) :
    Γ (x + A (normVec D eps x)) =
      (normScale D eps x)⁻¹ • Γ ((normScale D eps x) • x + A x) := by
  have h := (normScale_pos hD he x).ne'
  simp [normVec, map_add, smul_add, smul_smul, h]

/-- A nonzero row-wise normalization preserves independence of the moment columns. -/
theorem independent_moments_of_scaling {ι κ : Type*} [Fintype ι] (v : ι → κ → ℝ)
    (c : κ → ℝ) (hc : ∀ k, c k ≠ 0) (h : LinearIndependent ℝ v) :
    LinearIndependent ℝ (fun j k => c k * v j k) := by
  apply Fintype.linearIndependent_iffₛ.mpr
  intro s t he
  apply Fintype.linearIndependent_iffₛ.mp h
  ext k
  have hp := congrFun he k
  simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, mul_left_comm (s _) (c k),
    mul_left_comm (t _) (c k), ← Finset.mul_sum] at hp
  simpa [Finset.sum_apply] using mul_left_cancel₀ (hc k) hp

end AtlasWhitebox.SwiGLU.LiteralTokenGateProbes
