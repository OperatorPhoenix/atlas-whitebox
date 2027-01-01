import Mathlib

/-!
# Simple-Spectrum Unique `±1` Eigenvector Identifiability & Rayleigh Spectral Gap

Sub-module 2 of `AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness`.
Proves unique `±1` eigenvector identifiability for simple eigenvalues (both operator and matrix
forms) and the quantitative Rayleigh spectral-gap lower bound `δ * (1 - ⟨e i₀, x⟩²) ≤ λ₁ - ⟨x, H x⟩`.
-/

set_option autoImplicit false

namespace AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness

open scoped BigOperators
open Finset Matrix

noncomputable section

section SimpleSpectrumIdentifiability

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Simple-Spectrum Unique `±1` Eigenvector Identifiability:**
if `μ` is a simple eigenvalue (`Module.finrank ℝ (Module.End.eigenspace H μ) = 1`),
then ANY two unit eigenvectors `u₁, u₂` for `μ` satisfy **`u₁ = u₂ ∨ u₁ = -u₂`**! -/
theorem simple_eigenvalue_unique_up_to_sign (H : E →ₗ[ℝ] E) (μ : ℝ)
    (hsimple : Module.finrank ℝ (Module.End.eigenspace H μ) = 1)
    {u₁ u₂ : E} (hu₁ : H u₁ = μ • u₁) (hu₂ : H u₂ = μ • u₂)
    (hn₁ : ‖u₁‖ = 1) (hn₂ : ‖u₂‖ = 1) :
    u₁ = u₂ ∨ u₁ = -u₂ := by
  haveI : FiniteDimensional ℝ (Module.End.eigenspace H μ) := Module.finite_of_finrank_pos (by omega)
  let b := Module.finBasisOfFinrankEq ℝ (Module.End.eigenspace H μ) hsimple
  let v : Module.End.eigenspace H μ := b 0
  have hspan : ∀ w : Module.End.eigenspace H μ, ∃ c : ℝ, c • v = w := fun w =>
    ⟨b.repr w 0, by simpa [v] using b.sum_repr w⟩
  obtain ⟨c₁, hc₁⟩ := hspan ⟨u₁, Module.End.mem_eigenspace_iff.mpr hu₁⟩
  obtain ⟨c₂, hc₂⟩ := hspan ⟨u₂, Module.End.mem_eigenspace_iff.mpr hu₂⟩
  have h1 : c₁ • (v : E) = u₁ := congrArg Subtype.val hc₁
  have h2 : c₂ • (v : E) = u₂ := congrArg Subtype.val hc₂
  have hvn_pos : 0 < ‖(v : E)‖ := norm_pos_iff.mpr fun hz => b.ne_zero 0 (Subtype.ext hz)
  have habs1 : |c₁| * ‖(v : E)‖ = 1 := by simpa [norm_smul, Real.norm_eq_abs, hn₁] using congrArg norm h1
  have habs2 : |c₂| * ‖(v : E)‖ = 1 := by simpa [norm_smul, Real.norm_eq_abs, hn₂] using congrArg norm h2
  rcases abs_eq_abs.mp (mul_right_cancel₀ hvn_pos.ne' (habs1.trans habs2.symm)) with rfl | rfl
  · exact Or.inl (h1.symm.trans h2)
  · exact Or.inr (by rw [← h1, ← h2, neg_smul])

/-- **Concrete Matrix Simple-Spectrum Unique `±1` Eigenvector Identifiability (`ℝ^n`):**
for any matrix `H : Matrix (Fin n) (Fin n) ℝ` with a simple eigenvalue `μ`, any two
Euclidean-unit eigenvectors (`u ⬝ᵥ u = 1`) satisfy `u₁ = u₂ ∨ u₁ = -u₂`. -/
theorem simple_matrix_eigenvalue_unique_up_to_sign {n : ℕ}
    (H : Matrix (Fin n) (Fin n) ℝ) (μ : ℝ)
    (hsimple : Module.finrank ℝ (Module.End.eigenspace (Matrix.toLin' H) μ) = 1)
    {u₁ u₂ : Fin n → ℝ} (hu₁ : H.mulVec u₁ = μ • u₁) (hu₂ : H.mulVec u₂ = μ • u₂)
    (hn₁ : dotProduct u₁ u₁ = 1) (hn₂ : dotProduct u₂ u₂ = 1) :
    u₁ = u₂ ∨ u₁ = -u₂ := by
  haveI : FiniteDimensional ℝ (Module.End.eigenspace (Matrix.toLin' H) μ) :=
    Module.finite_of_finrank_pos (by omega)
  let b := Module.finBasisOfFinrankEq ℝ (Module.End.eigenspace (Matrix.toLin' H) μ) hsimple
  let v : Module.End.eigenspace (Matrix.toLin' H) μ := b 0
  have hspan : ∀ w : Module.End.eigenspace (Matrix.toLin' H) μ, ∃ c : ℝ, c • v = w := fun w =>
    ⟨b.repr w 0, by simpa [v] using b.sum_repr w⟩
  obtain ⟨c₁, hc₁⟩ := hspan ⟨u₁, Module.End.mem_eigenspace_iff.mpr (by simpa [Matrix.toLin'_apply] using hu₁)⟩
  obtain ⟨c₂, hc₂⟩ := hspan ⟨u₂, Module.End.mem_eigenspace_iff.mpr (by simpa [Matrix.toLin'_apply] using hu₂)⟩
  have h1 : c₁ • (v : Fin n → ℝ) = u₁ := congrArg Subtype.val hc₁
  have h2 : c₂ • (v : Fin n → ℝ) = u₂ := congrArg Subtype.val hc₂
  have hvv_pos : 0 < dotProduct (v : Fin n → ℝ) (v : Fin n → ℝ) := by
    have hv_ne : (v : Fin n → ℝ) ≠ 0 := fun hz => b.ne_zero 0 (Subtype.ext hz)
    obtain ⟨i₀, hi₀⟩ : ∃ i : Fin n, (v : Fin n → ℝ) i ≠ 0 := by_contra fun hall =>
      hv_ne (funext fun i => Classical.byContradiction fun hne => hall ⟨i, hne⟩)
    exact Finset.sum_pos' (fun _ _ => mul_self_nonneg _) ⟨i₀, Finset.mem_univ i₀, mul_self_pos.mpr hi₀⟩
  have hsq1 : c₁ ^ 2 * dotProduct (v : Fin n → ℝ) (v : Fin n → ℝ) = 1 := by
    have h := show dotProduct (c₁ • (v : Fin n → ℝ)) (c₁ • (v : Fin n → ℝ)) = 1 by rw [h1, hn₁]
    simpa [smul_dotProduct, dotProduct_smul, sq, mul_assoc] using h
  have hsq2 : c₂ ^ 2 * dotProduct (v : Fin n → ℝ) (v : Fin n → ℝ) = 1 := by
    have h := show dotProduct (c₂ • (v : Fin n → ℝ)) (c₂ • (v : Fin n → ℝ)) = 1 by rw [h2, hn₂]
    simpa [smul_dotProduct, dotProduct_smul, sq, mul_assoc] using h
  rcases sq_eq_sq_iff_eq_or_eq_neg.mp (mul_right_cancel₀ hvv_pos.ne' (hsq1.trans hsq2.symm)) with rfl | rfl
  · exact Or.inl (h1.symm.trans h2)
  · exact Or.inr (by rw [← h1, ← h2, neg_smul])

/-- **Quantitative Spectral-Gap Rayleigh Identifiability (`λ₁ - λ₂ = δ > 0`):**
for any finite-dimensional symmetric operator `H` with eigenbasis `e` and eigenvalues `ev`,
if mode `i₀` is separated from all other eigenvalues by a strict spectral gap `δ > 0`
(`∀ i ≠ i₀, ev i ≤ ev i₀ - δ`), then EVERY unit vector `x` satisfies:
1. `δ * (1 - ⟨e i₀, x⟩²) ≤ ev i₀ - ⟨x, H x⟩`;
2. `⟨x, H x⟩ = ev i₀ ↔ x = e i₀ ∨ x = -(e i₀)`! -/
theorem simple_top_eigenvalue_rayleigh_gap [FiniteDimensional ℝ E]
    {H : E →ₗ[ℝ] E} (hH : H.IsSymmetric) {n : ℕ} (hn : Module.finrank ℝ E = n)
    (i₀ : Fin n) {δ : ℝ} (hδ : 0 < δ)
    (hgap : ∀ i : Fin n, i ≠ i₀ → hH.eigenvalues hn i ≤ hH.eigenvalues hn i₀ - δ)
    {x : E} (hx : ‖x‖ = 1) :
    let e := hH.eigenvectorBasis hn
    δ * (1 - (inner ℝ (e i₀) x) ^ 2) ≤ hH.eigenvalues hn i₀ - inner ℝ x (H x) ∧
      (inner ℝ x (H x) = hH.eigenvalues hn i₀ ↔ x = e i₀ ∨ x = -(e i₀)) := by
  intro e
  have hnorm_sq : ∑ i : Fin n, (inner ℝ (e i) x) ^ 2 = 1 := by
    have h1 : ‖x‖ ^ 2 = ∑ i : Fin n, ‖inner ℝ (e i) x‖ ^ 2 := by simpa using (e.sum_sq_norm_inner_right x).symm
    rw [hx, one_pow] at h1; simpa [Real.norm_eq_abs, sq_abs] using h1.symm
  have hHx : H x = ∑ i : Fin n, (hH.eigenvalues hn i * inner ℝ (e i) x) • e i := by
    conv_lhs => rw [← e.sum_repr' x]
    rw [map_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [map_smul, hH.apply_eigenvectorBasis hn i, smul_smul, mul_comm]; simp [e]
  have hquad : inner ℝ x (H x) = ∑ i : Fin n, hH.eigenvalues hn i * (inner ℝ (e i) x) ^ 2 := by
    rw [hHx, inner_sum]
    refine Finset.sum_congr rfl fun i _ => by rw [real_inner_smul_right, real_inner_comm x (e i)]; ring
  have hdiff_eq : hH.eigenvalues hn i₀ - inner ℝ x (H x) =
      ∑ i : Fin n, (hH.eigenvalues hn i₀ - hH.eigenvalues hn i) * (inner ℝ (e i) x) ^ 2 := by
    rw [hquad]
    conv_lhs => rw [show hH.eigenvalues hn i₀ = ∑ i : Fin n, hH.eigenvalues hn i₀ * (inner ℝ (e i) x) ^ 2 by
      rw [← Finset.mul_sum, hnorm_sq, mul_one]]
    rw [← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun _ _ => by ring
  have hrem_eq : 1 - (inner ℝ (e i₀) x) ^ 2 = ∑ i ∈ Finset.univ.erase i₀, (inner ℝ (e i) x) ^ 2 := by
    linarith [Finset.add_sum_erase Finset.univ (fun i : Fin n => (inner ℝ (e i) x) ^ 2) (Finset.mem_univ i₀)]
  have hbound : δ * (1 - (inner ℝ (e i₀) x) ^ 2) ≤ hH.eigenvalues hn i₀ - inner ℝ x (H x) := by
    rw [hdiff_eq, hrem_eq, Finset.mul_sum, ← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ i₀),
      sub_self, zero_mul, zero_add]
    exact Finset.sum_le_sum fun i hi =>
      mul_le_mul_of_nonneg_right (by linarith [hgap i (Finset.ne_of_mem_erase hi)]) (sq_nonneg _)
  refine ⟨hbound, ⟨fun heq => ?_, ?_⟩⟩
  · have hterm_nn : 0 ≤ ∑ i ∈ Finset.univ.erase i₀, (inner ℝ (e i) x) ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hsq1 : (inner ℝ (e i₀) x) ^ 2 = 1 := le_antisymm (by linarith) (by nlinarith)
    have hproj0 : ‖x - inner ℝ (e i₀) x • e i₀‖ ^ 2 = 0 := by
      rw [norm_sub_sq_real, hx, norm_smul, Real.norm_eq_abs, e.orthonormal.1 i₀, mul_one, sq_abs,
        real_inner_smul_right, real_inner_comm (e i₀) x]; nlinarith [hsq1]
    have hx_eq : x = inner ℝ (e i₀) x • e i₀ := sub_eq_zero.mp (norm_eq_zero.mp (sq_eq_zero_iff.mp hproj0))
    rcases sq_eq_one_iff.mp hsq1 with h1 | hm1
    · exact Or.inl (by rw [hx_eq, h1, one_smul])
    · exact Or.inr (by rw [hx_eq, hm1, neg_one_smul])
  · rintro (rfl | rfl)
    · rw [hH.apply_eigenvectorBasis hn i₀, real_inner_smul_right, real_inner_self_eq_norm_sq,
        e.orthonormal.1 i₀]; simp
    · rw [map_neg, inner_neg_left, inner_neg_right, neg_neg, hH.apply_eigenvectorBasis hn i₀,
        real_inner_smul_right, real_inner_self_eq_norm_sq, e.orthonormal.1 i₀]; simp

end SimpleSpectrumIdentifiability

end

end AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness
