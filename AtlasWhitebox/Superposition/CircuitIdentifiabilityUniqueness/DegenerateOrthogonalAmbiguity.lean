import AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness.SimpleSpectrumIdentifiability

/-!
# Degenerate-Eigenspace Exact `O(k)` Rotational Non-Identifiability & Sharp Dichotomy

Sub-module 3 of `AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness`.
Proves exact `O(k)` rotational invariance on any `k`-dimensional degenerate eigenspace, constructs
the explicit continuous `S¹` 2-D rotation witness, and establishes the sharp finite-dimensional
biconditional `pearce_eigenvector_identifiable_iff_simple`.
-/

set_option autoImplicit false

namespace AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness

open scoped BigOperators
open Finset Matrix

noncomputable section

section DegenerateEigenspaceNonIdentifiability

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Exact `O(k)` Rotational Ambiguity on Any `k`-Dimensional Degenerate Eigenspace:**
given ANY orthonormal family `e : Fin k → E` inside `Module.End.eigenspace H μ` and ANY orthogonal
matrix `Q : Matrix.orthogonalGroup (Fin k) ℝ`, the rotated basis `e' i = ∑ j, Q i j • e j`:
1. Remains strictly orthonormal (`Orthonormal ℝ e'`);
2. Consists entirely of eigenvectors with the exact same eigenvalue `μ`;
3. Leaves the rank-`k` spectral projector `∑ i, e_i ⊗ e_i` identically invariant;
4. Leaves the spectral quadratic form / GLU even-part contribution `∑ i, μ * ⟨e_i, x⟩²` identically
   invariant for EVERY input `x : E`! -/
theorem degenerate_eigenspace_orthogonal_ambiguity {k : ℕ}
    (H : E →ₗ[ℝ] E) (μ : ℝ) (e : Fin k → E)
    (he_orth : Orthonormal ℝ e) (he_eig : ∀ i, H (e i) = μ • e i)
    (Q : Matrix.orthogonalGroup (Fin k) ℝ) :
    let e' : Fin k → E := fun i => ∑ j : Fin k, Q.1 i j • e j
    Orthonormal ℝ e' ∧
      (∀ i, H (e' i) = μ • e' i) ∧
      (∑ i : Fin k, (innerSL ℝ (e' i)).toLinearMap.smulRight (e' i) =
        ∑ i : Fin k, (innerSL ℝ (e i)).toLinearMap.smulRight (e i)) ∧
      (∀ x : E, ∑ i : Fin k, μ * (inner ℝ (e' i) x) ^ 2 =
        ∑ i : Fin k, μ * (inner ℝ (e i) x) ^ 2) := by
  intro e'
  have hQQt : Q.1 * Q.1ᵀ = 1 := by
    simpa [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial] using (Unitary.mem_iff.mp Q.2).2
  have hQtQ : Q.1ᵀ * Q.1 = 1 := by
    simpa [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial] using (Unitary.mem_iff.mp Q.2).1
  have horth_e := orthonormal_iff_ite.mp he_orth
  have horth' : Orthonormal ℝ e' := orthonormal_iff_ite.mpr fun i₁ i₂ => by
    dsimp only [e']; rw [sum_inner]
    trans ∑ j₁ : Fin k, Q.1 i₁ j₁ * Q.1 i₂ j₁
    · refine Finset.sum_congr rfl fun j₁ _ => ?_
      rw [real_inner_smul_left, inner_sum]
      have hinner : ∑ j₂ : Fin k, inner ℝ (e j₁) (Q.1 i₂ j₂ • e j₂) = Q.1 i₂ j₁ := by
        have hterm : ∀ j₂ : Fin k, inner ℝ (e j₁) (Q.1 i₂ j₂ • e j₂) = if j₂ = j₁ then Q.1 i₂ j₁ else 0 := fun j₂ => by
          rw [real_inner_smul_right, horth_e j₁ j₂]; by_cases h : j₂ = j₁
          · subst h; simp
          · simp [h, Ne.symm h]
        simp_rw [hterm]; simp
      rw [hinner]
    · simpa [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply] using congrFun (congrFun hQQt i₁) i₂
  have heig' : ∀ i, H (e' i) = μ • e' i := fun i => by
    dsimp only [e']; rw [map_sum, Finset.smul_sum]
    exact Finset.sum_congr rfl fun j _ => by rw [map_smul, he_eig j, smul_comm]
  have hproj : ∑ i : Fin k, (innerSL ℝ (e' i)).toLinearMap.smulRight (e' i) =
      ∑ i : Fin k, (innerSL ℝ (e i)).toLinearMap.smulRight (e i) := by
    ext x
    simp only [LinearMap.sum_apply, LinearMap.smulRight_apply, ContinuousLinearMap.coe_coe, innerSL_apply_apply]
    have hinner' : ∀ i : Fin k, inner ℝ (e' i) x = ∑ j₁ : Fin k, Q.1 i j₁ * inner ℝ (e j₁) x := fun i => by
      dsimp only [e']; rw [sum_inner]; exact Finset.sum_congr rfl fun _ _ => real_inner_smul_left _ _ _
    simp_rw [hinner']
    calc ∑ i : Fin k, (∑ j₁ : Fin k, Q.1 i j₁ * inner ℝ (e j₁) x) • (∑ j₂ : Fin k, Q.1 i j₂ • e j₂)
        = ∑ i : Fin k, ∑ j₁ : Fin k, ∑ j₂ : Fin k, ((Q.1 i j₁ * Q.1 i j₂) * inner ℝ (e j₁) x) • e j₂ :=
          Finset.sum_congr rfl fun _ _ => by
            rw [Finset.sum_smul]; refine Finset.sum_congr rfl fun _ _ => ?_
            rw [Finset.smul_sum]; exact Finset.sum_congr rfl fun _ _ => by rw [smul_smul]; congr 1; ring
      _ = ∑ j₁ : Fin k, ∑ j₂ : Fin k, ((∑ i : Fin k, Q.1 i j₁ * Q.1 i j₂) * inner ℝ (e j₁) x) • e j₂ := by
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun _ _ => by
            rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun _ _ => by rw [← Finset.sum_smul, ← Finset.sum_mul]
      _ = ∑ j₁ : Fin k, ∑ j₂ : Fin k, ((if j₁ = j₂ then (1 : ℝ) else 0) * inner ℝ (e j₁) x) • e j₂ :=
          Finset.sum_congr rfl fun j₁ _ => Finset.sum_congr rfl fun j₂ _ => by
            have hsum_eq : ∑ i : Fin k, Q.1 i j₁ * Q.1 i j₂ = if j₁ = j₂ then (1 : ℝ) else 0 := by
              simpa [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply] using congrFun (congrFun hQtQ j₁) j₂
            rw [hsum_eq]
      _ = ∑ j₁ : Fin k, inner ℝ (e j₁) x • e j₁ := Finset.sum_congr rfl fun j₁ _ => by
          have hterm : ∀ j₂ : Fin k, ((if j₁ = j₂ then (1 : ℝ) else 0) * inner ℝ (e j₁) x) • e j₂ =
              if j₂ = j₁ then inner ℝ (e j₁) x • e j₁ else 0 := fun j₂ => by
            by_cases h : j₂ = j₁
            · subst h; simp
            · simp [h, Ne.symm h]
          simp_rw [hterm]; simp
  refine ⟨horth', heig', hproj, fun x => ?_⟩
  have heval : ∀ (f : Fin k → E),
      inner ℝ x ((∑ i : Fin k, (innerSL ℝ (f i)).toLinearMap.smulRight (f i)) x) =
        ∑ i : Fin k, (inner ℝ (f i) x) ^ 2 := fun f => by
    simp only [LinearMap.sum_apply, LinearMap.smulRight_apply, ContinuousLinearMap.coe_coe,
      innerSL_apply_apply, inner_sum, real_inner_smul_right]
    exact Finset.sum_congr rfl fun i _ => by rw [real_inner_comm x (f i), sq]
  have hinner_proj : ∑ i : Fin k, (inner ℝ (e' i) x) ^ 2 = ∑ i : Fin k, (inner ℝ (e i) x) ^ 2 := by
    rw [← heval e', ← heval e, hproj]
  rw [← Finset.mul_sum, ← Finset.mul_sum, hinner_proj]

/-- **Explicit Continuous 2-D Rotation Witness (`S¹` Non-Identifiability):**
for any two orthonormal eigenvectors `u₁, u₂` sharing eigenvalue `μ`, rotating by ANY angle `θ`
yields an orthonormal eigenvector pair `(u₁'(θ), u₂'(θ))` with identical quadratic form
`⟨u₁'(θ), x⟩² + ⟨u₂'(θ), x⟩² = ⟨u₁, x⟩² + ⟨u₂, x⟩²`, yet strictly distinct from `±u₁` whenever
`Real.sin θ ≠ 0`! -/
theorem degenerate_2d_rotation_continuum_witness (H : E →ₗ[ℝ] E) (μ : ℝ)
    {u₁ u₂ : E} (hn₁ : ‖u₁‖ = 1) (hn₂ : ‖u₂‖ = 1) (horth : inner ℝ u₁ u₂ = 0)
    (he₁ : H u₁ = μ • u₁) (he₂ : H u₂ = μ • u₂) (θ : ℝ) :
    let u₁' : E := Real.cos θ • u₁ + Real.sin θ • u₂
    let u₂' : E := (-Real.sin θ) • u₁ + Real.cos θ • u₂
    ‖u₁'‖ = 1 ∧ ‖u₂'‖ = 1 ∧ inner ℝ u₁' u₂' = 0 ∧
      H u₁' = μ • u₁' ∧ H u₂' = μ • u₂' ∧
      (∀ x : E, (inner ℝ u₁' x) ^ 2 + (inner ℝ u₂' x) ^ 2 =
        (inner ℝ u₁ x) ^ 2 + (inner ℝ u₂ x) ^ 2) ∧
      (Real.sin θ ≠ 0 → ¬ (u₁' = u₁ ∨ u₁' = -u₁)) := by
  intro u₁' u₂'
  have horth21 : inner ℝ u₂ u₁ = 0 := by rw [real_inner_comm]; exact horth
  have hsc : Real.cos θ ^ 2 + Real.sin θ ^ 2 = 1 := Real.cos_sq_add_sin_sq θ
  have hunit_comb : ∀ a b : ℝ, a ^ 2 + b ^ 2 = 1 → ‖a • u₁ + b • u₂‖ = 1 := fun a b hab => by
    have hsq : ‖a • u₁ + b • u₂‖ ^ 2 = 1 := by
      rw [norm_add_sq_real, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
        hn₁, hn₂, mul_one, mul_one, sq_abs, sq_abs, real_inner_smul_left, real_inner_smul_right, horth]
      linarith
    nlinarith [norm_nonneg (a • u₁ + b • u₂), sq_nonneg (‖a • u₁ + b • u₂‖ - 1)]
  have heig_comb : ∀ a b : ℝ, H (a • u₁ + b • u₂) = μ • (a • u₁ + b • u₂) := fun a b => by
    rw [map_add, map_smul, map_smul, he₁, he₂, smul_add, smul_comm μ a, smul_comm μ b]
  refine ⟨hunit_comb _ _ hsc, hunit_comb _ _ (by linarith [neg_sq (Real.sin θ)]), ?_,
    heig_comb _ _, heig_comb _ _, fun x => ?_, fun hsin hEq => ?_⟩
  · dsimp only [u₁', u₂']
    rw [inner_add_left, inner_add_right, inner_add_right,
      real_inner_smul_left, real_inner_smul_left, real_inner_smul_left, real_inner_smul_left,
      real_inner_smul_right, real_inner_smul_right, real_inner_smul_right, real_inner_smul_right,
      real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq, hn₁, hn₂, horth, horth21]; ring
  · dsimp only [u₁', u₂']
    rw [inner_add_left, inner_add_left,
      real_inner_smul_left, real_inner_smul_left, real_inner_smul_left, real_inner_smul_left]
    linear_combination ((inner ℝ u₁ x) ^ 2 + (inner ℝ u₂ x) ^ 2) * hsc
  · have hproj : inner ℝ u₂ u₁' = Real.sin θ := by
      dsimp only [u₁']
      rw [inner_add_right, real_inner_smul_right, real_inner_smul_right, horth21,
        real_inner_self_eq_norm_sq, hn₂]; ring
    rcases hEq with h1 | h2
    · rw [h1, horth21] at hproj; exact hsin hproj.symm
    · rw [h2, inner_neg_right, horth21, neg_zero] at hproj; exact hsin hproj.symm

/-- **Sharp Identifiability-iff-Simplicity Dichotomy:**
for any linear operator `H` on a finite-dimensional real inner-product space `E` and any
eigenvalue `μ` (`Module.End.eigenspace H μ ≠ ⊥`), unit eigenvectors for `μ` are identifiable up
to sign **if and only if** `Module.finrank ℝ (Module.End.eigenspace H μ) = 1`! -/
theorem pearce_eigenvector_identifiable_iff_simple [FiniteDimensional ℝ E]
    (H : E →ₗ[ℝ] E) (μ : ℝ) (hne : Module.End.eigenspace H μ ≠ ⊥) :
    (∀ u₁ u₂ : E, H u₁ = μ • u₁ → H u₂ = μ • u₂ → ‖u₁‖ = 1 → ‖u₂‖ = 1 →
        u₁ = u₂ ∨ u₁ = -u₂) ↔
      Module.finrank ℝ (Module.End.eigenspace H μ) = 1 := by
  constructor
  · intro huniq
    have hpos : 0 < Module.finrank ℝ (Module.End.eigenspace H μ) :=
      Module.finrank_pos_iff_exists_ne_zero.mpr <| by
        obtain ⟨x, hx, hx0⟩ := Submodule.exists_mem_ne_zero_of_ne_bot hne
        exact ⟨⟨x, hx⟩, fun h => hx0 (congrArg Subtype.val h)⟩
    by_contra hne1
    have hge2 : 2 ≤ Module.finrank ℝ (Module.End.eigenspace H μ) := by omega
    let b := stdOrthonormalBasis ℝ (Module.End.eigenspace H μ)
    let i0 : Fin (Module.finrank ℝ (Module.End.eigenspace H μ)) := ⟨0, by omega⟩
    let i1 : Fin (Module.finrank ℝ (Module.End.eigenspace H μ)) := ⟨1, by omega⟩
    have hi01 : i0 ≠ i1 := fun h => by have : (0 : ℕ) = 1 := congrArg Fin.val h; omega
    have hw := degenerate_2d_rotation_continuum_witness H μ (b.orthonormal.1 i0) (b.orthonormal.1 i1)
      (by simpa using b.orthonormal.2 hi01) (Module.End.mem_eigenspace_iff.mp (b i0).2)
      (Module.End.mem_eigenspace_iff.mp (b i1).2) (Real.pi / 4)
    have hsin_ne : Real.sin (Real.pi / 4) ≠ 0 := by rw [Real.sin_pi_div_four]; positivity
    exact hw.2.2.2.2.2.2 hsin_ne
      (huniq _ (b i0 : E) hw.2.2.2.1 (Module.End.mem_eigenspace_iff.mp (b i0).2) hw.1 (b.orthonormal.1 i0))
  · exact fun hsimple _ _ hu₁ hu₂ hn₁ hn₂ => simple_eigenvalue_unique_up_to_sign H μ hsimple hu₁ hu₂ hn₁ hn₂

end DegenerateEigenspaceNonIdentifiability

end

end AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness
