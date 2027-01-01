import Mathlib
import AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability.BalancedSignature
import AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability.CubicTensor

/-!
# Breaking `O(k)` Rotational Degeneracy on Tied Collinear Orthonormal SwiGLU Neurons

For tied collinear orthonormal neurons (`w_i = u_i = e_i`, `Orthonormal ℝ e`) with equal nonzero
readout weights `⟨v, d_i⟩ = λ` (or signed weights `s_i * λ`, `s_i ∈ {1, -1}`), the quadratic
operator `pearceOp` is invariant under orthogonal rotations `Q ∈ O(k)`. Matching `swigluCubicForm`
on the rotated tied basis `e'_i = ∑_j Q i j • e_j` collapses `Q ∈ O(k)` to pure permutations `S_k`
(for equal weights) and to signed permutations `S_k ⋉ {±1}^k` (for signed weights), accompanied by
a 2-D `π/4` breaking witness and an `ℝ²` inhabitation witness. Note: the tied collinear
orthonormal hypothesis is essential; on general degenerate Pearce eigenspaces without tied
collinearity, `swigluCubicForm` can vanish identically (e.g., `H = 6 I` with `T_v = 0`).
-/

set_option autoImplicit false

namespace AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability
open VerificationKernel.Foundations.DecisionContracts
open AtlasWhitebox.DecisionContracts

open scoped BigOperators
open Finset Matrix
open AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
open AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness
open VerificationKernel.Foundations.Editing.IndefiniteNullConeControl
open AtlasWhitebox.Editing.IndefiniteNullConeControl

noncomputable section

section OrthogonalDegeneracyBreaking

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Orthogonal signed-permutation rigidity lemma (`O(k) → signed permutations`):**
if `Q ∈ O(k)` and signs `s, s' : Fin k → ℝ` (`s i, s' i ∈ {1, -1}`) preserve the signed cubic
diagonal form `∑_i s'_i (Q i j)³ = s_j` for all `j : Fin k`, then `Q` is a signed permutation
matrix: there exists `π : Equiv.Perm (Fin k)` such that for every `i : Fin k`,
`Q i (π i) ∈ {1, -1}`, `∀ j ≠ π i, Q i j = 0`, and `s' i * Q i (π i) = s (π i)`. -/
theorem orthogonal_matrix_cubic_eq_signed_perm {k : ℕ}
    (Q : Matrix.orthogonalGroup (Fin k) ℝ)
    (s s' : Fin k → ℝ)
    (hs : ∀ i : Fin k, s i = 1 ∨ s i = -1)
    (hs' : ∀ i : Fin k, s' i = 1 ∨ s' i = -1)
    (hcubic : ∀ j : Fin k, ∑ i : Fin k, s' i * (Q.1 i j) ^ 3 = s j) :
    ∃ π : Equiv.Perm (Fin k),
      (∀ i : Fin k, (Q.1 i (π i) = 1 ∨ Q.1 i (π i) = -1) ∧
        (∀ j : Fin k, j ≠ π i → Q.1 i j = 0) ∧
        s' i * Q.1 i (π i) = s (π i)) := by
  have hQQt : Q.1 * Q.1ᵀ = 1 := by
    simpa [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial] using
      (Unitary.mem_iff.mp Q.2).2
  have hQtQ : Q.1ᵀ * Q.1 = 1 := by
    simpa [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial] using
      (Unitary.mem_iff.mp Q.2).1
  have hcol_sq : ∀ j, ∑ i : Fin k, (Q.1 i j) ^ 2 = 1 := fun j => by
    have h := congrFun (congrFun hQtQ j) j
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply_eq] at h
    simpa only [sq] using h
  have hrow_sq : ∀ i, ∑ j : Fin k, (Q.1 i j) ^ 2 = 1 := fun i => by
    have h := congrFun (congrFun hQQt i) i
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply_eq] at h
    simpa only [sq] using h
  have habs_s : ∀ i, |s i| = 1 := fun i => by rcases hs i with h | h <;> simp [h]
  have habs_s' : ∀ i, |s' i| = 1 := fun i => by rcases hs' i with h | h <;> simp [h]
  have hentry_abs_le1 : ∀ i j, |Q.1 i j| ≤ 1 := fun i j => by
    have hle : (Q.1 i j) ^ 2 ≤ 1 := hcol_sq j ▸
      Finset.single_le_sum (fun i' _ => sq_nonneg (Q.1 i' j)) (Finset.mem_univ i)
    rw [← sq_abs] at hle; nlinarith [abs_nonneg (Q.1 i j)]
  have hentry_zero_or_one : ∀ i j, Q.1 i j = 0 ∨ |Q.1 i j| = 1 := fun i j => by
    have htri : (1 : ℝ) ≤ ∑ i' : Fin k, |Q.1 i' j| ^ 3 := by
      calc (1 : ℝ) = |∑ i' : Fin k, s' i' * (Q.1 i' j) ^ 3| := by rw [hcubic j, habs_s j]
        _ ≤ ∑ i' : Fin k, |s' i' * (Q.1 i' j) ^ 3| := Finset.abs_sum_le_sum_abs _ _
        _ = ∑ i' : Fin k, |Q.1 i' j| ^ 3 :=
          Finset.sum_congr rfl fun i' _ => by rw [abs_mul, habs_s' i', one_mul, abs_pow]
    have hterm_nn : ∀ i', 0 ≤ (Q.1 i' j) ^ 2 - |Q.1 i' j| ^ 3 := fun i' => by
      rw [← sq_abs]; nlinarith [hentry_abs_le1 i' j, abs_nonneg (Q.1 i' j), sq_nonneg |Q.1 i' j|]
    have hsum_zero : ∑ i' : Fin k, ((Q.1 i' j) ^ 2 - |Q.1 i' j| ^ 3) = 0 :=
      le_antisymm (by rw [Finset.sum_sub_distrib, hcol_sq j]; linarith)
        (Finset.sum_nonneg fun i' _ => hterm_nn i')
    have hzero := (Finset.sum_eq_zero_iff_of_nonneg (fun i' _ => hterm_nn i')).mp
      hsum_zero i (Finset.mem_univ i)
    rw [← sq_abs] at hzero
    rcases mul_eq_zero.mp (show |Q.1 i j| ^ 2 * (1 - |Q.1 i j|) = 0 by linarith) with h0 | h1
    · exact Or.inl (abs_eq_zero.mp (sq_eq_zero_iff.mp h0))
    · exact Or.inr (by linarith)
  have hrow_unique : ∀ i, ∃! j, |Q.1 i j| = 1 := fun i => by
    obtain ⟨j₀, hj₀⟩ : ∃ j, |Q.1 i j| = 1 := by
      by_contra hno; push Not at hno
      have h0 : ∑ j : Fin k, (Q.1 i j) ^ 2 = 0 := Finset.sum_eq_zero fun j _ => by
        rw [(hentry_zero_or_one i j).resolve_right (hno j)]; norm_num
      linarith [hrow_sq i]
    refine ⟨j₀, hj₀, fun j hj => by_contra fun hne => ?_⟩
    have hle := Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ ({j₀, j} : Finset _))
      (fun j' _ _ => sq_nonneg (Q.1 i j'))
    rw [Finset.sum_pair (Ne.symm hne), ← sq_abs (Q.1 i j₀), ← sq_abs (Q.1 i j), hj₀, hj] at hle
    linarith [hrow_sq i]
  choose f hf_one hf_uniq using hrow_unique
  have hf_inj : Function.Injective f := fun i₁ i₂ hEq => by_contra fun hne => by
    have hle := Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ ({i₁, i₂} : Finset _))
      (fun i' _ _ => sq_nonneg (Q.1 i' (f i₁)))
    rw [Finset.sum_pair hne, ← sq_abs (Q.1 i₁ (f i₁)), ← sq_abs (Q.1 i₂ (f i₁)), hf_one i₁, hEq, hf_one i₂] at hle
    linarith [hcol_sq (f i₂)]
  let π : Equiv.Perm (Fin k) := Equiv.ofBijective f (Finite.injective_iff_bijective.mp hf_inj)
  refine ⟨π, fun i => ?_⟩
  have hpm : Q.1 i (π i) = 1 ∨ Q.1 i (π i) = -1 := abs_eq (by norm_num : (0 : ℝ) ≤ 1) |>.mp (hf_one i)
  have hother : ∀ j, j ≠ π i → Q.1 i j = 0 := fun j hj =>
    (hentry_zero_or_one i j).resolve_right fun h1 => hj (hf_uniq i j h1)
  have hsign : s' i * Q.1 i (π i) = s (π i) := by
    have hc := hcubic (π i)
    rw [Finset.sum_eq_single i] at hc
    · have hcube : (Q.1 i (π i)) ^ 3 = Q.1 i (π i) := by rcases hpm with h | h <;> rw [h] <;> norm_num
      rwa [hcube] at hc
    · intro i' _ hi'
      have h0 : Q.1 i' (π i) = 0 := (hentry_zero_or_one i' (π i)).resolve_right fun h1 =>
        hi' (π.injective (hf_uniq i' (π i) h1).symm)
      rw [h0]; ring
    · intro hi; exact absurd (Finset.mem_univ i) hi
  exact ⟨hpm, hother, hsign⟩

/-- **Signed tied-collinear `O(k)` identifiability (`S_k ⋉ {±1}^k`):**
for tied collinear orthonormal neurons (`w_i = u_i = e_i`, `Orthonormal ℝ e`) with signed readout
weights `⟨v, d_i⟩ = s_i * lam`, `⟨v, d'_i⟩ = s'_i * lam` (`s_i, s'_i ∈ {1, -1}`, `lam ≠ 0`),
matching `swigluCubicForm` collapses `Q ∈ O(k)` to a signed permutation with sign coupling
`s' i * Q i (π i) = s (π i)`. -/
theorem cubicForm_signed_orthogonal_identifies_signed_perm {k : ℕ}
    (e : Fin k → E) (he : Orthonormal ℝ e)
    (Q : Matrix.orthogonalGroup (Fin k) ℝ)
    (d d' : Fin k → E) (s s' : Fin k → ℝ) (v : E) {lam : ℝ} (hlam : lam ≠ 0)
    (hs : ∀ i : Fin k, s i = 1 ∨ s i = -1)
    (hs' : ∀ i : Fin k, s' i = 1 ∨ s' i = -1)
    (hd : ∀ i : Fin k, inner ℝ v (d i) = s i * lam)
    (hd' : ∀ i : Fin k, inner ℝ v (d' i) = s' i * lam)
    (hEq : ∀ x : E,
      swigluCubicForm Finset.univ (fun i => ∑ j : Fin k, Q.1 i j • e j)
        (fun i => ∑ j : Fin k, Q.1 i j • e j) d' v x =
      swigluCubicForm Finset.univ e e d v x) :
    ∃ π : Equiv.Perm (Fin k),
      ∀ i : Fin k,
        ((∑ j : Fin k, Q.1 i j • e j) = e (π i) ∧ s' i = s (π i)) ∨
        ((∑ j : Fin k, Q.1 i j • e j) = -e (π i) ∧ s' i = -s (π i)) := by
  have horth_e := orthonormal_iff_ite.mp he
  have hinner_Q : ∀ i j, inner ℝ (∑ r : Fin k, Q.1 i r • e r) (e j) = Q.1 i j := fun i j => by
    rw [sum_inner, Finset.sum_eq_single j]
    · rw [real_inner_smul_left, horth_e j j, if_pos rfl, mul_one]
    · intro r _ hrj; rw [real_inner_smul_left, horth_e r j, if_neg hrj, mul_zero]
    · intro hj; exact absurd (Finset.mem_univ j) hj
  have hcubic : ∀ j, ∑ i : Fin k, s' i * (Q.1 i j) ^ 3 = s j := fun j => by
    have hj := hEq (e j)
    unfold swigluCubicForm at hj
    have hlhs : (1 / 4 : ℝ) * ∑ i : Fin k, inner ℝ v (d' i) *
        (inner ℝ (∑ r : Fin k, Q.1 i r • e r) (e j)) ^ 2 *
        inner ℝ (∑ r : Fin k, Q.1 i r • e r) (e j) =
        ((1 / 4 : ℝ) * lam) * ∑ i : Fin k, s' i * (Q.1 i j) ^ 3 := by
      rw [Finset.mul_sum, Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => by rw [hd' i, hinner_Q i j]; ring
    have hrhs : (1 / 4 : ℝ) * ∑ i : Fin k, inner ℝ v (d i) *
        (inner ℝ (e i) (e j)) ^ 2 * inner ℝ (e i) (e j) = ((1 / 4 : ℝ) * lam) * s j := by
      rw [Finset.sum_eq_single j]
      · rw [hd j, horth_e j j, if_pos rfl]; ring
      · intro i _ hij; rw [horth_e i j, if_neg hij]; ring
      · intro hj'; exact absurd (Finset.mem_univ j) hj'
    rw [hlhs, hrhs] at hj
    exact mul_left_cancel₀ (mul_ne_zero (by norm_num) hlam) hj
  obtain ⟨π, hπ⟩ := orthogonal_matrix_cubic_eq_signed_perm Q s s' hs hs' hcubic
  refine ⟨π, fun i => ?_⟩
  have hvec : (∑ j : Fin k, Q.1 i j • e j) = Q.1 i (π i) • e (π i) :=
    Finset.sum_eq_single (π i) (fun j _ hj => by rw [(hπ i).2.1 j hj, zero_smul])
      (fun h => absurd (Finset.mem_univ _) h)
  rcases (hπ i).1 with h1 | hm1
  · exact Or.inl ⟨by rw [hvec, h1, one_smul], by simpa [h1] using (hπ i).2.2⟩
  · exact Or.inr ⟨by rw [hvec, hm1, neg_one_smul], by have := (hπ i).2.2; rw [hm1] at this; linarith⟩

/-- **Tied-collinear `O(k)` collapse to pure permutations `S_k`:**
for tied collinear orthonormal neurons (`w_i = u_i = e_i`, `Orthonormal ℝ e`) with equal nonzero
readout weight `⟨v, d_i⟩ = λ ≠ 0` (where `pearceOp` has full continuous `O(k)` ambiguity),
requiring `swigluCubicForm` to match on the rotated tied basis `e'_i = ∑_j Q i j • e_j` collapses
`Q ∈ O(k)` to a pure permutation matrix `π : Equiv.Perm (Fin k)` (`∀ i, e'_i = e (π i)`),
breaking both continuous `O(k)` rotations and `{±1}^k` sign flips. -/
theorem cubicForm_orthogonal_breaks_Ok_to_perm {k : ℕ}
    (e : Fin k → E) (he : Orthonormal ℝ e)
    (Q : Matrix.orthogonalGroup (Fin k) ℝ)
    (d : Fin k → E) (v : E) {lam : ℝ} (hlam : lam ≠ 0)
    (hd : ∀ i : Fin k, inner ℝ v (d i) = lam)
    (hEq : ∀ x : E,
      swigluCubicForm Finset.univ (fun i => ∑ j : Fin k, Q.1 i j • e j)
        (fun i => ∑ j : Fin k, Q.1 i j • e j) d v x =
      swigluCubicForm Finset.univ e e d v x) :
    ∃ π : Equiv.Perm (Fin k), ∀ i : Fin k, (∑ j : Fin k, Q.1 i j • e j) = e (π i) := by
  obtain ⟨π, hπ⟩ := cubicForm_signed_orthogonal_identifies_signed_perm e he Q d d
    (fun _ => 1) (fun _ => 1) v hlam (fun _ => Or.inl rfl) (fun _ => Or.inl rfl)
    (fun i => by simpa using hd i) (fun i => by simpa using hd i) hEq
  refine ⟨π, fun i => ?_⟩
  rcases hπ i with ⟨h, _⟩ | ⟨_, hne⟩
  · exact h
  · exfalso; norm_num at hne

/-- **2-D `π/4` tied-collinear rotation breaking witness:**
for two orthogonal vectors `e₀, e₁` with `‖e₀‖ = 1` and `⟨v, d_i⟩ = lam ≠ 0`, rotating by `π/4`
(`e'₀ = (1/√2)(e₀ + e₁)`, `e'₁ = (1/√2)(-e₀ + e₁)`) leaves `pearceOp` invariant while changing
`swigluCubicForm` at `e₀` from `lam / 4` to `0`. -/
theorem cubicForm_breaks_2d_rotation_witness {e₀ e₁ d₀ d₁ v : E}
    (he₀ : ‖e₀‖ = 1) (horth : inner ℝ e₀ e₁ = 0)
    {lam : ℝ} (hlam : lam ≠ 0) (hd₀ : inner ℝ v d₀ = lam) (hd₁ : inner ℝ v d₁ = lam) :
    let c : ℝ := (Real.sqrt 2)⁻¹
    let e : Fin 2 → E := ![e₀, e₁]
    let e' : Fin 2 → E := ![c • (e₀ + e₁), c • (-e₀ + e₁)]
    let d : Fin 2 → E := ![d₀, d₁]
    pearceOp Finset.univ e' e' d v = pearceOp Finset.univ e e d v ∧
    swigluCubicForm Finset.univ e e d v e₀ = lam / 4 ∧
    swigluCubicForm Finset.univ e' e' d v e₀ = 0 ∧
    swigluCubicForm Finset.univ e' e' d v e₀ ≠ swigluCubicForm Finset.univ e e d v e₀ := by
  intro c e e' d
  have hc2 : c ^ 2 = 1 / 2 := by
    dsimp only [c]; rw [inv_pow, Real.sq_sqrt (by norm_num)]; norm_num
  have hpearce : pearceOp Finset.univ e' e' d v = pearceOp Finset.univ e e d v := by
    ext x
    rw [pearceOp_apply, pearceOp_apply, Fin.sum_univ_two, Fin.sum_univ_two]
    simp only [e, e', d, Matrix.cons_val_zero, Matrix.cons_val_one, hd₀, hd₁,
      real_inner_smul_left, inner_add_left, inner_neg_left]
    set a0 : ℝ := inner ℝ e₀ x
    set a1 : ℝ := inner ℝ e₁ x
    calc
      (lam / 2) • ((c * (a0 + a1)) • (c • (e₀ + e₁)) + (c * (a0 + a1)) • (c • (e₀ + e₁))) +
        (lam / 2) • ((c * (-a0 + a1)) • (c • (-e₀ + e₁)) + (c * (-a0 + a1)) • (c • (-e₀ + e₁)))
        = (2 * c ^ 2 * lam * a0) • e₀ + (2 * c ^ 2 * lam * a1) • e₁ := by module
      _ = (lam * a0) • e₀ + (lam * a1) • e₁ := by
          rw [show 2 * c ^ 2 * lam * a0 = lam * a0 by rw [hc2]; ring,
              show 2 * c ^ 2 * lam * a1 = lam * a1 by rw [hc2]; ring]
      _ = (lam / 2) • (a0 • e₀ + a0 • e₀) + (lam / 2) • (a1 • e₁ + a1 • e₁) := by module
  have hT_e : swigluCubicForm Finset.univ e e d v e₀ = lam / 4 := by
    simp only [swigluCubicForm, Fin.sum_univ_two, e, d, Matrix.cons_val_zero, Matrix.cons_val_one,
      hd₀, hd₁, real_inner_self_eq_norm_sq, he₀, real_inner_comm e₀ e₁, horth]; ring
  have hT_e' : swigluCubicForm Finset.univ e' e' d v e₀ = 0 := by
    simp only [swigluCubicForm, Fin.sum_univ_two, e', d, Matrix.cons_val_zero, Matrix.cons_val_one,
      hd₀, hd₁, real_inner_smul_left, inner_add_left, inner_neg_left,
      real_inner_self_eq_norm_sq, he₀, real_inner_comm e₀ e₁, horth]; ring
  exact ⟨hpearce, hT_e, hT_e', by rw [hT_e, hT_e']; exact (div_ne_zero hlam (by norm_num)).symm⟩

/-- **Non-vacuous inhabitation witness on `EuclideanSpace ℝ (Fin 2)`:**
simultaneously witnesses (1) single-neuron `(1+, 1-)` balanced signature (`IsIndefiniteOn`),
(2) single-neuron `w_g ↔ w_u` swap breaking (`pearceOp` invariant while `swigluCubicForm`
differs), and (3) `π/4` tied-collinear `O(2)` breaking (`lam / 4 = 1 / 4 ≠ 0`) on standard
orthonormal basis vectors `e₀ = (1, 0), e₁ = (0, 1)`. -/
theorem swiglu_discoveryB_nonvacuous_witness :
    let e₀ : EuclideanSpace ℝ (Fin 2) := WithLp.toLp 2 ![(1 : ℝ), 0]
    let e₁ : EuclideanSpace ℝ (Fin 2) := WithLp.toLp 2 ![(0 : ℝ), 1]
    IsIndefiniteOn (pearceOp ({()} : Finset Unit) (fun _ => e₀) (fun _ => e₁) (fun _ => e₀) e₀) ⊤ ∧
    (∃ x : EuclideanSpace ℝ (Fin 2),
      swigluCubicForm ({()} : Finset Unit) (fun _ => e₀) (fun _ => e₁) (fun _ => e₀) e₀ x ≠
      swigluCubicForm ({()} : Finset Unit) (fun _ => e₁) (fun _ => e₀) (fun _ => e₀) e₀ x) ∧
    swigluCubicForm Finset.univ ![(Real.sqrt 2)⁻¹ • (e₀ + e₁), (Real.sqrt 2)⁻¹ • (-e₀ + e₁)]
      ![(Real.sqrt 2)⁻¹ • (e₀ + e₁), (Real.sqrt 2)⁻¹ • (-e₀ + e₁)] ![e₀, e₀] e₀ e₀ ≠
    swigluCubicForm Finset.univ ![e₀, e₁] ![e₀, e₁] ![e₀, e₀] e₀ e₀ := by
  intro e₀ e₁
  have he₀_sq : inner ℝ e₀ e₀ = 1 := by
    rw [EuclideanSpace.inner_eq_star_dotProduct]; simp [e₀, dotProduct, Fin.sum_univ_two]
  have he₁_sq : inner ℝ e₁ e₁ = 1 := by
    rw [EuclideanSpace.inner_eq_star_dotProduct]; simp [e₁, dotProduct, Fin.sum_univ_two]
  have he₀_norm : ‖e₀‖ = 1 := by
    have := real_inner_self_eq_norm_sq e₀; rw [he₀_sq] at this; nlinarith [norm_nonneg e₀]
  have he₁_norm : ‖e₁‖ = 1 := by
    have := real_inner_self_eq_norm_sq e₁; rw [he₁_sq] at this; nlinarith [norm_nonneg e₁]
  have horth : inner ℝ e₀ e₁ = 0 := by
    simp [e₀, e₁, EuclideanSpace.inner_eq_star_dotProduct, dotProduct, Fin.sum_univ_two]
  have hc : inner ℝ e₀ e₀ ≠ 0 := by rw [he₀_sq]; norm_num
  have hnc : |inner ℝ e₀ e₁| < ‖e₀‖ * ‖e₁‖ := by rw [horth, he₀_norm, he₁_norm]; norm_num
  have he₀_ne : e₀ ≠ 0 := fun h => by rw [h, norm_zero] at he₀_norm; norm_num at he₀_norm
  have he₁_ne : e₁ ≠ 0 := fun h => by rw [h, norm_zero] at he₁_norm; norm_num at he₁_norm
  have hne01 : e₀ ≠ e₁ := fun h => by rw [h, he₁_sq] at horth; norm_num at horth
  exact ⟨(single_neuron_balanced_signature hc hnc).2.2.2.2.2.2.2,
    (pearceOp_swap_invariant_cubicForm_breaks hc he₀_ne he₁_ne hne01).2,
    (cubicForm_breaks_2d_rotation_witness he₀_norm horth one_ne_zero he₀_sq he₀_sq).2.2.2⟩

end OrthogonalDegeneracyBreaking

end

end AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability
