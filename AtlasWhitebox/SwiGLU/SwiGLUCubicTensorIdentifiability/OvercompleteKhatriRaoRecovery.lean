import Mathlib
import AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability.CubicTensor
import AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability.ObliqueJennrichRecovery

/-!
# Overcomplete (`k > d_in`) Khatri–Rao Lifted Jennrich Identifiability & Degree-5 SwiGLU Extraction

Breaks the `k ≤ d_in` rank ceiling of 2-slice matrix-pencil Jennrich (`ObliqueJennrichRecovery`) by
lifting SwiGLU's higher-order odd Taylor tensors into the `d_in²`-dimensional Khatri–Rao space
(`[Classical.choice, Quot.sound, propext]` only, `0 sorry`):

1. **Khatri–Rao Product (`khatriRao`) & Exact Gram–Hadamard Identity (`KR1`):**
   - `(khatriRao A B)ᵀ * khatriRao A B = (Aᵀ * A) ∘ (Bᵀ * B)` entrywise (`khatriRao_gram_eq_hadamard`).
2. **Single-Pencil Overcomplete Impossibility Theorem (`KR2`):**
   - `overcomplete_single_pencil_impossible`: for `d < k`, NO single `d × d` matrix `M` can possess
     `k` nonzero eigenvectors in `ℝ^d` with pairwise-distinct eigenvalues — proving formally why
     standard 2-slice Jennrich (`T₁ T₂⁻¹ ∈ ℝ^{d_in × d_in}`) cannot recover `k > d_in` neurons.
3. **Overcomplete Khatri–Rao Lifted Jennrich Uniqueness & Rank-1 Factor Extraction (`KR3`, `KR4`):**
   - `liftedKhatriRaoSlice_biorthogonal_reduce` & `khatriRao_jennrich_overcomplete_unique_atom`:
     whenever `LA * khatriRao A A = 1` (achievable up to `k ≤ d_in (d_in + 1) / 2`, strictly
     exceeding `d_in` for all `d_in ≥ 2`) and slice ratios `ρ : k → ℝ` are injective, every nonzero
     eigenvector uniquely isolates a single rank-1 self-outer column `a_{i₀} ⊗ a_{i₀}`.
   - `unit_self_outer_identifies_up_to_sign`: recovering `u ⊗ u = c • (a ⊗ a)` on unit vectors
     uniquely identifies `u = a ∨ u = -a`.
   - `untied_order3_biorthogonal_unmixing`: applying `LA` to the order-3 SwiGLU flattening
     `khatriRao A A * (khatriRao B D)ᵀ` recovers `(khatriRao B D)ᵀ` identically with zero sibling
     leakage, isolating each untied outer product `b_i ⊗ d_i`.
4. **Degree-5 Odd-Part SwiGLU Taylor Extraction (`KR5`):**
   - `sigmoid_cubic_remainder_div_cube_tendsto`: `(σ(z) - 1/2 - z/4) / z³ → -1/48` as `z → 0, z ≠ 0`.
   - `swiglu_odd_sub_cubic_div_pow5_tendsto_quinticForm`: subtracting `t³ * swigluCubicForm` from
     the odd part of a bias-free SwiGLU MLP and dividing by `t⁵` converges to
     `swigluQuinticForm = -(1/48) ∑ ⟨v, d_j⟩ ⟨w_j, x⟩⁴ ⟨u_j, x⟩`, supplying the 4-gate-copy tensor
     whose `(2, 2)` unfolding forms `khatriRao A A`.
5. **Explicit Integer `2×` Overcomplete Witness (`d = 3, k = 6 > 3`):**
   - `witOvercompleteA : Matrix (Fin 3) (Fin 6) ℝ` and `witOvercompleteLA : Matrix (Fin 6) (Fin 3 × Fin 3) ℝ`
     with entries in `{-1, 0, 1}` satisfying `witOvercompleteLA * khatriRao witOvercompleteA witOvercompleteA = 1`
     while every `3 × 3` single-mode pencil is provably impossible (`3 < 6`).

Literature: Khatri & Rao (*Sankhyā* 1968); De Lathauwer (*SIAM J. Matrix Anal. Appl.* 2006);
De Lathauwer, Castaing & Cardoso (*IEEE Trans. Signal Process.* 2007, FOOBI); Bhaskara, Charikar,
Moitra & Vijayaraghavan (*STOC* 2014, smoothed overcomplete tensor decomposition).
-/

set_option autoImplicit false

namespace AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability

open scoped BigOperators Matrix
open Finset Filter Topology Matrix
open AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear

noncomputable section

/-! ## Section 1: Khatri–Rao Product & Exact Gram–Hadamard Identity (`KR1`) -/

section KhatriRaoAlgebra

/-- Columnwise Kronecker (Khatri–Rao) product `A ⊙ B : ℝ^{(d₁ × d₂) × k}`. -/
def khatriRao {d₁ d₂ k : Type*} (A : Matrix d₁ k ℝ) (B : Matrix d₂ k ℝ) :
    Matrix (d₁ × d₂) k ℝ :=
  Matrix.of fun pq i => A pq.1 i * B pq.2 i

@[simp] theorem khatriRao_apply {d₁ d₂ k : Type*} (A : Matrix d₁ k ℝ) (B : Matrix d₂ k ℝ)
    (pq : d₁ × d₂) (i : k) :
    khatriRao A B pq i = A pq.1 i * B pq.2 i := rfl

/-- **Exact Khatri–Rao Gram–Hadamard Identity (`KR1`):**
`((A ⊙ B)ᵀ (A ⊙ B))_{i, j} = (Aᵀ A)_{i, j} * (Bᵀ B)_{i, j}`. -/
theorem khatriRao_gram_eq_hadamard {d₁ d₂ k : Type*} [Fintype d₁] [Fintype d₂]
    (A : Matrix d₁ k ℝ) (B : Matrix d₂ k ℝ) (i j : k) :
    ((khatriRao A B)ᵀ * khatriRao A B) i j = (Aᵀ * A) i j * (Bᵀ * B) i j := by
  simp only [Matrix.mul_apply, Matrix.transpose_apply, khatriRao_apply, Fintype.sum_prod_type]
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun q _ => by ring

end KhatriRaoAlgebra

/-! ## Section 2: Single-Pencil Overcomplete Impossibility Theorem (`KR2`) -/

section SinglePencilImpossibility

private theorem finset_eigenvectors_linear_zero {d k : ℕ}
    (M : Matrix (Fin d) (Fin d) ℝ) (v : Fin k → Fin d → ℝ) (μ : Fin k → ℝ)
    (hdist : Function.Injective μ) (hnz : ∀ i : Fin k, v i ≠ 0)
    (heig : ∀ i : Fin k, M *ᵥ (v i) = μ i • (v i)) :
    ∀ (s : Finset (Fin k)) (c : Fin k → ℝ),
      (∑ i ∈ s, c i • v i) = 0 → ∀ i ∈ s, c i = 0 := by
  intro s
  induction s using Finset.induction_on with
  | empty =>
    intro _ _ i hi
    exact False.elim (Finset.notMem_empty i hi)
  | @insert a s ha_not ih =>
    intro c hsum
    have hsplit : c a • v a + ∑ i ∈ s, c i • v i = 0 := by
      simpa [Finset.sum_insert ha_not] using hsum
    -- Apply `M.mulVec` to `hsplit`
    have hM0 : M *ᵥ (c a • v a + ∑ i ∈ s, c i • v i) = 0 := by
      rw [hsplit, Matrix.mulVec_zero]
    have hM_sum : M *ᵥ (∑ i ∈ s, c i • v i) = ∑ i ∈ s, (c i * μ i) • v i := by
      have hlin : (Matrix.mulVecLin M) (∑ i ∈ s, c i • v i) =
          ∑ i ∈ s, (Matrix.mulVecLin M) (c i • v i) :=
        map_sum (Matrix.mulVecLin M) (fun i => c i • v i) s
      simp only [Matrix.mulVecLin_apply, Matrix.mulVec_smul] at hlin
      rw [hlin]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [heig i, smul_smul]
    have hM : (c a * μ a) • v a + ∑ i ∈ s, (c i * μ i) • v i = 0 := by
      rw [Matrix.mulVec_add, Matrix.mulVec_smul, heig a, smul_smul, hM_sum] at hM0
      exact hM0
    -- Scale `hsplit` by `μ a`
    have hμ : (c a * μ a) • v a + ∑ i ∈ s, (c i * μ a) • v i = 0 := by
      have h1 := congrArg (fun z : Fin d → ℝ => μ a • z) hsplit
      rw [smul_zero, smul_add, smul_smul, Finset.smul_sum] at h1
      have hmul_comm : μ a * c a = c a * μ a := mul_comm _ _
      rw [hmul_comm] at h1
      refine Eq.trans ?_ h1
      congr 1
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [smul_smul, mul_comm]
    -- Subtract to eliminate `v a`
    have hdiff : ∑ i ∈ s, (c i * (μ i - μ a)) • v i = 0 := by
      have hsub : ((c a * μ a) • v a + ∑ i ∈ s, (c i * μ i) • v i) -
          ((c a * μ a) • v a + ∑ i ∈ s, (c i * μ a) • v i) = 0 := by
        rw [hM, hμ, sub_self]
      have hre : ((c a * μ a) • v a + ∑ i ∈ s, (c i * μ i) • v i) -
          ((c a * μ a) • v a + ∑ i ∈ s, (c i * μ a) • v i) =
          ∑ i ∈ s, ((c i * μ i) • v i - (c i * μ a) • v i) := by
        rw [add_sub_add_left_eq_sub, Finset.sum_sub_distrib]
      rw [hre] at hsub
      refine Eq.trans ?_ hsub
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [← sub_smul]
      congr 1
      ring
    have hcs : ∀ i ∈ s, c i = 0 := by
      intro i hi
      have h0 := ih (fun j => c j * (μ j - μ a)) hdiff i hi
      have hne_ia : i ≠ a := fun hEq => ha_not (hEq ▸ hi)
      have hne_μ : μ i - μ a ≠ 0 := sub_ne_zero.mpr fun hEq => hne_ia (hdist hEq)
      exact (mul_eq_zero.mp h0).resolve_right hne_μ
    have hsum_s_zero : (∑ i ∈ s, c i • v i) = 0 :=
      Finset.sum_eq_zero fun i hi => by rw [hcs i hi, zero_smul]
    rw [hsum_s_zero, add_zero] at hsplit
    have hca : c a = 0 := (smul_eq_zero.mp hsplit).resolve_right (hnz a)
    intro i hi
    rcases Finset.mem_insert.mp hi with rfl | his
    · exact hca
    · exact hcs i his

/-- **Overcomplete Single-Pencil Impossibility Theorem (`KR2`):**
Whenever `d < k`, NO `d × d` matrix `M` can admit `k` nonzero eigenvectors in `ℝ^d` with
pairwise-distinct eigenvalues `μ` — proving that standard 2-slice `d_in × d_in` Jennrich pencils
cannot unmix `k > d_in` overcomplete SwiGLU neurons. -/
theorem overcomplete_single_pencil_impossible {d k : ℕ} (hk : d < k)
    (M : Matrix (Fin d) (Fin d) ℝ) (v : Fin k → Fin d → ℝ) (μ : Fin k → ℝ)
    (hdist : Function.Injective μ) (hnz : ∀ i : Fin k, v i ≠ 0) :
    ¬ (∀ i : Fin k, M *ᵥ (v i) = μ i • (v i)) := by
  intro heig
  have hli : LinearIndependent ℝ v := by
    rw [Fintype.linearIndependent_iff]
    intro c hc i
    exact finset_eigenvectors_linear_zero M v μ hdist hnz heig Finset.univ c hc i (Finset.mem_univ i)
  have hcard := hli.fintype_card_le_finrank
  rw [Fintype.card_fin, Module.finrank_fin_fun] at hcard
  omega

end SinglePencilImpossibility

/-! ## Section 3: Overcomplete Khatri–Rao Lifted Jennrich & Untied `(B, D)` Unmixing (`KR3`, `KR4`) -/

section OvercompleteKhatriRaoJennrich

/-- Lifted Khatri–Rao slice `(A₁ ⊙ A₂) diag(α) (B₁ ⊙ B₂)ᵀ : ℝ^{(d₁×d₂) × (m₁×m₂)}`. -/
def liftedKhatriRaoSlice {d₁ d₂ m₁ m₂ k : Type*} [Fintype k] [DecidableEq k]
    (A₁ : Matrix d₁ k ℝ) (A₂ : Matrix d₂ k ℝ)
    (B₁ : Matrix m₁ k ℝ) (B₂ : Matrix m₂ k ℝ) (α : k → ℝ) :
    Matrix (d₁ × d₂) (m₁ × m₂) ℝ :=
  khatriRao A₁ A₂ * Matrix.diagonal α * (khatriRao B₁ B₂)ᵀ

/-- Biorthogonal left-inverse reduction of `liftedKhatriRaoSlice` to `Matrix.diagonal α`. -/
theorem liftedKhatriRaoSlice_biorthogonal_reduce {d₁ d₂ m₁ m₂ k : Type*}
    [Fintype d₁] [Fintype d₂] [Fintype m₁] [Fintype m₂] [Fintype k] [DecidableEq k]
    (A₁ : Matrix d₁ k ℝ) (A₂ : Matrix d₂ k ℝ)
    (B₁ : Matrix m₁ k ℝ) (B₂ : Matrix m₂ k ℝ)
    (LA : Matrix k (d₁ × d₂) ℝ) (LB : Matrix k (m₁ × m₂) ℝ)
    (hLA : LA * khatriRao A₁ A₂ = 1) (hLB : LB * khatriRao B₁ B₂ = 1) (α : k → ℝ) :
    LA * liftedKhatriRaoSlice A₁ A₂ B₁ B₂ α * LBᵀ = Matrix.diagonal α := by
  unfold liftedKhatriRaoSlice
  have hB : (khatriRao B₁ B₂)ᵀ * LBᵀ = 1 := by
    rw [← Matrix.transpose_mul, hLB, Matrix.transpose_one]
  calc LA * (khatriRao A₁ A₂ * Matrix.diagonal α * (khatriRao B₁ B₂)ᵀ) * LBᵀ
      = (LA * khatriRao A₁ A₂) * Matrix.diagonal α * ((khatriRao B₁ B₂)ᵀ * LBᵀ) := by
          simp only [Matrix.mul_assoc]
    _ = Matrix.diagonal α := by rw [hLA, hB, Matrix.one_mul, Matrix.mul_one]

/-- **Overcomplete Khatri–Rao Lifted Jennrich Atom Uniqueness (`KR3`):**
whenever `LA * khatriRao A A = 1` and slice ratios `ρ : k → ℝ` are injective, any nonzero reduced
eigenvector `w : k → ℝ` (`diagonal ρ *ᵥ w = μ • w`) maps under `khatriRao A A` to a nonzero scalar
multiple of a unique self-outer column `a_{i₀} ⊗ a_{i₀}` (`∃! i₀, ∃ c ≠ 0, ...`). -/
theorem khatriRao_jennrich_overcomplete_unique_atom {d k : Type*}
    [Fintype d] [Fintype k] [DecidableEq k]
    (A : Matrix d k ℝ) (LA : Matrix k (d × d) ℝ)
    (hLA : LA * khatriRao A A = 1)
    (ρ : k → ℝ) (hdist : Function.Injective ρ)
    {w : k → ℝ} (hw : w ≠ 0) {μ : ℝ}
    (heig : Matrix.diagonal ρ *ᵥ w = μ • w) :
    ∃! i₀ : k, ∃ c : ℝ, c ≠ 0 ∧
      khatriRao A A *ᵥ w = c • (fun pq : d × d => A pq.1 i₀ * A pq.2 i₀) := by
  have h1 : (1 * Matrix.diagonal ρ * 1 : Matrix k k ℝ) *ᵥ w = μ • w := by
    simpa using heig
  obtain ⟨i₀, ⟨c, hc, hw_eq⟩, huniq⟩ :=
    jennrich_oblique_eigenvec_unique_atom (1 : Matrix k k ℝ) (1 : Matrix k k ℝ)
      (Matrix.mul_one 1) (Matrix.mul_one 1) ρ hdist hw h1
  refine ⟨i₀, ⟨c, hc, ?_⟩, ?_⟩
  · rw [hw_eq, Matrix.mulVec_smul]
    congr 1
    ext pq
    simp [Matrix.mulVec, dotProduct, Matrix.one_apply, khatriRao_apply]
  · intro i₁ ⟨c₁, hc₁, hv₁⟩
    apply huniq i₁
    refine ⟨c₁, hc₁, ?_⟩
    have hmul := congrArg (LA *ᵥ ·) hv₁
    rw [Matrix.mulVec_mulVec, hLA, Matrix.one_mulVec, Matrix.mulVec_smul] at hmul
    rw [hmul]
    congr 1
    ext j
    have hcol : (LA * khatriRao A A) j i₁ = (1 : Matrix k k ℝ) j i₁ :=
      congrFun (congrFun hLA j) i₁
    simpa [Matrix.mul_apply, Matrix.mulVec, dotProduct, khatriRao_apply, Matrix.one_apply,
      eq_comm] using hcol

/-- Basis-independent SVD-subspace version: in ANY invertible `k × k` reduced basis `X` of the
column space of `khatriRao A A`, eigenvectors of `X diag(ρ) X⁻¹` lift uniquely via `(A ⊙ A) X⁻¹`
to scaled self-outer atoms `c • (a_{i₀} ⊗ a_{i₀})`. -/
theorem khatriRao_subspace_jennrich_unique_atom {d k : Type*}
    [Fintype d] [Fintype k] [DecidableEq k]
    (A : Matrix d k ℝ) (LA : Matrix k (d × d) ℝ) (hLA : LA * khatriRao A A = 1)
    (X X_inv : Matrix k k ℝ) (hX_left : X_inv * X = 1) (hX_right : X * X_inv = 1)
    (ρ : k → ℝ) (hdist : Function.Injective ρ)
    {v : k → ℝ} (hv : v ≠ 0) {μ : ℝ}
    (heig : (X * Matrix.diagonal ρ * X_inv) *ᵥ v = μ • v) :
    ∃! i₀ : k, ∃ c : ℝ, c ≠ 0 ∧
      (khatriRao A A * X_inv) *ᵥ v = c • (fun pq : d × d => A pq.1 i₀ * A pq.2 i₀) := by
  set w : k → ℝ := X_inv *ᵥ v
  have hw_ne : w ≠ 0 := by
    intro h0
    apply hv
    calc v = (X * X_inv) *ᵥ v := by rw [hX_right, Matrix.one_mulVec]
      _ = X *ᵥ w := (Matrix.mulVec_mulVec v X X_inv).symm
      _ = 0 := by rw [h0, Matrix.mulVec_zero]
  have hw_eig : Matrix.diagonal ρ *ᵥ w = μ • w := by
    have hm := congrArg (X_inv *ᵥ ·) heig
    calc Matrix.diagonal ρ *ᵥ w
        = ((X_inv * X) * Matrix.diagonal ρ * X_inv) *ᵥ v := by
            rw [hX_left, Matrix.one_mul, Matrix.mulVec_mulVec]
      _ = X_inv *ᵥ ((X * Matrix.diagonal ρ * X_inv) *ᵥ v) := by
            simp only [Matrix.mulVec_mulVec, Matrix.mul_assoc]
      _ = μ • w := by rw [hm, Matrix.mulVec_smul]
  simpa only [w, Matrix.mulVec_mulVec] using
    khatriRao_jennrich_overcomplete_unique_atom A LA hLA ρ hdist hw_ne hw_eig

/-- **Rank-1 Self-Outer Factor Identification Up to Sign:**
if unit vectors `u, a : d → ℝ` (`u ⬝ᵥ u = 1`, `a ⬝ᵥ a = 1`) satisfy `∀ p q, u p * u q = c * (a p * a q)`,
then `c = 1` and `u = a ∨ u = -a`. -/
theorem unit_self_outer_identifies_up_to_sign {d : Type*} [Fintype d]
    {u a : d → ℝ} {c : ℝ}
    (hu : u ⬝ᵥ u = 1) (ha : a ⬝ᵥ a = 1)
    (houter : ∀ p q : d, u p * u q = c * (a p * a q)) :
    c = 1 ∧ (u = a ∨ u = -a) := by
  have hc1 : c = 1 := by
    have hdiag : ∑ p : d, u p * u p = c * ∑ p : d, a p * a p := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun p _ => houter p p
    change u ⬝ᵥ u = c * (a ⬝ᵥ a) at hdiag
    rw [hu, ha, mul_one] at hdiag
    exact hdiag.symm
  subst hc1
  have hex : ∃ q₀ : d, a q₀ ≠ 0 := by
    by_contra hall
    have ha0 : ∀ p : d, a p = 0 := fun p => by_contra fun hp => hall ⟨p, hp⟩
    have hz : a ⬝ᵥ a = 0 := Finset.sum_eq_zero fun p _ => by simp [ha0 p]
    linarith
  rcases hex with ⟨q₀, hq₀⟩
  have hsq : (u q₀ - a q₀) * (u q₀ + a q₀) = 0 := by
    have hqq := houter q₀ q₀
    linarith
  refine ⟨rfl, ?_⟩
  rcases mul_eq_zero.mp hsq with hpos | hneg
  · left
    have huq : u q₀ = a q₀ := sub_eq_zero.mp hpos
    funext p
    have hp := houter p q₀
    rw [one_mul, huq] at hp
    exact mul_right_cancel₀ hq₀ hp
  · right
    have huq : u q₀ = -a q₀ := eq_neg_of_add_eq_zero_left hneg
    funext p
    have hp := houter p q₀
    rw [one_mul, huq] at hp
    have hp' : (-u p) * a q₀ = a p * a q₀ := by linarith
    have hneg_eq := mul_right_cancel₀ hq₀ hp'
    simp only [Pi.neg_apply]
    linarith

/-- **Untied Order-3 `(B, D)` Biorthogonal Unmixing (`KR4`):**
once `A` is known and `LA * khatriRao A A = 1`, left-multiplying the order-3 SwiGLU flattening
`khatriRao A A * (khatriRao B D)ᵀ` by `LA` recovers `(khatriRao B D)ᵀ` identically (`i`-th row
equals `b_i ⊗ d_i` with zero sibling cross-talk). -/
theorem untied_order3_biorthogonal_unmixing {d_in d_out k : Type*}
    [Fintype d_in] [Fintype k] [DecidableEq k]
    (A : Matrix d_in k ℝ) (LA : Matrix k (d_in × d_in) ℝ)
    (B : Matrix d_in k ℝ) (D : Matrix d_out k ℝ)
    (hLA : LA * khatriRao A A = 1) :
    LA * (khatriRao A A * (khatriRao B D)ᵀ) = (khatriRao B D)ᵀ := by
  rw [← Matrix.mul_assoc, hLA, Matrix.one_mul]

end OvercompleteKhatriRaoJennrich

/-! ## Section 4: Degree-5 Odd-Part SwiGLU Taylor Extraction (`KR5`) -/

section QuinticSwiGLUTaylor

/-- **Degree-5 Asymmetric SwiGLU Quintic Form (`swigluQuinticForm`):**
`Q_v(x) = -(1 / 48) ∑_{j ∈ s} ⟨v, d_j⟩ ⟨w_j, x⟩⁴ ⟨u_j, x⟩`. -/
def swigluQuinticForm {J E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (s : Finset J) (w u d : J → E) (v x : E) : ℝ :=
  -(1 / 48 : ℝ) * ∑ j ∈ s, inner ℝ v (d j) * (inner ℝ (w j) x) ^ 4 * inner ℝ (u j) x

/-- Auxiliary numerator residual `R(z) = 2 - 2 e^{-z} - z - z e^{-z} + z³ / 6` for `σ(z) - 1/2 - z/4`. -/
private def sigNumRes (z : ℝ) : ℝ :=
  2 - 2 * Real.exp (-z) - z - z * Real.exp (-z) + (1 / 6 : ℝ) * z ^ 3

private def sigNumRes' (z : ℝ) : ℝ :=
  (1 + z) * Real.exp (-z) - 1 + (1 / 2 : ℝ) * z ^ 2

private def sigNumRes'' (z : ℝ) : ℝ :=
  z * (1 - Real.exp (-z))

private lemma hasDerivAt_exp_neg (z : ℝ) :
    HasDerivAt (fun t : ℝ => Real.exp (-t)) (-Real.exp (-z)) z := by
  have hid : HasDerivAt (fun t : ℝ => t) 1 z := hasDerivAt_id z
  exact hid.neg.exp.congr_deriv (by dsimp; ring)

private lemma hasDerivAt_sigNumRes (z : ℝ) : HasDerivAt sigNumRes (sigNumRes' z) z := by
  unfold sigNumRes sigNumRes'
  have hid : HasDerivAt (fun t : ℝ => t) 1 z := hasDerivAt_id z
  have hexp := hasDerivAt_exp_neg z
  have h1 : HasDerivAt (fun t : ℝ => 2 - 2 * Real.exp (-t)) (0 - 2 * (-Real.exp (-z))) z :=
    (hasDerivAt_const z 2).sub (hexp.const_mul 2)
  have h2 : HasDerivAt (fun t : ℝ => t * Real.exp (-t))
      (1 * Real.exp (-z) + z * (-Real.exp (-z))) z :=
    hid.mul hexp
  have h3 : HasDerivAt (fun t : ℝ => (1 / 6 : ℝ) * t ^ 3)
      ((1 / 6 : ℝ) * ((3 : ℕ) * z ^ (3 - 1))) z :=
    (hasDerivAt_pow 3 z).const_mul (1 / 6 : ℝ)
  exact (((h1.sub hid).sub h2).add h3).congr_deriv (by push_cast; ring)

private lemma hasDerivAt_sigNumRes' (z : ℝ) : HasDerivAt sigNumRes' (sigNumRes'' z) z := by
  unfold sigNumRes' sigNumRes''
  have hid : HasDerivAt (fun t : ℝ => t) 1 z := hasDerivAt_id z
  have hexp := hasDerivAt_exp_neg z
  have h1 : HasDerivAt (fun t : ℝ => (1 + t) * Real.exp (-t))
      (1 * Real.exp (-z) + (1 + z) * (-Real.exp (-z))) z :=
    (hid.const_add 1).mul hexp
  have h2 : HasDerivAt (fun t : ℝ => (1 / 2 : ℝ) * t ^ 2)
      ((1 / 2 : ℝ) * ((2 : ℕ) * z ^ (2 - 1))) z :=
    (hasDerivAt_pow 2 z).const_mul (1 / 2 : ℝ)
  exact ((h1.sub_const 1).add h2).congr_deriv (by push_cast; ring)

private lemma sigNumRes''_bounds {z : ℝ} (hz : |z| ≤ 1 / 2) :
    0 ≤ sigNumRes'' z ∧ sigNumRes'' z ≤ 2 * z ^ 2 := by
  unfold sigNumRes''
  obtain ⟨hlo, hhi⟩ := abs_le.mp hz
  rcases le_total 0 z with hnn | hnp
  · have hexp_ge : 1 - z ≤ Real.exp (-z) := by linarith [Real.add_one_le_exp (-z)]
    have hexp_le : Real.exp (-z) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
    constructor
    · exact mul_nonneg hnn (by linarith)
    · have h1 : 1 - Real.exp (-z) ≤ z := by linarith
      have hmul := mul_le_mul_of_nonneg_left h1 hnn
      nlinarith
  · -- z ≤ 0: let u = -z ∈ [0, 1/2], e^u ≤ 1 + 2u since (1 - u) e^u ≤ 1 and (1 - u)(1 + 2u) ≥ 1
    set u := -z
    have hu0 : 0 ≤ u := by dsimp [u]; linarith
    have hu_half : u ≤ 1 / 2 := by dsimp [u]; linarith
    have hexp_ge1 : 1 ≤ Real.exp u := Real.one_le_exp hu0
    have h1mu_pos : 0 < 1 - u := by linarith
    have hexp_neg : 1 - u ≤ Real.exp (-u) := by linarith [Real.add_one_le_exp (-u)]
    have hprod_le1 : (1 - u) * Real.exp u ≤ 1 := by
      have hmul := mul_le_mul_of_nonneg_right hexp_neg (Real.exp_pos u).le
      rwa [← Real.exp_add, neg_add_cancel, Real.exp_zero] at hmul
    have hexp_le_2u : Real.exp u ≤ 1 + 2 * u := by
      have hquad : 1 ≤ (1 - u) * (1 + 2 * u) := by nlinarith
      have hlt : (1 - u) * Real.exp u ≤ (1 - u) * (1 + 2 * u) := le_trans hprod_le1 hquad
      exact le_of_mul_le_mul_left hlt h1mu_pos
    have hrewrite : z * (1 - Real.exp (-z)) = u * (Real.exp u - 1) := by
      dsimp [u]; ring
    rw [hrewrite]
    constructor
    · exact mul_nonneg hu0 (by linarith)
    · have hmul := mul_le_mul_of_nonneg_left (show Real.exp u - 1 ≤ 2 * u by linarith) hu0
      have hsq : u * (2 * u) = 2 * z ^ 2 := by dsimp [u]; ring
      linarith

private lemma sigNumRes_abs_le {z : ℝ} (hz : |z| ≤ 1 / 2) :
    |sigNumRes z| ≤ (1 / 6 : ℝ) * z ^ 4 := by
  have hI : Convex ℝ (Set.Icc (-(1 / 2 : ℝ)) (1 / 2)) := convex_Icc _ _
  have hz_mem : z ∈ Set.Icc (-(1 / 2 : ℝ)) (1 / 2) := abs_le.mp hz
  have h0_mem : (0 : ℝ) ∈ Set.Icc (-(1 / 2 : ℝ)) (1 / 2) := by norm_num
  -- Monotonicity of `sigNumRes'` on `[-1/2, 1/2]`
  have hmono_d1 : MonotoneOn sigNumRes' (Set.Icc (-(1 / 2 : ℝ)) (1 / 2)) := by
    refine monotoneOn_of_deriv_nonneg hI
      (fun x _ => (hasDerivAt_sigNumRes' x).continuousAt.continuousWithinAt)
      (fun x _ => (hasDerivAt_sigNumRes' x).differentiableAt.differentiableWithinAt) ?_
    intro x hx
    rw [interior_Icc] at hx
    rw [(hasDerivAt_sigNumRes' x).deriv]
    exact (sigNumRes''_bounds (abs_le.mpr ⟨le_of_lt hx.1, le_of_lt hx.2⟩)).1
  -- Monotonicity of `(2/3) x³ - sigNumRes' x` on `[-1/2, 1/2]`
  let gap1 : ℝ → ℝ := fun x => (2 / 3 : ℝ) * x ^ 3 - sigNumRes' x
  have hderiv_gap1 : ∀ x : ℝ, HasDerivAt gap1 (2 * x ^ 2 - sigNumRes'' x) x := fun x => by
    have hp : HasDerivAt (fun t : ℝ => (2 / 3 : ℝ) * t ^ 3) (2 * x ^ 2) x :=
      ((hasDerivAt_pow 3 x).const_mul (2 / 3 : ℝ)).congr_deriv (by push_cast; ring)
    exact hp.sub (hasDerivAt_sigNumRes' x)
  have hmono_gap1 : MonotoneOn gap1 (Set.Icc (-(1 / 2 : ℝ)) (1 / 2)) := by
    refine monotoneOn_of_deriv_nonneg hI
      (fun x _ => (hderiv_gap1 x).continuousAt.continuousWithinAt)
      (fun x _ => (hderiv_gap1 x).differentiableAt.differentiableWithinAt) ?_
    intro x hx
    rw [interior_Icc] at hx
    rw [(hderiv_gap1 x).deriv]
    linarith [(sigNumRes''_bounds (abs_le.mpr ⟨le_of_lt hx.1, le_of_lt hx.2⟩)).2]
  have hd1_zero : sigNumRes' 0 = 0 := by simp [sigNumRes']
  have hgap1_zero : gap1 0 = 0 := by simp [gap1, hd1_zero]
  have hres_zero : sigNumRes 0 = 0 := by simp [sigNumRes]
  let gap0 : ℝ → ℝ := fun x => (1 / 6 : ℝ) * x ^ 4 - sigNumRes x
  have hderiv_gap0 : ∀ x : ℝ, HasDerivAt gap0 (gap1 x) x := fun x => by
    have hp : HasDerivAt (fun t : ℝ => (1 / 6 : ℝ) * t ^ 4) ((2 / 3 : ℝ) * x ^ 3) x :=
      ((hasDerivAt_pow 4 x).const_mul (1 / 6 : ℝ)).congr_deriv (by push_cast; ring)
    exact hp.sub (hasDerivAt_sigNumRes x)
  have hgap0_zero : gap0 0 = 0 := by simp [gap0, hres_zero]
  rcases le_total 0 z with hnn | hnp
  · -- On `[0, 1/2]`: `sigNumRes' ≥ 0` and `gap1 ≥ 0`
    have hI_pos : Convex ℝ (Set.Icc (0 : ℝ) (1 / 2)) := convex_Icc _ _
    have hz_pos : z ∈ Set.Icc (0 : ℝ) (1 / 2) := ⟨hnn, hz_mem.2⟩
    have h0_pos : (0 : ℝ) ∈ Set.Icc (0 : ℝ) (1 / 2) := ⟨le_rfl, by norm_num⟩
    have hmono_res_pos : MonotoneOn sigNumRes (Set.Icc (0 : ℝ) (1 / 2)) := by
      refine monotoneOn_of_deriv_nonneg hI_pos
        (fun x _ => (hasDerivAt_sigNumRes x).continuousAt.continuousWithinAt)
        (fun x _ => (hasDerivAt_sigNumRes x).differentiableAt.differentiableWithinAt) ?_
      intro x hx
      rw [interior_Icc] at hx
      rw [(hasDerivAt_sigNumRes x).deriv]
      have hxI : x ∈ Set.Icc (-(1 / 2 : ℝ)) (1 / 2) := ⟨by linarith [hx.1], le_of_lt hx.2⟩
      have := hmono_d1 h0_mem hxI (le_of_lt hx.1)
      linarith
    have hmono_gap0_pos : MonotoneOn gap0 (Set.Icc (0 : ℝ) (1 / 2)) := by
      refine monotoneOn_of_deriv_nonneg hI_pos
        (fun x _ => (hderiv_gap0 x).continuousAt.continuousWithinAt)
        (fun x _ => (hderiv_gap0 x).differentiableAt.differentiableWithinAt) ?_
      intro x hx
      rw [interior_Icc] at hx
      rw [(hderiv_gap0 x).deriv]
      have hxI : x ∈ Set.Icc (-(1 / 2 : ℝ)) (1 / 2) := ⟨by linarith [hx.1], le_of_lt hx.2⟩
      have := hmono_gap1 h0_mem hxI (le_of_lt hx.1)
      linarith
    have hge0 : 0 ≤ sigNumRes z := by
      have := hmono_res_pos h0_pos hz_pos hnn
      linarith
    have hle4 : sigNumRes z ≤ (1 / 6 : ℝ) * z ^ 4 := by
      have := hmono_gap0_pos h0_pos hz_pos hnn
      dsimp [gap0] at this
      linarith
    rw [abs_of_nonneg hge0]
    exact hle4
  · -- On `[-1/2, 0]`: `sigNumRes' ≤ 0` and `gap1 ≤ 0`
    have hI_neg : Convex ℝ (Set.Icc (-(1 / 2 : ℝ)) 0) := convex_Icc _ _
    have hz_neg : z ∈ Set.Icc (-(1 / 2 : ℝ)) 0 := ⟨hz_mem.1, hnp⟩
    have h0_neg : (0 : ℝ) ∈ Set.Icc (-(1 / 2 : ℝ)) 0 := ⟨by norm_num, le_rfl⟩
    have hanti_res : AntitoneOn sigNumRes (Set.Icc (-(1 / 2 : ℝ)) 0) := by
      refine antitoneOn_of_deriv_nonpos hI_neg
        (fun x _ => (hasDerivAt_sigNumRes x).continuousAt.continuousWithinAt)
        (fun x _ => (hasDerivAt_sigNumRes x).differentiableAt.differentiableWithinAt) ?_
      intro x hx
      rw [interior_Icc] at hx
      rw [(hasDerivAt_sigNumRes x).deriv]
      have hxI : x ∈ Set.Icc (-(1 / 2 : ℝ)) (1 / 2) := ⟨le_of_lt hx.1, by linarith [hx.2]⟩
      have := hmono_d1 hxI h0_mem (le_of_lt hx.2)
      linarith
    have hanti_gap0 : AntitoneOn gap0 (Set.Icc (-(1 / 2 : ℝ)) 0) := by
      refine antitoneOn_of_deriv_nonpos hI_neg
        (fun x _ => (hderiv_gap0 x).continuousAt.continuousWithinAt)
        (fun x _ => (hderiv_gap0 x).differentiableAt.differentiableWithinAt) ?_
      intro x hx
      rw [interior_Icc] at hx
      rw [(hderiv_gap0 x).deriv]
      have hxI : x ∈ Set.Icc (-(1 / 2 : ℝ)) (1 / 2) := ⟨le_of_lt hx.1, by linarith [hx.2]⟩
      have := hmono_gap1 hxI h0_mem (le_of_lt hx.2)
      linarith
    have hge0 : 0 ≤ sigNumRes z := by
      have := hanti_res hz_neg h0_neg hnp
      linarith
    have hle4 : sigNumRes z ≤ (1 / 6 : ℝ) * z ^ 4 := by
      have := hanti_gap0 hz_neg h0_neg hnp
      dsimp [gap0] at this
      linarith
    rw [abs_of_nonneg hge0]
    exact hle4

/-- **Exact Degree-3 Sigmoid Taylor Remainder Limit:**
`(sigmoid z - 1 / 2 - z / 4) / z ^ 3 → -(1 / 48)` as `z → 0, z ≠ 0`. -/
theorem sigmoid_cubic_remainder_div_cube_tendsto :
    Tendsto (fun z : ℝ => (sigmoid z - 1 / 2 - z / 4) / z ^ 3)
      (nhdsWithin 0 ({0} : Set ℝ)ᶜ) (nhds (-(1 / 48 : ℝ))) := by
  have hsplit : ∀ {z : ℝ}, z ≠ 0 →
      (sigmoid z - 1 / 2 - z / 4) / z ^ 3 =
        sigNumRes z / (4 * (1 + Real.exp (-z)) * z ^ 3) - 1 / (24 * (1 + Real.exp (-z))) := by
    intro z hz
    have hden : 1 + Real.exp (-z) ≠ 0 := by positivity
    unfold sigmoid sigNumRes
    field_simp [hz, hden]
    ring
  have hterm1 : Tendsto (fun z : ℝ => sigNumRes z / (4 * (1 + Real.exp (-z)) * z ^ 3))
      (nhdsWithin 0 ({0} : Set ℝ)ᶜ) (nhds 0) := by
    have hupper : Tendsto (fun z : ℝ => (1 / 24 : ℝ) * |z|)
        (nhdsWithin 0 ({0} : Set ℝ)ᶜ) (nhds 0) := by
      have hc : Continuous (fun z : ℝ => (1 / 24 : ℝ) * |z|) :=
        continuous_const.mul continuous_abs
      rw [show nhds (0 : ℝ) = nhds ((1 / 24 : ℝ) * |(0 : ℝ)|) by congr 1; norm_num]
      exact (hc.continuousAt (x := 0)).tendsto.mono_left nhdsWithin_le_nhds
    refine squeeze_zero_norm' ?_ hupper
    have hball : Set.Ioo (-(1 / 2 : ℝ)) (1 / 2) ∈ nhds (0 : ℝ) :=
      Ioo_mem_nhds (by norm_num) (by norm_num)
    filter_upwards [nhdsWithin_le_nhds hball, self_mem_nhdsWithin] with z hzI hzne
    have hz_abs : |z| ≤ 1 / 2 := abs_le.mpr ⟨le_of_lt hzI.1, le_of_lt hzI.2⟩
    have hz_pos : 0 < |z| := abs_pos.mpr hzne
    have hden_ge : 4 ≤ 4 * (1 + Real.exp (-z)) := by linarith [Real.exp_pos (-z)]
    have hres := sigNumRes_abs_le hz_abs
    rw [Real.norm_eq_abs, abs_div, abs_mul, abs_pow, abs_of_pos (by positivity : 0 < 4 * (1 + Real.exp (-z)))]
    have hz4 : z ^ 4 = |z| ^ 4 := by
      calc z ^ 4 = (z ^ 2) ^ 2 := by ring
        _ = (|z| ^ 2) ^ 2 := by rw [sq_abs]
        _ = |z| ^ 4 := by ring
    rw [hz4] at hres
    calc |sigNumRes z| / (4 * (1 + Real.exp (-z)) * |z| ^ 3)
        ≤ ((1 / 6 : ℝ) * |z| ^ 4) / (4 * |z| ^ 3) := by
          apply div_le_div₀ (by positivity) hres (by positivity)
          exact mul_le_mul_of_nonneg_right hden_ge (by positivity)
      _ = (1 / 24 : ℝ) * |z| := by field_simp [hz_pos.ne']; ring
  have hterm2 : Tendsto (fun z : ℝ => 1 / (24 * (1 + Real.exp (-z))))
      (nhdsWithin 0 ({0} : Set ℝ)ᶜ) (nhds (1 / 48 : ℝ)) := by
    have hcont : ContinuousAt (fun z : ℝ => 1 / (24 * (1 + Real.exp (-z)))) 0 := by
      refine continuousAt_const.div ?_ (by positivity)
      exact continuousAt_const.mul (continuousAt_const.add (Real.continuous_exp.comp continuous_neg).continuousAt)
    have hval : (1 / 48 : ℝ) = 1 / (24 * (1 + Real.exp (-(0 : ℝ)))) := by norm_num
    rw [hval]
    exact hcont.tendsto.mono_left nhdsWithin_le_nhds
  have hsub := hterm1.sub hterm2
  rw [zero_sub] at hsub
  refine hsub.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with z hz
  exact (hsplit hz).symm

private lemma sigmoid_scaled_remainder_tendsto (a : ℝ) :
    Tendsto (fun t : ℝ => (sigmoid (t * a) - 1 / 2 - (t * a) / 4) / t ^ 3)
      (nhdsWithin 0 ({0} : Set ℝ)ᶜ) (nhds (-(1 / 48 : ℝ) * a ^ 3)) := by
  by_cases ha : a = 0
  · subst ha
    have h0 : -(1 / 48 : ℝ) * (0 : ℝ) ^ 3 = 0 := by norm_num
    rw [h0]
    refine tendsto_const_nhds.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with t _
    rw [mul_zero, unitSumGate_zero unitSumGate_sigmoid]
    norm_num
  · have hmap : Tendsto (fun t : ℝ => t * a) (nhdsWithin 0 ({0} : Set ℝ)ᶜ)
        (nhdsWithin 0 ({0} : Set ℝ)ᶜ) := by
      refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
      · have hc : Continuous (fun t : ℝ => t * a) := continuous_id.mul continuous_const
        rw [show nhds (0 : ℝ) = nhds ((0 : ℝ) * a) by congr 1; ring]
        exact (hc.continuousAt (x := 0)).tendsto.mono_left nhdsWithin_le_nhds
      · filter_upwards [self_mem_nhdsWithin] with t ht
        exact mul_ne_zero ht ha
    have hcomp := (sigmoid_cubic_remainder_div_cube_tendsto.comp hmap).mul_const (a ^ 3)
    refine hcomp.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with t ht
    dsimp only [Function.comp_apply]
    field_simp [ht, ha]

/-- **Exact Degree-5 Odd-Part SwiGLU Taylor Extraction (`KR5`):**
for any bias-free SwiGLU MLP, subtracting `t³ * swigluCubicForm s w u d v x` from the antisymmetric
odd part `(⟨v, GLU(t • x) - GLU(-(t • x))⟩ / 2)` and dividing by `t⁵` converges as `t → 0, t ≠ 0`
to `swigluQuinticForm s w u d v x = -(1 / 48) ∑_{j ∈ s} ⟨v, d_j⟩ ⟨w_j, x⟩⁴ ⟨u_j, x⟩`. -/
theorem swiglu_odd_sub_cubic_div_pow5_tendsto_quinticForm {J E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (s : Finset J) (w u d : J → E) (v x : E) :
    Tendsto
      (fun t : ℝ =>
        ((inner ℝ v (gluMLP s (gatedAct sigmoid) w u d (t • x) -
            gluMLP s (gatedAct sigmoid) w u d (-(t • x))) / 2) -
          t ^ 3 * swigluCubicForm s w u d v x) / t ^ 5)
      (nhdsWithin 0 ({0} : Set ℝ)ᶜ)
      (nhds (-(1 / 48 : ℝ) * ∑ j ∈ s, inner ℝ v (d j) * (inner ℝ (w j) x) ^ 4 * inner ℝ (u j) x)) := by
  have htarget :
      -(1 / 48 : ℝ) * ∑ j ∈ s, inner ℝ v (d j) * (inner ℝ (w j) x) ^ 4 * inner ℝ (u j) x =
        ∑ j ∈ s, inner ℝ v (d j) * (inner ℝ (w j) x * inner ℝ (u j) x) *
          (-(1 / 48 : ℝ) * (inner ℝ (w j) x) ^ 3) := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [htarget]
  have hlim : Tendsto
      (fun t : ℝ => ∑ j ∈ s, inner ℝ v (d j) * (inner ℝ (w j) x * inner ℝ (u j) x) *
        ((sigmoid (t * inner ℝ (w j) x) - 1 / 2 - (t * inner ℝ (w j) x) / 4) / t ^ 3))
      (nhdsWithin 0 ({0} : Set ℝ)ᶜ)
      (nhds (∑ j ∈ s, inner ℝ v (d j) * (inner ℝ (w j) x * inner ℝ (u j) x) *
        (-(1 / 48 : ℝ) * (inner ℝ (w j) x) ^ 3))) :=
    tendsto_finsetSum s fun j _ =>
      tendsto_const_nhds.mul (sigmoid_scaled_remainder_tendsto (inner ℝ (w j) x))
  refine hlim.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with t ht
  have ht0 : t ≠ 0 := ht
  rw [glu_odd_eq s unitSumGate_sigmoid]
  unfold gluOddMLP gluOddWrite oddGateFactor swigluCubicForm
  rw [inner_sum, Finset.sum_div, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib,
    Finset.sum_div]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [real_inner_smul_right, real_inner_smul_right, real_inner_smul_right]
  field_simp [ht0]

end QuinticSwiGLUTaylor

/-! ## Section 5: Explicit Integer `2×` Overcomplete Witness (`d = 3, k = 6 > 3`) -/

section ConcreteOvercompleteWitness

/-- Explicit `2×` overcomplete factor matrix `witOvercompleteA : ℝ^{3 × 6}` (`k = 6 > 3 = d`):
columns `e₀, e₁, e₂, e₀ + e₁, e₀ + e₂, e₁ + e₂` with pairwise non-collinear directions. -/
def witOvercompleteA : Matrix (Fin 3) (Fin 6) ℝ :=
  !![1, 0, 0, 1, 1, 0;
     0, 1, 0, 1, 0, 1;
     0, 0, 1, 0, 1, 1]

/-- Exact integer `{-1, 0, 1}` left-inverse `witOvercompleteLA : ℝ^{6 × (3 × 3)}` of
`khatriRao witOvercompleteA witOvercompleteA`, given row-by-row as `3 × 3` dual tensor slices:
- row `0` = `(0,0) - (0,1) - (0,2)`
- row `1` = `(1,1) - (0,1) - (1,2)`
- row `2` = `(2,2) - (0,2) - (1,2)`
- row `3` = `(0,1)`, row `4` = `(0,2)`, row `5` = `(1,2)`. -/
def witOvercompleteLA : Matrix (Fin 6) (Fin 3 × Fin 3) ℝ :=
  Matrix.of fun i pq =>
    (![!![1, -1, -1; 0, 0, 0; 0, 0, 0],
       !![0, -1, 0; 0, 1, -1; 0, 0, 0],
       !![0, 0, -1; 0, 0, -1; 0, 0, 1],
       !![0, 1, 0; 0, 0, 0; 0, 0, 0],
       !![0, 0, 1; 0, 0, 0; 0, 0, 0],
       !![0, 0, 0; 0, 0, 1; 0, 0, 0]] i) pq.1 pq.2

/-- **Exact Left-Invertibility of `khatriRao witOvercompleteA witOvercompleteA` at `k = 6 > d = 3`:**
`witOvercompleteLA * khatriRao witOvercompleteA witOvercompleteA = 1`, while every single-mode
`3 × 3` Jennrich pencil fails (`overcomplete_single_pencil_impossible`). -/
theorem witOvercompleteA_khatriRao_left_inv :
    witOvercompleteLA * khatriRao witOvercompleteA witOvercompleteA = 1 := by
  ext i j
  revert i j
  simp [Matrix.mul_apply, Fintype.sum_prod_type, Fin.sum_univ_three, Fin.forall_fin_succ,
    witOvercompleteLA, witOvercompleteA, khatriRao, Matrix.one_apply]

/-- Combined `2×` overcomplete separation (`d = 3, k = 6`):
1. `khatriRao witOvercompleteA witOvercompleteA` is left-invertible via `witOvercompleteLA`, so
   `khatriRao_jennrich_overcomplete_unique_atom` uniquely recovers all `6` atoms in `d = 3`;
2. By contrast, NO `3 × 3` matrix pencil can have `6` nonzero eigenvectors with distinct ratios! -/
theorem overcomplete_3d_6atom_separation :
    witOvercompleteLA * khatriRao witOvercompleteA witOvercompleteA = 1 ∧
      ∀ (M : Matrix (Fin 3) (Fin 3) ℝ) (v : Fin 6 → Fin 3 → ℝ) (μ : Fin 6 → ℝ),
        Function.Injective μ → (∀ i : Fin 6, v i ≠ 0) →
        ¬ (∀ i : Fin 6, M *ᵥ (v i) = μ i • (v i)) :=
  ⟨witOvercompleteA_khatriRao_left_inv,
    fun M v μ hdist hnz => overcomplete_single_pencil_impossible (by omega) M v μ hdist hnz⟩

end ConcreteOvercompleteWitness

end

end AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability
