import Mathlib
import AtlasWhitebox.Descent.DescentGaugeInhabitant

/-!
# Residual-Stream Symmetry-Breaking Ladder

Establishes the exact orthogonal equivariance ladder on `Fin d → ℝ`:
- Scalar Pre-RMSNorm: full `O(d)` equivariance (`rmsNormScalar_orthogonal_equivariant`).
- Mean-centering and scalar Pre-LayerNorm: exact `O(1⊥) × {±1}` equivariance (`Q *ᵥ 1 = ±1`).
- Distinct-gain RMSNorm `Γ = diag(γ)`: exact `{±1}^d` sign-diagonal commutant (order `2^d`).
- Signed-permutation `B_d` transport for RMSNorm (`γ ↦ γ ∘ π⁻¹`, order `2^d · d!`) versus
  LayerNorm collapse to `{±1} × S_d` / `S_d`.
-/

namespace AtlasWhitebox.SwiGLU.FullBlockGaugeDescent

open scoped BigOperators Matrix
open Finset
open AtlasWhitebox.Descent.DescentGaugeInhabitant

section SymmetryBreakingLadder

variable {d : ℕ}

/-- Squared Euclidean norm `⟨x, x⟩` on `Fin d → ℝ`. -/
def sqNorm (x : Fin d → ℝ) : ℝ :=
  dotProduct x x

/-- RMSNorm denominator `√(‖x‖² / d + eps)`. -/
noncomputable def rmsDenom (eps : ℝ) (x : Fin d → ℝ) : ℝ :=
  Real.sqrt (sqNorm x / (d : ℝ) + eps)

/-- Per-channel RMSNorm `x ↦ (rmsDenom eps x)⁻¹ • (diag(γ) *ᵥ x)`. -/
noncomputable def rmsNorm (eps : ℝ) (γ : Fin d → ℝ) (x : Fin d → ℝ) : Fin d → ℝ :=
  (rmsDenom eps x)⁻¹ • (Matrix.diagonal γ *ᵥ x)

/-- Scalar-gain RMSNorm (`γ_i = c` for all `i`). -/
noncomputable def rmsNormScalar (eps c : ℝ) (x : Fin d → ℝ) : Fin d → ℝ :=
  rmsNorm eps (fun _ => c) x

/-- All-ones vector `1 : Fin d → ℝ`. -/
def onesVec (d : ℕ) : Fin d → ℝ :=
  fun _ => (1 : ℝ)

/-- Arithmetic mean `(∑_i x_i) / d`. -/
noncomputable def meanVal (x : Fin d → ℝ) : ℝ :=
  (∑ i : Fin d, x i) / (d : ℝ)

/-- Mean-centering projection `x ↦ x - mean(x) · 1`. -/
noncomputable def centerVec (x : Fin d → ℝ) : Fin d → ℝ :=
  fun i => x i - meanVal x

/-- LayerNorm denominator `√(‖centerVec x‖² / d + eps)`. -/
noncomputable def lnDenom (eps : ℝ) (x : Fin d → ℝ) : ℝ :=
  rmsDenom eps (centerVec x)

/-- Per-channel bias-free LayerNorm `x ↦ (lnDenom eps x)⁻¹ • (diag(γ) *ᵥ centerVec x)`. -/
noncomputable def layerNorm (eps : ℝ) (γ : Fin d → ℝ) (x : Fin d → ℝ) : Fin d → ℝ :=
  (lnDenom eps x)⁻¹ • (Matrix.diagonal γ *ᵥ centerVec x)

/-- Scalar-gain bias-free LayerNorm (`γ_i = c` for all `i`). -/
noncomputable def layerNormScalar (eps c : ℝ) (x : Fin d → ℝ) : Fin d → ℝ :=
  layerNorm eps (fun _ => c) x

/-- Sign-diagonal orthogonal matrix `diag(σ)` for `σ ∈ SignFlipGauge d := Fin d → ℤˣ`. -/
def signDiagMatrix (σ : SignFlipGauge d) : Matrix (Fin d) (Fin d) ℝ :=
  Matrix.diagonal (fun i => unitSignReal (σ i))

/-- Permutation matrix `(P_π)_{i,j} = 1` iff `π j = i`. -/
def permMatrix (π : Equiv.Perm (Fin d)) : Matrix (Fin d) (Fin d) ℝ :=
  Matrix.of fun i j => if π j = i then (1 : ℝ) else 0

/-- Signed-permutation (hyperoctahedral `B_d`) matrix `P_π * diag(σ)`. -/
def signedPermMatrix (π : Equiv.Perm (Fin d)) (σ : SignFlipGauge d) :
    Matrix (Fin d) (Fin d) ℝ :=
  permMatrix π * signDiagMatrix σ

private theorem dotProduct_left_mulVec_gen {α β : Type*} [Fintype α] [Fintype β]
    (A B : Matrix β α ℝ) (x y : α → ℝ) :
    dotProduct (A *ᵥ x) (B *ᵥ y) = dotProduct x ((Aᵀ * B) *ᵥ y) := by
  rw [← Matrix.vecMul_transpose, Matrix.dotProduct_mulVec, Matrix.vecMul_vecMul,
    ← Matrix.dotProduct_mulVec]

theorem dotProduct_orthogonal (Q : Matrix (Fin d) (Fin d) ℝ) (hQ : Qᵀ * Q = 1)
    (x y : Fin d → ℝ) :
    dotProduct (Q *ᵥ x) (Q *ᵥ y) = dotProduct x y := by
  rw [dotProduct_left_mulVec_gen, hQ, Matrix.one_mulVec]

theorem sqNorm_orthogonal (Q : Matrix (Fin d) (Fin d) ℝ) (hQ : Qᵀ * Q = 1) (x : Fin d → ℝ) :
    sqNorm (Q *ᵥ x) = sqNorm x :=
  dotProduct_orthogonal Q hQ x x

theorem sqNorm_nonneg (x : Fin d → ℝ) : 0 ≤ sqNorm x := by
  unfold sqNorm dotProduct; exact Finset.sum_nonneg fun i _ => mul_self_nonneg (x i)

theorem rmsDenom_orthogonal (eps : ℝ) (Q : Matrix (Fin d) (Fin d) ℝ) (hQ : Qᵀ * Q = 1)
    (x : Fin d → ℝ) :
    rmsDenom eps (Q *ᵥ x) = rmsDenom eps x := by
  unfold rmsDenom; rw [sqNorm_orthogonal Q hQ x]

theorem rmsDenom_pos {eps : ℝ} (heps : 0 < eps) (x : Fin d → ℝ) :
    0 < rmsDenom eps x := by
  apply Real.sqrt_pos.mpr
  have h1 : 0 ≤ sqNorm x / (d : ℝ) := div_nonneg (sqNorm_nonneg x) (Nat.cast_nonneg d)
  linarith

theorem rmsNormScalar_eq_smul (eps c : ℝ) (x : Fin d → ℝ) :
    rmsNormScalar eps c x = (rmsDenom eps x)⁻¹ • (c • x) := by
  ext i; simp [rmsNormScalar, rmsNorm]

/-- **Ladder Level (a) — Full `O(d)` Equivariance of Scalar Pre-RMSNorm:**
for EVERY orthogonal matrix `Q` (`Qᵀ Q = 1`) and scalar gain `c`,
`RMSNorm_c(Q x) = Q RMSNorm_c(x)`. -/
theorem rmsNormScalar_orthogonal_equivariant (eps c : ℝ) (Q : Matrix (Fin d) (Fin d) ℝ)
    (hQ : Qᵀ * Q = 1) (x : Fin d → ℝ) :
    rmsNormScalar eps c (Q *ᵥ x) = Q *ᵥ rmsNormScalar eps c x := by
  rw [rmsNormScalar_eq_smul, rmsNormScalar_eq_smul, rmsDenom_orthogonal eps Q hQ x,
    Matrix.mulVec_smul, Matrix.mulVec_smul]

/-- **General-Gain RMSNorm Orthogonal Transport Law:**
conjugating the residual stream by `Q ∈ O(d)` transports the gain matrix `diag(γ)` to
`Qᵀ * diag(γ) * Q`. -/
theorem rmsNorm_orthogonal_transport (eps : ℝ) (γ : Fin d → ℝ)
    (Q : Matrix (Fin d) (Fin d) ℝ) (hQ : Qᵀ * Q = 1) (x : Fin d → ℝ) :
    rmsNorm eps γ (Q *ᵥ x) =
      Q *ᵥ ((rmsDenom eps x)⁻¹ • ((Qᵀ * Matrix.diagonal γ * Q) *ᵥ x)) := by
  have hQ' : Q * Qᵀ = 1 := mul_eq_one_comm.mp hQ
  unfold rmsNorm
  rw [rmsDenom_orthogonal eps Q hQ x, Matrix.mulVec_smul, Matrix.mulVec_mulVec,
    Matrix.mulVec_mulVec]
  congr 2
  rw [← Matrix.mul_assoc, ← Matrix.mul_assoc, hQ', Matrix.one_mul]

theorem meanVal_ones (hd : 0 < d) : meanVal (onesVec d) = 1 := by
  have hd0 : (d : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hd.ne'
  simp [meanVal, onesVec, hd0]

theorem centerVec_ones (hd : 0 < d) : centerVec (onesVec d) = 0 := by
  ext i; simp [centerVec, onesVec, meanVal_ones hd]

theorem dotProduct_ones (x : Fin d → ℝ) : dotProduct (onesVec d) x = ∑ i : Fin d, x i := by
  simp [dotProduct, onesVec]

theorem sqNorm_ones : sqNorm (onesVec d) = (d : ℝ) := by
  simp [sqNorm, dotProduct, onesVec]

private lemma eq_sign_smul_ones_of_centerVec_zero (hd : 0 < d)
    (Q : Matrix (Fin d) (Fin d) ℝ) (hQ : Qᵀ * Q = 1)
    (hc0 : centerVec (Q *ᵥ onesVec d) = 0) :
    ∃ s : ℝ, s ^ 2 = 1 ∧ Q *ᵥ onesVec d = s • onesVec d := by
  have hd0 : (d : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hd.ne'
  let s : ℝ := meanVal (Q *ᵥ onesVec d)
  have hQs : Q *ᵥ onesVec d = s • onesVec d := by
    ext i
    have hi := sub_eq_zero.mp (congrFun hc0 i)
    simp [s, onesVec, hi]
  have hsq : sqNorm (s • onesVec d) = (d : ℝ) := by
    rw [← hQs, sqNorm_orthogonal Q hQ, sqNorm_ones]
  have hsq_s : sqNorm (s • onesVec d) = s ^ 2 * (d : ℝ) := by
    simp [sqNorm, dotProduct, onesVec, sq]; ring
  exact ⟨s, mul_right_cancel₀ hd0 (by linarith), hQs⟩

/-- **Ladder Level (b) — Exact `O(1⊥) × {±1}` Characterization for Mean-Centering:**
for `d ≥ 1` and `Q ∈ O(d)`, mean-centering commutes with `Q` **if and only if**
`Q *ᵥ 1 = s • 1` with `s² = 1` (`Q ∈ O(1⊥) × {±1}`). -/
theorem centerVec_orthogonal_equivariant_iff (hd : 0 < d)
    (Q : Matrix (Fin d) (Fin d) ℝ) (hQ : Qᵀ * Q = 1) :
    (∀ x : Fin d → ℝ, centerVec (Q *ᵥ x) = Q *ᵥ centerVec x) ↔
      ∃ s : ℝ, s ^ 2 = 1 ∧ Q *ᵥ onesVec d = s • onesVec d := by
  constructor
  · intro heq
    have h1 := heq (onesVec d)
    rw [centerVec_ones hd, Matrix.mulVec_zero] at h1
    exact eq_sign_smul_ones_of_centerVec_zero hd Q hQ h1
  · rintro ⟨s, hs2, hQs⟩ x
    have hQts : Qᵀ *ᵥ onesVec d = s • onesVec d := by
      have h1 : Qᵀ *ᵥ (Q *ᵥ onesVec d) = onesVec d := by
        rw [Matrix.mulVec_mulVec, hQ, Matrix.one_mulVec]
      rw [hQs, Matrix.mulVec_smul] at h1
      have h2 := congrArg (fun v => s • v) h1
      rwa [smul_smul, ← sq, hs2, one_smul] at h2
    have hmean : meanVal (Q *ᵥ x) = s * meanVal x := by
      unfold meanVal
      have hv : onesVec d ᵥ* Q = Qᵀ *ᵥ onesVec d := by
        ext j; simp [Matrix.vecMul, Matrix.mulVec, dotProduct, mul_comm]
      rw [← dotProduct_ones, Matrix.dotProduct_mulVec, hv, hQts,
        smul_dotProduct, dotProduct_ones, smul_eq_mul, mul_div_assoc]
    have hcx : centerVec x = x - meanVal x • onesVec d := by ext i; simp [centerVec, onesVec]
    ext i
    rw [hcx, Matrix.mulVec_sub, Matrix.mulVec_smul, hQs]
    simp only [centerVec, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, onesVec, hmean]; ring

/-- **Ladder Level (b') — Exact `O(1⊥) × {±1}` Characterization for Scalar Pre-LayerNorm:**
for `d ≥ 1`, `0 < eps`, `c ≠ 0`, and `Q ∈ O(d)`, scalar Pre-LayerNorm commutes with `Q`
**if and only if** `Q ∈ O(1⊥) × {±1}` (`Q *ᵥ 1 = ±1`). -/
theorem layerNormScalar_orthogonal_equivariant_iff (hd : 0 < d) {eps c : ℝ}
    (heps : 0 < eps) (hc : c ≠ 0) (Q : Matrix (Fin d) (Fin d) ℝ) (hQ : Qᵀ * Q = 1) :
    (∀ x : Fin d → ℝ, layerNormScalar eps c (Q *ᵥ x) = Q *ᵥ layerNormScalar eps c x) ↔
      ∃ s : ℝ, s ^ 2 = 1 ∧ Q *ᵥ onesVec d = s • onesVec d := by
  constructor
  · intro heq
    have h1 := heq (onesVec d)
    have hln0 : layerNormScalar eps c (onesVec d) = 0 := by
      simp [layerNormScalar, layerNorm, centerVec_ones hd]
    rw [hln0, Matrix.mulVec_zero] at h1
    have hden_inv : (lnDenom eps (Q *ᵥ onesVec d))⁻¹ ≠ 0 := inv_ne_zero (rmsDenom_pos heps _).ne'
    have hc0 : centerVec (Q *ᵥ onesVec d) = 0 := by
      ext i
      have hi := congrFun h1 i
      simp only [layerNormScalar, layerNorm, Pi.smul_apply, smul_eq_mul, Matrix.mulVec_diagonal,
        Pi.zero_apply] at hi
      exact (mul_eq_zero.mp ((mul_eq_zero.mp hi).resolve_left hden_inv)).resolve_left hc
    exact eq_sign_smul_ones_of_centerVec_zero hd Q hQ hc0
  · intro hQs x
    have hcent := (centerVec_orthogonal_equivariant_iff hd Q hQ).mpr hQs x
    have hden : lnDenom eps (Q *ᵥ x) = lnDenom eps x := by
      unfold lnDenom; rw [hcent, rmsDenom_orthogonal eps Q hQ]
    unfold layerNormScalar layerNorm
    rw [hcent, hden]
    have hdiag : ∀ v : Fin d → ℝ, Matrix.diagonal (fun _ : Fin d => c) *ᵥ v = c • v := fun v => by
      ext i; simp [Matrix.mulVec_diagonal]
    rw [hdiag, hdiag, Matrix.mulVec_smul, Matrix.mulVec_smul]

theorem signDiagMatrix_transpose (σ : SignFlipGauge d) :
    (signDiagMatrix σ)ᵀ = signDiagMatrix σ := by
  simp [signDiagMatrix]

theorem signDiagMatrix_orthogonal (σ : SignFlipGauge d) :
    (signDiagMatrix σ)ᵀ * signDiagMatrix σ = 1 := by
  rw [signDiagMatrix_transpose]
  ext i j
  by_cases hij : i = j
  · subst hij
    simp only [signDiagMatrix, Matrix.diagonal_mul_diagonal, Matrix.diagonal_apply_eq,
      Matrix.one_apply_eq]
    rcases Int.units_eq_one_or (σ i) with h | h <;> simp [unitSignReal, h]
  · simp [signDiagMatrix, hij]

theorem signDiagMatrix_injective : Function.Injective (signDiagMatrix (d := d)) := fun σ τ h => by
  funext i
  have hi := congrFun (congrFun h i) i
  simp only [signDiagMatrix, Matrix.diagonal_apply_eq, unitSignReal] at hi
  exact Units.ext (Int.cast_injective hi)

theorem signDiagMatrix_one : signDiagMatrix (1 : SignFlipGauge d) = 1 := by
  ext i j; by_cases hij : i = j
  · subst hij; simp [signDiagMatrix, unitSignReal_one]
  · simp [signDiagMatrix, hij]

theorem signDiagMatrix_mul (σ τ : SignFlipGauge d) :
    signDiagMatrix (σ * τ) = signDiagMatrix σ * signDiagMatrix τ := by
  ext i j; by_cases hij : i = j
  · subst hij; simp [signDiagMatrix, unitSignReal_mul]
  · simp [signDiagMatrix, hij]

/-- Exact cardinality of the finite sign-diagonal subgroup `{±1}^d`: `2^d`. -/
theorem card_signFlipGauge_eq_two_pow (d : ℕ) :
    Fintype.card (SignFlipGauge d) = 2 ^ d := by
  have h2 : Fintype.card ℤˣ = 2 := by decide
  simp [SignFlipGauge, Fintype.card_pi, h2]

/-- **Ladder Level (c) — Exact `{±1}^d` Commutant of Distinct-Gain `Γ = diag(γ)` in `O(d)`:**
if `γ : Fin d → ℝ` is injective (`γ_i ≠ γ_j` for `i ≠ j`), an orthogonal matrix `Q ∈ O(d)`
commutes with `diag(γ)` **if and only if** `Q = signDiagMatrix σ` for some `σ ∈ {±1}^d`. -/
theorem orthogonal_commutes_distinct_diagonal_iff (γ : Fin d → ℝ) (hγ : Function.Injective γ)
    (Q : Matrix (Fin d) (Fin d) ℝ) (hQ : Qᵀ * Q = 1) :
    Q * Matrix.diagonal γ = Matrix.diagonal γ * Q ↔
      ∃ σ : SignFlipGauge d, Q = signDiagMatrix σ := by
  constructor
  · intro hcomm
    have hoff : ∀ i j : Fin d, i ≠ j → Q i j = 0 := fun i j hij => by
      have h := congrFun (congrFun hcomm i) j
      simp only [Matrix.mul_diagonal, Matrix.diagonal_mul] at h
      exact (mul_eq_zero.mp (show Q i j * (γ j - γ i) = 0 by linarith)).resolve_right
        (sub_ne_zero.mpr fun heq => hij (hγ heq).symm)
    have hdiag_sq : ∀ i : Fin d, Q i i = 1 ∨ Q i i = -1 := fun i => by
      have h := congrFun (congrFun hQ i) i
      simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply_eq] at h
      rw [Finset.sum_eq_single i] at h
      · exact sq_eq_one_iff.mp (by nlinarith)
      · intro k _ hki; rw [hoff k i hki, mul_zero]
      · intro hi; exact absurd (Finset.mem_univ i) hi
    refine ⟨fun i => if Q i i = 1 then (1 : ℤˣ) else (-1 : ℤˣ), ?_⟩
    ext i j
    by_cases hij : i = j
    · subst hij
      rcases hdiag_sq i with h1 | hm1
      · simp [signDiagMatrix, h1, unitSignReal]
      · norm_num [signDiagMatrix, hm1, unitSignReal]
    · simp [signDiagMatrix, hij, hoff i j hij]
  · rintro ⟨σ, rfl⟩
    ext i j
    by_cases hij : i = j <;> simp [signDiagMatrix, hij, mul_comm]

/-- **Ladder Level (c') — Exact `{±1}^d` Equivariance Collapse of Distinct-Gain RMSNorm:**
for `0 < eps` and injective gain `γ`, an orthogonal matrix `Q ∈ O(d)` commutes with
`rmsNorm eps γ` **if and only if** `Q = signDiagMatrix σ` (`σ ∈ {±1}^d`, order `2^d`). -/
theorem rmsNorm_distinct_gain_equivariant_iff {eps : ℝ} (heps : 0 < eps)
    (γ : Fin d → ℝ) (hγ : Function.Injective γ)
    (Q : Matrix (Fin d) (Fin d) ℝ) (hQ : Qᵀ * Q = 1) :
    (∀ x : Fin d → ℝ, rmsNorm eps γ (Q *ᵥ x) = Q *ᵥ rmsNorm eps γ x) ↔
      ∃ σ : SignFlipGauge d, Q = signDiagMatrix σ := by
  rw [← orthogonal_commutes_distinct_diagonal_iff γ hγ Q hQ]
  constructor
  · intro heq
    have hmul : ∀ x : Fin d → ℝ, Matrix.diagonal γ *ᵥ (Q *ᵥ x) = Q *ᵥ (Matrix.diagonal γ *ᵥ x) := by
      intro x
      have hx := heq x
      unfold rmsNorm at hx
      rw [rmsDenom_orthogonal eps Q hQ x, Matrix.mulVec_smul] at hx
      have h2 := congrArg (fun v => rmsDenom eps x • v) hx
      simpa [smul_smul, mul_inv_cancel₀ (rmsDenom_pos heps x).ne'] using h2
    ext i j
    have hj := congrFun (hmul (Pi.single j 1)) i
    rw [Matrix.mulVec_mulVec, Matrix.mulVec_mulVec] at hj
    simpa [Matrix.mulVec_single, Matrix.col_apply] using hj.symm
  · intro hcomm x
    unfold rmsNorm
    rw [rmsDenom_orthogonal eps Q hQ x, Matrix.mulVec_smul, Matrix.mulVec_mulVec,
      Matrix.mulVec_mulVec, hcomm]

/-! ### Signed-Permutation `B_d` Transport (RMSNorm) vs. `{±1} × S_d` / `S_d` Collapse (LayerNorm) -/

theorem permMatrix_mulVec (π : Equiv.Perm (Fin d)) (x : Fin d → ℝ) :
    permMatrix π *ᵥ x = fun i => x (π⁻¹ i) := by
  ext i
  simp only [permMatrix, Matrix.mulVec, dotProduct, Matrix.of_apply]
  rw [Finset.sum_eq_single (π⁻¹ i)]
  · simp
  · intro j _ hj; simp [show π j ≠ i from fun h => hj (by rw [← h]; simp)]
  · intro h; exact absurd (Finset.mem_univ _) h

theorem permMatrix_transpose (π : Equiv.Perm (Fin d)) :
    (permMatrix π)ᵀ = permMatrix π⁻¹ := by
  ext i j
  simp only [Matrix.transpose_apply, permMatrix, Matrix.of_apply]
  by_cases h : π i = j
  · subst h; simp
  · rw [if_neg h, if_neg (fun heq => h (by rw [← heq]; simp))]

theorem permMatrix_mul (π ρ : Equiv.Perm (Fin d)) :
    permMatrix (π * ρ) = permMatrix π * permMatrix ρ := by
  ext i j
  simp only [permMatrix, Matrix.mul_apply, Matrix.of_apply]
  rw [Finset.sum_eq_single (ρ j)]
  · simp [Equiv.Perm.mul_apply]
  · intro k _ hk; simp [Ne.symm hk]
  · intro h; exact absurd (Finset.mem_univ _) h

theorem permMatrix_one : permMatrix (1 : Equiv.Perm (Fin d)) = 1 := by
  ext i j
  by_cases hij : i = j
  · subst hij; simp [permMatrix]
  · simp [permMatrix, hij, Ne.symm hij]

theorem permMatrix_orthogonal (π : Equiv.Perm (Fin d)) :
    (permMatrix π)ᵀ * permMatrix π = 1 := by
  rw [permMatrix_transpose, ← permMatrix_mul, inv_mul_cancel, permMatrix_one]

theorem signedPermMatrix_orthogonal (π : Equiv.Perm (Fin d)) (σ : SignFlipGauge d) :
    (signedPermMatrix π σ)ᵀ * signedPermMatrix π σ = 1 := by
  unfold signedPermMatrix
  rw [Matrix.transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc (permMatrix π)ᵀ,
    permMatrix_orthogonal, Matrix.one_mul, signDiagMatrix_orthogonal]

theorem signedPermMatrix_mulVec (π : Equiv.Perm (Fin d)) (σ : SignFlipGauge d) (x : Fin d → ℝ) :
    signedPermMatrix π σ *ᵥ x = fun i => unitSignReal (σ (π⁻¹ i)) * x (π⁻¹ i) := by
  unfold signedPermMatrix
  rw [← Matrix.mulVec_mulVec, permMatrix_mulVec]
  ext i; simp [signDiagMatrix, Matrix.mulVec_diagonal]

/-- **Sweeney (`2606.31963`) Hyperoctahedral `B_d` Transport for Per-Channel RMSNorm:**
the full signed-permutation group `B_d` (order `2^d · d!`) transports RMSNorm by permuting the
gain entries `γ ↦ γ ∘ π⁻¹`, with all per-channel signs `σ ∈ {±1}^d` canceling identically. -/
theorem rmsNorm_signedPerm_transport (eps : ℝ) (γ : Fin d → ℝ)
    (π : Equiv.Perm (Fin d)) (σ : SignFlipGauge d) (x : Fin d → ℝ) :
    rmsNorm eps (fun i => γ (π⁻¹ i)) (signedPermMatrix π σ *ᵥ x) =
      signedPermMatrix π σ *ᵥ rmsNorm eps γ x := by
  unfold rmsNorm
  rw [rmsDenom_orthogonal eps _ (signedPermMatrix_orthogonal π σ) x, Matrix.mulVec_smul]
  congr 1; ext i; simp only [signedPermMatrix_mulVec, Matrix.mulVec_diagonal]; ring

/-- **Sweeney (`2606.31963`) LayerNorm Symmetry Collapse (`B_d → {±1} × S_d` / `S_d`):**
a signed permutation `P_π diag(σ) ∈ B_d` lies in the LayerNorm equivariance subgroup
`O(1⊥) × {±1}` (`Q *ᵥ 1 = s • 1`) **if and only if** all coordinate signs are identical
(`∀ j, unitSignReal (σ j) = s`). In particular, `+1`-preserving transport (`s = 1`) collapses
`B_d` (order `2^d · d!`) to pure permutations `S_d` (order `d!`). -/
theorem signedPermMatrix_preserves_ones_iff (π : Equiv.Perm (Fin d)) (σ : SignFlipGauge d)
    (s : ℝ) :
    signedPermMatrix π σ *ᵥ onesVec d = s • onesVec d ↔ ∀ j : Fin d, unitSignReal (σ j) = s := by
  constructor
  · intro h j; simpa [signedPermMatrix_mulVec, onesVec] using congrFun h (π j)
  · intro hall; ext i; rw [signedPermMatrix_mulVec]
    simp only [onesVec, mul_one, Pi.smul_apply, smul_eq_mul]; exact hall (π⁻¹ i)

end SymmetryBreakingLadder

end AtlasWhitebox.SwiGLU.FullBlockGaugeDescent
