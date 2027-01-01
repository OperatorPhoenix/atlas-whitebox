import AtlasWhitebox.Attention.AttentionHeadWidth

/-!
# Which stochastic tables can share one query and key embedding?

Subtracting the reference row and column of the log table exposes the Gram
matrix of all embedding differences. Its rank gives the necessary Euclidean
width. Its positive semidefiniteness and one additional range condition are
jointly sufficient, including when this Gram matrix is singular.
-/

namespace AtlasWhitebox.Attention.TiedAttentionGram

open scoped Matrix BigOperators
open AtlasWhitebox.Attention.AttentionIntrinsicGauge
open AtlasWhitebox.Attention.AttentionHeadWidth

private theorem real_gram_psd {m d : ℕ} (X : Matrix (Fin m) (Fin d) ℝ) :
    (X * X.transpose).PosSemidef := by
  simpa only [Matrix.conjTranspose_eq_transpose_of_trivial] using
    Matrix.posSemidef_self_mul_conjTranspose X

open scoped MatrixOrder in
private theorem square_gram {n : ℕ} (G : Matrix (Fin n) (Fin n) ℝ) (h : G.PosSemidef) :
    ∃ S : Matrix (Fin n) (Fin n) ℝ, S * S.transpose = G := by
  obtain ⟨B, hB⟩ := CStarAlgebra.nonneg_iff_eq_star_mul_self.mp h.nonneg
  refine ⟨B.transpose, ?_⟩
  simpa only [Matrix.transpose_transpose, Matrix.star_eq_conjTranspose,
    Matrix.conjTranspose_eq_transpose_of_trivial] using hB.symm

/-- A real Gram factor exists at exactly the widths at least the rank of a
positive semidefinite matrix. This also covers zero width. -/
theorem gram_factor_iff_psd_rank {n d : ℕ} (G : Matrix (Fin n) (Fin n) ℝ) :
    (∃ X : Matrix (Fin n) (Fin d) ℝ, X * X.transpose = G) ↔ G.PosSemidef ∧ G.rank ≤ d := by
  constructor
  · rintro ⟨X, rfl⟩
    exact ⟨real_gram_psd X, (Matrix.rank_self_mul_transpose X).le.trans X.rank_le_width⟩
  · rintro ⟨hpsd, hd⟩
    obtain ⟨S, hS⟩ := square_gram G hpsd
    have hs : S.rank ≤ d := by simpa only [← hS, Matrix.rank_self_mul_transpose] using hd
    obtain ⟨U, V, hUV⟩ := (rank_le_iff_factor S).mp hs
    obtain ⟨B, hB⟩ := square_gram (V * V.transpose) (real_gram_psd V)
    refine ⟨U * B, ?_⟩
    calc
      (U * B) * (U * B).transpose = U * (B * B.transpose) * U.transpose := by
        simp only [Matrix.transpose_mul, Matrix.mul_assoc]
      _ = U * (V * V.transpose) * U.transpose := by rw [hB]
      _ = (U * V) * (U * V).transpose := by simp only [Matrix.transpose_mul, Matrix.mul_assoc]
      _ = G := by rw [hUV, hS]

private theorem gram_range {n d : ℕ} (B : Matrix (Fin n) (Fin d) ℝ) :
    LinearMap.range (B * B.transpose).mulVecLin = LinearMap.range B.mulVecLin := by
  apply Submodule.eq_of_le_of_finrank_eq
  · rintro _ ⟨x, rfl⟩
    exact ⟨B.transpose *ᵥ x, Matrix.mulVec_mulVec x B B.transpose⟩
  · exact Matrix.rank_self_mul_transpose B

/-- Tied query and key embeddings realize a positive stochastic table exactly
when its anchored four-corner matrix is a Gram matrix of the available width
and its reference row log odds lie in that Gram matrix's column space. -/
theorem tied_attention_width_iff {n d : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) (q : Fin n)
    (hpos : ∀ i j, 0 < A i j) (hsum : ∀ i, ∑ j, A i j = 1) :
    let G := Matrix.of (fun i j => fourCorner (fun a c => Real.log (A a c)) i q j q)
    let h := fun j => Real.log (A q j) - Real.log (A q q)
    (∃ X : Matrix (Fin n) (Fin d) ℝ, rowSoftmax (X * X.transpose) = A) ↔
      G.PosSemidef ∧ h ∈ LinearMap.range G.mulVecLin ∧ G.rank ≤ d := by
  letI : Nonempty (Fin n) := ⟨q⟩
  intro G h
  constructor
  · rintro ⟨X, hX⟩
    obtain ⟨r, hr⟩ := (softmax_eq_iff_log_shift A _ hpos hsum).mp hX
    let B := Matrix.of (fun i t => X i t - X q t)
    have hgram : B * B.transpose = G := by
      ext i j
      simp only [G, Matrix.of_apply, fourCorner, hr, Matrix.mul_apply,
        Matrix.transpose_apply, B, sub_mul, mul_sub, Finset.sum_sub_distrib]
      ring
    have href : B *ᵥ X q = h := by
      funext j
      simp only [B, h, hr, Matrix.mulVec, dotProduct, Matrix.of_apply, sub_mul,
        Finset.sum_sub_distrib, Matrix.mul_apply, Matrix.transpose_apply]
      simp only [mul_comm]
      ring
    obtain ⟨hg, hd⟩ := (gram_factor_iff_psd_rank G).mp ⟨B, hgram⟩
    refine ⟨hg, ?_, hd⟩
    rw [← hgram, gram_range]
    exact ⟨X q, href⟩
  · rintro ⟨hg, hmem, hd⟩
    obtain ⟨B, hB⟩ := (gram_factor_iff_psd_rank G).mpr ⟨hg, hd⟩
    rw [← hB, gram_range] at hmem
    obtain ⟨v, hv⟩ := hmem
    let X := Matrix.of (fun i t => B i t + v t)
    have hgij (i j) : ∑ t, B i t * B j t = G i j := congrFun (congrFun hB i) j
    have hbv (i) : ∑ t, B i t * v t = h i := congrFun hv i
    have hvb (i) : ∑ t, v t * B i t = h i := by simpa only [mul_comm] using hbv i
    have hscore (i j) : (X * X.transpose) i j =
        G i j + h i + h j + ∑ t, v t * v t := by
      simp only [X, Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply,
        add_mul, mul_add, Finset.sum_add_distrib, hgij, hbv, hvb]
      ring
    refine ⟨X, (softmax_eq_iff_log_shift A _ hpos hsum).mpr ?_⟩
    refine ⟨fun i => Real.log (A i q) - h i - ∑ t, v t * v t, fun i j => ?_⟩
    rw [hscore]
    simp only [G, Matrix.of_apply, fourCorner, h]
    ring

end AtlasWhitebox.Attention.TiedAttentionGram
