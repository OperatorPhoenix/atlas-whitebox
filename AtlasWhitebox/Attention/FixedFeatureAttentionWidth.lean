import AtlasWhitebox.Attention.AttentionHeadWidth

/-!
# Exact dot-product attention with fixed input features

Free query and key vectors characterize the width of a target table. When
the vectors must be projections of given input features, two further tests
decide whether the width is attainable. Query features must contain the
column space of the observed log odds. A linear relation between the anchored
key features must also hold between the log-odds columns.
-/

namespace AtlasWhitebox.Attention.FixedFeatureAttentionWidth

open scoped BigOperators Matrix
open AtlasWhitebox.Attention.AttentionIntrinsicGauge
open AtlasWhitebox.Attention.AttentionHeadWidth

/-- Every finite matrix over a field admits a linear section on its range. -/
private theorem exists_inner_inverse {𝕜 : Type*} [Field 𝕜] {n m : ℕ}
    (A : Matrix (Fin m) (Fin n) 𝕜) :
    ∃ B : Matrix (Fin n) (Fin m) 𝕜, ∀ x, A *ᵥ (B *ᵥ (A *ᵥ x)) = A *ᵥ x := by
  classical
  let f := A.mulVecLin
  let R := LinearMap.range f
  obtain ⟨s, hs⟩ := f.rangeRestrict.exists_rightInverse_of_surjective f.range_rangeRestrict
  let g := s.comp R.subtype.leftInverse
  refine ⟨LinearMap.toMatrix' g, fun x => ?_⟩
  rw [LinearMap.toMatrix'_mulVec]
  have retract : R.subtype.leftInverse (f x) = f.rangeRestrict x :=
    LinearMap.leftInverse_apply_of_inj R.ker_subtype (f.rangeRestrict x)
  change f (s (R.subtype.leftInverse (f x))) = f x
  rw [retract]
  exact congrArg Subtype.val (LinearMap.congr_fun hs (f.rangeRestrict x))

/-- A rank-constrained factorization between fixed outside matrices exists
exactly when the target respects both outside maps and the middle width. -/
theorem fixed_matrix_factor_iff {𝕜 : Type*} [Field 𝕜] {m n p q d : ℕ}
    (D : Matrix (Fin m) (Fin n) 𝕜)
    (X : Matrix (Fin m) (Fin p) 𝕜) (Y : Matrix (Fin q) (Fin n) 𝕜) :
    (∃ (U : Matrix (Fin p) (Fin d) 𝕜) (V : Matrix (Fin d) (Fin q) 𝕜),
      X * U * V * Y = D) ↔
      LinearMap.range D.mulVecLin ≤ LinearMap.range X.mulVecLin ∧
      LinearMap.ker Y.mulVecLin ≤ LinearMap.ker D.mulVecLin ∧ D.rank ≤ d := by
  constructor
  · rintro ⟨U, V, rfl⟩
    refine ⟨?_, ?_, ?_⟩
    · rintro _ ⟨v, rfl⟩
      exact ⟨U *ᵥ (V *ᵥ (Y *ᵥ v)), by
        simp only [Matrix.mulVecLin_apply, Matrix.mulVec_mulVec, Matrix.mul_assoc]⟩
    · intro v hv
      change Y *ᵥ v = 0 at hv
      change (X * U * V * Y) *ᵥ v = 0
      rw [← Matrix.mulVec_mulVec, hv, Matrix.mulVec_zero]
    · rw [Matrix.mul_assoc (X * U) V Y]
      exact (Matrix.rank_mul_le_left _ _).trans (X * U).rank_le_width
  · rintro ⟨hx, hy, hd⟩
    obtain ⟨B, hB⟩ := exists_inner_inverse X
    obtain ⟨C, hC⟩ := exists_inner_inverse Y
    have hXD : X * B * D = D := by
      apply Matrix.ext_iff_mulVec.mpr
      intro v
      obtain ⟨u, hu⟩ := hx (show D.mulVecLin v ∈ LinearMap.range D.mulVecLin from ⟨v, rfl⟩)
      change X *ᵥ u = D *ᵥ v at hu
      rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, ← hu, hB]
    have hDY : D * C * Y = D := by
      apply Matrix.ext_iff_mulVec.mpr
      intro v
      have hk : C *ᵥ (Y *ᵥ v) - v ∈ LinearMap.ker Y.mulVecLin := by
        change Y *ᵥ (C *ᵥ (Y *ᵥ v) - v) = 0
        rw [Matrix.mulVec_sub, hC, sub_self]
      have hk' := hy hk
      change D *ᵥ (C *ᵥ (Y *ᵥ v) - v) = 0 at hk'
      rw [Matrix.mulVec_sub] at hk'
      simpa only [Matrix.mulVec_mulVec, Matrix.mul_assoc] using sub_eq_zero.mp hk'
    have hdim : (B * D * C).rank ≤ d :=
      (Matrix.rank_mul_le_left _ _).trans ((Matrix.rank_mul_le_right _ _).trans hd)
    obtain ⟨U, V, hUV⟩ := (rank_le_iff_factor _).mp hdim
    refine ⟨U, V, ?_⟩
    calc
      X * U * V * Y = X * (U * V) * Y := by rw [Matrix.mul_assoc X U V]
      _ = X * (B * D * C) * Y := by rw [hUV]
      _ = (X * B * D) * C * Y := by simp only [Matrix.mul_assoc]
      _ = D := by rw [hXD, hDY]

/-- A positive attention table is attainable with learned projections of fixed
query and key features iff its log odds pass both subspace tests and fit the
chosen latent width. The reference key is arbitrary. -/
theorem projected_attention_width_iff {m n p q d : ℕ}
    (A : Matrix (Fin m) (Fin n) ℝ) (k : Fin n)
    (X : Matrix (Fin m) (Fin p) ℝ) (Y : Matrix (Fin q) (Fin n) ℝ)
    (hpos : ∀ i j, 0 < A i j) (hsum : ∀ i, ∑ j, A i j = 1) :
    let D := Matrix.of (fun i j => Real.log (A i j) - Real.log (A i k))
    let Y₀ := Matrix.of (fun t j => Y t j - Y t k)
    (∃ (U : Matrix (Fin p) (Fin d) ℝ) (V : Matrix (Fin d) (Fin q) ℝ),
      rowSoftmax (X * U * V * Y) = A) ↔
      LinearMap.range D.mulVecLin ≤ LinearMap.range X.mulVecLin ∧
      LinearMap.ker Y₀.mulVecLin ≤ LinearMap.ker D.mulVecLin ∧ D.rank ≤ d := by
  letI : Nonempty (Fin n) := ⟨k⟩
  intro D Y₀
  rw [← fixed_matrix_factor_iff D X Y₀]
  have shift (B : Matrix (Fin m) (Fin q) ℝ) (i j) :
      (B * Y₀) i j = (B * Y) i j - (B * Y) i k := by
    simp [Matrix.mul_apply, Y₀, mul_sub, Finset.sum_sub_distrib]
  constructor
  · rintro ⟨U, V, h⟩
    obtain ⟨r, hr⟩ := (softmax_eq_iff_log_shift A _ hpos hsum).mp h
    refine ⟨U, V, ?_⟩
    ext i j
    rw [shift]
    change _ = Real.log (A i j) - Real.log (A i k)
    rw [hr i j, hr i k]
    ring
  · rintro ⟨U, V, h⟩
    refine ⟨U, V, (softmax_eq_iff_log_shift A _ hpos hsum).mpr ?_⟩
    refine ⟨fun i => Real.log (A i k) - (X * U * V * Y) i k, fun i j => ?_⟩
    have h' := congrFun (congrFun h i) j
    rw [shift] at h'
    change _ = Real.log (A i j) - Real.log (A i k) at h'
    linarith

end AtlasWhitebox.Attention.FixedFeatureAttentionWidth
