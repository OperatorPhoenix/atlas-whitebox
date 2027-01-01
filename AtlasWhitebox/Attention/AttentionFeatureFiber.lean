import AtlasWhitebox.Attention.AttentionFeatureExtrapolation
import AtlasWhitebox.Attention.FixedFeatureAttentionWidth
import EconomicNetworks.Foundations.CellularSheafObstruction

/-! Exact attainable held-out scores on a specified observed bilinear table
with a finite rank cap. -/

namespace AtlasWhitebox.Attention.AttentionFeatureFiber

open scoped Matrix BigOperators
open AtlasWhitebox.Attention.AttentionHeadWidth
open AtlasWhitebox.Attention.AttentionFeatureExtrapolation
open AtlasWhitebox.Attention.FixedFeatureAttentionWidth
attribute [local instance] Classical.propDecidable

private theorem same_kernel {p k m : ℕ} (W : Matrix (Fin p) (Fin k) ℝ)
    (X : Matrix (Fin m) (Fin p) ℝ) (h : (X * W).rank = W.rank) :
    LinearMap.ker W.mulVecLin = LinearMap.ker (X * W).mulVecLin := by
  apply Submodule.eq_of_le_of_finrank_eq
  · intro z hz
    change W *ᵥ z = 0 at hz
    change (X * W) *ᵥ z = 0
    rw [← Matrix.mulVec_mulVec, hz, Matrix.mulVec_zero]
  · have h₁ := W.mulVecLin.finrank_range_add_finrank_ker
    have h₂ := (X * W).mulVecLin.finrank_range_add_finrank_ker
    change Module.finrank ℝ (LinearMap.range (X * W).mulVecLin) =
      Module.finrank ℝ (LinearMap.range W.mulVecLin) at h
    omega

private theorem minimum_representative {m n p k d : ℕ}
    (X : Matrix (Fin m) (Fin p) ℝ) (Y : Matrix (Fin k) (Fin n) ℝ)
    (W : Matrix (Fin p) (Fin k) ℝ) (hw : W.rank ≤ d) :
    ∃ B : Matrix (Fin p) (Fin k) ℝ, B.rank ≤ (X * W * Y).rank ∧ X * B * Y = X * W * Y := by
  obtain ⟨U, V, hUV⟩ := (rank_le_iff_factor W).mp hw
  have hf := (fixed_matrix_factor_iff (d := d) (X * W * Y) X Y).mp
    ⟨U, V, by rw [Matrix.mul_assoc X, hUV]⟩
  obtain ⟨P, Q, hpq⟩ := (fixed_matrix_factor_iff (d := (X * W * Y).rank) _ X Y).mpr
    ⟨hf.1, hf.2.1, le_rfl⟩
  exact ⟨P * Q, (Matrix.rank_mul_le_left _ _).trans P.rank_le_width,
    by simpa only [Matrix.mul_assoc] using hpq⟩

private theorem change_query {m p : ℕ} (X : Matrix (Fin m) (Fin p) ℝ)
    (x a : Fin p → ℝ) (hx : x ∉ LinearMap.range X.transpose.mulVecLin) :
    ∃ N : Matrix (Fin p) (Fin p) ℝ, X * N = X ∧ x ᵥ* N = a := by
  obtain ⟨u,hu,hkill⟩ := separating_vector _ x hx
  have hXu : X *ᵥ u = 0 := by
    rw [← Matrix.vecMul_transpose]
    funext j
    exact hkill (X.transpose.col j) ⟨Pi.single j 1, Matrix.mulVec_single_one X.transpose j⟩
  refine ⟨1 + Matrix.vecMulVec u (a-x), ?_, ?_⟩
  · simp [Matrix.mul_add, Matrix.mul_vecMulVec, hXu]
  · rw [Matrix.vecMul_add, Matrix.vecMul_one, Matrix.vecMul_vecMulVec, dotProduct_comm x u, hu]
    simp

private theorem change_key {k n : ℕ} (Y : Matrix (Fin k) (Fin n) ℝ)
    (z b : Fin k → ℝ) (hz : z ∉ LinearMap.range Y.mulVecLin) :
    ∃ N : Matrix (Fin k) (Fin k) ℝ, N * Y = Y ∧ N *ᵥ z = b := by
  obtain ⟨T,ht,ht'⟩ := change_query Y.transpose z b (by simpa using hz)
  exact ⟨T.transpose, by simpa using congrArg Matrix.transpose ht,
    by simpa only [Matrix.mulVec_transpose] using ht'⟩

private def Attains {m n p k : ℕ} (d : ℕ) (X : Matrix (Fin m) (Fin p) ℝ)
    (Y : Matrix (Fin k) (Fin n) ℝ) (W₀ : Matrix (Fin p) (Fin k) ℝ)
    (x : Fin p → ℝ) (z : Fin k → ℝ) (t : ℝ) : Prop :=
    ∃ W : Matrix (Fin p) (Fin k) ℝ, W.rank ≤ d ∧ X * W * Y = X * W₀ * Y ∧ x ⬝ᵥ (W *ᵥ z) = t

private theorem adjust_query {m n p k d : ℕ} (X : Matrix (Fin m) (Fin p) ℝ)
    (Y : Matrix (Fin k) (Fin n) ℝ) (W : Matrix (Fin p) (Fin k) ℝ) (hw : W.rank ≤ d)
    (x : Fin p → ℝ) (z : Fin k → ℝ) (hx : x ∉ LinearMap.range X.transpose.mulVecLin)
    (a : Fin p → ℝ) : Attains d X Y W x z (a ⬝ᵥ (W *ᵥ z)) := by
  obtain ⟨N,hN,hxN⟩ := change_query X x a hx
  refine ⟨N * W, (Matrix.rank_mul_le_right _ _).trans hw, ?_, ?_⟩
  · rw [← Matrix.mul_assoc X N W, hN]
  · rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec x N, hxN]

private theorem any_nonzero_image {m n p k d : ℕ} (X : Matrix (Fin m) (Fin p) ℝ)
    (Y : Matrix (Fin k) (Fin n) ℝ) (W : Matrix (Fin p) (Fin k) ℝ) (hw : W.rank ≤ d)
    (x : Fin p → ℝ) (z : Fin k → ℝ) (hx : x ∉ LinearMap.range X.transpose.mulVecLin)
    (hz : W *ᵥ z ≠ 0) (t : ℝ) : Attains d X Y W x z t := by
  obtain ⟨a,ha,_⟩ := separating_vector ⊥ (W *ᵥ z) (by simpa using hz)
  simpa [smul_dotProduct, ha] using adjust_query X Y W hw x z hx (t • a)

private theorem with_slack {m n p k d : ℕ} (X : Matrix (Fin m) (Fin p) ℝ)
    (Y : Matrix (Fin k) (Fin n) ℝ) (W₀ : Matrix (Fin p) (Fin k) ℝ) (hw : W₀.rank ≤ d)
    (x : Fin p → ℝ) (z : Fin k → ℝ) (hx : x ≠ 0) (hz : z ≠ 0)
    (hout : ¬(x ∈ LinearMap.range X.transpose.mulVecLin ∧ z ∈ LinearMap.range Y.mulVecLin))
    (hsmall : (X * W₀ * Y).rank < d) (t : ℝ) : Attains d X Y W₀ x z t := by
  obtain ⟨B, hB, hobs⟩ := minimum_representative X Y W₀ hw
  obtain ⟨P, hP, hPobs, hp⟩ := indistinguishable_rank_one X Y x z hx hz hout
  let s := t - x ⬝ᵥ (B *ᵥ z)
  let R : Matrix (Fin p) (Fin k) ℝ := (s • (1 : Matrix (Fin p) (Fin p) ℝ)) * P
  have hR : R = s • P := by simp [R]
  have hRdim : R.rank ≤ 1 := (Matrix.rank_mul_le_right _ _).trans hP
  refine ⟨B + R, ?_, ?_, ?_⟩
  · have hadd : (B + R).rank ≤ B.rank + R.rank := by
      unfold Matrix.rank
      rw [Matrix.mulVecLin_add]
      exact EconomicNetworks.Foundations.CellularSheafObstruction.finrank_range_add_le _ _
    omega
  · simp [hR, Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul, hPobs, hobs]
  · simp [hR, Matrix.add_mulVec, Matrix.smul_mulVec, dotProduct_add, dotProduct_smul, hp, s]

private theorem new_query_iff {m n p k d : ℕ} (X : Matrix (Fin m) (Fin p) ℝ)
    (Y : Matrix (Fin k) (Fin n) ℝ) (W₀ : Matrix (Fin p) (Fin k) ℝ) (hw : W₀.rank ≤ d)
    (x : Fin p → ℝ) (z : Fin k → ℝ) (hx : x ≠ 0) (hz : z ≠ 0)
    (hxout : x ∉ LinearMap.range X.transpose.mulVecLin) (hzin : z ∈ LinearMap.range Y.mulVecLin)
    (t : ℝ) : Attains d X Y W₀ x z t ↔ t = 0 ∨ (X * W₀ * Y).rank < d ∨ X *ᵥ (W₀ *ᵥ z) ≠ 0 := by
  constructor
  · rintro ⟨W,hr,heq,ht⟩
    by_cases hs : (X * W₀ * Y).rank < d
    · exact .inr (.inl hs)
    by_cases hv : X *ᵥ (W₀ *ᵥ z) = 0
    · left
      have hr₁ := Matrix.rank_mul_le_left (X * W) Y
      rw [heq] at hr₁
      have hr₂ := Matrix.rank_mul_le_right X W
      have hker := same_kernel W X (by omega)
      obtain ⟨b,rfl⟩ := hzin
      have hk : Y.mulVecLin b ∈ LinearMap.ker (X * W).mulVecLin := by
        change (X * W) *ᵥ (Y *ᵥ b) = 0
        simpa only [Matrix.mulVecLin_apply, Matrix.mulVec_mulVec, ← Matrix.mul_assoc, heq] using hv
      rw [← hker] at hk
      change W *ᵥ (Y.mulVecLin b) = 0 at hk
      simpa only [hk, dotProduct_zero] using ht.symm
    · exact .inr (.inr hv)
  · rintro (rfl | hs | hv)
    · simpa using adjust_query X Y W₀ hw x z hxout 0
    · exact with_slack X Y W₀ hw x z hx hz (fun h => hxout h.1) hs t
    · apply any_nonzero_image X Y W₀ hw x z hxout _ t
      exact fun h => hv (by rw [h, Matrix.mulVec_zero])

private theorem flip_attains {m n p k d : ℕ} {X : Matrix (Fin m) (Fin p) ℝ}
    {Y : Matrix (Fin k) (Fin n) ℝ} {W₀ : Matrix (Fin p) (Fin k) ℝ}
    {x : Fin p → ℝ} {z : Fin k → ℝ} {t : ℝ} (h : Attains d X Y W₀ x z t) :
    Attains d Y.transpose X.transpose W₀.transpose z x t := by
  obtain ⟨W,hr,ho,ht⟩ := h
  refine ⟨W.transpose, by simpa only [Matrix.rank_transpose] using hr, ?_, ?_⟩
  · simpa only [Matrix.transpose_mul, Matrix.mul_assoc] using congrArg Matrix.transpose ho
  · simpa only [Matrix.dotProduct_transpose_mulVec] using ht

/-- Full attainable range of a held-out scalar contrast on the specified
observational fiber. A rank-saturated roster can force zero on a feature
outside one observed span. -/
theorem specific_fiber_range {m n p k d : ℕ} (hd : 0 < d) (X : Matrix (Fin m) (Fin p) ℝ)
    (Y : Matrix (Fin k) (Fin n) ℝ) (W₀ : Matrix (Fin p) (Fin k) ℝ) (hw : W₀.rank ≤ d)
    (x : Fin p → ℝ) (z : Fin k → ℝ) (hx : x ≠ 0) (hz : z ≠ 0) (t : ℝ) :
    (∃ W : Matrix (Fin p) (Fin k) ℝ, W.rank ≤ d ∧ X * W * Y = X * W₀ * Y ∧ x ⬝ᵥ (W *ᵥ z) = t) ↔
    (if x ∈ LinearMap.range X.transpose.mulVecLin then
      if z ∈ LinearMap.range Y.mulVecLin then t = x ⬝ᵥ (W₀ *ᵥ z)
      else t = 0 ∨ (X * W₀ * Y).rank < d ∨ (x ᵥ* W₀) ᵥ* Y ≠ 0
     else if z ∈ LinearMap.range Y.mulVecLin then t = 0 ∨ (X * W₀ * Y).rank < d ∨ X *ᵥ (W₀ *ᵥ z) ≠ 0
     else True) := by
  classical
  by_cases hxin : x ∈ LinearMap.range X.transpose.mulVecLin
  · rw [if_pos hxin]
    by_cases hzin : z ∈ LinearMap.range Y.mulVecLin
    · rw [if_pos hzin]
      constructor
      · rintro ⟨W,hr,ho,rfl⟩
        exact (observational_extrapolability_iff hd X Y x z hx hz).mpr ⟨hxin,hzin⟩ W W₀ hr hw ho
      · rintro rfl
        exact ⟨W₀,hw,rfl,rfl⟩
    · rw [if_neg hzin]
      have hflip : Attains d X Y W₀ x z t ↔ Attains d Y.transpose X.transpose W₀.transpose z x t :=
        ⟨flip_attains, fun h => by simpa only [Matrix.transpose_transpose] using flip_attains h⟩
      change Attains d X Y W₀ x z t ↔ _
      rw [hflip]
      have he := new_query_iff Y.transpose X.transpose W₀.transpose (by simpa using hw)
        z x hz hx (by simpa using hzin) hxin t
      simpa only [← Matrix.transpose_mul, Matrix.rank_transpose, Matrix.mul_assoc,
        Matrix.mulVec_transpose] using he
  · rw [if_neg hxin]
    by_cases hzin : z ∈ LinearMap.range Y.mulVecLin
    · rw [if_pos hzin]
      exact new_query_iff X Y W₀ hw x z hx hz hxin hzin t
    · rw [if_neg hzin, iff_true]
      by_cases hs : (X * W₀ * Y).rank < d
      · exact with_slack X Y W₀ hw x z hx hz (fun h => hxin h.1) hs t
      have hn : W₀ ≠ 0 := by
        rintro rfl
        simp [hd] at hs
      have hb : ∃ b, W₀ *ᵥ b ≠ 0 := by
        by_contra! h
        exact hn (Matrix.ext_iff_mulVec.mpr (by simpa using h))
      obtain ⟨b,hb⟩ := hb
      obtain ⟨N,hNY,hNz⟩ := change_key Y z b hzin
      have ha := any_nonzero_image X Y (W₀ * N) ((Matrix.rank_mul_le_left _ _).trans hw)
        x z hxin (by rwa [← Matrix.mulVec_mulVec, hNz]) t
      obtain ⟨W,hw',ho,ht⟩ := ha
      exact ⟨W,hw',by simpa only [Matrix.mul_assoc,hNY] using ho,ht⟩

/-- If the surrounding row and column are known and compatible, a saturated
central block forces its remaining corner, even for singular rectangular
central blocks. -/
theorem saturated_bordered_corner {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ)
    (u : Fin m → ℝ) (v : Fin n → ℝ) (t : ℝ) :
    (Matrix.of (Fin.cons (Fin.cons t (u ᵥ* A)) (fun i => Fin.cons ((A *ᵥ v) i) (A i)))).rank ≤
      A.rank ↔ t = u ⬝ᵥ (A *ᵥ v) := by
  let B := Matrix.of (Fin.cons (Fin.cons t (u ᵥ* A)) (fun i => Fin.cons ((A *ᵥ v) i) (A i)))
  change B.rank ≤ A.rank ↔ _
  constructor
  · intro hb
    let X : Matrix (Fin m) (Fin (m+1)) ℝ := Matrix.of (fun i j => if j = i.succ then 1 else 0)
    have hXB (i j) : (X * B) i j = B i.succ j := by
      simp [X, Matrix.mul_apply, ite_mul]
    have hs : (X * B).submatrix id Fin.succ = A := by
      ext i j
      rw [Matrix.submatrix_apply, hXB]
      rfl
    have hsub := (X * B).rank_submatrix_le id Fin.succ
    rw [hs] at hsub
    have hker := same_kernel B X ((Matrix.rank_mul_le_right _ _).antisymm (hb.trans hsub))
    let w : Fin (n+1) → ℝ := Fin.cons (1 : ℝ) (-v)
    have hzero : w ∈ LinearMap.ker (X * B).mulVecLin := by
      change (X * B) *ᵥ w = 0
      funext i
      change (∑ j, (X * B) i j * w j) = 0
      simp only [hXB]
      simp only [Matrix.mulVec, dotProduct, w, Fin.sum_univ_succ, B, Matrix.of_apply,
        Fin.cons_zero, Fin.cons_succ, Pi.neg_apply, mul_one, mul_neg, Finset.sum_neg_distrib,
        add_neg_cancel]
    rw [← hker] at hzero
    have htop := congrFun (show B *ᵥ w = 0 from hzero) 0
    change t = _
    rw [Matrix.dotProduct_mulVec]
    change t = ∑ j, (u ᵥ* A) j * v j
    change (∑ j, B 0 j * w j) = 0 at htop
    simp only [w, Fin.sum_univ_succ, B, Matrix.of_apply, Fin.cons_zero, Fin.cons_succ,
      Pi.neg_apply, mul_one, mul_neg, Finset.sum_neg_distrib] at htop
    linarith
  · intro ht
    let P : Matrix (Fin (m+1)) (Fin m) ℝ := Matrix.of (Fin.cons u (1 : Matrix (Fin m) (Fin m) ℝ))
    let Q : Matrix (Fin n) (Fin (n+1)) ℝ := Matrix.of
      (fun i => Fin.cons (v i) ((1 : Matrix (Fin n) (Fin n) ℝ) i))
    have hp₀ (j) : (P * A) 0 j = (u ᵥ* A) j := rfl
    have hps (i : Fin m) (j) : (P * A) i.succ j = A i j := by
      simp [P, Matrix.mul_apply, Matrix.one_apply, ite_mul]
    have hq₀ (i) : (P * A * Q) i 0 = ∑ j, (P * A) i j * v j := rfl
    have hqs (i) (j : Fin n) : (P * A * Q) i j.succ = (P * A) i j := by
      simp [Q, Matrix.mul_apply, Matrix.one_apply, mul_ite]
    have hfactor : P * A * Q = B := by
      ext i j
      refine Fin.cases ?_ (fun r => ?_) i <;> refine Fin.cases ?_ (fun c => ?_) j
      · change (P * A * Q) 0 0 = t
        rw [hq₀, ht, Matrix.dotProduct_mulVec]
        simp only [hp₀, dotProduct]
      · rw [hqs, hp₀]
        rfl
      · rw [hq₀]
        simp only [hps, B, Matrix.of_apply, Fin.cons_zero, Fin.cons_succ, Matrix.mulVec, dotProduct]
      · rw [hqs, hps]
        rfl
    rw [← hfactor]
    exact (Matrix.rank_mul_le_left _ _).trans (Matrix.rank_mul_le_right _ _)

end AtlasWhitebox.Attention.AttentionFeatureFiber
