import AtlasWhitebox.Attention.TiedAttentionGram

/-! A minimally wide tied attention table identifies its full raw Gram
matrix. Extra dimensions admit exactly the nonnegative constant offsets. -/

namespace AtlasWhitebox.Attention.TiedAttentionGramFiber

open scoped Matrix BigOperators
open AtlasWhitebox.Attention.AttentionIntrinsicGauge
open AtlasWhitebox.Attention.TiedAttentionGram

private def delta {n d : ℕ} (X : Matrix (Fin n) (Fin d) ℝ) (q : Fin n) :
    Matrix (Fin n) (Fin d) ℝ := Matrix.of (fun i t => X i t - X q t)

private theorem delta_rank {n d : ℕ} (X : Matrix (Fin n) (Fin d) ℝ) (q : Fin n) :
    (delta X q).rank = (Matrix.of (fun i j => fourCorner (X * X.transpose) i q j q)).rank := by
  rw [← Matrix.rank_self_mul_transpose (delta X q)]
  congr 1
  ext i j
  simp only [delta, Matrix.of_apply, fourCorner, Matrix.mul_apply, Matrix.transpose_apply,
    sub_mul, mul_sub, Finset.sum_sub_distrib]
  ring

private theorem affine_origin {n d : ℕ} (q : Fin n) (X : Matrix (Fin n) (Fin d) ℝ)
    (hd : (delta X q).rank = d) :
    ∃ a : Fin n → ℝ, (∑ i, a i) = 1 ∧ X.transpose *ᵥ a = 0 := by
  classical
  have ht : LinearMap.range (delta X q).transpose.mulVecLin = ⊤ := by
    apply Submodule.eq_top_of_finrank_eq
    change (delta X q).transpose.rank = _
    simp [Matrix.rank_transpose, hd]
  obtain ⟨w, hw⟩ := LinearMap.range_eq_top.mp ht (X q)
  let a := fun i => (if i = q then (1 + ∑ k, w k) else 0) - w i
  refine ⟨a, ?_, ?_⟩
  · simp [a, Finset.sum_sub_distrib]
  · funext t
    have hw' := congrFun hw t
    change (∑ i, (X i t - X q t) * w i) = X q t at hw'
    simp only [sub_mul, Finset.sum_sub_distrib, ← Finset.mul_sum] at hw'
    change (∑ i, X i t * ((if i = q then 1 + ∑ k, w k else 0) - w i)) = 0
    simp only [mul_sub, Finset.sum_sub_distrib, mul_ite, mul_zero,
      Finset.sum_ite_eq', Finset.mem_univ, if_true]
    linarith

private theorem shift_nonneg {n d e : ℕ} (q : Fin n) (X : Matrix (Fin n) (Fin d) ℝ)
    (Y : Matrix (Fin n) (Fin e) ℝ) (hd : (delta X q).rank = d) (c : ℝ)
    (hs : ∀ i j, (Y * Y.transpose) i j = (X * X.transpose) i j + c) : 0 ≤ c := by
  obtain ⟨a, ha, hXa⟩ := affine_origin q X hd
  have hzero : (X * X.transpose) *ᵥ a = 0 := by
    rw [← Matrix.mulVec_mulVec, hXa, Matrix.mulVec_zero]
  have hy : (Y * Y.transpose) *ᵥ a = fun _ => c := by
    funext i
    have hz := congrFun hzero i
    change (∑ j, (X * X.transpose) i j * a j) = 0 at hz
    simp only [Matrix.mulVec, dotProduct, hs, add_mul, Finset.sum_add_distrib,
      ← Finset.mul_sum, ha, hz, zero_add, mul_one]
  have hg := ((gram_factor_iff_psd_rank (Y * Y.transpose)).mp ⟨Y, rfl⟩).1
  have hp := hg.dotProduct_mulVec_nonneg a
  simpa only [hy, star_trivial, dotProduct, ← Finset.sum_mul, ha, one_mul] using hp

private theorem gram_symm {n d : ℕ} (X : Matrix (Fin n) (Fin d) ℝ) (i j : Fin n) :
    (X * X.transpose) i j = (X * X.transpose) j i := by
  simp only [Matrix.mul_apply, Matrix.transpose_apply]
  simp only [mul_comm]

/-- Every tied realization of the same table shares the minimal Gram up to a
single nonnegative offset, which vanishes when the widths agree. -/
theorem minimal_gram_identifiability {n d e : ℕ} (q : Fin n) (X : Matrix (Fin n) (Fin d) ℝ)
    (hmin : (Matrix.of (fun i j => fourCorner (X * X.transpose) i q j q)).rank = d)
    (Y : Matrix (Fin n) (Fin e) ℝ)
    (h : rowSoftmax (Y * Y.transpose) = rowSoftmax (X * X.transpose)) :
    d ≤ e ∧ ∃ c : ℝ, 0 ≤ c ∧ (d = e → c = 0) ∧
      ∀ i j, (Y * Y.transpose) i j = (X * X.transpose) i j + c := by
  letI : Nonempty (Fin n) := ⟨q⟩
  obtain ⟨r, hr⟩ := (rowSoftmax_eq_iff _ _).mp h.symm
  have hs (i j) : (Y * Y.transpose) i j = (X * X.transpose) i j + r q := by
    have hi := hr i q
    rw [gram_symm Y i q, gram_symm X i q, hr q i] at hi
    linarith [hr i j]
  have hcorn : Matrix.of (fun i j => fourCorner (Y * Y.transpose) i q j q) =
      Matrix.of (fun i j => fourCorner (X * X.transpose) i q j q) := by
    ext i j
    simp only [Matrix.of_apply, fourCorner, hs]
    ring
  have hdx := (delta_rank X q).trans hmin
  have hdy : (delta Y q).rank = d := by rw [delta_rank, hcorn, hmin]
  have hc := shift_nonneg q X Y hdx (r q) hs
  refine ⟨hdy ▸ (delta Y q).rank_le_width, r q, hc, ?_, hs⟩
  intro he
  have hc' := shift_nonneg q Y X (hdy.trans he) (-r q) (fun i j => by linarith [hs i j])
  linarith

/-- All nonnegative offsets occur at every surplus width; this describes the
whole Gram fiber, including zero width and singular centered data. -/
theorem full_gram_fiber {n d e : ℕ} (q : Fin n) (X : Matrix (Fin n) (Fin d) ℝ)
    (hmin : (Matrix.of (fun i j => fourCorner (X * X.transpose) i q j q)).rank = d)
    (L : Matrix (Fin n) (Fin n) ℝ) :
    (∃ Y : Matrix (Fin n) (Fin e) ℝ, rowSoftmax (Y * Y.transpose) = rowSoftmax (X * X.transpose)
        ∧ Y * Y.transpose = L) ↔ d ≤ e ∧ ∃ c : ℝ, 0 ≤ c ∧ (d = e → c = 0) ∧
        ∀ i j, L i j = (X * X.transpose) i j + c := by
  letI : Nonempty (Fin n) := ⟨q⟩
  constructor
  · rintro ⟨Y, h, rfl⟩
    exact minimal_gram_identifiability q X hmin Y h
  · rintro ⟨hle, c, hc, hzero, hs⟩
    have hfactor : ∃ Y : Matrix (Fin n) (Fin e) ℝ, Y * Y.transpose = L := by
      apply (gram_factor_iff_psd_rank L).mpr
      by_cases h : c = 0
      · have hL : L = X * X.transpose := by ext i j; simp [hs i j, h]
        rw [hL]
        obtain ⟨hpsd, hr⟩ := (gram_factor_iff_psd_rank _).mp ⟨X, rfl⟩
        exact ⟨hpsd, hr.trans hle⟩
      · have hd : d + 1 ≤ e := by by_contra! hn; exact h (hzero (by omega))
        let W : Matrix (Fin n) (Fin (d + 1)) ℝ := Matrix.of (fun i => Fin.cons (Real.sqrt c) (X i))
        have hw : W * W.transpose = L := by
          ext i j
          rw [hs]
          simp only [W, Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply,
            Fin.sum_univ_succ, Fin.cons_zero, Fin.cons_succ, Real.mul_self_sqrt hc]
          ring
        obtain ⟨hpsd, hr⟩ := (gram_factor_iff_psd_rank _).mp ⟨W, hw⟩
        exact ⟨hpsd, hr.trans hd⟩
    obtain ⟨Y, hy⟩ := hfactor
    refine ⟨Y, ?_, hy⟩
    rw [hy]
    exact ((rowSoftmax_eq_iff _ _).mpr ⟨fun _ => c, hs⟩).symm

end AtlasWhitebox.Attention.TiedAttentionGramFiber
