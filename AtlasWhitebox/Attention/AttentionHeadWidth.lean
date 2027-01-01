import AtlasWhitebox.Attention.AttentionIntrinsicGauge

/-!
# Minimum width of a finite dot-product attention table

A reference key removes the row shifts of a softmax logit table. The remaining
log-odds matrix has rank equal to the minimum unrestricted query/key width.
Allowing a learned scalar bias for each key also removes a reference query,
so anchored four-corner differences give the corresponding width.

The row-shift minimum-rank characterization of the softmax bottleneck is due
to Yang, Dai, Salakhutdinov and Cohen (ICLR 2018). These criteria compute that
minimum in a fixed gauge. Scope is one finite, unmasked, strictly positive
row-stochastic table, with freely chosen real queries and keys.
-/

namespace AtlasWhitebox.Attention.AttentionHeadWidth

open scoped BigOperators Matrix
open AtlasWhitebox.Attention.AttentionIntrinsicGauge

/-- A finite matrix over a field factors through exactly the widths at least its rank. -/
theorem rank_le_iff_factor {𝕜 : Type*} [Field 𝕜] {m n d : ℕ}
    (A : Matrix (Fin m) (Fin n) 𝕜) :
    A.rank ≤ d ↔ ∃ (U : Matrix (Fin m) (Fin d) 𝕜)
      (V : Matrix (Fin d) (Fin n) 𝕜), U * V = A := by
  classical
  constructor
  · intro h
    let f := A.mulVecLin
    have hdim : Module.finrank 𝕜 (LinearMap.range f) ≤ Module.finrank 𝕜 (Fin d → 𝕜) := by
      simpa [f, Matrix.rank] using h
    obtain ⟨enc, hinj⟩ := finrank_le_iff_exists_linearMap.mp hdim
    let dec := (LinearMap.range f).subtype.comp enc.leftInverse
    let read := enc.comp f.rangeRestrict
    have hcomp : dec.comp read = f := by
      apply LinearMap.ext
      intro x
      change ((enc.leftInverse (enc (f.rangeRestrict x))) : Fin m → 𝕜) = f x
      rw [LinearMap.leftInverse_apply_of_inj (LinearMap.ker_eq_bot.mpr hinj)]
      rfl
    refine ⟨LinearMap.toMatrix' dec, LinearMap.toMatrix' read, ?_⟩
    rw [← LinearMap.toMatrix'_comp, hcomp]
    exact LinearMap.toMatrix'_toLin' A
  · rintro ⟨U, V, rfl⟩
    exact (Matrix.rank_mul_le_left U V).trans U.rank_le_width

/-- Recover every logit column from a known positive probability table up to its row shift. -/
theorem softmax_eq_iff_log_shift {m n : ℕ} [Nonempty (Fin n)]
    (A L : Matrix (Fin m) (Fin n) ℝ)
    (hpos : ∀ i j, 0 < A i j) (hsum : ∀ i, ∑ j, A i j = 1) :
    rowSoftmax L = A ↔ ∃ r : Fin m → ℝ, ∀ i j, Real.log (A i j) = L i j + r i := by
  have hA : rowSoftmax (fun i j => Real.log (A i j)) = A := by
    funext i j
    simp [rowSoftmax, Real.exp_log (hpos _ _), hsum]
  calc
    rowSoftmax L = A ↔ rowSoftmax L = rowSoftmax (fun i j => Real.log (A i j)) := by rw [hA]
    _ ↔ _ := rowSoftmax_eq_iff L (fun i j => Real.log (A i j))

/-- Exact width criterion from the log-odds against any reference key. -/
theorem attention_width_iff_log_odds_rank {m n d : ℕ}
    (A : Matrix (Fin m) (Fin n) ℝ) (k : Fin n)
    (hpos : ∀ i j, 0 < A i j) (hsum : ∀ i, ∑ j, A i j = 1) :
    (∃ (U : Matrix (Fin m) (Fin d) ℝ) (V : Matrix (Fin d) (Fin n) ℝ),
        rowSoftmax (U * V) = A) ↔
      (Matrix.of (fun i j => Real.log (A i j) - Real.log (A i k))).rank ≤ d := by
  letI : Nonempty (Fin n) := ⟨k⟩
  rw [rank_le_iff_factor]
  constructor
  · rintro ⟨U, V, h⟩
    obtain ⟨r, hr⟩ := (softmax_eq_iff_log_shift A _ hpos hsum).mp h
    refine ⟨U, Matrix.of (fun t j => V t j - V t k), ?_⟩
    ext i j
    simp only [Matrix.mul_apply, Matrix.of_apply, mul_sub, Finset.sum_sub_distrib,
      hr i j, hr i k]
    ring
  · rintro ⟨U, V, h⟩
    refine ⟨U, V, (softmax_eq_iff_log_shift A _ hpos hsum).mpr ?_⟩
    exact ⟨fun i => Real.log (A i k), fun i j => by rw [h]; simp⟩

/-- With a free key bias, the exact minimum width is the rank of the anchored
four-corner interactions. Zero width permits any identical family of rows. -/
theorem attention_key_bias_width_iff_four_corner_rank {m n d : ℕ}
    (A : Matrix (Fin m) (Fin n) ℝ) (k : Fin n)
    (hpos : ∀ i j, 0 < A i j) (hsum : ∀ i, ∑ j, A i j = 1) (q : Fin m) :
    (∃ (U : Matrix (Fin m) (Fin d) ℝ) (V : Matrix (Fin d) (Fin n) ℝ) (b : Fin n → ℝ),
        rowSoftmax (fun i j => (U * V) i j + b j) = A) ↔
      (Matrix.of (fun i j => fourCorner (fun a c => Real.log (A a c)) i q j k)).rank ≤ d := by
  letI : Nonempty (Fin n) := ⟨k⟩
  rw [rank_le_iff_factor]
  constructor
  · rintro ⟨U, V, b, h⟩
    obtain ⟨r, hr⟩ := (softmax_eq_iff_log_shift A _ hpos hsum).mp h
    refine ⟨Matrix.of (fun i t => U i t - U q t),
      Matrix.of (fun t j => V t j - V t k), ?_⟩
    ext i j
    simp only [Matrix.of_apply, fourCorner, hr i j, hr i k, hr q j, hr q k,
      Matrix.mul_apply, mul_sub, sub_mul, Finset.sum_sub_distrib]
    ring
  · rintro ⟨U, V, h⟩
    refine ⟨U, V, (fun j => Real.log (A q j) - Real.log (A q k)),
      (softmax_eq_iff_log_shift A _ hpos hsum).mpr ?_⟩
    refine ⟨fun i => Real.log (A i k), fun i j => ?_⟩
    rw [h]
    simp only [Matrix.of_apply, fourCorner]
    ring

/-- Every width occurs. A common reference key followed by one preferred key
per query leaves the identity matrix on the nonreference log-odds columns. -/
theorem exact_width_all_dimensions (d w : ℕ) :
    let L := Matrix.of (fun (i : Fin d) (j : Fin (d + 1)) =>
      if i.succ = j then (1 : ℝ) else 0)
    (∃ (U : Matrix (Fin d) (Fin w) ℝ) (V : Matrix (Fin w) (Fin (d + 1)) ℝ),
      rowSoftmax (U * V) = rowSoftmax L) ↔ d ≤ w := by
  intro L
  rw [attention_width_iff_log_odds_rank (rowSoftmax L) (0 : Fin (d + 1))
    (rowSoftmax_pos L) (rowSoftmax_sum_one L)]
  have hlog : Matrix.of (fun i j => Real.log (rowSoftmax L i j) -
      Real.log (rowSoftmax L i 0)) = L := by
    ext i j
    simp [log_rowSoftmax, L, Matrix.of_apply]
  have hsub : L.submatrix id Fin.succ = (1 : Matrix (Fin d) (Fin d) ℝ) := by
    ext i j
    simp [L, Matrix.submatrix_apply, Matrix.one_apply]
  have hlo := L.rank_submatrix_le id Fin.succ
  rw [hsub, Matrix.rank_one, Fintype.card_fin] at hlo
  rw [hlog, Nat.le_antisymm L.rank_le_height hlo]

end AtlasWhitebox.Attention.AttentionHeadWidth
