import AtlasWhitebox.Attention.AttentionHeadWidth

/-!
# Triangular matrix completion and causal head width

Only the lower triangular part of a causal attention table is observable.
For a new column, the preceding columns are already observed on its entire
visible tail. Count a column exactly when that tail leaves their span. This
is the minimum completion rank of the triangular log-odds table. The
triangular minimum-rank completion formula has classical matrix-completion
antecedents, including Woerdeman (1989).
-/

namespace AtlasWhitebox.Attention.CausalAttentionWidth

open scoped Matrix BigOperators
open AtlasWhitebox.Attention.AttentionHeadWidth

variable {𝕜 : Type*} [Field 𝕜] {n : ℕ}

/-- Restrict a column to the coordinates visible when column `j` starts. -/
def tail (D : Matrix (Fin n) (Fin n) 𝕜) (j c i : Fin n) : 𝕜 :=
  if j ≤ i then D i c else 0

/-- Columns that force a new independent direction under every completion. -/
def pivotColumns (D : Matrix (Fin n) (Fin n) 𝕜) : Set (Fin n) :=
  {j | tail D j j ∉ Submodule.span 𝕜 (Set.range (fun c : {c : Fin n // c < j} => tail D j c.1))}

private def projectTail (j : Fin n) : (Fin n → 𝕜) →ₗ[𝕜] (Fin n → 𝕜) :=
  LinearMap.pi (fun i => if j ≤ i then LinearMap.proj i else 0)

private theorem projectTail_completion (D B : Matrix (Fin n) (Fin n) 𝕜)
    (hb : ∀ i j, j ≤ i → B i j = D i j) (j c : Fin n) (hc : c ≤ j) :
    projectTail j (B.col c) = tail D j c := by
  funext i
  by_cases h : j ≤ i
  · simpa [projectTail, tail, h, Matrix.col_apply] using hb i c (hc.trans h)
  · simp [projectTail, tail, h]

private theorem forced_columns_le_rank (D B : Matrix (Fin n) (Fin n) 𝕜)
    (hb : ∀ i j, j ≤ i → B i j = D i j) : (pivotColumns D).ncard ≤ B.rank := by
  classical
  have ind (s : Finset (Fin n)) : (∀ a ∈ s, a ∈ pivotColumns D) →
      LinearIndepOn 𝕜 B.col (s : Set (Fin n)) := by
    induction s using Finset.induction_on_max with
    | empty => simp [linearIndepOn_empty]
    | insert a s hlt ih =>
      intro hs
      have hnot : a ∉ s := fun h => (hlt a h).false
      rw [Finset.coe_insert, linearIndepOn_insert (by simpa using hnot)]
      refine ⟨ih (fun k hk => hs k (Finset.mem_insert_of_mem hk)), ?_⟩
      intro hm
      have hp := hs a (Finset.mem_insert_self _ _)
      apply hp
      rw [← projectTail_completion D B hb a a le_rfl]
      apply Submodule.span_mono _ (Submodule.apply_mem_span_image_of_mem_span (projectTail a) hm)
      rintro _ ⟨_, ⟨c, hc, rfl⟩, rfl⟩
      exact ⟨⟨c, hlt c hc⟩, (projectTail_completion D B hb a c (hlt c hc).le).symm⟩
  have hli : LinearIndependent 𝕜 (fun c : pivotColumns D => B.col c.1) := by
    have hs := ind (pivotColumns D).toFinset (fun _ h => Set.mem_toFinset.mp h)
    rw [Set.coe_toFinset] at hs
    exact hs.linearIndependent
  rw [← Set.fintypeCard_eq_ncard, ← finrank_span_eq_card hli, Matrix.rank_eq_finrank_span_cols]
  apply Submodule.finrank_mono
  apply Submodule.span_mono
  rintro _ ⟨j, rfl⟩
  exact ⟨j.1, rfl⟩

private theorem completion_of_forced_columns (D : Matrix (Fin n) (Fin n) 𝕜) :
    ∃ B : Matrix (Fin n) (Fin n) 𝕜,
      (∀ i j, j ≤ i → B i j = D i j) ∧ B.rank ≤ (pivotColumns D).ncard := by
  classical
  let P := Submodule.span 𝕜 (Set.range (fun c : pivotColumns D => D.col c.1))
  have lift (j : Fin n) : ∃ v ∈ P, ∀ i, j ≤ i → v i = D i j := by
    induction j using WellFoundedLT.induction with
    | ind j ih =>
      by_cases hp : j ∈ pivotColumns D
      · exact ⟨D.col j, Submodule.subset_span ⟨⟨j, hp⟩, rfl⟩, fun _ _ => rfl⟩
      · have hdep : tail D j j ∈ Submodule.span 𝕜
            (Set.range (fun c : {c : Fin n // c < j} => tail D j c.1)) := by
          by_contra h
          exact hp h
        obtain ⟨w, hw⟩ := (Submodule.mem_span_range_iff_exists_fun 𝕜).mp hdep
        choose v hv ha using (fun c : {c : Fin n // c < j} => ih c.1 c.2)
        refine ⟨∑ c, w c • v c, P.sum_mem (fun c _ => P.smul_mem _ (hv c)), ?_⟩
        intro i hi
        have he := congrFun hw i
        simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, tail, if_pos hi] at he
        calc
          (∑ c, w c • v c) i = ∑ c, w c * v c i := by
            simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
          _ = ∑ c, w c * D i c.1 := Finset.sum_congr rfl
            (fun c _ => by rw [ha c i (c.2.le.trans hi)])
          _ = D i j := he
  choose v hspan hagree using lift
  let B := Matrix.of (fun i j => v j i)
  refine ⟨B, fun i j h => hagree j i h, ?_⟩
  have hle : Submodule.span 𝕜 (Set.range B.col) ≤ P := by
    apply Submodule.span_le.mpr
    rintro _ ⟨c, rfl⟩
    exact hspan c
  rw [Matrix.rank_eq_finrank_span_cols]
  exact (Submodule.finrank_mono hle).trans
    ((finrank_range_le_card (R := 𝕜) _).trans (Set.fintypeCard_eq_ncard _).le)

/-- For lower-triangular observations, counting independent restricted column
tails gives the exact least completion rank. Upper-triangular entries of the
input never constrain the completion. -/
theorem triangular_completion_iff {d : ℕ} (D : Matrix (Fin n) (Fin n) 𝕜) :
    (∃ B : Matrix (Fin n) (Fin n) 𝕜, (∀ i j, j ≤ i → B i j = D i j) ∧ B.rank ≤ d) ↔
      (pivotColumns D).ncard ≤ d := by
  constructor
  · rintro ⟨B, h, hdim⟩
    exact (forced_columns_le_rank D B h).trans hdim
  · intro h
    obtain ⟨B, hB, hd⟩ := completion_of_forced_columns D
    exact ⟨B, hB, hd.trans h⟩

/-- The minimum width of one causal dot-product attention head is the minimum
rank of a completion of its visible anchored log odds. The pivot count computes
this rank from visible cells alone. -/
theorem causal_attention_width_iff (A : Matrix (Fin (n + 1)) (Fin (n + 1)) ℝ)
    (d : ℕ) (hpos : ∀ i j, j ≤ i → 0 < A i j)
    (hsum : ∀ i, ∑ j ∈ Finset.univ.filter (fun j => j ≤ i), A i j = 1) :
    let D := Matrix.of (fun i j => Real.log (A i j) - Real.log (A i 0))
    (∃ (U : Matrix (Fin (n + 1)) (Fin d) ℝ) (V : Matrix (Fin d) (Fin (n + 1)) ℝ),
      ∀ i j, j ≤ i → Real.exp ((U * V) i j) /
        (∑ k ∈ Finset.univ.filter (fun k => k ≤ i), Real.exp ((U * V) i k)) = A i j) ↔
      (pivotColumns D).ncard ≤ d := by
  intro D
  rw [← triangular_completion_iff D]
  constructor
  · rintro ⟨U, V, huv⟩
    let W := Matrix.of (fun t j => V t j - V t 0)
    refine ⟨U * W, ?_, (Matrix.rank_mul_le_left _ _).trans U.rank_le_width⟩
    intro i j hj
    let Z := ∑ k ∈ Finset.univ.filter (fun k => k ≤ i), Real.exp ((U * V) i k)
    have hz : 0 < Z := Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨i, by simp⟩
    have hlog (c) (hc : c ≤ i) : Real.log (A i c) = (U * V) i c - Real.log Z := by
      rw [← huv i c hc, Real.log_div (Real.exp_pos _).ne' hz.ne', Real.log_exp]
    simp [D, W, Matrix.mul_apply, mul_sub, Finset.sum_sub_distrib, hlog j hj,
      hlog 0 (Fin.zero_le i)]
  · rintro ⟨B, hB, hd⟩
    obtain ⟨U, V, huv⟩ := (rank_le_iff_factor B).mp hd
    refine ⟨U, V, ?_⟩
    rw [huv]
    intro i j hj
    have h0 := hpos i 0 (Fin.zero_le i)
    have he (c) (hc : c ≤ i) : Real.exp (B i c) = A i c / A i 0 := by
      rw [hB i c hc]
      simp [D, Real.exp_sub, Real.exp_log (hpos i c hc), Real.exp_log h0]
    have hz : (∑ k ∈ Finset.univ.filter (fun k => k ≤ i), Real.exp (B i k)) = 1 / A i 0 := by
      calc
        _ = ∑ k ∈ Finset.univ.filter (fun k => k ≤ i), A i k / A i 0 :=
          Finset.sum_congr rfl (fun k hk => he k (Finset.mem_filter.mp hk).2)
        _ = _ := by rw [← Finset.sum_div, hsum]
    rw [he j hj, hz]
    field_simp

end AtlasWhitebox.Attention.CausalAttentionWidth
