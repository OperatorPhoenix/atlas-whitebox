import AtlasWhitebox.Attention.TemperatureReadoutEquivalence

/-!
# Minimum comparison count for two independently normalized attention heads

The rank of an integer-valued incidence matrix determines how many scalar comparisons can
test equality of the full response curves for every choice of values at two fixed logit tables.
-/
namespace AtlasWhitebox.Attention.MinimumTemperatureComparisons
open scoped BigOperators Matrix
open Finset AtlasWhitebox.Attention.TemperatureReadoutEquivalence
open AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge
noncomputable section

private theorem rank_le_of_ker {A B J : Type*} [Fintype A] [Fintype B] [Fintype J]
    (M : Matrix A J ℝ) (N : Matrix B J ℝ) (h : LinearMap.ker N.mulVecLin ≤ LinearMap.ker M.mulVecLin) :
    M.rank ≤ N.rank := by
  have hmono := Submodule.finrank_mono h
  have hm := M.mulVecLin.finrank_range_add_finrank_ker
  have hn := N.mulVecLin.finrank_range_add_finrank_ker
  unfold Matrix.rank
  omega

/-- A rank-sized selection of original measurement rows preserves the whole kernel. -/
private theorem row_selection {A J : Type*} [Fintype A] [Fintype J]
    (M : Matrix A J ℝ) :
    ∃ pick : Fin M.rank → A, Function.Injective pick ∧
      ∀ x, (∀ i, (M *ᵥ x) (pick i) = 0) → M *ᵥ x = 0 := by
  classical
  rw [M.rank_eq_finrank_span_row]
  obtain ⟨f, hf, hspan, hlin⟩ :=
    Submodule.exists_fun_fin_finrank_span_eq ℝ (Set.range M.row)
  choose pick hp using hf
  refine ⟨pick, fun i j hij => hlin.injective ((hp i).symm.trans ((congrArg M.row hij).trans (hp j))), ?_⟩
  intro x hx
  let ev : (J → ℝ) →ₗ[ℝ] ℝ := (dotProductBilin ℝ ℝ).flip x
  have hsub : Submodule.span ℝ (Set.range f) ≤ LinearMap.ker ev := by
    apply Submodule.span_le.mpr
    rintro _ ⟨i, rfl⟩
    rw [← hp i]
    exact hx i
  rw [hspan] at hsub
  funext i
  exact hsub (Submodule.subset_span (Set.mem_range_self i))

variable {I J : Type*} [Fintype I] [Fintype J]

/-- Each column counts how often a fixed key contributes to each pair-sum bin, with opposite
signs for the two heads. The rank depends only on the additive coincidences of the logits. -/
def incidence (s : I → ℝ) (t : J → ℝ) : Matrix (spectrum s t) (I ⊕ J) ℝ :=
  Matrix.of fun z => Sum.elim
    (fun i => ((univ.filter (fun j => s i + t j = z.val)).card : ℝ))
    (fun j => -((univ.filter (fun i => s i + t j = z.val)).card : ℝ))

private theorem weight_count {A : Type*} [Fintype A] (p : A → Prop) [DecidablePred p]
    (v : ℝ) : ((univ.filter p).card : ℝ) * v = ∑ i, if p i then v else 0 := by
  rw [← sum_filter]
  simp

theorem incidence_apply (s : I → ℝ) (t : J → ℝ) (x : I ⊕ J → ℝ) (z : spectrum s t) :
    (incidence s t *ᵥ x) z = imbalance s (fun i => x (.inl i)) t (fun j => x (.inr j)) z := by
  classical
  simp only [incidence, Matrix.mulVec, dotProduct, Fintype.sum_sum_type, Matrix.of_apply,
    Sum.elim_inl, Sum.elim_inr, neg_mul, sum_neg_distrib, ← sub_eq_add_neg, weight_count]
  unfold imbalance
  rw [sum_sub_distrib, sum_filter, sum_filter, Fintype.sum_prod_type, Fintype.sum_prod_type,
    Finset.sum_comm (s := (univ : Finset J)) (t := (univ : Finset I))]

private def probes {A : Type*} (s : I → ℝ) (t : J → ℝ) (q : A → ℝ) : Matrix A (I ⊕ J) ℝ :=
  Matrix.of fun a => Sum.elim (softmax (q a) s) (fun j => -softmax (q a) t j)

private theorem probe_apply {A : Type*} (s : I → ℝ) (t : J → ℝ) (q : A → ℝ)
    (x : I ⊕ J → ℝ) (a : A) :
    (probes s t q *ᵥ x) a = readout (q a) s (fun i => x (.inl i)) -
      readout (q a) t (fun j => x (.inr j)) := by
  simp [probes, Matrix.mulVec, dotProduct, Fintype.sum_sum_type, readout, sub_eq_add_neg]

variable [Nonempty I] [Nonempty J]

/-- The kernel consists precisely of paired value tables with identical response curves. -/
theorem incidence_zero_iff (s : I → ℝ) (t : J → ℝ) (x : I ⊕ J → ℝ) :
    incidence s t *ᵥ x = 0 ↔
      ∀ β, readout β s (fun i => x (.inl i)) = readout β t (fun j => x (.inr j)) := by
  constructor
  · intro h β
    apply (readout_eq_iff_sum ..).mpr
    apply sum_eq_zero
    intro z hz
    have hc := congrFun h ⟨z, hz⟩
    rw [incidence_apply] at hc
    exact mul_eq_zero_of_left hc _
  · intro hall
    funext z
    rw [incidence_apply]
    exact (all_iff_fibers ..).mp hall z

/-- A set of temperatures whose comparisons certify agreement for all possible values. -/
def Certifies (s : I → ℝ) (t : J → ℝ) (P : Finset ℝ) : Prop :=
  ∀ v w, (∀ β ∈ P, readout β s v = readout β t w) → ∀ β, readout β s v = readout β t w

private theorem rank_le_card_of_certifies (s : I → ℝ) (t : J → ℝ) (P : Finset ℝ)
    (hc : Certifies s t P) : (incidence s t).rank ≤ P.card := by
  let M := probes s t (fun p : P => (p : ℝ))
  have hker : LinearMap.ker M.mulVecLin ≤ LinearMap.ker (incidence s t).mulVecLin := by
    intro x hx
    apply (incidence_zero_iff s t x).mpr
    apply hc
    intro β hβ
    let p : P := ⟨β, hβ⟩
    have h := congrFun (show M *ᵥ x = 0 from hx) p
    exact sub_eq_zero.mp ((probe_apply s t (fun y : P => (y : ℝ)) x p).symm.trans h)
  exact (rank_le_of_ker (incidence s t) M hker).trans (by simpa using M.rank_le_card_height)

/-- The optimum is attained by selecting independent rows from the finite integer test grid.
Every valid roster, at arbitrary real temperatures, costs at least this rank. -/
theorem least_comparisons (s : I → ℝ) (t : J → ℝ) :
    IsLeast {r : ℕ | ∃ P : Finset ℝ, P.card = r ∧ Certifies s t P} (incidence s t).rank := by
  classical
  let N := (spectrum s t).card
  let q (j : Fin N) := (j.val : ℝ)
  let M := probes s t q
  have hker : LinearMap.ker M.mulVecLin = LinearMap.ker (incidence s t).mulVecLin := by
    ext x
    change (M *ᵥ x = 0) ↔ (incidence s t *ᵥ x = 0)
    rw [incidence_zero_iff, ← grid_iff_all _ _ _ _ 0 1 one_ne_zero]
    simp only [zero_add, mul_one]
    constructor
    · intro hx j hj
      exact sub_eq_zero.mp ((probe_apply s t q x ⟨j, hj⟩).symm.trans (congrFun hx ⟨j, hj⟩))
    · intro h
      funext j
      exact (probe_apply s t q x j).trans (sub_eq_zero.mpr (h j j.isLt))
  have hr : M.rank = (incidence s t).rank :=
    Nat.le_antisymm (rank_le_of_ker _ _ hker.ge) (rank_le_of_ker _ _ hker.le)
  obtain ⟨pick, hinj, hs⟩ := row_selection M
  let P := univ.image (fun j => q (pick j))
  have hi : Function.Injective q := by
    intro i j h
    change (i.val : ℝ) = (j.val : ℝ) at h
    apply Fin.ext
    exact_mod_cast h
  refine ⟨⟨P, ?_, ?_⟩, ?_⟩
  · change (univ.image (fun j => q (pick j))).card = _
    rw [card_image_of_injective _ (show Function.Injective (fun j => q (pick j)) from hi.comp hinj),
      card_univ, Fintype.card_fin, hr]
  · intro v w h
    let x := Sum.elim v w
    have hg : M *ᵥ x = 0 := hs x (fun j => by
      rw [probe_apply]
      exact sub_eq_zero.mpr (h _ (mem_image_of_mem _ (mem_univ j))))
    have hc : incidence s t *ᵥ x = 0 := hker.le (show x ∈ LinearMap.ker M.mulVecLin from hg)
    exact (incidence_zero_iff s t x).mp hc
  · rintro r ⟨P, rfl, hP⟩
    exact rank_le_card_of_certifies s t P hP

end
end AtlasWhitebox.Attention.MinimumTemperatureComparisons
