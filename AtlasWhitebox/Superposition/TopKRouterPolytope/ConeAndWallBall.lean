import Mathlib

/-!
# Strict Top-`k` Hypersimplex Normal-Fan Cone & Zero-Slack Euclidean Wall-Distance Ball

Defines the strict Top-`k` routing region `TopKCone W S`, proves its hypersimplex normal-fan
characterization (`mem_topKCone_iff_hypersimplex_normal`), convexity, positive cone invariance,
pairwise disjointness, and openness, and proves the zero-slack open and closed Euclidean
wall-distance `iff` ball theorems (`topk_ball_iff`, `topk_closed_ball_iff`, and metric forms)
with explicit adversarial boundary and strict-flip witnesses.
-/

namespace AtlasWhitebox.Superposition.TopKRouterPolytope

open scoped BigOperators Matrix
open Finset

section TopKCone

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
variable {ι : Type*}

/-- Strict Top-`k` routing region for router rows `W : ι → V` and active expert set `S`:
every selected expert `i ∈ S` strictly outscores every unselected expert `j ∉ S`. -/
def TopKCone (W : ι → V) (S : Finset ι) : Set V :=
  {x : V | ∀ i ∈ S, ∀ j ∉ S, 0 < inner ℝ (W i - W j) x}

theorem mem_topKCone_iff (W : ι → V) (S : Finset ι) (x : V) :
    x ∈ TopKCone W S ↔ ∀ i ∈ S, ∀ j ∉ S, 0 < inner ℝ (W i - W j) x :=
  Iff.rfl

/-- Strict Top-`k` cone membership expressed directly in terms of pairwise expert logits. -/
theorem mem_topKCone_iff_logit_lt (W : ι → V) (S : Finset ι) (x : V) :
    x ∈ TopKCone W S ↔ ∀ i ∈ S, ∀ j ∉ S, inner ℝ (W j) x < inner ℝ (W i) x := by
  constructor <;> intro h i hi j hj
  · have hpos := h i hi j hj; rw [inner_sub_left] at hpos; linarith
  · rw [inner_sub_left]; linarith [h i hi j hj]

/-- **Hypersimplex Normal-Fan Characterization:** `x ∈ TopKCone W S` if and only if the vertex
`1_S` of the hypersimplex `Δ(|S|, ι)` strictly maximizes the total selected logit `∑_{i ∈ T} ⟨W_i, x⟩`
over all other subsets `T` of the same cardinality `|T| = |S|`. -/
theorem mem_topKCone_iff_hypersimplex_normal [DecidableEq ι] (W : ι → V) (S : Finset ι) (x : V) :
    x ∈ TopKCone W S ↔
      ∀ T : Finset ι, T.card = S.card → T ≠ S →
        ∑ j ∈ T, inner ℝ (W j) x < ∑ i ∈ S, inner ℝ (W i) x := by
  rw [mem_topKCone_iff_logit_lt]
  constructor
  · intro hx T hcard hne
    have hST_ne : (S \ T).Nonempty := by
      by_contra h
      rw [Finset.not_nonempty_iff_eq_empty, Finset.sdiff_eq_empty_iff_subset] at h
      exact hne (Finset.eq_of_subset_of_card_le h hcard.le).symm
    have hS_split := Finset.card_sdiff_add_card_inter S T
    have hT_split := Finset.card_sdiff_add_card_inter T S
    have hcard_diff : (S \ T).card = (T \ S).card := by rw [Finset.inter_comm] at hT_split; omega
    have hTS_ne : (T \ S).Nonempty := Finset.card_pos.mp (hcard_diff ▸ Finset.card_pos.mpr hST_ne)
    let f : ι → ℝ := fun l => inner ℝ (W l) x
    obtain ⟨i₀, hi₀_mem, hi₀_eq⟩ := Finset.exists_mem_eq_inf' hST_ne f
    obtain ⟨j₀, hj₀_mem, hj₀_eq⟩ := Finset.exists_mem_eq_sup' hTS_ne f
    have hji_lt : f j₀ < f i₀ :=
      hx i₀ (Finset.mem_sdiff.mp hi₀_mem).1 j₀ (Finset.mem_sdiff.mp hj₀_mem).2
    have hT_le : ∑ j ∈ T \ S, f j ≤ ((T \ S).card : ℝ) * f j₀ := by
      have h := Finset.sum_le_sum fun j hj => hj₀_eq ▸ Finset.le_sup' f hj
      simpa using h
    have hS_ge : ((S \ T).card : ℝ) * f i₀ ≤ ∑ i ∈ S \ T, f i := by
      have h := Finset.sum_le_sum fun i hi => hi₀_eq ▸ Finset.inf'_le f hi
      simpa using h
    have hmul : ((S \ T).card : ℝ) * f j₀ < ((S \ T).card : ℝ) * f i₀ :=
      mul_lt_mul_of_pos_left hji_lt (Nat.cast_pos.mpr (Finset.card_pos.mpr hST_ne))
    have hsum_S : ∑ i ∈ S, f i = (∑ i ∈ S \ T, f i) + ∑ l ∈ S ∩ T, f l := by
      rw [← Finset.sum_union (Finset.disjoint_sdiff_inter S T), Finset.sdiff_union_inter]
    have hsum_T : ∑ j ∈ T, f j = (∑ j ∈ T \ S, f j) + ∑ l ∈ S ∩ T, f l := by
      rw [Finset.inter_comm S T, ← Finset.sum_union (Finset.disjoint_sdiff_inter T S),
        Finset.sdiff_union_inter]
    rw [← hcard_diff] at hT_le
    change ∑ j ∈ T, f j < ∑ i ∈ S, f i; linarith
  · intro hmax i hi j hj
    let T : Finset ι := insert j (S.erase i)
    have hj_not : j ∉ S.erase i := fun h => hj (Finset.mem_of_mem_erase h)
    have hlt := hmax T
      (by dsimp [T]; rw [Finset.card_insert_of_notMem hj_not, Finset.card_erase_add_one hi])
      (fun hEq => hj (hEq ▸ Finset.mem_insert_self j (S.erase i)))
    have hsum_T : ∑ l ∈ T, inner ℝ (W l) x = inner ℝ (W j) x + ∑ l ∈ S.erase i, inner ℝ (W l) x :=
      Finset.sum_insert hj_not
    have hsum_S : ∑ l ∈ S, inner ℝ (W l) x = inner ℝ (W i) x + ∑ l ∈ S.erase i, inner ℝ (W l) x :=
      (Finset.add_sum_erase S (fun l => inner ℝ (W l) x) hi).symm
    linarith

/-- Every strict Top-`k` routing region is convex. -/
theorem topKCone_convex (W : ι → V) (S : Finset ι) : Convex ℝ (TopKCone W S) := by
  intro x hx y hy a b ha hb hab i hi j hj
  rw [inner_add_right, real_inner_smul_right, real_inner_smul_right]
  have hxij := hx i hi j hj; have hyij := hy i hi j hj
  rcases eq_or_lt_of_le ha with rfl | ha_pos
  · rw [show b = 1 by linarith]; linarith
  · linarith [mul_pos ha_pos hxij, mul_nonneg hb hyij.le]

/-- Positive scaling invariance: `TopKCone W S` is a cone under `ℝ_{>0}`. -/
theorem topKCone_pos_smul_iff (W : ι → V) (S : Finset ι) {α : ℝ} (hα : 0 < α) (x : V) :
    α • x ∈ TopKCone W S ↔ x ∈ TopKCone W S := by
  simp only [TopKCone, Set.mem_setOf_eq, real_inner_smul_right]
  exact ⟨fun h i hi j hj => (mul_pos_iff_of_pos_left hα).mp (h i hi j hj),
    fun h i hi j hj => mul_pos hα (h i hi j hj)⟩

/-- Pairwise disjointness of strict Top-`k` cones across distinct subsets of the same cardinality. -/
theorem topKCone_disjoint [DecidableEq ι] (W : ι → V) {S S' : Finset ι}
    (hcard : S.card = S'.card) (hne : S ≠ S') :
    Disjoint (TopKCone W S) (TopKCone W S') :=
  Set.disjoint_left.mpr fun x hx hx' => by
    have h1 := (mem_topKCone_iff_hypersimplex_normal W S x).mp hx S' hcard.symm hne.symm
    have h2 := (mem_topKCone_iff_hypersimplex_normal W S' x).mp hx' S hcard hne
    linarith

/-- Uniqueness of the strict Top-`k` active subset at any point `x`. -/
theorem topKCone_subset_unique [DecidableEq ι] (W : ι → V) {S S' : Finset ι} {x : V}
    (hx : x ∈ TopKCone W S) (hx' : x ∈ TopKCone W S') (hcard : S.card = S'.card) :
    S = S' :=
  by_contra fun hne => Set.disjoint_left.mp (topKCone_disjoint W hcard hne) hx hx'

/-- Every strict Top-`k` cone over a finite expert set is open in `V`. -/
theorem topKCone_isOpen [Fintype ι] [DecidableEq ι] (W : ι → V) (S : Finset ι) :
    IsOpen (TopKCone W S) := by
  have hEq : TopKCone W S = ⋂ p ∈ (S ×ˢ Sᶜ : Finset (ι × ι)), {x : V | 0 < inner ℝ (W p.1 - W p.2) x} := by
    ext x
    simp only [TopKCone, Set.mem_setOf_eq, Set.mem_iInter, Finset.mem_product, Finset.mem_compl,
      Prod.forall]
    exact ⟨fun h i j ⟨hi, hj⟩ => h i hi j hj, fun h i hi j hj => h i j ⟨hi, hj⟩⟩
  rw [hEq]
  exact (Finset.finite_toSet (S ×ˢ Sᶜ)).isOpen_biInter fun _ _ =>
    isOpen_lt continuous_const (continuous_const.inner continuous_id)

end TopKCone

section WallDistanceBall

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
variable {ι : Type*}

/-- Cross-boundary expert pairs `(i, j)` with `i ∈ S` and `j ∉ S`, indexing the walls of `TopKCone`. -/
def wallPairs [Fintype ι] [DecidableEq ι] (S : Finset ι) : Finset (ι × ι) :=
  S ×ˢ Sᶜ

theorem mem_wallPairs_iff [Fintype ι] [DecidableEq ι] (S : Finset ι) (p : ι × ι) :
    p ∈ wallPairs S ↔ p.1 ∈ S ∧ p.2 ∉ S := by
  simp [wallPairs]

theorem wallPairs_nonempty_iff [Fintype ι] [DecidableEq ι] (S : Finset ι) :
    (wallPairs S).Nonempty ↔ S.Nonempty ∧ Sᶜ.Nonempty :=
  ⟨fun ⟨⟨i, j⟩, hij⟩ => by
      rw [mem_wallPairs_iff] at hij; exact ⟨⟨i, hij.1⟩, ⟨j, Finset.mem_compl.mpr hij.2⟩⟩,
   fun ⟨⟨i, hi⟩, ⟨j, hj⟩⟩ => ⟨(i, j), (mem_wallPairs_iff S (i, j)).mpr ⟨hi, Finset.mem_compl.mp hj⟩⟩⟩

/-- Nontrivial routing cardinality (`0 < |S| < |ι|`) guarantees at least one cross-boundary wall. -/
theorem wallPairs_nonempty_of_card [Fintype ι] [DecidableEq ι] {S : Finset ι}
    (hpos : 0 < S.card) (hlt : S.card < Fintype.card ι) :
    (wallPairs S).Nonempty :=
  (wallPairs_nonempty_iff S).mpr ⟨Finset.card_pos.mp hpos,
    Finset.card_pos.mp (by rw [Finset.card_compl]; omega)⟩

/-- Signed Euclidean distance from `x` to the wall hyperplane `⟨W_{p.1} - W_{p.2}, ·⟩ = 0`. -/
noncomputable def wallDist (W : ι → V) (x : V) (p : ι × ι) : ℝ :=
  inner ℝ (W p.1 - W p.2) x / ‖W p.1 - W p.2‖

/-- Exact Euclidean margin radius `r*(x, S) = min_{i ∈ S, j ∉ S} ⟨W_i - W_j, x⟩ / ‖W_i - W_j‖`. -/
noncomputable def topKRadius [Fintype ι] [DecidableEq ι] (W : ι → V) (S : Finset ι)
    (hwall : (wallPairs S).Nonempty) (x : V) : ℝ :=
  (wallPairs S).inf' hwall (wallDist W x)

/-- Membership in `TopKCone W S` automatically forces every cross-boundary wall normal `W i - W j`
to be nonzero (no separate `W i ≠ W j` hypothesis is needed). -/
theorem wallNormal_ne_zero_of_mem_topKCone {W : ι → V} {S : Finset ι} {x : V}
    (hx : x ∈ TopKCone W S) {i j : ι} (hi : i ∈ S) (hj : j ∉ S) :
    W i - W j ≠ 0 := fun hzero => by
  have hpos := hx i hi j hj; rw [hzero, inner_zero_left] at hpos; exact lt_irrefl 0 hpos

theorem wallNormal_norm_pos_of_mem_topKCone {W : ι → V} {S : Finset ι} {x : V}
    (hx : x ∈ TopKCone W S) {i j : ι} (hi : i ∈ S) (hj : j ∉ S) :
    0 < ‖W i - W j‖ :=
  norm_pos_iff.mpr (wallNormal_ne_zero_of_mem_topKCone hx hi hj)

theorem wallDist_pos_of_mem_topKCone {W : ι → V} {S : Finset ι} {x : V}
    (hx : x ∈ TopKCone W S) {i j : ι} (hi : i ∈ S) (hj : j ∉ S) :
    0 < wallDist W x (i, j) :=
  div_pos (hx i hi j hj) (wallNormal_norm_pos_of_mem_topKCone hx hi hj)

/-- Every interior point `x ∈ TopKCone W S` has strictly positive Euclidean wall-distance radius. -/
theorem topKRadius_pos [Fintype ι] [DecidableEq ι] {W : ι → V} {S : Finset ι}
    (hwall : (wallPairs S).Nonempty) {x : V} (hx : x ∈ TopKCone W S) :
    0 < topKRadius W S hwall x := by
  rw [topKRadius, Finset.lt_inf'_iff]
  intro p hp; rw [mem_wallPairs_iff] at hp
  exact wallDist_pos_of_mem_topKCone hx hp.1 hp.2

/-- Positive homogeneity of the wall-distance radius in the input `x`. -/
theorem topKRadius_pos_smul [Fintype ι] [DecidableEq ι] (W : ι → V) (S : Finset ι)
    (hwall : (wallPairs S).Nonempty) {α : ℝ} (hα : 0 < α) (x : V) :
    topKRadius W S hwall (α • x) = α * topKRadius W S hwall x := by
  have hwd : ∀ p : ι × ι, wallDist W (α • x) p = α * wallDist W x p := fun p => by
    simp only [wallDist, real_inner_smul_right, mul_div_assoc]
  apply le_antisymm
  · obtain ⟨p, hp, hpeq⟩ := Finset.exists_mem_eq_inf' hwall (wallDist W x)
    calc topKRadius W S hwall (α • x)
        ≤ wallDist W (α • x) p := Finset.inf'_le _ hp
      _ = α * topKRadius W S hwall x := by rw [hwd p, ← hpeq]; rfl
  · simp only [topKRadius]; rw [Finset.le_inf'_iff]
    intro p hp; rw [hwd p]
    exact mul_le_mul_of_nonneg_left (Finset.inf'_le (wallDist W x) hp) hα.le

/-- **Sufficiency (Cauchy–Schwarz):** Every perturbation `δ` with `‖δ‖ < r*(x, S)` preserves strict
Top-`k` routing to `S`. -/
theorem mem_topKCone_of_norm_lt_topKRadius [Fintype ι] [DecidableEq ι] {W : ι → V} {S : Finset ι}
    (hwall : (wallPairs S).Nonempty) {x δ : V} (hx : x ∈ TopKCone W S)
    (hδ : ‖δ‖ < topKRadius W S hwall x) :
    x + δ ∈ TopKCone W S := by
  intro i hi j hj
  have hp : (i, j) ∈ wallPairs S := (mem_wallPairs_iff S (i, j)).mpr ⟨hi, hj⟩
  have hnorm : 0 < ‖W i - W j‖ := wallNormal_norm_pos_of_mem_topKCone hx hi hj
  have hlt_wall : ‖δ‖ < inner ℝ (W i - W j) x / ‖W i - W j‖ :=
    lt_of_lt_of_le hδ (Finset.inf'_le (wallDist W x) hp)
  have hmul := (lt_div_iff₀ hnorm).mp hlt_wall
  have hneg : -inner ℝ (W i - W j) δ ≤ ‖W i - W j‖ * ‖δ‖ :=
    le_trans (neg_le_abs _) (abs_real_inner_le_norm (W i - W j) δ)
  rw [inner_add_right]; linarith

/-- Explicit adversarial perturbation stepping distance `r` directly opposite the wall normal
`W_{p.1} - W_{p.2}`. -/
noncomputable def boundaryStep (W : ι → V) (p : ι × ι) (r : ℝ) : V :=
  -(r / ‖W p.1 - W p.2‖) • (W p.1 - W p.2)

theorem norm_boundaryStep {W : ι → V} {p : ι × ι} {r : ℝ} (hr : 0 ≤ r) (hn : W p.1 - W p.2 ≠ 0) :
    ‖boundaryStep W p r‖ = r := by
  have hnpos : 0 < ‖W p.1 - W p.2‖ := norm_pos_iff.mpr hn
  rw [boundaryStep, norm_smul, Real.norm_eq_abs, abs_neg,
    abs_of_nonneg (div_nonneg hr hnpos.le), div_mul_cancel₀ r hnpos.ne']

theorem inner_boundaryStep {W : ι → V} {p : ι × ι} {r : ℝ} (hn : W p.1 - W p.2 ≠ 0) :
    inner ℝ (W p.1 - W p.2) (boundaryStep W p r) = -r * ‖W p.1 - W p.2‖ := by
  have hnpos : 0 < ‖W p.1 - W p.2‖ := norm_pos_iff.mpr hn
  rw [boundaryStep, real_inner_smul_right, real_inner_self_eq_norm_sq]
  field_simp [hnpos.ne']

/-- **Exact Tightness / Adversarial Boundary Witness:** There exists an attaining wall pair
`p* = (i*, j*) ∈ S × Sᶜ` such that `δ* = boundaryStep W p* (r*(x, S))` has exact Euclidean norm
`r*(x, S)`, collapses the `(i*, j*)` margin identically to `0`, and exits `TopKCone W S`. -/
theorem exists_adversarial_boundary_witness [Fintype ι] [DecidableEq ι] {W : ι → V} {S : Finset ι}
    (hwall : (wallPairs S).Nonempty) {x : V} (hx : x ∈ TopKCone W S) :
    ∃ p ∈ wallPairs S,
      ‖boundaryStep W p (topKRadius W S hwall x)‖ = topKRadius W S hwall x ∧
      inner ℝ (W p.1 - W p.2) (x + boundaryStep W p (topKRadius W S hwall x)) = 0 ∧
      x + boundaryStep W p (topKRadius W S hwall x) ∉ TopKCone W S := by
  obtain ⟨p, hp, hpeq⟩ := Finset.exists_mem_eq_inf' hwall (wallDist W x)
  have hp' := (mem_wallPairs_iff S p).mp hp
  have hn := wallNormal_ne_zero_of_mem_topKCone hx hp'.1 hp'.2
  have hnpos : 0 < ‖W p.1 - W p.2‖ := norm_pos_iff.mpr hn
  have hzero : inner ℝ (W p.1 - W p.2) (x + boundaryStep W p (topKRadius W S hwall x)) = 0 := by
    rw [inner_add_right, inner_boundaryStep hn,
      show topKRadius W S hwall x = inner ℝ (W p.1 - W p.2) x / ‖W p.1 - W p.2‖ from hpeq]
    field_simp [hnpos.ne']; ring
  exact ⟨p, hp, norm_boundaryStep (topKRadius_pos hwall hx).le hn, hzero,
    fun hmem => by linarith [hmem p.1 hp'.1 p.2 hp'.2]⟩

/-- **Strict Flip Beyond the Wall-Distance Radius:** For every `r > r*(x, S)`, stepping distance `r`
along the attaining wall normal produces a strict routing inversion `⟨W_{i*} - W_{j*}, x + δ⟩ < 0`. -/
theorem exists_strict_flip_of_gt_topKRadius [Fintype ι] [DecidableEq ι] {W : ι → V} {S : Finset ι}
    (hwall : (wallPairs S).Nonempty) {x : V} (hx : x ∈ TopKCone W S) {r : ℝ}
    (hr : topKRadius W S hwall x < r) :
    ∃ p ∈ wallPairs S,
      ‖boundaryStep W p r‖ = r ∧
      inner ℝ (W p.1 - W p.2) (x + boundaryStep W p r) < 0 ∧
      x + boundaryStep W p r ∉ TopKCone W S := by
  obtain ⟨p, hp, hpeq⟩ := Finset.exists_mem_eq_inf' hwall (wallDist W x)
  have hp' := (mem_wallPairs_iff S p).mp hp
  have hn := wallNormal_ne_zero_of_mem_topKCone hx hp'.1 hp'.2
  have hnpos : 0 < ‖W p.1 - W p.2‖ := norm_pos_iff.mpr hn
  have hneg : inner ℝ (W p.1 - W p.2) (x + boundaryStep W p r) < 0 := by
    rw [inner_add_right, inner_boundaryStep hn]
    have hmul := (div_lt_iff₀ hnpos).mp (hpeq ▸ hr : wallDist W x p < r)
    linarith
  exact ⟨p, hp, norm_boundaryStep (lt_trans (topKRadius_pos hwall hx) hr).le hn, hneg,
    fun hmem => by linarith [hmem p.1 hp'.1 p.2 hp'.2]⟩

/-- **Zero-Slack Euclidean Wall-Distance `iff` Ball (`topk_ball_iff`):** Every open perturbation
`‖δ‖ < r` stays inside `TopKCone W S` if and only if `r ≤ r*(x, S)`. -/
theorem topk_ball_iff [Fintype ι] [DecidableEq ι] {W : ι → V} {S : Finset ι}
    (hwall : (wallPairs S).Nonempty) {x : V} (hx : x ∈ TopKCone W S) (r : ℝ) :
    (∀ δ : V, ‖δ‖ < r → x + δ ∈ TopKCone W S) ↔ r ≤ topKRadius W S hwall x :=
  ⟨fun hall => by_contra fun hnot => by
      obtain ⟨p, _, hnorm, _, hout⟩ := exists_adversarial_boundary_witness hwall hx
      exact hout (hall (boundaryStep W p (topKRadius W S hwall x)) (hnorm.symm ▸ not_le.mp hnot)),
   fun hr δ hδ => mem_topKCone_of_norm_lt_topKRadius hwall hx (lt_of_lt_of_le hδ hr)⟩

/-- Metric open-ball phrasing of `topk_ball_iff`. -/
theorem topk_metric_ball_iff [Fintype ι] [DecidableEq ι] {W : ι → V} {S : Finset ι}
    (hwall : (wallPairs S).Nonempty) {x : V} (hx : x ∈ TopKCone W S) (r : ℝ) :
    Metric.ball x r ⊆ TopKCone W S ↔ r ≤ topKRadius W S hwall x := by
  rw [← topk_ball_iff hwall hx r]
  exact ⟨fun hsub δ hδ => hsub (by simpa [Metric.mem_ball, dist_eq_norm] using hδ),
    fun hall y hy => by
      rw [Metric.mem_ball, dist_eq_norm] at hy
      simpa [add_sub_cancel] using hall (y - x) hy⟩

/-- Closed-ball counterpart: every perturbation `‖δ‖ ≤ r` stays in `TopKCone W S` if and only if
`r < r*(x, S)`. -/
theorem topk_closed_ball_iff [Fintype ι] [DecidableEq ι] {W : ι → V} {S : Finset ι}
    (hwall : (wallPairs S).Nonempty) {x : V} (hx : x ∈ TopKCone W S) (r : ℝ) :
    (∀ δ : V, ‖δ‖ ≤ r → x + δ ∈ TopKCone W S) ↔ r < topKRadius W S hwall x :=
  ⟨fun hall => by_contra fun hnot => by
      obtain ⟨p, _, hnorm, _, hout⟩ := exists_adversarial_boundary_witness hwall hx
      exact hout (hall (boundaryStep W p (topKRadius W S hwall x)) (hnorm.symm ▸ not_lt.mp hnot)),
   fun hr δ hδ => mem_topKCone_of_norm_lt_topKRadius hwall hx (lt_of_le_of_lt hδ hr)⟩

/-- Metric closed-ball phrasing of `topk_closed_ball_iff`. -/
theorem topk_metric_closedBall_iff [Fintype ι] [DecidableEq ι] {W : ι → V} {S : Finset ι}
    (hwall : (wallPairs S).Nonempty) {x : V} (hx : x ∈ TopKCone W S) (r : ℝ) :
    Metric.closedBall x r ⊆ TopKCone W S ↔ r < topKRadius W S hwall x := by
  rw [← topk_closed_ball_iff hwall hx r]
  exact ⟨fun hsub δ hδ => hsub (by simpa [Metric.mem_closedBall, dist_eq_norm] using hδ),
    fun hall y hy => by
      rw [Metric.mem_closedBall, dist_eq_norm] at hy
      simpa [add_sub_cancel] using hall (y - x) hy⟩

end WallDistanceBall

end AtlasWhitebox.Superposition.TopKRouterPolytope
