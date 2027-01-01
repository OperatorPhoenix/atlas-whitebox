import Mathlib

/-!
# Kruskal's permutation lemma, slice ranks and Khatri-Rao injectivity

Stage 1 of the Kruskal uniqueness development `AtlasWhitebox.SwiGLU.KruskalUniqueness`
(stage 2 is `MainTheorem`, stage 3 is `Corollaries`).

## Setting

`K` is a field, `VA`, `VB`, `VC` and `V` are `K`-vector spaces and `R : ℕ` is a number of terms.

* `KRankGE K a k`: every subfamily of `a : Fin R → V` with at most `k` members is linearly
  independent, i.e. the Kruskal rank of `a` is at least `k`.
* `CPEq K a a' b b' c c'`: the two `R`-term sums `∑ r, a r ⊗ b r ⊗ c r` and
  `∑ r, a' r ⊗ b' r ⊗ c' r` agree on every triple of linear functionals `(φ, ψ, χ)`. No tensor
  product type is used.
* `sliceMap K a b y : Module.Dual K VB →ₗ[K] VA`, `ψ ↦ ∑ r, (y r * ψ (b r)) • a r`, is the
  matrix `A diag(y) Bᵀ` written as a linear map. For `y = χ ∘ c` it is the slice of the 3-tensor
  in the direction `χ`.

## Results

* `sliceMap_apply`: the formula for `sliceMap`.
* `KRankGE.mono`, `KRankGE.ne_zero`, `KRankGE.of_linearIndependent`, `krankGE_one_iff` (no zero
  member) and `krankGE_two_iff` (no zero member and no member a multiple of another): elementary
  facts on Kruskal-rank bounds.
* `sliceMap_eq_of_cpEq`: under `CPEq K a a' b b' c c'`, the slices
  `sliceMap K a b (χ ∘ c)` and `sliceMap K a' b' (χ ∘ c')` are equal for every functional `χ`.
* `finrank_range_sliceMap_le`: `finrank (range (sliceMap K a b y)) ≤ #{r | y r ≠ 0}`.
* `min_add_min_le_finrank_range_sliceMap`: if `w = #{r | y r ≠ 0}`, `KRankGE K a kA` and
  `KRankGE K b kB`, then `min w kA + min w kB ≤ w + finrank (range (sliceMap K a b y))`, a
  Sylvester-type lower bound.
* `finrank_range_sliceMap_lt_min_witness`: the bound `min w (kA + kB - w)` proposed in the survey
  draft is not a lower bound (`a` the standard basis of `ℚ⁴`, `b r = (1, r) ∈ ℚ²`,
  `y = (1, 1, 1, 0)`); it is not used.
* `cp_coeff_eq_zero_of_krank_of_support` and `cp_coeff_eq_zero_of_krank` (Khatri-Rao
  injectivity): if `1 ≤ kA`, `1 ≤ kB`, `z` vanishes outside a set `s` with `#s + 1 ≤ kA + kB`
  (for instance `s = univ` when `R + 1 ≤ kA + kB`), and `∑ r, z r * φ (a r) * ψ (b r) = 0` for
  all functionals `φ`, `ψ`, then `z = 0`. `cp_coeff_eq_zero_of_krank_bound_sharp`: with
  `R = kA + kB` (`R = 2`, `kA = kB = 1`) the conclusion can fail.
* `span_range_le_of_permCond`: the hypothesis of the permutation lemma implies
  `span (range c) ≤ span (range c')`.
* `card_filter_mem_span_le_of_permCond`: the counting step of Kruskal's argument. Under the same
  hypothesis, every subspace `P = span (c' '' s)` with `finrank P < finrank (span (range c'))`
  contains at least as many members of `c` as members of `c'`.
* `permutation_lemma_of_ne_zero`: let `c` have no zero member. If every functional `χ` with
  `#{r | χ (c' r) ≠ 0} + finrank (span (range c')) ≤ R + 1` satisfies
  `#{r | χ (c r) ≠ 0} ≤ #{r | χ (c' r) ≠ 0}`, then there are a permutation `σ` of `Fin R` and
  nonzero scalars `μ` with `c' r = μ r • c (σ r)` for every `r`.
* `permutation_lemma` (Kruskal's permutation lemma): the same conclusion under `KRankGE K c 2`,
  the form used in the literature and in stage 2.
* `permutation_lemma_zero_member_witness`: for `c = (0, 1)` and `c' = (1, 1)` in `K` the counting
  hypothesis holds and the conclusion fails, so the no-zero-member assumption cannot be dropped.

## Proof of the permutation lemma

Applying the hypothesis to a functional that vanishes on `span (range c')` gives
`span (range c) ≤ span (range c')`. Let `ρ' = finrank (span (range c'))`. For subspaces
`P = span (c' '' s)` with `finrank P < ρ'`, the inequality `#{r | c' r ∈ P} ≤ #{r | c r ∈ P}` is
proved by downward induction on `finrank P`.

* Base case `finrank P + 1 = ρ'`: take `c' j ∉ P` and a functional `χ` vanishing on `P` with
  `χ (c' j) ≠ 0`. Its kernel meets `span (range c')` exactly in `P`; since every `c r` lies in
  `span (range c')`, the zero sets of `χ ∘ c'` and `χ ∘ c` are the members inside `P`, and the
  hypothesis applies because `P` is spanned by at least `ρ' - 1` members of `c'`.
* Inductive step: the subspaces `P ⊔ K ∙ c' j` with `c' j ∉ P` are at least two in number, each of
  dimension `finrank P + 1`, and a vector outside `P` lies in at most one of them. Double counting
  over these `m ≥ 2` subspaces gives `(m - 1) #{r | c' r ∈ P} ≤ (m - 1) #{r | c r ∈ P}`.

At `P = ⊥` this shows that `c'` has no zero member. If `ρ' ≥ 2`, the inequality holds on every
line `K ∙ c' r`; summing over the distinct such lines gives `R` on the left and at most `R` on the
right, so it is an equality on every line and every member of `c` lies on one of them. If
`ρ' = 1`, all members of `c` and `c'` lie on the line `span (range c')`. In both cases the maps
`r ↦ K ∙ c' r` and `t ↦ K ∙ c t` have fibres of equal size, and bijections between the fibres
glue to `σ` (`Equiv.ofFiberEquiv`).

No avoidance argument and no assumption on the size of the field is used. The planned statement
carried `[Infinite K]`; `permutation_lemma` is proved here for every field, and under the weaker
assumption of `permutation_lemma_of_ne_zero`.

## Literature

* J. B. Kruskal, Three-way arrays: rank and uniqueness of trilinear decompositions, with
  application to arithmetic complexity and statistics, Linear Algebra Appl. 18 (1977) 95-138.
* N. D. Sidiropoulos and R. Bro, On the uniqueness of multilinear decomposition of N-way arrays,
  J. Chemometrics 14 (2000) 229-239 (Kruskal rank of Khatri-Rao products).
* T. Jiang and N. D. Sidiropoulos, Kruskal's permutation lemma and the identification of
  CANDECOMP/PARAFAC and bilinear models with constant modulus constraints, IEEE Trans. Signal
  Process. 52 (2004) 2625-2636.
* A. Stegeman and N. D. Sidiropoulos, On Kruskal's uniqueness condition for the
  Candecomp/Parafac decomposition, Linear Algebra Appl. 420 (2007) 540-552.

The proofs here were reconstructed for this formalization; the literature was not re-read, and the
papers are cited for the statements they are known for, not for the particular arguments above.

## Limits

* This module contains no uniqueness theorem for 3-tensors. Kruskal's theorem is assembled from
  these lemmas in stage 2.
* Everything is exact linear algebra over a field: no noise, no recovery algorithm, no stability
  bound.
* `KRankGE K a k` is a lower bound; the Kruskal rank itself is not defined here.
* The counting lemma and the permutation lemmas assume `FiniteDimensional K V`.
* The uniqueness of `σ` under `KRankGE K c 2` is not stated here.
* `cp_coeff_eq_zero_of_krank_bound_sharp` shows sharpness of `R + 1 ≤ kA + kB` only at `R = 2`.
-/

set_option autoImplicit false

namespace AtlasWhitebox.SwiGLU.KruskalUniqueness

open Module Finset

/-- Kruskal rank at least `k`: every subfamily of `a` with at most `k` members is linearly
independent. -/
def KRankGE (K : Type*) [Field K] {V : Type*} [AddCommGroup V] [Module K V] {R : ℕ}
    (a : Fin R → V) (k : ℕ) : Prop :=
  ∀ s : Finset (Fin R), s.card ≤ k → LinearIndepOn K a (s : Set (Fin R))

/-- Two `R`-term CP decompositions give the same 3-tensor: the sums
`∑ r, φ (a r) * ψ (b r) * χ (c r)` and `∑ r, φ (a' r) * ψ (b' r) * χ (c' r)` agree for every
triple of linear functionals `(φ, ψ, χ)`. -/
def CPEq (K : Type*) [Field K] {VA VB VC : Type*} [AddCommGroup VA] [Module K VA]
    [AddCommGroup VB] [Module K VB] [AddCommGroup VC] [Module K VC] {R : ℕ}
    (a a' : Fin R → VA) (b b' : Fin R → VB) (c c' : Fin R → VC) : Prop :=
  ∀ (φ : Module.Dual K VA) (ψ : Module.Dual K VB) (χ : Module.Dual K VC),
    ∑ r, φ (a r) * ψ (b r) * χ (c r) = ∑ r, φ (a' r) * ψ (b' r) * χ (c' r)

/-- The slice map `ψ ↦ ∑ r, (y r * ψ (b r)) • a r`, i.e. the matrix `A diag(y) Bᵀ` as a linear map
from `Module.Dual K VB` to `VA`. -/
def sliceMap (K : Type*) [Field K] {VA VB : Type*} [AddCommGroup VA] [Module K VA]
    [AddCommGroup VB] [Module K VB] {R : ℕ} (a : Fin R → VA) (b : Fin R → VB) (y : Fin R → K) :
    Module.Dual K VB →ₗ[K] VA :=
  ∑ r, y r • LinearMap.smulRight (Module.Dual.eval K VB (b r)) (a r)

/-- `sliceMap K a b y ψ = ∑ r, (y r * ψ (b r)) • a r`. -/
theorem sliceMap_apply (K : Type*) [Field K] {VA VB : Type*} [AddCommGroup VA] [Module K VA]
    [AddCommGroup VB] [Module K VB] {R : ℕ} (a : Fin R → VA) (b : Fin R → VB) (y : Fin R → K)
    (ψ : Module.Dual K VB) :
    sliceMap K a b y ψ = ∑ r, (y r * ψ (b r)) • a r := by
  simp [sliceMap, LinearMap.sum_apply, mul_smul]

/-- A Kruskal-rank bound `k` implies every smaller bound. -/
theorem KRankGE.mono {K : Type*} [Field K] {V : Type*} [AddCommGroup V] [Module K V] {R : ℕ}
    {a : Fin R → V} {k k' : ℕ} (h : KRankGE K a k) (hk : k' ≤ k) : KRankGE K a k' :=
  fun s hs => h s (hs.trans hk)

/-- A family with Kruskal rank at least `k ≥ 1` has no zero member. -/
theorem KRankGE.ne_zero {K : Type*} [Field K] {V : Type*} [AddCommGroup V] [Module K V] {R : ℕ}
    {a : Fin R → V} {k : ℕ} (h : KRankGE K a k) (hk : 1 ≤ k) (r : Fin R) : a r ≠ 0 :=
  (h {r} (by simpa using hk)).ne_zero (by simp)

/-- A linearly independent family has Kruskal rank at least `k` for every `k`. -/
theorem KRankGE.of_linearIndependent {K : Type*} [Field K] {V : Type*} [AddCommGroup V]
    [Module K V] {R : ℕ} {a : Fin R → V} (h : LinearIndependent K a) (k : ℕ) : KRankGE K a k :=
  fun _ _ => h.linearIndepOn _

/-- Kruskal rank at least 1 means that no member is zero. -/
theorem krankGE_one_iff {K : Type*} [Field K] {V : Type*} [AddCommGroup V] [Module K V] {R : ℕ}
    {a : Fin R → V} : KRankGE K a 1 ↔ ∀ r, a r ≠ 0 := by
  refine ⟨fun h => h.ne_zero le_rfl, fun h s hs => ?_⟩
  rcases Nat.le_one_iff_eq_zero_or_eq_one.mp hs with h0 | h1
  · rw [Finset.card_eq_zero.mp h0, Finset.coe_empty]
    exact linearIndepOn_empty K a
  · obtain ⟨r, rfl⟩ := Finset.card_eq_one.mp h1
    rw [Finset.coe_singleton]
    exact LinearIndepOn.singleton (h r)

/-- Kruskal rank at least 2 means that no member is zero and no member is a scalar multiple of
another member. -/
theorem krankGE_two_iff {K : Type*} [Field K] {V : Type*} [AddCommGroup V] [Module K V] {R : ℕ}
    {a : Fin R → V} :
    KRankGE K a 2 ↔ (∀ r, a r ≠ 0) ∧ ∀ r t, r ≠ t → ∀ α : K, α • a r ≠ a t := by
  constructor
  · intro h
    refine ⟨h.ne_zero (by norm_num), fun r t hrt => ?_⟩
    have h2 := h {r, t} Finset.card_le_two
    rw [Finset.coe_insert, Finset.coe_singleton] at h2
    exact (linearIndepOn_pair_iff a hrt (h.ne_zero (by norm_num) r)).mp h2
  · rintro ⟨h0, h2⟩ s hs
    rcases Nat.lt_or_ge s.card 2 with hlt | hge
    · have h1 : KRankGE K a 1 := krankGE_one_iff.mpr h0
      exact h1 s (by omega)
    · obtain ⟨r, t, hrt, rfl⟩ := Finset.card_eq_two.mp (show s.card = 2 by omega)
      rw [Finset.coe_insert, Finset.coe_singleton]
      exact (linearIndepOn_pair_iff a hrt (h0 r)).mpr (h2 r t hrt)

/-- Slices of equal decompositions agree: if `CPEq K a a' b b' c c'`, then for every functional
`χ` on `VC`, `sliceMap K a b (χ ∘ c) = sliceMap K a' b' (χ ∘ c')`. -/
theorem sliceMap_eq_of_cpEq (K : Type*) [Field K] {VA VB VC : Type*} [AddCommGroup VA]
    [Module K VA] [AddCommGroup VB] [Module K VB] [AddCommGroup VC] [Module K VC] {R : ℕ}
    {a a' : Fin R → VA} {b b' : Fin R → VB} {c c' : Fin R → VC} (hT : CPEq K a a' b b' c c')
    (χ : Module.Dual K VC) :
    sliceMap K a b (fun r => χ (c r)) = sliceMap K a' b' (fun r => χ (c' r)) := by
  ext ψ
  rw [← sub_eq_zero, ← Module.forall_dual_apply_eq_zero_iff K]
  intro φ
  rw [map_sub, sub_eq_zero, sliceMap_apply, sliceMap_apply, map_sum, map_sum]
  simp only [map_smul, smul_eq_mul]
  calc ∑ r, χ (c r) * ψ (b r) * φ (a r) = ∑ r, φ (a r) * ψ (b r) * χ (c r) :=
        Finset.sum_congr rfl fun r _ => by ring
    _ = ∑ r, φ (a' r) * ψ (b' r) * χ (c' r) := hT φ ψ χ
    _ = ∑ r, χ (c' r) * ψ (b' r) * φ (a' r) := Finset.sum_congr rfl fun r _ => by ring

/-- Upper bound on slice ranks: the range of `sliceMap K a b y` has dimension at most the number
of indices `r` with `y r ≠ 0`. -/
theorem finrank_range_sliceMap_le (K : Type*) [Field K] [DecidableEq K] {VA VB : Type*}
    [AddCommGroup VA] [Module K VA] [AddCommGroup VB] [Module K VB] {R : ℕ}
    (a : Fin R → VA) (b : Fin R → VB) (y : Fin R → K) :
    finrank K (LinearMap.range (sliceMap K a b y)) ≤ (univ.filter fun r => y r ≠ 0).card := by
  classical
  set U := univ.filter fun r => y r ≠ 0 with hU
  have hle : LinearMap.range (sliceMap K a b y) ≤
      Submodule.span K ((U.image a : Finset VA) : Set VA) := by
    rintro _ ⟨ψ, rfl⟩
    rw [sliceMap_apply]
    refine Submodule.sum_mem _ fun r _ => ?_
    by_cases hr : y r = 0
    · simp [hr]
    · exact Submodule.smul_mem _ _ (Submodule.subset_span
        (Finset.mem_coe.mpr (Finset.mem_image_of_mem a (by simp [U, hr]))))
  calc finrank K (LinearMap.range (sliceMap K a b y))
      ≤ finrank K (Submodule.span K ((U.image a : Finset VA) : Set VA)) :=
        Submodule.finrank_mono hle
    _ ≤ (U.image a).card := finrank_span_finset_le_card _
    _ ≤ U.card := card_image_le

/-- Sylvester-type lower bound on slice ranks: with `w = #{r | y r ≠ 0}`, if `a` has Kruskal rank
at least `kA` and `b` has Kruskal rank at least `kB`, then
`min w kA + min w kB ≤ w + finrank (range (sliceMap K a b y))`. -/
theorem min_add_min_le_finrank_range_sliceMap (K : Type*) [Field K] [DecidableEq K]
    {VA VB : Type*} [AddCommGroup VA] [Module K VA] [FiniteDimensional K VA] [AddCommGroup VB]
    [Module K VB] [FiniteDimensional K VB] {R : ℕ} {a : Fin R → VA} {b : Fin R → VB} {kA kB : ℕ}
    (hA : KRankGE K a kA) (hB : KRankGE K b kB) (y : Fin R → K) :
    min (univ.filter fun r => y r ≠ 0).card kA + min (univ.filter fun r => y r ≠ 0).card kB ≤
      (univ.filter fun r => y r ≠ 0).card + finrank K (LinearMap.range (sliceMap K a b y)) := by
  classical
  set U := univ.filter fun r => y r ≠ 0 with hU
  set S := sliceMap K a b y with hS
  obtain ⟨UB, hUB, hUBcard⟩ := Finset.exists_subset_card_eq (min_le_left U.card kB)
  obtain ⟨UA, hUA, hUAcard⟩ := Finset.exists_subset_card_eq (min_le_left U.card kA)
  have hbind : LinearIndepOn K b (UB : Set (Fin R)) := hB UB (hUBcard ▸ min_le_right _ _)
  have haind : LinearIndepOn K a (UA : Set (Fin R)) := hA UA (hUAcard ▸ min_le_right _ _)
  set Q : Submodule K VA := Submodule.span K ((((U \ UB).image a : Finset VA)) : Set VA) with hQ
  -- Every `a s` with `s ∈ U` lies in `range S ⊔ Q`: for `s ∈ UB` use a functional `ψ` that
  -- vanishes on the other members of `b` indexed by `UB`.
  have hkey : Submodule.span K ((U.image a : Finset VA) : Set VA) ≤ LinearMap.range S ⊔ Q := by
    rw [Submodule.span_le]
    intro v hv
    simp only [Finset.coe_image, Set.mem_image, Finset.mem_coe] at hv
    obtain ⟨s, hsU, rfl⟩ := hv
    by_cases hsB : s ∈ UB
    · have hins : (UB : Set (Fin R)) =
          insert s ((UB.erase s : Finset (Fin R)) : Set (Fin R)) := by
        rw [← Finset.coe_insert, Finset.insert_erase hsB]
      have hnot : b s ∉ Submodule.span K (b '' ((UB.erase s : Finset (Fin R)) : Set (Fin R))) := by
        have h := hbind
        rw [hins, linearIndepOn_insert (by simp)] at h
        exact h.2
      obtain ⟨ψ, hψs, hψ0⟩ := Submodule.exists_dual_map_eq_bot_of_notMem hnot inferInstance
      have hψ : ∀ t ∈ UB, t ≠ s → ψ (b t) = 0 := by
        intro t ht hts
        have hmem : ψ (b t) ∈ (Submodule.span K (b '' ((UB.erase s : Finset (Fin R)) :
            Set (Fin R)))).map ψ :=
          Submodule.mem_map_of_mem (Submodule.subset_span ⟨t, by simp [ht, hts], rfl⟩)
        rw [hψ0] at hmem
        exact (Submodule.mem_bot K).mp hmem
      have hys : y s ≠ 0 := by simpa [U] using hsU
      have hrest : S ψ - (y s * ψ (b s)) • a s ∈ Q := by
        rw [hS, sliceMap_apply, ← Finset.add_sum_erase _ _ (Finset.mem_univ s),
          add_sub_cancel_left]
        refine Submodule.sum_mem _ fun t ht => ?_
        have hts : t ≠ s := Finset.ne_of_mem_erase ht
        by_cases hyt : y t = 0
        · simp [hyt]
        by_cases htB : t ∈ UB
        · simp [hψ t htB hts]
        · exact Submodule.smul_mem _ _ (Submodule.subset_span
            (Finset.mem_coe.mpr (Finset.mem_image_of_mem a (by simp [U, hyt, htB]))))
      have hne : y s * ψ (b s) ≠ 0 := mul_ne_zero hys hψs
      have hmem : (y s * ψ (b s)) • a s ∈ LinearMap.range S ⊔ Q := by
        have h1 : S ψ ∈ LinearMap.range S ⊔ Q := Submodule.mem_sup_left ⟨ψ, rfl⟩
        have h2 : S ψ - (y s * ψ (b s)) • a s ∈ LinearMap.range S ⊔ Q :=
          Submodule.mem_sup_right hrest
        have h3 := Submodule.sub_mem _ h1 h2
        rwa [sub_sub_cancel] at h3
      have h4 := Submodule.smul_mem _ (y s * ψ (b s))⁻¹ hmem
      rwa [smul_smul, inv_mul_cancel₀ hne, one_smul] at h4
    · exact Submodule.mem_sup_right (Submodule.subset_span
        (Finset.mem_coe.mpr (Finset.mem_image_of_mem a (by simp [hsU, hsB]))))
  have h1 : finrank K (Submodule.span K (a '' (UA : Set (Fin R)))) = UA.card := by
    have h := finrank_span_eq_card (R := K) haind
    rw [← Set.image_eq_range] at h
    rw [h]
    simp
  have h2 : Submodule.span K (a '' (UA : Set (Fin R))) ≤
      Submodule.span K ((U.image a : Finset VA) : Set VA) := by
    apply Submodule.span_mono
    rw [Finset.coe_image]
    exact Set.image_mono (Finset.coe_subset.mpr hUA)
  have h3 : finrank K Q ≤ (U \ UB).card :=
    (finrank_span_finset_le_card _).trans card_image_le
  have h4 := Submodule.finrank_add_le_finrank_add_finrank (LinearMap.range S) Q
  have h5 := Submodule.finrank_mono hkey
  have h6 := Submodule.finrank_mono h2
  have h7 : (U \ UB).card = U.card - UB.card := Finset.card_sdiff_of_subset hUB
  have h8 : UB.card ≤ U.card := Finset.card_le_card hUB
  omega

/-- The bound `min w (kA + kB - w) ≤ finrank (range (sliceMap K a b y))` (with
`w = #{r | y r ≠ 0}`) is false in general, while `min_add_min_le_finrank_range_sliceMap` holds:
for `a` the standard basis of `ℚ⁴` (Kruskal rank at least 4), `b r = (1, r) ∈ ℚ²` (Kruskal rank
at least 2) and `y = (1, 1, 1, 0)`, the slice has rank less than `min 3 (4 + 2 - 3) = 3`. -/
theorem finrank_range_sliceMap_lt_min_witness :
    ∃ (a : Fin 4 → Fin 4 → ℚ) (b : Fin 4 → Fin 2 → ℚ) (y : Fin 4 → ℚ),
      KRankGE ℚ a 4 ∧ KRankGE ℚ b 2 ∧
      finrank ℚ (LinearMap.range (sliceMap ℚ a b y)) <
        min (univ.filter fun r => y r ≠ 0).card (4 + 2 - (univ.filter fun r => y r ≠ 0).card) := by
  refine ⟨Pi.basisFun ℚ (Fin 4), fun r => ![1, ((r : ℕ) : ℚ)], ![1, 1, 1, 0],
    KRankGE.of_linearIndependent (Pi.basisFun ℚ (Fin 4)).linearIndependent 4, ?_, ?_⟩
  · rw [krankGE_two_iff]
    refine ⟨fun r h => ?_, fun r t hrt α h => ?_⟩
    · have h0 := congrFun h 0
      simp at h0
    · have h0 := congrFun h 0
      have h1 := congrFun h 1
      simp only [Pi.smul_apply, Matrix.cons_val_zero, Matrix.cons_val_one, smul_eq_mul,
        mul_one] at h0 h1
      rw [h0, one_mul] at h1
      exact hrt (Fin.ext (by exact_mod_cast h1))
  · have hcard : (univ.filter fun r => (![1, 1, 1, 0] : Fin 4 → ℚ) r ≠ 0).card = 3 := by
      simp [Finset.card_filter, Fin.sum_univ_four]
    have hle : finrank ℚ (LinearMap.range (sliceMap ℚ (Pi.basisFun ℚ (Fin 4))
        (fun r : Fin 4 => ![(1 : ℚ), ((r : ℕ) : ℚ)]) ![1, 1, 1, 0])) ≤ 2 := by
      refine (LinearMap.finrank_range_le _).trans ?_
      rw [Subspace.dual_finrank_eq, Module.finrank_fin_fun]
    rw [hcard]
    omega

/-- Khatri-Rao injectivity, support form: let `a` have Kruskal rank at least `kA ≥ 1` and `b`
Kruskal rank at least `kB ≥ 1`. If `z` vanishes outside a set `s` with `#s + 1 ≤ kA + kB` and
`∑ r, z r * φ (a r) * ψ (b r) = 0` for all functionals `φ`, `ψ`, then `z = 0`. -/
theorem cp_coeff_eq_zero_of_krank_of_support (K : Type*) [Field K] {VA VB : Type*}
    [AddCommGroup VA] [Module K VA] [FiniteDimensional K VA] [AddCommGroup VB] [Module K VB]
    [FiniteDimensional K VB] {R : ℕ} {a : Fin R → VA} {b : Fin R → VB} {kA kB : ℕ}
    (hA : KRankGE K a kA) (hB : KRankGE K b kB) (hA1 : 1 ≤ kA) (hB1 : 1 ≤ kB)
    (z : Fin R → K) (s : Finset (Fin R)) (hzs : ∀ r ∉ s, z r = 0) (hs : s.card + 1 ≤ kA + kB)
    (hz : ∀ (φ : Module.Dual K VA) (ψ : Module.Dual K VB), ∑ r, z r * φ (a r) * ψ (b r) = 0) :
    z = 0 := by
  classical
  have hS : sliceMap K a b z = 0 := by
    ext ψ
    rw [LinearMap.zero_apply, ← Module.forall_dual_apply_eq_zero_iff K]
    intro φ
    rw [sliceMap_apply, map_sum]
    simp only [map_smul, smul_eq_mul]
    rw [← hz φ ψ]
    exact Finset.sum_congr rfl fun r _ => by ring
  have hge := min_add_min_le_finrank_range_sliceMap K hA hB z
  rw [hS, LinearMap.range_zero, finrank_bot] at hge
  have hsub : (univ.filter fun r => z r ≠ 0) ⊆ s := by
    intro r hr
    by_contra hrs
    simp [hzs r hrs] at hr
  have hcard := Finset.card_le_card hsub
  have hw : (univ.filter fun r => z r ≠ 0).card = 0 := by omega
  rw [Finset.card_eq_zero, Finset.filter_eq_empty_iff] at hw
  funext r
  simpa using hw (Finset.mem_univ r)

/-- Khatri-Rao injectivity (Sidiropoulos-Bro 2000): if `a` has Kruskal rank at least `kA ≥ 1`,
`b` has Kruskal rank at least `kB ≥ 1`, `R + 1 ≤ kA + kB`, and
`∑ r, z r * φ (a r) * ψ (b r) = 0` for all functionals `φ`, `ψ`, then `z = 0`; that is, the
bilinear forms `(φ, ψ) ↦ φ (a r) * ψ (b r)` are linearly independent. -/
theorem cp_coeff_eq_zero_of_krank (K : Type*) [Field K] {VA VB : Type*} [AddCommGroup VA]
    [Module K VA] [FiniteDimensional K VA] [AddCommGroup VB] [Module K VB]
    [FiniteDimensional K VB] {R : ℕ} {a : Fin R → VA} {b : Fin R → VB} {kA kB : ℕ}
    (hA : KRankGE K a kA) (hB : KRankGE K b kB) (hA1 : 1 ≤ kA) (hB1 : 1 ≤ kB)
    (hk : R + 1 ≤ kA + kB) (z : Fin R → K)
    (hz : ∀ (φ : Module.Dual K VA) (ψ : Module.Dual K VB), ∑ r, z r * φ (a r) * ψ (b r) = 0) :
    z = 0 :=
  cp_coeff_eq_zero_of_krank_of_support K hA hB hA1 hB1 z univ
    (fun r hr => absurd (Finset.mem_univ r) hr) (by simpa using hk) hz

/-- The condition `R + 1 ≤ kA + kB` in `cp_coeff_eq_zero_of_krank` cannot be weakened to
`R ≤ kA + kB`: for `R = 2`, `a = b = (1, 1)` in `K` (Kruskal rank at least 1 each) and
`z = (1, -1)`, the sum `∑ r, z r * φ (a r) * ψ (b r)` vanishes for all functionals while
`z ≠ 0`. -/
theorem cp_coeff_eq_zero_of_krank_bound_sharp (K : Type*) [Field K] :
    ∃ a b z : Fin 2 → K, KRankGE K a 1 ∧ KRankGE K b 1 ∧
      (∀ (φ ψ : Module.Dual K K), ∑ r, z r * φ (a r) * ψ (b r) = 0) ∧ z ≠ 0 := by
  refine ⟨fun _ => 1, fun _ => 1, ![1, -1], krankGE_one_iff.mpr fun _ => one_ne_zero,
    krankGE_one_iff.mpr fun _ => one_ne_zero, fun φ ψ => ?_, fun h => ?_⟩
  · simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
    ring
  · have h0 := congrFun h 0
    simp at h0

section PermutationLemma

variable {K : Type*} [Field K] {V : Type*} [AddCommGroup V] [Module K V] {R : ℕ}

/-- First consequence of the permutation-lemma hypothesis: applied to functionals vanishing on
`span (range c')`, it gives `span (range c) ≤ span (range c')`. -/
theorem span_range_le_of_permCond [DecidableEq K] (c c' : Fin R → V)
    (hcond : ∀ χ : Module.Dual K V, (univ.filter fun r => χ (c' r) ≠ 0).card +
        finrank K (Submodule.span K (Set.range c')) ≤ R + 1 →
      (univ.filter fun r => χ (c r) ≠ 0).card ≤ (univ.filter fun r => χ (c' r) ≠ 0).card) :
    Submodule.span K (Set.range c) ≤ Submodule.span K (Set.range c') := by
  rw [Submodule.span_le]
  rintro _ ⟨r, rfl⟩
  by_contra hr
  obtain ⟨χ, hχr, hχ0⟩ := Submodule.exists_dual_map_eq_bot_of_notMem hr inferInstance
  have hχ : ∀ t, χ (c' t) = 0 := fun t => by
    have hmem : χ (c' t) ∈ (Submodule.span K (Set.range c')).map χ :=
      Submodule.mem_map_of_mem (Submodule.subset_span ⟨t, rfl⟩)
    rw [hχ0] at hmem
    exact (Submodule.mem_bot K).mp hmem
  have h0 : (univ.filter fun t => χ (c' t) ≠ 0) = ∅ := by
    ext t
    simp [hχ t]
  have hρ : finrank K (Submodule.span K (Set.range c')) ≤ R := by
    have := finrank_range_le_card (R := K) c'
    simp only [Fintype.card_fin] at this
    exact this
  have h1 := hcond χ (by rw [h0, Finset.card_empty]; omega)
  rw [h0, Finset.card_empty, Nat.le_zero, Finset.card_eq_zero] at h1
  have h2 : r ∈ (univ.filter fun t => χ (c t) ≠ 0) := by simp [hχr]
  rw [h1] at h2
  exact Finset.notMem_empty r h2

open Classical in
/-- Base case of the counting induction: a hyperplane of `span (range c')` spanned by members of
`c'`. -/
private theorem permCount_base [DecidableEq K] [FiniteDimensional K V] (c c' : Fin R → V)
    (hcond : ∀ χ : Module.Dual K V, (univ.filter fun r => χ (c' r) ≠ 0).card +
        finrank K (Submodule.span K (Set.range c')) ≤ R + 1 →
      (univ.filter fun r => χ (c r) ≠ 0).card ≤ (univ.filter fun r => χ (c' r) ≠ 0).card)
    (hspan : Submodule.span K (Set.range c) ≤ Submodule.span K (Set.range c'))
    (s : Finset (Fin R))
    (hdim : finrank K (Submodule.span K (c' '' (s : Set (Fin R)))) + 1 =
      finrank K (Submodule.span K (Set.range c'))) :
    (univ.filter fun r => c' r ∈ Submodule.span K (c' '' (s : Set (Fin R)))).card ≤
      (univ.filter fun r => c r ∈ Submodule.span K (c' '' (s : Set (Fin R)))).card := by
  set P := Submodule.span K (c' '' (s : Set (Fin R))) with hP
  set W' := Submodule.span K (Set.range c') with hW'
  have hc'W : ∀ r, c' r ∈ W' := fun r => Submodule.subset_span ⟨r, rfl⟩
  have hcW : ∀ r, c r ∈ W' := fun r => hspan (Submodule.subset_span ⟨r, rfl⟩)
  have hPW : P ≤ W' := Submodule.span_mono (Set.image_subset_range _ _)
  obtain ⟨j, hj⟩ : ∃ j, c' j ∉ P := by
    by_contra h
    push Not at h
    have h1 : W' ≤ P := Submodule.span_le.mpr (by rintro _ ⟨j, rfl⟩; exact h j)
    have h2 := Submodule.finrank_mono h1
    omega
  obtain ⟨χ, hχj, hχ0⟩ := Submodule.exists_dual_map_eq_bot_of_notMem hj inferInstance
  have hχP : ∀ v ∈ P, χ v = 0 := fun v hv => by
    have hmem : χ v ∈ P.map χ := Submodule.mem_map_of_mem hv
    rw [hχ0] at hmem
    exact (Submodule.mem_bot K).mp hmem
  have hW'eq : P ⊔ Submodule.span K {c' j} = W' := by
    apply Submodule.eq_of_le_of_finrank_eq
    · exact sup_le hPW ((Submodule.span_singleton_le_iff_mem _ _).mpr (hc'W j))
    · rw [Submodule.finrank_sup_span_singleton hj]
      omega
  have hiff : ∀ v ∈ W', χ v = 0 ↔ v ∈ P := by
    intro v hv
    refine ⟨fun h0 => ?_, hχP v⟩
    rw [← hW'eq, Submodule.mem_sup] at hv
    obtain ⟨p, hp, w, hw, rfl⟩ := hv
    obtain ⟨t, rfl⟩ := Submodule.mem_span_singleton.mp hw
    rw [map_add, hχP p hp, zero_add, map_smul, smul_eq_mul] at h0
    have ht : t = 0 := (mul_eq_zero.mp h0).resolve_right hχj
    simp [ht, hp]
  have e1 : (univ.filter fun r => χ (c' r) ≠ 0) = univ.filter fun r => c' r ∉ P :=
    Finset.filter_congr fun r _ => by rw [Ne, hiff _ (hc'W r)]
  have e2 : (univ.filter fun r => χ (c r) ≠ 0) = univ.filter fun r => c r ∉ P :=
    Finset.filter_congr fun r _ => by rw [Ne, hiff _ (hcW r)]
  have hs1 : finrank K P ≤ s.card := by
    have h := finrank_span_finset_le_card (R := K) (s.image c')
    rw [Finset.coe_image] at h
    exact h.trans card_image_le
  have hs2 : s ⊆ univ.filter fun r => c' r ∈ P := fun r hr => by
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    exact Submodule.subset_span ⟨r, hr, rfl⟩
  have hs3 := Finset.card_le_card hs2
  have hsplit' := Finset.card_filter_add_card_filter_not (s := univ) (fun r => c' r ∈ P)
  have hsplit := Finset.card_filter_add_card_filter_not (s := univ) (fun r => c r ∈ P)
  rw [Finset.card_univ, Fintype.card_fin] at hsplit hsplit'
  have h := hcond χ (by rw [e1]; omega)
  rw [e1, e2] at h
  omega

open Classical in
/-- Inductive step of the counting induction (double counting; the hypothesis on functionals is
not used here). -/
private theorem permCount_step [FiniteDimensional K V] (c c' : Fin R → V) (k : ℕ)
    (IH : ∀ s : Finset (Fin R),
        finrank K (Submodule.span K (c' '' (s : Set (Fin R)))) + 1 + k =
          finrank K (Submodule.span K (Set.range c')) →
        (univ.filter fun r => c' r ∈ Submodule.span K (c' '' (s : Set (Fin R)))).card ≤
          (univ.filter fun r => c r ∈ Submodule.span K (c' '' (s : Set (Fin R)))).card)
    (s : Finset (Fin R))
    (hdim : finrank K (Submodule.span K (c' '' (s : Set (Fin R)))) + 1 + (k + 1) =
        finrank K (Submodule.span K (Set.range c'))) :
    (univ.filter fun r => c' r ∈ Submodule.span K (c' '' (s : Set (Fin R)))).card ≤
      (univ.filter fun r => c r ∈ Submodule.span K (c' '' (s : Set (Fin R)))).card := by
  set P := Submodule.span K (c' '' (s : Set (Fin R))) with hP
  set W' := Submodule.span K (Set.range c') with hW'
  set T := univ.filter fun r => c' r ∉ P with hT
  -- The subspaces `P ⊔ K ∙ c' r` for the members `c' r` outside `P`.
  set 𝒲 : Finset (Submodule K V) := T.image fun r => P ⊔ Submodule.span K {c' r} with h𝒲
  have hspanned : ∀ r, P ⊔ Submodule.span K {c' r} =
      Submodule.span K (c' '' ((insert r s : Finset (Fin R)) : Set (Fin R))) := by
    intro r
    rw [Finset.coe_insert, Set.image_insert_eq, Submodule.span_insert, sup_comm]
  have hdimW : ∀ r ∈ T, finrank K (P ⊔ Submodule.span K {c' r} : Submodule K V) =
      finrank K P + 1 := by
    intro r hr
    exact Submodule.finrank_sup_span_singleton (Finset.mem_filter.mp hr).2
  have hPle : ∀ W ∈ 𝒲, P ≤ W := by
    intro W hW
    obtain ⟨r, _, rfl⟩ := Finset.mem_image.mp hW
    exact le_sup_left
  have huniq : ∀ W ∈ 𝒲, ∀ v ∈ W, v ∉ P → W = P ⊔ Submodule.span K {v} := by
    intro W hW v hvW hvP
    obtain ⟨r, hr, rfl⟩ := Finset.mem_image.mp hW
    symm
    apply Submodule.eq_of_le_of_finrank_eq
    · exact sup_le le_sup_left ((Submodule.span_singleton_le_iff_mem _ _).mpr hvW)
    · rw [Submodule.finrank_sup_span_singleton hvP, hdimW r hr]
  have hcover : ∀ r, c' r ∉ P → P ⊔ Submodule.span K {c' r} ∈ 𝒲 := by
    intro r hr
    exact Finset.mem_image_of_mem _ (Finset.mem_filter.mpr ⟨Finset.mem_univ r, hr⟩)
  have hself : ∀ v : V, v ∈ P ⊔ Submodule.span K {v} := fun v =>
    Submodule.mem_sup_right (Submodule.mem_span_singleton_self v)
  have hIH : ∀ W ∈ 𝒲,
      (univ.filter fun r => c' r ∈ W).card ≤ (univ.filter fun r => c r ∈ W).card := by
    intro W hW
    obtain ⟨r, hr, rfl⟩ := Finset.mem_image.mp hW
    rw [hspanned r]
    apply IH
    rw [← hspanned r, hdimW r hr]
    omega
  have hm : 2 ≤ 𝒲.card := by
    by_contra hlt
    obtain ⟨j, hj⟩ : ∃ j, c' j ∉ P := by
      by_contra h
      push Not at h
      have h1 : W' ≤ P := Submodule.span_le.mpr (by rintro _ ⟨j, rfl⟩; exact h j)
      have h2 := Submodule.finrank_mono h1
      omega
    have hall : ∀ r, c' r ∈ P ⊔ Submodule.span K {c' j} := by
      intro r
      by_cases hr : c' r ∈ P
      · exact Submodule.mem_sup_left hr
      · have h1 := hcover r hr
        have h2 := hcover j hj
        have h3 : P ⊔ Submodule.span K {c' r} = P ⊔ Submodule.span K {c' j} :=
          Finset.card_le_one.mp (by omega) _ h1 _ h2
        rw [← h3]
        exact hself _
    have h1 : W' ≤ P ⊔ Submodule.span K {c' j} :=
      Submodule.span_le.mpr (by rintro _ ⟨r, rfl⟩; exact hall r)
    have h3 := Submodule.finrank_mono h1
    have h4 := hdimW j (Finset.mem_filter.mpr ⟨Finset.mem_univ j, hj⟩)
    omega
  have hswap : ∀ u : Fin R → V, ∑ W ∈ 𝒲, (univ.filter fun r => u r ∈ W).card =
      ∑ r, (𝒲.filter fun W => u r ∈ W).card := by
    intro u
    simp only [Finset.card_filter]
    exact Finset.sum_comm
  have hupper : ∀ r, (𝒲.filter fun W => c r ∈ W).card ≤ if c r ∈ P then 𝒲.card else 1 := by
    intro r
    split_ifs with hr
    · exact Finset.card_filter_le _ _
    · refine Finset.card_le_one.mpr fun W1 h1 W2 h2 => ?_
      rw [Finset.mem_filter] at h1 h2
      rw [huniq W1 h1.1 _ h1.2 hr, huniq W2 h2.1 _ h2.2 hr]
  have hlower : ∀ r, (if c' r ∈ P then 𝒲.card else 1) ≤ (𝒲.filter fun W => c' r ∈ W).card := by
    intro r
    split_ifs with hr
    · rw [Finset.filter_true_of_mem fun W hW => hPle W hW hr]
    · exact Finset.card_pos.mpr ⟨_, Finset.mem_filter.mpr ⟨hcover r hr, hself _⟩⟩
  have hsum : ∀ u : Fin R → V, ∑ r, (if u r ∈ P then 𝒲.card else 1) =
      𝒲.card * (univ.filter fun r => u r ∈ P).card + (univ.filter fun r => u r ∉ P).card := by
    intro u
    rw [Finset.sum_ite, Finset.sum_const, Finset.sum_const, smul_eq_mul, smul_eq_mul, mul_one,
      mul_comm]
  have hchain : 𝒲.card * (univ.filter fun r => c' r ∈ P).card +
        (univ.filter fun r => c' r ∉ P).card ≤
      𝒲.card * (univ.filter fun r => c r ∈ P).card + (univ.filter fun r => c r ∉ P).card := by
    rw [← hsum, ← hsum]
    calc ∑ r, (if c' r ∈ P then 𝒲.card else 1)
        ≤ ∑ r, (𝒲.filter fun W => c' r ∈ W).card := Finset.sum_le_sum fun r _ => hlower r
      _ = ∑ W ∈ 𝒲, (univ.filter fun r => c' r ∈ W).card := (hswap c').symm
      _ ≤ ∑ W ∈ 𝒲, (univ.filter fun r => c r ∈ W).card := Finset.sum_le_sum hIH
      _ = ∑ r, (𝒲.filter fun W => c r ∈ W).card := hswap c
      _ ≤ ∑ r, (if c r ∈ P then 𝒲.card else 1) := Finset.sum_le_sum fun r _ => hupper r
  have hs1 := Finset.card_filter_add_card_filter_not (s := univ) (fun r => c' r ∈ P)
  have hs2 := Finset.card_filter_add_card_filter_not (s := univ) (fun r => c r ∈ P)
  nlinarith

open Classical in
/-- The counting induction, indexed by `k`, where `k + 1` is the codimension of `P` in
`span (range c')`. -/
private theorem permCount_aux [DecidableEq K] [FiniteDimensional K V] (c c' : Fin R → V)
    (hcond : ∀ χ : Module.Dual K V, (univ.filter fun r => χ (c' r) ≠ 0).card +
        finrank K (Submodule.span K (Set.range c')) ≤ R + 1 →
      (univ.filter fun r => χ (c r) ≠ 0).card ≤ (univ.filter fun r => χ (c' r) ≠ 0).card)
    (hspan : Submodule.span K (Set.range c) ≤ Submodule.span K (Set.range c'))
    (k : ℕ) (s : Finset (Fin R))
    (hdim : finrank K (Submodule.span K (c' '' (s : Set (Fin R)))) + 1 + k =
      finrank K (Submodule.span K (Set.range c'))) :
    (univ.filter fun r => c' r ∈ Submodule.span K (c' '' (s : Set (Fin R)))).card ≤
      (univ.filter fun r => c r ∈ Submodule.span K (c' '' (s : Set (Fin R)))).card := by
  induction k generalizing s with
  | zero => exact permCount_base c c' hcond hspan s (by omega)
  | succ k ih => exact permCount_step c c' k ih s hdim

open Classical in
/-- The counting step of Kruskal's permutation lemma. Assume that every functional `χ` with
`#{r | χ (c' r) ≠ 0} + finrank (span (range c')) ≤ R + 1` satisfies
`#{r | χ (c r) ≠ 0} ≤ #{r | χ (c' r) ≠ 0}`. Then every subspace `P = span (c' '' s)` with
`finrank P < finrank (span (range c'))` satisfies `#{r | c' r ∈ P} ≤ #{r | c r ∈ P}`. -/
theorem card_filter_mem_span_le_of_permCond [DecidableEq K] [FiniteDimensional K V]
    (c c' : Fin R → V)
    (hcond : ∀ χ : Module.Dual K V, (univ.filter fun r => χ (c' r) ≠ 0).card +
        finrank K (Submodule.span K (Set.range c')) ≤ R + 1 →
      (univ.filter fun r => χ (c r) ≠ 0).card ≤ (univ.filter fun r => χ (c' r) ≠ 0).card)
    (s : Finset (Fin R))
    (hs : finrank K (Submodule.span K (c' '' (s : Set (Fin R)))) <
      finrank K (Submodule.span K (Set.range c'))) :
    (univ.filter fun r => c' r ∈ Submodule.span K (c' '' (s : Set (Fin R)))).card ≤
      (univ.filter fun r => c r ∈ Submodule.span K (c' '' (s : Set (Fin R)))).card :=
  permCount_aux c c' hcond (span_range_le_of_permCond c c' hcond)
    (finrank K (Submodule.span K (Set.range c')) -
      finrank K (Submodule.span K (c' '' (s : Set (Fin R)))) - 1) s (by omega)

end PermutationLemma

/-- Kruskal's permutation lemma for a family `c` without zero members (Kruskal rank at least 1),
over an arbitrary field. If every functional `χ` with
`#{r | χ (c' r) ≠ 0} + finrank (span (range c')) ≤ R + 1` satisfies
`#{r | χ (c r) ≠ 0} ≤ #{r | χ (c' r) ≠ 0}`, then there are a permutation `σ` of `Fin R` and
nonzero scalars `μ` with `c' r = μ r • c (σ r)` for every `r`. -/
theorem permutation_lemma_of_ne_zero (K : Type*) [Field K] [DecidableEq K] {V : Type*}
    [AddCommGroup V] [Module K V] [FiniteDimensional K V] {R : ℕ} (c c' : Fin R → V)
    (hc : ∀ r, c r ≠ 0)
    (hcond : ∀ χ : Module.Dual K V, (univ.filter fun r => χ (c' r) ≠ 0).card +
        finrank K (Submodule.span K (Set.range c')) ≤ R + 1 →
      (univ.filter fun r => χ (c r) ≠ 0).card ≤ (univ.filter fun r => χ (c' r) ≠ 0).card) :
    ∃ (σ : Equiv.Perm (Fin R)) (μ : Fin R → K), (∀ r, μ r ≠ 0) ∧ ∀ r, c' r = μ r • c (σ r) := by
  classical
  have hspan := span_range_le_of_permCond c c' hcond
  rcases Nat.eq_zero_or_pos R with hR | hR
  · subst hR
    exact ⟨1, fun _ => 1, fun r => r.elim0, fun r => r.elim0⟩
  set ρ := finrank K (Submodule.span K (Set.range c')) with hρ
  have hcW : ∀ t, c t ∈ Submodule.span K (Set.range c') := fun t =>
    hspan (Submodule.subset_span ⟨t, rfl⟩)
  have hc'W : ∀ t, c' t ∈ Submodule.span K (Set.range c') := fun t =>
    Submodule.subset_span ⟨t, rfl⟩
  have hρ1 : 1 ≤ ρ := by
    by_contra h
    have h0 : Submodule.span K (Set.range c') = ⊥ := Submodule.finrank_eq_zero.mp (by omega)
    have h1 := hcW ⟨0, hR⟩
    rw [h0, Submodule.mem_bot] at h1
    exact hc _ h1
  -- The counting step at `P = ⊥`: `c'` has no zero member.
  have hc'0 : ∀ r, c' r ≠ 0 := by
    have hbot : finrank K
        (Submodule.span K (c' '' ((∅ : Finset (Fin R)) : Set (Fin R)))) = 0 := by
      simp
    have h := card_filter_mem_span_le_of_permCond c c' hcond ∅ (by rw [hbot]; omega)
    have hz : (univ.filter fun t => c t ∈
        Submodule.span K (c' '' ((∅ : Finset (Fin R)) : Set (Fin R)))).card = 0 := by
      rw [Finset.card_eq_zero, Finset.filter_eq_empty_iff]
      intro t _
      simpa using hc t
    rw [hz, Nat.le_zero, Finset.card_eq_zero, Finset.filter_eq_empty_iff] at h
    intro r hr
    exact h (Finset.mem_univ r) (by simp [hr])
  -- A nonzero vector lies on the line of another nonzero vector iff the two lines coincide.
  have hlineiff : ∀ v w : V, v ≠ 0 → w ≠ 0 →
      (w ∈ Submodule.span K {v} ↔ Submodule.span K {w} = Submodule.span K {v}) := by
    intro v w hv hw
    constructor
    · intro h
      apply Submodule.eq_of_le_of_finrank_eq ((Submodule.span_singleton_le_iff_mem _ _).mpr h)
      rw [finrank_span_singleton hv, finrank_span_singleton hw]
    · intro h
      rw [← h]
      exact Submodule.mem_span_singleton_self w
  -- The fibres of `r ↦ K ∙ c' r` and `t ↦ K ∙ c t` over every subspace have equal sizes.
  have hfib : ∀ L : Submodule K V, (univ.filter fun r => Submodule.span K {c' r} = L).card =
      (univ.filter fun t => Submodule.span K {c t} = L).card := by
    rcases Nat.lt_or_ge ρ 2 with hρ2 | hρ2
    · -- `span (range c')` is a line, the line of each of its nonzero members.
      have hlin : ∀ v ∈ Submodule.span K (Set.range c'), v ≠ 0 →
          Submodule.span K {v} = Submodule.span K (Set.range c') := fun v hv hv0 =>
        Submodule.eq_of_le_of_finrank_eq ((Submodule.span_singleton_le_iff_mem _ _).mpr hv)
          (by rw [finrank_span_singleton hv0]; omega)
      intro L
      by_cases hL : Submodule.span K (Set.range c') = L
      · rw [Finset.filter_true_of_mem fun r _ => (hlin _ (hc'W r) (hc'0 r)).trans hL,
          Finset.filter_true_of_mem fun t _ => (hlin _ (hcW t) (hc t)).trans hL]
      · rw [Finset.filter_false_of_mem fun r _ h => hL ((hlin _ (hc'W r) (hc'0 r)).symm.trans h),
          Finset.filter_false_of_mem fun t _ h => hL ((hlin _ (hcW t) (hc t)).symm.trans h)]
    · -- The counting step on the lines `K ∙ c' r`, then a global count.
      have hline : ∀ r, (univ.filter fun t => c' t ∈ Submodule.span K {c' r}).card ≤
          (univ.filter fun t => c t ∈ Submodule.span K {c' r}).card := by
        intro r
        have h := card_filter_mem_span_le_of_permCond c c' hcond {r} (by
          rw [Finset.coe_singleton, Set.image_singleton, finrank_span_singleton (hc'0 r)]
          omega)
        rwa [Finset.coe_singleton, Set.image_singleton] at h
      set 𝓛 : Finset (Submodule K V) := univ.image fun r => Submodule.span K {c' r} with h𝓛
      have hle : ∀ L ∈ 𝓛, (univ.filter fun r => Submodule.span K {c' r} = L).card ≤
          (univ.filter fun t => Submodule.span K {c t} = L).card := by
        intro L hL
        obtain ⟨r, _, rfl⟩ := Finset.mem_image.mp hL
        have e1 : (univ.filter fun t => Submodule.span K {c' t} = Submodule.span K {c' r}) =
            univ.filter fun t => c' t ∈ Submodule.span K {c' r} :=
          Finset.filter_congr fun t _ => (hlineiff _ _ (hc'0 r) (hc'0 t)).symm
        have e2 : (univ.filter fun t => Submodule.span K {c t} = Submodule.span K {c' r}) =
            univ.filter fun t => c t ∈ Submodule.span K {c' r} :=
          Finset.filter_congr fun t _ => (hlineiff _ _ (hc'0 r) (hc t)).symm
        rw [e1, e2]
        exact hline r
      have hsum' : ∑ L ∈ 𝓛, (univ.filter fun r => Submodule.span K {c' r} = L).card = R := by
        rw [h𝓛, ← Finset.card_eq_sum_card_image, Finset.card_univ, Fintype.card_fin]
      have hsum : ∑ L ∈ 𝓛, (univ.filter fun t => Submodule.span K {c t} = L).card =
          (univ.filter fun t => Submodule.span K {c t} ∈ 𝓛).card :=
        Finset.sum_card_fiberwise_eq_card_filter _ _ _
      have hR' : (univ.filter fun t => Submodule.span K {c t} ∈ 𝓛).card ≤ R := by
        have h := Finset.card_filter_le (univ : Finset (Fin R))
          fun t => Submodule.span K {c t} ∈ 𝓛
        rwa [Finset.card_univ, Fintype.card_fin] at h
      have hmono := Finset.sum_le_sum hle
      have hsumeq : ∑ L ∈ 𝓛, (univ.filter fun r => Submodule.span K {c' r} = L).card =
          ∑ L ∈ 𝓛, (univ.filter fun t => Submodule.span K {c t} = L).card := by
        omega
      have heq := (Finset.sum_eq_sum_iff_of_le hle).mp hsumeq
      have hcov : ∀ t, Submodule.span K {c t} ∈ 𝓛 := by
        have h1 : (univ.filter fun t => Submodule.span K {c t} ∈ 𝓛) = univ :=
          Finset.eq_univ_of_card _ (by rw [Fintype.card_fin]; omega)
        intro t
        have ht := Finset.mem_univ t
        rw [← h1] at ht
        exact (Finset.mem_filter.mp ht).2
      intro L
      by_cases hL : L ∈ 𝓛
      · exact heq L hL
      · have hL1 : ∀ r, Submodule.span K {c' r} ≠ L := by
          intro r h
          apply hL
          rw [← h]
          exact Finset.mem_image_of_mem _ (Finset.mem_univ r)
        have hL2 : ∀ t, Submodule.span K {c t} ≠ L := by
          intro t h
          apply hL
          rw [← h]
          exact hcov t
        rw [Finset.filter_false_of_mem fun r _ => hL1 r,
          Finset.filter_false_of_mem fun t _ => hL2 t]
  -- Glue bijections between the fibres into a permutation.
  let e : ∀ L : Submodule K V,
      {r // Submodule.span K {c' r} = L} ≃ {t // Submodule.span K {c t} = L} := fun L =>
    Fintype.equivOfCardEq (by rw [Fintype.card_subtype, Fintype.card_subtype]; exact hfib L)
  have hσ : ∀ r, Submodule.span K {c (Equiv.ofFiberEquiv e r)} = Submodule.span K {c' r} :=
    fun r => Equiv.ofFiberEquiv_map e r
  have hμ : ∀ r, ∃ μ : K, μ ≠ 0 ∧ c' r = μ • c (Equiv.ofFiberEquiv e r) := by
    intro r
    have h1 : c (Equiv.ofFiberEquiv e r) ∈ Submodule.span K {c' r} := by
      rw [← hσ r]
      exact Submodule.mem_span_singleton_self _
    obtain ⟨α, hα⟩ := Submodule.mem_span_singleton.mp h1
    have hα0 : α ≠ 0 := by
      rintro rfl
      exact hc _ (by rw [← hα, zero_smul])
    exact ⟨α⁻¹, inv_ne_zero hα0, by rw [← hα, smul_smul, inv_mul_cancel₀ hα0, one_smul]⟩
  choose μ hμ0 hμe using hμ
  exact ⟨Equiv.ofFiberEquiv e, μ, hμ0, hμe⟩

/-- Kruskal's permutation lemma (Kruskal 1977), over an arbitrary field. Let `c` have Kruskal
rank at least 2. Assume that every functional `χ` with
`#{r | χ (c' r) ≠ 0} + finrank (span (range c')) ≤ R + 1` satisfies
`#{r | χ (c r) ≠ 0} ≤ #{r | χ (c' r) ≠ 0}`. Then there are a permutation `σ` of `Fin R` and
nonzero scalars `μ` with `c' r = μ r • c (σ r)` for every `r`. This is
`permutation_lemma_of_ne_zero` specialised to Kruskal rank at least 2. -/
theorem permutation_lemma (K : Type*) [Field K] [DecidableEq K] {V : Type*} [AddCommGroup V]
    [Module K V] [FiniteDimensional K V] {R : ℕ} (c c' : Fin R → V) (hc : KRankGE K c 2)
    (hcond : ∀ χ : Module.Dual K V, (univ.filter fun r => χ (c' r) ≠ 0).card +
        finrank K (Submodule.span K (Set.range c')) ≤ R + 1 →
      (univ.filter fun r => χ (c r) ≠ 0).card ≤ (univ.filter fun r => χ (c' r) ≠ 0).card) :
    ∃ (σ : Equiv.Perm (Fin R)) (μ : Fin R → K), (∀ r, μ r ≠ 0) ∧ ∀ r, c' r = μ r • c (σ r) :=
  permutation_lemma_of_ne_zero K c c' (hc.ne_zero (by norm_num)) hcond

/-- The no-zero-member assumption of `permutation_lemma_of_ne_zero` cannot be dropped: for
`c = (0, 1)` and `c' = (1, 1)` in `K`, every functional satisfies the counting hypothesis, and
`c'` is not of the form `μ • (c ∘ σ)` with `σ` a permutation and `μ` nonzero. -/
theorem permutation_lemma_zero_member_witness (K : Type*) [Field K] [DecidableEq K] :
    ∃ c c' : Fin 2 → K, (∀ χ : Module.Dual K K, (univ.filter fun r => χ (c' r) ≠ 0).card +
        finrank K (Submodule.span K (Set.range c')) ≤ 2 + 1 →
        (univ.filter fun r => χ (c r) ≠ 0).card ≤ (univ.filter fun r => χ (c' r) ≠ 0).card) ∧
      ¬ ∃ (σ : Equiv.Perm (Fin 2)) (μ : Fin 2 → K), (∀ r, μ r ≠ 0) ∧
        ∀ r, c' r = μ r • c (σ r) := by
  refine ⟨![0, 1], fun _ => 1, fun χ _ => ?_, ?_⟩
  · apply Finset.card_le_card
    intro r hr
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hr ⊢
    intro h1
    apply hr
    have h2 : (![0, 1] : Fin 2 → K) r = (![0, 1] : Fin 2 → K) r • (1 : K) := by
      rw [smul_eq_mul, mul_one]
    rw [h2, map_smul, h1, smul_zero]
  · rintro ⟨σ, μ, -, h⟩
    have h1 := h (σ.symm 0)
    simp at h1

end AtlasWhitebox.SwiGLU.KruskalUniqueness
