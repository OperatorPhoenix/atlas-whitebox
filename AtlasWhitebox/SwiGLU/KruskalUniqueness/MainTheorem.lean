import Mathlib
import AtlasWhitebox.SwiGLU.KruskalUniqueness.PermutationLemma

/-!
# Kruskal's uniqueness theorem for 3-way CP decompositions

Stage 2 of the Kruskal uniqueness development `AtlasWhitebox.SwiGLU.KruskalUniqueness`
(stage 1 is `PermutationLemma`, stage 3 is `Corollaries`).

## Setting

`K` is an arbitrary field and `VA`, `VB`, `VC` are finite-dimensional `K`-vector spaces. Families
`a a' : Fin R → VA`, `b b' : Fin R → VB`, `c c' : Fin R → VC` describe two `R`-term CP
decompositions `∑ r, a r ⊗ b r ⊗ c r` and `∑ r, a' r ⊗ b' r ⊗ c' r`; `CPEq K a a' b b' c c'`
(stage 1) says that they take the same value on every triple of linear functionals.
`KRankGE K a k` (stage 1) says that every subfamily of `a` with at most `k` members is linearly
independent.

Kruskal's condition, the hypothesis of the main results, is: `KRankGE K a kA`, `KRankGE K b kB`,
`KRankGE K c kC`, `kA ≤ R`, `kB ≤ R`, `kC ≤ R` and `2 * R + 2 ≤ kA + kB + kC`. It forces
`2 ≤ kA`, `2 ≤ kB`, `2 ≤ kC` and `2 ≤ R`.

## Results

* `CPEq.symm`, `CPEq.rotate`, `CPEq.swap`: `CPEq` is symmetric in the two decompositions and
  invariant under permutations of the three modes.
* `range_sliceMap_le`: the range of `sliceMap K a b y` lies in every subspace that contains the
  members `a r` with `y r ≠ 0`. `KRankGE.le_finrank_span`: `KRankGE K a k` with `k ≤ R` gives
  `k ≤ finrank (span (range a))`.
* `span_range_le_of_cpEq`: if `KRankGE K a kA`, `KRankGE K b kB`, `1 ≤ kA`, `1 ≤ kB` and
  `R + 1 ≤ kA + kB`, then `CPEq K a a' b b' c c'` gives `span (range c) ≤ span (range c')`.
* `permutation_condition_of_kruskal`: under Kruskal's condition the counting hypothesis of the
  stage-1 `permutation_lemma` holds for `(c, c')`.
* `kruskal_mode_perm`: under Kruskal's condition, `c' r = γ r • c (σ r)` for a permutation `σ`
  and nonzero scalars `γ`.
* `kruskal_same_perm`: under Kruskal's condition, if `a' r = α r • a (σA r)` and
  `c' r = γ r • c (σC r)` for all `r` (no assumption on the scalars), then `σA = σC`.
* `kruskal_uniqueness` (Kruskal 1977): under Kruskal's condition there are a permutation `σ` and
  scalars `α`, `β`, `γ` with `α r * β r * γ r = 1`, `a' r = α r • a (σ r)`,
  `b' r = β r • b (σ r)` and `c' r = γ r • c (σ r)` for every `r`.
* `perm_smul_unique_of_krankGE_two`, `essentially_equal_data_unique` and
  `kruskal_uniqueness_existsUnique`: the permutation and the scalars in `kruskal_uniqueness` are
  unique.
* `kruskal_le_of_decomposition` and `kruskal_isLeast_decomposition_length`: under Kruskal's
  condition every decomposition of the same tensor, tested on functionals, has at least `R`
  terms, so `R` is the least length of a decomposition.
* `tensor_eq_zero_of_forall_dualDistrib`, `sum_tmul_eq_sum_tmul_iff` and `cpEq_iff_sum_tmul_eq`:
  in finite dimension, `CPEq K a a' b b' c c'` is the equality
  `∑ r, (a r ⊗ₜ b r) ⊗ₜ c r = ∑ r, (a' r ⊗ₜ b' r) ⊗ₜ c' r` in `(VA ⊗[K] VB) ⊗[K] VC`.
  `kruskal_uniqueness_tmul` and `kruskal_isLeast_tensorRank` restate the main theorem and the
  length statement in that form: under Kruskal's condition the tensor
  `∑ r, (a r ⊗ₜ b r) ⊗ₜ c r` has tensor rank exactly `R`.
* `krankGE_single`, `kruskal_uniqueness_diagonal` and `diagonal_isLeast_tensorRank`: for every
  field and every `R ≥ 2` the diagonal tensor `∑ r, e r ⊗ e r ⊗ e r` (`e r = Pi.single r 1`)
  satisfies Kruskal's condition with `kA = kB = kC = R`; its `R`-term decompositions are
  essentially unique and its tensor rank is exactly `R`. This shows that the hypotheses are
  satisfiable for every `R ≥ 2`.

## Proof

`span_range_le_of_cpEq`: a functional `χ` vanishing on every `c' r` turns `CPEq` into
`∑ r, χ (c r) * φ (a r) * ψ (b r) = 0` for all `φ`, `ψ`, and Khatri-Rao injectivity
(`cp_coeff_eq_zero_of_krank`) gives `χ (c r) = 0` for every `r`.

`permutation_condition_of_kruskal`: for a functional `χ` let `w = #{r | χ (c r) ≠ 0}` and
`w' = #{r | χ (c' r) ≠ 0}`. The slices `sliceMap K a b (χ ∘ c)` and `sliceMap K a' b' (χ ∘ c')`
coincide (`sliceMap_eq_of_cpEq`). Their common rank `ρ` satisfies `ρ ≤ w'`
(`finrank_range_sliceMap_le`) and `min w kA + min w kB ≤ w + ρ`
(`min_add_min_le_finrank_range_sliceMap`). With `kC ≤ finrank (span (range c'))` and
`w' + finrank (span (range c')) ≤ R + 1`, the inequality `w ≤ w'` follows by a case analysis of
`w` against `kA` and `kB` (`omega`).

`kruskal_same_perm`: suppose `σA r₀ ≠ σC r₀` and put `s = σC r₀`, `s' = σA r₀`. Choose a set `S`
of `kC - 1` indices that contains `s'` but not `s`, and a functional `χ` vanishing on `c '' S`
with `χ (c s) ≠ 0`. The support `U` of `χ ∘ c` contains `s`, misses `s'`, and has at most
`R - kC + 1 ≤ min (kA - 1) kB` members. The slice `sliceMap K a b (χ ∘ c)` then has rank at least
`#U` and range inside `span (a '' U)`; the equal slice `sliceMap K a' b' (χ ∘ c')` has range
inside `span (a '' π U)` with `π = σA ∘ σC⁻¹`, a space of dimension at most `#U`. Hence the two
ranges coincide, `a s' = a (π s)` lies in `span (a '' U)`, and this contradicts the linear
independence of `a` on `insert s' U`, a set of at most `kA` indices.

`kruskal_uniqueness`: `kruskal_mode_perm` in the three cyclic mode orders gives permutations
`σA`, `σB`, `σC`; `kruskal_same_perm` for the orders `(a, b, c)` and `(b, a, c)` gives
`σA = σC` and `σB = σC`. For the scalars, `CPEq` becomes
`∑ t, (1 - (α β γ) (σ⁻¹ t)) * χ (c t) * φ (a t) * ψ (b t) = 0`, and Khatri-Rao injectivity with a
functional `χ` such that `χ (c (σ r)) ≠ 0` gives `α r * β r * γ r = 1`.

`kruskal_le_of_decomposition`: a shorter decomposition padded with zero terms is an `R`-term
decomposition with a zero member, which `kruskal_uniqueness` excludes.

No step uses a property of the field `K` (no avoidance lemma, no order, no algebraic closure).
The planned statements carried `[Infinite K]` on `kruskal_mode_perm` and `kruskal_uniqueness`;
it is not needed and is not assumed here.

## Literature

* J. B. Kruskal, Three-way arrays: rank and uniqueness of trilinear decompositions, with
  application to arithmetic complexity and statistics, Linear Algebra Appl. 18 (1977) 95-138.
* N. D. Sidiropoulos and R. Bro, On the uniqueness of multilinear decomposition of N-way arrays,
  J. Chemometrics 14 (2000) 229-239.
* T. Jiang and N. D. Sidiropoulos, Kruskal's permutation lemma and the identification of
  CANDECOMP/PARAFAC and bilinear models with constant modulus constraints, IEEE Trans. Signal
  Process. 52 (2004) 2625-2636.
* A. Stegeman and N. D. Sidiropoulos, On Kruskal's uniqueness condition for the
  Candecomp/Parafac decomposition, Linear Algebra Appl. 420 (2007) 540-552.
* J. A. Rhodes, A concise proof of Kruskal's theorem on tensor decomposition, Linear Algebra
  Appl. 432 (2010) 1818-1824.
* J. M. Landsberg, Tensors: Geometry and Applications, AMS (2012), section 12.5.

The arguments above were reconstructed for this formalization on top of the stage-1 lemmas; the
papers were not re-read and are cited for the statements they are known for.

## Limits

* Uniqueness only: no recovery algorithm, no noise, no stability bound.
* Kruskal's condition is sufficient, not necessary; nothing in this module shows sharpness.
* `KRankGE` is a lower bound on the Kruskal rank. The caps `kA, kB, kC ≤ R` are a normalisation:
  a family with `KRankGE K a k` for some `k ≥ R` also has `KRankGE K a R`.
* The condition forces `R ≥ 2`; for `R ≤ 1` the results are vacuous. Satisfiability for `R ≥ 2`
  is shown only by the diagonal tensor here; overcomplete examples are left to stage 3.
* Only 3-way decompositions are treated; the `N`-way extension of Sidiropoulos and Bro is not
  formalized here.
* All spaces are finite-dimensional. The tensor-product statements use the left-nested product
  `(VA ⊗[K] VB) ⊗[K] VC`.
-/

set_option autoImplicit false

namespace AtlasWhitebox.SwiGLU.KruskalUniqueness

open Module Finset

section Symmetry

variable {K : Type*} [Field K] {VA VB VC : Type*} [AddCommGroup VA] [Module K VA]
  [AddCommGroup VB] [Module K VB] [AddCommGroup VC] [Module K VC] {R : ℕ}
  {a a' : Fin R → VA} {b b' : Fin R → VB} {c c' : Fin R → VC}

/-- `CPEq` is symmetric in the two decompositions. -/
theorem CPEq.symm (h : CPEq K a a' b b' c c') : CPEq K a' a b' b c' c :=
  fun φ ψ χ => (h φ ψ χ).symm

/-- `CPEq` is invariant under the cyclic permutation of the three modes. -/
theorem CPEq.rotate (h : CPEq K a a' b b' c c') : CPEq K b b' c c' a a' := by
  intro ψ χ φ
  calc ∑ r, ψ (b r) * χ (c r) * φ (a r) = ∑ r, φ (a r) * ψ (b r) * χ (c r) :=
        Finset.sum_congr rfl fun r _ => by ring
    _ = ∑ r, φ (a' r) * ψ (b' r) * χ (c' r) := h φ ψ χ
    _ = ∑ r, ψ (b' r) * χ (c' r) * φ (a' r) := Finset.sum_congr rfl fun r _ => by ring

/-- `CPEq` is invariant under exchanging the first two modes. -/
theorem CPEq.swap (h : CPEq K a a' b b' c c') : CPEq K b b' a a' c c' := by
  intro ψ φ χ
  calc ∑ r, ψ (b r) * φ (a r) * χ (c r) = ∑ r, φ (a r) * ψ (b r) * χ (c r) :=
        Finset.sum_congr rfl fun r _ => by ring
    _ = ∑ r, φ (a' r) * ψ (b' r) * χ (c' r) := h φ ψ χ
    _ = ∑ r, ψ (b' r) * φ (a' r) * χ (c' r) := Finset.sum_congr rfl fun r _ => by ring

end Symmetry

/-- The range of `sliceMap K a b y` lies in every subspace that contains the members `a r` with
`y r ≠ 0`. -/
theorem range_sliceMap_le {K : Type*} [Field K] {VA VB : Type*} [AddCommGroup VA] [Module K VA]
    [AddCommGroup VB] [Module K VB] {R : ℕ} {a : Fin R → VA} {b : Fin R → VB} {y : Fin R → K}
    {M : Submodule K VA} (h : ∀ r, y r ≠ 0 → a r ∈ M) :
    LinearMap.range (sliceMap K a b y) ≤ M := by
  rintro _ ⟨ψ, rfl⟩
  rw [sliceMap_apply]
  refine Submodule.sum_mem _ fun r _ => ?_
  by_cases hr : y r = 0
  · simp [hr]
  · exact Submodule.smul_mem _ _ (h r hr)

/-- A family with Kruskal rank at least `k ≤ R` spans a subspace of dimension at least `k`. -/
theorem KRankGE.le_finrank_span {K : Type*} [Field K] {V : Type*} [AddCommGroup V] [Module K V]
    [FiniteDimensional K V] {R : ℕ} {a : Fin R → V} {k : ℕ} (h : KRankGE K a k) (hk : k ≤ R) :
    k ≤ finrank K (Submodule.span K (Set.range a)) := by
  obtain ⟨s, -, hs⟩ := Finset.exists_subset_card_eq (s := (univ : Finset (Fin R))) (n := k)
    (by rw [card_univ, Fintype.card_fin]; exact hk)
  have hind := h s hs.le
  have h1 : finrank K (Submodule.span K (a '' (s : Set (Fin R)))) = k := by
    have h2 := finrank_span_eq_card (R := K) hind
    rw [← Set.image_eq_range] at h2
    rw [h2, ← hs]
    simp
  rw [← h1]
  exact Submodule.finrank_mono (Submodule.span_mono (Set.image_subset_range _ _))

/-- If the `(a, b)` modes satisfy the Khatri-Rao condition `R + 1 ≤ kA + kB` (with `1 ≤ kA`,
`1 ≤ kB`), then under `CPEq K a a' b b' c c'` the members of `c` lie in the span of the
members of `c'`. -/
theorem span_range_le_of_cpEq (K : Type*) [Field K] {VA VB VC : Type*}
    [AddCommGroup VA] [Module K VA] [FiniteDimensional K VA]
    [AddCommGroup VB] [Module K VB] [FiniteDimensional K VB]
    [AddCommGroup VC] [Module K VC] [FiniteDimensional K VC]
    {R : ℕ} {a a' : Fin R → VA} {b b' : Fin R → VB} {c c' : Fin R → VC} {kA kB : ℕ}
    (hA : KRankGE K a kA) (hB : KRankGE K b kB) (hA1 : 1 ≤ kA) (hB1 : 1 ≤ kB)
    (hk : R + 1 ≤ kA + kB) (hT : CPEq K a a' b b' c c') :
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
  have hz := cp_coeff_eq_zero_of_krank K hA hB hA1 hB1 hk (fun t => χ (c t)) (by
    intro φ ψ
    have h1 := hT φ ψ χ
    simp only [hχ, mul_zero, Finset.sum_const_zero] at h1
    rw [← h1]
    exact Finset.sum_congr rfl fun t _ => by ring)
  exact hχr (congrFun hz r)

/-- Under Kruskal's condition the hypothesis of `permutation_lemma` holds for `(c, c')`: every
functional `χ` with `#{r | χ (c' r) ≠ 0} + finrank (span (range c')) ≤ R + 1` satisfies
`#{r | χ (c r) ≠ 0} ≤ #{r | χ (c' r) ≠ 0}`. -/
theorem permutation_condition_of_kruskal (K : Type*) [Field K] [DecidableEq K] {VA VB VC : Type*}
    [AddCommGroup VA] [Module K VA] [FiniteDimensional K VA]
    [AddCommGroup VB] [Module K VB] [FiniteDimensional K VB]
    [AddCommGroup VC] [Module K VC] [FiniteDimensional K VC]
    {R : ℕ} {a a' : Fin R → VA} {b b' : Fin R → VB} {c c' : Fin R → VC} {kA kB kC : ℕ}
    (hA : KRankGE K a kA) (hB : KRankGE K b kB) (hC : KRankGE K c kC)
    (hkA : kA ≤ R) (hkB : kB ≤ R) (hkC : kC ≤ R) (hK : 2 * R + 2 ≤ kA + kB + kC)
    (hT : CPEq K a a' b b' c c') :
    ∀ χ : Module.Dual K VC, (univ.filter fun r => χ (c' r) ≠ 0).card +
        finrank K (Submodule.span K (Set.range c')) ≤ R + 1 →
      (univ.filter fun r => χ (c r) ≠ 0).card ≤ (univ.filter fun r => χ (c' r) ≠ 0).card := by
  intro χ hχ
  have h1 := finrank_range_sliceMap_le K a' b' (fun r => χ (c' r))
  have h2 := min_add_min_le_finrank_range_sliceMap K hA hB (fun r => χ (c r))
  rw [sliceMap_eq_of_cpEq K hT χ] at h2
  have h3 : kC ≤ finrank K (Submodule.span K (Set.range c')) :=
    (hC.le_finrank_span hkC).trans (Submodule.finrank_mono
      (span_range_le_of_cpEq K hA hB (by omega) (by omega) (by omega) hT))
  have h4 : (univ.filter fun r => χ (c r) ≠ 0).card ≤ R := by
    simpa using Finset.card_filter_le (univ : Finset (Fin R)) (fun r => χ (c r) ≠ 0)
  omega

/-- One mode of Kruskal's theorem: under Kruskal's condition, `c'` is `c` permuted and rescaled by
nonzero scalars. -/
theorem kruskal_mode_perm (K : Type*) [Field K] {VA VB VC : Type*}
    [AddCommGroup VA] [Module K VA] [FiniteDimensional K VA]
    [AddCommGroup VB] [Module K VB] [FiniteDimensional K VB]
    [AddCommGroup VC] [Module K VC] [FiniteDimensional K VC]
    {R : ℕ} {a a' : Fin R → VA} {b b' : Fin R → VB} {c c' : Fin R → VC} {kA kB kC : ℕ}
    (hA : KRankGE K a kA) (hB : KRankGE K b kB) (hC : KRankGE K c kC)
    (hkA : kA ≤ R) (hkB : kB ≤ R) (hkC : kC ≤ R) (hK : 2 * R + 2 ≤ kA + kB + kC)
    (hT : CPEq K a a' b b' c c') :
    ∃ (σ : Equiv.Perm (Fin R)) (γ : Fin R → K), (∀ r, γ r ≠ 0) ∧ ∀ r, c' r = γ r • c (σ r) := by
  classical
  exact permutation_lemma K c c' (hC.mono (by omega))
    (permutation_condition_of_kruskal K hA hB hC hkA hkB hkC hK hT)

/-- The same permutation in two modes. Under Kruskal's condition and `CPEq K a a' b b' c c'`, if
`a' r = α r • a (σA r)` and `c' r = γ r • c (σC r)` for all `r` (the scalars may vanish), then
`σA = σC`. -/
theorem kruskal_same_perm (K : Type*) [Field K] {VA VB VC : Type*}
    [AddCommGroup VA] [Module K VA] [FiniteDimensional K VA]
    [AddCommGroup VB] [Module K VB] [FiniteDimensional K VB]
    [AddCommGroup VC] [Module K VC] [FiniteDimensional K VC]
    {R : ℕ} {a a' : Fin R → VA} {b b' : Fin R → VB} {c c' : Fin R → VC} {kA kB kC : ℕ}
    (hA : KRankGE K a kA) (hB : KRankGE K b kB) (hC : KRankGE K c kC)
    (hkA : kA ≤ R) (hkB : kB ≤ R) (hkC : kC ≤ R) (hK : 2 * R + 2 ≤ kA + kB + kC)
    (hT : CPEq K a a' b b' c c') {σA σC : Equiv.Perm (Fin R)} {α γ : Fin R → K}
    (ha' : ∀ r, a' r = α r • a (σA r)) (hc' : ∀ r, c' r = γ r • c (σC r)) : σA = σC := by
  classical
  by_contra hne
  obtain ⟨r₀, hr₀⟩ : ∃ r, σA r ≠ σC r := by
    by_contra h
    push Not at h
    exact hne (Equiv.ext h)
  set s := σC r₀ with hs
  set s' := σA r₀ with hs'
  -- A set `S` of `kC - 1` indices containing `s'` but not `s`.
  obtain ⟨S, hS1, hS2, hScard⟩ := Finset.exists_subsuperset_card_eq
    (s := {s'}) (t := univ.erase s) (n := kC - 1)
    (by simpa using hr₀)
    (by rw [card_singleton]; omega)
    (by rw [card_erase_of_mem (mem_univ s), card_univ, Fintype.card_fin]; omega)
  have hsS : s ∉ S := fun h => by simpa using hS2 h
  have hs'S : s' ∈ S := hS1 (mem_singleton_self s')
  -- A functional `χ` vanishing on `c '' S` with `χ (c s) ≠ 0`.
  have hind : LinearIndepOn K c (insert s (S : Set (Fin R))) := by
    have h := hC (insert s S) (by rw [card_insert_of_notMem hsS]; omega)
    rwa [coe_insert] at h
  have hnot : c s ∉ Submodule.span K (c '' (S : Set (Fin R))) :=
    ((linearIndepOn_insert (by simpa using hsS)).mp hind).2
  obtain ⟨χ, hχs, hχS⟩ := Submodule.exists_dual_map_eq_bot_of_notMem hnot inferInstance
  have hχS' : ∀ t ∈ S, χ (c t) = 0 := by
    intro t ht
    have hmem : χ (c t) ∈ (Submodule.span K (c '' (S : Set (Fin R)))).map χ :=
      Submodule.mem_map_of_mem (Submodule.subset_span ⟨t, ht, rfl⟩)
    rw [hχS] at hmem
    exact (Submodule.mem_bot K).mp hmem
  -- The support `U` of `χ ∘ c`: it contains `s`, misses `s'`, and is small.
  set U := univ.filter fun t => χ (c t) ≠ 0 with hU
  have hsU : s ∈ U := by simp [U, hχs]
  have hs'U : s' ∉ U := by simp [U, hχS' s' hs'S]
  have hUS : U ⊆ univ \ S := by
    intro t ht
    simp only [mem_sdiff, mem_univ, true_and]
    intro htS
    simp [U, hχS' t htS] at ht
  have hUcard : U.card + (kC - 1) ≤ R := by
    have h := card_le_card hUS
    rw [card_sdiff_of_subset (subset_univ S), card_univ, Fintype.card_fin, hScard] at h
    omega
  -- `π = σA ∘ σC⁻¹` sends `s` to `s'`.
  set π : Equiv.Perm (Fin R) := σC.symm.trans σA with hπ
  have hπs : π s = s' := by simp [π, s, s']
  set M : Submodule K VA :=
    Submodule.span K ((((U.image π).image a : Finset VA)) : Set VA) with hM
  have hrange' : LinearMap.range (sliceMap K a' b' (fun r => χ (c' r))) ≤ M := by
    apply range_sliceMap_le
    intro r hr
    have hr' : χ (c (σC r)) ≠ 0 := by
      intro h0
      apply hr
      rw [hc' r, map_smul, h0, smul_zero]
    rw [ha' r]
    refine Submodule.smul_mem _ _ (Submodule.subset_span (Finset.mem_coe.mpr
      (Finset.mem_image_of_mem a (Finset.mem_image.mpr ⟨σC r, by simp [U, hr'], by simp [π]⟩))))
  have hrange : LinearMap.range (sliceMap K a b (fun r => χ (c r))) ≤
      Submodule.span K (a '' (U : Set (Fin R))) := by
    apply range_sliceMap_le
    intro r hr
    exact Submodule.subset_span ⟨r, by simp [U, hr], rfl⟩
  have hge := min_add_min_le_finrank_range_sliceMap K hA hB (fun r => χ (c r))
  rw [← hU] at hge
  have hMle : finrank K M ≤ U.card :=
    (finrank_span_finset_le_card _).trans (card_image_le.trans card_image_le)
  have heq : LinearMap.range (sliceMap K a b (fun r => χ (c r))) = M := by
    rw [sliceMap_eq_of_cpEq K hT χ] at hge ⊢
    apply Submodule.eq_of_le_of_finrank_le hrange'
    omega
  -- Hence `a s' ∈ span (a '' U)`, against the Kruskal rank of `a`.
  have has' : a s' ∈ Submodule.span K (a '' (U : Set (Fin R))) := by
    apply hrange
    rw [heq]
    exact Submodule.subset_span (Finset.mem_coe.mpr
      (Finset.mem_image_of_mem a (Finset.mem_image.mpr ⟨s, hsU, hπs⟩)))
  have hind' : LinearIndepOn K a (insert s' (U : Set (Fin R))) := by
    have h := hA (insert s' U) (by rw [card_insert_of_notMem hs'U]; omega)
    rwa [coe_insert] at h
  exact ((linearIndepOn_insert (by simpa using hs'U)).mp hind').2 has'

/-- Kruskal's uniqueness theorem (Kruskal 1977), over an arbitrary field. Let `a`, `b`, `c`
have Kruskal ranks at least `kA`, `kB`, `kC` (each at most `R`) with
`2 * R + 2 ≤ kA + kB + kC`, and let `∑ r, a' r ⊗ b' r ⊗ c' r` be the same 3-tensor as
`∑ r, a r ⊗ b r ⊗ c r` (`CPEq K a a' b b' c c'`). Then there are a permutation `σ` and scalars
`α`, `β`, `γ` with `α r * β r * γ r = 1`, `a' r = α r • a (σ r)`, `b' r = β r • b (σ r)` and
`c' r = γ r • c (σ r)` for every `r`. -/
theorem kruskal_uniqueness (K : Type*) [Field K] {VA VB VC : Type*}
    [AddCommGroup VA] [Module K VA] [FiniteDimensional K VA]
    [AddCommGroup VB] [Module K VB] [FiniteDimensional K VB]
    [AddCommGroup VC] [Module K VC] [FiniteDimensional K VC]
    {R : ℕ} {a a' : Fin R → VA} {b b' : Fin R → VB} {c c' : Fin R → VC} {kA kB kC : ℕ}
    (hA : KRankGE K a kA) (hB : KRankGE K b kB) (hC : KRankGE K c kC)
    (hkA : kA ≤ R) (hkB : kB ≤ R) (hkC : kC ≤ R) (hK : 2 * R + 2 ≤ kA + kB + kC)
    (hT : CPEq K a a' b b' c c') :
    ∃ (σ : Equiv.Perm (Fin R)) (α β γ : Fin R → K),
      (∀ r, α r * β r * γ r = 1) ∧ (∀ r, a' r = α r • a (σ r)) ∧
      (∀ r, b' r = β r • b (σ r)) ∧ (∀ r, c' r = γ r • c (σ r)) := by
  obtain ⟨σC, γ, -, hγ⟩ := kruskal_mode_perm K hA hB hC hkA hkB hkC hK hT
  obtain ⟨σA, α, -, hα⟩ := kruskal_mode_perm K hB hC hA hkB hkC hkA (by omega) hT.rotate
  obtain ⟨σB, β, -, hβ⟩ :=
    kruskal_mode_perm K hC hA hB hkC hkA hkB (by omega) hT.rotate.rotate
  have hAC : σA = σC := kruskal_same_perm K hA hB hC hkA hkB hkC hK hT hα hγ
  have hBC : σB = σC := kruskal_same_perm K hB hA hC hkB hkA hkC (by omega) hT.swap hβ hγ
  rw [hAC] at hα
  rw [hBC] at hβ
  refine ⟨σC, α, β, γ, fun r => ?_, hα, hβ, hγ⟩
  -- The scalars: Khatri-Rao injectivity applied to the coefficients `(1 - αβγ ∘ σC⁻¹) (χ ∘ c)`.
  have hc0 : c (σC r) ≠ 0 := hC.ne_zero (by omega) (σC r)
  obtain ⟨χ, hχ⟩ : ∃ χ : Module.Dual K VC, χ (c (σC r)) ≠ 0 := by
    by_contra h
    push Not at h
    exact hc0 ((Module.forall_dual_apply_eq_zero_iff K _).mp h)
  set G : Fin R → K := fun t => α (σC.symm t) * β (σC.symm t) * γ (σC.symm t) with hG
  have hz := cp_coeff_eq_zero_of_krank K hA hB (by omega) (by omega) (by omega)
    (fun t => (1 - G t) * χ (c t)) (by
      intro φ ψ
      have h1 := hT φ ψ χ
      have h2 : ∑ r, φ (a' r) * ψ (b' r) * χ (c' r) =
          ∑ t, G t * (φ (a t) * ψ (b t) * χ (c t)) := by
        calc ∑ r, φ (a' r) * ψ (b' r) * χ (c' r)
            = ∑ r, G (σC r) * (φ (a (σC r)) * ψ (b (σC r)) * χ (c (σC r))) :=
              Finset.sum_congr rfl fun r _ => by
                simp only [hα, hβ, hγ, map_smul, smul_eq_mul, G, Equiv.symm_apply_apply]
                ring
          _ = ∑ t, G t * (φ (a t) * ψ (b t) * χ (c t)) :=
              Equiv.sum_comp σC (fun t => G t * (φ (a t) * ψ (b t) * χ (c t)))
      calc ∑ t, (1 - G t) * χ (c t) * φ (a t) * ψ (b t)
          = ∑ t, φ (a t) * ψ (b t) * χ (c t) - ∑ t, G t * (φ (a t) * ψ (b t) * χ (c t)) := by
            rw [← Finset.sum_sub_distrib]
            exact Finset.sum_congr rfl fun t _ => by ring
        _ = 0 := by rw [← h2, ← h1, sub_self])
  have h3 := congrFun hz (σC r)
  simp only [Pi.zero_apply, mul_eq_zero, hχ, or_false, G, Equiv.symm_apply_apply,
    sub_eq_zero] at h3
  exact h3.symm

/-- Under `KRankGE K a 2`, the permutation and the nonzero scalars in a family of the form
`r ↦ α r • a (σ r)` are determined: if `α r • a (σ r) = α' r • a (σ' r)` for every `r` and `α`
has no zero value, then `σ = σ'` and `α = α'`. -/
theorem perm_smul_unique_of_krankGE_two {K : Type*} [Field K] {V : Type*} [AddCommGroup V]
    [Module K V] {R : ℕ} {a : Fin R → V} (ha : KRankGE K a 2) {σ σ' : Equiv.Perm (Fin R)}
    {α α' : Fin R → K} (hα : ∀ r, α r ≠ 0) (h : ∀ r, α r • a (σ r) = α' r • a (σ' r)) :
    σ = σ' ∧ α = α' := by
  obtain ⟨h0, h2⟩ := krankGE_two_iff.mp ha
  have hσ : ∀ r, σ r = σ' r := by
    intro r
    by_contra hne
    apply h2 (σ' r) (σ r) (Ne.symm hne) ((α r)⁻¹ * α' r)
    rw [mul_smul, ← h r, smul_smul, inv_mul_cancel₀ (hα r), one_smul]
  refine ⟨Equiv.ext hσ, funext fun r => ?_⟩
  have h3 := h r
  rw [hσ r, ← sub_eq_zero, ← sub_smul, smul_eq_zero] at h3
  exact sub_eq_zero.mp (h3.resolve_right (h0 _))

/-- Essential uniqueness of the data in `kruskal_uniqueness`: if `a` has Kruskal rank at least 2
and `b`, `c` have no zero member, then two representations `(σ, α, β, γ)` and
`(σ', α', β', γ')` of the same families `a'`, `b'`, `c'`, the first with
`α r * β r * γ r = 1`, coincide. -/
theorem essentially_equal_data_unique {K : Type*} [Field K] {VA VB VC : Type*}
    [AddCommGroup VA] [Module K VA] [AddCommGroup VB] [Module K VB] [AddCommGroup VC]
    [Module K VC] {R : ℕ} {a a' : Fin R → VA} {b b' : Fin R → VB} {c c' : Fin R → VC}
    (hA : KRankGE K a 2) (hB : ∀ r, b r ≠ 0) (hC : ∀ r, c r ≠ 0)
    {σ σ' : Equiv.Perm (Fin R)} {α β γ α' β' γ' : Fin R → K}
    (h : ∀ r, α r * β r * γ r = 1) (ha : ∀ r, a' r = α r • a (σ r))
    (hb : ∀ r, b' r = β r • b (σ r)) (hc : ∀ r, c' r = γ r • c (σ r))
    (ha' : ∀ r, a' r = α' r • a (σ' r)) (hb' : ∀ r, b' r = β' r • b (σ' r))
    (hc' : ∀ r, c' r = γ' r • c (σ' r)) :
    σ = σ' ∧ α = α' ∧ β = β' ∧ γ = γ' := by
  have hα : ∀ r, α r ≠ 0 := fun r h0 => by simpa [h0] using h r
  obtain ⟨rfl, rfl⟩ :=
    perm_smul_unique_of_krankGE_two hA hα fun r => (ha r).symm.trans (ha' r)
  refine ⟨rfl, rfl, funext fun r => ?_, funext fun r => ?_⟩
  · have h3 := (hb r).symm.trans (hb' r)
    rw [← sub_eq_zero, ← sub_smul, smul_eq_zero] at h3
    exact sub_eq_zero.mp (h3.resolve_right (hB _))
  · have h3 := (hc r).symm.trans (hc' r)
    rw [← sub_eq_zero, ← sub_smul, smul_eq_zero] at h3
    exact sub_eq_zero.mp (h3.resolve_right (hC _))

/-- Kruskal's theorem with a unique permutation: under Kruskal's condition there is exactly one
permutation `σ` for which scalars `α`, `β`, `γ` with `α r * β r * γ r = 1` and
`a' = α • a ∘ σ`, `b' = β • b ∘ σ`, `c' = γ • c ∘ σ` exist (and by
`essentially_equal_data_unique` the scalars are then unique as well). -/
theorem kruskal_uniqueness_existsUnique (K : Type*) [Field K] {VA VB VC : Type*}
    [AddCommGroup VA] [Module K VA] [FiniteDimensional K VA]
    [AddCommGroup VB] [Module K VB] [FiniteDimensional K VB]
    [AddCommGroup VC] [Module K VC] [FiniteDimensional K VC]
    {R : ℕ} {a a' : Fin R → VA} {b b' : Fin R → VB} {c c' : Fin R → VC} {kA kB kC : ℕ}
    (hA : KRankGE K a kA) (hB : KRankGE K b kB) (hC : KRankGE K c kC)
    (hkA : kA ≤ R) (hkB : kB ≤ R) (hkC : kC ≤ R) (hK : 2 * R + 2 ≤ kA + kB + kC)
    (hT : CPEq K a a' b b' c c') :
    ∃! σ : Equiv.Perm (Fin R), ∃ α β γ : Fin R → K,
      (∀ r, α r * β r * γ r = 1) ∧ (∀ r, a' r = α r • a (σ r)) ∧
      (∀ r, b' r = β r • b (σ r)) ∧ (∀ r, c' r = γ r • c (σ r)) := by
  obtain ⟨σ, α, β, γ, h, ha, hb, hc⟩ := kruskal_uniqueness K hA hB hC hkA hkB hkC hK hT
  refine ⟨σ, ⟨α, β, γ, h, ha, hb, hc⟩, ?_⟩
  rintro σ' ⟨α', β', γ', -, ha', hb', hc'⟩
  exact (essentially_equal_data_unique (hA.mono (by omega)) (hB.ne_zero (by omega))
    (hC.ne_zero (by omega)) h ha hb hc ha' hb' hc').1.symm

/-- Under Kruskal's condition every decomposition of the tensor `∑ r, a r ⊗ b r ⊗ c r` has at
least `R` terms: if families `a''`, `b''`, `c''` indexed by `Fin q` give the same values
`∑ j, φ (a'' j) * ψ (b'' j) * χ (c'' j)` on every triple of functionals, then `R ≤ q`. -/
theorem kruskal_le_of_decomposition (K : Type*) [Field K] {VA VB VC : Type*}
    [AddCommGroup VA] [Module K VA] [FiniteDimensional K VA]
    [AddCommGroup VB] [Module K VB] [FiniteDimensional K VB]
    [AddCommGroup VC] [Module K VC] [FiniteDimensional K VC]
    {R : ℕ} {a : Fin R → VA} {b : Fin R → VB} {c : Fin R → VC} {kA kB kC : ℕ}
    (hA : KRankGE K a kA) (hB : KRankGE K b kB) (hC : KRankGE K c kC)
    (hkA : kA ≤ R) (hkB : kB ≤ R) (hkC : kC ≤ R) (hK : 2 * R + 2 ≤ kA + kB + kC)
    {q : ℕ} (a'' : Fin q → VA) (b'' : Fin q → VB) (c'' : Fin q → VC)
    (h : ∀ (φ : Module.Dual K VA) (ψ : Module.Dual K VB) (χ : Module.Dual K VC),
      ∑ r, φ (a r) * ψ (b r) * χ (c r) = ∑ j, φ (a'' j) * ψ (b'' j) * χ (c'' j)) :
    R ≤ q := by
  by_contra hq
  push Not at hq
  -- Pad the shorter decomposition with zero terms.
  set e : Fin q → Fin R := Fin.castLE hq.le with he_def
  have he : Function.Injective e := Fin.castLE_injective hq.le
  set a' : Fin R → VA := Function.extend e a'' 0 with ha'_def
  set b' : Fin R → VB := Function.extend e b'' 0 with hb'_def
  set c' : Fin R → VC := Function.extend e c'' 0 with hc'_def
  have hT : CPEq K a a' b b' c c' := by
    intro φ ψ χ
    rw [h φ ψ χ]
    refine Fintype.sum_of_injective e he _ _ (fun r hr => ?_) (fun j => ?_)
    · simp [a', Function.extend_apply' _ _ _ hr]
    · simp [a', b', c', he.extend_apply]
  obtain ⟨σ, α, β, γ, hαβγ, hα, -, -⟩ := kruskal_uniqueness K hA hB hC hkA hkB hkC hK hT
  have hr : ¬ ∃ j, e j = ⟨q, hq⟩ := by
    rintro ⟨j, hj⟩
    have h1 := congrArg Fin.val hj
    simp [e] at h1
    omega
  have h0 : a' ⟨q, hq⟩ = 0 := by simp [a', Function.extend_apply' _ _ _ hr]
  rw [hα] at h0
  have hα0 : α ⟨q, hq⟩ ≠ 0 := fun h1 => by simpa [h1] using hαβγ ⟨q, hq⟩
  exact hA.ne_zero (by omega) _ ((smul_eq_zero.mp h0).resolve_left hα0)

/-- Under Kruskal's condition the tensor `∑ r, a r ⊗ b r ⊗ c r` has rank exactly `R`: `R` is the
least number of terms of a decomposition giving the same values on every triple of
functionals. -/
theorem kruskal_isLeast_decomposition_length (K : Type*) [Field K] {VA VB VC : Type*}
    [AddCommGroup VA] [Module K VA] [FiniteDimensional K VA]
    [AddCommGroup VB] [Module K VB] [FiniteDimensional K VB]
    [AddCommGroup VC] [Module K VC] [FiniteDimensional K VC]
    {R : ℕ} {a : Fin R → VA} {b : Fin R → VB} {c : Fin R → VC} {kA kB kC : ℕ}
    (hA : KRankGE K a kA) (hB : KRankGE K b kB) (hC : KRankGE K c kC)
    (hkA : kA ≤ R) (hkB : kB ≤ R) (hkC : kC ≤ R) (hK : 2 * R + 2 ≤ kA + kB + kC) :
    IsLeast {q : ℕ | ∃ (a'' : Fin q → VA) (b'' : Fin q → VB) (c'' : Fin q → VC),
      ∀ (φ : Module.Dual K VA) (ψ : Module.Dual K VB) (χ : Module.Dual K VC),
        ∑ r, φ (a r) * ψ (b r) * χ (c r) = ∑ j, φ (a'' j) * ψ (b'' j) * χ (c'' j)} R :=
  ⟨⟨a, b, c, fun _ _ _ => rfl⟩, fun _ ⟨a'', b'', c'', h⟩ =>
    kruskal_le_of_decomposition K hA hB hC hkA hkB hkC hK a'' b'' c'' h⟩

section TensorProductBridge

open scoped TensorProduct

/-- In finite dimension, an element of `M ⊗[K] N` vanishes as soon as every product functional
`TensorProduct.dualDistrib K M N (φ ⊗ₜ ψ)` vanishes on it. -/
theorem tensor_eq_zero_of_forall_dualDistrib {K : Type*} [Field K] {M N : Type*}
    [AddCommGroup M] [Module K M] [FiniteDimensional K M] [AddCommGroup N] [Module K N]
    [FiniteDimensional K N] (t : M ⊗[K] N)
    (h : ∀ (φ : Module.Dual K M) (ψ : Module.Dual K N),
      TensorProduct.dualDistrib K M N (φ ⊗ₜ ψ) t = 0) :
    t = 0 := by
  rw [← Module.forall_dual_apply_eq_zero_iff K t]
  intro f
  obtain ⟨w, rfl⟩ := (TensorProduct.dualDistribEquiv K M N).surjective f
  change TensorProduct.dualDistrib K M N w t = 0
  induction w using TensorProduct.induction_on with
  | zero => simp
  | tmul φ ψ => exact h φ ψ
  | add x y hx hy => rw [map_add, LinearMap.add_apply, hx, hy, add_zero]

/-- Equality of two sums of pure tensors in `(VA ⊗[K] VB) ⊗[K] VC` (finite-dimensional spaces,
arbitrary finite index types) is equality of their values on every triple of functionals. -/
theorem sum_tmul_eq_sum_tmul_iff {K : Type*} [Field K] {VA VB VC : Type*}
    [AddCommGroup VA] [Module K VA] [FiniteDimensional K VA]
    [AddCommGroup VB] [Module K VB] [FiniteDimensional K VB]
    [AddCommGroup VC] [Module K VC] [FiniteDimensional K VC]
    {ι κ : Type*} [Fintype ι] [Fintype κ] (a : ι → VA) (b : ι → VB) (c : ι → VC)
    (a' : κ → VA) (b' : κ → VB) (c' : κ → VC) :
    ∑ i, (a i ⊗ₜ[K] b i) ⊗ₜ[K] c i = ∑ j, (a' j ⊗ₜ[K] b' j) ⊗ₜ[K] c' j ↔
      ∀ (φ : Module.Dual K VA) (ψ : Module.Dual K VB) (χ : Module.Dual K VC),
        ∑ i, φ (a i) * ψ (b i) * χ (c i) = ∑ j, φ (a' j) * ψ (b' j) * χ (c' j) := by
  constructor
  · intro h φ ψ χ
    have h1 := congrArg (TensorProduct.dualDistrib K (VA ⊗[K] VB) VC
      (TensorProduct.dualDistrib K VA VB (φ ⊗ₜ ψ) ⊗ₜ χ)) h
    simpa only [map_sum, TensorProduct.dualDistrib_apply] using h1
  · intro h
    rw [← sub_eq_zero]
    apply tensor_eq_zero_of_forall_dualDistrib
    intro Φ χ
    obtain ⟨w, rfl⟩ := (TensorProduct.dualDistribEquiv K VA VB).surjective Φ
    change TensorProduct.dualDistrib K (VA ⊗[K] VB) VC
      (TensorProduct.dualDistrib K VA VB w ⊗ₜ χ) _ = 0
    induction w using TensorProduct.induction_on with
    | zero => simp
    | tmul φ ψ =>
      rw [map_sub, sub_eq_zero]
      simpa only [map_sum, TensorProduct.dualDistrib_apply] using h φ ψ χ
    | add x y hx hy =>
      rw [map_add, TensorProduct.add_tmul, map_add, LinearMap.add_apply, hx, hy, add_zero]

/-- `CPEq K a a' b b' c c'` is the equality
`∑ r, (a r ⊗ₜ b r) ⊗ₜ c r = ∑ r, (a' r ⊗ₜ b' r) ⊗ₜ c' r` in `(VA ⊗[K] VB) ⊗[K] VC`. -/
theorem cpEq_iff_sum_tmul_eq {K : Type*} [Field K] {VA VB VC : Type*}
    [AddCommGroup VA] [Module K VA] [FiniteDimensional K VA]
    [AddCommGroup VB] [Module K VB] [FiniteDimensional K VB]
    [AddCommGroup VC] [Module K VC] [FiniteDimensional K VC]
    {R : ℕ} {a a' : Fin R → VA} {b b' : Fin R → VB} {c c' : Fin R → VC} :
    CPEq K a a' b b' c c' ↔
      ∑ r, (a r ⊗ₜ[K] b r) ⊗ₜ[K] c r = ∑ r, (a' r ⊗ₜ[K] b' r) ⊗ₜ[K] c' r :=
  (sum_tmul_eq_sum_tmul_iff a b c a' b' c').symm

/-- Kruskal's uniqueness theorem for sums of pure tensors in `(VA ⊗[K] VB) ⊗[K] VC`: under
Kruskal's condition, every `R`-term decomposition
`∑ r, (a' r ⊗ₜ b' r) ⊗ₜ c' r` of `∑ r, (a r ⊗ₜ b r) ⊗ₜ c r` is a permutation of the given one
with rescaled factors, `a' r = α r • a (σ r)`, `b' r = β r • b (σ r)`, `c' r = γ r • c (σ r)`,
`α r * β r * γ r = 1`. -/
theorem kruskal_uniqueness_tmul (K : Type*) [Field K] {VA VB VC : Type*}
    [AddCommGroup VA] [Module K VA] [FiniteDimensional K VA]
    [AddCommGroup VB] [Module K VB] [FiniteDimensional K VB]
    [AddCommGroup VC] [Module K VC] [FiniteDimensional K VC]
    {R : ℕ} {a a' : Fin R → VA} {b b' : Fin R → VB} {c c' : Fin R → VC} {kA kB kC : ℕ}
    (hA : KRankGE K a kA) (hB : KRankGE K b kB) (hC : KRankGE K c kC)
    (hkA : kA ≤ R) (hkB : kB ≤ R) (hkC : kC ≤ R) (hK : 2 * R + 2 ≤ kA + kB + kC)
    (hT : ∑ r, (a r ⊗ₜ[K] b r) ⊗ₜ[K] c r = ∑ r, (a' r ⊗ₜ[K] b' r) ⊗ₜ[K] c' r) :
    ∃ (σ : Equiv.Perm (Fin R)) (α β γ : Fin R → K),
      (∀ r, α r * β r * γ r = 1) ∧ (∀ r, a' r = α r • a (σ r)) ∧
      (∀ r, b' r = β r • b (σ r)) ∧ (∀ r, c' r = γ r • c (σ r)) :=
  kruskal_uniqueness K hA hB hC hkA hkB hkC hK (cpEq_iff_sum_tmul_eq.mpr hT)

/-- Tensor rank under Kruskal's condition: `R` is the least `q` for which the tensor
`∑ r, (a r ⊗ₜ b r) ⊗ₜ c r` in `(VA ⊗[K] VB) ⊗[K] VC` is a sum of `q` pure tensors
`∑ j, (a'' j ⊗ₜ b'' j) ⊗ₜ c'' j`; that is, its tensor rank is `R`. -/
theorem kruskal_isLeast_tensorRank (K : Type*) [Field K] {VA VB VC : Type*}
    [AddCommGroup VA] [Module K VA] [FiniteDimensional K VA]
    [AddCommGroup VB] [Module K VB] [FiniteDimensional K VB]
    [AddCommGroup VC] [Module K VC] [FiniteDimensional K VC]
    {R : ℕ} {a : Fin R → VA} {b : Fin R → VB} {c : Fin R → VC} {kA kB kC : ℕ}
    (hA : KRankGE K a kA) (hB : KRankGE K b kB) (hC : KRankGE K c kC)
    (hkA : kA ≤ R) (hkB : kB ≤ R) (hkC : kC ≤ R) (hK : 2 * R + 2 ≤ kA + kB + kC) :
    IsLeast {q : ℕ | ∃ (a'' : Fin q → VA) (b'' : Fin q → VB) (c'' : Fin q → VC),
      ∑ j, (a'' j ⊗ₜ[K] b'' j) ⊗ₜ[K] c'' j = ∑ r, (a r ⊗ₜ[K] b r) ⊗ₜ[K] c r} R :=
  ⟨⟨a, b, c, rfl⟩, fun _ ⟨a'', b'', c'', h⟩ =>
    kruskal_le_of_decomposition K hA hB hC hkA hkB hkC hK a'' b'' c''
      ((sum_tmul_eq_sum_tmul_iff a b c a'' b'' c'').mp h.symm)⟩

end TensorProductBridge

section Diagonal

open scoped TensorProduct

/-- The standard basis `r ↦ Pi.single r 1` of `Fin R → K` has Kruskal rank at least `R`. -/
theorem krankGE_single (K : Type*) [Field K] (R : ℕ) :
    KRankGE K (fun r : Fin R => (Pi.single r 1 : Fin R → K)) R := by
  have h : LinearIndependent K (fun r : Fin R => (Pi.single r 1 : Fin R → K)) := by
    convert (Pi.basisFun K (Fin R)).linearIndependent using 1
    funext r
    simp
  exact KRankGE.of_linearIndependent h R

/-- Kruskal's condition is satisfiable for every field and every `R ≥ 2`: the diagonal tensor
`∑ r, e r ⊗ e r ⊗ e r` (`e r = Pi.single r 1` in `Fin R → K`) satisfies it with
`kA = kB = kC = R`, so every `R`-term decomposition of it is a permutation of the diagonal one
with rescaled factors. -/
theorem kruskal_uniqueness_diagonal (K : Type*) [Field K] {R : ℕ} (hR : 2 ≤ R)
    {a' b' c' : Fin R → Fin R → K}
    (hT : CPEq K (fun r => Pi.single r 1) a' (fun r => Pi.single r 1) b'
      (fun r => Pi.single r 1) c') :
    ∃ (σ : Equiv.Perm (Fin R)) (α β γ : Fin R → K),
      (∀ r, α r * β r * γ r = 1) ∧ (∀ r, a' r = α r • Pi.single (σ r) 1) ∧
      (∀ r, b' r = β r • Pi.single (σ r) 1) ∧ (∀ r, c' r = γ r • Pi.single (σ r) 1) :=
  kruskal_uniqueness K (krankGE_single K R) (krankGE_single K R) (krankGE_single K R)
    le_rfl le_rfl le_rfl (by omega) hT

/-- Over every field, the diagonal tensor `∑ r, (e r ⊗ₜ e r) ⊗ₜ e r` with `e r = Pi.single r 1`
in `Fin R → K` and `R ≥ 2` has tensor rank exactly `R`. -/
theorem diagonal_isLeast_tensorRank (K : Type*) [Field K] {R : ℕ} (hR : 2 ≤ R) :
    IsLeast {q : ℕ | ∃ (a'' b'' c'' : Fin q → Fin R → K),
      ∑ j, (a'' j ⊗ₜ[K] b'' j) ⊗ₜ[K] c'' j =
        ∑ r : Fin R, ((Pi.single r 1 : Fin R → K) ⊗ₜ[K] (Pi.single r 1 : Fin R → K)) ⊗ₜ[K]
          (Pi.single r 1 : Fin R → K)} R :=
  kruskal_isLeast_tensorRank K (krankGE_single K R) (krankGE_single K R) (krankGE_single K R)
    le_rfl le_rfl le_rfl (by omega)

end Diagonal

end AtlasWhitebox.SwiGLU.KruskalUniqueness
