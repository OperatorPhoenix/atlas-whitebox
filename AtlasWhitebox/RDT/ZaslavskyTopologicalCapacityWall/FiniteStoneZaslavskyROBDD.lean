import Mathlib
import VerificationKernel.Mechanics.Topology.BooleanGuardStone.StoneSpectrumAndAction
import VerificationKernel.Mechanics.Descent.FiniteAtomPatching
import AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall.ReLUArbitraryDimWall
import AtlasWhitebox.RDT.ConvexCoverNerveCompleteness.LerayPi0Bijection

/-!
# Finite Stone-Quotient Collapse, Zaslavsky Polyhedral ROBDD Compression & Clopen `π₀` Bijection

Bridges `VerificationKernel.Mechanics.Topology.BooleanGuardStone.StoneSpectrumAndAction` and
`VerificationKernel.Mechanics.Descent.FiniteAtomPatching` with
`AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall.ReLUArbitraryDimWall` and
`AtlasWhitebox.RDT.ConvexCoverNerveCompleteness.LerayPi0Bijection`:

1. **Finite Stone-quotient collapse (`guardQuotientStoneEquiv`):** For any finite concrete Boolean
   guard algebra `B : ConcreteGuardAlgebra X`, the realized guard quotient `GuardQuotient B` is
   canonically in bijection with `StoneSpectrum B`, yielding
   `Nat.card (StoneSpectrum B) = Nat.card (GuardQuotient B)` and
   `Nat.card B = 2 ^ Nat.card (GuardQuotient B)`.
2. **Hyperplane-arrangement guard algebra & Zaslavsky ROBDD compression:** Pulling back subsets of
   `Fin m → Bool` along `signProfile w b` on `HyperplaneComplement w b` defines a finite concrete
   guard algebra `hyperplaneGuardAlgebra w b` whose quotient, Stone spectrum, and full Boolean
   algebra satisfy the split Zaslavsky compression laws:
   `Nat.card (StoneSpectrum B) = Nat.card (GuardQuotient B) ≤ zaslavskySum m (Module.finrank ℝ E)`
   and `Nat.card B = 2 ^ Nat.card (GuardQuotient B) ≤ 2 ^ zaslavskySum m (Module.finrank ℝ E)`.
3. **Clopen-atom `π₀` bijection (`hyperplaneGuard_representation_equiv_pathComponents`):** Every
   canonical `classCell` of `hyperplaneGuardAlgebra w b` is clopen and path-connected (convex in
   the ambient inner-product space `E`), so Leray's open-cover `π₀` theorem yields an explicit
   bijection between the quotient atoms inside any guard `U : hyperplaneGuardAlgebra w b` and the
   topological path components `Quot (PathRel (U : Set (HyperplaneComplement w b)))`.
4. **Chamberwise-affine finite-atom patching (`hyperplaneGuard_chamberwiseAffine_iff_locallyExtendable`):**
   `ChamberwiseAffineSubmodule w b` is closed under indicator masking (`hyperplaneIndicatorMask w b`),
   contains every `relu1Layer` restriction to `HyperplaneComplement w b`, and satisfies exact local-to-global
   extension over any finite `GuardCover`.
5. **Non-vacuity & strict compression witnesses:** Orthogonal coordinate hyperplanes in `ℝ^d`
   attain `2 ^ d` chambers, while two distinct points on `ℝ` (`m = 2, d = 1`) realize strictly
   `3 = zaslavskySum 2 1 < 4` chambers and `8 < 16` Boolean functions.
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall

open scoped BigOperators
open Function Set Topology
open VerificationKernel.Mechanics.Topology
open VerificationKernel.Mechanics.Descent.FiniteAtomPatching
open AtlasWhitebox.Superposition.TropicalPiecewiseLinearRegions
open AtlasWhitebox.RDT.ConvexCoverNerveCompleteness

noncomputable section

/-! ## Section 1: Finite Stone-Quotient Collapse -/

section FiniteStoneCollapse

private lemma stonePoint_finset_inf_eq_true {B : Type*} [BooleanAlgebra B]
    (p : StoneSpectrum B) {ι : Type*} (s : Finset ι) (f : ι → B)
    (hf : ∀ i ∈ s, p (f i) = true) :
    p (s.inf f) = true := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | @insert a s _ ih =>
    rw [Finset.inf_insert, map_inf, hf a (Finset.mem_insert_self a s),
      ih fun i hi => hf i (Finset.mem_insert_of_mem hi)]
    rfl

/-- Every Stone point of a finite concrete Boolean guard algebra is realized by an actual point
of the carrier `X`, making `guardQuotientStoneEmbedding B` surjective. -/
theorem guardQuotientStoneEmbedding_surjective {X : Type*} (B : ConcreteGuardAlgebra X)
    [Finite B] :
    Function.Surjective (guardQuotientStoneEmbedding B) := by
  classical
  letI : Fintype B := Fintype.ofFinite B
  intro p
  let A : B := Finset.univ.inf fun U : B => if p U = true then U else Uᶜ
  have hpA : p A = true := by
    apply stonePoint_finset_inf_eq_true p Finset.univ
    intro U _
    by_cases hU : p U = true
    · simp [hU]
    · simp [hU]
  obtain ⟨x, hxA⟩ := guard_nonempty_of_stone_true B p A hpA
  have hxAll : ∀ U : B, x ∈ ((if p U = true then U else Uᶜ : B) : Set X) := fun U =>
    (mem_finset_inf_guard B Finset.univ (fun V : B => if p V = true then V else Vᶜ) x).1 hxA U
      (Finset.mem_univ U)
  refine ⟨guardQuotientMap B x, ?_⟩
  rw [guardQuotientStoneEmbedding_mk]
  apply BoundedLatticeHom.ext
  intro U
  have hxU := hxAll U
  by_cases hU : p U = true
  · simp only [hU, ↓reduceIte] at hxU
    rw [hU]
    exact (stoneEvaluation_apply_true_iff B x U).2 hxU
  · have hUf : p U = false := Bool.eq_false_iff.mpr hU
    rw [if_neg hU] at hxU
    rw [hUf]
    exact Bool.eq_false_iff.mpr fun htrue =>
      hxU ((stoneEvaluation_apply_true_iff B x U).1 htrue)

/-- **Finite Stone-Quotient Collapse (`GuardQuotient B ≃ StoneSpectrum B`):**
For any finite concrete guard algebra `B`, the realized guard quotient is canonically equivalent
to the full Stone spectrum of `B`. -/
noncomputable def guardQuotientStoneEquiv {X : Type*} (B : ConcreteGuardAlgebra X) [Finite B] :
    GuardQuotient B ≃ StoneSpectrum B :=
  Equiv.ofBijective (guardQuotientStoneEmbedding B)
    ⟨(guardQuotientStoneEmbedding B).injective, guardQuotientStoneEmbedding_surjective B⟩

@[simp] theorem guardQuotientStoneEquiv_apply {X : Type*} (B : ConcreteGuardAlgebra X) [Finite B]
    (q : GuardQuotient B) :
    guardQuotientStoneEquiv B q = guardQuotientStoneEmbedding B q := rfl

@[simp] theorem guardQuotientStoneEquiv_mk {X : Type*} (B : ConcreteGuardAlgebra X) [Finite B]
    (x : X) :
    guardQuotientStoneEquiv B (guardQuotientMap B x) = stoneEvaluation B x := rfl

/-- Cardinality of the Stone spectrum equals cardinality of the realized guard quotient. -/
theorem card_stoneSpectrum_eq_card_guardQuotient {X : Type*} (B : ConcreteGuardAlgebra X)
    [Finite B] :
    Nat.card (StoneSpectrum B) = Nat.card (GuardQuotient B) :=
  (Nat.card_congr (guardQuotientStoneEquiv B)).symm

/-- Cardinality of a finite concrete guard algebra equals `2 ^ Nat.card (GuardQuotient B)`. -/
theorem card_concreteGuardAlgebra_eq_two_pow_card_guardQuotient {X : Type*}
    (B : ConcreteGuardAlgebra X) [Finite B] :
    Nat.card B = 2 ^ Nat.card (GuardQuotient B) := by
  classical
  letI : Finite (GuardQuotient B) := (finite_guardAlgebra_iff_guardQuotient B).1 inferInstance
  letI : Fintype (GuardQuotient B) := Fintype.ofFinite (GuardQuotient B)
  let eBool : Set (GuardQuotient B) ≃ (GuardQuotient B → Bool) :=
    { toFun := fun S q => decide (q ∈ S)
      invFun := fun f => {q | f q = true}
      left_inv := fun S => by ext q; simp
      right_inv := fun f => by funext q; simp }
  calc
    Nat.card B = Nat.card (Set (GuardQuotient B)) :=
      Nat.card_congr (finiteGuardPowersetEquiv B)
    _ = Nat.card (GuardQuotient B → Bool) := Nat.card_congr eBool
    _ = Fintype.card (GuardQuotient B → Bool) := Nat.card_eq_fintype_card
    _ = 2 ^ Fintype.card (GuardQuotient B) := by
      rw [Fintype.card_fun, Fintype.card_bool]
    _ = 2 ^ Nat.card (GuardQuotient B) := by rw [Nat.card_eq_fintype_card]

end FiniteStoneCollapse

/-! ## Section 2: Hyperplane-Arrangement Guard Algebra & Zaslavsky ROBDD Compression -/

section HyperplaneGuardAlgebra

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Complement of the finite affine hyperplane arrangement `{⟨w_i, x⟩ + b_i = 0}_{i < m}` in `E`. -/
abbrev HyperplaneComplement {m : ℕ} (w : Fin m → E) (b : Fin m → ℝ) : Type _ :=
  {x : E // ∀ i : Fin m, inner ℝ (w i) x + b i ≠ 0}

/-- Exact strict sign profile of a point in `HyperplaneComplement w b`. -/
noncomputable def signProfile {m : ℕ} (w : Fin m → E) (b : Fin m → ℝ)
    (x : HyperplaneComplement w b) : Fin m → Bool :=
  fun i => @decide (0 < inner ℝ (w i) x.1 + b i) (Classical.propDecidable _)

/-- Pullback bounded-lattice homomorphism from Boolean functions on `Fin m → Bool` to subsets of
`HyperplaneComplement w b`. -/
noncomputable def signPreimageHom {m : ℕ} (w : Fin m → E) (b : Fin m → ℝ) :
    BoundedLatticeHom (Set (Fin m → Bool)) (Set (HyperplaneComplement w b)) where
  toFun S := signProfile w b ⁻¹' S
  map_sup' _ _ := rfl
  map_inf' _ _ := rfl
  map_top' := rfl
  map_bot' := rfl

/-- The concrete Boolean guard algebra generated by the `m` affine hyperplane sign predicates on
`HyperplaneComplement w b`. -/
noncomputable def hyperplaneGuardAlgebra {m : ℕ} (w : Fin m → E) (b : Fin m → ℝ) :
    ConcreteGuardAlgebra (HyperplaneComplement w b) :=
  (⊤ : BooleanSubalgebra (Set (Fin m → Bool))).map (signPreimageHom w b)

/-- Every hyperplane-arrangement guard algebra is finite (image of the finite algebra
`Set (Fin m → Bool)`). -/
instance hyperplaneGuardAlgebra_finite {m : ℕ} (w : Fin m → E) (b : Fin m → ℝ) :
    Finite (hyperplaneGuardAlgebra w b) :=
  Finite.Set.subset (Set.range (signPreimageHom w b)) fun _ ⟨S, _, hS⟩ => ⟨S, hS⟩

/-- Two points of `HyperplaneComplement w b` are guard-equivalent under `hyperplaneGuardAlgebra w b`
if and only if they share the exact same sign profile `signProfile w b`. -/
theorem hyperplaneGuardRel_iff_signProfile_eq {m : ℕ} (w : Fin m → E) (b : Fin m → ℝ)
    (x y : HyperplaneComplement w b) :
    GuardRel (hyperplaneGuardAlgebra w b) x y ↔ signProfile w b x = signProfile w b y := by
  constructor
  · intro h
    let U : hyperplaneGuardAlgebra w b :=
      ⟨signPreimageHom w b {signProfile w b x}, ⟨{signProfile w b x}, trivial, rfl⟩⟩
    have hxU : x ∈ (U : Set (HyperplaneComplement w b)) := rfl
    have hyU : y ∈ (U : Set (HyperplaneComplement w b)) := (h U).1 hxU
    exact (Set.mem_singleton_iff.mp hyU).symm
  · intro hxy U
    rcases U.2 with ⟨S, _, hS⟩
    have hmem : ∀ z : HyperplaneComplement w b,
        z ∈ (U : Set (HyperplaneComplement w b)) ↔ signProfile w b z ∈ S := fun z => by
      change z ∈ (U : Set (HyperplaneComplement w b)) ↔ z ∈ signPreimageHom w b S
      rw [hS]
    rw [hmem x, hmem y, hxy]

/-- Canonical bijection between the realized guard quotient of `hyperplaneGuardAlgebra w b` and
the realized range of `signProfile w b`. -/
noncomputable def hyperplaneGuardQuotient_equiv_signProfileRange {m : ℕ}
    (w : Fin m → E) (b : Fin m → ℝ) :
    GuardQuotient (hyperplaneGuardAlgebra w b) ≃ Set.range (signProfile w b) where
  toFun := Quotient.lift (fun x => ⟨signProfile w b x, x, rfl⟩)
    (fun x y h => Subtype.ext ((hyperplaneGuardRel_iff_signProfile_eq w b x y).1 h))
  invFun σ := guardQuotientMap (hyperplaneGuardAlgebra w b) σ.2.choose
  left_inv q := by
    induction q using Quotient.inductionOn with
    | _ x =>
      exact Quotient.sound ((hyperplaneGuardRel_iff_signProfile_eq w b _ x).2
        (Exists.choose_spec (⟨x, rfl⟩ : signProfile w b x ∈ Set.range (signProfile w b))))
  right_inv σ := Subtype.ext σ.2.choose_spec

/-- Strict sign inequalities characterized by `signProfile w b`. -/
theorem signProfile_strict_ineq {m : ℕ} (w : Fin m → E) (b : Fin m → ℝ)
    (x : HyperplaneComplement w b) (i : Fin m) :
    if signProfile w b x i then 0 < inner ℝ (w i) x.1 + b i
    else inner ℝ (w i) x.1 + b i < 0 := by
  classical
  unfold signProfile
  by_cases h : 0 < inner ℝ (w i) x.1 + b i
  · simp [h]
  · simp only [h, decide_false, Bool.false_eq_true, ↓reduceIte]
    exact lt_of_le_of_ne (not_lt.mp h) (x.2 i)

/-- **Stone–Zaslavsky Compression Law (Part 1: Stone-Quotient Cardinality Collapse):**
The Stone spectrum of `hyperplaneGuardAlgebra w b` has the exact same cardinality as its realized
guard quotient. -/
theorem hyperplaneGuard_card_stoneSpectrum_eq_card_quotient [FiniteDimensional ℝ E] {m : ℕ}
    (w : Fin m → E) (b : Fin m → ℝ) :
    Nat.card (StoneSpectrum (hyperplaneGuardAlgebra w b)) =
      Nat.card (GuardQuotient (hyperplaneGuardAlgebra w b)) :=
  card_stoneSpectrum_eq_card_guardQuotient (hyperplaneGuardAlgebra w b)

/-- **Stone–Zaslavsky Compression Law (Part 2: Guard-Quotient Zaslavsky Wall):**
The realized guard quotient of `hyperplaneGuardAlgebra w b` has at most
`zaslavskySum m (Module.finrank ℝ E)` chambers. -/
theorem hyperplaneGuard_card_quotient_le_zaslavsky [FiniteDimensional ℝ E] {m : ℕ}
    (w : Fin m → E) (b : Fin m → ℝ) :
    Nat.card (GuardQuotient (hyperplaneGuardAlgebra w b)) ≤
      zaslavskySum m (Module.finrank ℝ E) := by
  classical
  let S : Finset (Fin m → Bool) :=
    Finset.univ.filter fun σ => σ ∈ Set.range (signProfile w b)
  have hcard : Nat.card (GuardQuotient (hyperplaneGuardAlgebra w b)) = S.card := by
    calc
      Nat.card (GuardQuotient (hyperplaneGuardAlgebra w b))
          = Nat.card (Set.range (signProfile w b)) :=
        Nat.card_congr (hyperplaneGuardQuotient_equiv_signProfileRange w b)
      _ = Fintype.card {σ : Fin m → Bool // σ ∈ Set.range (signProfile w b)} :=
        Nat.card_eq_fintype_card
      _ = S.card := by
        simpa [S] using
          (Fintype.card_subtype (p := fun σ : Fin m → Bool => σ ∈ Set.range (signProfile w b)))
  rw [hcard]
  apply relu1Layer_strict_chambers_le_zaslavsky w b S
  intro σ hσ
  obtain ⟨x, rfl⟩ := (Finset.mem_filter.mp hσ).2
  exact ⟨x.1, fun i => signProfile_strict_ineq w b x i⟩

/-- **Stone–Zaslavsky Compression Law (Part 3: Stone-Spectrum Zaslavsky Wall):**
The Stone spectrum of `hyperplaneGuardAlgebra w b` has cardinality at most
`zaslavskySum m (Module.finrank ℝ E)`. -/
theorem hyperplaneGuard_card_stoneSpectrum_le_zaslavsky [FiniteDimensional ℝ E] {m : ℕ}
    (w : Fin m → E) (b : Fin m → ℝ) :
    Nat.card (StoneSpectrum (hyperplaneGuardAlgebra w b)) ≤
      zaslavskySum m (Module.finrank ℝ E) := by
  rw [hyperplaneGuard_card_stoneSpectrum_eq_card_quotient]
  exact hyperplaneGuard_card_quotient_le_zaslavsky w b

/-- **Stone–Zaslavsky Compression Law (Part 4: Exact ROBDD Powerset Size):**
The Boolean algebra `hyperplaneGuardAlgebra w b` has exact cardinality
`2 ^ Nat.card (GuardQuotient (hyperplaneGuardAlgebra w b))`. -/
theorem hyperplaneGuard_card_algebra_eq_two_pow_quotient [FiniteDimensional ℝ E] {m : ℕ}
    (w : Fin m → E) (b : Fin m → ℝ) :
    Nat.card (hyperplaneGuardAlgebra w b) =
      2 ^ Nat.card (GuardQuotient (hyperplaneGuardAlgebra w b)) :=
  card_concreteGuardAlgebra_eq_two_pow_card_guardQuotient (hyperplaneGuardAlgebra w b)

/-- **Stone–Zaslavsky Compression Law (Part 5: Polyhedral ROBDD Compression Wall):**
The number of distinct guard predicates in `hyperplaneGuardAlgebra w b` is compressed from `2 ^ 2^m`
to at most `2 ^ zaslavskySum m (Module.finrank ℝ E)`. -/
theorem hyperplaneGuard_card_algebra_le_two_pow_zaslavsky [FiniteDimensional ℝ E] {m : ℕ}
    (w : Fin m → E) (b : Fin m → ℝ) :
    Nat.card (hyperplaneGuardAlgebra w b) ≤
      2 ^ zaslavskySum m (Module.finrank ℝ E) := by
  rw [hyperplaneGuard_card_algebra_eq_two_pow_quotient]
  exact Nat.pow_le_pow_right (by norm_num) (hyperplaneGuard_card_quotient_le_zaslavsky w b)

end HyperplaneGuardAlgebra

/-! ## Section 3: Clopen-Atom `π₀` Bijection (`LerayPi0Bijection` Bridge) -/

section ClopenPi0Bijection

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Membership in the canonical `classCell` of `guardQuotientMap _ x₀` is exact equality of
`signProfile w b`. -/
theorem mem_classCell_hyperplaneGuard_iff_signProfile_eq {m : ℕ}
    (w : Fin m → E) (b : Fin m → ℝ) (x₀ y : HyperplaneComplement w b) :
    y ∈ (classCell (hyperplaneGuardAlgebra w b)
        (guardQuotientMap (hyperplaneGuardAlgebra w b) x₀) : Set (HyperplaneComplement w b)) ↔
      signProfile w b y = signProfile w b x₀ := by
  rw [mem_classCell_iff]
  constructor
  · intro h
    exact (hyperplaneGuardRel_iff_signProfile_eq w b y x₀).1 (Quotient.exact h)
  · intro h
    exact Quotient.sound ((hyperplaneGuardRel_iff_signProfile_eq w b y x₀).2 h)

/-- Membership in `classCell` of `guardQuotientMap _ x₀` is equivalent to satisfying the `m`
strict linear inequalities determined by `signProfile w b x₀`. -/
theorem mem_classCell_hyperplaneGuard_iff_strict_signs {m : ℕ}
    (w : Fin m → E) (b : Fin m → ℝ) (x₀ y : HyperplaneComplement w b) :
    y ∈ (classCell (hyperplaneGuardAlgebra w b)
        (guardQuotientMap (hyperplaneGuardAlgebra w b) x₀) : Set (HyperplaneComplement w b)) ↔
      ∀ i : Fin m, if signProfile w b x₀ i then 0 < inner ℝ (w i) y.1 + b i
        else inner ℝ (w i) y.1 + b i < 0 := by
  rw [mem_classCell_hyperplaneGuard_iff_signProfile_eq]
  constructor
  · intro h i
    rw [← h]
    exact signProfile_strict_ineq w b y i
  · intro h
    funext i
    have hi := h i
    cases hs : signProfile w b x₀ i
    · simp only [hs, Bool.false_eq_true, ↓reduceIte] at hi
      simp [signProfile, not_lt.mpr hi.le]
    · simp only [hs, ↓reduceIte] at hi
      simp [signProfile, hi]

/-- Every canonical `classCell` of `hyperplaneGuardAlgebra w b` is open in
`HyperplaneComplement w b`. -/
theorem classCell_hyperplaneGuard_isOpen {m : ℕ} (w : Fin m → E) (b : Fin m → ℝ)
    (q : GuardQuotient (hyperplaneGuardAlgebra w b)) :
    IsOpen (classCell (hyperplaneGuardAlgebra w b) q : Set (HyperplaneComplement w b)) := by
  induction q using Quotient.inductionOn with
  | _ x₀ =>
    change IsOpen (classCell (hyperplaneGuardAlgebra w b)
      (guardQuotientMap (hyperplaneGuardAlgebra w b) x₀) : Set (HyperplaneComplement w b))
    have heq :
        (classCell (hyperplaneGuardAlgebra w b)
            (guardQuotientMap (hyperplaneGuardAlgebra w b) x₀) : Set (HyperplaneComplement w b)) =
          ⋂ i : Fin m, {y : HyperplaneComplement w b |
            if signProfile w b x₀ i then 0 < inner ℝ (w i) y.1 + b i
            else inner ℝ (w i) y.1 + b i < 0} := by
      ext y
      simp only [Set.mem_iInter, Set.mem_setOf_eq]
      exact mem_classCell_hyperplaneGuard_iff_strict_signs w b x₀ y
    rw [heq]
    apply isOpen_iInter_of_finite
    intro i
    have hcont : Continuous (fun y : HyperplaneComplement w b => inner ℝ (w i) y.1 + b i) :=
      (continuous_const.inner continuous_subtype_val).add continuous_const
    cases hs : signProfile w b x₀ i
    · simpa [hs, Set.preimage, Set.Iio] using isOpen_Iio.preimage hcont
    · simpa [hs, Set.preimage, Set.Ioi] using isOpen_Ioi.preimage hcont

/-- Every guard `U : hyperplaneGuardAlgebra w b` decomposes as the disjoint union of the
canonical `classCell`s belonging to its quotient representation. -/
theorem hyperplaneGuard_eq_iUnion_classCell {m : ℕ} (w : Fin m → E) (b : Fin m → ℝ)
    (U : hyperplaneGuardAlgebra w b) :
    coverUnion (fun q : {q : GuardQuotient (hyperplaneGuardAlgebra w b) //
        quotientMembership (hyperplaneGuardAlgebra w b) U q} =>
      (classCell (hyperplaneGuardAlgebra w b) q.1 : Set (HyperplaneComplement w b))) =
      (U : Set (HyperplaneComplement w b)) := by
  ext x
  simp only [coverUnion, Set.mem_iUnion, Subtype.exists]
  constructor
  · rintro ⟨q, hqU, hxq⟩
    have hqx : guardQuotientMap (hyperplaneGuardAlgebra w b) x = q :=
      (mem_classCell_iff (hyperplaneGuardAlgebra w b) q x).1 hxq
    rw [← hqx] at hqU
    exact (quotientMembership_mk (hyperplaneGuardAlgebra w b) U x).1 hqU
  · intro hxU
    refine ⟨guardQuotientMap (hyperplaneGuardAlgebra w b) x,
      (quotientMembership_mk (hyperplaneGuardAlgebra w b) U x).2 hxU,
      mem_own_classCell (hyperplaneGuardAlgebra w b) x⟩

/-- Every guard element `U : hyperplaneGuardAlgebra w b` is open in `HyperplaneComplement w b`. -/
theorem hyperplaneGuard_isOpen {m : ℕ} (w : Fin m → E) (b : Fin m → ℝ)
    (U : hyperplaneGuardAlgebra w b) :
    IsOpen (U : Set (HyperplaneComplement w b)) := by
  rw [← hyperplaneGuard_eq_iUnion_classCell w b U]
  exact isOpen_iUnion fun q => classCell_hyperplaneGuard_isOpen w b q.1

/-- Every guard element `U : hyperplaneGuardAlgebra w b` is clopen in `HyperplaneComplement w b`. -/
theorem hyperplaneGuard_isClopen {m : ℕ} (w : Fin m → E) (b : Fin m → ℝ)
    (U : hyperplaneGuardAlgebra w b) :
    IsClopen (U : Set (HyperplaneComplement w b)) :=
  ⟨by
      have hcompl : ((Uᶜ : hyperplaneGuardAlgebra w b) : Set (HyperplaneComplement w b)) =
          (U : Set (HyperplaneComplement w b))ᶜ := rfl
      have hopen : IsOpen ((U : Set (HyperplaneComplement w b))ᶜ) := by
        rw [← hcompl]
        exact hyperplaneGuard_isOpen w b Uᶜ
      simpa [compl_compl] using hopen.isClosed_compl,
   hyperplaneGuard_isOpen w b U⟩

/-- Every canonical `classCell` of `hyperplaneGuardAlgebra w b` is clopen in
`HyperplaneComplement w b`. -/
theorem classCell_hyperplaneGuard_isClopen {m : ℕ} (w : Fin m → E) (b : Fin m → ℝ)
    (q : GuardQuotient (hyperplaneGuardAlgebra w b)) :
    IsClopen (classCell (hyperplaneGuardAlgebra w b) q : Set (HyperplaneComplement w b)) :=
  hyperplaneGuard_isClopen w b (classCell (hyperplaneGuardAlgebra w b) q)

/-- Every canonical `classCell` of `hyperplaneGuardAlgebra w b` is path-connected via straight-line
convex segments inside `HyperplaneComplement w b`. -/
theorem classCell_hyperplaneGuard_isPathConnected {m : ℕ} (w : Fin m → E) (b : Fin m → ℝ)
    (q : GuardQuotient (hyperplaneGuardAlgebra w b)) :
    IsPathConnected (classCell (hyperplaneGuardAlgebra w b) q : Set (HyperplaneComplement w b)) := by
  induction q using Quotient.inductionOn with
  | _ x₀ =>
    refine ⟨x₀, mem_own_classCell (hyperplaneGuardAlgebra w b) x₀, fun y hy => ?_⟩
    have hx₀_signs : ∀ i : Fin m,
        if signProfile w b x₀ i then 0 < inner ℝ (w i) x₀.1 + b i
        else inner ℝ (w i) x₀.1 + b i < 0 := fun i => signProfile_strict_ineq w b x₀ i
    have hy_signs : ∀ i : Fin m,
        if signProfile w b x₀ i then 0 < inner ℝ (w i) y.1 + b i
        else inner ℝ (w i) y.1 + b i < 0 :=
      (mem_classCell_hyperplaneGuard_iff_strict_signs w b x₀ y).1 hy
    let segE : unitInterval → E := fun t => (1 - (t : ℝ)) • x₀.1 + (t : ℝ) • y.1
    have hseg_signs : ∀ (t : unitInterval) (i : Fin m),
        if signProfile w b x₀ i then 0 < inner ℝ (w i) (segE t) + b i
        else inner ℝ (w i) (segE t) + b i < 0 := by
      intro t i
      have ht0 : 0 ≤ (t : ℝ) := t.2.1
      have ht1 : 0 ≤ 1 - (t : ℝ) := sub_nonneg.mpr t.2.2
      have hlin : inner ℝ (w i) (segE t) + b i =
          (1 - (t : ℝ)) * (inner ℝ (w i) x₀.1 + b i) +
            (t : ℝ) * (inner ℝ (w i) y.1 + b i) := by
        dsimp only [segE]
        rw [inner_add_right, real_inner_smul_right, real_inner_smul_right]
        ring
      have hxi := hx₀_signs i
      have hyi := hy_signs i
      cases hs : signProfile w b x₀ i
      · simp only [hs, Bool.false_eq_true, ↓reduceIte] at hxi hyi ⊢
        rw [hlin]
        rcases eq_or_lt_of_le ht0 with ht0eq | ht0pos
        · rw [← ht0eq]; linarith
        · nlinarith
      · simp only [hs, ↓reduceIte] at hxi hyi ⊢
        rw [hlin]
        rcases eq_or_lt_of_le ht0 with ht0eq | ht0pos
        · rw [← ht0eq]; linarith
        · nlinarith
    have hseg_ne : ∀ (t : unitInterval) (i : Fin m), inner ℝ (w i) (segE t) + b i ≠ 0 := by
      intro t i
      have hti := hseg_signs t i
      cases hs : signProfile w b x₀ i <;> simp only [hs, Bool.false_eq_true, ↓reduceIte] at hti
      · exact hti.ne
      · exact hti.ne'
    let γ : Path x₀ y :=
      { toFun := fun t => ⟨segE t, hseg_ne t⟩
        continuous_toFun := by
          refine Continuous.subtype_mk ?_ _
          exact ((continuous_const.sub continuous_subtype_val).smul continuous_const).add
            (continuous_subtype_val.smul continuous_const)
        source' := Subtype.ext (by simp [segE])
        target' := Subtype.ext (by simp [segE]) }
    refine ⟨γ, fun t => ?_⟩
    exact (mem_classCell_hyperplaneGuard_iff_strict_signs w b x₀ (γ t)).2 (hseg_signs t)

/-- **Clopen-Atom `π₀` Bijection (`hyperplaneGuard_representation_equiv_pathComponents`):**
For every guard `U : hyperplaneGuardAlgebra w b`, the set of realized quotient atoms contained
in `U` is canonically in bijection with the topological path components `Quot (PathRel U)`. -/
noncomputable def hyperplaneGuard_representation_equiv_pathComponents {m : ℕ}
    (w : Fin m → E) (b : Fin m → ℝ) (U : hyperplaneGuardAlgebra w b) :
    {q : GuardQuotient (hyperplaneGuardAlgebra w b) //
      quotientMembership (hyperplaneGuardAlgebra w b) U q} ≃
      Quot (PathRel (U : Set (HyperplaneComplement w b))) := by
  let B := hyperplaneGuardAlgebra w b
  let I := {q : GuardQuotient B // quotientMembership B U q}
  let C : I → Set (HyperplaneComplement w b) :=
    fun q => (classCell B q.1 : Set (HyperplaneComplement w b))
  have hcoverRel_eq : ∀ q₁ q₂ : I, CoverRel C q₁ q₂ → q₁ = q₂ := by
    intro q₁ q₂ hrel
    induction hrel with
    | refl => rfl
    | @tail a c _ hac ih =>
      rcases hac with ⟨z, hza, hzc⟩
      exact ih.trans (Subtype.ext (classCell_membership_unique B hza hzc))
  let eQuot : I ≃ Quot (CoverRel C) :=
    { toFun := Quot.mk (CoverRel C)
      invFun := Quot.lift id (fun _ _ h => hcoverRel_eq _ _ h)
      left_inv := fun _ => rfl
      right_inv := fun q => Quot.inductionOn q fun _ => rfl }
  have hne : ∀ q : I, (C q).Nonempty := fun q => classCell_nonempty B q.1
  have hopen : ∀ q : I, IsOpen (C q) := fun q => classCell_hyperplaneGuard_isOpen w b q.1
  have hpc : ∀ q : I, IsPathConnected (C q) :=
    fun q => classCell_hyperplaneGuard_isPathConnected w b q.1
  have hunion : coverUnion C = (U : Set (HyperplaneComplement w b)) :=
    hyperplaneGuard_eq_iUnion_classCell w b U
  exact eQuot.trans
    ((open_cover_components_equiv_pathComponents C hne hopen hpc).trans
      (Equiv.cast (by rw [hunion])))

/-- Exact path-component count of any guard `U : hyperplaneGuardAlgebra w b`: the number of
topological path components of `U` equals the number of guard-quotient atoms inside `U`. -/
theorem hyperplaneGuard_card_pathComponents_eq_card_atoms {m : ℕ}
    (w : Fin m → E) (b : Fin m → ℝ) (U : hyperplaneGuardAlgebra w b) :
    Nat.card (Quot (PathRel (U : Set (HyperplaneComplement w b)))) =
      Nat.card {q : GuardQuotient (hyperplaneGuardAlgebra w b) //
        quotientMembership (hyperplaneGuardAlgebra w b) U q} :=
  (Nat.card_congr (hyperplaneGuard_representation_equiv_pathComponents w b U)).symm

/-- Topological path components of the full hyperplane complement `⊤ : hyperplaneGuardAlgebra w b`
are bounded by `zaslavskySum m (Module.finrank ℝ E)`. -/
theorem hyperplaneGuard_top_card_pathComponents_le_zaslavsky [FiniteDimensional ℝ E] {m : ℕ}
    (w : Fin m → E) (b : Fin m → ℝ) :
    Nat.card (Quot (PathRel ((⊤ : hyperplaneGuardAlgebra w b) : Set (HyperplaneComplement w b)))) ≤
      zaslavskySum m (Module.finrank ℝ E) := by
  let B := hyperplaneGuardAlgebra w b
  have htop : {q : GuardQuotient B // quotientMembership B ⊤ q} ≃ GuardQuotient B :=
    { toFun := Subtype.val
      invFun := fun q => ⟨q, by
        induction q using Quotient.inductionOn with
        | _ x => exact trivial⟩
      left_inv := fun _ => Subtype.ext rfl
      right_inv := fun _ => rfl }
  rw [hyperplaneGuard_card_pathComponents_eq_card_atoms w b ⊤, Nat.card_congr htop]
  exact hyperplaneGuard_card_quotient_le_zaslavsky w b

end ClopenPi0Bijection

/-! ## Section 4: Chamberwise-Affine Submodule & Finite-Atom Patching (`FiniteAtomPatching` Bridge) -/

section ChamberwiseAffinePatching

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Functions on `HyperplaneComplement w b` that are affine on every canonical hyperplane chamber
`classCell (hyperplaneGuardAlgebra w b) q`. -/
noncomputable def ChamberwiseAffineSubmodule {m : ℕ} (w : Fin m → E) (b : Fin m → ℝ) :
    Submodule ℝ (HyperplaneComplement w b → ℝ) where
  carrier := {f | ∀ q : GuardQuotient (hyperplaneGuardAlgebra w b),
    ∃ (c_q : ℝ) (u_q : E), ∀ x : HyperplaneComplement w b,
      x ∈ (classCell (hyperplaneGuardAlgebra w b) q : Set (HyperplaneComplement w b)) →
        f x = c_q + inner ℝ u_q x.1}
  zero_mem' := fun _ => ⟨0, 0, fun _ _ => by simp⟩
  add_mem' := fun hf hg q => by
    obtain ⟨c₁, u₁, h₁⟩ := hf q
    obtain ⟨c₂, u₂, h₂⟩ := hg q
    exact ⟨c₁ + c₂, u₁ + u₂, fun x hx => by
      simp [h₁ x hx, h₂ x hx, inner_add_left]
      ring⟩
  smul_mem' := fun r f hf q => by
    obtain ⟨c₁, u₁, h₁⟩ := hf q
    exact ⟨r * c₁, r • u₁, fun x hx => by
      simp [h₁ x hx, real_inner_smul_left]
      ring⟩

/-- Pointwise indicator mask action of `hyperplaneGuardAlgebra w b` on real-valued functions over
`HyperplaneComplement w b`. -/
noncomputable def hyperplaneIndicatorMask {m : ℕ} (w : Fin m → E) (b : Fin m → ℝ) :
    BooleanMaskAction (hyperplaneGuardAlgebra w b) ℝ where
  mask U f x := by
    classical
    exact if x ∈ (U : Set (HyperplaneComplement w b)) then f x else 0
  on_guard U f x hx := by
    classical
    simp [hx]
  off_guard U f x hx := by
    classical
    simp [hx]

/-- `ChamberwiseAffineSubmodule w b` is closed under every Boolean guard mask from
`hyperplaneGuardAlgebra w b` because every canonical atom `classCell` lies wholly inside or wholly
outside any guard `U`. -/
theorem chamberwiseAffineSubmodule_maskStable {m : ℕ} (w : Fin m → E) (b : Fin m → ℝ) :
    MaskStable (hyperplaneIndicatorMask w b) (ChamberwiseAffineSubmodule w b).toAddSubmonoid := by
  intro U f hf q
  let B := hyperplaneGuardAlgebra w b
  by_cases hq : quotientMembership B U q
  · obtain ⟨c_q, u_q, haff⟩ := hf q
    refine ⟨c_q, u_q, fun x hx => ?_⟩
    have hxU : x ∈ (U : Set (HyperplaneComplement w b)) := by
      have hqx : guardQuotientMap B x = q := (mem_classCell_iff B q x).1 hx
      rw [← hqx] at hq
      exact (quotientMembership_mk B U x).1 hq
    rw [(hyperplaneIndicatorMask w b).on_guard U f x hxU]
    exact haff x hx
  · refine ⟨0, 0, fun x hx => ?_⟩
    have hxNotU : x ∉ (U : Set (HyperplaneComplement w b)) := by
      intro hxU
      have hqx : guardQuotientMap B x = q := (mem_classCell_iff B q x).1 hx
      have : quotientMembership B U q := hqx ▸ (quotientMembership_mk B U x).2 hxU
      exact hq this
    rw [(hyperplaneIndicatorMask w b).off_guard U f x hxNotU]
    simp

/-- **Chamberwise-Affine Finite-Atom Patching Equalizer:**
A function `f : HyperplaneComplement w b → ℝ` is globally chamberwise-affine if and only if on
every chart of any finite guard cover `chart`, `f` agrees with some chamberwise-affine function. -/
theorem hyperplaneGuard_chamberwiseAffine_iff_locallyExtendable
    {m : ℕ} {ι : Type*} [Fintype ι] (w : Fin m → E) (b : Fin m → ℝ)
    (chart : ι → hyperplaneGuardAlgebra w b)
    (hcover : GuardCover (hyperplaneGuardAlgebra w b) chart)
    (f : HyperplaneComplement w b → ℝ) :
    f ∈ ChamberwiseAffineSubmodule w b ↔
      ∀ i : ι, ∃ g ∈ ChamberwiseAffineSubmodule w b,
        Set.EqOn g f (chart i : Set (HyperplaneComplement w b)) :=
  submodule_mem_iff_locallyExtendable (hyperplaneGuardAlgebra w b)
    (hyperplaneIndicatorMask w b) (ChamberwiseAffineSubmodule w b)
    (chamberwiseAffineSubmodule_maskStable w b) chart hcover f

/-- Every 1-hidden-layer ReLU network `relu1Layer c u a b w` restricted to `HyperplaneComplement w b`
belongs to `ChamberwiseAffineSubmodule w b`. -/
theorem relu1Layer_mem_chamberwiseAffineSubmodule {m : ℕ}
    (c : ℝ) (u : E) (a b : Fin m → ℝ) (w : Fin m → E) :
    (fun x : HyperplaneComplement w b => relu1Layer c u a b w x.1) ∈
      ChamberwiseAffineSubmodule w b := by
  intro q
  induction q using Quotient.inductionOn with
  | _ x₀ =>
    obtain ⟨cσ, uσ, haff⟩ := relu1Layer_eq_affine_on_signCell c u a b w (signProfile w b x₀)
    refine ⟨cσ, uσ, fun x hx => haff x.1 fun i => ?_⟩
    have hi := (mem_classCell_hyperplaneGuard_iff_strict_signs w b x₀ x).1 hx i
    cases hs : signProfile w b x₀ i <;> simp only [hs, Bool.false_eq_true, ↓reduceIte] at hi ⊢
    · exact hi.le
    · exact hi.le

end ChamberwiseAffinePatching

/-! ## Section 5: Non-Vacuity Attainment & Strict Polyhedral Compression Witnesses -/

section ConcreteWitnesses

/-- Coordinate hyperplane normals `e_0, …, e_{d-1}` in `EuclideanSpace ℝ (Fin d)`. -/
noncomputable def orthCoordNormals (d : ℕ) : Fin d → EuclideanSpace ℝ (Fin d) :=
  fun i => EuclideanSpace.single i 1

/-- **Attainment Witness (`m = d`):** `d` orthogonal coordinate hyperplanes through the origin in
`EuclideanSpace ℝ (Fin d)` realize all `2 ^ d` sign profiles, attaining `Nat.card (GuardQuotient B) = 2 ^ d`. -/
theorem orthCoord_hyperplaneGuard_card_quotient (d : ℕ) :
    Nat.card (GuardQuotient (hyperplaneGuardAlgebra (orthCoordNormals d) (fun _ => (0 : ℝ)))) =
      2 ^ d := by
  classical
  have hsurj : Function.Surjective
      (signProfile (orthCoordNormals d) (fun _ => (0 : ℝ))) := by
    intro σ
    let v : EuclideanSpace ℝ (Fin d) :=
      (EuclideanSpace.equiv (Fin d) ℝ).symm fun i => if σ i then (1 : ℝ) else (-1 : ℝ)
    have hinner : ∀ i : Fin d,
        inner ℝ (orthCoordNormals d i) v + 0 = if σ i then (1 : ℝ) else (-1 : ℝ) := by
      intro i
      rw [add_zero, orthCoordNormals, EuclideanSpace.inner_single_left]
      simp [v]
    have hne : ∀ i : Fin d, inner ℝ (orthCoordNormals d i) v + 0 ≠ 0 := by
      intro i
      rw [hinner i]
      cases σ i <;> norm_num
    refine ⟨⟨v, hne⟩, funext fun i => ?_⟩
    unfold signProfile
    rw [hinner i]
    cases hs : σ i <;> simp
  have hrange : Set.range (signProfile (orthCoordNormals d) (fun _ => (0 : ℝ))) = Set.univ :=
    Set.range_eq_univ.mpr hsurj
  calc
    Nat.card (GuardQuotient (hyperplaneGuardAlgebra (orthCoordNormals d) (fun _ => (0 : ℝ))))
        = Nat.card (Set.range (signProfile (orthCoordNormals d) (fun _ => (0 : ℝ)))) :=
      Nat.card_congr (hyperplaneGuardQuotient_equiv_signProfileRange _ _)
    _ = Nat.card (Fin d → Bool) := by
      rw [hrange]
      exact Nat.card_congr (Equiv.Set.univ (Fin d → Bool))
    _ = 2 ^ d := by
      rw [Nat.card_eq_fintype_card, Fintype.card_fun, Fintype.card_bool, Fintype.card_fin]

/-- Two distinct point hyperplanes (`x - 1 = 0` and `x + 1 = 0`) on `ℝ` (`m = 2, d = 1`). -/
def lineTwoPointNormals : Fin 2 → ℝ := fun _ => 1

/-- Offsets `(-1, 1)` for the two-point arrangement on `ℝ` (`x - 1 = 0` and `x + 1 = 0`). -/
def lineTwoPointBiases : Fin 2 → ℝ := ![-1, 1]

private lemma lineTwoPoint_signProfile_range :
    Set.range (signProfile lineTwoPointNormals lineTwoPointBiases) =
      {![false, false], ![false, true], ![true, true]} := by
  ext σ
  constructor
  · rintro ⟨x, rfl⟩
    have h0 := signProfile_strict_ineq lineTwoPointNormals lineTwoPointBiases x 0
    have h1 := signProfile_strict_ineq lineTwoPointNormals lineTwoPointBiases x 1
    cases hs0 : signProfile lineTwoPointNormals lineTwoPointBiases x 0 <;>
      cases hs1 : signProfile lineTwoPointNormals lineTwoPointBiases x 1
    · left
      ext i; fin_cases i <;> simp [hs0, hs1]
    · right; left
      ext i; fin_cases i <;> simp [hs0, hs1]
    · rw [hs0] at h0
      rw [hs1] at h1
      simp only [Bool.false_eq_true, ↓reduceIte, lineTwoPointNormals,
        lineTwoPointBiases, Matrix.cons_val_zero, Matrix.cons_val_one, RCLike.inner_apply,
        conj_trivial, mul_one] at h0 h1
      linarith
    · right; right
      ext i; fin_cases i <;> simp [hs0, hs1]
  · intro hσ
    rcases hσ with rfl | rfl | rfl
    · refine ⟨⟨-2, fun i => by
        fin_cases i <;>
          simp [lineTwoPointNormals, lineTwoPointBiases, RCLike.inner_apply] <;> norm_num⟩, ?_⟩
      ext i; fin_cases i <;>
        (simp [signProfile, lineTwoPointNormals, lineTwoPointBiases]; try norm_num)
    · refine ⟨⟨0, fun i => by
        fin_cases i <;>
          simp [lineTwoPointNormals, lineTwoPointBiases, RCLike.inner_apply]⟩, ?_⟩
      ext i; fin_cases i <;>
        simp [signProfile, lineTwoPointNormals, lineTwoPointBiases]
    · refine ⟨⟨2, fun i => by
        fin_cases i <;>
          simp [lineTwoPointNormals, lineTwoPointBiases, RCLike.inner_apply] <;> norm_num⟩, ?_⟩
      ext i; fin_cases i <;>
        (simp [signProfile, lineTwoPointNormals, lineTwoPointBiases]; try norm_num)

/-- **Strict Polyhedral Compression Witness (Quotient, `m = 2, d = 1`):**
Two distinct points on `ℝ` realize exactly `3 = zaslavskySum 2 1 < 2 ^ 2` chambers because the
contradictory sign profile `(x > 1, x < -1)` is unrealizable. -/
theorem lineTwoPoint_card_quotient_eq_three :
    Nat.card (GuardQuotient (hyperplaneGuardAlgebra lineTwoPointNormals lineTwoPointBiases)) = 3 := by
  classical
  have h1 :
      Nat.card (GuardQuotient (hyperplaneGuardAlgebra lineTwoPointNormals lineTwoPointBiases)) =
        Nat.card (Set.range (signProfile lineTwoPointNormals lineTwoPointBiases)) :=
    Nat.card_congr (hyperplaneGuardQuotient_equiv_signProfileRange _ _)
  rw [h1, lineTwoPoint_signProfile_range]
  have hset :
      ({![false, false], ![false, true], ![true, true]} : Set (Fin 2 → Bool)) =
        (({![false, false], ![false, true], ![true, true]} : Finset (Fin 2 → Bool)) :
          Set (Fin 2 → Bool)) := by
    simp
  rw [hset, Nat.card_coe_set_eq, Set.ncard_coe_finset]
  decide

/-- **Strict Polyhedral Compression Witness (ROBDD Algebra, `m = 2, d = 1`):**
The concrete guard algebra for two points on `ℝ` has exactly `2 ^ 3 = 8 < 16 = 2 ^ (2 ^ 2)`
distinct Boolean predicates. -/
theorem lineTwoPoint_card_algebra_eq_eight :
    Nat.card (hyperplaneGuardAlgebra lineTwoPointNormals lineTwoPointBiases) = 8 := by
  rw [hyperplaneGuard_card_algebra_eq_two_pow_quotient, lineTwoPoint_card_quotient_eq_three]
  norm_num

end ConcreteWitnesses

end

end AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall
