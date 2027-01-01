import Mathlib
import AtlasWhitebox.RDT.DecisionTopologyNerve
import AtlasWhitebox.RDT.HigherHomologyRDTBettiWall

/-!
# Simplicial Nerve `f`-Vector & Euler Characteristic `χ(N)` Bridge

Sub-module of `AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall` defining finite Čech-nerve
`f`-vectors and Euler characteristic `χ(N) = ∑_k (-1)^k f_k`, and proving cone (`χ = 1`),
hollow `n`-cycle (`χ = 0`), disjoint-island (`χ = β₀`), disjoint-union additivity, and
homeomorphism / contractive residual-stack invariance.
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall

open scoped BigOperators
open Finset
open AtlasWhitebox.RDT.DecisionTopologyNerve
open AtlasWhitebox.RDT.HigherHomologyRDTBettiWall
open AtlasWhitebox.SwiGLU.ResidualBiLipschitzInvertibility

noncomputable section

section SimplicialNerveEulerCharacteristic

/-- The finset of `k`-simplices (`(k + 1)`-element subsets with nonempty intersection) in the Čech
nerve of a finite cover `U : ι → Set X`. -/
def nerveSimplices {X ι : Type*} [Fintype ι] [DecidableEq ι] (U : ι → Set X) (k : ℕ) :
    Finset (Finset ι) :=
  @Finset.filter (Finset ι) (fun S => S.card = k + 1 ∧ CechSimplex U S) (Classical.decPred _)
    Finset.univ

private theorem mem_nerveSimplices_iff {X ι : Type*} [Fintype ι] [DecidableEq ι]
    {U : ι → Set X} {k : ℕ} {S : Finset ι} :
    S ∈ nerveSimplices U k ↔ S.card = k + 1 ∧ CechSimplex U S := by
  simp [nerveSimplices]

/-- The finset of all nonempty simplices in the Čech nerve of a finite cover `U : ι → Set X`. -/
def nerveNonemptySimplices {X ι : Type*} [Fintype ι] [DecidableEq ι] (U : ι → Set X) :
    Finset (Finset ι) :=
  @Finset.filter (Finset ι) (fun S => S.Nonempty ∧ CechSimplex U S) (Classical.decPred _)
    Finset.univ

private theorem mem_nerveNonemptySimplices_iff {X ι : Type*} [Fintype ι] [DecidableEq ι]
    {U : ι → Set X} {S : Finset ι} :
    S ∈ nerveNonemptySimplices U ↔ S.Nonempty ∧ CechSimplex U S := by
  simp [nerveNonemptySimplices]

/-- Simplicial nerve `f`-vector: `f_k(N(U)) = |{S ⊆ ι | |S| = k + 1 ∧ ⋂_{i ∈ S} U_i ≠ ∅}|`. -/
def nerveFVec {X ι : Type*} [Fintype ι] [DecidableEq ι] (U : ι → Set X) (k : ℕ) : ℕ :=
  (nerveSimplices U k).card

/-- Simplicial nerve Euler characteristic `χ(N(U)) = ∑_{k=0}^{|ι|-1} (-1)^k f_k(N(U))`. -/
def nerveEulerChar {X ι : Type*} [Fintype ι] [DecidableEq ι] (U : ι → Set X) : ℤ :=
  ∑ k ∈ Finset.range (Fintype.card ι), (-1 : ℤ) ^ k * (nerveFVec U k : ℤ)

private theorem nerveFVec_zero_eq_card {X ι : Type*} [Fintype ι] [DecidableEq ι]
    {U : ι → Set X} (hne : ∀ i : ι, (U i).Nonempty) :
    nerveFVec U 0 = Fintype.card ι := by
  classical
  unfold nerveFVec
  have hset : nerveSimplices U 0 = Finset.univ.image (fun i : ι => ({i} : Finset ι)) := by
    ext S
    simp only [mem_nerveSimplices_iff, Finset.mem_image, Finset.mem_univ, true_and]
    exact ⟨fun ⟨hc1, _⟩ => by obtain ⟨i, rfl⟩ := Finset.card_eq_one.mp hc1; exact ⟨i, rfl⟩,
      fun ⟨i, hS⟩ => hS ▸ ⟨Finset.card_singleton i, by simpa [CechSimplex] using hne i⟩⟩
  rw [hset, Finset.card_image_of_injective _ Finset.singleton_injective, Finset.card_univ]

/-- Equivalent direct sum over all nonempty Čech simplices:
`nerveEulerChar U = ∑_{S nonempty simplex} (-1)^{|S| - 1}`. -/
theorem nerveEulerChar_eq_sum_simplices {X ι : Type*} [Fintype ι] [DecidableEq ι]
    (U : ι → Set X) :
    nerveEulerChar U =
      ∑ S ∈ nerveNonemptySimplices U, (-1 : ℤ) ^ (S.card - 1) := by
  classical
  have hmaps : ∀ S ∈ nerveNonemptySimplices U, S.card - 1 ∈ Finset.range (Fintype.card ι) := fun S hS => by
    have hpos := Finset.card_pos.mpr (mem_nerveNonemptySimplices_iff.mp hS).1
    have hle := Finset.card_le_univ S
    exact Finset.mem_range.mpr (by omega)
  rw [← Finset.sum_fiberwise_of_maps_to hmaps]
  unfold nerveEulerChar nerveFVec
  refine Finset.sum_congr rfl fun k _ => ?_
  have hfilt : (nerveNonemptySimplices U).filter (fun S => S.card - 1 = k) = nerveSimplices U k := by
    ext S
    rw [Finset.mem_filter, mem_nerveNonemptySimplices_iff, mem_nerveSimplices_iff]
    exact ⟨fun ⟨⟨hne, hs⟩, hc⟩ => ⟨by have := Finset.card_pos.mpr hne; omega, hs⟩,
      fun ⟨hc, hs⟩ => ⟨⟨Finset.card_pos.mp (by omega), hs⟩, by omega⟩⟩
  rw [hfilt]
  rw [Finset.sum_congr rfl fun S hS => by rw [(mem_nerveSimplices_iff.mp hS).1, Nat.add_sub_cancel],
    Finset.sum_const, nsmul_eq_mul, mul_comm]

/-- **Contractible Simplicial Cone Theorem (`χ(Cone) = 1`):** -/
theorem nerveEulerChar_cone_one {X ι : Type*} [Fintype ι] [DecidableEq ι]
    {U : ι → Set X} (i₀ : ι) (hne : (U i₀).Nonempty)
    (hcone : ∀ S : Finset ι, CechSimplex U S → CechSimplex U (insert i₀ S)) :
    nerveEulerChar U = 1 := by
  classical
  rw [nerveEulerChar_eq_sum_simplices]
  have hsing : ({i₀} : Finset ι) ∈ nerveNonemptySimplices U :=
    mem_nerveNonemptySimplices_iff.mpr ⟨Finset.singleton_nonempty i₀, by simpa [CechSimplex] using hne⟩
  let rest := (nerveNonemptySimplices U).erase {i₀}
  rw [← Finset.add_sum_erase _ _ hsing]
  have hbase : (-1 : ℤ) ^ (({i₀} : Finset ι).card - 1) = 1 := by simp
  rw [hbase]
  let A := rest.filter fun S => i₀ ∉ S
  let B := rest.filter fun S => i₀ ∈ S
  have hsplit : ∑ S ∈ rest, (-1 : ℤ) ^ (S.card - 1) =
      (∑ S ∈ A, (-1 : ℤ) ^ (S.card - 1)) + ∑ S ∈ B, (-1 : ℤ) ^ (S.card - 1) := by
    rw [← Finset.sum_union (Finset.disjoint_filter.mpr fun _ _ h1 h2 => h1 h2)]
    congr 1; ext S; simp only [Finset.mem_union, Finset.mem_filter]; tauto
  have hB_eq : ∑ S ∈ B, (-1 : ℤ) ^ (S.card - 1) = - ∑ S ∈ A, (-1 : ℤ) ^ (S.card - 1) := by
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_bij (fun T _ => T.erase i₀) ?_ ?_ ?_ ?_
    · intro T hT
      obtain ⟨hT_rest, hi₀T⟩ := Finset.mem_filter.mp hT
      have hT_all := Finset.mem_of_mem_erase hT_rest
      have hT_ne := Finset.ne_of_mem_erase hT_rest
      have hne_er : (T.erase i₀).Nonempty := by_contra fun hempty => hT_ne (by
        rw [Finset.not_nonempty_iff_eq_empty] at hempty
        ext j; simp only [Finset.mem_singleton]
        exact ⟨fun hj => by_contra fun hne' => Finset.notMem_empty j (hempty ▸ Finset.mem_erase.mpr ⟨hne', hj⟩),
          fun h => h ▸ hi₀T⟩)
      have hsimp_er : CechSimplex U (T.erase i₀) := by
        obtain ⟨x, hx⟩ := (mem_nerveNonemptySimplices_iff.mp hT_all).2
        exact ⟨x, Set.mem_iInter₂.mpr fun j hj => Set.mem_iInter₂.mp hx j (Finset.mem_of_mem_erase hj)⟩
      exact Finset.mem_filter.mpr ⟨Finset.mem_erase.mpr
        ⟨fun h => Finset.notMem_erase i₀ T (h ▸ Finset.mem_singleton_self i₀),
          mem_nerveNonemptySimplices_iff.mpr ⟨hne_er, hsimp_er⟩⟩, Finset.notMem_erase i₀ T⟩
    · intro T₁ h1 T₂ h2 hEq
      rw [← Finset.insert_erase (Finset.mem_filter.mp h1).2,
        ← Finset.insert_erase (Finset.mem_filter.mp h2).2, hEq]
    · intro S hS
      obtain ⟨hS_rest, hi₀S⟩ := Finset.mem_filter.mp hS
      obtain ⟨hS_ne, hS_simp⟩ := mem_nerveNonemptySimplices_iff.mp (Finset.mem_of_mem_erase hS_rest)
      refine ⟨insert i₀ S, Finset.mem_filter.mpr ⟨Finset.mem_erase.mpr ⟨?_,
        mem_nerveNonemptySimplices_iff.mpr ⟨Finset.insert_nonempty i₀ S, hcone S hS_simp⟩⟩,
        Finset.mem_insert_self i₀ S⟩, Finset.erase_insert hi₀S⟩
      obtain ⟨j, hj⟩ := hS_ne
      exact fun h => hi₀S ((Finset.mem_singleton.mp (h ▸ Finset.mem_insert_of_mem hj)) ▸ hj)
    · intro T hT
      obtain ⟨hT_rest, hi₀T⟩ := Finset.mem_filter.mp hT
      have hT_ne := Finset.ne_of_mem_erase hT_rest
      have hcard_ge2 : 2 ≤ T.card := by_contra fun hlt => by
        have hpos := Finset.card_pos.mpr ⟨i₀, hi₀T⟩
        obtain ⟨a, rfl⟩ := Finset.card_eq_one.mp (by omega : T.card = 1)
        exact hT_ne ((Finset.mem_singleton.mp hi₀T) ▸ rfl)
      have hexp : T.card - 1 = ((T.erase i₀).card - 1) + 1 := by rw [Finset.card_erase_of_mem hi₀T]; omega
      rw [hexp, pow_succ]; ring
  rw [hsplit, hB_eq, add_neg_cancel, add_zero]

/-- **Contractible Star Cover Corollary (`χ(Star) = 1`):** -/
theorem nerveEulerChar_star_cover_one {X ι : Type*} [Fintype ι] [DecidableEq ι] [Nonempty ι]
    {U : ι → Set X} {x₀ : X} (hx₀ : ∀ i : ι, x₀ ∈ U i) :
    nerveEulerChar U = 1 := by
  obtain ⟨i₀⟩ := ‹Nonempty ι›
  exact nerveEulerChar_cone_one i₀ ⟨x₀, hx₀ i₀⟩ fun _ _ => ⟨x₀, Set.mem_iInter₂.mpr fun j _ => hx₀ j⟩

/-- **Hollow `n`-Cycle `H₁` Euler Characteristic (`χ(C_n) = 0`, `n ≥ 4`):** -/
theorem nerveEulerChar_hollow_cycle_zero {X : Type*} {n : ℕ} (hn4 : 4 ≤ n)
    {U : Fin n → Set X} (hnerve : IsHollowCycleNerve (by omega : 0 < n) U) :
    nerveFVec U 0 = n ∧ nerveFVec U 1 = n ∧
      (∀ k : ℕ, 2 ≤ k → nerveFVec U k = 0) ∧
      nerveEulerChar U = 0 := by
  classical
  have hn : 0 < n := by omega
  have hf0 : nerveFVec U 0 = n := by
    rw [nerveFVec_zero_eq_card fun i => let ⟨x, hx⟩ := hnerve.1 i; ⟨x, hx.1⟩, Fintype.card_fin]
  have hcyc_ne : ∀ i : Fin n, cycNext hn i ≠ i := fun i h => by
    have hval : (i.val + 1) % n = i.val := congrArg Fin.val h
    have hi := i.isLt
    by_cases hlt : i.val + 1 < n
    · rw [Nat.mod_eq_of_lt hlt] at hval; omega
    · rw [show i.val + 1 = n by omega, Nat.mod_self] at hval; omega
  have hcyc_not_inv : ∀ i : Fin n, cycNext hn (cycNext hn i) ≠ i := fun i h => by
    have hval : ((i.val + 1) % n + 1) % n = i.val := congrArg Fin.val h
    have hi := i.isLt
    by_cases h1 : i.val + 1 < n
    · rw [Nat.mod_eq_of_lt h1] at hval
      by_cases h2 : i.val + 2 < n
      · rw [Nat.mod_eq_of_lt h2] at hval; omega
      · rw [show i.val + 2 = n by omega, Nat.mod_self] at hval; omega
    · rw [show i.val + 1 = n by omega, Nat.mod_self, zero_add, Nat.mod_eq_of_lt (by omega)] at hval; omega
  have hf1 : nerveFVec U 1 = n := by
    unfold nerveFVec
    have hset : nerveSimplices U 1 =
        (Finset.univ : Finset (Fin n)).image (fun i => ({i, cycNext hn i} : Finset (Fin n))) := by
      ext S
      simp only [mem_nerveSimplices_iff, Finset.mem_image, Finset.mem_univ, true_and]
      constructor
      · rintro ⟨hc2, x, hx⟩
        obtain ⟨a, b, hab, rfl⟩ := Finset.card_eq_two.mp hc2
        have hxa := Set.mem_iInter₂.mp hx a (Finset.mem_insert_self a {b})
        have hxb := Set.mem_iInter₂.mp hx b (Finset.mem_insert_of_mem (Finset.mem_singleton_self b))
        have hadj : b = cycNext hn a ∨ a = cycNext hn b := by_contra fun hnot => by
          push Not at hnot
          exact Set.notMem_empty x ((hnerve.2 a b hab hnot.1 hnot.2) ▸ ⟨hxa, hxb⟩)
        rcases hadj with rfl | rfl
        · exact ⟨a, rfl⟩
        · exact ⟨b, Finset.pair_comm b (cycNext hn b)⟩
      · rintro ⟨i, rfl⟩
        obtain ⟨x, hx⟩ := hnerve.1 i
        exact ⟨Finset.card_pair (hcyc_ne i).symm, x, Set.mem_iInter₂.mpr fun j hj =>
          (Finset.mem_insert.mp hj).elim (fun h => h ▸ hx.1) (fun h => (Finset.mem_singleton.mp h) ▸ hx.2)⟩
    rw [hset, Finset.card_image_of_injective]
    · simp
    · intro i₁ i₂ hEq
      dsimp only at hEq
      have hm1 : i₁ ∈ ({i₂, cycNext hn i₂} : Finset (Fin n)) :=
        hEq ▸ Finset.mem_insert_self i₁ {cycNext hn i₁}
      rcases Finset.mem_insert.mp hm1 with h1 | h1
      · exact h1
      · have h1' := Finset.mem_singleton.mp h1
        have hm2 : cycNext hn i₁ ∈ ({i₂, cycNext hn i₂} : Finset (Fin n)) :=
          hEq ▸ Finset.mem_insert_of_mem (Finset.mem_singleton_self (cycNext hn i₁))
        rcases Finset.mem_insert.mp hm2 with h2 | h2
        · exact (hcyc_not_inv i₂ (h1' ▸ h2)).elim
        · exact cycNext_injective hn (Finset.mem_singleton.mp h2)
  have hfk : ∀ k : ℕ, 2 ≤ k → nerveFVec U k = 0 := fun k hk => by
    unfold nerveFVec
    rw [Finset.card_eq_zero, Finset.eq_empty_iff_forall_notMem]
    intro S hS
    obtain ⟨hcard, x, hx⟩ := mem_nerveSimplices_iff.mp hS
    obtain ⟨a, ha⟩ := Finset.card_pos.mp (by omega : 0 < S.card)
    obtain ⟨b, hb⟩ := Finset.card_pos.mp (by rw [Finset.card_erase_of_mem ha]; omega : 0 < (S.erase a).card)
    obtain ⟨c, hc⟩ := Finset.card_pos.mp
      (by rw [Finset.card_erase_of_mem hb, Finset.card_erase_of_mem ha]; omega : 0 < ((S.erase a).erase b).card)
    have hmem : x ∈ U a ∩ U b ∩ U c :=
      ⟨⟨Set.mem_iInter₂.mp hx a ha, Set.mem_iInter₂.mp hx b (Finset.mem_of_mem_erase hb)⟩,
        Set.mem_iInter₂.mp hx c (Finset.mem_of_mem_erase (Finset.mem_of_mem_erase hc))⟩
    exact Set.notMem_empty x ((hollowCycleNerve_triple_empty hn4 hnerve (Finset.ne_of_mem_erase hb).symm
      (Finset.ne_of_mem_erase hc).symm (Finset.ne_of_mem_erase (Finset.mem_of_mem_erase hc)).symm) ▸ hmem)
  refine ⟨hf0, hf1, hfk, ?_⟩
  unfold nerveEulerChar
  rw [Fintype.card_fin]
  have hsplit : Finset.range n = insert 0 (insert 1 ((Finset.range n).filter fun k => 2 ≤ k)) := by
    ext k; simp only [Finset.mem_range, Finset.mem_insert, Finset.mem_filter]; omega
  rw [hsplit, Finset.sum_insert (by simp), Finset.sum_insert (by simp),
    Finset.sum_eq_zero fun k hk => by rw [hfk k (Finset.mem_filter.mp hk).2]; simp, hf0, hf1]
  ring

/-- **Annular Decision Cells Have Euler Characteristic `χ = 0` (`HigherHomologyRDTBettiWall` Bridge):** -/
theorem nerveEulerChar_annulus_covers_zero {r₁ r₂ : ℝ} (h₁ : 0 < r₁)
    (hsq : Real.sqrt 2 * r₁ < r₂) :
    nerveEulerChar (boxAnnulusChart r₁ r₂) = 0 ∧
      nerveEulerChar (euclidAnnulusChart r₁ r₂) = 0 := by
  have h1lt : (1 : ℝ) < Real.sqrt 2 := by rw [← Real.sqrt_one]; exact Real.sqrt_lt_sqrt zero_le_one (by norm_num)
  exact ⟨(nerveEulerChar_hollow_cycle_zero le_rfl (boxAnnulusChart_isHollowCycleNerve h₁ (by nlinarith))).2.2.2,
    (nerveEulerChar_hollow_cycle_zero le_rfl (euclidAnnulusChart_isHollowCycleNerve h₁ hsq)).2.2.2⟩

/-- **`β₀` Disjoint Islands Have Euler Characteristic `χ = β₀`:** -/
theorem nerveEulerChar_disjoint_islands_eq_card {X : Type*} {β₀ : ℕ} {U : Fin β₀ → Set X}
    (hne : ∀ i : Fin β₀, (U i).Nonempty)
    (hdisj : ∀ i j : Fin β₀, i ≠ j → U i ∩ U j = ∅) :
    nerveFVec U 0 = β₀ ∧ (∀ k : ℕ, 1 ≤ k → nerveFVec U k = 0) ∧
      nerveEulerChar U = (β₀ : ℤ) := by
  classical
  have hf0 : nerveFVec U 0 = β₀ := by rw [nerveFVec_zero_eq_card hne, Fintype.card_fin]
  have hfk : ∀ k : ℕ, 1 ≤ k → nerveFVec U k = 0 := fun k hk => by
    unfold nerveFVec
    rw [Finset.card_eq_zero, Finset.eq_empty_iff_forall_notMem]
    intro S hS
    obtain ⟨hcard, x, hx⟩ := mem_nerveSimplices_iff.mp hS
    obtain ⟨a, ha⟩ := Finset.card_pos.mp (by omega : 0 < S.card)
    obtain ⟨b, hb⟩ := Finset.card_pos.mp (by rw [Finset.card_erase_of_mem ha]; omega : 0 < (S.erase a).card)
    exact Set.notMem_empty x ((hdisj a b (Finset.ne_of_mem_erase hb).symm) ▸
      ⟨Set.mem_iInter₂.mp hx a ha, Set.mem_iInter₂.mp hx b (Finset.mem_of_mem_erase hb)⟩)
  refine ⟨hf0, hfk, ?_⟩
  unfold nerveEulerChar
  rw [Fintype.card_fin]
  cases β₀ with
  | zero => simp
  | succ m =>
    have hsplit : Finset.range (m + 1) = insert 0 ((Finset.range (m + 1)).filter fun k => 1 ≤ k) := by
      ext k; simp only [Finset.mem_range, Finset.mem_insert, Finset.mem_filter]; omega
    rw [hsplit, Finset.sum_insert (by simp),
      Finset.sum_eq_zero fun k hk => by rw [hfk k (Finset.mem_filter.mp hk).2]; simp, hf0]
    simp

/-- **Disjoint-Union Additivity of Simplicial Nerve Euler Characteristic (`χ(U ⊔ V) = χ(U) + χ(V)`):** -/
theorem nerveEulerChar_disjoint_add {X ι₁ ι₂ : Type*}
    [Fintype ι₁] [DecidableEq ι₁] [Fintype ι₂] [DecidableEq ι₂]
    {U : ι₁ → Set X} {V : ι₂ → Set X}
    (hdisj : ∀ (i : ι₁) (j : ι₂), U i ∩ V j = ∅) :
    nerveEulerChar (Sum.elim U V) = nerveEulerChar U + nerveEulerChar V := by
  classical
  rw [nerveEulerChar_eq_sum_simplices, nerveEulerChar_eq_sum_simplices, nerveEulerChar_eq_sum_simplices]
  let allU := nerveNonemptySimplices U
  let allV := nerveNonemptySimplices V
  let liftL : Finset ι₁ → Finset (ι₁ ⊕ ι₂) := fun S => S.map ⟨Sum.inl, Sum.inl_injective⟩
  let liftR : Finset ι₂ → Finset (ι₁ ⊕ ι₂) := fun S => S.map ⟨Sum.inr, Sum.inr_injective⟩
  have hdisj_img : Disjoint (allU.image liftL) (allV.image liftR) := Finset.disjoint_left.mpr fun S hSL hSR => by
    obtain ⟨S₁, hS₁, rfl⟩ := Finset.mem_image.mp hSL
    obtain ⟨S₂, _, hEq⟩ := Finset.mem_image.mp hSR
    obtain ⟨i, hi⟩ := (mem_nerveNonemptySimplices_iff.mp hS₁).1
    have hm : Sum.inl i ∈ liftR S₂ := hEq ▸ Finset.mem_map.mpr ⟨i, hi, rfl⟩
    obtain ⟨_, _, hj⟩ := Finset.mem_map.mp hm
    exact Sum.inl_ne_inr hj.symm
  have hunion : nerveNonemptySimplices (Sum.elim U V) = allU.image liftL ∪ allV.image liftR := by
    ext S
    simp only [allU, allV, Finset.mem_union, Finset.mem_image, mem_nerveNonemptySimplices_iff]
    constructor
    · rintro ⟨⟨e₀, he₀⟩, x, hx⟩
      cases e₀ with
      | inl i₀ =>
        left
        have hnoR : ∀ j, Sum.inr j ∉ S := fun j hj => Set.notMem_empty x
          ((hdisj i₀ j) ▸ ⟨Set.mem_iInter₂.mp hx (Sum.inl i₀) he₀, Set.mem_iInter₂.mp hx (Sum.inr j) hj⟩)
        refine ⟨S.preimage Sum.inl (fun _ _ _ _ h => Sum.inl_injective h),
          ⟨⟨i₀, Finset.mem_preimage.mpr he₀⟩, x,
            Set.mem_iInter₂.mpr fun i hi => Set.mem_iInter₂.mp hx (Sum.inl i) (Finset.mem_preimage.mp hi)⟩, ?_⟩
        ext e; cases e with | inl i => simp [liftL] | inr j => simp [liftL, hnoR j]
      | inr j₀ =>
        right
        have hnoL : ∀ i, Sum.inl i ∉ S := fun i hi => Set.notMem_empty x
          ((hdisj i j₀) ▸ ⟨Set.mem_iInter₂.mp hx (Sum.inl i) hi, Set.mem_iInter₂.mp hx (Sum.inr j₀) he₀⟩)
        refine ⟨S.preimage Sum.inr (fun _ _ _ _ h => Sum.inr_injective h),
          ⟨⟨j₀, Finset.mem_preimage.mpr he₀⟩, x,
            Set.mem_iInter₂.mpr fun j hj => Set.mem_iInter₂.mp hx (Sum.inr j) (Finset.mem_preimage.mp hj)⟩, ?_⟩
        ext e; cases e with | inl i => simp [liftR, hnoL i] | inr j => simp [liftR]
    · rintro (⟨S₁, ⟨hne, x, hx⟩, rfl⟩ | ⟨S₂, ⟨hne, x, hx⟩, rfl⟩)
      · exact ⟨hne.map, x, Set.mem_iInter₂.mpr fun e he => by
          obtain ⟨i, hi, rfl⟩ := Finset.mem_map.mp he; exact Set.mem_iInter₂.mp hx i hi⟩
      · exact ⟨hne.map, x, Set.mem_iInter₂.mpr fun e he => by
          obtain ⟨j, hj, rfl⟩ := Finset.mem_map.mp he; exact Set.mem_iInter₂.mp hx j hj⟩
  have hL_inj : Function.Injective liftL := fun S₁ S₂ h => by
    ext i; simpa [liftL] using Finset.ext_iff.mp h (Sum.inl i)
  have hR_inj : Function.Injective liftR := fun S₁ S₂ h => by
    ext j; simpa [liftR] using Finset.ext_iff.mp h (Sum.inr j)
  rw [hunion, Finset.sum_union hdisj_img,
    Finset.sum_image (fun _ _ _ _ h => hL_inj h), Finset.sum_image (fun _ _ _ _ h => hR_inj h)]
  congr 1 <;> refine Finset.sum_congr rfl fun _ _ => by simp [liftL, liftR]

/-- **Homeomorphism Invariance of the Full Simplicial Nerve `f`-Vector & Euler Characteristic:** -/
theorem nerveEulerChar_homeomorph_invariant {X Y ι : Type*}
    [TopologicalSpace X] [TopologicalSpace Y] [Fintype ι] [DecidableEq ι]
    (h : X ≃ₜ Y) (U : ι → Set X) :
    (∀ k : ℕ, nerveFVec (fun i => h '' U i) k = nerveFVec U k) ∧
      nerveEulerChar (fun i => h '' U i) = nerveEulerChar U := by
  have hsimp_iff : ∀ S : Finset ι, CechSimplex (fun i => h '' U i) S ↔ CechSimplex U S := fun S =>
    ⟨fun ⟨y, hy⟩ => ⟨h.symm y, Set.mem_iInter₂.mpr fun i hi => by
        obtain ⟨x, hx, hxy⟩ := Set.mem_iInter₂.mp hy i hi; simpa [← hxy] using hx⟩,
      fun ⟨x, hx⟩ => ⟨h x, Set.mem_iInter₂.mpr fun i hi => ⟨x, Set.mem_iInter₂.mp hx i hi, rfl⟩⟩⟩
  have hfvec : ∀ k, nerveFVec (fun i => h '' U i) k = nerveFVec U k := fun k => by
    unfold nerveFVec nerveSimplices; congr 1; ext S; simp [hsimp_iff S]
  exact ⟨hfvec, Finset.sum_congr rfl fun k _ => by rw [hfvec k]⟩

/-- **Contractive Residual-Stack Invariance of `f`-Vector & Euler Characteristic:** -/
theorem nerveEulerChar_resStack_invariant {X ι : Type*}
    [NormedAddCommGroup X] [CompleteSpace X] [Fintype ι] [DecidableEq ι]
    (blocks : List ((X → X) × ℝ))
    (h : ∀ b ∈ blocks, 0 ≤ b.2 ∧ b.2 < 1 ∧ ∀ x y : X, ‖b.1 x - b.1 y‖ ≤ b.2 * ‖x - y‖)
    (U : ι → Set X) :
    (∀ k : ℕ, nerveFVec (fun i => evalResStack (blocks.map Prod.fst) '' U i) k = nerveFVec U k) ∧
      nerveEulerChar (fun i => evalResStack (blocks.map Prod.fst) '' U i) = nerveEulerChar U := by
  let e := evalResStackHomeomorph blocks h
  have hfun : (fun i => evalResStack (blocks.map Prod.fst) '' U i) = fun i => e '' U i := by
    funext i; ext y; simp [e, evalResStackHomeomorph_apply]
  rw [hfun]
  exact nerveEulerChar_homeomorph_invariant e U

end SimplicialNerveEulerCharacteristic

end

end AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall
