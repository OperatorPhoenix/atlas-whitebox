import Mathlib
import EconomicNetworks.Hodge.CausalInterventionTransport

/-!
# `k`-Order Möbius–Harsanyi Polynomial Degree Wall & Quadratic/Bilinear Wall

Defines `HasDegreeLt`, proves equivalence with degree-`< k` multilinear expansions, proves exact
`L²` and `L∞` Möbius–Harsanyi polynomial degree floors with simultaneous sharp attainment on
`Fin k`, proves every quadratic / bilinear form on `{0, 1}^ι` has degree `< 3`, and certifies that
3-bit parity incurs `L² ≥ 8` and `L∞ ≥ 1` against every quadratic / Pearce bilinear surrogate.
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.RDTRealizabilityHierarchy

open scoped BigOperators
open Finset
open EconomicNetworks.Hodge.CausalInterventionTransport

section MobiusDegreeWall

variable {ι : Type*}

/-- A Boolean-cube function `g : Finset ι → ℝ` has multilinear / Harsanyi polynomial degree `< k`
if every Möbius synergy of order `≥ k` vanishes. -/
def HasDegreeLt (g : Finset ι → ℝ) (k : ℕ) : Prop :=
  ∀ U : Finset ι, k ≤ U.card → mobiusSynergy g U = 0

/-- Exact equivalence between `HasDegreeLt g k` and representability as a sum of monomials of
order `< k` (via `CausalInterventionTransport.mobius_harsanyi_inversion` & `mobius_harsanyi_unique`). -/
theorem hasDegreeLt_iff_sum_subsets_lt [DecidableEq ι] (g : Finset ι → ℝ) (k : ℕ) :
    HasDegreeLt g k ↔
      ∃ c : Finset ι → ℝ, (∀ U : Finset ι, k ≤ U.card → c U = 0) ∧
        ∀ S : Finset ι, g S = ∑ U ∈ S.powerset, c U :=
  ⟨fun hdeg => ⟨mobiusSynergy g, hdeg, fun S => (mobius_harsanyi_inversion g S).symm⟩,
   fun ⟨c, hc0, hg⟩ U hU => (mobius_harsanyi_unique g c (fun S => (hg S).symm) U) ▸ hc0 U hU⟩

private theorem mobiusSynergy_eq_sum_diff {f g : Finset ι → ℝ} {T : Finset ι}
    (hg : mobiusSynergy g T = 0) :
    mobiusSynergy f T = ∑ U ∈ T.powerset, (-1 : ℝ) ^ (T.card - U.card) * (f U - g U) := by
  have hlin : mobiusSynergy (fun U => f U - g U) T = mobiusSynergy f T - mobiusSynergy g T := by
    unfold mobiusSynergy; rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun _ _ => by ring
  rw [hg, sub_zero] at hlin; exact hlin.symm

private theorem neg_one_pow_sq (n : ℕ) : ((-1 : ℝ) ^ n) ^ 2 = 1 := by
  rw [← pow_mul, mul_comm, pow_mul]; norm_num

/-- **`k`-Order Möbius–Harsanyi `L²` Polynomial Degree Floor (`mobius_synergy_degree_l2_floor`):**
For ANY `g` with `mobiusSynergy g T = 0` (in particular ANY `g` of degree `< |T|`),
`(mobiusSynergy f T)² / 2^|T| ≤ ∑_{U ⊆ T} (f U - g U)²`! -/
theorem mobius_synergy_degree_l2_floor (f g : Finset ι → ℝ) (T : Finset ι)
    (hg : mobiusSynergy g T = 0) :
    (mobiusSynergy f T) ^ 2 / (2 : ℝ) ^ T.card ≤ ∑ U ∈ T.powerset, (f U - g U) ^ 2 := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq T.powerset
    (fun U => (-1 : ℝ) ^ (T.card - U.card)) (fun U => f U - g U)
  have hsign_sq : ∑ U ∈ T.powerset, ((-1 : ℝ) ^ (T.card - U.card)) ^ 2 = (2 : ℝ) ^ T.card := by
    rw [Finset.sum_congr rfl fun U _ => neg_one_pow_sq (T.card - U.card),
      Finset.sum_const, Finset.card_powerset, nsmul_eq_mul, mul_one]; norm_cast
  rw [← mobiusSynergy_eq_sum_diff hg, hsign_sq] at hcs
  rw [div_le_iff₀ (by positivity)]; linarith

/-- **`k`-Order Möbius–Harsanyi `L∞` Polynomial Degree Floor (`mobius_synergy_degree_linf_floor`):**
For ANY `g` with `mobiusSynergy g T = 0` (in particular ANY `g` of degree `< |T|`), at least one
corner `U ⊆ T` incurs absolute error `≥ |mobiusSynergy f T| / 2^|T|`! -/
theorem mobius_synergy_degree_linf_floor (f g : Finset ι → ℝ) (T : Finset ι)
    (hg : mobiusSynergy g T = 0) :
    ∃ U ∈ T.powerset, |mobiusSynergy f T| / (2 : ℝ) ^ T.card ≤ |f U - g U| := by
  have htri : |mobiusSynergy f T| ≤ ∑ U ∈ T.powerset, |f U - g U| := by
    rw [mobiusSynergy_eq_sum_diff hg]
    calc |∑ U ∈ T.powerset, (-1 : ℝ) ^ (T.card - U.card) * (f U - g U)|
        ≤ ∑ U ∈ T.powerset, |(-1 : ℝ) ^ (T.card - U.card) * (f U - g U)| :=
          Finset.abs_sum_le_sum_abs _ _
      _ = ∑ U ∈ T.powerset, |f U - g U| :=
          Finset.sum_congr rfl fun _ _ => by rw [abs_mul, abs_pow, abs_neg, abs_one, one_pow, one_mul]
  obtain ⟨Umax, hUmax, hmax_eq⟩ := Finset.exists_mem_eq_sup'
    ⟨∅, Finset.empty_mem_powerset T⟩ (fun U => |f U - g U|)
  have hsum_le : ∑ U ∈ T.powerset, |f U - g U| ≤ (2 : ℝ) ^ T.card * |f Umax - g Umax| := by
    calc ∑ U ∈ T.powerset, |f U - g U|
        ≤ ∑ _U ∈ T.powerset, |f Umax - g Umax| :=
          Finset.sum_le_sum fun U hU => hmax_eq ▸ Finset.le_sup' (fun V => |f V - g V|) hU
      _ = (2 : ℝ) ^ T.card * |f Umax - g Umax| := by
          rw [Finset.sum_const, Finset.card_powerset, nsmul_eq_mul]; norm_cast
  refine ⟨Umax, hUmax, ?_⟩
  rw [div_le_iff₀ (by positivity)]; linarith

/-- **Simultaneous Exact Sharpness Attainment on `Fin k` (`mobius_synergy_degree_floors_attained`):**
For ANY `f : Finset (Fin k) → ℝ` with top-order synergy `Δ = mobiusSynergy f univ`, the explicit
degree-`< k` surrogate `g*(S) = f S - (Δ / 2^k) * (-1)^(k - |S|)` satisfies `HasDegreeLt g* k` AND
attains BOTH `|f U - g* U| = |Δ| / 2^k` on every corner AND `∑ (f U - g* U)² = Δ² / 2^k`! -/
theorem mobius_synergy_degree_floors_attained (k : ℕ) (f : Finset (Fin k) → ℝ) :
    let Δ := mobiusSynergy f Finset.univ
    let gStar : Finset (Fin k) → ℝ :=
      fun S => f S - (Δ / (2 : ℝ) ^ k) * (-1 : ℝ) ^ (k - S.card)
    HasDegreeLt gStar k ∧
    (∀ U : Finset (Fin k), |f U - gStar U| = |Δ| / (2 : ℝ) ^ k) ∧
    (∑ U : Finset (Fin k), (f U - gStar U) ^ 2) = Δ ^ 2 / (2 : ℝ) ^ k := by
  intro Δ gStar
  have hpow_pos : (0 : ℝ) < (2 : ℝ) ^ k := by positivity
  have hcard_univ : (Finset.univ : Finset (Fin k)).card = k := by simp
  refine ⟨?_, ?_, ?_⟩
  · intro U hU
    have hU_eq : U = Finset.univ := Finset.eq_univ_of_card U (by
      have hle := Finset.card_le_univ U; rw [Fintype.card_fin] at hle ⊢; omega)
    subst hU_eq
    unfold mobiusSynergy gStar
    simp only [hcard_univ, Finset.powerset_univ]
    have hsplit : ∑ S : Finset (Fin k),
        (-1 : ℝ) ^ (k - S.card) * (f S - (Δ / (2 : ℝ) ^ k) * (-1 : ℝ) ^ (k - S.card)) =
        (∑ S : Finset (Fin k), (-1 : ℝ) ^ (k - S.card) * f S) -
        (Δ / (2 : ℝ) ^ k) * (∑ S : Finset (Fin k), ((-1 : ℝ) ^ (k - S.card)) ^ 2) := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun _ _ => by ring
    have h1 : ∑ S : Finset (Fin k), ((-1 : ℝ) ^ (k - S.card)) ^ 2 = (2 : ℝ) ^ k := by
      rw [Finset.sum_congr rfl fun S _ => neg_one_pow_sq (k - S.card), Finset.sum_const,
        Finset.card_univ, Fintype.card_finset, Fintype.card_fin, nsmul_eq_mul, mul_one]
      norm_cast
    have hΔ : (∑ S : Finset (Fin k), (-1 : ℝ) ^ (k - S.card) * f S) = Δ := by
      dsimp only [Δ]; unfold mobiusSynergy; simp [hcard_univ]
    rw [hsplit, h1, hΔ, div_mul_cancel₀ _ hpow_pos.ne', sub_self]
  · intro U
    dsimp only [gStar]
    rw [show f U - (f U - Δ / (2 : ℝ) ^ k * (-1 : ℝ) ^ (k - U.card)) =
        (Δ / (2 : ℝ) ^ k) * (-1 : ℝ) ^ (k - U.card) by ring,
      abs_mul, abs_pow, abs_neg, abs_one, one_pow, mul_one, abs_div, abs_of_pos hpow_pos]
  · have hterm : ∀ U : Finset (Fin k), (f U - gStar U) ^ 2 = (Δ / (2 : ℝ) ^ k) ^ 2 := fun U => by
      dsimp only [gStar]
      rw [show f U - (f U - Δ / (2 : ℝ) ^ k * (-1 : ℝ) ^ (k - U.card)) =
          (Δ / (2 : ℝ) ^ k) * (-1 : ℝ) ^ (k - U.card) by ring,
        mul_pow, neg_one_pow_sq, mul_one]
    rw [Finset.sum_congr rfl fun U _ => hterm U, Finset.sum_const, Finset.card_univ,
      Fintype.card_finset, Fintype.card_fin, nsmul_eq_mul]
    push_cast; field_simp [hpow_pos.ne']

/-- Any Boolean monomial indicator `S ↦ 1_{A ⊆ S}` has zero Möbius synergy on every `T` with
`|A| < |T|`. -/
theorem indicator_synergy_eq_zero_of_lt_card [DecidableEq ι] (A T : Finset ι) (hcard : A.card < T.card) :
    mobiusSynergy (fun S => if A ⊆ S then (1 : ℝ) else 0) T = 0 := by
  by_cases hAT : A ⊆ T
  · have hdiff_ne : (T \ A).Nonempty := Finset.nonempty_iff_ne_empty.mpr fun hempty => by
      have := Finset.card_le_card (Finset.sdiff_eq_empty_iff_subset.mp hempty); omega
    obtain ⟨z, hz⟩ := hdiff_ne
    have hzT := (Finset.mem_sdiff.mp hz).1; have hzA := (Finset.mem_sdiff.mp hz).2
    let T' : Finset ι := T.erase z
    have hzT' : z ∉ T' := Finset.notMem_erase z T
    have hT_eq : T = insert z T' := (Finset.insert_erase hzT).symm
    have hT_card : T.card = T'.card + 1 := by rw [hT_eq, Finset.card_insert_of_notMem hzT']
    unfold mobiusSynergy
    have hpow : T.powerset = T'.powerset ∪ T'.powerset.image (insert z) := by
      conv_lhs => rw [hT_eq]; exact Finset.powerset_insert T' z
    have hdisj : Disjoint T'.powerset (T'.powerset.image (insert z)) :=
      Finset.disjoint_left.mpr fun U hU hUimg => by
        obtain ⟨V, _, rfl⟩ := Finset.mem_image.mp hUimg
        exact hzT' (Finset.mem_powerset.mp hU (Finset.mem_insert_self z V))
    have hinj : Set.InjOn (insert z) (T'.powerset : Set (Finset ι)) := fun U hU V hV heq => by
      have hzU : z ∉ U := fun h => hzT' (Finset.mem_powerset.mp hU h)
      have hzV : z ∉ V := fun h => hzT' (Finset.mem_powerset.mp hV h)
      simpa [Finset.erase_insert hzU, Finset.erase_insert hzV] using congrArg (fun W => W.erase z) heq
    rw [hpow, Finset.sum_union hdisj, Finset.sum_image hinj, ← Finset.sum_add_distrib]
    refine Finset.sum_eq_zero fun U hU => ?_
    have hzU : z ∉ U := fun h => hzT' (Finset.mem_powerset.mp hU h)
    have hU_le : U.card ≤ T'.card := Finset.card_le_card (Finset.mem_powerset.mp hU)
    have hsub_iff : A ⊆ insert z U ↔ A ⊆ U :=
      ⟨fun h a ha => (Finset.mem_insert.mp (h ha)).resolve_left fun hza => hzA (hza ▸ ha),
       fun h _ ha => Finset.mem_insert_of_mem (h ha)⟩
    have hexp : T.card - U.card = (T.card - (insert z U).card) + 1 := by
      rw [hT_card, Finset.card_insert_of_notMem hzU]; omega
    dsimp only; simp only [hsub_iff]; rw [hexp, pow_succ]; ring
  · unfold mobiusSynergy
    refine Finset.sum_eq_zero fun U hU => ?_
    simp [show ¬ A ⊆ U from fun h => hAT (h.trans (Finset.mem_powerset.mp hU))]

private theorem mobiusSynergy_sum_indicator_zero [DecidableEq ι] {α : Type*} (s : Finset α)
    (w : α → ℝ) (A : α → Finset ι) (T : Finset ι) (hcard : ∀ a ∈ s, (A a).card < T.card) :
    mobiusSynergy (fun S => ∑ a ∈ s, w a * (if A a ⊆ S then (1 : ℝ) else 0)) T = 0 := by
  unfold mobiusSynergy
  have hswap :
      ∑ U ∈ T.powerset, (-1 : ℝ) ^ (T.card - U.card) * ∑ a ∈ s, w a * (if A a ⊆ U then (1 : ℝ) else 0) =
        ∑ a ∈ s, w a * mobiusSynergy (fun S => if A a ⊆ S then (1 : ℝ) else 0) T := by
    calc ∑ U ∈ T.powerset, (-1 : ℝ) ^ (T.card - U.card) * ∑ a ∈ s, w a * (if A a ⊆ U then (1 : ℝ) else 0)
        = ∑ U ∈ T.powerset, ∑ a ∈ s, w a * ((-1 : ℝ) ^ (T.card - U.card) * (if A a ⊆ U then (1 : ℝ) else 0)) :=
          Finset.sum_congr rfl fun _ _ => by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring
      _ = ∑ a ∈ s, w a * mobiusSynergy (fun S => if A a ⊆ S then (1 : ℝ) else 0) T := by
          rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun _ _ => by rw [← Finset.mul_sum]; rfl
  rw [hswap]
  exact Finset.sum_eq_zero fun a ha => by rw [indicator_synergy_eq_zero_of_lt_card (A a) T (hcard a ha), mul_zero]

/-- **Every Quadratic / Bilinear Form on `{0, 1}^ι` Has Degree `< 3` (`quadratic_cube_hasDegreeLt_three`):**
For ANY `c : ℝ`, linear weights `u : ι → ℝ`, and bilinear interaction matrix `Q : ι → ι → ℝ`,
`S ↦ c + ∑_{i ∈ S} u_i + ∑_{i ∈ S} ∑_{j ∈ S} Q i j` has zero Möbius synergy on EVERY subset `T`
of size `|T| ≥ 3`! -/
theorem quadratic_cube_hasDegreeLt_three [DecidableEq ι] (c : ℝ) (u : ι → ℝ) (Q : ι → ι → ℝ) :
    HasDegreeLt (fun S : Finset ι => c + (∑ i ∈ S, u i) + ∑ i ∈ S, ∑ j ∈ S, Q i j) 3 := by
  intro T hT
  have hconst : mobiusSynergy (fun _ : Finset ι => c) T = 0 := by
    have h := mobiusSynergy_sum_indicator_zero ({()} : Finset Unit) (fun _ => c) (fun _ => ∅) T
      (fun _ _ => by simp only [Finset.card_empty]; omega)
    simpa [mobiusSynergy] using h
  have hlin : mobiusSynergy (fun S : Finset ι => ∑ i ∈ S, u i) T = 0 := by
    have h0 := mobiusSynergy_sum_indicator_zero T u (fun i => {i}) T
      (fun _ _ => by simp only [Finset.card_singleton]; omega)
    unfold mobiusSynergy at h0 ⊢
    rw [← h0]; refine Finset.sum_congr rfl fun U hU => congrArg _ ?_
    dsimp only
    have hUT := Finset.mem_powerset.mp hU
    calc ∑ i ∈ U, u i = ∑ i ∈ U, u i * (if ({i} : Finset ι) ⊆ U then (1 : ℝ) else 0) :=
          Finset.sum_congr rfl fun _ hi => by simp [Finset.singleton_subset_iff.mpr hi]
      _ = ∑ i ∈ T, u i * (if ({i} : Finset ι) ⊆ U then (1 : ℝ) else 0) :=
          Finset.sum_subset hUT fun _ _ hiU => by simp [Finset.singleton_subset_iff, hiU]
  have hquad : mobiusSynergy (fun S : Finset ι => ∑ i ∈ S, ∑ j ∈ S, Q i j) T = 0 := by
    have h0 := mobiusSynergy_sum_indicator_zero (T ×ˢ T) (fun p => Q p.1 p.2) (fun p => {p.1, p.2}) T
      (fun p _ => by have := Finset.card_le_two (a := p.1) (b := p.2); omega)
    unfold mobiusSynergy at h0 ⊢
    rw [← h0]; refine Finset.sum_congr rfl fun U hU => congrArg _ ?_
    dsimp only
    have hUT := Finset.mem_powerset.mp hU
    rw [Finset.sum_product]
    have hsub : ∀ i ∈ U, ∑ j ∈ U, Q i j =
        ∑ j ∈ T, Q i j * (if ({i, j} : Finset ι) ⊆ U then (1 : ℝ) else 0) := fun i hi => by
      calc ∑ j ∈ U, Q i j
          = ∑ j ∈ U, Q i j * (if ({i, j} : Finset ι) ⊆ U then (1 : ℝ) else 0) :=
            Finset.sum_congr rfl fun j hj => by
              have hpair : ({i, j} : Finset ι) ⊆ U := fun x hx => by
                rcases Finset.mem_insert.mp hx with rfl | hx'
                · exact hi
                · rw [Finset.mem_singleton.mp hx']; exact hj
              simp [hpair]
        _ = ∑ j ∈ T, Q i j * (if ({i, j} : Finset ι) ⊆ U then (1 : ℝ) else 0) :=
            Finset.sum_subset hUT fun j _ hjU => by
              simp [show ¬ ({i, j} : Finset ι) ⊆ U from fun h =>
                hjU (h (Finset.mem_insert_of_mem (Finset.mem_singleton_self j)))]
    calc ∑ i ∈ U, ∑ j ∈ U, Q i j
        = ∑ i ∈ U, ∑ j ∈ T, Q i j * (if ({i, j} : Finset ι) ⊆ U then (1 : ℝ) else 0) :=
          Finset.sum_congr rfl hsub
      _ = ∑ i ∈ T, ∑ j ∈ T, Q i j * (if ({i, j} : Finset ι) ⊆ U then (1 : ℝ) else 0) :=
          Finset.sum_subset hUT fun i _ hiU => Finset.sum_eq_zero fun j _ => by
            simp [show ¬ ({i, j} : Finset ι) ⊆ U from fun h => hiU (h (Finset.mem_insert_self i {j}))]
  unfold mobiusSynergy at hconst hlin hquad ⊢
  have hsplit : ∑ U ∈ T.powerset,
      (-1 : ℝ) ^ (T.card - U.card) * (c + (∑ i ∈ U, u i) + ∑ i ∈ U, ∑ j ∈ U, Q i j) =
      (∑ U ∈ T.powerset, (-1 : ℝ) ^ (T.card - U.card) * c) +
      (∑ U ∈ T.powerset, (-1 : ℝ) ^ (T.card - U.card) * ∑ i ∈ U, u i) +
      (∑ U ∈ T.powerset, (-1 : ℝ) ^ (T.card - U.card) * ∑ i ∈ U, ∑ j ∈ U, Q i j) := by
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun _ _ => by ring
  rw [hsplit, hconst, hlin, hquad]; ring

/-- Canonical 3-bit parity function `parity3(S) = (-1)^|S|` on `Finset (Fin 3)`. -/
def parity3 (S : Finset (Fin 3)) : ℝ :=
  (-1 : ℝ) ^ S.card

/-- **Cubic-vs-Quadratic Bilinear Realizability Wall (`parity3_unattainable_by_quadratic_bilinear`):**
3-bit parity carries exact cubic Möbius synergy `mobiusSynergy parity3 univ = -8`, forcing EVERY
quadratic / single-layer Pearce bilinear readout `q(S) = c + ∑_{i ∈ S} u_i + ∑_{i, j ∈ S} Q i j`
on `{0, 1}³` to suffer exact `L²` error `≥ 8` and `L∞` worst-corner error `≥ 1`! -/
theorem parity3_unattainable_by_quadratic_bilinear (c : ℝ) (u : Fin 3 → ℝ) (Q : Fin 3 → Fin 3 → ℝ) :
    let q : Finset (Fin 3) → ℝ := fun S => c + (∑ i ∈ S, u i) + ∑ i ∈ S, ∑ j ∈ S, Q i j
    mobiusSynergy parity3 Finset.univ = -8 ∧
    (8 : ℝ) ≤ ∑ U : Finset (Fin 3), (parity3 U - q U) ^ 2 ∧
    ∃ U : Finset (Fin 3), (1 : ℝ) ≤ |parity3 U - q U| := by
  intro q
  have hcard : (Finset.univ : Finset (Fin 3)).card = 3 := by simp
  have hΔ : mobiusSynergy parity3 Finset.univ = -8 := by
    unfold mobiusSynergy parity3
    simp only [hcard, Finset.powerset_univ]
    have hterm : ∀ U : Finset (Fin 3), (-1 : ℝ) ^ (3 - U.card) * (-1 : ℝ) ^ U.card = -1 := fun U => by
      rw [← pow_add, Nat.sub_add_cancel (by simpa using Finset.card_le_univ U)]; norm_num
    rw [Finset.sum_congr rfl fun U _ => hterm U, Finset.sum_const, Finset.card_univ,
      Fintype.card_finset, Fintype.card_fin]; norm_num
  have hq0 : mobiusSynergy q Finset.univ = 0 := quadratic_cube_hasDegreeLt_three c u Q Finset.univ (by simp)
  have hl2 := mobius_synergy_degree_l2_floor parity3 q Finset.univ hq0
  have hlinf := mobius_synergy_degree_linf_floor parity3 q Finset.univ hq0
  rw [hΔ, hcard, Finset.powerset_univ] at hl2 hlinf
  obtain ⟨U, _, hU⟩ := hlinf
  exact ⟨hΔ, by norm_num at hl2; exact hl2, ⟨U, by norm_num at hU; exact hU⟩⟩

end MobiusDegreeWall

end AtlasWhitebox.RDT.RDTRealizabilityHierarchy
