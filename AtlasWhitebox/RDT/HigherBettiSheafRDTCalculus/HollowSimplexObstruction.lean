import Mathlib
import AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall
import AtlasWhitebox.RDT.HigherHomologyRDTBettiWall

/-!
# Arbitrary-Dimension Hollow-Simplex Nerve Obstruction (`∂Δ^{k+1}`)

Sub-module 1 of `AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus`.
Defines the combinatorial Čech-nerve predicate `IsHollowSimplexNerve` (`∂Δ^{k+1}`), proves its
face-vector (`nerveFVec`) and Euler-characteristic law `χ(∂Δ^{k+1}) = 1 + (-1)^k`, proves
non-conicality (`χ ≠ 1`, ruling out a cone vertex `i₀`) across all `k : ℕ`, proves homeomorphism
and contractive residual-stack invariance, and constructs the `ℝ^{k+1}` open-convex realization
`hollowSphereChart k` (including `k = 2` on `ℝ³ \ {0}` with `f = (4, 6, 4, 0)` and `χ = 2`).
Note: all results are combinatorial nerve `f`-vector and Euler-characteristic statements; no
homology groups or chain complexes are defined in this module.
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus

open scoped BigOperators
open Finset
open AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall
open AtlasWhitebox.RDT.HigherHomologyRDTBettiWall
open AtlasWhitebox.SwiGLU.ResidualBiLipschitzInvertibility

noncomputable section

section HollowSimplexSphereObstruction

/-- A `(k + 2)`-chart cover `U : Fin (k + 2) → Set X` has the combinatorial hollow `(k + 1)`-simplex
Čech nerve `∂Δ^{k+1}` iff every proper nonempty subset has nonempty intersection while the full
`(k + 2)`-fold intersection is empty. -/
def IsHollowSimplexNerve {X : Type*} {k : ℕ} (U : Fin (k + 2) → Set X) : Prop :=
  (∀ S : Finset (Fin (k + 2)), S.Nonempty → S ≠ Finset.univ → CechSimplex U S) ∧
  (⋂ i : Fin (k + 2), U i) = ∅

/-- Explicit `ℝ^{k+1}` open-convex half-space cover realizing `∂Δ^{k+1}` on `ℝ^{k+1} \ {0}`:
for `j < k + 1`, `U_j = {x | 0 < x j}`; for `i = k + 1`, `U_{k+1} = {x | ∑ j, x j < 0}`. -/
def hollowSphereChart (k : ℕ) (i : Fin (k + 2)) : Set (Fin (k + 1) → ℝ) :=
  if h : i.val < k + 1 then
    {x : Fin (k + 1) → ℝ | 0 < x ⟨i.val, h⟩}
  else
    {x : Fin (k + 1) → ℝ | ∑ j : Fin (k + 1), x j < 0}

/-- In a hollow `(k + 1)`-simplex nerve, the top `(k + 1)`-simplex `Finset.univ` is not realized. -/
theorem hollowSimplexNerve_not_cechSimplex_univ {X : Type*} {k : ℕ} {U : Fin (k + 2) → Set X}
    (hU : IsHollowSimplexNerve U) : ¬ CechSimplex U Finset.univ := by
  rintro ⟨x, hx⟩
  simp only [Set.mem_iInter, Finset.mem_univ, forall_const] at hx
  exact Set.notMem_empty x (hU.2 ▸ Set.mem_iInter.mpr hx)

/-- **`f`-vector below top dimension (`j ≤ k`):**
for every `j ≤ k`, `nerveFVec U j = Nat.choose (k + 2) (j + 1)`. -/
theorem hollowSimplexNerve_fVec_le {X : Type*} {k : ℕ} {U : Fin (k + 2) → Set X}
    (hU : IsHollowSimplexNerve U) {j : ℕ} (hj : j ≤ k) :
    nerveFVec U j = Nat.choose (k + 2) (j + 1) := by
  classical
  unfold nerveFVec nerveSimplices
  have hset : (@Finset.filter (Finset (Fin (k + 2))) (fun S => S.card = j + 1 ∧ CechSimplex U S)
      (Classical.decPred _) Finset.univ) =
      (Finset.univ : Finset (Fin (k + 2))).powersetCard (j + 1) := by
    ext S
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_powersetCard,
      Finset.subset_univ]
    exact ⟨fun h => h.1, fun hcard => ⟨hcard, hU.1 S (Finset.card_pos.mp (by omega)) fun huniv => by
      rw [huniv, Finset.card_univ, Fintype.card_fin] at hcard; omega⟩⟩
  rw [hset, Finset.card_powersetCard, Finset.card_univ, Fintype.card_fin]

/-- **Vanishing above dimension `k` (`k + 1 ≤ j`):**
for every `j ≥ k + 1`, `nerveFVec U j = 0` (the top `(k + 1)`-simplex is absent). -/
theorem hollowSimplexNerve_fVec_gt {X : Type*} {k : ℕ} {U : Fin (k + 2) → Set X}
    (hU : IsHollowSimplexNerve U) {j : ℕ} (hj : k + 1 ≤ j) :
    nerveFVec U j = 0 := by
  classical
  unfold nerveFVec nerveSimplices
  rw [Finset.card_eq_zero, Finset.eq_empty_iff_forall_notMem]
  intro S hS
  simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hS
  have hle : S.card ≤ k + 2 := by simpa only [Fintype.card_fin] using Finset.card_le_univ S
  have huniv : S = Finset.univ :=
    Finset.eq_univ_of_card S (by simpa only [Fintype.card_fin] using (by omega : S.card = k + 2))
  exact hollowSimplexNerve_not_cechSimplex_univ hU (huniv ▸ hS.2)

/-- **Arbitrary-dimension hollow-simplex Euler characteristic (`χ(∂Δ^{k+1}) = 1 + (-1)^k`):**
for every `k : ℕ` and cover `U : Fin (k + 2) → Set X` with `IsHollowSimplexNerve U`,
`nerveEulerChar U = 1 + (-1 : ℤ) ^ k`. -/
theorem hollowSimplexNerve_eulerChar {X : Type*} {k : ℕ} {U : Fin (k + 2) → Set X}
    (hU : IsHollowSimplexNerve U) :
    nerveEulerChar U = 1 + (-1 : ℤ) ^ k := by
  unfold nerveEulerChar
  rw [Fintype.card_fin, Finset.sum_range_succ, hollowSimplexNerve_fVec_gt hU le_rfl]
  simp only [Nat.cast_zero, mul_zero, add_zero]
  rw [Finset.sum_congr rfl fun j hj => by
    rw [hollowSimplexNerve_fVec_le hU (Nat.lt_succ_iff.mp (Finset.mem_range.mp hj))]]
  have hbin : ∑ m ∈ Finset.range (k + 3), (-1 : ℤ) ^ m * (Nat.choose (k + 2) m : ℤ) = 0 := by
    have hpow : ((-1 : ℤ) + 1) ^ (k + 2) = 0 := by simp
    rw [add_pow] at hpow; simpa only [one_pow, mul_one] using hpow
  rw [Finset.sum_range_succ, Finset.sum_range_succ'] at hbin
  simp only [pow_zero, Nat.choose_zero_right, Nat.cast_one, mul_one, Nat.choose_self] at hbin
  have hneg : ∑ j ∈ Finset.range (k + 1), (-1 : ℤ) ^ (j + 1) * (Nat.choose (k + 2) (j + 1) : ℤ) =
      -(∑ j ∈ Finset.range (k + 1), (-1 : ℤ) ^ j * (Nat.choose (k + 2) (j + 1) : ℤ)) := by
    rw [← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl fun j _ => by rw [pow_succ]; ring
  rw [hneg, show (-1 : ℤ) ^ (k + 2) = (-1 : ℤ) ^ k by rw [pow_succ, pow_succ]; ring] at hbin
  linarith

/-- Odd-sphere corollary (`S^1, S^3, S^5, ...`): `χ(∂Δ^{2m+2}) = 0`. -/
theorem hollowSimplexNerve_eulerChar_odd {X : Type*} {m : ℕ}
    {U : Fin (2 * m + 1 + 2) → Set X} (hU : IsHollowSimplexNerve U) :
    nerveEulerChar U = 0 := by
  rw [hollowSimplexNerve_eulerChar hU, pow_succ, pow_mul]; norm_num

/-- Even-sphere corollary (`S^0, S^2, S^4, ...`): `χ(∂Δ^{2m+1}) = 2`. -/
theorem hollowSimplexNerve_eulerChar_even {X : Type*} {m : ℕ}
    {U : Fin (2 * m + 2) → Set X} (hU : IsHollowSimplexNerve U) :
    nerveEulerChar U = 2 := by
  rw [hollowSimplexNerve_eulerChar hU, pow_mul]; norm_num

/-- **Non-conical obstruction across all dimensions `k : ℕ`:**
for every `k : ℕ`, a hollow `(k + 1)`-simplex cover satisfies `χ(∂Δ^{k+1}) ≠ 1`, ruling out any
simplicial cone or star cover (`ZaslavskyTopologicalCapacityWall.nerveEulerChar_cone_one`). -/
theorem hollowSimplexNerve_not_cone {X : Type*} {k : ℕ} {U : Fin (k + 2) → Set X}
    (hU : IsHollowSimplexNerve U) :
    nerveEulerChar U ≠ 1 ∧
    ¬ ∃ i₀ : Fin (k + 2), ∀ S : Finset (Fin (k + 2)),
        CechSimplex U S → CechSimplex U (insert i₀ S) := by
  have hne1 : nerveEulerChar U ≠ 1 := by
    rw [hollowSimplexNerve_eulerChar hU]
    rcases Nat.even_or_odd k with ⟨m, rfl⟩ | ⟨m, rfl⟩
    · rw [show m + m = 2 * m by omega, pow_mul]; norm_num
    · rw [pow_succ, pow_mul]; norm_num
  refine ⟨hne1, ?_⟩
  rintro ⟨i₀, hcone⟩
  have hne_i0 : (U i₀).Nonempty := by
    simpa [CechSimplex] using hU.1 {i₀} (Finset.singleton_nonempty i₀) fun huniv => by
      have hc := congrArg Finset.card huniv; simp at hc
  exact hne1 (nerveEulerChar_cone_one i₀ hne_i0 hcone)

/-- Homeomorphism invariance of `IsHollowSimplexNerve`. -/
theorem hollowSimplexNerve_homeomorph_iff {X Y : Type*} [TopologicalSpace X] [TopologicalSpace Y]
    {k : ℕ} (h : X ≃ₜ Y) (U : Fin (k + 2) → Set X) :
    IsHollowSimplexNerve (fun i => h '' U i) ↔ IsHollowSimplexNerve U := by
  have hsimp : ∀ S : Finset (Fin (k + 2)),
      CechSimplex (fun i => h '' U i) S ↔ CechSimplex U S := fun S =>
    ⟨fun ⟨y, hy⟩ => ⟨h.symm y, Set.mem_iInter₂.mpr fun i hi => by
        obtain ⟨x, hx, hxy⟩ := Set.mem_iInter₂.mp hy i hi; simpa [← hxy] using hx⟩,
     fun ⟨x, hx⟩ => ⟨h x, Set.mem_iInter₂.mpr fun i hi => ⟨x, Set.mem_iInter₂.mp hx i hi, rfl⟩⟩⟩
  have hempty : (⋂ i : Fin (k + 2), h '' U i) = ∅ ↔ (⋂ i : Fin (k + 2), U i) = ∅ := by
    rw [← Set.not_nonempty_iff_eq_empty, ← Set.not_nonempty_iff_eq_empty]
    exact not_congr (by simpa only [CechSimplex, Finset.mem_univ, Set.iInter_true] using hsimp Finset.univ)
  exact and_congr (forall_congr' fun S => imp_congr_right fun _ => imp_congr_right fun _ => hsimp S) hempty

/-- Contractive residual-stack invariance of `IsHollowSimplexNerve` (`evalResStackHomeomorph`). -/
theorem hollowSimplexNerve_resStack_invariant {X : Type*} [NormedAddCommGroup X] [CompleteSpace X]
    {k : ℕ} (blocks : List ((X → X) × ℝ))
    (h : ∀ b ∈ blocks, 0 ≤ b.2 ∧ b.2 < 1 ∧ ∀ x y : X, ‖b.1 x - b.1 y‖ ≤ b.2 * ‖x - y‖)
    (U : Fin (k + 2) → Set X) :
    IsHollowSimplexNerve (fun i => evalResStack (blocks.map Prod.fst) '' U i) ↔
      IsHollowSimplexNerve U := by
  let e := DecisionTopologyNerve.evalResStackHomeomorph blocks h
  have hfun : (fun i => evalResStack (blocks.map Prod.fst) '' U i) = fun i => e '' U i :=
    funext fun i => Set.ext fun y => by simp [e, DecisionTopologyNerve.evalResStackHomeomorph_apply]
  rw [hfun]; exact hollowSimplexNerve_homeomorph_iff e U

/-- Every chart of `hollowSphereChart k` is open and convex in `Fin (k + 1) → ℝ`. -/
theorem hollowSphereChart_isOpen_and_convex (k : ℕ) (i : Fin (k + 2)) :
    IsOpen (hollowSphereChart k i) ∧ Convex ℝ (hollowSphereChart k i) := by
  unfold hollowSphereChart
  split_ifs with hlt
  · refine ⟨isOpen_lt continuous_const (continuous_apply (⟨i.val, hlt⟩ : Fin (k + 1))),
      fun x hx y hy a b ha hb hab => ?_⟩
    change 0 < a * x ⟨i.val, hlt⟩ + b * y ⟨i.val, hlt⟩
    change 0 < x ⟨i.val, hlt⟩ at hx; change 0 < y ⟨i.val, hlt⟩ at hy
    rcases eq_or_lt_of_le ha with rfl | ha_pos
    · rw [show b = 1 by linarith]; linarith
    · linarith [mul_pos ha_pos hx, mul_nonneg hb hy.le]
  · refine ⟨isOpen_lt (continuous_finsetSum _ fun j _ => continuous_apply j) continuous_const,
      fun x hx y hy a b ha hb hab => ?_⟩
    change ∑ j : Fin (k + 1), (a * x j + b * y j) < 0
    change ∑ j : Fin (k + 1), x j < 0 at hx; change ∑ j : Fin (k + 1), y j < 0 at hy
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
    rcases eq_or_lt_of_le ha with rfl | ha_pos
    · rw [show b = 1 by linarith]; linarith
    · linarith [mul_neg_of_pos_of_neg ha_pos hx, mul_nonpos_of_nonneg_of_nonpos hb hy.le]

/-- The `k + 2` charts of `hollowSphereChart k` cover the punctured space `ℝ^{k+1} \ {0}`. -/
theorem hollowSphereChart_iUnion_eq_punctured (k : ℕ) :
    (⋃ i : Fin (k + 2), hollowSphereChart k i) = {x : Fin (k + 1) → ℝ | x ≠ 0} := by
  ext x
  simp only [Set.mem_iUnion, Set.mem_setOf_eq]
  constructor
  · rintro ⟨i, hi⟩ rfl
    unfold hollowSphereChart at hi
    split_ifs at hi with hlt
    · exact lt_irrefl (0 : ℝ) hi
    · simp at hi
  · intro hne
    by_cases hpos : ∃ j : Fin (k + 1), 0 < x j
    · obtain ⟨j, hj⟩ := hpos
      have hlt : j.castSucc.val < k + 1 := j.isLt
      exact ⟨j.castSucc, by unfold hollowSphereChart; simp only [hlt, ↓reduceDIte, Set.mem_setOf_eq]; exact hj⟩
    · push Not at hpos
      have hex_neg : ∃ j₀ : Fin (k + 1), x j₀ < 0 := by_contra fun hall => by
        push Not at hall; exact hne (funext fun j => le_antisymm (hpos j) (hall j))
      obtain ⟨j₀, hj₀⟩ := hex_neg
      refine ⟨Fin.last (k + 1), ?_⟩
      unfold hollowSphereChart
      simp only [show ¬ (Fin.last (k + 1)).val < k + 1 by simp, ↓reduceDIte, Set.mem_setOf_eq]
      have hsplit := (Finset.add_sum_erase Finset.univ x (Finset.mem_univ j₀)).symm
      have hrest : ∑ j ∈ Finset.univ.erase j₀, x j ≤ 0 := Finset.sum_nonpos fun j _ => hpos j
      linarith

/-- **Geometric realization of `∂Δ^{k+1}` in `ℝ^{k+1}`:**
for every `k : ℕ`, `hollowSphereChart k` satisfies `IsHollowSimplexNerve (hollowSphereChart k)`. -/
theorem hollowSphereChart_isHollowSimplexNerve (k : ℕ) :
    IsHollowSimplexNerve (hollowSphereChart k) := by
  constructor
  · intro S _ hne_univ
    have ⟨i₀, hi₀⟩ : ∃ i₀ : Fin (k + 2), i₀ ∉ S := by_contra fun hall => by
      push Not at hall; exact hne_univ (Finset.eq_univ_iff_forall.mpr hall)
    by_cases hlt0 : i₀.val < k + 1
    · let j₀ : Fin (k + 1) := ⟨i₀.val, hlt0⟩
      let x : Fin (k + 1) → ℝ := fun j => if j = j₀ then -((k + 2 : ℕ) : ℝ) else 1
      refine ⟨x, Set.mem_iInter₂.mpr fun i hiS => ?_⟩
      have hne : i ≠ i₀ := fun h => hi₀ (h ▸ hiS)
      unfold hollowSphereChart
      split_ifs with hlt
      · change 0 < x ⟨i.val, hlt⟩
        have hjne : (⟨i.val, hlt⟩ : Fin (k + 1)) ≠ j₀ := fun h => by
          have hv := congrArg Fin.val h; exact hne (Fin.ext hv)
        simp [x, hjne]
      · change ∑ j : Fin (k + 1), x j < 0
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j₀)]
        have hrest : ∑ j ∈ Finset.univ.erase j₀, x j = (k : ℝ) := by
          have h1 : ∀ j ∈ Finset.univ.erase j₀, x j = (1 : ℝ) := fun j hj => by
            simp [x, (Finset.mem_erase.mp hj).1]
          rw [Finset.sum_congr rfl h1, Finset.sum_const,
            Finset.card_erase_of_mem (Finset.mem_univ j₀), Finset.card_univ, Fintype.card_fin]
          simp
        rw [show x j₀ = -((k + 2 : ℕ) : ℝ) by simp [x], hrest]; push_cast; linarith
    · refine ⟨fun _ => (1 : ℝ), Set.mem_iInter₂.mpr fun i hiS => ?_⟩
      have hne : i ≠ i₀ := fun h => hi₀ (h ▸ hiS)
      have hlt : i.val < k + 1 := by
        have := i.isLt; by_contra hge; exact hne (Fin.ext (by omega))
      unfold hollowSphereChart; simp only [hlt, ↓reduceDIte, Set.mem_setOf_eq]; norm_num
  · ext x
    simp only [Set.mem_iInter, Set.mem_empty_iff_false, iff_false]
    intro hall
    have hpos : ∀ j : Fin (k + 1), 0 < x j := fun j => by
      have hj := hall j.castSucc; unfold hollowSphereChart at hj
      have hlt : j.castSucc.val < k + 1 := j.isLt
      simp only [hlt, ↓reduceDIte, Set.mem_setOf_eq] at hj
      exact hj
    have hneg : ∑ j : Fin (k + 1), x j < 0 := by
      have hlast := hall (Fin.last (k + 1)); unfold hollowSphereChart at hlast
      simpa only [show ¬ (Fin.last (k + 1)).val < k + 1 by simp, ↓reduceDIte, Set.mem_setOf_eq] using hlast
    linarith [Finset.sum_pos (fun j _ => hpos j) Finset.univ_nonempty]

/-- **Arbitrary-`k` geometric `∂Δ^{k+1}` nerve obstruction package:**
unites open-convex charts, exact cover of `ℝ^{k+1} \ {0}`, hollow-simplex nerve, `f`-vector,
Euler characteristic `1 + (-1)^k`, `χ ≠ 1`, and non-convexity of `ℝ^{k+1} \ {0}`. -/
theorem hollowSphereChart_complete_obstruction (k : ℕ) :
    (∀ i : Fin (k + 2), IsOpen (hollowSphereChart k i) ∧ Convex ℝ (hollowSphereChart k i)) ∧
    (⋃ i : Fin (k + 2), hollowSphereChart k i) = {x : Fin (k + 1) → ℝ | x ≠ 0} ∧
    IsHollowSimplexNerve (hollowSphereChart k) ∧
    (∀ j : ℕ, j ≤ k → nerveFVec (hollowSphereChart k) j = Nat.choose (k + 2) (j + 1)) ∧
    nerveFVec (hollowSphereChart k) (k + 1) = 0 ∧
    nerveEulerChar (hollowSphereChart k) = 1 + (-1 : ℤ) ^ k ∧
    nerveEulerChar (hollowSphereChart k) ≠ 1 ∧
    ¬ Convex ℝ {x : Fin (k + 1) → ℝ | x ≠ 0} := by
  have hnerve := hollowSphereChart_isHollowSimplexNerve k
  have hnot_conv : ¬ Convex ℝ {x : Fin (k + 1) → ℝ | x ≠ 0} := fun hconv => by
    let e : Fin (k + 1) → ℝ := fun _ => 1
    have he : e ∈ {x : Fin (k + 1) → ℝ | x ≠ 0} := fun h0 => by
      have := congrFun h0 (0 : Fin (k + 1)); norm_num [e] at this
    have hne : -e ∈ {x : Fin (k + 1) → ℝ | x ≠ 0} := fun h0 => by
      have := congrFun h0 (0 : Fin (k + 1)); norm_num [e] at this
    exact (hconv he hne (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num))
      (funext fun _ => by simp [e])
  exact ⟨hollowSphereChart_isOpen_and_convex k, hollowSphereChart_iUnion_eq_punctured k, hnerve,
    fun _ hj => hollowSimplexNerve_fVec_le hnerve hj, hollowSimplexNerve_fVec_gt hnerve le_rfl,
    hollowSimplexNerve_eulerChar hnerve, (hollowSimplexNerve_not_cone hnerve).1, hnot_conv⟩

/-- **3-D hollow-simplex (`k = 2`) obstruction (`f = (4, 6, 4, 0)`, `χ = 2`):**
certifies the combinatorial `∂Δ³` nerve obstruction on `ℝ³ \ {0}` with `χ(∂Δ³) = 4 - 6 + 4 = 2 ≠ 1`. -/
theorem hollowShell_S2_eulerChar_two :
    nerveFVec (hollowSphereChart 2) 0 = 4 ∧
    nerveFVec (hollowSphereChart 2) 1 = 6 ∧
    nerveFVec (hollowSphereChart 2) 2 = 4 ∧
    nerveFVec (hollowSphereChart 2) 3 = 0 ∧
    nerveEulerChar (hollowSphereChart 2) = 2 := by
  have h := hollowSphereChart_isHollowSimplexNerve 2
  exact ⟨by rw [hollowSimplexNerve_fVec_le h (j := 0) (by omega)]; decide,
    by rw [hollowSimplexNerve_fVec_le h (j := 1) (by omega)]; decide,
    by rw [hollowSimplexNerve_fVec_le h (j := 2) (by omega)]; decide,
    hollowSimplexNerve_fVec_gt h (j := 3) (by omega),
    hollowSimplexNerve_eulerChar_even (m := 1) h⟩

end HollowSimplexSphereObstruction

end

end AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus
