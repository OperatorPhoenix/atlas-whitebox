import Mathlib
import AtlasWhitebox.RDT.ConvexCoverNerveCompleteness.LerayH1Exactness

/-!
# Concrete Geometric 4-Ball Annulus vs. 5-Ball Filled Disk in `ℝ²`

Constructs the 4-ball square ring `ring4Ball` (`H¹ ≠ 0`, nonzero winding cocycle `ring4Cocycle`
with boundary residue `4` and `L∞ ≥ 1` obstruction) and the 5-ball filled disk `disk5Ball`
(`H¹ = 0`, all Čech 1-cocycles globally exact via cone potential `s i = ω 4 i`), culminating in
`ring4_vs_disk5_leray_H1_separation`.
-/

namespace AtlasWhitebox.RDT.ConvexCoverNerveCompleteness

set_option autoImplicit false

open Metric
open EconomicNetworks.Hodge.DiscreteHodge
open EconomicNetworks.Foundations.GluingObstructionSpine

section ConcreteAnnulusVsDisk

/-- Construct a 2-D Euclidean point `(x, y) ∈ EuclideanSpace ℝ (Fin 2)`. -/
def pt2 (x y : ℝ) : EuclideanSpace ℝ (Fin 2) :=
  WithLp.toLp 2 ![x, y]

private theorem norm_sq_pt2_sub (x₁ y₁ x₂ y₂ : ℝ) :
    ‖pt2 x₁ y₁ - pt2 x₂ y₂‖ ^ 2 = (x₁ - x₂) ^ 2 + (y₁ - y₂) ^ 2 := by
  rw [EuclideanSpace.norm_sq_eq]; simp [pt2, Fin.sum_univ_two, Real.norm_eq_abs, sq_abs]

private theorem mem_closedBall_pt2_of_sq {x y cx cy r : ℝ} (hr : 0 ≤ r)
    (hsq : (x - cx) ^ 2 + (y - cy) ^ 2 ≤ r ^ 2) :
    pt2 x y ∈ Metric.closedBall (pt2 cx cy) r := by
  rw [Metric.mem_closedBall, dist_eq_norm]
  have hnorm_sq : ‖pt2 x y - pt2 cx cy‖ ^ 2 ≤ r ^ 2 := by rw [norm_sq_pt2_sub]; exact hsq
  nlinarith [norm_nonneg (pt2 x y - pt2 cx cy), sq_nonneg (r - ‖pt2 x y - pt2 cx cy‖)]

private theorem disjoint_closedBall_of_dist_gt {c₁ c₂ : EuclideanSpace ℝ (Fin 2)} {r : ℝ}
    (hgt : (2 * r) ^ 2 < ‖c₁ - c₂‖ ^ 2) :
    ¬ (Metric.closedBall c₁ r ∩ Metric.closedBall c₂ r).Nonempty := by
  rintro ⟨p, hp1, hp2⟩
  rw [Metric.mem_closedBall, dist_eq_norm] at hp1 hp2
  have htri : ‖c₁ - c₂‖ ≤ ‖p - c₁‖ + ‖p - c₂‖ := by
    rw [show c₁ - c₂ = -(p - c₁) + (p - c₂) by abel]
    exact (norm_add_le _ _).trans_eq (by rw [norm_neg])
  have hsq_le : ‖c₁ - c₂‖ ^ 2 ≤ (2 * r) ^ 2 := pow_le_pow_left₀ (norm_nonneg _) (by linarith) 2
  linarith

/-- The 4 square-corner ball centers `(±1, ±1)` in `ℝ²`. -/
def ring4Center : Fin 4 → EuclideanSpace ℝ (Fin 2)
  | 0 => pt2 (-1) (-1)
  | 1 => pt2 1 (-1)
  | 2 => pt2 1 1
  | 3 => pt2 (-1) 1

/-- 4-ball open-center annulus cover in `ℝ²` with radius `6 / 5`. -/
def ring4Ball (i : Fin 4) : Set (EuclideanSpace ℝ (Fin 2)) :=
  Metric.closedBall (ring4Center i) (6 / 5)

/-- Unit winding 1-cocycle on the 4-ball annulus (`+1` along `0 → 1 → 2 → 3 → 0`, `-1` reversed). -/
def ring4Cocycle (i j : Fin 4) : ℝ :=
  match i.1, j.1 with
  | 0, 1 => 1 | 1, 2 => 1 | 2, 3 => 1 | 3, 0 => 1
  | 1, 0 => -1 | 2, 1 => -1 | 3, 2 => -1 | 0, 3 => -1
  | _, _ => 0

/-- All 4 cyclic boundary edges of `ring4Ball` overlap (witnessed by exact edge midpoints). -/
theorem ring4_adj_overlaps :
    (ring4Ball 0 ∩ ring4Ball 1).Nonempty ∧
    (ring4Ball 1 ∩ ring4Ball 2).Nonempty ∧
    (ring4Ball 2 ∩ ring4Ball 3).Nonempty ∧
    (ring4Ball 3 ∩ ring4Ball 0).Nonempty := by
  refine ⟨⟨pt2 0 (-1), ?_, ?_⟩, ⟨pt2 1 0, ?_, ?_⟩, ⟨pt2 0 1, ?_, ?_⟩, ⟨pt2 (-1) 0, ?_, ?_⟩⟩
  all_goals exact mem_closedBall_pt2_of_sq (by norm_num) (by norm_num)

/-- Opposite diagonal balls `(0, 2)` and `(1, 3)` in `ring4Ball` are strictly disjoint. -/
theorem ring4_diag_disjoint :
    ¬ (ring4Ball 0 ∩ ring4Ball 2).Nonempty ∧
    ¬ (ring4Ball 1 ∩ ring4Ball 3).Nonempty :=
  ⟨disjoint_closedBall_of_dist_gt (by change (2 * (6 / 5 : ℝ)) ^ 2 < ‖pt2 (-1) (-1) - pt2 1 1‖ ^ 2; rw [norm_sq_pt2_sub]; norm_num),
   disjoint_closedBall_of_dist_gt (by change (2 * (6 / 5 : ℝ)) ^ 2 < ‖pt2 1 (-1) - pt2 (-1) 1‖ ^ 2; rw [norm_sq_pt2_sub]; norm_num)⟩

/-- **Zero Distinct Triple Overlaps on the 4-Ball Ring:**
Any triple overlap in `ring4Ball` must repeat an index (no filled 2-simplices). -/
theorem ring4_no_distinct_tripleOverlap {i j k : Fin 4}
    (hij : i ≠ j) (hjk : j ≠ k) (hki : k ≠ i) :
    ¬ TripleOverlap ring4Ball i j k := by
  rintro ⟨p, ⟨hpi, hpj⟩, hpk⟩
  have h02 := ring4_diag_disjoint.1; have h13 := ring4_diag_disjoint.2
  fin_cases i <;> fin_cases j <;> fin_cases k
  all_goals
    first
    | exact hij rfl | exact hjk rfl | exact hki rfl
    | exact h02 ⟨p, hpi, hpj⟩ | exact h02 ⟨p, hpj, hpi⟩
    | exact h02 ⟨p, hpi, hpk⟩ | exact h02 ⟨p, hpk, hpi⟩
    | exact h02 ⟨p, hpj, hpk⟩ | exact h02 ⟨p, hpk, hpj⟩
    | exact h13 ⟨p, hpi, hpj⟩ | exact h13 ⟨p, hpj, hpi⟩
    | exact h13 ⟨p, hpi, hpk⟩ | exact h13 ⟨p, hpk, hpi⟩
    | exact h13 ⟨p, hpj, hpk⟩ | exact h13 ⟨p, hpk, hpj⟩

/-- `ring4Cocycle` is a genuine `IsCech1Cocycle` on `ring4Ball`. -/
theorem ring4Cocycle_isCech1Cocycle : IsCech1Cocycle ring4Ball ring4Cocycle := by
  refine ⟨fun i j _ => by fin_cases i <;> fin_cases j <;> norm_num [ring4Cocycle], fun i j k htri => ?_⟩
  by_cases hij : i = j
  · subst hij; fin_cases i <;> fin_cases k <;> norm_num [ring4Cocycle]
  · by_cases hjk : j = k
    · subst hjk; fin_cases i <;> fin_cases j <;> norm_num [ring4Cocycle]
    · by_cases hki : k = i
      · subst hki; fin_cases k <;> fin_cases j <;> norm_num [ring4Cocycle]
      · exact absurd htri (ring4_no_distinct_tripleOverlap hij hjk hki)

/-- The oriented boundary 4-cycle `0 → 1 → 2 → 3 → 0` in `nerveGraph ring4Ball`. -/
def ring4Cycle : List (OverlapEdge ring4Ball × Bool) :=
  [ (⟨(0, 1), ring4_adj_overlaps.1⟩, true),
    (⟨(1, 2), ring4_adj_overlaps.2.1⟩, true),
    (⟨(2, 3), ring4_adj_overlaps.2.2.1⟩, true),
    (⟨(3, 0), ring4_adj_overlaps.2.2.2⟩, true) ]

theorem ring4Cycle_isWalk : IsWalk (nerveGraph ring4Ball) 0 0 ring4Cycle := by
  simp [ring4Cycle, IsWalk, stepStart, stepEnd, nerveGraph, overlapGraph]

/-- **Non-Exactness and Coupled `L²`/`L∞` Hodge Obstruction of the 4-Ball Annulus (`H¹ ≠ 0`):**
Boundary 4-cycle residue equals `4`, `ring4Cocycle` is not globally exact, and every global
potential pays worst-overlap `L∞` floor `1`. -/
theorem ring4Cocycle_cycle_residue_four_and_nonExact :
    walkSum (nerveCochain ring4Ball ring4Cocycle) ring4Cycle = 4 ∧
    (¬ ∃ s : Fin 4 → ℝ, ∀ i j : Fin 4, (ring4Ball i ∩ ring4Ball j).Nonempty →
      ring4Cocycle i j = s j - s i) ∧
    (∀ s : Fin 4 → ℝ,
      ∃ i j : Fin 4, (ring4Ball i ∩ ring4Ball j).Nonempty ∧
        1 ≤ |ring4Cocycle i j - (s j - s i)|) := by
  have hres : walkSum (nerveCochain ring4Ball ring4Cocycle) ring4Cycle = 4 := by
    norm_num [ring4Cycle, walkSum, stepEval, nerveCochain, ring4Cocycle]
  have hnonexact : ¬ ∃ s : Fin 4 → ℝ, ∀ i j : Fin 4, (ring4Ball i ∩ ring4Ball j).Nonempty →
      ring4Cocycle i j = s j - s i := by
    rintro ⟨s, hs⟩
    have h01 := hs 0 1 ring4_adj_overlaps.1; have h12 := hs 1 2 ring4_adj_overlaps.2.1
    have h23 := hs 2 3 ring4_adj_overlaps.2.2.1; have h30 := hs 3 0 ring4_adj_overlaps.2.2.2
    norm_num [ring4Cocycle] at h01 h12 h23 h30; linarith
  refine ⟨hres, hnonexact, fun s => ?_⟩
  rcases cycle_residue_linf_lower (nerveGraph ring4Ball) (nerveCochain ring4Ball ring4Cocycle) s
    ring4Cycle_isWalk (by simp [ring4Cycle]) with ⟨step, _, hbound⟩
  rw [hres, show (ring4Cycle.length : ℝ) = 4 by norm_num [ring4Cycle],
    show |(4 : ℝ)| / 4 = 1 by norm_num] at hbound
  exact ⟨step.1.1.1, step.1.1.2, step.1.2, by simpa [nerveCochain, d0, nerveGraph, overlapGraph] using hbound⟩

/-- 5-ball filled disk centers in `ℝ²`: the 4 corners of `ring4Center` plus center ball `4 ↦ (0, 0)`. -/
def disk5Center : Fin 5 → EuclideanSpace ℝ (Fin 2)
  | 0 => pt2 (-1) (-1)
  | 1 => pt2 1 (-1)
  | 2 => pt2 1 1
  | 3 => pt2 (-1) 1
  | 4 => pt2 0 0

/-- 5-ball filled disk cover in `ℝ²` (radius `6 / 5`), filling the hole of `ring4Ball`. -/
def disk5Ball (i : Fin 5) : Set (EuclideanSpace ℝ (Fin 2)) :=
  Metric.closedBall (disk5Center i) (6 / 5)

/-- Adding center ball `4` at `(0, 0)` creates all 4 boundary triple overlaps `(0,1,4)`,
`(1,2,4)`, `(2,3,4)`, `(3,0,4)` witnessed by the 4 edge midpoints. -/
theorem disk5_four_tripleOverlaps :
    TripleOverlap disk5Ball 0 1 4 ∧
    TripleOverlap disk5Ball 1 2 4 ∧
    TripleOverlap disk5Ball 2 3 4 ∧
    TripleOverlap disk5Ball 3 0 4 := by
  refine ⟨⟨pt2 0 (-1), ⟨?_, ?_⟩, ?_⟩, ⟨pt2 1 0, ⟨?_, ?_⟩, ?_⟩,
    ⟨pt2 0 1, ⟨?_, ?_⟩, ?_⟩, ⟨pt2 (-1) 0, ⟨?_, ?_⟩, ?_⟩⟩
  all_goals exact mem_closedBall_pt2_of_sq (by norm_num) (by norm_num)

private theorem disk5_diag_disjoint :
    ¬ (disk5Ball 0 ∩ disk5Ball 2).Nonempty ∧
    ¬ (disk5Ball 1 ∩ disk5Ball 3).Nonempty :=
  ⟨disjoint_closedBall_of_dist_gt (by change (2 * (6 / 5 : ℝ)) ^ 2 < ‖pt2 (-1) (-1) - pt2 1 1‖ ^ 2; rw [norm_sq_pt2_sub]; norm_num),
   disjoint_closedBall_of_dist_gt (by change (2 * (6 / 5 : ℝ)) ^ 2 < ‖pt2 1 (-1) - pt2 (-1) 1‖ ^ 2; rw [norm_sq_pt2_sub]; norm_num)⟩

/-- **Boundary 4-Cycle Residue Vanishes Identically on `disk5Ball`:**
For every `IsCech1Cocycle disk5Ball ω`, summing the 4 filled triple-overlap identities cancels
all 4 interior spokes and forces `ω 0 1 + ω 1 2 + ω 2 3 + ω 3 0 = 0`. -/
theorem disk5_boundary_residue_zero_for_all_cocycles {ω : Fin 5 → Fin 5 → ℝ}
    (hω : IsCech1Cocycle disk5Ball ω) :
    ω 0 1 + ω 1 2 + ω 2 3 + ω 3 0 = 0 := by
  have ht := disk5_four_tripleOverlaps
  linarith [hω.2 0 1 4 ht.1, hω.2 1 2 4 ht.2.1, hω.2 2 3 4 ht.2.2.1, hω.2 3 0 4 ht.2.2.2,
    hω.1 0 4 (let ⟨x, hx⟩ := ht.1; ⟨x, hx.1.1, hx.2⟩),
    hω.1 1 4 (let ⟨x, hx⟩ := ht.1; ⟨x, hx.1.2, hx.2⟩),
    hω.1 2 4 (let ⟨x, hx⟩ := ht.2.1; ⟨x, hx.1.2, hx.2⟩),
    hω.1 3 4 (let ⟨x, hx⟩ := ht.2.2.1; ⟨x, hx.1.2, hx.2⟩)]

/-- **Universal Global Exactness on the 5-Ball Filled Disk (`H¹(Nerve(disk5Ball)) = 0`):**
Every `IsCech1Cocycle disk5Ball ω` is globally exact, witnessed explicitly by `s i := ω 4 i`. -/
theorem disk5_all_cocycles_globally_exact {ω : Fin 5 → Fin 5 → ℝ}
    (hω : IsCech1Cocycle disk5Ball ω) :
    ∃ s : Fin 5 → ℝ, ∀ i j : Fin 5, (disk5Ball i ∩ disk5Ball j).Nonempty →
      ω i j = s j - s i := by
  refine ⟨fun i => ω 4 i, fun i j hij => ?_⟩
  dsimp only
  have h44 : ω 4 4 = 0 := cech1Cocycle_diag_zero hω ⟨disk5Center 4, Metric.mem_closedBall_self (by norm_num)⟩
  have htri4 : ∀ {a b : Fin 5}, TripleOverlap disk5Ball a b 4 → ω a b = ω 4 b - ω 4 a := fun hab => by
    linarith [hω.2 _ _ 4 hab, hω.1 _ 4 (let ⟨x, hx⟩ := hab; ⟨x, hx.1.2, hx.2⟩)]
  have hflip : ∀ {a b : Fin 5}, TripleOverlap disk5Ball a b 4 → TripleOverlap disk5Ball b a 4 :=
    fun ⟨x, ⟨ha, hb⟩, h4⟩ => ⟨x, ⟨hb, ha⟩, h4⟩
  have ht := disk5_four_tripleOverlaps
  have h02 := disk5_diag_disjoint.1; have h13 := disk5_diag_disjoint.2
  by_cases heq : i = j
  · subst heq; rw [cech1Cocycle_diag_zero hω ⟨disk5Center i, Metric.mem_closedBall_self (by norm_num)⟩]; ring
  by_cases hi4 : i = 4
  · subst hi4; rw [h44]; ring
  by_cases hj4 : j = 4
  · subst hj4; rw [hω.1 i 4 hij, h44]; ring
  have hcase : ∀ a b : Fin 5, a ≠ b → a ≠ 4 → b ≠ 4 →
      (a = 0 ∧ b = 1) ∨ (a = 1 ∧ b = 0) ∨ (a = 1 ∧ b = 2) ∨ (a = 2 ∧ b = 1) ∨
      (a = 2 ∧ b = 3) ∨ (a = 3 ∧ b = 2) ∨ (a = 3 ∧ b = 0) ∨ (a = 0 ∧ b = 3) ∨
      (a = 0 ∧ b = 2) ∨ (a = 2 ∧ b = 0) ∨ (a = 1 ∧ b = 3) ∨ (a = 3 ∧ b = 1) := by decide
  rcases hcase i j heq hi4 hj4 with
    ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ |
    ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  · exact htri4 ht.1
  · exact htri4 (hflip ht.1)
  · exact htri4 ht.2.1
  · exact htri4 (hflip ht.2.1)
  · exact htri4 ht.2.2.1
  · exact htri4 (hflip ht.2.2.1)
  · exact htri4 ht.2.2.2
  · exact htri4 (hflip ht.2.2.2)
  · exact absurd hij h02
  · exact absurd (by rwa [Set.inter_comm] at hij) h02
  · exact absurd hij h13
  · exact absurd (by rwa [Set.inter_comm] at hij) h13

/-- **Master Annulus-vs-Disk Leray `H¹` Separation Theorem:**
There exist concrete closed-ball covers `B4` (4-ball ring) and `B5` (5-ball filled disk) in `ℝ²`
such that `B4` admits a non-exact Čech 1-cocycle (`H¹ ≠ 0`), while adding the single center ball
in `B5` forces every Čech 1-cocycle to be globally exact (`H¹ = 0`). -/
theorem ring4_vs_disk5_leray_H1_separation :
    ∃ (B4 : Fin 4 → Set (EuclideanSpace ℝ (Fin 2)))
      (B5 : Fin 5 → Set (EuclideanSpace ℝ (Fin 2)))
      (ω4 : Fin 4 → Fin 4 → ℝ),
      IsCech1Cocycle B4 ω4 ∧
      (¬ ∃ s : Fin 4 → ℝ, ∀ i j : Fin 4, (B4 i ∩ B4 j).Nonempty → ω4 i j = s j - s i) ∧
      (∀ ω5 : Fin 5 → Fin 5 → ℝ, IsCech1Cocycle B5 ω5 →
        ∃ s : Fin 5 → ℝ, ∀ i j : Fin 5, (B5 i ∩ B5 j).Nonempty → ω5 i j = s j - s i) :=
  ⟨ring4Ball, disk5Ball, ring4Cocycle, ring4Cocycle_isCech1Cocycle,
   ring4Cocycle_cycle_residue_four_and_nonExact.2.1,
   fun _ hω5 => disk5_all_cocycles_globally_exact hω5⟩

end ConcreteAnnulusVsDisk

end AtlasWhitebox.RDT.ConvexCoverNerveCompleteness
