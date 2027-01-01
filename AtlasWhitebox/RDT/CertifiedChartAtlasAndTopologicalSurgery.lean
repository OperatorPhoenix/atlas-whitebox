import Mathlib
import AlgebraicInference.Geometry.MultiChartCechTubeDescent
import AlgebraicInference.Foundations.FiniteStoneZaslavskyCore
import AlgebraicInference.Foundations.ZaslavskyAndDepthL
import AlgebraicInference.Foundations.ReLUArbitraryDimWall
import AlgebraicInference.Compilers.SemanticCircuitRecompilation
import AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall.SimplicialNerveEulerChar
import AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus
import AtlasWhitebox.Foundations.ConstructReadbackBettiBridge
import AlgebraicInference.Rollout.MultiChartMicroAtlasAndSpeculativeGuard

/-!
# Unified Certified Chart Atlas, Overlap Čech Nerve & Topological Surgery

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) unification turning the program's overlapping local chart atlas into one
first-class mathematical object bridging datasheets (`LocalDirectionalChart`), Resultant Decision
Topology (`BallCover`, `IsCertifiedCover`, `nerveNonemptySimplices`, `simplicialBetti`),
speculative execution (`speculative_atlas_guard_exact`), and topological surgery:

1. **First-Class `CertifiedChartAtlas` (Static, Single-Evaluation Affine-Tube Chart / Sheet):**
   - `CertifiedChartAtlas`, `ballSet`, `toBallCover`, `atlas_mem_decisionCell`,
     `atlas_isCertifiedCover` (plugging directly into `Zero-Missed-Island`).
   - *Scope note:* `LocalDirectionalChart` realizes the static, single-evaluation, ideal-real,
     sufficient-guard special case of a chart/datasheet; general multi-sheet bridges,
     joint-original pullback spans, multi-step continuations, and native `Binary32` rounding-cell
     transfers are formalized in the companion `FiberedChartAtlas*` modules.
2. **Automatic Overlap-Forced Coherence & Zero-Ambiguity Partition (`CA1`, `CA2`):**
   - `strictWinner_unique`: at any input `x`, at most one class is a strict winner.
   - `atlas_overlap_auto_consistent`: any nonempty overlap `U_i ∩ U_j` automatically forces
     `A.win i = A.win j` (no external consistency hypothesis required).
   - `atlas_connected_component_constant_winner`: overlap-connected components share one winner
     (`H⁰` descent), and charts with distinct winners are provably disjoint
     (`atlas_distinct_winners_disjoint`).
   - `atlas_overlap_frame_defect_bound` & `atlas_triple_overlap_cocycle_zero`: lifts affine
     transition bounds and exact triple-overlap 2-cocycle closure directly onto the atlas.
3. **Atlas Čech Nerve & Exact Simplicial Eckmann–Hodge Betti Spectrum (`CA3`):**
   - `atlas_nerve_eq_geometric_ball_nerve`: decision-filtered nerve equals pure geometric ball
     overlap nerve identically on every certified sub-atlas `S`.
   - `atlas_betti_eq_hodge_harmonic_dim`: every degree-`q` Betti number of the certified atlas
     equals the harmonic kernel dimension of its Eckmann–Hodge Laplacian `L_q`.
4. **Overlap-Independent Speculative Atlas Dispatch (`CA4`):**
   - `atlas_dispatch_overlap_independent` & `atlas_speculative_dispatch_globally_exact`: chart
     selection has zero seam ambiguity on overlaps and reproduces `A.decide` globally with
     `OUT_OF_ATLAS` fallback.
5. **Atlas-Level Topological Surgery & Overlap Impossibility Converse (`CA5`, `CA6`):**
   - `atlas_topological_surgery_active_flip_and_protected_betti_invariant`: active charts flip to
     `win_new`, protected sub-atlas `S_prot` stays an `IsCertifiedCover`, and its full simplicial
     Eckmann–Hodge Betti spectrum `β_q` (`∀ q : ℕ`) is strictly preserved (via
     `SemanticCircuitRecompilation.construct_readback_identical_betti_spectrum`).
   - `atlas_incompatible_overlap_surgery_impossible`: converse proving NO edited model can flip an
     active chart to `y_new ≠ A.win i_prot` when it overlaps a protected chart `i_prot`.
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.CertifiedChartAtlasAndTopologicalSurgery

open scoped BigOperators
open Finset Metric
open AlgebraicInference.Foundations.DecisionNerveCore
open AlgebraicInference.Foundations.MarginBallCore
open AlgebraicInference.Foundations.OverlapGraphAndSeparationWall
open AlgebraicInference.Foundations.FiniteStoneZaslavskyCore
open AlgebraicInference.Foundations.ZaslavskyAndDepthL
open AlgebraicInference.Foundations.ReLUArbitraryDimWall
open AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall
open AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus
open AlgebraicInference.Compilers.SemanticCircuitRecompilation
open AtlasWhitebox.Foundations.ConstructReadbackBettiBridge
open AlgebraicInference.Rollout.MultiChartMicroAtlasAndSpeculativeGuard
open AlgebraicInference.Geometry.MultiChartCechTubeDescent

noncomputable section

/-! ## Section 1: First-Class `CertifiedChartAtlas` Object -/

/-- A certified atlas of overlapping local directional charts covering regions of `E` with
    sound per-chart affine tubes and strict local winner certificates. -/
structure CertifiedChartAtlas (E F Y ι : Type*)
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F] where
  chart : ι → LocalDirectionalChart E F
  win : ι → Y
  hostRep : E → F
  score : Y → E → ℝ
  decide : E → Y
  sound : ∀ i : ι, (chart i).SoundFor hostRep
  strictWin : ∀ i : ι, ∀ x ∈ Metric.closedBall (chart i).center (chart i).radius,
    IsStrictWinner score (win i) x
  decide_eq_of_strictWin : ∀ (x : E) (y : Y), IsStrictWinner score y x → decide x = y

/-- Closed ball domain `U_i = closedBall c_i r_i` of chart `i`. -/
def CertifiedChartAtlas.ballSet {E F Y ι : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (A : CertifiedChartAtlas E F Y ι) (i : ι) : Set E :=
  Metric.closedBall (A.chart i).center (A.chart i).radius

/-- Canonical `BallCover` extracted from a `CertifiedChartAtlas`. -/
def CertifiedChartAtlas.toBallCover {E F Y ι : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (A : CertifiedChartAtlas E F Y ι) : BallCover E Y ι where
  center := fun i => (A.chart i).center
  radius := fun i => (A.chart i).radius
  label := A.win

/-- Every chart ball lies inside the decision cell of its certified winner. -/
theorem CertifiedChartAtlas.mem_decisionCell {E F Y ι : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (A : CertifiedChartAtlas E F Y ι) (i : ι) :
    A.ballSet i ⊆ decisionCell A.decide (A.win i) := fun x hx =>
  A.decide_eq_of_strictWin x (A.win i) (A.strictWin i x hx)

/-- Any region `K_set` covered by a finite sub-atlas `S` automatically satisfies
    `IsCertifiedCover` (plugging directly into `Zero-Missed-Island`). -/
theorem CertifiedChartAtlas.isCertifiedCover {E F Y ι : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (A : CertifiedChartAtlas E F Y ι) {K_set : Set E} {S : Finset ι}
    (hcov : K_set ⊆ ⋃ i ∈ S, A.ballSet i) :
    IsCertifiedCover A.decide K_set S A.toBallCover :=
  ⟨hcov, fun i _ _ hx => A.mem_decisionCell i hx⟩

/-! ## Section 2: Automatic Overlap-Forced Coherence & Partition Laws (`CA1`, `CA2`) -/

/-- Strict winner uniqueness at any input `x`. -/
theorem strictWinner_unique {E Y : Type*} (s : Y → E → ℝ) {x : E} {y₁ y₂ : Y}
    (h1 : IsStrictWinner s y₁ x) (h2 : IsStrictWinner s y₂ x) :
    y₁ = y₂ := by
  by_contra hne
  have hlt1 : s y₂ x < s y₁ x := h1 y₂ (Ne.symm hne)
  have hlt2 : s y₁ x < s y₂ x := h2 y₁ hne
  linarith

/-- **Automatic Overlap Coherence (`CA1a`):**
whenever two charts of a `CertifiedChartAtlas` overlap at even a single point `x ∈ U_i ∩ U_j`,
their certified winners are automatically equal (`A.win i = A.win j`). -/
theorem atlas_overlap_auto_consistent {E F Y ι : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (A : CertifiedChartAtlas E F Y ι) {i j : ι}
    (hov : CoverOverlap A.ballSet i j) :
    A.win i = A.win j := by
  rcases hov with ⟨x, hxi, hxj⟩
  exact strictWinner_unique A.score (A.strictWin i x hxi) (A.strictWin j x hxj)

/-- **Zero-Ambiguity Disjointness (`CA1b`):**
charts with distinct certified winners (`A.win i ≠ A.win j`) have disjoint domain balls. -/
theorem atlas_distinct_winners_disjoint {E F Y ι : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (A : CertifiedChartAtlas E F Y ι) {i j : ι}
    (hne : A.win i ≠ A.win j) :
    Disjoint (A.ballSet i) (A.ballSet j) := by
  rw [Set.disjoint_left]
  intro x hxi hxj
  exact hne (atlas_overlap_auto_consistent A ⟨x, hxi, hxj⟩)

/-- **Overlap-Connected `H⁰` Descent (`CA1c`):**
every overlap-connected chain of charts in `A` shares a single constant winner. -/
theorem atlas_connected_component_constant_winner {E F Y ι : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (A : CertifiedChartAtlas E F Y ι) {i j : ι}
    (hchain : Relation.ReflTransGen (CoverOverlap A.ballSet) i j) :
    A.win i = A.win j := by
  induction hchain with
  | refl => rfl
  | tail _ hstep ih => exact ih.trans (atlas_overlap_auto_consistent A hstep)

/-- **Atlas Overlap Transition Defect & Exact Triple-Overlap 2-Cocycle (`CA2`):**
on overlaps, affine chart surrogates agree up to `δ_i + δ_j`, and triple-overlap frame transitions
close identically to `0`. -/
theorem atlas_overlap_frame_defect_and_cocycle {E F Y ι : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (A : CertifiedChartAtlas E F Y ι) (i j k : ι) (x : E) :
    (x ∈ A.ballSet i → x ∈ A.ballSet j →
      ‖overlapFrameDefect (A.chart i) (A.chart j) x‖ ≤
        (A.chart i).slack + (A.chart j).slack) ∧
    overlapFrameDefect (A.chart i) (A.chart j) x +
      overlapFrameDefect (A.chart j) (A.chart k) x +
      overlapFrameDefect (A.chart k) (A.chart i) x = 0 :=
  ⟨fun hxi hxj => overlap_frame_defect_bound A.hostRep (A.chart i) (A.chart j)
      (A.sound i) (A.sound j) hxi hxj,
    triple_overlap_cocycle_zero (A.chart i) (A.chart j) (A.chart k) x⟩

/-! ## Section 3: Atlas Čech Nerve & Exact Simplicial Eckmann–Hodge Betti Spectrum (`CA3`) -/

/-- Filtering a certified chart ball by its winner decision cell leaves the ball unchanged. -/
theorem atlas_ball_inter_decisionCell_eq {E F Y ι : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (A : CertifiedChartAtlas E F Y ι) (i : ι) :
    A.ballSet i ∩ decisionCell A.decide (A.win i) = A.ballSet i :=
  Set.inter_eq_left.mpr (A.mem_decisionCell i)

/-- **Exact Geometric-vs-Decision Nerve Identity (`CA3a`):**
on any finite sub-atlas `S`, the decision-filtered Čech nerve equals the pure geometric overlap
nerve of the chart balls identically. -/
theorem atlas_nerve_eq_geometric_ball_nerve {E F Y ι : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    [Fintype ι] [DecidableEq ι]
    (A : CertifiedChartAtlas E F Y ι) (S : Finset ι) :
    nerveNonemptySimplices
      (fun i : {j : ι // j ∈ S} => A.ballSet i.1 ∩ decisionCell A.decide (A.win i.1)) =
    nerveNonemptySimplices (fun i : {j : ι // j ∈ S} => A.ballSet i.1) := by
  have hfun :
      (fun i : {j : ι // j ∈ S} => A.ballSet i.1 ∩ decisionCell A.decide (A.win i.1)) =
      (fun i : {j : ι // j ∈ S} => A.ballSet i.1) := by
    funext i
    exact atlas_ball_inter_decisionCell_eq A i.1
  rw [hfun]

/-- **Atlas Betti = Eckmann–Hodge Harmonic Dimension (`CA3b`):**
for every degree `q : ℕ`, the `q`-th simplicial Betti number of a certified sub-atlas `S` equals
the harmonic kernel dimension of its Eckmann–Hodge Laplacian `L_q`. -/
theorem atlas_betti_eq_hodge_harmonic_dim {E F Y ι : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    [Fintype ι] [LinearOrder ι]
    (A : CertifiedChartAtlas E F Y ι) (S : Finset ι) (q : ℕ) :
    let K := nerveNonemptySimplices (fun i : {j : ι // j ∈ S} => A.ballSet i.1)
    let hK := nerve_isSimplicialComplex (fun i : {j : ι // j ∈ S} => A.ballSet i.1)
    Module.finrank ℝ (LinearMap.ker (hodgeLaplacian K hK q)) =
      simplicialBetti K hK q :=
  hodge_harmonic_finrank_eq_betti _ _ q

/-! ## Section 4: Overlap-Independent Speculative Atlas Dispatch (`CA4`) -/

/-- **Overlap-Independent Atlas Dispatch (`CA4a`):**
any two covering charts containing `x` dispatch the identical decision (`0` seam ambiguity),
matching `A.decide x`. -/
theorem atlas_dispatch_overlap_independent {E F Y ι : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (A : CertifiedChartAtlas E F Y ι) {i j : ι} {x : E}
    (hxi : x ∈ A.ballSet i) (hxj : x ∈ A.ballSet j) :
    A.win i = A.win j ∧ A.win i = A.decide x := by
  have heq : A.win i = A.win j := atlas_overlap_auto_consistent A ⟨x, hxi, hxj⟩
  have hd : A.decide x = A.win i := A.mem_decisionCell i hxi
  exact ⟨heq, hd.symm⟩

/-- **Global Exactness of Certified Atlas Dispatch with `OUT_OF_ATLAS` Fallback (`CA4b`):**
dispatching in-atlas queries to any covering chart's constant winner `A.win i` and escalating
out-of-atlas queries to `A.decide x` equals `A.decide x` everywhere on `E`. -/
theorem atlas_speculative_dispatch_globally_exact {E F Y ι : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (A : CertifiedChartAtlas E F Y ι) (S : Finset ι)
    (dispatch : E → Y) (x : E)
    (hin : (∃ i ∈ S, x ∈ A.ballSet i) → ∃ i ∈ S, x ∈ A.ballSet i ∧ dispatch x = A.win i)
    (hout : (¬ ∃ i ∈ S, x ∈ A.ballSet i) → dispatch x = A.decide x) :
    dispatch x = A.decide x :=
  speculative_atlas_guard_exact A.decide (fun i _ => A.win i) A.ballSet S
    (fun i _ _z hz => (A.mem_decisionCell i hz).symm) dispatch x hin hout

/-! ## Section 5: Atlas-Level Topological Surgery & Overlap Impossibility Converse (`CA5`, `CA6`) -/

/-- **Atlas-Level Topological Surgery & Protected Sub-Atlas Betti Invariance (`CA5`):**
under an edited model `(s_edit, D_edit)` that flips active charts `i ∈ S_act` to `win_new i` while
preserving strict winners on protected sub-atlas `S_prot`:
1. Every active chart flips cleanly (`D_edit x = win_new i`);
2. Protected sub-atlas `S_prot` remains a certified cover (`IsCertifiedCover D_edit K_prot S_prot`);
3. The **entire simplicial Eckmann–Hodge Betti spectrum `β_q`** (`∀ q : ℕ`) of the protected
   sub-atlas `S_prot` is strictly invariant before and after surgery! -/
theorem atlas_topological_surgery_active_flip_and_protected_betti_invariant
    {E F Y ι : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    [Fintype Y] [DecidableEq Y] [Fintype ι] [LinearOrder ι]
    (A : CertifiedChartAtlas E F Y ι)
    (s_edit : Y → E → ℝ) (D_edit : E → Y)
    (hD_edit : ∀ (x : E) (y : Y), IsStrictWinner s_edit y x → D_edit x = y)
    (S_act S_prot : Finset ι) (win_new : ι → Y) (K_prot : Set E)
    (hcov_prot : K_prot ⊆ ⋃ i ∈ S_prot, A.ballSet i)
    (hact : ∀ i ∈ S_act, ∀ x ∈ A.ballSet i, IsStrictWinner s_edit (win_new i) x)
    (hprot : ∀ i ∈ S_prot, ∀ x ∈ A.ballSet i, IsStrictWinner s_edit (A.win i) x) :
    (∀ i ∈ S_act, ∀ x ∈ A.ballSet i, D_edit x = win_new i) ∧
    IsCertifiedCover D_edit K_prot S_prot A.toBallCover ∧
    (∀ q : ℕ,
      simplicialBetti
        (nerveNonemptySimplices (fun i : {j : ι // j ∈ S_prot} =>
          A.ballSet i.1 ∩ decisionCell D_edit (A.win i.1)))
        (nerve_isSimplicialComplex _) q =
      simplicialBetti
        (nerveNonemptySimplices (fun i : {j : ι // j ∈ S_prot} =>
          A.ballSet i.1 ∩ decisionCell A.decide (A.win i.1)))
        (nerve_isSimplicialComplex _) q) := by
  have heq_prot : ∀ i ∈ S_prot, ∀ x ∈ Metric.closedBall (A.toBallCover.center i) (A.toBallCover.radius i),
      D_edit x = A.decide x := fun i hi x hx => by
    have h1 : D_edit x = A.win i := hD_edit x (A.win i) (hprot i hi x hx)
    have h2 : A.decide x = A.win i := A.mem_decisionCell i hx
    rw [h1, h2]
  have hcov_base : IsCertifiedCover A.decide K_prot S_prot A.toBallCover :=
    A.isCertifiedCover hcov_prot
  refine ⟨fun i hi x hx => hD_edit x (win_new i) (hact i hi x hx),
    construct_readback_isCertifiedCover A.decide D_edit K_prot S_prot A.toBallCover hcov_base heq_prot,
    fun q => construct_readback_identical_betti_spectrum A.decide D_edit S_prot A.toBallCover heq_prot q⟩

/-- **Overlap-Topology Surgery Impossibility Converse (`CA6`):**
if an active target chart `i_act` overlaps a protected chart `i_prot` (`CoverOverlap A.ballSet i_act i_prot`)
and requests a new winner `y_new ≠ A.win i_prot`, then NO deterministic edited model `D_edit` can
simultaneously satisfy the active flip and protect `i_prot`. -/
theorem atlas_incompatible_overlap_surgery_impossible
    {E F Y ι : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (A : CertifiedChartAtlas E F Y ι) {i_act i_prot : ι} {y_new : Y}
    (hov : CoverOverlap A.ballSet i_act i_prot)
    (hne : y_new ≠ A.win i_prot) :
    ¬ ∃ D_edit : E → Y,
      (∀ x ∈ A.ballSet i_act, D_edit x = y_new) ∧
      (∀ x ∈ A.ballSet i_prot, D_edit x = A.win i_prot) := by
  rintro ⟨D_edit, hact, hprot⟩
  rcases hov with ⟨x, hxa, hxp⟩
  have h1 : D_edit x = y_new := hact x hxa
  have h2 : D_edit x = A.win i_prot := hprot x hxp
  exact hne (h1.symm.trans h2)

end

end AtlasWhitebox.RDT.CertifiedChartAtlasAndTopologicalSurgery
