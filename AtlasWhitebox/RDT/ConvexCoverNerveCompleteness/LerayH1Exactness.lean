import Mathlib
import EconomicNetworks.Hodge.DiscreteHodge
import EconomicNetworks.Foundations.GluingObstructionSpine

/-!
# Triple-Overlap 2-Simplex Čech 1-Cocycles and Leray `H¹` Exactness

Formalizes the directed overlap nerve `nerveGraph`, abelian Čech 1-cocycles `IsCech1Cocycle`,
filled triple-overlap 2-simplex boundary chains (`triangleBoundaryChain`), `∂₁ ∘ ∂₂ = 0`
(`triangleBoundaryChain_in_cycleSpace`), simplicial 2-boundary annihilation
(`cech1Cocycle_annihilates_2boundary`), walk-chain duality (`walkSum_eq_inner_walkChain`), and
finite discrete Leray `H¹` exactness (`leray_H1_exact_of_all_cycles_filled`).
-/

namespace AtlasWhitebox.RDT.ConvexCoverNerveCompleteness

set_option autoImplicit false

open scoped BigOperators
open Finset
open EconomicNetworks.Hodge.DiscreteHodge
open EconomicNetworks.Foundations.GluingObstructionSpine

section LerayH1Exactness

variable {X I : Type*}

/-- Triple-overlap 2-simplex predicate on a cover `B : I → Set X`. -/
def TripleOverlap (B : I → Set X) (i j k : I) : Prop :=
  (B i ∩ B j ∩ B k).Nonempty

/-- Directed overlap edge subtype `{ (i, j) | B i ∩ B j ≠ ∅ }`. -/
abbrev OverlapEdge (B : I → Set X) :=
  { p : I × I // (B p.1 ∩ B p.2).Nonempty }

/-- Directed overlap nerve 1-skeleton wired directly to `GluingObstructionSpine.overlapGraph`. -/
def nerveGraph (B : I → Set X) : DirGraph I (OverlapEdge B) :=
  overlapGraph (fun e => e.1.1) (fun e => e.1.2)

/-- Abelian (`ℝ`-valued) Čech 1-cocycle on the 2-skeleton of the cover nerve:
antisymmetric on pairwise overlaps and vanishing around every triple-overlap 2-simplex. -/
def IsCech1Cocycle (B : I → Set X) (ω : I → I → ℝ) : Prop :=
  (∀ i j : I, (B i ∩ B j).Nonempty → ω i j = -ω j i) ∧
    (∀ i j k : I, TripleOverlap B i j k → ω i j + ω j k + ω k i = 0)

/-- View `ω : I → I → ℝ` as a `DiscreteHodge` 1-cochain on `nerveGraph B`. -/
def nerveCochain (B : I → Set X) (ω : I → I → ℝ) (e : OverlapEdge B) : ℝ :=
  ω e.1.1 e.1.2

/-- Unit edge indicator 1-chain on `OverlapEdge B`. -/
def edgeIndicator [DecidableEq I] {B : I → Set X} (e₀ : OverlapEdge B) : OverlapEdge B → ℝ :=
  fun e => if e = e₀ then 1 else 0

/-- Extract the three directed boundary edges `(i, j), (j, k), (k, i)` of a triple overlap. -/
def triEdge1 {B : I → Set X} {i j k : I} (htri : TripleOverlap B i j k) : OverlapEdge B :=
  ⟨(i, j), let ⟨x, hx⟩ := htri; ⟨x, hx.1.1, hx.1.2⟩⟩

def triEdge2 {B : I → Set X} {i j k : I} (htri : TripleOverlap B i j k) : OverlapEdge B :=
  ⟨(j, k), let ⟨x, hx⟩ := htri; ⟨x, hx.1.2, hx.2⟩⟩

def triEdge3 {B : I → Set X} {i j k : I} (htri : TripleOverlap B i j k) : OverlapEdge B :=
  ⟨(k, i), let ⟨x, hx⟩ := htri; ⟨x, hx.2, hx.1.1⟩⟩

/-- Oriented 3-step boundary walk `i → j → k → i` of a filled triple-overlap 2-simplex. -/
def triangleWalk (B : I → Set X) {i j k : I} (htri : TripleOverlap B i j k) :
    List (OverlapEdge B × Bool) :=
  [(triEdge1 htri, true), (triEdge2 htri, true), (triEdge3 htri, true)]

/-- Simplicial 2-boundary 1-chain `∂₂[i, j, k] = 1_{(i,j)} + 1_{(j,k)} + 1_{(k,i)}`. -/
def triangleBoundaryChain [DecidableEq I] (B : I → Set X) {i j k : I}
    (htri : TripleOverlap B i j k) : OverlapEdge B → ℝ :=
  edgeIndicator (triEdge1 htri) + edgeIndicator (triEdge2 htri) + edgeIndicator (triEdge3 htri)

/-- 1-chain associated to an oriented walk `γ` in `nerveGraph B`. -/
def walkChain [DecidableEq I] {B : I → Set X} : List (OverlapEdge B × Bool) → OverlapEdge B → ℝ
  | [] => 0
  | s :: ws =>
      fun e => (if s.2 then edgeIndicator s.1 e else -edgeIndicator s.1 e) + walkChain ws e

theorem cech1Cocycle_diag_zero {B : I → Set X} {ω : I → I → ℝ}
    (hω : IsCech1Cocycle B ω) {i : I} (hi : (B i).Nonempty) :
    ω i i = 0 := by
  have hii : (B i ∩ B i).Nonempty := by rwa [Set.inter_self]
  linarith [hω.1 i i hii]

theorem triangleWalk_isWalk (B : I → Set X) {i j k : I} (htri : TripleOverlap B i j k) :
    IsWalk (nerveGraph B) i i (triangleWalk B htri) := by
  simp [triangleWalk, IsWalk, stepStart, stepEnd, nerveGraph, overlapGraph,
    triEdge1, triEdge2, triEdge3]

/-- **Every Triple-Overlap 3-Cycle Has Zero `DiscreteHodge` Residue:**
For every `IsCech1Cocycle B ω` and every triple overlap `htri`, `walkSum` vanishes. -/
theorem tripleOverlap_triangle_residue_zero {B : I → Set X} {ω : I → I → ℝ}
    (hω : IsCech1Cocycle B ω) {i j k : I} (htri : TripleOverlap B i j k) :
    walkSum (nerveCochain B ω) (triangleWalk B htri) = 0 := by
  simp only [triangleWalk, walkSum, stepEval, ↓reduceIte, nerveCochain, triEdge1, triEdge2, triEdge3,
    add_zero]
  linarith [hω.2 i j k htri]

theorem sum_mul_edgeIndicator [DecidableEq I] {B : I → Set X} [Fintype (OverlapEdge B)]
    (c : OverlapEdge B → ℝ) (e₀ : OverlapEdge B) :
    ∑ e : OverlapEdge B, c e * edgeIndicator e₀ e = c e₀ := by
  rw [Finset.sum_eq_single e₀]
  · simp [edgeIndicator]
  · intro e _ he; simp [edgeIndicator, he]
  · intro hmem; exact absurd (Finset.mem_univ e₀) hmem

private lemma sum_mul_triangleBoundaryChain [DecidableEq I] {B : I → Set X} [Fintype (OverlapEdge B)]
    (c : OverlapEdge B → ℝ) {i j k : I} (htri : TripleOverlap B i j k) :
    ∑ e : OverlapEdge B, c e * triangleBoundaryChain B htri e =
      c (triEdge1 htri) + c (triEdge2 htri) + c (triEdge3 htri) := by
  have hterm : ∀ e : OverlapEdge B, c e * triangleBoundaryChain B htri e =
      c e * edgeIndicator (triEdge1 htri) e + c e * edgeIndicator (triEdge2 htri) e +
        c e * edgeIndicator (triEdge3 htri) e := fun _ => by
    simp only [triangleBoundaryChain, Pi.add_apply]; ring
  rw [Finset.sum_congr rfl fun e _ => hterm e, Finset.sum_add_distrib, Finset.sum_add_distrib,
    sum_mul_edgeIndicator, sum_mul_edgeIndicator, sum_mul_edgeIndicator]

/-- **Simplicial `∂₁ ∘ ∂₂ = 0` (`triangleBoundaryChain ∈ ker B`):**
Every filled triple-overlap 2-simplex boundary chain lies in the `DiscreteHodge` cycle space. -/
theorem triangleBoundaryChain_in_cycleSpace [DecidableEq I] [Fintype I]
    (B : I → Set X) [Fintype (OverlapEdge B)]
    {i j k : I} (htri : TripleOverlap B i j k) :
    boundary (nerveGraph B) (triangleBoundaryChain B htri) = 0 := by
  change IsHarmonic (nerveGraph B) (fun _ => 1) (triangleBoundaryChain B htri)
  rw [isHarmonic_iff_ortho_d0]; intro φ; unfold inner1
  simp only [one_mul]
  rw [sum_mul_triangleBoundaryChain]
  simp only [d0, nerveGraph, overlapGraph, triEdge1, triEdge2, triEdge3]; ring

/-- Every `IsCech1Cocycle` annihilates every elementary triple-overlap 2-boundary chain. -/
theorem cech1Cocycle_annihilates_triangleBoundary [DecidableEq I] {B : I → Set X}
    [Fintype (OverlapEdge B)] {ω : I → I → ℝ} (hω : IsCech1Cocycle B ω)
    {i j k : I} (htri : TripleOverlap B i j k) :
    ∑ e : OverlapEdge B, nerveCochain B ω e * triangleBoundaryChain B htri e = 0 := by
  rw [sum_mul_triangleBoundaryChain]
  simpa [nerveCochain, triEdge1, triEdge2, triEdge3] using hω.2 i j k htri

/-- **Simplicial 2-Boundary Annihilation:**
Every `IsCech1Cocycle` annihilates every finite linear combination of filled triple-overlap
2-simplex boundaries (`im ∂₂ ⊥ Z¹_Čech`). -/
theorem cech1Cocycle_annihilates_2boundary [DecidableEq I] {B : I → Set X}
    [Fintype (OverlapEdge B)] {ω : I → I → ℝ} (hω : IsCech1Cocycle B ω)
    {M : Type*} (T : Finset M) (coeff : M → ℝ) (i j k : M → I)
    (htri : ∀ m ∈ T, TripleOverlap B (i m) (j m) (k m))
    (z : OverlapEdge B → ℝ)
    (hz : ∀ e : OverlapEdge B,
      z e = ∑ m ∈ T.attach, coeff m.1 * triangleBoundaryChain B (htri m.1 m.2) e) :
    ∑ e : OverlapEdge B, nerveCochain B ω e * z e = 0 := by
  have h1 : ∀ e : OverlapEdge B, nerveCochain B ω e * z e =
      ∑ m ∈ T.attach, coeff m.1 * (nerveCochain B ω e * triangleBoundaryChain B (htri m.1 m.2) e) :=
    fun e => by rw [hz e, Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring
  rw [Finset.sum_congr rfl fun e _ => h1 e, Finset.sum_comm]
  refine Finset.sum_eq_zero fun m _ => ?_
  rw [← Finset.mul_sum, cech1Cocycle_annihilates_triangleBoundary hω (htri m.1 m.2), mul_zero]

/-- Exact duality between combinatorial `walkSum` and inner product with `walkChain`. -/
theorem walkSum_eq_inner_walkChain [DecidableEq I] {B : I → Set X} [Fintype (OverlapEdge B)]
    (c : OverlapEdge B → ℝ) (γ : List (OverlapEdge B × Bool)) :
    walkSum c γ = ∑ e : OverlapEdge B, c e * walkChain γ e := by
  induction γ with
  | nil => simp [walkSum, walkChain]
  | cons s ws ih =>
    simp only [walkSum, walkChain, ih]
    have hterm : ∀ e : OverlapEdge B,
        c e * ((if s.2 then edgeIndicator s.1 e else -edgeIndicator s.1 e) + walkChain ws e) =
          (if s.2 then c e * edgeIndicator s.1 e else -(c e * edgeIndicator s.1 e)) +
            c e * walkChain ws e := fun _ => by cases s.2 <;> simp <;> ring
    rw [Finset.sum_congr rfl fun e _ => hterm e, Finset.sum_add_distrib]
    congr 1; cases h : s.2 <;> simp [stepEval, h, Finset.sum_neg_distrib, sum_mul_edgeIndicator]

/-- **Null-Homologous Walk Residue Vanishing:**
Any oriented walk `γ` whose 1-chain `walkChain γ` equals a finite linear combination of filled
triple-overlap 2-boundaries has `walkSum (nerveCochain B ω) γ = 0` for every `IsCech1Cocycle`. -/
theorem cech_walk_residue_zero_of_simplicial_2boundary [DecidableEq I] {B : I → Set X}
    [Fintype (OverlapEdge B)] {ω : I → I → ℝ} (hω : IsCech1Cocycle B ω)
    (γ : List (OverlapEdge B × Bool))
    {M : Type*} (T : Finset M) (coeff : M → ℝ) (i j k : M → I)
    (htri : ∀ m ∈ T, TripleOverlap B (i m) (j m) (k m))
    (hbdry : ∀ e : OverlapEdge B,
      walkChain γ e = ∑ m ∈ T.attach, coeff m.1 * triangleBoundaryChain B (htri m.1 m.2) e) :
    walkSum (nerveCochain B ω) γ = 0 := by
  rw [walkSum_eq_inner_walkChain]
  exact cech1Cocycle_annihilates_2boundary hω T coeff i j k htri (walkChain γ) hbdry

/-- **Finite Discrete Leray `H¹` Exactness Theorem (`GluingObstructionSpine` Bridge):**
If every 1-cycle `z ∈ ker (boundary (nerveGraph B))` is a finite linear combination of filled
triple-overlap 2-simplex boundaries (`H₁(Nerve(B)) = 0`), then every `IsCech1Cocycle B ω` is
globally exact. -/
theorem leray_H1_exact_of_all_cycles_filled [DecidableEq I] [Fintype I]
    (B : I → Set X) [Fintype (OverlapEdge B)]
    (hH1_zero : ∀ z : OverlapEdge B → ℝ, boundary (nerveGraph B) z = 0 →
      ∃ (m : ℕ) (coeff : Fin m → ℝ) (i j k : Fin m → I)
        (htri : ∀ t : Fin m, TripleOverlap B (i t) (j t) (k t)),
        ∀ e : OverlapEdge B, z e = ∑ t : Fin m, coeff t * triangleBoundaryChain B (htri t) e)
    {ω : I → I → ℝ} (hω : IsCech1Cocycle B ω) :
    ∃ s : I → ℝ, ∀ e : OverlapEdge B, ω e.1.1 e.1.2 = s e.1.2 - s e.1.1 :=
  (cech_1cocycle_gluing_iff (fun e : OverlapEdge B => e.1.1) (fun e : OverlapEdge B => e.1.2)
    (nerveCochain B ω)).2.mpr fun z hz => by
      rcases hH1_zero z hz with ⟨m, coeff, i, j, k, htri, hrep⟩
      exact cech1Cocycle_annihilates_2boundary hω Finset.univ coeff i j k
        (fun t _ => htri t) z (fun e => by rw [hrep e, ← Finset.sum_attach Finset.univ])

end LerayH1Exactness

end AtlasWhitebox.RDT.ConvexCoverNerveCompleteness
