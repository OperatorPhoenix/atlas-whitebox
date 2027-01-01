import Mathlib.Data.Finset.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic
import AtlasWhitebox.RDT.QuotientLiftedTopologicalProgramSoundness

/-!
# Multi-Motif Product Atlas Gluing, Support Disjointness & Cross-Motif Interference

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) formalization of the four compositional laws governing multi-motif
chart atlases glued over a shared residual stream and attention-head skeleton:

1. **`MM1` — Product Atlas Semiconjugacy, Program Commutation & Dual-Invariant Lifting:**
   - `ortho_program_factors_fst`, `ortho_program_factors_snd`, `product_execProgram_commutes_and_factors`:
     when Motif 1 operators (`ops1X`) are semiconjugate to `ops1Q` on `Q1` while preserving `Q2`,
     and Motif 2 operators (`ops2X`) are semiconjugate to `ops2Q` on `Q2` while preserving `Q1`,
     executing `p1` then `p2` lands in the exact same product quotient state `(q1', q2')` as
     executing `p2` then `p1`, and equals independent quotient execution `(execProgram ops1Q p1 (q1 x),
     execProgram ops2Q p2 (q2 x))`.
   - `product_dual_invariant_lifts_under_orthogonal_ops`: any valid Motif 1 impossibility barrier
     `I1 : Q1 → Prop` survives adding Motif 2's orthogonal operator pool `ops2` to the combined pool
     `ops1 ∪ ops2`.
2. **`MM2` — Disjoint-Support Additive Exact Non-Interference:**
   - `disjoint_support_additive_zero_cross_coupling`: in any exact additive component decomposition
     (e.g. `144` attention heads + `12` MLPs), if Motif 1's active support `S1` is disjoint from
     Motif 2's perturbed support `S2`, Motif 1's additive score sum over `S1` has identically zero
     cross-motif drift.
3. **`MM3` — Quantitative Cross-Motif Product Gluing Guard & Sharp Interference Flip Witness:**
   - `cross_motif_coupling_guard_preserves_product_decisions`: if `2 * d1 < m1` and `2 * d2 < m2`,
     BOTH motifs' winning argmax decisions survive simultaneously in the glued joint prompt.
   - `cross_motif_interference_flip_witness`: explicit 2-class witness proving that once cross-motif
     interference strictly exceeds `m / 2`, the winning decision strictly flips.
4. **`MM4` — Shared-Hub Additive Interference Bound & Sparse Hub Gluing Criterion:**
   - `shared_hub_coupling_bounds_cross_drift`: when two motifs overlap only on a shared hub subset
     `S_shared ⊆ I` (zero drift outside `S_shared`, per-hub bounds `B h`), total cross-motif drift
     is bounded strictly by `∑ h ∈ S_shared, B h`.
   - `sparse_hub_gluing_preserves_argmax`: if `2 * (∑ h ∈ S_shared, B h) < m`, then even across
     shared multi-motif hub heads, product gluing strictly preserves Motif 1's winning argmax.
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.MultiMotifProductAtlasGluingAndInterference

open Finset
open AtlasWhitebox.RDT.TopologicalProgramCompositionAlgebra
open AtlasWhitebox.RDT.TopologicalProgramSynthesisAndDualInvariants

/-! ## Section 1 (`MM1`): Product Atlas Factorizability, Commutation & Dual-Invariant Lifting -/

/-- Executing a Motif 1 program on concrete state `x` transports `q1` along `ops1Q` and
leaves the orthogonal Motif 2 quotient `q2` invariant. -/
theorem ortho_program_factors_fst
    {X Q1 Q2 : Type*}
    (ops1X : List (TopoOp X)) (ops1Q : List (TopoOp Q1))
    (hlen : ops1X.length = ops1Q.length)
    (q1 : X → Q1) (q2 : X → Q2)
    (h11 : ∀ (i : Fin ops1X.length) (x : X),
      q1 (ops1X.get i x) = ops1Q.get (i.cast hlen) (q1 x))
    (h12 : ∀ (i : Fin ops1X.length) (x : X), q2 (ops1X.get i x) = q2 x)
    (p1 : List (Fin ops1X.length)) (x : X) :
    q1 (execProgram ops1X p1 x) = execProgram ops1Q (p1.map (Fin.cast hlen)) (q1 x) ∧
    q2 (execProgram ops1X p1 x) = q2 x := by
  induction p1 generalizing x with
  | nil => exact ⟨rfl, rfl⟩
  | cons idx rest ih =>
    unfold execProgram
    simp only [List.map_cons, List.foldl_cons]
    obtain ⟨h_fst, h_snd⟩ := ih (ops1X.get idx x)
    unfold execProgram at h_fst h_snd
    constructor
    · rw [h_fst, h11 idx x]
    · rw [h_snd, h12 idx x]

/-- Symmetric factor transport for Motif 2 programs (`q2` follows `ops2Q`, `q1` stays invariant). -/
theorem ortho_program_factors_snd
    {X Q1 Q2 : Type*}
    (ops2X : List (TopoOp X)) (ops2Q : List (TopoOp Q2))
    (hlen : ops2X.length = ops2Q.length)
    (q1 : X → Q1) (q2 : X → Q2)
    (h22 : ∀ (i : Fin ops2X.length) (x : X),
      q2 (ops2X.get i x) = ops2Q.get (i.cast hlen) (q2 x))
    (h21 : ∀ (i : Fin ops2X.length) (x : X), q1 (ops2X.get i x) = q1 x)
    (p2 : List (Fin ops2X.length)) (x : X) :
    q2 (execProgram ops2X p2 x) = execProgram ops2Q (p2.map (Fin.cast hlen)) (q2 x) ∧
    q1 (execProgram ops2X p2 x) = q1 x :=
  ortho_program_factors_fst ops2X ops2Q hlen q2 q1 h22 h21 p2 x

/-- **Product Atlas Commutation & Independent Factorization (`MM1`):**
Running a Motif 1 program `p1` followed by a Motif 2 program `p2` lands in the exact same
product quotient state `(q1', q2')` as running `p2` followed by `p1`, and both match the
independent quotient-level executions on `Q1` and `Q2`. -/
theorem product_execProgram_commutes_and_factors
    {X Q1 Q2 : Type*}
    (ops1X : List (TopoOp X)) (ops1Q : List (TopoOp Q1)) (hlen1 : ops1X.length = ops1Q.length)
    (ops2X : List (TopoOp X)) (ops2Q : List (TopoOp Q2)) (hlen2 : ops2X.length = ops2Q.length)
    (q1 : X → Q1) (q2 : X → Q2)
    (h11 : ∀ (i : Fin ops1X.length) (x : X),
      q1 (ops1X.get i x) = ops1Q.get (i.cast hlen1) (q1 x))
    (h12 : ∀ (i : Fin ops1X.length) (x : X), q2 (ops1X.get i x) = q2 x)
    (h22 : ∀ (i : Fin ops2X.length) (x : X),
      q2 (ops2X.get i x) = ops2Q.get (i.cast hlen2) (q2 x))
    (h21 : ∀ (i : Fin ops2X.length) (x : X), q1 (ops2X.get i x) = q1 x)
    (p1 : List (Fin ops1X.length)) (p2 : List (Fin ops2X.length)) (x : X) :
    let x12 := execProgram ops2X p2 (execProgram ops1X p1 x)
    let x21 := execProgram ops1X p1 (execProgram ops2X p2 x)
    (q1 x12, q2 x12) = (q1 x21, q2 x21) ∧
    (q1 x12, q2 x12) =
      (execProgram ops1Q (p1.map (Fin.cast hlen1)) (q1 x),
       execProgram ops2Q (p2.map (Fin.cast hlen2)) (q2 x)) := by
  dsimp only
  obtain ⟨hf1_x, hq2_x⟩ := ortho_program_factors_fst ops1X ops1Q hlen1 q1 q2 h11 h12 p1 x
  obtain ⟨hf2_1, hq1_1⟩ :=
    ortho_program_factors_snd ops2X ops2Q hlen2 q1 q2 h22 h21 p2 (execProgram ops1X p1 x)
  obtain ⟨hf2_x, hq1_x⟩ := ortho_program_factors_snd ops2X ops2Q hlen2 q1 q2 h22 h21 p2 x
  obtain ⟨hf1_2, hq2_2⟩ :=
    ortho_program_factors_fst ops1X ops1Q hlen1 q1 q2 h11 h12 p1 (execProgram ops2X p2 x)
  have h12_eq :
      (q1 (execProgram ops2X p2 (execProgram ops1X p1 x)),
       q2 (execProgram ops2X p2 (execProgram ops1X p1 x))) =
      (execProgram ops1Q (p1.map (Fin.cast hlen1)) (q1 x),
       execProgram ops2Q (p2.map (Fin.cast hlen2)) (q2 x)) := by
    apply Prod.ext
    · rw [hq1_1, hf1_x]
    · rw [hf2_1, hq2_x]
  have h21_eq :
      (q1 (execProgram ops1X p1 (execProgram ops2X p2 x)),
       q2 (execProgram ops1X p1 (execProgram ops2X p2 x))) =
      (execProgram ops1Q (p1.map (Fin.cast hlen1)) (q1 x),
       execProgram ops2Q (p2.map (Fin.cast hlen2)) (q2 x)) := by
    apply Prod.ext
    · rw [hf1_2, hq1_x]
    · rw [hq2_2, hf2_x]
  exact ⟨h12_eq.trans h21_eq.symm, h12_eq⟩

/-- **Product Dual-Invariant Preservation under Orthogonal Motif Gluing (`MM1`):**
Adding Motif 2's orthogonal operator pool (`ops2`, every operator of which preserves `q1`) to
Motif 1's operator pool (`ops1`) can NEVER break a valid Motif 1 impossibility invariant
`I1 : Q1 → Prop`: any concrete target `x_t` with `¬ I1 (q1 x_t)` remains strictly unreachable
under the combined operator pool `ops1 ∪ ops2`. -/
theorem product_dual_invariant_lifts_under_orthogonal_ops
    {X Q1 : Type*}
    (ops1 ops2 : Set (TopoOp X))
    (q1 : X → Q1) (I1 : Q1 → Prop)
    (h1_closed : ∀ f ∈ ops1, ∀ x, I1 (q1 x) → I1 (q1 (f x)))
    (h2_ortho : ∀ f ∈ ops2, ∀ x, q1 (f x) = q1 x)
    (x₀ x_t : X)
    (h0 : I1 (q1 x₀)) (ht : ¬ I1 (q1 x_t)) :
    ¬ ProgramReachable (ops1 ∪ ops2) x₀ x_t := by
  intro hreach
  have hinv : ∀ f ∈ (ops1 ∪ ops2), Preserves (fun x : X => I1 (q1 x)) f := by
    intro f hf x hx
    rcases hf with hf1 | hf2
    · exact h1_closed f hf1 x hx
    · rw [h2_ortho f hf2 x]
      exact hx
  exact ht (invariant_blocks_program_reachability (ops1 ∪ ops2) (fun x => I1 (q1 x)) hinv hreach h0)

/-! ## Section 2 (`MM2`): Support-Disjoint Additive Mechanism Exact Non-Interference -/

/-- **Disjoint Component Support ⇒ Zero Cross-Motif Drift (`MM2`):**
In an exact additive component decomposition (all attention heads + MLPs), if Motif 1's
active component support `S1` is disjoint from Motif 2's perturbed support `S2`, then
toggling Motif 2 produces identically zero logit drift on Motif 1's additive sum. -/
theorem disjoint_support_additive_zero_cross_coupling
    {ι : Type*} [DecidableEq ι]
    (S1 S2 : Finset ι) (hdisj : Disjoint S1 S2)
    (c c' : ι → ℝ)
    (hunchanged : ∀ i, i ∉ S2 → c' i = c i) :
    (∑ i ∈ S1, c' i) = ∑ i ∈ S1, c i := by
  apply Finset.sum_congr rfl
  intro i hi
  exact hunchanged i (Finset.disjoint_left.mp hdisj hi)

/-! ## Section 3 (`MM3`): Quantitative Cross-Motif Product Gluing Guard & Sharp Flip Witness -/

/-- **Quantitative Cross-Motif Product Gluing Guard (`MM3`):**
If Motif 1 has standalone winning margin `m1` and cross-motif coupling bound `d1` with
`2 * d1 < m1`, and Motif 2 has standalone winning margin `m2` and cross-motif coupling
bound `d2` with `2 * d2 < m2`, then BOTH winning decisions survive simultaneously in the
glued joint prompt. -/
theorem cross_motif_coupling_guard_preserves_product_decisions
    {C1 C2 : Type*}
    (s1 s1' : C1 → ℝ) (s2 s2' : C2 → ℝ)
    (w1 : C1) (w2 : C2)
    (m1 m2 d1 d2 : ℝ)
    (hm1 : ∀ c, c ≠ w1 → m1 ≤ s1 w1 - s1 c)
    (hm2 : ∀ c, c ≠ w2 → m2 ≤ s2 w2 - s2 c)
    (hd1 : ∀ c, |s1' c - s1 c| ≤ d1)
    (hd2 : ∀ c, |s2' c - s2 c| ≤ d2)
    (hg1 : 2 * d1 < m1) (hg2 : 2 * d2 < m2) :
    (∀ c, c ≠ w1 → s1' c < s1' w1) ∧ (∀ c, c ≠ w2 → s2' c < s2' w2) := by
  constructor
  · intro c hc
    have h1 := hm1 c hc
    have hdw := abs_le.mp (hd1 w1)
    have hdc := abs_le.mp (hd1 c)
    linarith
  · intro c hc
    have h2 := hm2 c hc
    have hdw := abs_le.mp (hd2 w2)
    have hdc := abs_le.mp (hd2 c)
    linarith

/-- **Sharpness / Interference Flip Witness (`MM3`):**
For any standalone margin `m > 0` and any cross-motif interference `d` strictly exceeding
`m / 2`, there exist 2-class scores `s, s' : Bool → ℝ` with standalone margin `m` (winner
`false`) and uniform cross-coupling `|s' c - s c| ≤ d` whose winning class strictly FLIPS
(`false → true`). -/
theorem cross_motif_interference_flip_witness
    (m d : ℝ) (hm : 0 < m) (hbreach : m < 2 * d) :
    ∃ (s s' : Bool → ℝ),
      (∀ c : Bool, c ≠ false → m ≤ s false - s c) ∧
      (∀ c : Bool, |s' c - s c| ≤ d) ∧
      s' false < s' true := by
  have hd_pos : 0 < d := by linarith
  refine ⟨fun c => if c then 0 else m, fun c => if c then d else m - d, ?_, ?_, ?_⟩
  · intro c hc
    cases c
    · exact absurd rfl hc
    · simp
  · intro c
    cases c
    · simp only [Bool.false_eq_true, ↓reduceIte, sub_sub_cancel_left, abs_neg]
      rw [abs_of_pos hd_pos]
    · simp only [↓reduceIte, sub_zero]
      rw [abs_of_pos hd_pos]
  · simp only [Bool.false_eq_true, ↓reduceIte]
    linarith

/-! ## Section 4 (`MM4`): Shared-Hub Additive Interference Bound & Sparse Hub Gluing Criterion -/

/-- **Shared-Hub Additive Drift Bound (`MM4`):**
When an additive component pool `I` (e.g. `144` heads + `12` MLPs) splits into shared hub
components `S_shared ⊆ I` and non-interfering components `I \ S_shared`, total cross-motif
logit drift is bounded strictly by the sum of per-hub bounds `∑ i ∈ S_shared, B i`. -/
theorem shared_hub_coupling_bounds_cross_drift
    {ι : Type*} [DecidableEq ι]
    (I S_shared : Finset ι) (hsub : S_shared ⊆ I)
    (c c' B : ι → ℝ)
    (hzero : ∀ i ∈ I, i ∉ S_shared → c' i = c i)
    (hbound : ∀ i ∈ S_shared, |c' i - c i| ≤ B i) :
    |(∑ i ∈ I, c' i) - (∑ i ∈ I, c i)| ≤ ∑ i ∈ S_shared, B i := by
  have hdiff : (∑ i ∈ I, c' i) - (∑ i ∈ I, c i) = ∑ i ∈ I, (c' i - c i) := by
    rw [Finset.sum_sub_distrib]
  rw [hdiff]
  have hrestrict : (∑ i ∈ I, (c' i - c i)) = ∑ i ∈ S_shared, (c' i - c i) := by
    symm
    apply Finset.sum_subset hsub
    intro i hi hnot
    rw [hzero i hi hnot, sub_self]
  rw [hrestrict]
  calc |∑ i ∈ S_shared, (c' i - c i)|
      ≤ ∑ i ∈ S_shared, |c' i - c i| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i ∈ S_shared, B i := Finset.sum_le_sum hbound

/-- **Sparse Hub Gluing Criterion (`MM4` Corollary):**
Even when two motifs share multi-motif hub heads `S_shared ⊆ I`, if twice the aggregate
shared-hub perturbation budget is strictly smaller than the standalone winning margin `m`,
gluing Motif 2 onto Motif 1 strictly preserves Motif 1's winning argmax class. -/
theorem sparse_hub_gluing_preserves_argmax
    {C ι : Type*} [DecidableEq ι]
    (I S_shared : Finset ι) (hsub : S_shared ⊆ I)
    (comp comp' : C → ι → ℝ) (B : ι → ℝ)
    (w : C) (m : ℝ)
    (hm : ∀ c, c ≠ w → m ≤ (∑ i ∈ I, comp w i) - (∑ i ∈ I, comp c i))
    (hzero : ∀ c, ∀ i ∈ I, i ∉ S_shared → comp' c i = comp c i)
    (hbound : ∀ c, ∀ i ∈ S_shared, |comp' c i - comp c i| ≤ B i)
    (hguard : 2 * (∑ i ∈ S_shared, B i) < m) :
    ∀ c, c ≠ w → (∑ i ∈ I, comp' c i) < (∑ i ∈ I, comp' w i) := by
  have hdrift : ∀ c, |(∑ i ∈ I, comp' c i) - (∑ i ∈ I, comp c i)| ≤ ∑ i ∈ S_shared, B i :=
    fun c => shared_hub_coupling_bounds_cross_drift I S_shared hsub (comp c) (comp' c) B
      (hzero c) (hbound c)
  intro c hc
  have h1 := hm c hc
  have hdw := abs_le.mp (hdrift w)
  have hdc := abs_le.mp (hdrift c)
  linarith

end AtlasWhitebox.RDT.MultiMotifProductAtlasGluingAndInterference
