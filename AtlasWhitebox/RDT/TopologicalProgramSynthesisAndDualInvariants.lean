import Mathlib
import AtlasWhitebox.RDT.TopologicalProgramCompositionAlgebra

/-!
# Constructive Topological Program Synthesis, Exact Reachability–Invariant Duality & Parallel Depth Compression

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) constructive completeness and duality layer atop
`TopologicalProgramCompositionAlgebra`:

1. **Exact Reachability–Invariant Duality (`SYN1`):**
   - `reachability_dual_invariant_iff`: `¬ ProgramReachable ops s₀ s_target` holds **if and only if**
     there exists an `ops`-invariant separating predicate `P` (`P s₀ ∧ ¬ P s_target ∧ ∀ f ∈ ops, Preserves P f`).
2. **Finite-State Reachability Stabilization & Decidable Dual Certificate (`SYN2`):**
   - `finite_monotone_finset_stabilizes`: any inflationary operator `F : Finset S → Finset S` on a
     finite type `S` stabilizes in at most `Fintype.card S` iterations.
   - `reachSet` (`k`-step BFS frontier) stabilizes by `k = Fintype.card S`, yielding:
     - `finite_program_reachability_iff_mem_reachSet`: `ProgramReachable {f | f ∈ ops} s₀ s_t ↔ s_t ∈ reachSet ops s₀ (Fintype.card S)`,
     - `finite_dual_invariant_certificate_of_not_mem`: whenever `s_t ∉ reachSet ops s₀ (Fintype.card S)`,
       the finite set `I = reachSet ops s₀ (Fintype.card S)` is an explicit closed dual-invariant
       certificate proving no finite program of any length reaches `s_t`.
3. **Loop-Free Shortest-Program Bound & Complete Dichotomy (`SYN3`):**
   - `execProgram ops prog s₀`: sequential execution of an indexed finite topological program.
   - `shortest_program_length_lt_card`: every reachable target is reached by a loop-free program of
     strictly fewer than `Fintype.card S` steps (pigeonhole loop elimination).
   - `constructive_synthesis_or_dual_invariant`: every finite synthesis problem `(S, ops, s₀, s_t)`
     admits EITHER a certified program `prog` with `prog.length < Fintype.card S` OR a finite
     closed dual-invariant certificate `I : Finset S` separating `s₀` from `s_t`.
4. **Disjoint-Mask Parallel Depth-1 Compression (`SYN4`):**
   - `parallelMaskOp` and `disjoint_mask_parallel_depth_one`: any sequential pair of disjoint-mask
     topological operations compresses to single-step parallel depth `1` with identical semantics.
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.TopologicalProgramSynthesisAndDualInvariants

open Finset
open AtlasWhitebox.RDT.TopologicalProgramCompositionAlgebra

/-! ## Section 1: Exact Reachability–Invariant Duality (`SYN1`) -/

/-- **Exact Reachability–Invariant Duality (`SYN1`):**
    Target `s_target` is unreachable from `s₀` by any finite program over `ops` if and only if
    there exists an `ops`-invariant barrier predicate `P` holding at `s₀` and failing at `s_target`. -/
theorem reachability_dual_invariant_iff {S : Type*}
    (ops : Set (TopoOp S)) (s₀ s_target : S) :
    (¬ ProgramReachable ops s₀ s_target) ↔
      ∃ P : S → Prop, P s₀ ∧ ¬ P s_target ∧ ∀ f ∈ ops, Preserves P f := by
  constructor
  · intro hunreach
    refine ⟨ProgramReachable ops s₀, Relation.ReflTransGen.refl, hunreach, ?_⟩
    intro f hf x hx
    exact Relation.ReflTransGen.tail hx ⟨f, hf, rfl⟩
  · rintro ⟨P, h0, hnt, hinv⟩ hreach
    exact hnt (invariant_blocks_program_reachability ops P hinv hreach h0)

/-! ## Section 2: Finite-State BFS Stabilization & Dual Invariant Certificate (`SYN2`) -/

/-- **Finite Inflationary Stabilization Bound (`SYN2a`):**
    Any inflationary operator `F : Finset S → Finset S` (`∀ A, A ⊆ F A`) on a finite type `S`
    reaches a fixed point `F (F^[k] A₀) = F^[k] A₀` at some `k ≤ Fintype.card S`. -/
theorem finite_monotone_finset_stabilizes {S : Type*} [Fintype S] [DecidableEq S]
    (F : Finset S → Finset S) (hinc : ∀ A, A ⊆ F A) (A₀ : Finset S) :
    ∃ k ≤ Fintype.card S, F (F^[k] A₀) = F^[k] A₀ := by
  by_contra hno
  push Not at hno
  have hgrow : ∀ m ≤ Fintype.card S + 1, m ≤ (F^[m] A₀).card := by
    intro m hm
    induction m with
    | zero => exact Nat.zero_le _
    | succ m ih =>
      have hm_le : m ≤ Fintype.card S := Nat.le_of_succ_le_succ hm
      have hss : F^[m] A₀ ⊂ F (F^[m] A₀) :=
        Finset.ssubset_iff_subset_ne.mpr ⟨hinc (F^[m] A₀), (hno m hm_le).symm⟩
      have hlt : (F^[m] A₀).card < (F (F^[m] A₀)).card := Finset.card_lt_card hss
      have hstep : F^[m + 1] A₀ = F (F^[m] A₀) := Function.iterate_succ_apply' F m A₀
      rw [hstep]
      have := ih (Nat.le_succ_of_le hm_le)
      omega
  have hbig := hgrow (Fintype.card S + 1) le_rfl
  have hcap : (F^[Fintype.card S + 1] A₀).card ≤ Fintype.card S := Finset.card_le_univ _
  omega

/-- Once an operator fixes `F^[k] A₀`, every later iterate `n ≥ k` stays equal to `F^[k] A₀`. -/
theorem iterate_eq_of_fixpoint {α : Type*} (F : α → α) {a : α} {k : ℕ}
    (hfix : F (F^[k] a) = F^[k] a) :
    ∀ n, k ≤ n → F^[n] a = F^[k] a := by
  intro n hkn
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hkn
  induction d with
  | zero => simp
  | succ d ih =>
    have h1 : F^[k + (d + 1)] a = F (F^[k + d] a) := by
      rw [← Nat.add_assoc, Function.iterate_succ_apply']
    rw [h1, ih (Nat.le_add_right k d), hfix]

/-- One-step finite BFS expansion under a finite list of topological primitives `ops`. -/
def stepReach {S : Type*} [DecidableEq S] (ops : List (TopoOp S)) (A : Finset S) : Finset S :=
  A ∪ A.biUnion (fun x => (ops.map (fun f => f x)).toFinset)

/-- `k`-step BFS reachable finset from `s₀` under finite primitive list `ops`. -/
def reachSet {S : Type*} [DecidableEq S] (ops : List (TopoOp S)) (s₀ : S) (k : ℕ) : Finset S :=
  (stepReach ops)^[k] {s₀}

theorem subset_stepReach {S : Type*} [DecidableEq S] (ops : List (TopoOp S)) (A : Finset S) :
    A ⊆ stepReach ops A :=
  Finset.subset_union_left

theorem mem_stepReach_of_op {S : Type*} [DecidableEq S] (ops : List (TopoOp S))
    {A : Finset S} {f : TopoOp S} (hf : f ∈ ops) {x : S} (hx : x ∈ A) :
    f x ∈ stepReach ops A := by
  unfold stepReach
  refine Finset.mem_union_right _ ?_
  rw [Finset.mem_biUnion]
  refine ⟨x, hx, ?_⟩
  rw [List.mem_toFinset, List.mem_map]
  exact ⟨f, hf, rfl⟩

/-- Every element in `reachSet ops s₀ k` is `ProgramReachable` from `s₀`. -/
theorem reachable_of_mem_reachSet {S : Type*} [DecidableEq S]
    (ops : List (TopoOp S)) (s₀ : S) :
    ∀ k x, x ∈ reachSet ops s₀ k → ProgramReachable {f | f ∈ ops} s₀ x := by
  intro k
  induction k with
  | zero =>
    intro x hx
    simp [reachSet] at hx
    subst hx
    exact Relation.ReflTransGen.refl
  | succ k ih =>
    intro x hx
    have hstep : reachSet ops s₀ (k + 1) = stepReach ops (reachSet ops s₀ k) :=
      Function.iterate_succ_apply' (stepReach ops) k {s₀}
    rw [hstep, stepReach, Finset.mem_union] at hx
    rcases hx with hx_old | hx_new
    · exact ih x hx_old
    · rw [Finset.mem_biUnion] at hx_new
      rcases hx_new with ⟨y, hy, hxy⟩
      rw [List.mem_toFinset, List.mem_map] at hxy
      rcases hxy with ⟨f, hf, rfl⟩
      exact Relation.ReflTransGen.tail (ih y hy) ⟨f, hf, rfl⟩

/-- **Exact Finite-State Reachability Completeness & Dual Invariant Certificate (`SYN2b`):**
    On any finite state space `S`, `I := reachSet ops s₀ (Fintype.card S)` contains `s₀`, is
    closed under every `f ∈ ops`, and satisfies `ProgramReachable {f | f ∈ ops} s₀ s_t ↔ s_t ∈ I`. -/
theorem finite_program_reachability_iff_mem_reachSet {S : Type*} [Fintype S] [DecidableEq S]
    (ops : List (TopoOp S)) (s₀ : S) :
    let I : Finset S := reachSet ops s₀ (Fintype.card S)
    (s₀ ∈ I) ∧
    (∀ f ∈ ops, ∀ x ∈ I, f x ∈ I) ∧
    (∀ s_t, ProgramReachable {f | f ∈ ops} s₀ s_t ↔ s_t ∈ I) := by
  intro I
  obtain ⟨k, hk_le, hfix⟩ := finite_monotone_finset_stabilizes (stepReach ops) (subset_stepReach ops) {s₀}
  have hI_eq : I = (stepReach ops)^[k] {s₀} :=
    iterate_eq_of_fixpoint (stepReach ops) hfix (Fintype.card S) hk_le
  have hI_fix : stepReach ops I = I := by rw [hI_eq, hfix]
  have hs0 : s₀ ∈ I := by
    have hmono : ∀ n, s₀ ∈ reachSet ops s₀ n := by
      intro n
      induction n with
      | zero => simp [reachSet]
      | succ n ih =>
        rw [reachSet, Function.iterate_succ_apply']
        exact subset_stepReach ops _ ih
    exact hmono (Fintype.card S)
  have hclosed : ∀ f ∈ ops, ∀ x ∈ I, f x ∈ I := by
    intro f hf x hx
    rw [← hI_fix]
    exact mem_stepReach_of_op ops hf hx
  refine ⟨hs0, hclosed, fun s_t => ⟨fun hreach => ?_, fun hmem => reachable_of_mem_reachSet ops s₀ _ s_t hmem⟩⟩
  exact invariant_blocks_program_reachability {f | f ∈ ops} (fun x => x ∈ I) hclosed hreach hs0

/-! ## Section 3: Loop-Free Shortest-Program Bound & Complete Synthesis Dichotomy (`SYN3`) -/

/-- Execute an indexed finite topological program `prog : List (Fin ops.length)` from `s₀`. -/
def execProgram {S : Type*} (ops : List (TopoOp S)) (prog : List (Fin ops.length)) (s₀ : S) : S :=
  prog.foldl (fun cur i => ops.get i cur) s₀

theorem execProgram_append {S : Type*} (ops : List (TopoOp S))
    (p₁ p₂ : List (Fin ops.length)) (s₀ : S) :
    execProgram ops (p₁ ++ p₂) s₀ = execProgram ops p₂ (execProgram ops p₁ s₀) := by
  unfold execProgram
  exact List.foldl_append

/-- Every `ProgramReachable` path over finite list `ops` is realized by an explicit `List (Fin ops.length)`. -/
theorem exists_execProgram_of_reachable {S : Type*} (ops : List (TopoOp S)) {s₀ s_t : S}
    (hreach : ProgramReachable {f | f ∈ ops} s₀ s_t) :
    ∃ prog : List (Fin ops.length), execProgram ops prog s₀ = s_t := by
  induction hreach with
  | refl => exact ⟨[], rfl⟩
  | tail _ hstep ih =>
    rcases ih with ⟨prog, hrun⟩
    rcases hstep with ⟨f, hf, rfl⟩
    obtain ⟨idx, hidx⟩ := List.mem_iff_get.mp hf
    refine ⟨prog ++ [idx], ?_⟩
    rw [execProgram_append, hrun]
    exact congrFun hidx _

/-- **Pigeonhole Shortest-Program Bound (`SYN3a`):**
    If any finite program reaches `s_t` from `s₀`, there exists a loop-free program `prog'` with
    `prog'.length < Fintype.card S` achieving the exact same transition `s₀ ↦ s_t`. -/
theorem shortest_program_length_lt_card {S : Type*} [Fintype S]
    (ops : List (TopoOp S)) (s₀ s_t : S) :
    ∀ (n : ℕ) (prog : List (Fin ops.length)),
      prog.length = n → execProgram ops prog s₀ = s_t →
      ∃ prog' : List (Fin ops.length), prog'.length < Fintype.card S ∧ execProgram ops prog' s₀ = s_t := by
  intro n
  induction n using Nat.strong_induction_on with
  | h n ih =>
    intro prog hlen hrun
    by_cases hlt : prog.length < Fintype.card S
    · exact ⟨prog, hlt, hrun⟩
    · have hcard : Fintype.card S < Fintype.card (Fin (prog.length + 1)) := by
        simp; omega
      let trace : Fin (prog.length + 1) → S := fun k => execProgram ops (prog.take k.1) s₀
      obtain ⟨i, j, hij, heq⟩ := Fintype.exists_ne_map_eq_of_card_lt trace hcard
      have hord : i.1 < j.1 ∨ j.1 < i.1 := Nat.lt_or_gt.mp (Fin.val_ne_of_ne hij)
      have hcut : ∀ (a b : Fin (prog.length + 1)), a.1 < b.1 → trace a = trace b →
          ∃ prog' : List (Fin ops.length), prog'.length < Fintype.card S ∧ execProgram ops prog' s₀ = s_t := by
        intro a b hab htab
        let p_short := prog.take a.1 ++ prog.drop b.1
        have hlen_short : p_short.length < n := by
          have ha_le : a.1 ≤ prog.length := Nat.le_of_lt_succ a.2
          have hb_le : b.1 ≤ prog.length := Nat.le_of_lt_succ b.2
          have hps : p_short.length = a.1 + (prog.length - b.1) := by
            simp [p_short, List.length_append, List.length_take, List.length_drop, Nat.min_eq_left ha_le]
          omega
        have hrun_short : execProgram ops p_short s₀ = s_t := by
          have hsplit : prog.take b.1 ++ prog.drop b.1 = prog := List.take_append_drop b.1 prog
          have h1 : execProgram ops (prog.drop b.1) (trace b) = s_t := by
            dsimp only [trace]
            rw [← execProgram_append, hsplit, hrun]
          dsimp only [p_short]
          rw [execProgram_append]
          change execProgram ops (prog.drop b.1) (trace a) = s_t
          rw [htab, h1]
        exact ih p_short.length hlen_short p_short rfl hrun_short
      rcases hord with h1 | h2
      · exact hcut i j h1 heq
      · exact hcut j i h2 heq.symm

/-- **Complete Constructive Synthesis vs. Dual-Invariant Dichotomy (`SYN3b`):**
    For any finite state space `S`, finite primitive list `ops`, start `s₀`, and target `s_t`,
    EITHER there exists a loop-free program of length `< Fintype.card S` executing `s₀ ↦ s_t`,
    OR there exists an explicit finite closed dual invariant `I : Finset S` separating `s₀` from `s_t`. -/
theorem constructive_synthesis_or_dual_invariant {S : Type*} [Fintype S] [DecidableEq S]
    (ops : List (TopoOp S)) (s₀ s_t : S) :
    (∃ prog : List (Fin ops.length), prog.length < Fintype.card S ∧ execProgram ops prog s₀ = s_t) ∨
    (∃ I : Finset S, s₀ ∈ I ∧ s_t ∉ I ∧ ∀ f ∈ ops, ∀ x ∈ I, f x ∈ I) := by
  have hfin := finite_program_reachability_iff_mem_reachSet ops s₀
  by_cases hmem : s_t ∈ reachSet ops s₀ (Fintype.card S)
  · left
    have hreach := (hfin.2.2 s_t).mpr hmem
    obtain ⟨prog, hrun⟩ := exists_execProgram_of_reachable ops hreach
    exact shortest_program_length_lt_card ops s₀ s_t prog.length prog rfl hrun
  · right
    exact ⟨reachSet ops s₀ (Fintype.card S), hfin.1, hmem, hfin.2.1⟩

/-! ## Section 4: Disjoint-Mask Parallel Depth-1 Compression (`SYN4`) -/

/-- Single-step parallel application of two masked operations on disjoint masks `M₁, M₂`. -/
def parallelMaskOp {ι V : Type*} [DecidableEq ι]
    (M₁ M₂ : Finset ι) (u₁ u₂ : ι → V → V) : TopoOp (ι → V) :=
  fun s i => if i ∈ M₁ then u₁ i (s i) else if i ∈ M₂ then u₂ i (s i) else s i

/-- **Disjoint-Mask Parallel Depth-1 Compression (`SYN4`):**
    Whenever `Disjoint M₁ M₂`, executing `maskedOp M₁ u₁` followed sequentially by `maskedOp M₂ u₂`
    compresses identically to single-step parallel depth `1` (`parallelMaskOp M₁ M₂ u₁ u₂`). -/
theorem disjoint_mask_parallel_depth_one {ι V : Type*} [DecidableEq ι]
    (M₁ M₂ : Finset ι) (hdisj : Disjoint M₁ M₂) (u₁ u₂ : ι → V → V) :
    TopoOp.seq (maskedOp M₁ u₁) (maskedOp M₂ u₂) = parallelMaskOp M₁ M₂ u₁ u₂ := by
  funext s i
  unfold TopoOp.seq maskedOp parallelMaskOp
  by_cases h1 : i ∈ M₁
  · have h2 : i ∉ M₂ := Finset.disjoint_left.mp hdisj h1
    simp [h1, h2]
  · by_cases h2 : i ∈ M₂
    · simp [h1, h2]
    · simp [h1, h2]

end AtlasWhitebox.RDT.TopologicalProgramSynthesisAndDualInvariants
