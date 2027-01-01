import Mathlib
import VerificationKernel.Kernel.Semantics.Factorization
import AtlasWhitebox.RDT.TopologicalProgramSynthesisAndDualInvariants

/-!
# Quotient-Lifted Topological Program Soundness, Fiber Leakage & Margin-Guarded Native Replay

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) soundness bridge lifting finite-quotient topological program synthesis
and dual-invariant certificates onto arbitrary (possibly infinite/continuous) concrete substrates `X`:

1. **Exact Semiconjugacy Lifting (`QL1`):**
   - `OpListSemiconj q opsX opsQ hlen`: every concrete op `opsX[i]` commutes with `q : X → Q`
     onto its abstract quotient counterpart `opsQ[i]` (`∀ x, q (opsX[i] x) = opsQ[i] (q x)`).
   - `quotient_lifted_program_replay_exact`: any finite program `prog` synthesized on `Q` replays
     identically on `X` up to `q`: `q (execProgram opsX prog x₀) = execProgram opsQ prog (q x₀)`.
   - `quotient_dual_invariant_lifts_to_concrete_impossibility`: any closed finite dual invariant
     `I : Finset Q` (`q x₀ ∈ I`, `q x_t ∉ I`, closed under `opsQ`) lifts via preimage `q ⁻¹' I` to
     an exact impossibility proof `¬ ProgramReachable {f | f ∈ opsX} x₀ x_t` on the full concrete
     substrate `X` (even when `X` is infinite or continuous!).
   - `quotient_lifted_dichotomy`: lifts `constructive_synthesis_or_dual_invariant` onto any
     semiconjugate concrete substrate `X` over finite `Q`.
2. **Fiber Leakage Obstruction (`QL2`, credits `VerificationKernel.Mechanics.Recovered.no_factor_of_witness`):**
   - `coarse_quotient_fiber_leakage_blocks_semiconjugacy`: if two concrete states share the same
     coarse quotient image `q x₁ = q x₂` yet split under `fX` (`q (fX x₁) ≠ q (fX x₂)`), then NO
     quotient-level map `fQ : Q → Q` can make `(q, fX, fQ)` semiconjugate (and every candidate
     `fQ` fails replay on at least one of `{x₁, x₂}`).
3. **Margin-Guarded Multi-Step Native Replay (`QL3`):**
   - `margin_guarded_trace_preserves_argmax`: if score perturbation is bounded by `‖score' - score‖_∞ ≤ eps`
     and every step `k ≤ N` along a compiled concrete trajectory maintains strict margin
     `2 * eps < score (traj k) (win k) - score (traj k) v` (`v ≠ win k`), then the entire
     multi-step compiled trajectory preserves every exact winner under native/perturbed scoring!
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.QuotientLiftedTopologicalProgramSoundness

open Finset
open AtlasWhitebox.RDT.TopologicalProgramCompositionAlgebra
open AtlasWhitebox.RDT.TopologicalProgramSynthesisAndDualInvariants

/-! ## Section 1: Exact Semiconjugacy Program Replay & Concrete Impossibility Lifting (`QL1`) -/

/-- Exact indexed semiconjugacy between concrete operations `opsX` on `X` and quotient operations
    `opsQ` on `Q` along readout/abstraction `q : X → Q`. -/
def OpListSemiconj {X Q : Type*} (q : X → Q)
    (opsX : List (TopoOp X)) (opsQ : List (TopoOp Q)) (hlen : opsX.length = opsQ.length) : Prop :=
  ∀ (i : Fin opsX.length) (x : X), q (opsX.get i x) = opsQ.get (i.cast hlen) (q x)

/-- **Exact Quotient-Lifted Program Replay (`QL1a`):**
    Under indexed semiconjugacy `OpListSemiconj q opsX opsQ hlen`, executing ANY finite program
    `prog` on the concrete substrate `X` projects via `q` to the exact quotient execution on `Q`. -/
theorem quotient_lifted_program_replay_exact {X Q : Type*} (q : X → Q)
    (opsX : List (TopoOp X)) (opsQ : List (TopoOp Q)) (hlen : opsX.length = opsQ.length)
    (hsemi : OpListSemiconj q opsX opsQ hlen)
    (prog : List (Fin opsX.length)) (x₀ : X) :
    q (execProgram opsX prog x₀) = execProgram opsQ (prog.map (Fin.cast hlen)) (q x₀) := by
  induction prog generalizing x₀ with
  | nil => rfl
  | cons idx rest ih =>
    unfold execProgram
    simp only [List.map_cons, List.foldl_cons]
    have hstep : q (opsX.get idx x₀) = opsQ.get (idx.cast hlen) (q x₀) := hsemi idx x₀
    have hrec := ih (opsX.get idx x₀)
    unfold execProgram at hrec
    rw [hrec, hstep]

/-- **Quotient Dual-Invariant Certificate Lifts to Full Concrete Impossibility (`QL1b`):**
    If the finite compiler emits a closed dual invariant `I : Finset Q` with `q x₀ ∈ I` and
    `q x_t ∉ I`, then NO finite concrete program over `opsX` can EVER reach `x_t` from `x₀`
    on the full (possibly infinite/continuous) substrate `X`! -/
theorem quotient_dual_invariant_lifts_to_concrete_impossibility {X Q : Type*} [DecidableEq Q]
    (q : X → Q) (opsX : List (TopoOp X)) (opsQ : List (TopoOp Q))
    (hlen : opsX.length = opsQ.length) (hsemi : OpListSemiconj q opsX opsQ hlen)
    (I : Finset Q) (x₀ x_t : X)
    (h0 : q x₀ ∈ I) (ht : q x_t ∉ I)
    (hclosed : ∀ fQ ∈ opsQ, ∀ y ∈ I, fQ y ∈ I) :
    ¬ ProgramReachable {f | f ∈ opsX} x₀ x_t := by
  intro hreach
  have hinv : ∀ f ∈ ({f | f ∈ opsX} : Set (TopoOp X)), Preserves (fun x : X => q x ∈ I) f := by
    intro f hf x hx
    obtain ⟨idx, rfl⟩ := List.mem_iff_get.mp hf
    rw [hsemi idx x]
    exact hclosed (opsQ.get (idx.cast hlen)) (List.get_mem opsQ _) (q x) hx
  exact ht (invariant_blocks_program_reachability {f | f ∈ opsX} (fun x => q x ∈ I) hinv hreach h0)

/-- **Concrete-Substrate Lifted Synthesis-or-Impossibility Dichotomy (`QL1c`):**
    For any concrete substrate `X` semiconjugate onto a finite quotient `Q`, start `x₀ : X`, and
    target quotient class `q_t : Q`, EITHER there exists a loop-free concrete program of length
    `< Fintype.card Q` steering `x₀` into class `q_t`, OR there exists a finite closed dual
    invariant `I : Finset Q` certifying NO finite concrete program on `X` can ever enter `q_t`. -/
theorem quotient_lifted_dichotomy {X Q : Type*} [Fintype Q] [DecidableEq Q]
    (q : X → Q) (opsX : List (TopoOp X)) (opsQ : List (TopoOp Q))
    (hlen : opsX.length = opsQ.length) (hsemi : OpListSemiconj q opsX opsQ hlen)
    (x₀ : X) (q_t : Q) :
    (∃ prog : List (Fin opsX.length),
      prog.length < Fintype.card Q ∧ q (execProgram opsX prog x₀) = q_t) ∨
    (∃ I : Finset Q, q x₀ ∈ I ∧ q_t ∉ I ∧
      ∀ x_t : X, q x_t = q_t → ¬ ProgramReachable {f | f ∈ opsX} x₀ x_t) := by
  rcases constructive_synthesis_or_dual_invariant opsQ (q x₀) q_t with
    ⟨progQ, hlt, hrunQ⟩ | ⟨I, h0, hnt, hclosed⟩
  · left
    let progX : List (Fin opsX.length) := progQ.map (Fin.cast hlen.symm)
    refine ⟨progX, by simp [progX, hlt], ?_⟩
    rw [quotient_lifted_program_replay_exact q opsX opsQ hlen hsemi progX x₀]
    have hmap : progX.map (Fin.cast hlen) = progQ := by
      dsimp only [progX]
      rw [List.map_map]
      have hid : Fin.cast hlen ∘ Fin.cast hlen.symm = id := by funext i; ext; rfl
      rw [hid, List.map_id]
    rw [hmap, hrunQ]
  · right
    refine ⟨I, h0, hnt, fun x_t hqt => ?_⟩
    exact quotient_dual_invariant_lifts_to_concrete_impossibility
      q opsX opsQ hlen hsemi I x₀ x_t h0 (by rw [hqt]; exact hnt) hclosed

/-! ## Section 2: Coarse-Quotient Fiber Leakage Obstruction (`QL2`) -/

/-- **Fiber Leakage Blocks Any Quotient-Level Transition Map (`QL2`):**
    If two concrete states share the same coarse quotient class (`q x₁ = q x₂`) yet diverge after
    applying `fX` (`q (fX x₁) ≠ q (fX x₂)`), then NO quotient operator `fQ : Q → Q` is
    semiconjugate to `fX` (credits `VerificationKernel.Mechanics.Recovered.no_factor_of_witness`), and every
    candidate `fQ` fails replay on at least one of `{x₁, x₂}`. -/
theorem coarse_quotient_fiber_leakage_blocks_semiconjugacy {X Q : Type*}
    (q : X → Q) (fX : X → X) (x₁ x₂ : X)
    (hsame : q x₁ = q x₂) (hsplit : q (fX x₁) ≠ q (fX x₂)) :
    (¬ ∃ fQ : Q → Q, ∀ x : X, q (fX x) = fQ (q x)) ∧
    (∀ fQ : Q → Q, q (fX x₁) ≠ fQ (q x₁) ∨ q (fX x₂) ≠ fQ (q x₂)) := by
  have hno : ¬ ∃ fQ : Q → Q, ∀ x : X, q (fX x) = fQ (q x) := by
    rintro ⟨fQ, hfQ⟩
    exact VerificationKernel.Mechanics.Recovered.no_factor_of_witness q (fun x => q (fX x)) hsame hsplit ⟨fQ, fun x => (hfQ x)⟩
  refine ⟨hno, fun fQ => ?_⟩
  by_contra hboth
  push Not at hboth
  rcases hboth with ⟨h1, h2⟩
  apply hsplit
  rw [h1, h2, hsame]

/-! ## Section 3: Margin-Guarded Multi-Step Native Replay (`QL3`) -/

/-- **Margin-Guarded Multi-Step Native Replay (`QL3`):**
    If a native/perturbed scoring readout `score'` lies within `‖score' - score‖_∞ ≤ eps` and
    every step `k ≤ N` along a compiled trajectory `traj` maintains strict margin
    `2 * eps < score (traj k) (win k) - score (traj k) v` for all `v ≠ win k`, then `win k`
    remains the unique strict winner under `score'` at EVERY step `k ≤ N`. -/
theorem margin_guarded_trace_preserves_argmax {X V : Type*}
    (score score' : X → V → ℝ) (eps : ℝ)
    (hpert : ∀ x v, |score' x v - score x v| ≤ eps)
    (traj : ℕ → X) (win : ℕ → V) (N : ℕ)
    (hguard : ∀ k ≤ N, ∀ v, v ≠ win k → 2 * eps < score (traj k) (win k) - score (traj k) v) :
    ∀ k ≤ N, ∀ v, v ≠ win k → score' (traj k) v < score' (traj k) (win k) := by
  intro k hk v hv
  have hg := hguard k hk v hv
  have h1 := (abs_le.mp (hpert (traj k) (win k))).1
  have h2 := (abs_le.mp (hpert (traj k) v)).2
  linarith

end AtlasWhitebox.RDT.QuotientLiftedTopologicalProgramSoundness
