import Relic.EndogenousLockInLoop.PipelineProbeComplexity

/-! A bounded-depth decision program for a finite roster of admitted source inputs
can branch on any allowed binary read. Uniform outputs stop immediately. -/
namespace AtlasWhitebox.DecisionContracts.NativeReadProgram
open Relic.EndogenousLockInLoop

variable {X Q O : Type*} (read : X → Q → Bool) (out : X → O)

def Possible (D : Finset X) (d : ℕ) : Prop :=
  ∃ T : AdaptiveTree Q O, T.depth ≤ d ∧ ∀ x ∈ D, T.eval (read x) = out x

def Uniform (D : Finset X) := ∃ o, ∀ x ∈ D, o = out x

theorem possible_zero (D : Finset X) : Possible read out D 0 ↔ Uniform out D := by
  constructor
  · rintro ⟨T, hd, he⟩
    cases T with
    | leaf o => exact ⟨o, he⟩
    | branch q t f => simp [AdaptiveTree.depth] at hd
  · rintro ⟨o, h⟩
    exact ⟨.leaf o, Nat.zero_le _, h⟩

theorem possible_succ (D : Finset X) (d : ℕ) :
    Possible read out D (d+1) ↔ Uniform out D ∨ ∃ q : Q,
      Possible read out (D.filter (fun x => read x q = true)) d ∧
      Possible read out (D.filter (fun x => read x q = false)) d := by
  constructor
  · rintro ⟨T, hd, he⟩
    cases T with
    | leaf o => exact Or.inl ⟨o, he⟩
    | branch q t f =>
      simp only [AdaptiveTree.depth] at hd
      refine Or.inr ⟨q, ⟨t, by omega, ?_⟩, ⟨f, by omega, ?_⟩⟩
      · intro x hx
        obtain ⟨hx, hq⟩ := Finset.mem_filter.mp hx
        simpa [AdaptiveTree.eval, hq] using he x hx
      · intro x hx
        obtain ⟨hx, hq⟩ := Finset.mem_filter.mp hx
        simpa [AdaptiveTree.eval, hq] using he x hx
  · rintro (⟨o, h⟩ | ⟨q, ⟨t, ht, et⟩, ⟨f, hf, ef⟩⟩)
    · exact ⟨.leaf o, Nat.zero_le _, h⟩
    · refine ⟨.branch q t f, ?_, ?_⟩
      · simp only [AdaptiveTree.depth]
        omega
      · intro x hx
        cases hq : read x q
        · simpa [AdaptiveTree.eval, hq] using ef x (Finset.mem_filter.mpr ⟨hx, hq⟩)
        · simpa [AdaptiveTree.eval, hq] using et x (Finset.mem_filter.mpr ⟨hx, hq⟩)

/-- The planner consumes explicit lists of allowed queries and possible output labels. -/
def fits [DecidableEq O] (qs : List Q) (os : List O) : ℕ → Finset X → Bool
  | 0, D => os.any (fun o => decide (∀ x ∈ D, o = out x))
  | d+1, D => os.any (fun o => decide (∀ x ∈ D, o = out x)) ||
      qs.any (fun q =>
        fits qs os d (D.filter (fun x => read x q = true)) &&
        fits qs os d (D.filter (fun x => read x q = false)))

theorem fits_iff_possible [DecidableEq O] (qs : List Q) (os : List O)
    (hq : ∀ q : Q, q ∈ qs) (ho : ∀ o : O, o ∈ os) (d : ℕ) (D : Finset X) :
    fits read out qs os d D = true ↔ Possible read out D d := by
  have uni (U : Finset X) : (os.any (fun o => decide (∀ x ∈ U, o = out x)) = true) ↔
      Uniform out U := by simp [Uniform, ho]
  induction d generalizing D with
  | zero => rw [fits, uni, possible_zero]
  | succ d ih => simp [fits, uni, possible_succ, ih, hq]

end AtlasWhitebox.DecisionContracts.NativeReadProgram

#print axioms AtlasWhitebox.DecisionContracts.NativeReadProgram.fits_iff_possible
