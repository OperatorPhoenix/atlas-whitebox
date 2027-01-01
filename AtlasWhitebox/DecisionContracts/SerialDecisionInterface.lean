import VerificationKernel.Kernel.Semantics.Factorization
import Mathlib.Data.Fin.Basic
import Mathlib.Tactic

/-! # Minimum message alphabets for a serial explanation on admitted originals

Two partial responses conflict when they disagree on an admitted common suffix.
At consecutive cuts, the second coloring must also respect the first message and
the common middle read. The one-cut criterion is the characteristic-graph
criterion from zero-error function computation with decoder side information.
-/
namespace AtlasWhitebox.DecisionContracts.SerialDecisionInterface

open VerificationKernel.Mechanics.Recovered

private theorem decoder_exists {R M S O : Type*} [Nonempty O]
    (msg : R → M) (side : R → S) (out : R → O)
    (proper : ∀ r r', side r = side r' → out r ≠ out r' → msg r ≠ msg r') :
    ∃ d : M → S → O, ∀ r, d (msg r) (side r) = out r := by
  obtain ⟨d, hd⟩ := (factors_iff_fiber_constant (fun r => (msg r, side r)) out).mpr (by
    intro a b he
    by_contra ho
    exact proper a b (congrArg Prod.snd he) ho (congrArg Prod.fst he))
  exact ⟨fun m s => d (m,s), fun r => (hd r).symm⟩

/-- Exactly the proper colorings of the conflict graph are feasible messages on a
single cut. The graph uses only shared suffixes admitted for both prefixes. -/
theorem single_cut_iff_coloring {X Y O : Type*} [Nonempty O]
    (reach : X → Y → Prop) (out : X → Y → O) (k : ℕ) :
    (∃ (e : X → Fin k) (d : Fin k → Y → O), ∀ x y, reach x y → d (e x) y = out x y) ↔
      ∃ e : X → Fin k, ∀ x x' y, reach x y → reach x' y →
        out x y ≠ out x' y → e x ≠ e x' := by
  constructor
  · rintro ⟨e,d,h⟩
    refine ⟨e, fun x x' y hx hx' hn he => hn ?_⟩
    rw [← h _ _ hx, ← h _ _ hx', he]
  · rintro ⟨e,h⟩
    let R := {p : X × Y // reach p.1 p.2}
    obtain ⟨d,hd⟩ := decoder_exists (fun r : R => e r.val.1) (fun r => r.val.2)
      (fun r => out r.val.1 r.val.2) (by
        rintro ⟨⟨x,y⟩,hx⟩ ⟨⟨x',y'⟩,hx'⟩ he
        dsimp at he
        subst y'
        exact h x x' y hx hx')
    exact ⟨e,d,fun x y hr => hd ⟨(x,y),hr⟩⟩

/-- The stipulated alphabet condition accounts for the total transition's values
on unreachable messages, including when one of the alphabets is empty. -/
theorem serial_iff_compatible_colorings {X Y Z O : Type*} [Nonempty O]
    (reach : X → Y → Z → Prop) (out : X → Y → Z → O) (k m : ℕ) :
    (∃ (e : X → Fin k) (t : Fin k → Y → Fin m) (d : Fin m → Z → O),
      ∀ x y z, reach x y z → d (t (e x) y) z = out x y z) ↔
    ∃ (e : X → Fin k) (c : X → Y → Fin m),
      (∀ x x' y, e x = e x' → c x y = c x' y) ∧
      (∀ x y x' y' z, reach x y z → reach x' y' z →
        out x y z ≠ out x' y' z → c x y ≠ c x' y') ∧
      (Nonempty X ∨ IsEmpty Y ∨ k = 0 ∨ 0 < m) := by
  classical
  constructor
  · rintro ⟨e,t,d,h⟩
    refine ⟨e, fun x => t (e x), fun x x' y he => congrArg (fun a => t a y) he, ?_, ?_⟩
    · intro x y x' y' z hx hx' hn he
      apply hn
      exact (h _ _ _ hx).symm.trans ((congrArg (fun a => d a z) he).trans (h _ _ _ hx'))
    · by_cases hy : Nonempty Y
      · by_cases hk : k = 0
        · exact Or.inr (Or.inr (Or.inl hk))
        · have a : Fin k := ⟨0,Nat.pos_of_ne_zero hk⟩
          exact Or.inr (Or.inr (Or.inr (Nat.zero_lt_of_lt (t a hy.some).isLt)))
      · exact Or.inr (Or.inl (not_nonempty_iff.mp hy))
  · rintro ⟨e,c,stable,h,inh⟩
    have transition : ∃ t : Fin k → Y → Fin m, ∀ x y, t (e x) y = c x y := by
      by_cases hk : k = 0
      · subst k
        exact ⟨Fin.elim0, fun x => (e x).elim0⟩
      · haveI : Nonempty (Y → Fin m) := by
          rcases inh with hx | hy | hk' | hm
          · exact ⟨c hx.some⟩
          · exact ⟨fun y => (hy.false y).elim⟩
          · exact (hk hk').elim
          · exact ⟨fun _ => ⟨0,hm⟩⟩
        obtain ⟨t,ht⟩ := (factors_iff_fiber_constant e c).mpr
          (fun a b he => funext fun y => stable a b y he)
        exact ⟨t, fun x y => congrFun (ht x).symm y⟩
    obtain ⟨t,ht⟩ := transition
    let R := {p : (X × Y) × Z // reach p.1.1 p.1.2 p.2}
    obtain ⟨d,hd⟩ := decoder_exists (fun r : R => c r.val.1.1 r.val.1.2)
      (fun r => r.val.2) (fun r => out r.val.1.1 r.val.1.2 r.val.2) (by
        rintro ⟨⟨⟨x,y⟩,z⟩,hx⟩ ⟨⟨⟨x',y'⟩,z'⟩,hx'⟩ he
        dsimp at he
        subst z'
        exact h x y x' y' z hx hx')
    exact ⟨e,t,d,fun x y z hr => (congrArg (fun a => d a z) (ht x y)).trans
      (hd ⟨((x,y),z),hr⟩)⟩

end AtlasWhitebox.DecisionContracts.SerialDecisionInterface
