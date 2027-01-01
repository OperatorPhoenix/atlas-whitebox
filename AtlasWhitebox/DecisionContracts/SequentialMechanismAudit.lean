import EconomicNetworks.Descent.FiniteObservationObstruction

/-! # Attained detection power for adaptive finite-horizon instrument reads

The channel is indexed by the hidden mechanism, the observed state and the
chosen read. A plan may use only the observed history. Signed weights allow
a false alarm to carry a different cost for every null mechanism.
-/

namespace AtlasWhitebox.DecisionContracts.SequentialMechanismAudit

open scoped BigOperators
open VerificationKernel.Foundations.Emergence.AutoregressiveResponseRDT
open EconomicNetworks.Descent.FiniteObservationObstruction

def Plan (A O : Type) : ℕ → Type
  | 0 => Bool
  | n+1 => A × (O → Plan A O n)

variable {A O H X : Type} [Fintype A] [Nonempty A] [Fintype O] [Fintype H]

instance planNonempty (n : ℕ) : Nonempty (Plan A O n) := by
  induction n with
  | zero => exact ⟨false⟩
  | succ n ih => exact ⟨Classical.choice ‹Nonempty A›, fun _ => Classical.choice ih⟩

noncomputable instance planFintype (n : ℕ) : Fintype (Plan A O n) := by
  classical
  induction n with
  | zero => exact inferInstanceAs (Fintype Bool)
  | succ n ih =>
    letI := ih
    exact inferInstanceAs (Fintype (A × (O → Plan A O n)))

variable (K : H → X → A → O → ℝ) (next : X → A → O → X)

noncomputable def rate : (n : ℕ) → Plan A O n → X → H → ℝ
  | 0, p, _, _ => if (show Bool from p) = true then 1 else 0
  | n+1, p, x, h => ∑ o, K h x p.1 o * rate n (p.2 o) (next x p.1 o) h

noncomputable def value : ℕ → X → (H → ℝ) → ℝ
  | 0, _, w => max 0 (∑ h, w h)
  | n+1, x, w => Finset.univ.sup' Finset.univ_nonempty fun a =>
      ∑ o, value n (next x a o) (fun h => w h * K h x a o)

omit [Fintype A] [Nonempty A] in
private theorem expand_score (n : ℕ) (x : X) (w : H → ℝ) (a : A) (g : O → Plan A O n) :
    (∑ h, w h * rate K next (n+1) (a,g) x h) =
    ∑ o, ∑ h, (w h * K h x a o) * rate K next n (g o) (next x a o) h := by
  simp only [rate, Finset.mul_sum, mul_assoc]
  exact Finset.sum_comm

theorem attained_value (n : ℕ) (x : X) (w : H → ℝ) :
    IsGreatest {v : ℝ | ∃ p : Plan A O n, v = ∑ h, w h * rate K next n p x h}
      (value K next n x w) := by
  classical
  induction n generalizing x w with
  | zero =>
    constructor
    · by_cases pos : 0 ≤ ∑ h, w h
      · exact ⟨true, by simp [value, rate, max_eq_right pos]⟩
      · exact ⟨false, by simp [value, rate, max_eq_left (le_of_not_ge pos)]⟩
    · rintro _ ⟨p,rfl⟩
      change Bool at p
      cases p <;> simp [rate, value]
  | succ n ih =>
    let q (a : A) (o : O) := value K next n (next x a o) (fun h => w h * K h x a o)
    obtain ⟨a, _, ha⟩ := Finset.exists_mem_eq_sup' Finset.univ_nonempty (fun a => ∑ o, q a o)
    constructor
    · choose g hg using fun o => (ih (next x a o) (fun h => w h * K h x a o)).1
      refine ⟨(a,g), ?_⟩
      rw [expand_score]
      exact ha.trans (Finset.sum_congr rfl fun o _ => hg o)
    · rintro _ ⟨⟨b,g⟩,rfl⟩
      rw [expand_score]
      exact le_trans (Finset.sum_le_sum fun o _ =>
        (ih (next x b o) (fun h => w h * K h x b o)).2 ⟨g o,rfl⟩)
        (Finset.le_sup' (fun a => ∑ o, q a o) (Finset.mem_univ b))

/-- One randomized adaptive instrument meets every mechanism's rate box if and
only if every signed payoff satisfies the same finite-horizon backward bound. -/
theorem achievable_iff_backward (n : ℕ) (x : X) (b e : H → ℝ) (he : ∀ h, 0 ≤ e h) :
    (∃ μ : Plan A O n → ℝ, IsProbDist μ ∧
      ∀ h, |b h - ∑ p, μ p * rate K next n p x h| ≤ e h) ↔
    ∀ w : H → ℝ, (∑ h, w h * b h) ≤ value K next n x w + ∑ h, |w h| * e h := by
  rw [feasible_iff_all_payoffs (fun p h => rate K next n p x h) b e he]
  apply forall_congr'
  intro w
  have best := attained_value K next n x w
  constructor
  · rintro ⟨p,hp⟩
    exact hp.trans (add_le_add (best.2 ⟨p,rfl⟩) le_rfl)
  · intro hw
    obtain ⟨p,hp⟩ := best.1
    exact ⟨p, by rwa [← hp]⟩

end AtlasWhitebox.DecisionContracts.SequentialMechanismAudit

