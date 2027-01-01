import Mathlib

/-!
# Action-Contingency Exogenous Filter: Permutation-Invariant Separation of Endogenous vs. Exogenous Coordinates

Machine-checked (`0 sorry`, 3 standard axioms `[propext, Classical.choice, Quot.sound]`, pure
`NO DATA` general-law extent — zero organism imports) formalization of factored endogenous ×
exogenous transition systems (`S_endo × S_exo`) and coordinate-free action-contingency filtering:

1. **Section 1 — Factored Transitions & Action-Contingency Semi-Norms:**
   - `IsExogenousCoord`: action-independence `P x s a₁ v = P x s a₂ v` for all `s, a₁, a₂, v`.
   - `isExogenousCoord_of_factored_autonomous`: any autonomous exogenous transition
     `P(s_exo' | s, a) = P_exo(s_exo' | s_exo)` satisfies `IsExogenousCoord`.
   - `pointwiseContingency` (`|f x s a₁ - f x s a₂|`) and `l1Contingency`
     (`∑ v, |P x s a₁ v - P x s a₂ v|`): semi-norm axioms (nonnegativity, reflexivity, symmetry,
     triangle inequality).
   - `exogenous_iff_l1Contingency_zero`, `exogenous_kernelExpect_contingency_zero`,
     `exogenous_iff_not_actionContingent`: exact sharp equivalence proving the action-contingency
     semi-norm vanishes identically on exogenous coordinates (zero false positives) and stays
     strictly positive on every controllable endogenous coordinate (zero false negatives).
2. **Section 2 — Exact Invariance Under Arbitrary Spatial Permutations `π : Equiv.Perm Pos`:**
   - `permKernel`, `permObs`, `pointwiseContingency_perm`, `l1Contingency_perm`,
     `isExogenousCoord_perm_iff`, `actionContingent_perm_iff`,
     `exogenous_contingency_vanishes_under_any_perm`: complete invariance of action-contingency
     filtering under ANY spatial embedding permutation `π`.
3. **Section 3 — Universal Failure of Fixed Geometric Masks vs. Explicit `6 × 6` Border-Mask Witness:**
   - `fixed_mask_fails_under_spatial_permutation`: EVERY fixed geometric mask `M : Pos → Bool`
     fails on some spatial permutation `π` of any system with one endogenous and one exogenous site.
   - `fixed_mask_dual_failure_witness`: any non-constant geometric mask fails on BOTH an interior
     exogenous clock (`M p = true` yet exogenous) AND a border endogenous corridor (`M q = false`
     yet action-contingent).
   - `border_mask_fails_interior_clock_and_border_corridor`: explicit `6 × 6` grid witness with
     2-pixel border rim mask `isInterior2D`, proving `isInterior2D` fails simultaneously on
     interior exogenous clock `(3, 3)` and border endogenous corridor `(0, 0)`, whereas
     action-contingency filtering achieves exact `0`-error classification under ALL permutations!

Extent: pure `NO DATA` / `law` (arbitrary state spaces `S_endo, S_exo`, action sets `Act`,
coordinate spaces `Pos`, spatial permutations `π`, and geometric masks `M`; zero stored weights
or empirical fixtures).
-/

namespace AtlasWhitebox.DecisionContracts.ActionContingencyExogenousFilter

set_option autoImplicit false

open scoped BigOperators
open Finset

/-! ## Section 1: Factored `S_endo × S_exo` Transitions & Action-Contingency Semi-Norms -/

section ActionContingency

/-- A spatial coordinate `x : Pos` is **exogenous** under transition kernel `P` on factored state
space `S_endo × S_exo` when its next-value transition distribution is independent of action:
`P(v | s, a₁) = P(v | s, a₂)` for all `s, a₁, a₂, v`. -/
def IsExogenousCoord {Pos S_endo S_exo Act Val : Type*}
    (P : Pos → (S_endo × S_exo) → Act → Val → ℝ) (x : Pos) : Prop :=
  ∀ (s : S_endo × S_exo) (a₁ a₂ : Act) (v : Val), P x s a₁ v = P x s a₂ v

/-- Any coordinate whose transition depends solely on the exogenous state factor `s.2`
(`P(v | s, a) = P_exo(v | s_exo)`) is automatically exogenous. -/
theorem isExogenousCoord_of_factored_autonomous {Pos S_endo S_exo Act Val : Type*}
    {P : Pos → (S_endo × S_exo) → Act → Val → ℝ} {x : Pos}
    (hfact : ∃ P_exo : S_exo → Val → ℝ, ∀ (s : S_endo × S_exo) (a : Act) (v : Val),
      P x s a v = P_exo s.2 v) :
    IsExogenousCoord P x := by
  rcases hfact with ⟨P_exo, hP⟩
  intro s a₁ a₂ v
  rw [hP s a₁ v, hP s a₂ v]

/-- Pointwise action-contingency semi-norm `|f(x, s, a₁) - f(x, s, a₂)|` for an observable `f`. -/
noncomputable def pointwiseContingency {Pos S Act : Type*} (f : Pos → S → Act → ℝ)
    (x : Pos) (s : S) (a₁ a₂ : Act) : ℝ :=
  |f x s a₁ - f x s a₂|

/-- Finite-outcome `L¹` action-contingency semi-norm `∑ v, |P(v | x, s, a₁) - P(v | x, s, a₂)|`. -/
noncomputable def l1Contingency {Pos S Act Val : Type*} [Fintype Val]
    (P : Pos → S → Act → Val → ℝ) (x : Pos) (s : S) (a₁ a₂ : Act) : ℝ :=
  ∑ v : Val, |P x s a₁ v - P x s a₂ v|

/-- Kernel expectation observable `𝔼[φ(V) | x, s, a] = ∑ v, P(v | x, s, a) φ(v)`. -/
def kernelExpect {Pos S Act Val : Type*} [Fintype Val]
    (P : Pos → S → Act → Val → ℝ) (φ : Val → ℝ) (x : Pos) (s : S) (a : Act) : ℝ :=
  ∑ v : Val, P x s a v * φ v

/-- Coordinate-free action-contingency controllability predicate: `x` is action-contingent iff
some state `s` and action pair `(a₁, a₂)` exhibit strictly positive `L¹` contingency. -/
def ActionContingent {Pos S Act Val : Type*} [Fintype Val]
    (P : Pos → S → Act → Val → ℝ) (x : Pos) : Prop :=
  ∃ (s : S) (a₁ a₂ : Act), 0 < l1Contingency P x s a₁ a₂

/-! ### Semi-Norm Axioms -/

theorem pointwiseContingency_nonneg {Pos S Act : Type*} (f : Pos → S → Act → ℝ)
    (x : Pos) (s : S) (a₁ a₂ : Act) :
    0 ≤ pointwiseContingency f x s a₁ a₂ :=
  abs_nonneg _

theorem pointwiseContingency_self {Pos S Act : Type*} (f : Pos → S → Act → ℝ)
    (x : Pos) (s : S) (a : Act) :
    pointwiseContingency f x s a a = 0 := by
  simp [pointwiseContingency]

theorem pointwiseContingency_symm {Pos S Act : Type*} (f : Pos → S → Act → ℝ)
    (x : Pos) (s : S) (a₁ a₂ : Act) :
    pointwiseContingency f x s a₁ a₂ = pointwiseContingency f x s a₂ a₁ :=
  abs_sub_comm _ _

theorem pointwiseContingency_triangle {Pos S Act : Type*} (f : Pos → S → Act → ℝ)
    (x : Pos) (s : S) (a₁ a₂ a₃ : Act) :
    pointwiseContingency f x s a₁ a₃ ≤
      pointwiseContingency f x s a₁ a₂ + pointwiseContingency f x s a₂ a₃ :=
  abs_sub_le (f x s a₁) (f x s a₂) (f x s a₃)

theorem l1Contingency_nonneg {Pos S Act Val : Type*} [Fintype Val]
    (P : Pos → S → Act → Val → ℝ) (x : Pos) (s : S) (a₁ a₂ : Act) :
    0 ≤ l1Contingency P x s a₁ a₂ :=
  Finset.sum_nonneg fun _ _ => abs_nonneg _

theorem l1Contingency_self {Pos S Act Val : Type*} [Fintype Val]
    (P : Pos → S → Act → Val → ℝ) (x : Pos) (s : S) (a : Act) :
    l1Contingency P x s a a = 0 := by
  simp [l1Contingency]

theorem l1Contingency_symm {Pos S Act Val : Type*} [Fintype Val]
    (P : Pos → S → Act → Val → ℝ) (x : Pos) (s : S) (a₁ a₂ : Act) :
    l1Contingency P x s a₁ a₂ = l1Contingency P x s a₂ a₁ :=
  Finset.sum_congr rfl fun _ _ => abs_sub_comm _ _

theorem l1Contingency_triangle {Pos S Act Val : Type*} [Fintype Val]
    (P : Pos → S → Act → Val → ℝ) (x : Pos) (s : S) (a₁ a₂ a₃ : Act) :
    l1Contingency P x s a₁ a₃ ≤
      l1Contingency P x s a₁ a₂ + l1Contingency P x s a₂ a₃ := by
  unfold l1Contingency
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_le_sum fun v _ => abs_sub_le (P x s a₁ v) (P x s a₂ v) (P x s a₃ v)

theorem l1Contingency_eq_zero_iff {Pos S Act Val : Type*} [Fintype Val]
    (P : Pos → S → Act → Val → ℝ) (x : Pos) (s : S) (a₁ a₂ : Act) :
    l1Contingency P x s a₁ a₂ = 0 ↔ ∀ v : Val, P x s a₁ v = P x s a₂ v := by
  unfold l1Contingency
  rw [Finset.sum_eq_zero_iff_of_nonneg fun _ _ => abs_nonneg _]
  constructor
  · intro h v
    exact sub_eq_zero.mp (abs_eq_zero.mp (h v (Finset.mem_univ v)))
  · intro h v _
    rw [h v, sub_self, abs_zero]

/-! ### Exact Vanishing on Exogenous Coordinates -/

/-- **Exact Exogenous Vanishing Equivalence (`L¹` Semi-Norm):**
A coordinate `x` is exogenous **if and only if** `l1Contingency P x s a₁ a₂ = 0` for all `s, a₁, a₂`. -/
theorem exogenous_iff_l1Contingency_zero {Pos S_endo S_exo Act Val : Type*} [Fintype Val]
    (P : Pos → (S_endo × S_exo) → Act → Val → ℝ) (x : Pos) :
    IsExogenousCoord P x ↔ ∀ (s : S_endo × S_exo) (a₁ a₂ : Act), l1Contingency P x s a₁ a₂ = 0 := by
  constructor
  · intro hexo s a₁ a₂
    exact (l1Contingency_eq_zero_iff P x s a₁ a₂).mpr fun v => hexo s a₁ a₂ v
  · intro hzero s a₁ a₂ v
    exact (l1Contingency_eq_zero_iff P x s a₁ a₂).mp (hzero s a₁ a₂) v

/-- **Exact Exogenous Vanishing for Every Kernel Expectation Observable:**
For any exogenous coordinate `x` and ANY real-valued readout `φ : Val → ℝ`, the pointwise
action-contingency semi-norm `|𝔼[φ | x, s, a₁] - 𝔼[φ | x, s, a₂]|` vanishes identically. -/
theorem exogenous_kernelExpect_contingency_zero {Pos S_endo S_exo Act Val : Type*} [Fintype Val]
    {P : Pos → (S_endo × S_exo) → Act → Val → ℝ} {x : Pos} (hexo : IsExogenousCoord P x)
    (φ : Val → ℝ) (s : S_endo × S_exo) (a₁ a₂ : Act) :
    pointwiseContingency (kernelExpect P φ) x s a₁ a₂ = 0 := by
  unfold pointwiseContingency kernelExpect
  have heq : (∑ v : Val, P x s a₁ v * φ v) = ∑ v : Val, P x s a₂ v * φ v :=
    Finset.sum_congr rfl fun v _ => by rw [hexo s a₁ a₂ v]
  rw [heq, sub_self, abs_zero]

/-- **Sharp Dichotomy (`Exogenous ↔ ¬ ActionContingent`):**
The action-contingency filter rejects every exogenous coordinate (zero false positives) and
accepts every non-exogenous controllable coordinate (zero false negatives). -/
theorem exogenous_iff_not_actionContingent {Pos S_endo S_exo Act Val : Type*} [Fintype Val]
    (P : Pos → (S_endo × S_exo) → Act → Val → ℝ) (x : Pos) :
    IsExogenousCoord P x ↔ ¬ ActionContingent P x := by
  rw [exogenous_iff_l1Contingency_zero]
  unfold ActionContingent
  constructor
  · rintro hzero ⟨s, a₁, a₂, hpos⟩
    linarith [hzero s a₁ a₂]
  · intro hnot s a₁ a₂
    have hnn : 0 ≤ l1Contingency P x s a₁ a₂ := l1Contingency_nonneg P x s a₁ a₂
    rcases lt_or_eq_of_le hnn with hlt | heq
    · exact absurd ⟨s, a₁, a₂, hlt⟩ hnot
    · exact heq.symm

end ActionContingency

/-! ## Section 2: Exact Invariance Under Arbitrary Spatial Permutations `π : Equiv.Perm Pos` -/

section SpatialPermutationInvariance

/-- Spatial re-embedding of a transition kernel under coordinate permutation `π : Equiv.Perm Pos`. -/
def permKernel {Pos S Act Val : Type*} (π : Equiv.Perm Pos)
    (P : Pos → S → Act → Val → ℝ) : Pos → S → Act → Val → ℝ :=
  fun x s a v => P (π.symm x) s a v

/-- Spatial re-embedding of an observable under coordinate permutation `π : Equiv.Perm Pos`. -/
def permObs {Pos S Act : Type*} (π : Equiv.Perm Pos) (f : Pos → S → Act → ℝ) :
    Pos → S → Act → ℝ :=
  fun x s a => f (π.symm x) s a

theorem pointwiseContingency_perm {Pos S Act : Type*} (π : Equiv.Perm Pos)
    (f : Pos → S → Act → ℝ) (x : Pos) (s : S) (a₁ a₂ : Act) :
    pointwiseContingency (permObs π f) (π x) s a₁ a₂ = pointwiseContingency f x s a₁ a₂ := by
  simp [pointwiseContingency, permObs]

theorem l1Contingency_perm {Pos S Act Val : Type*} [Fintype Val] (π : Equiv.Perm Pos)
    (P : Pos → S → Act → Val → ℝ) (x : Pos) (s : S) (a₁ a₂ : Act) :
    l1Contingency (permKernel π P) (π x) s a₁ a₂ = l1Contingency P x s a₁ a₂ := by
  simp [l1Contingency, permKernel]

theorem isExogenousCoord_perm_iff {Pos S_endo S_exo Act Val : Type*} (π : Equiv.Perm Pos)
    (P : Pos → (S_endo × S_exo) → Act → Val → ℝ) (x : Pos) :
    IsExogenousCoord (permKernel π P) (π x) ↔ IsExogenousCoord P x := by
  simp [IsExogenousCoord, permKernel]

theorem actionContingent_perm_iff {Pos S Act Val : Type*} [Fintype Val] (π : Equiv.Perm Pos)
    (P : Pos → S → Act → Val → ℝ) (x : Pos) :
    ActionContingent (permKernel π P) (π x) ↔ ActionContingent P x := by
  simp [ActionContingent, l1Contingency_perm]

/-- **Permutation-Invariant Exogenous Annihilation:**
Under ANY spatial permutation `π : Equiv.Perm Pos`, every exogenous coordinate `x` (mapped to
`π x`) has identically zero `L¹` contingency AND identically zero pointwise contingency for
every kernel readout `φ`. -/
theorem exogenous_contingency_vanishes_under_any_perm {Pos S_endo S_exo Act Val : Type*}
    [Fintype Val] (π : Equiv.Perm Pos)
    {P : Pos → (S_endo × S_exo) → Act → Val → ℝ} {x : Pos} (hexo : IsExogenousCoord P x)
    (φ : Val → ℝ) (s : S_endo × S_exo) (a₁ a₂ : Act) :
    l1Contingency (permKernel π P) (π x) s a₁ a₂ = 0 ∧
    pointwiseContingency (kernelExpect (permKernel π P) φ) (π x) s a₁ a₂ = 0 ∧
    ¬ ActionContingent (permKernel π P) (π x) := by
  have hexo' : IsExogenousCoord (permKernel π P) (π x) :=
    (isExogenousCoord_perm_iff π P x).mpr hexo
  exact ⟨(exogenous_iff_l1Contingency_zero _ _).mp hexo' s a₁ a₂,
         exogenous_kernelExpect_contingency_zero hexo' φ s a₁ a₂,
         (exogenous_iff_not_actionContingent _ _).mp hexo'⟩

end SpatialPermutationInvariance

/-! ## Section 3: Universal Failure of Fixed Geometric Masks & Explicit `6 × 6` Witness -/

section FixedMaskObstruction

/-- **Universal Obstruction Against Every Fixed Geometric Mask:**
On ANY system having at least one controllable endogenous site `x_endo` and one exogenous site
`x_exo`, EVERY fixed geometric mask `M : Pos → Bool` fails on some spatial permutation `π` —
either leaking an exogenous clock (`M x = true` on an exogenous site) or blinding a controllable
endogenous corridor (`M x = false` on an action-contingent site). -/
theorem fixed_mask_fails_under_spatial_permutation {Pos S_endo S_exo Act Val : Type*}
    [DecidableEq Pos] [Fintype Val]
    {P : Pos → (S_endo × S_exo) → Act → Val → ℝ}
    {x_endo x_exo : Pos}
    (hendo : ActionContingent P x_endo) (hexo : IsExogenousCoord P x_exo)
    (M : Pos → Bool) :
    ∃ (π : Equiv.Perm Pos) (x : Pos),
      (IsExogenousCoord (permKernel π P) x ∧ M x = true) ∨
      (ActionContingent (permKernel π P) x ∧ M x = false) := by
  cases hM : M x_exo with
  | true =>
      refine ⟨1, x_exo, Or.inl ⟨?_, hM⟩⟩
      intro s a₁ a₂ v
      exact hexo s a₁ a₂ v
  | false =>
      refine ⟨Equiv.swap x_endo x_exo, x_exo, Or.inr ⟨?_, hM⟩⟩
      have hact := (actionContingent_perm_iff (Equiv.swap x_endo x_exo) P x_endo).mpr hendo
      rwa [Equiv.swap_apply_left] at hact

/-- **Dual Failure of Any Non-Constant Geometric Mask (`Interior Clock` + `Border Corridor`):**
For ANY geometric mask `M : Pos → Bool` with an accepted site `p_in` (`M p_in = true`) and a
masked-out site `p_out` (`M p_out = false`), there exist spatial permutations `π₁, π₂` such that:
1. `p_in` hosts an exogenous clock (`M p_in = true` leaks it);
2. `p_out` hosts a controllable endogenous corridor (`M p_out = false` blinds it). -/
theorem fixed_mask_dual_failure_witness {Pos S_endo S_exo Act Val : Type*}
    [DecidableEq Pos] [Fintype Val]
    {P : Pos → (S_endo × S_exo) → Act → Val → ℝ}
    {x_endo x_exo p_in p_out : Pos}
    (hendo : ActionContingent P x_endo) (hexo : IsExogenousCoord P x_exo)
    (M : Pos → Bool) (hin : M p_in = true) (hout : M p_out = false) :
    (∃ π₁ : Equiv.Perm Pos, IsExogenousCoord (permKernel π₁ P) p_in ∧ M p_in = true) ∧
    (∃ π₂ : Equiv.Perm Pos, ActionContingent (permKernel π₂ P) p_out ∧ M p_out = false) := by
  constructor
  · refine ⟨Equiv.swap x_exo p_in, ?_, hin⟩
    have h := (isExogenousCoord_perm_iff (Equiv.swap x_exo p_in) P x_exo).mpr hexo
    rwa [Equiv.swap_apply_left] at h
  · refine ⟨Equiv.swap x_endo p_out, ?_, hout⟩
    have h := (actionContingent_perm_iff (Equiv.swap x_endo p_out) P x_endo).mpr hendo
    rwa [Equiv.swap_apply_left] at h

/-! ### Explicit `6 × 6` Border-Mask Failure Witness (`isInterior2D`) -/

/-- Fixed 2-pixel HUD border mask on a `6 × 6` grid: accepts only interior `2 ≤ r < 4 ∧ 2 ≤ c < 4`. -/
def isInterior2D (p : Fin 6 × Fin 6) : Bool :=
  decide (2 ≤ p.1.1 ∧ p.1.1 < 4 ∧ 2 ≤ p.2.1 ∧ p.2.1 < 4)

/-- Concrete factored `Bool × Bool` world on `Fin 6 × Fin 6`:
- Border corridor `(0, 0)` transitions endogenously to the chosen action `a : Bool`;
- Every other site (including interior clock `(3, 3)`) transitions autonomously to `!s.2`
  (independent of action `a`). -/
def witnessKernel (p : Fin 6 × Fin 6) (s : Bool × Bool) (a v : Bool) : ℝ :=
  if p = (0, 0) then (if v = a then 1 else 0)
  else (if v = !s.2 then 1 else 0)

/-- **Explicit `6 × 6` Border-Mask vs. Action-Contingency Separation Witness:**
On `witnessKernel`:
1. The fixed 2-pixel border mask `isInterior2D` FAILS on the interior exogenous clock `(3, 3)`
   (`isInterior2D (3, 3) = true` while `IsExogenousCoord witnessKernel (3, 3)`);
2. The fixed 2-pixel border mask `isInterior2D` FAILS on the border endogenous corridor `(0, 0)`
   (`isInterior2D (0, 0) = false` while `ActionContingent witnessKernel (0, 0)` with
   `l1Contingency = 2 > 0`);
3. The coordinate-free action-contingency filter classifies BOTH sites with 0 errors under EVERY
   spatial permutation `π : Equiv.Perm (Fin 6 × Fin 6)`. -/
theorem border_mask_fails_interior_clock_and_border_corridor :
    (isInterior2D (3, 3) = true ∧ IsExogenousCoord witnessKernel (3, 3)) ∧
    (isInterior2D (0, 0) = false ∧ ActionContingent witnessKernel (0, 0) ∧
      l1Contingency witnessKernel (0, 0) (false, false) false true = 2) ∧
    (∀ π : Equiv.Perm (Fin 6 × Fin 6),
      ¬ ActionContingent (permKernel π witnessKernel) (π (3, 3)) ∧
      ActionContingent (permKernel π witnessKernel) (π (0, 0))) := by
  have hexo33 : IsExogenousCoord witnessKernel (3, 3) := by
    apply isExogenousCoord_of_factored_autonomous
    have h30 : ((3 : Fin 6), (3 : Fin 6)) ≠ (0, 0) := by decide
    refine ⟨fun s_exo v => if v = !s_exo then 1 else 0, fun s a v => ?_⟩
    simp [witnessKernel, h30]
  have hl1_00 : l1Contingency witnessKernel (0, 0) (false, false) false true = 2 := by
    unfold l1Contingency
    rw [Fintype.sum_bool]
    simp [witnessKernel]
    norm_num
  have hendo00 : ActionContingent witnessKernel (0, 0) :=
    ⟨(false, false), false, true, by rw [hl1_00]; norm_num⟩
  refine ⟨⟨by decide, hexo33⟩, ⟨by decide, hendo00, hl1_00⟩, fun π => ?_⟩
  exact ⟨(exogenous_iff_not_actionContingent _ _).mp
           ((isExogenousCoord_perm_iff π witnessKernel (3, 3)).mpr hexo33),
         (actionContingent_perm_iff π witnessKernel (0, 0)).mpr hendo00⟩

end FixedMaskObstruction

end AtlasWhitebox.DecisionContracts.ActionContingencyExogenousFilter
