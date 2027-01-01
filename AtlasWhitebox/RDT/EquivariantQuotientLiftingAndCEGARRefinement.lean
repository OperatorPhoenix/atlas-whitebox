import Mathlib
import AtlasWhitebox.RDT.QuotientLiftedTopologicalProgramSoundness

/-!
# Equivariant Quotient Lifting, Linear Nullspace Collapse & Automated CEGAR Semiconjugacy Refinement

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) formalization of the four algebraic shortcuts turning an astronomical
input space into compact equivariant chart atlases:

1. **Exact `G`-Equivariant Orbit Lifting (`EQ1`):**
   - `equivariant_execProgram_commutes` & `equivariant_program_replay_on_orbit`: if a symmetry
     monoid `G` commutes with readout `q` and concrete operations `opsX`, any single program
     synthesized on one representative `x₀` replays identically across the entire orbit `g • x₀`.
   - `equivariant_dual_invariant_lifts_to_orbit`: under a symmetry group `G`, any impossibility
     certificate blocking `x₀ → x_t` automatically blocks `g • x₀ → g • x_t` across the entire orbit.
2. **Exact Linear-Operator Nullspace Quotient (`EQ2`):**
   - `linear_nullspace_exact_quotient`: for any linear map `W : E →ₗ[ℝ] F` (such as a low-rank
     attention-head `W_Q`, `W_K`, `W_V`), any perturbation `δ ∈ ker W` leaves `W (x + δ) = W x`
     identically unchanged.
3. **Quantitative Approximate Equivariance Guard (`EQ3`):**
   - `approx_equivariant_margin_preserves_argmax`: if relabeling `g` perturbs scores by at most
     `δ_sym` (`|score (g • x) (g • v) - score x v| ≤ δ_sym`) and the representative chart satisfies
     `2 * δ_sym < score x win - score x v`, then `g • win` remains the unique strict winner on `g • x`.
4. **Automated Leakage-Driven CEGAR / Moore Quotient Refinement (`EQ4`):**
   - `cegarRefineStep ops q x := (q x, ops.map (fun f => q (f x)))`.
   - `cegar_refine_strictly_splits_leakage`: every fiber-leakage witness (`q x₁ = q x₂` splitting
     under some `f ∈ ops`) is strictly separated in one CEGAR refinement step.
   - `cegar_stable_iff_congruence`: stability under one CEGAR step holds **if and only if** `q`
     is an exact congruence for all `f ∈ ops` (exact semiconjugacy).
   - `cegar_preserves_finer_congruence`: any finer congruence `r` refining `q` also refines
     `cegarRefineStep ops q`, guaranteeing CEGAR never over-splits a true bisimulation class.
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.EquivariantQuotientLiftingAndCEGARRefinement

open AtlasWhitebox.RDT.TopologicalProgramCompositionAlgebra
open AtlasWhitebox.RDT.TopologicalProgramSynthesisAndDualInvariants

/-! ## Section 1: Exact `G`-Equivariant Orbit Lifting (`EQ1`) -/

/-- **Equivariant Program Execution Commutation (`EQ1a`):**
    If every concrete primitive `opsX[i]` commutes with the `G`-action, then every finite program
    `execProgram opsX prog` commutes with the `G`-action. -/
theorem equivariant_execProgram_commutes {G X : Type*} [Monoid G] [MulAction G X]
    (opsX : List (TopoOp X))
    (heq : ∀ (i : Fin opsX.length) (g : G) (x : X), opsX.get i (g • x) = g • opsX.get i x)
    (prog : List (Fin opsX.length)) (g : G) (x₀ : X) :
    execProgram opsX prog (g • x₀) = g • execProgram opsX prog x₀ := by
  induction prog generalizing x₀ with
  | nil => rfl
  | cons idx rest ih =>
    unfold execProgram
    simp only [List.foldl_cons]
    rw [heq idx g x₀]
    exact ih (opsX.get idx x₀)

/-- **One Representative Program Certifies the Entire `G`-Orbit (`EQ1b`):**
    If readout `q` and primitives `opsX` are `G`-equivariant, then any program executing
    `x₀ ↦ q_t` automatically executes `g • x₀ ↦ g • q_t` for every `g : G`. -/
theorem equivariant_program_replay_on_orbit {G X Q : Type*} [Monoid G] [MulAction G X] [MulAction G Q]
    (q : X → Q) (opsX : List (TopoOp X))
    (hq : ∀ (g : G) (x : X), q (g • x) = g • q x)
    (heq : ∀ (i : Fin opsX.length) (g : G) (x : X), opsX.get i (g • x) = g • opsX.get i x)
    (prog : List (Fin opsX.length)) (g : G) (x₀ : X) :
    q (execProgram opsX prog (g • x₀)) = g • q (execProgram opsX prog x₀) := by
  rw [equivariant_execProgram_commutes opsX heq prog g x₀, hq]

/-- **One Impossibility Certificate Blocks the Entire `G`-Orbit (`EQ1c`):**
    Under a symmetry group `G` commuting with `opsX`, unreachability `¬ ProgramReachable ops x₀ x_t`
    automatically implies `¬ ProgramReachable ops (g • x₀) (g • x_t)` for every `g : G`. -/
theorem equivariant_dual_invariant_lifts_to_orbit {G X : Type*} [Group G] [MulAction G X]
    (ops : Set (TopoOp X))
    (heq : ∀ f ∈ ops, ∀ (g : G) (x : X), f (g • x) = g • f x)
    (g : G) (x₀ x_t : X)
    (hunreach : ¬ ProgramReachable ops x₀ x_t) :
    ¬ ProgramReachable ops (g • x₀) (g • x_t) := by
  intro hreach
  have hinv : ∀ f ∈ ops, Preserves (fun x : X => ProgramReachable ops x₀ (g⁻¹ • x)) f := by
    intro f hf x hx
    rw [← heq f hf g⁻¹ x]
    exact Relation.ReflTransGen.tail hx ⟨f, hf, rfl⟩
  have h0 : ProgramReachable ops x₀ (g⁻¹ • (g • x₀)) := by
    rw [inv_smul_smul]; exact Relation.ReflTransGen.refl
  have hbad := invariant_blocks_program_reachability ops
    (fun x : X => ProgramReachable ops x₀ (g⁻¹ • x)) hinv hreach h0
  rw [inv_smul_smul] at hbad
  exact hunreach hbad

/-! ## Section 2: Exact Linear-Operator Nullspace Quotient (`EQ2`) -/

/-- **Linear Nullspace Exact Quotient (`EQ2`):**
    Any perturbation `δ ∈ ker W` (`W δ = 0`) is an exact zero-defect quotient equivalence for the
    linear operator `W : E →ₗ[ℝ] F` (`W (x + δ) = W x`). -/
theorem linear_nullspace_exact_quotient {E F : Type*}
    [AddCommGroup E] [Module ℝ E] [AddCommGroup F] [Module ℝ F]
    (W : E →ₗ[ℝ] F) (x δ : E) (hker : W δ = 0) :
    W (x + δ) = W x := by
  rw [map_add, hker, add_zero]

/-! ## Section 3: Quantitative Approximate Equivariance Guard (`EQ3`) -/

/-- **Approximate Equivariance Margin Guard (`EQ3`):**
    If relabeling `g` acts bijectively on candidate outcomes `V` with symmetry-breaking score
    defect bounded by `δ_sym` (`|score (g • x) (g • v) - score x v| ≤ δ_sym`), and the
    representative state `x` maintains margin `2 * δ_sym < score x win - score x v` (`v ≠ win`),
    then `g • win` remains the unique strict winner on `g • x`. -/
theorem approx_equivariant_margin_preserves_argmax {G X V : Type*}
    [Monoid G] [MulAction G X] [MulAction G V]
    (score : X → V → ℝ) (g : G) (x : X) (win : V) (δ_sym : ℝ)
    (hbij : Function.Bijective (fun v : V => g • v))
    (hsym : ∀ v : V, |score (g • x) (g • v) - score x v| ≤ δ_sym)
    (hguard : ∀ v : V, v ≠ win → 2 * δ_sym < score x win - score x v) :
    ∀ w : V, w ≠ g • win → score (g • x) w < score (g • x) (g • win) := by
  intro w hw
  obtain ⟨v, rfl⟩ := hbij.2 w
  have hv : v ≠ win := fun h => hw (congrArg (fun u => g • u) h)
  have hg := hguard v hv
  have h1 := (abs_le.mp (hsym win)).1
  have h2 := (abs_le.mp (hsym v)).2
  linarith

/-! ## Section 4: Automated Leakage-Driven CEGAR / Moore Quotient Refinement (`EQ4`) -/

/-- One automatic Moore / CEGAR quotient refinement step adjoining the next-op images under `ops`. -/
def cegarRefineStep {X Q : Type*} (ops : List (X → X)) (q : X → Q) (x : X) : Q × List Q :=
  (q x, ops.map (fun f => q (f x)))

/-- **CEGAR Step Strictly Splits Every Fiber-Leakage Witness (`EQ4a`):**
    If `q x₁ = q x₂` yet some `f ∈ ops` splits their images (`q (f x₁) ≠ q (f x₂)`), then
    `cegarRefineStep ops q x₁ ≠ cegarRefineStep ops q x₂`. -/
theorem cegar_refine_strictly_splits_leakage {X Q : Type*}
    (ops : List (X → X)) (q : X → Q) (x₁ x₂ : X)
    (f : X → X) (hf : f ∈ ops) (hsplit : q (f x₁) ≠ q (f x₂)) :
    cegarRefineStep ops q x₁ ≠ cegarRefineStep ops q x₂ := by
  intro heq
  have hmap : ops.map (fun g => q (g x₁)) = ops.map (fun g => q (g x₂)) :=
    congrArg Prod.snd heq
  obtain ⟨i, rfl⟩ := List.mem_iff_get.mp hf
  have hget := congrArg (fun l => l[i.1]?) hmap
  simp only [List.getElem?_map, List.getElem?_eq_getElem i.2, Option.map_some, Option.some.injEq] at hget
  exact hsplit hget

/-- **CEGAR Fixed-Point Stabilization Equals Exact Semiconjugacy Congruence (`EQ4b`):**
    One CEGAR refinement step leaves all equivalence classes of `q` unchanged if and only if
    every `f ∈ ops` respects `q` (`q x₁ = q x₂ → q (f x₁) = q (f x₂)`). -/
theorem cegar_stable_iff_congruence {X Q : Type*}
    (ops : List (X → X)) (q : X → Q) :
    (∀ x₁ x₂ : X, q x₁ = q x₂ → cegarRefineStep ops q x₁ = cegarRefineStep ops q x₂) ↔
      (∀ f ∈ ops, ∀ x₁ x₂ : X, q x₁ = q x₂ → q (f x₁) = q (f x₂)) := by
  constructor
  · intro hstab f hf x₁ x₂ hq
    by_contra hne
    exact cegar_refine_strictly_splits_leakage ops q x₁ x₂ f hf hne (hstab x₁ x₂ hq)
  · intro hcong x₁ x₂ hq
    unfold cegarRefineStep
    refine Prod.ext hq ?_
    exact List.map_congr_left fun f hf => hcong f hf x₁ x₂ hq

/-- **CEGAR Minimality / Never Over-Splits Any True Congruence (`EQ4c`):**
    If `r : X → R` is any finer congruence refining `q` (`r x₁ = r x₂ → q x₁ = q x₂` and
    `∀ f ∈ ops, r x₁ = r x₂ → r (f x₁) = r (f x₂)`), then `r` also refines `cegarRefineStep ops q`. -/
theorem cegar_preserves_finer_congruence {X Q R : Type*}
    (ops : List (X → X)) (q : X → Q) (r : X → R)
    (href : ∀ x₁ x₂, r x₁ = r x₂ → q x₁ = q x₂)
    (hcong : ∀ f ∈ ops, ∀ x₁ x₂, r x₁ = r x₂ → r (f x₁) = r (f x₂)) :
    ∀ x₁ x₂, r x₁ = r x₂ → cegarRefineStep ops q x₁ = cegarRefineStep ops q x₂ := by
  intro x₁ x₂ hr
  unfold cegarRefineStep
  refine Prod.ext (href x₁ x₂ hr) ?_
  exact List.map_congr_left fun f hf => href (f x₁) (f x₂) (hcong f hf x₁ x₂ hr)

end AtlasWhitebox.RDT.EquivariantQuotientLiftingAndCEGARRefinement
