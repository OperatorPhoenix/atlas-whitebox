import Mathlib
import AtlasWhitebox.RDT.RuptureHysteresisScarsAndRecovery

/-!
# Compositional Topological Programming Algebra: Operations, Commutation & Controllability Walls

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) compositional algebra for **weight-fixed topological programming** over
chart, gate, and accessibility control states:

1. **Monoid of Weight-Fixed Topological Operations (`TP1`):**
   - `TopoOp S := S → S`, `TopoOp.id`, `TopoOp.seq f g := g ∘ f` (associative unital monoid).
   - `Preserves P f`: invariant preservation closed under `id` and `seq`.
   - `FixedWeightState W C` & `fixedWeightLift`: every finite program of topological control
     operations preserves underlying frozen weights `W` identically (`fixedWeight_program_preserves_weights`).
2. **Disjoint-Support Commutation vs. Coupled-Support Order Obstruction (`TP2`):**
   - `maskedOp M u`: topological intervention modifying only coordinates in mask `M : Finset ι`.
   - `disjoint_mask_ops_commute`: interventions on disjoint masks (`Disjoint M₁ M₂`) commute
     identically (`seq f₁ f₂ = seq f₂ f₁`), certifying safe parallelization and order-independence.
   - `coupled_support_ops_fail_commutation_witness`: writing a coordinate read by another gate
     strictly breaks commutation (`seq f₁ f₂ s₀ ≠ seq f₂ f₁ s₀`).
3. **Exact Reachability & Weight-Fixed Controllability Walls (`TP3`):**
   - `ProgramReachable ops s₀ s`: reflexive-transitive reachability via finite programs built from
     primitive operation set `ops`.
   - `invariant_blocks_program_reachability`: any predicate preserved by every primitive in `ops`
     is an impassable controllability barrier for ALL finite programs over `ops`.
   - `calcified_mode_unreachable_escape` & `positive_cost_ops_cannot_escape_debt`: concrete
     impossibility corollaries locking `RuptureMode.calcified` and debt traps into the reachability
     algebra.
   - `routing_vs_surgery_controllability_separation`: proves a target unreachable under fixed-complex
     routing primitives becomes 1-step reachable once a topological bridge primitive is adjoined.
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.TopologicalProgramCompositionAlgebra

open AtlasWhitebox.RDT.RuptureHysteresisScarsAndRecovery

/-! ## Section 1: Monoid of Weight-Fixed Topological Operations (`TP1`) -/

/-- A topological programming step transforming control/chart/gate state `S`. -/
abbrev TopoOp (S : Type*) := S → S

/-- Identity (no-op) topological operation. -/
def TopoOp.id (S : Type*) : TopoOp S := fun s => s

/-- Sequential composition (`f` followed by `g`). -/
def TopoOp.seq {S : Type*} (f g : TopoOp S) : TopoOp S := fun s => g (f s)

/-- Sequential composition is associative. -/
theorem topoOp_seq_assoc {S : Type*} (f g h : TopoOp S) :
    TopoOp.seq (TopoOp.seq f g) h = TopoOp.seq f (TopoOp.seq g h) := rfl

/-- Left and right identity laws for topological operation composition. -/
theorem topoOp_seq_id {S : Type*} (f : TopoOp S) :
    TopoOp.seq (TopoOp.id S) f = f ∧ TopoOp.seq f (TopoOp.id S) = f := ⟨rfl, rfl⟩

/-- Operation `f` preserves state invariant `P`. -/
def Preserves {S : Type*} (P : S → Prop) (f : TopoOp S) : Prop :=
  ∀ s, P s → P (f s)

/-- Invariant preservation is closed under identity and sequential composition. -/
theorem preserves_id_and_seq {S : Type*} (P : S → Prop) {f g : TopoOp S}
    (hf : Preserves P f) (hg : Preserves P g) :
    Preserves P (TopoOp.id S) ∧ Preserves P (TopoOp.seq f g) :=
  ⟨fun _ h => h, fun s hs => hg (f s) (hf s hs)⟩

/-- Composite system state separating frozen underlying weights `W` from topological control `C`. -/
structure FixedWeightState (W C : Type*) where
  weights : W
  ctrl : C

/-- Lift a pure topological control operation `C → C` to `FixedWeightState W C` without weight edits. -/
def fixedWeightLift {W C : Type*} (op : TopoOp C) : TopoOp (FixedWeightState W C) :=
  fun s => { weights := s.weights, ctrl := op s.ctrl }

/-- Any finite sequence of lifted topological control operations leaves `weights` identically frozen. -/
theorem fixedWeight_program_preserves_weights {W C : Type*}
    (prog : List (TopoOp C)) (s : FixedWeightState W C) :
    (prog.foldl (fun cur op => fixedWeightLift op cur) s).weights = s.weights := by
  induction prog generalizing s with
  | nil => rfl
  | cons op rest ih =>
    simpa [fixedWeightLift] using ih (fixedWeightLift op s)

/-! ## Section 2: Disjoint-Support Commutation vs. Coupled Order Obstruction (`TP2`) -/

/-- Exact commutation predicate for two topological operations. -/
def Commutes {S : Type*} (f g : TopoOp S) : Prop :=
  TopoOp.seq f g = TopoOp.seq g f

/-- Masked topological intervention updating only coordinates in `M : Finset ι`. -/
def maskedOp {ι V : Type*} [DecidableEq ι] (M : Finset ι) (u : ι → V → V) :
    TopoOp (ι → V) :=
  fun s i => if i ∈ M then u i (s i) else s i

/-- **Disjoint-Support Topological Interventions Commute (`TP2a`):**
    If masks `M₁, M₂ : Finset ι` are disjoint, then `maskedOp M₁ u₁` and `maskedOp M₂ u₂`
    commute identically on every state `s : ι → V` (order-independent / parallelizable). -/
theorem disjoint_mask_ops_commute {ι V : Type*} [DecidableEq ι]
    (M₁ M₂ : Finset ι) (hdisj : Disjoint M₁ M₂) (u₁ u₂ : ι → V → V) :
    Commutes (maskedOp M₁ u₁) (maskedOp M₂ u₂) := by
  funext s i
  unfold TopoOp.seq maskedOp
  by_cases h1 : i ∈ M₁
  · have h2 : i ∉ M₂ := Finset.disjoint_left.mp hdisj h1
    simp [h1, h2]
  · by_cases h2 : i ∈ M₂
    · simp [h1, h2]
    · simp [h1, h2]

/-- **Coupled-Support Operations Break Commutation (`TP2b`):**
    When `f₁` modifies a bit that `f₂` reads, `f₁` and `f₂` fail to commute (`¬ Commutes f₁ f₂`). -/
theorem coupled_support_ops_fail_commutation_witness :
    let f₁ : TopoOp (Bool × Bool) := fun s => (true, s.2)
    let f₂ : TopoOp (Bool × Bool) := fun s => (s.1, s.1)
    ¬ Commutes f₁ f₂ := by
  intro f₁ f₂ hcomm
  have heq := congrFun hcomm (false, false)
  simp [TopoOp.seq, f₁, f₂] at heq

/-! ## Section 3: Exact Program Reachability & Controllability Walls (`TP3`) -/

/-- Exact finite-program reachability from `s₀` to `s` using primitive operations `ops`. -/
def ProgramReachable {S : Type*} (ops : Set (TopoOp S)) (s₀ s : S) : Prop :=
  Relation.ReflTransGen (fun x y => ∃ f ∈ ops, f x = y) s₀ s

/-- **Invariant-Barrier Controllability Wall (`TP3a`):**
    If every primitive `f ∈ ops` preserves `P`, then EVERY state reachable by any finite program
    over `ops` starting from `P s₀` still satisfies `P`; consequently, no target with `¬ P s_target`
    is reachable by any finite program over `ops`. -/
theorem invariant_blocks_program_reachability {S : Type*}
    (ops : Set (TopoOp S)) (P : S → Prop)
    (hinv : ∀ f ∈ ops, Preserves P f) {s₀ s : S}
    (hreach : ProgramReachable ops s₀ s) :
    P s₀ → P s := by
  intro h0
  induction hreach with
  | refl => exact h0
  | tail _ hstep ih =>
    rcases hstep with ⟨f, hf, rfl⟩
    exact hinv f hf _ ih

/-- **Calcified Absorbing Barrier Under Any Finite Control Program (`TP3b`):**
    No finite sequence of `stepRuptureMode` control steps can drive a `.calcified` state to any
    non-calcified mode (connecting `RuptureMode` absorption directly to `ProgramReachable`). -/
theorem calcified_mode_unreachable_escape (θ_ent θ_ex θ_cri θ_rup θ_rep : ℝ) (t_calc : ℕ)
    (m_target : RuptureMode) (hne : m_target ≠ .calcified) :
    let ops : Set (TopoOp RuptureMode) :=
      { f | ∃ S rep tR, f = fun m => stepRuptureMode θ_ent θ_ex θ_cri θ_rup θ_rep t_calc m S rep tR }
    ¬ ProgramReachable ops .calcified m_target := by
  intro ops hreach
  have hinv : ∀ f ∈ ops, Preserves (fun m => m = RuptureMode.calcified) f := by
    rintro f ⟨S, rep, tR, rfl⟩ m hm
    subst hm
    rfl
  exact hne (invariant_blocks_program_reachability ops (fun m => m = RuptureMode.calcified) hinv hreach rfl)

/-- **Non-Increasing Budget Primitives Cannot Escape Debt (`TP3c`):**
    If every primitive operation in `ops` is non-budget-generating (`∀ s, f s ≤ s`), then no finite
    program over `ops` can move a debt state `b₀ < 0` to any non-negative budget `0 ≤ b₁`. -/
theorem positive_cost_ops_cannot_escape_debt (ops : Set (TopoOp ℝ))
    (hnoninc : ∀ f ∈ ops, ∀ b, f b ≤ b) {b₀ b₁ : ℝ} (hdebt : b₀ < 0) (hrec : 0 ≤ b₁) :
    ¬ ProgramReachable ops b₀ b₁ := by
  intro hreach
  have hinv : ∀ f ∈ ops, Preserves (fun b => b < 0) f :=
    fun f hf b hb => lt_of_le_of_lt (hnoninc f hf b) hb
  have hlt : b₁ < 0 := invariant_blocks_program_reachability ops (fun b => b < 0) hinv hreach hdebt
  linarith

/-- **Routing vs. Topological Surgery Controllability Separation (`TP3d`):**
    On two basins `Fin 2`, fixed-basin routing primitives `{id}` cannot reach basin `1` from
    basin `0` (`¬ ProgramReachable`), while adjoining a single bridge primitive (`0 ↦ 1`) makes
    basin `1` reachable in one step. -/
theorem routing_vs_surgery_controllability_separation :
    let ops_route : Set (TopoOp (Fin 2)) := {TopoOp.id (Fin 2)}
    let op_bridge : TopoOp (Fin 2) := fun _ => 1
    ¬ ProgramReachable ops_route 0 1 ∧
    ProgramReachable (insert op_bridge ops_route) 0 1 := by
  intro ops_route op_bridge
  constructor
  · intro hreach
    have hinv : ∀ f ∈ ops_route, Preserves (fun x : Fin 2 => x = 0) f := by
      intro f hf x hx
      rw [Set.mem_singleton_iff] at hf
      subst hf
      exact hx
    have h0 : (1 : Fin 2) = 0 :=
      invariant_blocks_program_reachability ops_route (fun x : Fin 2 => x = 0) hinv hreach rfl
    exact absurd h0 (by decide)
  · exact Relation.ReflTransGen.single ⟨op_bridge, Set.mem_insert _ _, rfl⟩

end AtlasWhitebox.RDT.TopologicalProgramCompositionAlgebra
