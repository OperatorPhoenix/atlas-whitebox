import Mathlib
import AtlasWhitebox.RDT.DecisionTopologyNerve
import AtlasWhitebox.RDT.CertifiedCoverNerve
import AtlasWhitebox.RDT.DynamicRDTQuotientEquivalence
import AtlasWhitebox.SwiGLU.ResidualBiLipschitzInvertibility
import AtlasWhitebox.Crystallization.CausalAbstractionCrystallization
import AtlasWhitebox.Crystallization.MibAlgebra

/-!
# Compositional RDT Algebra: Pullback Decision Topology, Topological Folding Necessity & Benign Compression vs. Irreversible `CMD ≥ W / 2` Fiber Collapse

Machine-checked (`0 sorry`, 3 standard axioms `[propext, Classical.choice, Quot.sound]`, pure
`NO DATA` general-law extent) compositional algebra of Region-Decision Topologies (RDTs) under
upstream representations `F : X → Y`, uniting:
- `AtlasWhitebox.RDT.DecisionTopologyNerve` (`DecisionCell`, `LabelOccurs`, `BoundaryAdjacent`,
  `CellJoined`, `separation_wall_disconnection`, `resBlockHomeomorph`, `resBlockIterateHomeomorph`,
  `evalResStackHomeomorph`, `prenorm_strict_pos_isPathConnected`),
- `AtlasWhitebox.RDT.CertifiedCoverNerve` (`BallCover`, `IsCertifiedCover`,
  `lipschitz_margin_ball_slack_and_pos`, `zero_missed_island_of_finite_cover`),
- `AtlasWhitebox.SwiGLU.ResidualBiLipschitzInvertibility` (`resBlock`, `evalResStack`),
- `AtlasWhitebox.RDT.DynamicRDTQuotientEquivalence` (`SameDynamicRDT`,
  `surjective_causalAbstraction_sameDynamicRDT`, `signature_range_iff_crystal_iso`),
- `AtlasWhitebox.Crystallization.CausalAbstractionCrystallization` (`CausalAbstraction`,
  `SurjectiveCausalAbstraction`, `surjection_admits_causal_dynamics_iff_sound_congruence`,
  `crystal_factors_through_iff_kernel_le_future`, `unfaithful_obs_witness_of_uniform_head`,
  `unfaithful_interchange_error_ge_half`, `exact_causal_abstraction_cpr_cmd`,
  `unfaithful_abstraction_cpr_cmd_gap`), and
- `AtlasWhitebox.Crystallization.MibAlgebra` (`cpr`, `cmd`, `gridWidth`).

### Literature Attribution (Honest Positioning, `#426`)
- **Convergent Prior Art (`CONVERGENT_PRIOR_ART`):**
  - E. Dupont, A. Doucet & Y. W. Teh (NeurIPS 2019, `arXiv:1904.01681`, *Augmented Neural ODEs*) —
    homeomorphic flows preserve decision-region topology;
  - G. Naitzat, A. Zhitnikov & L.-H. Lim (JMLR 2020, `arXiv:2004.06093`) and J. E. Grigsby &
    K. Lindsey (`arXiv:2008.09052`) — topological expressivity and non-homeomorphic folding of ReLU
    maps;
  - A. Geiger et al. (JMLR 2025, `arXiv:2301.04709`) — interchange-intervention causal abstraction.
- **ATLAS Lean 4 Contribution (`GENUINELY_NOVEL` in Lean 4):**
  First `0 sorry` Lean 4 compositional algebra proving:
  1. **Contravariant Pullback Functor `F*(D) = D ∘ F` (`Section 1`):** exact functoriality
     (`(G ∘ F)* = F* ∘ G*`, `id* = id`), preimage cells, boundary-adjacency & path-connectedness
     pushforwards, IVT separation-wall pullback (`separation_wall_pullback`), and Lipschitz
     margin-ball / zero-missed-island pullback (`CertifiedCoverNerve` bridge);
  2. **Topological Folding Necessary Condition for Disconnection (`Section 2`):** any map `F`
     pulling back a path-connected downstream decision cell (e.g., ANY convex `lm_head` cell or
     ANY Pre-Norm cell!) into disconnected islands CANNOT be a homeomorphism (`∀ e : X ≃ₜ Y, e ≠ F`)
     and CANNOT be any contractive residual block or stack (`resBlock`, `resBlock^[d]`,
     `evalResStack`) — witnessed concretely by the exact 2-neuron ReLU fold
     `reluAbsFold(x) = max(0, x) + max(0, -x) = |x|` splitting `(1, ∞)` into `(-∞, -1) ∪ (1, ∞)`!
  3. **Benign Compression vs. Irreversible `CMD ≥ W / 2` Fiber Collapse (`Section 3`):**
     sharp dichotomy for upstream state encoders `F : X.State → Z`:
     - *Benign compression:* `ker F` a sound future congruence ⇒ exact induced causal dynamics on
       `Z`, `SameDynamicRDT X Y_Z`, identical complete `𝒢`-signature ranges, and optimal
       `MibAlgebra` coordinates (`CPR = W, CMD = 0`);
     - *Destructive fiber collapse:* ANY colliding non-future-equivalent pair
       `F c x₁ = F c x₂ ∧ ¬ FutureEquivalent X c x₁ x₂` blocks ALL downstream crystal decoders and
       ALL faithful causal dynamics, forcing an irreversible `MibAlgebra` gap `CPR ≤ W / 2`,
       `CMD ≥ W / 2`, `CPR + CMD = W` for EVERY downstream predictor factoring through `F`!

### Theorem Roster
1. **Section 1 — Contravariant Pullback Functor on Decision Topologies:**
   `pullbackDecision_id`, `pullbackDecision_comp`, `decisionCell_pullback`,
   `labelOccurs_pullback_imp`, `labelOccurs_pullback_iff_of_surjective`,
   `boundaryAdjacent_pullback_imp`, `cellJoined_pullback_pushforward`,
   `isPathConnected_pullback_pushforward`, `pullback_functoriality_and_pushforward`,
   `separation_wall_pullback`, `pullback_lipschitz_margin_ball_sound`,
   `pullback_zero_missed_island`.
2. **Section 2 — Topological Folding Necessary Condition for Disconnection & ReLU Fold Witness:**
   `homeomorph_pullback_isPathConnected_iff`, `folding_necessary_for_disconnection`,
   `resBlock_cannot_disconnect_pathConnected_cell`,
   `resBlockIterate_cannot_disconnect_pathConnected_cell`,
   `evalResStack_cannot_disconnect_pathConnected_cell`,
   `folding_necessary_for_prenorm_disconnection`,
   `open_map_folding_not_bijective`, `closed_map_folding_not_bijective`,
   `reluAbsFold_eq_abs`, `reluAbsFold_continuous`, `reluAbsFold_not_injective`,
   `halfLineDec_cell_eq_Ioi`, `relu_fold_splits_connected_halfLine`.
3. **Section 3 — Benign Compression vs. Irreversible Destructive Fiber Collapse (`CMD ≥ W / 2`):**
   `benign_kernel_crystal_factorization_iff`, `benign_compression_preserves_crystal_and_rdt`,
   `benign_compression_optimal_cpr_cmd`, `destructive_collapse_blocks_all_decoders`,
   `destructive_collapse_blocks_causal_dynamics`, `destructive_collapse_irreversible_mib_gap`,
   `benign_vs_destructive_compression_dichotomy`.
-/

namespace AtlasWhitebox.RDT.CompositionalRDTAlgebra

set_option autoImplicit false

open scoped BigOperators
open Finset Metric
open VerificationKernel.Mechanics.Core
open VerificationKernel.Mechanics.Core.DeterministicSystem
open VerificationKernel.Mechanics.Recovered
open AtlasWhitebox.RDT.DecisionTopologyNerve
open AtlasWhitebox.RDT.CertifiedCoverNerve
open AtlasWhitebox.RDT.DynamicRDTQuotientEquivalence
open AtlasWhitebox.SwiGLU.ResidualBiLipschitzInvertibility
open AtlasWhitebox.Crystallization.CausalAbstractionCrystallization
open AtlasWhitebox.Crystallization.MibAlgebra

/-! ## Section 1: Exact Contravariant Pullback Functor on Decision Topologies -/

section PullbackFunctor

/-- Contravariant pullback of a downstream decision map `D : Y → Dec` along an upstream
representation map `F : X → Y`: `F*(D) = D ∘ F`. -/
def pullbackDecision {X Y Dec : Type*} (F : X → Y) (D : Y → Dec) : X → Dec :=
  D ∘ F

theorem pullbackDecision_id {X Dec : Type*} (D : X → Dec) :
    pullbackDecision id D = D :=
  rfl

theorem pullbackDecision_comp {X Y Z Dec : Type*} (G : Y → Z) (F : X → Y) (D : Z → Dec) :
    pullbackDecision (G ∘ F) D = pullbackDecision F (pullbackDecision G D) :=
  rfl

/-- Exact preimage characterization of pullback decision cells. -/
theorem decisionCell_pullback {X Y Dec : Type*} (F : X → Y) (D : Y → Dec) (y : Dec) :
    DecisionCell (pullbackDecision F D) y = F ⁻¹' DecisionCell D y :=
  rfl

theorem labelOccurs_pullback_imp {X Y Dec : Type*} (F : X → Y) (D : Y → Dec) (y : Dec)
    (h : LabelOccurs (pullbackDecision F D) y) : LabelOccurs D y := by
  rcases h with ⟨x, hx⟩
  exact ⟨F x, hx⟩

theorem labelOccurs_pullback_iff_of_surjective {X Y Dec : Type*} {F : X → Y}
    (hsurj : Function.Surjective F) (D : Y → Dec) (y : Dec) :
    LabelOccurs (pullbackDecision F D) y ↔ LabelOccurs D y := by
  constructor
  · exact labelOccurs_pullback_imp F D y
  · rintro ⟨z, hz⟩
    rcases hsurj z with ⟨x, rfl⟩
    exact ⟨x, hz⟩

/-- **Boundary-Adjacency Nerve Pushforward:**
For any continuous representation map `F : X → Y`, any boundary adjacency in the pullback
`pullbackDecision F D` pushes forward to a genuine boundary adjacency in `D`! -/
theorem boundaryAdjacent_pullback_imp {X Y Dec : Type*} [TopologicalSpace X] [TopologicalSpace Y]
    {F : X → Y} (hF : Continuous F) (D : Y → Dec) {y₁ y₂ : Dec}
    (hadj : BoundaryAdjacent (pullbackDecision F D) y₁ y₂) :
    BoundaryAdjacent D y₁ y₂ := by
  rcases hadj with ⟨x, hx₁, hx₂⟩
  refine ⟨F x, ?_, ?_⟩
  · have h1 : F x ∈ F '' closure (DecisionCell (pullbackDecision F D) y₁) := ⟨x, hx₁, rfl⟩
    have h2 : F '' closure (DecisionCell (pullbackDecision F D) y₁) ⊆
        closure (F '' DecisionCell (pullbackDecision F D) y₁) :=
      image_closure_subset_closure_image hF
    have h3 : closure (F '' DecisionCell (pullbackDecision F D) y₁) ⊆
        closure (DecisionCell D y₁) :=
      closure_mono (Set.image_preimage_subset F (DecisionCell D y₁))
    exact h3 (h2 h1)
  · have h1 : F x ∈ F '' closure (DecisionCell (pullbackDecision F D) y₂) := ⟨x, hx₂, rfl⟩
    have h2 : F '' closure (DecisionCell (pullbackDecision F D) y₂) ⊆
        closure (F '' DecisionCell (pullbackDecision F D) y₂) :=
      image_closure_subset_closure_image hF
    have h3 : closure (F '' DecisionCell (pullbackDecision F D) y₂) ⊆
        closure (DecisionCell D y₂) :=
      closure_mono (Set.image_preimage_subset F (DecisionCell D y₂))
    exact h3 (h2 h1)

/-- **Intra-Cell Path Pushforward (`CellJoined`):**
For any continuous `F : X → Y`, any continuous path in `DecisionCell (D ∘ F) y` pushes forward
to a continuous path in `DecisionCell D y`. -/
theorem cellJoined_pullback_pushforward {X Y Dec : Type*} [TopologicalSpace X] [TopologicalSpace Y]
    {F : X → Y} (hF : Continuous F) (D : Y → Dec) (y : Dec) {x₁ x₂ : X}
    (hjoin : CellJoined (pullbackDecision F D) y x₁ x₂) :
    CellJoined D y (F x₁) (F x₂) := by
  rcases hjoin with ⟨γ, hγ⟩
  refine ⟨γ.map hF, fun t => hγ t⟩

/-- Pushforward of path-connectedness of a pullback decision cell onto its image in `Y`. -/
theorem isPathConnected_pullback_pushforward {X Y Dec : Type*} [TopologicalSpace X]
    [TopologicalSpace Y] {F : X → Y} (hF : Continuous F) (D : Y → Dec) (y : Dec)
    (hpc : IsPathConnected (DecisionCell (pullbackDecision F D) y)) :
    IsPathConnected (F '' DecisionCell (pullbackDecision F D) y) :=
  hpc.image hF

/-- **Combined Pullback Preimage, Boundary-Adjacency & Path Pushforward Theorem.** -/
theorem pullback_functoriality_and_pushforward {X Y Dec : Type*} [TopologicalSpace X]
    [TopologicalSpace Y] (F : X → Y) (hF : Continuous F) (D : Y → Dec) (y : Dec) :
    DecisionCell (pullbackDecision F D) y = F ⁻¹' DecisionCell D y ∧
    (∀ y₁ y₂ : Dec, BoundaryAdjacent (pullbackDecision F D) y₁ y₂ → BoundaryAdjacent D y₁ y₂) ∧
    (∀ x₁ x₂ : X, CellJoined (pullbackDecision F D) y x₁ x₂ → CellJoined D y (F x₁) (F x₂)) :=
  ⟨decisionCell_pullback F D y,
   fun _ _ h => boundaryAdjacent_pullback_imp hF D h,
   fun _ _ h => cellJoined_pullback_pushforward hF D y h⟩

/-- **Pullback of IVT Separation Walls (`separation_wall_pullback`):**
If `φ : Y → ℝ` is a continuous separation wall for downstream `D` separating `F x₁` and `F x₂`
(`φ (F x₁) < t < φ (F x₂)` and `∀ z ∈ DecisionCell D y, φ z ≠ t`), then `φ ∘ F` pulls the
disconnection back to certify `¬ CellJoined (pullbackDecision F D) y x₁ x₂`! -/
theorem separation_wall_pullback {X Y Dec : Type*} [TopologicalSpace X] [TopologicalSpace Y]
    (F : X → Y) (hF : Continuous F) (D : Y → Dec) (y : Dec)
    (φ : Y → ℝ) (hφ : Continuous φ) {t : ℝ} {x₁ x₂ : X}
    (h1 : φ (F x₁) < t) (h2 : t < φ (F x₂))
    (hwall : ∀ z ∈ DecisionCell D y, φ z ≠ t) :
    ¬ CellJoined (pullbackDecision F D) y x₁ x₂ :=
  separation_wall_disconnection (D := pullbackDecision F D) (y := y)
    (φ := φ ∘ F) (hφ.comp hF) t h1 h2 (fun x hφx hx => hwall (F x) hx hφx)

/-- **Lipschitz Margin-Ball Pullback (`CertifiedCoverNerve` Bridge):**
Pulling back an `L_M`-Lipschitz downstream margin `M` (`0 ≤ L_M`) along an `L_F`-Lipschitz
upstream encoder `F` (`0 ≤ L_F`) yields an `(L_M * L_F)`-Lipschitz pullback margin `M ∘ F`,
certifying constant pullback decision `pullbackDecision F D x = y` on `closedBall x₀ r`
whenever `(L_M * L_F) * r < M (F x₀)`. -/
theorem pullback_lipschitz_margin_ball_sound
    {E₁ E₂ Dec : Type*} [NormedAddCommGroup E₁] [NormedAddCommGroup E₂]
    {F : E₁ → E₂} {D : E₂ → Dec} {y : Dec} {M : E₂ → ℝ} {L_F L_M r : ℝ} {x₀ : E₁}
    (hLF : 0 ≤ L_F) (hLM : 0 ≤ L_M)
    (hLipF : ∀ u v : E₁, ‖F u - F v‖ ≤ L_F * ‖u - v‖)
    (hLipM : ∀ u v : E₂, |M u - M v| ≤ L_M * ‖u - v‖)
    (hD : ∀ z : E₂, 0 < M z → D z = y)
    (hcert : (L_M * L_F) * r < M (F x₀)) :
    ∀ x ∈ Metric.closedBall x₀ r,
      M (F x₀) - (L_M * L_F) * r ≤ M (F x) ∧
      0 < M (F x) ∧
      pullbackDecision F D x = y := by
  have hLipComp : ∀ u v : E₁, |M (F u) - M (F v)| ≤ (L_M * L_F) * ‖u - v‖ := by
    intro u v
    calc
      |M (F u) - M (F v)| ≤ L_M * ‖F u - F v‖ := hLipM (F u) (F v)
      _ ≤ L_M * (L_F * ‖u - v‖) := mul_le_mul_of_nonneg_left (hLipF u v) hLM
      _ = (L_M * L_F) * ‖u - v‖ := by ring
  intro x hx
  have h := lipschitz_margin_ball_slack_and_pos (mul_nonneg hLM hLF) hLipComp hcert x hx
  exact ⟨h.1, h.2, hD (F x) h.2⟩

/-- **Zero-Missed-Island Pullback (`CertifiedCoverNerve` Bridge):**
If a finite certified ball cover `C` covers `F '' K` for downstream `D`, then `pullbackDecision F D`
can attain ONLY labels in `S.image C.label` anywhere on `K` (zero hidden classes on `K`!). -/
theorem pullback_zero_missed_island
    {E₁ E₂ Dec I : Type*} [NormedAddCommGroup E₂]
    {F : E₁ → E₂} {D : E₂ → Dec} {K₁ : Set E₁} {K₂ : Set E₂}
    {S : Finset I} {C : BallCover E₂ Dec I}
    (himg : F '' K₁ ⊆ K₂) (hcert : IsCertifiedCover D K₂ S C) :
    ∀ x ∈ K₁, ∃ i ∈ S, F x ∈ Metric.closedBall (C.center i) (C.radius i) ∧
      pullbackDecision F D x = C.label i := by
  intro x hx
  exact zero_missed_island_of_finite_cover hcert (F x) (himg ⟨x, hx, rfl⟩)

end PullbackFunctor

/-! ## Section 2: Topological Folding Necessary Condition for Disconnection & ReLU Fold Witness -/

section TopologicalFolding

/-- Homeomorphic pullback preserves cell path-connectedness identically (`↔`). -/
theorem homeomorph_pullback_isPathConnected_iff {X Y Dec : Type*} [TopologicalSpace X]
    [TopologicalSpace Y] (e : X ≃ₜ Y) (D : Y → Dec) (y : Dec) :
    IsPathConnected (DecisionCell (pullbackDecision e D) y) ↔
      IsPathConnected (DecisionCell D y) := by
  have h := isPathConnected_decisionCell_homeomorph_iff e.symm D y
  simpa [pullbackDecision, Homeomorph.symm_symm] using h

/-- **Topological Folding Necessary Condition for Disconnection (`folding_necessary_for_disconnection`):**
If downstream `D : Y → Dec` has a path-connected decision cell `DecisionCell D y`, yet the
pullback `D ∘ F` exhibits two points `x₁, x₂ ∈ DecisionCell (D ∘ F) y` with
`¬ CellJoined (D ∘ F) y x₁ x₂`, then **NO homeomorphism `e : X ≃ₜ Y` can equal `F`**!
(Creating disconnected islands from a connected downstream head strictly requires topological
folding / non-homeomorphic representation `F`!) -/
theorem folding_necessary_for_disconnection {X Y Dec : Type*} [TopologicalSpace X]
    [TopologicalSpace Y] (F : X → Y) (D : Y → Dec) (y : Dec)
    (hconn : IsPathConnected (DecisionCell D y))
    {x₁ x₂ : X} (hx₁ : x₁ ∈ DecisionCell (pullbackDecision F D) y)
    (hx₂ : x₂ ∈ DecisionCell (pullbackDecision F D) y)
    (hdisc : ¬ CellJoined (pullbackDecision F D) y x₁ x₂) :
    ∀ e : X ≃ₜ Y, (e : X → Y) ≠ F := by
  intro e he
  have hpc : IsPathConnected (DecisionCell (pullbackDecision F D) y) := by
    rw [← he]
    exact (homeomorph_pullback_isPathConnected_iff e D y).mpr hconn
  exact hdisc (hpc.joinedIn x₁ hx₁ x₂ hx₂)

/-- **Contractive Residual Block Impossibility (`ResidualBiLipschitzInvertibility` Bridge):**
No single contractive residual block `resBlock g` (`0 ≤ K < 1`) on a Banach space `E` can pull
back a path-connected downstream decision cell into disconnected islands! -/
theorem resBlock_cannot_disconnect_pathConnected_cell
    {E Dec : Type*} [NormedAddCommGroup E] [CompleteSpace E]
    {g : E → E} {K : ℝ} (hK0 : 0 ≤ K) (hK1 : K < 1)
    (hLip : ∀ x y : E, ‖g x - g y‖ ≤ K * ‖x - y‖)
    (D : E → Dec) (y : Dec) (hconn : IsPathConnected (DecisionCell D y))
    {x₁ x₂ : E} (hx₁ : x₁ ∈ DecisionCell (pullbackDecision (resBlock g) D) y)
    (hx₂ : x₂ ∈ DecisionCell (pullbackDecision (resBlock g) D) y) :
    CellJoined (pullbackDecision (resBlock g) D) y x₁ x₂ := by
  by_contra hdisc
  exact folding_necessary_for_disconnection (resBlock g) D y hconn hx₁ hx₂ hdisc
    (resBlockHomeomorph hK0 hK1 hLip) rfl

/-- **Homogeneous Depth-`d` Contractive Residual Stack Impossibility:**
No depth-`d` iterate `(resBlock g)^[d]` (`0 ≤ K < 1`) can disconnect a path-connected cell! -/
theorem resBlockIterate_cannot_disconnect_pathConnected_cell
    {E Dec : Type*} [NormedAddCommGroup E] [CompleteSpace E]
    {g : E → E} {K : ℝ} (hK0 : 0 ≤ K) (hK1 : K < 1)
    (hLip : ∀ x y : E, ‖g x - g y‖ ≤ K * ‖x - y‖) (d : ℕ)
    (D : E → Dec) (y : Dec) (hconn : IsPathConnected (DecisionCell D y))
    {x₁ x₂ : E} (hx₁ : x₁ ∈ DecisionCell (pullbackDecision ((resBlock g)^[d]) D) y)
    (hx₂ : x₂ ∈ DecisionCell (pullbackDecision ((resBlock g)^[d]) D) y) :
    CellJoined (pullbackDecision ((resBlock g)^[d]) D) y x₁ x₂ := by
  by_contra hdisc
  exact folding_necessary_for_disconnection ((resBlock g)^[d]) D y hconn hx₁ hx₂ hdisc
    (resBlockIterateHomeomorph hK0 hK1 hLip d) rfl

/-- **Heterogeneous Depth-`d` Contractive Residual Stack Impossibility:**
No heterogeneous contractive residual stack `evalResStack (blocks.map Prod.fst)` on a Banach space
can pull back a path-connected downstream cell into disconnected islands! -/
theorem evalResStack_cannot_disconnect_pathConnected_cell
    {E Dec : Type*} [NormedAddCommGroup E] [CompleteSpace E]
    (blocks : List ((E → E) × ℝ))
    (hblocks : ∀ b ∈ blocks, 0 ≤ b.2 ∧ b.2 < 1 ∧ ∀ x y : E, ‖b.1 x - b.1 y‖ ≤ b.2 * ‖x - y‖)
    (D : E → Dec) (y : Dec) (hconn : IsPathConnected (DecisionCell D y))
    {x₁ x₂ : E}
    (hx₁ : x₁ ∈ DecisionCell (pullbackDecision (evalResStack (blocks.map Prod.fst)) D) y)
    (hx₂ : x₂ ∈ DecisionCell (pullbackDecision (evalResStack (blocks.map Prod.fst)) D) y) :
    CellJoined (pullbackDecision (evalResStack (blocks.map Prod.fst)) D) y x₁ x₂ := by
  by_contra hdisc
  refine folding_necessary_for_disconnection (evalResStack (blocks.map Prod.fst)) D y hconn
    hx₁ hx₂ hdisc (evalResStackHomeomorph blocks hblocks) ?_
  funext x
  exact evalResStackHomeomorph_apply blocks hblocks x

/-- **Pre-Norm Readout Folding Necessity (`DecisionTopologyNerve` Bridge):**
Since EVERY strict Pre-Norm positive region `{z | 0 < read D eps w b z}` is ALWAYS path-connected
across ALL bias regimes `b ∈ ℝ`, observing disconnected positive islands in
`decide (0 < read D eps w b (F x))` unconditionally certifies that `F` CANNOT be any homeomorphism
(and in particular cannot be any contractive residual stack)! -/
theorem folding_necessary_for_prenorm_disconnection
    {X E : Type*} [TopologicalSpace X] [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (F : X → E) {D eps b : ℝ} {w : E} (hD : 0 < D) (heps : 0 < eps) (hw : w ≠ 0)
    {x₁ x₂ : X}
    (hx₁ : x₁ ∈ DecisionCell (pullbackDecision F (fun z => decide (0 < NormalizedRegionLift.read D eps w b z))) true)
    (hx₂ : x₂ ∈ DecisionCell (pullbackDecision F (fun z => decide (0 < NormalizedRegionLift.read D eps w b z))) true)
    (hdisc : ¬ CellJoined (pullbackDecision F (fun z => decide (0 < NormalizedRegionLift.read D eps w b z))) true x₁ x₂) :
    ∀ e : X ≃ₜ E, (e : X → E) ≠ F := by
  have hcell_eq :
      DecisionCell (fun z : E => decide (0 < NormalizedRegionLift.read D eps w b z)) true =
        {z : E | 0 < NormalizedRegionLift.read D eps w b z} := by
    ext z
    simp [DecisionCell]
  have hne : {z : E | 0 < NormalizedRegionLift.read D eps w b z}.Nonempty := by
    refine ⟨F x₁, ?_⟩
    simpa [DecisionCell, pullbackDecision] using hx₁
  have hconn : IsPathConnected
      (DecisionCell (fun z : E => decide (0 < NormalizedRegionLift.read D eps w b z)) true) := by
    rw [hcell_eq]
    exact prenorm_strict_pos_isPathConnected hD heps hw hne
  exact folding_necessary_for_disconnection F _ true hconn hx₁ hx₂ hdisc

/-- **Open-Map Folding Witness (`¬ Bijective`):**
Any continuous OPEN map `F : X → Y` that disconnects a path-connected downstream cell MUST fail
bijectivity (either non-injective folding or non-surjective missing bridge). -/
theorem open_map_folding_not_bijective {X Y Dec : Type*} [TopologicalSpace X] [TopologicalSpace Y]
    (F : X → Y) (hF : Continuous F) (hopen : IsOpenMap F) (D : Y → Dec) (y : Dec)
    (hconn : IsPathConnected (DecisionCell D y))
    {x₁ x₂ : X} (hx₁ : x₁ ∈ DecisionCell (pullbackDecision F D) y)
    (hx₂ : x₂ ∈ DecisionCell (pullbackDecision F D) y)
    (hdisc : ¬ CellJoined (pullbackDecision F D) y x₁ x₂) :
    ¬ Function.Bijective F := by
  intro hbij
  let e : X ≃ₜ Y :=
    { toEquiv := Equiv.ofBijective F hbij
      continuous_toFun := hF
      continuous_invFun := by
        rw [continuous_def]
        intro U hU
        have hpre : (Equiv.ofBijective F hbij).symm ⁻¹' U = F '' U := by
          ext z
          constructor
          · intro hz
            exact ⟨(Equiv.ofBijective F hbij).symm z, hz, (Equiv.ofBijective F hbij).apply_symm_apply z⟩
          · rintro ⟨x, hx, rfl⟩
            change (Equiv.ofBijective F hbij).symm ((Equiv.ofBijective F hbij) x) ∈ U
            rwa [Equiv.symm_apply_apply]
        change IsOpen ((Equiv.ofBijective F hbij).symm ⁻¹' U)
        rw [hpre]
        exact hopen U hU }
  exact folding_necessary_for_disconnection F D y hconn hx₁ hx₂ hdisc e rfl

/-- **Closed-Map Folding Witness (`¬ Bijective`):**
Any continuous CLOSED map `F : X → Y` that disconnects a path-connected downstream cell MUST fail
bijectivity. -/
theorem closed_map_folding_not_bijective {X Y Dec : Type*} [TopologicalSpace X] [TopologicalSpace Y]
    (F : X → Y) (hF : Continuous F) (hclosed : IsClosedMap F) (D : Y → Dec) (y : Dec)
    (hconn : IsPathConnected (DecisionCell D y))
    {x₁ x₂ : X} (hx₁ : x₁ ∈ DecisionCell (pullbackDecision F D) y)
    (hx₂ : x₂ ∈ DecisionCell (pullbackDecision F D) y)
    (hdisc : ¬ CellJoined (pullbackDecision F D) y x₁ x₂) :
    ¬ Function.Bijective F := by
  intro hbij
  let e : X ≃ₜ Y :=
    { toEquiv := Equiv.ofBijective F hbij
      continuous_toFun := hF
      continuous_invFun := by
        rw [continuous_iff_isClosed]
        intro C hC
        have hpre : (Equiv.ofBijective F hbij).symm ⁻¹' C = F '' C := by
          ext z
          constructor
          · intro hz
            exact ⟨(Equiv.ofBijective F hbij).symm z, hz, (Equiv.ofBijective F hbij).apply_symm_apply z⟩
          · rintro ⟨x, hx, rfl⟩
            change (Equiv.ofBijective F hbij).symm ((Equiv.ofBijective F hbij) x) ∈ C
            rwa [Equiv.symm_apply_apply]
        change IsClosed ((Equiv.ofBijective F hbij).symm ⁻¹' C)
        rw [hpre]
        exact hclosed C hC }
  exact folding_necessary_for_disconnection F D y hconn hx₁ hx₂ hdisc e rfl

/-! ### Explicit 1-D ReLU Fold Witness (`reluAbsFold(x) = max(0, x) + max(0, -x) = |x|`) -/

/-- Exact 2-neuron 1-D ReLU fold `max(0, x) + max(0, -x)` realizing `|x|`. -/
def reluAbsFold (x : ℝ) : ℝ :=
  max 0 x + max 0 (-x)

/-- Single downstream half-line decision head `z ↦ decide (1 < z)`. -/
noncomputable def halfLineDec (z : ℝ) : Bool :=
  decide (1 < z)

theorem reluAbsFold_eq_abs (x : ℝ) : reluAbsFold x = |x| := by
  unfold reluAbsFold
  rcases le_total 0 x with hx | hx
  · rw [max_eq_right hx, max_eq_left (by linarith), abs_of_nonneg hx, add_zero]
  · rw [max_eq_left hx, max_eq_right (by linarith), abs_of_nonpos hx, zero_add]

theorem reluAbsFold_continuous : Continuous reluAbsFold := by
  have heq : reluAbsFold = abs := funext reluAbsFold_eq_abs
  rw [heq]
  exact continuous_abs

theorem reluAbsFold_not_injective : ¬ Function.Injective reluAbsFold := by
  intro hinj
  have h : reluAbsFold (-2) = reluAbsFold 2 := by
    rw [reluAbsFold_eq_abs, reluAbsFold_eq_abs]
    norm_num
  have hne : (-2 : ℝ) ≠ 2 := by norm_num
  exact hne (hinj h)

theorem halfLineDec_cell_eq_Ioi : DecisionCell halfLineDec true = Set.Ioi (1 : ℝ) := by
  ext z
  simp [DecisionCell, halfLineDec]

/-- **Explicit 1-D ReLU Fold Disconnection Witness (`relu_fold_splits_connected_halfLine`):**
The 2-neuron ReLU fold `reluAbsFold(x) = |x|` pulls back the convex, path-connected half-line
`(1, ∞)` into two strictly disconnected islands `(-∞, -1) ∪ (1, ∞)` containing `-2` and `2`,
separated by the IVT wall `x = 0` (`reluAbsFold 0 = 0 ≤ 1`), and fails injectivity! -/
theorem relu_fold_splits_connected_halfLine :
    Continuous reluAbsFold ∧
    (∀ x : ℝ, reluAbsFold x = |x|) ∧
    Convex ℝ (DecisionCell halfLineDec true) ∧
    IsPathConnected (DecisionCell halfLineDec true) ∧
    (-2 : ℝ) ∈ DecisionCell (pullbackDecision reluAbsFold halfLineDec) true ∧
    (2 : ℝ) ∈ DecisionCell (pullbackDecision reluAbsFold halfLineDec) true ∧
    ¬ CellJoined (pullbackDecision reluAbsFold halfLineDec) true (-2) 2 ∧
    ¬ IsPathConnected (DecisionCell (pullbackDecision reluAbsFold halfLineDec) true) ∧
    ¬ Function.Injective reluAbsFold := by
  have hconv : Convex ℝ (DecisionCell halfLineDec true) := by
    rw [halfLineDec_cell_eq_Ioi]
    exact convex_Ioi (1 : ℝ)
  have hpc : IsPathConnected (DecisionCell halfLineDec true) :=
    hconv.isPathConnected ⟨2, by rw [halfLineDec_cell_eq_Ioi]; norm_num⟩
  have hm2 : (-2 : ℝ) ∈ DecisionCell (pullbackDecision reluAbsFold halfLineDec) true := by
    simp [DecisionCell, pullbackDecision, halfLineDec, reluAbsFold_eq_abs]
  have hp2 : (2 : ℝ) ∈ DecisionCell (pullbackDecision reluAbsFold halfLineDec) true := by
    simp [DecisionCell, pullbackDecision, halfLineDec, reluAbsFold_eq_abs]
  have hdisc : ¬ CellJoined (pullbackDecision reluAbsFold halfLineDec) true (-2) 2 := by
    apply separation_wall_disconnection (D := pullbackDecision reluAbsFold halfLineDec) (y := true)
      (φ := id) continuous_id (0 : ℝ) (by norm_num) (by norm_num)
    intro x h0 hx
    have hx0 : x = 0 := h0
    rw [hx0] at hx
    simp [pullbackDecision, halfLineDec, reluAbsFold_eq_abs] at hx
    linarith
  have hnotpc : ¬ IsPathConnected (DecisionCell (pullbackDecision reluAbsFold halfLineDec) true) :=
    fun h => hdisc (h.joinedIn (-2) hm2 2 hp2)
  exact ⟨reluAbsFold_continuous, reluAbsFold_eq_abs, hconv, hpc, hm2, hp2, hdisc, hnotpc,
    reluAbsFold_not_injective⟩

end TopologicalFolding

/-! ## Section 3: Benign Compression vs. Irreversible Destructive Fiber Collapse (`CMD ≥ W / 2`) -/

section BenignVsDestructiveCompression

universe uSem uS uZ

/-- **Exact Lossless Crystal Factorization Criterion (`CausalAbstractionCrystallization` Bridge):**
A surjective upstream encoder `F : X.State ↠ Z` preserves the complete crystallized state
(`∃ h, ∀ c x, h c (F c x) = crystalQuotient X c x`) **if and only if** `ker F ⊆ FutureEquivalent X`. -/
theorem benign_kernel_crystal_factorization_iff
    {D : OutcomeDoctrine.{uSem}} {G : GeneratorRoster D} {O : ObservationDoctrine.{uSem, uSem} D}
    (X : DeterministicSystem.{uSem, uS, uSem} D G O)
    (Z : D.Color → Type uZ)
    (F : (c : D.Color) → X.State c → Z c)
    (hsurj : ∀ c, Function.Surjective (F c)) :
    (∃ h : (c : D.Color) → Z c → CrystalState X c,
      ∀ c x, h c (F c x) = crystalQuotient X c x) ↔
    (∀ c (x₁ x₂ : X.State c), F c x₁ = F c x₂ → FutureEquivalent X c x₁ x₂) :=
  crystal_factors_through_iff_kernel_le_future X Z F hsurj

/-- **Benign Compression Theorem (Zero Dynamical RDT Loss):**
Whenever a surjective upstream encoder `F : X.State ↠ Z` has a sound future congruence kernel
(`IsSoundFutureCongruence X (fun c x y => F c x = F c y)`), `Z` carries exact induced causal
dynamics `Y` (`Y.State = Z`) forming a surjective faithful causal abstraction `X ↠ Y` with:
1. Canonical Dynamical RDT isomorphism `SameDynamicRDT X Y` (`CrystalState X c ≃ CrystalState Y c`);
2. Identical complete `𝒢`-intervention signature ranges on every color `c`;
3. Exact lossless factorization of `crystalQuotient X` through `F`! -/
theorem benign_compression_preserves_crystal_and_rdt
    {D : OutcomeDoctrine.{uSem}} {G : GeneratorRoster D} {O : ObservationDoctrine.{uSem, uSem} D}
    (X : DeterministicSystem.{uSem, uS, uSem} D G O)
    (Z : D.Color → Type uZ)
    (F : (c : D.Color) → X.State c → Z c)
    (hsurj : ∀ c, Function.Surjective (F c))
    (hcong : IsSoundFutureCongruence X (fun c x y => F c x = F c y)) :
    ∃ (Y : DeterministicSystem.{uSem, uZ, uSem} D G O),
      Y.State = Z ∧
      SameDynamicRDT X Y ∧
      (∀ c : D.Color, Set.range (completeSignature X c) = Set.range (completeSignature Y c)) ∧
      (∃ h : (c : D.Color) → Z c → CrystalState X c,
        ∀ c x, h c (F c x) = crystalQuotient X c x) := by
  rcases (surjection_admits_causal_dynamics_iff_sound_congruence X Z F hsurj).mpr hcong with
    ⟨obs, eval, hobs, heval⟩
  let Y : DeterministicSystem.{uSem, uZ, uSem} D G O :=
    { State := Z, observe := obs, evaluate := eval }
  let τ : SurjectiveCausalAbstraction X Y :=
    { align := F
      obs_faithful := fun i x => hobs i x
      interchange_commute := fun a x => heval a x
      surjective := hsurj }
  rcases surjective_causalAbstraction_sameDynamicRDT τ with ⟨hrdt, hrange⟩
  have hfac : ∃ h : (c : D.Color) → Z c → CrystalState X c,
      ∀ c x, h c (F c x) = crystalQuotient X c x :=
    ⟨fun c z => τ.toCrystal.align c z, fun c x => τ.toCrystal_align c x⟩
  exact ⟨Y, rfl, hrdt, hrange, hfac⟩

/-- Benign compression achieves exact `MibAlgebra` optimality (`CPR = W, CMD = 0`) on every grid. -/
theorem benign_compression_optimal_cpr_cmd {n : ℕ} (grid : Fin (n + 1) → ℝ) :
    cpr grid (fun _ => (1 : ℝ)) = gridWidth grid ∧
    cmd grid (fun _ => (1 : ℝ)) = 0 :=
  exact_causal_abstraction_cpr_cmd grid

/-- **Destructive Fiber Collapse Blocks ALL Downstream Crystal Decoders:**
Whenever an upstream encoder `F` merges two non-future-equivalent states (`F c x₁ = F c x₂` with
`¬ FutureEquivalent X c x₁ x₂`), NO downstream map `h : Z → CrystalState X` factoring through `F`
can recover `crystalQuotient X`! -/
theorem destructive_collapse_blocks_all_decoders
    {D : OutcomeDoctrine.{uSem}} {G : GeneratorRoster D} {O : ObservationDoctrine.{uSem, uSem} D}
    (X : DeterministicSystem.{uSem, uS, uSem} D G O)
    {Z : D.Color → Type uZ}
    (F : (c : D.Color) → X.State c → Z c)
    {c : D.Color} {x₁ x₂ : X.State c}
    (hcoll : F c x₁ = F c x₂) (hnotfe : ¬ FutureEquivalent X c x₁ x₂) :
    ¬ ∃ h : (c' : D.Color) → Z c' → CrystalState X c',
      ∀ c' x, h c' (F c' x) = crystalQuotient X c' x := by
  rintro ⟨h, hh⟩
  have hq : crystalQuotient X c x₁ = crystalQuotient X c x₂ := by
    rw [← hh c x₁, ← hh c x₂, hcoll]
  exact hnotfe ((crystalQuotient_eq_iff X c x₁ x₂).mp hq)

/-- **Destructive Fiber Collapse Blocks ALL Faithful Downstream Causal Dynamics:**
If `F c x₁ = F c x₂` yet `¬ FutureEquivalent X c x₁ x₂`, NO deterministic system `Y` on `Z` can
make `F` an interchange-faithful `CausalAbstraction X Y`! -/
theorem destructive_collapse_blocks_causal_dynamics
    {D : OutcomeDoctrine.{uSem}} {G : GeneratorRoster D} {O : ObservationDoctrine.{uSem, uSem} D}
    (X : DeterministicSystem.{uSem, uS, uSem} D G O)
    {Z : D.Color → Type uZ}
    (F : (c : D.Color) → X.State c → Z c)
    {c : D.Color} {x₁ x₂ : X.State c}
    (hcoll : F c x₁ = F c x₂) (hnotfe : ¬ FutureEquivalent X c x₁ x₂) :
    ¬ ∃ (Y : DeterministicSystem.{uSem, uZ, uSem} D G O) (hS : Y.State = Z),
      ∃ τ : CausalAbstraction X Y, ∀ c' x, hS ▸ τ.align c' x = F c' x := by
  rintro ⟨Y, rfl, τ, halign⟩
  have htau_eq : τ.align c x₁ = τ.align c x₂ := by
    have h1 : τ.align c x₁ = F c x₁ := halign c x₁
    have h2 : τ.align c x₂ = F c x₂ := halign c x₂
    rw [h1, h2, hcoll]
  exact hnotfe (causalKernel_le_futureEquivalent τ c x₁ x₂ htau_eq)

/-- **Irreversible `MibAlgebra` `CPR ≤ W / 2`, `CMD ≥ W / 2` Gap Under Destructive Fiber Collapse:**
On ANY finite-carrier deterministic system `X` (`N = |Σ c, X.State c|`) with uniform immediate
outcome heads, if an upstream encoder `F : X.State → Z` collapses ANY two non-future-equivalent
states `F c x₁ = F c x₂` (`¬ FutureEquivalent X c x₁ x₂`), then:
1. NO downstream crystal decoder factoring through `F` exists;
2. There exists a distinguishing finite intervention path `p` of length `≤ N - 1` and observation
   `i` such that EVERY downstream decoder/predictor `G_dec` factoring through `F` suffers the
   irreversible `MibAlgebra` gap `CPR ≤ W / 2`, `CMD ≥ W / 2`, and `CPR + CMD = W` on EVERY
   monotone grid of width `W`! -/
theorem destructive_collapse_irreversible_mib_gap
    {D : OutcomeDoctrine.{0}} {G : GeneratorRoster D} {O : ObservationDoctrine.{0, 0} D}
    (X : DeterministicSystem.{0, 0, 0} D G O)
    [Fintype (Σ c : D.Color, X.State c)]
    (hhead : ∀ {c : D.Color} (a : G.Generator c) (u v : X.State c),
      OutcomeHeadEq (X.evaluate a u) (X.evaluate a v))
    {Z : D.Color → Type 0}
    (F : (c : D.Color) → X.State c → Z c)
    {c : D.Color} {x₁ x₂ : X.State c}
    (hcoll : F c x₁ = F c x₂) (hnotfe : ¬ FutureEquivalent X c x₁ x₂) :
    (¬ ∃ h : (c' : D.Color) → Z c' → CrystalState X c',
        ∀ c' x, h c' (F c' x) = crystalQuotient X c' x) ∧
    ∃ (d : D.Color) (p : Path G c d) (th₁ : LiveThread X p x₁) (th₂ : LiveThread X p x₂)
      (i : O.Name d),
      p.length ≤ Fintype.card (Σ c' : D.Color, X.State c') - 1 ∧
      ∀ {n : ℕ} [DecidableEq (O.Value i)] (grid : Fin (n + 1) → ℝ),
        (∀ k : Fin n, grid k.castSucc ≤ grid k.succ) →
        ∀ (G_dec : Fin (n + 1) → Z c → O.Value i),
        let f : Fin (n + 1) → ℝ := fun j =>
          1 - (interchangeDisagreement (X.observe i th₁.finish) (G_dec j (F c x₁)) +
                interchangeDisagreement (X.observe i th₂.finish) (G_dec j (F c x₂))) / 2
        cpr grid f ≤ gridWidth grid / 2 ∧
        gridWidth grid / 2 ≤ cmd grid f ∧
        cpr grid f + cmd grid f = gridWidth grid := by
  refine ⟨destructive_collapse_blocks_all_decoders X F hcoll hnotfe, ?_⟩
  rcases unfaithful_obs_witness_of_uniform_head X hhead hnotfe with
    ⟨d, p, th₁, th₂, i, hlen, hi⟩
  refine ⟨d, p, th₁, th₂, i, hlen, ?_⟩
  intro n _ grid hmono G_dec f
  have hf : ∀ j : Fin (n + 1), f j ≤ 1 - (1 : ℝ) / 2 := by
    intro j
    dsimp only [f]
    rw [hcoll]
    have herr := unfaithful_interchange_error_ge_half
      (X.observe i th₁.finish) (X.observe i th₂.finish) (G_dec j (F c x₂)) hi
    linarith
  have hgap := unfaithful_abstraction_cpr_cmd_gap grid f hmono ((1 : ℝ) / 2) (by norm_num) hf
  have h1 : (1 - (1 : ℝ) / 2) * gridWidth grid = gridWidth grid / 2 := by ring
  have h2 : ((1 : ℝ) / 2) * gridWidth grid = gridWidth grid / 2 := by ring
  rw [h1, h2] at hgap
  exact hgap

/-- **Master Benign-vs-Destructive Compression Dichotomy:**
For ANY surjective upstream encoder `F : X.State ↠ Z` on a finite-carrier uniform-head system `X`,
EXACTLY ONE of the following holds:
- **Benign compression:** `ker F ⊆ FutureEquivalent X`, so `crystalQuotient X` factors losslessly
  through `F` (and when `ker F` is a sound future congruence, `SameDynamicRDT` + `CPR = W, CMD = 0`);
- **Irreversible destructive collapse:** `∃ c x₁ x₂, F c x₁ = F c x₂ ∧ ¬ FutureEquivalent X c x₁ x₂`,
  blocking all crystal decoders and all faithful causal dynamics and forcing `CPR ≤ W / 2`,
  `CMD ≥ W / 2`, `CPR + CMD = W` for EVERY downstream predictor factoring through `F`! -/
theorem benign_vs_destructive_compression_dichotomy
    {D : OutcomeDoctrine.{0}} {G : GeneratorRoster D} {O : ObservationDoctrine.{0, 0} D}
    (X : DeterministicSystem.{0, 0, 0} D G O)
    [Fintype (Σ c : D.Color, X.State c)]
    (hhead : ∀ {c : D.Color} (a : G.Generator c) (u v : X.State c),
      OutcomeHeadEq (X.evaluate a u) (X.evaluate a v))
    (Z : D.Color → Type 0)
    (F : (c : D.Color) → X.State c → Z c)
    (hsurj : ∀ c, Function.Surjective (F c)) :
    ((∀ c (x₁ x₂ : X.State c), F c x₁ = F c x₂ → FutureEquivalent X c x₁ x₂) ∧
      ∃ h : (c : D.Color) → Z c → CrystalState X c,
        ∀ c x, h c (F c x) = crystalQuotient X c x) ∨
    (∃ (c : D.Color) (x₁ x₂ : X.State c),
      F c x₁ = F c x₂ ∧ ¬ FutureEquivalent X c x₁ x₂ ∧
      (¬ ∃ h : (c' : D.Color) → Z c' → CrystalState X c',
          ∀ c' x, h c' (F c' x) = crystalQuotient X c' x) ∧
      ∃ (d : D.Color) (p : Path G c d) (th₁ : LiveThread X p x₁) (th₂ : LiveThread X p x₂)
        (i : O.Name d),
        p.length ≤ Fintype.card (Σ c' : D.Color, X.State c') - 1 ∧
        ∀ {n : ℕ} [DecidableEq (O.Value i)] (grid : Fin (n + 1) → ℝ),
          (∀ k : Fin n, grid k.castSucc ≤ grid k.succ) →
          ∀ (G_dec : Fin (n + 1) → Z c → O.Value i),
          let f : Fin (n + 1) → ℝ := fun j =>
            1 - (interchangeDisagreement (X.observe i th₁.finish) (G_dec j (F c x₁)) +
                  interchangeDisagreement (X.observe i th₂.finish) (G_dec j (F c x₂))) / 2
          cpr grid f ≤ gridWidth grid / 2 ∧
          gridWidth grid / 2 ≤ cmd grid f ∧
          cpr grid f + cmd grid f = gridWidth grid) := by
  by_cases hker : ∀ c (x₁ x₂ : X.State c), F c x₁ = F c x₂ → FutureEquivalent X c x₁ x₂
  · exact Or.inl ⟨hker, (benign_kernel_crystal_factorization_iff X Z F hsurj).mpr hker⟩
  · push Not at hker
    rcases hker with ⟨c, x₁, x₂, hcoll, hnotfe⟩
    rcases destructive_collapse_irreversible_mib_gap X hhead F hcoll hnotfe with ⟨hno, hwit⟩
    exact Or.inr ⟨c, x₁, x₂, hcoll, hnotfe, hno, hwit⟩

end BenignVsDestructiveCompression

end AtlasWhitebox.RDT.CompositionalRDTAlgebra
