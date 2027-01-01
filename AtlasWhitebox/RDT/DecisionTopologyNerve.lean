import Mathlib
import AtlasWhitebox.DecisionContracts.ReadoutConvexity
import AtlasWhitebox.SwiGLU.QuadraticHyperboloidCurvature
import AtlasWhitebox.Superposition.TropicalPiecewiseLinearRegions
import EconomicNetworks.Hodge.CausalInterventionTransport
import AtlasWhitebox.SwiGLU.ResidualBiLipschitzInvertibility

/-!
# Decision-Topology Nerve, Bi-Lipschitz Implementation Independence & Realizability Obstruction Ladder

Machine-checked (`0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only, pure
`NO DATA` general-law extent) formalization of substrate-agnostic **Region-Decision Topology (RDT)**
invariants, their exact invariance under arbitrary homeomorphisms and bi-Lipschitz residual stacks
(`ResidualBiLipschitzInvertibility`), and a sharp 3-tier topological realizability obstruction
ladder uniting `ReadoutConvexity`, `QuadraticHyperboloidCurvature`,
`TropicalPiecewiseLinearRegions`, and `CausalInterventionTransport`.

## Prior-Art Calibration & Honest Contribution Boundary (`#396`)
- **Convergent Prior Art (`CONVERGENT_PRIOR_ART`):**
  - **Gregory Naitzat, Andrey Zhitnikov & Lek-Heng Lim** (JMLR 2020, `arXiv:2004.06093`),
    *Topology of Deep Neural Networks* (Betti-number expressivity of ReLU networks).
  - **J. Elisenda Grigsby & Kathryn Lindsey** (`arXiv:2008.09052`), *On transversality of bent
    hyperplane arrangements and the topological expressiveness of ReLU neural networks*.
  - **Tolga Ergen & Samuel Grillo** (`arXiv:2310.11130`), **Beshkov** (`arXiv:2610.13931`),
    **Majhi** (`arXiv:2609.08561`), and **Enbar-Salo & Rocha Neto** (`arXiv:2611.28894`) on
    topological / persistent-homology analyses of neural decision boundaries.
- **ATLAS Lean 4 Contribution (`GENUINELY_NOVEL` in Lean 4):**
  First `0 sorry` Lean 4 formalization of the input–output **Decision Topology Nerve**
  (`DecisionCell`, `BoundaryAdjacent`, `CellJoined`, `LabelOccurs`), exact preservation under every
  homeomorphism and every homogeneous/heterogeneous contractive residual stack
  (`ResidualBiLipschitzInvertibility.resBlock` / `evalResStack`), an unconditional proof that BOTH
  strict sides of ANY Pre-Norm decision boundary are ALWAYS path-connected (in ALL bias regimes,
  including the non-convex active hyperboloid regime `0 < b < ‖w‖ √D`), and the resulting strict
  3-tier realizability obstruction ladder:
  - **Class 0 (Flat Convex):** Linear / unbiased Pre-Norm / ReLU polyhedral cells (`Convex` ⇒ `IsPathConnected`).
  - **Class 1 (Curved Non-Convex, Path-Connected):** Active biased Pre-Norm hyperboloids (`¬ Convex`, YET `IsPathConnected`).
  - **Class 2 (Disconnected / Interacting):** 2-island `XOR` region (`¬ IsPathConnected` via IVT separation wall + 2-face Hodge curl `|R| = 4`), impossible to realize by ANY linear or Pre-Norm readout even after ANY homeomorphism or contractive residual stack of arbitrary depth `d`!

## Main Results
1. **Decision Partition, Boundary Adjacency Nerve & IVT Separation Wall (Section 1):**
   `DecisionCell`, `LabelOccurs`, `BoundaryAdjacent`, `CellJoined`, `decisionCell_disjoint`,
   `decisionCell_iUnion_eq_univ`, `boundaryAdjacent_symm`, `boundaryAdjacent_refl_of_labelOccurs`,
   `cellJoined_refl`, `cellJoined_symm`, `cellJoined_trans`, `isPathConnected_decisionCell_iff`,
   `separation_wall_disconnection`.
2. **Homeomorphism & Bi-Lipschitz Residual-Stack Invariance (Section 2):**
   `decisionCell_comp_symm_eq_image`, `decisionCell_homeomorph_equiv`, `labelOccurs_homeomorph_iff`,
   `boundaryAdjacent_homeomorph_iff`, `cellJoined_homeomorph_iff`,
   `isPathConnected_decisionCell_homeomorph_iff`, `disconnected_decisionCell_homeomorph_iff`,
   `homeomorphOfBiLipschitz`, `resBlockHomeomorph`, `resBlockIterateHomeomorph`,
   `evalResStackHomeomorph`, `resBlock_iterate_preserves_decision_topology`,
   `evalResStack_preserves_decision_topology`.
3. **3-Tier Substrate-Agnostic Realizability Obstruction Ladder (Section 3):**
   `convex_cell_isPathConnected`, `not_convex_cell_of_midpoint_witness`,
   `not_convex_cell_of_disconnected`, `not_homeo_convex_realizable_of_disconnected`,
   `prenorm_strict_pos_convex_of_nonpos_bias`, `prenorm_pos_ray_invariant`,
   `prenorm_strict_pos_isPathConnected`, `prenorm_strict_neg_isPathConnected`,
   `prenorm_active_hyperboloid_class1_separation`, `xorClassifier`, `xor_corners_mem`,
   `xor_pos_region_disconnected`, `xor_not_realizable_by_homeo_prenorm`,
   `xor_not_realizable_by_resStack_prenorm`, `xor_four_corner_hodge_curl_and_floors`.

Extent: pure `NO DATA` / `law` (arbitrary topological spaces, complete normed spaces, real
inner-product spaces, and symbolic parameters; zero stored weights or empirical fixtures).
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.DecisionTopologyNerve

open scoped BigOperators
open Finset
open VerificationKernel.Mechanics.Recovered
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.SwiGLU.QuadraticHyperboloidCurvature
open AtlasWhitebox.Superposition.TropicalPiecewiseLinearRegions
open EconomicNetworks.Hodge.CausalInterventionTransport
open AtlasWhitebox.SwiGLU.ResidualBiLipschitzInvertibility

/-! ## Section 1: Decision Partition, Boundary Adjacency Nerve & IVT Separation Wall -/

section DecisionNerveCore

variable {X L : Type*} [TopologicalSpace X]

/-- Decision cell `C_y = {x : X | D x = y}` of a classifier `D : X → L`. -/
def DecisionCell (D : X → L) (y : L) : Set X :=
  {x : X | D x = y}

/-- Whether label `y` is actually realized anywhere on `X`. -/
def LabelOccurs (D : X → L) (y : L) : Prop :=
  (DecisionCell D y).Nonempty

/-- Boundary adjacency nerve edge between labels `y₁` and `y₂`: their closed decision cells meet
(`closure C_{y₁} ∩ closure C_{y₂} ≠ ∅`). -/
def BoundaryAdjacent (D : X → L) (y₁ y₂ : L) : Prop :=
  (closure (DecisionCell D y₁) ∩ closure (DecisionCell D y₂)).Nonempty

/-- Intra-cell path-connectedness predicate: `x₁` and `x₂` are joined by a continuous path lying
entirely inside `DecisionCell D y`. -/
def CellJoined (D : X → L) (y : L) (x₁ x₂ : X) : Prop :=
  JoinedIn (DecisionCell D y) x₁ x₂

omit [TopologicalSpace X] in
theorem mem_decisionCell_iff (D : X → L) (y : L) (x : X) :
    x ∈ DecisionCell D y ↔ D x = y :=
  Iff.rfl

omit [TopologicalSpace X] in
theorem decisionCell_disjoint (D : X → L) {y₁ y₂ : L} (hne : y₁ ≠ y₂) :
    Disjoint (DecisionCell D y₁) (DecisionCell D y₂) := by
  rw [Set.disjoint_left]
  intro x h1 h2
  exact hne (h1.symm.trans h2)

omit [TopologicalSpace X] in
theorem decisionCell_iUnion_eq_univ (D : X → L) :
    (⋃ y : L, DecisionCell D y) = Set.univ := by
  ext x
  simp [DecisionCell]

theorem boundaryAdjacent_symm {D : X → L} {y₁ y₂ : L} (h : BoundaryAdjacent D y₁ y₂) :
    BoundaryAdjacent D y₂ y₁ := by
  unfold BoundaryAdjacent at h ⊢
  rwa [Set.inter_comm]

theorem boundaryAdjacent_refl_of_labelOccurs {D : X → L} {y : L} (h : LabelOccurs D y) :
    BoundaryAdjacent D y y := by
  obtain ⟨x, hx⟩ := h
  exact ⟨x, subset_closure hx, subset_closure hx⟩

theorem cellJoined_refl {D : X → L} {y : L} {x : X} (hx : x ∈ DecisionCell D y) :
    CellJoined D y x x :=
  JoinedIn.refl hx

theorem cellJoined_symm {D : X → L} {y : L} {x₁ x₂ : X} (h : CellJoined D y x₁ x₂) :
    CellJoined D y x₂ x₁ :=
  h.symm

theorem cellJoined_trans {D : X → L} {y : L} {x₁ x₂ x₃ : X}
    (h12 : CellJoined D y x₁ x₂) (h23 : CellJoined D y x₂ x₃) :
    CellJoined D y x₁ x₃ :=
  h12.trans h23

theorem isPathConnected_decisionCell_iff (D : X → L) (y : L) :
    IsPathConnected (DecisionCell D y) ↔
      LabelOccurs D y ∧ ∀ x₁ ∈ DecisionCell D y, ∀ x₂ ∈ DecisionCell D y, CellJoined D y x₁ x₂ := by
  constructor
  · rintro ⟨x₀, hx₀, hall⟩
    exact ⟨⟨x₀, hx₀⟩, fun x₁ hx₁ x₂ hx₂ => (hall hx₁).symm.trans (hall hx₂)⟩
  · rintro ⟨⟨x₀, hx₀⟩, hall⟩
    exact ⟨x₀, hx₀, fun x hx => hall x₀ hx₀ x hx⟩

/-- **IVT Certified Separation-Wall Disconnection Theorem:**
If a continuous scalar functional `φ : X → ℝ` strictly separates `x₁` and `x₂` (`φ x₁ < t < φ x₂`)
and the level wall `{x | φ x = t}` contains NO point of `DecisionCell D y`, then `x₁` and `x₂`
CANNOT be joined by any continuous path inside `DecisionCell D y`! -/
theorem separation_wall_disconnection (D : X → L) (y : L) (φ : X → ℝ) (hφ : Continuous φ)
    (t : ℝ) {x₁ x₂ : X} (h1 : φ x₁ < t) (h2 : t < φ x₂)
    (hwall : ∀ x : X, φ x = t → D x ≠ y) :
    ¬ CellJoined D y x₁ x₂ := by
  rintro ⟨γ, hγ⟩
  let g : ℝ → ℝ := fun s => φ (γ (Set.projIcc (0 : ℝ) 1 zero_le_one s))
  have hg_cont : Continuous g := hφ.comp (γ.continuous.comp continuous_projIcc)
  have hg0 : g 0 = φ x₁ := by
    dsimp only [g]
    have hp0 : Set.projIcc (0 : ℝ) 1 zero_le_one 0 = (0 : unitInterval) := by
      ext; simp [Set.projIcc]
    rw [hp0, γ.source]
  have hg1 : g 1 = φ x₂ := by
    dsimp only [g]
    have hp1 : Set.projIcc (0 : ℝ) 1 zero_le_one 1 = (1 : unitInterval) := by
      ext; simp [Set.projIcc]
    rw [hp1, γ.target]
  have ht_mem : t ∈ Set.Icc (g 0) (g 1) := by
    rw [hg0, hg1]
    exact ⟨h1.le, h2.le⟩
  obtain ⟨s, hs, hgs⟩ := intermediate_value_Icc (zero_le_one : (0 : ℝ) ≤ 1) hg_cont.continuousOn ht_mem
  have hmem_cell : γ (Set.projIcc (0 : ℝ) 1 zero_le_one s) ∈ DecisionCell D y :=
    hγ (Set.projIcc (0 : ℝ) 1 zero_le_one s)
  exact hwall (γ (Set.projIcc (0 : ℝ) 1 zero_le_one s)) hgs hmem_cell

end DecisionNerveCore

/-! ## Section 2: Homeomorphism & Bi-Lipschitz Residual-Stack Topological Invariance -/

section HomeomorphismInvariance

variable {X Y L : Type*} [TopologicalSpace X] [TopologicalSpace Y]

/-- Transported decision cell under a homeomorphism `e : X ≃ₜ Y`:
`DecisionCell (D ∘ e.symm) y = e '' DecisionCell D y`. -/
theorem decisionCell_comp_symm_eq_image (e : X ≃ₜ Y) (D : X → L) (y : L) :
    DecisionCell (D ∘ e.symm) y = e '' DecisionCell D y := by
  ext z
  simp only [DecisionCell, Function.comp_apply, Set.mem_setOf_eq, Set.mem_image]
  constructor
  · intro h
    exact ⟨e.symm z, h, e.apply_symm_apply z⟩
  · rintro ⟨x, hx, rfl⟩
    simpa using hx

/-- Pullback decision cell under a homeomorphism `e : X ≃ₜ Y`:
`DecisionCell (D ∘ e) y = e ⁻¹' DecisionCell D y`. -/
theorem decisionCell_comp_eq_preimage (e : X ≃ₜ Y) (D : Y → L) (y : L) :
    DecisionCell (D ∘ e) y = e ⁻¹' DecisionCell D y :=
  rfl

/-- Explicit homeomorphism between corresponding decision cells under `e : X ≃ₜ Y`. -/
def decisionCell_homeomorph_equiv (e : X ≃ₜ Y) (D : X → L) (y : L) :
    DecisionCell D y ≃ₜ DecisionCell (D ∘ e.symm) y :=
  { toFun := fun p => ⟨e p.1, by simp only [DecisionCell, Function.comp_apply, Set.mem_setOf_eq,
      Homeomorph.symm_apply_apply]; exact p.2⟩
    invFun := fun q => ⟨e.symm q.1, q.2⟩
    left_inv := fun p => Subtype.ext (e.symm_apply_apply p.1)
    right_inv := fun q => Subtype.ext (e.apply_symm_apply q.1)
    continuous_toFun :=
      (e.continuous.comp continuous_subtype_val).subtype_mk (fun p => by
        simp only [DecisionCell, Function.comp_apply, Set.mem_setOf_eq,
          Homeomorph.symm_apply_apply]
        exact p.2)
    continuous_invFun :=
      (e.symm.continuous.comp continuous_subtype_val).subtype_mk (fun q => q.2) }

/-- Label occurrence is invariant under every homeomorphism `e : X ≃ₜ Y`. -/
theorem labelOccurs_homeomorph_iff (e : X ≃ₜ Y) (D : X → L) (y : L) :
    LabelOccurs (D ∘ e.symm) y ↔ LabelOccurs D y := by
  unfold LabelOccurs
  rw [decisionCell_comp_symm_eq_image]
  exact Set.image_nonempty

/-- **Exact Boundary-Adjacency Nerve Invariance Under Arbitrary Homeomorphisms:**
`BoundaryAdjacent (D ∘ e.symm) y₁ y₂ ↔ BoundaryAdjacent D y₁ y₂`. -/
theorem boundaryAdjacent_homeomorph_iff (e : X ≃ₜ Y) (D : X → L) (y₁ y₂ : L) :
    BoundaryAdjacent (D ∘ e.symm) y₁ y₂ ↔ BoundaryAdjacent D y₁ y₂ := by
  unfold BoundaryAdjacent
  rw [decisionCell_comp_symm_eq_image, decisionCell_comp_symm_eq_image,
    ← e.image_closure, ← e.image_closure, ← Set.image_inter e.injective]
  exact Set.image_nonempty

/-- **Exact Intra-Cell Path-Connectedness Invariance Under Arbitrary Homeomorphisms:**
`CellJoined (D ∘ e.symm) y (e x₁) (e x₂) ↔ CellJoined D y x₁ x₂`. -/
theorem cellJoined_homeomorph_iff (e : X ≃ₜ Y) (D : X → L) (y : L) (x₁ x₂ : X) :
    CellJoined (D ∘ e.symm) y (e x₁) (e x₂) ↔ CellJoined D y x₁ x₂ := by
  unfold CellJoined
  constructor
  · rintro ⟨γ, hγ⟩
    refine ⟨{
      toFun := fun t => e.symm (γ t)
      continuous_toFun := e.symm.continuous.comp γ.continuous
      source' := by simp
      target' := by simp }, fun t => ?_⟩
    exact hγ t
  · rintro ⟨γ, hγ⟩
    refine ⟨γ.map e.continuous, fun t => ?_⟩
    simp only [Path.map_coe, Function.comp_apply, DecisionCell, Set.mem_setOf_eq,
      Homeomorph.symm_apply_apply]
    exact hγ t

/-- **Exact Cell Path-Connectedness Invariance Under Arbitrary Homeomorphisms:**
`IsPathConnected (DecisionCell (D ∘ e.symm) y) ↔ IsPathConnected (DecisionCell D y)`. -/
theorem isPathConnected_decisionCell_homeomorph_iff (e : X ≃ₜ Y) (D : X → L) (y : L) :
    IsPathConnected (DecisionCell (D ∘ e.symm) y) ↔ IsPathConnected (DecisionCell D y) := by
  rw [decisionCell_comp_symm_eq_image]
  constructor
  · intro h
    have hback := h.image e.symm.continuous
    have himg : e.symm '' (e '' DecisionCell D y) = DecisionCell D y := by
      ext x; simp
    rwa [himg] at hback
  · intro h
    exact h.image e.continuous

/-- **Exact Cell Disconnection Invariance Under Arbitrary Homeomorphisms.** -/
theorem disconnected_decisionCell_homeomorph_iff (e : X ≃ₜ Y) (D : X → L) (y : L) :
    (∃ z₁ ∈ DecisionCell (D ∘ e.symm) y, ∃ z₂ ∈ DecisionCell (D ∘ e.symm) y,
      ¬ CellJoined (D ∘ e.symm) y z₁ z₂) ↔
    (∃ x₁ ∈ DecisionCell D y, ∃ x₂ ∈ DecisionCell D y, ¬ CellJoined D y x₁ x₂) := by
  constructor
  · rintro ⟨z₁, hz₁, z₂, hz₂, hnot⟩
    refine ⟨e.symm z₁, hz₁, e.symm z₂, hz₂, ?_⟩
    intro hj
    have h := (cellJoined_homeomorph_iff e D y (e.symm z₁) (e.symm z₂)).mpr hj
    simp only [Homeomorph.apply_symm_apply] at h
    exact hnot h
  · rintro ⟨x₁, hx₁, x₂, hx₂, hnot⟩
    refine ⟨e x₁, by simp only [DecisionCell, Function.comp_apply, Set.mem_setOf_eq,
      Homeomorph.symm_apply_apply]; exact hx₁,
      e x₂, by simp only [DecisionCell, Function.comp_apply, Set.mem_setOf_eq,
      Homeomorph.symm_apply_apply]; exact hx₂, ?_⟩
    intro hj
    exact hnot ((cellJoined_homeomorph_iff e D y x₁ x₂).mp hj)

end HomeomorphismInvariance

/-! ### Bi-Lipschitz Residual-Stack Homeomorphisms (`ResidualBiLipschitzInvertibility` Bridge) -/

section BiLipschitzResidualStacks

variable {E : Type*} [NormedAddCommGroup E]

/-- Construct a genuine topological `Homeomorph E E` from any bijective bi-Lipschitz map
`F : E → E` with constants `0 < cLo` and `0 ≤ cHi`. -/
noncomputable def homeomorphOfBiLipschitz (F : E → E) {cLo cHi : ℝ}
    (hcLo : 0 < cLo) (hcHi : 0 ≤ cHi)
    (hbij : Function.Bijective F)
    (hbilip : ∀ x y : E, cLo * ‖x - y‖ ≤ ‖F x - F y‖ ∧ ‖F x - F y‖ ≤ cHi * ‖x - y‖) :
    E ≃ₜ E :=
  let e := Equiv.ofBijective F hbij
  { toEquiv := e
    continuous_toFun := by
      have hlip : LipschitzWith ⟨cHi, hcHi⟩ e := by
        rw [lipschitzWith_iff_dist_le_mul]
        intro x y
        rw [dist_eq_norm, dist_eq_norm]
        exact (hbilip x y).2
      exact hlip.continuous
    continuous_invFun := by
      have hlip_inv : LipschitzWith ⟨cLo⁻¹, inv_nonneg.mpr hcLo.le⟩ e.symm := by
        rw [lipschitzWith_iff_dist_le_mul]
        intro a b
        rw [dist_eq_norm, dist_eq_norm]
        change ‖e.symm a - e.symm b‖ ≤ cLo⁻¹ * ‖a - b‖
        have hlo := (hbilip (e.symm a) (e.symm b)).1
        have ha : F (e.symm a) = a := e.apply_symm_apply a
        have hb : F (e.symm b) = b := e.apply_symm_apply b
        rw [ha, hb] at hlo
        exact (le_inv_mul_iff₀ hcLo).mpr hlo
      exact hlip_inv.continuous }

@[simp] theorem homeomorphOfBiLipschitz_apply (F : E → E) {cLo cHi : ℝ}
    (hcLo : 0 < cLo) (hcHi : 0 ≤ cHi)
    (hbij : Function.Bijective F)
    (hbilip : ∀ x y : E, cLo * ‖x - y‖ ≤ ‖F x - F y‖ ∧ ‖F x - F y‖ ≤ cHi * ‖x - y‖)
    (x : E) :
    homeomorphOfBiLipschitz F hcLo hcHi hbij hbilip x = F x :=
  rfl

/-- Every contractive residual block `B(x) = x + f(x)` (`0 ≤ K < 1`) on a Banach space induces an
exact topological homeomorphism `E ≃ₜ E`. -/
noncomputable def resBlockHomeomorph [CompleteSpace E] {f : E → E} {K : ℝ}
    (hK0 : 0 ≤ K) (hK1 : K < 1)
    (hLip : ∀ x y : E, ‖f x - f y‖ ≤ K * ‖x - y‖) :
    E ≃ₜ E :=
  homeomorphOfBiLipschitz (resBlock f) (sub_pos.mpr hK1) (by linarith)
    (resBlock_bijective_of_complete hK0 hK1 hLip) (resBlock_bilipschitz hLip)

/-- Every homogeneous depth-`d` contractive residual stack `B^d` on a Banach space induces an
exact topological homeomorphism `E ≃ₜ E`. -/
noncomputable def resBlockIterateHomeomorph [CompleteSpace E] {f : E → E} {K : ℝ}
    (hK0 : 0 ≤ K) (hK1 : K < 1)
    (hLip : ∀ x y : E, ‖f x - f y‖ ≤ K * ‖x - y‖) (d : ℕ) :
    E ≃ₜ E :=
  homeomorphOfBiLipschitz ((resBlock f)^[d])
    (pow_pos (sub_pos.mpr hK1) d)
    (pow_nonneg (by linarith) d)
    (resBlock_iterate_bijective hK0 hK1 hLip d)
    (resBlock_iterate_bilipschitz hK0 hK1.le hLip d)

/-- Every heterogeneous depth-`d` contractive residual stack `evalResStack` (`∀ (f, K) ∈ blocks,
0 ≤ K < 1`) on a Banach space induces an exact topological homeomorphism `E ≃ₜ E` with
`(evalResStackHomeomorph blocks h).toFun = evalResStack (blocks.map Prod.fst)`. -/
noncomputable def evalResStackHomeomorph [CompleteSpace E] :
    (blocks : List ((E → E) × ℝ)) →
    (∀ b ∈ blocks, 0 ≤ b.2 ∧ b.2 < 1 ∧ ∀ x y : E, ‖b.1 x - b.1 y‖ ≤ b.2 * ‖x - y‖) →
    E ≃ₜ E
  | [], _ => Homeomorph.refl E
  | b :: bs, h =>
    let hb := h b List.mem_cons_self
    (resBlockHomeomorph hb.1 hb.2.1 hb.2.2).trans
      (evalResStackHomeomorph bs (fun c hc => h c (List.mem_cons_of_mem b hc)))

theorem evalResStackHomeomorph_apply [CompleteSpace E] :
    ∀ (blocks : List ((E → E) × ℝ))
      (h : ∀ b ∈ blocks, 0 ≤ b.2 ∧ b.2 < 1 ∧ ∀ x y : E, ‖b.1 x - b.1 y‖ ≤ b.2 * ‖x - y‖)
      (x : E),
      evalResStackHomeomorph blocks h x = evalResStack (blocks.map Prod.fst) x
  | [], _, _ => rfl
  | b :: bs, h, x => by
    simp only [evalResStackHomeomorph, Homeomorph.trans_apply, List.map_cons, evalResStack]
    rw [evalResStackHomeomorph_apply bs (fun c hc => h c (List.mem_cons_of_mem b hc))]
    rfl

/-- **Homogeneous Residual-Stack Implementation Independence:**
Pre-composing any classifier `D : E → L` with ANY depth-`d` contractive residual stack `B^d`
(`0 ≤ K < 1`) preserves label occurrence, the full `BoundaryAdjacent` nerve, and cell
path-connectedness identically! -/
theorem resBlock_iterate_preserves_decision_topology [CompleteSpace E] {L : Type*}
    {f : E → E} {K : ℝ} (hK0 : 0 ≤ K) (hK1 : K < 1)
    (hLip : ∀ x y : E, ‖f x - f y‖ ≤ K * ‖x - y‖) (d : ℕ) (D : E → L) (y y₁ y₂ : L) :
    (LabelOccurs (D ∘ (resBlock f)^[d]) y ↔ LabelOccurs D y) ∧
    (BoundaryAdjacent (D ∘ (resBlock f)^[d]) y₁ y₂ ↔ BoundaryAdjacent D y₁ y₂) ∧
    (IsPathConnected (DecisionCell (D ∘ (resBlock f)^[d]) y) ↔ IsPathConnected (DecisionCell D y)) := by
  let e : E ≃ₜ E := (resBlockIterateHomeomorph hK0 hK1 hLip d).symm
  have hcomp : D ∘ (resBlock f)^[d] = D ∘ e.symm := rfl
  rw [hcomp]
  exact ⟨labelOccurs_homeomorph_iff e D y,
    boundaryAdjacent_homeomorph_iff e D y₁ y₂,
    isPathConnected_decisionCell_homeomorph_iff e D y⟩

/-- **Heterogeneous Residual-Stack Implementation Independence:**
Pre-composing any classifier `D : E → L` with ANY heterogeneous contractive residual stack
`evalResStack` preserves label occurrence, the full `BoundaryAdjacent` nerve, and cell
path-connectedness identically! -/
theorem evalResStack_preserves_decision_topology [CompleteSpace E] {L : Type*}
    (blocks : List ((E → E) × ℝ))
    (h : ∀ b ∈ blocks, 0 ≤ b.2 ∧ b.2 < 1 ∧ ∀ x y : E, ‖b.1 x - b.1 y‖ ≤ b.2 * ‖x - y‖)
    (D : E → L) (y y₁ y₂ : L) :
    (LabelOccurs (D ∘ evalResStack (blocks.map Prod.fst)) y ↔ LabelOccurs D y) ∧
    (BoundaryAdjacent (D ∘ evalResStack (blocks.map Prod.fst)) y₁ y₂ ↔ BoundaryAdjacent D y₁ y₂) ∧
    (IsPathConnected (DecisionCell (D ∘ evalResStack (blocks.map Prod.fst)) y) ↔
      IsPathConnected (DecisionCell D y)) := by
  let e : E ≃ₜ E := (evalResStackHomeomorph blocks h).symm
  have hcomp : D ∘ evalResStack (blocks.map Prod.fst) = D ∘ e.symm := by
    funext x
    simp only [Function.comp_apply, e, Homeomorph.symm_symm, evalResStackHomeomorph_apply]
  rw [hcomp]
  exact ⟨labelOccurs_homeomorph_iff e D y,
    boundaryAdjacent_homeomorph_iff e D y₁ y₂,
    isPathConnected_decisionCell_homeomorph_iff e D y⟩

end BiLipschitzResidualStacks

/-! ## Section 3: 3-Tier Substrate-Agnostic Realizability Obstruction Ladder -/

section RealizabilityLadder

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-! ### Tier 0 → Tier 1: Convexity & Path-Connectedness Obstructions -/

/-- Every nonempty convex decision cell is path-connected (`Convex.isPathConnected`). -/
theorem convex_cell_isPathConnected {L : Type*} {D : E → L} {y : L}
    (hconv : Convex ℝ (DecisionCell D y)) (hne : LabelOccurs D y) :
    IsPathConnected (DecisionCell D y) :=
  hconv.isPathConnected hne

/-- Observing any non-convex segment flip `(1 - t) • x₁ + t • x₂ ∉ DecisionCell D y` certifies
`¬ Convex ℝ (DecisionCell D y)` (ruling out any flat linear / tie-broken greedy / unbiased
Pre-Norm / single ReLU cell representation on `E`). -/
theorem not_convex_cell_of_midpoint_witness {L : Type*} {D : E → L} {y : L}
    {x₁ x₂ : E} {t : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1)
    (hx₁ : x₁ ∈ DecisionCell D y) (hx₂ : x₂ ∈ DecisionCell D y)
    (hflip : (1 - t) • x₁ + t • x₂ ∉ DecisionCell D y) :
    ¬ Convex ℝ (DecisionCell D y) := by
  intro hconv
  exact hflip (hconv hx₁ hx₂ (sub_nonneg.mpr ht1) ht0 (by ring))

/-- Observing any disconnected pair `x₁, x₂ ∈ DecisionCell D y` with `¬ CellJoined D y x₁ x₂`
certifies `¬ Convex ℝ (DecisionCell D y)` AND `¬ IsPathConnected (DecisionCell D y)`. -/
theorem not_convex_cell_of_disconnected {L : Type*} {D : E → L} {y : L}
    {x₁ x₂ : E} (hx₁ : x₁ ∈ DecisionCell D y) (hx₂ : x₂ ∈ DecisionCell D y)
    (hdisc : ¬ CellJoined D y x₁ x₂) :
    ¬ IsPathConnected (DecisionCell D y) ∧ ¬ Convex ℝ (DecisionCell D y) := by
  have hnotpc : ¬ IsPathConnected (DecisionCell D y) := by
    intro hpc
    exact hdisc (((isPathConnected_decisionCell_iff D y).mp hpc).2 x₁ hx₁ x₂ hx₂)
  exact ⟨hnotpc, fun hconv => hnotpc (hconv.isPathConnected ⟨x₁, hx₁⟩)⟩

/-- **Homeomorphism-Invariant Convex-Readout Obstruction:**
If `DecisionCell D y` has a disconnected pair `¬ CellJoined D y x₁ x₂`, then for **EVERY
homeomorphism `e : E ≃ₜ E`** (including every bi-Lipschitz residual stack `B^d`), `D ∘ e.symm`
CANNOT have a convex cell at `y` — certifying non-realizability by ANY linear readout
(`ClosedGreedyCell`, `StrictGreedyCell`, `TieBrokenGreedyCell`, `TopKCone`) composed with ANY
homeomorphic feature extractor `e`! -/
theorem not_homeo_convex_realizable_of_disconnected {L : Type*} {D : E → L} {y : L}
    {x₁ x₂ : E} (hx₁ : x₁ ∈ DecisionCell D y) (hx₂ : x₂ ∈ DecisionCell D y)
    (hdisc : ¬ CellJoined D y x₁ x₂) (e : E ≃ₜ E) :
    ¬ Convex ℝ (DecisionCell (D ∘ e.symm) y) := by
  intro hconv
  have hne : LabelOccurs (D ∘ e.symm) y := (labelOccurs_homeomorph_iff e D y).mpr ⟨x₁, hx₁⟩
  have hpc' : IsPathConnected (DecisionCell (D ∘ e.symm) y) := hconv.isPathConnected hne
  have hpc : IsPathConnected (DecisionCell D y) :=
    (isPathConnected_decisionCell_homeomorph_iff e D y).mp hpc'
  exact (not_convex_cell_of_disconnected hx₁ hx₂ hdisc).1 hpc

/-! ### Tier 1: Biased Pre-Norm Hyperboloids Are Non-Convex YET ALWAYS Path-Connected! -/

/-- For nonpositive bias `b ≤ 0` (in ANY real inner-product space `E`, even dim 1), the strict
Pre-Norm positive region `{x | 0 < read D eps w b x}` is convex. -/
theorem prenorm_strict_pos_convex_of_nonpos_bias {D eps b : ℝ} {w : E}
    (hD : 0 < D) (heps : 0 < eps) (hb : b ≤ 0) :
    Convex ℝ {x : E | 0 < NormalizedRegionLift.read D eps w b x} := by
  intro x hx y hy α β hα hβ hαβ
  have hiff : ∀ z : E, 0 < NormalizedRegionLift.read D eps w b z ↔
      (-b) * normScale D eps z < inner ℝ w z := by
    intro z
    have hσ : 0 < normScale D eps z := normScale_pos hD heps z
    change 0 < b + inner ℝ w z / normScale D eps z ↔ _
    constructor
    · intro h
      have h1 : -b < inner ℝ w z / normScale D eps z := by linarith
      exact (lt_div_iff₀ hσ).mp h1
    · intro h
      have h1 : -b < inner ℝ w z / normScale D eps z := (lt_div_iff₀ hσ).mpr h
      linarith
  have hx' := (hiff x).mp hx
  have hy' := (hiff y).mp hy
  rw [Set.mem_setOf_eq, hiff]
  have hσ_conv : normScale D eps (α • x + β • y) ≤ α * normScale D eps x + β * normScale D eps y :=
    (normScale_convex (E := E) hD heps.le).2 (Set.mem_univ x) (Set.mem_univ y) hα hβ hαβ
  have hnb : 0 ≤ -b := neg_nonneg.mpr hb
  have h1 : (-b) * normScale D eps (α • x + β • y) ≤
      α * ((-b) * normScale D eps x) + β * ((-b) * normScale D eps y) := by
    calc (-b) * normScale D eps (α • x + β • y)
        ≤ (-b) * (α * normScale D eps x + β * normScale D eps y) :=
          mul_le_mul_of_nonneg_left hσ_conv hnb
      _ = α * ((-b) * normScale D eps x) + β * ((-b) * normScale D eps y) := by ring
  have hinner : inner ℝ w (α • x + β • y) = α * inner ℝ w x + β * inner ℝ w y := by
    rw [inner_add_right, real_inner_smul_right, real_inner_smul_right]
  rw [hinner]
  rcases eq_or_lt_of_le hα with rfl | hαp
  · have hβ1 : β = 1 := by linarith
    subst hβ1
    linarith
  · have hstrict : α * ((-b) * normScale D eps x) + β * ((-b) * normScale D eps y) <
        α * inner ℝ w x + β * inner ℝ w y :=
      add_lt_add_of_lt_of_le (mul_lt_mul_of_pos_left hx' hαp)
        (mul_le_mul_of_nonneg_left hy'.le hβ)
    exact lt_of_le_of_lt h1 hstrict

/-- **Positive-Ray Invariance of Active Biased Pre-Norm Regions (`b > 0`):**
Moving any active point `x` (`0 < read D eps w b x`) forward along `+t • w` (`t ≥ 0`) NEVER leaves
`{z | 0 < read D eps w b z}`! -/
theorem prenorm_pos_ray_invariant {D eps b : ℝ} {w : E}
    (hD : 0 < D) (heps : 0 < eps) (hb : 0 < b)
    {x : E} (hx : 0 < NormalizedRegionLift.read D eps w b x) {t : ℝ} (ht : 0 ≤ t) :
    0 < NormalizedRegionLift.read D eps w b (x + t • w) := by
  have hσx : 0 < normScale D eps x := normScale_pos hD heps x
  have hσxt : 0 < normScale D eps (x + t • w) := normScale_pos hD heps (x + t • w)
  have hinner_xt : inner ℝ w (x + t • w) = inner ℝ w x + t * ‖w‖ ^ 2 := by
    rw [inner_add_right, real_inner_smul_right, real_inner_self_eq_norm_sq]
  by_cases hnonneg : 0 ≤ inner ℝ w (x + t • w)
  · change 0 < b + inner ℝ w (x + t • w) / normScale D eps (x + t • w)
    have hdiv : 0 ≤ inner ℝ w (x + t • w) / normScale D eps (x + t • w) :=
      div_nonneg hnonneg hσxt.le
    linarith
  · have hneg_xt : inner ℝ w (x + t • w) < 0 := not_le.mp hnonneg
    have hneg_x : inner ℝ w x < 0 := by nlinarith [sq_nonneg ‖w‖]
    -- Split by whether `b < ‖w‖ √D` (active hyperboloid) or `‖w‖ √D ≤ b` (globally positive)
    by_cases hsat : ‖w‖ * Real.sqrt D ≤ b
    · -- Globally positive: `|⟨w, u⟩| ≤ ‖w‖ ‖u‖ < b σ(u)` for every `u`
      have hcs : |inner ℝ w (x + t • w)| ≤ ‖w‖ * ‖x + t • w‖ := abs_real_inner_le_norm w _
      have hb2 : ‖w‖ ^ 2 * D ≤ b ^ 2 := by
        have h1 : (‖w‖ * Real.sqrt D) ^ 2 ≤ b ^ 2 := pow_le_pow_left₀ (by positivity) hsat 2
        rwa [mul_pow, Real.sq_sqrt hD.le] at h1
      have hσ2 : (normScale D eps (x + t • w)) ^ 2 = eps + ‖x + t • w‖ ^ 2 / D :=
        normScale_sq hD heps.le (x + t • w)
      have hsq_lt : (‖w‖ * ‖x + t • w‖) ^ 2 < (b * normScale D eps (x + t • w)) ^ 2 := by
        rw [mul_pow, mul_pow, hσ2]
        have hdiv : ‖w‖ ^ 2 * ‖x + t • w‖ ^ 2 ≤ b ^ 2 * (‖x + t • w‖ ^ 2 / D) := by
          rw [mul_div_assoc', le_div_iff₀ hD]
          have : ‖w‖ ^ 2 * ‖x + t • w‖ ^ 2 * D = (‖w‖ ^ 2 * D) * ‖x + t • w‖ ^ 2 := by ring
          rw [this]
          exact mul_le_mul_of_nonneg_right hb2 (sq_nonneg _)
        nlinarith [mul_pos (sq_pos_of_pos hb) heps]
      have hlt_abs : |inner ℝ w (x + t • w)| < b * normScale D eps (x + t • w) := by
        have hnn1 : 0 ≤ ‖w‖ * ‖x + t • w‖ := by positivity
        have hnn2 : 0 ≤ b * normScale D eps (x + t • w) := by positivity
        have hlt_n : ‖w‖ * ‖x + t • w‖ < b * normScale D eps (x + t • w) := by
          nlinarith [sq_nonneg (b * normScale D eps (x + t • w) - ‖w‖ * ‖x + t • w‖)]
        exact lt_of_le_of_lt hcs hlt_n
      have hneg_lt : -(b * normScale D eps (x + t • w)) < inner ℝ w (x + t • w) := by
        linarith [neg_abs_le (inner ℝ w (x + t • w))]
      change 0 < b + inner ℝ w (x + t • w) / normScale D eps (x + t • w)
      have hdiv : -b < inner ℝ w (x + t • w) / normScale D eps (x + t • w) :=
        (lt_div_iff₀ hσxt).mpr (by linarith)
      linarith
    · -- Active hyperboloid regime `b < ‖w‖ √D`: exact hyperboloid monotone decrease along `+t • w`
      have hact : b < ‖w‖ * Real.sqrt D := not_le.mp hsat
      have hcoef : 0 < D * ‖w‖ ^ 2 - b ^ 2 := by
        have h1 : b ^ 2 < (‖w‖ * Real.sqrt D) ^ 2 := by nlinarith [Real.sqrt_nonneg D]
        rw [mul_pow, Real.sq_sqrt hD.le] at h1
        linarith
      have hσx2 : (normScale D eps x) ^ 2 = eps + ‖x‖ ^ 2 / D := normScale_sq hD heps.le x
      have hσxt2 : (normScale D eps (x + t • w)) ^ 2 = eps + ‖x + t • w‖ ^ 2 / D :=
        normScale_sq hD heps.le (x + t • w)
      have hx_mul : -(b * normScale D eps x) < inner ℝ w x := by
        change 0 < b + inner ℝ w x / normScale D eps x at hx
        have h1 : -b < inner ℝ w x / normScale D eps x := by linarith
        have h2 := (lt_div_iff₀ hσx).mp h1
        linarith
      have hx_sq : D * (inner ℝ w x) ^ 2 - b ^ 2 * ‖x‖ ^ 2 < D * eps * b ^ 2 := by
        have hlt1 : (-inner ℝ w x) ^ 2 < (b * normScale D eps x) ^ 2 := by
          nlinarith [mul_pos hb hσx]
        rw [neg_sq, mul_pow, hσx2] at hlt1
        have hmul := mul_lt_mul_of_pos_left hlt1 hD
        have hclean : D * (b ^ 2 * (eps + ‖x‖ ^ 2 / D)) = D * eps * b ^ 2 + b ^ 2 * ‖x‖ ^ 2 := by
          field_simp [hD.ne']
        rw [hclean] at hmul
        linarith
      have hnorm_diff : ‖x + t • w‖ ^ 2 - ‖x‖ ^ 2 = t * (2 * inner ℝ w x + t * ‖w‖ ^ 2) := by
        rw [norm_add_sq_real, norm_smul, Real.norm_eq_abs, abs_of_nonneg ht,
          real_inner_smul_right, real_inner_comm]
        ring
      have hinner_diff : (inner ℝ w (x + t • w)) ^ 2 - (inner ℝ w x) ^ 2 =
          ‖w‖ ^ 2 * (t * (2 * inner ℝ w x + t * ‖w‖ ^ 2)) := by
        rw [hinner_xt]; ring
      have hdelta : (D * (inner ℝ w (x + t • w)) ^ 2 - b ^ 2 * ‖x + t • w‖ ^ 2) -
          (D * (inner ℝ w x) ^ 2 - b ^ 2 * ‖x‖ ^ 2) =
          (D * ‖w‖ ^ 2 - b ^ 2) * (t * (2 * inner ℝ w x + t * ‖w‖ ^ 2)) := by
        linear_combination D * hinner_diff - b ^ 2 * hnorm_diff
      have hfactor : 2 * inner ℝ w x + t * ‖w‖ ^ 2 < 0 := by linarith
      have hnonpos : (D * ‖w‖ ^ 2 - b ^ 2) * (t * (2 * inner ℝ w x + t * ‖w‖ ^ 2)) ≤ 0 :=
        mul_nonpos_of_nonneg_of_nonpos hcoef.le (mul_nonpos_of_nonneg_of_nonpos ht hfactor.le)
      have hxt_sq : (inner ℝ w (x + t • w)) ^ 2 < (b * normScale D eps (x + t • w)) ^ 2 := by
        have h1 : D * (inner ℝ w (x + t • w)) ^ 2 < D * (b ^ 2 * (eps + ‖x + t • w‖ ^ 2 / D)) := by
          have hclean : D * (b ^ 2 * (eps + ‖x + t • w‖ ^ 2 / D)) =
              D * eps * b ^ 2 + b ^ 2 * ‖x + t • w‖ ^ 2 := by
            field_simp [hD.ne']
          rw [hclean]
          linarith
        have h2 := lt_of_mul_lt_mul_left h1 hD.le
        rwa [mul_pow, hσxt2]
      have hxt_mul : -(b * normScale D eps (x + t • w)) < inner ℝ w (x + t • w) := by
        nlinarith [mul_pos hb hσxt,
          sq_nonneg (b * normScale D eps (x + t • w) + inner ℝ w (x + t • w))]
      change 0 < b + inner ℝ w (x + t • w) / normScale D eps (x + t • w)
      have hdiv : -b < inner ℝ w (x + t • w) / normScale D eps (x + t • w) :=
        (lt_div_iff₀ hσxt).mpr (by linarith)
      linarith

/-- **Universal Path-Connectedness of Pre-Norm Positive Regions (ALL Bias Regimes!):**
For EVERY `D > 0`, `ε > 0`, `w ≠ 0`, and EVERY `b ∈ ℝ` (whether `b ≤ 0`, active curved hyperboloid
`0 < b < ‖w‖ √D`, or saturated `‖w‖ √D ≤ b`), `{x : E | 0 < read D eps w b x}` is ALWAYS
path-connected whenever nonempty! -/
theorem prenorm_strict_pos_isPathConnected {D eps b : ℝ} {w : E}
    (hD : 0 < D) (heps : 0 < eps) (hw : w ≠ 0)
    (hne : {x : E | 0 < NormalizedRegionLift.read D eps w b x}.Nonempty) :
    IsPathConnected {x : E | 0 < NormalizedRegionLift.read D eps w b x} := by
  rcases le_or_gt b 0 with hb | hb
  · exact (prenorm_strict_pos_convex_of_nonpos_bias hD heps hb).isPathConnected hne
  · -- Construct explicit 3-segment path (ray along `+w` → convex half-space segment → ray reverse)
    obtain ⟨x₀, hx₀⟩ := hne
    refine ⟨x₀, hx₀, fun x hx => ?_⟩
    have hwn2 : 0 < ‖w‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr hw)
    let t₀ : ℝ := max 0 (-inner ℝ w x₀ / ‖w‖ ^ 2)
    let t₁ : ℝ := max 0 (-inner ℝ w x / ‖w‖ ^ 2)
    let y₀ : E := x₀ + t₀ • w
    let y₁ : E := x + t₁ • w
    -- Segment 1: `x₀` to `y₀` along ray `+w`
    have hjoin1 : JoinedIn {z : E | 0 < NormalizedRegionLift.read D eps w b z} x₀ y₀ := by
      refine ⟨{
        toFun := fun s => x₀ + ((s : ℝ) * t₀) • w
        continuous_toFun := continuous_const.add
          (((continuous_subtype_val.mul continuous_const).smul continuous_const))
        source' := by simp
        target' := by simp [y₀] }, fun s => ?_⟩
      exact prenorm_pos_ray_invariant hD heps hb hx₀
        (mul_nonneg s.2.1 (le_max_left 0 _))
    -- Segment 3: `x` to `y₁` along ray `+w`
    have hjoin3 : JoinedIn {z : E | 0 < NormalizedRegionLift.read D eps w b z} x y₁ := by
      refine ⟨{
        toFun := fun s => x + ((s : ℝ) * t₁) • w
        continuous_toFun := continuous_const.add
          (((continuous_subtype_val.mul continuous_const).smul continuous_const))
        source' := by simp
        target' := by simp [y₁] }, fun s => ?_⟩
      exact prenorm_pos_ray_invariant hD heps hb hx
        (mul_nonneg s.2.1 (le_max_left 0 _))
    -- Segment 2: straight line from `y₀` to `y₁` inside `{z | 0 ≤ ⟨w, z⟩}`
    have hy₀_nn : 0 ≤ inner ℝ w y₀ := by
      dsimp only [y₀, t₀]
      rw [inner_add_right, real_inner_smul_right, real_inner_self_eq_norm_sq]
      have hge : -inner ℝ w x₀ / ‖w‖ ^ 2 ≤ max 0 (-inner ℝ w x₀ / ‖w‖ ^ 2) := le_max_right _ _
      have hmul := mul_le_mul_of_nonneg_right hge hwn2.le
      rw [div_mul_cancel₀ _ hwn2.ne'] at hmul
      linarith
    have hy₁_nn : 0 ≤ inner ℝ w y₁ := by
      dsimp only [y₁, t₁]
      rw [inner_add_right, real_inner_smul_right, real_inner_self_eq_norm_sq]
      have hge : -inner ℝ w x / ‖w‖ ^ 2 ≤ max 0 (-inner ℝ w x / ‖w‖ ^ 2) := le_max_right _ _
      have hmul := mul_le_mul_of_nonneg_right hge hwn2.le
      rw [div_mul_cancel₀ _ hwn2.ne'] at hmul
      linarith
    have hjoin2 : JoinedIn {z : E | 0 < NormalizedRegionLift.read D eps w b z} y₀ y₁ := by
      refine ⟨{
        toFun := fun s => (1 - (s : ℝ)) • y₀ + (s : ℝ) • y₁
        continuous_toFun := ((continuous_const.sub continuous_subtype_val).smul continuous_const).add
          (continuous_subtype_val.smul continuous_const)
        source' := by simp
        target' := by simp }, fun s => ?_⟩
      change 0 < b + inner ℝ w ((1 - (s : ℝ)) • y₀ + (s : ℝ) • y₁) /
        normScale D eps ((1 - (s : ℝ)) • y₀ + (s : ℝ) • y₁)
      have hinner_nn : 0 ≤ inner ℝ w ((1 - (s : ℝ)) • y₀ + (s : ℝ) • y₁) := by
        rw [inner_add_right, real_inner_smul_right, real_inner_smul_right]
        exact add_nonneg (mul_nonneg (sub_nonneg.mpr s.2.2) hy₀_nn) (mul_nonneg s.2.1 hy₁_nn)
      have hdiv_nn : 0 ≤ inner ℝ w ((1 - (s : ℝ)) • y₀ + (s : ℝ) • y₁) /
          normScale D eps ((1 - (s : ℝ)) • y₀ + (s : ℝ) • y₁) :=
        div_nonneg hinner_nn (normScale_pos hD heps _).le
      linarith
    exact (hjoin1.trans hjoin2).trans hjoin3.symm

/-- **Universal Path-Connectedness of Pre-Norm Negative Regions (ALL Bias Regimes!):**
The opposite side `{x : E | read D eps w b x < 0}` is ALSO always path-connected whenever nonempty. -/
theorem prenorm_strict_neg_isPathConnected {D eps b : ℝ} {w : E}
    (hD : 0 < D) (heps : 0 < eps) (hw : w ≠ 0)
    (hne : {x : E | NormalizedRegionLift.read D eps w b x < 0}.Nonempty) :
    IsPathConnected {x : E | NormalizedRegionLift.read D eps w b x < 0} := by
  have hset : {x : E | NormalizedRegionLift.read D eps w b x < 0} =
      {x : E | 0 < NormalizedRegionLift.read D eps (-w) (-b) x} := by
    ext x
    simp only [Set.mem_setOf_eq]
    unfold NormalizedRegionLift.read
    rw [inner_neg_left, neg_div]
    constructor <;> intro h <;> linarith
  rw [hset] at hne ⊢
  exact prenorm_strict_pos_isPathConnected hD heps (neg_ne_zero.mpr hw) hne

/-- **Tier-0 vs. Tier-1 Separation (Active Biased Pre-Norm Hyperboloid):**
In dimension `≥ 2` (`w ⊥ u`, `‖u‖ = 1`) with active bias `0 < b < ‖w‖ √D`, the Pre-Norm active
region `{x | 0 < read D eps w b x}` is **STRICTLY NON-CONVEX** (ruling out Tier-0 flat linear /
unbiased Pre-Norm / single ReLU realization) **YET STRICTLY PATH-CONNECTED**, with strictly
positive `apexRadius` and `vertexCurvature`! -/
theorem prenorm_active_hyperboloid_class1_separation {D eps b : ℝ} {w u : E}
    (hD : 0 < D) (heps : 0 < eps) (hb0 : 0 < b) (hb : b < ‖w‖ * Real.sqrt D)
    (hu : ‖u‖ = 1) (hwu : inner ℝ w u = 0) :
    ¬ Convex ℝ {x : E | 0 < NormalizedRegionLift.read D eps w b x} ∧
    IsPathConnected {x : E | 0 < NormalizedRegionLift.read D eps w b x} ∧
    0 < apexRadius D eps w b ∧
    0 < vertexCurvature D eps w b := by
  have hwn_pos : 0 < ‖w‖ := pos_of_mul_pos_left (lt_trans hb0 hb) (Real.sqrt_pos.mpr hD).le
  have hw0 : w ≠ 0 := norm_ne_zero_iff.mp hwn_pos.ne'
  have hcon := flat_vs_hyperboloid_contrast hD heps hb0 hb hu hwu
  have hne : {x : E | 0 < NormalizedRegionLift.read D eps w b x}.Nonempty := by
    refine ⟨0, ?_⟩
    simp [NormalizedRegionLift.read, hb0]
  exact ⟨hcon.2.2.1, prenorm_strict_pos_isPathConnected hD heps hw0 hne,
    hcon.2.2.2.2.2.1, hcon.2.2.2.2.2.2⟩

/-! ### Tier 2: Disconnected 2-Island `XOR` & 2-Face Hodge Curl (`CausalInterventionTransport` Bridge) -/

/-- Canonical 2-D `XOR` quadrant classifier on `ℝ²`: `true` on strict quadrants I & III
(`x₀ · x₁ > 0`), `false` elsewhere. -/
noncomputable def xorClassifier (x : EuclideanSpace ℝ (Fin 2)) : Bool :=
  decide (0 < x.ofLp 0 * x.ofLp 1)

/-- Explicit 4-corner points of the unit square `{±1}² ⊆ ℝ²`. -/
noncomputable def xorCorner (b₀ b₁ : Bool) : EuclideanSpace ℝ (Fin 2) :=
  WithLp.toLp 2 (fun i : Fin 2 =>
    if i = 0 then (if b₀ then (1 : ℝ) else -1) else (if b₁ then (1 : ℝ) else -1))

theorem xor_corners_mem :
    xorCorner true true ∈ DecisionCell xorClassifier true ∧
    xorCorner false false ∈ DecisionCell xorClassifier true ∧
    xorCorner true false ∈ DecisionCell xorClassifier false ∧
    xorCorner false true ∈ DecisionCell xorClassifier false := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
    simp [DecisionCell, xorClassifier, xorCorner]

/-- **Tier-2 Disconnected `XOR` Island Theorem:**
The two islands `(+1, +1)` and `(-1, -1)` of `DecisionCell xorClassifier true` are separated by
the continuous axis wall `x₀ = 0`, hence `¬ CellJoined xorClassifier true (+1,+1) (-1,-1)` and
`¬ IsPathConnected (DecisionCell xorClassifier true)`. -/
theorem xor_pos_region_disconnected :
    ¬ CellJoined xorClassifier true (xorCorner false false) (xorCorner true true) ∧
    ¬ IsPathConnected (DecisionCell xorClassifier true) := by
  have hdisc : ¬ CellJoined xorClassifier true (xorCorner false false) (xorCorner true true) := by
    refine separation_wall_disconnection xorClassifier true
      (fun x : EuclideanSpace ℝ (Fin 2) => x.ofLp 0)
      ((PiLp.continuous_apply 2 (fun _ : Fin 2 => ℝ) 0)) 0 ?_ ?_ ?_
    · simp [xorCorner]
    · simp [xorCorner]
    · intro x hx0
      simp [xorClassifier, hx0]
  have hcm := xor_corners_mem
  exact ⟨hdisc, (not_convex_cell_of_disconnected hcm.2.1 hcm.1 hdisc).1⟩

/-- **Tier-2 Absolute Topological Realizability Obstruction (`XOR` vs. ANY Homeomorphic Pre-Norm):**
For **EVERY** homeomorphism `e : ℝ² ≃ₜ ℝ²` and **EVERY** Pre-Norm classifier `(D, ε, w, b)`
(`D > 0, ε > 0, w ≠ 0`, ANY bias `b ∈ ℝ`), the 2-island `XOR` positive region CANNOT equal
`{x | 0 < read D eps w b (e x)}`! -/
theorem xor_not_realizable_by_homeo_prenorm (D eps b : ℝ) (w : EuclideanSpace ℝ (Fin 2))
    (e : EuclideanSpace ℝ (Fin 2) ≃ₜ EuclideanSpace ℝ (Fin 2))
    (hD : 0 < D) (heps : 0 < eps) (hw : w ≠ 0) :
    DecisionCell xorClassifier true ≠
      {x : EuclideanSpace ℝ (Fin 2) | 0 < NormalizedRegionLift.read D eps w b (e x)} := by
  intro heq
  have hne_pre : {y : EuclideanSpace ℝ (Fin 2) | 0 < NormalizedRegionLift.read D eps w b y}.Nonempty := by
    refine ⟨e (xorCorner true true), ?_⟩
    have hmem : xorCorner true true ∈ DecisionCell xorClassifier true := xor_corners_mem.1
    rw [heq] at hmem
    exact hmem
  have hpc_target : IsPathConnected
      {y : EuclideanSpace ℝ (Fin 2) | 0 < NormalizedRegionLift.read D eps w b y} :=
    prenorm_strict_pos_isPathConnected hD heps hw hne_pre
  have hpre_eq : {x : EuclideanSpace ℝ (Fin 2) | 0 < NormalizedRegionLift.read D eps w b (e x)} =
      e.symm '' {y : EuclideanSpace ℝ (Fin 2) | 0 < NormalizedRegionLift.read D eps w b y} := by
    ext x
    simp only [Set.mem_setOf_eq, Set.mem_image]
    constructor
    · intro h
      exact ⟨e x, h, e.symm_apply_apply x⟩
    · rintro ⟨y, hy, rfl⟩
      simpa using hy
  have hpc_xor : IsPathConnected (DecisionCell xorClassifier true) := by
    rw [heq, hpre_eq]
    exact hpc_target.image e.symm.continuous
  exact xor_pos_region_disconnected.2 hpc_xor

/-- **Corollary — Impossibility for Any Contractive Residual Stack + Pre-Norm Readout:**
No heterogeneous contractive residual stack `evalResStack` (of arbitrary depth `d`) followed by
any Pre-Norm linear readout `(D, ε, w, b)` can realize the 2-island `XOR` decision region! -/
theorem xor_not_realizable_by_resStack_prenorm
    (blocks : List ((EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2)) × ℝ))
    (hblocks : ∀ b ∈ blocks, 0 ≤ b.2 ∧ b.2 < 1 ∧
      ∀ x y : EuclideanSpace ℝ (Fin 2), ‖b.1 x - b.1 y‖ ≤ b.2 * ‖x - y‖)
    (D eps b : ℝ) (w : EuclideanSpace ℝ (Fin 2))
    (hD : 0 < D) (heps : 0 < eps) (hw : w ≠ 0) :
    DecisionCell xorClassifier true ≠
      {x : EuclideanSpace ℝ (Fin 2) |
        0 < NormalizedRegionLift.read D eps w b (evalResStack (blocks.map Prod.fst) x)} := by
  let e := evalResStackHomeomorph blocks hblocks
  have hfn : ∀ x, evalResStack (blocks.map Prod.fst) x = e x :=
    fun x => (evalResStackHomeomorph_apply blocks hblocks x).symm
  simp_rw [hfn]
  exact xor_not_realizable_by_homeo_prenorm D eps b w e hD heps hw

/-- 4-corner signed readout `±1` of `xorClassifier` viewed as a 2-site intervention function
`Finset (Fin 2) → ℝ` (`∅ ↦ (-1,-1)`, `{0} ↦ (+1,-1)`, `{1} ↦ (-1,+1)`, `{0,1} ↦ (+1,+1)`). -/
noncomputable def xorSetFn (S : Finset (Fin 2)) : ℝ :=
  if xorClassifier (xorCorner (0 ∈ S) (1 ∈ S)) then 1 else -1

/-- **Bridge to `CausalInterventionTransport` — Exact 2-Face Hodge Curl `|R| = 4` & Additive Floors:**
The 4 corners of `xorClassifier` carry exact 2-face Harsanyi/Hodge curl `twoFaceCurl xorSetFn ∅ 0 1 = 4`,
forcing EVERY additive attribution `g` on the 2-face to incur squared error `≥ 4` and worst-corner
error `≥ 1`! -/
theorem xor_four_corner_hodge_curl_and_floors :
    twoFaceCurl xorSetFn ∅ (0 : Fin 2) (1 : Fin 2) = 4 ∧
    ¬ IsAdditiveSetFn xorSetFn ∧
    (∀ g : Finset (Fin 2) → ℝ, IsAdditiveSetFn g →
      (4 : ℝ) ≤ (xorSetFn ∅ - g ∅) ^ 2 + (xorSetFn {1} - g {1}) ^ 2 +
        (xorSetFn {0} - g {0}) ^ 2 + (xorSetFn {0, 1} - g {0, 1}) ^ 2) ∧
    (∀ g : Finset (Fin 2) → ℝ, IsAdditiveSetFn g →
      ∃ U ∈ ({∅, {1}, {0}, {0, 1}} : Finset (Finset (Fin 2))),
        (1 : ℝ) ≤ |xorSetFn U - g U|) := by
  have h00 : xorSetFn ∅ = 1 := by
    unfold xorSetFn
    have : xorClassifier (xorCorner false false) = true := xor_corners_mem.2.1
    simp [this]
  have h10 : xorSetFn {0} = -1 := by
    unfold xorSetFn
    have : xorClassifier (xorCorner true false) = false := xor_corners_mem.2.2.1
    simp [this]
  have h01 : xorSetFn {1} = -1 := by
    unfold xorSetFn
    have : xorClassifier (xorCorner false true) = false := xor_corners_mem.2.2.2
    simp [this]
  have h11 : xorSetFn {0, 1} = 1 := by
    unfold xorSetFn
    have : xorClassifier (xorCorner true true) = true := xor_corners_mem.1
    simp [this]
  have hcurl : twoFaceCurl xorSetFn ∅ (0 : Fin 2) (1 : Fin 2) = 4 := by
    unfold twoFaceCurl
    have hins : (insert (0 : Fin 2) (insert (1 : Fin 2) (∅ : Finset (Fin 2)))) = {0, 1} := rfl
    have h0s : (insert (0 : Fin 2) (∅ : Finset (Fin 2))) = {0} := rfl
    have h1s : (insert (1 : Fin 2) (∅ : Finset (Fin 2))) = {1} := rfl
    rw [hins, h0s, h1s, h11, h10, h01, h00]
    norm_num
  have hne01 : (0 : Fin 2) ≠ (1 : Fin 2) := by decide
  have hnotadd : ¬ IsAdditiveSetFn xorSetFn := by
    intro hadd
    have hzero := (synergy_zero_iff_all_2faces_flat xorSetFn).2.1.mp hadd ∅ 0 1
      (by simp) (by simp) hne01
    linarith
  refine ⟨hcurl, hnotadd, fun g hg => ?_, fun g hg => ?_⟩
  · obtain ⟨c, a, hg_eq⟩ := hg
    have hl2 := additive_attribution_twoFace_l2_floor xorSetFn c a ∅ 0 1
      (by simp) (by simp) hne01
    dsimp only at hl2
    rw [hcurl] at hl2
    have h1 : (insert (0 : Fin 2) (insert (1 : Fin 2) (∅ : Finset (Fin 2)))) = {0, 1} := rfl
    have h2 : (insert (0 : Fin 2) (∅ : Finset (Fin 2))) = {0} := rfl
    have h3 : (insert (1 : Fin 2) (∅ : Finset (Fin 2))) = {1} := rfl
    rw [h1, h2, h3] at hl2
    rw [hg_eq ∅, hg_eq {1}, hg_eq {0}, hg_eq {0, 1}]
    norm_num at hl2 ⊢
    exact hl2
  · obtain ⟨c, a, hg_eq⟩ := hg
    have hlinf := additive_attribution_twoFace_linf_floor xorSetFn c a ∅ 0 1
      (by simp) (by simp) hne01
    dsimp only at hlinf
    rw [hcurl] at hlinf
    obtain ⟨U, hU, hge⟩ := hlinf
    refine ⟨U, ?_, ?_⟩
    · simpa using hU
    · rw [hg_eq U]
      norm_num at hge
      exact hge

end RealizabilityLadder

end AtlasWhitebox.RDT.DecisionTopologyNerve
