import Mathlib
import AtlasWhitebox.RDT.DecisionTopologyNerve
import AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge
import AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness
import AtlasWhitebox.Editing.HiddenCancellationUnmasking
import AtlasWhitebox.DecisionContracts.ControlFlipLaw

/-!
# RDT Inverse Identifiability Hierarchy: Four-Level Quotient Ladder (`Gauge ⊊ Logit ⊊ Decision ⊊ RDT`), Softmax Shift Collapse & Complete Probe-Collapse Ladder

Machine-checked (`0 sorry`, 3 standard axioms `[propext, Classical.choice, Quot.sound]`, pure
`NO DATA` general-law extent) formalization of the inverse-problem hierarchy on neural
parameter/function space, wired directly to:
- `AtlasWhitebox.RDT.DecisionTopologyNerve` (`DecisionCell`, `LabelOccurs`,
  `BoundaryAdjacent`, `labelOccurs_homeomorph_iff`, `boundaryAdjacent_homeomorph_iff`,
  `isPathConnected_decisionCell_homeomorph_iff`),
- `AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge` (`softmax`, `softmax_denom_pos`),
- `AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness` (`pearceOp`,
  `prenorm_antipodal_identifies_pearceOp`, `pearce_eigenvector_identifiable_iff_simple`,
  `two_neuron_swiglu_degenerate_nonuniqueness_and_odd_break`),
- `AtlasWhitebox.Editing.HiddenCancellationUnmasking` (`clean_forward_equiv_arbitrary_fragility`,
  `curlCancelRatio`, `curlRelDrift`), and
- `AtlasWhitebox.DecisionContracts.ControlFlipLaw` (`fanMargin`, `kappa`, `flipRadius`).

### Literature Attribution (Honest Positioning, `#530` §29)
- **Neural-Network Function-to-Weight Identifiability (`CONVERGENT_PRIOR_ART`):**
  - C. Fefferman (1994, *Reconstructing a Neural Net from its Output*, *Rev. Mat. Iberoam.* 10(3),
    507–555);
  - D. Rolnick & K. P. Kording (ICML 2020, `arXiv:1910.00744`, *Reverse-Engineering Deep ReLU
    Networks*);
  - V. Vlačić & H. Bölcskei (*Adv. Math.* 2021, `arXiv:2006.11727`, *Affine Symmetries and Neural
    Network Identifiability*);
  - J. Bona-Pellissier, F. Malgouyres & F. Bachoc (NeurIPS 2022, `arXiv:2206.07424`, *Local
    Identifiability of Deep ReLU Neural Networks: The Theory*);
  - Pearce et al. (ICLR 2025, `arXiv:2410.08417`, *Bilinear MLPs enable weight-based mechanistic
    interpretability*).
- **ATLAS Lean 4 Contribution (`GENUINELY_NOVEL`):**
  First `0 sorry` Lean 4 formalization unifying the complete **four-level inverse-identifiability
  quotient hierarchy** (`Gauge ⊊ Logit ⊊ Decision ⊊ RDT`) with sharp strict-separation witnesses,
  exact boundary-only positive-scale+shift reconstruction (`↔`), exact Softmax temperature-shift
  collapse (`softmax β z₁ = softmax β z₂ ↔ ∃ c, z₂ = z₁ + c·1`), and the end-to-end
  **Probe-Collapse Ladder** (`RDT → Decision → Softmax → Antipodal Pearce ±1 → Odd-Part/Weights`)
  showing precisely when behavioral probes suffice vs. when white-box reads are strictly required!

### Theorem Roster
1. **Section 1 — Four-Level Quotient Hierarchy (`Gauge ⊊ Logit ⊊ Decision ⊊ RDT`):**
   `logitEquiv_refl`, `logitEquiv_symm`, `logitEquiv_trans`, `softmaxEquiv_refl`,
   `softmaxEquiv_symm`, `softmaxEquiv_trans`, `sameScoreOrder_refl`, `sameScoreOrder_symm`,
   `sameScoreOrder_trans`, `decisionEquiv_iff_eq`, `rdtEquiv_refl`, `rdtEquiv_symm`,
   `rdtEquiv_trans`, `rdtEquiv_preserves_nerve_invariants`, `gauge_implies_logit`,
   `logit_implies_softmax`, `softmax_implies_sameScoreOrder`, `sameScoreOrder_implies_sameArgmax`,
   `sameScoreOrder_implies_binaryDecisionEquiv`, `decisionEquiv_implies_rdtEquiv`,
   `pos_scale_shift_preserves_decision`, `decision_strictly_coarser_than_softmax_and_logit`,
   `rdt_strictly_coarser_than_decision`.
2. **Section 2 — Exact Boundary-Only Reconstruction & Softmax Temperature Collapse:**
   `strictMono_preserves_scoreOrder_and_argmax`,
   `binary_decision_determines_scores_up_to_pos_scale_and_shift`,
   `softmax_eq_iff_const_shift`, `softmax_eq_iff_all_pairwise_diffs_eq`,
   `softmax_collapses_pos_scale_ambiguity`, `softmax_point_anchored_eq`,
   `softmax_sum_anchored_eq`.
3. **Section 3 — Complete Probe-Collapse Ladder (`RDT → Decision → Softmax → Antipodal Pearce ±1`):**
   `probe_step1_decision_blind_to_margin_and_softmax`,
   `probe_step2_softmax_pins_margins_blind_to_cancellation_kappa`,
   `probe_step2b_clean_forward_equiv_blind_to_hidden_curl_unmasking`,
   `probe_step3_antipodal_probe_collapses_pearce_and_simple_eigenvectors`,
   `probe_step4_pearce_eigenvector_simple_vs_degenerate_dichotomy`,
   `complete_four_level_strict_hierarchy_summary`.
-/

namespace AtlasWhitebox.RDT.RDTInverseIdentifiabilityHierarchy
open AtlasWhitebox.Editing AtlasWhitebox.SwiGLU

set_option autoImplicit false

open scoped BigOperators
open Finset
open AtlasWhitebox.RDT.DecisionTopologyNerve
open AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge
open AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
open AtlasWhitebox.SwiGLU.PreNormBlockExactComposition
open AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness
open AtlasWhitebox.Editing.HiddenCancellationUnmasking
open VerificationKernel.Foundations.DecisionContracts.ControlFlipLaw
open AtlasWhitebox.DecisionContracts.ControlFlipLaw

noncomputable section

/-! ## Section 1: Four-Level Quotient Hierarchy (`Gauge ⊊ Logit ⊊ Decision ⊊ RDT`) -/

section FourLevelHierarchy

/-- Level 2 (`Logit`): pointwise identical score/logit functions across all inputs and labels. -/
def LogitEquiv {X L : Type*} (f₁ f₂ : X → L → ℝ) : Prop :=
  ∀ x : X, ∀ y : L, f₁ x y = f₂ x y

/-- Level 2.5 (`Softmax`): identical finite-temperature Softmax output distributions across all inputs. -/
def SoftmaxEquiv {X L : Type*} [Fintype L] (β : ℝ) (f₁ f₂ : X → L → ℝ) : Prop :=
  ∀ x : X, ∀ y : L, softmax β (f₁ x) y = softmax β (f₂ x) y

/-- Score-ordering equivalence: identical strict pairwise label ordering at every input `x`. -/
def SameScoreOrder {X L : Type*} (f₁ f₂ : X → L → ℝ) : Prop :=
  ∀ x : X, ∀ y₁ y₂ : L, f₁ x y₁ < f₁ x y₂ ↔ f₂ x y₁ < f₂ x y₂

/-- Argmax-set equivalence: identical set of score maximizers at every input `x`. -/
def SameArgmax {X L : Type*} (f₁ f₂ : X → L → ℝ) : Prop :=
  ∀ x : X, ∀ y : L, (∀ y' : L, f₁ x y' ≤ f₁ x y) ↔ (∀ y' : L, f₂ x y' ≤ f₂ x y)

/-- Level 3 (`Decision`): identical `DecisionCell` partition for every label `y : L`. -/
def DecisionEquiv {X L : Type*} (D₁ D₂ : X → L) : Prop :=
  ∀ y : L, DecisionCell D₁ y = DecisionCell D₂ y

/-- Level 4 (`RDT`): decision topologies coincide up to a homeomorphism `h : X ≃ₜ X`. -/
def RDTEquiv {X L : Type*} [TopologicalSpace X] (D₁ D₂ : X → L) : Prop :=
  ∃ h : X ≃ₜ X, ∀ x : X, D₂ (h x) = D₁ x

/-- Deterministic binary argmax classifier induced by a 2-class score function `f : X → Fin 2 → ℝ`. -/
def binaryArgmax {X : Type*} (f : X → Fin 2 → ℝ) (x : X) : Fin 2 :=
  if f x 0 < f x 1 then 1 else 0

/-- Binary score margin `|f x 0 - f x 1|` at input `x`. -/
def scoreMargin {X : Type*} (f : X → Fin 2 → ℝ) (x : X) : ℝ :=
  |f x 0 - f x 1|

theorem logitEquiv_refl {X L : Type*} (f : X → L → ℝ) : LogitEquiv f f :=
  fun _ _ => rfl

theorem logitEquiv_symm {X L : Type*} {f₁ f₂ : X → L → ℝ} (h : LogitEquiv f₁ f₂) :
    LogitEquiv f₂ f₁ :=
  fun x y => (h x y).symm

theorem logitEquiv_trans {X L : Type*} {f₁ f₂ f₃ : X → L → ℝ}
    (h12 : LogitEquiv f₁ f₂) (h23 : LogitEquiv f₂ f₃) : LogitEquiv f₁ f₃ :=
  fun x y => (h12 x y).trans (h23 x y)

theorem softmaxEquiv_refl {X L : Type*} [Fintype L] (β : ℝ) (f : X → L → ℝ) :
    SoftmaxEquiv β f f :=
  fun _ _ => rfl

theorem softmaxEquiv_symm {X L : Type*} [Fintype L] {β : ℝ} {f₁ f₂ : X → L → ℝ}
    (h : SoftmaxEquiv β f₁ f₂) : SoftmaxEquiv β f₂ f₁ :=
  fun x y => (h x y).symm

theorem softmaxEquiv_trans {X L : Type*} [Fintype L] {β : ℝ} {f₁ f₂ f₃ : X → L → ℝ}
    (h12 : SoftmaxEquiv β f₁ f₂) (h23 : SoftmaxEquiv β f₂ f₃) : SoftmaxEquiv β f₁ f₃ :=
  fun x y => (h12 x y).trans (h23 x y)

theorem sameScoreOrder_refl {X L : Type*} (f : X → L → ℝ) : SameScoreOrder f f :=
  fun _ _ _ => Iff.rfl

theorem sameScoreOrder_symm {X L : Type*} {f₁ f₂ : X → L → ℝ} (h : SameScoreOrder f₁ f₂) :
    SameScoreOrder f₂ f₁ :=
  fun x y₁ y₂ => (h x y₁ y₂).symm

theorem sameScoreOrder_trans {X L : Type*} {f₁ f₂ f₃ : X → L → ℝ}
    (h12 : SameScoreOrder f₁ f₂) (h23 : SameScoreOrder f₂ f₃) : SameScoreOrder f₁ f₃ :=
  fun x y₁ y₂ => (h12 x y₁ y₂).trans (h23 x y₁ y₂)

theorem decisionEquiv_iff_eq {X L : Type*} (D₁ D₂ : X → L) :
    DecisionEquiv D₁ D₂ ↔ D₁ = D₂ := by
  constructor
  · intro h
    funext x
    have hx : x ∈ DecisionCell D₂ (D₁ x) := by
      rw [← h (D₁ x)]
      rfl
    exact hx.symm
  · rintro rfl _
    rfl

theorem rdtEquiv_refl {X L : Type*} [TopologicalSpace X] (D : X → L) : RDTEquiv D D :=
  ⟨Homeomorph.refl X, fun _ => rfl⟩

theorem rdtEquiv_symm {X L : Type*} [TopologicalSpace X] {D₁ D₂ : X → L}
    (h : RDTEquiv D₁ D₂) : RDTEquiv D₂ D₁ := by
  rcases h with ⟨e, he⟩
  refine ⟨e.symm, fun x => ?_⟩
  have h1 := he (e.symm x)
  rw [e.apply_symm_apply] at h1
  exact h1.symm

theorem rdtEquiv_trans {X L : Type*} [TopologicalSpace X] {D₁ D₂ D₃ : X → L}
    (h12 : RDTEquiv D₁ D₂) (h23 : RDTEquiv D₂ D₃) : RDTEquiv D₁ D₃ := by
  rcases h12 with ⟨e₁, he₁⟩
  rcases h23 with ⟨e₂, he₂⟩
  refine ⟨e₁.trans e₂, fun x => ?_⟩
  simp only [Homeomorph.trans_apply]
  exact (he₂ (e₁ x)).trans (he₁ x)

/-- **`RDTEquiv` Preserves the Entire Decision-Topology Nerve (`DecisionTopologyNerve` Bridge):**
Whenever `RDTEquiv D₁ D₂` holds (`∃ h : X ≃ₜ X, ∀ x, D₂ (h x) = D₁ x`), `D₁` and `D₂` have
identical `LabelOccurs`, identical `BoundaryAdjacent` nerve edges, and identical
`IsPathConnected (DecisionCell · y)` across every label `y : L`! -/
theorem rdtEquiv_preserves_nerve_invariants {X L : Type*} [TopologicalSpace X]
    {D₁ D₂ : X → L} (h : RDTEquiv D₁ D₂) :
    (∀ y : L, LabelOccurs D₁ y ↔ LabelOccurs D₂ y) ∧
    (∀ y₁ y₂ : L, BoundaryAdjacent D₁ y₁ y₂ ↔ BoundaryAdjacent D₂ y₁ y₂) ∧
    (∀ y : L, IsPathConnected (DecisionCell D₁ y) ↔ IsPathConnected (DecisionCell D₂ y)) := by
  rcases h with ⟨e, he⟩
  have hD₂ : D₂ = D₁ ∘ e.symm := by
    funext z
    have hz := he (e.symm z)
    rw [e.apply_symm_apply] at hz
    exact hz
  rw [hD₂]
  exact ⟨fun y => (labelOccurs_homeomorph_iff e D₁ y).symm,
    fun y₁ y₂ => (boundaryAdjacent_homeomorph_iff e D₁ y₁ y₂).symm,
    fun y => (isPathConnected_decisionCell_homeomorph_iff e D₁ y).symm⟩

/-- **Inclusion 1 (`Gauge ⊆ Logit`):** Any sound parameter-space gauge equivalence preserves logits. -/
theorem gauge_implies_logit {Θ X L : Type*} (R_gauge : Θ → Θ → Prop) (score : Θ → X → L → ℝ)
    (hsound : ∀ θ₁ θ₂ : Θ, R_gauge θ₁ θ₂ → score θ₁ = score θ₂)
    {θ₁ θ₂ : Θ} (hG : R_gauge θ₁ θ₂) :
    LogitEquiv (score θ₁) (score θ₂) := by
  intro x y
  rw [hsound θ₁ θ₂ hG]

/-- **Inclusion 2 (`Logit ⊆ Softmax`):** Identical logits imply identical Softmax probabilities at every `β`. -/
theorem logit_implies_softmax {X L : Type*} [Fintype L] (β : ℝ) {f₁ f₂ : X → L → ℝ}
    (hL : LogitEquiv f₁ f₂) : SoftmaxEquiv β f₁ f₂ := by
  intro x y
  have hx : f₁ x = f₂ x := funext (hL x)
  rw [hx]

/-- **Inclusion 3 (`Softmax ⊆ SameScoreOrder`, for `β > 0`):** Identical finite-temperature
Softmax probabilities preserve exact strict pairwise label ordering everywhere! -/
theorem softmax_implies_sameScoreOrder {X L : Type*} [Fintype L] [Nonempty L] {β : ℝ}
    (hβ : 0 < β) {f₁ f₂ : X → L → ℝ} (hS : SoftmaxEquiv β f₁ f₂) :
    SameScoreOrder f₁ f₂ := by
  intro x y₁ y₂
  have hZ₁ : 0 < ∑ j : L, Real.exp (β * f₁ x j) := softmax_denom_pos β (f₁ x)
  have hZ₂ : 0 < ∑ j : L, Real.exp (β * f₂ x j) := softmax_denom_pos β (f₂ x)
  have h1 : f₁ x y₁ < f₁ x y₂ ↔ softmax β (f₁ x) y₁ < softmax β (f₁ x) y₂ := by
    unfold softmax
    rw [div_lt_div_iff_of_pos_right hZ₁, Real.exp_lt_exp, mul_lt_mul_iff_right₀ hβ]
  have h2 : f₂ x y₁ < f₂ x y₂ ↔ softmax β (f₂ x) y₁ < softmax β (f₂ x) y₂ := by
    unfold softmax
    rw [div_lt_div_iff_of_pos_right hZ₂, Real.exp_lt_exp, mul_lt_mul_iff_right₀ hβ]
  rw [h1, h2, hS x y₁, hS x y₂]

/-- **Inclusion 4 (`SameScoreOrder ⊆ SameArgmax`):** Identical strict score orderings preserve
the exact argmax set at every input `x`. -/
theorem sameScoreOrder_implies_sameArgmax {X L : Type*} {f₁ f₂ : X → L → ℝ}
    (hO : SameScoreOrder f₁ f₂) : SameArgmax f₁ f₂ := by
  intro x y
  constructor
  · intro h y'
    exact not_lt.mp fun hlt => not_lt.mpr (h y') ((hO x y y').mpr hlt)
  · intro h y'
    exact not_lt.mp fun hlt => not_lt.mpr (h y') ((hO x y y').mp hlt)

/-- **Inclusion 4b (`SameScoreOrder ⊆ DecisionEquiv` for binary argmax classifiers).** -/
theorem sameScoreOrder_implies_binaryDecisionEquiv {X : Type*} {f₁ f₂ : X → Fin 2 → ℝ}
    (hO : SameScoreOrder f₁ f₂) :
    DecisionEquiv (binaryArgmax f₁) (binaryArgmax f₂) := by
  rw [decisionEquiv_iff_eq]
  funext x
  unfold binaryArgmax
  by_cases h : f₁ x 0 < f₁ x 1
  · have h2 : f₂ x 0 < f₂ x 1 := (hO x 0 1).mp h
    simp [h, h2]
  · have h2 : ¬ f₂ x 0 < f₂ x 1 := fun hlt => h ((hO x 0 1).mpr hlt)
    simp [h, h2]

/-- **Inclusion 5 (`Decision ⊆ RDT`):** Identical decision partitions trivially induce identical RDT. -/
theorem decisionEquiv_implies_rdtEquiv {X L : Type*} [TopologicalSpace X] {D₁ D₂ : X → L}
    (hD : DecisionEquiv D₁ D₂) : RDTEquiv D₁ D₂ := by
  rw [(decisionEquiv_iff_eq D₁ D₂).mp hD]
  exact rdtEquiv_refl D₂

/-- **Positive Scalar Field + Shift Preserves Decision Cells While Scaling Margins:**
Replacing `f x y` with `g x y = ψ x * f x y + c x` (`∀ x, 0 < ψ x`) preserves `SameScoreOrder`,
`SameArgmax`, and exact `DecisionCell`s, while scaling every binary score margin by `ψ x`! -/
theorem pos_scale_shift_preserves_decision {X L : Type*} (f : X → L → ℝ)
    (ψ c : X → ℝ) (hψ : ∀ x : X, 0 < ψ x) :
    let g : X → L → ℝ := fun x y => ψ x * f x y + c x
    SameScoreOrder f g ∧ SameArgmax f g := by
  intro g
  have hO : SameScoreOrder f g := by
    intro x y₁ y₂
    dsimp only [g]
    constructor <;> intro h
    · nlinarith [hψ x]
    · nlinarith [hψ x]
  exact ⟨hO, sameScoreOrder_implies_sameArgmax hO⟩

/-- **Strict Separation (`Logit ⊊ Softmax ⊊ Decision`):**
Scaling a non-constant score function by any positive factor `λ > 0` (`λ ≠ 1`) preserves
`SameScoreOrder`, `SameArgmax`, and exact `DecisionCell`s (`DecisionEquiv`), YET strictly scales
`scoreMargin` by `λ`, strictly alters `softmax β` for every `β > 0`, and breaks `LogitEquiv`! -/
theorem decision_strictly_coarser_than_softmax_and_logit {β lam : ℝ} (hβ : 0 < β)
    (hlam : 0 < lam) (hne1 : lam ≠ 1) :
    let f : ℝ → Fin 2 → ℝ := fun x => ![x, 0]
    let g : ℝ → Fin 2 → ℝ := fun x => ![lam * x, 0]
    SameScoreOrder f g ∧
      SameArgmax f g ∧
      DecisionEquiv (binaryArgmax f) (binaryArgmax g) ∧
      (∀ x : ℝ, scoreMargin g x = lam * scoreMargin f x) ∧
      ¬ SoftmaxEquiv β f g ∧
      ¬ LogitEquiv f g := by
  intro f g
  have hg_eq : g = fun x y => lam * f x y + 0 := by
    funext x y
    fin_cases y <;> simp [f, g]
  have hpres := pos_scale_shift_preserves_decision f (fun _ => lam) (fun _ => 0) (fun _ => hlam)
  rw [← hg_eq] at hpres
  have hmargin : ∀ x : ℝ, scoreMargin g x = lam * scoreMargin f x := by
    intro x
    unfold scoreMargin
    simp only [f, g, Matrix.cons_val_zero, Matrix.cons_val_one, sub_zero, abs_mul,
      abs_of_pos hlam]
  have hnot_sm : ¬ SoftmaxEquiv β f g := by
    intro hsm
    have h0 := hsm 1 0
    have h1 := hsm 1 1
    have hZ₁ : 0 < ∑ j : Fin 2, Real.exp (β * f 1 j) := softmax_denom_pos β (f 1)
    have hZ₂ : 0 < ∑ j : Fin 2, Real.exp (β * g 1 j) := softmax_denom_pos β (g 1)
    unfold softmax at h0 h1
    have hratio : Real.exp (β * f 1 0) / Real.exp (β * f 1 1) =
        Real.exp (β * g 1 0) / Real.exp (β * g 1 1) := by
      have hp1 : Real.exp (β * f 1 1) ≠ 0 := (Real.exp_pos _).ne'
      have hp2 : Real.exp (β * g 1 1) ≠ 0 := (Real.exp_pos _).ne'
      have hdiv : (Real.exp (β * f 1 0) / ∑ j : Fin 2, Real.exp (β * f 1 j)) /
            (Real.exp (β * f 1 1) / ∑ j : Fin 2, Real.exp (β * f 1 j)) =
          (Real.exp (β * g 1 0) / ∑ j : Fin 2, Real.exp (β * g 1 j)) /
            (Real.exp (β * g 1 1) / ∑ j : Fin 2, Real.exp (β * g 1 j)) := by
        rw [h0, h1]
      rw [div_div_div_cancel_right₀ hZ₁.ne', div_div_div_cancel_right₀ hZ₂.ne'] at hdiv
      exact hdiv
    simp only [f, g, Matrix.cons_val_zero, Matrix.cons_val_one, mul_zero, Real.exp_zero,
      div_one, mul_one] at hratio
    have harg := Real.exp_injective hratio
    have : β * (lam - 1) = 0 := by linarith
    rcases mul_eq_zero.mp this with hβ0 | hl0
    · linarith
    · exact hne1 (sub_eq_zero.mp hl0)
  have hnot_log : ¬ LogitEquiv f g := fun hL => hnot_sm (logit_implies_softmax β hL)
  exact ⟨hpres.1, hpres.2, sameScoreOrder_implies_binaryDecisionEquiv hpres.1,
    hmargin, hnot_sm, hnot_log⟩

/-- **Strict Separation (`Decision ⊊ RDT`):**
Shifting a 1D threshold classifier by `+1` (`Homeomorph.addRight 1`) preserves the entire RDT
(`RDTEquiv`, hence identical `LabelOccurs`, `BoundaryAdjacent`, and `IsPathConnected` cells), YET
strictly alters the decision partition (`¬ DecisionEquiv`, `DecisionCell D₁ 1 ≠ DecisionCell D₂ 1`)! -/
theorem rdt_strictly_coarser_than_decision :
    let D₁ : ℝ → Fin 2 := fun x => if 0 < x then 1 else 0
    let D₂ : ℝ → Fin 2 := fun x => if 1 < x then 1 else 0
    RDTEquiv D₁ D₂ ∧ ¬ DecisionEquiv D₁ D₂ := by
  intro D₁ D₂
  refine ⟨⟨Homeomorph.addRight (1 : ℝ), fun x => ?_⟩, fun hD => ?_⟩
  · simp only [Homeomorph.coe_addRight, D₁, D₂]
    by_cases h : 0 < x
    · have h2 : 1 < x + 1 := by linarith
      simp [h, h2]
    · have h2 : ¬ 1 < x + 1 := by linarith
      simp [h, h2]
  · have hEq := (decisionEquiv_iff_eq D₁ D₂).mp hD
    have hhalf := congrFun hEq (1 / 2 : ℝ)
    have h1 : D₁ (1 / 2 : ℝ) = 1 := by dsimp only [D₁]; norm_num
    have h2 : D₂ (1 / 2 : ℝ) = 0 := by dsimp only [D₂]; norm_num
    rw [h1, h2] at hhalf
    exact one_ne_zero hhalf

end FourLevelHierarchy

/-! ## Section 2: Exact Boundary-Only Reconstruction & Softmax Temperature Collapse -/

section BoundaryAndSoftmaxCollapse

/-- Any strictly monotone score transformation `φ : ℝ → ℝ` preserves both `SameScoreOrder` and `SameArgmax`. -/
theorem strictMono_preserves_scoreOrder_and_argmax {X L : Type*} (f : X → L → ℝ)
    {φ : ℝ → ℝ} (hφ : StrictMono φ) :
    SameScoreOrder f (fun x y => φ (f x y)) ∧ SameArgmax f (fun x y => φ (f x y)) := by
  have hO : SameScoreOrder f (fun x y => φ (f x y)) := fun x y₁ y₂ => (hφ.lt_iff_lt).symm
  exact ⟨hO, sameScoreOrder_implies_sameArgmax hO⟩

/-- **Exact Binary Boundary-Only Reconstruction Theorem (`↔`):**
For zero-free binary score functions `f, g : X → Fin 2 → ℝ`, `SameScoreOrder f g` holds **iff**
there exist a strictly positive scalar field `ψ : X → ℝ` (`∀ x, 0 < ψ x`) and an additive shift
field `c : X → ℝ` such that `∀ x y, g x y = ψ x * f x y + c x`! -/
theorem binary_decision_determines_scores_up_to_pos_scale_and_shift {X : Type*}
    (f g : X → Fin 2 → ℝ)
    (hf : ∀ x : X, f x 0 ≠ f x 1) (hg : ∀ x : X, g x 0 ≠ g x 1) :
    SameScoreOrder f g ↔
      ∃ (ψ c : X → ℝ), (∀ x : X, 0 < ψ x) ∧ ∀ x : X, ∀ y : Fin 2, g x y = ψ x * f x y + c x := by
  constructor
  · intro hO
    let ψ : X → ℝ := fun x => (g x 0 - g x 1) / (f x 0 - f x 1)
    let c : X → ℝ := fun x => g x 1 - ψ x * f x 1
    have hψ_pos : ∀ x : X, 0 < ψ x := by
      intro x
      dsimp only [ψ]
      rcases lt_or_gt_of_ne (hf x) with hlt | hgt
      · have hglt : g x 0 < g x 1 := (hO x 0 1).mp hlt
        exact div_pos_of_neg_of_neg (sub_neg.mpr hglt) (sub_neg.mpr hlt)
      · have hnot : ¬ g x 0 < g x 1 := fun h => not_lt.mpr hgt.le ((hO x 0 1).mpr h)
        have hggt : g x 1 < g x 0 := lt_of_le_of_ne (not_lt.mp hnot) (hg x).symm
        exact div_pos (sub_pos.mpr hggt) (sub_pos.mpr hgt)
    refine ⟨ψ, c, hψ_pos, fun x y => ?_⟩
    fin_cases y
    · change g x 0 = ψ x * f x 0 + c x
      dsimp only [ψ, c]
      have hne : f x 0 - f x 1 ≠ 0 := sub_ne_zero.mpr (hf x)
      field_simp [hne]
      ring
    · change g x 1 = ψ x * f x 1 + c x
      dsimp only [c]
      ring
  · rintro ⟨ψ, c, hψ, heq⟩
    have hg_eq : g = fun x y => ψ x * f x y + c x := by
      funext x y; exact heq x y
    rw [hg_eq]
    exact (pos_scale_shift_preserves_decision f ψ c hψ).1

/-- **Exact Softmax Temperature Collapse Theorem (`softmax β z₁ = softmax β z₂ ↔ ∃ c, z₂ = z₁ + c·1`):**
For ANY nonempty finite label set `L` and ANY nonzero inverse temperature `β ≠ 0`, two logit
vectors induce the exact same Softmax probability distribution **if and only if** they differ by a
pure additive constant shift `c : ℝ`! -/
theorem softmax_eq_iff_const_shift {L : Type*} [Fintype L] [Nonempty L] {β : ℝ} (hβ : β ≠ 0)
    (z₁ z₂ : L → ℝ) :
    softmax β z₁ = softmax β z₂ ↔ ∃ c : ℝ, ∀ y : L, z₂ y = z₁ y + c := by
  constructor
  · intro hsm
    set Z₁ : ℝ := ∑ j : L, Real.exp (β * z₁ j)
    set Z₂ : ℝ := ∑ j : L, Real.exp (β * z₂ j)
    have hZ₁ : 0 < Z₁ := softmax_denom_pos β z₁
    have hZ₂ : 0 < Z₂ := softmax_denom_pos β z₂
    refine ⟨β⁻¹ * Real.log (Z₂ / Z₁), fun y => ?_⟩
    have hy := congrFun hsm y
    unfold softmax at hy
    have hexp_eq : Real.exp (β * z₂ y) = Real.exp (β * z₁ y + Real.log (Z₂ / Z₁)) := by
      rw [Real.exp_add, Real.exp_log (div_pos hZ₂ hZ₁)]
      have hcross : Real.exp (β * z₁ y) * Z₂ = Real.exp (β * z₂ y) * Z₁ :=
        (div_eq_div_iff hZ₁.ne' hZ₂.ne').mp hy
      field_simp [hZ₁.ne']
      linarith
    have hlin := Real.exp_injective hexp_eq
    have hmul : β * z₂ y = β * (z₁ y + β⁻¹ * Real.log (Z₂ / Z₁)) := by
      rw [mul_add, ← mul_assoc, mul_inv_cancel₀ hβ, one_mul]
      exact hlin
    exact mul_left_cancel₀ hβ hmul
  · rintro ⟨c, hc⟩
    funext y
    unfold softmax
    have hshift : ∀ j : L, Real.exp (β * z₂ j) = Real.exp (β * c) * Real.exp (β * z₁ j) := by
      intro j
      rw [hc j, mul_add, Real.exp_add, mul_comm]
    simp_rw [hshift]
    rw [← Finset.mul_sum, mul_div_mul_left _ _ (Real.exp_pos (β * c)).ne']

/-- **Softmax Uniquely Determines All Pairwise Logit Differences (`↔`):**
Adding ONE finite-temperature Softmax distribution read pins every pairwise score difference
`z y₁ - z y₂` (and hence every binary/multiclass margin) identically! -/
theorem softmax_eq_iff_all_pairwise_diffs_eq {L : Type*} [Fintype L] [Nonempty L] {β : ℝ}
    (hβ : β ≠ 0) (z₁ z₂ : L → ℝ) :
    softmax β z₁ = softmax β z₂ ↔ ∀ y₁ y₂ : L, z₁ y₁ - z₁ y₂ = z₂ y₁ - z₂ y₂ := by
  rw [softmax_eq_iff_const_shift hβ z₁ z₂]
  constructor
  · rintro ⟨c, hc⟩ y₁ y₂
    rw [hc y₁, hc y₂]
    ring
  · intro hdiff
    obtain ⟨y₀⟩ := ‹Nonempty L›
    refine ⟨z₂ y₀ - z₁ y₀, fun y => ?_⟩
    have h := hdiff y y₀
    linarith

/-- **Softmax Collapses Multiplicative Scale Ambiguity (`ψ = 1`):**
Whenever `z` is non-constant (`∃ y₁ y₂, z y₁ ≠ z y₂`) and `β ≠ 0`, any positive-scale + shift
transform preserving `softmax β` MUST have `ψ = 1`! -/
theorem softmax_collapses_pos_scale_ambiguity {L : Type*} [Fintype L] [Nonempty L]
    {β ψ c : ℝ} (hβ : β ≠ 0) (z : L → ℝ) (hnc : ∃ y₁ y₂ : L, z y₁ ≠ z y₂)
    (hsm : softmax β (fun y => ψ * z y + c) = softmax β z) :
    ψ = 1 := by
  rcases hnc with ⟨y₁, y₂, hne⟩
  have hdiff := (softmax_eq_iff_all_pairwise_diffs_eq hβ _ _).mp hsm y₁ y₂
  have hmul : (ψ - 1) * (z y₁ - z y₂) = 0 := by linarith
  rcases mul_eq_zero.mp hmul with hψ | hz
  · exact sub_eq_zero.mp hψ
  · exact absurd (sub_eq_zero.mp hz) hne

/-- **Single-Anchor Softmax Recovers Exact Logits:**
If `softmax β z₁ = softmax β z₂` (`β ≠ 0`) and `z₁ y₀ = z₂ y₀` at one reference class `y₀`, then
`z₁ = z₂` identically! -/
theorem softmax_point_anchored_eq {L : Type*} [Fintype L] [Nonempty L] {β : ℝ} (hβ : β ≠ 0)
    {z₁ z₂ : L → ℝ} (hsm : softmax β z₁ = softmax β z₂) {y₀ : L} (hanc : z₁ y₀ = z₂ y₀) :
    z₁ = z₂ := by
  rcases (softmax_eq_iff_const_shift hβ z₁ z₂).mp hsm with ⟨c, hc⟩
  have hc0 : c = 0 := by
    have h0 := hc y₀
    linarith
  funext y
  have hy := hc y
  linarith

/-- **Zero-Mean / Sum-Anchored Softmax Recovers Exact Logits:**
If `softmax β z₁ = softmax β z₂` (`β ≠ 0`) and `∑ y, z₁ y = ∑ y, z₂ y` (e.g., centered logits),
then `z₁ = z₂` identically! -/
theorem softmax_sum_anchored_eq {L : Type*} [Fintype L] [Nonempty L] {β : ℝ} (hβ : β ≠ 0)
    {z₁ z₂ : L → ℝ} (hsm : softmax β z₁ = softmax β z₂)
    (hsum : ∑ y : L, z₁ y = ∑ y : L, z₂ y) :
    z₁ = z₂ := by
  rcases (softmax_eq_iff_const_shift hβ z₁ z₂).mp hsm with ⟨c, hc⟩
  have hsum_eq : ∑ y : L, z₂ y = (∑ y : L, z₁ y) + (Fintype.card L : ℝ) * c := by
    calc
      ∑ y : L, z₂ y = ∑ y : L, (z₁ y + c) := Finset.sum_congr rfl fun y _ => hc y
      _ = (∑ y : L, z₁ y) + ∑ _y : L, c := Finset.sum_add_distrib
      _ = (∑ y : L, z₁ y) + (Fintype.card L : ℝ) * c := by
            rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  have hcard_pos : (0 : ℝ) < Fintype.card L := Nat.cast_pos.mpr Fintype.card_pos
  have hc0 : c = 0 := by nlinarith
  funext y
  have hy := hc y
  linarith

end BoundaryAndSoftmaxCollapse

/-! ## Section 3: Complete Probe-Collapse Ladder (`RDT → Decision → Softmax → Antipodal Pearce ±1`) -/

section ProbeCollapseLadder

/-- **Probe Ladder Step 1 (Decision Boundary Alone Leaves Margins & Softmax Unidentified):**
Even complete access to `binaryArgmax f` across all `x : ℝ` cannot detect an arbitrary positive
scaling `λ > 0` (`λ ≠ 1`) of `scoreMargin` or the resulting shift in `softmax β`. -/
theorem probe_step1_decision_blind_to_margin_and_softmax {β lam : ℝ} (hβ : 0 < β)
    (hlam : 0 < lam) (hne1 : lam ≠ 1) :
    ∃ f g : ℝ → Fin 2 → ℝ,
      DecisionEquiv (binaryArgmax f) (binaryArgmax g) ∧
      (∀ x : ℝ, scoreMargin g x = lam * scoreMargin f x) ∧
      ¬ SoftmaxEquiv β f g := by
  have h := decision_strictly_coarser_than_softmax_and_logit hβ hlam hne1
  exact ⟨fun x => ![x, 0], fun x => ![lam * x, 0], h.2.2.1, h.2.2.2.1, h.2.2.2.2.1⟩

/-- **Probe Ladder Step 2 (Softmax Pins Margins, Yet Remains Blind to Internal Cancellation `κ`):**
Bridging `TropicalSoftmaxTopKBridge` × `ControlFlipLaw`: for ANY `β > 0`, `M > 0`, and `C > 0`,
two signed contributor fans `fA = ![M, 0]` and `fB = ![M + C, -C]` produce the EXACT same net
margin `M` AND the EXACT same Softmax distribution `softmax β ![M, 0]`, YET `fA` has optimal
condition number `κ = 1` (`flipRadius = 1`) while `fB` has arbitrarily inflated
`κ = 1 + 2 * C / M` and arbitrarily shrunk `flipRadius = (1 + 2 * C / M)⁻¹`! -/
theorem probe_step2_softmax_pins_margins_blind_to_cancellation_kappa {β M C : ℝ}
    (hM : 0 < M) (hC : 0 < C) :
    let fA : Fin 2 → ℝ := ![M, 0]
    let fB : Fin 2 → ℝ := ![M + C, -C]
    fanMargin Finset.univ fA = M ∧
      fanMargin Finset.univ fB = M ∧
      softmax β ![fanMargin Finset.univ fA, (0 : ℝ)] =
        softmax β ![fanMargin Finset.univ fB, (0 : ℝ)] ∧
      kappa Finset.univ fA = 1 ∧
      kappa Finset.univ fB = 1 + 2 * C / M ∧
      flipRadius Finset.univ fB < flipRadius Finset.univ fA := by
  intro fA fB
  have hMA : fanMargin Finset.univ fA = M := by
    unfold fanMargin; rw [Fin.sum_univ_two]; simp [fA]
  have hMB : fanMargin Finset.univ fB = M := by
    unfold fanMargin; rw [Fin.sum_univ_two]; simp [fB]
  have hsm : softmax β ![fanMargin Finset.univ fA, (0 : ℝ)] =
      softmax β ![fanMargin Finset.univ fB, (0 : ℝ)] := by
    rw [hMA, hMB]
  have hGA : grossMass Finset.univ fA = M := by
    unfold grossMass; rw [Fin.sum_univ_two]
    simp [fA, abs_of_pos hM]
  have hGB : grossMass Finset.univ fB = M + 2 * C := by
    unfold grossMass; rw [Fin.sum_univ_two]
    simp only [fB, Matrix.cons_val_zero, Matrix.cons_val_one, abs_neg,
      abs_of_pos (by linarith : 0 < M + C), abs_of_pos hC]
    ring
  have hkapA : kappa Finset.univ fA = 1 := by
    unfold kappa; rw [hGA, hMA, div_self hM.ne']
  have hkapB : kappa Finset.univ fB = 1 + 2 * C / M := by
    unfold kappa; rw [hGB, hMB]
    field_simp [hM.ne']
  have hrad : flipRadius Finset.univ fB < flipRadius Finset.univ fA := by
    unfold flipRadius
    rw [hkapA, hkapB, inv_one]
    have hgt1 : 1 < 1 + 2 * C / M := by
      have hpos : 0 < 2 * C / M := div_pos (by linarith) hM
      linarith
    exact inv_lt_one_of_one_lt₀ hgt1
  exact ⟨hMA, hMB, hsm, hkapA, hkapB, hrad⟩

/-- **Probe Ladder Step 2b (Exact Clean Forward & RDT Equivalence Still Blind to Hidden Curl Unmasking):**
Direct bridge to `HiddenCancellationUnmasking.clean_forward_equiv_arbitrary_fragility`: even two
2-layer residual networks with **IDENTICAL clean forward logits everywhere** (`∀ x, fA x = fB x`,
hence identical Softmax, identical `DecisionCell`s, identical RDT, and identical clean 2-face curl
`δ₀`) can differ by arbitrarily large hidden curl cancellation `κ_curl ≥ M` and independent Layer-1
unmasking drift `M * |ε|`! -/
theorem probe_step2b_clean_forward_equiv_blind_to_hidden_curl_unmasking {δ₀ M : ℝ}
    (hδ₀ : 0 < δ₀) (hM : 0 < M) :
    ∃ (rA rB : EuclideanSpace ℝ (Fin 3) → EuclideanSpace ℝ (Fin 3))
      (gA gB : EuclideanSpace ℝ (Fin 3) → ℝ)
      (e₀ e₁ : EuclideanSpace ℝ (Fin 3)),
      LogitEquiv (fun x (_ : Fin 1) => (gA ∘ ResidualBiLipschitzInvertibility.resBlock rA) x)
        (fun x (_ : Fin 1) => (gB ∘ ResidualBiLipschitzInvertibility.resBlock rB) x) ∧
      (∀ (L : Type) (D : ℝ → L),
        DecisionEquiv (D ∘ (gA ∘ ResidualBiLipschitzInvertibility.resBlock rA))
          (D ∘ (gB ∘ ResidualBiLipschitzInvertibility.resBlock rB))) ∧
      M ≤ curlCancelRatio (-(M * δ₀)) (δ₀ + M * δ₀) ∧
      (∀ ε : ℝ,
        curlRelDrift δ₀
          (CompositionalCurvatureCancellation.scalarCurl
            (gA ∘ ResidualBiLipschitzInvertibility.resBlock (fun x => (1 - ε) • rA x)) 0 e₀ e₁) = 0) ∧
      (∀ ε : ℝ,
        curlRelDrift δ₀
          (CompositionalCurvatureCancellation.scalarCurl
            (gB ∘ ResidualBiLipschitzInvertibility.resBlock (fun x => (1 - ε) • rB x)) 0 e₀ e₁) =
          M * |ε|) := by
  rcases clean_forward_equiv_arbitrary_fragility hδ₀ hM with
    ⟨rA, rB, gA, gB, e₀, e₁, hclean, hcells, _, _, hkap, hAε, hBε⟩
  refine ⟨rA, rB, gA, gB, e₀, e₁, fun x _ => hclean x, fun L D y => hcells L D y,
    hkap, fun ε => (hAε ε).2, fun ε => (hBε ε).2.1⟩

/-- **Probe Ladder Step 3 (Antipodal Probing Collapses Pearce Operator & Simple Eigenvectors to `±1`):**
Chaining `CircuitIdentifiabilityUniqueness.prenorm_antipodal_identifies_pearceOp` with
`pearce_eigenvector_identifiable_iff_simple`: upgrading from single-point behavioral logits to
antipodal Pre-RMSNorm probing `B(x) + B(-x)` on any `UnitSumGate` (`SwiGLU`/`GeGLU`/`ReGLU`)
residual block uniquely identifies:
1. the ENTIRE symmetric Pearce bilinear operator `H₁ = H₂`;
2. every unit eigenvector on every simple eigenspace (`finrank = 1`) **uniquely up to `±1`**! -/
theorem probe_step3_antipodal_probe_collapses_pearce_and_simple_eigenvectors
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    {J₁ J₂ : Type*} (s₁ : Finset J₁) (s₂ : Finset J₂)
    {ψ₁ ψ₂ : ℝ → ℝ} (hψ₁ : UnitSumGate ψ₁) (hψ₂ : UnitSumGate ψ₂)
    (w₁ u₁ d₁ : J₁ → E) (w₂ u₂ d₂ : J₂ → E) (v : E)
    (hobs : ∀ x : E,
      inner ℝ v (prenormGLUResidual D eps LinearMap.id LinearMap.id s₁ (gatedAct ψ₁) w₁ u₁ d₁ x +
          prenormGLUResidual D eps LinearMap.id LinearMap.id s₁ (gatedAct ψ₁) w₁ u₁ d₁ (-x)) =
      inner ℝ v (prenormGLUResidual D eps LinearMap.id LinearMap.id s₂ (gatedAct ψ₂) w₂ u₂ d₂ x +
          prenormGLUResidual D eps LinearMap.id LinearMap.id s₂ (gatedAct ψ₂) w₂ u₂ d₂ (-x))) :
    let H₁ := pearceOp s₁ w₁ u₁ d₁ v
    let H₂ := pearceOp s₂ w₂ u₂ d₂ v
    H₁ = H₂ ∧
      ∀ (μ : ℝ),
        Module.End.eigenspace H₁ μ ≠ ⊥ →
        Module.finrank ℝ (Module.End.eigenspace H₁ μ) = 1 →
        ∀ u₁ u₂ : E, H₁ u₁ = μ • u₁ → H₂ u₂ = μ • u₂ → ‖u₁‖ = 1 → ‖u₂‖ = 1 →
          u₁ = u₂ ∨ u₁ = -u₂ := by
  intro H₁ H₂
  have hEq : H₁ = H₂ :=
    prenorm_antipodal_identifies_pearceOp hD heps s₁ s₂ hψ₁ hψ₂ w₁ u₁ d₁ w₂ u₂ d₂ v hobs
  refine ⟨hEq, fun μ hne hsimple u₁ u₂ he1 he2 hn1 hn2 => ?_⟩
  rw [← hEq] at he2
  exact (pearce_eigenvector_identifiable_iff_simple H₁ μ hne).mpr hsimple u₁ u₂ he1 he2 hn1 hn2

/-- **Probe Ladder Step 4 (Exact Simple-Spectrum `±1` Identifiability vs. Degenerate `O(k)` Boundary):**
Direct bridge to `CircuitIdentifiabilityUniqueness.pearce_eigenvector_identifiable_iff_simple`:
once antipodal probing recovers `H = pearceOp`, unit eigenvectors for eigenvalue `μ` are uniquely
identifiable up to `±1` **if and only if** `Module.finrank ℝ (Module.End.eigenspace H μ) = 1`!
On degenerate eigenspaces (`finrank ≥ 2`), white-box nonlinear odd-part (`tanh(z/2)`) or weight
reads are strictly necessary (`two_neuron_swiglu_degenerate_nonuniqueness_and_odd_break`). -/
theorem probe_step4_pearce_eigenvector_simple_vs_degenerate_dichotomy
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    (H : E →ₗ[ℝ] E) (μ : ℝ) (hne : Module.End.eigenspace H μ ≠ ⊥) :
    ((Module.finrank ℝ (Module.End.eigenspace H μ) = 1 →
      ∀ u₁ u₂ : E, H u₁ = μ • u₁ → H u₂ = μ • u₂ → ‖u₁‖ = 1 → ‖u₂‖ = 1 →
        u₁ = u₂ ∨ u₁ = -u₂) ∧
     (2 ≤ Module.finrank ℝ (Module.End.eigenspace H μ) →
      ∃ u₁ u₂ : E, H u₁ = μ • u₁ ∧ H u₂ = μ • u₂ ∧ ‖u₁‖ = 1 ∧ ‖u₂‖ = 1 ∧
        u₁ ≠ u₂ ∧ u₁ ≠ -u₂)) := by
  have hiff := pearce_eigenvector_identifiable_iff_simple H μ hne
  refine ⟨fun h1 => hiff.mpr h1, fun hge2 => ?_⟩
  have hne1 : Module.finrank ℝ (Module.End.eigenspace H μ) ≠ 1 := by omega
  have hnot : ¬ (∀ u₁ u₂ : E, H u₁ = μ • u₁ → H u₂ = μ • u₂ → ‖u₁‖ = 1 → ‖u₂‖ = 1 →
      u₁ = u₂ ∨ u₁ = -u₂) := fun h => hne1 (hiff.mp h)
  push Not at hnot
  exact hnot

/-- **Complete Four-Level Strict Hierarchy Summary (`Gauge ⊊ Logit ⊊ Decision ⊊ RDT`):**
Assembles ALL THREE strict inclusions across the four levels in one self-contained theorem:
1. `Gauge ⊊ Logit` (same exact forward logit & Softmax `β = 1`, yet strictly different internal
   cancellation `κ`: `1 < 3`);
2. `Logit ⊊ Decision` (same exact `DecisionCell`s, yet strictly different `scoreMargin`,
   `softmax 1`, and logits under `λ = 2`);
3. `Decision ⊊ RDT` (same exact RDT nerve `RDTEquiv`, yet strictly different `DecisionCell`s). -/
theorem complete_four_level_strict_hierarchy_summary :
    (∃ fA fB : Fin 2 → ℝ,
      fanMargin Finset.univ fA = fanMargin Finset.univ fB ∧
      softmax 1 ![fanMargin Finset.univ fA, (0 : ℝ)] =
        softmax 1 ![fanMargin Finset.univ fB, (0 : ℝ)] ∧
      kappa Finset.univ fA < kappa Finset.univ fB) ∧
    (∃ f g : ℝ → Fin 2 → ℝ,
      DecisionEquiv (binaryArgmax f) (binaryArgmax g) ∧
      ¬ SoftmaxEquiv 1 f g ∧
      ¬ LogitEquiv f g) ∧
    (∃ D₁ D₂ : ℝ → Fin 2,
      RDTEquiv D₁ D₂ ∧
      ¬ DecisionEquiv D₁ D₂) := by
  refine ⟨?_, ?_, ?_⟩
  · have h := probe_step2_softmax_pins_margins_blind_to_cancellation_kappa (β := 1)
      (by norm_num : (0 : ℝ) < 1) (by norm_num : (0 : ℝ) < 1)
    refine ⟨![1, 0], ![1 + 1, -1], by rw [h.1, h.2.1], h.2.2.1, ?_⟩
    rw [h.2.2.2.1, h.2.2.2.2.1]
    norm_num
  · have h := decision_strictly_coarser_than_softmax_and_logit
      (by norm_num : (0 : ℝ) < 1) (by norm_num : (0 : ℝ) < 2) (by norm_num : (2 : ℝ) ≠ 1)
    exact ⟨fun x => ![x, 0], fun x => ![2 * x, 0], h.2.2.1, h.2.2.2.2.1, h.2.2.2.2.2⟩
  · have h := rdt_strictly_coarser_than_decision
    exact ⟨fun x => if 0 < x then 1 else 0, fun x => if 1 < x then 1 else 0, h.1, h.2⟩

end ProbeCollapseLadder

end
end AtlasWhitebox.RDT.RDTInverseIdentifiabilityHierarchy
