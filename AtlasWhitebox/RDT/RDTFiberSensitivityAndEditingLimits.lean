import Mathlib
import AtlasWhitebox.RDT.RDTInverseIdentifiabilityHierarchy
import SequenceOptim.Training.TrainingRDTBifurcationBarriers
import AtlasWhitebox.Editing.IndefiniteNullConeControl
import SequenceOptim.Editing.LoRAMergedCircuitInvariance

/-!
# RDT Fiber Sensitivity & Weight-Editing Limits: Minimal-Norm Boundary Lower Bounds, Collateral-Constrained `1 / sin θ` Overhead, Impossible-Edit Cones & Unbounded Decision-Fiber Divergence

Machine-checked, `0 sorry` Round 8 Frontier #5 formalization (`#558`) uniting
`RDTInverseIdentifiabilityHierarchy`, `TrainingRDTBifurcationBarriers`,
`IndefiniteNullConeControl`, and `LoRAMergedCircuitInvariance`:

1. **Section 1 — Minimal-Norm Weight-Edit Lower Bounds to Cross an RDT Boundary & Tight Linear Attainment:**
   - **`minEditLowerBound_decision_flip`** & **`minEditNorm_decision_flip`**: for ANY `L_θ`-Lipschitz
     parameterized classifier `f : Θ → X → Fin C → ℝ` with margin `η > 0` at `(θ₀, x)`, ANY edit
     `θ` (or `θ₀ + Δθ`) exiting `strictWinnerSet f θ c₀` MUST satisfy **`η / (2 * L_θ) ≤ dist θ θ₀`**
     (`η / (2 * L_θ) ≤ ‖Δθ‖`).
   - **`minEditLowerBound_cech_nerve_change`** & **`minEditNorm_cech_nerve_change`**: contrapositive
     bridge to `TrainingRDTBifurcationBarriers.lipschitz_parameter_basin_nerve_constancy` proving
     `η₀ / (2 * L_θ) ≤ dist θ θ₀` (`≤ ‖Δθ‖`) for ANY parameter edit that alters EITHER ANY
     restricted strict decision cell OR ANY finite Čech decision nerve simplex on `K`.
   - **`linearMinEditNorm`**, **`linear_edit_lower_bound`**, **`linear_edit_tight_attainment`**, and
     **`twoClass_linear_edit_exact_half_margin`**: exact rank-1 orthogonal projection attainment
     showing both single-weight `‖Δw*‖ = η / ‖x‖` AND symmetric 2-class `max ‖Δw₀*‖ ‖Δw₁*‖ = η / (2 ‖x‖)`
     attain the universal Lipschitz lower bound with **exact equality**!

2. **Section 2 — Collateral-Constrained Editing Efficiency (`1 / sin θ`), Indefinite Pearce / LoRA Firewall Gap & Impossible-Edit Wall:**
   - **`orthComponent`**, **`sinAngle`**, `orthComponent_inner_protected_zero`,
     `orthComponent_inner_target_eq_norm_sq`, `orthComponent_norm_le_target`, `sinAngle_le_one`.
   - **`collateral_constrained_edit_lower_bound_and_attainment`**: ANY zero-collateral edit
     (`⟨Δw, x_p⟩ = 0`) achieving target shift `|⟨Δw, x_t⟩| ≥ δ` obeys
     **`‖Δw‖ ≥ δ / ‖x_⊥‖ = (δ / ‖x_t‖) / sin θ`**, attained with exact equality by
     `Δw* = (δ / ‖x_⊥‖²) • x_⊥`, yielding exact collateral-overhead ratio **`1 / sin θ ≥ 1`**!
   - **`lora_firewall_zero_collateral_and_leakage_dichotomy`** (`LoRAMergedCircuitInvariance` bridge):
     exact zero linear + Pearce bilinear collateral when `v ∈ ker(Bᵀ)` vs. exact nonzero leakage
     `|scale| * |⟨Bᵀ v, A x⟩|` whenever `Bᵀ v` pairs non-trivially with `A x`.
   - **`pearce_null_cone_zero_collateral_edit_efficiency`** (`IndefiniteNullConeControl` bridge):
     exact norm cost `‖Δx‖ ≤ (δ / ‖w_safe‖) √(1 + |⟨s₀, H s₀⟩| / |⟨u, H u⟩|)` for zero-linear +
     zero-quadratic-collateral indefinite Pearce steering!
   - **`impossible_edit_in_protected_span`** & **`impossible_suppression_in_protected_positive_cone`**:
     exact **Impossible-Edit Wall** proving no zero-collateral edit can move a target in the linear
     span of protected contrasts, and no non-degrading edit can reduce or suppress a target lying
     in the protected positive cone `{∑ c_j x_p(j) | c_j ≥ 0}`!

3. **Section 3 — RDT-Fiber Stability Divergence (`DecisionEquiv` Unbounded Diameter vs. `SoftmaxEquiv` Rigid Floor):**
   - `linBinaryScore`, `linearMinEditNorm_pos_smul`, `linear_pos_scale_same_decision_and_rdt_fiber`.
   - **`decision_and_rdt_fiber_unbounded_edit_divergence`** & **`decision_fiber_arbitrarily_fragile_and_hard`**:
     wired directly to `RDTInverseIdentifiabilityHierarchy` (`DecisionEquiv`, `RDTEquiv`), proving
     that for EVERY ratio `M > 0` (and every `ε > 0, R > 0`), two parameterizations lying inside
     the **EXACT SAME `DecisionEquiv` AND `RDTEquiv` fiber** can have minimal-norm edit distance
     ratio **`d_edit(w₁, x) / d_edit(w₂, x) = M`** (unbounded `(0, +∞)` sensitivity diameter)!
   - **`softmax_fiber_pins_linear_edit_floor`** & **`fiber_editing_sensitivity_dichotomy`**:
     contrasts `DecisionEquiv` / `RDTEquiv` against `SoftmaxEquiv β` (`β ≠ 0`), proving via
     `RDTInverseIdentifiabilityHierarchy.softmax_eq_iff_all_pairwise_diffs_eq` that Softmax
     equivalence **rigidly locks** the minimal-norm 2-class edit floor identically across the entire
     Softmax fiber!

## Literature Attribution (`#558`, live-verified in `#559` §30)

- **Minimal-norm margin/editing robustness & linear concept erasure (`CONVERGENT_PRIOR_ART`):**
  - M. Hein & M. Andriushchenko (NeurIPS 2017, `arXiv:1705.08475`, *Formal Guarantees on the
    Robustness of a Classifier against Adversarial Manipulation*);
  - K. Meng, D. Bau, A. Andonian & Y. Belinkov (NeurIPS 2022, `arXiv:2202.05262`, *Locating and
    Editing Factual Associations in GPT / ROME*);
  - K. Meng, A. S. Sharma, A. Andonian, Y. Belinkov & D. Bau (ICLR 2023, `arXiv:2210.07229`,
    *Mass-Editing Memory in a Transformer / MEMIT*);
  - N. Belrose, D. Schneider-Joseph, S. Ravfogel, R. Cotterell, E. Raff & S. Biderman (NeurIPS
    2023, `arXiv:2306.03819`, *LEACE: Perfect linear concept erasure in closed form*).
- **ATLAS Lean 4 Contribution (`CONVERGENT_PRIOR_ART` → `GENUINELY_NOVEL` in Lean 4):**
  First `0 sorry` Lean 4 unification uniting universal `η / (2 L_θ)` Čech-nerve weight-edit lower
  bounds with tight rank-1 linear attainment, exact `1 / sin θ` collateral-constrained editing
  overhead paired with indefinite Pearce null-cone & `ker(Bᵀ)` LoRA firewalls and the protected
  positive-cone Impossible-Edit Wall, and the **RDT-Fiber Stability Divergence Dichotomy** showing
  unbounded `d_edit(w₁) / d_edit(w₂) = M` divergence inside `DecisionEquiv` / `RDTEquiv` fibers
  contrasted with exact edit-floor rigidity inside `SoftmaxEquiv` fibers.

Extent: pure `NO DATA` / `law` (arbitrary pseudometric/normed parameter spaces `Θ`, arbitrary real
inner-product spaces `E`, arbitrary class counts `C`, arbitrary finite protected sets `s`, and
symbolic scalars `η, L_θ, δ, M, β`; zero stored weights or empirical fixtures).
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.RDTFiberSensitivityAndEditingLimits

open scoped BigOperators
open Finset Matrix
open AtlasWhitebox.RDT.RDTInverseIdentifiabilityHierarchy
open SequenceOptim.Training.TrainingRDTBifurcationBarriers
open VerificationKernel.Foundations.Editing.IndefiniteNullConeControl
open AtlasWhitebox.Editing.IndefiniteNullConeControl
open SequenceOptim.Editing.LoRAMergedCircuitInvariance
open AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness
open AtlasWhitebox.Editing.SteeringVectorExactGeometry
open AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge

noncomputable section

/-! ## Section 1: Minimal-Norm Weight-Edit Lower Bounds & Tight Linear Attainment -/

section MinEditLowerBounds

/-- **Minimal-Distance Parameter-Edit Lower Bound to Flip a Pointwise Strict Winner:**
if `f : Θ → X → Fin C → ℝ` has margin `η > 0` for class `c₀` at `(θ₀, x)` and is `L_θ`-Lipschitz
in `θ` at `x` (`L_θ > 0`), then ANY parameter `θ` exiting `strictWinnerSet f θ c₀` must satisfy
`η / (2 * L_θ) ≤ dist θ θ₀`! -/
theorem minEditLowerBound_decision_flip {Θ X : Type*} [PseudoMetricSpace Θ] {C : ℕ}
    (f : Θ → X → Fin C → ℝ) (θ₀ θ : Θ) (x : X) (c₀ : Fin C) {η L_θ : ℝ}
    (hL : 0 < L_θ)
    (hm : ∀ j : Fin C, j ≠ c₀ → η ≤ f θ₀ x c₀ - f θ₀ x j)
    (hLip : ∀ c : Fin C, |f θ x c - f θ₀ x c| ≤ L_θ * dist θ θ₀)
    (hflip : x ∉ strictWinnerSet f θ c₀) :
    η / (2 * L_θ) ≤ dist θ θ₀ := by
  by_contra hlt
  push Not at hlt
  have hwin : x ∈ strictWinnerSet f θ c₀ := by
    intro j hj
    have hgap : η ≤ f θ₀ x c₀ - f θ₀ x j := hm j hj
    have hmul : L_θ * dist θ θ₀ < η / 2 := by
      have h1 : L_θ * dist θ θ₀ < L_θ * (η / (2 * L_θ)) := mul_lt_mul_of_pos_left hlt hL
      have h2 : L_θ * (η / (2 * L_θ)) = η / 2 := by field_simp [hL.ne']
      linarith
    have hc₀ := abs_lt.mp (lt_of_le_of_lt (hLip c₀) hmul)
    have hj' := abs_lt.mp (lt_of_le_of_lt (hLip j) hmul)
    linarith
  exact hflip hwin

/-- **Normed-Space Minimal-Norm Weight-Edit Lower Bound (`η / (2 L_θ) ≤ ‖Δθ‖`):**
specialization of `minEditLowerBound_decision_flip` to additive weight edits `θ₀ ↦ θ₀ + Δθ`. -/
theorem minEditNorm_decision_flip {Θ X : Type*} [SeminormedAddCommGroup Θ] {C : ℕ}
    (f : Θ → X → Fin C → ℝ) (θ₀ Δθ : Θ) (x : X) (c₀ : Fin C) {η L_θ : ℝ}
    (hL : 0 < L_θ)
    (hm : ∀ j : Fin C, j ≠ c₀ → η ≤ f θ₀ x c₀ - f θ₀ x j)
    (hLip : ∀ c : Fin C, |f (θ₀ + Δθ) x c - f θ₀ x c| ≤ L_θ * ‖Δθ‖)
    (hflip : x ∉ strictWinnerSet f (θ₀ + Δθ) c₀) :
    η / (2 * L_θ) ≤ ‖Δθ‖ := by
  have hdist : dist (θ₀ + Δθ) θ₀ = ‖Δθ‖ := by
    rw [dist_eq_norm, add_sub_cancel_left]
  rw [← hdist]
  refine minEditLowerBound_decision_flip f θ₀ (θ₀ + Δθ) x c₀ hL hm ?_ hflip
  intro c
  rw [hdist]
  exact hLip c

/-- **Minimal-Distance Parameter-Edit Lower Bound to Alter ANY Decision Cell or Čech Nerve Simplex:**
contrapositive bridge to `TrainingRDTBifurcationBarriers.lipschitz_parameter_basin_nerve_constancy`:
if `f` has uniform margin `η₀ > 0` on `K` at `θ₀` and is uniformly `L_θ`-Lipschitz in `θ` on `K`,
then ANY parameter `θ` altering any restricted strict decision cell OR any finite Čech decision
nerve simplex `CechDecisionSimplex f θ K U c σ` MUST satisfy **`η₀ / (2 * L_θ) ≤ dist θ θ₀`**! -/
theorem minEditLowerBound_cech_nerve_change {Θ X I : Type*} [PseudoMetricSpace Θ] {C : ℕ}
    (f : Θ → X → Fin C → ℝ) {K : Set X} (θ₀ θ : Θ) {η₀ L_θ : ℝ}
    (hη : 0 < η₀) (hL : 0 < L_θ)
    (hm : HasUniformMarginOn f θ₀ K η₀)
    (hLip : ∀ θ' : Θ, ∀ x ∈ K, ∀ c : Fin C, |f θ' x c - f θ₀ x c| ≤ L_θ * dist θ' θ₀)
    (hchange :
      (∃ c : Fin C, K ∩ strictWinnerSet f θ c ≠ K ∩ strictWinnerSet f θ₀ c) ∨
      (∃ (U : I → Set X) (c : Fin C) (σ : Finset I),
        ¬ (CechDecisionSimplex f θ K U c σ ↔ CechDecisionSimplex f θ₀ K U c σ))) :
    η₀ / (2 * L_θ) ≤ dist θ θ₀ := by
  by_contra hlt
  push Not at hlt
  have hmem : θ ∈ Metric.ball θ₀ (η₀ / (2 * L_θ)) := by
    rw [Metric.mem_ball]
    exact hlt
  have hconst := lipschitz_parameter_basin_nerve_constancy (I := I) f θ₀ hη hL hm hLip θ hmem
  rcases hchange with ⟨c, hne⟩ | ⟨U, c, σ, hne⟩
  · exact hne (hconst.1 c)
  · exact hne (hconst.2 U c σ)

/-- **Normed-Space Minimal-Norm Weight-Edit Lower Bound for Čech Decision-Nerve Change (`η₀ / (2 L_θ) ≤ ‖Δθ‖`):** -/
theorem minEditNorm_cech_nerve_change {Θ X I : Type*} [SeminormedAddCommGroup Θ] {C : ℕ}
    (f : Θ → X → Fin C → ℝ) {K : Set X} (θ₀ Δθ : Θ) {η₀ L_θ : ℝ}
    (hη : 0 < η₀) (hL : 0 < L_θ)
    (hm : HasUniformMarginOn f θ₀ K η₀)
    (hLip : ∀ θ' : Θ, ∀ x ∈ K, ∀ c : Fin C, |f θ' x c - f θ₀ x c| ≤ L_θ * ‖θ' - θ₀‖)
    (hchange :
      (∃ c : Fin C, K ∩ strictWinnerSet f (θ₀ + Δθ) c ≠ K ∩ strictWinnerSet f θ₀ c) ∨
      (∃ (U : I → Set X) (c : Fin C) (σ : Finset I),
        ¬ (CechDecisionSimplex f (θ₀ + Δθ) K U c σ ↔ CechDecisionSimplex f θ₀ K U c σ))) :
    η₀ / (2 * L_θ) ≤ ‖Δθ‖ := by
  have hdist : dist (θ₀ + Δθ) θ₀ = ‖Δθ‖ := by
    rw [dist_eq_norm, add_sub_cancel_left]
  rw [← hdist]
  refine minEditLowerBound_cech_nerve_change f θ₀ (θ₀ + Δθ) hη hL hm ?_ hchange
  intro θ' x hx c
  rw [dist_eq_norm]
  exact hLip θ' x hx c

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Exact closed-form Euclidean distance from linear weight vector `w` to the decision hyperplane
`{w' | ⟨w', x⟩ = 0}`: `linearMinEditNorm w x = |⟨w, x⟩| / ‖x‖`. -/
def linearMinEditNorm (w x : E) : ℝ :=
  |inner ℝ w x| / ‖x‖

/-- **Single-Weight Linear Readout Minimal-Norm Edit Lower Bound:**
for any `x ≠ 0` and `0 < ⟨w, x⟩`, EVERY weight edit `Δw` reaching or crossing the decision boundary
(`⟨w + Δw, x⟩ ≤ 0`) satisfies `⟨w, x⟩ / ‖x‖ ≤ ‖Δw‖` (`linearMinEditNorm w x ≤ ‖Δw‖`)! -/
theorem linear_edit_lower_bound {w Δw x : E} (hx : x ≠ 0) (hpos : 0 < inner ℝ w x)
    (hcross : inner ℝ (w + Δw) x ≤ 0) :
    linearMinEditNorm w x ≤ ‖Δw‖ := by
  have hxn : 0 < ‖x‖ := norm_pos_iff.mpr hx
  unfold linearMinEditNorm
  rw [abs_of_pos hpos, div_le_iff₀ hxn]
  have hcs : |inner ℝ Δw x| ≤ ‖Δw‖ * ‖x‖ := abs_real_inner_le_norm Δw x
  have hle : inner ℝ w x ≤ -inner ℝ Δw x := by
    rw [inner_add_left] at hcross
    linarith
  have hneg_le : -inner ℝ Δw x ≤ |inner ℝ Δw x| := neg_le_abs _
  linarith

/-- **Tight Rank-1 Attainment on Single-Weight Linear Readouts:**
for any `x ≠ 0` and `0 < ⟨w, x⟩`, the rank-1 orthogonal projection edit
`Δw* = -(⟨w, x⟩ / ‖x‖²) • x` hits the boundary (`⟨w + Δw*, x⟩ = 0`) with exact norm
`‖Δw*‖ = linearMinEditNorm w x = ⟨w, x⟩ / ‖x‖`, and for every `ε > 0`, `Δw_ε` strictly flips the
decision (`⟨w + Δw_ε, x⟩ = -ε < 0`) with norm `(⟨w, x⟩ + ε) / ‖x‖`! -/
theorem linear_edit_tight_attainment {w x : E} (hx : x ≠ 0) (hpos : 0 < inner ℝ w x) :
    (∃ Δw : E, inner ℝ (w + Δw) x = 0 ∧ ‖Δw‖ = linearMinEditNorm w x) ∧
    (∀ ε : ℝ, 0 < ε →
      ∃ Δw : E, inner ℝ (w + Δw) x = -ε ∧ ‖Δw‖ = (inner ℝ w x + ε) / ‖x‖) := by
  have hxn : 0 < ‖x‖ := norm_pos_iff.mpr hx
  constructor
  · let Δw : E := -((inner ℝ w x / ‖x‖ ^ 2) • x)
    refine ⟨Δw, ?_, ?_⟩
    · dsimp only [Δw]
      rw [inner_add_left, inner_neg_left, real_inner_smul_left, real_inner_self_eq_norm_sq]
      field_simp [hxn.ne']
      ring
    · dsimp only [Δw]
      unfold linearMinEditNorm
      rw [norm_neg, norm_smul, Real.norm_eq_abs,
        abs_of_pos (div_pos hpos (sq_pos_of_pos hxn)), abs_of_pos hpos]
      field_simp [hxn.ne']
  · intro ε hε
    let Δw : E := -(((inner ℝ w x + ε) / ‖x‖ ^ 2) • x)
    refine ⟨Δw, ?_, ?_⟩
    · dsimp only [Δw]
      rw [inner_add_left, inner_neg_left, real_inner_smul_left, real_inner_self_eq_norm_sq]
      field_simp [hxn.ne']
      ring
    · dsimp only [Δw]
      rw [norm_neg, norm_smul, Real.norm_eq_abs,
        abs_of_pos (div_pos (by linarith) (sq_pos_of_pos hxn))]
      field_simp [hxn.ne']

/-- **Exact `η / (2 ‖x‖)` Two-Class Linear Readout Tightness Theorem:**
for any 2-class linear readout with margin `η = ⟨w₀ - w₁, x⟩ > 0` (`x ≠ 0`), EVERY edit `(Δw₀, Δw₁)`
eliminating the strict margin (`⟨w₀ + Δw₀, x⟩ ≤ ⟨w₁ + Δw₁, x⟩`) obeys
`η / (2 ‖x‖) ≤ max ‖Δw₀‖ ‖Δw₁‖`, and the symmetric counter-edit
`(Δw₀*, Δw₁*) = (-(η / (2 ‖x‖²)) • x, +(η / (2 ‖x‖²)) • x)` attains `max ‖Δw₀*‖ ‖Δw₁*‖ = η / (2 ‖x‖)`
with **exact equality** (matching `minEditNorm_decision_flip` at `L_θ = ‖x‖`)! -/
theorem twoClass_linear_edit_exact_half_margin {w₀ w₁ x : E} (hx : x ≠ 0)
    (hm : 0 < inner ℝ (w₀ - w₁) x) :
    (∀ Δw₀ Δw₁ : E, inner ℝ (w₀ + Δw₀) x ≤ inner ℝ (w₁ + Δw₁) x →
      inner ℝ (w₀ - w₁) x / (2 * ‖x‖) ≤ max ‖Δw₀‖ ‖Δw₁‖) ∧
    (∃ Δw₀ Δw₁ : E,
      inner ℝ (w₀ + Δw₀) x = inner ℝ (w₁ + Δw₁) x ∧
      max ‖Δw₀‖ ‖Δw₁‖ = inner ℝ (w₀ - w₁) x / (2 * ‖x‖)) := by
  have hxn : 0 < ‖x‖ := norm_pos_iff.mpr hx
  set η : ℝ := inner ℝ (w₀ - w₁) x
  constructor
  · intro Δw₀ Δw₁ hcross
    have hdiff : η ≤ inner ℝ (Δw₁ - Δw₀) x := by
      dsimp only [η]
      rw [inner_sub_left, inner_sub_left]
      rw [inner_add_left, inner_add_left] at hcross
      linarith
    have hcs1 : |inner ℝ Δw₁ x| ≤ ‖Δw₁‖ * ‖x‖ := abs_real_inner_le_norm Δw₁ x
    have hcs0 : |inner ℝ Δw₀ x| ≤ ‖Δw₀‖ * ‖x‖ := abs_real_inner_le_norm Δw₀ x
    have hle1 : inner ℝ Δw₁ x ≤ max ‖Δw₀‖ ‖Δw₁‖ * ‖x‖ := by
      have h1 : inner ℝ Δw₁ x ≤ |inner ℝ Δw₁ x| := le_abs_self _
      have h2 : ‖Δw₁‖ * ‖x‖ ≤ max ‖Δw₀‖ ‖Δw₁‖ * ‖x‖ :=
        mul_le_mul_of_nonneg_right (le_max_right _ _) hxn.le
      linarith
    have hle0 : -inner ℝ Δw₀ x ≤ max ‖Δw₀‖ ‖Δw₁‖ * ‖x‖ := by
      have h1 : -inner ℝ Δw₀ x ≤ |inner ℝ Δw₀ x| := neg_le_abs _
      have h2 : ‖Δw₀‖ * ‖x‖ ≤ max ‖Δw₀‖ ‖Δw₁‖ * ‖x‖ :=
        mul_le_mul_of_nonneg_right (le_max_left _ _) hxn.le
      linarith
    rw [inner_sub_left] at hdiff
    rw [div_le_iff₀ (by positivity : (0 : ℝ) < 2 * ‖x‖)]
    linarith
  · let c : ℝ := η / (2 * ‖x‖ ^ 2)
    have hc_pos : 0 < c := div_pos hm (by positivity)
    let Δw₀ : E := -(c • x)
    let Δw₁ : E := c • x
    refine ⟨Δw₀, Δw₁, ?_, ?_⟩
    · dsimp only [Δw₀, Δw₁]
      rw [inner_add_left, inner_add_left, inner_neg_left, real_inner_smul_left,
        real_inner_self_eq_norm_sq]
      have hsub : inner ℝ w₀ x - inner ℝ w₁ x = η := by
        dsimp only [η]; rw [inner_sub_left]
      have h2c : 2 * (c * ‖x‖ ^ 2) = η := by
        change 2 * (η / (2 * ‖x‖ ^ 2) * ‖x‖ ^ 2) = η
        field_simp [hxn.ne']
      linarith
    · have hn1 : ‖Δw₁‖ = η / (2 * ‖x‖) := by
        dsimp only [Δw₁]
        rw [norm_smul, Real.norm_eq_abs, abs_of_pos hc_pos]
        dsimp only [c]
        field_simp [hxn.ne']
      have hn0 : ‖Δw₀‖ = η / (2 * ‖x‖) := by
        dsimp only [Δw₀]
        rw [norm_neg]
        exact hn1
      rw [hn0, hn1, max_self]

end MinEditLowerBounds

/-! ## Section 2: Collateral-Constrained Editing Efficiency (`1 / sin θ`), Firewalls & Impossible-Edit Wall -/

section CollateralConstrainedEditing

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Orthogonal residual of target direction `x_t` after projecting out protected direction `x_p`:
`orthComponent x_t x_p = x_t - (⟨x_t, x_p⟩ / ‖x_p‖²) • x_p`. -/
def orthComponent (x_t x_p : E) : E :=
  x_t - (inner ℝ x_t x_p / ‖x_p‖ ^ 2) • x_p

/-- Exact sine of the angle between `x_t` and `x_p`: `sinAngle x_t x_p = ‖orthComponent x_t x_p‖ / ‖x_t‖`. -/
def sinAngle (x_t x_p : E) : ℝ :=
  ‖orthComponent x_t x_p‖ / ‖x_t‖

/-- `orthComponent x_t x_p` is strictly orthogonal to the protected direction `x_p` whenever `x_p ≠ 0`. -/
theorem orthComponent_inner_protected_zero {x_t x_p : E} (hp : x_p ≠ 0) :
    inner ℝ (orthComponent x_t x_p) x_p = 0 := by
  have hpn : 0 < ‖x_p‖ := norm_pos_iff.mpr hp
  unfold orthComponent
  rw [inner_sub_left, real_inner_smul_left, real_inner_self_eq_norm_sq]
  field_simp [hpn.ne']
  ring

/-- Inner product of `orthComponent x_t x_p` with `x_t` equals `‖orthComponent x_t x_p‖²`. -/
theorem orthComponent_inner_target_eq_norm_sq {x_t x_p : E} (hp : x_p ≠ 0) :
    inner ℝ (orthComponent x_t x_p) x_t = ‖orthComponent x_t x_p‖ ^ 2 := by
  have hzero : inner ℝ (orthComponent x_t x_p) x_p = 0 := orthComponent_inner_protected_zero hp
  have hdecomp : x_t = orthComponent x_t x_p + (inner ℝ x_t x_p / ‖x_p‖ ^ 2) • x_p := by
    unfold orthComponent; abel
  have h1 : inner ℝ (orthComponent x_t x_p) x_t =
      inner ℝ (orthComponent x_t x_p)
        (orthComponent x_t x_p + (inner ℝ x_t x_p / ‖x_p‖ ^ 2) • x_p) :=
    congrArg (inner ℝ (orthComponent x_t x_p)) hdecomp
  rw [h1, inner_add_right, real_inner_smul_right, hzero, mul_zero, add_zero,
    real_inner_self_eq_norm_sq]

/-- Exact Pythagorean identity `‖x_t‖² = ‖orthComponent x_t x_p‖² + (⟨x_t, x_p⟩ / ‖x_p‖)²`,
implying `‖orthComponent x_t x_p‖ ≤ ‖x_t‖` and `sinAngle x_t x_p ≤ 1`. -/
theorem orthComponent_norm_le_target {x_t x_p : E} (hp : x_p ≠ 0) :
    ‖orthComponent x_t x_p‖ ≤ ‖x_t‖ := by
  have hzero : inner ℝ (orthComponent x_t x_p) x_p = 0 := orthComponent_inner_protected_zero hp
  have hdecomp : x_t = orthComponent x_t x_p + (inner ℝ x_t x_p / ‖x_p‖ ^ 2) • x_p := by
    unfold orthComponent; abel
  have hpyth : ‖x_t‖ ^ 2 =
      ‖orthComponent x_t x_p‖ ^ 2 + (inner ℝ x_t x_p / ‖x_p‖ ^ 2) ^ 2 * ‖x_p‖ ^ 2 := by
    conv_lhs => rw [← real_inner_self_eq_norm_sq, hdecomp]
    rw [inner_add_left, inner_add_right, inner_add_right, real_inner_self_eq_norm_sq,
      real_inner_smul_right, hzero, mul_zero, add_zero, real_inner_smul_left,
      real_inner_comm (orthComponent x_t x_p) x_p, hzero, mul_zero, zero_add,
      real_inner_smul_left, real_inner_smul_right, real_inner_self_eq_norm_sq]
    ring
  have hsq : ‖orthComponent x_t x_p‖ ^ 2 ≤ ‖x_t‖ ^ 2 := by
    have hnn : 0 ≤ (inner ℝ x_t x_p / ‖x_p‖ ^ 2) ^ 2 * ‖x_p‖ ^ 2 := by positivity
    linarith
  nlinarith [norm_nonneg (orthComponent x_t x_p), norm_nonneg x_t]

/-- `0 ≤ sinAngle x_t x_p ≤ 1` whenever `x_t ≠ 0` and `x_p ≠ 0`. -/
theorem sinAngle_mem_Icc {x_t x_p : E} (ht : x_t ≠ 0) (hp : x_p ≠ 0) :
    0 ≤ sinAngle x_t x_p ∧ sinAngle x_t x_p ≤ 1 := by
  have htn : 0 < ‖x_t‖ := norm_pos_iff.mpr ht
  unfold sinAngle
  exact ⟨div_nonneg (norm_nonneg _) htn.le,
    (div_le_one htn).mpr (orthComponent_norm_le_target hp)⟩

/-- **Exact `1 / sin θ` Collateral-Constrained Editing Efficiency Theorem:**
for any target `x_t ≠ 0`, protected contrast `x_p ≠ 0` with non-collinear orthogonal component
`x_⊥ = orthComponent x_t x_p ≠ 0`, and required target shift `δ > 0`:
1. (**Lower bound:**) EVERY zero-collateral weight edit (`⟨Δw, x_p⟩ = 0`) achieving `δ ≤ |⟨Δw, x_t⟩|`
   MUST satisfy **`‖Δw‖ ≥ δ / ‖x_⊥‖ = (δ / ‖x_t‖) / sin θ`**;
2. (**Exact attainment:**) `Δw* = (δ / ‖x_⊥‖²) • x_⊥` achieves exact zero collateral
   `⟨Δw*, x_p⟩ = 0`, exact target shift `⟨Δw*, x_t⟩ = δ`, and exact norm
   **`‖Δw*‖ = δ / ‖x_⊥‖ = (δ / ‖x_t‖) / sin θ`**;
3. (**Exact overhead ratio:**) `‖Δw*‖ / (δ / ‖x_t‖) = 1 / sin θ ≥ 1`! -/
theorem collateral_constrained_edit_lower_bound_and_attainment {x_t x_p : E}
    (ht : x_t ≠ 0) (hp : x_p ≠ 0) (hperp : orthComponent x_t x_p ≠ 0)
    {δ : ℝ} (hδ : 0 < δ) :
    (∀ Δw : E, inner ℝ Δw x_p = 0 → δ ≤ |inner ℝ Δw x_t| →
      (δ / ‖x_t‖) / sinAngle x_t x_p ≤ ‖Δw‖) ∧
    (∃ Δw : E,
      inner ℝ Δw x_p = 0 ∧
      inner ℝ Δw x_t = δ ∧
      ‖Δw‖ = (δ / ‖x_t‖) / sinAngle x_t x_p ∧
      ‖Δw‖ / (δ / ‖x_t‖) = 1 / sinAngle x_t x_p ∧
      1 ≤ 1 / sinAngle x_t x_p) := by
  set x_perp : E := orthComponent x_t x_p
  have htn : 0 < ‖x_t‖ := norm_pos_iff.mpr ht
  have hperpn : 0 < ‖x_perp‖ := norm_pos_iff.mpr hperp
  have hsin_pos : 0 < sinAngle x_t x_p := div_pos hperpn htn
  have hsin_le1 : sinAngle x_t x_p ≤ 1 := (sinAngle_mem_Icc ht hp).2
  have hratio_eq : (δ / ‖x_t‖) / sinAngle x_t x_p = δ / ‖x_perp‖ := by
    unfold sinAngle
    have hne : ‖orthComponent x_t x_p‖ ≠ 0 := hperpn.ne'
    change (δ / ‖x_t‖) / (‖orthComponent x_t x_p‖ / ‖x_t‖) = δ / ‖orthComponent x_t x_p‖
    field_simp [htn.ne', hne]
  constructor
  · intro Δw hprot hshift
    rw [hratio_eq, div_le_iff₀ hperpn]
    have hdecomp : x_t = x_perp + (inner ℝ x_t x_p / ‖x_p‖ ^ 2) • x_p := by
      dsimp only [x_perp]; unfold orthComponent; abel
    have hinner_eq : inner ℝ Δw x_t = inner ℝ Δw x_perp := by
      conv_lhs => rw [hdecomp]
      rw [inner_add_right, real_inner_smul_right, hprot, mul_zero, add_zero]
    rw [hinner_eq] at hshift
    have hcs : |inner ℝ Δw x_perp| ≤ ‖Δw‖ * ‖x_perp‖ := abs_real_inner_le_norm Δw x_perp
    linarith
  · let Δw : E := (δ / ‖x_perp‖ ^ 2) • x_perp
    have hprot : inner ℝ Δw x_p = 0 := by
      dsimp only [Δw, x_perp]
      rw [real_inner_smul_left, orthComponent_inner_protected_zero hp, mul_zero]
    have htarg : inner ℝ Δw x_t = δ := by
      dsimp only [Δw, x_perp]
      have hne : ‖orthComponent x_t x_p‖ ≠ 0 := hperpn.ne'
      rw [real_inner_smul_left, orthComponent_inner_target_eq_norm_sq hp]
      field_simp [hne]
    have hnorm : ‖Δw‖ = (δ / ‖x_t‖) / sinAngle x_t x_p := by
      rw [hratio_eq]
      dsimp only [Δw]
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (div_pos hδ (sq_pos_of_pos hperpn))]
      field_simp [hperpn.ne']
    have hoverhead : ‖Δw‖ / (δ / ‖x_t‖) = 1 / sinAngle x_t x_p := by
      rw [hnorm]
      have hfree_pos : 0 < δ / ‖x_t‖ := div_pos hδ htn
      field_simp [hfree_pos.ne', hsin_pos.ne']
    have hge1 : 1 ≤ 1 / sinAngle x_t x_p := (one_le_div hsin_pos).mpr hsin_le1
    exact ⟨Δw, hprot, htarg, hnorm, hoverhead, hge1⟩

/-- **LoRA Firewall Zero-Collateral vs. Non-Kernel Leakage Dichotomy (`LoRAMergedCircuitInvariance` Bridge):**
for a base linear readout `W` and rank-`r` LoRA `(scale, B, A)`:
1. (**Firewall `v ∈ ker(Bᵀ)`:**) if `Bᵀ *ᵥ v = 0`, EVERY input `x` experiences **exact zero linear
   collateral** AND for any SwiGLU/Pearce circuit `(Wg, Wu, Wd)`, the symmetric Pearce bilinear
   operator `pearceMatrix Wg Wu (loraMerged Wd scale B A) v` is **identically unchanged**;
2. (**Unprotected Leakage Formula:**) for general `v`, the exact linear collateral magnitude equals
   `|scale| * |dotProduct (Bᵀ *ᵥ v) (A *ᵥ x)|`, which is strictly positive whenever `scale ≠ 0` and
   `dotProduct (Bᵀ *ᵥ v) (A *ᵥ x) ≠ 0`! -/
theorem lora_firewall_zero_collateral_and_leakage_dichotomy {m n p r : ℕ}
    (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ)
    (W : Matrix (Fin p) (Fin n) ℝ) (scale : ℝ)
    (B : Matrix (Fin p) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (A_d : Matrix (Fin r) (Fin m) ℝ) (v : Fin p → ℝ) (x : Fin n → ℝ) :
    (Bᵀ.mulVec v = 0 →
      dotProduct v ((loraMerged W scale B A).mulVec x) = dotProduct v (W.mulVec x) ∧
      pearceMatrix Wg Wu (loraMerged Wd scale B A_d) v = pearceMatrix Wg Wu Wd v) ∧
    (|dotProduct v ((loraMerged W scale B A).mulVec x) - dotProduct v (W.mulVec x)| =
      |scale| * |dotProduct (Bᵀ.mulVec v) (A.mulVec x)|) := by
  constructor
  · intro hker
    exact ⟨(loraDelta_orth_readout_zero W scale B A hker x).2,
      (pearceMatrix_loraWd_firewall Wg Wu Wd scale B A_d hker).1⟩
  · rw [loraMerged_mulVec_eq_add, dotProduct_add, add_sub_cancel_left,
      dotProduct_smul, smul_eq_mul, dotProduct_mulVec_eq_transpose, abs_mul]

/-- **Indefinite Pearce Null-Cone Zero-Collateral Edit Norm Bound (`IndefiniteNullConeControl` Bridge):**
under the hypotheses of `IndefiniteNullConeControl.indefinite_null_cone_target_gain_bound`, for ANY
desired target logit shift `δ > 0`, there exists an explicit edit `Δx = α • s_nc` achieving:
1. Exact zero linear collateral on `W_prot`;
2. Exact zero second-order Pearce quadratic collateral on `H` at `x`;
3. Exact target shift `⟨w_target, Δx⟩ = δ`;
4. **Norm efficiency ceiling:**
   `‖Δx‖ ≤ (δ / ‖w_safe‖) * √(1 + |⟨s₀, H s₀⟩| / |⟨u, H u⟩|)`! -/
theorem pearce_null_cone_zero_collateral_edit_efficiency (W_prot : Submodule ℝ E) {H : E →ₗ[ℝ] E}
    (hSym : H.IsSymmetric) (x : E) {w_target w_blocked w_safe u : E}
    (hdecomp : w_target = w_blocked + w_safe)
    (hS : w_safe ∈ linearAndCrossSubspace W_prot H x)
    (hB : w_blocked ∈ (linearAndCrossSubspace W_prot H x)ᗮ)
    (hne : w_safe ≠ 0)
    (huS : u ∈ linearAndCrossSubspace W_prot H x) (hu1 : ‖u‖ = 1)
    (horth : inner ℝ (unitDir w_safe) u = 0)
    (hopp : inner ℝ (unitDir w_safe) (H (unitDir w_safe)) * inner ℝ u (H u) ≤ 0)
    (ha : inner ℝ u (H u) ≠ 0)
    {δ : ℝ} (hδ : 0 < δ) :
    ∃ Δx : E,
      (∀ w ∈ W_prot, inner ℝ w (x + Δx) = inner ℝ w x) ∧
      inner ℝ (x + Δx) (H (x + Δx)) = inner ℝ x (H x) ∧
      inner ℝ w_target Δx = δ ∧
      ‖Δx‖ ≤ (δ / ‖w_safe‖) *
        Real.sqrt (1 + |inner ℝ (unitDir w_safe) (H (unitDir w_safe))| / |inner ℝ u (H u)|) := by
  obtain ⟨s_nc, _, hs_norm, hlin, hquad, hgain⟩ :=
    indefinite_null_cone_target_gain_bound W_prot hSym x hdecomp hS hB hne huS hu1 horth hopp ha
  set r : ℝ := |inner ℝ (unitDir w_safe) (H (unitDir w_safe))| / |inner ℝ u (H u)|
  have hr_nn : 0 ≤ r := div_nonneg (abs_nonneg _) (abs_nonneg _)
  have hsqrt_pos : 0 < Real.sqrt (1 + r) := Real.sqrt_pos.mpr (by linarith)
  have hws_pos : 0 < ‖w_safe‖ := norm_pos_iff.mpr hne
  have hgain_pos : 0 < inner ℝ w_target s_nc :=
    lt_of_lt_of_le (div_pos hws_pos hsqrt_pos) hgain
  let α : ℝ := δ / inner ℝ w_target s_nc
  have hα_pos : 0 < α := div_pos hδ hgain_pos
  refine ⟨α • s_nc, fun w hw => hlin w hw α, hquad α, ?_, ?_⟩
  · dsimp only [α]
    rw [real_inner_smul_right]
    field_simp [hgain_pos.ne']
  · rw [norm_smul, Real.norm_eq_abs, abs_of_pos hα_pos, hs_norm, mul_one]
    dsimp only [α]
    have hinv : δ / inner ℝ w_target s_nc ≤ δ / (‖w_safe‖ / Real.sqrt (1 + r)) :=
      div_le_div_of_nonneg_left hδ.le (div_pos hws_pos hsqrt_pos) hgain
    have hrhs : δ / (‖w_safe‖ / Real.sqrt (1 + r)) = (δ / ‖w_safe‖) * Real.sqrt (1 + r) := by
      field_simp [hws_pos.ne', hsqrt_pos.ne']
    linarith

/-- **Impossible-Edit Wall (Linear Span Obstruction):**
whenever the target direction `x_t` lies in the linear span of protected contrasts `{x_p j | j ∈ s}`,
EVERY weight edit `Δw` preserving all protected contrasts (`∀ j ∈ s, ⟨Δw, x_p j⟩ = 0`) is
algebraically forced to produce **exact zero target shift** (`⟨Δw, x_t⟩ = 0`)! -/
theorem impossible_edit_in_protected_span {ι : Type*} (s : Finset ι)
    (x_p : ι → E) (c : ι → ℝ) (x_t : E)
    (hspan : x_t = ∑ j ∈ s, c j • x_p j)
    (Δw : E) (hprot : ∀ j ∈ s, inner ℝ Δw (x_p j) = 0) :
    inner ℝ Δw x_t = 0 := by
  rw [hspan, inner_sum]
  refine Finset.sum_eq_zero fun j hj => ?_
  rw [real_inner_smul_right, hprot j hj, mul_zero]

/-- **Impossible-Edit Wall (Protected Positive-Cone Obstruction):**
whenever the target direction `x_t` lies in the **positive cone** of protected contrasts
(`x_t = ∑ j ∈ s, c j • x_p j` with `∀ j ∈ s, 0 ≤ c j`), EVERY edit `Δw` that never degrades any
protected contrast (`∀ j ∈ s, 0 ≤ ⟨Δw, x_p j⟩`) MUST satisfy `⟨w, x_t⟩ ≤ ⟨w + Δw, x_t⟩` — making
it **impossible** to suppress or flip a positive target (`0 < ⟨w, x_t⟩`) without strictly violating
at least one protected contrast (`∃ j ∈ s, ⟨Δw, x_p j⟩ < 0`)! -/
theorem impossible_suppression_in_protected_positive_cone {ι : Type*} (s : Finset ι)
    (x_p : ι → E) (c : ι → ℝ) (hc : ∀ j ∈ s, 0 ≤ c j) (x_t : E)
    (hcone : x_t = ∑ j ∈ s, c j • x_p j) (w Δw : E) :
    ((∀ j ∈ s, 0 ≤ inner ℝ Δw (x_p j)) → inner ℝ w x_t ≤ inner ℝ (w + Δw) x_t) ∧
    (inner ℝ (w + Δw) x_t < inner ℝ w x_t → ∃ j ∈ s, inner ℝ Δw (x_p j) < 0) := by
  have hmain : (∀ j ∈ s, 0 ≤ inner ℝ Δw (x_p j)) → inner ℝ w x_t ≤ inner ℝ (w + Δw) x_t := by
    intro hprot
    rw [inner_add_left]
    have hnn : 0 ≤ inner ℝ Δw x_t := by
      rw [hcone, inner_sum]
      refine Finset.sum_nonneg fun j hj => ?_
      rw [real_inner_smul_right]
      exact mul_nonneg (hc j hj) (hprot j hj)
    linarith
  refine ⟨hmain, fun hdec => ?_⟩
  by_contra hno
  push Not at hno
  have hle := hmain hno
  linarith

end CollateralConstrainedEditing

/-! ## Section 3: RDT-Fiber Stability Divergence (`DecisionEquiv` Unbounded vs. `SoftmaxEquiv` Rigid) -/

section RDTFiberStabilityDivergence

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Binary linear 2-class score map `z ↦ ![⟨w, z⟩, 0]` associated with linear readout `w : E`. -/
def linBinaryScore (w : E) (z : E) : Fin 2 → ℝ :=
  ![inner ℝ w z, (0 : ℝ)]

/-- Positive scaling `w ↦ c • w` (`c > 0`) scales `linearMinEditNorm` linearly by `c`. -/
theorem linearMinEditNorm_pos_smul {w x : E} {c : ℝ} (hc : 0 < c) :
    linearMinEditNorm (c • w) x = c * linearMinEditNorm w x := by
  unfold linearMinEditNorm
  rw [real_inner_smul_left, abs_mul, abs_of_pos hc, mul_div_assoc]

/-- **Positive Weight Scaling Preserves Both `DecisionEquiv` and `RDTEquiv` Fibers:**
wired directly to `RDTInverseIdentifiabilityHierarchy.pos_scale_shift_preserves_decision`,
`sameScoreOrder_implies_binaryDecisionEquiv`, and `decisionEquiv_implies_rdtEquiv`: for EVERY
`w : E` and EVERY `c > 0`, `w` and `c • w` have identical `SameScoreOrder`, identical
`DecisionEquiv` partition, and identical `RDTEquiv` decision topology! -/
theorem linear_pos_scale_same_decision_and_rdt_fiber (w : E) {c : ℝ} (hc : 0 < c) :
    SameScoreOrder (linBinaryScore w) (linBinaryScore (c • w)) ∧
    DecisionEquiv (binaryArgmax (linBinaryScore w)) (binaryArgmax (linBinaryScore (c • w))) ∧
    RDTEquiv (binaryArgmax (linBinaryScore w)) (binaryArgmax (linBinaryScore (c • w))) := by
  have hg : linBinaryScore (c • w) = fun z y => c * linBinaryScore w z y + 0 := by
    funext z y
    fin_cases y
    · simp [linBinaryScore, real_inner_smul_left]
    · simp [linBinaryScore]
  have hpres : SameScoreOrder (linBinaryScore w) (linBinaryScore (c • w)) := by
    rw [hg]
    exact (pos_scale_shift_preserves_decision (linBinaryScore w) (fun _ => c) (fun _ => 0)
      (fun _ => hc)).1
  have hdec : DecisionEquiv (binaryArgmax (linBinaryScore w))
      (binaryArgmax (linBinaryScore (c • w))) :=
    sameScoreOrder_implies_binaryDecisionEquiv hpres
  exact ⟨hpres, hdec, decisionEquiv_implies_rdtEquiv hdec⟩

/-- **RDT-Fiber Stability Divergence Theorem (`d_edit(w₁, x) / d_edit(w₂, x) = M`):**
for ANY `w, x : E` with `0 < ⟨w, x⟩` and ANY divergence factor `M > 0`, there exist two
parameterizations `w₁, w₂ : E` inside the **EXACT SAME `DecisionEquiv` fiber AND `RDTEquiv` fiber**
such that `0 < linearMinEditNorm w₂ x`, **`linearMinEditNorm w₁ x / linearMinEditNorm w₂ x = M`**,
`w₂` is flippable to the boundary by an edit of norm `d₂ = linearMinEditNorm w₂ x`, while EVERY
boundary-crossing edit on `w₁` requires norm at least `M * d₂`! -/
theorem decision_and_rdt_fiber_unbounded_edit_divergence {w x : E} (hpos : 0 < inner ℝ w x)
    {M : ℝ} (hM : 0 < M) :
    ∃ w₁ w₂ : E,
      DecisionEquiv (binaryArgmax (linBinaryScore w₁)) (binaryArgmax (linBinaryScore w₂)) ∧
      RDTEquiv (binaryArgmax (linBinaryScore w₁)) (binaryArgmax (linBinaryScore w₂)) ∧
      0 < linearMinEditNorm w₂ x ∧
      linearMinEditNorm w₁ x / linearMinEditNorm w₂ x = M ∧
      (∃ Δw₂ : E, inner ℝ (w₂ + Δw₂) x = 0 ∧ ‖Δw₂‖ = linearMinEditNorm w₂ x) ∧
      (∀ Δw₁ : E, inner ℝ (w₁ + Δw₁) x ≤ 0 → M * linearMinEditNorm w₂ x ≤ ‖Δw₁‖) := by
  have hx : x ≠ 0 := by
    intro hx0
    rw [hx0, inner_zero_right] at hpos
    exact lt_irrefl 0 hpos
  have hxn : 0 < ‖x‖ := norm_pos_iff.mpr hx
  have hd₂_pos : 0 < linearMinEditNorm w x := by
    unfold linearMinEditNorm
    exact div_pos (abs_pos.mpr hpos.ne') hxn
  let w₁ : E := M • w
  let w₂ : E := w
  have hfib := linear_pos_scale_same_decision_and_rdt_fiber w hM
  have hdec : DecisionEquiv (binaryArgmax (linBinaryScore w₁))
      (binaryArgmax (linBinaryScore w₂)) := by
    have hsymm : DecisionEquiv (binaryArgmax (linBinaryScore w₂))
        (binaryArgmax (linBinaryScore w₁)) := hfib.2.1
    intro y
    exact (hsymm y).symm
  have hrdt : RDTEquiv (binaryArgmax (linBinaryScore w₁)) (binaryArgmax (linBinaryScore w₂)) :=
    decisionEquiv_implies_rdtEquiv hdec
  have hratio : linearMinEditNorm w₁ x / linearMinEditNorm w₂ x = M := by
    dsimp only [w₁, w₂]
    rw [linearMinEditNorm_pos_smul hM, mul_div_cancel_right₀ _ hd₂_pos.ne']
  have hpos1 : 0 < inner ℝ w₁ x := by
    dsimp only [w₁]
    rw [real_inner_smul_left]
    exact mul_pos hM hpos
  refine ⟨w₁, w₂, hdec, hrdt, hd₂_pos, hratio, (linear_edit_tight_attainment hx hpos).1, ?_⟩
  intro Δw₁ hcross
  have hlb := linear_edit_lower_bound hx hpos1 hcross
  have hsc : linearMinEditNorm w₁ x = M * linearMinEditNorm w₂ x :=
    linearMinEditNorm_pos_smul hM
  linarith

/-- **Arbitrarily Fragile & Arbitrarily Hardened Members Inside One Decision/RDT Fiber:**
for ANY `w, x : E` with `0 < ⟨w, x⟩`, ANY fragility threshold `ε > 0`, and ANY hardening threshold
`R > 0`, the SINGLE `DecisionEquiv` / `RDTEquiv` fiber of `w` simultaneously contains:
- `w_fragile` strictly flippable (`⟨w_fragile + Δw, x⟩ < 0`) by an edit of norm `< ε`, AND
- `w_hard` immune to EVERY boundary-crossing edit of norm `≤ R`! -/
theorem decision_fiber_arbitrarily_fragile_and_hard {w x : E} (hpos : 0 < inner ℝ w x)
    {ε R : ℝ} (hε : 0 < ε) (hR : 0 < R) :
    ∃ w_fragile w_hard : E,
      DecisionEquiv (binaryArgmax (linBinaryScore w)) (binaryArgmax (linBinaryScore w_fragile)) ∧
      DecisionEquiv (binaryArgmax (linBinaryScore w)) (binaryArgmax (linBinaryScore w_hard)) ∧
      RDTEquiv (binaryArgmax (linBinaryScore w_fragile)) (binaryArgmax (linBinaryScore w_hard)) ∧
      (∃ Δw : E, inner ℝ (w_fragile + Δw) x < 0 ∧ ‖Δw‖ < ε) ∧
      (∀ Δw : E, inner ℝ (w_hard + Δw) x ≤ 0 → R < ‖Δw‖) := by
  have hx : x ≠ 0 := by
    intro hx0
    rw [hx0, inner_zero_right] at hpos
    exact lt_irrefl 0 hpos
  have hxn : 0 < ‖x‖ := norm_pos_iff.mpr hx
  have hd_pos : 0 < linearMinEditNorm w x := by
    unfold linearMinEditNorm
    exact div_pos (abs_pos.mpr hpos.ne') hxn
  let c_frag : ℝ := (ε / 2) / linearMinEditNorm w x
  let c_hard : ℝ := (2 * R) / linearMinEditNorm w x
  have hc_frag : 0 < c_frag := div_pos (half_pos hε) hd_pos
  have hc_hard : 0 < c_hard := div_pos (by linarith) hd_pos
  let w_frag : E := c_frag • w
  let w_hard : E := c_hard • w
  have hf1 := linear_pos_scale_same_decision_and_rdt_fiber w hc_frag
  have hf2 := linear_pos_scale_same_decision_and_rdt_fiber w hc_hard
  have hrdt : RDTEquiv (binaryArgmax (linBinaryScore w_frag))
      (binaryArgmax (linBinaryScore w_hard)) :=
    rdtEquiv_trans (rdtEquiv_symm hf1.2.2) hf2.2.2
  have hpos_frag : 0 < inner ℝ w_frag x := by
    dsimp only [w_frag]; rw [real_inner_smul_left]; exact mul_pos hc_frag hpos
  have hpos_hard : 0 < inner ℝ w_hard x := by
    dsimp only [w_hard]; rw [real_inner_smul_left]; exact mul_pos hc_hard hpos
  refine ⟨w_frag, w_hard, hf1.2.1, hf2.2.1, hrdt, ?_, ?_⟩
  · have hstep_pos : 0 < (ε / 4) * ‖x‖ := by positivity
    obtain ⟨Δw, hflip, hnorm⟩ := (linear_edit_tight_attainment hx hpos_frag).2 ((ε / 4) * ‖x‖) hstep_pos
    refine ⟨Δw, by linarith, ?_⟩
    have h1 : inner ℝ w_frag x / ‖x‖ = ε / 2 := by
      have hsc := linearMinEditNorm_pos_smul (w := w) (x := x) hc_frag
      have hval : linearMinEditNorm w_frag x = ε / 2 := by
        dsimp only [w_frag, c_frag]
        rw [hsc, div_mul_cancel₀ _ hd_pos.ne']
      unfold linearMinEditNorm at hval
      rwa [abs_of_pos hpos_frag] at hval
    have h2 : (inner ℝ w_frag x + (ε / 4) * ‖x‖) / ‖x‖ = inner ℝ w_frag x / ‖x‖ + ε / 4 := by
      field_simp [hxn.ne']
    rw [hnorm, h2, h1]
    linarith
  · intro Δw hcross
    have hlb := linear_edit_lower_bound hx hpos_hard hcross
    have hsc := linearMinEditNorm_pos_smul (w := w) (x := x) hc_hard
    have hval : linearMinEditNorm w_hard x = 2 * R := by
      dsimp only [w_hard, c_hard]
      rw [hsc, div_mul_cancel₀ _ hd_pos.ne']
    linarith

/-- **Softmax-Fiber Rigid Edit-Floor Theorem (`RDTInverseIdentifiabilityHierarchy` Bridge):**
for ANY inverse temperature `β ≠ 0` and ANY two 2-class linear readouts `W₁, W₂ : Fin 2 → E`
sharing the same Softmax output at `x` (`softmax β (fun y => ⟨W₁ y, x⟩) = softmax β (fun y => ⟨W₂ y, x⟩)`),
`RDTInverseIdentifiabilityHierarchy.softmax_eq_iff_all_pairwise_diffs_eq` pins their exact pairwise
logit margins identically, locking their exact minimal-norm 2-class edit floor
`linearMinEditNorm (W₁ 0 - W₁ 1) x / 2 = linearMinEditNorm (W₂ 0 - W₂ 1) x / 2`! -/
theorem softmax_fiber_pins_linear_edit_floor {β : ℝ} (hβ : β ≠ 0)
    (W₁ W₂ : Fin 2 → E) (x : E)
    (hsm : softmax β (fun y : Fin 2 => inner ℝ (W₁ y) x) =
      softmax β (fun y : Fin 2 => inner ℝ (W₂ y) x)) :
    inner ℝ (W₁ 0 - W₁ 1) x = inner ℝ (W₂ 0 - W₂ 1) x ∧
    linearMinEditNorm (W₁ 0 - W₁ 1) x / 2 = linearMinEditNorm (W₂ 0 - W₂ 1) x / 2 := by
  have hdiff := (softmax_eq_iff_all_pairwise_diffs_eq hβ _ _).mp hsm 0 1
  have hmargin : inner ℝ (W₁ 0 - W₁ 1) x = inner ℝ (W₂ 0 - W₂ 1) x := by
    rw [inner_sub_left, inner_sub_left]
    exact hdiff
  refine ⟨hmargin, ?_⟩
  unfold linearMinEditNorm
  rw [hmargin]

/-- **Complete Fiber Editing-Sensitivity Dichotomy (`DecisionEquiv` / `RDTEquiv` vs. `SoftmaxEquiv`):**
unifies the two halves of the Round 8 editing-sensitivity law:
1. Inside a **`SoftmaxEquiv β` fiber** (`β ≠ 0`), minimal-norm 2-class linear edit distance is
   **rigidly invariant**;
2. Inside a **`DecisionEquiv` / `RDTEquiv` fiber**, minimal-norm linear edit distance attains ANY
   arbitrary ratio `M > 0` (`d_edit(w₁, x) / d_edit(w₂, x) = M`), proving that knowing the exact
   decision boundary / RDT without logit-scale (or Softmax) reads leaves editing robustness
   unboundedly undetermined! -/
theorem fiber_editing_sensitivity_dichotomy {β M : ℝ} (hβ : β ≠ 0) (hM : 0 < M)
    {w x : E} (hpos : 0 < inner ℝ w x) :
    (∀ W₁ W₂ : Fin 2 → E,
      softmax β (fun y : Fin 2 => inner ℝ (W₁ y) x) =
        softmax β (fun y : Fin 2 => inner ℝ (W₂ y) x) →
      linearMinEditNorm (W₁ 0 - W₁ 1) x / 2 = linearMinEditNorm (W₂ 0 - W₂ 1) x / 2) ∧
    (∃ w₁ w₂ : E,
      DecisionEquiv (binaryArgmax (linBinaryScore w₁)) (binaryArgmax (linBinaryScore w₂)) ∧
      RDTEquiv (binaryArgmax (linBinaryScore w₁)) (binaryArgmax (linBinaryScore w₂)) ∧
      linearMinEditNorm w₁ x / linearMinEditNorm w₂ x = M) := by
  refine ⟨fun W₁ W₂ hsm => (softmax_fiber_pins_linear_edit_floor hβ W₁ W₂ x hsm).2, ?_⟩
  obtain ⟨w₁, w₂, hdec, hrdt, _, hratio, _, _⟩ :=
    decision_and_rdt_fiber_unbounded_edit_divergence hpos hM
  exact ⟨w₁, w₂, hdec, hrdt, hratio⟩

end RDTFiberStabilityDivergence

end

end AtlasWhitebox.RDT.RDTFiberSensitivityAndEditingLimits
