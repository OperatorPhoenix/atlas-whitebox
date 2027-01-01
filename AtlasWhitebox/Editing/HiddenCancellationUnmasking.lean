import Mathlib
import AtlasWhitebox.Editing.CompositionalCurvatureCancellation
import AtlasWhitebox.DecisionContracts.ControlFlipLaw
import ExactNumerics.IEEE754.FloatCancellationFlipLaw
import AtlasWhitebox.Descent.SliceRDTLiftingAndSheafGluing
import AtlasWhitebox.RDT.DecisionTopologyNerve
import AtlasWhitebox.SwiGLU.ResidualBiLipschitzInvertibility

/-!
# Hidden Compositional Curl Cancellation Ratio, Perturbation Unmasking & Paired Co-Scaling Rescue

Machine-checked (`0 sorry`, 3 standard axioms `[propext, Classical.choice, Quot.sound]`, pure
`NO DATA` general-law extent) formalization of **higher-order compositional curl cancellation
fragility** (`κ_curl`) and **paired co-scaling rescue**, wired directly to
`CompositionalCurvatureCancellation`, `ControlFlipLaw`, `FloatCancellationFlipLaw`,
`SliceRDTLiftingAndSheafGluing`, `DecisionTopologyNerve`, and `ResidualBiLipschitzInvertibility`:

1. **Section 1 — Exact Compositional Curl Cancellation Ratio `κ_curl` & Independent Perturbation Blowup:**
   - `curlCancelRatio c₁ c₂ := (|c₁| + |c₂|) / |c₁ + c₂|` (`≥ 1`, with `= 1 ↔ 0 ≤ c₁ * c₂`),
     `curlRelDrift c_clean c_pert := |c_pert - c_clean| / |c_clean|`, and `twoLayerCancelFan`.
   - **`curlCancelRatio_eq_controlFlip_kappa`** & **`curlCancelRatio_signed_eq_controlFlip_kappa`**:
     exact algebraic correspondence with `ControlFlipLaw.kappa = 2 * classShare - 1`.
   - **`independent_layer1_unmasking_exact`** & **`independent_layer2_unmasking_exact`**: under
     independent relative perturbation `c₁' = (1 - ε) * c₁` (holding Layer 2 exact), the exact
     relative curl unmasking blowup is `|ε| * (|c₁| / |c₁ + c₂|)`.
   - **`max_layer_sensitivity_ge_half_kappa`** & **`opposite_sign_layer_sensitivities_exact`**:
     unconditionally `max (|c₁|/|c₁+c₂|) (|c₂|/|c₁+c₂|) ≥ κ_curl / 2`; whenever `c₁ * c₂ ≤ 0`
     (opposing layers!), exact closed forms
     `max = (κ_curl + 1) / 2` and `min = (κ_curl - 1) / 2` — so EVEN THE SMALLER independent
     layer perturbation amplifies by `|ε| * (κ_curl - 1) / 2`!
   - **`unmasking_sign_flip_iff`**, **`residual_twoLayer_curl_unmasking_exact`** (direct bridge to
     `CompositionalCurvatureCancellation.residual_twoLayer_curl_decomposition`), and
     **`float_rounding_curl_flip_sharp_iff`** (direct bridge to `FloatCancellationFlipLaw`: Higham
     IEEE-754 rounding preserves compositional curl sign iff `γ * κ_curl < 1`!).

2. **Section 2 — Clean Forward Equivalence vs. Arbitrary Perturbation Fragility:**
   - **`clean_forward_equiv_decisionCell_eq`** & **`clean_forward_equiv_arbitrary_fragility`**:
     for EVERY clean curl `δ₀ > 0` and EVERY amplification `M > 0`, constructs two explicit 2-layer
     residual networks `(rA, gA)` and `(rB, gB)` on `ℝ³` with **IDENTICAL clean forward maps
     everywhere** (`∀ x, (gA ∘ resBlock rA) x = (gB ∘ resBlock rB) x`, hence identical clean
     `DecisionCell`s / RDT and identical clean 2-face curl `δ₀`), where Network A has zero
     cancellation (`0` drift under Layer-1 scaling `(1 - ε)`) while Network B has `κ_curl = 2M + 1 ≥ M`,
     relative curl unmasking blowup `= M * |ε|`, and pointwise output drift `|ε| * M * δ₀ * |x₀ x₁|`!
   - **`clean_forward_equiv_arbitrary_decision_flip`**: at arbitrarily small perturbation `ε > 0`,
     two clean-identical 2-layer networks diverge in sign at `x = (1, 1, 0)` (Network A stays
     `δ₀ > 0`, Network B flips strictly `< 0`).
   - **`unmasked_clean_linear_affine_floors`**: a clean-linear 2-layer network (`0` clean curl, `0`
     clean affine-surrogate error) carrying hidden cancellation `C > 0` suffers post-perturbation
     global affine-surrogate impossibility floors `L² ≥ (ε C)² / 4` and `L∞ ≥ |ε C| / 4` under
     independent Layer-1 scaling `(1 - ε)`!

3. **Section 3 — Paired Co-Scaling Rescue & Common-Mode / Differential-Mode Decomposition:**
   - **`curl_perturbation_common_diff_identity`** & **`curl_perturbation_common_diff_bound`**:
     exact decomposition into common mode `(ε₁ + ε₂)/2` (unamplified) and differential mode
     `(ε₁ - ε₂)/2` (amplified by `κ_curl`), with exact equality in pure differential mode `ε₁ = -ε₂`
     for opposite-sign layers (`curl_perturbation_pure_diff_exact`).
   - **`paired_coscaling_rescue`**: correlated co-scaling `ε₁ = ε₂ = ε` cancels the differential
     mode identically, locking relative curl drift to `|ε|` (100% independent of `κ_curl`!) and
     strictly preserving the sign of `c₁ + c₂` for every `ε < 1` regardless of `κ_curl`.
   - **`independent_vs_coscaling_amplification_gap`**: exact amplification ratios `(κ_curl - 1)/2`
     (min layer) and `(κ_curl + 1)/2` (max layer) of independent perturbation over paired co-scaling.
   - **`two_layer_coscaling_rescue_witness`** & **`controlFlip_box_vs_coscaling_separation`**:
     explicit 2-layer neural witness rescuing `|ε| * (C / δ₀) → |ε|`, and direct separation against
     `ControlFlipLaw.adversary_flips_of_gt_flipRadius` across every `ε ∈ (flipRadius, 1)`.

### Literature Attribution (Honest Positioning, `#499` §28)
- **Classical / Related Prior Art (`STANDARD_CLASSICAL` / `CONVERGENT_PRIOR_ART`):**
  - **Nicholas J. Higham** (*Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM 2002,
    Ch. 3–4) — classical condition number of floating-point summation `(|a| + |b|) / |a + b|` and
    catastrophic cancellation;
  - **Guangxuan Xiao, Ji Lin, Mickael Seznec, Hao Wu, Julien Demouth & Song Han** (ICML 2023,
    `arXiv:2211.10438`), *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large
    Language Models* (paired activation/weight rescaling invariance in post-training quantization).
- **ATLAS Lean 4 Contribution (`GENUINELY_NOVEL`):**
  First `0 sorry` Lean 4 formalization lifting catastrophic cancellation (`ControlFlipLaw` ×
  `FloatCancellationFlipLaw`) to **higher-order compositional 2-face Hodge curl**
  (`CompositionalCurvatureCancellation`), proving exact opposite-sign layer unmasking floors
  `(κ_curl ± 1) / 2`, clean-forward-equivalent / RDT-identical 2-layer network pairs with arbitrary
  perturbation fragility and unmasked global affine-surrogate floors, and the common/differential-mode
  paired co-scaling rescue law!
-/

set_option autoImplicit false

namespace AtlasWhitebox.Editing.HiddenCancellationUnmasking
open ExactNumerics.IEEE754.FloatCancellationFlipLaw
open VerificationKernel.Foundations.Numerics.FloatCancellationFlipLaw

open scoped BigOperators
open Finset
open AtlasWhitebox.Editing.CompositionalCurvatureCancellation
open VerificationKernel.Foundations.DecisionContracts.ControlFlipLaw
open AtlasWhitebox.DecisionContracts.ControlFlipLaw
open ExactNumerics.IEEE754.FloatCancellationFlipLaw
open AtlasWhitebox.Descent.SliceRDTLiftingAndSheafGluing
open AtlasWhitebox.RDT.DecisionTopologyNerve
open AtlasWhitebox.SwiGLU.ResidualBiLipschitzInvertibility

/-! ## Section 1: Exact Compositional Curl Cancellation Ratio `κ_curl` & Unmasking Blowup -/

section CancelRatioAndUnmasking

/-- Higher-order compositional 2-layer curl cancellation condition number
`κ_curl(c₁, c₂) = (|c₁| + |c₂|) / |c₁ + c₂|`. -/
noncomputable def curlCancelRatio (c₁ c₂ : ℝ) : ℝ :=
  (|c₁| + |c₂|) / |c₁ + c₂|

/-- Exact relative 2-face curl unmasking drift `|c_pert - c_clean| / |c_clean|`. -/
noncomputable def curlRelDrift (c_clean c_pert : ℝ) : ℝ :=
  |c_pert - c_clean| / |c_clean|

/-- Two-component signed compositional curl fan `![c₁, c₂] : Fin 2 → ℝ` for direct wiring into
`ControlFlipLaw` and `FloatCancellationFlipLaw`. -/
def twoLayerCancelFan (c₁ c₂ : ℝ) : Fin 2 → ℝ :=
  ![c₁, c₂]

theorem curlCancelRatio_comm (c₁ c₂ : ℝ) :
    curlCancelRatio c₁ c₂ = curlCancelRatio c₂ c₁ := by
  unfold curlCancelRatio
  rw [add_comm |c₁|, add_comm c₁ c₂]

theorem curlCancelRatio_neg (c₁ c₂ : ℝ) :
    curlCancelRatio (-c₁) (-c₂) = curlCancelRatio c₁ c₂ := by
  unfold curlCancelRatio
  have hsum : -c₁ + -c₂ = -(c₁ + c₂) := by ring
  rw [abs_neg, abs_neg, hsum, abs_neg]

theorem curlCancelRatio_ge_one {c₁ c₂ : ℝ} (hne : c₁ + c₂ ≠ 0) :
    1 ≤ curlCancelRatio c₁ c₂ := by
  unfold curlCancelRatio
  rw [one_le_div (abs_pos.mpr hne)]
  exact abs_add_le c₁ c₂

/-- Exact zero-cancellation characterization: `κ_curl(c₁, c₂) = 1 ↔ 0 ≤ c₁ * c₂` (same sign). -/
theorem curlCancelRatio_eq_one_iff {c₁ c₂ : ℝ} (hne : c₁ + c₂ ≠ 0) :
    curlCancelRatio c₁ c₂ = 1 ↔ 0 ≤ c₁ * c₂ := by
  unfold curlCancelRatio
  rw [div_eq_one_iff_eq (abs_pos.mpr hne).ne']
  constructor
  · intro heq
    have hsq : (|c₁| + |c₂|) ^ 2 = |c₁ + c₂| ^ 2 := by rw [heq]
    rw [sq_abs] at hsq
    have h1 : (|c₁| + |c₂|) ^ 2 = c₁ ^ 2 + 2 * (|c₁| * |c₂|) + c₂ ^ 2 := by
      have : |c₁| ^ 2 = c₁ ^ 2 := sq_abs c₁
      have : |c₂| ^ 2 = c₂ ^ 2 := sq_abs c₂
      nlinarith
    have h2 : (c₁ + c₂) ^ 2 = c₁ ^ 2 + 2 * (c₁ * c₂) + c₂ ^ 2 := by ring
    have hmul : |c₁ * c₂| = c₁ * c₂ := by
      rw [abs_mul]
      linarith
    rw [← hmul]
    exact abs_nonneg _
  · intro hnn
    have hmul : |c₁| * |c₂| = c₁ * c₂ := by
      rw [← abs_mul, abs_of_nonneg hnn]
    have hsq : (|c₁| + |c₂|) ^ 2 = |c₁ + c₂| ^ 2 := by
      rw [sq_abs]
      have h1 : |c₁| ^ 2 = c₁ ^ 2 := sq_abs c₁
      have h2 : |c₂| ^ 2 = c₂ ^ 2 := sq_abs c₂
      nlinarith
    have hsqrt := congrArg Real.sqrt hsq
    rwa [Real.sqrt_sq (add_nonneg (abs_nonneg _) (abs_nonneg _)),
      Real.sqrt_sq (abs_nonneg _)] at hsqrt

/-- **Exact Bridge to `ControlFlipLaw` (`κ = 2 * CS - 1`, positive net curl):**
When `0 < c₁ + c₂`, `curlCancelRatio c₁ c₂` equals `ControlFlipLaw.kappa Finset.univ ![c₁, c₂]`
and `2 * classShare Finset.univ ![c₁, c₂] - 1` identically! -/
theorem curlCancelRatio_eq_controlFlip_kappa {c₁ c₂ : ℝ} (hpos : 0 < c₁ + c₂) :
    curlCancelRatio c₁ c₂ = kappa Finset.univ (twoLayerCancelFan c₁ c₂) ∧
    kappa Finset.univ (twoLayerCancelFan c₁ c₂) =
      2 * classShare Finset.univ (twoLayerCancelFan c₁ c₂) - 1 := by
  have hmargin : fanMargin Finset.univ (twoLayerCancelFan c₁ c₂) = c₁ + c₂ := by
    unfold fanMargin twoLayerCancelFan
    rw [Fin.sum_univ_two]
    simp
  have hgross : grossMass Finset.univ (twoLayerCancelFan c₁ c₂) = |c₁| + |c₂| := by
    unfold grossMass twoLayerCancelFan
    rw [Fin.sum_univ_two]
    simp
  refine ⟨?_, ?_⟩
  · unfold curlCancelRatio kappa
    rw [hmargin, hgross, abs_of_pos hpos]
  · exact kappa_eq_two_classShare_sub_one (by rw [hmargin]; exact hpos.ne')

/-- **Sign-Agnostic Bridge to `ControlFlipLaw`:**
For EVERY nonzero net curl `c₁ + c₂ ≠ 0`, orienting the 2-layer fan by `s = sign(c₁ + c₂)` makes
`curlCancelRatio c₁ c₂ = ControlFlipLaw.kappa Finset.univ (twoLayerCancelFan (s * c₁) (s * c₂))`! -/
theorem curlCancelRatio_signed_eq_controlFlip_kappa {c₁ c₂ : ℝ} (hne : c₁ + c₂ ≠ 0) :
    let s : ℝ := if 0 < c₁ + c₂ then 1 else -1
    0 < fanMargin Finset.univ (twoLayerCancelFan (s * c₁) (s * c₂)) ∧
    curlCancelRatio c₁ c₂ = kappa Finset.univ (twoLayerCancelFan (s * c₁) (s * c₂)) ∧
    curlCancelRatio c₁ c₂ = 2 * classShare Finset.univ (twoLayerCancelFan (s * c₁) (s * c₂)) - 1 := by
  intro s
  rcases lt_or_gt_of_ne hne with hneg | hpos
  · have hs : s = -1 := if_neg (not_lt.mpr hneg.le)
    have hpos' : 0 < s * c₁ + s * c₂ := by rw [hs]; linarith
    have hmargin : fanMargin Finset.univ (twoLayerCancelFan (s * c₁) (s * c₂)) = s * c₁ + s * c₂ := by
      unfold fanMargin twoLayerCancelFan; rw [Fin.sum_univ_two]; simp
    have hbr := curlCancelRatio_eq_controlFlip_kappa hpos'
    have hrat : curlCancelRatio c₁ c₂ = curlCancelRatio (s * c₁) (s * c₂) := by
      rw [hs, neg_one_mul, neg_one_mul, curlCancelRatio_neg]
    refine ⟨by rw [hmargin]; exact hpos', by rw [hrat, hbr.1], by rw [hrat, hbr.1, hbr.2]⟩
  · have hs : s = 1 := if_pos hpos
    have hpos' : 0 < s * c₁ + s * c₂ := by rw [hs]; linarith
    have hmargin : fanMargin Finset.univ (twoLayerCancelFan (s * c₁) (s * c₂)) = s * c₁ + s * c₂ := by
      unfold fanMargin twoLayerCancelFan; rw [Fin.sum_univ_two]; simp
    have hbr := curlCancelRatio_eq_controlFlip_kappa hpos'
    have hrat : curlCancelRatio c₁ c₂ = curlCancelRatio (s * c₁) (s * c₂) := by
      rw [hs, one_mul, one_mul]
    refine ⟨by rw [hmargin]; exact hpos', by rw [hrat, hbr.1], by rw [hrat, hbr.1, hbr.2]⟩

/-- **Exact Independent Layer-1 Perturbation Unmasking Identity:**
Attenuating/perturbing ONLY Layer 1 (`c₁' = (1 - ε) * c₁`) while holding Layer 2 exact yields
relative curl blowup `|ε| * (|c₁| / |c₁ + c₂|)` identically! -/
theorem independent_layer1_unmasking_exact (c₁ c₂ ε : ℝ) :
    curlRelDrift (c₁ + c₂) ((1 - ε) * c₁ + c₂) = |ε| * (|c₁| / |c₁ + c₂|) := by
  unfold curlRelDrift
  have hsub : ((1 - ε) * c₁ + c₂) - (c₁ + c₂) = -(ε * c₁) := by ring
  rw [hsub, abs_neg, abs_mul, mul_div_assoc]

/-- **Exact Independent Layer-2 Perturbation Unmasking Identity:**
Attenuating/perturbing ONLY Layer 2 (`c₂' = (1 - ε) * c₂`) while holding Layer 1 exact yields
relative curl blowup `|ε| * (|c₂| / |c₁ + c₂|)` identically! -/
theorem independent_layer2_unmasking_exact (c₁ c₂ ε : ℝ) :
    curlRelDrift (c₁ + c₂) (c₁ + (1 - ε) * c₂) = |ε| * (|c₂| / |c₁ + c₂|) := by
  unfold curlRelDrift
  have hsub : (c₁ + (1 - ε) * c₂) - (c₁ + c₂) = -(ε * c₂) := by ring
  rw [hsub, abs_neg, abs_mul, mul_div_assoc]

/-- **Unconditional Max-Layer Sensitivity Floor (`≥ κ_curl / 2`):**
For EVERY nonzero `c₁ + c₂ ≠ 0`, at least one of the two layers has relative perturbation
amplification `≥ κ_curl(c₁, c₂) / 2`! -/
theorem max_layer_sensitivity_ge_half_kappa {c₁ c₂ : ℝ} (hne : c₁ + c₂ ≠ 0) :
    curlCancelRatio c₁ c₂ / 2 ≤ max (|c₁| / |c₁ + c₂|) (|c₂| / |c₁ + c₂|) := by
  unfold curlCancelRatio
  have hpos : 0 < |c₁ + c₂| := abs_pos.mpr hne
  have hsum : (|c₁| + |c₂|) / |c₁ + c₂| / 2 =
      (|c₁| / |c₁ + c₂| + |c₂| / |c₁ + c₂|) / 2 := by
    field_simp [hpos.ne']
  rw [hsum]
  have h1 : |c₁| / |c₁ + c₂| ≤ max (|c₁| / |c₁ + c₂|) (|c₂| / |c₁ + c₂|) := le_max_left _ _
  have h2 : |c₂| / |c₁ + c₂| ≤ max (|c₁| / |c₁ + c₂|) (|c₂| / |c₁ + c₂|) := le_max_right _ _
  linarith

/-- **Exact Opposite-Sign Max & Min Layer Sensitivity Law (`(κ_curl ± 1) / 2`):**
Whenever Layers 1 and 2 carry **opposing curls** (`c₁ * c₂ ≤ 0`) with nonzero net curl `c₁ + c₂ ≠ 0`:
1. `max (|c₁| / |c₁ + c₂|) (|c₂| / |c₁ + c₂|) = (κ_curl + 1) / 2`;
2. `min (|c₁| / |c₁ + c₂|) (|c₂| / |c₁ + c₂|) = (κ_curl - 1) / 2`;
3. For EVERY `ε : ℝ`, BOTH independent Layer-1 AND Layer-2 perturbations amplify by AT LEAST
   `|ε| * ((κ_curl - 1) / 2)`, while the worse layer amplifies by EXACTLY `|ε| * ((κ_curl + 1) / 2)`! -/
theorem opposite_sign_layer_sensitivities_exact {c₁ c₂ : ℝ}
    (hne : c₁ + c₂ ≠ 0) (hopp : c₁ * c₂ ≤ 0) :
    max (|c₁| / |c₁ + c₂|) (|c₂| / |c₁ + c₂|) = (curlCancelRatio c₁ c₂ + 1) / 2 ∧
    min (|c₁| / |c₁ + c₂|) (|c₂| / |c₁ + c₂|) = (curlCancelRatio c₁ c₂ - 1) / 2 ∧
    (∀ ε : ℝ, |ε| * ((curlCancelRatio c₁ c₂ - 1) / 2) ≤
        curlRelDrift (c₁ + c₂) ((1 - ε) * c₁ + c₂) ∧
      |ε| * ((curlCancelRatio c₁ c₂ - 1) / 2) ≤
        curlRelDrift (c₁ + c₂) (c₁ + (1 - ε) * c₂) ∧
      max (curlRelDrift (c₁ + c₂) ((1 - ε) * c₁ + c₂))
          (curlRelDrift (c₁ + c₂) (c₁ + (1 - ε) * c₂)) =
        |ε| * ((curlCancelRatio c₁ c₂ + 1) / 2)) := by
  have hpos : 0 < |c₁ + c₂| := abs_pos.mpr hne
  -- Key identity for opposite-sign reals: `|(|c₁| - |c₂|)| = |c₁ + c₂|`
  have hdiff : |(|c₁| - |c₂|)| = |c₁ + c₂| := by
    have hmul : |c₁| * |c₂| = -(c₁ * c₂) := by
      rw [← abs_mul, abs_of_nonpos hopp]
    have hsq : |(|c₁| - |c₂|)| ^ 2 = |c₁ + c₂| ^ 2 := by
      rw [sq_abs, sq_abs]
      have h1 : |c₁| ^ 2 = c₁ ^ 2 := sq_abs c₁
      have h2 : |c₂| ^ 2 = c₂ ^ 2 := sq_abs c₂
      nlinarith
    have hsqrt := congrArg Real.sqrt hsq
    rwa [Real.sqrt_sq (abs_nonneg _), Real.sqrt_sq (abs_nonneg _)] at hsqrt
  have hmax_abs : max |c₁| |c₂| = (|c₁| + |c₂| + |c₁ + c₂|) / 2 := by
    rw [← hdiff, max_def]
    split_ifs with hle
    · rw [abs_of_nonpos (sub_nonpos.mpr hle)]; ring
    · rw [abs_of_nonneg (sub_nonneg.mpr (le_of_not_ge hle))]; ring
  have hmin_abs : min |c₁| |c₂| = (|c₁| + |c₂| - |c₁ + c₂|) / 2 := by
    rw [← hdiff, min_def]
    split_ifs with hle
    · rw [abs_of_nonpos (sub_nonpos.mpr hle)]; ring
    · rw [abs_of_nonneg (sub_nonneg.mpr (le_of_not_ge hle))]; ring
  have hmax : max (|c₁| / |c₁ + c₂|) (|c₂| / |c₁ + c₂|) = (curlCancelRatio c₁ c₂ + 1) / 2 := by
    have hdiv : max (|c₁| / |c₁ + c₂|) (|c₂| / |c₁ + c₂|) = max |c₁| |c₂| / |c₁ + c₂| := by
      rcases le_total |c₁| |c₂| with hle | hle
      · rw [max_eq_right hle, max_eq_right (div_le_div_of_nonneg_right hle hpos.le)]
      · rw [max_eq_left hle, max_eq_left (div_le_div_of_nonneg_right hle hpos.le)]
    rw [hdiv, hmax_abs]
    unfold curlCancelRatio
    field_simp [hpos.ne']
  have hmin : min (|c₁| / |c₁ + c₂|) (|c₂| / |c₁ + c₂|) = (curlCancelRatio c₁ c₂ - 1) / 2 := by
    have hdiv : min (|c₁| / |c₁ + c₂|) (|c₂| / |c₁ + c₂|) = min |c₁| |c₂| / |c₁ + c₂| := by
      rcases le_total |c₁| |c₂| with hle | hle
      · rw [min_eq_left hle, min_eq_left (div_le_div_of_nonneg_right hle hpos.le)]
      · rw [min_eq_right hle, min_eq_right (div_le_div_of_nonneg_right hle hpos.le)]
    rw [hdiv, hmin_abs]
    unfold curlCancelRatio
    field_simp [hpos.ne']
  refine ⟨hmax, hmin, ?_⟩
  intro ε
  rw [independent_layer1_unmasking_exact, independent_layer2_unmasking_exact]
  refine ⟨?_, ?_, ?_⟩
  · rw [← hmin]
    exact mul_le_mul_of_nonneg_left (min_le_left _ _) (abs_nonneg ε)
  · rw [← hmin]
    exact mul_le_mul_of_nonneg_left (min_le_right _ _) (abs_nonneg ε)
  · rw [← mul_max_of_nonneg _ _ (abs_nonneg ε), hmax]

/-- **Exact Unmasking Sign-Flip Criterion (`↔`):**
Independent Layer-1 perturbation `(1 - ε) * c₁ + c₂` strictly flips the sign of `c₁ + c₂`
if and only if `(c₁ + c₂) ^ 2 < ε * c₁ * (c₁ + c₂)`! -/
theorem unmasking_sign_flip_iff (c₁ c₂ ε : ℝ) :
    (c₁ + c₂) * ((1 - ε) * c₁ + c₂) < 0 ↔ (c₁ + c₂) ^ 2 < ε * c₁ * (c₁ + c₂) := by
  have h : (c₁ + c₂) * ((1 - ε) * c₁ + c₂) = (c₁ + c₂) ^ 2 - ε * c₁ * (c₁ + c₂) := by ring
  rw [h, sub_lt_zero]

/-- **Direct Bridge to `CompositionalCurvatureCancellation.residual_twoLayer_curl_decomposition`:**
For ANY 2-layer residual composition `g ∘ resBlock r₁` with `g(y) = c + ⟨w, y⟩ + r₂(y)`,
let `c₁ = ⟨w, vecCurl r₁ x₀ δ₁ δ₂⟩` (Layer-1 linear-channel curl) and
`c₂ = scalarCurl (r₂ ∘ resBlock r₁) x₀ δ₁ δ₂` (Layer-2 nonlinear curl). Then scaling `c₁` by
`(1 - ε)` while holding `c₂` fixed produces exact relative curl unmasking drift
`|ε| * (|c₁| / |scalarCurl (g ∘ resBlock r₁) x₀ δ₁ δ₂|)`! -/
theorem residual_twoLayer_curl_unmasking_exact
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (r₁ : E → E) (r₂ : E → ℝ) (c : ℝ) (w x₀ δ₁ δ₂ : E) (ε : ℝ) :
    let g : E → ℝ := fun y => c + inner ℝ w y + r₂ y
    let c₁ : ℝ := inner ℝ w (vecCurl r₁ x₀ δ₁ δ₂)
    let c₂ : ℝ := scalarCurl (r₂ ∘ resBlock r₁) x₀ δ₁ δ₂
    curlRelDrift (scalarCurl (g ∘ resBlock r₁) x₀ δ₁ δ₂) ((1 - ε) * c₁ + c₂) =
      |ε| * (|c₁| / |scalarCurl (g ∘ resBlock r₁) x₀ δ₁ δ₂|) := by
  intro g c₁ c₂
  have hdecomp : scalarCurl (g ∘ resBlock r₁) x₀ δ₁ δ₂ = c₁ + c₂ :=
    residual_twoLayer_curl_decomposition r₁ r₂ c w x₀ δ₁ δ₂
  rw [hdecomp]
  exact independent_layer1_unmasking_exact c₁ c₂ ε

/-- **Direct Bridge to `FloatCancellationFlipLaw` (Sharp IEEE-754 Compositional Curl Sign-Flip Law):**
For any positive net compositional curl `0 < c₁ + c₂` and Higham rounding envelope `0 ≤ γ`,
EVERY Higham-bounded floating-point evaluation of the 2-layer curl sum preserves `0 < flCurl`
**if and only if** `γ * curlCancelRatio c₁ c₂ < 1`! Moreover, any binary `RoundedEval u` of
`SumTree.add (.leaf c₁) (.leaf c₂)` stays strictly positive whenever `highamGamma 1 u * curlCancelRatio c₁ c₂ < 1`! -/
theorem float_rounding_curl_flip_sharp_iff {c₁ c₂ γ : ℝ}
    (hpos : 0 < c₁ + c₂) (hγ : 0 ≤ γ) :
    ((∀ flCurl : ℝ, HighamSumBound Finset.univ (twoLayerCancelFan c₁ c₂) γ flCurl → 0 < flCurl) ↔
      γ * curlCancelRatio c₁ c₂ < 1) ∧
    (∀ {u v : ℝ}, 0 ≤ u → u < 1 →
      highamGamma 1 u * curlCancelRatio c₁ c₂ < 1 →
      RoundedEval u (.add (.leaf c₁) (.leaf c₂)) v → 0 < v) := by
  have hmargin : fanMargin Finset.univ (twoLayerCancelFan c₁ c₂) = c₁ + c₂ := by
    unfold fanMargin twoLayerCancelFan; rw [Fin.sum_univ_two]; simp
  have hgross : grossMass Finset.univ (twoLayerCancelFan c₁ c₂) = |c₁| + |c₂| := by
    unfold grossMass twoLayerCancelFan; rw [Fin.sum_univ_two]; simp
  have hM : 0 < fanMargin Finset.univ (twoLayerCancelFan c₁ c₂) := by rwa [hmargin]
  have hbr := curlCancelRatio_eq_controlFlip_kappa hpos
  have hcs : curlCancelRatio c₁ c₂ = 2 * classShare Finset.univ (twoLayerCancelFan c₁ c₂) - 1 :=
    hbr.1.trans hbr.2
  refine ⟨?_, ?_⟩
  · rw [hcs]
    exact rounding_only_sharp_iff hM hγ
  · intro u v hu hu1 hcond heval
    have hdepth : (SumTree.add (.leaf c₁) (.leaf c₂)).depth = 1 := rfl
    have hexact : (SumTree.add (.leaf c₁) (.leaf c₂)).exactSum =
        fanMargin Finset.univ (twoLayerCancelFan c₁ c₂) := by
      rw [hmargin]; rfl
    have habs : (SumTree.add (.leaf c₁) (.leaf c₂)).absSum =
        grossMass Finset.univ (twoLayerCancelFan c₁ c₂) := by
      rw [hgross]; rfl
    rw [hcs] at hcond
    exact tree_rounding_safe_margin hu (by simpa [hdepth] using hu1) hexact habs hM
      (by simpa [hdepth] using hcond) heval

end CancelRatioAndUnmasking

/-! ## Section 2: Clean Forward Equivalence vs. Arbitrary Perturbation Fragility -/

section CleanForwardEquivFragility

/-- Two maps that agree pointwise everywhere induce identically equal `DecisionCell`s for every
downstream classifier `D` (identical clean Region-Decision Topology!). -/
theorem clean_forward_equiv_decisionCell_eq {X Y L : Type*}
    (F₁ F₂ : X → Y) (heq : ∀ x : X, F₁ x = F₂ x) (D : Y → L) (y : L) :
    DecisionCell (D ∘ F₁) y = DecisionCell (D ∘ F₂) y := by
  ext x
  simp only [DecisionCell, Set.mem_setOf_eq, Function.comp_apply, heq x]

/-- **Clean Forward Equivalence vs. Arbitrary Perturbation Fragility:**
For EVERY clean 2-face curl `δ₀ > 0` and EVERY target amplification factor `M > 0`, constructs
TWO explicit 2-layer residual networks `(rA, gA)` and `(rB, gB)` on `ℝ³` such that:
1. **Identical Clean Forward Map Everywhere:** `∀ x, (gA ∘ resBlock rA) x = (gB ∘ resBlock rB) x`
   (hence identical clean `DecisionCell`s / RDT for EVERY downstream classifier `D`, and identical
   clean 2-face curl `δ₀` on `(0, e₀, e₁)`!);
2. **Zero Fragility on Network A:** scaling Layer 1 `rA ↦ (1 - ε) • rA` leaves BOTH the 2-face curl
   AND the entire forward map completely invariant (`0` drift for all `ε : ℝ`);
3. **Arbitrary Unmasking Fragility on Network B (`κ_curl = 2 M + 1 ≥ M`):** scaling ONLY Layer 1
   `rB ↦ (1 - ε) • rB` (holding Layer 2 `gB` exact!) produces:
   - exact cancellation ratio `curlCancelRatio (-(M * δ₀)) (δ₀ + M * δ₀) = 2 * M + 1 ≥ M`;
   - exact relative curl unmasking blowup `curlRelDrift δ₀ (scalarCurl (gB ∘ resBlock rB_ε) 0 e₀ e₁) = M * |ε|`
     for EVERY `ε : ℝ`;
   - exact pointwise output drift `|(gB ∘ resBlock rB_ε) x - (gB ∘ resBlock rB) x| = |ε| * M * δ₀ * |x₀ * x₁|`! -/
theorem clean_forward_equiv_arbitrary_fragility {δ₀ M : ℝ} (hδ₀ : 0 < δ₀) (hM : 0 < M) :
    ∃ (rA rB : EuclideanSpace ℝ (Fin 3) → EuclideanSpace ℝ (Fin 3))
      (gA gB : EuclideanSpace ℝ (Fin 3) → ℝ)
      (e₀ e₁ : EuclideanSpace ℝ (Fin 3)),
      (∀ x : EuclideanSpace ℝ (Fin 3), (gA ∘ resBlock rA) x = (gB ∘ resBlock rB) x) ∧
      (∀ (L : Type) (D : ℝ → L) (y : L),
        DecisionCell (D ∘ (gA ∘ resBlock rA)) y = DecisionCell (D ∘ (gB ∘ resBlock rB)) y) ∧
      scalarCurl (gA ∘ resBlock rA) 0 e₀ e₁ = δ₀ ∧
      scalarCurl (gB ∘ resBlock rB) 0 e₀ e₁ = δ₀ ∧
      M ≤ curlCancelRatio (-(M * δ₀)) (δ₀ + M * δ₀) ∧
      (∀ ε : ℝ,
        scalarCurl (gA ∘ resBlock (fun x => (1 - ε) • rA x)) 0 e₀ e₁ = δ₀ ∧
        curlRelDrift δ₀ (scalarCurl (gA ∘ resBlock (fun x => (1 - ε) • rA x)) 0 e₀ e₁) = 0) ∧
      (∀ ε : ℝ,
        scalarCurl (gB ∘ resBlock (fun x => (1 - ε) • rB x)) 0 e₀ e₁ = δ₀ + ε * (M * δ₀) ∧
        curlRelDrift δ₀ (scalarCurl (gB ∘ resBlock (fun x => (1 - ε) • rB x)) 0 e₀ e₁) =
          M * |ε| ∧
        ∀ x : EuclideanSpace ℝ (Fin 3),
          |(gB ∘ resBlock (fun z => (1 - ε) • rB z)) x - (gB ∘ resBlock rB) x| =
            |ε| * M * δ₀ * |x.ofLp 0 * x.ofLp 1|) := by
  let C : ℝ := M * δ₀
  let rA : EuclideanSpace ℝ (Fin 3) → EuclideanSpace ℝ (Fin 3) := fun _ => 0
  let gA : EuclideanSpace ℝ (Fin 3) → ℝ := fun y => y.ofLp 2 + δ₀ * y.ofLp 0 * y.ofLp 1
  let rB : EuclideanSpace ℝ (Fin 3) → EuclideanSpace ℝ (Fin 3) :=
    fun x => WithLp.toLp 2 ![0, 0, -(C * x.ofLp 0 * x.ofLp 1)]
  let gB : EuclideanSpace ℝ (Fin 3) → ℝ := fun y => y.ofLp 2 + (δ₀ + C) * y.ofLp 0 * y.ofLp 1
  let e₀ : EuclideanSpace ℝ (Fin 3) := WithLp.toLp 2 ![1, 0, 0]
  let e₁ : EuclideanSpace ℝ (Fin 3) := WithLp.toLp 2 ![0, 1, 0]
  have hfA : ∀ x : EuclideanSpace ℝ (Fin 3),
      (gA ∘ resBlock rA) x = x.ofLp 2 + δ₀ * x.ofLp 0 * x.ofLp 1 := by
    intro x
    simp only [Function.comp_apply, gA, resBlock, rA, add_zero]
  have hfB : ∀ x : EuclideanSpace ℝ (Fin 3),
      (gB ∘ resBlock rB) x = x.ofLp 2 + δ₀ * x.ofLp 0 * x.ofLp 1 := by
    intro x
    simp only [Function.comp_apply, gB, resBlock, rB, WithLp.ofLp_add, Pi.add_apply,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
      Matrix.head_cons, Matrix.tail_cons]
    ring
  have hclean : ∀ x : EuclideanSpace ℝ (Fin 3), (gA ∘ resBlock rA) x = (gB ∘ resBlock rB) x :=
    fun x => (hfA x).trans (hfB x).symm
  have hcurlA : scalarCurl (gA ∘ resBlock rA) 0 e₀ e₁ = δ₀ := by
    unfold scalarCurl vecCurl
    simp only [hfA, e₀, e₁, WithLp.ofLp_add, WithLp.ofLp_zero, Pi.add_apply, Pi.zero_apply,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
      Matrix.head_cons, Matrix.tail_cons]
    ring
  have hcurlB : scalarCurl (gB ∘ resBlock rB) 0 e₀ e₁ = δ₀ := by
    have hfun : gB ∘ resBlock rB = gA ∘ resBlock rA := funext fun x => (hclean x).symm
    rw [hfun, hcurlA]
  have hkap : M ≤ curlCancelRatio (-(M * δ₀)) (δ₀ + M * δ₀) := by
    unfold curlCancelRatio
    have hsum : -(M * δ₀) + (δ₀ + M * δ₀) = δ₀ := by ring
    have hCpos : 0 < M * δ₀ := mul_pos hM hδ₀
    rw [hsum, abs_neg, abs_of_pos hCpos, abs_of_pos (by linarith : 0 < δ₀ + M * δ₀),
      abs_of_pos hδ₀]
    have heq : (M * δ₀ + (δ₀ + M * δ₀)) / δ₀ = 2 * M + 1 := by field_simp [hδ₀.ne']; ring
    rw [heq]
    linarith
  refine ⟨rA, rB, gA, gB, e₀, e₁, hclean,
    fun L D y => clean_forward_equiv_decisionCell_eq _ _ hclean D y,
    hcurlA, hcurlB, hkap, ?_, ?_⟩
  · intro ε
    have hfun : (gA ∘ resBlock (fun x => (1 - ε) • rA x)) = (gA ∘ resBlock rA) := by
      funext x
      simp only [Function.comp_apply, resBlock, rA, smul_zero]
    rw [hfun, hcurlA]
    refine ⟨rfl, ?_⟩
    unfold curlRelDrift
    simp
  · intro ε
    have hfBε : ∀ x : EuclideanSpace ℝ (Fin 3),
        (gB ∘ resBlock (fun z => (1 - ε) • rB z)) x =
          x.ofLp 2 + (δ₀ + ε * C) * x.ofLp 0 * x.ofLp 1 := by
      intro x
      simp only [Function.comp_apply, gB, resBlock, rB, WithLp.ofLp_add, WithLp.ofLp_smul,
        Pi.add_apply, Pi.smul_apply, smul_eq_mul, Matrix.cons_val_zero, Matrix.cons_val_one,
        Matrix.cons_val_two, Matrix.head_cons, Matrix.tail_cons]
      ring
    have hcurlBε : scalarCurl (gB ∘ resBlock (fun x => (1 - ε) • rB x)) 0 e₀ e₁ =
        δ₀ + ε * C := by
      unfold scalarCurl vecCurl
      simp only [hfBε, e₀, e₁, WithLp.ofLp_add, WithLp.ofLp_zero, Pi.add_apply, Pi.zero_apply,
        Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
        Matrix.head_cons, Matrix.tail_cons]
      ring
    refine ⟨hcurlBε, ?_, ?_⟩
    · rw [hcurlBε]
      unfold curlRelDrift
      have hsub : δ₀ + ε * C - δ₀ = ε * (M * δ₀) := by dsimp only [C]; ring
      rw [hsub, abs_mul, abs_mul, abs_of_pos hM, abs_of_pos hδ₀]
      field_simp [hδ₀.ne']
    · intro x
      rw [hfBε x, hfB x]
      have hsub : x.ofLp 2 + (δ₀ + ε * C) * x.ofLp 0 * x.ofLp 1 -
          (x.ofLp 2 + δ₀ * x.ofLp 0 * x.ofLp 1) = ε * M * δ₀ * (x.ofLp 0 * x.ofLp 1) := by
        dsimp only [C]; ring
      rw [hsub, abs_mul, abs_mul, abs_mul, abs_of_pos hM, abs_of_pos hδ₀]

/-- **Arbitrarily Small Layer-1 Perturbation Flips Decision Sign of Clean-Identical Network:**
For EVERY clean margin `δ₀ > 0` and EVERY arbitrarily small perturbation `ε > 0`, constructs two
clean-identical 2-layer networks `(rA, gA)` and `(rB, gB)` on `ℝ³` and input `x* = (1, 1, 0)` where
BOTH clean outputs equal `δ₀ > 0`, yet scaling Layer 1 by `(1 + ε)` leaves Network A at `δ₀ > 0`
while strictly flipping Network B negative (`< 0`)! -/
theorem clean_forward_equiv_arbitrary_decision_flip {δ₀ ε : ℝ} (hδ₀ : 0 < δ₀) (hε : 0 < ε) :
    ∃ (rA rB : EuclideanSpace ℝ (Fin 3) → EuclideanSpace ℝ (Fin 3))
      (gA gB : EuclideanSpace ℝ (Fin 3) → ℝ)
      (xStar : EuclideanSpace ℝ (Fin 3)),
      (∀ x : EuclideanSpace ℝ (Fin 3), (gA ∘ resBlock rA) x = (gB ∘ resBlock rB) x) ∧
      (gA ∘ resBlock rA) xStar = δ₀ ∧
      (gB ∘ resBlock rB) xStar = δ₀ ∧
      0 < (gA ∘ resBlock (fun z => (1 + ε) • rA z)) xStar ∧
      (gB ∘ resBlock (fun z => (1 + ε) • rB z)) xStar < 0 := by
  let C : ℝ := 2 * δ₀ / ε
  let rA : EuclideanSpace ℝ (Fin 3) → EuclideanSpace ℝ (Fin 3) := fun _ => 0
  let gA : EuclideanSpace ℝ (Fin 3) → ℝ := fun y => y.ofLp 2 + δ₀ * y.ofLp 0 * y.ofLp 1
  let rB : EuclideanSpace ℝ (Fin 3) → EuclideanSpace ℝ (Fin 3) :=
    fun x => WithLp.toLp 2 ![0, 0, -(C * x.ofLp 0 * x.ofLp 1)]
  let gB : EuclideanSpace ℝ (Fin 3) → ℝ := fun y => y.ofLp 2 + (δ₀ + C) * y.ofLp 0 * y.ofLp 1
  let xStar : EuclideanSpace ℝ (Fin 3) := WithLp.toLp 2 ![1, 1, 0]
  have hfA : ∀ x : EuclideanSpace ℝ (Fin 3),
      (gA ∘ resBlock rA) x = x.ofLp 2 + δ₀ * x.ofLp 0 * x.ofLp 1 := by
    intro x
    simp only [Function.comp_apply, gA, resBlock, rA, add_zero]
  have hfB : ∀ x : EuclideanSpace ℝ (Fin 3),
      (gB ∘ resBlock rB) x = x.ofLp 2 + δ₀ * x.ofLp 0 * x.ofLp 1 := by
    intro x
    simp only [Function.comp_apply, gB, resBlock, rB, WithLp.ofLp_add, Pi.add_apply,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
      Matrix.head_cons, Matrix.tail_cons]
    ring
  refine ⟨rA, rB, gA, gB, xStar, fun x => (hfA x).trans (hfB x).symm, ?_, ?_, ?_, ?_⟩
  · rw [hfA]
    simp only [xStar, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
      Matrix.head_cons, Matrix.tail_cons]
    ring
  · rw [hfB]
    simp only [xStar, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
      Matrix.head_cons, Matrix.tail_cons]
    ring
  · simp only [Function.comp_apply, gA, resBlock, rA, smul_zero, add_zero, xStar,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
      Matrix.head_cons, Matrix.tail_cons]
    linarith
  · simp only [Function.comp_apply, gB, resBlock, rB, WithLp.ofLp_add, WithLp.ofLp_smul,
      Pi.add_apply, Pi.smul_apply, smul_eq_mul, xStar, Matrix.cons_val_zero, Matrix.cons_val_one,
      Matrix.cons_val_two, Matrix.head_cons, Matrix.tail_cons]
    have hεC : ε * C = 2 * δ₀ := by
      dsimp only [C]
      field_simp [hε.ne']
    linarith

/-- **Unmasked Global Affine-Surrogate Impossibility Floors on Clean-Linear Networks:**
For EVERY hidden cancellation strength `C > 0`, constructs a 2-layer residual network `(r₁, g)` on
`ℝ³` whose clean composed map is **EXACTLY LINEAR** (`∀ x, (g ∘ resBlock r₁) x = x₂`, hence `0`
clean 2-face curl and `0` clean affine-surrogate error!), yet scaling Layer 1 by `(1 - ε)` unmasks
exact 2-face curl `ε * C`, forcing EVERY global affine surrogate `x ↦ c + ⟨w, x⟩` on `ℝ³` to incur
`L² ≥ (ε * C)² / 4` and worst-corner `L∞ ≥ |ε * C| / 4` impossibility floors! -/
theorem unmasked_clean_linear_affine_floors (C : ℝ) :
    ∃ (r₁ : EuclideanSpace ℝ (Fin 3) → EuclideanSpace ℝ (Fin 3))
      (g : EuclideanSpace ℝ (Fin 3) → ℝ)
      (e₀ e₁ : EuclideanSpace ℝ (Fin 3)),
      (∀ x : EuclideanSpace ℝ (Fin 3), (g ∘ resBlock r₁) x = x.ofLp 2) ∧
      (∀ x₀ : EuclideanSpace ℝ (Fin 3), scalarCurl (g ∘ resBlock r₁) x₀ e₀ e₁ = 0) ∧
      (∀ (ε : ℝ),
        scalarCurl (g ∘ resBlock (fun x => (1 - ε) • r₁ x)) 0 e₀ e₁ = ε * C ∧
        ∀ (c : ℝ) (w : EuclideanSpace ℝ (Fin 3)),
          let fε := g ∘ resBlock (fun x => (1 - ε) • r₁ x)
          let emb := sliceParallelogram 0 e₀ e₁
          (ε * C) ^ 2 / 4 ≤
            (fε (emb ∅) - (c + inner ℝ w (emb ∅))) ^ 2 +
            (fε (emb {1}) - (c + inner ℝ w (emb {1}))) ^ 2 +
            (fε (emb {0}) - (c + inner ℝ w (emb {0}))) ^ 2 +
            (fε (emb {0, 1}) - (c + inner ℝ w (emb {0, 1}))) ^ 2 ∧
          ∃ U ∈ ({∅, {1}, {0}, {0, 1}} : Finset (Finset (Fin 2))),
            |ε * C| / 4 ≤ |fε (emb U) - (c + inner ℝ w (emb U))|) := by
  let r₁ : EuclideanSpace ℝ (Fin 3) → EuclideanSpace ℝ (Fin 3) :=
    fun x => WithLp.toLp 2 ![0, 0, -(C * x.ofLp 0 * x.ofLp 1)]
  let g : EuclideanSpace ℝ (Fin 3) → ℝ := fun y => y.ofLp 2 + C * y.ofLp 0 * y.ofLp 1
  let e₀ : EuclideanSpace ℝ (Fin 3) := WithLp.toLp 2 ![1, 0, 0]
  let e₁ : EuclideanSpace ℝ (Fin 3) := WithLp.toLp 2 ![0, 1, 0]
  have hw := two_layer_nonlinear_residual_exact_cancellation_witness C
  refine ⟨r₁, g, e₀, e₁, hw.2.2.1, hw.2.2.2, ?_⟩
  intro ε
  have hfε : ∀ x : EuclideanSpace ℝ (Fin 3),
      (g ∘ resBlock (fun z => (1 - ε) • r₁ z)) x = x.ofLp 2 + (ε * C) * x.ofLp 0 * x.ofLp 1 := by
    intro x
    simp only [Function.comp_apply, g, resBlock, r₁, WithLp.ofLp_add, WithLp.ofLp_smul,
      Pi.add_apply, Pi.smul_apply, smul_eq_mul, Matrix.cons_val_zero, Matrix.cons_val_one,
      Matrix.cons_val_two, Matrix.head_cons, Matrix.tail_cons]
    ring
  have hcurl : scalarCurl (g ∘ resBlock (fun x => (1 - ε) • r₁ x)) 0 e₀ e₁ = ε * C := by
    unfold scalarCurl vecCurl
    simp only [hfε, e₀, e₁, WithLp.ofLp_add, WithLp.ofLp_zero, Pi.add_apply, Pi.zero_apply,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
      Matrix.head_cons, Matrix.tail_cons]
    ring
  refine ⟨hcurl, fun c w => ?_⟩
  have hfl := slice_twoFaceCurl_global_affine_floors
    (g ∘ resBlock (fun x => (1 - ε) • r₁ x)) 0 e₀ e₁ c w
  dsimp only at hfl
  rw [← scalarCurl_eq_slice_twoFaceCurl, hcurl] at hfl
  exact hfl

end CleanForwardEquivFragility

/-! ## Section 3: Paired Co-Scaling Rescue & Common/Differential-Mode Decomposition -/

section PairedCoscalingRescue

/-- **Exact Common-Mode / Differential-Mode Perturbation Decomposition Identity:**
For arbitrary independent layerwise relative perturbations `ε₁, ε₂`:
`((1 - ε₁) c₁ + (1 - ε₂) c₂) - (c₁ + c₂) = -((ε₁ + ε₂)/2) (c₁ + c₂) - ((ε₁ - ε₂)/2) (c₁ - c₂)`. -/
theorem curl_perturbation_common_diff_identity (c₁ c₂ ε₁ ε₂ : ℝ) :
    ((1 - ε₁) * c₁ + (1 - ε₂) * c₂) - (c₁ + c₂) =
      -((ε₁ + ε₂) / 2) * (c₁ + c₂) - ((ε₁ - ε₂) / 2) * (c₁ - c₂) := by
  ring

/-- **Common-Mode vs. Differential-Mode Relative Curl Drift Envelope:**
Common-mode perturbation `(ε₁ + ε₂)/2` enters unamplified (`1×`), whereas differential-mode
perturbation `(ε₁ - ε₂)/2` is amplified by the full cancellation ratio `κ_curl(c₁, c₂)`! -/
theorem curl_perturbation_common_diff_bound {c₁ c₂ : ℝ} (hne : c₁ + c₂ ≠ 0) (ε₁ ε₂ : ℝ) :
    curlRelDrift (c₁ + c₂) ((1 - ε₁) * c₁ + (1 - ε₂) * c₂) ≤
      |ε₁ + ε₂| / 2 + |ε₁ - ε₂| / 2 * curlCancelRatio c₁ c₂ := by
  have hpos : 0 < |c₁ + c₂| := abs_pos.mpr hne
  unfold curlRelDrift curlCancelRatio
  rw [curl_perturbation_common_diff_identity]
  have htri : |-((ε₁ + ε₂) / 2) * (c₁ + c₂) - ((ε₁ - ε₂) / 2) * (c₁ - c₂)| ≤
      |((ε₁ + ε₂) / 2) * (c₁ + c₂)| + |((ε₁ - ε₂) / 2) * (c₁ - c₂)| := by
    have h1 := abs_sub (-((ε₁ + ε₂) / 2) * (c₁ + c₂)) (((ε₁ - ε₂) / 2) * (c₁ - c₂))
    simpa only [neg_mul, abs_neg] using h1
  have hsub_le : |c₁ - c₂| ≤ |c₁| + |c₂| := abs_sub c₁ c₂
  have hterm1 : |((ε₁ + ε₂) / 2) * (c₁ + c₂)| = |ε₁ + ε₂| / 2 * |c₁ + c₂| := by
    rw [abs_mul, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
  have hterm2 : |((ε₁ - ε₂) / 2) * (c₁ - c₂)| ≤ |ε₁ - ε₂| / 2 * (|c₁| + |c₂|) := by
    rw [abs_mul, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    exact mul_le_mul_of_nonneg_left hsub_le (div_nonneg (abs_nonneg _) (by norm_num))
  have hnum : |-((ε₁ + ε₂) / 2) * (c₁ + c₂) - ((ε₁ - ε₂) / 2) * (c₁ - c₂)| ≤
      |ε₁ + ε₂| / 2 * |c₁ + c₂| + |ε₁ - ε₂| / 2 * (|c₁| + |c₂|) := by
    linarith
  rw [div_le_iff₀ hpos]
  have hrhs : (|ε₁ + ε₂| / 2 + |ε₁ - ε₂| / 2 * ((|c₁| + |c₂|) / |c₁ + c₂|)) * |c₁ + c₂| =
      |ε₁ + ε₂| / 2 * |c₁ + c₂| + |ε₁ - ε₂| / 2 * (|c₁| + |c₂|) := by
    field_simp [hpos.ne']
  linarith

/-- **Exact Attainment in Pure Differential Mode (`ε₁ = -ε₂ = ε`, opposite-sign layers):**
When Layers 1 and 2 have opposing signs (`c₁ * c₂ ≤ 0`) and receive opposite relative perturbations
`ε₁ = ε, ε₂ = -ε`, relative curl drift equals **`|ε| * κ_curl(c₁, c₂)` EXACTLY**! -/
theorem curl_perturbation_pure_diff_exact {c₁ c₂ : ℝ}
    (hopp : c₁ * c₂ ≤ 0) (ε : ℝ) :
    curlRelDrift (c₁ + c₂) ((1 - ε) * c₁ + (1 + ε) * c₂) = |ε| * curlCancelRatio c₁ c₂ := by
  have hdiff : |c₁ - c₂| = |c₁| + |c₂| := by
    have hmul : |c₁| * |c₂| = -(c₁ * c₂) := by
      rw [← abs_mul, abs_of_nonpos hopp]
    have hsq : |c₁ - c₂| ^ 2 = (|c₁| + |c₂|) ^ 2 := by
      rw [sq_abs]
      have h1 : |c₁| ^ 2 = c₁ ^ 2 := sq_abs c₁
      have h2 : |c₂| ^ 2 = c₂ ^ 2 := sq_abs c₂
      nlinarith
    have hsqrt := congrArg Real.sqrt hsq
    rwa [Real.sqrt_sq (abs_nonneg _),
      Real.sqrt_sq (add_nonneg (abs_nonneg _) (abs_nonneg _))] at hsqrt
  unfold curlRelDrift curlCancelRatio
  have hsub : ((1 - ε) * c₁ + (1 + ε) * c₂) - (c₁ + c₂) = -(ε * (c₁ - c₂)) := by ring
  rw [hsub, abs_neg, abs_mul, hdiff, mul_div_assoc]

/-- **Paired Co-Scaling Rescue Theorem (`ε₁ = ε₂ = ε`):**
Under correlated co-scaling `(1 - ε) * c₁ + (1 - ε) * c₂`, the differential mode vanishes
identically, so for EVERY nonzero `c₁ + c₂ ≠ 0` (regardless of how gigantic `κ_curl` is!):
1. Exact relative curl drift equals **`|ε|`** (100% independent of `κ_curl`!);
2. For EVERY `ε < 1`, the sign of the compositional curl is **STRICTLY PRESERVED**:
   `0 < ((1 - ε) * c₁ + (1 - ε) * c₂) * (c₁ + c₂)`! -/
theorem paired_coscaling_rescue {c₁ c₂ : ℝ} (hne : c₁ + c₂ ≠ 0) (ε : ℝ) :
    curlRelDrift (c₁ + c₂) ((1 - ε) * c₁ + (1 - ε) * c₂) = |ε| ∧
    (ε < 1 → 0 < ((1 - ε) * c₁ + (1 - ε) * c₂) * (c₁ + c₂)) := by
  have hpos : 0 < |c₁ + c₂| := abs_pos.mpr hne
  refine ⟨?_, ?_⟩
  · unfold curlRelDrift
    have hsub : ((1 - ε) * c₁ + (1 - ε) * c₂) - (c₁ + c₂) = -(ε * (c₁ + c₂)) := by ring
    rw [hsub, abs_neg, abs_mul, mul_div_cancel_right₀ _ hpos.ne']
  · intro hlt
    have hfac : ((1 - ε) * c₁ + (1 - ε) * c₂) * (c₁ + c₂) = (1 - ε) * (c₁ + c₂) ^ 2 := by ring
    rw [hfac]
    exact mul_pos (sub_pos.mpr hlt) (sq_pos_of_ne_zero hne)

/-- **Exact Sharp Amplification Gap (Independent Perturbation vs. Paired Co-Scaling):**
Whenever `c₁ * c₂ ≤ 0`, `c₁ + c₂ ≠ 0`, and `ε ≠ 0`, the ratio of independent layerwise relative
curl drift to paired co-scaling relative curl drift obeys:
- Layer-1 ratio `= |c₁| / |c₁ + c₂|`, Layer-2 ratio `= |c₂| / |c₁ + c₂|`;
- Minimum ratio over the two layers `= (κ_curl - 1) / 2`;
- Maximum ratio over the two layers `= (κ_curl + 1) / 2`! -/
theorem independent_vs_coscaling_amplification_gap {c₁ c₂ ε : ℝ}
    (hne : c₁ + c₂ ≠ 0) (hopp : c₁ * c₂ ≤ 0) (hε : ε ≠ 0) :
    let d_coscale := curlRelDrift (c₁ + c₂) ((1 - ε) * c₁ + (1 - ε) * c₂)
    let d_ind1 := curlRelDrift (c₁ + c₂) ((1 - ε) * c₁ + c₂)
    let d_ind2 := curlRelDrift (c₁ + c₂) (c₁ + (1 - ε) * c₂)
    d_ind1 / d_coscale = |c₁| / |c₁ + c₂| ∧
    d_ind2 / d_coscale = |c₂| / |c₁ + c₂| ∧
    min (d_ind1 / d_coscale) (d_ind2 / d_coscale) = (curlCancelRatio c₁ c₂ - 1) / 2 ∧
    max (d_ind1 / d_coscale) (d_ind2 / d_coscale) = (curlCancelRatio c₁ c₂ + 1) / 2 := by
  intro d_coscale d_ind1 d_ind2
  have hcos : d_coscale = |ε| := (paired_coscaling_rescue hne ε).1
  have h1 : d_ind1 = |ε| * (|c₁| / |c₁ + c₂|) := independent_layer1_unmasking_exact c₁ c₂ ε
  have h2 : d_ind2 = |ε| * (|c₂| / |c₁ + c₂|) := independent_layer2_unmasking_exact c₁ c₂ ε
  have hεpos : |ε| ≠ 0 := (abs_pos.mpr hε).ne'
  have hr1 : d_ind1 / d_coscale = |c₁| / |c₁ + c₂| := by
    rw [h1, hcos, mul_div_cancel_left₀ _ hεpos]
  have hr2 : d_ind2 / d_coscale = |c₂| / |c₁ + c₂| := by
    rw [h2, hcos, mul_div_cancel_left₀ _ hεpos]
  have hopp_ex := opposite_sign_layer_sensitivities_exact hne hopp
  exact ⟨hr1, hr2, by rw [hr1, hr2, hopp_ex.2.1], by rw [hr1, hr2, hopp_ex.1]⟩

/-- **Explicit 2-Layer Neural Architecture Paired Co-Scaling Rescue Witness:**
On the 2-layer nonlinear residual network `(rB, gB)` (`rB(x) = (0, 0, -C x₀ x₁)`,
`gB(y) = y₂ + (δ₀ + C) y₀ y₁`, clean curl `δ₀ > 0`, hidden cancellation `C > 0`):
1. Independent Layer-1 perturbation (`rB ↦ (1 - ε) • rB`, `gB` unscaled) suffers unbounded relative
   curl drift **`|ε| * (C / δ₀)`**;
2. Paired co-scaling (`rB ↦ (1 - ε) • rB` AND Layer-2 nonlinear branch `(δ₀ + C) ↦ (1 - ε)(δ₀ + C)`)
   rescues relative curl drift to **`|ε|` EXACTLY** (100% independent of `C`!), while preserving
   strict positivity of the 2-face curl for every `ε < 1`! -/
theorem two_layer_coscaling_rescue_witness {δ₀ C : ℝ} (hδ₀ : 0 < δ₀) (hC : 0 < C) :
    let rB : EuclideanSpace ℝ (Fin 3) → EuclideanSpace ℝ (Fin 3) :=
      fun x => WithLp.toLp 2 ![0, 0, -(C * x.ofLp 0 * x.ofLp 1)]
    let gB : EuclideanSpace ℝ (Fin 3) → ℝ := fun y => y.ofLp 2 + (δ₀ + C) * y.ofLp 0 * y.ofLp 1
    let gB_coscale : ℝ → EuclideanSpace ℝ (Fin 3) → ℝ :=
      fun ε y => y.ofLp 2 + (1 - ε) * (δ₀ + C) * y.ofLp 0 * y.ofLp 1
    let e₀ : EuclideanSpace ℝ (Fin 3) := WithLp.toLp 2 ![1, 0, 0]
    let e₁ : EuclideanSpace ℝ (Fin 3) := WithLp.toLp 2 ![0, 1, 0]
    scalarCurl (gB ∘ resBlock rB) 0 e₀ e₁ = δ₀ ∧
    (∀ ε : ℝ,
      curlRelDrift δ₀ (scalarCurl (gB ∘ resBlock (fun x => (1 - ε) • rB x)) 0 e₀ e₁) =
        |ε| * (C / δ₀) ∧
      curlRelDrift δ₀ (scalarCurl (gB_coscale ε ∘ resBlock (fun x => (1 - ε) • rB x)) 0 e₀ e₁) =
        |ε| ∧
      (ε < 1 → 0 < scalarCurl (gB_coscale ε ∘ resBlock (fun x => (1 - ε) • rB x)) 0 e₀ e₁)) := by
  intro rB gB gB_coscale e₀ e₁
  have hf_clean : ∀ x : EuclideanSpace ℝ (Fin 3),
      (gB ∘ resBlock rB) x = x.ofLp 2 + δ₀ * x.ofLp 0 * x.ofLp 1 := by
    intro x
    simp only [Function.comp_apply, gB, resBlock, rB, WithLp.ofLp_add, Pi.add_apply,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
      Matrix.head_cons, Matrix.tail_cons]
    ring
  have hcurl_clean : scalarCurl (gB ∘ resBlock rB) 0 e₀ e₁ = δ₀ := by
    unfold scalarCurl vecCurl
    simp only [hf_clean, e₀, e₁, WithLp.ofLp_add, WithLp.ofLp_zero, Pi.add_apply, Pi.zero_apply,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
      Matrix.head_cons, Matrix.tail_cons]
    ring
  refine ⟨hcurl_clean, fun ε => ?_⟩
  have hf_ind : ∀ x : EuclideanSpace ℝ (Fin 3),
      (gB ∘ resBlock (fun z => (1 - ε) • rB z)) x =
        x.ofLp 2 + (δ₀ + ε * C) * x.ofLp 0 * x.ofLp 1 := by
    intro x
    simp only [Function.comp_apply, gB, resBlock, rB, WithLp.ofLp_add, WithLp.ofLp_smul,
      Pi.add_apply, Pi.smul_apply, smul_eq_mul, Matrix.cons_val_zero, Matrix.cons_val_one,
      Matrix.cons_val_two, Matrix.head_cons, Matrix.tail_cons]
    ring
  have hf_co : ∀ x : EuclideanSpace ℝ (Fin 3),
      (gB_coscale ε ∘ resBlock (fun z => (1 - ε) • rB z)) x =
        x.ofLp 2 + ((1 - ε) * δ₀) * x.ofLp 0 * x.ofLp 1 := by
    intro x
    simp only [Function.comp_apply, gB_coscale, resBlock, rB, WithLp.ofLp_add, WithLp.ofLp_smul,
      Pi.add_apply, Pi.smul_apply, smul_eq_mul, Matrix.cons_val_zero, Matrix.cons_val_one,
      Matrix.cons_val_two, Matrix.head_cons, Matrix.tail_cons]
    ring
  have hcurl_ind : scalarCurl (gB ∘ resBlock (fun x => (1 - ε) • rB x)) 0 e₀ e₁ = δ₀ + ε * C := by
    unfold scalarCurl vecCurl
    simp only [hf_ind, e₀, e₁, WithLp.ofLp_add, WithLp.ofLp_zero, Pi.add_apply, Pi.zero_apply,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
      Matrix.head_cons, Matrix.tail_cons]
    ring
  have hcurl_co : scalarCurl (gB_coscale ε ∘ resBlock (fun x => (1 - ε) • rB x)) 0 e₀ e₁ =
      (1 - ε) * δ₀ := by
    unfold scalarCurl vecCurl
    simp only [hf_co, e₀, e₁, WithLp.ofLp_add, WithLp.ofLp_zero, Pi.add_apply, Pi.zero_apply,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
      Matrix.head_cons, Matrix.tail_cons]
    ring
  refine ⟨?_, ?_, ?_⟩
  · rw [hcurl_ind]
    unfold curlRelDrift
    have hsub : δ₀ + ε * C - δ₀ = ε * C := by ring
    rw [hsub, abs_mul, abs_of_pos hC, abs_of_pos hδ₀, mul_div_assoc]
  · rw [hcurl_co]
    unfold curlRelDrift
    have hsub : (1 - ε) * δ₀ - δ₀ = -(ε * δ₀) := by ring
    rw [hsub, abs_neg, abs_mul, abs_of_pos hδ₀, mul_div_cancel_right₀ _ hδ₀.ne']
  · intro hlt
    rw [hcurl_co]
    exact mul_pos (sub_pos.mpr hlt) hδ₀

/-- **Direct Separation Against `ControlFlipLaw`'s Coordinatewise Adversarial Box:**
For EVERY positive net curl `0 < c₁ + c₂` and EVERY perturbation radius
`ε ∈ (flipRadius Finset.univ (twoLayerCancelFan c₁ c₂), 1)`:
1. The worst-case independent/adversarial coordinatewise perturbation `adversarialPert` at radius
   `ε` is admissible AND strictly **flips the net curl negative (`< 0`)**;
2. Paired co-scaling `(1 - ε)` at the **EXACT SAME radius `ε`** is ALSO admissible AND strictly
   **preserves positive net curl (`> 0`)** with relative drift exactly `|ε|`! -/
theorem controlFlip_box_vs_coscaling_separation {c₁ c₂ ε : ℝ}
    (hpos : 0 < c₁ + c₂)
    (hgt : flipRadius Finset.univ (twoLayerCancelFan c₁ c₂) < ε)
    (hlt1 : ε < 1) :
    let f := twoLayerCancelFan c₁ c₂
    (AdmissibleRel Finset.univ f ε (adversarialPert f ε) ∧
      fanMargin Finset.univ (fun i => f i + adversarialPert f ε i) < 0) ∧
    (AdmissibleRel Finset.univ f ε (fun i => -(ε * f i)) ∧
      0 < fanMargin Finset.univ (fun i => f i + -(ε * f i)) ∧
      curlRelDrift (c₁ + c₂) (fanMargin Finset.univ (fun i => f i + -(ε * f i))) = |ε|) := by
  intro f
  have hmargin : fanMargin Finset.univ f = c₁ + c₂ := by
    unfold fanMargin f twoLayerCancelFan; rw [Fin.sum_univ_two]; simp
  have hM : 0 < fanMargin Finset.univ f := by rwa [hmargin]
  have hεpos : 0 < ε := lt_trans (flipRadius_pos hM) hgt
  have hadv := adversary_flips_of_gt_flipRadius hM hgt
  have hco_adm : AdmissibleRel Finset.univ f ε (fun i => -(ε * f i)) := by
    intro i _
    rw [abs_neg, abs_mul, abs_of_pos hεpos]
  have hco_margin : fanMargin Finset.univ (fun i => f i + -(ε * f i)) =
      (1 - ε) * c₁ + (1 - ε) * c₂ := by
    unfold fanMargin f twoLayerCancelFan
    rw [Fin.sum_univ_two]
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
    ring
  refine ⟨hadv, hco_adm, ?_, ?_⟩
  · rw [hco_margin]
    have hfac : (1 - ε) * c₁ + (1 - ε) * c₂ = (1 - ε) * (c₁ + c₂) := by ring
    rw [hfac]
    exact mul_pos (sub_pos.mpr hlt1) hpos
  · rw [hco_margin]
    exact (paired_coscaling_rescue hpos.ne' ε).1

end PairedCoscalingRescue

end AtlasWhitebox.Editing.HiddenCancellationUnmasking
