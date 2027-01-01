import Mathlib
import AtlasWhitebox.Crystallization.MibAlgebra
import AtlasWhitebox.Crystallization.MibTrack1Laws
import AtlasWhitebox.DecisionContracts.ControlFlipLaw
import AtlasWhitebox.Editing.HiddenCancellationUnmasking

/-!
# Unified Cancellation Identities & Universal `StrictMono` Static Warp `CMD` Blowup (`MonotoneWarpCMDBlowup`)

Machine-checked (`0 sorry`, 3 standard axioms `[Classical.choice, Quot.sound, propext]`, pure
`NO DATA` general-law extent) synthesis bridging `MibAlgebra`, `MibTrack1Laws`,
`ControlFlipLaw`, and `HiddenCancellationUnmasking`:

1. **Section 1 — Unified Exact Cancellation Identities (`cancelFraction` ↔ `ControlFlipLaw` ↔ `HiddenCancellationUnmasking`):**
   - For any finite signed attribution fan `(S, μ)` with positive net margin `0 < fanMargin S μ`,
     proves exact identities linking `MibTrack1Laws.cancelFraction S μ` (`c ∈ [0, 1)`) to
     `ControlFlipLaw`:
     - `flipRadius_eq_one_sub_cancelFraction`: `flipRadius S μ = 1 - c`,
     - `kappa_eq_inv_one_sub_cancelFraction`: `kappa S μ = (1 - c)⁻¹`,
     - `negMass_div_margin_eq_cancelFraction_div`: `negMass S μ / fanMargin S μ = c / (2 * (1 - c))`,
     - `classShare_eq_one_add_cancelFraction_div`: `classShare S μ = 1 + c / (2 * (1 - c))`,
     - `sharp_no_flip_iff_lt_one_sub_cancelFraction`: exact `ControlFlipLaw` coordinatewise-relative
       no-flip boundary `ε < 1 - c`.
   - Direct sign-agnostic bridge to `HiddenCancellationUnmasking`:
     - `curlCancelRatio_eq_inv_one_sub_cancelFraction`: `curlCancelRatio c₁ c₂ = (1 - c)⁻¹` for every
       `c₁ + c₂ ≠ 0`,
     - `opposite_sign_max_layer_sensitivity_eq_cancelFraction` (`= 1 + c / (2 * (1 - c))`) and
       `opposite_sign_min_layer_sensitivity_eq_cancelFraction` (`= c / (2 * (1 - c))`) whenever
       `c₁ * c₂ ≤ 0`.

2. **Section 2 — Universal `StrictMono` Static Attribution Warp Separation & `CMD` Blowup:**
   - Proves that ANY `StrictMono` static attribution warp `φ : ℝ → ℝ` fixing `0` (`φ 0 = 0`)
     strictly ranks every positive edge `e ∈ S_+` ahead of every negative edge `e ∈ S_-`
     (`strictMono_warp_strictly_separates_pos_neg`, `strictMono_warp_pos_filter_eq`,
     `strictMono_warp_neg_filter_eq`).
   - Proves that EVERY upper prefix `A` of `φ ∘ μ` at the `S_+` transition
     (`|S_+| ≤ |A| ≤ |S_{≥0}|`) — and equivalently every top-`r` prefix of any descending ranking
     of `φ ∘ μ` — has exact sum `posMass S μ` and normalized additive faithfulness
     `1 + c / (2 * (1 - c))`.
   - Via `MibTrack1Laws.trapezoidIntegral_eq_node_weights`, proves that on ANY monotone grid `x`
     containing the `S_+` transition at an interior node `k`,
     `((x_{k+1} - x_{k-1}) / 2) * (c / (2 * (1 - c))) ≤ cmd x f`,
     explicitly instantiated for `id`, `MibAlgebra.softCapNeg`, `MibTrack1Laws.powCapNeg`, and
     `MibTrack1Laws.balCapNeg`.
   - Proves explicit threshold divergence (`M < cmd x f` for every `c ≥ cancelThreshold w M`) and
     `Filter.Tendsto` divergence to `+∞` as `c → 1⁻`.

3. **Section 3 — Sequential `greedyMarginTrace` Uniform Rescue & Shared-Family Unbounded Separation:**
   - Proves the general ceiling `cmd x f ≤ B * gridWidth x` (`greedyMarginTrace_cmd_le`) for ANY
     faithfulness curve sampled from `MibTrack1Laws.greedyMarginTrace`, completely independent of
     `cancelFraction` and `kappa`.
   - On the shared `(2 m + 1)`-edge high-cancellation family `balancedWeight m a` (`1` signal edge
     `+1`, `m` positive edges `+a`, `m` negative edges `-a`, `0 < a < 1`, exact
     `cancelFraction = 2 m a / (1 + 2 m a)`):
     - EVERY `StrictMono` zero-fixing warp uniquely yields `staticBalancedCurve m a` with exact
       uniform-grid `CMD = (1 / 2 + m² a) / (2 m + 1)`;
     - `greedyMarginTrace` on the exact same edges yields `greedyBalancedCurve m a` with exact
       uniform-grid `CMD = (1 / 2 + m a) / (2 m + 1)` and exact `CMD = 0` on paired checkpoints;
     - At `m = N²`, `a = 1 / N` (`N ≥ 2`), `cancelFraction = 1 - (2 N + 1)⁻¹ → 1⁻`, static
       monotone-warp `CMD` exceeds any prescribed threshold `M`, greedy `CMD ≤ 1 / N → 0`, and
       their ratio satisfies `CMD_static / CMD_greedy ≥ N² / 2`!
-/

set_option autoImplicit false

namespace AtlasWhitebox.Crystallization.MonotoneWarpCMDBlowup

open scoped BigOperators
open Finset
open AtlasWhitebox.Crystallization.MibAlgebra
open AtlasWhitebox.Crystallization.MibTrack1Laws
open VerificationKernel.Foundations.DecisionContracts.ControlFlipLaw
open AtlasWhitebox.DecisionContracts.ControlFlipLaw
open AtlasWhitebox.Editing.HiddenCancellationUnmasking

/-!
## Section 1. Unified Exact Cancellation Identities (`cancelFraction` ↔ `ControlFlipLaw` ↔ `HiddenCancellationUnmasking`)
-/

section UnifiedCancellationIdentities

/-- **Exact `cancelFraction` ↔ `flipRadius` Identity:** whenever `0 < fanMargin S μ`,
`cancelFraction S μ = 1 - flipRadius S μ`. -/
theorem cancelFraction_eq_one_sub_flipRadius {ι : Type*} (S : Finset ι) (μ : ι → ℝ)
    (hM : 0 < fanMargin S μ) :
    cancelFraction S μ = 1 - flipRadius S μ := by
  have hGpos : 0 < grossMass S μ := grossMass_pos_of_margin_pos hM
  have hGne : ∑ i ∈ S, |μ i| ≠ 0 := hGpos.ne'
  unfold cancelFraction
  rw [if_neg hGne, flipRadius_eq_margin_div_grossMass]
  unfold fanMargin at hM ⊢
  unfold grossMass at hGpos ⊢
  rw [abs_of_pos hM]
  field_simp [hGne]

/-- **Exact `flipRadius` Identity in Terms of `cancelFraction`:** whenever `0 < fanMargin S μ`,
`flipRadius S μ = 1 - cancelFraction S μ`. -/
theorem flipRadius_eq_one_sub_cancelFraction {ι : Type*} (S : Finset ι) (μ : ι → ℝ)
    (hM : 0 < fanMargin S μ) :
    flipRadius S μ = 1 - cancelFraction S μ := by
  linarith [cancelFraction_eq_one_sub_flipRadius S μ hM]

/-- Strict sub-unity of `cancelFraction` under positive net margin (`c < 1`). -/
theorem cancelFraction_lt_one_of_margin_pos {ι : Type*} (S : Finset ι) (μ : ι → ℝ)
    (hM : 0 < fanMargin S μ) :
    cancelFraction S μ < 1 := by
  have hfr : 0 < flipRadius S μ := flipRadius_pos hM
  linarith [flipRadius_eq_one_sub_cancelFraction S μ hM]

/-- **Exact Condition-Number Identity (`κ = (1 - c)⁻¹`):** whenever `0 < fanMargin S μ`,
`ControlFlipLaw.kappa S μ = (1 - cancelFraction S μ)⁻¹`. -/
theorem kappa_eq_inv_one_sub_cancelFraction {ι : Type*} (S : Finset ι) (μ : ι → ℝ)
    (hM : 0 < fanMargin S μ) :
    kappa S μ = (1 - cancelFraction S μ)⁻¹ := by
  have hfr := flipRadius_eq_one_sub_cancelFraction S μ hM
  unfold flipRadius at hfr
  rw [← hfr, inv_inv]

/-- **Exact Opposing-Mass Overshoot Identity (`N / M = c / (2 * (1 - c))`):** whenever
`0 < fanMargin S μ`, the normalized opposing mass equals `c / (2 * (1 - c))`. -/
theorem negMass_div_margin_eq_cancelFraction_div {ι : Type*} (S : Finset ι) (μ : ι → ℝ)
    (hM : 0 < fanMargin S μ) :
    negMass S μ / fanMargin S μ =
      cancelFraction S μ / (2 * (1 - cancelFraction S μ)) := by
  have hc1 : 1 - cancelFraction S μ ≠ 0 :=
    sub_ne_zero.mpr (ne_of_gt (cancelFraction_lt_one_of_margin_pos S μ hM))
  have hkap : kappa S μ = (1 - cancelFraction S μ)⁻¹ :=
    kappa_eq_inv_one_sub_cancelFraction S μ hM
  have h2N : grossMass S μ - fanMargin S μ = 2 * negMass S μ := by
    linarith [posMass_sub_negMass S μ, posMass_add_negMass S μ]
  have hkap_sub : kappa S μ - 1 = 2 * (negMass S μ / fanMargin S μ) := by
    unfold kappa
    have hMne : fanMargin S μ ≠ 0 := hM.ne'
    field_simp [hMne]
    linarith [h2N]
  rw [hkap] at hkap_sub
  field_simp [hc1] at hkap_sub ⊢
  linarith

/-- **Exact `classShare` Identity (`CS = 1 + c / (2 * (1 - c))`):** whenever `0 < fanMargin S μ`,
`ControlFlipLaw.classShare S μ = 1 + cancelFraction S μ / (2 * (1 - cancelFraction S μ))`. -/
theorem classShare_eq_one_add_cancelFraction_div {ι : Type*} (S : Finset ι) (μ : ι → ℝ)
    (hM : 0 < fanMargin S μ) :
    classShare S μ = 1 + cancelFraction S μ / (2 * (1 - cancelFraction S μ)) := by
  have hsplit : classShare S μ = 1 + negMass S μ / fanMargin S μ := by
    unfold classShare
    have hMne : fanMargin S μ ≠ 0 := hM.ne'
    have hPN := posMass_sub_negMass S μ
    field_simp [hMne]
    linarith
  rw [hsplit, negMass_div_margin_eq_cancelFraction_div S μ hM]

/-- **Sharp `ControlFlipLaw` No-Flip Equivalence in `cancelFraction` Form (`↔`):**
for `0 < fanMargin S μ` and `0 ≤ ε`, every coordinatewise-relative perturbation at radius `ε`
strictly preserves positive margin iff `ε < 1 - cancelFraction S μ`. -/
theorem sharp_no_flip_iff_lt_one_sub_cancelFraction {ι : Type*} (S : Finset ι) (μ : ι → ℝ)
    (hM : 0 < fanMargin S μ) {ε : ℝ} (hε : 0 ≤ ε) :
    (∀ δ : ι → ℝ, AdmissibleRel S μ ε δ → 0 < fanMargin S (fun i => μ i + δ i)) ↔
      ε < 1 - cancelFraction S μ := by
  rw [← flipRadius_eq_one_sub_cancelFraction S μ hM]
  exact sharp_no_flip_iff hM hε

/-- **Sign-Agnostic Bridge to `HiddenCancellationUnmasking` (`κ_curl = (1 - c)⁻¹`):**
for EVERY nonzero 2-layer compositional curl sum `c₁ + c₂ ≠ 0`,
`curlCancelRatio c₁ c₂ = (1 - cancelFraction Finset.univ (twoLayerCancelFan c₁ c₂))⁻¹`. -/
theorem curlCancelRatio_eq_inv_one_sub_cancelFraction {c₁ c₂ : ℝ} (hne : c₁ + c₂ ≠ 0) :
    curlCancelRatio c₁ c₂ =
      (1 - cancelFraction Finset.univ (twoLayerCancelFan c₁ c₂))⁻¹ := by
  have hsum : ∑ i : Fin 2, twoLayerCancelFan c₁ c₂ i = c₁ + c₂ := by
    unfold twoLayerCancelFan
    rw [Fin.sum_univ_two]
    simp
  have habs : ∑ i : Fin 2, |twoLayerCancelFan c₁ c₂ i| = |c₁| + |c₂| := by
    unfold twoLayerCancelFan
    rw [Fin.sum_univ_two]
    simp
  have hpos_sum : 0 < |c₁ + c₂| := abs_pos.mpr hne
  have hpos_abs : 0 < |c₁| + |c₂| := lt_of_lt_of_le hpos_sum (abs_add_le c₁ c₂)
  unfold cancelFraction curlCancelRatio
  rw [hsum, habs, if_neg hpos_abs.ne']
  have h1c : 1 - (|c₁| + |c₂| - |c₁ + c₂|) / (|c₁| + |c₂|) = |c₁ + c₂| / (|c₁| + |c₂|) := by
    field_simp [hpos_abs.ne']
    ring
  rw [h1c, inv_div]

/-- **Opposite-Sign Worst-Layer Sensitivity in `cancelFraction` Form (`1 + c / (2 * (1 - c))`):**
for opposing 2-layer curls (`c₁ * c₂ ≤ 0`, `c₁ + c₂ ≠ 0`), the worse independent-layer unmasking
multiplier equals `1 + c / (2 * (1 - c))` identically. -/
theorem opposite_sign_max_layer_sensitivity_eq_cancelFraction {c₁ c₂ : ℝ}
    (hne : c₁ + c₂ ≠ 0) (hopp : c₁ * c₂ ≤ 0) :
    max (|c₁| / |c₁ + c₂|) (|c₂| / |c₁ + c₂|) =
      1 + cancelFraction Finset.univ (twoLayerCancelFan c₁ c₂) /
        (2 * (1 - cancelFraction Finset.univ (twoLayerCancelFan c₁ c₂))) := by
  have hmax := (opposite_sign_layer_sensitivities_exact hne hopp).1
  have hkap := curlCancelRatio_eq_inv_one_sub_cancelFraction hne
  have h1c_ne : 1 - cancelFraction Finset.univ (twoLayerCancelFan c₁ c₂) ≠ 0 := by
    have hpos : 0 < curlCancelRatio c₁ c₂ := lt_of_lt_of_le zero_lt_one (curlCancelRatio_ge_one hne)
    rw [hkap] at hpos
    exact (inv_pos.mp hpos).ne'
  rw [hmax, hkap]
  field_simp [h1c_ne]
  ring

/-- **Opposite-Sign Smaller-Layer Sensitivity in `cancelFraction` Form (`c / (2 * (1 - c))`):**
for opposing 2-layer curls (`c₁ * c₂ ≤ 0`, `c₁ + c₂ ≠ 0`), even the smaller independent-layer
unmasking multiplier equals `c / (2 * (1 - c))` identically. -/
theorem opposite_sign_min_layer_sensitivity_eq_cancelFraction {c₁ c₂ : ℝ}
    (hne : c₁ + c₂ ≠ 0) (hopp : c₁ * c₂ ≤ 0) :
    min (|c₁| / |c₁ + c₂|) (|c₂| / |c₁ + c₂|) =
      cancelFraction Finset.univ (twoLayerCancelFan c₁ c₂) /
        (2 * (1 - cancelFraction Finset.univ (twoLayerCancelFan c₁ c₂))) := by
  have hmin := (opposite_sign_layer_sensitivities_exact hne hopp).2.1
  have hkap := curlCancelRatio_eq_inv_one_sub_cancelFraction hne
  have h1c_ne : 1 - cancelFraction Finset.univ (twoLayerCancelFan c₁ c₂) ≠ 0 := by
    have hpos : 0 < curlCancelRatio c₁ c₂ := lt_of_lt_of_le zero_lt_one (curlCancelRatio_ge_one hne)
    rw [hkap] at hpos
    exact (inv_pos.mp hpos).ne'
  rw [hmin, hkap]
  field_simp [h1c_ne]
  ring

end UnifiedCancellationIdentities

/-!
## Section 2. Universal `StrictMono` Static Attribution Warp Separation & `CMD` Blowup
-/

section MonotoneWarpCMDBlowupSection

/-- Positive-attribution edge set `S_+ = {e ∈ S | 0 < μ e}`. -/
noncomputable def posEdgeSet {ι : Type*} [DecidableEq ι] (S : Finset ι) (μ : ι → ℝ) : Finset ι :=
  letI := Classical.propDecidable
  S.filter fun e => 0 < μ e

/-- Nonnegative-attribution edge set `S_{≥0} = {e ∈ S | 0 ≤ μ e}`. -/
noncomputable def nonnegEdgeSet {ι : Type*} [DecidableEq ι] (S : Finset ι) (μ : ι → ℝ) : Finset ι :=
  letI := Classical.propDecidable
  S.filter fun e => 0 ≤ μ e

/-- Negative-attribution edge set `S_- = {e ∈ S | μ e < 0}`. -/
noncomputable def negEdgeSet {ι : Type*} [DecidableEq ι] (S : Finset ι) (μ : ι → ℝ) : Finset ι :=
  letI := Classical.propDecidable
  S.filter fun e => μ e < 0

/-- `A` is an upper prefix of `score` on `S`: `A ⊆ S` and no excluded element of `S` strictly
outscores an included element of `A`. -/
def IsUpperPrefix {ι : Type*} (S : Finset ι) (score : ι → ℝ) (A : Finset ι) : Prop :=
  A ⊆ S ∧ ∀ a ∈ A, ∀ b ∈ S, score a < score b → b ∈ A

/-- Normalized additive circuit faithfulness `f(A) = (∑_{e ∈ A} μ e) / fanMargin S μ`. -/
noncomputable def additiveFaithfulness {ι : Type*} (S : Finset ι) (μ : ι → ℝ) (A : Finset ι) : ℝ :=
  (∑ e ∈ A, μ e) / fanMargin S μ

/-- **Universal Strict `S_+` / `S_-` Separation:** ANY `StrictMono` static attribution warp `φ`
fixing `0` ranks every positive edge strictly above `0` and strictly ahead of every negative edge. -/
theorem strictMono_warp_strictly_separates_pos_neg {ι : Type*} [DecidableEq ι]
    (S : Finset ι) (μ : ι → ℝ) (φ : ℝ → ℝ)
    (hmono : StrictMono φ) (_h0 : φ 0 = 0)
    {e_pos e_neg : ι} (hpos : e_pos ∈ posEdgeSet S μ) (hneg : e_neg ∈ negEdgeSet S μ) :
    φ (μ e_neg) < φ (μ e_pos) := by
  have hp : 0 < μ e_pos := by
    simpa [posEdgeSet] using (Finset.mem_filter.mp hpos).2
  have hn : μ e_neg < 0 := by
    simpa [negEdgeSet] using (Finset.mem_filter.mp hneg).2
  exact hmono (lt_trans hn hp)

/-- **Exact Positive-Set Invariance:** every `StrictMono` warp fixing `0` preserves `{e ∈ S | 0 < score e}`
identically (`S_+`). -/
theorem strictMono_warp_pos_filter_eq {ι : Type*} [DecidableEq ι]
    (S : Finset ι) (μ : ι → ℝ) (φ : ℝ → ℝ)
    (hmono : StrictMono φ) (h0 : φ 0 = 0) :
    (letI := Classical.propDecidable; S.filter fun e => 0 < φ (μ e)) = posEdgeSet S μ := by
  classical
  ext e
  simp only [posEdgeSet, Finset.mem_filter]
  constructor
  · rintro ⟨he, hlt⟩
    refine ⟨he, ?_⟩
    rw [← h0] at hlt
    exact hmono.lt_iff_lt.mp hlt
  · rintro ⟨he, hlt⟩
    refine ⟨he, ?_⟩
    rw [← h0]
    exact hmono hlt

/-- **Exact Negative-Set Invariance:** every `StrictMono` warp fixing `0` preserves `{e ∈ S | score e < 0}`
identically (`S_-`). -/
theorem strictMono_warp_neg_filter_eq {ι : Type*} [DecidableEq ι]
    (S : Finset ι) (μ : ι → ℝ) (φ : ℝ → ℝ)
    (hmono : StrictMono φ) (h0 : φ 0 = 0) :
    (letI := Classical.propDecidable; S.filter fun e => φ (μ e) < 0) = negEdgeSet S μ := by
  classical
  ext e
  simp only [negEdgeSet, Finset.mem_filter]
  constructor
  · rintro ⟨he, hlt⟩
    refine ⟨he, ?_⟩
    rw [← h0] at hlt
    exact hmono.lt_iff_lt.mp hlt
  · rintro ⟨he, hlt⟩
    refine ⟨he, ?_⟩
    rw [← h0]
    exact hmono hlt

/-- Any upper prefix `A` of `φ ∘ μ` with cardinality `≥ |S_+ |` must contain all of `S_+`. -/
theorem strictMono_warp_upper_prefix_pos_subset {ι : Type*} [DecidableEq ι]
    (S A : Finset ι) (μ : ι → ℝ) (φ : ℝ → ℝ)
    (hmono : StrictMono φ) (hupper : IsUpperPrefix S (fun e => φ (μ e)) A)
    (hlo : (posEdgeSet S μ).card ≤ A.card) :
    posEdgeSet S μ ⊆ A := by
  classical
  intro b hb
  by_contra hbA
  have hbS : b ∈ S := (Finset.mem_filter.mp hb).1
  have hbpos : 0 < μ b := (Finset.mem_filter.mp hb).2
  have hsub : A ⊆ (posEdgeSet S μ).erase b := by
    intro a ha
    have haS : a ∈ S := hupper.1 ha
    have hne : a ≠ b := fun h => hbA (h ▸ ha)
    have hnotlt : ¬ (φ (μ a) < φ (μ b)) := fun hlt => hbA (hupper.2 a ha b hbS hlt)
    have hle : μ b ≤ μ a := hmono.le_iff_le.mp (le_of_not_gt hnotlt)
    exact Finset.mem_erase.mpr ⟨hne, Finset.mem_filter.mpr ⟨haS, lt_of_lt_of_le hbpos hle⟩⟩
  have hcard : A.card ≤ ((posEdgeSet S μ).erase b).card := Finset.card_le_card hsub
  have herase : ((posEdgeSet S μ).erase b).card < (posEdgeSet S μ).card :=
    Finset.card_erase_lt_of_mem hb
  omega

/-- Any upper prefix `A` of `φ ∘ μ` with cardinality `≤ |S_{≥0}|` contains zero negative edges
(`A ⊆ S_{≥0}`). -/
theorem strictMono_warp_upper_prefix_subset_nonneg {ι : Type*} [DecidableEq ι]
    (S A : Finset ι) (μ : ι → ℝ) (φ : ℝ → ℝ)
    (hmono : StrictMono φ) (hupper : IsUpperPrefix S (fun e => φ (μ e)) A)
    (hhi : A.card ≤ (nonnegEdgeSet S μ).card) :
    A ⊆ nonnegEdgeSet S μ := by
  classical
  intro a ha
  by_contra han
  have haS : a ∈ S := hupper.1 ha
  have haneg : μ a < 0 := by
    by_contra hge
    exact han (Finset.mem_filter.mpr ⟨haS, le_of_not_gt hge⟩)
  have hsub : insert a (nonnegEdgeSet S μ) ⊆ A := by
    intro b hb
    rcases Finset.mem_insert.mp hb with rfl | hbn
    · exact ha
    · have hbS : b ∈ S := (Finset.mem_filter.mp hbn).1
      have hbnn : 0 ≤ μ b := (Finset.mem_filter.mp hbn).2
      exact hupper.2 a ha b hbS (hmono (lt_of_lt_of_le haneg hbnn))
  have hcard : (insert a (nonnegEdgeSet S μ)).card ≤ A.card := Finset.card_le_card hsub
  rw [Finset.card_insert_of_notMem han] at hcard
  omega

/-- **Exact `S_+` Transition Sum Identity:** every upper prefix `A` of a `StrictMono` warp `φ`
with `|S_+| ≤ |A| ≤ |S_{≥0}|` sums to `posMass S μ` identically. -/
theorem strictMono_warp_upper_prefix_sum_eq_posMass {ι : Type*} [DecidableEq ι]
    (S A : Finset ι) (μ : ι → ℝ) (φ : ℝ → ℝ)
    (hmono : StrictMono φ) (_h0 : φ 0 = 0)
    (hupper : IsUpperPrefix S (fun e => φ (μ e)) A)
    (hlo : (posEdgeSet S μ).card ≤ A.card)
    (hhi : A.card ≤ (nonnegEdgeSet S μ).card) :
    ∑ e ∈ A, μ e = posMass S μ := by
  classical
  have hpos_sub : posEdgeSet S μ ⊆ A :=
    strictMono_warp_upper_prefix_pos_subset S A μ φ hmono hupper hlo
  have hsub_nn : A ⊆ nonnegEdgeSet S μ :=
    strictMono_warp_upper_prefix_subset_nonneg S A μ φ hmono hupper hhi
  have hA_eq_pos : ∑ e ∈ A, μ e = ∑ e ∈ posEdgeSet S μ, μ e := by
    symm
    refine Finset.sum_subset hpos_sub fun e heA hePos => ?_
    have henn : 0 ≤ μ e := (Finset.mem_filter.mp (hsub_nn heA)).2
    have hnotpos : ¬ (0 < μ e) := fun h => hePos (Finset.mem_filter.mpr ⟨hupper.1 heA, h⟩)
    linarith
  rw [hA_eq_pos]
  unfold posMass
  have hpos_eq : ∑ e ∈ posEdgeSet S μ, μ e = ∑ e ∈ posEdgeSet S μ, max (μ e) 0 := by
    refine Finset.sum_congr rfl fun e he => ?_
    have hgt : 0 < μ e := (Finset.mem_filter.mp he).2
    rw [max_eq_left (le_of_lt hgt)]
  rw [hpos_eq]
  refine Finset.sum_subset (Finset.filter_subset _ S) fun e heS hePos => ?_
  have hle0 : μ e ≤ 0 := le_of_not_gt fun h => hePos (Finset.mem_filter.mpr ⟨heS, h⟩)
  exact max_eq_right hle0

/-- **Exact `S_+` Transition Faithfulness Overshoot:** at the `S_+` transition prefix `A` of ANY
`StrictMono` warp `φ` fixing `0`, normalized additive faithfulness equals
`1 + c / (2 * (1 - c))` identically. -/
theorem strictMono_warp_transition_faithfulness_eq {ι : Type*} [DecidableEq ι]
    (S A : Finset ι) (μ : ι → ℝ) (φ : ℝ → ℝ)
    (hM : 0 < fanMargin S μ) (hmono : StrictMono φ) (h0 : φ 0 = 0)
    (hupper : IsUpperPrefix S (fun e => φ (μ e)) A)
    (hlo : (posEdgeSet S μ).card ≤ A.card)
    (hhi : A.card ≤ (nonnegEdgeSet S μ).card) :
    additiveFaithfulness S μ A =
      1 + cancelFraction S μ / (2 * (1 - cancelFraction S μ)) := by
  unfold additiveFaithfulness
  rw [strictMono_warp_upper_prefix_sum_eq_posMass S A μ φ hmono h0 hupper hlo hhi]
  exact classShare_eq_one_add_cancelFraction_div S μ hM

/-- **Concrete Descending-Ranking Realization:** for ANY descending permutation `ord : Fin m ≃ S`
sorting `φ ∘ μ` in nonincreasing order (`Antitone`), the top-`r` prefix at any transition rank
`|S_+| ≤ r ≤ |S_{≥0}|` has exact sum `posMass S μ`. -/
theorem strictMono_warp_descending_rank_prefix_sum_eq_posMass {ι : Type*} [DecidableEq ι]
    {m : ℕ} (S : Finset ι) (μ : ι → ℝ) (φ : ℝ → ℝ)
    (ord : Fin m ≃ {e : ι // e ∈ S})
    (hmono : StrictMono φ) (h0 : φ 0 = 0)
    (hanti : Antitone fun j : Fin m => φ (μ (ord j).1))
    (r : ℕ) (hr_lo : (posEdgeSet S μ).card ≤ r) (hr_hi : r ≤ (nonnegEdgeSet S μ).card) :
    ∑ e ∈ (Finset.univ.filter fun j : Fin m => j.val < r).image (fun j => (ord j).1), μ e =
      posMass S μ := by
  classical
  set idx : Finset (Fin m) := Finset.univ.filter fun j : Fin m => j.val < r
  set A : Finset ι := idx.image fun j => (ord j).1
  have hinj : Function.Injective (fun j : Fin m => (ord j).1) :=
    Subtype.val_injective.comp ord.injective
  have hrm : r ≤ m := by
    have hm : m = S.card := by
      have hcard := Fintype.card_congr ord
      simpa using hcard
    have hnn_le : (nonnegEdgeSet S μ).card ≤ S.card := Finset.card_le_card (Finset.filter_subset _ S)
    omega
  have hAcard : A.card = r := by
    rw [Finset.card_image_of_injective _ hinj]
    have hidx : idx = Finset.univ.filter fun j : Fin m => j.val < r := rfl
    have heq : idx.card = (Finset.range r).card := by
      refine Finset.card_bij (fun (j : Fin m) _ => j.val) ?_ ?_ ?_
      · intro j hj
        exact Finset.mem_range.mpr (Finset.mem_filter.mp hj).2
      · intro j₁ _ j₂ _ hval
        exact Fin.ext hval
      · intro t ht
        have htr : t < r := Finset.mem_range.mp ht
        refine ⟨⟨t, lt_of_lt_of_le htr hrm⟩, ?_, rfl⟩
        exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, htr⟩
    simpa using heq
  have hupper : IsUpperPrefix S (fun e => φ (μ e)) A := by
    refine ⟨?_, ?_⟩
    · intro a ha
      rcases Finset.mem_image.mp ha with ⟨j, _, rfl⟩
      exact (ord j).2
    · intro a ha b hb hlt
      rcases Finset.mem_image.mp ha with ⟨ja, hja, rfl⟩
      let jb : Fin m := ord.symm ⟨b, hb⟩
      have hjb_eq : (ord jb).1 = b := by simp [jb]
      have hlt' : φ (μ (ord ja).1) < φ (μ (ord jb).1) := by simpa [hjb_eq] using hlt
      have hjb_lt_ja : jb < ja := by
        by_contra hnot
        have hle : ja ≤ jb := le_of_not_gt hnot
        exact not_lt_of_ge (hanti hle) hlt'
      have hja_lt : ja.val < r := (Finset.mem_filter.mp hja).2
      have hjb_mem : jb ∈ idx :=
        Finset.mem_filter.mpr ⟨Finset.mem_univ jb, lt_trans hjb_lt_ja hja_lt⟩
      exact Finset.mem_image.mpr ⟨jb, hjb_mem, hjb_eq⟩
  exact strictMono_warp_upper_prefix_sum_eq_posMass S A μ φ hmono h0 hupper
    (by omega) (by omega)

/-- **Single-Node Trapezoid `CMD` Lower Bound:** on any monotone grid `x : Fin (n + 2) → ℝ`,
`cmd x f` is bounded below by the node-weighted deviation `((x_{k+1} - x_{k-1}) / 2) * |1 - f_k|`
at EVERY interior node `k : Fin n`. -/
theorem cmd_interior_node_lower_bound {n : ℕ} (x f : Fin (n + 2) → ℝ) (k : Fin n)
    (hmono : ∀ i : Fin (n + 1), x i.castSucc ≤ x i.succ) :
    ((x k.succ.succ - x k.castSucc.castSucc) / 2) * |1 - f k.castSucc.succ| ≤ cmd x f := by
  unfold cmd
  rw [trapezoidIntegral_eq_node_weights x (fun j => |1 - f j|)]
  have h0 : 0 ≤ ((x 1 - x 0) / 2) * |1 - f 0| := by
    have hstep : x (0 : Fin (n + 1)).castSucc ≤ x (0 : Fin (n + 1)).succ := hmono 0
    have hdx : 0 ≤ x 1 - x 0 := by simpa using sub_nonneg.mpr hstep
    exact mul_nonneg (div_nonneg hdx (by norm_num)) (abs_nonneg _)
  have hlast :
      0 ≤ ((x (Fin.last (n + 1)) - x (Fin.last n).castSucc) / 2) * |1 - f (Fin.last (n + 1))| := by
    have hstep : x (Fin.last n).castSucc ≤ x (Fin.last n).succ := hmono (Fin.last n)
    have hdx : 0 ≤ x (Fin.last (n + 1)) - x (Fin.last n).castSucc := by
      have hls : (Fin.last n : Fin (n + 1)).succ = Fin.last (n + 1) := by ext; simp
      rw [← hls]
      exact sub_nonneg.mpr hstep
    exact mul_nonneg (div_nonneg hdx (by norm_num)) (abs_nonneg _)
  have hterm_nn : ∀ j : Fin n,
      0 ≤ ((x j.succ.succ - x j.castSucc.castSucc) / 2) * |1 - f j.castSucc.succ| := by
    intro j
    have h1 : x j.castSucc.castSucc ≤ x j.castSucc.succ := hmono j.castSucc
    have h2 : x j.succ.castSucc ≤ x j.succ.succ := hmono j.succ
    have heq : j.castSucc.succ = j.succ.castSucc := by ext; simp
    rw [← heq] at h2
    have hdx : 0 ≤ x j.succ.succ - x j.castSucc.castSucc := sub_nonneg.mpr (le_trans h1 h2)
    exact mul_nonneg (div_nonneg hdx (by norm_num)) (abs_nonneg _)
  have hsingle :
      ((x k.succ.succ - x k.castSucc.castSucc) / 2) * |1 - f k.castSucc.succ| ≤
        ∑ j : Fin n, ((x j.succ.succ - x j.castSucc.castSucc) / 2) * |1 - f j.castSucc.succ| :=
    Finset.single_le_sum (fun j _ => hterm_nn j) (Finset.mem_univ k)
  linarith

/-- **Universal `StrictMono` Static Warp `CMD` Blowup Floor:**
for ANY `StrictMono` static attribution warp `φ` fixing `0`, ANY monotone grid `x` containing the
`S_+` transition prefix `A` at interior node `k`,
`((x k.succ.succ - x k.castSucc.castSucc) / 2) * (c / (2 * (1 - c))) ≤ cmd x f`. -/
theorem strictMono_warp_transition_cmd_lower_bound {ι : Type*} [DecidableEq ι] {n : ℕ}
    (S A : Finset ι) (μ : ι → ℝ) (φ : ℝ → ℝ)
    (x f : Fin (n + 2) → ℝ) (k : Fin n)
    (hM : 0 < fanMargin S μ)
    (hmono_x : ∀ i : Fin (n + 1), x i.castSucc ≤ x i.succ)
    (hmono_φ : StrictMono φ) (h0 : φ 0 = 0)
    (hupper : IsUpperPrefix S (fun e => φ (μ e)) A)
    (hlo : (posEdgeSet S μ).card ≤ A.card)
    (hhi : A.card ≤ (nonnegEdgeSet S μ).card)
    (hf : f k.castSucc.succ = additiveFaithfulness S μ A) :
    ((x k.succ.succ - x k.castSucc.castSucc) / 2) *
        (cancelFraction S μ / (2 * (1 - cancelFraction S μ))) ≤
      cmd x f := by
  have hfaith := strictMono_warp_transition_faithfulness_eq S A μ φ hM hmono_φ h0 hupper hlo hhi
  have hc0 : 0 ≤ cancelFraction S μ := (cancelFraction_mem_Icc S μ).1
  have hc1 : 0 < 1 - cancelFraction S μ :=
    sub_pos.mpr (cancelFraction_lt_one_of_margin_pos S μ hM)
  have hover_nn : 0 ≤ cancelFraction S μ / (2 * (1 - cancelFraction S μ)) :=
    div_nonneg hc0 (by linarith)
  have habs : |1 - f k.castSucc.succ| = cancelFraction S μ / (2 * (1 - cancelFraction S μ)) := by
    rw [hf, hfaith]
    have hsub : 1 - (1 + cancelFraction S μ / (2 * (1 - cancelFraction S μ))) =
        -(cancelFraction S μ / (2 * (1 - cancelFraction S μ))) := by ring
    rw [hsub, abs_neg, abs_of_nonneg hover_nn]
  have hlb := cmd_interior_node_lower_bound x f k hmono_x
  rwa [habs] at hlb

private lemma softCapNeg_zero_eq {τ β : ℝ} : softCapNeg τ β 0 = 0 := by
  unfold softCapNeg
  simp

private lemma powCapNeg_zero_eq {τ β : ℝ} (hτ : 0 ≤ τ) : powCapNeg τ β 0 = 0 := by
  unfold powCapNeg
  have hlo : -τ ≤ (0 : ℝ) := by linarith
  simp [hlo]

private lemma balCapNeg_zero_eq {τ β θ : ℝ} (hτ : 0 ≤ τ) : balCapNeg τ β θ 0 = 0 := by
  exact balCapNeg_eq_self_of_ge (by linarith : -τ ≤ (0 : ℝ))

/-- **Explicit Instantiation 1 — Unwarped Signed Attribution (`id`):**
inherits the universal `c / (2 * (1 - c))` transition `CMD` floor identically. -/
theorem id_transition_cmd_lower_bound {ι : Type*} [DecidableEq ι] {n : ℕ}
    (S A : Finset ι) (μ : ι → ℝ) (x f : Fin (n + 2) → ℝ) (k : Fin n)
    (hM : 0 < fanMargin S μ)
    (hmono_x : ∀ i : Fin (n + 1), x i.castSucc ≤ x i.succ)
    (hupper : IsUpperPrefix S (fun e => id (μ e)) A)
    (hlo : (posEdgeSet S μ).card ≤ A.card)
    (hhi : A.card ≤ (nonnegEdgeSet S μ).card)
    (hf : f k.castSucc.succ = additiveFaithfulness S μ A) :
    ((x k.succ.succ - x k.castSucc.castSucc) / 2) *
        (cancelFraction S μ / (2 * (1 - cancelFraction S μ))) ≤
      cmd x f :=
  strictMono_warp_transition_cmd_lower_bound S A μ id x f k hM hmono_x
    strictMono_id rfl hupper hlo hhi hf

/-- **Explicit Instantiation 2 — Soft-Capped Inhibitory Warp (`MibAlgebra.softCapNeg τ β`):**
for every `τ ≥ 0` and `β > 0`, `softCapNeg τ β` inherits the identical `c / (2 * (1 - c))`
transition `CMD` blowup floor. -/
theorem softCapNeg_transition_cmd_lower_bound {ι : Type*} [DecidableEq ι] {n : ℕ}
    {τ β : ℝ} (hτ : 0 ≤ τ) (hβ : 0 < β)
    (S A : Finset ι) (μ : ι → ℝ) (x f : Fin (n + 2) → ℝ) (k : Fin n)
    (hM : 0 < fanMargin S μ)
    (hmono_x : ∀ i : Fin (n + 1), x i.castSucc ≤ x i.succ)
    (hupper : IsUpperPrefix S (fun e => softCapNeg τ β (μ e)) A)
    (hlo : (posEdgeSet S μ).card ≤ A.card)
    (hhi : A.card ≤ (nonnegEdgeSet S μ).card)
    (hf : f k.castSucc.succ = additiveFaithfulness S μ A) :
    ((x k.succ.succ - x k.castSucc.castSucc) / 2) *
        (cancelFraction S μ / (2 * (1 - cancelFraction S μ))) ≤
      cmd x f :=
  strictMono_warp_transition_cmd_lower_bound S A μ (softCapNeg τ β) x f k hM hmono_x
    (softCapNeg_strictMono hτ hβ) softCapNeg_zero_eq hupper hlo hhi hf

/-- **Explicit Instantiation 3 — Power-Tail Inhibitory Warp (`MibTrack1Laws.powCapNeg τ β`):**
for every `τ > 0` and `β > 0`, `powCapNeg τ β` inherits the identical `c / (2 * (1 - c))`
transition `CMD` blowup floor. -/
theorem powCapNeg_transition_cmd_lower_bound {ι : Type*} [DecidableEq ι] {n : ℕ}
    {τ β : ℝ} (hτ : 0 < τ) (hβ : 0 < β)
    (S A : Finset ι) (μ : ι → ℝ) (x f : Fin (n + 2) → ℝ) (k : Fin n)
    (hM : 0 < fanMargin S μ)
    (hmono_x : ∀ i : Fin (n + 1), x i.castSucc ≤ x i.succ)
    (hupper : IsUpperPrefix S (fun e => powCapNeg τ β (μ e)) A)
    (hlo : (posEdgeSet S μ).card ≤ A.card)
    (hhi : A.card ≤ (nonnegEdgeSet S μ).card)
    (hf : f k.castSucc.succ = additiveFaithfulness S μ A) :
    ((x k.succ.succ - x k.castSucc.castSucc) / 2) *
        (cancelFraction S μ / (2 * (1 - cancelFraction S μ))) ≤
      cmd x f :=
  strictMono_warp_transition_cmd_lower_bound S A μ (powCapNeg τ β) x f k hM hmono_x
    (powCapNeg_strictMono hτ hβ) (powCapNeg_zero_eq hτ.le) hupper hlo hhi hf

/-- **Explicit Instantiation 4 — Convex Power-Linear Balanced Warp (`MibTrack1Laws.balCapNeg τ β θ`):**
for every `τ > 0`, `β > 0`, `θ ∈ [0, 1]`, `balCapNeg τ β θ` inherits the identical `c / (2 * (1 - c))`
transition `CMD` blowup floor. -/
theorem balCapNeg_transition_cmd_lower_bound {ι : Type*} [DecidableEq ι] {n : ℕ}
    {τ β θ : ℝ} (hτ : 0 < τ) (hβ : 0 < β) (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1)
    (S A : Finset ι) (μ : ι → ℝ) (x f : Fin (n + 2) → ℝ) (k : Fin n)
    (hM : 0 < fanMargin S μ)
    (hmono_x : ∀ i : Fin (n + 1), x i.castSucc ≤ x i.succ)
    (hupper : IsUpperPrefix S (fun e => balCapNeg τ β θ (μ e)) A)
    (hlo : (posEdgeSet S μ).card ≤ A.card)
    (hhi : A.card ≤ (nonnegEdgeSet S μ).card)
    (hf : f k.castSucc.succ = additiveFaithfulness S μ A) :
    ((x k.succ.succ - x k.castSucc.castSucc) / 2) *
        (cancelFraction S μ / (2 * (1 - cancelFraction S μ))) ≤
      cmd x f :=
  strictMono_warp_transition_cmd_lower_bound S A μ (balCapNeg τ β θ) x f k hM hmono_x
    (balCapNeg_strictMono hτ hβ hθ0 hθ1) (balCapNeg_zero_eq hτ.le) hupper hlo hhi hf

/-- Explicit cancellation-fraction threshold `c₀(w, M) = 2 (max M 0 + 1) / (w + 2 (max M 0 + 1)) ∈ (0, 1)`
above which the static monotone-warp `CMD` floor strictly exceeds `M`. -/
noncomputable def cancelThreshold (w M : ℝ) : ℝ :=
  (2 * (max M 0 + 1)) / (w + 2 * (max M 0 + 1))

theorem cancelThreshold_pos {w : ℝ} (hw : 0 < w) (M : ℝ) :
    0 < cancelThreshold w M := by
  unfold cancelThreshold
  have hM' : 0 < max M 0 + 1 := by linarith [le_max_right M 0]
  exact div_pos (by linarith) (by linarith)

theorem cancelThreshold_lt_one {w : ℝ} (hw : 0 < w) (M : ℝ) :
    cancelThreshold w M < 1 := by
  unfold cancelThreshold
  have hM' : 0 < max M 0 + 1 := by linarith [le_max_right M 0]
  rw [div_lt_one (by linarith)]
  linarith

/-- **Explicit Threshold Blowup (`CMD > M` as `c → 1⁻`):**
for ANY prescribed threshold `M : ℝ`, ANY monotone grid `x` with positive node weight at interior
node `k` (`x k.castSucc.castSucc < x k.succ.succ`), ANY fan `(S, μ)` with
`cancelThreshold ((x k.succ.succ - x k.castSucc.castSucc) / 2) M ≤ cancelFraction S μ`, and ANY
`StrictMono` zero-fixing warp `φ`, `M < cmd x f` holds unconditionally. -/
theorem strictMono_warp_cmd_exceeds_threshold {ι : Type*} [DecidableEq ι] {n : ℕ}
    (S A : Finset ι) (μ : ι → ℝ) (φ : ℝ → ℝ)
    (x f : Fin (n + 2) → ℝ) (k : Fin n) (M : ℝ)
    (hM : 0 < fanMargin S μ)
    (hmono_x : ∀ i : Fin (n + 1), x i.castSucc ≤ x i.succ)
    (hw : x k.castSucc.castSucc < x k.succ.succ)
    (hc_ge : cancelThreshold ((x k.succ.succ - x k.castSucc.castSucc) / 2) M ≤ cancelFraction S μ)
    (hmono_φ : StrictMono φ) (h0 : φ 0 = 0)
    (hupper : IsUpperPrefix S (fun e => φ (μ e)) A)
    (hlo : (posEdgeSet S μ).card ≤ A.card)
    (hhi : A.card ≤ (nonnegEdgeSet S μ).card)
    (hf : f k.castSucc.succ = additiveFaithfulness S μ A) :
    M < cmd x f := by
  set w : ℝ := (x k.succ.succ - x k.castSucc.castSucc) / 2
  set c : ℝ := cancelFraction S μ
  set M' : ℝ := max M 0 + 1
  have hw_pos : 0 < w := by
    dsimp only [w]
    linarith
  have hM'_pos : 0 < M' := by
    dsimp only [M']
    linarith [le_max_right M 0]
  have hc_lt1 : c < 1 := cancelFraction_lt_one_of_margin_pos S μ hM
  have h1c_pos : 0 < 1 - c := sub_pos.mpr hc_lt1
  have hden_pos : 0 < w + 2 * M' := by linarith
  have hcross : 2 * M' ≤ c * (w + 2 * M') := by
    have htmp : (2 * M') / (w + 2 * M') ≤ c := hc_ge
    rwa [div_le_iff₀ hden_pos] at htmp
  have hfloor_ge : M' ≤ w * (c / (2 * (1 - c))) := by
    have h21c : 0 < 2 * (1 - c) := by linarith
    rw [show w * (c / (2 * (1 - c))) = (w * c) / (2 * (1 - c)) by ring, le_div_iff₀ h21c]
    nlinarith
  have hcmd := strictMono_warp_transition_cmd_lower_bound S A μ φ x f k hM hmono_x hmono_φ h0
    hupper hlo hhi hf
  change w * (c / (2 * (1 - c))) ≤ cmd x f at hcmd
  have hM_lt_M' : M < M' := by
    dsimp only [M']
    linarith [le_max_left M 0]
  linarith

/-- **Analytical Divergence Limit (`c → 1⁻`):** for every positive node weight `w > 0`,
the universal static-warp `CMD` floor `w * (c / (2 * (1 - c)))` diverges to `+∞` as `c → 1⁻`. -/
theorem cmd_floor_tendsto_atTop {w : ℝ} (hw : 0 < w) :
    Filter.Tendsto (fun c : ℝ => w * (c / (2 * (1 - c))))
      (nhdsWithin 1 (Set.Iio 1)) Filter.atTop := by
  rw [Filter.tendsto_atTop]
  intro M
  set c₀ : ℝ := cancelThreshold w M
  have hc₀_lt1 : c₀ < 1 := cancelThreshold_lt_one hw M
  filter_upwards [Ioo_mem_nhdsLT hc₀_lt1] with c hc
  have hM'_pos : 0 < max M 0 + 1 := by linarith [le_max_right M 0]
  have hden_pos : 0 < w + 2 * (max M 0 + 1) := by linarith
  have h1c_pos : 0 < 1 - c := sub_pos.mpr hc.2
  have hcross : 2 * (max M 0 + 1) ≤ c * (w + 2 * (max M 0 + 1)) := by
    have hle : c₀ ≤ c := le_of_lt hc.1
    unfold c₀ cancelThreshold at hle
    rwa [div_le_iff₀ hden_pos] at hle
  have hge : max M 0 + 1 ≤ w * (c / (2 * (1 - c))) := by
    have h21c : 0 < 2 * (1 - c) := by linarith
    rw [show w * (c / (2 * (1 - c))) = (w * c) / (2 * (1 - c)) by ring, le_div_iff₀ h21c]
    nlinarith
  linarith [le_max_left M 0]

end MonotoneWarpCMDBlowupSection

/-!
## Section 3. Sequential `greedyMarginTrace` Uniform Rescue & Shared-Family Unbounded Separation
-/

section GreedyRescueAndSeparation

/-- **General `greedyMarginTrace` Uniform `CMD` Ceiling (`≤ B * gridWidth x`):**
for ANY monotone grid `x`, ANY step bound `B`, and ANY faithfulness curve `f` sampled from
`MibTrack1Laws.greedyMarginTrace 1 S ps ns` under mass conservation `S + ps.sum - ns.sum = 1`
with all steps in `(0, B]` and `|S - 1| ≤ B`, `cmd x f ≤ B * gridWidth x` — completely
independent of `cancelFraction`, `kappa`, and circuit size! -/
theorem greedyMarginTrace_cmd_le {n : ℕ} (x f : Fin (n + 1) → ℝ)
    (B S : ℝ) (ps ns : List ℝ)
    (hmono_x : ∀ i : Fin n, x i.castSucc ≤ x i.succ)
    (hps : ∀ p ∈ ps, 0 < p ∧ p ≤ B)
    (hns : ∀ q ∈ ns, 0 < q ∧ q ≤ B)
    (hcur : |S - 1| ≤ B)
    (hcons : S + ps.sum - ns.sum = 1)
    (htrace : ∀ j : Fin (n + 1), f j ∈ greedyMarginTrace 1 S ps ns) :
    cmd x f ≤ B * gridWidth x := by
  have hpt : ∀ j : Fin (n + 1), |1 - f j| ≤ B := by
    intro j
    rw [abs_sub_comm]
    exact margin_tracking_trace_envelope 1 B ps ns S hps hns hcur hcons (f j) (htrace j)
  unfold cmd trapezoidIntegral
  calc
    ∑ i : Fin n, (x i.succ - x i.castSucc) * ((|1 - f i.castSucc| + |1 - f i.succ|) / 2)
      ≤ ∑ i : Fin n, (x i.succ - x i.castSucc) * ((B + B) / 2) := by
        refine Finset.sum_le_sum fun i _ => ?_
        have hdx : 0 ≤ x i.succ - x i.castSucc := sub_nonneg.mpr (hmono_x i)
        refine mul_le_mul_of_nonneg_left ?_ hdx
        linarith [hpt i.castSucc, hpt i.succ]
    _ = B * ∑ i : Fin n, (x i.succ - x i.castSucc) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => by ring
    _ = B * gridWidth x := by rw [sum_grid_steps x]

/-- Shared `(2 * m + 1)`-edge high-cancellation carrier universe:
`none` = unit signal edge (`+1`), `some (Sum.inl i)` = `m` positive cancellation edges (`+a`),
`some (Sum.inr j)` = `m` negative cancellation edges (`-a`). -/
abbrev BalancedEdge (m : ℕ) := Option (Fin m ⊕ Fin m)

/-- Edge attribution weights on `BalancedEdge m` with cancellation pair size `a`. -/
def balancedWeight (m : ℕ) (a : ℝ) : BalancedEdge m → ℝ
  | none => 1
  | some (Sum.inl _) => a
  | some (Sum.inr _) => -a

/-- Uniform density grid on `[0, 1]` with `N` equal subintervals (`N + 1` nodes). -/
noncomputable def uniformGrid (N : ℕ) : Fin (N + 1) → ℝ :=
  fun j => (j.val : ℝ) / (N : ℝ)

/-- Exact cumulative faithfulness trajectory forced by EVERY `StrictMono` static warp on
`balancedWeight m a` (`0 < a < 1`). -/
noncomputable def staticBalancedCurve (m : ℕ) (a : ℝ) : Fin (2 * m + 2) → ℝ :=
  fun j =>
    if j.val = 0 then 0
    else if j.val ≤ m + 1 then 1 + ((j.val - 1 : ℕ) : ℝ) * a
    else 1 + ((2 * m + 1 - j.val : ℕ) : ℝ) * a

/-- Exact cumulative faithfulness trajectory produced by `greedyMarginTrace` on the exact same
`balancedWeight m a` edges. -/
noncomputable def greedyBalancedCurve (m : ℕ) (a : ℝ) : Fin (2 * m + 2) → ℝ :=
  fun j =>
    if j.val = 0 then 0
    else if j.val % 2 = 1 then 1
    else 1 - a

theorem balancedWeight_fanMargin (m : ℕ) (a : ℝ) :
    fanMargin (Finset.univ : Finset (BalancedEdge m)) (balancedWeight m a) = 1 := by
  unfold fanMargin
  rw [Fintype.sum_option, Fintype.sum_sum_type]
  simp [balancedWeight]

theorem balancedWeight_posMass (m : ℕ) {a : ℝ} (ha : 0 ≤ a) :
    posMass (Finset.univ : Finset (BalancedEdge m)) (balancedWeight m a) = 1 + (m : ℝ) * a := by
  unfold posMass
  rw [Fintype.sum_option, Fintype.sum_sum_type]
  simp [balancedWeight, max_eq_left ha, max_eq_right (neg_nonpos.mpr ha)]

theorem balancedWeight_grossMass (m : ℕ) {a : ℝ} (ha : 0 ≤ a) :
    grossMass (Finset.univ : Finset (BalancedEdge m)) (balancedWeight m a) =
      1 + 2 * (m : ℝ) * a := by
  unfold grossMass
  rw [Fintype.sum_option, Fintype.sum_sum_type]
  simp [balancedWeight, abs_of_nonneg ha]
  ring

theorem balancedWeight_cancelFraction (m : ℕ) {a : ℝ} (ha : 0 ≤ a) :
    cancelFraction (Finset.univ : Finset (BalancedEdge m)) (balancedWeight m a) =
      (2 * (m : ℝ) * a) / (1 + 2 * (m : ℝ) * a) := by
  have hM : fanMargin (Finset.univ : Finset (BalancedEdge m)) (balancedWeight m a) = 1 :=
    balancedWeight_fanMargin m a
  have hG : grossMass (Finset.univ : Finset (BalancedEdge m)) (balancedWeight m a) =
      1 + 2 * (m : ℝ) * a := balancedWeight_grossMass m ha
  have hGpos : 0 < 1 + 2 * (m : ℝ) * a := by positivity
  unfold cancelFraction
  change (if grossMass Finset.univ (balancedWeight m a) = 0 then 0
    else (grossMass Finset.univ (balancedWeight m a) -
      |fanMargin Finset.univ (balancedWeight m a)|) /
      grossMass Finset.univ (balancedWeight m a)) = _
  rw [hM, hG, if_neg hGpos.ne', abs_one]
  ring

theorem balancedWeight_flipRadius (m : ℕ) {a : ℝ} (ha : 0 ≤ a) :
    flipRadius (Finset.univ : Finset (BalancedEdge m)) (balancedWeight m a) =
      (1 + 2 * (m : ℝ) * a)⁻¹ := by
  rw [flipRadius_eq_margin_div_grossMass, balancedWeight_fanMargin, balancedWeight_grossMass m ha,
    one_div]

theorem balancedWeight_kappa (m : ℕ) {a : ℝ} (ha : 0 ≤ a) :
    kappa (Finset.univ : Finset (BalancedEdge m)) (balancedWeight m a) =
      1 + 2 * (m : ℝ) * a := by
  unfold kappa
  rw [balancedWeight_grossMass m ha, balancedWeight_fanMargin, div_one]

theorem balancedWeight_classShare (m : ℕ) {a : ℝ} (ha : 0 ≤ a) :
    classShare (Finset.univ : Finset (BalancedEdge m)) (balancedWeight m a) =
      1 + (m : ℝ) * a := by
  unfold classShare
  rw [balancedWeight_posMass m ha, balancedWeight_fanMargin, div_one]

/-- **Universal Static-Warp Trajectory Uniqueness on `balancedWeight m a`:**
for `0 < a < 1`, EVERY `StrictMono` zero-fixing warp `φ` and EVERY upper prefix `A` of cardinality
`j` (`0 ≤ j ≤ 2 m + 1`) produces the exact faithfulness `staticBalancedCurve m a j` (zero
tie-breaking dependence!). -/
theorem strictMono_warp_balanced_prefix_faithfulness (m : ℕ) {a : ℝ} (ha0 : 0 < a) (ha1 : a < 1)
    (φ : ℝ → ℝ) (hmono : StrictMono φ) (_h0 : φ 0 = 0)
    (A : Finset (BalancedEdge m)) (j : Fin (2 * m + 2))
    (hupper : IsUpperPrefix Finset.univ (fun e => φ (balancedWeight m a e)) A)
    (hcard : A.card = j.val) :
    additiveFaithfulness Finset.univ (balancedWeight m a) A = staticBalancedCurve m a j := by
  classical
  unfold additiveFaithfulness
  rw [balancedWeight_fanMargin, div_one]
  unfold staticBalancedCurve
  -- Define the three weight strata: `{none}`, `pos`, `neg`.
  set S_pos : Finset (BalancedEdge m) := Finset.univ.image (fun i : Fin m => some (Sum.inl i))
  set S_neg : Finset (BalancedEdge m) := Finset.univ.image (fun i : Fin m => some (Sum.inr i))
  have hSpos_card : S_pos.card = m := by
    rw [Finset.card_image_of_injective]
    · simp
    · intro x y h; injection h with h'; injection h'
  have hSneg_card : S_neg.card = m := by
    rw [Finset.card_image_of_injective]
    · simp
    · intro x y h; injection h with h'; injection h'
  have hnone_not_pos : (none : BalancedEdge m) ∉ S_pos := by
    simp [S_pos]
  have hnone_not_neg : (none : BalancedEdge m) ∉ S_neg := by
    simp [S_neg]
  have hpos_neg_disj : Disjoint S_pos S_neg := by
    rw [Finset.disjoint_left]
    intro x hx hy
    rcases Finset.mem_image.mp hx with ⟨i, _, rfl⟩
    rcases Finset.mem_image.mp hy with ⟨j', _, h⟩
    cases h
  have huniv_eq : (Finset.univ : Finset (BalancedEdge m)) = insert none (S_pos ∪ S_neg) := by
    ext x
    simp only [Finset.mem_univ, Finset.mem_insert, Finset.mem_union, true_iff, S_pos, S_neg,
      Finset.mem_image]
    rcases x with _ | (i | i)
    · left; rfl
    · right; left; exact ⟨i, trivial, rfl⟩
    · right; right; exact ⟨i, trivial, rfl⟩
  by_cases hj0 : j.val = 0
  · rw [if_pos hj0]
    have hAempty : A = ∅ := Finset.card_eq_zero.mp (by omega)
    rw [hAempty, Finset.sum_empty]
  · rw [if_neg hj0]
    have hnone_mem : (none : BalancedEdge m) ∈ A := by
      have hne : A.Nonempty := Finset.card_pos.mp (by omega)
      obtain ⟨x, hx⟩ := hne
      rcases x with _ | (i | i)
      · exact hx
      · exact hupper.2 (some (Sum.inl i)) hx none (Finset.mem_univ _) (hmono (by simpa [balancedWeight] using ha1))
      · exact hupper.2 (some (Sum.inr i)) hx none (Finset.mem_univ _)
          (hmono (by simp only [balancedWeight]; linarith))
    by_cases hj_mid : j.val ≤ m + 1
    · rw [if_pos hj_mid]
      -- No negative edge can be in `A`.
      have hdisj_neg : Disjoint A S_neg := by
        rw [Finset.disjoint_left]
        intro x hx hxneg
        rcases Finset.mem_image.mp hxneg with ⟨r, _, rfl⟩
        have hsub : insert (none : BalancedEdge m) (insert (some (Sum.inr r)) S_pos) ⊆ A := by
          intro y hy
          rcases Finset.mem_insert.mp hy with rfl | hy1
          · exact hnone_mem
          · rcases Finset.mem_insert.mp hy1 with rfl | hy2
            · exact hx
            · rcases Finset.mem_image.mp hy2 with ⟨i, _, rfl⟩
              exact hupper.2 (some (Sum.inr r)) hx (some (Sum.inl i)) (Finset.mem_univ _)
                (hmono (by simp only [balancedWeight]; linarith))
        have hc1 : (some (Sum.inr r) : BalancedEdge m) ∉ S_pos := by simp [S_pos]
        have hc2 : (none : BalancedEdge m) ∉ insert (some (Sum.inr r)) S_pos := by
          simp [Finset.mem_insert, hnone_not_pos]
        have hle := Finset.card_le_card hsub
        rw [Finset.card_insert_of_notMem hc2, Finset.card_insert_of_notMem hc1, hSpos_card] at hle
        omega
      -- Every element of `A.erase none` lies in `S_pos`, hence has weight `a`.
      have hAer_sub : A.erase none ⊆ S_pos := by
        intro x hx
        have hxA : x ∈ A := Finset.mem_of_mem_erase hx
        have hxne : x ≠ none := (Finset.mem_erase.mp hx).1
        have hxU : x ∈ insert (none : BalancedEdge m) (S_pos ∪ S_neg) := by
          rw [← huniv_eq]; exact Finset.mem_univ x
        rcases Finset.mem_insert.mp hxU with rfl | hxU'
        · exact absurd rfl hxne
        · rcases Finset.mem_union.mp hxU' with hxp | hxn
          · exact hxp
          · exact absurd hxn (Finset.disjoint_left.mp hdisj_neg hxA)
      have hsum_er : ∑ e ∈ A.erase none, balancedWeight m a e = ((A.erase none).card : ℝ) * a := by
        have hconst : ∀ e ∈ A.erase none, balancedWeight m a e = a := by
          intro e he
          rcases Finset.mem_image.mp (hAer_sub he) with ⟨i, _, rfl⟩
          rfl
        rw [Finset.sum_congr rfl hconst, Finset.sum_const, nsmul_eq_mul]
      rw [← Finset.add_sum_erase A (balancedWeight m a) hnone_mem, hsum_er,
        Finset.card_erase_of_mem hnone_mem, hcard]
      rfl
    · rw [if_neg hj_mid]
      -- `A` must contain at least one negative edge, hence contains all of `S_pos`.
      have hSpos_sub : S_pos ⊆ A := by
        have hhas_neg : ∃ r : Fin m, (some (Sum.inr r) : BalancedEdge m) ∈ A := by
          by_contra hnoneg
          push Not at hnoneg
          have hA_sub : A ⊆ insert (none : BalancedEdge m) S_pos := by
            intro x hx
            rcases x with _ | (i | r)
            · exact Finset.mem_insert_self _ _
            · exact Finset.mem_insert_of_mem (Finset.mem_image.mpr ⟨i, Finset.mem_univ _, rfl⟩)
            · exact absurd hx (hnoneg r)
          have hle := Finset.card_le_card hA_sub
          rw [Finset.card_insert_of_notMem hnone_not_pos, hSpos_card] at hle
          omega
        obtain ⟨r, hrA⟩ := hhas_neg
        intro y hy
        rcases Finset.mem_image.mp hy with ⟨i, _, rfl⟩
        exact hupper.2 (some (Sum.inr r)) hrA (some (Sum.inl i)) (Finset.mem_univ _)
          (hmono (by simp only [balancedWeight]; linarith))
      set P : Finset (BalancedEdge m) := insert none S_pos
      have hP_sub : P ⊆ A := Finset.insert_subset hnone_mem hSpos_sub
      have hP_card : P.card = m + 1 := by
        dsimp only [P]
        rw [Finset.card_insert_of_notMem hnone_not_pos, hSpos_card]
      have hP_sum : ∑ e ∈ P, balancedWeight m a e = 1 + (m : ℝ) * a := by
        dsimp only [P]
        rw [Finset.sum_insert hnone_not_pos]
        have hconst : ∀ e ∈ S_pos, balancedWeight m a e = a := by
          intro e he
          rcases Finset.mem_image.mp he with ⟨i, _, rfl⟩
          rfl
        rw [Finset.sum_congr rfl hconst, Finset.sum_const, nsmul_eq_mul, hSpos_card]
        rfl
      have hdiff_sub : A \ P ⊆ S_neg := by
        intro x hx
        have hxnotP : x ∉ P := (Finset.mem_sdiff.mp hx).2
        rcases x with _ | (i | r)
        · exact absurd (Finset.mem_insert_self _ _) hxnotP
        · exact absurd (Finset.mem_insert_of_mem
            (Finset.mem_image.mpr ⟨i, Finset.mem_univ _, rfl⟩)) hxnotP
        · exact Finset.mem_image.mpr ⟨r, Finset.mem_univ _, rfl⟩
      have hdiff_sum : ∑ e ∈ A \ P, balancedWeight m a e = ((A \ P).card : ℝ) * (-a) := by
        have hconst : ∀ e ∈ A \ P, balancedWeight m a e = -a := by
          intro e he
          rcases Finset.mem_image.mp (hdiff_sub he) with ⟨r, _, rfl⟩
          rfl
        rw [Finset.sum_congr rfl hconst, Finset.sum_const, nsmul_eq_mul]
      have hsplit : ∑ e ∈ A, balancedWeight m a e =
          (∑ e ∈ P, balancedWeight m a e) + ∑ e ∈ A \ P, balancedWeight m a e := by
        rw [← Finset.sum_union Finset.disjoint_sdiff, Finset.union_sdiff_of_subset hP_sub]
      have hdiff_card : (A \ P).card = j.val - (m + 1) := by
        rw [Finset.card_sdiff_of_subset hP_sub, hcard, hP_card]
      rw [hsplit, hP_sum, hdiff_sum, hdiff_card]
      have hj_le : j.val ≤ 2 * m + 1 := Nat.le_of_lt_succ j.isLt
      have hj_gt : m + 1 < j.val := lt_of_not_ge hj_mid
      have hcast1 : ((j.val - (m + 1) : ℕ) : ℝ) = (j.val : ℝ) - ((m : ℝ) + 1) := by
        rw [Nat.cast_sub (le_of_lt hj_gt)]
        push_cast
        ring
      have hcast2 : ((2 * m + 1 - j.val : ℕ) : ℝ) = 2 * (m : ℝ) + 1 - (j.val : ℝ) := by
        rw [Nat.cast_sub hj_le]
        push_cast
        ring
      rw [hcast1, hcast2]
      ring

private lemma sum_range_odd_nat (m : ℕ) :
    ∑ r ∈ Finset.range m, (2 * (r : ℝ) + 1) = (m : ℝ) ^ 2 := by
  induction m with
  | zero => simp
  | succ m ih =>
    rw [Finset.sum_range_succ, ih]
    push_cast
    ring

/-- **Exact Closed-Form Uniform-Grid `CMD` of Every `StrictMono` Static Warp on `balancedWeight m a`:**
`cmd (uniformGrid (2 * m + 1)) (staticBalancedCurve m a) = (1 / 2 + m² * a) / (2 * m + 1)`. -/
theorem staticBalancedCurve_cmd_exact (m : ℕ) {a : ℝ} (ha : 0 ≤ a) :
    cmd (uniformGrid (2 * m + 1)) (staticBalancedCurve m a) =
      (1 / 2 + (m : ℝ) ^ 2 * a) / (2 * (m : ℝ) + 1) := by
  have hNpos : (0 : ℝ) < ((2 * m + 1 : ℕ) : ℝ) := by positivity
  have hNcast : ((2 * m + 1 : ℕ) : ℝ) = 2 * (m : ℝ) + 1 := by
    push_cast; ring
  have hdx : ∀ i : Fin (2 * m + 1),
      uniformGrid (2 * m + 1) i.succ - uniformGrid (2 * m + 1) i.castSucc =
        1 / ((2 * m + 1 : ℕ) : ℝ) := by
    intro i
    unfold uniformGrid
    simp only [Fin.val_succ, Fin.val_castSucc, Nat.cast_add, Nat.cast_one]
    field_simp [hNpos.ne']
    ring
  unfold cmd trapezoidIntegral
  simp_rw [hdx]
  rw [← Finset.mul_sum]
  -- Define pure-Nat deviation function matching `|1 - staticBalancedCurve m a j|`
  let dev : ℕ → ℝ := fun j =>
    if j = 0 then 1
    else if j ≤ m + 1 then ((j - 1 : ℕ) : ℝ) * a
    else ((2 * m + 1 - j : ℕ) : ℝ) * a
  have hdev : ∀ j : Fin (2 * m + 2), |1 - staticBalancedCurve m a j| = dev j.val := by
    intro j
    unfold staticBalancedCurve
    dsimp only [dev]
    split_ifs with h0 hle
    · norm_num
    · have hnn : 0 ≤ ((j.val - 1 : ℕ) : ℝ) * a := mul_nonneg (Nat.cast_nonneg _) ha
      rw [show 1 - (1 + ((j.val - 1 : ℕ) : ℝ) * a) = -(((j.val - 1 : ℕ) : ℝ) * a) by ring,
        abs_neg, abs_of_nonneg hnn]
    · have hnn : 0 ≤ ((2 * m + 1 - j.val : ℕ) : ℝ) * a := mul_nonneg (Nat.cast_nonneg _) ha
      rw [show 1 - (1 + ((2 * m + 1 - j.val : ℕ) : ℝ) * a) = -(((2 * m + 1 - j.val : ℕ) : ℝ) * a) by ring,
        abs_neg, abs_of_nonneg hnn]
  have hsum_range :
      (∑ i : Fin (2 * m + 1),
        (|1 - staticBalancedCurve m a i.castSucc| + |1 - staticBalancedCurve m a i.succ|) / 2) =
        ∑ i ∈ Finset.range (2 * m + 1), (dev i + dev (i + 1)) / 2 := by
    simp_rw [hdev]
    exact Fin.sum_univ_eq_sum_range (fun i => (dev i + dev (i + 1)) / 2) (2 * m + 1)
  rw [hsum_range]
  have hsplit1 :
      ∑ i ∈ Finset.range (2 * m + 1), (dev i + dev (i + 1)) / 2 =
        (dev 0 + dev 1) / 2 +
        (∑ r ∈ Finset.range m, (dev (1 + r) + dev (1 + r + 1)) / 2) +
        (∑ s ∈ Finset.range m, (dev (m + 1 + s) + dev (m + 1 + s + 1)) / 2) := by
    have h2m : 2 * m + 1 = (1 + m) + m := by omega
    rw [h2m, Finset.sum_range_add, Finset.sum_range_add, Finset.sum_range_one]
    have hidx : ∀ s ∈ Finset.range m, 1 + m + s = m + 1 + s := fun s _ => by omega
    congr 1
    refine Finset.sum_congr rfl fun s hs => by rw [hidx s hs]
  have h0_val : (dev 0 + dev 1) / 2 = 1 / 2 := by
    dsimp only [dev]
    simp
  have hup_val :
      (∑ r ∈ Finset.range m, (dev (1 + r) + dev (1 + r + 1)) / 2) = (m : ℝ) ^ 2 * a / 2 := by
    have hterm : ∀ r ∈ Finset.range m,
        (dev (1 + r) + dev (1 + r + 1)) / 2 = (a / 2) * (2 * (r : ℝ) + 1) := by
      intro r hr
      have hrm : r < m := Finset.mem_range.mp hr
      have h1 : dev (1 + r) = (r : ℝ) * a := by
        dsimp only [dev]
        rw [if_neg (by omega), if_pos (by omega)]
        simp
      have h2 : dev (1 + r + 1) = ((r : ℝ) + 1) * a := by
        dsimp only [dev]
        rw [if_neg (by omega), if_pos (by omega)]
        have : 1 + r + 1 - 1 = r + 1 := by omega
        rw [this]
        push_cast
        ring
      rw [h1, h2]
      ring
    rw [Finset.sum_congr rfl hterm, ← Finset.mul_sum, sum_range_odd_nat]
    ring
  have hdn_val :
      (∑ s ∈ Finset.range m, (dev (m + 1 + s) + dev (m + 1 + s + 1)) / 2) = (m : ℝ) ^ 2 * a / 2 := by
    have hterm : ∀ s ∈ Finset.range m,
        (dev (m + 1 + s) + dev (m + 1 + s + 1)) / 2 =
          (a / 2) * (2 * ((m - 1 - s : ℕ) : ℝ) + 1) := by
      intro s hs
      have hsm : s < m := Finset.mem_range.mp hs
      have h1 : dev (m + 1 + s) = ((m - s : ℕ) : ℝ) * a := by
        dsimp only [dev]
        by_cases hs0 : s = 0
        · subst hs0
          rw [if_neg (by omega), if_pos (by omega)]
          simp
        · rw [if_neg (by omega), if_neg (by omega)]
          have : 2 * m + 1 - (m + 1 + s) = m - s := by omega
          rw [this]
      have h2 : dev (m + 1 + s + 1) = ((m - 1 - s : ℕ) : ℝ) * a := by
        dsimp only [dev]
        rw [if_neg (by omega), if_neg (by omega)]
        have : 2 * m + 1 - (m + 1 + s + 1) = m - 1 - s := by omega
        rw [this]
      have hcast : ((m - s : ℕ) : ℝ) = ((m - 1 - s : ℕ) : ℝ) + 1 := by
        have : m - s = (m - 1 - s) + 1 := by omega
        rw [this]
        push_cast
        ring
      rw [h1, h2, hcast]
      ring
    rw [Finset.sum_congr rfl hterm, ← Finset.mul_sum]
    have hrev :
        (∑ s ∈ Finset.range m, (2 * ((m - 1 - s : ℕ) : ℝ) + 1)) =
          ∑ r ∈ Finset.range m, (2 * (r : ℝ) + 1) := by
      simpa using Finset.sum_range_reflect (fun r => (2 * (r : ℝ) + 1)) m
    rw [hrev, sum_range_odd_nat]
    ring
  rw [hsplit1, h0_val, hup_val, hdn_val, hNcast]
  ring

private lemma greedyMarginTrace_balanced_tail {a : ℝ} (ha : 0 < a) :
    ∀ m : ℕ,
      greedyMarginTrace 1 1 (List.replicate (m + 1) a) (List.replicate (m + 1) a) =
        1 :: (1 - a) :: greedyMarginTrace 1 1 (List.replicate m a) (List.replicate m a)
  | 0 => by
    simp only [List.replicate_succ, List.replicate_zero, greedyMarginTrace, lt_irrefl, ↓reduceIte]
    have hadd : 1 - a + a = 1 := by ring
    rw [hadd]
  | m + 1 => by
    have hlt : 1 - a < 1 := by linarith
    have hadd : 1 - a + a = 1 := by ring
    have hrep1 : List.replicate (m + 1 + 1) a = a :: List.replicate (m + 1) a := List.replicate_succ
    have hrep2 : List.replicate (m + 1) a = a :: List.replicate m a := List.replicate_succ
    have hstep1 :
        greedyMarginTrace 1 1 (a :: List.replicate (m + 1) a) (a :: List.replicate (m + 1) a) =
          1 :: greedyMarginTrace 1 (1 - a) (a :: List.replicate (m + 1) a) (List.replicate (m + 1) a) := by
      simp [greedyMarginTrace]
    have hstep2 :
        greedyMarginTrace 1 (1 - a) (a :: List.replicate (m + 1) a) (a :: List.replicate m a) =
          (1 - a) :: greedyMarginTrace 1 1 (List.replicate (m + 1) a) (a :: List.replicate m a) := by
      simp [greedyMarginTrace, hlt, hadd]
    calc
      greedyMarginTrace 1 1 (List.replicate (m + 1 + 1) a) (List.replicate (m + 1 + 1) a)
          = greedyMarginTrace 1 1 (a :: List.replicate (m + 1) a) (a :: List.replicate (m + 1) a) := by
            rw [hrep1]
      _ = 1 :: greedyMarginTrace 1 (1 - a) (a :: List.replicate (m + 1) a) (List.replicate (m + 1) a) :=
            hstep1
      _ = 1 :: greedyMarginTrace 1 (1 - a) (a :: List.replicate (m + 1) a) (a :: List.replicate m a) := by
            rw [hrep2]
      _ = 1 :: (1 - a) :: greedyMarginTrace 1 1 (List.replicate (m + 1) a) (a :: List.replicate m a) := by
            rw [hstep2]
      _ = 1 :: (1 - a) :: greedyMarginTrace 1 1 (List.replicate (m + 1) a) (List.replicate (m + 1) a) := by
            rw [← hrep2]

private lemma greedyMarginTrace_balanced_tail_length {a : ℝ} (ha : 0 < a) :
    ∀ m : ℕ, (greedyMarginTrace 1 1 (List.replicate m a) (List.replicate m a)).length = 2 * m + 1
  | 0 => by simp [greedyMarginTrace]
  | m + 1 => by
    rw [greedyMarginTrace_balanced_tail ha m]
    simp only [List.length_cons, greedyMarginTrace_balanced_tail_length ha m]
    omega

private lemma greedyMarginTrace_balanced_tail_getElem {a : ℝ} (ha : 0 < a) :
    ∀ (m k : ℕ) (hk : k < (greedyMarginTrace 1 1 (List.replicate m a) (List.replicate m a)).length),
      (greedyMarginTrace 1 1 (List.replicate m a) (List.replicate m a))[k]'hk =
        if k % 2 = 0 then 1 else 1 - a
  | 0, k, hk => by
    have hk0 : k = 0 := by
      have hlen := greedyMarginTrace_balanced_tail_length ha 0
      omega
    subst hk0
    simp [greedyMarginTrace]
  | m + 1, 0, hk => by
    simp [greedyMarginTrace_balanced_tail ha m]
  | m + 1, 1, hk => by
    simp [greedyMarginTrace_balanced_tail ha m]
  | m + 1, k + 2, hk => by
    have heq := greedyMarginTrace_balanced_tail ha m
    have hk' : k < (greedyMarginTrace 1 1 (List.replicate m a) (List.replicate m a)).length := by
      have h1 := greedyMarginTrace_balanced_tail_length ha (m + 1)
      have h2 := greedyMarginTrace_balanced_tail_length ha m
      omega
    have hstep :
        (greedyMarginTrace 1 1 (List.replicate (m + 1) a) (List.replicate (m + 1) a))[k + 2]'hk =
          (greedyMarginTrace 1 1 (List.replicate m a) (List.replicate m a))[k]'hk' := by
      simp [heq]
    rw [hstep, greedyMarginTrace_balanced_tail_getElem ha m k hk']
    have hmod : (k + 2) % 2 = k % 2 := by omega
    rw [hmod]

private lemma greedyMarginTrace_balanced_cons (m : ℕ) (a : ℝ) :
    greedyMarginTrace 1 0 (1 :: List.replicate m a) (List.replicate m a) =
      0 :: greedyMarginTrace 1 1 (List.replicate m a) (List.replicate m a) := by
  cases m with
  | zero => simp [greedyMarginTrace]
  | succ m =>
    have hrep : List.replicate (m + 1) a = a :: List.replicate m a := List.replicate_succ
    have hstep :
        greedyMarginTrace 1 0 (1 :: a :: List.replicate m a) (a :: List.replicate m a) =
          0 :: greedyMarginTrace 1 1 (a :: List.replicate m a) (a :: List.replicate m a) := by
      simp [greedyMarginTrace]
    calc
      greedyMarginTrace 1 0 (1 :: List.replicate (m + 1) a) (List.replicate (m + 1) a)
          = greedyMarginTrace 1 0 (1 :: a :: List.replicate m a) (a :: List.replicate m a) := by
            rw [hrep]
      _ = 0 :: greedyMarginTrace 1 1 (a :: List.replicate m a) (a :: List.replicate m a) := hstep
      _ = 0 :: greedyMarginTrace 1 1 (List.replicate (m + 1) a) (List.replicate (m + 1) a) := by
            rw [← hrep]

/-- **Exact `greedyMarginTrace` Length on `balancedWeight m a`:**
for every `m : ℕ` and `a > 0`, `greedyMarginTrace 1 0 (1 :: replicate m a) (replicate m a)` has
exact length `2 * m + 2`. -/
theorem greedyMarginTrace_balanced_length (m : ℕ) {a : ℝ} (ha : 0 < a) :
    (greedyMarginTrace 1 0 (1 :: List.replicate m a) (List.replicate m a)).length = 2 * m + 2 := by
  rw [greedyMarginTrace_balanced_cons m a, List.length_cons,
    greedyMarginTrace_balanced_tail_length ha m]

/-- **Exact Pointwise Equivalence Between `greedyMarginTrace` and `greedyBalancedCurve`:**
for every `m : ℕ`, `a > 0`, and step `j : Fin (2 * m + 2)`, the `j`-th state of
`MibTrack1Laws.greedyMarginTrace 1 0 (1 :: replicate m a) (replicate m a)` equals
`greedyBalancedCurve m a j` identically! -/
theorem greedyMarginTrace_balanced_getElem (m : ℕ) {a : ℝ} (ha : 0 < a) (j : Fin (2 * m + 2)) :
    (greedyMarginTrace 1 0 (1 :: List.replicate m a) (List.replicate m a))[j.val]'(by
      rw [greedyMarginTrace_balanced_length m ha]; exact j.isLt) =
      greedyBalancedCurve m a j := by
  have hcons := greedyMarginTrace_balanced_cons m a
  rcases j with ⟨jv, hjv⟩
  cases jv with
  | zero =>
    simp [hcons, greedyBalancedCurve]
  | succ k =>
    have hk : k < (greedyMarginTrace 1 1 (List.replicate m a) (List.replicate m a)).length := by
      rw [greedyMarginTrace_balanced_tail_length ha m]
      omega
    have hget :
        (greedyMarginTrace 1 0 (1 :: List.replicate m a) (List.replicate m a))[k + 1]'(by
          rw [greedyMarginTrace_balanced_length m ha]; exact hjv) =
          (greedyMarginTrace 1 1 (List.replicate m a) (List.replicate m a))[k]'hk := by
      simp [hcons]
    rw [hget, greedyMarginTrace_balanced_tail_getElem ha m k hk]
    unfold greedyBalancedCurve
    simp only [Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte]
    have hpar : (k + 1) % 2 = 1 ↔ k % 2 = 0 := by omega
    by_cases hk0 : k % 2 = 0
    · rw [if_pos hk0, if_pos (hpar.mpr hk0)]
    · rw [if_neg hk0, if_neg (fun h => hk0 (hpar.mp h))]

/-- **Exact Closed-Form Uniform-Grid `CMD` of `greedyMarginTrace` on `balancedWeight m a`:**
`cmd (uniformGrid (2 * m + 1)) (greedyBalancedCurve m a) = (1 / 2 + m * a) / (2 * m + 1)`. -/
theorem greedyBalancedCurve_cmd_exact (m : ℕ) {a : ℝ} (ha : 0 ≤ a) :
    cmd (uniformGrid (2 * m + 1)) (greedyBalancedCurve m a) =
      (1 / 2 + (m : ℝ) * a) / (2 * (m : ℝ) + 1) := by
  have hNpos : (0 : ℝ) < ((2 * m + 1 : ℕ) : ℝ) := by positivity
  have hNcast : ((2 * m + 1 : ℕ) : ℝ) = 2 * (m : ℝ) + 1 := by
    push_cast; ring
  have hdx : ∀ i : Fin (2 * m + 1),
      uniformGrid (2 * m + 1) i.succ - uniformGrid (2 * m + 1) i.castSucc =
        1 / ((2 * m + 1 : ℕ) : ℝ) := by
    intro i
    unfold uniformGrid
    simp only [Fin.val_succ, Fin.val_castSucc, Nat.cast_add, Nat.cast_one]
    field_simp [hNpos.ne']
    ring
  unfold cmd trapezoidIntegral
  simp_rw [hdx]
  rw [← Finset.mul_sum]
  let dev : ℕ → ℝ := fun j =>
    if j = 0 then 1
    else if j % 2 = 1 then 0
    else a
  have hdev : ∀ j : Fin (2 * m + 2), |1 - greedyBalancedCurve m a j| = dev j.val := by
    intro j
    unfold greedyBalancedCurve
    dsimp only [dev]
    split_ifs with h0 hodd
    · norm_num
    · norm_num
    · rw [show 1 - (1 - a) = a by ring, abs_of_nonneg ha]
  have hsum_range :
      (∑ i : Fin (2 * m + 1),
        (|1 - greedyBalancedCurve m a i.castSucc| + |1 - greedyBalancedCurve m a i.succ|) / 2) =
        ∑ i ∈ Finset.range (2 * m + 1), (dev i + dev (i + 1)) / 2 := by
    simp_rw [hdev]
    exact Fin.sum_univ_eq_sum_range (fun i => (dev i + dev (i + 1)) / 2) (2 * m + 1)
  rw [hsum_range]
  have hsplit :
      ∑ i ∈ Finset.range (2 * m + 1), (dev i + dev (i + 1)) / 2 =
        (dev 0 + dev 1) / 2 + ∑ t ∈ Finset.range (2 * m), (dev (1 + t) + dev (1 + t + 1)) / 2 := by
    have h2m : 2 * m + 1 = 1 + 2 * m := by omega
    rw [h2m, Finset.sum_range_add, Finset.sum_range_one]
  have h0_val : (dev 0 + dev 1) / 2 = 1 / 2 := by
    dsimp only [dev]
    simp
  have htail :
      (∑ t ∈ Finset.range (2 * m), (dev (1 + t) + dev (1 + t + 1)) / 2) = (m : ℝ) * a := by
    have hterm : ∀ t ∈ Finset.range (2 * m), (dev (1 + t) + dev (1 + t + 1)) / 2 = a / 2 := by
      intro t _
      have hne1 : 1 + t ≠ 0 := by omega
      have hne2 : 1 + t + 1 ≠ 0 := by omega
      dsimp only [dev]
      simp only [hne1, hne2, ↓reduceIte]
      by_cases hp : (1 + t) % 2 = 1
      · have hp' : ¬ ((1 + t + 1) % 2 = 1) := by omega
        simp only [hp, hp', ↓reduceIte]
        ring
      · have hp' : (1 + t + 1) % 2 = 1 := by omega
        simp only [hp, hp', ↓reduceIte]
        ring
    rw [Finset.sum_congr rfl hterm, Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    push_cast
    ring
  rw [hsplit, h0_val, htail, hNcast]
  ring

/-- **Exact Zero `CMD` on Matched-Pair Checkpoints:** evaluating `greedyMarginTrace` after the
signal edge and after each balanced `(+a, -a)` pair hits exact faithfulness `1` everywhere and
exact `cmd = 0` on EVERY grid `x`! -/
theorem greedyBalancedCurve_paired_cmd_zero (m : ℕ) (a : ℝ) (x : Fin (m + 1) → ℝ) :
    cmd x (fun r : Fin (m + 1) => greedyBalancedCurve m a ⟨2 * r.val + 1, by omega⟩) = 0 := by
  unfold cmd trapezoidIntegral
  refine Finset.sum_eq_zero fun i _ => ?_
  dsimp only
  have h1 : greedyBalancedCurve m a ⟨2 * i.castSucc.val + 1, by omega⟩ = 1 := by
    unfold greedyBalancedCurve
    simp
  have h2 : greedyBalancedCurve m a ⟨2 * i.succ.val + 1, by omega⟩ = 1 := by
    unfold greedyBalancedCurve
    simp
  rw [h1, h2]
  norm_num

/-- **Shared High-Cancellation Family (`m = N²`, `a = 1 / N`) Exact Cancellation Fraction:**
for every `N ≥ 1`, `cancelFraction = 1 - (2 * N + 1)⁻¹` (converging to `1⁻` as `N → ∞`). -/
theorem balanced_separation_cancelFraction_eq (N : ℕ) (hN : 1 ≤ N) :
    cancelFraction (Finset.univ : Finset (BalancedEdge (N ^ 2)))
        (balancedWeight (N ^ 2) (1 / (N : ℝ))) =
      1 - (2 * (N : ℝ) + 1)⁻¹ := by
  have hNpos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr hN
  rw [balancedWeight_cancelFraction (N ^ 2) (by positivity)]
  have hmul : ((N ^ 2 : ℕ) : ℝ) * (1 / (N : ℝ)) = (N : ℝ) := by
    push_cast
    field_simp [hNpos.ne']
  rw [show 2 * ((N ^ 2 : ℕ) : ℝ) * (1 / (N : ℝ)) = 2 * (((N ^ 2 : ℕ) : ℝ) * (1 / (N : ℝ))) by ring,
    hmul]
  have hden : 1 + 2 * (N : ℝ) ≠ 0 := by positivity
  field_simp [hden]
  ring

/-- **Shared Family Static-Warp `CMD` Floor (`> (N - 1) / 2`):**
on `balancedWeight (N ^ 2) (1 / N)`, EVERY `StrictMono` zero-fixing warp's exact uniform-grid `CMD`
strictly exceeds `(N - 1) / 2` for every `N ≥ 1` (diverging to `+∞`). -/
theorem balanced_separation_static_cmd_gt (N : ℕ) (hN : 1 ≤ N) :
    ((N : ℝ) - 1) / 2 <
      cmd (uniformGrid (2 * N ^ 2 + 1)) (staticBalancedCurve (N ^ 2) (1 / (N : ℝ))) := by
  have hNpos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr hN
  have hNge1 : (1 : ℝ) ≤ (N : ℝ) := Nat.one_le_cast.mpr hN
  rw [staticBalancedCurve_cmd_exact (N ^ 2) (by positivity)]
  have hpow : (((N ^ 2 : ℕ) : ℝ) ^ 2) * (1 / (N : ℝ)) = (N : ℝ) ^ 3 := by
    push_cast
    field_simp [hNpos.ne']
  have hden_pos : 0 < 2 * ((N ^ 2 : ℕ) : ℝ) + 1 := by positivity
  rw [hpow, lt_div_iff₀ hden_pos]
  push_cast
  nlinarith [sq_nonneg ((N : ℝ) - 1)]

/-- **Shared Family `greedyMarginTrace` Uniformly Shrinking `CMD` (`≤ 1 / N`):**
on the EXACT SAME `balancedWeight (N ^ 2) (1 / N)` family and uniform grid, `greedyMarginTrace`'s
exact `CMD` is bounded above by `1 / N` (`→ 0` as `N → ∞`, and `≤ 1 / 2` for all `N ≥ 2`). -/
theorem balanced_separation_greedy_cmd_le (N : ℕ) (hN : 1 ≤ N) :
    cmd (uniformGrid (2 * N ^ 2 + 1)) (greedyBalancedCurve (N ^ 2) (1 / (N : ℝ))) ≤
      1 / (N : ℝ) := by
  have hNpos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr hN
  have hNge1 : (1 : ℝ) ≤ (N : ℝ) := Nat.one_le_cast.mpr hN
  rw [greedyBalancedCurve_cmd_exact (N ^ 2) (by positivity)]
  have hmul : ((N ^ 2 : ℕ) : ℝ) * (1 / (N : ℝ)) = (N : ℝ) := by
    push_cast
    field_simp [hNpos.ne']
  have hden_pos : 0 < 2 * ((N ^ 2 : ℕ) : ℝ) + 1 := by positivity
  rw [hmul, div_le_div_iff₀ hden_pos hNpos]
  push_cast
  nlinarith [sq_nonneg ((N : ℝ) - 1)]

/-- **Unbounded Quadratic-in-`κ` Separation Ratio (`CMD_static / CMD_greedy > N² / 2`):**
on the exact same `balancedWeight (N ^ 2) (1 / N)` family and uniform grid, static monotone warps
suffer `CMD` larger than `greedyMarginTrace` by a strictly unbounded factor exceeding `N² / 2`! -/
theorem balanced_separation_ratio_gt (N : ℕ) (hN : 1 ≤ N) :
    (N : ℝ) ^ 2 / 2 <
      cmd (uniformGrid (2 * N ^ 2 + 1)) (staticBalancedCurve (N ^ 2) (1 / (N : ℝ))) /
        cmd (uniformGrid (2 * N ^ 2 + 1)) (greedyBalancedCurve (N ^ 2) (1 / (N : ℝ))) := by
  have hNpos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr hN
  have hNge1 : (1 : ℝ) ≤ (N : ℝ) := Nat.one_le_cast.mpr hN
  rw [staticBalancedCurve_cmd_exact (N ^ 2) (by positivity),
    greedyBalancedCurve_cmd_exact (N ^ 2) (by positivity)]
  have hpow : (((N ^ 2 : ℕ) : ℝ) ^ 2) * (1 / (N : ℝ)) = (N : ℝ) ^ 3 := by
    push_cast
    field_simp [hNpos.ne']
  have hmul : ((N ^ 2 : ℕ) : ℝ) * (1 / (N : ℝ)) = (N : ℝ) := by
    push_cast
    field_simp [hNpos.ne']
  have hden_ne : (2 * ((N ^ 2 : ℕ) : ℝ) + 1) ≠ 0 := by positivity
  rw [hpow, hmul, div_div_div_cancel_right₀ hden_ne]
  have hgr_pos : 0 < 1 / 2 + (N : ℝ) := by linarith
  rw [lt_div_iff₀ hgr_pos]
  nlinarith [sq_nonneg (N : ℝ)]

end GreedyRescueAndSeparation

end AtlasWhitebox.Crystallization.MonotoneWarpCMDBlowup
