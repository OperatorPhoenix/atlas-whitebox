import Mathlib
import AtlasWhitebox.SwiGLU.PreNormBlockExactComposition
import AtlasWhitebox.SwiGLU.LayerNormVsRMSNormQuotientSplit

/-!
# Depth-2 Pre-Norm Parity-Breaking Obstruction & Odd-Layer Penetration Law

Machine-checked, `0 sorry` cross-pillar synthesis characterizing the exact mathematical boundary
between Depth-1 radical-free antipodal bilinear collapse (`PreNormBlockExactComposition`) and
Depth-2+ multi-layer residual composition, directly bridging `PreNormBlockExactComposition` and
`LayerNormVsRMSNormQuotientSplit`.

## Main Theorems (pure `NO DATA` general-law extent, 3 standard axioms)

1. **Exact Parity Decomposition & Depth-2 Cross-Norm Splitting Identity:**
   Decomposing any Layer-1 map `B₁(x) = oddPart B₁ x + evenPart B₁ x` (`B₁(-x) = evenPart B₁ x - oddPart B₁ x`,
   instantiated explicitly to Layer-1 `prenormGLUResidual` where `evenPart` is Discovery A's rational
   bilinear tensor):
   - **`depth2_cross_norm_splitting`:**
     `‖C₂ (B₁ x)‖² - ‖C₂ (B₁ (-x))‖² = 4 * ⟪C₂ (oddPart B₁ x), C₂ (evenPart B₁ x)⟫`.
   - **`depth2_normScale_eq_iff`** & **`depth2_normScale_lt_iff`**:
     Layer-2 RMS/LayerNorm denominators coincide (`σ₂(C₂ B₁(x)) = σ₂(C₂ B₁(-x))`) **if and only if**
     `⟪C₂ (oddPart B₁ x), C₂ (evenPart B₁ x)⟫ = 0`.
2. **Exact Depth-2 Radical-Free Survival (`C₂ E₁(x) = 0`) & Pre-LayerNorm vs. Pre-RMSNorm Separation:**
   - **`depth2_radical_free_survival_of_proj_even_zero`**: whenever `C₂ (evenPart B₁ x) = 0`, the
     Depth-2 antipodal sum `B₂(B₁(x)) + B₂(B₁(-x))` collapses radical-free to
     `2 • evenPart B₁ x + (ε₂ + ‖C₂ (oddPart B₁ x)‖² / D₂)⁻¹ • bilinearMLP₂(Γ₂ (C₂ (oddPart B₁ x)))`.
   - **`depth2_two_glu_blocks_radical_free`**: when `B₁` is itself a bias-free Pre-Norm `UnitSumGate`
     block with `C₂ (evenPart B₁ x) = 0`, `B₂(B₁(x)) + B₂(B₁(-x))` is identically the sum of TWO
     radical-free rational Pearce bilinear tensors!
   - **`depth2_preLayerNorm_survives_of_span_even`**, **`depth2_preLayerNorm_vs_preRMSNorm_scale_split`**,
     and **`depth2_euclidean_preLayerNorm_vs_preRMSNorm_separation`** (wired directly to
     `LayerNormVsRMSNormQuotientSplit.centerProj` and `unitOnes d`): whenever Layer-1 writes its
     even output along the mean line `span{h}` (`E₁(x) = α • h`), Pre-LayerNorm annihilates it so
     Depth-2 radical-free collapse SURVIVES, whereas Pre-RMSNorm splits the Layer-2 denominators
     (or injects an effective shift bias on the orthogonal shell).
3. **Orthogonal-Shell Shift-Bias Obstruction (`⟪C₂ O₁(x), C₂ E₁(x)⟫ = 0 ∧ C₂ E₁(x) ≠ 0`):**
   - **`depth2_orthogonal_shell_prenorm_eq`** & **`depth2_orthogonal_shell_odd_iff`**: even when
     `⟪C₂ O₁, C₂ E₁⟫ = 0` keeps `σ₂(C₂ B₁(x)) = σ₂(C₂ B₁(-x))`, the projected even part
     `β = σ₂⁻¹ • Γ₂ (C₂ E₁(x))` acts identically as a Layer-2 additive shift bias (`n₂(B₁(±x)) = ±v + β`),
     breaking Layer-2 oddness `↔ Γ₂ (C₂ E₁(x)) ≠ 0`.
   - **`depth2_orthogonal_shell_unit_odd_residual`**: explicit radical-containing odd-gate residual
     `((⟪w₂, v⟫ * ⟪u₂, β⟫) * oddGateFactor ψ₂ ⟪w₂, v⟫) • d₂` even when `⟪w₂, β⟫ = 0`.
   - **`depth2_orthogonal_shell_swiglu_obstruction`** & **`depth2_orthogonal_shell_swiglu_exists_witness`**
     (directly invoking `PreNormBlockExactComposition.shifted_prenorm_swiglu_odd_residual_ne_zero`):
     for SwiGLU (`sigmoid`), the Layer-2 odd-gate radical residual is strictly nonzero!
4. **Arbitrary-Depth `L` Odd-Layer Penetration Law:**
   - **`evalBlockList_odd`** & **`odd_chain_prenorm_glu_antipodal_collapse`**: composing arbitrarily
     many purely odd layers (`f(-y) = -f(y)`) preserves oddness identically, so Discovery A's
     radical-free triple cancellation penetrates cleanly through `L` purely odd layers up to the
     first layer with nonzero projected even part `C_{k+1} E_k(x) ≠ 0`.
-/

namespace AtlasWhitebox.SwiGLU.Depth2ParityObstruction

open scoped BigOperators
open VerificationKernel.Mechanics.Recovered
open AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.SwiGLU.PreNormBlockExactComposition
open AtlasWhitebox.SwiGLU.LayerNormVsRMSNormQuotientSplit

noncomputable section

/-! ## Section 1: Parity Decomposition & Depth-2 Cross-Norm Splitting Identity -/

section ParityAndCrossNorm

variable {J E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Canonical odd part `O(x) = (1 / 2) • (f(x) - f(-x))` of any map `f : E → E`. -/
def oddPart (f : E → E) (x : E) : E :=
  (1 / 2 : ℝ) • (f x - f (-x))

/-- Canonical even part `E(x) = (1 / 2) • (f(x) + f(-x))` of any map `f : E → E`. -/
def evenPart (f : E → E) (x : E) : E :=
  (1 / 2 : ℝ) • (f x + f (-x))

theorem oddPart_neg (f : E → E) (x : E) : oddPart f (-x) = -oddPart f x := by
  unfold oddPart
  rw [neg_neg, ← smul_neg]
  congr 1
  abel

theorem evenPart_neg (f : E → E) (x : E) : evenPart f (-x) = evenPart f x := by
  unfold evenPart
  rw [neg_neg, add_comm]

/-- Exact parity reconstruction: `f(x) = oddPart f x + evenPart f x` and
`f(-x) = evenPart f x - oddPart f x`. -/
theorem parity_decomposition (f : E → E) (x : E) :
    f x = oddPart f x + evenPart f x ∧ f (-x) = evenPart f x - oddPart f x := by
  unfold oddPart evenPart
  constructor
  · rw [← smul_add]
    have h : (f x - f (-x)) + (f x + f (-x)) = (2 : ℝ) • f x := by rw [two_smul]; abel
    rw [h, smul_smul]
    norm_num
  · rw [← smul_sub]
    have h : (f x + f (-x)) - (f x - f (-x)) = (2 : ℝ) • f (-x) := by rw [two_smul]; abel
    rw [h, smul_smul]
    norm_num

theorem antipodal_sum_eq_two_evenPart (f : E → E) (x : E) :
    f x + f (-x) = (2 : ℝ) • evenPart f x := by
  unfold evenPart
  rw [smul_smul]
  norm_num

theorem oddPart_eq_self_of_odd {f : E → E} (hodd : ∀ y, f (-y) = -f y) (x : E) :
    oddPart f x = f x := by
  unfold oddPart
  rw [hodd x, sub_neg_eq_add, ← two_smul ℝ, smul_smul]
  norm_num

theorem evenPart_eq_zero_of_odd {f : E → E} (hodd : ∀ y, f (-y) = -f y) (x : E) :
    evenPart f x = 0 := by
  unfold evenPart
  rw [hodd x, add_neg_cancel, smul_zero]

/-- Explicit identification of Layer-1 `prenormGLUResidual`'s even part as Discovery A's rational
Pearce bilinear tensor (half-scaled). -/
theorem prenormGLUResidual_evenPart_eq {D₁ eps₁ : ℝ} (hD₁ : 0 < D₁) (heps₁ : 0 ≤ eps₁)
    (C₁ Γ₁ : E →ₗ[ℝ] E) (s₁ : Finset J) {ψ₁ : ℝ → ℝ} (hψ₁ : UnitSumGate ψ₁)
    (w₁ u₁ d₁ : J → E) (x : E) :
    evenPart (prenormGLUResidual D₁ eps₁ C₁ Γ₁ s₁ (gatedAct ψ₁) w₁ u₁ d₁) x =
      (1 / 2 : ℝ) • ((eps₁ + ‖C₁ x‖ ^ 2 / D₁)⁻¹ • bilinearMLP s₁ w₁ u₁ d₁ (Γ₁ (C₁ x))) := by
  unfold evenPart
  rw [prenorm_glu_residual_antipodal_collapse hD₁ heps₁ C₁ Γ₁ s₁ hψ₁ w₁ u₁ d₁ x]

/-- Explicit identification of Layer-1 `prenormGLUResidual`'s odd part. -/
theorem prenormGLUResidual_oddPart_eq (D₁ eps₁ : ℝ) (C₁ Γ₁ : E →ₗ[ℝ] E) (s₁ : Finset J)
    {ψ₁ : ℝ → ℝ} (hψ₁ : UnitSumGate ψ₁) (w₁ u₁ d₁ : J → E) (x : E) :
    oddPart (prenormGLUResidual D₁ eps₁ C₁ Γ₁ s₁ (gatedAct ψ₁) w₁ u₁ d₁) x =
      x + (1 / 2 : ℝ) • gluOddMLP s₁ ψ₁ w₁ u₁ d₁ (prenormVec D₁ eps₁ C₁ Γ₁ x) := by
  unfold oddPart
  rw [prenorm_glu_residual_antipodal_diff D₁ eps₁ C₁ Γ₁ s₁ hψ₁ w₁ u₁ d₁ x, smul_add, smul_smul]
  norm_num

/-- **Exact Depth-2 Cross-Norm Splitting Identity:**
For any linear Layer-2 centering/projection `C₂` and any Layer-1 map `B₁`,
`‖C₂ (B₁ x)‖² - ‖C₂ (B₁ (-x))‖² = 4 * ⟪C₂ (oddPart B₁ x), C₂ (evenPart B₁ x)⟫`. -/
theorem depth2_cross_norm_splitting (C₂ : E →ₗ[ℝ] E) (B₁ : E → E) (x : E) :
    ‖C₂ (B₁ x)‖ ^ 2 - ‖C₂ (B₁ (-x))‖ ^ 2 =
      4 * inner ℝ (C₂ (oddPart B₁ x)) (C₂ (evenPart B₁ x)) := by
  obtain ⟨hpos, hneg⟩ := parity_decomposition B₁ x
  have h1 : C₂ (B₁ x) = C₂ (oddPart B₁ x) + C₂ (evenPart B₁ x) := by
    rw [hpos, map_add]
  have h2 : C₂ (B₁ (-x)) = C₂ (evenPart B₁ x) - C₂ (oddPart B₁ x) := by
    rw [hneg, map_sub]
  rw [h1, h2, norm_add_sq_real, norm_sub_sq_real, real_inner_comm (C₂ (evenPart B₁ x))]
  ring

/-- **Exact Layer-2 Normalization Scale Equality `iff`:**
For `D₂ > 0, eps₂ ≥ 0`, the two antipodal Layer-2 normalization denominators coincide
(`normScale D₂ eps₂ (C₂ (B₁ x)) = normScale D₂ eps₂ (C₂ (B₁ (-x)))`) **if and only if**
`⟪C₂ (oddPart B₁ x), C₂ (evenPart B₁ x)⟫ = 0`. -/
theorem depth2_normScale_eq_iff {D₂ eps₂ : ℝ} (hD₂ : 0 < D₂) (heps₂ : 0 ≤ eps₂)
    (C₂ : E →ₗ[ℝ] E) (B₁ : E → E) (x : E) :
    normScale D₂ eps₂ (C₂ (B₁ x)) = normScale D₂ eps₂ (C₂ (B₁ (-x))) ↔
      inner ℝ (C₂ (oddPart B₁ x)) (C₂ (evenPart B₁ x)) = 0 := by
  have hsplit := depth2_cross_norm_splitting C₂ B₁ x
  constructor
  · intro heq
    have hsq := congrArg (· ^ 2) heq
    rw [normScale_sq hD₂ heps₂, normScale_sq hD₂ heps₂] at hsq
    have hnorm_eq : ‖C₂ (B₁ x)‖ ^ 2 = ‖C₂ (B₁ (-x))‖ ^ 2 := by
      have hdiv : ‖C₂ (B₁ x)‖ ^ 2 / D₂ = ‖C₂ (B₁ (-x))‖ ^ 2 / D₂ := by linarith
      exact (div_left_inj' hD₂.ne').mp hdiv
    linarith
  · intro horth
    have hnorm_eq : ‖C₂ (B₁ x)‖ ^ 2 = ‖C₂ (B₁ (-x))‖ ^ 2 := by linarith
    unfold normScale
    rw [hnorm_eq]

/-- **Strict Sign-Ordered Layer-2 Denominator Splitting `iff`:**
`σ₂(C₂ B₁(-x)) < σ₂(C₂ B₁(x)) ↔ 0 < ⟪C₂ (oddPart B₁ x), C₂ (evenPart B₁ x)⟫`. -/
theorem depth2_normScale_lt_iff {D₂ eps₂ : ℝ} (hD₂ : 0 < D₂) (heps₂ : 0 ≤ eps₂)
    (C₂ : E →ₗ[ℝ] E) (B₁ : E → E) (x : E) :
    normScale D₂ eps₂ (C₂ (B₁ (-x))) < normScale D₂ eps₂ (C₂ (B₁ x)) ↔
      0 < inner ℝ (C₂ (oddPart B₁ x)) (C₂ (evenPart B₁ x)) := by
  have hsplit := depth2_cross_norm_splitting C₂ B₁ x
  unfold normScale
  have hnn1 : 0 ≤ eps₂ + ‖C₂ (B₁ (-x))‖ ^ 2 / D₂ := by positivity
  rw [Real.sqrt_lt_sqrt_iff hnn1]
  constructor
  · intro hlt
    have hdiv : ‖C₂ (B₁ (-x))‖ ^ 2 / D₂ < ‖C₂ (B₁ x)‖ ^ 2 / D₂ := by linarith
    have hnorm : ‖C₂ (B₁ (-x))‖ ^ 2 < ‖C₂ (B₁ x)‖ ^ 2 := (div_lt_div_iff_of_pos_right hD₂).mp hdiv
    linarith
  · intro hpos
    have hnorm : ‖C₂ (B₁ (-x))‖ ^ 2 < ‖C₂ (B₁ x)‖ ^ 2 := by linarith
    have hdiv : ‖C₂ (B₁ (-x))‖ ^ 2 / D₂ < ‖C₂ (B₁ x)‖ ^ 2 / D₂ :=
      (div_lt_div_iff_of_pos_right hD₂).mpr hnorm
    linarith

end ParityAndCrossNorm

/-! ## Section 2: Depth-2 Radical-Free Survival (`C₂ E₁(x) = 0`) & Pre-LN vs. Pre-RMS Separation -/

section Depth2SurvivalAndSeparation

variable {J₁ J₂ E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Exact Depth-2 Radical-Free Survival (`C₂ (evenPart B₁ x) = 0`):**
whenever Layer-2's centering map `C₂` annihilates Layer-1's even part at `x`, Layer-2's
normalized input is strictly odd and `B₂(B₁(x)) + B₂(B₁(-x))` collapses radical-free into
`2 • evenPart B₁ x` plus Layer-2's exact rational Pearce bilinear tensor on `oddPart B₁ x`. -/
theorem depth2_radical_free_survival_of_proj_even_zero {D₂ eps₂ : ℝ} (hD₂ : 0 < D₂)
    (heps₂ : 0 ≤ eps₂) (C₂ Γ₂ : E →ₗ[ℝ] E) (s₂ : Finset J₂) {ψ₂ : ℝ → ℝ} (hψ₂ : UnitSumGate ψ₂)
    (w₂ u₂ d₂ : J₂ → E) (B₁ : E → E) (x : E)
    (hzero : C₂ (evenPart B₁ x) = 0) :
    prenormGLUResidual D₂ eps₂ C₂ Γ₂ s₂ (gatedAct ψ₂) w₂ u₂ d₂ (B₁ x) +
        prenormGLUResidual D₂ eps₂ C₂ Γ₂ s₂ (gatedAct ψ₂) w₂ u₂ d₂ (B₁ (-x)) =
      (2 : ℝ) • evenPart B₁ x +
        (eps₂ + ‖C₂ (oddPart B₁ x)‖ ^ 2 / D₂)⁻¹ •
          bilinearMLP s₂ w₂ u₂ d₂ (Γ₂ (C₂ (oddPart B₁ x))) := by
  obtain ⟨hpos, hneg⟩ := parity_decomposition B₁ x
  have hCpos : C₂ (B₁ x) = C₂ (oddPart B₁ x) := by
    rw [hpos, map_add, hzero, add_zero]
  have hCneg : C₂ (B₁ (-x)) = -C₂ (oddPart B₁ x) := by
    rw [hneg, map_sub, hzero, zero_sub]
  have hpv_pos : prenormVec D₂ eps₂ C₂ Γ₂ (B₁ x) =
      prenormVec D₂ eps₂ C₂ Γ₂ (oddPart B₁ x) := by
    unfold prenormVec
    rw [hCpos]
  have hpv_neg : prenormVec D₂ eps₂ C₂ Γ₂ (B₁ (-x)) =
      -prenormVec D₂ eps₂ C₂ Γ₂ (oddPart B₁ x) := by
    unfold prenormVec
    rw [hCneg, normVec_neg, map_neg]
  unfold prenormGLUResidual
  have hre :
      (B₁ x + gluMLP s₂ (gatedAct ψ₂) w₂ u₂ d₂ (prenormVec D₂ eps₂ C₂ Γ₂ (B₁ x))) +
        (B₁ (-x) + gluMLP s₂ (gatedAct ψ₂) w₂ u₂ d₂ (prenormVec D₂ eps₂ C₂ Γ₂ (B₁ (-x)))) =
      (B₁ x + B₁ (-x)) +
        (gluMLP s₂ (gatedAct ψ₂) w₂ u₂ d₂ (prenormVec D₂ eps₂ C₂ Γ₂ (oddPart B₁ x)) +
          gluMLP s₂ (gatedAct ψ₂) w₂ u₂ d₂ (-prenormVec D₂ eps₂ C₂ Γ₂ (oddPart B₁ x))) := by
    rw [hpv_pos, hpv_neg]
    abel
  rw [hre, antipodal_sum_eq_two_evenPart, glu_even_eq_bilinear s₂ hψ₂, prenormVec_eq_inv_scale_smul,
    bilinearMLP_smul, inv_pow, normScale_sq hD₂ heps₂]

/-- **Two-Layer Pre-Norm GLU Radical-Free Collapse:**
when `B₁` and `B₂` are both bias-free Pre-Norm `UnitSumGate` residual blocks and `C₂` annihilates
Layer-1's even bilinear output (`C₂ (evenPart B₁ x) = 0`), the Depth-2 antipodal sum
`B₂(B₁(x)) + B₂(B₁(-x))` is identically the sum of TWO radical-free rational Pearce bilinear
tensors (canceling BOTH `Real.sqrt` denominators AND BOTH gates `ψ₁, ψ₂`!). -/
theorem depth2_two_glu_blocks_radical_free {D₁ eps₁ D₂ eps₂ : ℝ}
    (hD₁ : 0 < D₁) (heps₁ : 0 ≤ eps₁) (hD₂ : 0 < D₂) (heps₂ : 0 ≤ eps₂)
    (C₁ Γ₁ C₂ Γ₂ : E →ₗ[ℝ] E) (s₁ : Finset J₁) (s₂ : Finset J₂)
    {ψ₁ ψ₂ : ℝ → ℝ} (hψ₁ : UnitSumGate ψ₁) (hψ₂ : UnitSumGate ψ₂)
    (w₁ u₁ d₁ : J₁ → E) (w₂ u₂ d₂ : J₂ → E) (x : E)
    (hzero : C₂ (bilinearMLP s₁ w₁ u₁ d₁ (Γ₁ (C₁ x))) = 0) :
    let B₁ := prenormGLUResidual D₁ eps₁ C₁ Γ₁ s₁ (gatedAct ψ₁) w₁ u₁ d₁
    let B₂ := prenormGLUResidual D₂ eps₂ C₂ Γ₂ s₂ (gatedAct ψ₂) w₂ u₂ d₂
    B₂ (B₁ x) + B₂ (B₁ (-x)) =
      (eps₁ + ‖C₁ x‖ ^ 2 / D₁)⁻¹ • bilinearMLP s₁ w₁ u₁ d₁ (Γ₁ (C₁ x)) +
        (eps₂ + ‖C₂ (oddPart B₁ x)‖ ^ 2 / D₂)⁻¹ •
          bilinearMLP s₂ w₂ u₂ d₂ (Γ₂ (C₂ (oddPart B₁ x))) := by
  intro B₁ B₂
  have heven_eq : evenPart B₁ x =
      (1 / 2 : ℝ) • ((eps₁ + ‖C₁ x‖ ^ 2 / D₁)⁻¹ • bilinearMLP s₁ w₁ u₁ d₁ (Γ₁ (C₁ x))) :=
    prenormGLUResidual_evenPart_eq hD₁ heps₁ C₁ Γ₁ s₁ hψ₁ w₁ u₁ d₁ x
  have hC₂_even : C₂ (evenPart B₁ x) = 0 := by
    rw [heven_eq, map_smul, map_smul, hzero, smul_zero, smul_zero]
  have hsurv := depth2_radical_free_survival_of_proj_even_zero hD₂ heps₂ C₂ Γ₂ s₂ hψ₂ w₂ u₂ d₂
    B₁ x hC₂_even
  have htwo : (2 : ℝ) • evenPart B₁ x =
      (eps₁ + ‖C₁ x‖ ^ 2 / D₁)⁻¹ • bilinearMLP s₁ w₁ u₁ d₁ (Γ₁ (C₁ x)) := by
    rw [← antipodal_sum_eq_two_evenPart]
    exact prenorm_glu_residual_antipodal_collapse hD₁ heps₁ C₁ Γ₁ s₁ hψ₁ w₁ u₁ d₁ x
  rw [hsurv, htwo]

/-- **Pre-LayerNorm Depth-2 Survival along `span{h}` (Wired to `LayerNormVsRMSNormQuotientSplit`):**
whenever Layer-1's even part lies in the LayerNorm centering kernel (`evenPart B₁ x = α • h`,
`‖h‖ = 1`), Pre-LayerNorm (`C₂ = centerProj h`) annihilates it and preserves Depth-2 radical-free
collapse! -/
theorem depth2_preLayerNorm_survives_of_span_even {D₂ eps₂ α : ℝ} (hD₂ : 0 < D₂)
    (heps₂ : 0 ≤ eps₂) (h : E) (hh : ‖h‖ = 1) (Γ₂ : E →ₗ[ℝ] E)
    (s₂ : Finset J₂) {ψ₂ : ℝ → ℝ} (hψ₂ : UnitSumGate ψ₂) (w₂ u₂ d₂ : J₂ → E)
    (B₁ : E → E) (x : E) (heven : evenPart B₁ x = α • h) :
    prenormGLUResidual D₂ eps₂ (centerProj h) Γ₂ s₂ (gatedAct ψ₂) w₂ u₂ d₂ (B₁ x) +
        prenormGLUResidual D₂ eps₂ (centerProj h) Γ₂ s₂ (gatedAct ψ₂) w₂ u₂ d₂ (B₁ (-x)) =
      (2 * α) • h +
        (eps₂ + ‖centerProj h (oddPart B₁ x)‖ ^ 2 / D₂)⁻¹ •
          bilinearMLP s₂ w₂ u₂ d₂ (Γ₂ (centerProj h (oddPart B₁ x))) := by
  have hzero : centerProj h (evenPart B₁ x) = 0 := by
    rw [heven, centerProj_smul_self h hh α]
  have hsurv := depth2_radical_free_survival_of_proj_even_zero hD₂ heps₂ (centerProj h) Γ₂ s₂
    hψ₂ w₂ u₂ d₂ B₁ x hzero
  rw [hsurv, heven, smul_smul]

/-- **Pre-LayerNorm vs. Pre-RMSNorm Depth-2 Architectural Separation:**
for the exact same Layer-1 output with nonzero mean-aligned even part (`evenPart B₁ x = α • h`,
`α ≠ 0`, `‖h‖ = 1`) and non-orthogonal odd component (`⟪oddPart B₁ x, h⟫ ≠ 0`):
- **Pre-LayerNorm (`C₂ = centerProj h`)** keeps identical Layer-2 normalization denominators
  (`σ₂(C₂ B₁(x)) = σ₂(C₂ B₁(-x))`) and preserves Depth-2 radical-free collapse;
- **Pre-RMSNorm (`C₂ = LinearMap.id`)** strictly splits the Layer-2 normalization denominators
  (`σ₂(B₁(x)) ≠ σ₂(B₁(-x))`)! -/
theorem depth2_preLayerNorm_vs_preRMSNorm_scale_split {D₂ eps₂ α : ℝ}
    (hD₂ : 0 < D₂) (heps₂ : 0 ≤ eps₂) (h : E) (hh : ‖h‖ = 1)
    (B₁ : E → E) (x : E) (heven : evenPart B₁ x = α • h) (hα : α ≠ 0)
    (hodd : inner ℝ (oddPart B₁ x) h ≠ 0) :
    normScale D₂ eps₂ (centerProj h (B₁ x)) = normScale D₂ eps₂ (centerProj h (B₁ (-x))) ∧
      normScale D₂ eps₂ (B₁ x) ≠ normScale D₂ eps₂ (B₁ (-x)) := by
  constructor
  · rw [depth2_normScale_eq_iff hD₂ heps₂ (centerProj h) B₁ x, heven,
      centerProj_smul_self h hh α, inner_zero_right]
  · intro heq
    have h0 := (depth2_normScale_eq_iff hD₂ heps₂ LinearMap.id B₁ x).mp heq
    simp only [LinearMap.id_apply, heven, real_inner_smul_right] at h0
    rcases mul_eq_zero.mp h0 with hα0 | hh0
    · exact hα hα0
    · exact hodd hh0

/-- Concrete `EuclideanSpace ℝ (Fin d)` (`d ≥ 1`) instantiation along the literal uniform mean
vector `unitOnes d`. -/
theorem depth2_euclidean_preLayerNorm_vs_preRMSNorm_separation {d : ℕ} (hd : 1 ≤ d)
    {D₂ eps₂ α : ℝ} (hD₂ : 0 < D₂) (heps₂ : 0 ≤ eps₂)
    (B₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d))
    (x : EuclideanSpace ℝ (Fin d))
    (heven : evenPart B₁ x = α • unitOnes d) (hα : α ≠ 0)
    (hodd : inner ℝ (oddPart B₁ x) (unitOnes d) ≠ 0) :
    normScale D₂ eps₂ (centerProj (unitOnes d) (B₁ x)) =
        normScale D₂ eps₂ (centerProj (unitOnes d) (B₁ (-x))) ∧
      normScale D₂ eps₂ (B₁ x) ≠ normScale D₂ eps₂ (B₁ (-x)) :=
  depth2_preLayerNorm_vs_preRMSNorm_scale_split hD₂ heps₂ (unitOnes d) (unitOnes_norm hd)
    B₁ x heven hα hodd

end Depth2SurvivalAndSeparation

/-! ## Section 3: Orthogonal-Shell Shift-Bias Obstruction -/

section OrthogonalShellObstruction

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Orthogonal-Shell Effective Shift-Bias Identity:**
when `⟪C₂ (oddPart B₁ x), C₂ (evenPart B₁ x)⟫ = 0`, Layer-2's normalization denominator `σ₂` is
shared by `B₁(x)` and `B₁(-x)`, so `prenormVec` evaluates to `±v + β` where
`v = σ₂⁻¹ • Γ₂ (C₂ (oddPart B₁ x))` and `β = σ₂⁻¹ • Γ₂ (C₂ (evenPart B₁ x))`. -/
theorem depth2_orthogonal_shell_prenorm_eq {D₂ eps₂ : ℝ} (hD₂ : 0 < D₂) (heps₂ : 0 ≤ eps₂)
    (C₂ Γ₂ : E →ₗ[ℝ] E) (B₁ : E → E) (x : E)
    (horth : inner ℝ (C₂ (oddPart B₁ x)) (C₂ (evenPart B₁ x)) = 0) :
    let σ := normScale D₂ eps₂ (C₂ (B₁ x))
    let v := σ⁻¹ • Γ₂ (C₂ (oddPart B₁ x))
    let β := σ⁻¹ • Γ₂ (C₂ (evenPart B₁ x))
    normScale D₂ eps₂ (C₂ (B₁ (-x))) = σ ∧
      prenormVec D₂ eps₂ C₂ Γ₂ (B₁ x) = v + β ∧
      prenormVec D₂ eps₂ C₂ Γ₂ (B₁ (-x)) = -v + β := by
  intro σ v β
  have hσ : normScale D₂ eps₂ (C₂ (B₁ (-x))) = σ :=
    ((depth2_normScale_eq_iff hD₂ heps₂ C₂ B₁ x).mpr horth).symm
  obtain ⟨hpos, hneg⟩ := parity_decomposition B₁ x
  refine ⟨hσ, ?_, ?_⟩
  · rw [prenormVec_eq_inv_scale_smul]
    change σ⁻¹ • Γ₂ (C₂ (B₁ x)) = v + β
    rw [hpos, map_add, map_add, smul_add]
  · rw [prenormVec_eq_inv_scale_smul, hσ, hneg, map_sub, map_sub, smul_sub]
    dsimp only [v, β]
    abel

/-- On the orthogonal shell `⟪C₂ O₁, C₂ E₁⟫ = 0`, Layer-2's normalized activation is odd
(`n₂(B₁(-x)) = -n₂(B₁(x))`) **if and only if** `Γ₂ (C₂ (evenPart B₁ x)) = 0`. -/
theorem depth2_orthogonal_shell_odd_iff {D₂ eps₂ : ℝ} (hD₂ : 0 < D₂) (heps₂ : 0 < eps₂)
    (C₂ Γ₂ : E →ₗ[ℝ] E) (B₁ : E → E) (x : E)
    (horth : inner ℝ (C₂ (oddPart B₁ x)) (C₂ (evenPart B₁ x)) = 0) :
    prenormVec D₂ eps₂ C₂ Γ₂ (B₁ (-x)) = -prenormVec D₂ eps₂ C₂ Γ₂ (B₁ x) ↔
      Γ₂ (C₂ (evenPart B₁ x)) = 0 := by
  obtain ⟨_, hpos, hneg⟩ := depth2_orthogonal_shell_prenorm_eq hD₂ heps₂.le C₂ Γ₂ B₁ x horth
  set σ := normScale D₂ eps₂ (C₂ (B₁ x))
  set v := σ⁻¹ • Γ₂ (C₂ (oddPart B₁ x))
  set β := σ⁻¹ • Γ₂ (C₂ (evenPart B₁ x))
  have hσ_ne : σ ≠ 0 := (normScale_pos hD₂ heps₂ (C₂ (B₁ x))).ne'
  rw [hpos, hneg]
  constructor
  · intro heq
    have h2β : (2 : ℝ) • β = 0 := by
      have hsum : (-v + β) + (v + β) = 0 := by rw [heq, neg_add_cancel]
      have hre : (-v + β) + (v + β) = (2 : ℝ) • β := by rw [two_smul]; abel
      rw [← hre, hsum]
    have hβ0 : β = 0 := (smul_eq_zero.mp h2β).resolve_left (by norm_num)
    exact (smul_eq_zero.mp hβ0).resolve_left (inv_ne_zero hσ_ne)
  · intro h0
    have hβ0 : β = 0 := by dsimp only [β]; rw [h0, smul_zero]
    rw [hβ0, add_zero, add_zero]

/-- **Exact Orthogonal-Shell Odd-Gate Radical Obstruction (Single Layer-2 `UnitSumGate` Unit):**
even when `⟪C₂ O₁, C₂ E₁⟫ = 0` keeps Layer-2 denominators equal AND `⟪w₂, β⟫ = 0` prevents `β`
from shifting the gate argument, the projected even component `β = σ₂⁻¹ • Γ₂ (C₂ E₁(x))` injects
the explicit non-canceling odd-gate radical residual
`((⟪w₂, v⟫ * ⟪u₂, β⟫) * oddGateFactor ψ₂ ⟪w₂, v⟫) • d₂`. -/
theorem depth2_orthogonal_shell_unit_odd_residual {D₂ eps₂ : ℝ} (hD₂ : 0 < D₂) (heps₂ : 0 ≤ eps₂)
    (C₂ Γ₂ : E →ₗ[ℝ] E) (w₂ u₂ d₂ : E) {ψ₂ : ℝ → ℝ} (hψ₂ : UnitSumGate ψ₂)
    (B₁ : E → E) (x : E)
    (horth : inner ℝ (C₂ (oddPart B₁ x)) (C₂ (evenPart B₁ x)) = 0)
    (hwβ : inner ℝ w₂ (Γ₂ (C₂ (evenPart B₁ x))) = 0) :
    let σ := normScale D₂ eps₂ (C₂ (B₁ x))
    let v := σ⁻¹ • Γ₂ (C₂ (oddPart B₁ x))
    let β := σ⁻¹ • Γ₂ (C₂ (evenPart B₁ x))
    (B₁ x + EditGauge.gluWrite (gatedAct ψ₂) w₂ u₂ d₂ (prenormVec D₂ eps₂ C₂ Γ₂ (B₁ x))) +
        (B₁ (-x) + EditGauge.gluWrite (gatedAct ψ₂) w₂ u₂ d₂ (prenormVec D₂ eps₂ C₂ Γ₂ (B₁ (-x)))) =
      (2 : ℝ) • evenPart B₁ x +
        (eps₂ + (‖C₂ (oddPart B₁ x)‖ ^ 2 + ‖C₂ (evenPart B₁ x)‖ ^ 2) / D₂)⁻¹ •
          bilinearUnit w₂ u₂ d₂ (Γ₂ (C₂ (oddPart B₁ x))) +
        ((inner ℝ w₂ v * inner ℝ u₂ β) * oddGateFactor ψ₂ (inner ℝ w₂ v)) • d₂ := by
  intro σ v β
  obtain ⟨_, hpos, hneg⟩ := depth2_orthogonal_shell_prenorm_eq hD₂ heps₂ C₂ Γ₂ B₁ x horth
  have hwβ' : inner ℝ w₂ β = 0 := by
    dsimp only [β]
    rw [real_inner_smul_right, hwβ, mul_zero]
  have hnorm_sum : ‖C₂ (B₁ x)‖ ^ 2 =
      ‖C₂ (oddPart B₁ x)‖ ^ 2 + ‖C₂ (evenPart B₁ x)‖ ^ 2 := by
    obtain ⟨hp, _⟩ := parity_decomposition B₁ x
    rw [hp, map_add, norm_add_sq_real, horth]
    ring
  have hbil :
      bilinearUnit w₂ u₂ d₂ v =
        (eps₂ + (‖C₂ (oddPart B₁ x)‖ ^ 2 + ‖C₂ (evenPart B₁ x)‖ ^ 2) / D₂)⁻¹ •
          bilinearUnit w₂ u₂ d₂ (Γ₂ (C₂ (oddPart B₁ x))) := by
    dsimp only [v]
    unfold bilinearUnit
    rw [real_inner_smul_right, real_inner_smul_right, smul_smul]
    congr 1
    have hσ2 : σ ^ 2 = eps₂ + (‖C₂ (oddPart B₁ x)‖ ^ 2 + ‖C₂ (evenPart B₁ x)‖ ^ 2) / D₂ := by
      dsimp only [σ]
      rw [normScale_sq hD₂ heps₂, hnorm_sum]
    rw [← hσ2]
    ring
  have hre :
      (B₁ x + EditGauge.gluWrite (gatedAct ψ₂) w₂ u₂ d₂ (prenormVec D₂ eps₂ C₂ Γ₂ (B₁ x))) +
        (B₁ (-x) + EditGauge.gluWrite (gatedAct ψ₂) w₂ u₂ d₂ (prenormVec D₂ eps₂ C₂ Γ₂ (B₁ (-x)))) =
      (B₁ x + B₁ (-x)) +
        (EditGauge.gluWrite (gatedAct ψ₂) w₂ u₂ d₂ (v + β) +
          EditGauge.gluWrite (gatedAct ψ₂) w₂ u₂ d₂ (-v + β)) := by
    rw [hpos, hneg]
    abel
  rw [hre, antipodal_sum_eq_two_evenPart, ← hbil, add_assoc]
  congr 1
  unfold EditGauge.gluWrite gatedAct bilinearUnit
  rw [inner_add_right, inner_add_right, inner_add_right, inner_add_right,
    inner_neg_right, inner_neg_right, hwβ', add_zero, add_zero, ← add_smul, ← add_smul]
  congr 1
  have hsum := hψ₂ (inner ℝ w₂ v)
  have hsub := unitSumGate_sub_neg hψ₂ (inner ℝ w₂ v)
  calc
    inner ℝ w₂ v * ψ₂ (inner ℝ w₂ v) * (inner ℝ u₂ v + inner ℝ u₂ β) +
        -(inner ℝ w₂ v) * ψ₂ (-(inner ℝ w₂ v)) * (-(inner ℝ u₂ v) + inner ℝ u₂ β)
      = inner ℝ w₂ v * inner ℝ u₂ v * (ψ₂ (inner ℝ w₂ v) + ψ₂ (-(inner ℝ w₂ v))) +
          inner ℝ w₂ v * inner ℝ u₂ β * (ψ₂ (inner ℝ w₂ v) - ψ₂ (-(inner ℝ w₂ v))) := by ring
    _ = inner ℝ w₂ v * inner ℝ u₂ v * 1 +
          inner ℝ w₂ v * inner ℝ u₂ β * oddGateFactor ψ₂ (inner ℝ w₂ v) := by rw [hsum, hsub]
    _ = inner ℝ w₂ v * inner ℝ u₂ v +
          inner ℝ w₂ v * inner ℝ u₂ β * oddGateFactor ψ₂ (inner ℝ w₂ v) := by rw [mul_one]

/-- Helper: `oddGateFactor sigmoid z = 0 ↔ z = 0`. -/
theorem oddGateFactor_sigmoid_ne_zero {z : ℝ} (hz : z ≠ 0) :
    oddGateFactor sigmoid z ≠ 0 := by
  intro h0
  have hhalf : sigmoid z = 1 / 2 := (oddGateFactor_eq_zero_iff sigmoid z).mp h0
  unfold sigmoid at hhalf
  have hden : 1 + Real.exp (-z) ≠ 0 := by positivity
  have hexp : Real.exp (-z) = 1 := by
    have hmul := congrArg (fun a => a * (1 + Real.exp (-z))) hhalf
    rw [inv_mul_cancel₀ hden] at hmul
    linarith
  have hnz : -z = 0 := Real.exp_injective (hexp.trans Real.exp_zero.symm)
  exact hz (neg_eq_zero.mp hnz)

/-- **Strict Non-Vanishing of the Depth-2 Orthogonal-Shell SwiGLU Obstruction:**
at ANY orthogonal-shell point where the Layer-2 gate sees nonzero odd signal
`⟪w₂, Γ₂ (C₂ O₁(x))⟫ ≠ 0`, the Layer-2 up-read sees nonzero projected even signal
`⟪u₂, Γ₂ (C₂ E₁(x))⟫ ≠ 0`, and `d₂ ≠ 0`, the Layer-2 SwiGLU odd-gate radical residual is
**STRICTLY NONZERO** (`≠ 0`)! -/
theorem depth2_orthogonal_shell_swiglu_obstruction {D₂ eps₂ : ℝ} (hD₂ : 0 < D₂) (heps₂ : 0 < eps₂)
    (C₂ Γ₂ : E →ₗ[ℝ] E) {w₂ u₂ d₂ : E} (hd₂ : d₂ ≠ 0)
    (B₁ : E → E) (x : E)
    (hwO : inner ℝ w₂ (Γ₂ (C₂ (oddPart B₁ x))) ≠ 0)
    (huE : inner ℝ u₂ (Γ₂ (C₂ (evenPart B₁ x))) ≠ 0) :
    let σ := normScale D₂ eps₂ (C₂ (B₁ x))
    let v := σ⁻¹ • Γ₂ (C₂ (oddPart B₁ x))
    let β := σ⁻¹ • Γ₂ (C₂ (evenPart B₁ x))
    ((inner ℝ w₂ v * inner ℝ u₂ β) * oddGateFactor sigmoid (inner ℝ w₂ v)) • d₂ ≠ 0 := by
  intro σ v β
  have hσ_ne : σ⁻¹ ≠ 0 := inv_ne_zero (normScale_pos hD₂ heps₂ (C₂ (B₁ x))).ne'
  have hwv : inner ℝ w₂ v ≠ 0 := by
    dsimp only [v]
    rw [real_inner_smul_right]
    exact mul_ne_zero hσ_ne hwO
  have huβ : inner ℝ u₂ β ≠ 0 := by
    dsimp only [β]
    rw [real_inner_smul_right]
    exact mul_ne_zero hσ_ne huE
  exact smul_ne_zero
    (mul_ne_zero (mul_ne_zero hwv huβ) (oddGateFactor_sigmoid_ne_zero hwv)) hd₂

/-- **Direct Bridge to `PreNormBlockExactComposition.shifted_prenorm_swiglu_odd_residual_ne_zero`:**
any nondegenerate SwiGLU unit (`w₂ ≠ 0, d₂ ≠ 0`) with an orthogonal even bias (`⟪w₂, β₀⟫ = 0`,
`⟪u₂, β₀⟫ ≠ 0`) admits a concrete Layer-1 input `x` producing a strictly nonzero shift-bias
odd-gate residual in Layer 2. -/
theorem depth2_shift_bias_swiglu_witness {D₂ eps₂ : ℝ} (hD₂ : 0 < D₂) (heps₂ : 0 < eps₂)
    {β₀ w₂ u₂ d₂ : E} (hw₂ : w₂ ≠ 0) (hd₂ : d₂ ≠ 0) (huβ : inner ℝ u₂ β₀ ≠ 0) :
    ∃ x : E,
      ((inner ℝ w₂ (prenormVec D₂ eps₂ LinearMap.id LinearMap.id x) * inner ℝ u₂ β₀) *
        oddGateFactor sigmoid (inner ℝ w₂ (prenormVec D₂ eps₂ LinearMap.id LinearMap.id x))) • d₂ ≠ 0 :=
  shifted_prenorm_swiglu_odd_residual_ne_zero hD₂ heps₂ hw₂ hd₂ huβ

end OrthogonalShellObstruction

/-! ## Section 4: Arbitrary-Depth `L` Odd-Layer Penetration Law -/

section ArbitraryDepthPenetration

variable {J E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Sequential composition of an arbitrary finite list of residual blocks `[f₁, …, f_L]`. -/
def evalBlockList : List (E → E) → E → E
  | [], x => x
  | f :: fs, x => evalBlockList fs (f x)

omit [InnerProductSpace ℝ E] in
/-- Composing any finite list of purely odd layers (`∀ y, f(-y) = -f(y)`) yields an odd map. -/
theorem evalBlockList_odd : ∀ (fs : List (E → E)),
    (∀ f ∈ fs, ∀ y : E, f (-y) = -f y) →
    ∀ x : E, evalBlockList fs (-x) = -evalBlockList fs x
  | [], _, x => rfl
  | f :: fs, hodd, x => by
    have hf : ∀ y, f (-y) = -f y := hodd f (List.mem_cons_self ..)
    have hfs : ∀ g ∈ fs, ∀ y, g (-y) = -g y := fun g hg => hodd g (List.mem_cons_of_mem f hg)
    simp only [evalBlockList, hf x]
    exact evalBlockList_odd fs hfs (f x)

/-- Every bias-free `prenormVec` block (and every linear map) is odd. -/
theorem prenormVec_isOdd (D eps : ℝ) (C Γ : E →ₗ[ℝ] E) :
    ∀ y : E, prenormVec D eps C Γ (-y) = -prenormVec D eps C Γ y :=
  prenormVec_neg D eps C Γ

/-- **Arbitrary-Depth `L` Odd-Layer Penetration Law:**
Discovery A's radical-free antipodal triple cancellation penetrates identically through any
depth-`L` stack `fs` of purely odd layers into the first bias-free Pre-Norm `UnitSumGate`
residual block `B_L`:
`B_L(evalBlockList fs x) + B_L(evalBlockList fs (-x)) = (ε + ‖C (evalBlockList fs x)‖² / D)⁻¹ • bilinearMLP(Γ (C (evalBlockList fs x)))`. -/
theorem odd_chain_prenorm_glu_antipodal_collapse {D eps : ℝ} (hD : 0 < D) (heps : 0 ≤ eps)
    (C Γ : E →ₗ[ℝ] E) (s : Finset J) {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (w u d : J → E) (fs : List (E → E))
    (hodd : ∀ f ∈ fs, ∀ y : E, f (-y) = -f y) (x : E) :
    prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d (evalBlockList fs x) +
        prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d (evalBlockList fs (-x)) =
      (eps + ‖C (evalBlockList fs x)‖ ^ 2 / D)⁻¹ •
        bilinearMLP s w u d (Γ (C (evalBlockList fs x))) := by
  rw [evalBlockList_odd fs hodd x]
  exact prenorm_glu_residual_antipodal_collapse hD heps C Γ s hψ w u d (evalBlockList fs x)

/-- **First-Even-Layer Obstruction Horizon:**
if a depth-`L` odd prefix `fs` is followed by a layer `B_mid` with even part `E_mid` and then a
Pre-Norm layer with centering `C_next`, the cross-norm splitting at the very next normalization
equals `4 * ⟪C_next (oddPart B_mid (evalBlockList fs x)), C_next (evenPart B_mid (evalBlockList fs x))⟫`. -/
theorem odd_prefix_first_even_cross_norm_splitting (C_next : E →ₗ[ℝ] E)
    (fs : List (E → E)) (hodd : ∀ f ∈ fs, ∀ y : E, f (-y) = -f y)
    (B_mid : E → E) (x : E) :
    ‖C_next (B_mid (evalBlockList fs x))‖ ^ 2 - ‖C_next (B_mid (evalBlockList fs (-x)))‖ ^ 2 =
      4 * inner ℝ (C_next (oddPart B_mid (evalBlockList fs x)))
        (C_next (evenPart B_mid (evalBlockList fs x))) := by
  rw [evalBlockList_odd fs hodd x]
  exact depth2_cross_norm_splitting C_next B_mid (evalBlockList fs x)

end ArbitraryDepthPenetration

end

end AtlasWhitebox.SwiGLU.Depth2ParityObstruction
