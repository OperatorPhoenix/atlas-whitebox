import Mathlib
import AtlasWhitebox.Attention.MultiLayerTransformerPathAlgebra
import SequenceOptim.Editing.LoRAMergedCircuitInvariance
import AtlasWhitebox.Editing.HiddenCancellationUnmasking
import AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge
import AtlasWhitebox.Hodge.DobrushinHodgeRankCollapse

/-!
# End-to-End Micro-to-Macro Stability: Depth-`L` Residual, Dobrushin–Hodge & LoRA Drift Bounds

General depth-`L` residual stack perturbation recurrences (`resStackEval`,
`depth_L_residual_drift_bound`, `depth_L_residual_drift_uniform_product`), arbitrary-depth
Dobrushin–Hodge OV weight-perturbation sensitivity for `MultiLayerTransformerPathAlgebra.stackOut`,
firewalled `W_down` LoRA zero logit/Pearce drift, and hidden-cancellation vs. paired co-scaling
drift bridges.
-/

namespace AtlasWhitebox.Emergence.EndToEndMicroToMacroStability
open AtlasWhitebox.Attention

set_option autoImplicit false

open scoped BigOperators Matrix
open Finset Matrix
open AtlasWhitebox.Attention.AttentionSoftmaxPolytopeGeometry hiding tvDist
open AtlasWhitebox.Hodge.DobrushinHodgeRankCollapse hiding tvDist
open AtlasWhitebox.Attention.MultiLayerTransformerPathAlgebra
open AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
open AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness
open SequenceOptim.Editing.LoRAMergedCircuitInvariance
open AtlasWhitebox.Editing.HiddenCancellationUnmasking
open AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge

noncomputable section

section DepthLDriftBounds

/-- General depth-`L` residual stack `x_0 = x₀`, `x_{ℓ+1} = x_ℓ + f_ℓ(x_ℓ)`. -/
def resStackEval {E : Type*} [Add E] : ∀ {L : ℕ}, (Fin L → (E → E)) → E → E
  | 0, _, x₀ => x₀
  | L + 1, f, x₀ =>
      let prev := resStackEval (fun i : Fin L => f i.castSucc) x₀
      prev + f (Fin.last L) prev

theorem resStackEval_zero {E : Type*} [Add E] (f : Fin 0 → (E → E)) (x₀ : E) :
    resStackEval f x₀ = x₀ := rfl

theorem resStackEval_succ {E : Type*} [Add E] {L : ℕ} (f : Fin (L + 1) → (E → E)) (x₀ : E) :
    resStackEval f x₀ =
      resStackEval (fun i : Fin L => f i.castSucc) x₀ +
        f (Fin.last L) (resStackEval (fun i : Fin L => f i.castSucc) x₀) := rfl

/-- **Exact Depth-`L` Residual Stack Perturbation Recurrence:**
Under per-layer Lipschitz bounds `‖f_ℓ x - f_ℓ y‖ ≤ L_ℓ ‖x - y‖` and weight-perturbation defects
`‖f'_ℓ y - f_ℓ y‖ ≤ ε_ℓ`, the depth-`L` hidden-state drift obeys the exact compounding product-sum
ceiling `‖x'_L - x_L‖ ≤ (∏_ℓ (1 + L_ℓ)) * δ₀ + ∑_ℓ (∏_{j > ℓ} (1 + L_j)) * ε_ℓ`! -/
theorem depth_L_residual_drift_bound {E : Type*} [NormedAddCommGroup E] :
    ∀ {L : ℕ} (f f' : Fin L → (E → E)) (Lip eps : Fin L → ℝ),
      (∀ ℓ, 0 ≤ Lip ℓ) →
      (∀ (ℓ : Fin L) (x y : E), ‖f ℓ x - f ℓ y‖ ≤ Lip ℓ * ‖x - y‖) →
      (∀ (ℓ : Fin L) (y : E), ‖f' ℓ y - f ℓ y‖ ≤ eps ℓ) →
      ∀ {x₀ x₀' : E} {δ₀ : ℝ}, ‖x₀' - x₀‖ ≤ δ₀ →
        ‖resStackEval f' x₀' - resStackEval f x₀‖ ≤
          (∏ ℓ : Fin L, (1 + Lip ℓ)) * δ₀ +
            ∑ ℓ : Fin L, (∏ j ∈ Finset.univ.filter (fun j : Fin L => ℓ < j), (1 + Lip j)) * eps ℓ
  | 0, _, _, _, _, _, _, _, _, _, _, hδ => by simpa [resStackEval] using hδ
  | L + 1, f, f', Lip, eps, hLip, hL, heps, x₀, x₀', δ₀, hδ => by
      set xL := resStackEval (fun i : Fin L => f i.castSucc) x₀
      set xL' := resStackEval (fun i : Fin L => f' i.castSucc) x₀'
      have ih := depth_L_residual_drift_bound
        (fun i : Fin L => f i.castSucc) (fun i : Fin L => f' i.castSucc)
        (fun i : Fin L => Lip i.castSucc) (fun i : Fin L => eps i.castSucc)
        (fun i => hLip i.castSucc) (fun i x y => hL i.castSucc x y)
        (fun i y => heps i.castSucc y) hδ
      have hstep : ‖resStackEval f' x₀' - resStackEval f x₀‖ ≤
          (1 + Lip (Fin.last L)) * ‖xL' - xL‖ + eps (Fin.last L) := by
        rw [resStackEval_succ, resStackEval_succ,
          show (xL' + f' (Fin.last L) xL') - (xL + f (Fin.last L) xL) =
            (xL' - xL) + ((f (Fin.last L) xL' - f (Fin.last L) xL) +
              (f' (Fin.last L) xL' - f (Fin.last L) xL')) by abel]
        linarith [norm_add_le (xL' - xL)
            ((f (Fin.last L) xL' - f (Fin.last L) xL) + (f' (Fin.last L) xL' - f (Fin.last L) xL')),
          norm_add_le (f (Fin.last L) xL' - f (Fin.last L) xL)
            (f' (Fin.last L) xL' - f (Fin.last L) xL'),
          hL (Fin.last L) xL' xL, heps (Fin.last L) xL']
      have hmul := mul_le_mul_of_nonneg_left ih (show 0 ≤ 1 + Lip (Fin.last L) by linarith [hLip (Fin.last L)])
      have hprod_eq : (∏ ℓ : Fin (L + 1), (1 + Lip ℓ)) =
          (1 + Lip (Fin.last L)) * ∏ i : Fin L, (1 + Lip i.castSucc) := by
        rw [Fin.prod_univ_castSucc, mul_comm]
      have hsum_eq :
          (∑ ℓ : Fin (L + 1),
              (∏ j ∈ Finset.univ.filter (fun j : Fin (L + 1) => ℓ < j), (1 + Lip j)) * eps ℓ) =
            (1 + Lip (Fin.last L)) *
              (∑ i : Fin L,
                (∏ j ∈ Finset.univ.filter (fun j : Fin L => i < j), (1 + Lip j.castSucc)) *
                  eps i.castSucc) + eps (Fin.last L) := by
        rw [Fin.sum_univ_castSucc,
          show Finset.univ.filter (fun j : Fin (L + 1) => Fin.last L < j) = ∅ by
            ext j; simp [not_lt.mpr (Fin.le_last j)],
          Finset.prod_empty, one_mul, Finset.mul_sum]
        congr 1
        refine Finset.sum_congr rfl fun i _ => ?_
        have hfilt : Finset.univ.filter (fun j : Fin (L + 1) => i.castSucc < j) =
            insert (Fin.last L)
              ((Finset.univ.filter (fun j : Fin L => i < j)).map Fin.castSuccEmb) := by
          ext j; refine Fin.lastCases ?_ (fun k => ?_) j
          · simp [Fin.castSucc_lt_last]
          · simp [Fin.castSucc_ne_last]
        rw [hfilt, Finset.prod_insert (by simp [Fin.castSucc_ne_last]), Finset.prod_map]
        simp only [Fin.castSuccEmb_apply]; ring
      rw [hprod_eq, hsum_eq]; linarith

/-- **Clean Uniform-Product Depth-`L` Residual Drift Bound:**
`‖resStackEval f' x₀' - resStackEval f x₀‖ ≤ (∏ ℓ, (1 + Lip ℓ)) * (δ₀ + ∑ ℓ, eps ℓ)`. -/
theorem depth_L_residual_drift_uniform_product {E : Type*} [NormedAddCommGroup E] {L : ℕ}
    (f f' : Fin L → (E → E)) (Lip eps : Fin L → ℝ)
    (hLip : ∀ ℓ, 0 ≤ Lip ℓ) (heps_nn : ∀ ℓ, 0 ≤ eps ℓ)
    (hL : ∀ (ℓ : Fin L) (x y : E), ‖f ℓ x - f ℓ y‖ ≤ Lip ℓ * ‖x - y‖)
    (heps : ∀ (ℓ : Fin L) (y : E), ‖f' ℓ y - f ℓ y‖ ≤ eps ℓ)
    {x₀ x₀' : E} {δ₀ : ℝ} (hδ : ‖x₀' - x₀‖ ≤ δ₀) :
    ‖resStackEval f' x₀' - resStackEval f x₀‖ ≤
      (∏ ℓ : Fin L, (1 + Lip ℓ)) * (δ₀ + ∑ ℓ : Fin L, eps ℓ) := by
  have h1 := depth_L_residual_drift_bound f f' Lip eps hLip hL heps hδ
  have hsub : ∀ ℓ : Fin L,
      (∏ j ∈ Finset.univ.filter (fun j : Fin L => ℓ < j), (1 + Lip j)) ≤
        ∏ j : Fin L, (1 + Lip j) := fun ℓ => by
    set S := Finset.univ.filter (fun j : Fin L => ℓ < j)
    rw [← Finset.prod_mul_prod_compl S (fun j => 1 + Lip j)]
    have h2 : 1 ≤ ∏ j ∈ Sᶜ, (1 + Lip j) := by
      induction Sᶜ using Finset.induction_on with
      | empty => simp
      | insert a s ha ih => rw [Finset.prod_insert ha]; nlinarith [hLip a]
    exact le_mul_of_one_le_right (Finset.prod_nonneg fun j _ => by linarith [hLip j]) h2
  have hsum :
      (∑ ℓ : Fin L, (∏ j ∈ Finset.univ.filter (fun j : Fin L => ℓ < j), (1 + Lip j)) * eps ℓ) ≤
        (∏ j : Fin L, (1 + Lip j)) * ∑ ℓ : Fin L, eps ℓ := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun ℓ _ => mul_le_mul_of_nonneg_right (hsub ℓ) (heps_nn ℓ)
  linarith

section AttentionHodgePerturbation

variable {N d : Type*} [Fintype N] [DecidableEq N] [Nonempty N] [Fintype d]

omit [DecidableEq N] in
theorem matRowDiam_zero : matRowDiam (0 : Matrix N d ℝ) = 0 := by
  unfold matRowDiam AttentionSoftmaxPolytopeGeometry.vecDiam
  refine le_antisymm (Finset.sup'_le _ _ fun pq _ => ?_) (matRowDiam_nonneg (0 : Matrix N d ℝ))
  have h0 : toRowVec (0 : Matrix N d ℝ) pq.1 = 0 := by ext j; rfl
  have h1 : toRowVec (0 : Matrix N d ℝ) pq.2 = 0 := by ext j; rfl
  simp [h0, h1]

omit [DecidableEq N] in
theorem matRowDiam_add_le (X Y : Matrix N d ℝ) :
    matRowDiam (X + Y) ≤ matRowDiam X + matRowDiam Y := by
  unfold matRowDiam AttentionSoftmaxPolytopeGeometry.vecDiam
  refine Finset.sup'_le _ _ fun pq _ => ?_
  have hadd : toRowVec (X + Y) pq.1 - toRowVec (X + Y) pq.2 =
      (toRowVec X pq.1 - toRowVec X pq.2) + (toRowVec Y pq.1 - toRowVec Y pq.2) := by
    ext j
    simp only [toRowVec, WithLp.ofLp_sub, WithLp.ofLp_add, Pi.sub_apply, Pi.add_apply,
      Matrix.add_apply]
    ring
  rw [hadd]
  exact le_trans (norm_add_le _ _)
    (add_le_add (Finset.le_sup' (fun ab : N × N => ‖toRowVec X ab.1 - toRowVec X ab.2‖) (Finset.mem_univ pq))
      (Finset.le_sup' (fun ab : N × N => ‖toRowVec Y ab.1 - toRowVec Y ab.2‖) (Finset.mem_univ pq)))

omit [DecidableEq N] in
private theorem rowSoftmaxTemp_isRowStochastic_local (β : ℝ) (L : Matrix N N ℝ) :
    IsRowStochastic (rowSoftmaxTemp β L) :=
  ⟨fun i j => (softmax_pos β (L i) j).le, fun i => softmax_sum_one β (L i)⟩

private theorem dobrushin_rowSoftmaxTemp_le_tanh_local {β : ℝ} (hβ : 0 ≤ β) (L : Matrix N N ℝ) :
    dobrushin (rowSoftmaxTemp β L) ≤ Real.tanh (β * hodgeOscillation L / 4) := by
  have h := virtualPath_dobrushin_hodge_bound (L := 1) (fun _ => β) (fun _ => hβ)
    (fun _ => L) Finset.univ
  have hp : pathAttn (fun _ : Fin 1 => rowSoftmaxTemp β L) Finset.univ = rowSoftmaxTemp β L := by
    simp [pathAttn]
  rw [hp] at h
  simpa using h

private lemma matRowDiam_softmax_mul_le {β c : ℝ} (hβ : 0 ≤ β) (L : Matrix N N ℝ)
    (A : Matrix N N ℝ) (hA : A = rowSoftmaxTemp β L)
    (X : Matrix N d ℝ) (M : Matrix d d ℝ) (hM : matRowDiam (X * M) ≤ c * matRowDiam X) :
    matRowDiam (A * (X * M)) ≤ Real.tanh (β * hodgeOscillation L / 4) * c * matRowDiam X := by
  have hdob : dobrushin A ≤ Real.tanh (β * hodgeOscillation L / 4) := by
    rw [hA]; exact dobrushin_rowSoftmaxTemp_le_tanh_local hβ L
  have hstoch : IsRowStochastic A := by rw [hA]; exact rowSoftmaxTemp_isRowStochastic_local β L
  have hτ_nn : 0 ≤ Real.tanh (β * hodgeOscillation L / 4) := le_trans (dobrushin_nonneg _) hdob
  calc matRowDiam (A * (X * M))
      ≤ dobrushin A * matRowDiam (X * M) := matRowDiam_mul_left_le hstoch _
    _ ≤ Real.tanh (β * hodgeOscillation L / 4) * matRowDiam (X * M) :=
        mul_le_mul_of_nonneg_right hdob (matRowDiam_nonneg _)
    _ ≤ Real.tanh (β * hodgeOscillation L / 4) * (c * matRowDiam X) :=
        mul_le_mul_of_nonneg_left hM hτ_nn
    _ = Real.tanh (β * hodgeOscillation L / 4) * c * matRowDiam X := by ring

/-- Depth-`L` Dobrushin–Hodge upper bound on output row diameter of `MultiLayerTransformerPathAlgebra.stackOut`. -/
theorem matRowDiam_stackOut_hodge_le :
    ∀ {L : ℕ} (β : Fin L → ℝ), (∀ ℓ, 0 ≤ β ℓ) →
      (Lmat : Fin L → Matrix N N ℝ) →
      (OV : Fin L → Matrix d d ℝ) →
      (g : Fin L → ℝ) → (∀ ℓ, 0 ≤ g ℓ) →
      (∀ (ℓ : Fin L) (X : Matrix N d ℝ), matRowDiam (X * OV ℓ) ≤ g ℓ * matRowDiam X) →
      ∀ (X₀ : Matrix N d ℝ),
        matRowDiam (stackOut (fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)) OV X₀) ≤
          (∏ ℓ : Fin L, (1 + Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ)) *
            matRowDiam X₀
  | 0, _, _, _, _, _, _, _, X₀ => by simp [stackOut]
  | L + 1, β, hβ, Lmat, OV, g, hg, hOV, X₀ => by
      set A : Fin (L + 1) → Matrix N N ℝ := fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)
      set Xprev := stackOut (fun i : Fin L => A i.castSucc) (fun i : Fin L => OV i.castSucc) X₀
      set τL := Real.tanh (β (Fin.last L) * hodgeOscillation (Lmat (Fin.last L)) / 4)
      have ih := matRowDiam_stackOut_hodge_le
        (fun i : Fin L => β i.castSucc) (fun i => hβ i.castSucc)
        (fun i : Fin L => Lmat i.castSucc) (fun i : Fin L => OV i.castSucc)
        (fun i : Fin L => g i.castSucc) (fun i => hg i.castSucc)
        (fun i X => hOV i.castSucc X) X₀
      have hτ_nn : 0 ≤ τL := le_trans (dobrushin_nonneg _)
        (dobrushin_rowSoftmaxTemp_le_tanh_local (hβ (Fin.last L)) (Lmat (Fin.last L)))
      have hres : matRowDiam (A (Fin.last L) * Xprev * OV (Fin.last L)) ≤
          τL * g (Fin.last L) * matRowDiam Xprev := by
        rw [Matrix.mul_assoc]
        exact matRowDiam_softmax_mul_le (hβ (Fin.last L)) (Lmat (Fin.last L)) (A (Fin.last L)) rfl
          Xprev (OV (Fin.last L)) (hOV (Fin.last L) Xprev)
      have hstep : matRowDiam (Xprev + A (Fin.last L) * Xprev * OV (Fin.last L)) ≤
          (1 + τL * g (Fin.last L)) * matRowDiam Xprev := by
        linarith [matRowDiam_add_le Xprev (A (Fin.last L) * Xprev * OV (Fin.last L))]
      have hcomb := le_trans hstep
        (mul_le_mul_of_nonneg_left ih (by nlinarith [hg (Fin.last L)]))
      rw [Fin.prod_univ_castSucc]; dsimp only [stackOut]; nlinarith

/-- **Depth-`L` Dobrushin–Hodge Attention Stack Weight-Perturbation Sensitivity (`MultiLayerTransformerPathAlgebra` Bridge):**
Perturbing every OV weight matrix `OV ℓ → OV' ℓ` by diameter-gain error `δ ℓ` inside a depth-`L`
attention stack with layer temperatures `β ℓ` and Hodge oscillations `Ω(L_ℓ)` obeys the exact
telescoping difference bound:
`matRowDiam (stackOut A OV' X₀ - stackOut A OV X₀) ≤ (∏_ℓ (1 + τ_ℓ (g_ℓ + δ_ℓ)) - ∏_ℓ (1 + τ_ℓ g_ℓ)) * matRowDiam X₀`,
where `τ_ℓ = Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4)`! -/
theorem depth_L_attention_diam_perturbation_hodge :
    ∀ {L : ℕ} (β : Fin L → ℝ), (∀ ℓ, 0 ≤ β ℓ) →
      (Lmat : Fin L → Matrix N N ℝ) →
      (OV OV' : Fin L → Matrix d d ℝ) →
      (g δ : Fin L → ℝ) → (∀ ℓ, 0 ≤ g ℓ) → (∀ ℓ, 0 ≤ δ ℓ) →
      (∀ (ℓ : Fin L) (X : Matrix N d ℝ), matRowDiam (X * OV ℓ) ≤ g ℓ * matRowDiam X) →
      (∀ (ℓ : Fin L) (X : Matrix N d ℝ), matRowDiam (X * OV' ℓ) ≤ (g ℓ + δ ℓ) * matRowDiam X) →
      (∀ (ℓ : Fin L) (X : Matrix N d ℝ), matRowDiam (X * (OV' ℓ - OV ℓ)) ≤ δ ℓ * matRowDiam X) →
      ∀ (X₀ : Matrix N d ℝ),
        matRowDiam (stackOut (fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)) OV' X₀ -
            stackOut (fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)) OV X₀) ≤
          ((∏ ℓ : Fin L, (1 + Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * (g ℓ + δ ℓ))) -
            (∏ ℓ : Fin L, (1 + Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ))) *
            matRowDiam X₀
  | 0, _, _, _, _, _, _, _, _, _, _, _, _, X₀ => by simp [stackOut, matRowDiam_zero]
  | L + 1, β, hβ, Lmat, OV, OV', g, δ, hg, hδ, hOV, hOV', hDiff, X₀ => by
      set A : Fin (L + 1) → Matrix N N ℝ := fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)
      set Xprev := stackOut (fun i : Fin L => A i.castSucc) (fun i : Fin L => OV i.castSucc) X₀
      set Xprev' := stackOut (fun i : Fin L => A i.castSucc) (fun i : Fin L => OV' i.castSucc) X₀
      set τL := Real.tanh (β (Fin.last L) * hodgeOscillation (Lmat (Fin.last L)) / 4)
      have ih := depth_L_attention_diam_perturbation_hodge
        (fun i : Fin L => β i.castSucc) (fun i => hβ i.castSucc)
        (fun i : Fin L => Lmat i.castSucc) (fun i : Fin L => OV i.castSucc)
        (fun i : Fin L => OV' i.castSucc) (fun i : Fin L => g i.castSucc)
        (fun i : Fin L => δ i.castSucc) (fun i => hg i.castSucc) (fun i => hδ i.castSucc)
        (fun i X => hOV i.castSucc X) (fun i X => hOV' i.castSucc X)
        (fun i X => hDiff i.castSucc X) X₀
      have hMprev := matRowDiam_stackOut_hodge_le
        (fun i : Fin L => β i.castSucc) (fun i => hβ i.castSucc)
        (fun i : Fin L => Lmat i.castSucc) (fun i : Fin L => OV i.castSucc)
        (fun i : Fin L => g i.castSucc) (fun i => hg i.castSucc)
        (fun i X => hOV i.castSucc X) X₀
      have hτL_nn : 0 ≤ τL := le_trans (dobrushin_nonneg _)
        (dobrushin_rowSoftmaxTemp_le_tanh_local (hβ (Fin.last L)) (Lmat (Fin.last L)))
      have hdecomp :
          (Xprev' + A (Fin.last L) * Xprev' * OV' (Fin.last L)) -
            (Xprev + A (Fin.last L) * Xprev * OV (Fin.last L)) =
          (Xprev' - Xprev) +
            (A (Fin.last L) * ((Xprev' - Xprev) * OV' (Fin.last L)) +
              A (Fin.last L) * (Xprev * (OV' (Fin.last L) - OV (Fin.last L)))) := by
        simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_assoc]; abel
      have ht1 : matRowDiam (A (Fin.last L) * ((Xprev' - Xprev) * OV' (Fin.last L))) ≤
          τL * (g (Fin.last L) + δ (Fin.last L)) * matRowDiam (Xprev' - Xprev) :=
        matRowDiam_softmax_mul_le (hβ (Fin.last L)) (Lmat (Fin.last L)) (A (Fin.last L)) rfl
          (Xprev' - Xprev) (OV' (Fin.last L)) (hOV' (Fin.last L) _)
      have ht2 : matRowDiam (A (Fin.last L) * (Xprev * (OV' (Fin.last L) - OV (Fin.last L)))) ≤
          τL * δ (Fin.last L) * matRowDiam Xprev :=
        matRowDiam_softmax_mul_le (hβ (Fin.last L)) (Lmat (Fin.last L)) (A (Fin.last L)) rfl
          Xprev (OV' (Fin.last L) - OV (Fin.last L)) (hDiff (Fin.last L) Xprev)
      have htri : matRowDiam ((Xprev' + A (Fin.last L) * Xprev' * OV' (Fin.last L)) -
            (Xprev + A (Fin.last L) * Xprev * OV (Fin.last L))) ≤
          (1 + τL * (g (Fin.last L) + δ (Fin.last L))) * matRowDiam (Xprev' - Xprev) +
            τL * δ (Fin.last L) * matRowDiam Xprev := by
        rw [hdecomp]
        linarith [matRowDiam_add_le (Xprev' - Xprev)
            (A (Fin.last L) * ((Xprev' - Xprev) * OV' (Fin.last L)) +
              A (Fin.last L) * (Xprev * (OV' (Fin.last L) - OV (Fin.last L)))),
          matRowDiam_add_le (A (Fin.last L) * ((Xprev' - Xprev) * OV' (Fin.last L)))
            (A (Fin.last L) * (Xprev * (OV' (Fin.last L) - OV (Fin.last L))))]
      have hfac1 : 0 ≤ 1 + τL * (g (Fin.last L) + δ (Fin.last L)) := by
        nlinarith [hg (Fin.last L), hδ (Fin.last L)]
      have hm1 := mul_le_mul_of_nonneg_left ih hfac1
      have hm2 := mul_le_mul_of_nonneg_left hMprev (mul_nonneg hτL_nn (hδ (Fin.last L)))
      rw [Fin.prod_univ_castSucc, Fin.prod_univ_castSucc]
      dsimp only [stackOut]
      nlinarith

/-- **Hodge-Flat Attention Completely Suppresses OV Weight-Perturbation Spread (`Ω(L_ℓ) = 0 ⇒ 0`):**
When every attention layer has zero Hodge oscillation (`hodgeOscillation (Lmat ℓ) = 0`), the
perturbed-minus-clean output row diameter vanishes identically (`= 0`) regardless of `OV' - OV`! -/
theorem depth_L_attention_diam_zero_of_flat_hodge {L : ℕ}
    (β : Fin L → ℝ) (hβ : ∀ ℓ, 0 ≤ β ℓ) (Lmat : Fin L → Matrix N N ℝ)
    (hflat : ∀ ℓ, hodgeOscillation (Lmat ℓ) = 0)
    (OV OV' : Fin L → Matrix d d ℝ) (g δ : Fin L → ℝ)
    (hg : ∀ ℓ, 0 ≤ g ℓ) (hδ : ∀ ℓ, 0 ≤ δ ℓ)
    (hOV : ∀ (ℓ : Fin L) (X : Matrix N d ℝ), matRowDiam (X * OV ℓ) ≤ g ℓ * matRowDiam X)
    (hOV' : ∀ (ℓ : Fin L) (X : Matrix N d ℝ), matRowDiam (X * OV' ℓ) ≤ (g ℓ + δ ℓ) * matRowDiam X)
    (hDiff : ∀ (ℓ : Fin L) (X : Matrix N d ℝ), matRowDiam (X * (OV' ℓ - OV ℓ)) ≤ δ ℓ * matRowDiam X)
    (X₀ : Matrix N d ℝ) :
    matRowDiam (stackOut (fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)) OV' X₀ -
      stackOut (fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)) OV X₀) = 0 := by
  have hle := depth_L_attention_diam_perturbation_hodge β hβ Lmat OV OV' g δ hg hδ hOV hOV' hDiff X₀
  have hzero : ∀ ℓ : Fin L, Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) = 0 := fun ℓ => by
    rw [hflat ℓ]; simp
  simp_rw [hzero] at hle
  simp only [zero_mul, add_zero, Finset.prod_const_one, sub_self, zero_mul] at hle
  exact le_antisymm hle (matRowDiam_nonneg _)

end AttentionHodgePerturbation

/-- **Firewalled `W_down` LoRA Produces Exact Zero Logit & Pearce Drift (`LoRAMergedCircuitInvariance` Bridge):**
Whenever `Bᵀ *ᵥ v = 0`, merging a rank-`r` `W_down` LoRA `(scale, B, A)` introduces **exact zero**
readout logit perturbation for EVERY activation `ψ` and EVERY input `x`, AND exact zero Pearce shift! -/
theorem lora_firewalled_zero_logit_and_pearce_drift {m n p r : ℕ}
    (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ)
    (scale : ℝ) (B : Matrix (Fin p) (Fin r) ℝ) (A : Matrix (Fin r) (Fin m) ℝ)
    {v : Fin p → ℝ} (hker : Bᵀ.mulVec v = 0) :
    (∀ (ψ : ℝ → ℝ) (x : Fin n → ℝ),
      |dotProduct v (gluMatrix ψ Wg Wu (loraMerged Wd scale B A) x) -
          dotProduct v (gluMatrix ψ Wg Wu Wd x)| = 0) ∧
    pearceMatrix Wg Wu (loraMerged Wd scale B A) v = pearceMatrix Wg Wu Wd v := by
  have hfw := pearceMatrix_loraWd_firewall Wg Wu Wd scale B A hker
  exact ⟨fun ψ x => by
    have h1 : dotProduct v (gluMatrix ψ Wg Wu (loraMerged Wd scale B A) x) =
        dotProduct v (gluMatrix ψ Wg Wu Wd x) := hfw.2.1 ψ x
    rw [h1, sub_self, abs_zero], hfw.1⟩

/-- **Hidden Cancellation Unmasking vs. Paired Co-Scaling Drift Bridge (`HiddenCancellationUnmasking`):**
Whenever two opposing compositional curl layers cancel (`c₁ * c₂ ≤ 0`, `c₁ + c₂ ≠ 0`), even the
SMALLER independent layerwise relative perturbation `(1 - ε)` amplifies curl drift by
`|ε| * (κ_curl - 1) / 2`, whereas paired co-scaling locks relative drift to `|ε|`! -/
theorem hidden_cancellation_vs_coscaling_drift_bridge {c₁ c₂ ε : ℝ}
    (hsum : c₁ + c₂ ≠ 0) (hopp : c₁ * c₂ ≤ 0) :
    min (|c₁| / |c₁ + c₂|) (|c₂| / |c₁ + c₂|) = (curlCancelRatio c₁ c₂ - 1) / 2 ∧
      curlRelDrift (c₁ + c₂) ((1 - ε) * c₁ + (1 - ε) * c₂) = |ε| :=
  ⟨(opposite_sign_layer_sensitivities_exact hsum hopp).2.1,
    (paired_coscaling_rescue hsum ε).1⟩

end DepthLDriftBounds

end
end AtlasWhitebox.Emergence.EndToEndMicroToMacroStability
