import AtlasWhitebox.DecisionContracts.ReadoutConvexity.PreNormConvexityDichotomy
import AtlasWhitebox.Attention.AttentionIntrinsicGauge
import VerificationKernel.Kernel.Decisions.EditGauge
import Mathlib.Analysis.Calculus.InverseFunctionTheorem.FDeriv

/-!
# One-token residual derivatives at zero

One real key has probability one in unmodified causal softmax. The value, repeated
over query heads and passed through the output matrix, therefore gives a linear attention
write on the normalized input. A bias-free SwiGLU neuron multiplies two factors vanishing
at zero, so its derivative there is zero. Both residual sublayers fix zero.
-/

namespace AtlasWhitebox.SwiGLU.SingleTokenResidualJet

open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity VerificationKernel.Mechanics.Recovered.EditGauge Filter
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open scoped Topology BigOperators

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Without an attention sink, a one-token head returns its value for every query/key score. -/
theorem singleton_weighted_value (s : Unit → ℝ) (v : Unit → E) :
    (∑ j, AtlasWhitebox.Attention.AttentionIntrinsicGauge.softmaxVec s j • v j) = v () := by
  simp [AtlasWhitebox.Attention.AttentionIntrinsicGauge.softmaxVec, (Real.exp_pos (s ())).ne']

private theorem normVec_zero (D eps : ℝ) : normVec (E := E) D eps 0 = 0 := by
  simp [normVec]

/-- The linearization of RMS normalization at the origin is scalar multiplication. -/
theorem normVec_strict_jet (D eps : ℝ) (hD : 0 < D) (he : 0 < eps) :
    HasStrictFDerivAt (normVec (E := E) D eps)
      ((Real.sqrt eps)⁻¹ • ContinuousLinearMap.id ℝ E) 0 := by
  let scale := fun x : E => (normScale D eps x)⁻¹
  have hscale : ContDiffAt ℝ 1 scale 0 := by
    apply ContDiffAt.inv _ (normScale_pos hD he (0 : E)).ne'
    apply ContDiffAt.sqrt _ (by simpa using he.ne')
    simp only [div_eq_mul_inv]
    exact contDiffAt_const.add ((contDiff_norm_sq ℝ (E := E)).contDiffAt.mul contDiffAt_const)
  have hs := (hscale.hasStrictFDerivAt one_ne_zero).smul (hasStrictFDerivAt_id (𝕜 := ℝ) (0 : E))
  change HasStrictFDerivAt (scale • (id : E → E)) _ 0
  simpa [scale, normScale] using hs

/-- Linear attention factors are ordered value first, grouped-query repeats next and output
projection last. Their composition is A. The residual Jacobian includes the identity. -/
theorem attention_strict_jet (A Γ : E →L[ℝ] E) (D eps : ℝ) (hD : 0 < D) (he : 0 < eps) :
    HasStrictFDerivAt (fun x => x + A (Γ (normVec D eps x)))
      (ContinuousLinearMap.id ℝ E + (Real.sqrt eps)⁻¹ • A.comp Γ) 0 := by
  have h := (A.comp Γ).hasStrictFDerivAt.comp 0 (normVec_strict_jet D eps hD he)
  simpa [ContinuousLinearMap.comp_smul, Pi.add_def] using
    (hasStrictFDerivAt_id (𝕜 := ℝ) (0 : E)).add h

theorem attention_fixes_zero (A Γ : E →L[ℝ] E) (D eps : ℝ) :
    (0 : E) + A (Γ (normVec D eps 0)) = 0 := by
  simp [normVec_zero]

variable {ι : Type*} [Fintype ι]

private theorem bare_mlp_strict_jet (g u : ι → E →L[ℝ] ℝ) (d : ι → E) :
    HasStrictFDerivAt (𝕜 := ℝ) (fun y : E => ∑ j, (u j y * silu (g j y)) • d j) 0 0 := by
  have hsilu : ContDiffAt ℝ 1 silu 0 := by
    unfold silu
    fun_prop (disch := positivity)
  have hterm (j : ι) :
      HasStrictFDerivAt (𝕜 := ℝ) (fun y : E => (u j y * silu (g j y)) • d j) 0 0 := by
    have hs := (hsilu.hasStrictFDerivAt one_ne_zero)
    have hsg := (show HasStrictFDerivAt silu _ (g j 0) by simpa only [map_zero] using hs).comp
      0 (g j).hasStrictFDerivAt
    have h := ((u j).hasStrictFDerivAt.mul hsg).smul_const (d j)
    simpa [silu, Pi.mul_def] using h
  simpa using HasStrictFDerivAt.fun_sum (u := Finset.univ) (fun j _ => hterm j)

/-- The native bias-free pre-normalized SwiGLU residual has the identity strict derivative
at zero for every choice of its weights, gain and finite hidden width. -/
theorem mlp_strict_jet (g u : ι → E →L[ℝ] ℝ) (d : ι → E) (Γ : E →L[ℝ] E)
    (D eps : ℝ) (hD : 0 < D) (he : 0 < eps) :
    HasStrictFDerivAt (fun x : E => x + ∑ j, (u j (Γ (normVec D eps x)) *
      silu (g j (Γ (normVec D eps x)))) • d j) (ContinuousLinearMap.id ℝ E) 0 := by
  have hn := Γ.hasStrictFDerivAt.comp 0 (normVec_strict_jet D eps hD he)
  have hw := bare_mlp_strict_jet g u d
  have hz : Γ (normVec D eps 0) = 0 := by simp [normVec_zero]
  rw [← hz] at hw
  have h := (hasStrictFDerivAt_id (𝕜 := ℝ) (0 : E)).add (hw.comp 0 hn)
  simpa [Pi.add_def] using h

theorem mlp_fixes_zero (g u : ι → E →L[ℝ] ℝ) (d : ι → E) (Γ : E →L[ℝ] E) (D eps : ℝ) :
    (0 : E) + ∑ j, (u j (Γ (normVec D eps 0)) * silu (g j (Γ (normVec D eps 0)))) • d j = 0 := by
  simp [normVec_zero]

/-- The MLP reads the post-attention residual, using its own stored normalization gain. -/
noncomputable def oneTokenBlock (A Γa Γm : E →L[ℝ] E) (g u : ι → E →L[ℝ] ℝ)
    (d : ι → E) (D eps : ℝ) (x : E) : E :=
  let z := x + A (Γa (normVec D eps x))
  z + ∑ j, (u j (Γm (normVec D eps z)) * silu (g j (Γm (normVec D eps z)))) • d j

theorem oneTokenBlock_fixes_zero (A Γa Γm : E →L[ℝ] E) (g u : ι → E →L[ℝ] ℝ)
    (d : ι → E) (D eps : ℝ) : oneTokenBlock A Γa Γm g u d D eps 0 = 0 := by
  simp [oneTokenBlock, normVec_zero]

/-- At zero the MLP contributes no first-order correction after the attention residual. -/
theorem oneTokenBlock_strict_jet (A Γa Γm : E →L[ℝ] E) (g u : ι → E →L[ℝ] ℝ)
    (d : ι → E) (D eps : ℝ) (hD : 0 < D) (he : 0 < eps) :
    HasStrictFDerivAt (oneTokenBlock A Γa Γm g u d D eps)
      (ContinuousLinearMap.id ℝ E + (Real.sqrt eps)⁻¹ • A.comp Γa) 0 := by
  have hm := mlp_strict_jet g u d Γm D eps hD he
  rw [← attention_fixes_zero A Γa D eps] at hm
  unfold oneTokenBlock
  simpa using hm.comp 0 (attention_strict_jet A Γa D eps hD he)

variable {κ : Type*}

/-- Strict derivative of a frozen list in execution order. The head of the list acts first. -/
theorem list_strict_jet (f : κ → E → E) (J : κ → E ≃L[ℝ] E)
    (hf : ∀ i, HasStrictFDerivAt (f i) (J i : E →L[ℝ] E) 0) (hz : ∀ i, f i 0 = 0)
    (s : List κ) : HasStrictFDerivAt (s.foldr (fun i k => k ∘ f i) id)
    ((s.foldr (fun i k => (J i).trans k) (ContinuousLinearEquiv.refl ℝ E) : E ≃L[ℝ] E) : E →L[ℝ] E) 0 := by
  induction s with
  | nil => exact hasStrictFDerivAt_id (𝕜 := ℝ) 0
  | cons i s ih =>
    have h := (show HasStrictFDerivAt _ _ (f i 0) by simpa only [hz] using ih).comp 0 (hf i)
    exact h

omit [InnerProductSpace ℝ E] in
theorem list_fixes_zero (f : κ → E → E) (hz : ∀ i, f i 0 = 0) (s : List κ) :
    (s.foldr (fun i k => k ∘ f i) id) 0 = 0 := by
  induction s with
  | nil => rfl
  | cons i s ih => simpa only [List.foldr_cons, Function.comp_apply, hz] using ih

/-- Every list slice with invertible frozen derivatives maps the zero neighborhood onto
itself as a filter and is injective on a neighborhood of zero. -/
theorem list_local_equivalence [CompleteSpace E] (f : κ → E → E) (J : κ → E ≃L[ℝ] E)
    (hf : ∀ i, HasStrictFDerivAt (f i) (J i : E →L[ℝ] E) 0) (hz : ∀ i, f i 0 = 0)
    (s : List κ) :
    Filter.map (s.foldr (fun i k => k ∘ f i) id) (𝓝 0) = 𝓝 0 ∧
      ∃ U ∈ 𝓝 (0 : E), Set.InjOn (s.foldr (fun i k => k ∘ f i) id) U := by
  let F := s.foldr (fun i k => k ∘ f i) id
  have h := list_strict_jet f J hf hz s
  refine ⟨?_, ?_⟩
  · simpa only [list_fixes_zero f hz s] using h.map_nhds_eq_of_equiv
  · let e := h.toOpenPartialHomeomorph F
    exact ⟨e.source, e.open_source.mem_nhds h.mem_toOpenPartialHomeomorph_source, e.injOn⟩

/-- A stack of actual attention/MLP blocks has local reach and injectivity on any chosen
list of layers once each stored attention Jacobian is bijective. MLP widths may vary. -/
theorem native_stack_local_equivalence [CompleteSpace E] (n : κ → ℕ)
    (A Γa Γm : κ → E →L[ℝ] E) (g u : (i : κ) → Fin (n i) → E →L[ℝ] ℝ)
    (d : (i : κ) → Fin (n i) → E) (D eps : ℝ) (hD : 0 < D) (he : 0 < eps)
    (hJ : ∀ i, Function.Bijective (ContinuousLinearMap.id ℝ E +
      (Real.sqrt eps)⁻¹ • (A i).comp (Γa i))) (s : List κ) :
    let F := fun i => oneTokenBlock (A i) (Γa i) (Γm i) (g i) (u i) (d i) D eps
    Filter.map (s.foldr (fun i k => k ∘ F i) id) (𝓝 0) = 𝓝 0 ∧
      ∃ U ∈ 𝓝 (0 : E), Set.InjOn (s.foldr (fun i k => k ∘ F i) id) U := by
  let K := fun i => ContinuousLinearMap.id ℝ E + (Real.sqrt eps)⁻¹ • (A i).comp (Γa i)
  let J := fun i => ContinuousLinearEquiv.ofBijective (K i)
    (LinearMap.ker_eq_bot.mpr (hJ i).injective) (LinearMap.range_eq_top.mpr (hJ i).surjective)
  apply list_local_equivalence _ J _ _ s
  · intro i
    exact oneTokenBlock_strict_jet (A i) (Γa i) (Γm i) (g i) (u i) (d i) D eps hD he
  · intro i
    exact oneTokenBlock_fixes_zero (A i) (Γa i) (Γm i) (g i) (u i) (d i) D eps

end AtlasWhitebox.SwiGLU.SingleTokenResidualJet
