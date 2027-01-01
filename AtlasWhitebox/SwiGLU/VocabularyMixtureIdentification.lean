import AtlasWhitebox.SwiGLU.SingleMLPObservation
import Mathlib.Analysis.Normed.Affine.AddTorsorBases

/-! # Continuous mixtures of stored tied embeddings identify one changed native MLP

A separating terminal contrast roster, with tied embedding and unembedding,
also gives a full-dimensional input simplex. Its interior need not contain zero.
Full real analyticity of the one-token residual computation transfers these probes
to the zero neighborhood used by the single-MLP observation theorem.
-/

namespace AtlasWhitebox.SwiGLU.VocabularyMixtureIdentification

open Filter Set VerificationKernel.Mechanics.Recovered.EditGauge
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity AtlasWhitebox.DecisionContracts.VocabularyOddsObservability
open SingleMLPObservation SingleTokenResidualJet
open scoped Topology BigOperators ContDiff
noncomputable section

/-- The convex-hull probe convention is exactly the image of the probability
simplex under the weighted sum of the listed stored embeddings. -/
theorem hull_eq_probability_mixtures {E T : Type*} [AddCommGroup E] [Module ℝ E] [Fintype T]
    (e : T → E) : convexHull ℝ (Set.range e) =
      (fun α : T → ℝ => ∑ i, α i • e i) '' stdSimplex ℝ T := by
  classical
  let B : (T → ℝ) →ₗ[ℝ] E := ∑ i, (LinearMap.proj (R := ℝ) i).smulRight (e i)
  have hB (z : T → ℝ) : B z = ∑ i, z i • e i := by simp [B, LinearMap.sum_apply]
  rw [show (fun z : T → ℝ => ∑ i, z i • e i) = ⇑B from funext fun z => (hB z).symm]
  rw [← convexHull_rangle_single_eq_stdSimplex, LinearMap.image_convexHull, ← Set.range_comp]
  congr 2
  funext i
  simp [Function.comp_apply, hB, Pi.single_apply, ite_smul]

/-- An affinely spanning probe hull determines a globally analytic observable. -/
theorem eq_of_vocabulary_hull {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [FiniteDimensional ℝ E] [NormedAddCommGroup F] [NormedSpace ℝ F]
    (s : Set E) (hs : affineSpan ℝ s = ⊤) (f g : E → F)
    (hf : AnalyticOnNhd ℝ f univ) (hg : AnalyticOnNhd ℝ g univ)
    (h : EqOn f g (convexHull ℝ s)) : f = g := by
  obtain ⟨x, hx⟩ := interior_convexHull_nonempty_iff_affineSpan_eq_top.mpr hs
  apply hf.eq_of_eventuallyEq hg (z₀ := x)
  exact Filter.mem_of_superset (mem_interior_iff_mem_nhds.mp hx) h

variable {E V L J : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The input vectors whose logits furnish the selected contrasts, together with
the reference vector. A token mixture is a point of their convex hull. -/
def selectedEmbeddings (w : V → E) (ref : V) (roster : Finset V) : Set E :=
  insert (w ref) (w '' (roster : Set V))

/-- Tying makes the same output contrast test certify a full-dimensional input
simplex or hull. Distinct vocabulary indices may have coincident embeddings. -/
theorem tied_contrasts_span [FiniteDimensional ℝ E] (w : V → E) (U : V → E →ₗ[ℝ] ℝ)
    (htie : ∀ i x, U i x = inner ℝ (w i) x) (ref : V) (roster : Finset V)
    (hU : ∀ x y : E, (∀ i ∈ roster, U i x - U ref x = U i y - U ref y) → x = y) :
    affineSpan ℝ (selectedEmbeddings w ref roster) = ⊤ := by
  let T := selectedEmbeddings w ref roster
  have href : w ref ∈ T := Set.mem_insert _ _
  apply (AffineSubspace.affineSpan_eq_top_iff_vectorSpan_eq_top_of_nonempty ℝ E E ⟨_,href⟩).mpr
  apply Submodule.orthogonal_eq_bot_iff.mp
  apply le_antisymm _ bot_le
  intro x hx
  change x = 0
  apply hU x 0
  intro i hi
  have hwi : w i ∈ T := Set.mem_insert_of_mem _ ⟨i,hi,rfl⟩
  have hdiff : w i - w ref ∈ vectorSpan ℝ T := vsub_mem_vectorSpan ℝ hwi href
  have hzero := (Submodule.mem_orthogonal _ x).mp hx _ hdiff
  simpa only [htie, inner_sub_left, inner_zero_right, sub_zero] using hzero

private theorem rms_analytic (D eps : ℝ) (hD : 0 < D) (he : 0 < eps) :
    ContDiff ℝ ω (normVec (E := E) D eps) := by
  unfold normVec
  apply ContDiff.smul _ contDiff_id
  apply ContDiff.inv _ (fun x => (normScale_pos hD he x).ne')
  unfold normScale
  exact (contDiff_const.add ((contDiff_norm_sq ℝ).div_const D)).sqrt (by intro x; positivity)

private theorem write_analytic {I : Type*} [Fintype I] (g a : I → E →L[ℝ] ℝ) (d : I → E) :
    ContDiff ℝ ω (write g a d) := by
  unfold write silu
  fun_prop (disch := intros; positivity)

private theorem residual_analytic {I : Type*} [Fintype I] (g a : I → E →L[ℝ] ℝ)
    (d : I → E) (Γ : E →L[ℝ] E) (D eps : ℝ) (hD : 0 < D) (he : 0 < eps) :
    ContDiff ℝ ω (fun x => x + write g a d (Γ (normVec D eps x))) :=
  contDiff_id.add ((write_analytic g a d).comp (Γ.contDiff.comp (rms_analytic D eps hD he)))

private theorem attention_analytic (A Γ : E →L[ℝ] E) (D eps : ℝ) (hD : 0 < D) (he : 0 < eps) :
    ContDiff ℝ ω (fun x => x + A (Γ (normVec D eps x))) :=
  contDiff_id.add (A.contDiff.comp (Γ.contDiff.comp (rms_analytic D eps hD he)))

variable (n : L → ℕ) (A Γa Γm : L → E →L[ℝ] E)
variable (g a : (l : L) → Fin (n l) → E →L[ℝ] ℝ) (d : (l : L) → Fin (n l) → E)
variable (D eps : ℝ) (hD : 0 < D) (he : 0 < eps)
include hD he

private theorem frozen_analytic (s : List L) :
    ContDiff ℝ ω (frozenSlice n A Γa Γm g a d D eps s) := by
  induction s with
  | nil => exact contDiff_id
  | cons i tail ih =>
    exact ih.comp ((residual_analytic (g i) (a i) (d i) (Γm i) D eps hD he).comp
      (attention_analytic (A i) (Γa i) D eps hD he))

/-- The concrete frozen decoder needs neither a near-zero assumption on the queries
nor a separate analyticity assumption. Continuous mixtures of just the tied
contrast roster and reference suffice, with arbitrary competing hidden width. -/
theorem tied_mixture_odds_iff_native_write [FiniteDimensional ℝ E] [CompleteSpace E] [Fintype J]
    [Fintype V] [Nonempty V]
    (hJ : ∀ i, Function.Bijective (ContinuousLinearMap.id ℝ E + (Real.sqrt eps)⁻¹ • (A i).comp (Γa i)))
    (pre post : List L) (l : L) (g' a' : J → E →L[ℝ] ℝ) (d' : J → E)
    (w : V → E) (U : V → E →ₗ[ℝ] ℝ) (htie : ∀ i x, U i x = inner ℝ (w i) x)
    (ref : V) (roster : Finset V)
    (hU : ∀ x y : E, (∀ i ∈ roster, U i x - U ref x = U i y - U ref y) → x = y)
    (G : E ≃ₗ[ℝ] E) (Df ef : ℝ) (hDf : 0 < Df) (hef : 0 < ef) :
    let P := beforeMLP n A Γa Γm g a d D eps pre l
    let S := frozenSlice n A Γa Γm g a d D eps post
    let R := terminalOdds U ref roster G Df ef
    EqOn (observation P S R (Γm l) D eps (g l) (a l) (d l)) (observation P S R (Γm l) D eps g' a' d')
      (convexHull ℝ (selectedEmbeddings w ref roster)) ↔
      ∀ x, write (g l) (a l) (d l) (Γm l x) = write g' a' d' (Γm l x) := by
  intro P S R
  constructor
  · intro h
    have hR : Function.Injective R := by
      intro x y hxy
      exact (odds_roster_eq_iff U ref roster hU G Df ef hDf hef x y).mp (fun i hi => congrFun hxy ⟨i,hi⟩)
    have hp : ContDiff ℝ ω P := (attention_analytic (A l) (Γa l) D eps hD he).comp
      (frozen_analytic n A Γa Γm g a d D eps hD he pre)
    have hs := frozen_analytic n A Γa Γm g a d D eps hD he post
    let left := observation P S id (Γm l) D eps (g l) (a l) (d l)
    let right := observation P S id (Γm l) D eps g' a' d'
    have hleft : ContDiff ℝ ω left := hs.comp ((residual_analytic (g l) (a l) (d l) (Γm l) D eps hD he).comp hp)
    have hright : ContDiff ℝ ω right := hs.comp ((residual_analytic g' a' d' (Γm l) D eps hD he).comp hp)
    have heq := eq_of_vocabulary_hull _ (tied_contrasts_span w U htie ref roster hU) left right
      hleft.analyticOnNhd hright.analyticOnNhd (fun x hx => hR (h hx))
    apply (frozen_decoder_odds_iff_write n A Γa Γm g a d D eps hD he hJ pre post l g' a' d'
      U ref roster hU G Df ef hDf hef).mp
    exact Eventually.of_forall fun x => congrArg R (congrFun heq x)
  · intro h x _
    simp only [observation, h]

end
end AtlasWhitebox.SwiGLU.VocabularyMixtureIdentification
