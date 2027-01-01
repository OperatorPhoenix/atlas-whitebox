import AtlasWhitebox.SwiGLU.RawGateRigidity
import AtlasWhitebox.SwiGLU.SingleTokenResidualJet
import AtlasWhitebox.DecisionContracts.NormalizedQuadricImage
import AtlasWhitebox.DecisionContracts.VocabularyOddsObservability
import Mathlib.Analysis.Analytic.Uniqueness
import Mathlib.Analysis.Calculus.InverseFunctionTheorem.FDeriv

/-!
# One changed MLP observed through a frozen decoder

The input is a continuously variable real residual near zero. The frozen prefix
locally reaches residual neighborhoods and the frozen suffix is locally injective.
An injective terminal observation can then identify the one changed native MLP.
The probability readout can be any certified injective map of the final residual.
-/

namespace AtlasWhitebox.SwiGLU.SingleMLPObservation

open Filter AtlasWhitebox.DecisionContracts.ReadoutConvexity VerificationKernel.Mechanics.Recovered.EditGauge
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open scoped Topology BigOperators

noncomputable section

section Transfer
variable {E Z : Type*} [NormedAddCommGroup E]

/-- Cancel a locally reachable prefix, locally injective suffix, and separating
readout on the neighborhood where both replacement states are observed. -/
theorem upstream_downstream_local_transfer (P S F G : E → E) (R : E → Z)
    (hR : Function.Injective R) (hp : 𝓝 (0 : E) ≤ Filter.map P (𝓝 0))
    (hs : ∃ U ∈ 𝓝 (0 : E), Set.InjOn S U)
    (hf : ContinuousAt F 0) (hg : ContinuousAt G 0) (hf0 : F 0 = 0) (hg0 : G 0 = 0)
    (h : ∀ᶠ x in 𝓝 (0 : E), R (S (F (P x))) = R (S (G (P x)))) : F =ᶠ[𝓝 0] G := by
  obtain ⟨U, hU, hS⟩ := hs
  have he : ∀ᶠ y in 𝓝 (0 : E), R (S (F y)) = R (S (G y)) := hp h
  have hF : ∀ᶠ y in 𝓝 (0 : E), F y ∈ U := hf.preimage_mem_nhds (by rwa [hf0])
  have hG : ∀ᶠ y in 𝓝 (0 : E), G y ∈ U := hg.preimage_mem_nhds (by rwa [hg0])
  filter_upwards [he, hF, hG] with y heq hfy hgy using hS hfy hgy (hR heq)

/-- Regular strict derivatives at zero supply both local conditions. Only the
prefix must fix zero for its image neighborhood to be centered there. -/
theorem local_conditions_of_jets [NormedSpace ℝ E] [CompleteSpace E] (P S : E → E) (DP DS : E ≃L[ℝ] E)
    (hP : HasStrictFDerivAt P (DP : E →L[ℝ] E) 0) (hp0 : P 0 = 0)
    (hS : HasStrictFDerivAt S (DS : E →L[ℝ] E) 0) :
    𝓝 (0 : E) ≤ Filter.map P (𝓝 0) ∧ ∃ U ∈ 𝓝 (0 : E), Set.InjOn S U := by
  refine ⟨by rw [hP.map_nhds_eq_of_equiv, hp0], ?_⟩
  let e := hS.toOpenPartialHomeomorph S
  exact ⟨e.source, e.open_source.mem_nhds hS.mem_toOpenPartialHomeomorph_source, e.injOn⟩

end Transfer

section Native
variable {E Z I J K : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable [Fintype I] [Fintype J]

/-- The actual vector write with arbitrary hidden gates, up rows and down columns. -/
def write (g a : I → E →L[ℝ] ℝ) (d : I → E) (x : E) : E :=
  ∑ i, (a i x * silu (g i x)) • d i

private theorem write_continuous (g a : I → E →L[ℝ] ℝ) (d : I → E) : Continuous (write g a d) := by
  unfold write silu
  fun_prop (disch := intros; positivity)

private theorem write_ray_analytic (g a : I → E →L[ℝ] ℝ) (d : I → E) (w : E) :
    AnalyticOnNhd ℝ (fun t : ℝ => write g a d (t • w)) Set.univ := by
  intro t _
  unfold write
  apply Finset.analyticAt_fun_sum
  intro i _
  simp only [map_smul, smul_eq_mul, silu]
  apply AnalyticAt.smul
  · apply AnalyticAt.mul
    · fun_prop
    · apply AnalyticAt.div
      · fun_prop
      · fun_prop
      · positivity
  · exact analyticAt_const

private theorem normVec_continuous {D eps : ℝ} (hD : 0 < D) (he : 0 < eps) :
    Continuous (normVec (E := E) D eps) := by
  unfold normVec
  apply Continuous.smul _ continuous_id
  apply Continuous.inv₀ _ (fun x => (normScale_pos hD he x).ne')
  unfold normScale
  fun_prop

/-- Positive-offset RMS maps even arbitrarily small input neighborhoods onto
neighborhoods of zero, via its explicit continuous local right inverse. -/
theorem normVec_locally_reaches {D eps : ℝ} (hD : 0 < D) (he : 0 < eps) :
    𝓝 (0 : E) ≤ Filter.map (normVec D eps) (𝓝 0) := by
  let inv (y : E) := Real.sqrt (eps / (1 - ‖y‖^2 / D)) • y
  have hi : ContinuousAt inv 0 := by
    unfold inv
    fun_prop (disch := norm_num)
  have hi0 : inv 0 = 0 := by simp [inv]
  have hinv : ∀ᶠ y : E in 𝓝 0, normVec D eps (inv y) = y := by
    have hsmall : ∀ᶠ y : E in 𝓝 0, ‖y‖^2 < D :=
      (show ContinuousAt (fun y : E => ‖y‖^2) 0 by fun_prop).eventually_lt_const (by simpa using hD)
    exact hsmall.mono fun y hy => (normVec_eq_iff_radial_source hD he _ y).2 ⟨hy, rfl⟩
  intro U hU
  change (normVec D eps) ⁻¹' U ∈ 𝓝 (0 : E) at hU
  have hpre : ∀ᶠ y : E in 𝓝 0, normVec D eps (inv y) ∈ U :=
    (show Tendsto inv (𝓝 0) (𝓝 0) by simpa only [hi0] using hi.tendsto) hU
  filter_upwards [hpre, hinv] with y h₁ h₂ using h₂ ▸ h₁

/-- Full decoded observation at a continuously varied soft residual, with exactly
one mutable pre-normalized residual MLP. -/
def observation (P S : E → E) (R : E → Z) (Γ : E →L[ℝ] E) (D eps : ℝ)
    (g a : I → E →L[ℝ] ℝ) (d : I → E) (x : E) : Z :=
  R (S (P x + write g a d (Γ (normVec D eps (P x)))))

/-- Observation in any neighborhood of zero identifies the entire native write
on the fixed gain's image. The gain may be singular. -/
theorem near_zero_observation_iff_on_gain (P S : E → E) (R : E → Z)
    (hR : Function.Injective R) (hp : 𝓝 (0 : E) ≤ Filter.map P (𝓝 0))
    (hs : ∃ U ∈ 𝓝 (0 : E), Set.InjOn S U) (Γ : E →L[ℝ] E)
    (D eps : ℝ) (hD : 0 < D) (he : 0 < eps)
    (g a : I → E →L[ℝ] ℝ) (d : I → E) (g' a' : J → E →L[ℝ] ℝ) (d' : J → E) :
    (observation P S R Γ D eps g a d =ᶠ[𝓝 0] observation P S R Γ D eps g' a' d') ↔
      ∀ x, write g a d (Γ x) = write g' a' d' (Γ x) := by
  constructor
  · intro h
    let N := fun x : E => Γ (normVec D eps x)
    have hN : Continuous N := Γ.continuous.comp (normVec_continuous hD he)
    have hN0 : N 0 = 0 := by simp [N, normVec]
    have hres := upstream_downstream_local_transfer P S
      (fun y => y + write g a d (N y)) (fun y => y + write g' a' d' (N y)) R hR hp hs
      ((continuous_id.add ((write_continuous g a d).comp hN)).continuousAt)
      ((continuous_id.add ((write_continuous g' a' d').comp hN)).continuousAt)
      (by simp [hN0, write]) (by simp [hN0, write]) h
    have hlocal : ∀ᶠ z : E in 𝓝 0, write g a d (Γ z) = write g' a' d' (Γ z) :=
      normVec_locally_reaches hD he (hres.mono fun _ eq => add_left_cancel eq)
    intro x
    have hsmul : Tendsto (fun t : ℝ => t • x) (𝓝 0) (𝓝 0) := by
      simpa using (by fun_prop : Continuous (fun t : ℝ => t • x)).continuousAt.tendsto (x := 0)
    have hagree : (fun t : ℝ => write g a d (t • Γ x)) =ᶠ[𝓝 0]
        (fun t : ℝ => write g' a' d' (t • Γ x)) := by
      change ∀ᶠ t : ℝ in 𝓝 0, write g a d (t • Γ x) = write g' a' d' (t • Γ x)
      simpa only [map_smul] using (show ∀ᶠ t : ℝ in 𝓝 0,
        write g a d (Γ (t • x)) = write g' a' d' (Γ (t • x)) from hsmul hlocal)
    simpa using congrFun ((write_ray_analytic g a d (Γ x)).eq_of_eventuallyEq
      (write_ray_analytic g' a' d' (Γ x)) hagree) 1
  · exact fun h => Eventually.of_forall (fun x => by simp only [observation, h])

private theorem raw_coordinate (q : E →ₗ[ℝ] ℝ) (g a : I → E →L[ℝ] ℝ) (d : I → E) (x : E) :
    q (write g a d x) =
      RawGateRigidity.rawWrite (fun i => (g i).toLinearMap)
        (fun i (_ : Unit) => q (d i) • (a i).toLinearMap) x () := by
  simp only [write, RawGateRigidity.rawWrite, map_sum, map_smul, smul_eq_mul,
    LinearMap.smul_apply, ContinuousLinearMap.coe_coe]
  exact Finset.sum_congr rfl fun i _ => by ring

open AtlasWhitebox.DecisionContracts.VocabularyOddsObservability

/-- The roster of ideal next-token odds obtained after the frozen suffix and final
RMS normalization. Each coordinate is one token relative to the same reference. -/
def terminalOdds {V : Type*} [Fintype V] [Nonempty V] (U : V → E →ₗ[ℝ] ℝ)
    (ref : V) (roster : Finset V) (G : E ≃ₗ[ℝ] E) (D eps : ℝ) (x : E) : roster → ℝ :=
  fun i => terminalProb U G D eps x i.val / terminalProb U G D eps x ref

/-- End-to-end, one mutable MLP: local identity of the specified vocabulary odds
forces minimum hidden width and, at that width, the full raw gauge orbit. The two
normalization offsets and gains may differ between the MLP and final readout.
The probe minor uses ordinary output coordinates of the actual residual writes. -/
theorem vocabulary_odds_identify_one_mlp {n : ℕ} {V : Type*} [Fintype V] [Nonempty V]
    (P S : E → E) (hp : 𝓝 (0 : E) ≤ Filter.map P (𝓝 0)) (hs : ∃ U ∈ 𝓝 (0 : E), Set.InjOn S U)
    (Γ : E ≃L[ℝ] E) (D eps : ℝ) (hD : 0 < D) (he : 0 < eps)
    (U : V → E →ₗ[ℝ] ℝ) (ref : V) (roster : Finset V)
    (hU : ∀ x y : E, (∀ i ∈ roster, U i x - U ref x = U i y - U ref y) → x = y)
    (G : E ≃ₗ[ℝ] E) (Df ef : ℝ) (hDf : 0 < Df) (hef : 0 < ef)
    (g a : Fin n → E →L[ℝ] ℝ) (d : Fin n → E) (g' a' : J → E →L[ℝ] ℝ) (d' : J → E)
    (hu : ∀ i, g i ≠ 0) (hd : ∀ i j, i ≠ j → g i ≠ g j ∧ g i ≠ -g j)
    (q : K → E →ₗ[ℝ] ℝ) (hsep : ∀ x y, (∀ k, q k x = q k y) → x = y)
    (hn : ∀ i, ∃ k, q k (d i) • (a i).toLinearMap ≠ 0)
    (probe : Fin n → E × K) (M : Matrix (Fin n) (Fin n) ℤ) (den : ℝ)
    (hentry : ∀ l i, (M l i : ℝ) =
      den * (q (probe l).2 (d i) * a i (probe l).1 * g i (probe l).1))
    (p : ℕ) (hm : (M.det : ZMod p) ≠ 0)
    (h : let R := terminalOdds U ref roster G Df ef
      observation P S R Γ D eps g a d =ᶠ[𝓝 0] observation P S R Γ D eps g' a' d') :
    n ≤ Fintype.card J ∧ (n = Fintype.card J → ∃ e : Fin n ≃ J, ∀ i,
      g' (e i) = g i ∧ ∃ c : ℝ, c ≠ 0 ∧ a' (e i) = c • a i ∧ d' (e i) = c⁻¹ • d i) := by
  let R := terminalOdds U ref roster G Df ef
  have hR : Function.Injective R := by
    intro x y hxy
    apply (odds_roster_eq_iff U ref roster hU G Df ef hDf hef x y).mp
    exact fun i hi => congrFun hxy ⟨i, hi⟩
  have hwrite := (near_zero_observation_iff_on_gain P S R hR hp hs Γ D eps hD he g a d g' a' d').mp h
  have hw (x : E) : write g a d x = write g' a' d' x := by
    simpa using hwrite (Γ.symm x)
  have un (i : Fin n) : (g i).toLinearMap ≠ 0 :=
    fun h0 => hu i (ContinuousLinearMap.coe_injective h0)
  have distinct (i j : Fin n) (hij : i ≠ j) :
      (g i).toLinearMap ≠ (g j).toLinearMap ∧ (g i).toLinearMap ≠ -(g j).toLinearMap :=
    ⟨fun h0 => (hd i j hij).1 (ContinuousLinearMap.coe_injective h0),
      fun h0 => (hd i j hij).2 (ContinuousLinearMap.coe_injective h0)⟩
  have raw := RawGateRigidity.raw_parameters_of_cleared_minor
    (fun i => (g i).toLinearMap) (fun j => (g' j).toLinearMap)
    (fun i => (a i).toLinearMap) (fun j => (a' j).toLinearMap)
    (fun i k => q k (d i)) (fun j k => q k (d' j)) un distinct hn
    (fun x k => (raw_coordinate (q k) g a d x).symm.trans
      ((congrArg (q k) (hw x)).trans (raw_coordinate (q k) g' a' d' x))) probe M den hentry p hm
  refine ⟨raw.1, fun hc => ?_⟩
  obtain ⟨e, hem⟩ := raw.2 hc
  refine ⟨e, fun i => ?_⟩
  obtain ⟨hg, c, hc', ha, hd'⟩ := hem i
  refine ⟨ContinuousLinearMap.coe_injective hg, c, hc',
    ContinuousLinearMap.coe_injective ha, hsep _ _ (fun k => ?_)⟩
  simpa only [map_smul, smul_eq_mul] using hd' k

end Native

section FrozenDecoder
open SingleTokenResidualJet AtlasWhitebox.DecisionContracts.VocabularyOddsObservability
variable {E L J V : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
variable [Fintype J] [Fintype V] [Nonempty V]
variable (n : L → ℕ) (A Γa Γm : L → E →L[ℝ] E)
variable (g a : (l : L) → Fin (n l) → E →L[ℝ] ℝ) (d : (l : L) → Fin (n l) → E)
variable (D eps : ℝ)

/-- Frozen full blocks in execution order. The current block's attention precedes
the changed MLP and belongs to its fixed prefix. -/
def frozenSlice (s : List L) : E → E :=
  s.foldr (fun i next => next ∘ oneTokenBlock (A i) (Γa i) (Γm i) (g i) (a i) (d i) D eps) id

def beforeMLP (pre : List L) (l : L) : E → E :=
  (fun y => y + A l (Γa l (normVec D eps y))) ∘ frozenSlice n A Γa Γm g a d D eps pre

/-- The native attention Jacobians determine all local interface premises for any
split, including the target block's own attention residual. -/
theorem frozen_context_regular (hD : 0 < D) (he : 0 < eps)
    (hJ : ∀ i, Function.Bijective (ContinuousLinearMap.id ℝ E + (Real.sqrt eps)⁻¹ • (A i).comp (Γa i)))
    (pre post : List L) (l : L) :
    𝓝 (0 : E) ≤ Filter.map (beforeMLP n A Γa Γm g a d D eps pre l) (𝓝 0) ∧
      ∃ U ∈ 𝓝 (0 : E), Set.InjOn (frozenSlice n A Γa Γm g a d D eps post) U := by
  have hpre := (native_stack_local_equivalence n A Γa Γm g a d D eps hD he hJ pre).1
  have hpost := (native_stack_local_equivalence n A Γa Γm g a d D eps hD he hJ post).2
  let K := ContinuousLinearMap.id ℝ E + (Real.sqrt eps)⁻¹ • (A l).comp (Γa l)
  let T := ContinuousLinearEquiv.ofBijective K (LinearMap.ker_eq_bot.mpr (hJ l).1)
    (LinearMap.range_eq_top.mpr (hJ l).2)
  have hat : HasStrictFDerivAt (fun x => x + A l (Γa l (normVec D eps x))) (T : E →L[ℝ] E) 0 :=
    attention_strict_jet (A l) (Γa l) D eps hD he
  refine ⟨?_, hpost⟩
  rw [beforeMLP, ← Filter.map_map]
  change Filter.map (frozenSlice n A Γa Γm g a d D eps pre) (𝓝 0) = 𝓝 0 at hpre
  rw [hpre, hat.map_nhds_eq_of_equiv, attention_fixes_zero]

/-- Replace exactly one MLP in a one-token decoder, keeping all preceding blocks,
its own attention, and all subsequent blocks fixed. Observing separating terminal
odds near the zero soft token is equivalent to complete equality of the two
native writes on the target gain's image. Arbitrary unequal widths are allowed. -/
theorem frozen_decoder_odds_iff_write (hD : 0 < D) (he : 0 < eps)
    (hJ : ∀ i, Function.Bijective (ContinuousLinearMap.id ℝ E + (Real.sqrt eps)⁻¹ • (A i).comp (Γa i)))
    (pre post : List L) (l : L) (g' a' : J → E →L[ℝ] ℝ) (d' : J → E)
    (U : V → E →ₗ[ℝ] ℝ) (ref : V) (roster : Finset V)
    (hU : ∀ x y : E, (∀ i ∈ roster, U i x - U ref x = U i y - U ref y) → x = y)
    (G : E ≃ₗ[ℝ] E) (Df ef : ℝ) (hDf : 0 < Df) (hef : 0 < ef) :
    let P := beforeMLP n A Γa Γm g a d D eps pre l
    let S := frozenSlice n A Γa Γm g a d D eps post
    let R := terminalOdds U ref roster G Df ef
    (observation P S R (Γm l) D eps (g l) (a l) (d l) =ᶠ[𝓝 0]
      observation P S R (Γm l) D eps g' a' d') ↔
      ∀ x, write (g l) (a l) (d l) (Γm l x) = write g' a' d' (Γm l x) := by
  intro P S R
  obtain ⟨hP, hS⟩ := frozen_context_regular n A Γa Γm g a d D eps hD he hJ pre post l
  apply near_zero_observation_iff_on_gain P S R _ hP hS (Γm l) D eps hD he _ _ _ _ _ _
  intro x y hxy
  apply (odds_roster_eq_iff U ref roster hU G Df ef hDf hef x y).mp
  exact fun i hi => congrFun hxy ⟨i, hi⟩

end FrozenDecoder
end
end AtlasWhitebox.SwiGLU.SingleMLPObservation
