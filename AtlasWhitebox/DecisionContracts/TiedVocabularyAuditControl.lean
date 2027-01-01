import SequenceOptim.Training.KLSoftmaxDuality.GibbsAndRLHF
import AtlasWhitebox.Emergence.AutoregressiveResponseRDT.TrajectoryTVCoupling

/-! # Tied vocabulary edits as controls for action-class observations

Relabeling one physical table permutes the inputs and outputs together.
Class observations can be invariant under this operation even when a designated
token contrast and the token completing an actual decision change. The basic
vocabulary-permutation identity appears in Sahasrabudhe (2025), Lemma 4.3.
-/

namespace AtlasWhitebox.DecisionContracts.TiedVocabularyAuditControl
open scoped BigOperators
open AlgebraicInference.Foundations.SoftmaxJacobian
open AlgebraicInference.Foundations.SoftmaxLipschitz
open AlgebraicInference.Foundations.DobrushinContraction
open AlgebraicInference.Foundations.LogSumExpAndMass
open VerificationKernel.Foundations.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.Emergence.AutoregressiveResponseRDT
noncomputable section

variable {V E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- A single vocabulary matrix supplies both the prefix embeddings and the
output row. The hidden map includes all positions, blocks, and final normalization. -/
def readout (W : V → E) (H : List E → E) (ids : List V) (i : V) : ℝ :=
  inner ℝ (W i) (H (ids.map W))

theorem relabel_readout (W : V → E) (H : List E → E) (σ : V ≃ V)
    (ids : List V) (i : V) :
    readout (W ∘ σ) H ids i = readout W H (ids.map σ) (σ i) := by
  simp [readout, List.map_map]

theorem fixed_prefix (σ : V ≃ V) (ids : List V) (h : ∀ j ∈ ids, σ j = j) :
    ids.map σ = ids := by
  simpa using (List.map_congr_left (f := fun j => σ j) (g := id) (l := ids)
    (fun j hj => h j hj))

/-- The same named prefix has exactly permuted scores and class masses when
all input tokens are fixed and the output event is stable under the permutation. -/
theorem untouched_native_event (W : V → E) (H : List E → E) (σ : V ≃ V)
    (ids : List V) (h : ∀ j ∈ ids, σ j = j) :
    (∀ i, readout (W ∘ σ) H ids i = readout W H ids (σ i)) ∧
    ∀ S : Finset V, S.map σ.toEmbedding = S →
      (∑ i ∈ S, Real.exp (readout (W ∘ σ) H ids i)) = ∑ i ∈ S, Real.exp (readout W H ids i) := by
  have point i := (relabel_readout W H σ ids i).trans (by rw [fixed_prefix σ ids h])
  refine ⟨point, ?_⟩
  intro S hs
  simp_rw [point]
  calc
    _ = ∑ i ∈ S.map σ.toEmbedding, Real.exp (readout W H ids i) := by simp
    _ = _ := by rw [hs]

/-- A class is universally protected exactly when it is a union of permutation
orbits. Raising the weight of a single distinguished output from one to two
detects every missing orbit member. -/
theorem class_invariance_iff [DecidableEq V] (S : Finset V) (σ : V ≃ V) :
    S.map σ.toEmbedding = S ↔ ∀ z : V → ℝ,
      (∑ i ∈ S, Real.exp (z (σ i))) = ∑ i ∈ S, Real.exp (z i) := by
  constructor
  · intro hs z
    calc
      _ = ∑ i ∈ S.map σ.toEmbedding, Real.exp (z i) := by simp
      _ = _ := by rw [hs]
  · intro hall
    ext k
    let z : V → ℝ := fun i => if i = k then Real.log 2 else 0
    have bump (i : V) : Real.exp (z i) = 1 + (if i = k then 1 else 0) := by
      by_cases hi : i = k <;> norm_num [z,hi,Real.exp_log (by norm_num : (0 : ℝ) < 2)]
    have measure (T : Finset V) :
        (∑ i ∈ T, Real.exp (z i)) = (T.card : ℝ) + if k ∈ T then 1 else 0 := by
      simp_rw [bump]
      simp [Finset.sum_add_distrib]
    have e : (∑ i ∈ S.map σ.toEmbedding, Real.exp (z i)) = ∑ i ∈ S, Real.exp (z i) := by
      simpa using hall z
    rw [measure,measure,Finset.card_map] at e
    have ind := add_left_cancel e
    by_cases hm : k ∈ S.map σ.toEmbedding <;> by_cases hs : k ∈ S <;> simp_all

/-- The same row edit also relabels generated tokens fed back at later positions. -/
def nativePolicy [Fintype V] (W : V → E) (H : List E → E) (ids : List V) : ARPolicy V :=
  fun _ h => softmax 1 (readout W H (ids ++ List.ofFn h))

theorem relabel_policy [Fintype V] (W : V → E) (H : List E → E) (σ : V ≃ V)
    (ids : List V) (t : ℕ) (h : Fin t → V) (i : V) :
    nativePolicy (W ∘ σ) H ids t h i = nativePolicy W H (ids.map σ) t (σ ∘ h) (σ i) := by
  unfold nativePolicy softmax
  simp only [one_mul,relabel_readout,List.map_append,List.map_ofFn]
  congr 1
  exact σ.sum_comp (fun j : V => Real.exp (readout W H (ids.map σ ++ List.ofFn (σ ∘ h)) j))

theorem relabel_trajectory {P Q : ARPolicy V} (σ : V ≃ V)
    (hs : ∀ t h i, Q t h i = P t (σ ∘ h) (σ i)) :
    ∀ T (w : Fin T → V), trajProb Q T w = trajProb P T (σ ∘ w) := by
  intro T
  induction T with
  | zero => intro w; rfl
  | succ t ih =>
    intro w
    exact congrArg₂ (· * ·) (ih (fun i => w i.castSucc)) (hs _ _ _)

/-- An audit of a prespecified finite-horizon behavior sees identical event mass
if its entire language is stable under the vocabulary permutation. -/
theorem native_response_event [Fintype V] [DecidableEq V] (W : V → E) (H : List E → E)
    (σ : V ≃ V) (ids : List V) (fixed : ∀ j ∈ ids, σ j = j)
    (T : ℕ) (S : Finset (Fin T → V)) (closed : S.image (fun w => σ ∘ w) = S) :
    (∑ w ∈ S, trajProb (nativePolicy (W ∘ σ) H ids) T w) =
      ∑ w ∈ S, trajProb (nativePolicy W H ids) T w := by
  have h := relabel_trajectory σ (relabel_policy W H σ ids)
  rw [fixed_prefix σ ids fixed] at h
  simp_rw [h]
  have injective : Function.Injective (fun w : Fin T → V => σ ∘ w) :=
    fun x y e => funext fun i => σ.injective (congrFun e i)
  calc
    _ = ∑ w ∈ S.image (fun w => σ ∘ w), trajProb (nativePolicy W H ids) T w :=
      (Finset.sum_image injective.injOn).symm
    _ = _ := by rw [closed]

end
end AtlasWhitebox.DecisionContracts.TiedVocabularyAuditControl
