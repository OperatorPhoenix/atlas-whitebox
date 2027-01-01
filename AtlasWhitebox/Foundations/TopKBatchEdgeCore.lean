import Mathlib
import EconomicNetworks.Hodge.MonotoneCycleCertificate.TopKBatchBiasCompleteness

/-!
# Top-K Batch Constraint Edge Helpers

Pure batch-edge enumeration and logit-gap helpers lifted for `AtlasWhitebox.Hodge.BoxedRouterMargin`.
-/

namespace AtlasWhitebox.Foundations.TopKBatchEdgeCore

open scoped BigOperators Matrix
open Finset
open EconomicNetworks.Hodge.MonotoneCycleCertificate

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- Number of active pairwise batch constraints `(t, i, j)` with `i ∈ S t` and `j ∉ S t`. -/
noncomputable def batchEdgeCard {E T : ℕ} (S : Fin T → Finset (Fin E)) : ℕ :=
  Fintype.card (BatchConstraint S)

/-- Canonical enumeration of active batch constraints. -/
noncomputable def batchEdgeEquiv {E T : ℕ} (S : Fin T → Finset (Fin E)) :
    Fin (batchEdgeCard S) ≃ BatchConstraint S :=
  (Fintype.equivFin (BatchConstraint S)).symm

/-- Source (selected) expert of batch constraint `k`. -/
noncomputable def batchSrc {E T : ℕ} (S : Fin T → Finset (Fin E)) (k : Fin (batchEdgeCard S)) : Fin E :=
  (batchEdgeEquiv S k).1.2.1

/-- Target (unselected) expert of batch constraint `k`. -/
noncomputable def batchDst {E T : ℕ} (S : Fin T → Finset (Fin E)) (k : Fin (batchEdgeCard S)) : Fin E :=
  (batchEdgeEquiv S k).1.2.2

/-- Token index of batch constraint `k`. -/
noncomputable def batchTok {E T : ℕ} (S : Fin T → Finset (Fin E)) (k : Fin (batchEdgeCard S)) : Fin T :=
  (batchEdgeEquiv S k).1.1

/-- Unbiased logit gap `⟨W (src k) - W (dst k), X (tok k)⟩` of batch constraint `k`. -/
noncomputable def batchGap {E T : ℕ} (W : Fin E → V) (X : Fin T → V)
    (S : Fin T → Finset (Fin E)) (k : Fin (batchEdgeCard S)) : ℝ :=
  inner ℝ (W (batchSrc S k) - W (batchDst S k)) (X (batchTok S k))

end AtlasWhitebox.Foundations.TopKBatchEdgeCore
