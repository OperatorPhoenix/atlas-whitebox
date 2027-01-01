import Mathlib
import AlgebraicInference.Foundations.DecisionNerveCore
import AlgebraicInference.Foundations.MarginBallCore
import AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall.SimplicialNerveEulerChar
import AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus

/-!
# Closed-Loop Construct–Readback RDT & Betti Spectrum Isomorphism (`ENS12`)

Section 4 bridge lifted for `AtlasWhitebox.RDT.CertifiedChartAtlasAndTopologicalSurgery`.
-/

set_option autoImplicit false

namespace AtlasWhitebox.Foundations.ConstructReadbackBettiBridge

open scoped BigOperators
open Finset
open AlgebraicInference.Foundations.DecisionNerveCore
open AlgebraicInference.Foundations.MarginBallCore
open AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall
open AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus

noncomputable section

/-- **Closed-Loop Construct–Readback Eckmann–Hodge Betti Spectrum Isomorphism (`ENS12b`):**
whenever a synthesized network `D_net` agrees with `D_spec` across a certified cover `(S, C)`,
its restricted Čech nerve has the **exact same simplicial Betti number `β_q`** as `D_spec` at
every degree `q : ℕ`. -/
theorem construct_readback_identical_betti_spectrum
    {E Y ι : Type*} [NormedAddCommGroup E] [Fintype ι] [LinearOrder ι]
    (D_spec D_net : E → Y) (S : Finset ι) (C : BallCover E Y ι)
    (heq : ∀ i ∈ S, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i), D_net x = D_spec x)
    (q : ℕ) :
    simplicialBetti
        (nerveNonemptySimplices (fun i : {j : ι // j ∈ S} =>
          Metric.closedBall (C.center i.1) (C.radius i.1) ∩ decisionCell D_net (C.label i.1)))
        (nerve_isSimplicialComplex _) q =
      simplicialBetti
        (nerveNonemptySimplices (fun i : {j : ι // j ∈ S} =>
          Metric.closedBall (C.center i.1) (C.radius i.1) ∩ decisionCell D_spec (C.label i.1)))
        (nerve_isSimplicialComplex _) q := by
  have hchart : (fun i : {j : ι // j ∈ S} =>
      Metric.closedBall (C.center i.1) (C.radius i.1) ∩ decisionCell D_net (C.label i.1)) =
      (fun i : {j : ι // j ∈ S} =>
      Metric.closedBall (C.center i.1) (C.radius i.1) ∩ decisionCell D_spec (C.label i.1)) := by
    funext i
    ext x
    simp only [Set.mem_inter_iff, decisionCell, Set.mem_setOf_eq]
    exact and_congr_right fun hx => by rw [heq i.1 i.2 x hx]
  simp_rw [hchart]

end

end AtlasWhitebox.Foundations.ConstructReadbackBettiBridge
