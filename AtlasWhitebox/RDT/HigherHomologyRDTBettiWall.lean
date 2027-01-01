import AtlasWhitebox.RDT.HigherHomologyRDTBettiWall.CycleNerveH1
import AtlasWhitebox.RDT.HigherHomologyRDTBettiWall.AnnularDecisionCells
import AtlasWhitebox.RDT.HigherHomologyRDTBettiWall.ConvexHoleImpossibility
import AtlasWhitebox.RDT.HigherHomologyRDTBettiWall.PositiveRealizations

/-!
# Higher-Homology (`H₁`) RDT Betti Wall: Annular Decision Cells, Čech-Nerve Cycle Obstructions & Convex vs. Quadratic/ReLU Realizability

Thin barrel re-exporting all declarations in `AtlasWhitebox.RDT.HigherHomologyRDTBettiWall`
across four topic-focused sub-modules:
- `CycleNerveH1`: hollow `n`-cycle Čech nerve `C_n`, `H¹(C_n) ≅ ℝ` exactness, harmonic energy floor, homeomorphism & ResNet invariance.
- `AnnularDecisionCells`: trig-free `β₀ = 1` path-connectedness, non-convexity, and exact `C₄` convex open covers of `boxAnnulus` & `euclidAnnulus`.
- `ConvexHoleImpossibility`: convex ball-swallowing theorem, linear readout impossibility, and `H₀`-blindness vs. `H₁`-obstruction separation.
- `PositiveRealizations`: degree-2 Pearce/quadratic Euclidean annulus and 1-layer 4-neuron ReLU diamond annulus realizations.
-/
