import AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall.Sharpness2D
import AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall.ReLUArbitraryDimWall
import AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall.SimplicialNerveEulerChar
import AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall.FiniteStoneZaslavskyROBDD

/-!
# Zaslavsky Arbitrary-Dimension Topological Capacity Wall, 2-D Exact Sharpness, Simplicial Nerve Euler Characteristic & Finite Stone ROBDD Compression

Thin umbrella module re-exporting:
1. `AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall.Sharpness2D` — exact 2-D parabola-tangent
   attainment `R(m, 2) = 1 + m + m (m - 1) / 2` and unified 1-D/2-D sharpness;
2. `AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall.ReLUArbitraryDimWall` — arbitrary-dimension
   `ℝ^d` 1-layer ReLU disconnected-island and chamber capacity wall `N ≤ zaslavskySum m d`;
3. `AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall.SimplicialNerveEulerChar` — finite Čech-nerve
   `f`-vector and Euler characteristic laws (`χ(Cone) = 1`, `χ(C_n) = 0`, `χ = β₀`, disjoint
   additivity, and homeomorphism / residual-stack invariance);
4. `AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall.FiniteStoneZaslavskyROBDD` — finite Stone
   spectrum / guard-quotient collapse, Zaslavsky polyhedral ROBDD compression (`≤ zaslavskySum m d`
   atoms, `≤ 2^(zaslavskySum m d)` Boolean guards), clopen-atom `π₀` bijection, and chamberwise-
   affine finite-atom patching.

Extent: pure `NO DATA` / `law`.
-/
