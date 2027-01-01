import AtlasWhitebox.Superposition.TopKRouterPolytope.ConeAndWallBall
import AtlasWhitebox.Superposition.TopKRouterPolytope.RouterGaugeGroup
import AtlasWhitebox.Superposition.TopKRouterPolytope.BatchBiasFarkas
import AtlasWhitebox.Superposition.TopKRouterPolytope.RegimeSwitchedMoEInputBridge

/-!
# Exact Top-`k` Router Polytope, Wall-Distance Ball, Gauge Group, Load-Bias Infeasibility & Regime-Switched Input Bridge

Thin barrel re-exporting the strict Top-`k` hypersimplex normal-fan cone and zero-slack Euclidean
wall-distance `iff` ball theorems, the exact router-mask gauge group `(ℝ_{>0} × O(V)) ⋉ V`,
the batch load-bias convex polyhedron with cycle and `FarkasReduced` impossibility certificates,
and the regime-switched Top-`k` MoE input-bridge / shared-expert jump invariance laws.
-/
