import AtlasWhitebox.Descent.NormalizedMechanicsInhabitant.BoundaryAlgebra
import AtlasWhitebox.Descent.NormalizedMechanicsInhabitant.FullWriteSystem
import AtlasWhitebox.Descent.NormalizedMechanicsInhabitant.AxisOnlySystem
import AtlasWhitebox.Descent.NormalizedMechanicsInhabitant.Slice2DSystem
import AtlasWhitebox.Descent.NormalizedMechanicsInhabitant.FiniteDimensionalResidualStream

/-!
# Normalized-read residual-stream crystallization inhabitant

Thin re-export barrel for the five sub-modules of `NormalizedMechanicsInhabitant`:

- `BoundaryAlgebra`: hyperboloid decision law (`score_gt_iff_critThreshold`), saturation, and radial scaling lemmas.
- `FullWriteSystem`: unrestricted additive-write `0-D` / `1-D` / `d-D` crystallization trichotomy.
- `AxisOnlySystem`: purely readout-axis writes and the `1-D` nonlinear hyperboloid-offset crystal.
- `Slice2DSystem`: exact `2-D` slice crystallization and `NormalizedReadBall` bridge.
- `FiniteDimensionalResidualStream`: concrete `EuclideanSpace ℝ (Fin d)` (`d ≥ 2`) instantiation.
-/
