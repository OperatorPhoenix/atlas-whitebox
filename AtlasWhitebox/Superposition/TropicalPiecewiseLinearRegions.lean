import AtlasWhitebox.Superposition.TropicalPiecewiseLinearRegions.TropicalMaxAffine
import AtlasWhitebox.Superposition.TropicalPiecewiseLinearRegions.DCTropicalMLP
import AtlasWhitebox.Superposition.TropicalPiecewiseLinearRegions.ZaslavskyAndDepthL
import AtlasWhitebox.Superposition.TropicalPiecewiseLinearRegions.FlatVsHyperboloid

/-!
# Tropical Piecewise-Linear Regions, DC ReLU/Maxout Decomposition, Zaslavsky Bound & Flat-vs-Hyperboloid Contrast

Thin barrel re-exporting all declarations in `AtlasWhitebox.Superposition.TropicalPiecewiseLinearRegions`
across four topic-focused sub-modules:
- `TropicalMaxAffine`: convex max-affine geometry, Lipschitz/homogeneity laws, `TopKCone` & LogSumExp bridge.
- `DCTropicalMLP`: exact DC tropical decompositions and Lipschitz bounds for ReLU, LeakyReLU, and Maxout MLPs.
- `ZaslavskyAndDepthL`: Zaslavsky hyperplane-arrangement region bound, 1D tightness, and depth-`L` ReLU ceiling.
- `FlatVsHyperboloid`: flat polyhedral ReLU cells vs. curved Pre-Norm hyperboloid shattering (`ℝ²` witness).
-/
