import AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge.LogSumExpAndMass
import AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge.UniformBallConvergence
import AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge.IntrinsicTemperatureScaling

/-!
# Tropical Softmax-to-Top-`k` Bridge, Certified Uniform-Ball Convergence & Temperature Scaling

Thin barrel re-exporting LogSumExp and hypersimplex tropical sandwiches, multiplicity-tight Top-1
`ℓ₁` and Top-`k` mass concentration, certified uniform-ball tropical convergence over
`TopKRouterPolytope`, and exact linear temperature scaling of intrinsic attention interactions.
-/
