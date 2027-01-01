import AtlasWhitebox.SwiGLU.PreNormBlockExactComposition.PreNormParity
import AtlasWhitebox.SwiGLU.PreNormBlockExactComposition.ShiftBiasAndMatrix
import AtlasWhitebox.SwiGLU.PreNormBlockExactComposition.NormalizedMoERouter

/-!
# Pre-Norm Residual GLU Block Composition and Normalized Top-`k` MoE Router Geometry

Barrel re-exporting:
- `PreNormParity`: bias-free Pre-RMSNorm / Pre-LayerNorm `UnitSumGate` residual antipodal
  collapse (homogeneous quadratic numerator over radial denominator `(ε + ‖C x‖² / D)`),
  polarization, sphere extraction, and large-radius ray limit;
- `ShiftBiasAndMatrix`: additive shift-bias (`β ≠ 0`) odd-gate obstruction and matrix-coordinate
  pre-norm collapse wired to `EditGauge.rmsScale`;
- `NormalizedMoERouter`: pre-norm Top-`k` MoE router antipodal bias isolation and convexity-vs-bias
  dichotomy.
-/
