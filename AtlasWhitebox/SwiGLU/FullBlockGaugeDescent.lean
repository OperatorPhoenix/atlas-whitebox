import AtlasWhitebox.SwiGLU.FullBlockGaugeDescent.SymmetryLadder
import AtlasWhitebox.SwiGLU.FullBlockGaugeDescent.BlockGaugeAction
import AtlasWhitebox.SwiGLU.FullBlockGaugeDescent.BlockDescent
import AtlasWhitebox.SwiGLU.FullBlockGaugeDescent.MultiHeadSheafCap

/-!
# Full Modern Transformer Block Gauge Descent & Multi-Head Sheaf Obstruction Cap

Barrel umbrella re-exporting:
- `SymmetryLadder`: residual-stream symmetry-breaking ladder (`O(d)` RMSNorm → `O(1⊥) × {±1}`
  LayerNorm → `{±1}^d` distinct-gain RMSNorm, and `B_d` vs. `{±1} × S_d` / `S_d` transport);
- `BlockGaugeAction`: unified Pre-RMSNorm RoPE-MHA + SwiGLU / Top-`k` MoE Transformer block,
  multi-head RoPE DoF collapse (`h * 4m² → h * 2m`), and end-to-end composite gauge invariance;
- `BlockDescent`: Wing-2 finite Čech descent equivalences and inhabited orbit descent data for the
  discrete block-gauge subgroup `{±1}^d × S_h × S_{d_ff} × S_E`;
- `MultiHeadSheafCap`: multi-head rank caps (`k * d_v`, `2 * k * d_v`) and cellular-sheaf `H¹`
  obstruction survival under multi-head edits.

Literature: Sweeney (`arXiv:2606.31963`); Yukhimchuk et al. (`arXiv:2606.16461`); Zhang et al.
(ICML 2025, `arXiv:2502.00264`); Wang & Wang (NeurReps 2025, PMLR 282).
-/
