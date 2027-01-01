import AtlasWhitebox.Editing.LoRAGaugeOptimality.FrobeniusAndBalancedGram
import AtlasWhitebox.Editing.LoRAGaugeOptimality.NuclearNormAndOrbit
import AtlasWhitebox.Editing.LoRAGaugeOptimality.ZeroLeakageAndObstructionCap

/-!
# LoRA `GL(r)` Gauge Optimality, Unbounded Orbit Amplification & Rank-`r` Gluing Cap

Thin barrel re-exporting all three submodules of `AtlasWhitebox.Editing.LoRAGaugeOptimality`:
- `FrobeniusAndBalancedGram`: `CouplingGauge` bridge, `GL(r)` invariance, balanced-Gram `iff` optimality;
- `NuclearNormAndOrbit`: variational nuclear-norm floor/attainment, rank-1 bridge, unbounded `GL(r)` orbits;
- `ZeroLeakageAndObstructionCap`: full-column-rank zero-leakage reduction and rank-`r` `H¹`/`H⁰` caps.
-/
