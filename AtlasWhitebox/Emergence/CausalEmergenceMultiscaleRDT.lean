import AtlasWhitebox.Emergence.CausalEmergenceMultiscaleRDT.CE2Primitives
import AtlasWhitebox.Emergence.CausalEmergenceMultiscaleRDT.MultiscaleApportioning
import AtlasWhitebox.Emergence.CausalEmergenceMultiscaleRDT.DobrushinHodgeCeilingAndMirage

/-!
# Causal Emergence 2.0 Multiscale RDT: Size-Free `Det`/`Deg`/`CP`, Multiscale Apportioning `EC`, Dual Lumpable Mechanisms, Dobrushin–Hodge Ceiling & Non-Lumpable Mirage Obstruction

Thin barrel re-exporting all three submodules of `AtlasWhitebox.Emergence.CausalEmergenceMultiscaleRDT`:
1. `CE2Primitives`: base-invariant `shannonEnt`, `meanEffect`, `meanRowEnt`, `determinism`,
   `degeneracy`, `causalPrimitives ∈ [0, 1]`, bijection maximality, and constant-row vanishing.
2. `MultiscaleApportioning`: `deltaCP`, `emergentComplexity`, telescoping conservation,
   `0 ≤ EC ≤ log (k + 1)` bounds, dual lumpable emergence mechanisms (degeneracy collapse &
   intra-block noise absorption), and the 3-scale positive-`EC` witness.
3. `DobrushinHodgeCeilingAndMirage`: Hölder-`1/2` entropy continuity, Dobrushin–Hodge ceiling on
   `CP(T)` and `CP(rowSoftmaxTemp β L)`, and the 4-state `non_lumpable_emergence_mirage` obstruction.
-/
