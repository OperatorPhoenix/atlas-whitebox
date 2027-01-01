import AtlasWhitebox.Emergence.AutoregressiveResponseRDT.PrefixTreePullback
import AtlasWhitebox.Emergence.AutoregressiveResponseRDT.TrajectoryTVCoupling
import AtlasWhitebox.Emergence.AutoregressiveResponseRDT.CommitmentAndLumpability

/-!
# Autoregressive Response-Pattern RDT

Barrel module re-exporting all three submodules of `AutoregressiveResponseRDT`:
1. `PrefixTreePullback`: prefix-conditioned state maps, trajectory/pattern cells, and emergent
   pattern-grain disconnection.
2. `TrajectoryTVCoupling`: finite probability distributions, TV metric, autoregressive policies,
   telescoping trajectory TV coupling, coarse-pattern stability, and sharpness attainment.
3. `CommitmentAndLumpability`: commitment-fork safety radius, tropical log-odds sandwich,
   probabilistic dynamical lumpability, and `DynamicRDTQuotientEquivalence` / `MibAlgebra` bridges.
-/
