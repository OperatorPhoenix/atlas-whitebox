import AtlasWhitebox.Emergence.MultiscaleCausalEmergenceOfCoT.RectangularPinsker
import AtlasWhitebox.Emergence.MultiscaleCausalEmergenceOfCoT.ZeroEmergence
import AtlasWhitebox.Emergence.MultiscaleCausalEmergenceOfCoT.PositiveEmergence
import AtlasWhitebox.Emergence.MultiscaleCausalEmergenceOfCoT.MirageAndAttentionCeiling

/-!
# Multiscale Causal Emergence of Chain-of-Thought

Barrel umbrella re-exporting:
- `RectangularPinsker`: rectangular Causal Emergence 2.0 primitives (`rectDet`, `rectDeg`, `rectCP`),
  range laws, and dimension-free Pinsker inequality `(tvDist p m)² ≤ klDiv p m`;
- `ZeroEmergence`: 3-scale CoT causal path conservation and exact equivalence between epiphenomenal
  CoT, global erasure lumpability (`CMD = 0`), `cotDeltaCP = 0`, and `EC = 0`;
- `PositiveEmergence`: quantitative faithfulness-to-CE 2.0 lower bound, sharp faithful-vs-epiphenomenal
  separation witness, and 3-scale dynamically lumpable reasoning hierarchy (`Fin 8 → Fin 4 → Bool`);
- `MirageAndAttentionCeiling`: post-hoc rationalization mirage floor/witness and Dobrushin–Hodge
  attention-collapse ceilings on CoT causal emergence.

Literature: Hoel (`arXiv:2503.13395`, `arXiv:2510.02649`); Merrill & Sabharwal (ICLR 2024,
`arXiv:2310.07923`); Turpin et al. (NeurIPS 2023, `arXiv:2305.04388`); Lanham et al.
(`arXiv:2307.13702`).
-/
