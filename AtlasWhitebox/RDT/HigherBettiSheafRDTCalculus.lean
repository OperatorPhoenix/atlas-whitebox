import AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus.HollowSimplexObstruction
import AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus.DiscreteMayerVietoris
import AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus.MarginPersistenceStability
import AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus.SimplicialEckmannHodgeBetti

/-!
# Combinatorial Nerve Euler-Characteristic Calculus, Simplicial Eckmann–Hodge Betti Theory & White-Box Margin Persistence Stability

Thin barrel re-exporting all declarations in `AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus`
across four sub-modules:
- `HollowSimplexObstruction`: arbitrary-`k` hollow simplex nerve `∂Δ^{k+1}`, exact
  `χ = 1 + (-1)^k`, non-conical obstruction (`χ ≠ 1`), `hollowSphereChart k`, and the
  `ℝ³ \ {0}` (`k = 2`, `χ = 2`) witness.
- `DiscreteMayerVietoris`: simplicial inclusion–exclusion Euler-characteristic additivity,
  subcover Euler-characteristic gluing (`χ = 2 - c` and non-conicality for `c ≥ 2` disjoint
  overlap charts), and the `ℝ²` `gluedLoopCover` witness.
- `MarginPersistenceStability`: Lipschitz and compact-basin persistence stability of
  combinatorial nerve invariants (`nerveSimplices`, `nerveFVec`, `nerveEulerChar`,
  `IsHollowSimplexNerve`, `IsHollowCycleNerve`), contrapositive edit floor, and `k = 2`
  shell-nerve witness.
- `SimplicialEckmannHodgeBetti`: arbitrary-degree simplicial cochain calculus (`d² = 0`),
  Eckmann–Hodge harmonic-dimension equality `dim ker L_q = β_q`, Euler–Poincaré identity,
  arbitrary-apex cone acyclicity, exact `∂Δ^{k+1}` Betti numbers, Mayer–Vietoris `β₀`/`β₁`
  loop birth, and the `∂Δ³ ∪ C₃` (`χ = 0`, `β₁ = 2`) Euler-proxy failure witness.
-/
