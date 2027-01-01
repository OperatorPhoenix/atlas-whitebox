import AtlasWhitebox.Superposition.SparseSuperpositionExactRecovery.CoherenceInjectivity
import AtlasWhitebox.Superposition.SparseSuperpositionExactRecovery.GramDebiasing
import AtlasWhitebox.Superposition.SparseSuperpositionExactRecovery.WelchCeilingAndConverses
import AtlasWhitebox.Superposition.SparseSuperpositionExactRecovery.DynamicRangeFreeSignedOMP

/-!
# Sparse Superposition Exact Recovery, Gram Debiasing, Welch Capacity Converse & Dynamic-Range-Free Signed OMP

Thin barrel re-exporting mutual-coherence Gram Gershgorin bounds and `2k`-sparse uniqueness,
2-stage JumpReLU + Gram-inverse debiasing exact recovery and noise stability, the Welch sparsity
ceiling with sharp Simplex-ETF and oversubscribed failure converses, and dynamic-range-free
`|S|`-step signed Orthogonal Matching Pursuit via `GramDebiasing` and `ContrastRead`.
-/
