"""construct/basis.py — direction bases for planting, and the LayerNorm σ-law that makes them readable.

The CONSTRUCT half of the white-box method needs a set of directions to plant features ON. Two laws govern them:

  1. The e35 1-ORTHOGONAL law (load-bearing). A read through a LayerNorm divides by σ AND subtracts the mean
     μ=(r·𝟙)/d. A readout/basis direction `v` with sum(v)≠0 therefore picks up a constant artifact −μ·sum(v)/σ that
     has nothing to do with the planted feature. Making every basis direction orthogonal to the all-ones vector
     (sum(v)=0) kills that artifact at the source. `orthonormal_1ortho` returns such a basis (orthonormal AND ⊥ 𝟙).

  2. Representational OVERLAP. `overlap_direction(base, perp, alpha)` = α·base + √(1−α²)·perp — a unit direction that
     fires a `base`-reader at exactly fraction α. The substrate primitive behind empathy/association (e61): inject the
     overlap and a first-person reader lights at α.

These are pure-numpy direction constructions (no model). They are promoted verbatim from AFFECT-ATLAS
(world.engine._orthonormal + e38._ortho_to_ones + e61's overlap), where the affect SEMANTICS (which direction is
"fear" / "valence") stay; here only the construction is general.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
torch = _wb_import_optional('torch', extra='torch')

def _orthonormal(d, seeds):
    """A list of orthonormal directions in R^d, one per seed (deterministic per-seed draw + Gram-Schmidt). Promoted
    from world.engine._orthonormal — the deterministic organism/feature axes. Returns a list of float64 numpy [d]."""
    vs = []
    for s in seeds:
        x = torch.randn(d, generator=torch.Generator().manual_seed(int(s)), dtype=torch.float64)
        for u in vs:
            x = x - x @ u * u
        vs.append(x / x.norm())
    return [v.numpy() for v in vs]

def _ortho_to_ones(vs):
    """The e35 LAW made constructive: re-orthogonalize a list of directions against 𝟙/√d FIRST (kill the all-ones
    component, so sum(v)=0 and the LayerNorm-mean artifact vanishes), then mutually orthonormalize. Promoted from
    e38._ortho_to_ones. `vs` = a list of [d] vectors; returns the 1-orthogonal orthonormal list."""
    d = len(vs[0])
    ones = np.ones(d) / np.sqrt(d)
    out = []
    for v in vs:
        v = np.asarray(v, np.float64) - np.asarray(v, np.float64) @ ones * ones
        for u in out:
            v = v - v @ u * u
        out.append(v / np.linalg.norm(v))
    return out

def orthonormal_1ortho(d, n, seeds=None):
    """`n` directions in R^d that are orthonormal AND each orthogonal to the all-ones vector (the e35 1-orthogonal
    basis — the readable basis to plant ON). Composes `_orthonormal` (the per-seed draw) with `_ortho_to_ones` (the
    σ-law projection). `seeds` defaults to 1..n (the AFFECT-ATLAS convention, so a planted net reproduces). Returns a
    list of float64 numpy [d]. By construction max|v·𝟙|→0 and the Gram matrix → I."""
    seeds = list(range(1, n + 1)) if seeds is None else list(seeds)
    return _ortho_to_ones(_orthonormal(d, seeds))

def overlap_direction(base, perp, alpha):
    """A unit direction that OVERLAPS `base` by fraction `alpha`: `alpha·base + √(1−alpha²)·perp` (e61). `base` and
    `perp` should be unit and orthogonal (e.g. two rows of an `orthonormal_1ortho` basis). Injecting this direction
    fires a `base`-reading neuron at exactly `alpha` of its first-person response — the substrate of empathy /
    learned association. Returns a float64 numpy [d] (unit, since base⊥perp and α²+(1−α²)=1)."""
    base = np.asarray(base, np.float64)
    perp = np.asarray(perp, np.float64)
    return alpha * base + np.sqrt(max(0.0, 1.0 - alpha * alpha)) * perp
