"""All inclusion-minimal sufficient read sets on an explicitly admitted finite roster."""
from collections.abc import Sequence
from dataclasses import dataclass

@dataclass(frozen=True)
class Explanation:
    reads: tuple[int, ...]
    deletion_witnesses: tuple[int, ...]

@dataclass(frozen=True)
class Extraction:
    explanations: tuple[Explanation, ...]
    refinement_witnesses: tuple[int, ...]

def _indices(mask):
    return tuple((i for i in range(mask.bit_length()) if mask & 1 << i))

def extract(reads: Sequence[Sequence], decisions: Sequence, anchor: int) -> Extraction:
    """Equal values denote equal reads. Row positions identify the original inputs.

    Costs depend on intermediate frontiers. The refinement count is bounded by
    the number of distinct inclusion-minimal adverse supports on this roster.
    """
    if len(reads) != len(decisions) or not 0 <= anchor < len(reads):
        raise ValueError('Supply one decision per admitted row and an admitted anchor')
    base = reads[anchor]
    adverse = []
    for idx, (row, outcome) in enumerate(zip(reads, decisions, strict=True)):
        if len(row) != len(base):
            raise ValueError('All rows must name the same ordered read coordinates')
        if outcome != decisions[anchor]:
            mask = sum((1 << j for j, (u, v) in enumerate(zip(base, row, strict=True)) if u != v))
            adverse.append((mask, idx))
    adverse.sort(key=lambda pair: (pair[0].bit_count(), pair[1]))
    frontier = [0]
    witnesses = []
    while True:
        missing = next((pair for pair in adverse if any((not mask & pair[0] for mask in frontier))), None)
        if missing is None:
            break
        edge, index = missing
        witnesses.append(index)
        extended = set()
        for mask in frontier:
            if mask & edge:
                extended.add(mask)
            else:
                extended.update((mask | 1 << i for i in _indices(edge)))
        frontier = []
        for mask in sorted(extended, key=lambda m: (m.bit_count(), m)):
            if all((prior & mask != prior for prior in frontier)):
                frontier.append(mask)
    results = []
    for mask in frontier:
        indices = _indices(mask)
        deletion = tuple((next((row for edge, row in adverse if edge & mask == 1 << i)) for i in indices))
        results.append(Explanation(indices, deletion))
    return Extraction(tuple(results), tuple(witnesses))
