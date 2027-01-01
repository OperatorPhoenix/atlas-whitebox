"""Synthesize an exact minimum-depth binary read program on admitted original rows."""
from functools import cache

def compile_reads(reads, decisions):
    """Return (worst reads, leaves, expression), or None for conflicting full rows.

    Expressions use the binary branches and constants of construct.state_procedure.
    Ties at minimum depth use fewest leaves, then the earliest root coordinate.
    """
    if not reads or len(reads) != len(decisions):
        raise ValueError('Supply one decision per admitted row and at least one row')
    width = len(reads[0])
    if any((len(row) != width or any((bit not in (False, True) for bit in row)) for row in reads)):
        raise ValueError('Every row must have the same ordered binary coordinates')

    @cache
    def plan(rows, budget):
        label = decisions[rows[0]]
        if all((decisions[i] == label for i in rows)):
            return (1, ('constant', label))
        if budget == 0:
            return None
        best = None
        for coordinate in range(width):
            yes = tuple((i for i in rows if reads[i][coordinate]))
            no = tuple((i for i in rows if not reads[i][coordinate]))
            if not yes or not no:
                continue
            left = plan(yes, budget - 1)
            if left is None:
                continue
            right = plan(no, budget - 1)
            if right is None:
                continue
            leaves = left[0] + right[0]
            if best is None or leaves < best[0]:
                best = (leaves, ('if_equal', coordinate, True, left[1], right[1]))
        return best
    roster = tuple(range(len(reads)))
    for depth in range(width + 1):
        compiled = plan(roster, depth)
        if compiled is not None:
            return (depth, compiled[0], compiled[1])
    return None
