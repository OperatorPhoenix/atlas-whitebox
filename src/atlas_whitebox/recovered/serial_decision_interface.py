"""Exact message-alphabet tradeoffs for a serial read of three input blocks."""
from itertools import combinations

def _conflicts(rows):
    """One vertex per attained message input, one conflict per shared suffix."""
    by_vertex, by_suffix = ({}, {})
    for vertex, suffix, label in rows:
        by_vertex.setdefault(vertex, set())
        bench = by_suffix.setdefault(suffix, {})
        if vertex in bench and bench[vertex] != label:
            return None
        bench[vertex] = label
    for bench in by_suffix.values():
        for (v, label), (u, other) in combinations(bench.items(), 2):
            if label != other:
                by_vertex[v].add(u)
                by_vertex[u].add(v)
    return by_vertex

def _colorings(graph, budget):
    """Enumerate proper partitions once each, up to relabeling the messages."""
    vertices = sorted(graph, key=lambda v: -len(graph[v]))
    partial = {}

    def extend(index, used):
        if index == len(vertices):
            yield partial.copy()
            return
        v = vertices[index]
        forbidden = {partial[u] for u in graph[v] if u in partial}
        for color in range(min(used + 1, budget)):
            if color not in forbidden:
                partial[v] = color
                yield from extend(index + 1, max(used, color + 1))
                del partial[v]
    yield from extend(0, 0)

def _minimum(graph):
    for budget in range(int(bool(graph)), len(graph) + 1):
        answer = next(_colorings(graph, budget), None)
        if answer is not None:
            return (budget, answer)
    raise ArithmeticError('no coloring found within vertex count')

def serial_frontier(rows):
    """Return every Pareto-minimal exact width pair on the attained alphabets.

    Rows are (first block, middle block, final block, output), all hashable.
    Each returned tuple also contains a replayed encoder, transition and decoder.
    The finite search is exhaustive and can be exponential in the number of
    distinct first or middle input values.
    """
    rows = tuple(dict.fromkeys((tuple(row) for row in rows)))
    first = _conflicts(((x, (y, z), o) for x, y, z, o in rows))
    second = _conflicts((((x, y), z, o) for x, y, z, o in rows))
    if first is None or second is None:
        raise ValueError('one admitted input has distinct required outputs')
    single = (_minimum(first)[0], _minimum(second)[0])
    records = []
    previous = len(second) + 1
    for k in range(single[0], len(first) + 1):
        best = None
        for enc in _colorings(first, k):
            graph = _conflicts((((enc[x], y), z, o) for x, y, z, o in rows))
            if graph is None:
                raise ArithmeticError('a proper first coloring merged conflicting continuations')
            if best is None:
                m, transition = _minimum(graph)
            else:
                candidate = next(_colorings(graph, best[0] - 1), None)
                if candidate is None:
                    continue
                m, transition = _minimum(graph)
            decoder = {(transition[enc[x], y], z): o for x, y, z, o in rows}
            if any((decoder[transition[enc[x], y], z] != o for x, y, z, o in rows)):
                raise ArithmeticError('reported serial decoder failed replay')
            best = (m, enc, transition, decoder)
            if m == single[1]:
                break
        if best is None:
            raise ArithmeticError('the minimum first-cut coloring disappeared')
        if best[0] < previous:
            previous = best[0]
            records.append((k, *best))
        if previous == single[1]:
            break
    return (single, records)
