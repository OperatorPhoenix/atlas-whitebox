"""Recover independent groups of input switches for one stored scalar read."""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from itertools import combinations
from fractions import Fraction
from math import isfinite
native = _wb_import_optional('atlas_whitebox.construct.structured_program', extra='optional')
from atlas_whitebox.recovered.deciding import _mobius_inplace, _zeta_inplace

def _bits(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit

def _add(left, right):
    result = left.copy()
    for mask, value in right.items():
        result[mask] = result.get(mask, 0) + value
        if not result[mask]:
            del result[mask]
    return result

def _product(left, right):
    result = {}
    for a, x in left.items():
        for b, y in right.items():
            mask = a | b
            result[mask] = result.get(mask, 0) + x * y
    return {m: v for m, v in result.items() if v}

def _lift(poly, unary, limit):
    scope = 0
    for mask in poly:
        scope |= mask
    bits = tuple(_bits(scope))
    if len(bits) > limit:
        raise ValueError(f'nonlinear contact needs {len(bits)} local switches, limit {limit}')
    actual = [0]
    for bit in bits:
        actual += [m | bit for m in actual]
    table = [poly.get(m, 0) for m in actual]
    _zeta_inplace(table, len(bits))
    table = [unary(v) for v in table]
    _mobius_inplace(table, len(bits))
    return {m: v for m, v in zip(actual, table, strict=True) if v}

def _constant(value):
    return {0: value} if value else {}

def _word(value):
    rounded = native.f32(float(value))
    if not isfinite(rounded):
        raise ValueError('nonfinite binary32 contact in scalar read')
    return Fraction(rounded)

def _store(poly, limit):
    if not poly:
        return {}
    if len(poly) == 1:
        (mask, value), = poly.items()
        rounded = _word(value)
        return {mask: rounded} if rounded else {}
    denominator = max((v.denominator for v in poly.values()))
    bound = sum((abs(v) for v in poly.values()))
    if denominator <= 2 ** 149 and bound * denominator <= 2 ** 24:
        return poly
    return _lift(poly, _word, limit)

def _relu(poly, limit):
    low = high = poly.get(0, 0)
    for mask, value in poly.items():
        if mask:
            low += min(value, 0)
            high += max(value, 0)
    if low >= 0:
        return poly
    if high <= 0:
        return {}
    return _lift(poly, lambda v: max(0, v), limit)

def _at(poly, enabled):
    return sum((v for mask, v in poly.items() if mask & enabled == mask), Fraction(0))

def compile_port(source, port, index=0, *, local_limit=16):
    """Read an affine/ReGLU scalar on its full, explicitly admitted Boolean input domain.

    Each addition and multiplication follows the stored binary32 order. Output coordinates
    denote numerical values, so the two IEEE signed zeros coincide. An undecided large local
    contact or a nonfinite contact raises ValueError. The result is exact on accepted sources.
    """
    native.validate(source)
    width = source['source_size']
    if any((d != dict(range=[0, 1], grid=1, bit=True) for d in source['domain'])):
        raise ValueError('every original coordinate must independently admit exactly zero and one')
    if type(local_limit) is not int or local_limit < 0:
        raise ValueError('local_limit must be a nonnegative integer')
    if port not in source['ports'] or type(index) is not int or (not 0 <= index < len(source['ports'][port])):
        raise ValueError('unknown scalar output port')
    selected = source['ports'][port][index]

    def affine(op, side):
        result = _constant(_word(op[side + 'Bias']))
        for wire, coefficient in op[side + 'Terms']:
            term = _store(_product(read(wire), _constant(_word(coefficient))), local_limit)
            result = _store(_add(result, term), local_limit)
        return result
    needed = {selected}
    for i in reversed(range(len(source['operations']))):
        if width + i not in needed:
            continue
        op = source['operations'][i]
        if op['kind'] not in ('affine', 'reglu'):
            raise ValueError(f"unsupported native contact {op['kind']}")
        sides = ('left', 'gate') if op['kind'] == 'reglu' else ('left',)
        needed.update((wire for side in sides for wire, _ in op[side + 'Terms']))
    values = {i: {1 << i: Fraction(1)} for i in needed if i < width}
    read = values.__getitem__
    for i, op in enumerate(source['operations'], width):
        if i in needed:
            value = affine(op, 'left')
            if op['kind'] == 'reglu':
                gate = _relu(affine(op, 'gate'), local_limit)
                value = _store(_product(value, gate), local_limit)
            values[i] = value
    poly = read(selected)
    return _describe(poly, width)

def read_table(values):
    """Analyze a complete declared cube, in little-endian mask order, from exact scalar reads."""
    values = [Fraction(v) for v in values]
    size = len(values)
    if not size or size & size - 1:
        raise ValueError('a complete Boolean cube is required')
    width = size.bit_length() - 1
    coefficients = _mobius_inplace(values, width)
    return _describe({m: c for m, c in enumerate(coefficients) if c}, width)

def _describe(poly, width):
    """List the finest additive blocks and a smallest-context four-corner for each edge."""
    parents = list(range(width))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    edges = {}
    for mask in sorted(poly, key=lambda m: (m.bit_count(), m)):
        for a, b in combinations(_bits(mask), 2):
            i, j = (a.bit_length() - 1, b.bit_length() - 1)
            if (i, j) in edges:
                continue
            base = mask ^ a ^ b
            corners = [_at(poly, u) for u in (base, base | a, base | b, mask)]
            difference = corners[3] - corners[1] - corners[2] + corners[0]
            if difference != poly[mask] or not difference:
                raise ArithmeticError('coefficient and replayed four-corner disagree')
            edges[i, j] = {'base': base, 'reads': tuple(corners), 'difference': difference}
            parents[root(j)] = root(i)
    groups = {}
    for i in range(width):
        groups.setdefault(root(i), []).append(i)
    maximal = []
    for mask in sorted((m for m in poly if m), key=lambda m: (-m.bit_count(), m)):
        if not any((mask & larger == mask for larger in maximal)):
            maximal.append(mask)
    return {'width': width, 'coefficients': poly.copy(), 'blocks': tuple(map(tuple, groups.values())), 'maximal_supports': tuple(maximal), 'minimum_arity': max((m.bit_count() for m in maximal), default=0), 'edges': edges}

def factor_on(report, scopes):
    """Assign each term to an allowed overlapping scope, or name an uncovered coefficient."""
    scopes = tuple(sorted(set(scopes), key=lambda m: (m.bit_count(), m)))
    if any((type(m) is not int or not 0 <= m < 1 << report['width'] for m in scopes)):
        raise ValueError('scope is not a mask on the declared switches')
    factors = {mask: {} for mask in scopes}
    for term, coefficient in report['coefficients'].items():
        if term:
            owner = next((mask for mask in scopes if mask & term == term), None)
            if owner is None:
                return {'uncovered': term, 'coefficient': coefficient}
            factors[owner][term] = coefficient
    return {'constant': report['coefficients'].get(0, 0), 'factors': factors}
