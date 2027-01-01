"""Exact four-forward source decomposition for rational affine/elementwise networks."""
from dataclasses import dataclass
from fractions import Fraction

def rational(x):
    if type(x) is not int and (not isinstance(x, Fraction)):
        raise TypeError('supply exact rational numbers')
    return Fraction(x)

def dot(row, x):
    return sum((a * b for a, b in zip(row, x, strict=True)), Fraction())

def mixed(values):
    base0, task0, base1, task1 = values
    return task1 - base1 - (task0 - base0)

@dataclass(frozen=True)
class Layer:
    weights: tuple
    biases: tuple
    activations: tuple

    def __post_init__(self):
        rows = tuple((tuple((rational(w) for w in row)) for row in self.weights))
        biases = tuple(map(rational, self.biases))
        ops = tuple(self.activations)
        if len(rows) != len(biases) or len(ops) != len(rows):
            raise ValueError('each output needs one row, bias and scalar activation')
        if any((len(row) != len(rows[0]) for row in rows)) or not all(map(callable, ops)):
            raise ValueError('rows must have equal width and activations must be callable')
        object.__setattr__(self, 'weights', rows)
        object.__setattr__(self, 'biases', biases)
        object.__setattr__(self, 'activations', ops)

    def forward(self, x):
        z = tuple((dot(row, x) + bias for row, bias in zip(self.weights, self.biases)))
        y = tuple((rational(f(v)) for f, v in zip(self.activations, z)))
        return (z, y)

@dataclass(frozen=True)
class Site:
    layer: int
    index: int
    drive0: Fraction
    drive1: Fraction
    slope0: Fraction
    slope1: Fraction
    downstream: Fraction

    @property
    def contribution(self):
        return self.downstream * (self.slope1 - self.slope0) * (self.drive0 + self.drive1) / 2

    @property
    def transport(self):
        return self.downstream * (self.slope0 + self.slope1) / 2

def measure_site(layer, index, before, after, read):
    """Measure both task secants, coherently completing zero-length intervals."""
    b0, t0, b1, t1 = map(rational, before)
    y0, u0, y1, u1 = map(rational, after)
    d0, d1 = (t0 - b0, t1 - b1)
    c0, c1 = (u0 - y0, u1 - y1)
    values = {}
    for z, y in zip((b0, t0, b1, t1), (y0, u0, y1, u1)):
        if z in values and values[z] != y:
            raise ValueError('a deterministic scalar gate must agree at equal preactivations')
        values[z] = y
    s0 = c0 / d0 if d0 else c1 / d1 if d1 else Fraction()
    s1 = c1 / d1 if d1 else s0
    return Site(layer, index, d0, d1, s0, s1, rational(read))

def audit(layers, quartet, read):
    """Return four output scores, the transported inlet contrast and signed site records.

    Supply the baseline and changed task in context 0, then the same pair in
    context 1. The read may be the difference of any two stored decoder rows.
    """
    inputs = tuple((tuple(map(rational, x)) for x in quartet))
    if len(inputs) != 4 or any((len(x) != len(inputs[0]) for x in inputs)):
        raise ValueError('supply four input vectors of the same width')
    corners = inputs
    records = []
    for layer in layers:
        pairs = tuple((layer.forward(x) for x in corners))
        pre = tuple((z for z, _ in pairs))
        corners = tuple((y for _, y in pairs))
        records.append((layer, pre, corners))
    gain = tuple(map(rational, read))
    scores = tuple((dot(gain, x) for x in corners))
    sites_by_layer = []
    for depth in reversed(range(len(records))):
        layer, pre, post = records[depth]
        sites = tuple((measure_site(depth, j, (z[j] for z in pre), (y[j] for y in post), g) for j, g in enumerate(gain)))
        sites_by_layer.append(sites)
        prior_width = len(records[depth - 1][2][0]) if depth else len(inputs[0])
        gain = tuple((sum((s.transport * layer.weights[s.index][i] for s in sites), Fraction()) for i in range(prior_width)))
    inlet = mixed(tuple((dot(gain, x) for x in inputs)))
    return (scores, inlet, tuple((s for block in reversed(sites_by_layer) for s in block)))
