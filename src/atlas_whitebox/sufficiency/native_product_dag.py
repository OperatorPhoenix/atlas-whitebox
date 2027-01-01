"""Four native executions and a single reverse pass over a finite scalar computation graph."""
from dataclasses import dataclass
from fractions import Fraction
from math import fsum, isfinite
from .oversight_gate_sources import measure_site, mixed, rational
Scalar = float | Fraction

@dataclass(frozen=True)
class _Register:
    label: str
    values: tuple
    parents: tuple
    generated: tuple
    is_input: bool = False

@dataclass(frozen=True)
class Source:
    register: int
    label: str
    term: str
    contribution: Scalar

@dataclass(frozen=True)
class Account:
    scores: tuple
    interaction: Scalar
    inlet: Scalar
    sources: tuple
    residual: Scalar

class CrossedProgram:
    """Build a native scalar program while evaluating four matched inputs.

    Exact mode admits integers and Fractions. Floating mode is an explicitly
    numerical calibration and reports residual against its own four outputs.
    """

    def __init__(self, *, floating=False):
        self.floating = floating
        self._nodes = []

    def _number(self, x):
        if not self.floating:
            return rational(x)
        x = float(x)
        if not isfinite(x):
            raise ValueError('the graph requires finite observed scalars')
        return x

    def _sum(self, xs):
        return fsum(xs) if self.floating else sum(xs, Fraction())

    def _node(self, idx):
        if type(idx) is not int or not 0 <= idx < len(self._nodes):
            raise ValueError('parent must be an existing register')
        return self._nodes[idx]

    def _append(self, label, values, parents=(), generated=(), is_input=False):
        vals = tuple((self._number(x) for x in values))
        if len(vals) != 4:
            raise ValueError('a register must have four observed values')
        self._nodes.append(_Register(label, vals, parents, generated, is_input))
        return len(self._nodes) - 1

    def input(self, label, quartet):
        return self._append(label, quartet, is_input=True)

    def affine(self, label, parents, weights, bias=0):
        edges = tuple(((i, self._number(w)) for i, w in zip(parents, weights, strict=True)))
        bias = self._number(bias)
        vals = tuple((self._node(i).values for i, _ in edges))
        return self._append(label, (bias + self._sum((v[c] * w for v, (_, w) in zip(vals, edges))) for c in range(4)), edges)

    def unary(self, label, parent, function):
        z = self._node(parent).values
        y = tuple((self._number(function(t)) for t in z))
        before = map(Fraction, z)
        after = map(Fraction, y)
        site = measure_site(0, 0, before, after, 1)
        return self._append(label, y, ((parent, self._number(site.transport)),), (('activation', self._number(site.contribution)),))

    def product(self, label, left, right):
        x = self._node(left).values
        y = self._node(right).values

        def moments(v):
            a, b, c, d = v
            return (self._sum(v) / 4, (d + c - (b + a)) / 2, (d - c + (b - a)) / 2)
        mx, cx, tx = moments(x)
        my, cy, ty = moments(y)
        return self._append(label, (a * b for a, b in zip(x, y)), ((left, my), (right, mx)), (('left_context', cx * ty), ('right_context', cy * tx)))

    def values(self, register):
        return self._node(register).values

    def audit(self, output):
        scores = self.values(output)
        gain = [self._number(0)] * (output + 1)
        gain[output] = self._number(1)
        sources = []
        carried = []
        for i in reversed(range(output + 1)):
            node = self._nodes[i]
            g = gain[i]
            for j, multiplier in node.parents:
                gain[j] = self._number(gain[j] + g * multiplier)
            if node.is_input:
                carried.append(self._number(g * mixed(node.values)))
            for term, value in node.generated:
                sources.append(Source(i, node.label, term, self._number(g * value)))
        sources.reverse()
        inlet = self._sum(carried)
        interaction = mixed(scores)
        residual = interaction - self._sum([inlet, *(s.contribution for s in sources)])
        return Account(scores, interaction, inlet, tuple(sources), residual)
