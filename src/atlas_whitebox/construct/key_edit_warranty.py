"""Sufficient native perturbation warranty composed with an admitted consumer.

All bounds are outward rational bounds under the inherited primitive contract.
This retains norm/operator slack; it claims neither attained extrema nor
zero relaxation gap. Supplied reference/domain certificates remain premises.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from fractions import Fraction as Q
from math import isqrt
R = _wb_import_optional('atlas_whitebox.construct.native_roundoff', extra='optional')
E = _wb_import_optional('atlas_whitebox.construct.rational_enclosure', extra='optional')

def exact(x):
    return x if isinstance(x, Q) else Q(x)

def root_hi(x):
    return E.sqrt_point(exact(x)).upper

def up(x):
    return R.up(x)

class Matrix:

    def __init__(self, weights, bias):
        rows = [tuple(map(exact, row)) for row in weights]
        self.inputs = len(rows)
        self.outputs = len(bias)
        if not rows or not bias or any((len(row) != self.outputs for row in rows)):
            raise ValueError('matching nonempty matrix and bias required')
        self.column = max((sum((abs(row[j]) for row in rows)) for j in range(self.outputs)))
        self.row = max((sum(map(abs, row)) for row in rows))
        self.bias = max(map(lambda x: abs(exact(x)), bias))
        self.operator = root_hi(self.column * self.row)

    def magnitude(self, input_sup):
        return up(self.column * exact(input_sup) + self.bias)

    def roundoff(self, input_sup):
        n = 2 * self.inputs + 2
        return up(R.gamma(n) * self.magnitude(input_sup) + n * R.ETA / (1 - n * R.U))

def softmax_roundoff(score_sup, length):
    """Stored score row -> source native probabilities, including underflow."""
    score_sup = exact(score_sup)
    if not 1 <= length <= 303 or not 0 <= score_sup <= 10 ** 6:
        raise ValueError('outside the inherited finite masked-softmax contract')
    sub = R.rounding(2 * score_sup)
    rel = up(E.exp_point(sub).upper * (1 + 4 * R.U) - 1 + length * R.ETA)
    if rel >= 1:
        raise ValueError('exponential normalization bound loses its denominator')
    summation = R.gamma(length - 1)
    probability = up((1 + R.U) ** 2 / (1 - summation) - 1 + 4 * length * R.ETA)
    return up(2 * rel / (1 - rel) + probability)

def normalized_native_magnitude(p):
    """Uniform first-normalization magnitude from source input ranges."""
    d = p['width']
    root = isqrt(d)
    if d not in (16, 256) or root * root != d:
        raise ValueError('unsupported norm width')
    token = max((abs(exact(x)) for row in p['token_embeddings'] for x in row))
    position = max((abs(exact(x)) for row in p['position_embeddings'] for x in row))
    m = up(token + position + R.rounding(token + position))
    sig = E.Interval(E.sqrt_point(exact(p['epsilon'])).lower, root_hi(4 * m * m + exact(p['epsilon'])))
    a, e, _ = R.normalize([m] * d, [Q(0)] * d, sig, p['gain'], p['shift'], p['epsilon'])
    return max((up(x + y) for x, y in zip(a, e)))

def score_displacement(p, old_key, new_key, key_bias, query_rows, key_factor, query_factor, formation_max):
    """Protect held native queries across every admitted normalized key row."""
    d = p['width']
    scale = Q(1, isqrt(d))
    zsup = normalized_native_magnitude(p)
    queries = [tuple(map(exact, row)) for row in query_rows]
    a, b = (tuple(map(exact, key_factor)), tuple(map(exact, query_factor)))
    ql1 = max((sum(map(abs, row)) for row in queries))
    firing = max((abs(sum((x * y for x, y in zip(row, b)))) for row in queries))
    old, new = (Matrix(old_key, key_bias), Matrix(new_key, key_bias))
    rank = up(zsup * sum(map(abs, a)) * firing * scale)
    formation = up(d * zsup * ql1 * exact(formation_max) * scale)
    projection = up(ql1 * (old.roundoff(zsup) + new.roundoff(zsup)) * scale)
    old_mag = old.magnitude(zsup) + old.roundoff(zsup)
    new_mag = new.magnitude(zsup) + new.roundoff(zsup)
    dot = up(R.gamma(2 * d + 2) * ql1 * (old_mag + new_mag) * scale + (4 * d + 8) * R.ETA)
    score_sup = up(ql1 * max(old_mag, new_mag) * scale + dot)
    return dict(bound=up(rank + formation + projection + dot), score_sup=score_sup, rank_one_response=rank, stored_formation=formation, native_key_projection=projection, native_score_dot=dot, normalized_key_sup=zsup, protected_query_firing=firing)

class Consumer:

    def __init__(self, p):
        self.p = p
        self.d = p['width']
        self.root = Q(isqrt(self.d))
        self.projection = Matrix(p['retrieval_projection'], p['retrieval_bias'])
        self.tests = Matrix(p['tests'], p['test_bias'])
        self.votes = Matrix(p['votes'], p['vote_bias'])
        self.outputs = Matrix(list(map(list, zip(*p['outputs']))), [0] * len(p['outputs']))

    def prefix_radius(self, score, value_sup, length, base_sup):
        sm = softmax_roundoff(score['score_sup'], length)
        probability = up(E.exp_point(2 * score['bound']).upper - 1 + 2 * sm)
        mass = up(1 + sm)
        dot = up(R.gamma(2 * length) * exact(value_sup) * mass + 2 * length * R.ETA / (1 - 2 * length * R.U))
        blend = up(exact(value_sup) * probability + 2 * dot)
        blend_sup = up(exact(value_sup) * mass + dot)
        head = up(self.projection.operator * self.root * blend + 2 * self.root * self.projection.roundoff(blend_sup))
        addition = up(2 * self.root * R.rounding(exact(base_sup) / (1 - R.U) + head))
        return (up(head + addition), dict(softmax_native_l1=sm, total_probability_l1=probability, blend_coordinate_change=blend, head_euclidean_change=head, residual_addition=addition))

    def suffix(self, base, radius):
        """Native-to-native suffix difference on a certified segment."""
        p = self.p
        d = self.d
        root = self.root
        radius = exact(radius)
        s1lo = exact(base['sigma1'][0]) - exact(base['prefix_reference_error']) - radius / root
        s1hi = exact(base['sigma1'][1]) + exact(base['prefix_reference_error']) + radius / root
        if s1lo <= 0:
            return dict(status='unresolved_first_norm_segment', radius=radius, lower=s1lo)
        m1 = exact(base['prefix_native_sup']) + radius
        _, e1, r1 = R.normalize([m1] * d, [Q(0)] * d, E.Interval(s1lo, s1hi), p['evidence_gain'], p['evidence_shift'], p['epsilon'])
        g1 = max((abs(exact(x)) for x in p['evidence_gain']))
        norm1 = up(g1 * radius / s1lo + 2 * root * max(e1))
        normalized1 = max((root * abs(exact(g)) + abs(exact(b)) for g, b in zip(p['evidence_gain'], p['evidence_shift']))) + max(e1)
        pre = up(self.tests.operator * norm1 + 2 * root_hi(self.tests.outputs) * self.tests.roundoff(normalized1))
        argument = exact(base['native_argument_sup']) + pre
        gelu_error = R.gelu(argument, 0, p['gelu_c'], p['gelu_a']).error
        activation = up(Q(7, 4) * pre + 2 * root_hi(self.tests.outputs) * gelu_error)
        activation_sup = up(argument + gelu_error)
        votes = up(self.votes.operator * activation + 2 * root * self.votes.roundoff(activation_sup))
        vote_sup = self.votes.magnitude(activation_sup) + self.votes.roundoff(activation_sup)
        final_sup = up(m1 + vote_sup + R.rounding(m1 + vote_sup))
        addition = up(2 * root * R.rounding(final_sup))
        final_radius = up(radius + votes + addition)
        s2lo = exact(base['sigma2'][0]) - exact(base['final_reference_error']) - final_radius / root
        s2hi = exact(base['sigma2'][1]) + exact(base['final_reference_error']) + final_radius / root
        if s2lo <= 0:
            return dict(status='unresolved_final_norm_segment', radius=final_radius, lower=s2lo)
        _, e2, r2 = R.normalize([final_sup] * d, [Q(0)] * d, E.Interval(s2lo, s2hi), p['final_gain'], p['final_shift'], p['epsilon'])
        g2 = max((abs(exact(x)) for x in p['final_gain']))
        norm2 = up(g2 * final_radius / s2lo + 2 * root * max(e2))
        normalized2 = max((root * abs(exact(g)) + abs(exact(b)) for g, b in zip(p['final_gain'], p['final_shift']))) + max(e2)
        output = up(self.outputs.operator * norm2 + 2 * self.outputs.roundoff(normalized2))
        return dict(status='bounded_native_difference', score_coordinate_bound=output, complete_margin_bound=up(2 * output), prefix_radius=radius, first_norm_radius=norm1, preactivation_radius=pre, activation_radius=activation, vote_radius=votes, final_residual_radius=final_radius, final_norm_radius=norm2, first_scale_lower=s1lo, final_scale_lower=s2lo, native_first_norm_error=max(e1), native_gelu_error=gelu_error, native_final_norm_error=max(e2), first_normalization_account=r1, final_normalization_account=r2, relaxation_or_attainment_claim=False)
