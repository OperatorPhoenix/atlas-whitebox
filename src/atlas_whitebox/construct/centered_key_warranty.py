"""Same native key suffix warranty using already admitted centered ranges.

This is the key_edit_warranty suffix composition with one extra typed premise
at each normalization. Its frozen historical implementation stays intact.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from fractions import Fraction as Q
from . import key_edit_warranty as W
R = _wb_import_optional('atlas_whitebox.construct.native_roundoff', extra='optional')
E = _wb_import_optional('atlas_whitebox.construct.rational_enclosure', extra='optional')

def reference_centers(reference):
    alpha = E.Interval(*map(Q, reference['alpha']))
    first = [alpha * (Q(r) + E.Interval(*map(Q, eta))) for r, eta in zip(reference['reference'], reference['perpendicular_coordinates'])]
    return dict(first_centers=[max(abs(x.lower), abs(x.upper)) for x in first], final_centers=[max((abs(Q(x)) for x in row)) for row in reference['final_centered_coordinates']])

def center_limits(centers, reference_error, radius):
    if Q(reference_error) < 0 or Q(radius) < 0 or any((Q(x) < 0 for x in centers)):
        raise ValueError('negative centered-range premise')
    return [W.up(Q(x) + 2 * Q(reference_error) + 2 * Q(radius)) for x in centers]

def suffix(consumer, base, radius):
    p = consumer.p
    d = consumer.d
    root = consumer.root
    radius = Q(radius)
    if len(base['first_centers']) != d or len(base['final_centers']) != d:
        raise ValueError('complete source centered-coordinate ranges required')
    s1lo = Q(base['sigma1'][0]) - Q(base['prefix_reference_error']) - radius / root
    s1hi = Q(base['sigma1'][1]) + Q(base['prefix_reference_error']) + radius / root
    if s1lo <= 0:
        return dict(status='unresolved_first_norm_segment', radius=radius, lower=s1lo)
    m1 = Q(base['prefix_native_sup']) + radius
    first = center_limits(base['first_centers'], base['prefix_reference_error'], radius)
    _, e1, r1 = R.normalize([m1] * d, [Q(0)] * d, E.Interval(s1lo, s1hi), p['evidence_gain'], p['evidence_shift'], p['epsilon'], centered_magnitudes=first)
    g1 = max((abs(Q(x)) for x in p['evidence_gain']))
    norm1 = W.up(g1 * radius / s1lo + 2 * root * max(e1))
    normalized1 = max((root * abs(Q(g)) + abs(Q(b)) for g, b in zip(p['evidence_gain'], p['evidence_shift']))) + max(e1)
    pre = W.up(consumer.tests.operator * norm1 + 2 * W.root_hi(consumer.tests.outputs) * consumer.tests.roundoff(normalized1))
    argument = Q(base['native_argument_sup']) + pre
    gelu_error = R.gelu(argument, 0, p['gelu_c'], p['gelu_a']).error
    activation = W.up(Q(7, 4) * pre + 2 * W.root_hi(consumer.tests.outputs) * gelu_error)
    activation_sup = W.up(argument + gelu_error)
    votes = W.up(consumer.votes.operator * activation + 2 * root * consumer.votes.roundoff(activation_sup))
    vote_sup = consumer.votes.magnitude(activation_sup) + consumer.votes.roundoff(activation_sup)
    final_sup = W.up(m1 + vote_sup + R.rounding(m1 + vote_sup))
    addition = W.up(2 * root * R.rounding(final_sup))
    final_radius = W.up(radius + votes + addition)
    s2lo = Q(base['sigma2'][0]) - Q(base['final_reference_error']) - final_radius / root
    s2hi = Q(base['sigma2'][1]) + Q(base['final_reference_error']) + final_radius / root
    if s2lo <= 0:
        return dict(status='unresolved_final_norm_segment', radius=final_radius, lower=s2lo)
    final = center_limits(base['final_centers'], base['final_reference_error'], final_radius)
    _, e2, r2 = R.normalize([final_sup] * d, [Q(0)] * d, E.Interval(s2lo, s2hi), p['final_gain'], p['final_shift'], p['epsilon'], centered_magnitudes=final)
    g2 = max((abs(Q(x)) for x in p['final_gain']))
    norm2 = W.up(g2 * final_radius / s2lo + 2 * root * max(e2))
    normalized2 = max((root * abs(Q(g)) + abs(Q(b)) for g, b in zip(p['final_gain'], p['final_shift']))) + max(e2)
    output = W.up(consumer.outputs.operator * norm2 + 2 * consumer.outputs.roundoff(normalized2))
    return dict(status='bounded_native_difference', score_coordinate_bound=output, complete_margin_bound=W.up(2 * output), prefix_radius=radius, first_norm_radius=norm1, preactivation_radius=pre, activation_radius=activation, vote_radius=votes, final_residual_radius=final_radius, final_norm_radius=norm2, first_scale_lower=s1lo, final_scale_lower=s2lo, native_first_norm_error=max(e1), native_gelu_error=gelu_error, native_final_norm_error=max(e2), first_normalization_account=r1, final_normalization_account=r2, first_center_bounds=first, final_center_bounds=final, relaxation_or_attainment_claim=False)
