"""Actual signed final LayerNorm/output consumer under a retained input ball."""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from fractions import Fraction as Q
from math import isqrt
from . import key_edit_warranty as W
T = _wb_import_optional('atlas_whitebox.construct.finite_vote_transport', extra='optional')
F = _wb_import_optional('atlas_whitebox.construct.categorical_field', extra='optional')

class Prepared:

    def __init__(self, p):
        self.outputs = T.exact(p['outputs'])
        self.gain = T.exact(p['final_gain'])
        self.shift = T.exact(p['final_shift'])
        self.width = p['width']
        self.root = isqrt(self.width)
        if self.width not in (16, 256) or self.outputs.ndim != 2 or self.outputs.shape[1] != self.width:
            raise ValueError('complete admitted final output geometry required')
        if self.gain.shape != self.shift.shape or self.gain.shape != (self.width,):
            raise ValueError('complete normalization gain and shift required')
        self.matrix = W.Matrix(self.outputs.T.tolist(), [0] * len(self.outputs))
        self.cache = {}

    def direction(self, target, rival):
        if type(target) is not int or type(rival) is not int or target == rival or (not (0 <= target < len(self.outputs) and 0 <= rival < len(self.outputs))):
            raise ValueError('distinct in-range target and rival required')
        address = (target, rival)
        if address not in self.cache:
            d = self.outputs[target] - self.outputs[rival]
            axis = F._center(self.gain * d)
            if not sum(axis) == 0:
                raise RuntimeError('White-box invariant check failed in tools/atlas_tools/construct/signed_output_warranty.py')
            norm_squared = sum((x * x for x in axis))
            self.cache[address] = dict(direction_l1=sum(map(abs, d)), centered_axis_norm_squared=norm_squared, centered_axis_norm=W.root_hi(norm_squared), coordinates=len(d))
        return self.cache[address]

    def bound(self, suffix, target, rival):
        if suffix['status'] != 'bounded_native_difference':
            raise ValueError('complete positive norm segment required')
        radius = Q(suffix['final_residual_radius'])
        scale = Q(suffix['final_scale_lower'])
        error = Q(suffix['native_final_norm_error'])
        if radius < 0 or scale <= 0 or error < 0:
            raise ValueError('invalid native suffix premises')
        d = self.direction(target, rival)
        semantic = W.up(d['centered_axis_norm'] * radius / scale)
        normalization = W.up(2 * d['direction_l1'] * error)
        normalized_sup = max((self.root * abs(g) + abs(b) for g, b in zip(self.gain, self.shift))) + error
        outputs = W.up(4 * self.matrix.roundoff(normalized_sup))
        return dict(**d, real_final_consumer=semantic, native_normalization=normalization, native_output_dots=outputs, bound=W.up(semantic + normalization + outputs), zero_relaxation_or_attainment_claim=False)
