"""Order one visit's native candidates by evidence above a fixed reference distribution."""
from fractions import Fraction
from numbers import Integral
import numpy as np

def opposed_bias_interval(scores_on_a, scores_on_b):
    """Open interval of shared biases a minus b that strictly ranks a on A and b on B.

    Each pair supplies the score of a followed by the score of b. Endpoints are
    computed exactly from rational or finite binary score words. An empty or
    reversed interval rules out every fixed vocabulary bias for these two demands.
    """

    def exact(value):
        if isinstance(value, Fraction):
            return value
        if isinstance(value, Integral) and (not isinstance(value, (bool, np.bool_))):
            return Fraction(int(value))
        if isinstance(value, (float, np.floating)) and np.asarray(value).itemsize <= 8 and np.isfinite(value):
            return Fraction.from_float(float(value))
        raise ValueError('Expected an exact rational or a finite binary score of at most 64 bits')
    a_on_a, b_on_a = map(exact, scores_on_a)
    a_on_b, b_on_b = map(exact, scores_on_b)
    return (b_on_a - a_on_a, b_on_b - a_on_b)

def rank_calibrated(ids, native, reference, labels, *, anchored=False, count=10):
    ids = np.asarray(ids, dtype=np.int64)
    native = np.asarray(native, np.float64)
    reference = np.asarray(reference, np.float64)
    if native.shape != ids.shape or reference.shape != ids.shape or (not np.isfinite(native - reference).all()):
        raise ValueError('Expected finite original and reference logits on identical support')
    corrected = list(ids[np.argsort(-(native - reference), kind='stable')])
    used, result = (set(), [])
    for j in range(count):
        order = ids if anchored and j % 2 == 0 else corrected
        best = next((int(i) for i in order if labels[i] >= 0 and labels[i] not in used), None)
        if best is None:
            raise ValueError('Not enough distinct native classes')
        used.add(labels[best])
        result.append(best)
    return result

def check():
    ids = np.arange(5)
    y = np.array([9.0, 8.0, 7.0, 6.0, 5.0])
    b = np.array([8.0, 7.0, 1.0, 2.0, 7.0])
    c = np.array([-1, 0, 1, 1, 2])
    if rank_calibrated(ids, y, b, c, count=3) != [2, 1, 4]:
        raise AssertionError('Fixed-background order or strict class contraction failed')
    if rank_calibrated(ids, y, b, c, anchored=True, count=3) != [1, 2, 4]:
        raise AssertionError('Native anchors changed')
    if rank_calibrated(ids, y, y, c, count=3) != [1, 2, 4] or rank_calibrated(ids, y + 10, b - 8, c, count=3) != [2, 1, 4]:
        raise AssertionError('Null-source stable ties or log-normalizer cancellation failed')
    for first, second, wanted in (((4, 2), (1, 3), (-2, 2)), ((2, 1), (5, 4), (-1, -1)), ((1, 4), (3, 2), (3, -1)), ((2 ** 55, 1.0), (2 ** 55, 2.0), (1 - 2 ** 55, 2 - 2 ** 55))):
        lo, hi = opposed_bias_interval(first, second)
        if not (lo, hi) == wanted:
            raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/fixed_reference_read.py')
        for bias in (lo - 1, lo, (lo + hi) / 2, hi, hi + 1):
            if not (lo < bias < hi) == (Fraction(first[0]) + bias > first[1] and Fraction(second[0]) + bias < second[1]):
                raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/fixed_reference_read.py')
        shifted = [tuple((Fraction(v) + s for v, s in zip(row, (Fraction(2, 3), Fraction(-3, 5)), strict=True))) for row in (first, second)]
        shifted_lo, shifted_hi = opposed_bias_interval(*shifted)
        if not shifted_hi - shifted_lo == hi - lo:
            raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/fixed_reference_read.py')
    for bad in (True, np.inf, np.nan, '3'):
        try:
            opposed_bias_interval((bad, 1), (2, 3))
        except ValueError:
            continue
        raise AssertionError('Invalid score accepted for an exact bias interval')
    return True
