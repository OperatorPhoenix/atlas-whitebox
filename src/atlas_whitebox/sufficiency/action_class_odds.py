"""Declared one-step action classes, rigorous log-odds boxes, and a native treatment account."""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from fractions import Fraction as F
from functools import lru_cache
from math import exp, fsum, isfinite, log
Interval = _wb_from_optional_one('atlas_whitebox.construct.rational_enclosure', 'Interval', extra='optional')
exp_point = _wb_from_optional_one('atlas_whitebox.construct.rational_enclosure', 'exp_point', extra='optional')

def _exact(x):
    if type(x) not in (F, int):
        raise TypeError('supply exact rational logit bounds')
    return F(x)

def _classes(size, a, b):
    a, b = (tuple(a), tuple(b))
    if not a or not b or len(set(a)) != len(a) or (len(set(b)) != len(b)) or set(a) & set(b):
        raise ValueError('two nonempty disjoint token rosters with unique entries are required')
    if any((type(i) is not int or not 0 <= i < size for i in a + b)):
        raise ValueError('token indices must refer to the supplied full vocabulary')
    return (a, b)

@lru_cache(maxsize=512)
def _log_unit(x):
    """Log(x) on [1,2], via the atanh series and an explicit geometric tail."""
    if not 1 <= x <= 2:
        raise ValueError('log series requires the unit octave')
    t = (x - 1) / (x + 1)
    ti = Interval.outward(t, t)
    t2 = ti.square()
    power = ti
    partial = Interval.point(0)
    for j in range(44):
        partial = partial + power * F(2, 2 * j + 1)
        power = power * t2
    tail = 2 * power.upper / (89 * (1 - t2.upper))
    return Interval.outward(partial.lower, partial.upper + tail)

def _log_ge_one(x):
    x = _exact(x)
    if x < 1:
        raise ValueError('the pivoted class sum must include a unit term')
    k = max(0, x.numerator.bit_length() - x.denominator.bit_length())
    if x < 1 << k:
        k -= 1
    return _log_unit(x / (1 << k)) + k * _log_unit(F(2))

def log_positive(x):
    """Enclose the natural log of a positive exact rational, with outward rounding."""
    x = _exact(x)
    if x <= 0:
        raise ValueError('the natural logarithm requires a positive argument')
    return _log_ge_one(x) if x >= 1 else -_log_ge_one(1 / x)

def _log_partition(values):
    pivot = max(values)
    total = Interval.point(0)
    for z in values:
        difference = z - pivot
        weight = exp_point(difference) if difference >= -128 else Interval(F(0), exp_point(F(-128)).upper)
        total = total + weight
    lo, hi = (_log_ge_one(total.lower), _log_ge_one(total.upper))
    return Interval(pivot + lo.lower, pivot + hi.upper)

def class_odds_box(lower, upper, a, b):
    """Enclose the exact attainable log-odds range for independent logit coordinate bounds."""
    lower, upper = (tuple(map(_exact, lower)), tuple(map(_exact, upper)))
    if len(lower) != len(upper) or any((lo > hi for lo, hi in zip(lower, upper, strict=True))):
        raise ValueError('each full-vocabulary lower logit must be at most its upper logit')
    a, b = _classes(len(lower), a, b)

    def endpoint(values, roster):
        return _log_partition(tuple((values[i] for i in roster)))
    al, ah = (endpoint(lower, a), endpoint(upper, a))
    bl, bh = (endpoint(lower, b), endpoint(upper, b))
    return Interval(al.lower - bh.upper, ah.upper - bl.lower)

def _class_treatment(before, after, indices):
    z = [float(before[i]) for i in indices]
    w = [float(after[i]) for i in indices]
    if not all(map(isfinite, z + w)):
        raise ValueError('token scores must be finite')

    def log_partition(row):
        m = max(row)
        return m + log(fsum((exp(v - m) for v in row)))
    lz, lw = (log_partition(z), log_partition(w))
    p = [exp(v - lz) for v in z]
    shift = fsum((pi * (y - x) for pi, x, y in zip(p, z, w, strict=True)))
    conditional_kl = fsum((pi * (x - lz - (y - lw)) for pi, x, y in zip(p, z, w, strict=True)))
    return (lw - lz, shift, conditional_kl)

def paired_class_account(before, after, a, b):
    """Use all native logits in each class. Input and output are binary64 numerical reads."""
    if len(before) != len(after):
        raise ValueError('both forwards must supply the same vocabulary')
    a, b = _classes(len(before), a, b)
    aa, bb = (_class_treatment(before, after, a), _class_treatment(before, after, b))
    actual, mean, kl = (x - y for x, y in zip(aa, bb, strict=True))
    return dict(log_odds_change=actual, conditional_mean_difference=mean, conditional_kl_difference=kl, conditional_kl_a=aa[2], conditional_kl_b=bb[2], residual=actual - mean - kl)
