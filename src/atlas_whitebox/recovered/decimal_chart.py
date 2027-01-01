"""Read digit effects and evidence for arithmetic relations from one native numeral chart."""
from fractions import Fraction
import math
import numpy as np
from .deciding import Product
WIDTHS = ((10, 100, (9, 10)), (100, 1000, (9, 10, 10)))
ADDITIVE_DF = sum((sum((d - 1 for d in shape)) for _, _, shape in WIDTHS))
INTERACTION_DF = sum((math.prod(shape) - 1 - sum((d - 1 for d in shape)) for _, _, shape in WIDTHS))

def operand_pairs(result, size, operation):
    """Indices of all ordered operand pairs for one in-chart arithmetic result."""
    if not 0 <= result < size:
        raise ValueError('The result must belong to the numeral chart')
    if operation == 'sum':
        left = np.arange(result + 1)
        return (left, result - left)
    if operation != 'product':
        raise ValueError('Expected sum or product')
    if result == 0:
        others = np.arange(size)
        zeros = np.zeros(size, dtype=int)
        return (np.concatenate((zeros, others[1:])), np.concatenate((others, zeros[1:])))
    candidates = np.arange(1, result + 1)
    left = candidates[result % candidates == 0]
    return (left, result // left)

def operand_relation_scores(scores, operation):
    """Half log mean exp of the two operand scores, grouped by their in-chart result."""
    raw = np.asarray(scores)
    if raw.ndim != 1 or raw.size == 0 or raw.dtype.kind not in 'fiu':
        raise ValueError('Expected one finite real numeral chart')
    z = raw.astype(np.float64)
    if not np.isfinite(z).all():
        raise ValueError('Expected one finite real numeral chart')
    result_scores = np.empty_like(z)
    for result in range(len(z)):
        left, right = operand_pairs(result, len(z), operation)
        means = 0.5 * z[left] + 0.5 * z[right]
        peak = means.max()
        with np.errstate(over='ignore', under='ignore'):
            mass = np.mean(np.exp(2 * (means - peak)))
        result_scores[result] = peak + 0.5 * np.log(mass)
    return result_scores

def exact_components(scores):
    """Independent rational decomposition via the instrument's product-space Möbius reader."""
    values = np.asarray(scores)
    if values.shape != (1000,) or not np.isfinite(values).all():
        raise ValueError('Expected one finite 0..999 numeral chart')
    additive = list(map(lambda x: Fraction.from_float(float(x)), values))
    joint = list(additive)
    energies = [Fraction(), Fraction()]
    for start, stop, shape in WIDTHS:
        grid = Product(tuple(map(str, range(len(shape)))), tuple((tuple(map(str, range(n))) for n in shape)), tuple(additive[start:stop]))
        parts = grid.anova()
        energy = grid.energy(parts)
        for bits in range(1, 1 << len(shape)):
            energies[int(bits.bit_count() > 1)] += (stop - start) * energy[bits]
        for flat, digits in enumerate(np.ndindex(shape)):
            effects = [parts[1 << i][digit] for i, digit in enumerate(digits)]
            z = additive[start + flat]
            additive[start + flat] = parts[0].item() + sum(effects)
            joint[start + flat] = z - sum(effects)
    return (additive, joint, energies)

def digit_components(scores):
    """Keep width means in both arms and preserve one-digit scores. Return both arms and the chosen mode."""
    z = np.asarray(scores, dtype=np.float64)
    if z.shape != (1000,) or not np.isfinite(z).all():
        raise ValueError('Expected one finite 0..999 numeral chart')
    main = z.copy()
    joint = z.copy()
    main_energy = joint_energy = 0.0
    for start, stop, shape in WIDTHS:
        grid = z[start:stop].reshape(shape)
        centered = grid - grid.mean()
        summed = np.zeros(shape, dtype=np.float64)
        for axis in range(grid.ndim):
            others = tuple((i for i in range(grid.ndim) if i != axis))
            summed += centered.mean(axis=others, keepdims=True)
        main[start:stop] = (grid.mean() + summed).ravel()
        joint[start:stop] = (grid - summed).ravel()
        main_energy += np.sum(summed * summed)
        remainder = centered - summed
        joint_energy += np.sum(remainder * remainder)
    m, j = (main_energy / ADDITIVE_DF, joint_energy / INTERACTION_DF)
    if m == j == 0:
        mode = 'identity'
    elif np.isclose(m, j, rtol=1e-12, atol=0):
        _, _, (em, ej) = exact_components(z)
        delta = INTERACTION_DF * em - ADDITIVE_DF * ej
        mode = 'add' if delta > 0 else 'joint' if delta < 0 else 'identity'
    else:
        mode = 'add' if m > j else 'joint'
    return (main, joint, mode, (float(m), float(j)))

def check():
    if (ADDITIVE_DF, INTERACTION_DF) != (43, 945):
        raise AssertionError('The product chart degrees of freedom changed')
    x = np.arange(1000)
    place = (x % 10 + x // 10 % 10).astype(float)
    pair = np.zeros(1000)
    checker = pair[10:100].reshape(9, 10)
    checker[:2, :2] = [[1, -1], [-1, 1]]
    for z, expected in ((place, 'add'), (pair, 'joint'), (np.ones(1000), 'identity'), (place / 4 + pair * 3, None)):
        main, joint, mode, _ = digit_components(z)
        a, b, (em, ej) = exact_components(z)
        if expected and mode != expected:
            raise AssertionError('Pure digit and interaction plants went to the wrong arm')
        np.testing.assert_allclose(main, np.asarray(a, float), atol=2e-13, rtol=0)
        np.testing.assert_allclose(joint, np.asarray(b, float), atol=2e-13, rtol=0)
        diff = INTERACTION_DF * em - ADDITIVE_DF * ej
        if not mode == ('add' if diff > 0 else 'joint' if diff < 0 else 'identity'):
            raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/decimal_chart.py')
        shifted, shifted_joint, shifted_mode, _ = digit_components(z + 7)
        np.testing.assert_allclose(shifted, main + 7, atol=2e-13, rtol=0)
        np.testing.assert_allclose(shifted_joint, joint + 7, atol=2e-13, rtol=0)
        if not (shifted_mode == mode and np.array_equal(main[:10], z[:10]) and np.array_equal(joint[:10], z[:10])):
            raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/decimal_chart.py')
        for start, stop, _ in WIDTHS:
            mean = np.mean(z[start:stop])
            np.testing.assert_allclose(main[start:stop] + joint[start:stop] - mean, z[start:stop], atol=2e-13, rtol=0)
            if not abs((main[start:stop] - mean) @ (joint[start:stop] - mean)) < 1e-10:
                raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/decimal_chart.py')
    plant = np.array([0.75, -1, 2.5, -2, 0, 1.75, -0.5])
    for operation, combine in (('sum', int.__add__), ('product', int.__mul__)):
        actual = operand_relation_scores(plant, operation)
        for n in range(len(plant)):
            pairs = [(a, b) for a in range(len(plant)) for b in range(len(plant)) if combine(a, b) == n]
            left, right = operand_pairs(n, len(plant), operation)
            if not sorted(zip(left, right, strict=True)) == pairs:
                raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/decimal_chart.py')
            brute = math.fsum((math.exp(plant[a] + plant[b]) for a, b in pairs)) / len(pairs)
            if not math.isclose(actual[n], 0.5 * math.log(brute), abs_tol=1e-14):
                raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/decimal_chart.py')
        np.testing.assert_allclose(operand_relation_scores(plant + 23, operation), actual + 23, atol=1e-14, rtol=0)
        np.testing.assert_array_equal(operand_relation_scores(np.full(7, -10.5), operation), np.full(7, -10.5))
        if not np.isfinite(operand_relation_scores([1e+308, -1e+308, 0.0], operation)).all():
            raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/decimal_chart.py')
        if not np.array_equal(operand_relation_scores([2.0], operation), [2.0]):
            raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/decimal_chart.py')
    if not len(operand_pairs(0, 1000, 'product')[0]) == 1999:
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/decimal_chart.py')
    return True
