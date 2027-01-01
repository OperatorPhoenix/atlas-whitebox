"""Finite, matched three-factor reads of a native numerical result chart."""
from itertools import permutations
import numpy as np

def binding_tests(chart, axes=(0, 1, 2)):
    """Return complete eight-result order, three signed reversals, and three directional responses.

    Rows are native scores for the eight input originals. Columns are their distinct numerical targets.
    An axis permutation deliberately misassigns which arithmetic outcome a change should produce.
    """
    chart = np.asarray(chart, dtype=np.float64)
    if chart.shape[0] != 8 or chart.shape[-1] != 8 or tuple(sorted(axes)) != (0, 1, 2):
        raise ValueError('Expected eight originals, eight distinct target columns, and three axes')
    if not np.isfinite(chart).all():
        raise ValueError('Nonfinite target score')
    targets = [sum((1 << axes[i] for i in range(3) if mask & 1 << i)) for mask in range(8)]
    all_winners = np.ones(chart.shape[1:-1], dtype=bool)
    for mask, column in enumerate(targets):
        row = chart[mask]
        others = [j for j in range(8) if j != column]
        all_winners &= row[..., column] > row[..., others].max(axis=-1)
    gap, changed = ([], [])
    for axis in range(3):
        mask = 1 << axis
        j = targets[mask]
        gap.append(chart[0, ..., 0] - chart[0, ..., j])
        changed.append(chart[mask, ..., 0] - chart[mask, ..., j])
    gap, changed = (np.stack(gap), np.stack(changed))
    return {'full': all_winners, 'cross': ((gap > 0) & (changed < 0)).all(axis=0), 'direction': (gap > changed).all(axis=0), 'original_gap': gap, 'changed_gap': changed}

def third_difference(values):
    """Signed eight-corner difference across left operand, right operand and operation."""
    x = np.asarray(values, dtype=np.float64)
    if x.shape[0] != 8:
        raise ValueError('Expected a full three-factor cube')
    return sum(((-1) ** (3 - i.bit_count()) * term for i, term in enumerate(x)))

def check():
    correct = np.eye(8)
    if not all((binding_tests(correct)[k] for k in ('full', 'cross', 'direction'))):
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/operand_binding.py')
    for axes in permutations(range(3)):
        result = binding_tests(correct, axes)
        if not bool(result['cross']) == (axes == (0, 1, 2)):
            raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/operand_binding.py')
    ignore_op = correct[np.arange(8) & 3]
    if not not any((binding_tests(ignore_op)[k] for k in ('full', 'cross', 'direction'))):
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/operand_binding.py')
    ties = np.ones((8, 8))
    if not not any((binding_tests(ties)[k] for k in ('full', 'cross', 'direction'))):
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/operand_binding.py')
    additive = np.array([2 * (i & 1) + 3 * (i >> 1 & 1) + 7 * (i >> 2) for i in range(8)])
    if not third_difference(additive) == 0:
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/operand_binding.py')
    joint = additive.copy()
    joint[7] += 5
    if not third_difference(joint) == 5:
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/operand_binding.py')
    prefix = np.stack([ties, correct], axis=1)
    if not (not binding_tests(prefix)['cross'][0] and binding_tests(prefix)['full'][1]):
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/operand_binding.py')
    return True
