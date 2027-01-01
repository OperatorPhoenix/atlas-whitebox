"""Stable spelling-class rank of a token along a segment of two complete vocabulary score vectors."""
from collections import Counter, defaultdict
from fractions import Fraction
import numpy as np

def rank_segment(left, right, labels, target):
    """Return the rank on every point and open interval for an eligible singleton target class.

    Scores are the exact binary values supplied by the caller. Negative labels and words with
    minus infinity at both endpoints are ineligible. Equal scores use increasing token ID.
    Other classes may have any number of representatives, whose counts are swept together.
    """
    left, right, labels = map(np.asarray, (left, right, labels))
    if left.ndim != 1 or left.shape != right.shape or labels.shape != left.shape or (left.dtype.kind != 'f') or (right.dtype.kind != 'f') or (max(left.itemsize, right.itemsize) > 8) or (labels.dtype.kind not in 'iu') or (not isinstance(target, (int, np.integer))) or isinstance(target, (bool, np.bool_)) or (not 0 <= target < len(left)):
        raise ValueError('Expected two binary-float vocabulary vectors, integer classes and a target token ID')
    eligible = labels >= 0
    for scores in (left, right):
        if np.any(np.isnan(scores[eligible])) or np.any(np.isposinf(scores[eligible])):
            raise ValueError('Eligible scores must be finite or permanently absent')
    if np.any(np.isfinite(left[eligible]) != np.isfinite(right[eligible])):
        raise ValueError('The two endpoints have different word eligibility')
    eligible &= np.isfinite(left)
    if not eligible[target] or np.sum(eligible & (labels == labels[target])) != 1:
        raise ValueError('This segment reader requires one eligible representative of the target class')
    candidates = np.flatnonzero(eligible & ((left >= left[target]) | (right >= right[target])))
    gold_left, gold_right = (Fraction.from_float(float(s[target])) for s in (left, right))
    initial = Counter()
    events = defaultdict(list)
    zero, one = (Fraction(0), Fraction(1))
    events[zero], events[one] = ([], [])
    for token in candidates:
        if token == target:
            continue
        start = Fraction.from_float(float(left[token])) - gold_left
        end = Fraction.from_float(float(right[token])) - gold_right
        slope = end - start
        wins_tie = bool(token < target)
        label = int(labels[token])
        if start > 0 or (start == 0 and wins_tie):
            initial[label] += 1
        if slope:
            crossing = -start / slope
            if zero <= crossing <= one:
                events[crossing].append((label, slope > 0, wins_tie))

    def change(counts, label, delta):
        if delta:
            counts[label] += delta
            if counts[label] == 0:
                del counts[label]
    cells = []
    counts = initial
    boundaries = sorted(events)
    for index, at in enumerate(boundaries):
        if at != zero:
            for label, increasing, wins_tie in events[at]:
                change(counts, label, int(wins_tie) - int(not increasing))
        cells.append({'left': at, 'right': at, 'point': True, 'rank': len(counts) + 1})
        if at != one:
            for label, increasing, wins_tie in events[at]:
                change(counts, label, int(increasing) - int(wins_tie))
            cells.append({'left': at, 'right': boundaries[index + 1], 'point': False, 'rank': len(counts) + 1})
    return {'cells': cells, 'candidate_tokens': len(candidates) - 1, 'eligible_tokens': int(eligible.sum()), 'boundaries': len(boundaries), 'minimum_rank': min((c['rank'] for c in cells))}

def check():
    left = np.array([1.0, 0.0, -1.0, -1.0, -np.inf, 100.0])
    right = np.array([-1.0, 0.0, 1.0, 1.0, -np.inf, 100.0])
    labels = np.array([4, 5, 6, 6, 7, -1])
    result = rank_segment(left, right, labels, 1)
    if not [r['rank'] for r in result['cells']] == [2, 2, 2, 2, 2]:
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/affine_class_rank.py')
    if not (result['boundaries'] == 3 and result['candidate_tokens'] == 3):
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/affine_class_rank.py')
    result = rank_segment(left[[1, 0, 2]], right[[1, 0, 2]], np.arange(3), 0)
    if not [r['rank'] for r in result['cells']] == [2, 2, 1, 2, 2]:
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/affine_class_rank.py')
    lf = np.array([0.0, 0.0, 2.0, -4.0, 1.0, 0.0, -1.0, 1.0])
    rt = np.array([1.0, 0.0, 0.0, 3.0, -2.0, 0.0, 0.0, 0.0])
    tags = np.array([5, 0, 1, 1, 2, 3, 3, -1])
    test = rank_segment(lf, rt, tags, 1)
    for cell in test['cells']:
        t = (cell['left'] + cell['right']) / 2
        values = [(1 - t) * int(a) + t * int(b) for a, b in zip(lf, rt, strict=True)]
        order = sorted((i for i, k in enumerate(tags) if k >= 0), key=lambda i: (-values[i], i))
        if not 1 + len({tags[i] for i in order[:order.index(1)]}) == cell['rank']:
            raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/affine_class_rank.py')
    try:
        rank_segment(lf, rt, np.zeros(len(lf), dtype=int), 1)
    except ValueError:
        return True
    raise AssertionError('A second target representative changed the stated domain')
