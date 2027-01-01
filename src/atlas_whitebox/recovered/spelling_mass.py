"""Read strictly rendered spelling classes from one native ranked score packet."""
import math
from collections import defaultdict
import numpy as np

def rank_spelling_mass(ids, log_scores, classes, *, mean=False, count=10):
    """Order eligible classes by summed packet mass, with the native surface as witness."""
    ids = np.asarray(ids)
    log_scores = np.asarray(log_scores, dtype=np.float64)
    if ids.ndim != 1 or ids.dtype.kind not in 'iu' or (not len(ids)) or (log_scores.shape != ids.shape) or (not np.isfinite(log_scores).all()) or (len(set(ids.tolist())) != len(ids)) or (ids.min() < 0) or (ids.max() >= len(classes)) or np.any(log_scores[1:] > log_scores[:-1]) or (count < 1):
        raise ValueError('Expected unique vocabulary IDs and their finite, ranked native scores')
    members = defaultdict(list)
    first = {}
    for i, (token_id, score) in enumerate(zip(ids, log_scores, strict=True)):
        label = int(classes[token_id])
        if label >= 0:
            first.setdefault(label, i)
            members[label].append(score)
    if len(members) < count:
        raise ValueError('Insufficient eligible classes in the native packet')

    def class_score(label):
        values = members[label]
        peak = values[0]
        relative_mass = math.fsum((math.exp(z - peak) for z in values))
        return peak + math.log(relative_mass / (len(values) if mean else 1))
    ranked = sorted(members, key=lambda label: (-class_score(label), first[label]))
    return [int(ids[first[label]]) for label in ranked[:count]]

def check():
    classes = np.array([0, 1, 1, 2, -1])
    ids = [4, 0, 1, 2, 3]
    scores = np.log([1, 0.4, 0.26, 0.24, 0.1])
    if rank_spelling_mass(ids, scores, classes, count=3) != [1, 0, 3]:
        return False
    if rank_spelling_mass(ids, scores, classes, mean=True, count=3) != [0, 1, 3]:
        return False
    negative = np.log([1, 0.4, 0.12, 0.11, 0.1])
    if rank_spelling_mass(ids, negative, classes, count=3) != [0, 1, 3]:
        return False
    if rank_spelling_mass([4, 3, 0], [0, -4000, -4000], classes, count=2) != [3, 0]:
        return False
    for packet, z, n in (([0, 0], [0, 0], 1), ([0, 2], [0, 1], 1), ([4], [0], 1)):
        try:
            rank_spelling_mass(packet, z, classes, count=n)
        except ValueError:
            continue
        return False
    return True
