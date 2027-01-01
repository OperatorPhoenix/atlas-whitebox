"""Choose distinct evidence directions for a single ranked vocabulary packet."""
import numpy as np

def geometry_ribbon(ids, log_scores, labels, renderable, dictionary, size=10):
    """Return native representatives by probability times unrepresented class energy."""
    ids = np.asarray(ids)
    scores = np.asarray(log_scores, dtype=np.float64)
    if ids.ndim != 1 or ids.dtype.kind not in 'iu' or (not len(ids)) or (ids.shape != scores.shape) or (len(set(ids.tolist())) != len(ids)) or (ids.min() < 0) or (ids.max() >= len(labels)) or (len(renderable) != len(labels)) or (not np.isfinite(scores).all()) or np.any(scores[1:] > scores[:-1]) or (type(size) is not int) or (size < 1):
        raise ValueError('Expected a finite native packet ranked by decreasing log probability')
    members = {}
    for index, token_id in enumerate(ids):
        label = int(labels[token_id])
        if label >= 0 and renderable[token_id]:
            members.setdefault(label, index)
    if len(members) < size or max(members) >= len(dictionary):
        raise ValueError('Missing eligible class directions or display capacity')
    representatives = np.array(list(members.values()))
    directions = np.asarray(dictionary[list(members)], dtype=np.float64)
    if directions.ndim != 2 or not directions.shape[1] or (not np.isfinite(directions).all()):
        raise ValueError('Class dictionary has invalid directions')
    lengths = np.linalg.norm(directions, axis=1)
    if (lengths == 0).any():
        raise ValueError('A class has no direction')
    residuals = directions / lengths[:, None]
    tolerance = max(residuals.shape) * np.sqrt(len(residuals)) * np.finfo(np.float64).eps
    available = np.ones(len(residuals), dtype=bool)
    selected = []
    while len(selected) < size:
        energy = np.einsum('ij,ij->i', residuals, residuals)
        active = available & (energy > tolerance ** 2)
        if not active.any():
            selected.extend(np.flatnonzero(available)[:size - len(selected)].tolist())
            break
        pivot = 0
        if selected:
            live = np.flatnonzero(active)
            merit = scores[representatives[live]] + np.log(energy[live])
            pivot = live[np.argmax(merit)]
        selected.append(pivot)
        available[pivot] = False
        axis = residuals[pivot] / np.sqrt(energy[pivot])
        for _ in range(2):
            residuals -= np.einsum('ij,j->i', residuals, axis)[:, None] * axis
    return ids[representatives[selected]].tolist()

def check():
    from .affine_class_rank import check as check_rank_segment
    if not check_rank_segment():
        return False
    ids = np.arange(3)
    scores = np.log([0.45, 0.35, 0.2])
    visible = np.ones(3, dtype=bool)
    base = np.eye(3)
    collinear = np.array([[1, 0], [-1, 0], [0, 1]])
    if geometry_ribbon(ids, scores, ids, visible, base, 3) != [0, 1, 2] or geometry_ribbon(ids, scores, ids, visible, collinear, 3) != [0, 2, 1] or geometry_ribbon(ids, scores, ids, visible, np.ones((3, 1)), 3) != [0, 1, 2]:
        return False
    rng = np.random.default_rng(142)
    word = rng.normal(size=(12, 6))
    word /= np.linalg.norm(word, axis=1)[:, None]
    p = np.sort(rng.uniform(0.1, 1.0, len(word)))[::-1]
    ids, visible = (np.arange(len(word)), np.ones(len(word), dtype=bool))
    weighted = np.sqrt(p)[:, None] * word
    selected = []
    for _ in range(5):
        eligible = [i for i in ids if i not in selected]

        def determinant(i):
            vectors = weighted[selected + [i]]
            return np.linalg.det(vectors @ vectors.T)
        selected.append(max(eligible, key=determinant))
    rotation, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    return geometry_ribbon(ids, np.log(p), ids, visible, word, 5) == selected and geometry_ribbon(ids, np.log(p), ids, visible, word @ rotation, 5) == selected and (geometry_ribbon(np.arange(4), [0, -1, -2, -3], [-1, 0, 0, 1], [True] * 4, base, 2) == [1, 3])
