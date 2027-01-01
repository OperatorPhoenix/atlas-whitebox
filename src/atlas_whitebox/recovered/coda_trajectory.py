"""Signed class margins of three native coda continuations from one input state."""
from collections import Counter
import numpy as np
from ..class_margin import class_margin
OPERATORS = ('coda_cpu_full', 'coda_l19', 'coda_pairwise', 'coda_one_witness')

class SpellingClasses:
    """Stable case/space quotient of an output vocabulary, with control tokens excluded."""

    def __init__(self, vocab, is_control):
        self.vocab = vocab
        self.labels = np.full(len(vocab), -1, dtype=np.int32)
        self.members = []
        self.keys = []
        self.by_key = {}
        for i, token in enumerate(vocab):
            if is_control(token):
                continue
            key = token.strip().lower()
            index = self.by_key.get(key)
            if index is None:
                index = len(self.keys)
                self.by_key[key] = index
                self.keys.append(key)
                self.members.append([])
            self.labels[i] = index
            self.members[index].append(i)

    def ribbon(self, ids, size):
        found = {}
        for raw in ids:
            i = int(raw)
            cls = int(self.labels[i])
            if cls >= 0:
                found.setdefault(cls, i)
            if len(found) == size:
                return found
        return found

    def signed(self, z, a, b):
        ids = np.asarray([*self.members[a], *self.members[b]])
        return class_margin(z[:, ids], self.labels[ids], a, b)['M']

def consensus_ribbon(incumbent, outgoing, *, size=10):
    """Rank a pair of same-site spelling-class maps by worst rank, total rank, then incumbent rank."""
    if size < 1 or len(incumbent) != size or len(outgoing) != size:
        raise ValueError('Both ordered class maps must fill the declared display')
    first = {cls: rank for rank, cls in enumerate(incumbent, 1)}
    second = {cls: rank for rank, cls in enumerate(outgoing, 1)}
    missing = size + 1

    def priority(cls):
        left, right = (first.get(cls, missing), second.get(cls, missing))
        return (max(left, right), left + right, left)
    order = sorted(first.keys() | second.keys(), key=priority)
    return [incumbent[cls] if cls in first else outgoing[cls] for cls in order[:size]]

def decode(z, ranks, classes, *, size=10):
    """Return native representative IDs and the witnesses for all four registered charts."""
    z = np.asarray(z)
    if z.shape != (4, len(classes.labels)) or not np.isfinite(z).all() or len(ranks) != 4 or (size < 1):
        raise ValueError('Expected four complete score rows from a single native visit')
    charts = []
    for d, ids in enumerate(ranks):
        chart = classes.ribbon(ids, size)
        if len(chart) < size:
            chart = classes.ribbon(np.argsort(-z[d], kind='stable'), size)
        if len(chart) != size:
            raise ValueError('Not enough distinct eligible output classes')
        charts.append(chart)
    early = charts[:3]
    late = charts[3]
    first = list(dict.fromkeys((cls for chart in early for cls in chart)))
    pool = list(dict.fromkeys([*first, *late]))
    col = {cls: i for i, cls in enumerate(pool)}
    score = np.stack([z[:, classes.members[cls]].max(axis=1) for cls in pool], axis=1).astype(np.float64)
    diff = score[:3, :, None] - score[:3, None, :]
    med = np.median(diff, axis=0)
    order = [{cls: i for i, cls in enumerate(chart, 1)} for chart in early]
    count = Counter((cls for chart in early for cls in chart))
    fallback = size + 1

    def rank_at(cls, d):
        return order[d].get(cls, fallback)

    def representative(cls):
        d = min(range(3), key=lambda t: rank_at(cls, t))
        return early[d][cls]
    early_cols = [col[cls] for cls in first]
    pair_score = np.sign(med[np.ix_(early_cols, early_cols)]).sum(axis=1)
    majority = sorted(first, key=lambda c: (-pair_score[col[c]], sorted((rank_at(c, d) for d in range(3)))[1]))[:size]
    replaced = list(late.values())
    witness = None
    for rank, rival in reversed(list(enumerate(late))):
        if count[rival] > 1:
            continue
        eligible = [c for c in first if c not in late and count[c] >= 2]
        best = None
        radius = 0.0
        for challenger in eligible:
            a, b = (col[challenger], col[rival])
            gap = min(med[a, b], score[3, b] - score[3, a])
            if gap > radius:
                best, radius = (challenger, float(gap))
        if best is None:
            continue
        signed = classes.signed(z, best, rival)
        if np.minimum(np.median(signed[:3]), -signed[3]) != radius:
            raise ValueError('Class-margin instrument disagrees with the trajectory certificate')
        replaced[rank] = representative(best)
        witness = {'rank': rank + 1, 'challenger': classes.keys[best], 'rival': classes.keys[rival], 'signed_margins': signed.tolist(), 'gamma': radius}
        break
    result = dict(zip(OPERATORS, (list(late.values()), list(early[0].values()), [representative(c) for c in majority], replaced), strict=True))
    return (result, {'witness': witness, 'pool_size': len(pool), 'stage_classes': [[classes.keys[c] for c in chart] for chart in charts], 'majority_scores': {classes.keys[c]: int(pair_score[col[c]]) for c in first}})

def check():
    vocab = ['A', ' A ', 'B', 'C', 'D', 'E', '<|x|>']
    classes = SpellingClasses(vocab, lambda s: s.startswith('<|'))
    z = np.array([[8, 9, 7, 0, -4, -9, 100], [6, 7, 9, 1, -5, -8, 100], [6, 7, 8, 1, -5, -7, 100], [8, 7, -2, 9, -7, -6, 100]], dtype=float)

    def read(arr):
        return decode(arr, np.argsort(-arr, axis=1, kind='stable'), classes, size=2)
    out, info = read(z)
    w = info['witness']
    if (w['challenger'], w['rival'], w['rank'], w['gamma']) != ('b', 'c', 1, 7):
        raise AssertionError('Wrong persistent winner, trailing eligible rival, or radius')
    if out['coda_one_witness'] != [2, 0] or any((6 in values for values in out.values())):
        raise AssertionError('Failed class identity, protected ranks, or control exclusion')
    offsets = z + np.array([8, -4, 14, 25])[:, None]
    if read(offsets) != (out, info):
        raise AssertionError('A stage shift changed a signed result')
    flat = np.repeat(z[3:4], 4, axis=0)
    if read(flat)[1]['witness'] is not None:
        raise AssertionError('Identical stage charts cannot give a reversal')
    tie = z.copy()
    tie[3, 2] = tie[3, 3] = 7
    tied_ranks = np.argsort(-tie, axis=1, kind='stable')
    tied_ranks[3] = [6, 0, 3, 2, 1, 5, 4]
    if decode(tie, tied_ranks, classes, size=2)[1]['witness'] is not None:
        raise AssertionError('A tie was promoted as a strict crossing')
    cyc = np.array([[3, 2, 1], [1, 3, 2], [2, 1, 3], [3, 2, 1]], dtype=float)
    narrow = SpellingClasses(['u', 'v', 'w'], lambda _: False)
    cyclic, info = decode(cyc, np.argsort(-cyc, axis=1), narrow, size=3)
    if cyclic['coda_pairwise'] != [0, 1, 2] or set(info['majority_scores'].values()) != {0}:
        raise AssertionError('Cycle or stable tie handling changed')
    incumbent = {0: 10, 1: 11, 2: 12}
    if consensus_ribbon(incumbent, {0: 20, 1: 21, 2: 22}, size=3) != [10, 11, 12] or consensus_ribbon(incumbent, {3: 13, 4: 14, 5: 15}, size=3) != [10, 13, 11] or consensus_ribbon(incumbent, {2: 22, 3: 13, 1: 21}, size=3) != [12, 11, 10]:
        raise AssertionError('Same-visit rank consensus changed agreement, disjointness or class ownership')
    return True
