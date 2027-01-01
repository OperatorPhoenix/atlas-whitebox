"""Token roles from native same-original visit, address, chart and source relations."""
from collections import defaultdict
import numpy as np
FEATURES = ('peak_rank', 'rank_mass', 'visit_support', 'late_share', 'adjacent_recurrence', 'site_concentration', 'chart_surround', 'source_alignment')
RULES = ('peak_rank', 'rank_mass', 'chart_surround', 'source_alignment', 'surround_alignment', 'surround_rotated')

def _source_frame(pair, rotate=False):
    rows = np.asarray(pair, dtype=np.float64)
    if rows.ndim != 3 or rows.shape[0] != 2 or min(rows.shape[1:]) < 1 or (not np.isfinite(rows).all()):
        raise ValueError('Expected two finite, aligned visit-by-position source arrays')
    frames = rows.transpose(1, 0, 2).copy()
    if rotate:
        for v in range(len(frames)):
            frames[v] = np.roll(frames[v], v, axis=1)
    frames = frames.reshape(len(frames), -1)
    norms = np.linalg.norm(frames, axis=1, keepdims=True)
    frames = np.divide(frames, norms, out=np.zeros_like(frames), where=norms != 0)
    return frames - frames.mean(axis=0)

def _alignment(frame, visit_rank):
    centered = visit_rank - visit_rank.mean(axis=0, keepdims=True)
    energy = (centered ** 2).sum(axis=0) * (frame ** 2).sum()
    joint = ((frame.T @ centered) ** 2).sum(axis=0)
    return np.divide(joint, energy, out=np.zeros_like(joint), where=energy > 0)

def token_roles(lines, pair_sources):
    """Describe all emitted tokens without looking at their strings or at any labels.

    Each line contains (visit, physical position, ordered native token identities).
    Pair sources have shape (2, visits, causal positions). Distinct charts producing
    an identical display at one physical cell share a single observation.
    """
    frame = _source_frame(pair_sources)
    visits = len(frame)
    addresses = np.asarray(pair_sources).shape[2]
    lines = list(dict.fromkeys(((v, j, tuple(ts)) for v, j, ts in lines)))
    if not lines or any((not 0 <= v < visits or not 0 <= j < addresses or (not ts) for v, j, ts in lines)):
        raise ValueError('Each physical line needs tokens and a valid native visit and address')
    tokens = tuple(dict.fromkeys((t for _, _, ts in lines for t in ts)))
    index = {t: i for i, t in enumerate(tokens)}
    ranks = np.zeros((len(lines), len(tokens)))
    groups = defaultdict(list)
    visit_rows = defaultdict(list)
    position_rows = defaultdict(list)
    for i, (v, j, ts) in enumerate(lines):
        groups[v, j].append(i)
        visit_rows[v].append(i)
        position_rows[j].append(i)
        for rank, t in enumerate(ts, 1):
            k = index[t]
            if not ranks[i, k]:
                ranks[i, k] = 1 / rank
    visit_rank = np.zeros((visits, len(tokens)))
    for v, ids in visit_rows.items():
        visit_rank[v] = ranks[ids].mean(axis=0)
    present = visit_rank > 0
    sites = np.stack([ranks[ids].sum(axis=0) for ids in position_rows.values()])
    mass = ranks.sum(axis=0)
    chart_surround = np.zeros(len(tokens))
    for ids in groups.values():
        if len(ids) > 1:
            common = ranks[ids].min(axis=0)
            excess = (ranks[ids] - common).sum(axis=0)
            chart_surround += excess * (common.sum() - common)
    chart_surround /= len(lines)
    alignment = _alignment(frame, visit_rank)
    rotated = _alignment(_source_frame(pair_sources, rotate=True), visit_rank)
    recurring = (present[1:] & present[:-1]).sum(axis=0)
    adjacent_union = (present[1:] | present[:-1]).sum(axis=0)
    description = {'peak_rank': ranks.max(axis=0), 'rank_mass': mass / len(lines), 'visit_support': present.mean(axis=0), 'late_share': visit_rank[visits // 2:].sum(axis=0) / visit_rank.sum(axis=0), 'adjacent_recurrence': np.divide(recurring, adjacent_union, out=np.zeros(len(tokens)), where=adjacent_union > 0), 'site_concentration': sites.max(axis=0) / mass, 'chart_surround': chart_surround, 'source_alignment': alignment}
    scores = {name: description[name] for name in RULES if name in description}
    scores['surround_alignment'] = chart_surround * alignment
    scores['surround_rotated'] = chart_surround * rotated
    return (tokens, np.column_stack([description[key] for key in FEATURES]), scores)

def preferred_packet(token, packets):
    """Maximize reciprocal-rank support in an actual packet, keeping the first on ties."""

    def support(lines):
        return sum((1 / (line.index(token) + 1) for line in lines if token in line))
    return max(packets, key=lambda name: support(packets[name]))

def check():
    pair = np.array([[[1, 0], [1, 0], [0, 1], [0, 1]], [[0, 1], [0, 1], [1, 0], [1, 0]]], dtype=float)
    lines = [(v, 0, ('cue', 'left' if v < 2 else 'right')) for v in range(4)]
    lines += [(v, 0, ('cue', 'other')) for v in range(4)]
    tokens, feats, a = token_roles(lines, pair)
    ix = {t: i for i, t in enumerate(tokens)}
    if not a['chart_surround'][ix['cue']] == 0 < a['chart_surround'][ix['left']]:
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/answer_role_shape.py')
    if not a['source_alignment'][ix['left']] > 0.99:
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/answer_role_shape.py')
    if not a['surround_alignment'][ix['left']] > a['surround_rotated'][ix['left']]:
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/answer_role_shape.py')
    if not np.allclose(feats, token_roles(lines, pair[:, :, ::-1])[1]):
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/answer_role_shape.py')
    renamed = [(v, j, tuple((ix[t] for t in ts))) for v, j, ts in lines]
    if not np.array_equal(feats, token_roles(renamed, pair)[1]):
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/answer_role_shape.py')
    if not preferred_packet('left', {'incumbent': [('cue', 'left')], 'other': [('cue', 'left')]}) == 'incumbent':
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/answer_role_shape.py')
    return True
