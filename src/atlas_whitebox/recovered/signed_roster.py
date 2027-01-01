"""Selection from a signed native source contrast and two competing terminal emissions."""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from math import isfinite
from .roster_selection import ReadSite, select_roster

def first_side(line, pair):
    """Return the sign of the first displayed member of the ordered pair."""
    for token in line:
        if token == pair[0]:
            return 1
        if token == pair[1]:
            return -1
    return 0

def emergence_ids(cells, visits=range(18, 48)):
    """Rank native IDs by their second-largest median-centered top-one rise.

    Each causal position provides (token IDs, logits by visit and token).
    Row zero of each table is visit one. The strongest position wins per ID.
    """
    torch = _wb_import_optional('torch', extra='torch')
    visits = tuple(visits)
    if len(set(visits)) != len(visits) or len(visits) < 2 or min(visits) < 1:
        raise ValueError('Expected at least two distinct positive visits')
    positions = [v - 1 for v in visits]
    strongest = {}
    last = None
    for ids, logits in cells:
        if ids.ndim != 1 or logits.ndim != 2 or logits.shape[1] != len(ids) or (not len(ids)) or (max(visits) > logits.shape[0]):
            raise ValueError('Expected one ID per logit column and a row for every visit')
        selected = logits[positions].float()
        if not torch.isfinite(selected).all():
            raise ValueError('Nonfinite native logit')
        residual = selected - selected.median(dim=0).values
        winners = selected.argmax(dim=1)
        for index in winners.unique(sorted=True).tolist():
            rises = residual[winners == index, index]
            if len(rises) >= 2:
                token = int(ids[index])
                value = float(rises.topk(2).values[1])
                strongest[token] = max(value, strongest.get(token, value))
        last = (ids, logits)
    if last is None:
        raise ValueError('Expected at least one causal position')
    if strongest:
        return sorted(strongest, key=strongest.get, reverse=True)
    ids, logits = last
    return ids[logits[-1].float().argsort(descending=True)].tolist()

def emergence_exchange(roster, tokens, donor=43):
    """Apply pooled H3 at label 47 after the terminal exchange, preserving ten-slot order."""
    labels = [line['layer'] for line in roster]
    if not tokens or donor not in labels or (donor != 47 and 47 in labels):
        return roster
    return [line for line in roster if line['layer'] != donor] + [{'layer': 47, 'tokens': list(tokens)}]

def terminal_exchange(coherence, pair, incumbent, terminal_lines, *, side=1, unsigned=False):
    """Return the incumbent visits with at most one exchange at the same terminal address.

    Supply 48 coherence values sum_j(c_j)/sum_j(abs(c_j)), zero for a zero row,
    and 48 raw terminal displays. Only token-class equality is inspected.
    """
    if len(coherence) != 48 or len(terminal_lines) != 48 or side not in (-1, 1) or (not 1 <= len(incumbent) <= 10) or any((not 0 <= v < 48 for v in incumbent)) or (len(pair) != 2) or (pair[0] == pair[1]) or (not all((isfinite(float(c)) for c in coherence))):
        raise ValueError('Expected 48 native visits, two distinguishable candidates and a legal incumbent')
    sides = {v: first_side(line, pair) for v, line in incumbent.items()}
    donors = [v for v, s in sides.items() if s != side]
    proposals = [v for v in range(48) if v not in incumbent and first_side(terminal_lines[v], pair) == side]
    if not donors or not proposals or -side not in sides.values():
        return tuple(incumbent)

    def strength(v):
        return abs(coherence[v]) if unsigned else side * coherence[v]
    new = min(proposals, key=lambda v: (-strength(v), v))
    old = min(donors, key=lambda v: (strength(v), v))
    if strength(new) > max(0.0, strength(old)):
        return tuple(sorted(set(incumbent) - {old} | {new}))
    return tuple(incumbent)

def signed_panels(contrast, pair, terminal_position, incumbent, raw_line):
    """Return variant -> (one physical address, ordered visits, source of displayed lines).

    contrast[v,j] reads the terminal favorite minus the other candidate. Lines and
    pair members carry the caller's standard native display identity. raw_line(v,j)
    returns an actual pre-visit display. No label or family input is consumed.
    """
    if len(pair) != 2 or pair[0] == pair[1] or (not 0 <= terminal_position):
        raise ValueError('Expected two distinct terminal candidates and a physical position')
    if not 1 <= len(incumbent) <= 10 or any((not 0 <= v < 48 for v in incumbent)) or len(contrast) != 48 or any((len(row) != terminal_position + 1 for row in contrast)) or any((not isfinite(float(c)) for row in contrast for c in row)):
        raise ValueError('Expected a complete causal source grid and a legal incumbent')
    original = (terminal_position, tuple(incumbent), 'incumbent')
    sign_at_read = {v: first_side(line, pair) for v, line in incumbent.items()}
    kept = tuple((v for v in incumbent if sign_at_read[v] * sum(contrast[v]) >= 0))
    outcomes = {'drop': (terminal_position, kept, 'incumbent') if kept else original}
    k_drop = len(outcomes['drop'][1])
    strongest = sorted(incumbent, key=lambda v: (-sum((abs(c) for c in contrast[v])), v))[:k_drop]
    outcomes['drop_unsigned'] = (terminal_position, tuple((v for v in incumbent if v in strongest)), 'incumbent')
    coherence = []
    for row in contrast:
        mass = sum((abs(c) for c in row))
        coherence.append(sum(row) / mass if mass else 0.0)
    terminal_lines = [raw_line(v, terminal_position) for v in range(48)]
    for side_name, side in (('positive', 1), ('negative', -1)):
        for unsigned in (False, True):
            name = 'swap_' + side_name + ('_unsigned' if unsigned else '')
            visits = terminal_exchange(coherence, pair, incumbent, terminal_lines, side=side, unsigned=unsigned)
            outcomes[name] = original if visits == original[1] else (terminal_position, visits, 'swap')
    for name, side in (('positive', 1), ('negative', -1), ('absolute', 0)):
        sites = [ReadSite(v, j, 'raw', max(0.0, side * float(c)) if side else abs(float(c))) for v, row in enumerate(contrast) for j, c in enumerate(row)]
        if not any((site.strength > 0 for site in sites)):
            outcomes[name] = original
            if side:
                outcomes['guard_' + name] = original
            continue
        roster = select_roster(sites)
        j = roster[0].position
        visits = tuple((site.visit for site in roster))
        action = (j, visits, 'raw')
        outcomes[name] = action
        if side:
            support = sum((first_side(raw_line(v, j), pair) == side for v in visits))
            agrees = 2 * support > len(visits) and side in sign_at_read.values()
            outcomes['guard_' + name] = action if agrees else original
    absolute = outcomes['absolute']
    for name, side in (('positive', 1), ('negative', -1)):
        j, visits, chart = absolute
        votes = sum((first_side(raw_line(v, j), pair) == side for v in visits)) if chart == 'raw' else 0
        agrees = 2 * votes > len(visits) and side in sign_at_read.values()
        outcomes['guard_' + name + '_unsigned'] = absolute if agrees else original
    return outcomes

def check():
    """Opposing sources swap under orientation reversal, and zeros restore the incumbent."""
    contrasts = [[0.0, 0.0] for _ in range(48)]
    contrasts[2][0], contrasts[3][1] = (2.0, -4.0)
    incumbent = {2: ('b',), 3: ('b',)}

    def read(v, j):
        return ('a' if v == 2 else 'b',)
    signed = signed_panels(contrasts, ('a', 'b'), 1, incumbent, read)
    reverse = signed_panels([[-x for x in row] for row in contrasts], ('b', 'a'), 1, incumbent, read)
    if not signed['positive'] == reverse['negative'] == (0, (2,), 'raw'):
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/signed_roster.py')
    if not signed['negative'] == signed['absolute'] == reverse['positive'] == (1, (3,), 'raw'):
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/signed_roster.py')
    if not signed['drop'] == reverse['drop'] == (1, (3,), 'incumbent'):
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/signed_roster.py')
    if not signed['guard_positive'] == (1, (2, 3), 'incumbent'):
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/signed_roster.py')
    if not signed['guard_negative'] == signed['negative']:
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/signed_roster.py')
    contrasts[4][1] = 3.0

    def competing(v, j):
        return ('a',) if v == 4 else ('b',)
    swapped = signed_panels(contrasts, ('a', 'b'), 1, incumbent, competing)
    if not swapped['swap_positive'] == (1, (2, 4), 'swap'):
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/signed_roster.py')
    if not swapped['swap_positive_unsigned'] == (1, (2, 3), 'incumbent'):
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/signed_roster.py')
    zeros = signed_panels([[0.0, 0.0] for _ in range(48)], ('a', 'b'), 1, incumbent, read)
    if not all((action == (1, (2, 3), 'incumbent') for action in zeros.values())):
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/signed_roster.py')
    torch = _wb_import_optional('torch', extra='torch')
    ids = torch.tensor([6, 8, 10])
    table = torch.tensor([[10.0, 1.0, 0.0], [8.0, 1.0, 0.0], [0.0, 3.0, 0.0], [0.0, 5.0, 0.0]])
    if not emergence_ids([(ids, table)], (1, 2, 3, 4)) == [6, 8]:
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/signed_roster.py')
    if not emergence_ids([(ids, table)], (2, 4)) == [8, 6, 10]:
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/signed_roster.py')
    panel = [{'layer': 43, 'tokens': ['a']}, {'layer': 46, 'tokens': ['b']}]
    promoted = emergence_exchange(panel, ['c'])
    if not ([r['layer'] for r in promoted] == [46, 47] and promoted[-1]['tokens'] == ['c']):
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/signed_roster.py')
    if not emergence_exchange(promoted, ['d'], donor=46) is promoted:
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/signed_roster.py')
    if not emergence_exchange(panel, []) is panel:
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/signed_roster.py')
    return True
