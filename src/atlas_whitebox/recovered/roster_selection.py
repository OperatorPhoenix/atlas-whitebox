"""Select a legal variable-length roster from one original's measured activation evidence."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import ceil, gcd, isfinite

@dataclass(frozen=True)
class ReadSite:
    visit: int
    position: int
    site: str
    strength: float

def select_roster(sites, *, budget=10):
    """Pick one query position and at most one read per visit using nonnegative evidence.

    Competing sites at one visit and position contribute only their maximum strength.
    Compare positions by the sum of their strongest distinct visits within the budget.
    The effective count (sum w)^2 / sum w^2 sets the number of reads on that original.
    Equal-strength ties follow visit, position and site order. All-zero evidence emits
    the first legal singleton. The caller owns the physical meaning and scale of strength.
    """
    if type(budget) is not int or not 1 <= budget <= 10:
        raise ValueError('A roster budget must be between one and ten')
    by_position = defaultdict(dict)
    for candidate in sites:
        if type(candidate.visit) is not int or not 0 <= candidate.visit < 48 or type(candidate.position) is not int or (candidate.position < 0) or (not isinstance(candidate.site, str)) or (not candidate.site) or (not isfinite(candidate.strength)) or (candidate.strength < 0):
            raise ValueError('Expected an Inkling visit, native position, named site and finite nonnegative strength')
        by_visit = by_position[candidate.position]
        old = by_visit.get(candidate.visit)
        if old is None or (-candidate.strength, candidate.site) < (-old.strength, old.site):
            by_visit[candidate.visit] = candidate
    if not by_position:
        raise ValueError('At least one native read site is required')
    scale = max((c.strength for visits in by_position.values() for c in visits.values()))
    if scale == 0:
        return [min((c for visits in by_position.values() for c in visits.values()), key=lambda c: (c.position, c.visit, c.site))]
    panels = [sorted(visits.values(), key=lambda c: (-c.strength, c.visit, c.site))[:budget] for _, visits in sorted(by_position.items())]
    best = max(panels, key=lambda panel: sum((c.strength / scale for c in panel)))
    weights = [c.strength / scale for c in best if c.strength > 0]
    effective = sum(weights) ** 2 / sum((w * w for w in weights))
    count = min(len(weights), max(1, ceil(effective)))
    return sorted(best[:count], key=lambda c: c.visit)

def proportional_representatives(line_keys):
    """Return stable slot indices after dividing all class multiplicities by their GCD.

    Keys describe complete ranked lines. The count guarantee requires equal keys
    to cast identical ballots on the original; the function consumes no option labels.
    """
    line_keys = tuple(line_keys)
    counts = Counter(line_keys)
    if not counts:
        raise ValueError('A roster must contain at least one ranked line')
    divisor = gcd(*counts.values())
    available = {key: copies // divisor for key, copies in counts.items()}
    chosen = []
    for i, key in enumerate(line_keys):
        if available[key] > 0:
            chosen.append(i)
            available[key] -= 1
    return chosen

def check():
    """Independent small cases for changes in native position, cardinality and uniqueness."""
    one = [ReadSite(i, 4, 'terminal', float(i == 3)) for i in range(12)]
    flat = [ReadSite(i, 8, 'interior', 1.0) for i in range(12)]
    plants = (proportional_representatives(('a', 'b', 'a', 'a', 'b', 'a')) == [0, 1, 2], proportional_representatives(('a', 'a', 'b')) == [0, 1, 2], [s.visit for s in select_roster(one)] == [3], len(select_roster(flat)) == 10, all((s.position == 8 for s in select_roster(one + flat))), select_roster(flat + flat) == select_roster(flat), select_roster(reversed(flat + one)) == select_roster(flat + one), len(select_roster([ReadSite(0, 0, 'a', 0.0)])) == 1)
    if not all(plants):
        raise AssertionError(f'Native roster plants failed: {plants}')
    for candidate in (ReadSite(48, 0, 'a', 1.0), ReadSite(0, 0, 'a', float('nan'))):
        try:
            select_roster([candidate])
        except ValueError:
            continue
        raise AssertionError('Invalid native site was admitted')
    return True
