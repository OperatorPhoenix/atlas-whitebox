"""Project same-site operand evidence onto the original readout's numeric mass or numeric slots."""
import numpy as np
from .decimal_chart import operand_pairs, operand_relation_scores

class NumeralGap:
    """Stable whole-number class order and its competition with the full head."""

    def __init__(self, vocabulary, size=1000):
        numbers = {str(i): i for i in range(size)}
        self.values = np.asarray([numbers.get(word.strip(), -1) for word in vocabulary])
        self.tokens = np.flatnonzero(self.values >= 0)
        if size < 3 or len(np.unique(self.values[self.tokens])) != size:
            raise ValueError('The released vocabulary must represent every declared numeral')

    def observe(self, scores):
        z = np.asarray(scores)
        if z.shape != self.values.shape or not np.issubdtype(z.dtype, np.floating) or (not np.isfinite(z).all()):
            raise ValueError('One finite native vocabulary score for each token is required')
        order = self.tokens[np.argsort(-z[self.tokens], kind='stable')]
        first = order[0]
        second = order[np.flatnonzero(self.values[order] != self.values[first])[0]]
        peak, high, next_high = (float(np.max(z)), float(z[first]), float(z[second]))
        lead, deficit = (high - next_high, peak - high)
        return {'first': int(self.values[first]), 'second': int(self.values[second]), 'first_id': int(first), 'second_id': int(second), 'lead': lead, 'deficit': deficit, 'alone': lead > deficit}

    def translate(self, ranked, chart, canonical_ids):
        """Apply an exact quotient transposition to class keys before truncation.

        A bijection transports every class's ordering key, including its stable tie
        priority. Renaming an already ranked prefix therefore commutes with taking
        that prefix of the transported whole vocabulary.
        """
        x = np.asarray(chart)
        ids = np.asarray(canonical_ids)
        if x.shape != ids.shape or x.ndim != 1 or len(x) < 3 or (not np.isfinite(x).all()) or (not np.array_equal(self.values[ids], np.arange(len(ids)))):
            raise ValueError('Canonical channels and their vocabulary representatives disagree')
        ranked = np.asarray(ranked)
        a, b, c = map(int, np.argsort(-x, kind='stable')[:3])
        lower, upper = sorted((a, b))
        nomination = None
        if x[a] > x[b] > x[c] and lower >= 2 and (upper % lower == 0):
            nomination = upper // lower
        if nomination is None or nomination == a:
            return (ranked, {'leaders': [a, b], 'quotient': nomination, 'exchange': False})
        values = self.values[ranked]
        result = ranked.copy()
        result[values == a] = ids[nomination]
        result[values == nomination] = ids[a]
        return (result, {'leaders': [a, b], 'quotient': nomination, 'exchange': True})

def _first_classes(scores, tokens, labels, count):
    ordered = tokens[np.lexsort((tokens, -scores[tokens]))]
    chosen, seen = ([], set())
    for token in ordered:
        label = int(labels[token])
        if label not in seen:
            chosen.append(int(token))
            seen.add(label)
            if len(chosen) == count:
                break
    return np.array(chosen, dtype=np.int64)

class NumeralTransport:
    """Fixed whole-numeral vocabulary partition. A read consumes one native numeral chart."""

    def __init__(self, vocabulary, labels, size=1000):
        self.labels = np.asarray(labels)
        if self.labels.ndim != 1 or self.labels.dtype.kind not in 'iu' or len(vocabulary) != len(self.labels) or (type(size) is not int) or (size < 1):
            raise ValueError('Expected a vocabulary, matching integer spelling classes and a positive chart size')
        self.size = size
        names = {str(n): n for n in range(size)}
        mapping = np.array([names.get(word.strip().lower(), -1) for word in vocabulary], dtype=np.int64)
        self.numeric = np.where(self.labels >= 0, mapping, -1)
        self.tokens = np.flatnonzero(self.numeric >= 0)
        self.index = self.numeric[self.tokens]
        pairs = np.unique(np.stack((self.index, self.labels[self.tokens]), axis=1), axis=0)
        if len(pairs) != size or not np.array_equal(pairs[:, 0], np.arange(size)) or len(np.unique(pairs[:, 1])) != size or np.isin(self.labels[(self.labels >= 0) & (self.numeric < 0)], pairs[:, 1]).any():
            raise ValueError('Each numeral must own exactly one eligible, exclusive spelling class')

    def read(self, base, operands, count=10):
        """Return the six ranked lists and the native distributions used for comparison."""
        base, operands = (np.asarray(base, dtype=np.float64), np.asarray(operands, dtype=np.float64))
        if base.shape != self.labels.shape or operands.shape != (self.size,) or (not np.isfinite(operands).all()):
            raise ValueError('Expected one vocabulary score per token and one finite logit per numeral')
        if type(count) is not int or count < 1:
            raise ValueError('Display length must be a positive integer')
        admitted = self.labels >= 0
        if np.isnan(base[admitted]).any() or np.isposinf(base[admitted]).any():
            raise ValueError('Eligible scores must be finite or minus infinity')
        tokens = np.flatnonzero(admitted & np.isfinite(base))
        original = _first_classes(base, tokens, self.labels, count)
        if len(original) != count:
            raise ValueError('Insufficient eligible classes to fill the requested display')
        values = base[self.tokens]
        class_mass = np.full(self.size, -np.inf)
        np.logaddexp.at(class_mass, self.index, values)
        if not np.isfinite(class_mass).all():
            raise ValueError('Each numeric class requires a finite score')
        numeric_mass = np.logaddexp.reduce(class_mass)
        log_base = class_mass - numeric_mass
        peak = np.full(self.size, -np.inf)
        np.maximum.at(peak, self.index, values)
        top = values == peak[self.index]
        best = np.full(self.size, len(base), dtype=np.int64)
        np.minimum.at(best, self.index[top], self.tokens[top])
        elsewhere = _first_classes(base, tokens[self.numeric[tokens] < 0], self.labels, count)
        slots = np.flatnonzero(self.numeric[original] >= 0)
        results, affinities, log_predictions = ({}, {}, {})
        mass_error = 0.0
        for operation in ('sum', 'product'):
            relation = operand_relation_scores(operands, operation)
            with np.errstate(over='ignore'):
                delta = 2.0 * (relation - relation.max())
            log_q = delta - np.logaddexp.reduce(delta)
            log_predictions[operation] = log_q
            affinities[operation] = float(np.exp(0.5 * (log_base + log_q)).sum())
            shifted = peak - class_mass + numeric_mass + log_q
            restored = np.logaddexp.reduce(values - class_mass[self.index] + numeric_mass + log_q[self.index])
            mass_error = max(mass_error, abs(float(restored - numeric_mass)))
            candidates = np.concatenate((best, elsewhere))
            scores = np.concatenate((shifted, base[elsewhere]))
            order = np.lexsort((candidates, -scores))
            results['mass', operation] = candidates[order[:count]]
            by_evidence = np.lexsort((best, -peak, -log_q))
            retained = original.copy()
            retained[slots] = best[by_evidence[:len(slots)]]
            results['slots', operation] = retained
        choice = 'identity'
        if affinities['sum'] != affinities['product']:
            choice = max(affinities, key=affinities.get)
        for renderer in ('mass', 'slots'):
            results[renderer, 'native'] = original if choice == 'identity' else results[renderer, choice]
        return (results, {'original': original, 'choice': choice, 'affinities': affinities, 'log_base': log_base, 'log_predictions': log_predictions, 'numeric_slots': slots, 'numeric_mass_fraction': float(np.exp(numeric_mass - np.logaddexp.reduce(base[tokens]))), 'log_mass_error': mass_error})

def pair_supported_operation(operands):
    """Choose a result only when native pair membership, modal result and strict majority agree."""
    z = np.asarray(operands, dtype=np.float64)
    if z.ndim != 1 or z.size < 2 or (not np.isfinite(z).all()):
        raise ValueError('A finite chart for at least two numerals is required')
    order = np.argsort(-z, kind='stable')
    if len(order) > 2 and z[order[1]] == z[order[2]]:
        return ('identity', {'pair': None, 'reason': 'ambiguous top pair', 'operations': {}})
    a, b = sorted(map(int, order[:2]))
    evidence = {}
    for operation, target in (('sum', a + b), ('product', a * b)):
        if target >= len(z):
            evidence[operation] = {'result': target, 'accepted': False, 'reason': 'outside chart'}
            continue
        curve = operand_relation_scores(z, operation)
        winners = np.flatnonzero(curve == np.max(curve))
        left, right = operand_pairs(target, len(z), operation)
        means = 0.5 * z[left] + 0.5 * z[right]
        with np.errstate(over='ignore', under='ignore'):
            weights = np.exp(2.0 * (means - means.max()))
        member = (left == a) & (right == b) | (left == b) & (right == a)
        supporting, competing = (weights[member].sum(), weights[~member].sum())
        accepted = bool(len(winners) == 1 and winners[0] == target and (supporting > competing))
        evidence[operation] = {'result': target, 'unique_mode': int(winners[0]) if len(winners) == 1 else None, 'pair_share': float(supporting / (supporting + competing)), 'accepted': accepted}
    licensed = [op for op, data in evidence.items() if data['accepted']]
    return (licensed[0] if len(licensed) == 1 else 'identity', {'pair': [a, b], 'reason': f'{len(licensed)} admissible', 'operations': evidence})

class SymbolLift:
    """Bound each operation's probability lift from one native coda packet and a fixed reference."""
    spellings = {'sum': ('+',), 'difference': ('-', '−'), 'product': ('*', '×'), 'quotient': ('/', '÷')}

    def __init__(self, vocabulary, reference_logp):
        ref = np.asarray(reference_logp, dtype=np.float64)
        if ref.ndim != 1 or len(vocabulary) < len(ref) or (not np.isfinite(ref).all()):
            raise ValueError('Expected a finite fixed reference on the native vocabulary')
        words = [s.strip() for s in vocabulary[:len(ref)]]
        self.size = len(ref)
        self.members = {op: np.asarray([i for i, s in enumerate(words) if s in spellings], dtype=int) for op, spellings in self.spellings.items()}
        if any((not len(ids) for ids in self.members.values())):
            raise ValueError('The vocabulary must represent each arithmetic operation')
        self.reference = {op: np.logaddexp.reduce(ref[ids]) for op, ids in self.members.items()}

    def read(self, logits, count=256):
        """Bound the grouped lift and independently calculate its full-vocabulary value for verification."""
        z = np.asarray(logits, dtype=np.float64)
        if z.ndim != 1 or len(z) != self.size or (not np.isfinite(z).all()) or (type(count) is not int) or (count < 1):
            raise ValueError('A finite native score vector and a positive packet size are required')
        lp = z - np.logaddexp.reduce(z)
        packet = np.argsort(-lp, kind='stable')[:count]
        bounds, dense = ({}, {})
        for op, ids in self.members.items():
            present = ids[np.isin(ids, packet)]
            missing = len(ids) - len(present)
            lower = float(np.logaddexp.reduce(lp[present]) - self.reference[op])
            ceiling = np.log(missing) + lp[packet[-1]] - self.reference[op] if missing else -np.inf
            upper = float(np.logaddexp(lower, ceiling))
            actual = float(np.logaddexp.reduce(lp[ids]) - self.reference[op])
            if not lower - 1e-12 <= actual <= upper + 1e-12:
                raise ArithmeticError('Complete symbol mass escaped its packet bounds')
            bounds[op] = (lower, upper)
            dense[op] = actual
        calls = [op for op, (lo, _) in bounds.items() if lo > 0 and all((lo > hi for other, (_, hi) in bounds.items() if op != other))]
        best = max(dense, key=dense.get)
        exact = best if dense[best] > 0 and list(dense.values()).count(dense[best]) == 1 else 'identity'
        called = calls[0] if calls else 'identity'
        if called != 'identity' and called != exact:
            raise ArithmeticError('A certified operator disagrees with its dense reference')
        serialized = {op: [lo if np.isfinite(lo) else None, hi] for op, (lo, hi) in bounds.items()}
        return (called, {'dense': exact, 'log_lifts': dense, 'bounds': serialized})

def check():
    vocab = ['1', 'x', ' 0', '3', '2', '0', ' Y ', '1 ', 'y', '<control>', '4']
    labels = np.array([1, 5, 0, 3, 2, 0, 6, 1, 6, -1, 4])
    reader = NumeralTransport(vocab, labels, 5)
    base = np.array([3.0, 3.8, 2.5, -0.25, 1.6, 2.2, 1.5, 2.0, 1.24, 8.0, 0.4])
    for operands in (np.array([1.9, -1.1, 3.6, 5.0, -4.0]), np.zeros(5), np.array([4.0, 0.0, 0.0, 0.0, 1.0])):
        results, info = reader.read(base, operands, 6)
        shifted, other = reader.read(base + 19, operands - 7, 6)
        if not all((np.array_equal(line, shifted[k]) for k, line in results.items())):
            raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/numeral_transport.py')
        if not (other['choice'] == info['choice'] and info['log_mass_error'] < 2e-14):
            raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/numeral_transport.py')
        for op, arithmetic in (('sum', int.__add__), ('product', int.__mul__)):
            weights = []
            for k in range(5):
                pairs = [np.exp(operands[i] + operands[j]) for i in range(5) for j in range(5) if arithmetic(i, j) == k]
                weights.append(np.mean(pairs))
            q = np.asarray(weights) / sum(weights)
            np.testing.assert_allclose(q, np.exp(info['log_predictions'][op]), atol=1e-15)
            prior = np.exp(base)
            total = prior[reader.tokens].sum()
            actual = base.copy()
            for k in range(5):
                ids = np.flatnonzero(reader.numeric == k)
                actual[ids] = np.log(prior[ids] / prior[ids].sum() * total * q[k])
            exact = _first_classes(actual, np.flatnonzero(labels >= 0), labels, 6)
            if not np.array_equal(exact, results['mass', op]):
                raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/numeral_transport.py')
            fixed = results['slots', op]
            mask = reader.numeric[info['original']] < 0
            if not np.array_equal(mask, reader.numeric[fixed] < 0):
                raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/numeral_transport.py')
            if not np.array_equal(fixed[mask], info['original'][mask]):
                raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/numeral_transport.py')
        if np.all(operands == operands[0]):
            if not (info['choice'] == 'identity' and np.array_equal(results['mass', 'native'], info['original'])):
                raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/numeral_transport.py')
    from itertools import product
    for planted in product((0.0, 1.0, 3.0), repeat=4):
        z = np.array(planted)
        ordered = np.argsort(-z, kind='stable')
        admitted = []
        if z[ordered[1]] > z[ordered[2]]:
            pair = set(map(int, ordered[:2]))
            for name, op in (('sum', int.__add__), ('product', int.__mul__)):
                target = op(*pair)
                groups = [[(i, j, np.exp(z[i] + z[j])) for i, j in product(range(4), repeat=2) if op(i, j) == k] for k in range(4)]
                values = [sum((w for _, _, w in group)) / len(group) for group in groups]
                if target >= len(z) or max(values) != values[target] or values.count(max(values)) != 1:
                    continue
                hit = sum((w for i, j, w in groups[target] if {i, j} == pair))
                other = sum((w for i, j, w in groups[target] if {i, j} != pair))
                if hit > other:
                    admitted.append(name)
        expected = admitted[0] if len(admitted) == 1 else 'identity'
        if not pair_supported_operation(z)[0] == pair_supported_operation(z + 9)[0] == expected:
            raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/numeral_transport.py')
    glyphs = ['+', ' +', '-', '−', '*', '×', '/', '÷', 'a', 'b']
    flat = np.zeros(len(glyphs))
    coordinate = SymbolLift(glyphs, flat - np.log(len(glyphs)))
    planted = flat.copy()
    planted[[4, 5, 8]] = [2.0, 3.0, 4.0]
    if not coordinate.read(planted, 1)[0] == 'identity':
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/numeral_transport.py')
    if not coordinate.read(planted, 3)[0] == 'product':
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/numeral_transport.py')
    if not coordinate.read(flat)[0] == 'identity':
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/numeral_transport.py')
    words = [str(i) for i in range(16)] + [' ', ' 6', '.']
    gaps = NumeralGap(words, 16)
    z = np.zeros(len(words))
    z[[16, 6, 17, 3]] = [6.0, 4.0, 4.5, 2.0]
    read = gaps.observe(z)
    if not (read['first_id'], read['second'], read['lead'], read['deficit'], read['alone']) == (17, 3, 2.5, 1.5, True):
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/numeral_transport.py')
    if not gaps.observe(3 * z - 17)['alone']:
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/numeral_transport.py')
    z[16] = 7.0
    if not not gaps.observe(z)['alone']:
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/numeral_transport.py')
    z[16] = 8.0
    if not not gaps.observe(z)['alone']:
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/numeral_transport.py')
    chart = np.zeros(16)
    chart[[3, 12]] = [5, 4]
    ribbon = np.array([16, 3, 12, 4, 18])
    renamed, case = gaps.translate(ribbon, chart, np.arange(16))
    if not (case['quotient'] == 4 and renamed.tolist() == [16, 4, 12, 3, 18]):
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/numeral_transport.py')
    if not np.array_equal(gaps.translate(ribbon[:2], chart, np.arange(16))[0], renamed[:2]):
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/numeral_transport.py')
    chart[11] = 4.0
    if not np.array_equal(gaps.translate(ribbon, chart, np.arange(16))[0], ribbon):
        raise RuntimeError('White-box invariant check failed in tools/atlas_tools/recovered/numeral_transport.py')
    return True
