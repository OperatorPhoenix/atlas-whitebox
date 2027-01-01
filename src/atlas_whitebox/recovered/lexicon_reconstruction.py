"""Greedy squared-error reconstruction of one ranked read in a fixed token dictionary."""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
torch = _wb_import_optional('torch', extra='torch')

def packet(ids, labels):
    """Keep the first native rendering of each strict spelling class in one source packet."""
    result = {}
    for raw in ids:
        i = int(raw)
        c = int(labels[i])
        if c >= 0:
            result.setdefault(c, i)
    if not result:
        raise ValueError('Empty native source packet')
    return result

@torch.inference_mode()
def reconstruct(dictionary, eligible, packets, *, anchored, count=10, batch_size=96):
    """Search the entire dictionary on each free step. Rows are independent originals/sites."""
    if dictionary.ndim != 2 or dictionary.device.type != 'cpu' or dictionary.dtype != torch.float32:
        raise ValueError('Expected a CPU float32 lexical dictionary')
    legal = torch.as_tensor(eligible, dtype=torch.bool)
    if legal.shape != (len(dictionary),) or int(legal.sum()) < count or (not all((len(p) >= count for p in packets))):
        raise ValueError('Insufficient renderable lexical classes or native anchors')
    norms = torch.einsum('vd,vd->v', dictionary, dictionary)
    result = []
    for start in range(0, len(packets), batch_size):
        current = packets[start:start + batch_size]
        means = []
        for p in current:
            classes = torch.tensor(list(p), dtype=torch.long)
            weights = torch.arange(1, len(p) + 1, dtype=torch.float64).reciprocal()
            means.append((weights / weights.sum()).float() @ dictionary[classes])
        mean = torch.stack(means)
        used = torch.zeros((len(current), len(dictionary)), dtype=torch.bool)
        total = torch.zeros_like(mean)
        chosen = [[] for _ in current]
        for rank in range(1, count + 1):
            if anchored and rank % 2:
                indices = [next((c for c in p if legal[c] and c not in old)) for p, old in zip(current, chosen, strict=True)]
                selected = torch.tensor(indices, dtype=torch.long)
            else:
                residual = rank * mean - total
                score = 2 * residual @ dictionary.T
                score.sub_(norms).masked_fill_(~legal[None, :], -torch.inf).masked_fill_(used, -torch.inf)
                selected = score.argmax(dim=1)
            used[torch.arange(len(current)), selected] = True
            total += dictionary[selected]
            for row, c in zip(chosen, selected.tolist(), strict=True):
                row.append(c)
        result.extend(chosen)
    return result

def check():
    vectors = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.8944272, 0.4472136], [-1.0, 0.0], [0.8944272, 0.4472136]])
    legal = np.array([True, True, True, True, False])
    p = {0: 0, 1: 1}
    for anchor in (False, True):
        got = reconstruct(vectors, legal, [p], anchored=anchor, count=2)[0]
        selected = []
        total = np.zeros(2)
        mean = (2 * vectors[0].numpy() + vectors[1].numpy()) / 3
        for rank in (1, 2):
            if anchor and rank == 1:
                best = 0
            else:
                best = min((c for c in range(len(legal)) if legal[c] and c not in selected), key=lambda c: np.square(rank * mean - total - vectors[c].numpy()).sum())
            total += vectors[best].numpy()
            selected.append(best)
        if got != selected or got[0] != (0 if anchor else 2):
            raise AssertionError('Full-dictionary retrieval, anchoring or residual objective failed')
    if packet([3, 1, 0, 2], [0, 0, 1, -1]) != {0: 1, 1: 2}:
        raise AssertionError('Transcript control/class quotient failed')
    return True
