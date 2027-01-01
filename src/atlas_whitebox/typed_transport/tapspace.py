"""typed_transport.tapspace — the tap-space substrate.

The store-tap roster (a canonical, ordered list of (layer, neuron) loci) joined to per-tap TYPE
labels, with the napkin-30 join hazards guarded (uniqueness of the tap order, set-identity of the
label join). This is the shared substrate the profile / consumed-type / block-rotation readers stand
on: every one of them keys on the SAME canonical tap order and the SAME type partition.

Lifted from the join that had leaked into experiments/{159,170,171,173} (bridge_rank.load_store's
min-rank keep-first dedup + design_reads_170b/run_170/run_171/design_reads_173's store_taps↔labels
join). One implementation, guarded once.

The type labels PARTITION the taps (each tap carries exactly one type) — that partition is what makes
the consumed-type closure identity exact (typed_transport.consumed) and the block-rotation mass
readers well-posed (typed_transport.blockrot).
"""
from __future__ import annotations
import numpy as np

class TapTypes:
    """The canonical tap order joined to its type partition (immutable value object).

    Fields
      taps        : list[(layer:int, idx:int)]           the frozen tap order (n taps)
      layers      : int64 ndarray (n,)                   per-tap layer
      types       : str    ndarray (n,)                  per-tap type name
      type_names  : list[str]                            the sorted type vocabulary (K)
      type_codes  : int64 ndarray (n,)                   per-tap index into type_names (0..K-1)
      shares      : float64 ndarray (K,)                 GLOBAL tap-count share of each type (sums to 1)
    """
    __slots__ = ('taps', 'layers', 'types', 'type_names', 'type_codes', 'shares')

    def __init__(self, taps, layers, types, type_names, type_codes, shares):
        self.taps = taps
        self.layers = layers
        self.types = types
        self.type_names = type_names
        self.type_codes = type_codes
        self.shares = shares

    @property
    def n_taps(self) -> int:
        return len(self.taps)

    @property
    def K(self) -> int:
        return len(self.type_names)

    def block_indices(self, tn) -> np.ndarray:
        """The tap indices carrying type `tn` (str) or code `tn` (int)."""
        code = tn if isinstance(tn, (int, np.integer)) else self.type_names.index(tn)
        return np.flatnonzero(self.type_codes == int(code))

    def assert_partition(self) -> None:
        """The types PARTITION the taps: every tap carries exactly one in-range code; every type is
        non-empty; the block sizes sum to n. Raises on any violation (the closure-identity precondition)."""
        n, K = (self.n_taps, self.K)
        codes = np.asarray(self.type_codes)
        if codes.shape != (n,):
            raise ValueError(f'type_codes shape {codes.shape} != ({n},)')
        if codes.min() < 0 or codes.max() >= K:
            raise ValueError(f'type_codes out of range [0,{K}): min {codes.min()} max {codes.max()}')
        sizes = np.array([int((codes == c).sum()) for c in range(K)])
        if sizes.sum() != n:
            raise ValueError(f'block sizes sum {sizes.sum()} != n_taps {n} (not a partition)')
        if np.any(sizes == 0):
            empty = [self.type_names[c] for c in range(K) if sizes[c] == 0]
            raise ValueError(f'empty type block(s) {empty} — degenerate partition')

def dedup_tap_order(raw):
    """The [159] load_store discipline (min-rank keep-first): a canonical tap list, duplicates dropped at
    first occurrence, and the banked list ASSERTED duplicate-free (napkin 30 — a duplicate locus is a
    silent wrong-record hazard; the assert is what catches it). `raw` = iterable of (layer, idx)."""
    raw = [(int(l), int(j)) for l, j in raw]
    seen, flat = (set(), [])
    for loc in raw:
        if loc in seen:
            continue
        seen.add(loc)
        flat.append(loc)
    dropped = len(raw) - len(flat)
    if dropped:
        raise ValueError(f'tap order carries {dropped} duplicate loci (min-rank keep-first applied; the banked order was expected duplicate-free) — napkin 30')
    return flat

def labels_from_mech(mech, *, kind='neuron'):
    """Build the locus→type map from a labels_mech.json-style dict {slot: rec}, rec carrying
    rec['locus'] = [kind, layer, idx] and rec['type']. napkin-30 uniqueness: no locus appears twice.
    Returns {(layer:int, idx:int): type:str}."""
    out = {}
    for rec in mech.values():
        loc = rec['locus']
        if kind is not None and str(loc[0]) != kind:
            raise ValueError(f'labels_mech locus {loc} is not kind={kind!r}')
        key = (int(loc[1]), int(loc[2]))
        if key in out:
            raise ValueError(f'labels_mech duplicate locus {key} (napkin 30 join hazard)')
        out[key] = str(rec['type'])
    return out

def type_join(taps, label_by_locus) -> TapTypes:
    """Join a canonical tap order (list of (layer, idx)) to per-tap type labels.

    napkin-30 asserts, both directions:
      - the tap order is duplicate-free (uniqueness);
      - the tap set and the label-key set are IDENTICAL (set identity — no tap without a label, no
        stray label). A silent superset/subset is exactly the wrong-record join hazard.

    Returns a TapTypes with global tap-count shares. `label_by_locus` is a mapping (layer, idx)→type.
    """
    taps = [(int(l), int(j)) for l, j in taps]
    if len(set(taps)) != len(taps):
        raise ValueError('tap order carries duplicate loci (napkin 30) — dedup before join')
    tapset, labset = (set(taps), set(label_by_locus.keys()))
    if tapset != labset:
        only_taps = sorted(tapset - labset)[:5]
        only_lab = sorted(labset - tapset)[:5]
        raise ValueError(f'tap↔label set identity violated (napkin 30): {len(tapset - labset)} taps unlabelled {only_taps}, {len(labset - tapset)} stray labels {only_lab}')
    types = np.array([label_by_locus[t] for t in taps], dtype=object).astype(str)
    layers = np.array([t[0] for t in taps], np.int64)
    type_names = sorted(set((str(x) for x in types)))
    code = {tn: i for i, tn in enumerate(type_names)}
    type_codes = np.array([code[str(t)] for t in types], np.int64)
    shares = np.array([float((type_codes == i).mean()) for i in range(len(type_names))], np.float64)
    tt = TapTypes(taps, layers, types, type_names, type_codes, shares)
    tt.assert_partition()
    return tt

def tap_types_from_codes(type_codes, type_names, layers=None, taps=None) -> TapTypes:
    """Construct a TapTypes directly from an integer code vector + the type vocabulary (the vendored-
    fixture / planted-array path; no locus join). shares are the global code shares."""
    type_codes = np.asarray(type_codes, np.int64)
    n = len(type_codes)
    type_names = [str(x) for x in type_names]
    K = len(type_names)
    types = np.array([type_names[c] for c in type_codes], dtype=object).astype(str)
    if layers is None:
        layers = np.zeros(n, np.int64)
    layers = np.asarray(layers, np.int64)
    if taps is None:
        taps = [(int(layers[i]), int(i)) for i in range(n)]
    shares = np.array([float((type_codes == i).mean()) for i in range(K)], np.float64)
    tt = TapTypes(taps, layers, types, type_names, type_codes, shares)
    tt.assert_partition()
    return tt
