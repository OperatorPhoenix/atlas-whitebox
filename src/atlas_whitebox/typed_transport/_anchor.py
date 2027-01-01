"""typed_transport._anchor — the vendored [159]/[170] banked-anchor fixture loader.

`_anchor/anchor_170.npz` is the REAL banked [159] organ-0 spectral data for the four BURNED states
(s00–s03): U_topb + sv from experiments/159-bridge-rank/results_cells/cell_o00_s##.npz, c_s from
state_prep/state_##.npz, and the store-tap type join (type_codes/type_names/layers) from
experiments/159-bridge-rank/store_taps.json ↔ _swarm/ds6_c75/labels_mech.json. `_anchor_170_provenance.json`
records the source-file sha256s.

Vendored (napkin 12b: savez_compressed; napkin 28: bank the raw grain) so gate cell (g) — the
banked-anchor tie reproducing [170]'s burned-read D_obs + enrichment at 0.0 — is a PERMANENT, offline,
bit-for-bit regression against the actual banked science, with no dependency on the sibling atlas-whitebox
repo being present. When that repo IS present the gate additionally cross-checks the vendored arrays against
the live npzs (a fixture-freshness guard).
"""
from __future__ import annotations
import json
import os
import numpy as np
_HERE = os.path.dirname(os.path.abspath(__file__))
ANCHOR_NPZ = os.path.join(_HERE, '_anchor', 'anchor_170.npz')
ANCHOR_PROV = os.path.join(_HERE, '_anchor', 'anchor_170_provenance.json')
BURNED_STATES = (0, 1, 2, 3)

def load_anchor():
    """Load the vendored banked-anchor fixture. Returns dict:
      type_names (list[str]), type_codes (int64 n), layers (int64 n), taps (int32 n×2),
      states = {s: dict(U (n×b), sv (m,), c_s (n,))} for s in BURNED_STATES,
      provenance (dict of source sha256s)."""
    d = np.load(ANCHOR_NPZ, allow_pickle=False)
    type_names = [str(x) for x in d['type_names']]
    out = dict(type_names=type_names, type_codes=np.asarray(d['type_codes'], np.int64), layers=np.asarray(d['layers'], np.int64), taps=np.asarray(d['taps'], np.int64), states={})
    for s in BURNED_STATES:
        out['states'][s] = dict(U=np.asarray(d[f'U_s{s:02d}'], np.float64), sv=np.asarray(d[f'sv_s{s:02d}'], np.float64), c_s=np.asarray(d[f'cs_s{s:02d}'], np.float64))
    out['provenance'] = json.load(open(ANCHOR_PROV, encoding='utf-8')) if os.path.exists(ANCHOR_PROV) else {}
    return out
