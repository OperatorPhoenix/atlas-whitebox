"""recovered/record_store.py -- THE RECORD STORE AND WHAT RUNS ON IT: THE STEPPING DRIVER WITH ITS RECORDS ON DISK, THE
PRESENCE ASSEMBLED FROM STREAMED ROWS, THE REMOVAL FORECAST FROM THE ACCOUNT AND THE RECURRENCE TEST (A19, lane LIFT19,
2026-11-19).

WHY IT EXISTS. `unit_reads.step_back` holds every record of its discovery family in memory and re-reads the whole family at
each step. On Llama-3.1-8B one record's readout read has about 460,000 exact terms and a layer-31 unit's input read 445,441,
and the owner's `across_input.present` costs about 12 s a read there in Fractions. At A18 lane NOM18 therefore ran the
nomination with its own driver applying the owners' rules (`a18_reports/NOM18/NOM18_REPORT.md`, sections 2 and 3). This
module is that work lifted into the toolbox, its rules unchanged. The page: `docs/UNIT_READS.md`, section 3c. The cells:
`_check_record_store.py` (`--record-store-check`).

THE STORE (`RecordStore`). An `across_input.Record` written once per input to a directory and read back one read at a
time. Every term the store accepts is a lifted float (the backend readers' form, `Fraction(float)`), so a read is held
losslessly as a float64 vector beside its component roster; any other value is refused (`not-a-float-lift`). Each values
file is hashed (sha256) at its write and checked at every read (`record-altered`); the rosters and site maps are content-
addressed (their file name is their sha256, checked at their read) and shared across records. A read already stored under
its name is re-checked, never overwritten: a re-read that does not tie it is refused (`record-differs`). NOT STORED: a
read's corner (its removal re-forward, a callable), its competitor fans and its served-label corner (a categorical read is
refused, `not-storable`). A read comes back without a corner, so a lattice-grain test on it refuses (`no-corner`) rather
than answers. `digest()` is the sha256 over every record file: a caller that must detect an alteration of the data AND of
the hashes it is checked against pins that digest beside its result.

THE EXACT PATH ON LIFTED FLOATS (`float_present`, `float_components`). Every finite float is an integer multiple of 2^e for
the vector's least exponent e, so the read's total, its sign, FM.308's descending prefix and every comparison against the
margin, the tolerance and the band are integer arithmetic at one scale: exact, and the same decisions as the owner's Fraction
arithmetic (`across_input.present`; `unit_reads.exact_components`) on the same terms -- the same orientation, the same order
(descending, the lower index first in a tie), the same cut, the same typed ties and the same refusals in the same order.
Rules `minimum` and `positive`; `pivotal` and `switch` go to the owner on the read read back. The cells hold it equal to the
owner on every read of the planted decoder under tolerances and bands and on constructed edge fans (ties at the cut, a zero
margin, subnormal terms, a band at a member). Its price on Llama-3.1-8B: about 0.2 s a read against the owner's 12 s.

THE PRESENCE FROM STREAMED ROWS (`stored_presence`). `across_input.presence` with its records read one at a time from a
source (a `RecordStore`, or any object with its seven reading methods: `has`, `partition_of`, `units_of`, `unit_set`,
`site_of`, `row`, `record`): the same refusals in the same order (a missing record, a partition that differs, a unit roster
or site that differs), the same rows, kept keys and typed ties. Equal to `presence` on the same records held whole (the
cells).

THE STEPPING DRIVER ON THE STORE (`step_back_stored`). `unit_reads.step_back`'s stepping with its records in a store. Each
input is read once per step with that step's NEW carriers only, its record written and dropped before the next input is
read (at most one record alive: the cells count them); the counts and the nominations read the store back one read at a
time. A carrier's reads must be a function of the input and the carrier alone (the reader's binding; `unit_reader` reads
each carrier on its own). Its STEPPING RULE and its NOMINATION RULE are explicit arguments with no default (on the 8B the
positive nomination rule is uncomputable: about 2.4e10 pairs a row). HEAD CARRIERS are a declared choice (`heads`):
"read" on a path that reads them, "refuse" raises before the step reads anything (`head-carrier`), "omit" leaves them out
and records each one with its row count in the step (`StoredStep.heads_left_out`); a block-0 head is never a carrier
(step_back's rule: only the embedding is upstream of it). Where both run it equals `step_back` step for step: the carriers,
their row counts and the nominations (the cells, on the planted forked chain). On the streamed path a head carrier is read
through `stream_reader` by `unit_reads.reads_from_record` from the executor's record of its declared block (A20, lane
HEADS20: the block's input rows and the head's pattern row at the read position); on a record made without its block
declared the owner refuses (`not-on-this-path`), and the driver then declares heads="omit" or "refuse".

THE REMOVAL FORECAST FROM THE ACCOUNT (`removal_forecast`; `CarrierAccount`, `terminal_coefficient`). A18's committed
arithmetic (NOM18, `nom18_confirm.py` forecast, committed at `460b9ac59a` before any removal ran). For a part G removed at
the read position: M_fc = M - c(G) - sum over the declared carriers k of phi_k [a_k - SiLU(g_k - g_k(G)) (v_k - v_k(G))],
c(G) G's terms in the readout read, g_k(G) and v_k(G) G's terms in carrier k's gate and up input reads, a_k its realized
activation, phi_k its terminal coefficient at the clean final scale; every sum over G by math.fsum. The forecast reverses
where sign(M_fc) differs from sign(M). ITS BLIND CLASS: it steps only through the units the declared reads step through. It
holds G's direct readout terms and G's terms at the carriers' own input reads, each carrier's product re-evaluated there; it
does NOT hold G's effect through any other unit or head between G and the readout (the intermediates not stepped through),
G's effect on one carrier through another, the normalizers' scale (the final and every branch normalizer held at the
clean record), the diagonal key and value of any head, or writes at other positions. Its record: on Llama-3.1-8B (A18) it
forecast 4 reversals for G0 on 56 held-out prompts where the removal made 37, every disagreement "the forecast says the
decision stands, the removal reverses it"; on the planted chain (the cells) it forecasts U's reversal through W's gate,
which W reads, and misses V's, which acts through I1, which no declared read steps through.

THE RECURRENCE TEST (`recurrence`, `recurrence_tail`). For one read under one rule: a unit is RECURRENT on the discovery
family when it is in the per-row set on at least the declared `floor` rows (A18: 33 of 64, the majority); against each
control family (disjoint from it, the same partition, read and roster), its one-sided Fisher exact tail P(X >= a), X the
discovery count given a + c presences in n1 + n2 rows, which is the owner's `reuse_nulls.hypergeometric_tail(n1 + n2, n1,
a + c, a)`, an exact Fraction. SPECIFIC when the tail is at most alpha / |REC| against every control (Bonferroni over the
recurrent units), PARTIAL against some, GENERAL against none; the SPECIFIC set is A18's N2. It reads co-presence counts
only: it says nothing about why a unit recurs, and a unit recurrent on a control as well is GENERAL by construction.

THE 8B PATH'S OWNERS AND THE FORECAST THROUGH THE DECLARED UNITS (A19, lane ABL19; the derivation:
`tools/relic_bridge/a_line_consolidation/external/AN_ABLATION_FORECAST_DESIGN_A19.md` section 4.2; cells S6 and S7).
`stream_reader` is a make_reader over the layer-outer executor's clean records; `CachedGetter` the MLP-matrix getter through the
store's cache; `StageCap` the stage cap in the driver's code; `step_back_stored` takes a row floor per step, a `count` (`"rows"`
by default, the owner's rule since A19; `"incidences"` the pre-A19 rule, kept for the record), a `deadline` (resumable in parts:
a steps file in the store, `call-budget`) and a pooled `read_step`; `RecordStore.components` caches an exact set beside its
values file. `step_account` is the reads restricted to declared units and sources; `stepped_forecast` carries a removal through
every declared unit in layer order (held or recomputed normalizers; with the closer's carriers alone it is `removal_forecast`);
`change_budget` is the confirm's exact split from a recorded removal arm.

THE CHANGE FAN AT ONE READ AND THE STEP BACK ON THE CHANGE (Plan 3, lane P3B, 2026-11-22: the lift of A20 lane
CHANGE20's banked scripts, `tools/relic_bridge/a_line_consolidation/a20_reports/CHANGE20/`, the landing its report's
section 3 names; cells S10 and S11). The object is the CHANGE, a recorded arm less the clean record, both exact
computations: nothing is held fixed. `change_budget` carries the readout's two scale terms and, when the class selector
switches (`arm_dvec`), FM.87's three direction terms, and each declared unit's three dividends with both orderings
(`unit_dividends`, `change_lead`). `change_fan` splits one read's change (the readout along a direction, a unit's gate
or up read, a head's routing read) over every upstream component at the neuron grain with the scale's two terms
(`ChangeFan`, taken unchanged as a deciding.Fan and an across_input.Read); `head_change` is a head's node (its routing
read, its own map's three dividends along each parent, its value and key reads at the read position); `step_back_change`
steps from the readout's change down through each read's set at a declared depth (`change_sets`: FM.308 at half the
change, or the minimum set), every row's reads of a layer in one product. The banked scripts' record on Llama-3.1-8B
(A20, before this lift; the lifted code has not run there): 5,392 unit reads and 1,289 head nodes closed within 1e-14,
every route closed at the unit grain. On the planted decoder (the cells) the route is the plant's (V through W and I1;
J through head 2.0) and a decoy the clean decision's minimum sets take (I2 at W's gate) is refused. BLIND CLASS: the reads
are at the read position; a head is split for a read-position arm (its earlier keys and values are the clean run's), and
a seq arm's head refuses (`not-on-this-path`).

BLIND CLASS (the module). The store holds what the reader returned: that a read is the net's is the reader's binding (its
closure residuals are stored beside the record when the reader returns them). The store detects an alteration of its data
against the hashes it wrote, never an alteration that rewrites both (pin `digest()`). The driver's per-step re-read of only
the new carriers assumes a carrier's reads do not depend on which other carriers share the call; a reader that batches
carriers (`reads_from_record` groups a layer's carriers in one product) is then read with each step's carriers together,
once.
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import hashlib
import json
import math
import os
import time
from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence
Refusal = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Refusal', extra='optional')
q = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'q', extra='optional')
from . import across_input as X
from . import reuse_nulls as N
from . import unit_reads as R
HEADS = ('read', 'refuse', 'omit')
FLOAT_RULES = ('minimum', 'positive')
STEP_RULES = ('minimum', 'positive')

def _dyadic(v) -> tuple:
    """(ints, e): every term of the float vector v as an exact integer multiple of 2^e, e the least exponent present."""
    import numpy as np
    v = np.asarray(v, np.float64)
    if v.ndim != 1:
        raise Refusal('not-a-float-lift', f"a read's terms are one vector, not shape {v.shape}")
    if not np.all(np.isfinite(v)):
        raise Refusal('not-a-float-lift', 'a non-finite term')
    m, ex = np.frexp(v)
    mant = (m * 9007199254740992.0).astype(np.int64)
    ex = ex.astype(np.int64) - 53
    nz = mant != 0
    if not nz.any():
        return ([0] * int(v.shape[0]), 0)
    e = int(ex[nz].min())
    sh = np.where(nz, ex - e, 0)
    return ([a << s for a, s in zip(mant.tolist(), sh.tolist())], e)

def _scale(e: int) -> Fraction:
    return Fraction(2) ** e

def _ceil(x: Fraction) -> int:
    return -(-x.numerator // x.denominator)

def _prefix(v, ints, s) -> tuple:
    """(order, oriented ints in that order, their running sums): the positive oriented terms, descending, the lower index
    first in a tie (Fan.positives' order; the float order is the exact order)."""
    import numpy as np
    ov = s * np.asarray(v, np.float64)
    idx = np.nonzero(ov > 0)[0]
    order = idx[np.lexsort((idx, -ov[idx]))].tolist()
    oi = [s * ints[i] for i in order]
    return (order, oi, list(accumulate(oi)))

def _cut(M_o: Fraction, tol, e: int, pre: list) -> tuple:
    """k_star's threshold and k (None when the positives fall short), with its refusals in its order."""
    t = q(tol)
    if t < 0:
        raise Refusal('negative-tolerance', str(t))
    Nt = M_o - t
    if not Nt > 0:
        raise Refusal('threshold-nonpositive', f'tol {t} >= M {M_o}')
    k = bisect_left(pre, _ceil(Nt / _scale(e))) + 1
    return (Nt, k if k <= len(pre) else None)

def float_present(names: Sequence, v, units, rule: str, tol=0, band=0) -> tuple:
    """`across_input.present` on a read whose terms are the float vector `v` over `names` (each term the float lifted
    exactly), for rules `minimum` and `positive`: (the units in the declared exact set, status), the same refusals in the
    same order. `units` is a set (or any container) of the read's units."""
    import numpy as np
    if rule not in X.RULES:
        raise Refusal('unknown-rule', f'{rule}: one of {X.RULES}')
    if rule not in FLOAT_RULES:
        raise Refusal('not-a-float-rule', f'{rule}: the exact float path holds {FLOAT_RULES}; the owner reads the rest')
    band = q(band)
    if band < 0:
        raise Refusal('band-shape', f'band {band}')
    ints, e = _dyadic(v)
    if len(names) != len(ints):
        raise Refusal('read-shape', f'{len(names)} names for {len(ints)} terms')
    tot = sum(ints)
    sc = _scale(e)
    if abs(Fraction(tot) * sc) <= band:
        return (frozenset(), 'tie')
    s = 1 if tot > 0 else -1
    v = np.asarray(v, np.float64)
    if rule == 'positive':
        if band:
            lim = 2.0 * float(band)
            for i in np.nonzero((v != 0) & (np.abs(v) <= lim))[0].tolist():
                if names[i] in units and abs(Fraction(ints[i]) * sc) <= band:
                    return (frozenset(), 'band-tie')
        return (frozenset((names[i] for i in np.nonzero(s * v > 0)[0].tolist() if names[i] in units)), 'ok')
    order, oi, pre = _prefix(v, ints, s)
    Nt, k = _cut(Fraction(s * tot) * sc, tol, e, pre)
    if k is None:
        return (frozenset(), 'ok')
    if band:
        cut = Fraction(pre[k - 1]) * sc - Nt
        below = Nt - (Fraction(pre[k - 2]) * sc if k >= 2 else Fraction(0))
        step = Fraction(oi[k - 1] - oi[k]) * sc if k < len(oi) else None
        if cut <= band or below <= band or (step is not None and step <= band):
            return (frozenset(), 'band-tie')
    return (frozenset((names[i] for i in order[:k] if names[i] in units)), 'ok')

def float_components(names: Sequence, v, rule: str, tol=0) -> tuple:
    """`unit_reads.exact_components` on a read whose terms are the float vector `v` over `names`: every component in the
    read's declared exact set, oriented by the read's own sign (`minimum` the FM.308 prefix in its order, `positive` the
    positive terms in roster order); a tie returns ()."""
    import numpy as np
    ints, e = _dyadic(v)
    if len(names) != len(ints):
        raise Refusal('read-shape', f'{len(names)} names for {len(ints)} terms')
    tot = sum(ints)
    if tot == 0:
        return ()
    s = 1 if tot > 0 else -1
    v = np.asarray(v, np.float64)
    if rule == 'positive':
        return tuple((names[i] for i in np.nonzero(s * v > 0)[0].tolist()))
    if rule != 'minimum':
        raise Refusal('unknown-rule', f'{rule}: minimum or positive')
    order, _oi, pre = _prefix(v, ints, s)
    _Nt, k = _cut(Fraction(s * tot) * _scale(e), tol, e, pre)
    return tuple((names[i] for i in order[:k])) if k else ()

def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def _atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    with open(tmp, 'wb') as f:
        f.write(data)
    os.replace(tmp, path)

def _canon(obj) -> bytes:
    return json.dumps(obj, separators=(',', ':'), sort_keys=True).encode('utf-8')

class RecordStore:
    """Records written once per input and read back one read at a time (the module docstring). `root` is a directory
    (created); `writes` and `loads` count values files written and read."""

    def __init__(self, root):
        self.root = Path(root)
        (self.root / 'records').mkdir(parents=True, exist_ok=True)
        (self.root / 'rosters').mkdir(parents=True, exist_ok=True)
        self._rosters: dict = {}
        self._sets: dict = {}
        self._metas: dict = {}
        self.writes = 0
        self.loads = 0

    def _rdir(self, key: str) -> Path:
        return self.root / 'records' / hashlib.sha256(key.encode('utf-8')).hexdigest()[:40]

    def _put_roster(self, obj) -> str:
        b = _canon(obj)
        h = _sha(b)
        p = self.root / 'rosters' / f'{h}.json'
        if not p.exists():
            tmp = p.with_name(f'{p.name}.{os.getpid()}.tmp')
            with open(tmp, 'wb') as f:
                f.write(b)
            for _try in range(120):
                try:
                    os.replace(tmp, p)
                    break
                except PermissionError:
                    try:
                        if p.exists() and _sha(p.read_bytes()) == h:
                            tmp.unlink(missing_ok=True)
                            break
                    except PermissionError:
                        pass
                    time.sleep(0.25)
            else:
                raise Refusal('store-busy', f'roster {h[:16]}: could not be written or read for 30 s')
        return h

    def _roster(self, h: str):
        if h not in self._rosters:
            p = self.root / 'rosters' / f'{h}.json'
            if not p.exists():
                raise Refusal('record-missing', f'roster {h[:16]} is not in the store')
            b = None
            for _try in range(120):
                try:
                    b = p.read_bytes()
                    break
                except PermissionError:
                    time.sleep(0.25)
            if b is None:
                raise Refusal('store-busy', f'roster {h[:16]}: could not be read for 30 s')
            if _sha(b) != h:
                raise Refusal('record-altered', f'roster {h[:16]} does not hash to its name')
            obj = json.loads(b.decode('utf-8'))
            self._rosters[h] = tuple(obj) if isinstance(obj, list) else obj
        return self._rosters[h]

    def _meta(self, key: str):
        """The record file, read once per process and held (this instance's own writes update it)."""
        if key in self._metas:
            return self._metas[key]
        p = self._rdir(key) / 'record.json'
        if not p.exists():
            return None
        m = json.loads(p.read_text(encoding='utf-8'))
        if m.get('key') != key:
            raise Refusal('record-altered', f'the record file at {key[:16]} names another key')
        self._metas[key] = m
        return m

    def _entry(self, key: str, read: str):
        m = self._meta(key)
        if m is None:
            raise Refusal('record-missing', f'no record for {key[:16]}')
        if read not in m['reads']:
            raise Refusal('unknown-read', f"{read}: this record declares {sorted(m['reads'])}")
        return (m, m['reads'][read])

    def put(self, rec: X.Record, residuals: Mapping | None=None) -> dict:
        """Write `rec`'s reads (each values file once; a read already stored is re-checked) and, optionally, the reader's
        closure residuals (numbers only). Returns {"written": [...], "checked": [...]}."""
        import numpy as np
        if rec.answer is not None:
            try:
                json.dumps(rec.answer)
            except (TypeError, ValueError):
                raise Refusal('not-storable', f"{rec.key[:16]}: the record's answer is not JSON")
        for u, s in rec.site.items():
            if not isinstance(s, str):
                raise Refusal('not-storable', f'{u}: a site is a string here, not {type(s).__name__}')
        res = q(rec.residual)
        base = {'key': rec.key, 'partition': rec.partition, 'site': self._put_roster(dict(rec.site)), 'switches': None if rec.switches is None else sorted(rec.switches), 'residual': f'{res.numerator}/{res.denominator}', 'answer': rec.answer}
        meta = self._meta(rec.key)
        if meta is None:
            meta = dict(base, reads={}, residuals={})
        else:
            meta = json.loads(json.dumps(meta))
            for k_, v_ in base.items():
                if meta[k_] != v_:
                    raise Refusal('record-differs', f"{rec.key[:16]}: its {k_} differs from the stored record's")
        rdir = self._rdir(rec.key)
        rdir.mkdir(parents=True, exist_ok=True)
        out = {'written': [], 'checked': []}
        for name, r in rec.reads.items():
            if r.competitors or r.label_corner is not None:
                raise Refusal('not-storable', f"{name}: a categorical read's competitor fans and served-label corner are not stored")
            fl = []
            for v in r.fan.values:
                f = float(v)
                if f.as_integer_ratio() != (v.numerator, v.denominator):
                    raise Refusal('not-a-float-lift', f'{name}: a term {v} is not a float lifted exactly')
                fl.append(f)
            b = np.asarray(fl, '<f8').tobytes()
            h = _sha(b)
            entry = {'quantity': r.quantity, 'component': r.component, 'direction': r.direction, 'names': self._put_roster(list(r.fan.names)), 'units': self._put_roster(list(r.units)), 'values': h, 'n': len(fl), 'corner_dropped': r.corner is not None}
            if name in meta['reads']:
                old = meta['reads'][name]
                if any((old[k_] != entry[k_] for k_ in ('quantity', 'component', 'direction', 'names', 'units', 'values'))):
                    raise Refusal('record-differs', f'{rec.key[:16]} read {name}: the re-read does not tie the stored read')
                out['checked'].append(name)
                continue
            p = rdir / f'{h}.f64'
            if not p.exists():
                _atomic(p, b)
                self.writes += 1
            meta['reads'][name] = entry
            out['written'].append(name)
        for k_, v_ in (residuals or {}).items():
            if isinstance(v_, (int, float)) and (not isinstance(v_, bool)) and (str(k_) not in meta['residuals']):
                meta['residuals'][str(k_)] = float(v_)
        _atomic(rdir / 'record.json', json.dumps(meta, sort_keys=True).encode('utf-8'))
        self._metas[rec.key] = meta
        return out

    def keys(self) -> tuple:
        out = []
        for d in sorted((self.root / 'records').iterdir()):
            p = d / 'record.json'
            if p.exists():
                out.append(json.loads(p.read_text(encoding='utf-8'))['key'])
        return tuple(sorted(out))

    def has(self, key: str, read: str | None=None) -> bool:
        m = self._meta(key)
        return m is not None and (read is None or read in m['reads'])

    def reads_of(self, key: str) -> tuple:
        m = self._meta(key)
        if m is None:
            raise Refusal('record-missing', f'no record for {key[:16]}')
        return tuple(sorted(m['reads']))

    def partition_of(self, key: str) -> str:
        m = self._meta(key)
        if m is None:
            raise Refusal('record-missing', f'no record for {key[:16]}')
        return m['partition']

    def site_of(self, key: str) -> Mapping:
        m = self._meta(key)
        if m is None:
            raise Refusal('record-missing', f'no record for {key[:16]}')
        return self._roster(m['site'])

    def units_of(self, key: str, read: str) -> tuple:
        _m, e = self._entry(key, read)
        return self._roster(e['units'])

    def unit_set(self, key: str, read: str) -> frozenset:
        _m, e = self._entry(key, read)
        if e['units'] not in self._sets:
            self._sets[e['units']] = frozenset(self._roster(e['units']))
        return self._sets[e['units']]

    def row(self, key: str, read: str) -> tuple:
        """(names, the float64 terms, units) of one read, its values file checked against the sha256 written at its
        write (`record-altered`)."""
        import numpy as np
        _m, e = self._entry(key, read)
        p = self._rdir(key) / f"{e['values']}.f64"
        if not p.exists():
            raise Refusal('record-missing', f'{key[:16]} read {read}: its values file is missing')
        b = p.read_bytes()
        if _sha(b) != e['values']:
            raise Refusal('record-altered', f'{key[:16]} read {read}: its values file does not hash to the sha256 written at its write')
        v = np.frombuffer(b, '<f8')
        names = self._roster(e['names'])
        if len(names) != v.shape[0] or e['n'] != v.shape[0]:
            raise Refusal('record-altered', f'{key[:16]} read {read}: {v.shape[0]} terms for {len(names)} names')
        self.loads += 1
        return (names, v, self._roster(e['units']))

    def read(self, key: str, name: str) -> X.Read:
        """One read as the owner's object: its fan over its roster, every term lifted exactly; no corner."""
        from .deciding import Fan
        names, v, units = self.row(key, name)
        _m, e = self._entry(key, name)
        fan = Fan(tuple(names), tuple((Fraction(x) for x in v.tolist())))
        return X.Read(name, e['quantity'], e['component'], e['direction'], fan, tuple(units))

    def record(self, key: str, reads: Iterable[str] | None=None) -> X.Record:
        """The record with the named reads (default every stored read), its full site, partition, switches, answer and
        residual."""
        m = self._meta(key)
        if m is None:
            raise Refusal('record-missing', f'no record for {key[:16]}')
        names = sorted(m['reads']) if reads is None else list(reads)
        rd = {n: self.read(key, n) for n in names}
        sw = None if m['switches'] is None else frozenset(m['switches'])
        return X.Record(key, rd, self._roster(m['site']), m['partition'], sw, m['answer'], Fraction(m['residual']))

    def forget(self, key: str | None=None) -> None:
        """Drop the record files this instance holds (every one, or `key`'s), so its next read sees what another
        process wrote (a pooled read step)."""
        if key is None:
            self._metas.clear()
        else:
            self._metas.pop(key, None)

    def components(self, key: str, read: str, rule: str='minimum') -> tuple:
        """(`float_components` of one read at tolerance 0, whether its total is exactly zero). The values file is
        checked against its sha256 at every call (`row`); the result is kept beside it in a file named by that sha256
        (a values file never changes once written), its body hashed at its write and checked at its read
        (`record-altered`). At tolerance 0 a read's set is empty exactly when its total is zero, under either rule."""
        if rule not in FLOAT_RULES:
            raise Refusal('not-a-float-rule', f'{rule}: one of {FLOAT_RULES}')
        _m, e = self._entry(key, read)
        names, v, _u = self.row(key, read)
        p = self._rdir(key) / f"{e['values']}.{rule}.comp.json"
        if p.exists():
            body = json.loads(p.read_text(encoding='utf-8'))
            if body.get('values') != e['values'] or body.get('rule') != rule or _sha(_canon([body.get('components'), body.get('tie')])) != body.get('sha256'):
                raise Refusal('record-altered', f'{key[:16]} read {read}: its cached exact set does not hash to the sha256 written at its write')
            return (tuple(body['components']), bool(body['tie']))
        comps = float_components(names, v, rule)
        tie = len(comps) == 0
        body = {'values': e['values'], 'rule': rule, 'components': list(comps), 'tie': tie, 'sha256': _sha(_canon([list(comps), tie]))}
        _atomic(p, json.dumps(body).encode('utf-8'))
        return (comps, tie)

    def present_exact(self, key: str, read: str, rule: str) -> tuple:
        """`across_input.present` at tolerance 0 and band 0 for rules minimum and positive, from `components`:
        (the read's units in its exact set, "ok"), or (frozenset(), "tie") where the total is zero."""
        comps, tie = self.components(key, read, rule)
        if tie:
            return (frozenset(), 'tie')
        us = self.unit_set(key, read)
        return (frozenset((c for c in comps if c in us)), 'ok')

    def residuals(self, key: str) -> dict:
        m = self._meta(key)
        if m is None:
            raise Refusal('record-missing', f'no record for {key[:16]}')
        return dict(m['residuals'])

    def digest(self) -> str:
        """sha256 over every record file (by key order): what a caller pins to detect a rewrite of data and hashes both."""
        h = hashlib.sha256()
        for k in self.keys():
            h.update(k.encode('utf-8') + b'\x00' + (self._rdir(k) / 'record.json').read_bytes() + b'\x00')
        return h.hexdigest()

def stored_presence(source, family: X.Family, rule: str, read: str, tol=0, band=0) -> X.Presence:
    """`across_input.presence` with the family's records read from `source` one at a time (the module docstring)."""
    for key in family.keys:
        if not source.has(key):
            raise Refusal('record-missing', f'{family.name}: no record for {key[:16]}')
        p = source.partition_of(key)
        if p != family.partition:
            raise Refusal('partition-mismatch', f'{key[:16]} was evaluated under {p!r}, the family declares {family.partition!r}')
    first = family.keys[0]
    u0 = source.units_of(first, read)
    units = tuple(sorted(u0))
    site0 = source.site_of(first)
    site = {u: site0[u] for u in units}
    for key in family.keys[1:]:
        uk = source.units_of(key, read)
        if uk is not u0 and tuple(sorted(uk)) != units:
            raise Refusal('unit-roster-differs', 'every record of a family names the same units at the same sites')
        sk = source.site_of(key)
        if sk is not site0 and any((sk[u] != site[u] for u in units)):
            raise Refusal('unit-roster-differs', 'every record of a family names the same units at the same sites')
    index = {u: i for i, u in enumerate(units)}
    rows, kept, ties = ([], [], [])
    for key in family.keys:
        if rule in FLOAT_RULES and q(tol) == 0 and (q(band) == 0) and hasattr(source, 'present_exact'):
            s, status = source.present_exact(key, read, rule)
        elif rule in FLOAT_RULES:
            names, v, _us = source.row(key, read)
            s, status = float_present(names, v, source.unit_set(key, read), rule, tol, band)
        else:
            s, status = X.present(source.record(key, (read,)), rule, read, tol, band)
        if status == 'ok':
            rows.append(frozenset((index[u] for u in s)))
            kept.append(key)
        else:
            ties.append((key, status))
    return X.Presence(family, rule, read, q(tol), q(band), units, site, tuple(rows), tuple(kept), tuple(ties))

@dataclass(frozen=True)
class StoredStep:
    """One step of `step_back_stored`: `unit_reads.Step`'s fields, the head carriers left out under heads="omit"
    ((unit name, rows), ...), and the carriers the stage cap left unread ((unit name, rows), ...)."""
    depth: int
    from_reads: tuple
    carriers: tuple
    rows: tuple
    nominations: tuple
    heads_left_out: tuple = ()
    unread: tuple = ()

    def as_step(self) -> R.Step:
        return R.Step(self.depth, self.from_reads, self.carriers, self.rows, self.nominations)

@dataclass(frozen=True)
class StageCap:
    """THE STAGE CAP, in the driver's code (A19, lane ABL19; NOM18's section 7 rule lifted). Before a step reads its new
    carriers, `price(carriers, history)` projects the seconds that reading them on the family costs (`history`: the
    measured (carriers read, seconds) of every earlier read stage of this run, the readout's first, across resumed calls).
    When the projection passes what is left of `budget_s` (the cap's seconds less the seconds the earlier STEPS took; the
    readout's stage is not charged), the step reads the longest prefix of its carriers in `order` whose projection fits
    and lists the rest unread (`StoredStep.unread`); a carrier left unread is never declared at a later step. The cut is
    made once, at the step's start, and kept in the store's steps file: a resumed call reads the same carriers.
    `order`: "recurrence" (rows descending, then layer ascending, then index ascending: NOM18's) or a callable
    key(unit name, rows)."""
    budget_s: float
    price: Callable
    order: object = 'recurrence'

def _unit_order(nm: str) -> tuple:
    if nm.startswith('w.h.'):
        L, hh = (int(t) for t in nm.split('.')[2:4])
        return (L, hh)
    return R._neuron(nm)

def _cap_cut(new: list, counts: Mapping, cap: StageCap, history: list, spent: float) -> tuple:
    """(the carriers read, in their declared order; the unread ((unit, rows), ...) in the cap's order)."""
    names = [R._carrier_unit(c) for c in new]
    if cap.order == 'recurrence':
        key = lambda i: (-counts[names[i]],) + _unit_order(names[i])
    elif callable(cap.order):
        key = lambda i: cap.order(names[i], counts[names[i]])
    else:
        raise Refusal('unknown-order', f"{cap.order!r}: 'recurrence' or a callable key(unit, rows)")
    idx = sorted(range(len(new)), key=key)
    left = float(cap.budget_s) - float(spent)
    hist = tuple((tuple(h) for h in history))
    n = len(idx)
    while n > 0 and float(cap.price(tuple((new[i] for i in idx[:n])), hist)) > left:
        n -= 1
    keep = sorted(idx[:n])
    return ([new[i] for i in keep], tuple(((names[i], counts[names[i]]) for i in idx[n:])))

def serial_read_step(make_reader: Callable, carriers: Sequence, inputs: Sequence, keys: Sequence, store: RecordStore, partition: str, deadline: float | None=None, per_input_s: float | None=None) -> bool:
    """The driver's default read of one stage: one input at a time, each record written to the store and dropped before
    the next input is read. With a `deadline` (time.time() seconds) no input is started that its estimate (the slowest
    input of this call so far, or `per_input_s`) would carry past it; returns False when it stopped early. A caller's
    own `read_step` (a process pool) has this signature and the same duty: every input it is given ends with its record
    in the store, written by `RecordStore.put` (the driver checks the store after it returns)."""
    reader = make_reader(tuple(carriers))
    worst = float(per_input_s or 0.0)
    for x, k in zip(inputs, keys):
        if deadline is not None and time.time() + worst > deadline:
            return False
        t = time.time()
        out = reader(x)
        rec, res = out if isinstance(out, tuple) else (out, None)
        if rec.key != k:
            raise Refusal('record-key', f"the reader's record key {rec.key[:16]} is not the input's key {k[:16]}")
        if rec.partition != partition:
            raise Refusal('partition-mismatch', f'{k[:16]} was evaluated under {rec.partition!r}, the family declares {partition!r}')
        store.put(rec, res)
        del out, rec, res
        worst = max(worst, time.time() - t)
    return True

def _steps_file(store: RecordStore, fam: X.Family) -> Path:
    return store.root / 'steps' / f'{fam.seal[:40]}.json'

def _reads_digest(store: RecordStore, fam: X.Family, reads: Sequence) -> str:
    h = hashlib.sha256()
    for k in fam.keys:
        m = store._meta(k)
        for rd in reads:
            h.update(_canon([k, rd, m['reads'][rd]['values']]))
    return h.hexdigest()

def step_back_stored(make_reader: Callable, discovery_inputs: Sequence, partition: str, store: RecordStore, *, rule: str, nominate_rule: str, heads: str, min_rows=1, null: str='one-margin', alpha=Fraction(1, 20), stop: tuple=('exhausted',), max_depth: int=6, family_name: str='stepping-discovery', key: Callable=X.input_key, cap: StageCap | None=None, read_step: Callable | None=None, deadline: float | None=None, per_input_s: float | None=None, count: str='rows') -> tuple:
    """THE STEPPING DRIVER WITH ITS RECORDS ON DISK (the module docstring). `make_reader(carriers)` returns a reader
    (input -> across_input.Record, or (Record, its residuals)); the record's key must be `key(input)` and its partition
    the declared one. `rule` (stepping: minimum or positive), `nominate_rule` (one of across_input.RULES) and `heads`
    (read, refuse or omit) have no default. `min_rows` is one count for every step or a tuple, one a step (the last
    repeating). Returns (the steps, the family); the records are in `store`.

    THE COUNT (A19, lanes ABL19 and FIX19): `count="rows"` (the default) counts the discovery rows on which the unit is
    in at least one current read's exact set (A18's ruling 6, "recurrence counted by prompt"), `unit_reads.step_back`'s
    rule since A19 (lane FIX19). `count="incidences"` is the pre-A19 rule, kept for the record: a unit counted once for
    every (read, row) of the current step whose exact set holds it, so a unit in two reads' sets on one row counts twice
    although the owner's docstring said "rows" (lane ABL19 found it). At depth 1 (the readout alone) the two are the same.

    RESUMABLE IN PARTS (A19, lane ABL19): an input whose record already holds a stage's reads is not read again; each
    step's declaration (its carriers, the cap's cut), its nominations and every stage's measured seconds are kept in the
    store's steps file, so a call stopped by its `deadline` (a typed refusal, `call-budget`, raised once the inputs it
    reached are written) is resumed by calling again on the same store, and a resumed call re-derives every step from the
    stored reads and refuses (`steps-differ`) where they declare other carriers than the file. `read_step` replaces the
    default `serial_read_step` (the same signature: a process pool writing each input's record into the store). `cap`
    is the stage cap (`StageCap`)."""
    if stop[0] not in R.STOPS or (stop[0] == 'depth' and (len(stop) != 2 or int(stop[1]) < 1)):
        raise Refusal('unknown-stop', f"{stop}: ('exhausted',) or ('depth', d >= 1)")
    if rule not in STEP_RULES:
        raise Refusal('unknown-rule', f'stepping rule {rule}: one of {STEP_RULES}')
    if nominate_rule not in X.RULES:
        raise Refusal('unknown-rule', f'nomination rule {nominate_rule}: one of {X.RULES}')
    if heads not in HEADS:
        raise Refusal('unknown-heads', f'{heads}: one of {HEADS}')
    mr = (min_rows,) if isinstance(min_rows, int) and (not isinstance(min_rows, bool)) else tuple(min_rows)
    if not mr or any((isinstance(m, bool) or not isinstance(m, int) or m < 1 for m in mr)):
        raise Refusal('min-rows-shape', f'min_rows {min_rows!r}: a positive int, or a tuple of them (one a step)')
    if count not in ('incidences', 'rows'):
        raise Refusal('unknown-count', f"{count}: 'rows' (step_back's rule) or 'incidences' (the pre-A19 rule)")
    if cap is not None and (not isinstance(cap, StageCap)):
        raise Refusal('cap-shape', f'{cap!r}: a StageCap')
    limit = min(max_depth, int(stop[1])) if stop[0] == 'depth' else max_depth
    inputs = list(discovery_inputs)
    keys = [key(x) for x in inputs]
    fam = X.declare(family_name, keys, partition)
    reader_step = serial_read_step if read_step is None else read_step
    header = {'family': fam.name, 'seal': fam.seal, 'rule': rule, 'nominate_rule': nominate_rule, 'heads': heads, 'min_rows': list(mr), 'null': null, 'alpha': str(Fraction(alpha)), 'count': count}
    sf = _steps_file(store, fam)
    if sf.exists():
        state = json.loads(sf.read_text(encoding='utf-8'))
        if state.get('header') != header:
            raise Refusal('steps-differ', f"{fam.name}: the store's steps file was written under {state.get('header')}")
    else:
        state = {'header': header, 'history': [[0, 0.0]], 'steps': {}}

    def persist():
        sf.parent.mkdir(parents=True, exist_ok=True)
        _atomic(sf, json.dumps(state, sort_keys=True, indent=1).encode('utf-8'))

    def read_all(carriers, stage):
        need_reads = ['readout'] if not carriers else [r for c in carriers for r in ([f'{c.name}.route'] if isinstance(c, R.HeadCarrier) else [f'{c.name}.gate.pre', f'{c.name}.up.pre'])]
        todo = [(x, k) for x, k in zip(inputs, keys) if not all((store.has(k, rd) for rd in need_reads))]
        t0 = time.time()
        ok = True
        if todo:
            ok = reader_step(make_reader, tuple(carriers), [x for x, _ in todo], [k for _, k in todo], store, partition, deadline, per_input_s)
        store.forget()
        state['history'][stage][1] += time.time() - t0
        persist()
        missing = [k for k in keys if not all((store.has(k, rd) for rd in need_reads))]
        if missing:
            if ok is False or (deadline is not None and time.time() >= deadline):
                raise Refusal('call-budget', f'stage {stage}: {len(missing)} of {len(keys)} inputs still to read; the records written are kept: call again on the same store')
            raise Refusal('read-incomplete', f'stage {stage}: the read step left {len(missing)} inputs unread')
        for k in keys:
            if store.partition_of(k) != partition:
                raise Refusal('partition-mismatch', f'{k[:16]} was evaluated under {store.partition_of(k)!r}, the family declares {partition!r}')
    read_all((), 0)
    frontier, seen, steps = (['readout'], set(), [])
    for depth in range(1, limit + 1):
        m_d = mr[min(depth - 1, len(mr) - 1)]
        counts: dict = {}
        for k in fam.keys:
            here = []
            for rd in frontier:
                comps, _tie = store.components(k, rd, rule)
                here += [nm for nm in comps if nm.startswith('n') and '.' in nm or nm.startswith('w.h.')]
            for nm in set(here) if count == 'rows' else here:
                counts[nm] = counts.get(nm, 0) + 1
        new, left, refused = ([], [], [])
        for nm in sorted(counts):
            if counts[nm] < m_d or nm in seen:
                continue
            seen.add(nm)
            if nm.startswith('w.h.'):
                L, hh = (int(t) for t in nm.split('.')[2:4])
                if L == 0:
                    continue
                if heads == 'read':
                    new.append(R.HeadCarrier(f'H{L}_{hh}', L, hh))
                elif heads == 'refuse':
                    refused.append(nm)
                else:
                    left.append((nm, counts[nm]))
            else:
                L, j = R._neuron(nm)
                new.append(R.MlpCarrier(f'c{L}_{j}', L, (j,), raw=True))
        if refused:
            raise Refusal('head-carrier', f"step {depth}: {len(refused)} head(s) in the exact sets on at least {m_d} row(s) ({', '.join(refused[:6])}{(', ...' if len(refused) > 6 else '')}), and the caller declared heads='refuse': a head's routing margin is not read on this path")
        if not new:
            if left:
                steps.append(StoredStep(depth, tuple(frontier), (), (), (), tuple(left)))
            break
        declared = [R._carrier_unit(c) for c in new]
        rec_d = state['steps'].get(str(depth))
        if rec_d is None:
            unread = ()
            if cap is not None:
                spent = sum((float(s) for _n, s in state['history'][1:]))
                new, unread = _cap_cut(new, counts, cap, state['history'], spent)
            rec_d = {'from_reads': list(frontier), 'declared': declared, 'left': [list(t) for t in left], 'units': [R._carrier_unit(c) for c in new], 'unread': [list(t) for t in unread], 'nominations': None, 'reads_digest': None}
            state['steps'][str(depth)] = rec_d
            state['history'].append([len(new), 0.0])
            persist()
        else:
            if rec_d['from_reads'] != list(frontier) or rec_d['declared'] != declared or rec_d['left'] != [list(t) for t in left]:
                raise Refusal('steps-differ', f'step {depth}: the stored reads declare other carriers than the steps file holds')
            keep = set(rec_d['units'])
            new = [c for c in new if R._carrier_unit(c) in keep]
            unread = tuple(((u, int(r_)) for u, r_ in rec_d['unread']))
        read_all(new, depth)
        reads = []
        for c in new:
            reads += [f'{c.name}.route'] if isinstance(c, R.HeadCarrier) else [f'{c.name}.gate.pre', f'{c.name}.up.pre']
        dig = _reads_digest(store, fam, reads)
        if rec_d['nominations'] is not None and rec_d['reads_digest'] == dig:
            noms = tuple(((rd, frozenset(u), r_) for rd, u, r_ in rec_d['nominations']))
        else:
            noms = []
            for rd in reads:
                pres = stored_presence(store, fam, nominate_rule, rd)
                try:
                    run = X.nominate(pres, alpha, null)
                except Refusal as e:
                    if e.code != 'level-unreachable':
                        raise
                    continue
                noms += [(rd, n.units, n.rule) for n in run.nominations]
            noms = tuple(noms)
            rec_d['nominations'] = [[rd, sorted(u), r_] for rd, u, r_ in noms]
            rec_d['reads_digest'] = dig
            persist()
        units_new = {R._carrier_unit(c) for c in new}
        steps.append(StoredStep(depth, tuple(frontier), tuple((c.name for c in new)), tuple((counts[n] for n in sorted(counts) if n in units_new)), noms, tuple(left), unread))
        frontier = reads
    return (tuple(steps), fam)

def silu(x: float) -> float:
    """x / (1 + exp(-x)) in float; its limit -0.0 where exp(-x) overflows."""
    try:
        return x / (1.0 + math.exp(-x))
    except OverflowError:
        return -0.0

def terminal_coefficient(down_col, gamma_f, x_f, eps: float, dvec) -> float:
    """phi_k, a neuron's terminal fan coefficient at the clean final scale (A18's forecast form):
    < w_down,k (.) gamma_f / sigma, U[target] - U[foil] >, sigma = sqrt(mean(x_f^2) + eps) at the read position."""
    import numpy as np
    x_f = np.asarray(x_f, np.float64)
    sig = math.sqrt(float((x_f * x_f).mean()) + eps)
    return float(np.asarray(down_col, np.float64) * (np.asarray(gamma_f, np.float64) / sig) @ np.asarray(dvec, np.float64))

@dataclass(frozen=True)
class CarrierAccount:
    """A declared carrier k's account at one input: `phi` its terminal coefficient, `act` its realized activation a_k,
    `gate` and `up` its gate and up input reads' quantities g_k and v_k, `gate_terms` and `up_terms` those reads' terms by
    source name (floats)."""
    name: str
    phi: float
    act: float
    gate: float
    up: float
    gate_terms: Mapping
    up_terms: Mapping

@dataclass(frozen=True)
class Forecast:
    """The account's forecast for one part at one input: the clean margin, the forecast margin, the part's direct readout
    sum, the sum through the carriers, per carrier (name, g_k(G), v_k(G), phi_k (a_k - SiLU(g_k - g_k(G))(v_k - v_k(G)))),
    and whether it forecasts a reversal of the margin's sign."""
    margin: float
    forecast: float
    direct: float
    via: float
    per_carrier: tuple
    reversed: bool

def removal_forecast(margin: float, direct_terms: Mapping, carriers: Sequence[CarrierAccount], part: Iterable) -> Forecast:
    """THE REMOVAL FORECAST FROM THE ACCOUNT (the module docstring, with its blind class): M_fc = M - c(G) - sum_k phi_k
    [a_k - SiLU(g_k - g_k(G)) (v_k - v_k(G))], the sums over G by math.fsum, the carriers in the declared order. IT STEPS
    ONLY THROUGH THE UNITS THE DECLARED READS STEP THROUGH: G's effect through any unit or head not declared between G and
    the readout, through one carrier into another, through the normalizers' scale, a head's key or value, or another
    position, is not in it (A18: 4 reversals forecast where the removal made 37). Refuses an empty part, a repeated member
    and a member that is not a source of the readout read or of a carrier's reads."""
    P = [str(u) for u in part]
    if not P:
        raise Refusal('empty-part', 'a part holds at least one unit')
    if len(set(P)) != len(P):
        raise Refusal('duplicate-unit', 'a part lists a member twice')
    for u in P:
        if u not in direct_terms:
            raise Refusal('unknown-unit', f'{u}: not a component of the readout read')
    cP = math.fsum((float(direct_terms[u]) for u in P))
    via, det = (0.0, [])
    for c in carriers:
        for u in P:
            if u not in c.gate_terms or u not in c.up_terms:
                raise Refusal('unknown-unit', f"{u}: not a source of {c.name}'s input reads")
        gP = math.fsum((float(c.gate_terms[u]) for u in P))
        vP = math.fsum((float(c.up_terms[u]) for u in P))
        a2 = silu(c.gate - gP) * (c.up - vP)
        d = c.phi * (c.act - a2)
        via += d
        det.append((c.name, gP, vP, d))
    Mfc = margin - cP - via
    return Forecast(float(margin), Mfc, cP, via, tuple(det), (Mfc > 0) != (margin > 0))

def recurrence_tail(a: int, n1: int, c: int, n2: int) -> Fraction:
    """The one-sided Fisher exact tail P(X >= a): X the count on the first sample of n1 rows, given a + c presences in
    n1 + n2 rows (hypergeometric). The owner's closed form `reuse_nulls.hypergeometric_tail(n1 + n2, n1, a + c, a)`."""
    for nm, val in (('a', a), ('n1', n1), ('c', c), ('n2', n2)):
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise Refusal('count-shape', f'{nm} = {val!r}: a count is a non-negative int')
    if a > n1 or c > n2:
        raise Refusal('count-shape', f'a = {a} of n1 = {n1}, c = {c} of n2 = {n2}')
    return N.hypergeometric_tail(n1 + n2, n1, a + c, a)

@dataclass(frozen=True)
class UnitRecurrence:
    """One unit's counts ((family, count, rows), ...: the discovery family first), its tail against each control
    ((control, tail), ...) and its class: SPECIFIC, PARTIAL vs <controls>, GENERAL, or "not recurrent"."""
    unit: str
    counts: tuple
    tails: tuple
    cls: str

@dataclass(frozen=True)
class Recurrence:
    """The recurrence test at one read under one rule: the recurrent units (count >= floor on the discovery family), the
    level alpha / |REC|, the SPECIFIC, PARTIAL and GENERAL sets among them, and every unit reported."""
    read: str
    rule: str
    discovery: str
    controls: tuple
    rows: tuple
    floor: int
    alpha: Fraction
    level: Fraction | None
    recurrent: tuple
    specific: tuple
    partial: tuple
    general: tuple
    units: Mapping

def recurrence(discovery: X.Presence, controls: Sequence[X.Presence], *, floor: int, alpha=Fraction(1, 20), also: Iterable=()) -> Recurrence:
    """THE RECURRENCE TEST (the module docstring). `floor` (no default) is the discovery count from which a unit is
    recurrent; `also` names units to report beside the recurrent ones (each with its tails, class "not recurrent" when
    under the floor). Refuses controls that are not disjoint from the discovery family, a partition, read, rule or unit
    roster that differs, and repeated family names."""
    alpha = Fraction(alpha)
    if not 0 < alpha < 1:
        raise Refusal('level-shape', f'alpha = {alpha}')
    if isinstance(floor, bool) or not isinstance(floor, int) or floor < 1:
        raise Refusal('floor-shape', f'floor = {floor!r}: a positive int')
    if not controls:
        raise Refusal('no-control', 'the test reads recurrence against at least one control family')
    names = [c.family.name for c in controls]
    if len(set(names)) != len(names) or discovery.family.name in names:
        raise Refusal('family-duplicate', 'the discovery and control families carry distinct names')
    for c in controls:
        X.check_split(discovery.family, c.family)
        if c.read != discovery.read or c.rule != discovery.rule or c.tol != discovery.tol or (c.band != discovery.band):
            raise Refusal('read-differs', f'{c.family.name}: read {c.read} rule {c.rule} against {discovery.read} {discovery.rule}')
        if c.units != discovery.units:
            raise Refusal('unit-roster-differs', f'{c.family.name}: the control names other units')
    fD, nD = (discovery.frequency(), len(discovery.rows))
    fC = [(c.family.name, c.frequency(), len(c.rows)) for c in controls]
    also = [str(u) for u in also]
    for u in also:
        if u not in fD:
            raise Refusal('unknown-unit', f'{u}: not a unit of read {discovery.read}')
    REC = tuple(sorted((u for u, k in fD.items() if k >= floor)))
    level = alpha / len(REC) if REC else None
    out = {}
    for u in sorted(set(REC) | set(also)):
        a = fD[u]
        tails = tuple(((nm, recurrence_tail(a, nD, f[u], n)) for nm, f, n in fC))
        if u in REC:
            sig = [nm for nm, p in tails if p <= level]
            cls = 'SPECIFIC' if len(sig) == len(tails) else 'PARTIAL vs ' + ', '.join(sig) if sig else 'GENERAL'
        else:
            cls = 'not recurrent'
        out[u] = UnitRecurrence(u, ((discovery.family.name, a, nD),) + tuple(((nm, f[u], n) for nm, f, n in fC)), tails, cls)
    return Recurrence(discovery.read, discovery.rule, discovery.family.name, tuple(names), ((discovery.family.name, nD),) + tuple(((nm, n) for nm, _f, n in fC)), floor, alpha, level, REC, tuple((u for u in REC if out[u].cls == 'SPECIFIC')), tuple((u for u in REC if out[u].cls.startswith('PARTIAL'))), tuple((u for u in REC if out[u].cls == 'GENERAL')), out)
STREAM_PARTITION = 'layer-outer executor, clean record'
MLP_TENSORS = ('model.layers.*.mlp.gate_proj.weight', 'model.layers.*.mlp.up_proj.weight', 'model.layers.*.mlp.down_proj.weight')

def stream_reader(load: Callable, get: Callable, cfg: Mapping, *, target_foil: Callable, key: Callable=X.input_key, partition: str=STREAM_PARTITION, ids: Callable | None=None, rows_of: Callable | None=None, unembed_rows: Callable | None=None, unit_layers: Iterable[int] | None=None) -> Callable:
    """A `make_reader` for `step_back_stored` over the streamed executor's clean records (LIFT19's flag):
    `make_reader(carriers)` returns a reader x -> (Record, residuals) that loads x's clean record of
    `backends.llama_stream.LayerOuterExecutor.run(..., record_clean=True)` (`load(x)`, the caller's: a banked record read
    from disk), takes its class pair (`target_foil(x)` -> (v*, c*)) and calls the owner `unit_reads.reads_from_record`
    with the record key `key(x)`, the declared partition and the raw reads only (no allocation arm). With `ids` (x -> the
    prompt's token ids) a record whose length or read position is not the prompt's is refused (`record-length`). A head
    carrier is read by the owner from the executor's record of its declared block (A20, lane HEADS20): the banked records
    must have been made with `"heads"` covering every block a head may be declared at (the driver declares heads after
    reading). On a record made without them the owner refuses (`not-on-this-path`), and the driver declares
    heads="omit" or "refuse". It passes no `qkv_bias`: a model with q, k, v biases fails the owner's pattern tie."""

    def make_reader(carriers):
        cs = tuple(carriers)

        def read(x):
            rec_out = load(x)
            if ids is not None:
                n = len(list(ids(x)))
                if int(rec_out['n']) != n or int(rec_out['p']) != n - 1:
                    raise Refusal('record-length', f"{key(x)[:16]}: a record of {rec_out['n']} positions read at {rec_out['p']} for a prompt of {n} tokens")
            t, f = target_foil(x)
            return R.reads_from_record(rec_out, get, cfg, int(t), int(f), cs, key=key(x), partition=partition, unit_layers=unit_layers, arms=(), unembed_rows=unembed_rows, rows_of=rows_of)
        return read
    return make_reader

class CachedGetter:
    """THE WEIGHT GETTER THROUGH THE STORE'S CACHE (LIFT19's flag): `get(name)`, `rows_of(L)` (layer L's down rows,
    [d_ff, D]) and `unembed_rows(ids)`, the three callables `reads_from_record` and `step_account` take, over a
    `streaming.SafetensorsStore` opened with a cache whose patterns cover what is read (`SMALL_TENSORS + MLP_TENSORS`).
    Each tensor is checked block by block (the store's `get`) at its FIRST read in this process and then held as its
    verified read-only map, so an item that touches a matrix several times hashes it once (a 470 MB matrix about 0.18 s);
    `end_check()` re-checks every block of every tensor served and refuses (`cache-altered`) when one changed, or when a
    hash file differs from the bytes read at first use; it returns each hash file's sha256 for the run's manifest.
    `strict` (the default) refuses a tensor no cache pattern covers (`not-cached`): such a read maps a whole 5 GB shard,
    charged to the process (A18). BLIND CLASS: the store's: a block and its hash file rewritten together are caught only
    against a pin of the hash files' digests (what `end_check` returns), and a change made and undone between the first
    read and the end check is not seen."""

    def __init__(self, store, strict: bool=True):
        if getattr(store, 'cache', None) is None:
            raise Refusal('no-cache', 'the getter reads through a SafetensorsStore opened with a cache directory')
        self.store, self.strict = (store, bool(strict))
        self._held: dict = {}
        self._meta_sha: dict = {}
        self.first_reads = 0
        self.calls = 0

    def __call__(self, name: str):
        self.calls += 1
        if name in self._held:
            return self._held[name]
        if not self.store.is_cached(name):
            if self.strict:
                raise Refusal('not-cached', f'{name}: no cache pattern covers it (a shard read maps a whole shard)')
            return self.store.get(name)
        a = self.store.get(name)
        _npy, meta = self.store._cache_paths(name)
        self._meta_sha[name] = _sha(meta.read_bytes())
        self._held[name] = a
        self.first_reads += 1
        return a

    def rows_of(self, L: int):
        return self(f'model.layers.{int(L)}.mlp.down_proj.weight').T

    def unembed_rows(self, ids):
        name = 'lm_head.weight' if 'lm_head.weight' in self.store.files else 'model.embed_tokens.weight'
        if self.strict and (not self.store.is_cached(name)):
            raise Refusal('not-cached', f'{name}: no cache pattern covers it')
        return self.store.rows(name, ids)

    def end_check(self) -> dict:
        """Every tensor served re-checked block by block against its hash file; {name: the hash file's sha256}."""
        import numpy as np
        out = {}
        for name in sorted(self._held):
            _npy, meta = self.store._cache_paths(name)
            if _sha(meta.read_bytes()) != self._meta_sha[name]:
                raise Refusal('cache-altered', f'{name}: its hash file changed since its first read in this process')
            mm, m = self.store._cache_open(name)
            self.store._cache_check(mm, m, range(len(m['blocks'])))
            held = self._held[name]
            if not isinstance(held, np.memmap) and (not np.array_equal(held, mm)):
                raise Refusal('cache-altered', f'{name}: the copy served differs from the cache file')
            del mm
            out[name] = self._meta_sha[name]
        return out

@dataclass(frozen=True, eq=False)
class UnitState:
    """One declared unit's account at one input (`step_account`): its layer; its realized activation, gate and up
    pre-activations (recomputed from the record's branch input and the weights, tied to the record's activation); the
    coefficient of each declared upstream source's activation in its gate and up reads at the held normalizer (UIR.1:
    that source's term in the read is its activation times the coefficient); its gain-free gate and up columns
    R^g[:, j], R^u[:, j] (the recomputed-normalizer form reads them)."""
    name: str
    layer: int
    act: float
    gate: float
    up: float
    gate_coef: Mapping
    up_coef: Mapping
    rg: object
    ru: object

@dataclass(frozen=True, eq=False)
class StepAccount:
    """The stepped account of one input at its read position (`step_account`): the readout margin M; the final residual,
    gain, eps and scale and the pair direction d = U[v*] - U[c*]; for every declared unit and source its realized
    activation (`acts`), its readout term (`direct`, the readout read's arithmetic), its terminal coefficient (`phi`)
    and its write per unit activation (`writes`, its down column); the declared units' states (`units`); each declared
    layer's branch input at the read position with its gain and realized scale (`layers`); the record ties (`ties`)."""
    key: str
    margin: float
    x_f: object
    gamma_f: object
    dvec: object
    eps: float
    sigma_f: float
    acts: Mapping
    direct: Mapping
    phi: Mapping
    writes: Mapping
    units: Mapping
    layers: Mapping
    ties: Mapping

def step_account(rec_out: Mapping, get: Callable, cfg: Mapping, target_id: int, foil_id: int, units: Iterable, sources: Iterable=(), *, key: str='', rows_of: Callable | None=None, unembed_rows: Callable | None=None) -> StepAccount:
    """THE STEPPED ACCOUNT from one clean record of the layer-outer executor and the stored weights: the reads of
    `unit_reads.reads_from_record` RESTRICTED to the declared units and sources, in its arithmetic -- the readout term
    act_i ((down_i (.) gamma_f / sigma_f) . d), each declared unit's gate and up covectors (gamma_l / sigma_l) (.) R[:, j]
    at its realized branch input, and each declared source's coefficient down_i . y there -- so an account through
    hundreds of declared units costs a few rows of each layer's matrices, not every fan. Units and sources are neuron
    names `n{L}.{j}`; every unit is also a source. Refused (`record-inconsistent`, past 1e-9 of scale): the record's
    writes against its final residual, each declared unit's activation against silu(g) v recomputed. The tie to the full
    reads (a coefficient times the source's activation is the source's term in that unit's read) is the caller's: the
    cells on the plant; a run against its banked reads."""
    import numpy as np
    from ..backends import norm_sigma
    U_ = sorted({str(u) for u in units}, key=R._neuron)
    S_ = sorted({str(s) for s in sources} | set(U_), key=R._neuron)
    if not S_:
        raise Refusal('empty-account', 'an account declares at least one unit or source')
    rc = rec_out['rec']['clean']
    embed = np.asarray(rc['embed'], np.float64)
    heads = np.asarray(rc['heads'], np.float64)
    mlp = np.asarray(rc['mlp'], np.float64)
    act = np.asarray(rc['act'], np.float64)
    x_f = np.asarray(rec_out['x']['clean'], np.float64)
    L_n = heads.shape[0]
    eps = float(cfg['eps'])
    for nm in S_:
        L, j = R._neuron(nm)
        if not (0 <= L < L_n and 0 <= j < act.shape[1]):
            raise Refusal('unknown-neuron', f"{nm}: outside the record's {L_n} layers of {act.shape[1]} neurons")
    if rows_of is None:
        rows_of = lambda L: np.asarray(get(f'model.layers.{L}.mlp.down_proj.weight'), np.float64).T
    if unembed_rows is None:
        uname = 'model.embed_tokens.weight' if cfg['tie'] else 'lm_head.weight'
        unembed_rows = lambda ids: np.asarray(get(uname), np.float64)[list(ids)]
    ties = {}
    total = embed + heads.sum(axis=(0, 1)) + mlp.sum(axis=0)
    ties['record.final'] = float(np.max(np.abs(total - x_f)))
    if ties['record.final'] > R.PARENT_TOL * (float(np.max(np.abs(x_f))) or 1.0):
        raise Refusal('record-inconsistent', f"the record's writes sum to its final residual within {ties['record.final']:.2e}")
    Ur = np.asarray(unembed_rows([int(target_id), int(foil_id)]), np.float64)
    dvec = Ur[0] - Ur[1]
    gamma_f = np.asarray(get('model.norm.weight'), np.float64)
    sig_f = norm_sigma(x_f, False, eps)
    margin = float(x_f / np.sqrt((x_f * x_f).mean() + eps) * gamma_f @ dvec)
    acts, direct, phi, writes = ({}, {}, {}, {})
    by_layer: dict = {}
    for nm in S_:
        by_layer.setdefault(R._neuron(nm)[0], []).append(nm)
    for L, nms in sorted(by_layer.items()):
        idx = [R._neuron(nm)[1] for nm in nms]
        Dn = np.asarray(np.asarray(rows_of(L))[idx], np.float64)
        ph = Dn * (gamma_f / sig_f) @ dvec
        for r_, nm in enumerate(nms):
            acts[nm] = float(act[L, idx[r_]])
            phi[nm] = float(ph[r_])
            writes[nm] = Dn[r_].copy()
            direct[nm] = float(act[L, idx[r_]] * ph[r_])
    ustates, layers, ub = ({}, {}, {})
    for nm in U_:
        ub.setdefault(R._neuron(nm)[0], []).append(nm)
    for l, nms in sorted(ub.items()):
        x = embed + heads[:l + 1].sum(axis=(0, 1)) + mlp[:l].sum(axis=0)
        g2 = np.asarray(get(f'model.layers.{l}.post_attention_layernorm.weight'), np.float64)
        sigma = norm_sigma(x, False, eps)
        layers[l] = (x, g2, sigma)
        Wg = get(f'model.layers.{l}.mlp.gate_proj.weight')
        Wu = get(f'model.layers.{l}.mlp.up_proj.weight')
        h = x / sigma * g2
        ups = [s for s in S_ if R._neuron(s)[0] < l]
        Wup = np.stack([writes[s] for s in ups]) if ups else None
        for nm in nms:
            j = R._neuron(nm)[1]
            rg = np.asarray(Wg[j], np.float64).copy()
            ru = np.asarray(Wu[j], np.float64).copy()
            g, v = (float(h @ rg), float(h @ ru))
            a = float(act[l, j])
            err = abs(silu(g) * v - a)
            ties[f'{nm}.act'] = err
            if err > R.PARENT_TOL * max(1.0, abs(a)):
                raise Refusal('record-inconsistent', f"{nm}: the record's activation misses silu(g) v recomputed from its branch input by {err:.2e}")
            yg, yu = (g2 / sigma * rg, g2 / sigma * ru)
            cg = (Wup @ yg).tolist() if ups else []
            cu = (Wup @ yu).tolist() if ups else []
            ustates[nm] = UnitState(nm, l, a, g, v, dict(zip(ups, cg)), dict(zip(ups, cu)), rg, ru)
        del Wg, Wu
    return StepAccount(str(key), margin, x_f, gamma_f, dvec, eps, sig_f, acts, direct, phi, writes, ustates, layers, ties)

@dataclass(frozen=True)
class SteppedForecast:
    """The stepped account's forecast for one part at one input: the clean margin, the forecast margin, the part's direct
    readout sum, the rest of the change (`via`: through the declared units), each declared unit's clean and forecast
    activation in layer order ((unit, a, a'), ...; a removed unit's a' is 0), the units it stepped through, the
    normalizer form, and whether it forecasts a reversal of the margin's sign."""
    margin: float
    forecast: float
    direct: float
    via: float
    acts: tuple
    through: tuple
    normalizers: str
    reversed: bool
NORMALIZERS = ('held', 'recomputed')

def stepped_forecast(acc: StepAccount, part: Iterable, through: Iterable | None=None, normalizers: str='held') -> SteppedForecast:
    """THE FORECAST THROUGH THE DECLARED UNITS (the derivation: `external/AN_ABLATION_FORECAST_DESIGN_A19.md`, section
    4). For a part G removed at the read position, the declared units T (`through`, default every unit of the account)
    are visited in layer order; each takes the change of every declared source upstream of it (a removed member's whole
    activation; a declared unit's forecast change) through its two reads and re-evaluates its own map:
        a'_t = SiLU(g_t - sum_i c^g_(t,i) (a_i - a'_i)) (v_t - sum_i c^u_(t,i) (a_i - a'_i)),
    and the margin is M_fc = M - c(G) - sum_(t in T, not in G) phi_t (a_t - a'_t) (`normalizers="held"`: every branch
    normalizer and the final one at the clean record, the account's own form; with T the closer's carriers this is
    `removal_forecast`, A18's). `normalizers="recomputed"` carries the residual instead: at each declared layer its
    branch input moves by -sum_i (a_i - a'_i) down_i over the changed sources upstream, its RMS scale is recomputed there,
    and the final margin is recomputed from the moved final residual (FM.42, FM.325). WHAT IT HOLDS FIXED (its blind
    class): every head's write at the read position (its query there, the diagonal key and value), every undeclared
    neuron's activation, and under "held" every normalizer's scale. Other positions are not in it: a removal at the read
    position leaves every earlier position as it was (causal attention; `backends.llama_stream`'s row arm). The sign of M
    does not depend on the final scale (sigma_f > 0, no readout bias), so under "held" the final normalizer costs the
    reversal forecast nothing. Refuses an empty part, a repeated member, a member or unit the account does not declare,
    and a declared source upstream of a unit with no coefficient there."""
    P = [str(u) for u in part]
    if not P:
        raise Refusal('empty-part', 'a part holds at least one unit')
    if len(set(P)) != len(P):
        raise Refusal('duplicate-unit', 'a part lists a member twice')
    for u in P:
        if u not in acc.acts:
            raise Refusal('unknown-unit', f'{u}: not a declared source of the account')
    T = sorted(acc.units, key=R._neuron) if through is None else sorted({str(t) for t in through}, key=R._neuron)
    for t in T:
        if t not in acc.units:
            raise Refusal('unknown-unit', f'{t}: not a declared unit of the account')
    if normalizers not in NORMALIZERS:
        raise Refusal('unknown-normalizers', f'{normalizers}: one of {NORMALIZERS}')
    Pset = set(P)
    delta = {u: acc.acts[u] for u in P}
    new = {}
    cP = math.fsum((acc.direct[u] for u in P))
    if normalizers == 'held':
        for t in T:
            if t in Pset:
                continue
            us = acc.units[t]
            ups = [i for i in delta if R._neuron(i)[0] < us.layer]
            for i in ups:
                if i not in us.gate_coef or i not in us.up_coef:
                    raise Refusal('unknown-source', f'{i}: upstream of {t} with no coefficient in its reads')
            dg = math.fsum((us.gate_coef[i] * delta[i] for i in ups))
            dv = math.fsum((us.up_coef[i] * delta[i] for i in ups))
            a2 = silu(us.gate - dg) * (us.up - dv)
            delta[t] = us.act - a2
            new[t] = a2
        via = 0.0
        for t in T:
            if t not in Pset:
                via += acc.phi[t] * delta[t]
        Mfc = acc.margin - cP - via
    else:
        import numpy as np
        for t in T:
            if t in Pset:
                continue
            us = acc.units[t]
            x, g2, _s = acc.layers[us.layer]
            x2 = np.array(x, np.float64, copy=True)
            for i, d_ in delta.items():
                if R._neuron(i)[0] < us.layer:
                    x2 -= d_ * acc.writes[i]
            h = x2 / math.sqrt(float((x2 * x2).mean()) + acc.eps) * g2
            a2 = silu(float(h @ us.rg)) * float(h @ us.ru)
            delta[t] = us.act - a2
            new[t] = a2
        xf2 = np.array(acc.x_f, np.float64, copy=True)
        for i, d_ in delta.items():
            xf2 -= d_ * acc.writes[i]
        Mfc = float(xf2 / np.sqrt((xf2 * xf2).mean() + acc.eps) * acc.gamma_f @ acc.dvec)
        via = acc.margin - cP - Mfc
    rows = tuple(((t, acc.units[t].act, 0.0 if t in Pset else new[t]) for t in T))
    return SteppedForecast(float(acc.margin), float(Mfc), cP, float(via), rows, tuple(T), normalizers, (Mfc > 0) != (acc.margin > 0))

def change_budget(acc: StepAccount, rec_out: Mapping, arm: str, part: Iterable, through: Iterable | None=None, arm_dvec=None) -> dict:
    """THE CONFIRM'S EXACT SPLIT (`LAW_UPSTREAM_GROUP_A16.md` section 8, P4: "the exact split by component of the change
    under removal is the confirm's account"): the removal arm's own record at the read position (`rec_out["rec"][arm]` of
    `LayerOuterExecutor.run` with `Arm(arm, ..., record=True)`: the from-weights removal) against the clean record, split
    by component class, each split an identity with its closure printed.
    AT THE READOUT, at the clean final scale (the arm's margin has the sign of M + total, sigma_f > 0): the removed part
    (its members' activation change times phi), the declared units T (likewise), the undeclared neurons (each layer's MLP
    write change less its named units'), the heads, the embedding.
    AT EVERY DECLARED UNIT not removed, at the arm's state, by the owned two-term form of the scale (Lean
    `PairedNormalizationRemainder.relative_identity` 417 and `relative_scale` 434; FM.768): with A0 = <x, gamma (.) R[:, j]>
    / sigma the clean read, A1 = <x' - x, gamma (.) R[:, j]> / sigma the change at the held scale and q = sigma' / sigma,
    g' - g = A1 + A0 (1/q - 1) + A1 (1/q - 1), q^2 = 1 + 2u + |x' - x|^2 / (D sigma^2), u = <x, x' - x> / (D sigma^2). A1
    is linear in the writes and is split over the removed part, the declared units upstream, the undeclared neurons
    upstream and the heads (no ordering needed); the scale enters as its two terms, the clean read rescaled and the cross
    term, never as one share (the declaration's Amendment A1). The same for the up read; the arm's activation tied to
    silu(g') v' recomputed. A miss's CHANNEL is named by `telescope_last` (the declared ordering), not by these shares.
    THE READOUT'S SCALE (Plan 3, lane P3B, CHANGE20's owner extension): the classes above split the change at the CLEAN
    final scale (`total` = A1); the arm's margin change is A1 + A0 (1/q - 1) + A1 (1/q - 1) with A0 the clean read and
    q = sigma_f' / sigma_f, so the readout also carries "A0", "A1", "q" (with "u", "quad", "q_tie"), "scale_clean",
    "scale_cross", "change" (arm_margin - margin) and "closure_scale". THE CLASS SELECTOR (FM.87): when the arm's class
    pair (v', c') is not the clean one, `arm_dvec` = U[v'] - U[c'] declares it, and with dd = d' - d, n and n' the final
    norm's outputs, M' - M = (n' - n).d + n.dd + (n' - n).dd: "fm87" holds T1, T2 (the clean computation along dd), T3,
    the arm's class margin n'.d' and the closure, with "directions" d, dd and d' each split as the readout is. A UNIT'S
    OWN CHANGE (CHANGE20_step's per-unit block): each declared unit's row also holds its three dividends, both orderings,
    "dividend_closure" and "lead" (`unit_dividends`; Lean `Deciding.sum_interaction`, `interaction_singleton`,
    `interaction_pair`, `step_eq_dividends`, `step_eq_dividends_first`, `one_sided_product`), never one share.
    Returns {"margin", "arm_margin", "readout": {class: value, "total", "closure", the scale's terms}, "units": {t: {...}}}
    and, with `arm_dvec`, "fm87"."""
    import numpy as np
    from ..backends import norm_sigma
    P = [str(u) for u in part]
    T = sorted(acc.units, key=R._neuron) if through is None else sorted({str(t) for t in through}, key=R._neuron)
    named = sorted(set(P) | set(T), key=R._neuron)
    for u in named:
        if u not in acc.writes:
            raise Refusal('unknown-unit', f'{u}: not a declared source of the account')
    if arm not in rec_out['rec'] or arm not in rec_out['x']:
        raise Refusal('unknown-arm', f'{arm}: no recorded arm of that name (Arm(..., record=True))')
    c0, c1 = (rec_out['rec']['clean'], rec_out['rec'][arm])
    dh = np.asarray(c1['heads'], np.float64) - np.asarray(c0['heads'], np.float64)
    dm = np.asarray(c1['mlp'], np.float64) - np.asarray(c0['mlp'], np.float64)
    de = np.asarray(c1['embed'], np.float64) - np.asarray(c0['embed'], np.float64)
    a0, a1 = (np.asarray(c0['act'], np.float64), np.asarray(c1['act'], np.float64))
    xf0, xf1 = (np.asarray(rec_out['x']['clean'], np.float64), np.asarray(rec_out['x'][arm], np.float64))
    gf = acc.gamma_f / acc.sigma_f
    rd = lambda w: float(np.asarray(w, np.float64) * gf @ acc.dvec)
    da = {u: float(a1[R._neuron(u)] - a0[R._neuron(u)]) for u in named}
    total = rd(xf1 - xf0)
    heads_part = float(sum((rd(dh[L, hh]) for L in range(dh.shape[0]) for hh in range(dh.shape[1]))))
    layer_part = [rd(dm[L]) for L in range(dm.shape[0])]
    removed = math.fsum((da[u] * acc.phi[u] for u in P))
    declared = math.fsum((da[t] * acc.phi[t] for t in T if t not in set(P)))
    undeclared = math.fsum(layer_part) - removed - declared
    emb = rd(de)
    eps = acc.eps
    arm_margin = float(xf1 / np.sqrt((xf1 * xf1).mean() + eps) * acc.gamma_f @ acc.dvec)
    out = {'margin': acc.margin, 'arm_margin': arm_margin, 'readout': {'removed': removed, 'declared': declared, 'undeclared': undeclared, 'heads': heads_part, 'embed': emb, 'total': total, 'closure': total - (removed + declared + undeclared + heads_part + emb), 'per_declared': {t: da[t] * acc.phi[t] for t in T if t not in set(P)}}, 'units': {}}
    s1f = norm_sigma(xf1, False, eps)
    qf = s1f / acc.sigma_f
    dxf = xf1 - xf0
    Df = xf0.shape[0] * acc.sigma_f * acc.sigma_f
    A0f = rd(xf0)
    u_f, quad_f = (float(xf0 @ dxf) / Df, float(dxf @ dxf) / Df)
    sc_f, sx_f = (A0f * (1.0 / qf - 1.0), total * (1.0 / qf - 1.0))
    out['readout'].update(A0=A0f, A1=total, q=qf, u=u_f, quad=quad_f, q_tie=qf * qf - (1.0 + 2.0 * u_f + quad_f), scale_clean=sc_f, scale_cross=sx_f, change=arm_margin - acc.margin, closure_scale=arm_margin - acc.margin - (total + sc_f + sx_f))
    if arm_dvec is not None:
        d2 = np.asarray(arm_dvec, np.float64)
        if d2.shape != np.asarray(acc.dvec).shape:
            raise Refusal('direction-shape', f"arm_dvec of shape {d2.shape}, the residual's {np.asarray(acc.dvec).shape}")
        n1 = xf1 / np.sqrt((xf1 * xf1).mean() + eps) * acc.gamma_f
        dirs = {}
        for tag, e in (('d', np.asarray(acc.dvec, np.float64)), ('dd', d2 - np.asarray(acc.dvec, np.float64)), ('d2', d2)):
            rde = lambda w, e=e: float(np.asarray(w, np.float64) * gf @ e)
            A0e, A1e = (rde(xf0), rde(dxf))
            hds_e = float(sum((rde(dh[L, hh]) for L in range(dh.shape[0]) for hh in range(dh.shape[1]))))
            rem_e = math.fsum((da[u] * rde(acc.writes[u]) for u in P))
            dec_e = math.fsum((da[t] * rde(acc.writes[t]) for t in T if t not in set(P)))
            und_e = math.fsum((rde(dm[L]) for L in range(dm.shape[0]))) - rem_e - dec_e
            emb_e = rde(de)
            arm_e = float(n1 @ e)
            sc_e, sx_e = (A0e * (1.0 / qf - 1.0), A1e * (1.0 / qf - 1.0))
            dirs[tag] = {'A0': A0e, 'A1': A1e, 'removed': rem_e, 'declared': dec_e, 'undeclared': und_e, 'heads': hds_e, 'embed': emb_e, 'scale_clean': sc_e, 'scale_cross': sx_e, 'arm': arm_e, 'change': arm_e - A0e, 'closure_split': A1e - (rem_e + dec_e + und_e + hds_e + emb_e), 'closure_scale': arm_e - A0e - (A1e + sc_e + sx_e)}
        T1, T2, T3 = (dirs['d']['change'], dirs['dd']['A0'], dirs['dd']['change'])
        out['fm87'] = {'T1': T1, 'T2': T2, 'T3': T3, 'arm_class_margin': dirs['d2']['arm'], 'closure': dirs['d2']['arm'] - acc.margin - (T1 + T2 + T3), 'directions': dirs}
    emb1, heads1, mlp1 = (np.asarray(c1[k_], np.float64) for k_ in ('embed', 'heads', 'mlp'))
    for t in T:
        if t in set(P):
            continue
        us = acc.units[t]
        l, (Lt, jt) = (us.layer, R._neuron(t))
        x0, g2, s0 = acc.layers[l]
        x1 = emb1 + heads1[:l + 1].sum(axis=(0, 1)) + mlp1[:l].sum(axis=0)
        s1 = norm_sigma(x1, False, eps)
        row = {'act': us.act, 'act_arm': float(a1[Lt, jt])}
        for side, col, q0 in (('gate', us.rg, us.gate), ('up', us.ru, us.up)):
            G = g2 * col
            n1 = float(x1 @ G)
            q1 = n1 / s1
            ups = [u for u in named if R._neuron(u)[0] < l]
            rem = math.fsum((da[u] * float(acc.writes[u] @ G) for u in ups if u in set(P))) / s0
            dec = math.fsum((da[u] * float(acc.writes[u] @ G) for u in ups if u not in set(P))) / s0
            und = math.fsum((float(dm[L] @ G) for L in range(l))) * 1.0 / s0 - rem - dec
            hds = float(sum((float(dh[L, hh] @ G) for L in range(l + 1) for hh in range(dh.shape[1])))) / s0
            emb_ = float(de @ G) / s0
            A0, A1 = (float(x0 @ G) / s0, (n1 - float(x0 @ G)) / s0)
            qq = s1 / s0
            dx = x1 - x0
            u_ = float(x0 @ dx) / (x0.shape[0] * s0 * s0)
            quad = float(dx @ dx) / (x0.shape[0] * s0 * s0)
            sc_clean, sc_cross = (A0 * (1.0 / qq - 1.0), A1 * (1.0 / qq - 1.0))
            row[side] = {'clean': q0, 'arm': q1, 'removed': rem, 'declared': dec, 'undeclared': und, 'heads': hds, 'embed': emb_, 'held_change': A1, 'scale_clean': sc_clean, 'scale_cross': sc_cross, 'q': qq, 'u': u_, 'quad': quad, 'q_tie': qq * qq - (1.0 + 2.0 * u_ + quad), 'split_closure': A1 - (rem + dec + und + hds + emb_), 'closure': q1 - q0 - (A1 + sc_clean + sc_cross)}
        row['act_tie'] = abs(silu(row['gate']['arm']) * row['up']['arm'] - row['act_arm'])
        row['change'] = row['act_arm'] - row['act']
        row.update(unit_dividends(row['gate']['clean'], row['gate']['arm'], row['up']['clean'], row['up']['arm']))
        row['dividend_closure'] = row['change'] - math.fsum(row['dividends'].values())
        out['units'][t] = row
    return out
STAGE_KINDS = ('attn', 'mlp')

def stage_list(part: Iterable, n_layers: int) -> tuple:
    """The stages of the read position from the part's first layer on, in the network's order: ("attn", b) the attention
    write of block b, ("mlp", b) the MLP write of block b. Before the part's first layer the two runs are one."""
    P = [str(u) for u in part]
    if not P:
        raise Refusal('empty-part', 'a part holds at least one unit')
    b0 = min((R._neuron(u)[0] for u in P))
    return tuple(((w, b) for b in range(b0, int(n_layers)) for w in STAGE_KINDS))

def _clean_writes(rec_out: Mapping, key: str='clean') -> tuple:
    import numpy as np
    rc = rec_out['rec'][key]
    return (np.asarray(rc['embed'], np.float64), np.asarray(rc['heads'], np.float64).sum(axis=1), np.asarray(rc['mlp'], np.float64))

def _states(embed, attn, mlp, stages) -> list:
    """The read-position residual after each stage, accumulated in the network's order from a record's writes."""
    x = embed.copy()
    b0 = stages[0][1] if stages else attn.shape[0]
    for b in range(b0):
        x = x + attn[b]
        x = x + mlp[b]
    out = []
    for w, b in stages:
        x = x + (attn[b] if w == 'attn' else mlp[b])
        out.append(x.copy())
    return out

def _start_state(embed, attn, mlp, b0):
    x = embed.copy()
    for b in range(b0):
        x = x + attn[b]
        x = x + mlp[b]
    return x

def _margin_of(acc: 'StepAccount', x) -> float:
    import numpy as np
    return float(x / np.sqrt((x * x).mean() + acc.eps) * acc.gamma_f @ acc.dvec)

def _forecast_stage(acc: 'StepAccount', clean: tuple, P: set, T_by: Mapping, stage: tuple, x):
    """The forecast's map of one stage (the recomputed-normalizer form): an attention stage writes its clean write (the
    heads held); an MLP stage writes its clean write with the removed members taken out and every declared unit's write
    re-evaluated at the stage's own input (its scale recomputed), the undeclared neurons held."""
    import numpy as np
    _e, attn, mlp = clean
    w, b = stage
    if w == 'attn':
        return x + attn[b]
    d = np.array(mlp[b], np.float64, copy=True)
    for u in P:
        if R._neuron(u)[0] == b:
            d -= acc.acts[u] * acc.writes[u]
    units = [t for t in T_by.get(b, ()) if t not in P]
    if units:
        _x0, g2, _s = acc.layers[b]
        h = x / math.sqrt(float((x * x).mean()) + acc.eps) * g2
        for t in units:
            us = acc.units[t]
            d += (silu(float(h @ us.rg)) * float(h @ us.ru) - us.act) * acc.writes[t]
    return x + d

def _forecast_suffix(acc, clean, P, T_by, stages, k0: int, x) -> float:
    for st in stages[k0:]:
        x = _forecast_stage(acc, clean, P, T_by, st, x)
    return _margin_of(acc, x)

def _decl(acc, through):
    T = sorted(acc.units, key=R._neuron) if through is None else sorted({str(t) for t in through}, key=R._neuron)
    for t in T:
        if t not in acc.units:
            raise Refusal('unknown-unit', f'{t}: not a declared unit of the account')
    by = {}
    for t in T:
        by.setdefault(R._neuron(t)[0], []).append(t)
    return (T, by)

def forecast_states(acc: 'StepAccount', rec_out: Mapping, part: Iterable, through: Iterable | None=None) -> dict:
    """THE FORECAST'S RUN, STAGE BY STAGE (the recomputed-normalizer form, `stepped_forecast(..., "recomputed")` written as
    a run of stages): the read-position residual after every stage of `stage_list`, its margin, and for each stage the
    injection that starts the network's own suffix from that state (`llama_stream.Arm.inject`: after ("attn", b) the
    state enters block b's MLP; after ("mlp", b), block b + 1's attention; after the last stage, none: the margin is
    read). The mirrored telescope's runs are those suffixes (`telescope_first`)."""
    P = [str(u) for u in part]
    for u in P:
        if u not in acc.acts:
            raise Refusal('unknown-unit', f'{u}: not a declared source of the account')
    clean = _clean_writes(rec_out)
    stages = stage_list(P, clean[1].shape[0])
    T, by = _decl(acc, through)
    x = _start_state(*clean, stages[0][1])
    out = []
    for st in stages:
        x = _forecast_stage(acc, clean, set(P), by, st, x)
        w, b = st
        nxt = (b, 'mlp') if w == 'attn' else (b + 1, 'attn') if b + 1 < clean[1].shape[0] else None
        out.append((st, x.copy(), nxt))
    return {'stages': stages, 'states': out, 'margin': _margin_of(acc, x), 'through': tuple(T)}

def telescope_last(acc: 'StepAccount', rec_out: Mapping, arm: str, part: Iterable, through: Iterable | None=None) -> dict:
    """THE MISS'S EXACT COMPLEMENT UNDER THE DECLARED ORDERING (`AtlasKernel.Algebra.FiniteChanges`: `flow_sub_telescope`
    201, `step_eq_dividends` 365, each joint dividend charged to its LAST stage). The old family is the network (the
    realization: the removal arm's own recorded run), the new one the forecast (the recomputed-normalizer form). Step k is
    the forecast's suffix after the network's stage k less after the forecast's stage k, both at the network's prefix:
    C_k - C_(k-1), C_k the forecast's suffix from the network's state after stage k. A stage the forecast re-evaluates
    exactly contributes nothing; so an attention stage's step is the heads' part of the miss at that block and an MLP
    stage's the undeclared neurons'. Their sum is the miss, actual less forecast (the closure printed; the network's
    states are accumulated from the arm's recorded writes, tied to its final residual)."""
    import numpy as np
    P = [str(u) for u in part]
    for u in P:
        if u not in acc.acts:
            raise Refusal('unknown-unit', f'{u}: not a declared source of the account')
    if arm not in rec_out['rec'] or arm not in rec_out['x']:
        raise Refusal('unknown-arm', f'{arm}: no recorded arm of that name (Arm(..., record=True))')
    clean = _clean_writes(rec_out)
    act_w = _clean_writes(rec_out, arm)
    stages = stage_list(P, clean[1].shape[0])
    T, by = _decl(acc, through)
    Pset = set(P)
    x0 = _start_state(*clean, stages[0][1])
    fc = _forecast_suffix(acc, clean, Pset, by, stages, 0, x0)
    sts = _states(*act_w, stages)
    C = [fc] + [_forecast_suffix(acc, clean, Pset, by, stages, k + 1, sts[k]) for k in range(len(stages))]
    steps = tuple(((stages[k], C[k + 1] - C[k]) for k in range(len(stages))))
    actual = _margin_of(acc, np.asarray(rec_out['x'][arm], np.float64))
    tie = float(np.max(np.abs(sts[-1] - np.asarray(rec_out['x'][arm], np.float64)))) if sts else 0.0
    total = math.fsum((s for _st, s in steps))
    return {'ordering': 'last', 'steps': steps, 'forecast': fc, 'actual': actual, 'total': total, 'closure': actual - fc - total, 'state_tie': tie, 'through': tuple(T)}

def telescope_first(forecast: Mapping, actual_margin: float, suffix_margins: Mapping) -> dict:
    """THE MIRRORED CHARGE (`step_eq_dividends_first` 383: each joint dividend charged to its FIRST stage), printed beside
    the declared one. Step k is the network's suffix after the network's stage k less after the forecast's stage k, both
    at the forecast's prefix: E_(k-1) - E_k, E_k the network's own suffix run from the forecast's state after stage k
    (`suffix_margins[stage]`, the injected row arms of `forecast_states`; E after the last stage is the forecast's margin,
    E before the first the removal's). `forecast` is `forecast_states`' result."""
    stages = forecast['stages']
    E = [float(actual_margin)]
    for st, _x, nxt in forecast['states']:
        if nxt is None:
            E.append(float(forecast['margin']))
        else:
            if st not in suffix_margins:
                raise Refusal('missing-run', f"stage {st}: no suffix run from the forecast's state after it")
            E.append(float(suffix_margins[st]))
    steps = tuple(((stages[k], E[k] - E[k + 1]) for k in range(len(stages))))
    total = math.fsum((s for _st, s in steps))
    return {'ordering': 'first', 'steps': steps, 'forecast': float(forecast['margin']), 'actual': float(actual_margin), 'total': total, 'closure': float(actual_margin) - float(forecast['margin']) - total}

def name_channel(tele: Mapping, clean_margin: float) -> tuple:
    """The channel a miss is named by under one ordering: the stage whose step is largest against the clean sign
    (attention -> "heads", MLP -> "undeclared"), with the classes' sums; "none" when no step lies against the clean sign.
    Returns (stage, kind, step, {"heads": ., "undeclared": .})."""
    s = 1.0 if clean_margin > 0 else -1.0
    heads = math.fsum((v for (w, _b), v in tele['steps'] if w == 'attn'))
    und = math.fsum((v for (w, _b), v in tele['steps'] if w == 'mlp'))
    if not tele['steps']:
        return (None, 'none', 0.0, {'heads': heads, 'undeclared': und})
    st, v = min(tele['steps'], key=lambda sv: s * sv[1])
    if s * v >= 0:
        return (None, 'none', 0.0, {'heads': heads, 'undeclared': und})
    return (st, 'heads' if st[0] == 'attn' else 'undeclared', v, {'heads': heads, 'undeclared': und})

def below_surface(rec_out: Mapping, arm: str, part: Iterable) -> dict:
    """THE BYTE IDENTITY BELOW THE REMOVAL SURFACE (the declaration's Amendment A3; the pattern of
    `control/cancellation.injection_certificate`'s clause (C)): between the clean record and a recorded removal arm, every
    write component below the part's lowest layer (the embedding, every head's write and every MLP write and activation of
    each earlier layer) is identical, difference 0.0, or the read refuses (`below-surface-differs`). Printed beside it, not
    refused: at the lowest layer itself, its heads' writes (before its MLP) and the activations of its units not removed
    (the executor computes them on the arm's row path). BLIND CLASS: the executor copies the clean run into an arm below
    its start, so the identity below binds the arm's start to its lowest removed layer and the stored records' bytes."""
    import numpy as np
    P = [str(u) for u in part]
    if not P:
        raise Refusal('empty-part', 'a part holds at least one unit')
    if arm not in rec_out['rec']:
        raise Refusal('unknown-arm', f'{arm}: no recorded arm of that name')
    c, a = (rec_out['rec']['clean'], rec_out['rec'][arm])
    l0 = min((R._neuron(u)[0] for u in P))
    below = 0.0
    below = max(below, float(np.max(np.abs(np.asarray(a['embed']) - np.asarray(c['embed'])))))
    for k in ('heads', 'mlp', 'act'):
        if l0 > 0:
            below = max(below, float(np.max(np.abs(np.asarray(a[k])[:l0] - np.asarray(c[k])[:l0]))))
    at_heads = float(np.max(np.abs(np.asarray(a['heads'])[l0] - np.asarray(c['heads'])[l0])))
    keep = np.ones(np.asarray(c['act']).shape[1], bool)
    for u in P:
        L, j = R._neuron(u)
        if L == l0:
            keep[j] = False
    at_act = float(np.max(np.abs(np.asarray(a['act'])[l0][keep] - np.asarray(c['act'])[l0][keep]))) if keep.any() else 0.0
    removed_zero = all((float(np.asarray(a['act'])[R._neuron(u)]) == 0.0 for u in P))
    if below != 0.0:
        raise Refusal('below-surface-differs', f'{arm}: a write below layer {l0} differs from the clean run by {below:.3e}')
    if not removed_zero:
        raise Refusal('below-surface-differs', f"{arm}: a removed unit's activation is not zero in the arm")
    return {'lowest_layer': l0, 'below': below, 'at_surface_heads': at_heads, 'at_surface_acts': at_act, 'removed_zero': removed_zero}
CHANGE_DEPTHS = ('half', 'minimum')
CHANGE_HEADS = ('read', 'leaf')
SCALE_TERMS = ('scale.clean', 'scale.cross')
KEY_TERM = 'key.p'

def value_led(other, value, joint) -> bool:
    """THE DECLARED RULE FOR STEPPING THROUGH A TWO-INPUT NODE'S VALUE (CHANGE20_heads.value_led, lifted; decided exactly on
    the lifted floats): the node's change T = other + value + joint (its three dividends: the other input alone, the value
    input alone, the joint) is led by the value input under BOTH orderings -- the other input first (the value's step is
    value + joint) and the value first (the value's step is value alone) -- the value's step at least half of T in T's
    orientation and at least the other step. False on a zero change."""
    o, v, j = (Fraction(float(t)) for t in (other, value, joint))
    T = o + v + j
    if T == 0:
        return False
    s = 1 if T > 0 else -1
    first = s * (v + j) >= abs(T) / 2 and s * (v + j) >= s * o
    second = s * v >= abs(T) / 2 and s * v >= s * (o + j)
    return bool(first and second)

def change_lead(other, value, joint, names: tuple=('gate', 'value')) -> str:
    """Which input leads a two-input node's change under both orderings (`value_led` and its mirror): "<value>-led",
    "<other>-led", "tie" (both: an exact half split under both orderings), "orderings disagree" (each ordering's leading
    step is a different input: a change mostly joint), or "no change". `names` = (the other input, the value input):
    ("gate", "value") for a SiLU unit, ("pattern", "value") for a head."""
    if sum((Fraction(float(t)) for t in (other, value, joint)), Fraction(0)) == 0:
        return 'no change'
    vl, ol = (value_led(other, value, joint), value_led(value, other, joint))
    if vl and ol:
        return 'tie'
    if vl:
        return f'{names[1]}-led'
    if ol:
        return f'{names[0]}-led'
    return 'orderings disagree'

def unit_dividends(g: float, g_arm: float, v: float, v_arm: float) -> dict:
    """A SiLU unit's own change a' - a = SiLU(g') v' - SiLU(g) v from its two input reads on the two computations, given by
    the three dividends of its two inputs (dS = SiLU(g') - SiLU(g)): gate alone dS v, value alone SiLU(g) (v' - v), joint
    dS (v' - v) (Lean `AtlasMechanics.Recovered.Deciding.sum_interaction`, Algebra/Interaction.lean 85, at Fin 2, with
    `interaction_singleton` 63 and `interaction_pair` 70), and the two orderings, never one share: gate first
    dS v + SiLU(g') (v' - v) (`step_eq_dividends`, Algebra/FiniteChanges.lean 365, the joint charged to the later step; in
    one line `one_sided_product`, Numerics/NativeAlgebra.lean 67) and value first SiLU(g) (v' - v) + dS v'
    (`step_eq_dividends_first` 383, the joint charged to the first). With `change_lead` of the three."""
    dS = silu(g_arm) - silu(g)
    div = {'gate': dS * v, 'value': silu(g) * (v_arm - v), 'joint': dS * (v_arm - v)}
    return {'dividends': div, 'gate_first': {'gate': dS * v, 'value': silu(g_arm) * (v_arm - v)}, 'value_first': {'value': silu(g) * (v_arm - v), 'gate': dS * v_arm}, 'lead': change_lead(div['gate'], div['value'], div['joint'])}

def change_sets(names: Sequence, v, depth: str) -> tuple:
    """(FM.308's minimum deciding set at tolerance 0, the set at the declared depth) of one change fan, both cut from ONE
    exact prefix through the owner's helpers (`_dyadic`, `_prefix`, `_cut`: CHANGE20's fm308_two). Depth "half": the
    fewest members that alone close half the change (FM.308 at tol = |change| / 2, the change the exact sum of the terms;
    CHANGE20 took half the float fsum, which differs from it below an ulp); "minimum": the minimum set itself. Each set is
    `float_components(names, v, "minimum", tol)` at its tolerance (the cells). A zero change: ((), ())."""
    if depth not in CHANGE_DEPTHS:
        raise Refusal('unknown-depth', f'{depth}: one of {CHANGE_DEPTHS}')
    ints, e = _dyadic(v)
    if len(names) != len(ints):
        raise Refusal('read-shape', f'{len(names)} names for {len(ints)} terms')
    tot = sum(ints)
    if tot == 0:
        return ((), ())
    s = 1 if tot > 0 else -1
    order, _oi, pre = _prefix(v, ints, s)
    M_o = Fraction(s * tot) * _scale(e)
    _n0, k0 = _cut(M_o, 0, e, pre)
    kh = k0 if depth == 'minimum' else _cut(M_o, M_o / 2, e, pre)[1]
    return (tuple((names[i] for i in order[:k0])) if k0 else (), tuple((names[i] for i in order[:kh])) if kh else ())

@dataclass(frozen=True, eq=False)
class ChangeFan:
    """ONE READ'S CHANGE BETWEEN THE CLEAN RECORD AND A RECORDED ARM, SPLIT EXACTLY (`change_fan`; CHANGE20's per-read
    form). A read r = <x / sigma(x), y> + b of the read position's state x (y its covector before the normalizer, b a
    constant: a head's query-bias term, else 0) moves from `clean` to `arm` as
        r' - r = A1 + A0 (1/q - 1) + A1 (1/q - 1) [+ key],
    A0 = <x, y> / sigma the clean read's normalized part, A1 = <x' - x, y> / sigma the change at the held (clean) scale,
    q = sigma' / sigma: the owned two-term form of the scale (FM.768; Lean `relative_identity` and `relative_scale`,
    Decisions/PairedNormalization.lean 417 and 434, with `affine_read` 409; the split as one statement is
    P3R-NORM-SCALE-SPLIT, a derivation owed from those lines). `key` on a head's routing read only: its keys' own change
    read by the arm's query (with the query bias's change). A1 is linear in the writes and is split over every upstream
    component's change of write at the read position (the embedding `w.embed`, each head `w.h.{L}.{hh}`, each MLP neuron
    `n{L}.{j}`: its activation change times its down row . y / sigma); the two scale terms (and `key.p`) are members of
    the fan. `names` / `values` the fan (float64 terms, each lifted exactly by `fan`); `covector` y / sigma, the read at
    the clean scale (a parent's covector for the reads below it); `closure_split` A1 less the write terms' sum,
    `closure_total` the change less every term (math.fsum)."""
    read: str
    names: tuple
    values: object
    clean: float
    arm: float
    A0: float
    A1: float
    q: float
    scale_clean: float
    scale_cross: float
    key: object
    closure_split: float
    closure_total: float
    covector: object

    @property
    def change(self) -> float:
        return self.arm - self.clean

    @property
    def fan(self):
        """The fan as the owner's object, every term lifted exactly (a deciding.Fan, as RecordStore.read builds it)."""
        from .deciding import Fan
        return Fan(tuple(self.names), tuple((Fraction(x) for x in self.values.tolist())))

    def as_read(self, quantity: str | None=None, component: str | None=None) -> X.Read:
        """The fan as an across_input.Read (its units the neuron terms), so present, nominate and count run on it."""
        units = tuple((n for n in self.names if n.startswith('n') and '.' in n))
        return X.Read(self.read, quantity or f'the change of {self.read}', component or 'the read position', "the change's own sign", self.fan, units)

    def term(self, name: str) -> float:
        idx = self.__dict__.get('_idx')
        if idx is None:
            idx = {n: i for i, n in enumerate(self.names)}
            object.__setattr__(self, '_idx', idx)
        if name not in idx:
            raise Refusal('unknown-component', f'{name}: not a term of {self.read}')
        return float(self.values[idx[name]])

    def sets(self, depth: str='half') -> tuple:
        """`change_sets` of this fan."""
        return change_sets(self.names, self.values, depth)

    def component(self) -> tuple:
        """(names, values) at the component grain: each MLP layer's neurons one term `w.mlp.{L}`, the rest as they are."""
        import numpy as np
        out_n, out_v, at = ([], [], {})
        for n, v in zip(self.names, self.values.tolist()):
            if n.startswith('n') and '.' in n:
                L = n[1:].split('.')[0]
                if L not in at:
                    at[L] = len(out_n)
                    out_n.append(f'w.mlp.{L}')
                    out_v.append([])
                out_v[at[L]].append(v)
            else:
                out_n.append(n)
                out_v.append([v])
        return (tuple(out_n), np.asarray([math.fsum(x) for x in out_v], np.float64))

class _Change:
    """The two recorded computations of one record at the read position: the clean record and the arm's (`rec_out["rec"]`
    and `rec_out["x"]` of `LayerOuterExecutor.run` with `Arm(..., record=True)`, `change_budget`'s input form), their
    changes and the branch inputs (the sums `change_budget` forms). Both records' writes are checked against their final
    residuals (`record-inconsistent`, past PARENT_TOL of scale)."""

    def __init__(self, acc, rec_out: Mapping, arm: str):
        import numpy as np
        if arm == 'clean' or arm not in rec_out['rec'] or arm not in rec_out['x']:
            raise Refusal('unknown-arm', f'{arm}: no recorded arm of that name (Arm(..., record=True))')
        self.acc, self.rec_out, self.arm = (acc, rec_out, arm)
        self.w, self.xf = ({}, {})
        for side, key in (('clean', 'clean'), ('arm', arm)):
            rc = rec_out['rec'][key]
            self.w[side] = {k: np.asarray(rc[k], np.float64) for k in ('embed', 'heads', 'mlp', 'act')}
            self.xf[side] = np.asarray(rec_out['x'][key], np.float64)
            W = self.w[side]
            e_ = float(np.max(np.abs(W['embed'] + W['heads'].sum(axis=(0, 1)) + W['mlp'].sum(axis=0) - self.xf[side])))
            if e_ > R.PARENT_TOL * (float(np.max(np.abs(self.xf[side]))) or 1.0):
                raise Refusal('record-inconsistent', f"{key}: the record's writes sum to its final residual within {e_:.2e}")
        self.de = self.w['arm']['embed'] - self.w['clean']['embed']
        self.dh = self.w['arm']['heads'] - self.w['clean']['heads']
        self.da = self.w['arm']['act'] - self.w['clean']['act']
        self.L, self.NH, self.D = self.dh.shape
        self.d_ff = self.da.shape[1]
        self.p, self.n = (int(rec_out['p']), int(rec_out['n']))
        self.eps = float(acc.eps)
        self._s: dict = {}

    def s(self, side: str, l: int):
        """The read position's state before layer l's MLP on one computation (embedding, heads of blocks <= l, MLPs < l)."""
        k = (side, int(l))
        if k not in self._s:
            W = self.w[side]
            self._s[k] = W['embed'] + W['heads'][:l + 1].sum(axis=(0, 1)) + W['mlp'][:l].sum(axis=0)
        return self._s[k]

    def r(self, side: str, m: int):
        """The read position's state before block m's attention (embedding, heads of blocks < m, MLPs < m)."""
        W = self.w[side]
        return W['embed'] + W['heads'][:m].sum(axis=(0, 1)) + W['mlp'][:m].sum(axis=0)

@dataclass
class _Spec:
    ch: object
    read: str
    y: object
    x0: object
    x1: object
    uh: int
    ul: int
    y_arm: object = None
    b0: float = 0.0
    b1: float = 0.0
    eps: float | None = None
_NAMES: dict = {}

def _change_names(NH: int, d_ff: int, uh: int, ul: int, key: bool) -> tuple:
    k = (NH, d_ff, uh, ul, key)
    if k not in _NAMES:
        if len(_NAMES) > 64:
            _NAMES.clear()
        _NAMES[k] = tuple(['w.embed'] + [f'w.h.{L}.{hh}' for L in range(uh) for hh in range(NH)] + [f'n{L}.{j}' for L in range(ul) for j in range(d_ff)] + list(SCALE_TERMS) + ([KEY_TERM] if key else []))
    return _NAMES[k]

def _fans(specs: Sequence, rows_of: Callable, group: int=192) -> list:
    """Each spec's ChangeFan. The write terms of A1 at the clean scale: the embedding's change, each head's of blocks < uh,
    each neuron's of layers < ul (its activation change times its down row . y / sigma); every covector of a group goes
    through ONE pass of each upstream layer's down rows (CHANGE20's batched product: a term's last bits depend on the
    group, as `reads_from_record`'s do)."""
    import numpy as np
    from ..backends import norm_sigma
    sig = [norm_sigma(sp.x0, False, sp.ch.eps if sp.eps is None else sp.eps) for sp in specs]
    y0 = [np.asarray(sp.y, np.float64) / s for sp, s in zip(specs, sig)]
    wt = [None] * len(specs)
    by: dict = {}
    for k, sp in enumerate(specs):
        by.setdefault(int(sp.ul), []).append(k)
    for ul, ks in sorted(by.items()):
        for g0 in range(0, len(ks), int(group)):
            grp = ks[g0:g0 + int(group)]
            Y = np.stack([y0[k] for k in grp], axis=1)
            C = [np.asarray(rows_of(L), np.float64) @ Y for L in range(ul)]
            for c, k in enumerate(grp):
                ch, uh = (specs[k].ch, int(specs[k].uh))
                parts = [np.asarray([float(ch.de @ y0[k])]), ch.dh[:uh].reshape(-1, ch.D) @ y0[k]]
                parts += [ch.da[L] * C[L][:, c] for L in range(ul)]
                wt[k] = np.concatenate(parts)
            del C
    out = []
    for sp, s0, yk, w_ in zip(specs, sig, y0, wt):
        eps = sp.ch.eps if sp.eps is None else sp.eps
        s1 = norm_sigma(sp.x1, False, eps)
        qq = s1 / s0
        y = np.asarray(sp.y, np.float64)
        A0 = float(sp.x0 @ y) / s0
        A1 = float((sp.x1 - sp.x0) @ y) / s0
        if sp.y_arm is None:
            arm, key = (float(sp.x1 @ y) / s1 + float(sp.b1), None)
        else:
            ya = np.asarray(sp.y_arm, np.float64)
            arm = float(sp.x1 @ ya) / s1 + float(sp.b1)
            key = float(sp.x1 @ (ya - y)) / s1 + (float(sp.b1) - float(sp.b0))
        clean = A0 + float(sp.b0)
        sc, sx = (A0 * (1.0 / qq - 1.0), A1 * (1.0 / qq - 1.0))
        vals = np.concatenate([w_, [sc, sx] + ([key] if key is not None else [])])
        names = _change_names(sp.ch.NH, sp.ch.d_ff, int(sp.uh), int(sp.ul), key is not None)
        out.append(ChangeFan(sp.read, names, vals, clean, arm, A0, A1, qq, sc, sx, key, A1 - math.fsum(w_.tolist()), arm - clean - math.fsum(vals.tolist()), yk))
    return out

def _rows_of(get: Callable | None, rows_of: Callable | None) -> Callable:
    import numpy as np
    if rows_of is not None:
        return rows_of
    if get is None:
        raise Refusal('no-weights', "a change fan's neuron terms read every upstream layer's down rows: pass get or rows_of")
    return lambda L: np.asarray(get(f'model.layers.{L}.mlp.down_proj.weight'), np.float64).T

def _unit_rows(get: Callable | None, unit_rows: Callable | None, l: int, js: Sequence) -> tuple:
    """(gamma_l, gate rows [m, D], up rows [m, D]) of layer l's units js."""
    import numpy as np
    if get is None:
        raise Refusal('no-weights', "a unit's input reads need its rows: pass get")
    g2 = np.asarray(get(f'model.layers.{l}.post_attention_layernorm.weight'), np.float64)
    if unit_rows is not None:
        Wg, Wu = unit_rows(l, list(js))
    else:
        Wg = np.asarray(get(f'model.layers.{l}.mlp.gate_proj.weight'))[list(js)]
        Wu = np.asarray(get(f'model.layers.{l}.mlp.up_proj.weight'))[list(js)]
    return (g2, np.asarray(Wg, np.float64), np.asarray(Wu, np.float64))

def _parse_read(read: str) -> tuple:
    """("readout",) | ("unit", l, j, side) | ("head", m, h); anything else refuses (`unknown-read`)."""
    if read == 'readout':
        return ('readout',)
    parts = str(read).split('.')
    try:
        if len(parts) == 3 and parts[0].startswith('n') and (parts[2] in ('gate', 'up')):
            return ('unit', int(parts[0][1:]), int(parts[1]), parts[2])
        if len(parts) == 5 and parts[:2] == ['w', 'h'] and (parts[4] == 'route'):
            return ('head', int(parts[2]), int(parts[3]))
    except ValueError:
        pass
    raise Refusal('unknown-read', f"{read}: 'readout', 'n<l>.<j>.gate' or '.up', or 'w.h.<m>.<h>.route'")

def change_fan(acc: StepAccount, rec_out: Mapping, arm: str, read: str='readout', *, get: Callable | None=None, cfg: Mapping | None=None, rows_of: Callable | None=None, unit_rows: Callable | None=None, direction=None, pair: tuple | None=None, qkv_bias: bool=False) -> ChangeFan:
    """THE CHANGE FAN AT ONE READ (the module docstring; CHANGE20_readout's per-direction block and CHANGE20_step's per-read
    split, lifted): the `ChangeFan` of `read` between the clean record and the recorded arm `arm` of `rec_out` (the
    executor record, `change_budget`'s input form), split over every upstream component's change at the neuron grain with
    the normalizer's two scale terms. `read`: "readout" (the final norm's output along the account's pair direction d, or
    along `direction`: the arm's own pair d' when the class selector switches, or dd = d' - d; FM.87's three terms are
    `change_budget`'s `fm87`); "n<l>.<j>.gate" / "n<l>.<j>.up" (any unit's input read at its branch input, UIR.1, its rows
    from `get` or `unit_rows(l, js)`); "w.h.<m>.<h>.route" (a head's routing log-odds at the read position: `head_change`'s
    route read, for a read-position arm). `get` (or `rows_of`: layer L's down rows [d_ff, D]) serves every upstream
    layer's down rows. Consumers: `.fan` is a deciding.Fan and `.as_read()` an across_input.Read, unchanged."""
    import numpy as np
    kind = _parse_read(read)
    ch = _Change(acc, rec_out, arm)
    ro = _rows_of(get, rows_of)
    if kind[0] == 'readout':
        e = np.asarray(acc.dvec if direction is None else direction, np.float64)
        if e.shape != np.asarray(acc.dvec).shape:
            raise Refusal('direction-shape', f"a readout direction of shape {e.shape}, the residual's {acc.dvec.shape}")
        return _fans([_Spec(ch, read, acc.gamma_f * e, ch.xf['clean'], ch.xf['arm'], ch.L, ch.L)], ro)[0]
    if kind[0] == 'unit':
        _k, l, j, side = kind
        if not (0 <= l < ch.L and 0 <= j < ch.d_ff):
            raise Refusal('unknown-neuron', f"{read}: outside the record's {ch.L} layers of {ch.d_ff} neurons")
        g2, Wg, Wu = _unit_rows(get, unit_rows, l, [j])
        y = g2 * (Wg[0] if side == 'gate' else Wu[0])
        return _fans([_Spec(ch, read, y, ch.s('clean', l), ch.s('arm', l), l + 1, l)], ro)[0]
    _k, m, h = kind
    return head_change(acc, rec_out, arm, (m, h), get=get, cfg=cfg, rows_of=ro, pair=pair, qkv_bias=qkv_bias)['route']

def _head_nodes(todo: Sequence, path, rows_of: Callable, depth: str, group: int=192) -> list:
    """Head nodes [(change, name, m, h, parents, pair)] -> [(node, the fans stepped from)] (CHANGE20_heads' head node,
    lifted). A head's change at the read position under a read-position arm, from the two records (nothing held fixed):
    ITS READ, the routing log-odds S[p, s1] - S[p, s2] (`unit_reads`' head arithmetic: `_head_state` and `_route_group`'s
    covector) of the pair the change moves most (s1 the key position whose attention rises most, s2 the one that falls
    most: a declared rule) unless declared, its change split in the neurons' terms with the scale's two terms and
    `key.p`, the key at p's own change read by the arm's query (zero unless p is in the pair); ITS OWN MAP, its write
    O_h (sum_s pat_s v_s), whose change under a read-position arm is the pattern row at p and its own value at p only
    (earlier keys and values are the clean run's, causal attention), given by three dividends -- pattern alone, value
    alone, joint -- each projected on every parent read's covector (the parent's term is the projection of the head's
    change: tied); ITS OWN INPUTS AT p, its value at p read along each parent's covector (pat_p times its change is the
    value dividend, dpat_p times it the joint: tied) and, when p is in the pair, its key at p read by the arm's query (its
    change is `key.p`: tied). THE DECLARED DEPTH FOR A HEAD: its routing read is always stepped from; its value reads only
    when its change along its parents is value-led under both orderings (`value_led`); its key read only when `key.p` is
    in the routing read's set at the declared depth. Every read is computed either way. Refused: a seq arm (its keys and
    values at earlier positions change too: `not-on-this-path`), a record without the head's block declared
    (`not-on-this-path`, `unit_reads._stored_rows`), a membership, pattern or write tie past the owner's tolerances
    (`record-inconsistent`)."""
    import numpy as np
    from ..backends import norm_sigma
    from ..backends.llama import rms_forward
    route_specs, prep = ([], [])
    for ch, nm, m, h, parents, pair in todo:
        p, n = (ch.p, ch.n)
        if p < 1:
            raise Refusal('no-pair', f'{nm}: a routing margin needs two key positions')
        ra = ch.rec_out['rec'][ch.arm]
        if 'attn_in' in ra and int(ra.get('attn_at', -1)) != p:
            raise Refusal('not-on-this-path', f"{nm}: arm {ch.arm} is not a read-position arm (its keys and values before position {p} change too); a head's change is split here for a row arm")
        xa_c = R._stored_rows(ch.rec_out, 'clean', m, p, nm)
        xa_a = R._stored_rows(ch.rec_out, ch.arm, m, p, nm)
        for side, xa in (('clean', xa_c), ('arm', xa_a)):
            e_mem = float(np.max(np.abs(ch.r(side, m) - xa[p])))
            if e_mem > R.MEMBERSHIP_TOL * (float(np.max(np.abs(xa[p]))) or 1.0):
                raise Refusal('record-inconsistent', f"{nm}: the {side} record's writes upstream of block {m} miss its recorded input row at position {p} by {e_mem:.2e}")
        hc = R._head_state(path, None, m, h, xa_c, p, n)
        ha = R._head_state(path, None, m, h, xa_a, p, n)
        pats = []
        for key in ('clean', ch.arm):
            pr = (ch.rec_out['rec'][key].get('pat') or {}).get((m, h))
            if pr is None:
                raise Refusal('not-on-this-path', f'{nm}: the {key} record holds no pattern row of head {m}.{h} (declare the head to the executor)')
            pats.append(np.asarray(pr, np.float64)[:p + 1])
        pc, pa = pats
        e_pat = max(float(np.max(np.abs(R._softmax_row(hc['scores']) - pc))), float(np.max(np.abs(R._softmax_row(ha['scores']) - pa))))
        if not e_pat <= R.PARENT_TOL:
            raise Refusal('record-inconsistent', f"{nm}: the pattern recomputed from the rows and the weights misses the executor's by {e_pat:.2e}")
        dp = pa - pc
        if pair is not None:
            s1, s2 = (int(pair[0]), int(pair[1]))
            if not (0 <= s1 <= p and 0 <= s2 <= p and (s1 != s2)):
                raise Refusal('pair-shape', f'{nm}: pair {pair} at read position {p}')
        else:
            s1, s2 = (int(np.argmax(dp)), int(np.argmin(dp)))
            if s1 == s2:
                s2 = 0 if s1 != 0 else 1
        cs, sn = (hc['cos'][p], hc['sin'][p])
        dKc, dKa = (hc['Kt'][s1] - hc['Kt'][s2], ha['Kt'][s1] - ha['Kt'][s2])
        Yc = hc['g_a'] * (hc['Wq_h'] @ R._rot_t(dKc, cs, sn)) * hc['scale']
        Ya = ha['g_a'] * (ha['Wq_h'] @ R._rot_t(dKa, cs, sn)) * ha['scale']
        rbq = R._rot(hc['bq_h'], cs, sn)
        b_c = float(hc['scale'] * (rbq @ dKc)) if hc['has_bq'] else 0.0
        b_a = float(ha['scale'] * (rbq @ dKa)) if ha['has_bq'] else 0.0
        route_specs.append(_Spec(ch, f'{nm}.route', Yc, xa_c[p], xa_a[p], m, m, y_arm=Ya, b0=b_c, b1=b_a, eps=float(hc['eps'])))
        r_tie = max(abs(float(xa_c[p] @ Yc) / norm_sigma(xa_c[p], False, hc['eps']) + b_c - float(hc['scores'][s1] - hc['scores'][s2])), abs(float(xa_a[p] @ Ya) / norm_sigma(xa_a[p], False, ha['eps']) + b_a - float(ha['scores'][s1] - ha['scores'][s2])))
        prep.append(dict(ch=ch, nm=nm, m=m, h=h, parents=list(parents), xa_c=xa_c, xa_a=xa_a, hc=hc, ha=ha, pc=pc, pa=pa, dp=dp, s1=s1, s2=s2, route_tie=r_tie))
    routes = _fans(route_specs, rows_of, group)
    extra_specs, extra_of = ([], [])
    for k, P_ in enumerate(prep):
        ch, m, h, nm = (P_['ch'], P_['m'], P_['h'], P_['nm'])
        p = ch.p
        ln1, _b, eps1, Wv, bv = path.attn_value_path(None, m)
        Oh = np.asarray(path.head_out_proj(None, m), np.float64)[h]
        Wv_h = np.asarray(Wv, np.float64)[:, h, :]
        bv_h = np.asarray(bv, np.float64)[h]
        Vc = rms_forward(P_['xa_c'], ln1, eps1) @ Wv_h + bv_h
        va = rms_forward(P_['xa_a'][p:p + 1], ln1, eps1)[0] @ Wv_h + bv_h
        pc, pa, dp = (P_['pc'], P_['pa'], P_['dp'])
        wc, wa = (pc @ Vc @ Oh, (pa[:p] @ Vc[:p] + pa[p] * va) @ Oh)
        w0, w1 = (ch.w['clean']['heads'][m, h], ch.w['arm']['heads'][m, h])
        e_w = max(float(np.max(np.abs(wc - w0))), float(np.max(np.abs(wa - w1))))
        if e_w > R.PARENT_TOL * max(1.0, float(np.max(np.abs(w0))), float(np.max(np.abs(w1)))):
            raise Refusal('record-inconsistent', f"{nm}: its write recomputed from its pattern and values misses the record's by {e_w:.2e}")
        Dp, Dv, Dj = (dp @ Vc @ Oh, pc[p] * (va - Vc[p]) @ Oh, dp[p] * (va - Vc[p]) @ Oh)
        dH = ch.dh[m, h]
        P_['ties'] = {'route': P_['route_tie'], 'write': e_w, 'dividends': float(np.max(np.abs(Dp + Dv + Dj - dH))), 'parent_term': 0.0}
        par = []
        for pt in P_['parents']:
            y = np.asarray(pt['cov'], np.float64)
            tp = float(dH @ y)
            P_['ties']['parent_term'] = max(P_['ties']['parent_term'], abs(tp - float(pt['term'])) / max(1.0, abs(float(pt['term']))))
            par.append({'read': pt['read'], 'term': float(pt['term']), 'pattern': float(Dp @ y), 'value': float(Dv @ y), 'joint': float(Dj @ y)})
            Zv = P_['hc']['g_a'] * (Wv_h @ (Oh @ y))
            extra_specs.append(_Spec(ch, f"{nm}.value@{pt['read']}", Zv, P_['xa_c'][p], P_['xa_a'][p], m, m, eps=float(P_['hc']['eps'])))
            extra_of.append((k, 'value', len(par) - 1))
        P_['par'] = par
        s1, s2 = (P_['s1'], P_['s2'])
        if p in (s1, s2):
            ha = P_['ha']
            st1 = norm_sigma(P_['xa_a'][p], False, ha['eps'])
            qa = R._rot(ha['Wq_h'].T @ (ha['g_a'] * P_['xa_a'][p] / st1) + ha['bq_h'], ha['cos'][p], ha['sin'][p])
            Wk_h = np.asarray(path.attn_qk_path(None, m, ch.n)[5], np.float64)[:, h, :]
            sgn = 1.0 if s1 == p else -1.0
            Zk = sgn * ha['scale'] * ha['g_a'] * (Wk_h @ R._rot_t(qa, ha['cos'][p], ha['sin'][p]))
            extra_specs.append(_Spec(ch, f'{nm}.key', Zk, P_['xa_c'][p], P_['xa_a'][p], m, m, eps=float(ha['eps'])))
            extra_of.append((k, 'key', None))
    extras = _fans(extra_specs, rows_of, group) if extra_specs else []
    keyf: dict = {}
    for (k, what, i), f in zip(extra_of, extras):
        P_ = prep[k]
        if what == 'value':
            x = P_['par'][i]
            x['value_read'] = f
            p = P_['ch'].p
            d_v = abs(float(P_['pc'][p]) * f.change - x['value']) / max(1.0, abs(x['value']))
            d_j = abs(float(P_['dp'][p]) * f.change - x['joint']) / max(1.0, abs(x['joint']))
            P_['ties']['value_read'] = max(P_['ties'].get('value_read', 0.0), d_v, d_j)
        else:
            keyf[k] = f
    out = []
    for k, (P_, rf) in enumerate(zip(prep, routes)):
        PP = sum((Fraction(x['pattern']) for x in P_['par']), Fraction(0))
        VV = sum((Fraction(x['value']) for x in P_['par']), Fraction(0))
        JJ = sum((Fraction(x['joint']) for x in P_['par']), Fraction(0))
        led = value_led(PP, VV, JJ)
        _mins, rstep = rf.sets(depth)
        kf = keyf.get(k)
        if kf is not None:
            P_['ties']['key_read'] = abs(kf.change - float(rf.key)) / max(1.0, abs(float(rf.key)))
        key_go = kf is not None and KEY_TERM in rstep
        steps = [rf] + ([x['value_read'] for x in P_['par']] if led else []) + ([kf] if key_go else [])
        for x in P_['par']:
            x['stepped'] = bool(led)
        ch = P_['ch']
        p = ch.p
        node = {'kind': 'head', 'name': P_['nm'], 'block': P_['m'], 'head': P_['h'], 'p': p, 'pair': (P_['s1'], P_['s2']), 'pat_p': (float(P_['pc'][p]), float(P_['pa'][p])), 'dpat_pair': (float(P_['dp'][P_['s1']]), float(P_['dp'][P_['s2']])), 'route': rf, 'parents': P_['par'], 'key_read': kf, 'key_stepped': bool(key_go), 'value_led': bool(led), 'lead': change_lead(PP, VV, JJ, ('pattern', 'value')) if P_['par'] else 'no parent', 'ties': P_['ties']}
        out.append((node, steps))
    return out

def head_change(acc: StepAccount, rec_out: Mapping, arm: str, head: tuple, *, get: Callable, cfg: Mapping, parents: Sequence | None=None, rows_of: Callable | None=None, pair: tuple | None=None, qkv_bias: bool=False, depth: str='half') -> dict:
    """A HEAD'S CHANGE AT THE READ POSITION (`_head_nodes`' node for one head (m, h) of a read-position arm): its routing
    read's change fan, its own map's three dividends along each parent covector, its value read along each and its key
    read, `value_led` and `change_lead` (("pattern", "value")). `parents`: [{"read", "term", "cov"}], cov a parent read's
    covector at the clean scale (a ChangeFan's `covector`); by default the readout along the account's pair direction.
    The record must hold block m's rows and the head's pattern rows (the executor's declared heads, A20 lane HEADS20)."""
    import numpy as np
    from ..backends import norm_sigma
    ch = _Change(acc, rec_out, arm)
    m, h = (int(head[0]), int(head[1]))
    if not (0 <= m < ch.L and 0 <= h < ch.NH):
        raise Refusal('unknown-head', f"{head}: outside the record's {ch.L} blocks of {ch.NH} heads")
    nm = f'w.h.{m}.{h}'
    if parents is None:
        y = acc.gamma_f * np.asarray(acc.dvec, np.float64) / norm_sigma(ch.xf['clean'], False, ch.eps)
        parents = [{'read': 'readout', 'term': float(ch.dh[m, h] @ y), 'cov': y}]
    path = R._StoredAttention(get, cfg, qkv_bias)
    (node, _steps), = _head_nodes([(ch, nm, m, h, list(parents), pair)], path, _rows_of(get, rows_of), depth)
    return node

def step_back_change(rows, arm: str, part: Iterable, *, get: Callable, cfg: Mapping, depth: str, heads: str, rows_of: Callable | None=None, unit_rows: Callable | None=None, qkv_bias: bool=False, max_nodes: int | None=None, group: int=192) -> list:
    """THE STEP BACK ON THE CHANGE (CHANGE20_step's frontier and CHANGE20_heads' head nodes, lifted): from the decision's
    change at the readout down through the units (and heads) whose change carries it, each node's change read exactly from
    the two recorded computations (the clean record and the recorded arm `arm`); nothing is held fixed. `rows`: one
    (acc, rec_out) or (acc, rec_out, arm_dvec), or a sequence of them (every row's units of a layer read in one product).
    ROOTS: the readout's change fan along the account's pair d and, with `arm_dvec` (the arm's class pair U[v'] - U[c']
    when the class selector switches), along d' ("readout.d2"); both seed the frontier. WHICH NODES ARE STEPPED BACK TO,
    the declared depth (explicit, no default): the members of each read's set at `depth` ("half": FM.308's fewest members
    that alone close half the change; "minimum": the full minimum set) that are neurons not in `part` (the arm's removed
    members are sources: a removed member's change is minus its clean activation) and, with `heads="read"`, heads
    (`_head_nodes`' declared depth); `heads="leaf"` leaves a head a leaf with its exact term (CHANGE20_step's form). The
    embedding, the scale terms, `key.p` and the removed members are leaves. The levels are taken from the top layer down;
    in each, the neurons of layer l are read before the heads of block l (a unit reads its own block's heads). A UNIT
    NODE: its gate and up reads' change fans (UIR.1 at its branch input) and its own map, `unit_dividends` (the three
    dividends, both orderings, `change_lead`) with `dividend_closure`; its activations tied to silu(g) v recomputed on both
    records (`record-inconsistent` past PARENT_TOL). `max_nodes` caps the nodes read a row: what is left is listed in
    `unread` and the route does not close. Returns one dict a row: {"key", "arm", "depth", "heads", "roots", "nodes"
    (name -> node), "order" (the nodes in reading order), "edges" ((parent read, child, term), ...), "leaves" (name ->
    [(parent read, term)]), "unread", "closes", "steps" (read -> its set at the depth), "ties"}. A block's change is its
    sublayers' changes at their own states (Lean `serial_block_change`, Algebra/FiniteChanges.lean 499), so each node's
    read at its own input is exact. THE CLEAN DECISION'S STEP BACK is `step_back` / `step_back_stored` (the minimum sets
    of the clean reads): it reads the clean chain, which can name a unit that carries none of the change (the cells' decoy)."""
    import numpy as np
    if depth not in CHANGE_DEPTHS:
        raise Refusal('unknown-depth', f'{depth}: one of {CHANGE_DEPTHS}')
    if heads not in CHANGE_HEADS:
        raise Refusal('unknown-heads', f'{heads}: one of {CHANGE_HEADS}')
    one = isinstance(rows, tuple) and len(rows) in (2, 3) and isinstance(rows[0], StepAccount)
    items = [rows] if one else list(rows)
    P = {str(u) for u in part}
    ro = _rows_of(get, rows_of)
    path = R._StoredAttention(get, cfg, qkv_bias) if heads == 'read' else None
    S = []
    for it in items:
        acc, rec_out = (it[0], it[1])
        d2 = it[2] if len(it) > 2 else None
        S.append({'acc': acc, 'ch': _Change(acc, rec_out, arm), 'd2': d2, 'roots': {}, 'nodes': {}, 'order': [], 'edges': [], 'leaves': {}, 'unread': [], 'steps': {}, 'pend_n': {}, 'pend_h': {}, 'ties': {'closure_split': 0.0, 'closure_total': 0.0, 'act': 0.0, 'dividend_closure': 0.0}})

    def note(st, f):
        sc_ = max(1.0, abs(f.clean), abs(f.arm), abs(f.A1))
        st['ties']['closure_split'] = max(st['ties']['closure_split'], abs(f.closure_split) / sc_)
        st['ties']['closure_total'] = max(st['ties']['closure_total'], abs(f.closure_total) / sc_)

    def seed(st, f):
        note(st, f)
        _mins, step = f.sets(depth)
        st['steps'][f.read] = step
        for nm in step:
            t = f.term(nm)
            if nm.startswith('n') and '.' in nm and (nm not in P):
                st['edges'].append((f.read, nm, t))
                if nm not in st['nodes']:
                    L, j = R._neuron(nm)
                    st['pend_n'].setdefault(L, set()).add(j)
            elif nm.startswith('w.h.') and heads == 'read':
                if nm in st['nodes']:
                    raise Refusal('step-order', f'{nm}: named by {f.read} after it was read')
                st['edges'].append((f.read, nm, t))
                st['pend_h'].setdefault(nm, []).append({'read': f.read, 'term': t, 'cov': f.covector})
            else:
                st['leaves'].setdefault(nm, []).append((f.read, t))
    root_specs = []
    for st in S:
        acc, ch = (st['acc'], st['ch'])
        root_specs.append((st, _Spec(ch, 'readout', acc.gamma_f * acc.dvec, ch.xf['clean'], ch.xf['arm'], ch.L, ch.L)))
        if st['d2'] is not None:
            d2 = np.asarray(st['d2'], np.float64)
            if d2.shape != np.asarray(acc.dvec).shape:
                raise Refusal('direction-shape', f"the arm's pair direction of shape {d2.shape}")
            root_specs.append((st, _Spec(ch, 'readout.d2', acc.gamma_f * d2, ch.xf['clean'], ch.xf['arm'], ch.L, ch.L)))
    for (st, _sp), f in zip(root_specs, _fans([sp for _st, sp in root_specs], ro, group)):
        st['roots'][f.read] = f
        seed(st, f)
    L_n = S[0]['ch'].L if S else 0
    for lev in range(L_n - 1, -1, -1):
        todo = []
        for st in S:
            for j in sorted(st['pend_n'].pop(lev, ())):
                nm = f'n{lev}.{j}'
                if nm in st['nodes']:
                    continue
                if max_nodes is not None and len(st['nodes']) >= int(max_nodes):
                    st['unread'].append(nm)
                    continue
                todo.append((st, j))
        if todo:
            js = sorted({j for _st, j in todo})
            col = {j: c for c, j in enumerate(js)}
            g2, Wg, Wu = _unit_rows(get, unit_rows, lev, js)
            specs = []
            for st, j in todo:
                ch = st['ch']
                x0, x1 = (ch.s('clean', lev), ch.s('arm', lev))
                specs.append(_Spec(ch, f'n{lev}.{j}.gate', g2 * Wg[col[j]], x0, x1, lev + 1, lev))
                specs.append(_Spec(ch, f'n{lev}.{j}.up', g2 * Wu[col[j]], x0, x1, lev + 1, lev))
            fans = _fans(specs, ro, group)
            for k, (st, j) in enumerate(todo):
                fg, fu = (fans[2 * k], fans[2 * k + 1])
                ch, nm = (st['ch'], f'n{lev}.{j}')
                a, a1 = (float(ch.w['clean']['act'][lev, j]), float(ch.w['arm']['act'][lev, j]))
                tc, ta = (silu(fg.clean) * fu.clean - a, silu(fg.arm) * fu.arm - a1)
                if abs(tc) > R.PARENT_TOL * max(1.0, abs(a)) or abs(ta) > R.PARENT_TOL * max(1.0, abs(a1)):
                    raise Refusal('record-inconsistent', f"{nm}: the record's activations miss silu(g) v recomputed from the branch inputs by {max(abs(tc), abs(ta)):.2e}")
                node = {'kind': 'neuron', 'name': nm, 'layer': lev, 'a': a, 'a_arm': a1, 'change': a1 - a, 'tie_clean': tc, 'tie_arm': ta, 'reads': {'gate': fg, 'up': fu}}
                node.update(unit_dividends(fg.clean, fg.arm, fu.clean, fu.arm))
                node['dividend_closure'] = node['change'] - math.fsum(node['dividends'].values())
                st['ties']['act'] = max(st['ties']['act'], abs(tc) / max(1.0, abs(a)), abs(ta) / max(1.0, abs(a1)))
                st['ties']['dividend_closure'] = max(st['ties']['dividend_closure'], abs(node['dividend_closure']) / max(1.0, abs(a), abs(a1)))
                st['nodes'][nm] = node
                st['order'].append(nm)
                seed(st, fg)
                seed(st, fu)
        if heads != 'read':
            continue
        htodo = []
        for st in S:
            for nm in sorted(st['pend_h']):
                if int(nm.split('.')[2]) != lev:
                    continue
                pars = st['pend_h'].pop(nm)
                if max_nodes is not None and len(st['nodes']) >= int(max_nodes):
                    st['unread'].append(nm)
                    continue
                htodo.append((st, (st['ch'], nm, lev, int(nm.split('.')[3]), pars, None)))
        if htodo:
            for (st, _it), (node, steps) in zip(htodo, _head_nodes([it for _st, it in htodo], path, ro, depth, group)):
                st['nodes'][node['name']] = node
                st['order'].append(node['name'])
                for tk, tv in node['ties'].items():
                    st['ties'][f'head.{tk}'] = max(st['ties'].get(f'head.{tk}', 0.0), float(tv))
                for x in node['parents']:
                    note(st, x['value_read'])
                if node['key_read'] is not None:
                    note(st, node['key_read'])
                for f in steps:
                    seed(st, f)
    out = []
    for st in S:
        left = st['unread'] + [f'n{L}.{j}' for L, js in st['pend_n'].items() for j in sorted(js)] + list(st['pend_h'])
        out.append({'key': st['acc'].key, 'arm': arm, 'depth': depth, 'heads': heads, 'roots': st['roots'], 'nodes': st['nodes'], 'order': tuple(st['order']), 'edges': tuple(st['edges']), 'leaves': st['leaves'], 'unread': tuple(left), 'closes': not left, 'steps': st['steps'], 'ties': st['ties']})
    return out
