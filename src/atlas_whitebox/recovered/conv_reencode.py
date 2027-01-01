"""recovered/conv_reencode.py -- THE CONSUMER-READ RE-ENCODING OF THE CONVOLUTIONAL COMPOSER, AND ITS LOCALIZER
(Plan 4 Part B under Option A, lane L-B2, 2026-11-23; `--recovered-conv-reencode-check` gates it).

`convnet.Affine` caps its shared symbols at K: when the count passes K every live form is order-reduced together by
`affine.reduce_forms` with NO weights (convnet.py 575-586), so the symbols kept are the heaviest by l1, whatever the
decision downstream reads. This module is that backend with the decision's read declared: `ConsumerAffine`, a subclass
that changes ONLY which symbols an order reduction keeps and how the dropped mass is re-encoded, through the three
owned reducers, and a localizer that types the decision margin's radius as `repair_loop` terms. Every transformer, the
promotion and the soundness argument are `convnet.Affine`'s; every reduction is an owned sound re-encoding (any kept
set, any weights, any read rows: `reduce_forms` 534-535, `blockwise.reencode`, `affine.project_merge`).

THE MODES (one reduction event: the live forms X after program node m, budget b = K//2 - live as convnet's own):
  plain      convnet's own: `reduce_forms(X, b)` (unweighted l1), then the error terms above tau promoted.
  weighted   `reduce_forms(X, b, w)`, w the consumer's weights per live form (S-BL2.0), then the same promotion.
  exact      the kept set `blockwise.select_keep(merge_losses(X, R, omega), b)` -- the b symbols of largest exact loss
             along the declared read family R (rows over the live coordinates, weights omega), optimal over every kept
             set of size b by the exchange argument (blockwise docstring, THE EXACT LOSS OBJECTIVE) -- and the plain
             merge as the owned re-encoding `blockwise.reencode(X, keep, None)` (RC-BW-REENC: the dropped mass and the
             error terms one fresh symbol per coordinate). Along R the support grows by EXACTLY the dropped symbols'
             loss sum; so at one event exact's loss <= min(weighted's, plain's) (each keeps b symbols; a theorem of
             the objective, the kernel's `CoarseningSlack`). Weighted against plain is a measurement, never a claim.
  projected  `affine.project_merge(X, keep, A)` with A = `blockwise.read_basis(R, "qr")` (P = A^T), keep by
             `select_symbols(X, b - p, w)`, as `affine._Zono.end_block` uses it (1285-1291): along every read in A's
             row space the merged radius equals the keep-everything radius; then the error terms above tau promoted.
Above the realized symbol count no event occurs and every mode IS `convnet.Affine`, bit for bit.

S-BL2.0 (THE READS AND THE WEIGHTS, stated before the code). The reads come from Codex's released
`decision_families._query_adjoint(graph, nodes, cut, val, coef)` (float64 reverse mode, "nominates only"), keyed by graph
store id, through `Binding.binding`'s records (source, kind, arguments, implementation) onto program node names:
  (i)   a program node n that is a record's whole implementation ([source]) reads adj[source] flattened in C order, which
        is ConvProgram's channel-major (c, y, x) flattening of the store's (C, H, W);
  (ii)  a broadcast record (implementation [source + ':shared-channel-read', source]) gives its select the per-element
        summand of the owner's channel sum at the broadcast's second input -- ay * x for broadcast_multiply (x the
        record's first argument's value), ay for broadcast_add -- and its main node ay = adj[source]: the select's
        output feeds the product (or sum) elementwise, so these ARE its output's adjoint, and their channel sums are
        the owner's own adj[argument 1] contributions;
  (iii) the program's input reads adj[input id]; a node absent from adj reads nothing, and its weight is 1;
  (iv)  weighted: w_n = sum_u omega_u |r_u,n| over the declared read family (one pair: the plan's |adj[n]|);
  (v)   THE CUT READ (found at the definitions; the plan's S-BL2.0 named the total). `_query_adjoint` sweeps exactly the
        `nodes` it is handed and never reads `cut`; called on the graph nodes AFTER an event's source node (`suffix`), its
        adj at each live store is the margin's partial derivative with every other live value held fixed: the decision's
        first-order read on the live forms. The TOTAL (the chain from the input port) equals it only when no live value
        descends from another; inside a residual block (the block's input live beside its body) the total counts the
        path through the live descendant twice. The exact and projected modes read R from the cut adjoint; any R and
        any w are sound, so the statement fixes tightness, never soundness.
This module imports no `decision_families` (kernel-only): `program_reads` maps an adjoint the caller computed, and a
`reads` callable (node name, live names) -> read dicts lets the caller supply the cut read per event.

S-BL3.0 (THE LOCALIZER'S TYPES, stated before the code). The margin form m = f_i - f_j has row g = G[:, i] - G[:, j]
and radius sum_g |g_g| + e_i + e_j (`convnet.Affine.attribute`'s split, `diff_bounds` outward). Of `repair_loop.TYPES`
(47-48) no type is a first-order original-coordinate term of an ideal margin; this producer's use of two of them:
  variation      a symbol with tag -1 (an input symbol; `Binding.box_form` makes one per varying original coordinate):
                 exactly that coordinate's first-order spread of the margin, attained at the sign corner
                 (`boxSupport_attained`); interval [0, |g_g|], lo = |g_g| only for a symbol the caller certifies
                 attained (the sign corner read exactly, as EXTM S6 read it through `box_ideal_chart`); sites [the input,
                 the coordinate];
  weak-support   a symbol promoted at a node whose transformer relaxes -- logistic (the mean-value remainder), mul (the
                 quadratic term), tanh (its hull), relu at a STRADDLING coordinate (the zonotope relaxation's mu) -- the
                 relaxation's slack, its float rounding promoted with it an upper-bound inclusion; interval [0, |g_g|],
                 sites [the node, the element]. Also a symbol made at a re-encoding event (tag -2 - r): the dropped mass
                 of every origin, re-encoded per coordinate -- the reducer's slack, an upper-bound inclusion of the
                 dropped terms; sites [the event, the form, the element]. An uncapped run makes none.
  (the F_R float accounting) a symbol promoted at any other node (add, relu at a non-straddling coordinate, or a kind the
                 caller added to `promote`) and e_i + e_j: not a cause of the observer -- the real program has no
                 rounding -- reported beside the terms as `operational`, never a term, never in `blame`.
The terms are `repair_loop.blame`'s input shape: {type, lo, hi, sites, owner} with exact rational bounds.

THE SPLIT. `split(form, g)` is `blockwise.split_interface` on one symbol (RC-BW-SPLIT: the union of the pieces is the
set): on a box form, the input box halved along symbol g's coordinate. On a margin linear in the input the split gains
|g_g| / 2 on each half -- `boxSupport`'s closed form, the term halved; a coordinate the margin does not read gains 0.

IMPORTS: `affine`, `blockwise`, `convnet` and `certificates`, byte-equal in tools and the kernel package, so a cut ships
this module beside `Binding`.
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from fractions import Fraction
import numpy as np
from . import affine as AF
from . import blockwise as BW
from . import convnet as C
Refusal = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Refusal', extra='optional')
MODES = ('plain', 'weighted', 'exact', 'projected')
TERM_TYPES = ('variation', 'weak-support')
RELAXING = ('logistic', 'mul', 'tanh')
BROADCASTS = ('broadcast_multiply', 'broadcast_add')
OWNER = 'conv-reencode-localizer'

def _flat(a):
    return np.asarray(a, np.float64).reshape(-1)

def program_reads(records, adj, val=None, program=None, input_id=None) -> dict:
    """S-BL2.0 (i)-(iii): `_query_adjoint`'s store-keyed adjoint `adj` as signed reads on program nodes, through
    `Binding.binding`'s `records`; `val` (the stores at the point) is needed for a broadcast product's select. With
    `program`, every name is checked to be a node of it and every read to have its size."""
    out = {}
    if input_id is None and program is not None:
        input_id = program.nodes[0].name
    if input_id is not None and input_id in adj:
        out[input_id] = _flat(adj[input_id])
    for r in records:
        impl, kind, src = (list(r['implementation']), r['kind'], r['source'])
        if not impl:
            continue
        if kind in BROADCASTS:
            if impl != [src + ':shared-channel-read', src]:
                raise Refusal('reads-binding', f"{src}: a broadcast's implementation is {impl}")
            if src not in adj:
                continue
            ay = _flat(adj[src])
            if kind == 'broadcast_multiply':
                a0 = r['arguments'][0]
                if val is None or a0 not in val:
                    raise Refusal('reads-value', f"{src}: the product's select needs the value of {a0}")
                out[impl[0]] = ay * _flat(val[a0])
            else:
                out[impl[0]] = ay.copy()
            out[src] = ay
        else:
            if impl != [src]:
                raise Refusal('reads-binding', f"{src}: an implementation {impl} is not the source's one node")
            if src in adj:
                out[src] = _flat(adj[src])
    if program is not None:
        for n, a in out.items():
            if n not in program.by_name:
                raise Refusal('reads-binding', f'{n} is not a node of the program')
            if a.size != C._size(program.by_name[n].shape):
                raise Refusal('reads-shape', f'{n}: a read of {a.size} on a node of {C._size(program.by_name[n].shape)}')
    return out

def suffix(records, after) -> list:
    """S-BL2.0 (v): the graph node ids whose program nodes run AFTER program node `after` (the program input: every
    record) -- the `nodes` the owner sweeps for the cut read at an event after `after`. A broadcast's select is
    followed by its own record's main node."""
    srcs = [r['source'] for r in records]
    for i, r in enumerate(records):
        impl = list(r['implementation'])
        if after in impl:
            return srcs[i + 1:] if impl[-1] == after else srcs[i:]
    return srcs

class ConsumerAffine(C.Affine):
    """`convnet.Affine` with the decision's read declared at its order reductions (the module docstring's modes).
    `reads`: None, a dict {program node: signed read}, a list of such dicts (a read family), or a callable
    (event node name, live names) -> a dict or a list of dicts. `omega`: the family's weights (default 1 each).
    `weights`: None (from `reads`, S-BL2.0 (iv)), a dict {name: w} or a callable like `reads`. `record`: keep every
    event's live forms before and after (a cell's input; memory). The event ledger is `events`."""

    def __init__(self, native=None, ledger=None, K: int=6144, promote=C.PROMOTE_DEFAULT, tau: float=1e-11, *, mode: str='plain', reads=None, omega=None, weights=None, record: bool=False):
        super().__init__(native, ledger, K, promote, tau)
        if mode not in MODES:
            raise Refusal('reencode-mode', f'{mode}: one of {MODES}')
        if mode in ('exact', 'projected') and reads is None:
            raise Refusal('reencode-reads', f'the {mode} mode needs the declared read family')
        self.mode, self.reads, self.omega, self.weights, self.record = (mode, reads, omega, weights, bool(record))
        self.site_form = np.zeros(0, np.int64)
        self.site_elem = np.zeros(0, np.int64)
        self.forms = []
        self.ops = {}
        self.straddle = {}
        self.events = []
        self._cur = None

    def _code(self, name):
        if name not in self.forms:
            self.forms.append(name)
        return self.forms.index(name)

    def _sites(self, code, elems):
        self.site_form = np.concatenate([self.site_form, np.full(len(elems), code, np.int64)])
        self.site_elem = np.concatenate([self.site_elem, np.asarray(elems, np.int64)])

    def take(self, x):
        k0 = self.k
        x = super().take(x)
        if x.k > k0:
            rows = x.G[k0:x.k]
            nnz = np.count_nonzero(rows, axis=1)
            first = np.argmax(rows != 0, axis=1)
            self._sites(-1, np.where(nnz == 1, first, -1))
        return x

    def _promote(self, f, tag):
        idx = np.flatnonzero(f.e > self.tau)
        out = super()._promote(f, tag)
        if idx.size:
            self._sites(self._code(self._cur), idx)
        return out

    def after(self, nd, env):
        self._cur = nd.name
        self.ops[nd.name] = nd.op
        return super().after(nd, env)

    def relu(self, nd, x):
        lo, hi = x.hull()
        self.straddle[nd.name] = (hi > 0) & (lo < 0)
        return AF.relu(x)

    def _family(self, nd, names, forms):
        """(R [m, N] over the live coordinates in env order, omega [m], the read dicts) or (None, None, [])."""
        rd = self.reads
        if rd is None:
            return (None, None, [])
        if callable(rd):
            rd = rd(nd.name, names)
        rd = [rd] if isinstance(rd, dict) else list(rd)
        rows = []
        for u in rd:
            parts = []
            for n, f in zip(names, forms):
                a = u.get(n)
                if a is None:
                    parts.append(np.zeros(f.n))
                else:
                    a = _flat(a)
                    if a.size != f.n:
                        raise Refusal('reads-shape', f'{n}: a read of {a.size} on a live form of {f.n}')
                    parts.append(a)
            rows.append(np.concatenate(parts))
        R = np.vstack(rows) if rows else np.zeros((0, sum((f.n for f in forms))))
        om = np.ones(R.shape[0]) if self.omega is None else np.asarray(self.omega, np.float64)
        if om.shape != (R.shape[0],):
            raise Refusal('reads-omega', f'{om.shape} weights for {R.shape[0]} reads')
        return (R, om, rd)

    def _weights(self, nd, names, forms, R, om, rd):
        """S-BL2.0 (iv): w per live form; a form no read names weighs 1."""
        ws = self.weights
        if ws is not None:
            if callable(ws):
                ws = ws(nd.name, names)
            return [np.ones(f.n) if ws.get(n) is None else np.abs(_flat(ws[n])) for n, f in zip(names, forms)]
        if R is None:
            return None
        off = np.concatenate([[0], np.cumsum([f.n for f in forms])]).astype(np.int64)
        W = np.abs(R).T @ om
        named = {n for u in rd for n in u}
        return [W[off[t]:off[t + 1]] if n in named else np.ones(f.n) for t, (n, f) in enumerate(zip(names, forms))]

    def _support(self, forms, R, om):
        return float(om @ BW.supports(forms, R)) if R is not None and R.shape[0] else None

    def reduce(self, env, nd):
        names = list(env)
        forms = [env[n] for n in names]
        live = sum((f.n for f in forms))
        k0 = self.k
        r = len(self.events)
        tag = -2 - r
        R, om, rd = self._family(nd, names, forms)
        w = self._weights(nd, names, forms, R, om, rd) if self.mode in ('weighted', 'projected') else None
        lam = BW.merge_losses(forms, R, om) if R is not None and R.shape[0] else None
        A = P = None
        if self.mode == 'projected':
            A, P = BW.read_basis(R, 'qr')
            budget = max(0, self.K // 2 - live - A.shape[0])
        else:
            budget = max(0, self.K // 2 - live)
        ev = dict(event=r, node=nd.name, mode=self.mode, K=self.K, live=int(live), symbols_before=int(k0), budget=int(budget))
        if lam is not None:
            rules = {'plain': AF.select_symbols(forms, budget), 'weighted': AF.select_symbols(forms, budget, w if w is not None else self._weights(nd, names, forms, R, om, rd)), 'exact': BW.select_keep(lam, budget)}
            ev['predicted'] = {k: float(np.sum(lam) - np.sum(lam[v])) for k, v in rules.items()}
            ev['support_before'] = self._support(forms, R, om)
            if self.mode == 'projected':
                lp = BW.merge_losses(forms, R, om, A=A, P=P)
                ev['predicted_projected'] = float(np.sum(lp) - np.sum(lp[AF.select_symbols(forms, budget, w)]))
        before = [AF.Form(f.c.copy(), f.G.copy(), f.e.copy()) for f in forms] if self.record else None
        if self.mode in ('plain', 'weighted'):
            out, keep = AF.reduce_forms(forms, budget, w if self.mode == 'weighted' else None)
            self.tags, self.site_form, self.site_elem = (self.tags[keep], self.site_form[keep], self.site_elem[keep])
            self.k = len(keep)
            res = {}
            for n, f in zip(names, out):
                self._cur = ('re-encoding', r, n)
                res[n] = self._promote(f, tag)
        elif self.mode == 'exact':
            keep = BW.select_keep(lam, budget)
            info = {}
            out, kn = BW.reencode(forms, keep, None, info=info)
            nz = np.flatnonzero(np.asarray(info['b']) > 0)
            if nz.size != kn - keep.size:
                nz = np.full(kn - keep.size, -1, np.int64)
            res = self._renew(names, forms, out, keep, nz, 0, r, tag)
        else:
            keep = AF.select_symbols(forms, budget, w)
            info = {}
            out, n_new = AF.project_merge(forms, keep, A, P, info=info)
            res = self._renew(names, forms, out, keep, info['nz'], A.shape[0], r, tag)
            for n in names:
                self._cur = ('re-encoding', r, n)
                res[n] = self._promote(res[n], tag)
        self.reductions += 1
        ev['kept'] = int(len(keep))
        ev['symbols_after'] = int(self.k)
        if lam is not None:
            ev['support_after'] = self._support([res[n] for n in names], R, om)
            ev['realized'] = ev['support_after'] - ev['support_before']
        if self.record:
            ev['forms_before'], ev['forms_after'], ev['names'] = (before, [res[n] for n in names], names)
            ev['R'], ev['omega'], ev['keep'] = (R, om, keep)
        self.events.append(ev)
        return res

    def _renew(self, names, forms, out, keep, nz, p, r, tag):
        """The tags and sites of a re-encoding's fresh symbol space: [kept, p read symbols, one per coordinate nz]."""
        off = np.concatenate([[0], np.cumsum([f.n for f in forms])]).astype(np.int64)
        which = np.clip(np.searchsorted(off, nz, side='right') - 1, 0, len(names) - 1)
        codes = np.array([self._code(('re-encoding', r, names[t])) for t in which], np.int64)
        rd = self._code(('re-encoding', r, 'read'))
        self.tags = np.concatenate([self.tags[keep], np.full(p + nz.size, tag, np.int64)])
        self.site_form = np.concatenate([self.site_form[keep], np.full(p, rd, np.int64), codes])
        self.site_elem = np.concatenate([self.site_elem[keep], np.arange(p, dtype=np.int64), np.where(nz >= 0, nz - off[which], -1)])
        self.k = len(keep) + p + nz.size
        return dict(zip(names, out))

    def classify(self, s: int):
        """(type or None for the F_R float accounting, site) of symbol s."""
        t = int(self.tags[s])
        code, el = (int(self.site_form[s]), int(self.site_elem[s]))
        if t == -1:
            return ('variation', ['input', el])
        if t <= -2:
            return ('weak-support', [list(self.forms[code]), el])
        name = self.forms[code]
        op = self.ops.get(name)
        if op in RELAXING:
            return ('weak-support', [name, el])
        if op == 'relu' and name in self.straddle and (0 <= el < self.straddle[name].size) and self.straddle[name][el]:
            return ('weak-support', [name, el])
        return (None, [name, el])

def localize(be: ConsumerAffine, form: AF.Form, i: int, j: int | None=None, *, attained=(), owner: str=OWNER) -> dict:
    """S-BL3.0 on the margin f_i - f_j (or coordinate i): the typed terms, exact rational bounds; the F_R float
    accounting beside them (`operational`); the sums by type and `diff_bounds`' outward interval."""
    g = form.G[:, i] if j is None else form.G[:, i] - form.G[:, j]
    e = float(form.e[i]) if j is None else float(form.e[i]) + float(form.e[j])
    attained = set((int(s) for s in attained))
    terms, sums, flt, nflt = ([], {t: Fraction(0) for t in TERM_TYPES}, Fraction(0), 0)
    for s in np.flatnonzero(g):
        v = Fraction(abs(float(g[s])))
        typ, site = be.classify(int(s))
        if typ is None:
            flt += v
            nflt += 1
            continue
        lo = v if typ == 'variation' and int(s) in attained else Fraction(0)
        terms.append(dict(type=typ, lo=str(lo), hi=str(v), sites=[site], owner=owner, symbol=int(s), tag=int(be.tags[s])))
        sums[typ] += v
    if j is None:
        lo_b, hi_b = C.bounds(form, i)
    else:
        lo_b, hi_b = C.diff_bounds(form, i, j)
    err = Fraction(form.e[i]) + (Fraction(form.e[j]) if j is not None else 0)
    centre = float(form.c[i] - (form.c[j] if j is not None else 0.0))
    return dict(pair=[int(i), None if j is None else int(j)], centre=centre, bounds=[lo_b, hi_b], terms=terms, sums={k: str(v) for k, v in sums.items()}, operational=dict(float=str(flt + err), float_symbols=int(nflt), error_terms=str(err), note='the F_R float accounting: not a cause of the observer, never in blame'), symbols=int(np.count_nonzero(g)), error=e)

def rank(loc: dict, typ: str='variation') -> list:
    """The terms of one type, largest upper bound first (the split's nomination)."""
    return sorted((t for t in loc['terms'] if t['type'] == typ), key=lambda t: -Fraction(t['hi']))

def split(form: AF.Form, g: int, pieces: int=2) -> list:
    """RC-BW-SPLIT on one form (`blockwise.split_interface`): symbol g's range cut into `pieces` equal cells."""
    return [p[0] for p in BW.split_interface([form], int(g), pieces)]
