"""recovered/unit_reads.py -- THE DECLARED READS AT A LATER UNIT'S INPUTS (A16, lane PATH16, 2026-11-18).

The readout's fan credits only what writes directly into the readout. A group that acts THROUGH a later unit is seen at
that unit's own input reads (`docs/ACROSS_INPUT_REUSE.md` section 7). On a planted decoder that read is declared by the
plant; on a Llama/Qwen decoder this module builds it from the float64 backend, in the across-input record form, so that
`across_input.present`, `nominate`, `identify` and `count` run on it unchanged. The derivation, frozen before this code:
`relic/docs/working/full-model-topology-recovery/UNIT_INPUT_READS_DERIVATION_A16.md` (UIR.1 to UIR.5; its sections 3 and 4
are the verdicts and the blind class). The page `docs/UNIT_READS.md`; the cells `_check_unit_reads.py`
(`--unit-reads-check`).

THE OBJECTS (one input, read position t; every value the backend's float64 evaluation of the stored weights, each term
lifted exactly, every read's closure residual against the reconstruction's own value kept and printed):
  MLP carrier K at block l (a declared set of neurons of l, or the whole layer). Sources: the embedding, every head of
  blocks <= l (serial same-block attention), every MLP of blocks < l (per neuron in the declared unit layers, one term per
  layer otherwise). The branch input x = mlp_in[t] is their sum (the membership is checked and a mismatch refused). Its
  term T_K = sum_k phi_k a_k (phi_k the per-neuron terminal fan coefficient at the realized final scale, the readout
  read's own) is expanded over the sources by the declared ALLOCATION of the product a = S g v (UIR.4): arm "gate" (each
  pair term to its gate supplier), "up", "equal"; reads `{K}.in.gate`, `{K}.in.up`, `{K}.in.equal`. For a one-neuron
  carrier declared `raw`, also the unit's two input reads themselves, `{K}.gate.pre` (g_k) and `{K}.up.pre` (v_k) (UIR.1).
  Head carrier (m, h). Sources strictly upstream of block m. The read `{H}.route` is the pairwise routing margin
  S[t, s*] - S[t, s'] by query-side source at the realized keys (UIR.5, FM.73), its pair declared or taken by the rule:
  s* the position whose realized value carries the largest oriented share of the head's readout term
  (`readers.head_source_split`), s' the strongest rival by realized attention.
  Every read's corner is the read's own quantity recomputed in the from-weights removal re-forward at the read position
  (`recon(remove=..., remove_pos=t)`): the paired confirm, never the primary locate. One re-forward serves every read of a
  record at that removal set.
  THE STREAMED PATH (`reads_from_record`, a model too large for a resident forward): the same reads from one record of
  `backends.llama_stream.LayerOuterExecutor`, the clean run's or a recorded arm's; a head carrier is read there from the
  executor's record of its declared block (the block's input rows and the head's pattern row at t; A20, lane HEADS20),
  a read-position arm's keys and values at earlier positions taken from the clean record (causal attention). The head
  read's arithmetic is one home for both paths (`_head_state`, `_route_pair`, `_route_group`), and its owners' accessors
  are served from the stored tensors by `_StoredAttention`.

THE PRODUCT'S GAUGE-FREE VERDICT (`product_robust`). With the logistic and the normalizer held, a carrier's term is an
order-2 coalition game over the sources (singleton and pair dividends only; `deciding.CoalitionGame`); `product_robust`
decides L(G) >= N on the game reduced exactly to G's neighbourhood (every chain G meets, and one member holding the rest, so
every part of G and the total are the full game's). The one-factor wall (the page, section 2): a part supplying one factor
only is never robust.

THE CLOSER AND ITS CARRYING UNITS (`component_fan`, `closer`, `carrying_units`). From a record's readout read: the fan by
component (each MLP layer's neurons summed), its FM.308 minimum deciding set and its top member, and the neurons of a
declared layer in the minimum deciding set of the readout's neuron-grain fan. A carrier is chosen from the readout, never
by a unit read: that is what keeps a unit whose gate is shut out of the declared reads (the page's blind class (a)).

BLIND CLASS (the page, section 4). A unit read credits the DIRECT writers into the unit's input: a group acting through an
intermediate unit is credited to the intermediate (declare its read: one more step); the normalizer's scale channel is
credited to nobody at the realized scale; writes at other positions are outside; the head read holds the diagonal key and
the value. It wrongly credits a group setting one factor of a unit whose other factor kills its term, and under the gate or
up arm a one-factor group with the pair terms its arm hands it. The verdicts prove their predicates about the records; that
the numbers are the net's is the backend's binding (its contract gate) and the closure residuals printed here.
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Iterable, Mapping, Sequence
Refusal = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Refusal', extra='optional')
Verdict = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Verdict', extra='optional')
from .deciding import CoalitionGame, Fan, k_star, minimum, robust
from . import across_input as X
ARMS = {'gate': 1.0, 'up': 0.0, 'equal': 0.5}
MEMBERSHIP_TOL = 1e-09

@dataclass(frozen=True)
class MlpCarrier:
    """A declared later MLP unit set: `neurons` of block `layer` (None: every neuron of the layer). `raw` (one neuron
    only) adds the unit's own two input reads `{name}.gate.pre` and `{name}.up.pre`."""
    name: str
    layer: int
    neurons: tuple | None = None
    raw: bool = False

@dataclass(frozen=True)
class HeadCarrier:
    """A declared later head (block `layer`, query head `head`) and its routing pair (s*, s') of key positions, or None
    for the declared rule at the realized state."""
    name: str
    layer: int
    head: int
    pair: tuple | None = None

class _OneForward:
    """The backend with its clean reconstruction cached per (model, ids): the readout read and the unit reads of one
    input share one forward. Every removal re-forward goes to the backend unchanged."""

    def __init__(self, backend):
        self._b = backend
        self._key = None
        self._out = None

    def __getattr__(self, name):
        return getattr(self._b, name)

    def recon(self, model, ids, remove=None, transplant=None, remove_pos=None):
        if not remove and transplant is None:
            key = (id(model), tuple((int(i) for i in ids)))
            if self._key != key:
                self._out = self._b.recon(model, ids)
                self._key = key
            return self._out
        return self._b.recon(model, ids, remove=remove, transplant=transplant, remove_pos=remove_pos)

def _neuron(name: str) -> tuple:
    if not name.startswith('n') or '.' not in name:
        raise Refusal('not-a-neuron', name)
    L, j = name[1:].split('.')
    return (int(L), int(j))

def _lift(v) -> Fraction:
    return Fraction(float(v))

def component_of(name: str) -> str:
    """The component a readout fan entry belongs to: `n{L}.{j}` and `b{L}` to `mlp.{L}`; every other name is its own."""
    if name.startswith('n') and '.' in name and name[1:].split('.')[0].isdigit():
        return f"mlp.{name[1:].split('.')[0]}"
    if name.startswith('b') and name[1:].isdigit():
        return f'mlp.{name[1:]}'
    return name

def component_fan(rec: X.Record, read: str='readout') -> Fan:
    """The read's fan summed by component (each MLP layer's neuron terms added exactly); it closes to the same total."""
    acc: dict = {}
    for n, v in zip(rec.read(read).fan.names, rec.read(read).fan.values):
        c = component_of(n)
        acc[c] = acc.get(c, Fraction(0)) + v
    return Fan.of(acc)

def closer(rec: X.Record, read: str='readout', tol=0) -> tuple:
    """(the closer: the top member of FM.308's minimum deciding set of the oriented component fan, that set in
    descending order). Refuses a tie (M = 0) and a margin the positives cannot close."""
    s, f = X.oriented(component_fan(rec, read))
    if s == 0:
        raise Refusal('tie', "the read's margin is zero: no decided side")
    k, _ = k_star(f, tol)
    if k is None:
        raise Refusal('no-deciding-set', 'the positive components fall short of the margin')
    S = [f.names[i] for i, _ in f.positives()[:k]]
    if not minimum(f, S, tol).holds:
        raise Refusal('minimum-untied', "the descending prefix is not FM.308's minimum (owner disagreement)")
    return (S[0], tuple(S))

def carrying_units(rec: X.Record, layer: int, read: str='readout', tol=0) -> frozenset:
    """The neurons of `layer` in FM.308's minimum deciding set of the read's NEURON-grain oriented fan (the readout read
    of `backend_reader` is per neuron): the units of that layer that carry the closing term. Refuses a layer with none
    (it does not carry the decision at this input)."""
    r = rec.read(read)
    s, f = X.oriented(r.fan)
    if s == 0:
        raise Refusal('tie', "the read's margin is zero")
    if not any((component_of(n) == f'mlp.{layer}' and n.startswith('n') for n in f.names)):
        raise Refusal('unknown-layer', f'no neuron of layer {layer} in read {read}')
    k, _ = k_star(f, tol)
    if k is None:
        raise Refusal('no-deciding-set', 'the positive terms fall short of the margin')
    S = [f.names[i] for i, _ in f.positives()[:k]]
    if not minimum(f, S, tol).holds:
        raise Refusal('minimum-untied', 'owner disagreement')
    mine = frozenset((n for n in S if component_of(n) == f'mlp.{layer}' and n.startswith('n')))
    if not mine:
        raise Refusal('not-a-carrier', f"no neuron of layer {layer} is in the read's minimum deciding set ({len(S)} members) at this input")
    return mine

def _check_carriers(carriers, arms):
    for a in arms:
        if a not in ARMS:
            raise Refusal('unknown-arm', f'{a}: one of {tuple(ARMS)}')
    names = [c.name for c in carriers]
    if len(set(names)) != len(names):
        raise Refusal('duplicate-carrier', 'carrier names must be distinct')
    for c in carriers:
        if isinstance(c, MlpCarrier):
            if c.raw and (c.neurons is None or len(c.neurons) != 1):
                raise Refusal('raw-needs-one-neuron', f"{c.name}: the gate.pre and up.pre reads are a single unit's")
            if not c.raw and (not arms):
                raise Refusal('nothing-to-read', f'{c.name}: no allocation arm declared and not a raw one-neuron read')
        elif isinstance(c, HeadCarrier):
            pass
        else:
            raise Refusal('unknown-carrier', type(c).__name__)

def _fan_terms(src, Y, rows_of, extra=None) -> list:
    """For covectors Y [m, D]: per row, {component: float term} over the sources. `src` = [(name, kind, payload)]: kind
    'w' one write row; kind 'n' a layer's activation row (name = the layer), its terms act_j <rows_j, y>, `rows_of(L)` the
    layer's down rows [d_ff, D]."""
    import numpy as np
    out = [dict() for _ in range(Y.shape[0])]
    for name, kind, p in src:
        if kind == 'w':
            vals = p @ Y.T
            for i in range(Y.shape[0]):
                out[i][name] = float(vals[i])
        else:
            terms = p[:, None] * (np.asarray(rows_of(name), np.float64) @ Y.T)
            labels = [f'n{name}.{j}' for j in range(terms.shape[0])]
            for i in range(Y.shape[0]):
                out[i].update(zip(labels, terms[:, i].tolist()))
    if extra:
        for i in range(Y.shape[0]):
            out[i].update(extra[i])
    return out

def _source_sum(src, rows_of):
    import numpy as np
    s = None
    for name, kind, p in src:
        v = p if kind == 'w' else p @ np.asarray(rows_of(name), np.float64)
        s = v.copy() if s is None else s + v
    return s

def _mlp_state(c, x, gamma, eps, Rg, Ru, act_row, rows_l, gamma_f, sig_f, dvec) -> dict:
    """The carrier's realized state at its branch input x: gate and up pre-activations of its neurons (recomputed from x
    and the weights), the held logistic, phi (the per-neuron terminal fan coefficient at sig_f), its term T."""
    import numpy as np
    from ..backends import norm_sigma
    from ..backends.llama import silu
    K = list(range(Rg.shape[1])) if c.neurons is None else [int(j) for j in c.neurons]
    if any((j < 0 or j >= Rg.shape[1] for j in K)):
        raise Refusal('unknown-neuron', f"{c.name}: a neuron index outside layer {c.layer}'s width {Rg.shape[1]}")
    sigma = norm_sigma(x, False, eps)
    h = x / sigma * gamma
    g = h @ Rg[:, K]
    v = h @ Ru[:, K]
    S = 1.0 / (1.0 + np.exp(-g))
    sg = silu(g)
    act = np.asarray(act_row, np.float64)[K]
    phi = np.asarray(rows_l, np.float64)[K] * (gamma_f / sig_f) @ dvec
    return dict(L=c.layer, K=K, x=x, sigma=sigma, gamma=gamma, Rg=Rg, Ru=Ru, g=g, v=v, S=S, sg=sg, act=act, phi=phi, T=float(np.sum(act * phi)), act_err=float(np.max(np.abs(sg * v - act))) if K else 0.0)

def _mlp_reads_group(items, src, rows_of, arms, pos, keep_detail) -> list:
    """For carriers [(c, st)] sharing one source list: each carrier's reads (name, label, component, units, fan,
    residual, kind) and, with keep_detail and at most 64 neurons, its per-source gate and up coefficients for
    `product_robust`. Every covector of every carrier goes through ONE pass of the upstream down rows."""
    import numpy as np
    rows, plan = ([], [])
    for ci, (c, st) in enumerate(items):
        y_gate = st['gamma'] / st['sigma'] * (st['Rg'][:, st['K']] @ (st['phi'] * st['S'] * st['v']))
        y_up = st['gamma'] / st['sigma'] * (st['Ru'][:, st['K']] @ (st['phi'] * st['sg']))
        for a in arms:
            rows.append(ARMS[a] * y_gate + (1.0 - ARMS[a]) * y_up)
            plan.append((ci, f'{c.name}.in.{a}', 'T'))
        if c.raw:
            k = st['K'][0]
            rows.append(st['gamma'] / st['sigma'] * st['Rg'][:, k])
            plan.append((ci, f'{c.name}.gate.pre', 'g'))
            rows.append(st['gamma'] / st['sigma'] * st['Ru'][:, k])
            plan.append((ci, f'{c.name}.up.pre', 'v'))
        if keep_detail and len(st['K']) <= 64:
            for k in st['K']:
                rows.append(st['gamma'] / st['sigma'] * st['Rg'][:, k])
                plan.append((ci, None, ('dg', k)))
                rows.append(st['gamma'] / st['sigma'] * st['Ru'][:, k])
                plan.append((ci, None, ('du', k)))
    fans = _fan_terms(src, np.stack(rows), rows_of)
    units = tuple(sorted((nm for nm in fans[0] if nm.startswith('n') and '.' in nm)))
    out = [([], None) for _ in items]
    dets = [dict(gate={}, up={}) for _ in items]
    for (ci, nm, what), terms in zip(plan, fans):
        c, st = items[ci]
        if nm is None:
            dets[ci]['gate' if what[0] == 'dg' else 'up'][what[1]] = terms
            continue
        fan = Fan.of({k_: _lift(v_) for k_, v_ in terms.items()})
        qty = st['T'] if what == 'T' else float(st[what][0])
        label = {'T': f"phi . act over the carrier (its readout term), arm {nm.rsplit('.', 1)[1]}", 'g': 'the gate pre-activation', 'v': 'the up pre-activation'}[what]
        comp = f"MLP {st['L']} neurons {('all' if c.neurons is None else list(st['K']))} at position {pos}"
        out[ci][0].append((nm, label, comp, units, fan, float(Fraction(qty) - fan.total), what))
    final = []
    for ci, (c, st) in enumerate(items):
        det = None
        if keep_detail and len(st['K']) <= 64:
            srcn = sorted(fans[0])
            det = dict(sources=tuple(srcn), gate=[[dets[ci]['gate'][k][s] for k in st['K']] for s in srcn], up=[[dets[ci]['up'][k][s] for k in st['K']] for s in srcn], S=[float(v) for v in st['S']], phi=[float(v) for v in st['phi']], T=st['T'])
        final.append((out[ci][0], det))
    return final

def _mlp_reads(c, st, src, rows_of, arms, pos, keep_detail):
    """One carrier's reads: `_mlp_reads_group` of one."""
    return _mlp_reads_group([(c, st)], src, rows_of, arms, pos, keep_detail)[0]

def _rot(v, cs, sn):
    """HF rotate_half convention at one position."""
    import numpy as np
    h = v.shape[-1] // 2
    return v * cs + np.concatenate([-v[h:], v[:h]]) * sn

def _rot_t(v, cs, sn):
    """The transpose (inverse) rotation at one position."""
    import numpy as np
    h = v.shape[-1] // 2
    return v * cs - np.concatenate([-v[h:], v[:h]]) * sn

def _softmax_row(s):
    import numpy as np
    e = np.exp(s - s.max())
    return e / e.sum()

def _head_state(path, model, m: int, hh: int, xa, pos: int, n: int) -> dict:
    """Head (m, hh)'s realized query and key state at the read position from its block's input rows xa (positions 0..pos
    used): the roped keys of its key-value group at 0..pos, its query at pos, the scores. `path.attn_qk_path(model, m, n)`
    serves the weights and the rotary table (the resident backend, or `_StoredAttention` on the streamed path). One home
    for both paths."""
    import numpy as np
    from ..backends.llama import rms_forward
    qk = path.attn_qk_path(model, m, n)
    if len(qk) != 12:
        raise Refusal('norm-family', 'the head read is derived for the RMSNorm RoPE (Llama/Qwen) path')
    g_a, _b, eps, Wq, bq, Wk, bk, scale, cos, sin, _rt, _c = qk
    g_a = np.asarray(g_a, np.float64)
    Wq_h = np.asarray(Wq, np.float64)[:, hh, :]
    Wk_h = np.asarray(Wk, np.float64)[:, hh, :]
    bq_h = np.zeros(Wq_h.shape[1]) if bq is None else np.asarray(bq, np.float64)[hh]
    bk_h = np.zeros(Wk_h.shape[1]) if bk is None else np.asarray(bk, np.float64)[hh]
    xa = np.asarray(xa, np.float64)
    Kraw = rms_forward(xa[:pos + 1], g_a, eps) @ Wk_h + bk_h
    Kt = np.stack([_rot(Kraw[s], cos[s], sin[s]) for s in range(pos + 1)])
    q = rms_forward(xa[pos:pos + 1], g_a, eps)[0] @ Wq_h + bq_h
    scores = scale * (Kt @ _rot(q, cos[pos], sin[pos]))
    return dict(m=m, hh=hh, xa=xa, g_a=g_a, eps=eps, Wq_h=Wq_h, bq_h=bq_h, scale=scale, cos=cos, sin=sin, Kt=Kt, scores=scores, has_bq=bq is not None)

def _route_pair(split, pat_row, pos: int, gamma_f, sig_f, dvec) -> tuple:
    """The declared rule for a head's routing pair (UIR.5): s* the key position whose realized value carries the largest
    oriented share of the head's readout term (`split`, `readers.head_source_split`), s' the strongest rival by the realized
    attention (`pat_row`, the head's pattern row at pos; ties to the earlier position)."""
    import numpy as np
    share = np.asarray(split, np.float64)[:pos + 1] @ (gamma_f / sig_f * dvec)
    sgn = 1.0 if share.sum() >= 0 else -1.0
    s1 = int(np.argmax(sgn * share))
    pat = np.asarray(pat_row, np.float64)[:pos + 1]
    rivals = [s for s in range(pos + 1) if s != s1]
    s2 = max(rivals, key=lambda s: (pat[s], -s))
    return (s1, s2)

def _route_group(items, src, rows_of, pos: int) -> list:
    """For head carriers [(carrier, state, s1, s2)] of one block sharing one source list: each head's routing-margin read
    (UIR.5), (its terms {source: float}, the realized margin S[pos, s1] - S[pos, s2]); every head's covector through ONE
    pass of the upstream down rows."""
    import numpy as np
    from ..backends import norm_sigma
    Y, extra = ([], [])
    for _c, hs, s1, s2 in items:
        sig_t = norm_sigma(hs['xa'][pos], False, hs['eps'])
        dK = hs['Kt'][s1] - hs['Kt'][s2]
        u = _rot_t(dK, hs['cos'][pos], hs['sin'][pos])
        Y.append(hs['g_a'] / sig_t * (hs['Wq_h'] @ u) * hs['scale'])
        extra.append({'q_bias': float(hs['scale'] * (_rot(hs['bq_h'], hs['cos'][pos], hs['sin'][pos]) @ dK))} if hs['has_bq'] else {})
    fans = _fan_terms(src, np.stack(Y), rows_of, extra if any(extra) else None)
    return [(t, float(hs['scores'][s1] - hs['scores'][s2])) for t, (_c, hs, s1, s2) in zip(fans, items)]

class _StoredAttention:
    """The attention accessors of `backends.llama.LlamaBackend` that the head read's owners call (`_head_state`:
    `attn_qk_path`; `readers.head_source_split`: `attn_value_path`, `head_out_proj`), served from stored tensors by name
    (`get(name)`, float64) for the layer-outer path, which has no resident model: the backend's layouts (q, k, v_proj
    [out, d] -> [d, heads, head_dim], the key-value groups repeated to their query heads, o_proj's columns per head, the
    q, k, v biases when `qkv_bias`) and its own rotary table (`_cos_sin` with the config's rope scaling). `model` is
    ignored. One block's arrays are held at a time. Tied bit for bit to the backend's accessors on the planted Llama and on
    a planted Qwen2 with q, k, v biases (`--unit-reads-check` P11)."""

    def __init__(self, get: Callable, cfg: Mapping, qkv_bias: bool=False):
        self.get, self.cfg, self.qkv_bias = (get, dict(cfg), bool(qkv_bias))
        self._layer, self._held = (None, {})

    def _t(self, layer: int, what: str):
        import numpy as np
        if self._layer != layer:
            self._layer, self._held = (layer, {})
        if what not in self._held:
            c, p = (self.cfg, f'model.layers.{layer}.')
            H, NH, NKV, HD = (c['H'], c['NH'], c['NKV'], c['HD'])
            rep = NH // NKV
            g = lambda nm: np.asarray(self.get(p + nm), np.float64)
            if what == 'ln1':
                v = g('input_layernorm.weight')
            elif what == 'Wq':
                v = g('self_attn.q_proj.weight').T.reshape(H, NH, HD)
            elif what in ('Wk', 'Wv'):
                v = np.repeat(g(f'self_attn.{what[1]}_proj.weight').T.reshape(H, NKV, HD), rep, axis=1)
            elif what == 'bq':
                v = g('self_attn.q_proj.bias').reshape(NH, HD) if self.qkv_bias else None
            elif what in ('bk', 'bv'):
                v = np.repeat(g(f'self_attn.{what[1]}_proj.bias').reshape(NKV, HD), rep, axis=0) if self.qkv_bias else None
            else:
                v = g('self_attn.o_proj.weight').T.reshape(NH, HD, H)
            self._held[what] = v
        return self._held[what]

    def attn_qk_path(self, model, layer: int, n: int):
        import math
        from ..backends.llama import _cos_sin
        c = self.cfg
        cos, sin = _cos_sin(n, c['HD'], c['theta'], c.get('scaling'))
        return (self._t(layer, 'ln1'), None, float(c['eps']), self._t(layer, 'Wq'), self._t(layer, 'bq'), self._t(layer, 'Wk'), self._t(layer, 'bk'), 1.0 / math.sqrt(c['HD']), cos, sin, c['HD'], False)

    def attn_value_path(self, model, layer: int):
        import numpy as np
        bv = self._t(layer, 'bv')
        if bv is None:
            bv = np.zeros((self.cfg['NH'], self.cfg['HD']), np.float64)
        return (self._t(layer, 'ln1'), None, float(self.cfg['eps']), self._t(layer, 'Wv'), bv)

    def head_out_proj(self, model, layer: int):
        return self._t(layer, 'O')

def _stored_rows(rec_out: Mapping, arm: str, m: int, pos: int, name: str):
    """Block m's input rows at positions 0..pos for the record `arm` of a layer-outer executor's output: the record's own
    rows (the clean run, a weight-edit arm), or a read-position arm's row at pos under the clean record's rows 0..pos-1
    (causal attention: its earlier keys and values are the clean run's). A record with no rows at m refuses
    (`not-on-this-path`: the head was not declared to the executor), rows of another shape `record-shape`."""
    import numpy as np
    rc = rec_out['rec'][arm]
    rows = (rc.get('attn_in') or {}).get(m)
    if rows is None:
        raise Refusal('not-on-this-path', f"""{name}: the record holds no input rows at block {m} (a head's routing margin needs its block's keys: declare the head to the executor, "heads" in the prompt)""")
    rows = np.asarray(rows, np.float64)
    at = int(rc.get('attn_at', 0))
    if at == 0 and rows.shape[0] == pos + 1:
        return rows
    if arm != 'clean' and at == pos and (rows.shape[0] == 1):
        clean = ((rec_out['rec'].get('clean') or {}).get('attn_in') or {}).get(m)
        if clean is None:
            raise Refusal('not-on-this-path', f"{name}: a read-position arm's keys before position {pos} are the clean run's, and the clean record holds no rows at block {m}")
        clean = np.asarray(clean, np.float64)
        if clean.shape[0] != pos + 1:
            raise Refusal('record-shape', f"{name}: the clean record's rows at block {m} are {clean.shape}")
        return np.concatenate([clean[:pos], rows], axis=0)
    raise Refusal('record-shape', f"{name}: block {m}'s rows {rows.shape} from position {at} for a read at {pos}")

def _split_view(xa, pat_row, write_row, m: int, hh: int, pos: int) -> tuple:
    """The recon-shaped tuple `readers.head_source_split` reads, from a stored record: the block's input rows, and its rows
    `read_pos` of the head's pattern and write (what it reads of them). Every row the record does not hold is NaN, so a
    read of one shows in the split."""
    import numpy as np
    P = np.full((pos + 1, pos + 1), np.nan)
    P[pos] = np.asarray(pat_row, np.float64)[:pos + 1]
    Wr = np.full((pos + 1, write_row.shape[0]), np.nan)
    Wr[pos] = write_row
    return (None, None, {('h', m, hh): Wr}, {m: {'resid_in': np.asarray(xa, np.float64)[:pos + 1], 'pat': {hh: P}}})

def unit_reader(backend, model, tokenize: Callable, target_id: int, foil_id: int, carriers: Sequence, *, read_pos: int=-1, partition: str='whole call', unit_layers: Iterable[int] | None=None, arms: Sequence[str]=('gate', 'up', 'equal'), keep_detail: bool=False) -> Callable:
    """A reader (input -> across_input.Record) holding the readout read of `across_input.backend_reader` and, for every
    declared carrier, the reads at its inputs (module docstring). `unit_layers` names the blocks whose neurons are units
    of the unit reads (None: every upstream block); other blocks enter as one term each. The reader keeps, by record
    key: `reader.residuals` (each read's closure residual and the membership, activation and pattern ties, floats),
    `reader.pairs` (each head read's realized pair) and, with `keep_detail`, `reader.detail` (the per-source gate and up
    coefficients of each MLP carrier of at most 64 neurons, for `product_robust`)."""
    import numpy as np
    from ..backends import norm_sigma
    from ..readers import head_source_split
    _check_carriers(carriers, arms)
    one = _OneForward(backend)
    readout = X.backend_reader(one, model, tokenize, target_id, foil_id, read_pos, partition)
    ulayers = None if unit_layers is None else frozenset((int(L) for L in unit_layers))
    gamma_f, _bf, center_f, eps_f = one.final_norm(model)
    if center_f:
        raise Refusal('norm-family', 'the unit reads are derived for the RMSNorm (Llama/Qwen) family only')
    gamma_f = np.asarray(gamma_f, np.float64)
    U = one.unembed(model)
    dvec = np.asarray(U[target_id] - U[foil_id], np.float64)
    residuals, pairs, detail = ({}, {}, {})
    rows_of = lambda L: np.asarray(one.mlp_neuron_writes(model, L)[0], np.float64)

    def sources(writes, internals, upto_mlp: int, upto_head: int, pos: int):
        out = [('w.embed', 'w', np.asarray(writes['embed'], np.float64)[pos])]
        for key, w in writes.items():
            if isinstance(key, tuple) and key[0] == 'h' and (key[1] <= upto_head):
                out.append((f'w.h.{key[1]}.{key[2]}', 'w', np.asarray(w, np.float64)[pos]))
        for key, w in writes.items():
            if isinstance(key, tuple) and key[0] == 'mlp' and (key[1] <= upto_mlp):
                L = key[1]
                if ulayers is None or L in ulayers:
                    out.append((L, 'n', np.asarray(internals[L]['act'], np.float64)[pos]))
                else:
                    out.append((f'w.mlp.{L}', 'w', np.asarray(w, np.float64)[pos]))
        return out

    def membership(src, target):
        e = float(np.max(np.abs(_source_sum(src, rows_of) - target)))
        scale = float(np.max(np.abs(target))) or 1.0
        if e > MEMBERSHIP_TOL * scale:
            raise Refusal('membership', f"the declared sources sum to the read's input within {e:.2e} (scale {scale:.2e}): wrong sources, or a carved forward")
        return e

    def mlp_state(c, internals, xf_pos, pos):
        L = c.layer
        gamma, center, eps = one.mlp_norm(model, L)
        if center:
            raise Refusal('norm-family', 'RMSNorm MLP branch expected')
        return _mlp_state(c, np.asarray(internals[L]['mlp_in'], np.float64)[pos], np.asarray(gamma, np.float64), eps, np.asarray(one.mlp_in_proj(model, L), np.float64), np.asarray(one.mlp_up_proj(model, L), np.float64), np.asarray(internals[L]['act'], np.float64)[pos], rows_of(L), gamma_f, norm_sigma(xf_pos, False, eps_f), dvec)

    def head_state(c, internals, pos, n):
        return _head_state(one, model, c.layer, c.head, internals[c.layer]['resid_in'], pos, n)

    def read(x) -> X.Record:
        ids = tokenize(x)
        n = len(ids)
        pos = read_pos if read_pos >= 0 else n + read_pos
        rec0 = readout(x)
        out = one.recon(model, ids)
        _lg, xfin, writes, internals = out
        xf_pos = np.asarray(xfin, np.float64)[pos]
        reads, res, prs, det = ({}, {'readout': float(rec0.residual)}, {}, {})
        plans = []
        for c in carriers:
            if isinstance(c, MlpCarrier):
                st = mlp_state(c, internals, xf_pos, pos)
                src = sources(writes, internals, st['L'] - 1, st['L'], pos)
                res[f'{c.name}.membership'] = membership(src, st['x'])
                res[f'{c.name}.act'] = st['act_err']
                got, d = _mlp_reads(c, st, src, rows_of, arms, pos, keep_detail)
                for nm, label, comp, units, fan, r, what in got:
                    res[nm] = r
                    reads[nm] = (nm, label, comp, units, fan)
                    plans.append((nm, ('mlp', c, what)))
                if d is not None:
                    det[c.name] = d
            else:
                hs = head_state(c, internals, pos, n)
                if pos < 1:
                    raise Refusal('no-pair', f'{c.name}: a routing margin needs two key positions')
                if c.pair is not None:
                    s1, s2 = (int(c.pair[0]), int(c.pair[1]))
                    if not (0 <= s1 <= pos and 0 <= s2 <= pos and (s1 != s2)):
                        raise Refusal('pair-shape', f'{c.name}: pair {c.pair} at read position {pos}')
                else:
                    split, err = head_source_split(model, ids, pos, hs['m'], hs['hh'], backend=one, recon_out=out)
                    res[f'{c.name}.split'] = float(err)
                    s1, s2 = _route_pair(split, np.asarray(internals[hs['m']]['pat'][hs['hh']], np.float64)[pos], pos, gamma_f, norm_sigma(xf_pos, False, eps_f), dvec)
                prs[c.name] = (s1, s2)
                pat = np.asarray(internals[hs['m']]['pat'][hs['hh']], np.float64)[pos, :pos + 1]
                res[f'{c.name}.pattern'] = float(np.max(np.abs(_softmax_row(hs['scores']) - pat)))
                src = sources(writes, internals, hs['m'] - 1, hs['m'] - 1, pos)
                res[f'{c.name}.membership'] = membership(src, hs['xa'][pos])
                (terms, qty), = _route_group([(c, hs, s1, s2)], src, rows_of, pos)
                nm = f'{c.name}.route'
                fan = Fan.of({k_: _lift(v_) for k_, v_ in terms.items()})
                res[nm] = float(Fraction(qty) - fan.total)
                units = tuple(sorted((k_ for k_ in terms if k_.startswith('n') and '.' in k_)))
                reads[nm] = (nm, f'S[{pos},{s1}] - S[{pos},{s2}] (the routing log-odds)', f"head {hs['m']}.{hs['hh']} query at position {pos}", units, fan)
                plans.append((nm, ('head', c, (s1, s2))))
        cache: dict = {}

        def values(removed: frozenset) -> dict:
            if removed in cache:
                return cache[removed]
            keys = {('neuron',) + _neuron(u) for u in removed}
            _lg2, xfin2, _w2, int2 = one.recon(model, ids, remove=keys, remove_pos=pos)
            xf2 = np.asarray(xfin2, np.float64)[pos]
            vals = {}
            for nm, (kind, c, what) in plans:
                if kind == 'mlp':
                    st = mlp_state(c, int2, xf2, pos)
                    vals[nm] = st['T'] if what == 'T' else float(st[what][0])
                else:
                    hs = head_state(c, int2, pos, n)
                    vals[nm] = float(hs['scores'][what[0]] - hs['scores'][what[1]])
            cache[removed] = vals
            return vals

        def corner_of(nm):
            return lambda removed: _lift(values(frozenset(removed))[nm])
        built = {}
        for nm, (_n, label, comp, units, fan) in reads.items():
            built[nm] = X.Read(nm, label, comp, "the read's own sign", fan, units, corner_of(nm))
        residuals[rec0.key] = res
        pairs[rec0.key] = prs
        if keep_detail:
            detail[rec0.key] = det
        return X.Record(rec0.key, {**rec0.reads, **built}, rec0.site, partition, rec0.switches, rec0.answer, rec0.residual)
    read.residuals = residuals
    read.pairs = pairs
    read.detail = detail
    return read
PARENT_TOL = 1e-09

def reads_from_record(rec_out: Mapping, get: Callable, cfg: Mapping, target_id: int, foil_id: int, carriers: Sequence, *, key: str, partition: str | None=None, unit_layers: Iterable[int] | None=None, arms: Sequence[str]=('gate', 'up', 'equal'), unembed_rows: Callable | None=None, rows_of: Callable | None=None, keep_detail: bool=False, arm: str='clean', qkv_bias: bool=False, removed: Iterable=()) -> tuple:
    """The readout read and the carriers' reads of `unit_reader`, built from ONE RECORD of
    `backends.llama_stream.LayerOuterExecutor.run` -- the clean run's (`arm="clean"`, the default) or a recorded arm's
    (`rec_out["rec"][arm]`: the read position's embedding, per-head writes [L, NH, H], per-layer MLP writes [L, H] and
    the effective activations [L, d_ff]; `rec_out["x"][arm]` the final residual there) -- and the stored weights
    (`get(name)` float64). Same names, same arithmetic (the module's shared helpers), the record's own consistency checked
    first: every per-neuron layer's activations through its down rows against the record's MLP write, and the record's
    final residual against the sum of its writes (a mismatch refuses, `record-inconsistent`).
    A HEAD CARRIER (m, h) is read from the executor's record of its declared block (the prompt's "heads"; A20, lane
    HEADS20): block m's input rows at positions 0..t (`_stored_rows`: for a read-position arm its own row at t under the
    clean record's rows, its earlier keys and values being the clean run's) and the head's pattern row at t. Three ties
    refuse on a miss (`record-inconsistent`): the record's writes upstream of block m against its recorded input row at t
    (`{H}.membership`; rows of another block or record fail it), the pattern recomputed from the rows and the weights
    against the executor's (`{H}.pattern`), and, under the pair rule, the position split of `readers.head_source_split`
    (called through `_StoredAttention`) against the record's head write (`{H}.split`). A head of a block the record holds
    no rows for refuses (`not-on-this-path`). The realized pairs are returned as `residuals["pairs"]`; for an arm read at
    the clean read's pair, declare it (`HeadCarrier.pair`). `qkv_bias` names q, k, v biases (Qwen2); a wrong value
    fails the pattern tie. `removed` names the units the arm removed (`("neuron", L, j)` keys or `n{L}.{j}` names): a
    carrier unit among them has activation exactly zero in the arm's record (else `record-inconsistent`), its
    activation tie is that zero, its term reads use it, and its gate and up reads stand; undeclared, the unit fails the
    activation tie.
    The reads carry NO corner (the paired confirm on this path is the executor's row arms, run by the caller). THE
    BATCHED PRODUCT (ABL19's Amendment A7, `external/AN_ABLATION_FORECAST_DESIGN_A19.md`): a layer's MLP carriers' (and a
    block's heads') covectors are stacked in one product with the upstream rows, so a term's last bits depend on the
    order of the carriers within a layer (on Llama-3.1-8B, at most 8.1e-18 of a read's mass between two orders, no exact
    set moved); compare reads made in one carrier order. Returns (the Record, its residuals and ties)."""
    import numpy as np
    from ..backends import fan_through_norm, norm_sigma
    _check_carriers(carriers, arms)
    if arm not in rec_out['rec'] or arm not in rec_out['x']:
        raise Refusal('unknown-record', f"{arm}: the executor's output holds records {sorted(rec_out['rec'])}")
    if partition is None:
        partition = f'layer-outer executor, {arm} record' if arm != 'clean' else 'layer-outer executor, clean record'
    gone_units = set()
    for u in removed or ():
        if isinstance(u, str):
            gone_units.add(_neuron(u))
        elif isinstance(u, tuple) and len(u) == 3 and (u[0] == 'neuron'):
            gone_units.add((int(u[1]), int(u[2])))
        else:
            raise Refusal('not-a-neuron', f"removed {u!r}: a ('neuron', L, j) key or an n{{L}}.{{j}} name")
    rc = rec_out['rec'][arm]
    embed = np.asarray(rc['embed'], np.float64)
    heads = np.asarray(rc['heads'], np.float64)
    mlp = np.asarray(rc['mlp'], np.float64)
    act = np.asarray(rc['act'], np.float64)
    x_f = np.asarray(rec_out['x'][arm], np.float64)
    pos = int(rec_out['p'])
    L_n, NH = heads.shape[:2]
    eps = float(cfg['eps'])
    ulayers = None if unit_layers is None else frozenset((int(L) for L in unit_layers))
    if rows_of is None:
        rows_of = lambda L: np.asarray(get(f'model.layers.{L}.mlp.down_proj.weight'), np.float64).T
    if unembed_rows is None:
        name = 'model.embed_tokens.weight' if cfg['tie'] else 'lm_head.weight'
        unembed_rows = lambda ids: np.asarray(get(name), np.float64)[list(ids)]
    Ur = np.asarray(unembed_rows([target_id, foil_id]), np.float64)
    dvec = Ur[0] - Ur[1]
    gamma_f = np.asarray(get('model.norm.weight'), np.float64)
    sig_f = norm_sigma(x_f, False, eps)
    res = {}
    total = embed + heads.sum(axis=(0, 1)) + mlp.sum(axis=0)
    res['record.final'] = float(np.max(np.abs(total - x_f)))
    if res['record.final'] > PARENT_TOL * (float(np.max(np.abs(x_f))) or 1.0):
        raise Refusal('record-inconsistent', f"the record's writes sum to its final residual within {res['record.final']:.2e}")
    worst = 0.0
    for L in range(L_n):
        e = float(np.max(np.abs(act[L] @ np.asarray(rows_of(L), np.float64) - mlp[L])))
        worst = max(worst, e / (float(np.max(np.abs(mlp[L]))) or 1.0))
    res['record.parent'] = worst
    if worst > PARENT_TOL:
        raise Refusal('record-inconsistent', f"a layer's activations through its down rows miss the record's MLP write by {worst:.2e} of its scale")
    rows = rows_of
    terms, units, site, on = ({}, [], {}, set())
    terms['w.embed'] = fan_through_norm(embed, gamma_f, sig_f, dvec, False)
    for L in range(L_n):
        for hh in range(NH):
            terms[f'w.h.{L}.{hh}'] = fan_through_norm(heads[L, hh], gamma_f, sig_f, dvec, False)
    for L in range(L_n):
        c_ = act[L] * (rows(L) * (gamma_f / sig_f) @ dvec)
        for j, v in enumerate(c_.tolist()):
            nm = f'n{L}.{j}'
            terms[nm] = v
            units.append(nm)
            site[nm] = f'L{L}'
            if act[L, j] > 0:
                on.add(nm)
    fan = Fan.of({k_: _lift(v_) for k_, v_ in terms.items()})
    margin = float(x_f / np.sqrt((x_f * x_f).mean() + eps) * gamma_f @ dvec)
    res['readout'] = float(Fraction(margin) - fan.total)
    reads = {'readout': X.Read('readout', f'z[{target_id}] - z[{foil_id}]', f'final norm output at position {pos}', f'U[{target_id}] - U[{foil_id}]', fan, tuple(units))}
    det = {}
    by_layer: dict = {}
    by_block: dict = {}
    for c in carriers:
        (by_block if isinstance(c, HeadCarrier) else by_layer).setdefault(c.layer, []).append(c)
    if by_block and pos < 1:
        raise Refusal('no-pair', 'a routing margin needs two key positions')
    for l, cs in sorted(by_layer.items()):
        x = embed + heads[:l + 1].sum(axis=(0, 1)) + mlp[:l].sum(axis=0)
        src = [('w.embed', 'w', embed)] + [(f'w.h.{L}.{hh}', 'w', heads[L, hh]) for L in range(l + 1) for hh in range(NH)]
        for L in range(l):
            src.append((L, 'n', act[L]) if ulayers is None or L in ulayers else (f'w.mlp.{L}', 'w', mlp[L]))
        p_ = f'model.layers.{l}.'
        g2 = np.asarray(get(p_ + 'post_attention_layernorm.weight'), np.float64)
        Rg = np.asarray(get(p_ + 'mlp.gate_proj.weight'), np.float64).T
        Ru = np.asarray(get(p_ + 'mlp.up_proj.weight'), np.float64).T
        rl = rows(l)
        items = []
        for c in cs:
            st = _mlp_state(c, x, g2, eps, Rg, Ru, act[l], rl, gamma_f, sig_f, dvec)
            gone = [i for i, k in enumerate(st['K']) if (l, k) in gone_units]
            if gone:
                if any((float(st['act'][i]) != 0.0 for i in gone)):
                    raise Refusal('record-inconsistent', f'{c.name}: a unit declared removed has a nonzero activation in the record')
                kept = [i for i in range(len(st['K'])) if i not in set(gone)]
                st['act_err'] = float(np.max(np.abs((st['sg'] * st['v'] - st['act'])[kept]))) if kept else 0.0
            res[f'{c.name}.act'] = st['act_err']
            if st['act_err'] > PARENT_TOL * (float(np.max(np.abs(st['act']))) or 1.0):
                raise Refusal('record-inconsistent', f"{c.name}: the record's activations miss silu(g) v recomputed from its branch input by {st['act_err']:.2e}")
            items.append((c, st))
        del Rg, Ru, rl
        for (c, _st), (got, d) in zip(items, _mlp_reads_group(items, src, rows, arms, pos, keep_detail)):
            for nm, label, comp, u_, f_, r, _what in got:
                res[nm] = r
                reads[nm] = X.Read(nm, label, comp, "the read's own sign", f_, u_)
            if d is not None:
                det[c.name] = d
    pairs = {}
    if by_block:
        from ..readers import head_source_split
        path = _StoredAttention(get, cfg, qkv_bias)
        n = int(rec_out['n'])
    for m, cs in sorted(by_block.items()):
        xa = _stored_rows(rec_out, arm, m, pos, cs[0].name)
        x_t = xa[pos]
        src = [('w.embed', 'w', embed)] + [(f'w.h.{L}.{hh}', 'w', heads[L, hh]) for L in range(m) for hh in range(NH)]
        for L in range(m):
            src.append((L, 'n', act[L]) if ulayers is None or L in ulayers else (f'w.mlp.{L}', 'w', mlp[L]))
        e_mem = float(np.max(np.abs(embed + heads[:m].sum(axis=(0, 1)) + mlp[:m].sum(axis=0) - x_t)))
        sc = float(np.max(np.abs(x_t))) or 1.0
        if e_mem > MEMBERSHIP_TOL * sc:
            raise Refusal('record-inconsistent', f"block {m}: the record's writes upstream of the block sum to its recorded input row at position {pos} within {e_mem:.2e} (scale {sc:.2e}): rows of another block, or of another record")
        items = []
        for c in cs:
            pr = (rc.get('pat') or {}).get((m, c.head))
            if pr is None:
                raise Refusal('not-on-this-path', f'{c.name}: the record holds no pattern row of head {m}.{c.head} (declare the head to the executor)')
            pr = np.asarray(pr, np.float64)[:pos + 1]
            hs = _head_state(path, None, m, c.head, xa, pos, n)
            e_pat = float(np.max(np.abs(_softmax_row(hs['scores']) - pr)))
            res[f'{c.name}.membership'] = e_mem
            res[f'{c.name}.pattern'] = e_pat
            if not e_pat <= PARENT_TOL:
                raise Refusal('record-inconsistent', f"{c.name}: the pattern recomputed from the record's rows and the weights misses the executor's by {e_pat:.2e}")
            if c.pair is not None:
                s1, s2 = (int(c.pair[0]), int(c.pair[1]))
                if not (0 <= s1 <= pos and 0 <= s2 <= pos and (s1 != s2)):
                    raise Refusal('pair-shape', f'{c.name}: pair {c.pair} at read position {pos}')
            else:
                split, e_sp = head_source_split(None, None, pos, m, c.head, backend=path, recon_out=_split_view(xa, pr, heads[m, c.head], m, c.head, pos))
                split = np.asarray(split, np.float64)
                hw = float(np.max(np.abs(heads[m, c.head]))) or 1.0
                res[f'{c.name}.split'] = float(e_sp)
                if not (np.all(np.isfinite(split)) and e_sp <= PARENT_TOL * hw):
                    raise Refusal('record-inconsistent', f"{c.name}: the position split of the head's write misses the record's write by {e_sp:.2e} (scale {hw:.2e})")
                s1, s2 = _route_pair(split, pr, pos, gamma_f, sig_f, dvec)
            pairs[c.name] = (s1, s2)
            items.append((c, hs, s1, s2))
        for (c, hs, s1, s2), (terms_h, qty) in zip(items, _route_group(items, src, rows, pos)):
            nm = f'{c.name}.route'
            f_ = Fan.of({k_: _lift(v_) for k_, v_ in terms_h.items()})
            res[nm] = float(Fraction(qty) - f_.total)
            u_ = tuple(sorted((k_ for k_ in terms_h if k_.startswith('n') and '.' in k_)))
            reads[nm] = X.Read(nm, f'S[{pos},{s1}] - S[{pos},{s2}] (the routing log-odds)', f'head {m}.{c.head} query at position {pos}', "the read's own sign", f_, u_)
        del items
    res['detail'] = det
    if pairs:
        res['pairs'] = pairs
    return (X.Record(key, reads, site, partition, frozenset(on), residual=Fraction(margin) - fan.total), res)
STOPS = ('exhausted', 'depth')

def exact_components(rec: X.Record, read: str, rule: str='minimum', tol=0) -> tuple:
    """Every component (units and others: heads, the embedding) in the read's declared exact set at this input, oriented by
    the read's own sign: `minimum` the FM.308 prefix through k*, `positive` the positive terms. A tie returns ()."""
    s, f = X.oriented(rec.read(read).fan)
    if s == 0:
        return ()
    if rule == 'positive':
        return tuple((n for n, v in zip(f.names, f.values) if v > 0))
    if rule != 'minimum':
        raise Refusal('unknown-rule', f'{rule}: minimum or positive')
    k, _ = k_star(f, tol)
    return tuple((f.names[i] for i, _ in f.positives()[:k])) if k else ()

@dataclass(frozen=True)
class Step:
    """One step back: the reads it stepped from, the carriers it declared from their exact sets on the discovery family
    (each with the number of rows that put it there), and the nominations at the new carriers' reads."""
    depth: int
    from_reads: tuple
    carriers: tuple
    rows: tuple
    nominations: tuple

def step_back(make_reader: Callable, discovery_inputs: Sequence, partition: str, *, rule: str='minimum', min_rows: int=1, nominate_rule: str='positive', null: str='one-margin', alpha=Fraction(1, 20), stop: tuple=('exhausted',), max_depth: int=6, family_name: str='stepping-discovery') -> tuple:
    """THE STEPPING DRIVER. From the readout read of `make_reader(())`'s records on the discovery family, repeatedly:
    the carriers of the current reads are the components in their exact sets (`rule`) on at least `min_rows` discovery
    rows (a neuron -> its raw gate and up reads; a head -> its routing margin), a component counted once a row however
    many of the current reads hold it there (A19, lane FIX19: until A19 it was counted once per (read, row), so a unit in
    two reads' sets on one row counted twice; `record_store.step_back_stored` keeps that rule as `count="incidences"`,
    for the record); the family is re-read with every carrier declared so far (`make_reader(carriers)`); each new
    carrier's reads are nominated on (`nominate_rule`, `null`, `alpha`); their reads are the next step's. THE STOP
    RULE is declared: ("exhausted",) steps until no new carrier appears (or `max_depth`); ("depth", d) stops after d
    steps. Returns (the steps, the last records, the family). It never confirms: a nominated group is confirmed by its
    counts on a sealed held-out family (`across_input.count`, the readout's lattice as the paired confirm). It holds every
    record of the family in memory and nominates under `positive` by default, which is uncomputable on a full-width model
    (Llama-3.1-8B: about 2.4e10 pairs a row): there, `record_store.step_back_stored` is the same stepping with its
    records on disk, its rules and its head choice declared with no default (A19)."""
    if stop[0] not in STOPS or (stop[0] == 'depth' and (len(stop) != 2 or int(stop[1]) < 1)):
        raise Refusal('unknown-stop', f"{stop}: ('exhausted',) or ('depth', d >= 1)")
    limit = min(max_depth, int(stop[1])) if stop[0] == 'depth' else max_depth
    fam = X.declare(family_name, [X.input_key(x) for x in discovery_inputs], partition)
    reader = make_reader(())
    recs = {X.input_key(x): reader(x) for x in discovery_inputs}
    frontier, declared, steps = (['readout'], [], [])
    seen = set()
    for depth in range(1, limit + 1):
        counts: dict = {}
        for key in fam.keys:
            here = set()
            for rd in frontier:
                here.update((nm for nm in exact_components(recs[key], rd, rule) if nm.startswith('n') and '.' in nm or nm.startswith('w.h.')))
            for nm in here:
                counts[nm] = counts.get(nm, 0) + 1
        new = []
        for nm in sorted(counts):
            if counts[nm] < min_rows or nm in seen:
                continue
            seen.add(nm)
            if nm.startswith('w.h.'):
                L, hh = (int(t) for t in nm.split('.')[2:4])
                new.append(HeadCarrier(f'H{L}_{hh}', L, hh))
            else:
                L, j = _neuron(nm)
                new.append(MlpCarrier(f'c{L}_{j}', L, (j,), raw=True))
        new = [c for c in new if not (isinstance(c, HeadCarrier) and c.layer == 0)]
        if not new:
            break
        declared += new
        reader = make_reader(tuple(declared))
        recs = {X.input_key(x): reader(x) for x in discovery_inputs}
        reads = []
        for c in new:
            reads += [f'{c.name}.route'] if isinstance(c, HeadCarrier) else [f'{c.name}.gate.pre', f'{c.name}.up.pre']
        noms = []
        for rd in reads:
            pres = X.presence(recs, fam, nominate_rule, rd)
            try:
                run = X.nominate(pres, alpha, null)
            except Refusal as e:
                if e.code != 'level-unreachable':
                    raise
                continue
            noms += [(rd, n.units, n.rule) for n in run.nominations]
        steps.append(Step(depth, tuple(frontier), tuple((c.name for c in new)), tuple((counts[n] for n in sorted(counts) if n in {_carrier_unit(c) for c in new})), tuple(noms)))
        frontier = reads
    return (tuple(steps), recs, fam)

def _carrier_unit(c) -> str:
    return f'w.h.{c.layer}.{c.head}' if isinstance(c, HeadCarrier) else f'n{c.layer}.{c.neurons[0]}'

def product_game(det: Mapping, part: Iterable) -> CoalitionGame:
    """The order-2 coalition game of a carrier's term (logistic and normalizer held), reduced exactly to `part`'s
    neighbourhood: members the part, every source sharing a nonzero-coefficient pair with it, and `rest` holding every
    chain the part does not meet, so `parts(part)` and the total are the full game's. Coefficients lifted exactly."""
    srcs = list(det['sources'])
    pos = {s: i for i, s in enumerate(srcs)}
    P = [str(u) for u in part]
    for u in P:
        if u not in pos:
            raise Refusal('unknown-component', u)
    if 'rest' in pos:
        raise Refusal('reserved-name', 'a source is named rest')
    w = [_lift(a) * _lift(b) for a, b in zip(det['phi'], det['S'])]
    G = [[_lift(v) for v in row] for row in det['gate']]
    Uu = [[_lift(v) for v in row] for row in det['up']]
    nk = len(w)
    total = sum((w[k] * sum((G[i][k] for i in range(len(srcs))), Fraction(0)) * sum((Uu[i][k] for i in range(len(srcs))), Fraction(0)) for k in range(nk)), Fraction(0))

    def pair(i, j):
        return sum((w[k] * (G[i][k] * Uu[j][k] + G[j][k] * Uu[i][k]) for k in range(nk)), Fraction(0))
    inside = [pos[u] for u in P]
    chains, listed = ([], Fraction(0))
    for a, i in enumerate(inside):
        v = sum((w[k] * G[i][k] * Uu[i][k] for k in range(nk)), Fraction(0))
        chains.append(((srcs[i],), v))
        listed += v
        for j in inside[a + 1:]:
            v = pair(i, j)
            chains.append(((srcs[i], srcs[j]), v))
            listed += v
    outside = []
    for j, s in enumerate(srcs):
        if s in P or not any((G[j][k] or Uu[j][k] for k in range(nk))):
            continue
        outside.append(s)
        for i in inside:
            v = pair(i, j)
            if v:
                chains.append(((srcs[i], s), v))
                listed += v
    chains.append((('rest',), total - listed))
    return CoalitionGame.of(P + outside + ['rest'], chains)

def product_robust(det: Mapping, part: Iterable, tol=0) -> Verdict:
    """THE GAUGE-FREE VERDICT AT THE PRODUCT: the part closes the carrier's term, oriented to its own sign, under every
    allocation of the order-2 game's dividends (L(G) >= N; `deciding.robust` on `product_game`). A zero term refuses
    (the owner's `margin-not-decided`)."""
    game = product_game(det, part)
    if game.total < 0:
        game = CoalitionGame(game.names, {m: -v for m, v in game.dividends.items()})
    return robust(game, [str(u) for u in part], tol)
