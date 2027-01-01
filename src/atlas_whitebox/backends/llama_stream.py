"""backends/llama_stream.py -- THE LLAMA-FAMILY LAYER-OUTER EXECUTOR: many prompts and many corners carried through one
decoder layer at a time from a streamed checkpoint (A15, 2026-11-17, lane LLAMA15; gated by `--llama-family-check`,
`_check_llama_family.py`).

WHY IT EXISTS. `backends.llama._recon_core` is the owned forward: one sequence a call, every per-head write at every
position kept (32 x 32 x n x 4096 float64 at Llama-3.1-8B: 34 GB at n = 1,024) and every weight re-read and widened on
each call. A check that reads hundreds of corners on each of a hundred prompts of up to 1,024 tokens cannot run on it.
This module computes THE SAME FORWARD with the loops exchanged: the layer is the outer loop (each layer's weights read
and widened once for every prompt and corner of a part), the states the inner one. It calls the backend's own
primitives (`rms_forward`, `silu`, `_rope`, `_cos_sin`, `softmax_causal`) and copies none of them.

THE ARM KINDS (every one tied to `_recon_core` on planted and real models before use):
  clean         the full sequence, nothing removed (`_recon_core(ids)`)
  seq           a WEIGHT EDIT: the named neurons' activations zeroed at EVERY position (`remove=..., remove_pos=None`)
  row           a READ-POSITION removal: the named neurons zeroed at the last position only (`remove_pos=n-1`). Only
                the last row is recomputed, against the clean run's keys and values at every layer. EXACT, not an
                approximation: causal attention means no earlier position reads the last one, so a removal confined
                to the last position leaves every earlier position's keys and values equal to the clean run's.
  row, injected (A19, lane ABL19; `Arm.inject = (layer, where, vector)`): a row arm whose read-position state is
                REPLACED by a declared vector at `layer`, before its attention (`where="attn"`) or before its MLP
                (`where="mlp"`), and computed from there to the end against the clean keys and values of every earlier
                position (the same exactness). It runs the network's own suffix from a state the caller declares: the
                kernel's mirrored telescope (`record_store`'s first-stage charge) reads these runs. Its removal names no
                layer below the injection layer (`inject-below-removal`); it is not recorded (`inject-record`).
An arm is materialized at its START layer (by default its first removed layer) as a copy of the clean state there:
before it the arm IS the clean run. A removal names MLP neurons only (`("neuron", L, j)`); any other kind refuses.

HEADS AS CARRIERS (A20, lane HEADS20; gated by `--unit-reads-check` P11). A prompt may declare heads, `"heads": [(m, h),
...]`: every record it keeps (the clean run's and each recorded arm's) then also holds what a declared head's own reads
at the read position p need (`recovered.unit_reads.reads_from_record`, the routing margin of UIR.5 and its pair rule):
for each declared head's block m the block's INPUT ROWS ("attn_in"[m], the residual before its attention), and for each
declared head its ATTENTION PATTERN ROW at p ("pat"[(m, h)], entries 0..p). The clean run and a recorded weight-edit
arm keep the rows at every position ("attn_at" 0). A recorded read-position arm keeps its own row at p only ("attn_at"
p): causal attention means its keys and values at earlier positions ARE the clean run's (the row arm's attention is
computed against them), so the reader takes rows 0..p-1 from the clean record. Nothing the executor computes changes.
THE PRICE, float64: n x H per declared block for the clean run and for each recorded weight-edit arm (Llama-3.1-8B at
n = 1,024: 32 MiB a block, 1 GiB for all 32), H per declared block for each recorded read-position arm (32 KiB), and n
per declared head per record.

THE LAST-ROW SOFTMAX. A row arm's attention row has no masked entry (it is the last row of the causal pattern), so its
softmax is `softmax_causal`'s arithmetic on one unmasked row (subtract the max, exponentiate, normalize), written out
here because `softmax_causal` takes a square score matrix.

ALSO HERE: the independent reference on transformers' own decoder modules (`reference_forward`, `shipped_forward`,
`hf_decoder_layers`), the read-position account (`account`: the fan of the declared margin through the final RMSNorm, per
component and per neuron, with its two closures), and the binding of computed corners to the owned Boolean lattice of
`recovered/deciding.py` (`lattice_arms`, `corner_lattice`). Stored tensors are read through any getter; on a checkpoint,
the owned `recovered.streaming.SafetensorsStore` (`get`, `rows`).

BLIND CLASS. The verdicts are about the arrays this process read from the files it was handed; that the files are the
declared snapshot is the caller's binding (it records their digests). Float64 throughout; the stored bf16 values widen
to float64 exactly.
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import math
from dataclasses import dataclass, field
from fractions import Fraction
import numpy as np
from . import fan_through_norm, norm_sigma, softmax_causal
from .llama import _cos_sin, _rope, rms_forward, silu

class ExecutorRefusal(ValueError):
    """TYPED REFUSAL for an arm or prompt outside the executor's declared schema (a removal kind other than a neuron,
    an index past the layer, a start after a removal, duplicate names, a rotary table too short)."""

def removal_of(keys) -> dict:
    """`("neuron", L, j)` keys -> {L: sorted unique int64 array}. Any other key kind REFUSES (this executor removes
    MLP neurons only)."""
    out = {}
    for key in keys or ():
        if not (isinstance(key, tuple) and len(key) == 3 and (key[0] == 'neuron')):
            raise ExecutorRefusal(f"removal key {key!r}: the executor removes ('neuron', L, j) only")
        L, j = (key[1], key[2])
        for v in (L, j):
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) < 0:
                raise ExecutorRefusal(f'removal key {key!r}: indices are non-negative ints')
        out.setdefault(int(L), []).append(int(j))
    return {L: np.unique(np.asarray(v, np.int64)) for L, v in out.items()}

def removal_keys(rem: dict) -> set:
    """The inverse of `removal_of`: {L: idx} -> the `_recon_core` key set."""
    return {('neuron', int(L), int(j)) for L, idx in rem.items() for j in np.asarray(idx).tolist()}

def removal_union(*rems) -> dict:
    out = {}
    for rem in rems:
        for L, idx in (rem or {}).items():
            out[int(L)] = np.union1d(out.get(int(L), np.zeros(0, np.int64)), np.asarray(idx, np.int64))
    return out

@dataclass
class Arm:
    """One state carried beside the clean run. scope "row" = removal at the read position (the last) only; "seq" =
    a weight edit (every position). `start` = the first layer the arm is computed at (None: its first removed layer;
    an arm with no removal then never parts from the clean run). `record` keeps its read-position writes for the
    account; `keep_all` keeps a seq arm's final residual at every position. `inject` (row arms only) = (layer, where,
    vector): the arm starts at `layer` with its read-position state replaced by `vector` before that layer's attention
    (where "attn") or before its MLP ("mlp")."""
    name: str
    removal: dict = field(default_factory=dict)
    scope: str = 'row'
    record: bool = False
    start: int | None = None
    keep_all: bool = False
    inject: tuple | None = None

def _validate_heads(heads, L, NH) -> dict:
    """The declared heads [(layer, head), ...] -> {layer: sorted unique heads}. A malformed entry, a layer outside the
    stack or a head outside the layer's query heads refuses."""
    out = {}
    for hd in heads or ():
        if not (isinstance(hd, (tuple, list)) and len(hd) == 2):
            raise ExecutorRefusal(f'declared head {hd!r}: a (layer, head) pair')
        for v in hd:
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
                raise ExecutorRefusal(f'declared head {hd!r}: indices are ints')
        m, h = (int(hd[0]), int(hd[1]))
        if not 0 <= m < L:
            raise ExecutorRefusal(f'declared head {hd!r}: layer outside the {L}-layer stack')
        if not 0 <= h < NH:
            raise ExecutorRefusal(f"declared head {hd!r}: head outside the layer's {NH} query heads")
        out.setdefault(m, set()).add(h)
    return {m: tuple(sorted(hs)) for m, hs in sorted(out.items())}

def _validate_arms(arms, L, d_ff):
    names = set()
    out = []
    for a in arms:
        if not isinstance(a, Arm):
            raise ExecutorRefusal(f'{a!r} is not an Arm')
        if a.name == 'clean' or a.name in names:
            raise ExecutorRefusal(f'arm name {a.name!r} is reserved or repeated')
        names.add(a.name)
        if a.scope not in ('row', 'seq'):
            raise ExecutorRefusal(f'arm {a.name}: scope {a.scope!r} (row or seq)')
        rem = {}
        for Lr, idx in (a.removal or {}).items():
            if isinstance(Lr, bool) or not isinstance(Lr, (int, np.integer)) or (not 0 <= int(Lr) < L):
                raise ExecutorRefusal(f'arm {a.name}: layer {Lr!r} outside the {L}-layer stack')
            idx = np.unique(np.asarray(idx, np.int64))
            if idx.size and (idx[0] < 0 or idx[-1] >= d_ff):
                raise ExecutorRefusal(f'arm {a.name}: a neuron index outside [0, {d_ff}) at layer {Lr}')
            if idx.size:
                rem[int(Lr)] = idx
        first = min(rem) if rem else L
        inj = None
        if a.inject is not None:
            if a.scope != 'row':
                raise ExecutorRefusal(f"arm {a.name}: an injected state is a read-position (row) arm's")
            if a.record:
                raise ExecutorRefusal(f'arm {a.name}: inject-record: an injected arm is not recorded')
            if not (isinstance(a.inject, tuple) and len(a.inject) == 3):
                raise ExecutorRefusal(f'arm {a.name}: inject is (layer, where, vector)')
            Li, where, vec = a.inject
            if isinstance(Li, bool) or not isinstance(Li, (int, np.integer)) or (not 0 <= int(Li) < L):
                raise ExecutorRefusal(f'arm {a.name}: injection layer {Li!r} outside the {L}-layer stack')
            if where not in ('attn', 'mlp'):
                raise ExecutorRefusal(f'arm {a.name}: injection point {where!r} (attn or mlp)')
            vec = np.asarray(vec, np.float64)
            if vec.ndim != 1 or not np.all(np.isfinite(vec)):
                raise ExecutorRefusal(f'arm {a.name}: the injected state is one finite vector')
            if rem and first < int(Li):
                raise ExecutorRefusal(f'arm {a.name}: inject-below-removal: layer {first} is removed below the injection layer {int(Li)}')
            if a.start is not None and int(a.start) != int(Li):
                raise ExecutorRefusal(f'arm {a.name}: an injected arm starts at its injection layer')
            inj = (int(Li), where, vec.copy())
            start = int(Li)
        else:
            start = first if a.start is None else int(a.start)
            if not 0 <= start <= L or start > first:
                raise ExecutorRefusal(f'arm {a.name}: start {a.start} after its first removed layer {first}')
        out.append(Arm(a.name, rem, a.scope, bool(a.record), start, bool(a.keep_all), inj))
    return out

class LayerOuterExecutor:
    """The Llama/Qwen2 forward with the layer as the outer loop. `get(name)` returns a stored tensor as float64 (a
    resident getter or `SafetensorsStore.get`); `rows(name, ids)` an embedding gather (optional); `slices(name, a, b)`
    a row range (optional; the chunked readout). `cfg` is `backends.llama._cfg_from`'s dict. `cos_sin` = an explicit
    (cos, sin) table of at least n rows: a TEST SEAM (an independent reference's own rotary table); None = the
    backend's `_cos_sin` with the config's rope scaling."""

    def __init__(self, get, cfg, qkv_bias=False, rows=None, slices=None, cos_sin=None, chunk: int=8192, vocab: int | None=None):
        self.get, self.cfg, self.qkv_bias = (get, dict(cfg), bool(qkv_bias))
        self.rows_fn, self.slices_fn, self.cos_sin, self.chunk = (rows, slices, cos_sin, int(chunk))
        if slices is not None and (not vocab):
            raise ExecutorRefusal('a chunked readout (slices) needs the vocabulary size')
        self.vocab = None if vocab is None else int(vocab)
        self.L, self.NH, self.NKV, self.H, self.HD = (cfg['L'], cfg['NH'], cfg['NKV'], cfg['H'], cfg['HD'])
        if self.NKV <= 0 or self.NH % self.NKV:
            raise ExecutorRefusal(f'GQA needs n_head % n_kv == 0 ({self.NH}, {self.NKV})')
        self.rep, self.eps, self.scale = (self.NH // self.NKV, cfg['eps'], 1.0 / math.sqrt(self.HD))
        self.layer_reads = 0

    def _layer(self, i):
        p = f'model.layers.{i}.'
        g = self.get
        W = {'ln1': g(p + 'input_layernorm.weight'), 'q': g(p + 'self_attn.q_proj.weight'), 'k': g(p + 'self_attn.k_proj.weight'), 'v': g(p + 'self_attn.v_proj.weight'), 'o': g(p + 'self_attn.o_proj.weight'), 'ln2': g(p + 'post_attention_layernorm.weight'), 'gate': g(p + 'mlp.gate_proj.weight'), 'up': g(p + 'mlp.up_proj.weight'), 'down': g(p + 'mlp.down_proj.weight')}
        if self.qkv_bias:
            W.update(bq=g(p + 'self_attn.q_proj.bias'), bk=g(p + 'self_attn.k_proj.bias'), bv=g(p + 'self_attn.v_proj.bias'))
        self.layer_reads += 1
        return W

    def _embed(self, ids):
        name = 'model.embed_tokens.weight'
        if self.rows_fn is not None:
            return np.asarray(self.rows_fn(name, list(ids)), np.float64).copy()
        return np.asarray(self.get(name), np.float64)[list(ids)].copy()

    def _table(self, n):
        if self.cos_sin is None:
            return _cos_sin(n, self.HD, self.cfg['theta'], self.cfg.get('scaling'))
        cos, sin = self.cos_sin
        if cos.shape[0] < n or sin.shape[0] < n or cos.shape[1] != self.HD:
            raise ExecutorRefusal(f'the explicit rotary table has {cos.shape} rows for n = {n}, head_dim {self.HD}')
        return (np.asarray(cos[:n], np.float64), np.asarray(sin[:n], np.float64))

    def _qkv(self, x, W, cos, sin):
        n = x.shape[0]
        h = rms_forward(x, W['ln1'], self.eps)
        q = h @ W['q'].T
        k = h @ W['k'].T
        v = h @ W['v'].T
        if self.qkv_bias:
            q = q + W['bq']
            k = k + W['bk']
            v = v + W['bv']
        q = _rope(q.reshape(n, self.NH, self.HD), cos, sin)
        k = _rope(k.reshape(n, self.NKV, self.HD), cos, sin)
        return (q, k, v.reshape(n, self.NKV, self.HD))

    def _attn_seq(self, x, W, cos, sin, keep=()):
        """Full causal attention over the sequence: (the summed write [n, H], roped keys, values, z [n, NH*HD], {head:
        its pattern row at the last position [n]} for the heads in `keep`)."""
        n = x.shape[0]
        q, k, v = self._qkv(x, W, cos, sin)
        z = np.empty((n, self.NH * self.HD))
        pats = {}
        for hh in range(self.NH):
            g = hh // self.rep
            pat = softmax_causal(q[:, hh] @ k[:, g].T * self.scale)
            if hh in keep:
                pats[hh] = pat[n - 1].copy()
            z[:, hh * self.HD:(hh + 1) * self.HD] = pat @ v[:, g]
        return (z @ W['o'].T, k, v, z, pats)

    def _attn_rows(self, R, W, kc, vc, cos_p, sin_p, p, keep=()):
        """The last row of attention for A states R [A, H] at position p, against the clean keys/values kc, vc of
        positions 0..p-1 ([n, NKV, HD], roped) and each state's own key/value at p. Returns (the summed write [A, H], z,
        {head: its pattern rows [A, p+1]} for the heads in `keep`)."""
        A = R.shape[0]
        cp = np.repeat(cos_p[None, :], A, axis=0)
        sp = np.repeat(sin_p[None, :], A, axis=0)
        q, k, v = self._qkv(R, W, cp, sp)
        Kc, Vc = (kc[:p], vc[:p])
        z = np.empty((A, self.NH * self.HD))
        pats = {}
        for hh in range(self.NH):
            g = hh // self.rep
            s = np.concatenate([q[:, hh] @ Kc[:, g].T, np.einsum('ad,ad->a', q[:, hh], k[:, g])[:, None]], axis=1)
            s = s * self.scale
            s = s - s.max(1, keepdims=True)
            e = np.exp(s)
            pat = e / e.sum(1, keepdims=True)
            if hh in keep:
                pats[hh] = pat.copy()
            z[:, hh * self.HD:(hh + 1) * self.HD] = pat[:, :p] @ Vc[:, g] + pat[:, p:] * v[:, g]
        return (z @ W['o'].T, z, pats)

    def _act(self, x, W):
        h2 = rms_forward(x, W['ln2'], self.eps)
        return silu(h2 @ W['gate'].T) * (h2 @ W['up'].T)

    def _heads_row(self, z_row, W):
        """Per-head writes at one position: [NH, H] (head hh's z slice through its o_proj columns)."""
        HD = self.HD
        return np.stack([z_row[hh * HD:(hh + 1) * HD] @ W['o'][:, hh * HD:(hh + 1) * HD].T for hh in range(self.NH)])

    def run(self, prompts) -> list:
        """prompts: a list of dicts {"ids": [...], "arms": [Arm, ...], "record_clean": bool, "keep_all": bool,
        "heads": [(layer, head), ...]}. Returns one dict a prompt: n, p, "x" {arm: final residual at p} (the clean run
        under "clean"), "x_all" {"clean" and keep_all seq arms: [n, H]}, "rec" {recorded arm: {"embed" [H], "heads"
        [L, NH, H], "mlp" [L, H], "act" [L, d_ff] (the EFFECTIVE activations, removals applied)}}; with declared heads
        each record also holds "attn_in" {block: its input rows from position "attn_at" to p} and "pat" {(block, head):
        the head's pattern row at p [p+1]} (the module docstring's HEADS AS CARRIERS)."""
        W0 = self._layer(0)
        d_ff = W0['gate'].shape[0]
        states = []
        for P in prompts:
            ids = list(P['ids'])
            if not ids:
                raise ExecutorRefusal('an empty prompt')
            n = len(ids)
            arms = _validate_arms(P.get('arms', ()), self.L, d_ff)
            heads = _validate_heads(P.get('heads', ()), self.L, self.NH)
            rec_clean = bool(P.get('record_clean', False)) or any((a.record for a in arms))
            cos, sin = self._table(n)
            x = self._embed(ids)
            st = {'n': n, 'p': n - 1, 'x': x, 'cos': cos, 'sin': sin, 'arms': arms, 'seq': {}, 'row': [], 'R': None, 'rec': {}, 'keep_all': bool(P.get('keep_all', False)), 'embed_p': x[n - 1].copy(), 'd_ff': d_ff, 'heads': heads}
            for a in ([Arm('clean', record=True)] if rec_clean else []) + [a for a in arms if a.record]:
                st['rec'][a.name] = {'heads': np.zeros((self.L, self.NH, self.H)), 'mlp': np.zeros((self.L, self.H)), 'act': np.zeros((self.L, d_ff)), 'from': a.start if a.name != 'clean' else 0}
                if heads:
                    row = a.name != 'clean' and a.scope == 'row'
                    st['rec'][a.name].update(attn_in={}, pat={}, attn_at=n - 1 if row else 0)
            states.append(st)
        for i in range(self.L):
            W = W0 if i == 0 else self._layer(i)
            for st in states:
                self._step(i, W, st)
            W = W0 = None
        return [self._finish(st) for st in states]

    def _step(self, i, W, st):
        p, arms = (st['p'], st['arms'])
        for a in arms:
            if a.start == i:
                if a.scope == 'seq':
                    st['seq'][a.name] = st['x'].copy()
                else:
                    st['row'].append(a)
                    if a.inject is not None and a.inject[1] == 'attn':
                        if a.inject[2].shape[0] != st['x'].shape[1]:
                            raise ExecutorRefusal(f"arm {a.name}: the injected state has {a.inject[2].shape[0]} entries for width {st['x'].shape[1]}")
                        r = a.inject[2][None, :].copy()
                    else:
                        r = st['x'][p][None, :].copy()
                    st['R'] = r if st['R'] is None else np.concatenate([st['R'], r], axis=0)
        rec = st['rec']
        blk = st['heads'].get(i, ())
        x = st['x']
        keep = blk if 'clean' in rec else ()
        if keep:
            rec['clean']['attn_in'][i] = x.copy()
        a_out, kc, vc, z, pats = self._attn_seq(x, W, st['cos'], st['sin'], keep)
        if 'clean' in rec:
            rec['clean']['heads'][i] = self._heads_row(z[p], W)
            for hh, row in pats.items():
                rec['clean']['pat'][i, hh] = row
        x = x + a_out
        act = self._act(x, W)
        mlp = act @ W['down'].T
        if 'clean' in rec:
            rec['clean']['act'][i] = act[p]
            rec['clean']['mlp'][i] = mlp[p]
        st['x'] = x + mlp
        for a in arms:
            if a.scope != 'seq' or a.name not in st['seq']:
                continue
            xs = st['seq'][a.name]
            keep = blk if a.name in rec else ()
            if keep:
                rec[a.name]['attn_in'][i] = xs.copy()
            a_out, _, _, zs, pats = self._attn_seq(xs, W, st['cos'], st['sin'], keep)
            if a.name in rec:
                rec[a.name]['heads'][i] = self._heads_row(zs[p], W)
                for hh, row in pats.items():
                    rec[a.name]['pat'][i, hh] = row
            xs = xs + a_out
            act = self._act(xs, W)
            rm = a.removal.get(i)
            if rm is not None:
                act[:, rm] = 0.0
            mlp = act @ W['down'].T
            if a.name in rec:
                rec[a.name]['act'][i] = act[p]
                rec[a.name]['mlp'][i] = mlp[p]
            st['seq'][a.name] = xs + mlp
        if st['row']:
            R = st['R']
            kept = [r for r, a in enumerate(st['row']) if a.name in rec] if blk else []
            for r in kept:
                rec[st['row'][r].name]['attn_in'][i] = R[r][None, :].copy()
            a_out, zr, pats = self._attn_rows(R, W, kc, vc, st['cos'][p], st['sin'][p], p, blk if kept else ())
            for r in kept:
                for hh, P_ in pats.items():
                    rec[st['row'][r].name]['pat'][i, hh] = P_[r].copy()
            R = R + a_out
            for r, a in enumerate(st['row']):
                if a.inject is not None and a.inject[1] == 'mlp' and (a.inject[0] == i):
                    if a.inject[2].shape[0] != R.shape[1]:
                        raise ExecutorRefusal(f'arm {a.name}: the injected state has {a.inject[2].shape[0]} entries for width {R.shape[1]}')
                    R[r] = a.inject[2]
            act = self._act(R, W)
            for r, a in enumerate(st['row']):
                rm = a.removal.get(i)
                if rm is not None:
                    act[r, rm] = 0.0
            mlp = act @ W['down'].T
            for r, a in enumerate(st['row']):
                if a.name in rec:
                    rec[a.name]['heads'][i] = self._heads_row(zr[r], W)
                    rec[a.name]['act'][i] = act[r]
                    rec[a.name]['mlp'][i] = mlp[r]
            st['R'] = R + mlp

    def _finish(self, st):
        p = st['p']
        out = {'n': st['n'], 'p': p, 'x': {'clean': st['x'][p].copy()}, 'x_all': {}, 'rec': {}}
        if st['keep_all']:
            out['x_all']['clean'] = st['x']
        for a in st['arms']:
            if a.scope == 'seq':
                xs = st['seq'].get(a.name, st['x'])
                out['x'][a.name] = xs[p].copy()
                if a.keep_all:
                    out['x_all'][a.name] = xs
            else:
                out['x'][a.name] = st['x'][p].copy()
        for r, a in enumerate(st['row']):
            out['x'][a.name] = st['R'][r].copy()
        for name, rc in st['rec'].items():
            s = rc['from']
            if name != 'clean' and s > 0:
                cl = st['rec']['clean']
                for key in ('heads', 'mlp', 'act'):
                    rc[key][:s] = cl[key][:s]
                if 'attn_in' in rc:
                    for m, hs in st['heads'].items():
                        if m < s:
                            rows = cl['attn_in'][m]
                            rc['attn_in'][m] = rows[p:p + 1].copy() if rc['attn_at'] == p else rows.copy()
                            for hh in hs:
                                rc['pat'][m, hh] = cl['pat'][m, hh].copy()
            out['rec'][name] = {'embed': st['embed_p'], 'heads': rc['heads'], 'mlp': rc['mlp'], 'act': rc['act']}
            if 'attn_in' in rc:
                out['rec'][name].update(attn_in=dict(sorted(rc['attn_in'].items())), attn_at=rc['attn_at'], pat=dict(sorted(rc['pat'].items())))
        return out

    def final_rows(self, X) -> np.ndarray:
        return rms_forward(np.atleast_2d(np.asarray(X, np.float64)), self.get('model.norm.weight'), self.eps)

    def logits(self, X) -> np.ndarray:
        """The readout rows for final residuals X [K, H] -> [K, V]: the final RMSNorm, then the unembedding in row
        chunks of `chunk` (read by `slices` when given, else the whole matrix once)."""
        xn = self.final_rows(X)
        name = 'model.embed_tokens.weight' if self.cfg['tie'] else 'lm_head.weight'
        if self.slices_fn is None:
            return xn @ np.asarray(self.get(name), np.float64).T
        V = self.vocab
        out = np.empty((xn.shape[0], V))
        for a in range(0, V, self.chunk):
            b = min(V, a + self.chunk)
            out[:, a:b] = xn @ np.asarray(self.slices_fn(name, a, b), np.float64).T
        return out

    def unembed_rows(self, ids) -> np.ndarray:
        name = 'model.embed_tokens.weight' if self.cfg['tie'] else 'lm_head.weight'
        if self.rows_fn is not None:
            return np.asarray(self.rows_fn(name, list(ids)), np.float64)
        return np.asarray(self.get(name), np.float64)[list(ids)]

def _t64(a):
    torch = _wb_import_optional('torch', extra='torch')
    return (a if torch.is_tensor(a) else torch.as_tensor(np.asarray(a, np.float64))).to(torch.float64)

def reference_forward(x_embeds, layers, tables, eps) -> list:
    """THE INDEPENDENT REFERENCE: transformers' own Llama decoder-layer modules (the q/k/v/o projections,
    `apply_rotary_pos_emb`, `repeat_kv`, the MLP module, the weight layout) applied in float64 with HF's three float32
    steps LIFTED to float64 here, not in transformers: the RMSNorm (HF casts to float32), the rotary angles (the
    caller's float64 tables) and the attention softmax (HF eager: float32). A reference that calls the modules, never
    a hook. Layer-outer: `layers` is an iterable of float64 `LlamaDecoderLayer` modules (resident, or built one at a
    time from a store by `hf_decoder_layers`), each applied to every prompt before the next is built. x_embeds: a list
    of [n_b, H]; tables: a list of (cos, sin) [n_b, head_dim]. Returns the final residuals [n_b, H] (before the final
    norm) as float64 arrays."""
    torch = _wb_import_optional('torch', extra='torch')
    apply_rotary_pos_emb = _wb_from_optional_one('transformers.models.llama.modeling_llama', 'apply_rotary_pos_emb', extra='hf')
    repeat_kv = _wb_from_optional_one('transformers.models.llama.modeling_llama', 'repeat_kv', extra='hf')
    xs = [_t64(x)[None] for x in x_embeds]
    cs = [(_t64(c)[None], _t64(s)[None]) for c, s in tables]
    masks = [torch.full((x.shape[1], x.shape[1]), float('-inf'), dtype=torch.float64).triu(1) for x in xs]

    def rms(t, w):
        return w * (t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps))
    with torch.no_grad():
        for layer in layers:
            at = layer.self_attn
            HD = at.head_dim
            for b, x in enumerate(xs):
                n = x.shape[1]
                h = rms(x, layer.input_layernorm.weight)
                q = at.q_proj(h).view(1, n, -1, HD).transpose(1, 2)
                k = at.k_proj(h).view(1, n, -1, HD).transpose(1, 2)
                v = at.v_proj(h).view(1, n, -1, HD).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, cs[b][0], cs[b][1])
                k = repeat_kv(k, at.num_key_value_groups)
                v = repeat_kv(v, at.num_key_value_groups)
                w = torch.softmax(torch.matmul(q, k.transpose(2, 3)) * at.scaling + masks[b], dim=-1)
                o = torch.matmul(w, v).transpose(1, 2).reshape(1, n, -1)
                x = x + at.o_proj(o)
                xs[b] = x + layer.mlp(rms(x, layer.post_attention_layernorm.weight))
    return [x[0].numpy().astype(np.float64) for x in xs]

def shipped_forward(x_embeds, layers, tables) -> list:
    """transformers' Llama decoder layers AS SHIPPED (each layer's own forward: its float32 RMSNorm, the caller's rotary
    tables -- HF's own float32-computed ones for this arm -- and eager attention's float32 softmax), layer-outer over
    the prompts, with the standard causal additive mask. Returns the final residuals (before the final norm)."""
    torch = _wb_import_optional('torch', extra='torch')
    xs = [_t64(x)[None] for x in x_embeds]
    cs = [(_t64(c)[None], _t64(s)[None]) for c, s in tables]
    lo = torch.finfo(torch.float64).min
    masks = [torch.full((x.shape[1], x.shape[1]), lo, dtype=torch.float64).triu(1)[None, None] for x in xs]
    with torch.no_grad():
        for layer in layers:
            for b, x in enumerate(xs):
                n = x.shape[1]
                xs[b] = layer(x, attention_mask=masks[b], position_ids=torch.arange(n)[None], position_embeddings=cs[b])
    return [x[0].numpy().astype(np.float64) for x in xs]

def hf_decoder_layers(store, config, layers=None):
    """transformers' `LlamaDecoderLayer` modules built one at a time on the meta device and filled from a store's float64
    tensors (strict: every parameter of the module read, none left over), float64, eager attention. A generator: the
    previous layer is released before the next is built."""
    torch = _wb_import_optional('torch', extra='torch')
    LlamaDecoderLayer = _wb_from_optional_one('transformers.models.llama.modeling_llama', 'LlamaDecoderLayer', extra='hf')
    config._attn_implementation = 'eager'
    for i in range(config.num_hidden_layers) if layers is None else layers:
        with torch.device('meta'):
            layer = LlamaDecoderLayer(config, i)
        layer = layer.to_empty(device='cpu').to(torch.float64)
        sd = {k: torch.from_numpy(np.ascontiguousarray(store.get(f'model.layers.{i}.{k}'))) for k in layer.state_dict()}
        layer.load_state_dict(sd, strict=True)
        layer.eval()
        yield layer
        del layer, sd

def _fan(rec: dict, x_f, gamma, eps, d) -> dict:
    x_f = np.asarray(x_f, np.float64)
    sigma = norm_sigma(x_f, False, eps)
    terms = {'embed': fan_through_norm(rec['embed'], gamma, sigma, d, False)}
    Ln, NH = rec['heads'].shape[:2]
    for L in range(Ln):
        for hh in range(NH):
            terms['h', L, hh] = fan_through_norm(rec['heads'][L, hh], gamma, sigma, d, False)
        terms['mlp', L] = fan_through_norm(rec['mlp'][L], gamma, sigma, d, False)
    margin = float(x_f / np.sqrt((x_f * x_f).mean() + eps) * gamma @ d)
    total = sum(terms.values())
    return {'sigma': sigma, 'terms': terms, 'margin_from_x': margin, 'fan_residual': total - margin, 'fan_abs': float(sum((abs(v) for v in terms.values()))), 'neurons': {}}

def account_batch(items, gamma, eps, down_rows, layers) -> list:
    """`account` for many (rec, x_f, d) items at once, each layer's down_proj read ONCE for every item that needs it
    (`layers[k]` = the layers item k's per-neuron terms are wanted at). Returns one account dict per item."""
    outs = [_fan(rec, x_f, gamma, eps, d) for rec, x_f, d in items]
    need = sorted({int(L) for ls in layers for L in ls})
    for L in need:
        ks = [k for k, ls in enumerate(layers) if L in ls]
        Dn = np.asarray(down_rows(L), np.float64)
        G = Dn.T @ (np.stack([items[k][2] for k in ks]) * gamma).T
        for col, k in enumerate(ks):
            c = items[k][0]['act'][L] * (G[:, col] / outs[k]['sigma'])
            outs[k]['neurons'][L] = {'c': c, 'residual': float(c.sum() - outs[k]['terms']['mlp', L]), 'abs': float(np.abs(c).sum())}
        del Dn, G
    return outs

def account(rec: dict, x_f, gamma, eps, d, down_rows=None, layers=()) -> dict:
    """The fan of the margin (rms(x_f) * gamma) . d through the final RMSNorm at the read position (the owned kernel
    `fan_through_norm` with `norm_sigma`, center=False), per component: "embed", ("h", L, hh), ("mlp", L); and per
    neuron for `layers`: c_Lj = act_Lj * ((down_L[:, j] * gamma) . d) / sigma (`readers.decision_redundancy`'s neuron
    branch, with sigma factored out). `down_rows(L)` returns down_proj.weight [H, d_ff] of layer L. Emits the two
    closures: the per-neuron sum against its layer's fan term, and the fan sum against the margin."""
    return account_batch([(rec, x_f, d)], gamma, eps, down_rows, [tuple(layers)])[0]

def corner_labels(k: int) -> list:
    """Every corner of k switches as a label: one character per switch, switch 0 first; '1' kept, '0' zeroed (the
    `recovered.deciding.Lattice` corner id)."""
    return [''.join(('1' if m >> s & 1 else '0' for s in range(k))) for m in range(1 << k)]

def lattice_arms(switches, base=None, scope='row', prefix='') -> list:
    """One Arm a corner of the declared switches [(name, removal), ...]: the corner's removal is the union of the
    zeroed switches' removals (and `base`, held removed at every corner). Arm names are `prefix + label`."""
    k = len(switches)
    arms = []
    for lab in corner_labels(k):
        rem = removal_union(base, *[r for (nm, r), ch in zip(switches, lab) if ch == '0'])
        arms.append(Arm(prefix + lab, rem, scope))
    return arms

def corner_lattice(names, values: dict):
    """The owned Lattice (`recovered.deciding.Lattice.of`) from computed corner values {label: float}: each float64
    lifted exactly to a Fraction (a float64 converts losslessly; the kernel refuses a bare float)."""
    from ..recovered.deciding import Lattice
    return Lattice.of(list(names), {lab: Fraction(float(v)) for lab, v in values.items()})
