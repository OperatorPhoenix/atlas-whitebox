"""recovered/streaming.py -- THE STREAMED PROGRAM: a Llama-form decoder enclosed one block at a time from its stored
weights, with the memory routes and the per-block depth diagnostics (2026-11-01).

`archs.py` holds a declared program whole (every block's float64 weights and their |W| copies). A 7B-class net does not
fit that way on this host: Mistral-7B in float64 is 54 GB. This module reads the program's arrays from the stored
safetensors ONE BLOCK AT A TIME (bfloat16, float16 and float32 widen to float64 exactly), composes the same backends
over them, and measures, per block, how the enclosure grows against the network's own first-order sensitivity.
`--recovered-streaming-check` gates it (`_check_recovered_streaming.py`). It imports and subclasses `archs`, `affine`
and `composer`, and edits none of them.

THE STREAMED PROGRAM (`StreamedArchProgram`). The Llama program of `archs.ArchProgram.from_llama` (FM.41-52), read
from a model directory (config.json, safetensors shards and their index) instead of a torch module: block L's arrays
are the ones `from_llama` builds from the same tensors (row-vector orientation, gate | up fused), normalised and
folded by a one-block `ArchProgram` -- the kernel's own constructor and `floats()` -- so a streamed block is the
resident block, array for array. The cache holds one block (the next block's read sensitivity is read at the block
end, so block L + 1 replaces block L there); the readout U, the final norm and the embedding rows are read when used.

THE MEMORY ROUTES (both exact rewrites of the kernel's composition, every rounding bounded by the kernel's own
primitives):
  the MLP in hidden-unit chunks   SwiGLU is elementwise in the hidden unit, so the gate | up read, the SiLU and the
                                  product of chunk c are the kernel's columns c of the whole read; each chunk's form is
                                  written into the one activation form, and the down write (with its partial
                                  promotion) is the kernel's on that form. The transients of one position's MLP fall
                                  by the chunk count. (FM.51; `RECOVERED_COMPUTATION_M_BEHAVIORS.md` §9 names it.)
  the capped symbol budget        the kernel's block end (reduce, then promote every error term) holds at least one
                                  symbol per stream coordinate, N = T d (61 440 for Mistral-7B at T = 15: 30 GB a
                                  stream copy). promote="capped" holds at most K: at each block end the K heaviest of
                                  {the symbols, by sum_t |G_g,t| . w_t} and {the error coordinates, by e_t,i w_t,i}
                                  (w the next block's read sensitivity, `archs._ZonoArch._weights`) are kept or
                                  promoted, every other symbol merged into the error term (`affine.reduce_forms`'
                                  merge, e += |G_g|); `mid_top` m promotes the m heaviest error coordinates of each
                                  attention residual by the MLP read's sensitivity (the capped "half"). Sound for any
                                  choice: merging bounds |G_g eps_g| <= |G_g|, and any subset of an error term may be
                                  promoted (`affine._Zono._promote`). The selection is a tightness choice only.

THE DEPTH DIAGNOSTICS (a yardstick; soundness never rests on them). `stream_sensitivities` reads the decision's
first-order sensitivity by a streamed float64 reverse sweep through the same block equations (`block_mirror`, the
per-block body of `archs.arch_mirror`): for the p rivals closest at the declared point, a_L,u = d m_u / d X_L (the
margin's gradient with respect to the stream leaving block L, all positions), and the first-order radius r1_L =
min_u m_u / ||a_L,u||_1 of an L-inf ball there (`affine.margin_jacobian`'s r1 over the declared rivals). At each block
end the enclosure reports, before and after its reduction, the decision-direction first-order radius rho_L,u =
sum_g |a_L,u . G_g| + |a_L,u| . e (F7 GPT-2 §11.1's rho) and the residual hull's largest width. A first-order-exact
enclosure has rho_L = rho_(L-1) + (block L's fresh rounding read through a_L): the network's own sensitivity is
divided out exactly, so rho_L / rho_(L-1) is the enclosure's EXCESS in the decision direction; the hull's growth over
r1's growth is the same excess read through the hull (`RECOVERED_COMPUTATION_E_ARCHITECTURES.md` §4.4's comparison).

BLIND CLASS. A verdict encloses the program of the arrays this process read from the declared files on the forms it
was handed; that the files are the declared snapshot is the caller's binding (it records their digests). The sweep's
gradients come from a float64 execution of the real program's smooth branch, not from the enclosure.
"""
from __future__ import annotations
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import json
import threading
import time
from pathlib import Path
import numpy as np
from . import affine as AF
from . import archs as AR
from . import composer as CP
Refusal = _wb_from_optional_one('atlas_whitebox.recovered.certificates', 'Refusal', extra='optional')
_up = CP._up
_DROP = set()
_EXACT = ('torch.bfloat16', 'torch.float16', 'torch.float32', 'torch.float64')
SMALL_TENSORS = ('model.norm.weight', 'model.layers.*.input_layernorm.weight', 'model.layers.*.post_attention_layernorm.weight', 'lm_head.weight')
CACHE_CHUNK_BYTES = 32 << 20

class SafetensorsStore:
    """A model directory's safetensors (one file or shards with `model.safetensors.index.json`), read one tensor at a
    time: each shard is opened, the tensor copied out and widened to float64 (bfloat16, float16 and float32 embed in
    binary64 exactly), and the shard closed again (an open shard's map is charged to the process's commit).

    THE SMALL-TENSOR CACHE (A19, lane LIFT19; opt-in: `cache=` a directory). A18's NOM18 measured that every tensor read
    through the shard opens a 5 GB shard map charged to the process's commit: reading the norm weights put a reads worker
    at 10.2 GB, and caching the norms and the unembedding brought it to 1.2 GB. With `cache` declared, every tensor whose
    name matches `cached` (fnmatch patterns; default `SMALL_TENSORS`, the norms and the unembedding, and
    `model.embed_tokens.weight` when the snapshot stores no `lm_head.weight`, a tied unembedding) is written ONCE from its
    shard as its exact float64 widening (`<name>.npy`), tied to the shard's read element by element at its write and hashed
    there (sha256 per block of rows, `chunk_bytes` a block; `<name>.json` holds the hashes and the source shard's size and
    modification time). Every later read opens no shard: it checks the source's stamp (`cache-stale` when the shard
    changed), the file's shape, and the sha256 of every block it serves (`cache-altered`): `get` checks every block,
    `rows` the blocks holding its rows. A tensor of one block comes back as an in-memory copy, a larger one as its verified
    read-only memory map (file-backed: no commit charge). `reads` counts shard opens; `cache_hits` the reads served from
    the cache. Build the cache in one process before workers start (two writers of one name race on the rename). A
    tensor whose name matches no pattern is read from its shard, as before. BLIND CLASS: a byte served is checked against
    the hash written at the write; a rewrite of the data and its hash file together is not detected (pin the `.json`
    files' digests beside a result that needs that)."""

    def __init__(self, root, cache=None, cached=None, chunk_bytes: int=CACHE_CHUNK_BYTES):
        safe_open = _wb_from_optional_one('safetensors', 'safe_open', extra='hf')
        self._open = safe_open
        self.root = Path(root)
        idx = self.root / 'model.safetensors.index.json'
        if idx.exists():
            wm = json.loads(idx.read_text())['weight_map']
            self.files = {k: self.root / v for k, v in wm.items()}
        else:
            f = self.root / 'model.safetensors'
            with safe_open(str(f), framework='pt', device='cpu') as h:
                self.files = {k: f for k in h.keys()}
        self.reads = 0
        self.cache_hits = 0
        self.cache = None if cache is None else Path(cache)
        if self.cache is not None:
            self.cache.mkdir(parents=True, exist_ok=True)
            pats = tuple(SMALL_TENSORS if cached is None else cached)
            if cached is None and 'lm_head.weight' not in self.files:
                pats += ('model.embed_tokens.weight',)
            self.cached = pats
        else:
            self.cached = ()
        if int(chunk_bytes) < 8:
            raise Refusal('chunk-shape', f'chunk_bytes {chunk_bytes}: at least one float64')
        self.chunk_bytes = int(chunk_bytes)

    def names(self):
        return sorted(self.files)

    def _tensor(self, name, rows=None):
        if name not in self.files:
            raise Refusal('missing-tensor', f'{name} is not in {self.root}')
        with self._open(str(self.files[name]), framework='pt', device='cpu') as h:
            if rows is None:
                t = h.get_tensor(name)
            else:
                torch = _wb_import_optional('torch', extra='torch')
                sl = h.get_slice(name)
                t = torch.cat([sl[int(i):int(i) + 1] for i in rows], 0)
        if str(t.dtype) not in _EXACT:
            raise Refusal('stored-dtype', f'{name}: {t.dtype} has no exact float64 widening here')
        self.reads += 1
        return t

    def is_cached(self, name) -> bool:
        import fnmatch
        return self.cache is not None and name in self.files and any((fnmatch.fnmatchcase(name, p) for p in self.cached))

    def _cache_paths(self, name):
        safe = ''.join((ch if ch.isalnum() or ch in '._-' else '_' for ch in name))
        return (self.cache / f'{safe}.npy', self.cache / f'{safe}.json')

    def _source_stamp(self, name) -> dict:
        p = Path(self.files[name])
        st = p.stat()
        return {'file': p.name, 'bytes': int(st.st_size), 'mtime_ns': int(st.st_mtime_ns)}

    def _block_rows(self, shape) -> int:
        row = 8 * int(np.prod(shape[1:])) if len(shape) > 1 else 8
        return max(1, self.chunk_bytes // row)

    @staticmethod
    def _block_hash(a) -> str:
        import hashlib
        return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

    def _cache_write(self, name) -> None:
        import os
        torch = _wb_import_optional('torch', extra='torch')
        npy, meta = self._cache_paths(name)
        stamp = self._source_stamp(name)
        t = self._tensor(name)
        a = np.ascontiguousarray(t.to(torch.float64).numpy())
        if a.ndim == 0:
            raise Refusal('cache-shape', f'{name}: a scalar is not cached')
        tmp = npy.with_name(f'{npy.stem}.{os.getpid()}.tmp.npy')
        np.save(tmp, a)
        mm = np.load(tmp, mmap_mode='r')
        if mm.shape != a.shape or mm.dtype != np.float64 or (not np.array_equal(mm, a)):
            del mm
            raise Refusal('cache-untied', f"{name}: the cache file does not tie the shard's read")
        br = self._block_rows(a.shape)
        hashes = [self._block_hash(mm[i:i + br]) for i in range(0, a.shape[0], br)]
        del mm
        os.replace(tmp, npy)
        body = {'name': name, 'shape': list(a.shape), 'dtype': 'float64', 'stored_dtype': str(t.dtype), 'block_rows': br, 'blocks': hashes, 'source': stamp, 'written_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
        tmpj = meta.with_name(f'{meta.name}.{os.getpid()}.tmp')
        tmpj.write_text(json.dumps(body, indent=1, sort_keys=True), encoding='utf-8')
        os.replace(tmpj, meta)

    def _cache_open(self, name):
        npy, meta = self._cache_paths(name)
        if not (npy.exists() and meta.exists()):
            self._cache_write(name)
        m = json.loads(meta.read_text(encoding='utf-8'))
        if m.get('name') != name:
            raise Refusal('cache-altered', f"{name}: the cache's hash file names {m.get('name')}")
        if m['source'] != self._source_stamp(name):
            raise Refusal('cache-stale', f'{name}: the source shard changed since the cache was written')
        mm = np.load(npy, mmap_mode='r')
        if list(mm.shape) != m['shape'] or mm.dtype != np.float64:
            raise Refusal('cache-altered', f"{name}: the cache file's shape or dtype differs from its hash file")
        return (mm, m)

    def _cache_check(self, mm, m, blocks) -> None:
        br = m['block_rows']
        for b in blocks:
            if self._block_hash(mm[b * br:(b + 1) * br]) != m['blocks'][b]:
                raise Refusal('cache-altered', f"{m['name']}: block {b} does not hash to the sha256 written at its write")

    def cache_now(self, names=None) -> tuple:
        """Write (or check) the cache for `names` (default every cached tensor of the snapshot); returns the names."""
        if self.cache is None:
            raise Refusal('no-cache', 'this store was opened without a cache directory')
        todo = sorted((n for n in self.files if self.is_cached(n))) if names is None else list(names)
        for n in todo:
            if not self.is_cached(n):
                raise Refusal('not-cached', f'{n}: no declared pattern covers it')
            mm, m = self._cache_open(n)
            self._cache_check(mm, m, range(len(m['blocks'])))
            del mm
        return tuple(todo)

    def get(self, name) -> np.ndarray:
        """The stored tensor as float64, exactly (a widening, no rounding); from the checked cache when it is declared."""
        if self.is_cached(name):
            mm, m = self._cache_open(name)
            self._cache_check(mm, m, range(len(m['blocks'])))
            self.cache_hits += 1
            return np.array(mm) if len(m['blocks']) == 1 else mm
        torch = _wb_import_optional('torch', extra='torch')
        return self._tensor(name).to(torch.float64).numpy()

    def rows(self, name, ids) -> np.ndarray:
        """Rows `ids` of a stored matrix (an embedding gather), as float64 exactly; from the checked cache when declared."""
        if self.is_cached(name):
            mm, m = self._cache_open(name)
            ix = [int(i) for i in ids]
            if any((i < 0 or i >= mm.shape[0] for i in ix)):
                raise Refusal('row-range', f'{name}: a row outside 0..{mm.shape[0] - 1}')
            self._cache_check(mm, m, sorted({i // m['block_rows'] for i in ix}))
            self.cache_hits += 1
            return np.array(mm[ix], np.float64)
        torch = _wb_import_optional('torch', extra='torch')
        return self._tensor(name, ids).to(torch.float64).numpy()

    def dtype(self, name) -> str:
        with self._open(str(self.files[name]), framework='pt', device='cpu') as h:
            return str(h.get_slice(name).get_dtype())

def llama_block_arrays(get, i: int):
    """Block i's arrays exactly as `archs.ArchProgram.from_llama` builds them (row-vector orientation y = x W + b;
    K | V and gate | up fused), from a getter of the stored tensors."""
    p = f'model.layers.{i}.'
    has = getattr(get, 'has', lambda k: True)
    g = lambda k: get(k) if has(k) else None
    bq, bk, bv = (g(p + 'self_attn.q_proj.bias'), g(p + 'self_attn.k_proj.bias'), g(p + 'self_attn.v_proj.bias'))
    return {'ln1g': get(p + 'input_layernorm.weight'), 'ln1b': None, 'Wq': get(p + 'self_attn.q_proj.weight').T.copy(), 'Wkv': np.concatenate([get(p + 'self_attn.k_proj.weight').T, get(p + 'self_attn.v_proj.weight').T], 1), 'bq': bq, 'bkv': None if bk is None else np.concatenate([bk, bv]), 'apW': get(p + 'self_attn.o_proj.weight').T.copy(), 'apb': g(p + 'self_attn.o_proj.bias'), 'ln2g': get(p + 'post_attention_layernorm.weight'), 'ln2b': None, 'fcW': np.concatenate([get(p + 'mlp.gate_proj.weight').T, get(p + 'mlp.up_proj.weight').T], 1), 'fcb': None, 'pjW': get(p + 'mlp.down_proj.weight').T.copy(), 'pjb': None}

class _Getter:

    def __init__(self, store):
        self.store = store

    def __call__(self, name):
        return self.store.get(name)

    def has(self, name):
        return name in self.store.files

class _BlockFloats:
    """`floats()["blocks"]` of a streamed program: block L's float structures on first use, one block cached."""

    def __init__(self, P):
        self.P = P

    def __getitem__(self, L):
        return self.P.block(L)[1]

    def __len__(self):
        return self.P.L

class _Floats:

    def __init__(self, P):
        self.P, self._lnf = (P, None)
        self.blocks = _BlockFloats(P)

    def __getitem__(self, key):
        if key == 'blocks':
            return self.blocks
        if key == 'lnf':
            if self._lnf is None:
                self._lnf = CP.Program._fread(self.P.lnfg, self.P.lnfb, self.P.U.T, None)
            return self._lnf
        raise KeyError(key)

class _Blocks:
    """`P.blocks` of a streamed program: block L's normalised arrays (the one-block program's)."""

    def __init__(self, P):
        self.P = P

    def __getitem__(self, L):
        if isinstance(L, slice):
            return [self.P.block(i)[0] for i in range(*L.indices(self.P.L))]
        return self.P.block(L)[0]

    def __len__(self):
        return self.P.L

    def __iter__(self):
        return (self[i] for i in range(self.P.L))

class StreamedArchProgram(AR.ArchProgram):
    """The Llama program (FM.41-52; `ArchProgram.from_llama`'s declaration, the reference recon's float64 rotary
    table) read from a model directory one block at a time. Refused: a non-SiLU activation, scaled RoPE, an MLP bias,
    a sliding window shorter than the declared table, a stored dtype without an exact float64 widening."""

    def __init__(self, root, n_max: int=64, name: str | None=None, cache: int=1):
        from ..backends.llama import _cfg_from, _cos_sin
        root = Path(root)
        c = json.loads((root / 'config.json').read_text())
        if c.get('hidden_act', 'silu') != 'silu':
            raise Refusal('outside-fm-10.1-domain', f"hidden_act {c.get('hidden_act')!r} (FM.51 is SwiGLU)")
        rs = c.get('rope_scaling')
        if rs and rs.get('rope_type', rs.get('type')) not in (None, 'default'):
            raise Refusal('outside-fm-10.1-domain', f'rope_scaling {rs!r}')
        if c.get('mlp_bias', False):
            raise Refusal('outside-fm-10.1-domain', 'mlp_bias (FM.49-51 are bias-free)')
        sw = c.get('sliding_window')
        if sw is not None and sw < n_max:
            raise Refusal('outside-fm-10.1-domain', f'sliding_window {sw} below the declared table {n_max}')
        cfg = _cfg_from(c)
        self.cfg, self.root, self.store = (cfg, root, SafetensorsStore(root))
        self.get = _Getter(self.store)
        D, NH, NKV, DH = (cfg['H'], cfg['NH'], cfg['NKV'], cfg['HD'])
        if NKV <= 0 or NH % NKV:
            raise Refusal('outside-declared-domain', f'GQA needs n_head % n_kv == 0 ({NH}, {NKV})')
        self.arch, self.name, self.norm, self.act, self.parallel = ('llama', name or root.name, 'rms', 'swiglu', False)
        self.NH, self.NKV, self.DH, self.rot = (NH, NKV, DH, DH)
        self.rep = NH // NKV
        self.nq, self.nkv = (NH * DH, NKV * DH)
        self.L, self.D, self.V = (cfg['L'], D, int(c['vocab_size']))
        self.F = int(c['intermediate_size'])
        self.lnfg = self.get('model.norm.weight')
        self.lnfb = np.zeros(D)
        self.eps_f = float(cfg['eps'])
        from fractions import Fraction
        self.eps = Fraction(self.eps_f)
        cos, sin = _cos_sin(n_max, DH, cfg['theta'])
        self.rope_cos, self.rope_sin = (cos.reshape(-1, DH), sin.reshape(-1, DH))
        self.table_source = "the reference recon's float64 table (backends.llama._cos_sin)"
        self.causal, self.score_bias, self.readout_bias, self.cheb_cof = (True, None, None, None)
        self.gelu_form, self.model, self.wte = ('arch', None, None)
        self.plan_q, self.plan_k = (AR._rope_plan(NH, DH, DH), AR._rope_plan(NKV, DH, DH))
        self.tie = bool(cfg['tie'])
        self._U, self._cache, self.ncache = (None, {}, max(1, int(cache)))
        self.loads = []
        self.blocks = _Blocks(self)
        self._f = _Floats(self)

    @property
    def U(self):
        if self._U is None:
            self._U = self.get('model.embed_tokens.weight' if self.tie else 'lm_head.weight')
        return self._U

    def release_readout(self):
        self._U = None
        self._f._lnf = None

    def floats(self):
        return self._f

    def block(self, L: int):
        """(arrays, float structures) of block L: built by a one-block `ArchProgram` (the kernel's normalisation and
        `floats()`), so the streamed block is the resident block array for array; one block cached."""
        if not 0 <= L < self.L:
            raise IndexError(L)
        if L not in self._cache:
            while len(self._cache) >= self.ncache:
                self._cache.pop(next(iter(self._cache)))
            t0 = time.time()
            P1 = AR.ArchProgram('llama', [llama_block_arrays(self.get, L)], (self.lnfg, None), np.zeros((1, self.D)), self.NH, self.NKV, self.DH, self.eps_f, 'rms', 'swiglu', False, self.rope_cos, self.rope_sin, self.DH)
            self._cache[L] = (P1.blocks[0], P1.floats()['blocks'][0])
            self.loads.append((L, round(time.time() - t0, 2)))
        return self._cache[L]

    def embed(self, ids):
        """FM.41: the exact gather E_tok[i] of the declared ids (point forms), the rows read from the store."""
        E = self.store.rows('model.embed_tokens.weight', list(ids))
        return [AF.Form(E[t].copy(), np.zeros((0, self.D)), np.zeros(self.D), np.zeros(self.D)) for t in range(len(E))]

    def embed_rows(self, ids):
        return self.store.rows('model.embed_tokens.weight', list(ids))

class BlockMeter:
    """A sampler thread reading this process's resident set and private (commit) bytes every `interval` s; per
    block, the wall time and the peaks since the block began. A measurement, not a bound."""

    def __init__(self, interval: float=0.2):
        psutil = _wb_import_optional('psutil', extra='all')
        self._p = psutil.Process()
        self.interval = interval
        self.rows, self._t0, self._L = ([], None, None)
        self._peak_rss = self._peak_priv = 0
        self._all_rss = self._all_priv = 0
        self._stop = False
        threading.Thread(target=self._run, daemon=True).start()

    def _sample(self):
        m = self._p.memory_info()
        priv = getattr(m, 'private', m.vms)
        self._peak_rss, self._peak_priv = (max(self._peak_rss, m.rss), max(self._peak_priv, priv))
        self._all_rss, self._all_priv = (max(self._all_rss, m.rss), max(self._all_priv, priv))

    def _run(self):
        while not self._stop:
            try:
                self._sample()
            except Exception:
                pass
            time.sleep(self.interval)

    def begin(self, L):
        self._sample()
        self._L, self._t0 = (L, time.time())
        self._peak_rss = self._peak_priv = 0
        self._sample()

    def end(self, L, **extra):
        self._sample()
        row = {'block': L, 'seconds': round(time.time() - self._t0, 1), 'peak_rss_GB': round(self._peak_rss / 2 ** 30, 2), 'peak_private_GB': round(self._peak_priv / 2 ** 30, 2), **extra}
        self.rows.append(row)
        return row

    def peaks(self):
        self._sample()
        return {'peak_rss_GB': round(self._all_rss / 2 ** 30, 2), 'peak_private_GB': round(self._all_priv / 2 ** 30, 2)}

    def close(self):
        self._stop = True

class MeasurementStop(Exception):
    """A declared stop of a depth measurement at a block end (the caller's rule), not a refusal of the enclosure:
    the run is abandoned there, with every row up to it recorded."""

    def __init__(self, block, reason):
        super().__init__(f'block {block}: {reason}')
        self.block, self.reason = (block, reason)

def _colsum_rows(G, idx, step: int=2048):
    """An upper bound of sum over the rows idx of |G| (rows past G's own count are zero), in row batches."""
    idx = idx[idx < G.shape[0]]
    if idx.size == 0:
        return np.zeros(G.shape[1])
    acc = np.zeros(G.shape[1])
    for s in range(0, idx.size, step):
        acc = _up(acc + AF._colsum(G[idx[s:s + step]]))
    return acc

class _ZonoStream(AR._ZonoArch):
    """`archs._ZonoArch` (affine forms, one input, the recon64 native class) with promote="capped" (at most K symbols:
    the module docstring), the MLP in `mlp_chunks` hidden-unit chunks, a per-block meter and stop, and the depth
    diagnostics on declared decision rows (`decision`: {"rows": {L: a_L [p, N]}, "margins": [p]}). Every other policy
    is the base's, unchanged."""

    def __init__(self, P, native, led, n_seq: int, K: int=4096, promote: str='capped', trace=None, second_order: bool=False, promote_top: int=0, ops_from=None, mid_top: int=0, mlp_chunks: int=1, decision=None, meter=None, stop=None, jac=None, crit=None, weight: str='auto'):
        self.capped = promote == 'capped'
        super().__init__(P, native, led, n_seq, K, 'none' if self.capped else promote, trace, None, jac, crit, weight, second_order, promote_top, ops_from)
        self.mid_top, self.chunks = (int(mid_top), max(1, int(mlp_chunks)))
        self.decision, self.meter, self.stop = (decision, meter, stop)
        self.diag = []

    def block(self, L):
        self._rows = {}
        if self.meter is not None:
            self.meter.begin(L)
        return super().block(L)

    def mid(self, xa, q):
        if not self.capped:
            return super().mid(xa, q)
        if self.mid_top <= 0:
            return xa
        R = self.f['blocks'][self.Lc]['fc']
        key = ('mid', id(R))
        if key not in self._rows:
            self._rows[key] = R.gabs * R.absW.sum(axis=1)
        w = xa.e * self._rows[key]
        m = min(self.mid_top, int(np.count_nonzero(w)))
        return self._promote(xa, np.argpartition(-w, m - 1)[:m], 'attn-residual') if m else xa

    def end_block(self, L, X):
        before = self._read_diag(L, X)
        X = self._capped_end(L, X) if self.capped else super().end_block(L, X)
        after = self._read_diag(L, X)
        row = {'block': L, 'symbols': self.k, **{f'{k}_before': v for k, v in before.items()}, **{f'{k}_after': v for k, v in after.items()}}
        if self.capped and self.trace is not None:
            self.trace.blocks.append({'block': L, 'residual_width': after['width'], 'error_term_max': after['emax'], 'symbols': self.k, 'seconds': round(time.time() - self._t0, 1)})
        if self.meter is not None:
            row.update({k: v for k, v in self.meter.end(L).items() if k != 'block'})
        self.diag.append(row)
        if self.stop is not None:
            why = self.stop(L, row)
            if why:
                raise MeasurementStop(L, why)
        return X

    def finish_block(self, L, x):
        """The last block (read position only): its meter row and the read position's width."""
        row = {'block': L, 'symbols': self.k, 'width_after': float(np.max(2 * x.rad())), 'emax_after': float(np.max(x.e))}
        if self.meter is not None:
            row.update({k: v for k, v in self.meter.end(L).items() if k != 'block'})
        self.diag.append(row)

    def _read_diag(self, L, X):
        """The residual hull's largest width and error term, and, with declared decision rows at L, rho_L,u =
        sum_g |a_L,u . G_g| + |a_L,u| . e (float; a yardstick)."""
        out = {'width': max((float(np.max(2 * f.rad())) for f in X)), 'emax': max((float(np.max(f.e)) for f in X))}
        rows = None if self.decision is None else self.decision['rows'].get(L)
        if rows is not None:
            p = rows.shape[0]
            acc = np.zeros((p, self.k))
            ebar = np.zeros(p)
            off = 0
            for f in X:
                a = rows[:, off:off + f.n]
                if f.k:
                    acc[:, :f.k] += a @ f.G.T
                ebar += np.abs(a) @ f.e
                off += f.n
            rho = np.abs(acc).sum(axis=1) + ebar
            out['rho'] = [float(r) for r in rho]
        return out

    def _capped_end(self, L, X):
        """THE CAPPED BLOCK END: the K heaviest of the symbols (sum_t |G_g,t| . w_t) and the error coordinates
        (e_t,i w_t,i) are kept or promoted; every other symbol is merged into the error term of every form it touches
        (e += |G_g|, `affine.reduce_forms`' merge), then the chosen coordinates promoted (`_promote`). Sound for any
        choice; consumes X position by position."""
        k, n = (self.k, len(X))
        W = self._weights(L, X)
        imp = np.zeros(k)
        for t, f in enumerate(X):
            if f.k:
                imp[:f.k] += np.abs(f.G) @ W[t]
        ce = np.concatenate([f.e * W[t] for t, f in enumerate(X)])
        allw = np.concatenate([imp, ce])
        nz = np.flatnonzero(allw > 0)
        if nz.size <= self.K:
            sel = nz
        else:
            sel = nz[np.argpartition(-allw[nz], self.K - 1)[:self.K]]
        keep = np.sort(sel[sel < k])
        prom = np.sort(sel[sel >= k] - k)
        drop = np.setdiff1d(np.arange(k), keep)
        for t in range(n):
            f = X[t]
            Gk = AF._rows(f.G, keep) if keep.size else np.zeros((0, f.n))
            e = f.e
            if drop.size and 'merge-mass' not in _DROP:
                e = _up(f.e + _colsum_rows(f.G, drop))
            X[t] = AF.Form(f.c, Gk, e)
            del f
        self.tags = self.tags[keep]
        self.k = int(keep.size)
        off = 0
        for t in range(n):
            D = X[t].n
            idx = prom[(prom >= off) & (prom < off + D)] - off
            if idx.size:
                X[t] = self._promote(X[t], idx, 'block-end')
            off += D
        return X

    def mlp(self, xa, blk):
        """FM.50-51 on the attention residual: the kernel's `affine(act(ln_read(xa, fc)), proj)`; with mlp_chunks > 1
        (F_R, no "ops" in this block) the gate | up read, the SiLU and the product chunk by chunk into one activation
        form, then the kernel's down write."""
        R, Rp = (blk['fc'], blk['proj'])
        if self.chunks <= 1 or self._ops() or self.nc is not None or (self.P.act != 'swiglu'):
            return self.affine(self.act(self.ln_read(xa, R)), Rp)
        h, Z, rhi = self._ln(xa)
        hs = AF.scale_vec(self._pr(h), R.g)
        del h
        F = R.W.shape[1] // 2
        cuts = np.linspace(0, F, self.chunks + 1).astype(np.int64)
        pieces = list(zip(cuts[:-1], cuts[1:]))
        if 'chunk-tail' in _DROP:
            pieces = pieces[:-1]
        c, e, cs = (np.zeros(F), np.zeros(F), np.zeros(F))
        G = np.zeros((hs.k, F))
        for j0, j1 in pieces:
            cols = np.r_[j0:j1, F + j0:F + j1]
            y = AF.add_const(AF.lin(hs, R.W[:, cols], R.absW[:, cols]), R.Klo[cols], R.Khi[cols])
            a = self._swiglu(self._see('c_fc read', y))
            del y
            if a.k > G.shape[0]:
                raise RuntimeError('mlp: a chunk registered symbols')
            c[j0:j1], e[j0:j1], cs[j0:j1] = (a.c, a.e, a.colsum())
            G[:a.k, j0:j1] = a.G
            del a
        del hs
        return self.affine(AF.Form(c, G, e, cs), Rp)

def forward_stream(be, P, X0, read_pos: int):
    """`archs.forward_arch` for the serial program, block by block: every position's K | V read, then per query its
    own read, the heads, the attention write, the attention residual (`mid`) and the MLP (`be.mlp`), then the block end;
    the last block at read_pos only. Each block's arrays are read when `be.block(L)` asks for them."""
    if P.parallel:
        raise Refusal('outside-declared-domain', 'the streamed composition is the serial program (FM.39)')
    X = [be.embed(x) for x in X0]
    n = len(X)
    for L in range(P.L):
        blk = be.block(L)
        last = L == P.L - 1
        qkv = be.kv_read(X, blk['kv'])
        rows = [read_pos] if last else list(range(n))
        out = {}
        for q in rows:
            qkv[q] = be.q_read(X[q], q, blk['q'])
            z = be.concat([be.blend(be.pattern(qkv, q, hd), qkv, q, hd) for hd in range(P.NH)])
            qkv[q] = None
            a = be.affine(z, blk['attn'])
            del z
            xa = be.mid(be.add(X[q], a), q)
            del a
            out[q] = be.add(xa, be.mlp(xa, blk))
            del xa
            X[q] = None
        be.release(qkv)
        del qkv
        if last:
            be.finish_block(L, out[read_pos])
            return out[read_pos]
        X = [out.pop(q) for q in range(n)]
        X = be.end_block(L, X)
    return X[read_pos]

def enclose_stream_affine(P, X0, read_pos: int, native=None, top=None, K: int=4096, promote: str='capped', trace=None, ledger=None, second_order: bool=False, promote_top: int=0, ops_from=None, mid_top: int=0, mlp_chunks: int=1, decision=None, meter=None, stop=None, also_tops=(), sink=None, crit=None):
    """The affine-form backend on one input through the streamed composition: returns `archs.enclose_arch_affine`'s
    dict plus `diag` (the per-block rows). A declared stop returns {"stopped": {block, reason}, "diag", ...}; a Refusal
    propagates (one input: the refusal is its result), with the rows so far in `sink["diag"]` when a sink is given.
    `crit` ({L: A_L}): the kernel's projected merge at the block ends (non-capped policies; `archs._ZonoArch.end_block`)."""
    led = ledger if ledger is not None else CP.Ledger()
    be = _ZonoStream(P, native, led, len(X0), K, promote, trace, second_order, promote_top, ops_from, mid_top, mlp_chunks, decision, meter, stop, crit=crit)
    if sink is not None:
        sink['diag'] = be.diag
    try:
        with np.errstate(invalid='ignore', over='ignore'):
            x = forward_stream(be, P, X0, read_pos)
            if top is None:
                top = int(np.argmax(P.U @ AR._norm_np(P, x.c, P.lnfg, P.lnfb)))
            also = {int(v): be.logits_read(x, int(v)) for v in also_tops}
            mlo, mhi = be.logits_read(x, int(top))
    except MeasurementStop as s:
        return {'stopped': {'block': s.block, 'reason': s.reason}, 'diag': be.diag, 'symbols': be.k, 'ledger': led}
    return {'top': int(top), 'margin_lo': mlo, 'margin_hi': mhi, 'ledger': led, 'symbols': be.k, 'margin_center': be.margin_center, 'margin_radius': be.margin_radius, 'also': also, 'diag': be.diag}

def _torch_block(b):
    torch = _wb_import_optional('torch', extra='torch')
    return {k: torch.as_tensor(np.asarray(v, np.float64)) for k, v in b.items()}

def _norm_t(P, x, g, b):
    """`archs.mirror_norm` ("vjp-norm-scale": the RMS scale held constant, the gate's adversary)."""
    return AR.mirror_norm(P, x, g, b, 'vjp-norm-scale' in _DROP)

def block_mirror(P, w, n: int):
    """One block of the declared program as a torch float64 function X [n, D] -> X' [n, D] (`archs.mirror_block`,
    `w` the block's arrays as tensors) and the norm it uses."""
    norm = lambda x, g, b: _norm_t(P, x, g, b)
    return (AR.mirror_block(P, w, n, norm), norm)

def stream_point(P, X_in):
    """The declared program's streams at a point, block by block: [X_(-1) = X_in, X_0, ..., X_(L-1)] (each [n, D],
    float64), and the logits at every position, mirror(X_(L-1)) U^T (`archs.arch_logits`' quantity)."""
    torch = _wb_import_optional('torch', extra='torch')
    n = np.asarray(X_in).shape[0]
    S = [np.asarray(X_in, np.float64).copy()]
    with torch.no_grad():
        X = torch.as_tensor(S[0])
        for L in range(P.L):
            fn, norm = block_mirror(P, _torch_block(P.blocks[L]), n)
            X = fn(X)
            S.append(X.numpy().copy())
        Y = norm(X, torch.as_tensor(P.lnfg), torch.as_tensor(P.lnfb)).numpy()
    return (S, Y @ P.U.T)

def stream_sensitivities(P, X_in, read_pos: int, top=None, p: int=16, S=None):
    """THE STREAMED REVERSE SWEEP: at the point X_in, the margins m_u = logit_top - logit_u at read_pos (the mirror's),
    the p rivals closest, and for every stream X_L (L = -1 the input, ..., L-1 the last block's output) the margin
    gradients a_L,u = d m_u / d X_L [p, n, D] by vector-Jacobian products through `block_mirror`, one block resident;
    r1_L = min_u m_u / ||a_L,u||_1 (the declared rivals' first-order L-inf radius). Returns a dict with `rows` {L: a_L
    as [p, n D]}, `l1` [L + 1, p], `r1` [L + 1] (index L + 1 for stream L), `margins`, `rivals`, `top`, `logits`."""
    torch = _wb_import_optional('torch', extra='torch')
    n, D = np.asarray(X_in).shape
    if S is None:
        S, lg_all = stream_point(P, X_in)
    else:
        lg_all = None
    U = P.U
    with torch.enable_grad():
        xf = torch.as_tensor(S[-1][read_pos].copy(), dtype=torch.float64).requires_grad_(True)
        y = _norm_t(P, xf, torch.as_tensor(P.lnfg), torch.as_tensor(P.lnfb))
        yv = y.detach().numpy()
        lg = U @ yv
        if top is None:
            top = int(np.argmax(lg))
        m = lg[top] - lg
        m[top] = np.inf
        riv = np.argsort(m, kind='stable')[:p]
        Wd = U[top][None, :] - U[riv]
        cot = np.zeros((len(riv), n, D))
        for i in range(len(riv)):
            g, = torch.autograd.grad(y, xf, grad_outputs=torch.as_tensor(Wd[i]), retain_graph=i + 1 < len(riv))
            cot[i, read_pos] = g.numpy()
    rows, l1 = ({}, np.zeros((P.L + 1, len(riv))))
    l1[P.L] = np.abs(cot).reshape(len(riv), -1).sum(axis=1)
    rows[P.L - 1] = cot.reshape(len(riv), -1).copy()
    for L in range(P.L - 1, -1, -1):
        fn, _ = block_mirror(P, _torch_block(P.blocks[L]), n)
        with torch.enable_grad():
            Xi = torch.as_tensor(S[L].copy()).requires_grad_(True)
            Xo = fn(Xi)
            new = np.zeros_like(cot)
            for i in range(len(riv)):
                g, = torch.autograd.grad(Xo, Xi, grad_outputs=torch.as_tensor(cot[i]), retain_graph=i + 1 < len(riv))
                new[i] = g.numpy()
        cot = new
        l1[L] = np.abs(cot).reshape(len(riv), -1).sum(axis=1)
        rows[L - 1] = cot.reshape(len(riv), -1).copy()
    mr = m[riv]
    r1 = (mr[None, :] / l1).min(axis=1)
    return {'rows': rows, 'l1': l1, 'r1': r1, 'margins': mr, 'rivals': riv, 'top': int(top), 'logits': lg, 'logits_all': lg_all}

def excess_table(diag, r1, margins, rival: int=0):
    """Per block end L (the stream leaving block L): the hull width W_L and its growth W_L / W_(L-1); the network's
    first-order growth s_L = r1_L / r1_(L-1) (`r1` indexed as `stream_sensitivities` returns it: stream L at L + 1);
    the hull's excess W-growth / s; rho_L of the declared rival (index `rival` of the sweep's rivals) before and
    after the reduction, its per-block growth rho_L / rho_(L-1) (the decision-direction excess: a first-order-exact
    enclosure has 1 plus fresh rounding), split into the in-block growth rho_L,before / rho_(L-1),after and the
    reduction's loss rho_L,after / rho_L,before; the fraction rho / m of the rival's margin used to first order, and
    the box-equivalent fraction W_L / (2 r1_L)."""
    out, prev = ([], None)
    m = float(margins[rival])
    for row in diag:
        if 'rho_after' not in row:
            continue
        L = row['block']
        W, rb, ra = (row['width_after'], row['rho_before'][rival], row['rho_after'][rival])
        r = {'block': L, 'width': W, 'rho_before': rb, 'rho_after': ra, 'rho_over_margin': ra / m, 'r1': float(r1[L + 1]), 'box_fraction': W / (2 * float(r1[L + 1])), 'symbols': row['symbols'], 'first_order_lower': float(min((mu - ru for mu, ru in zip(margins, row['rho_after'])))), **{k: row[k] for k in ('seconds', 'peak_rss_GB', 'peak_private_GB') if k in row}}
        if prev is not None:
            s = float(r1[L + 1] / r1[L])
            r.update({'hull_growth': W / prev['width'], 'network_growth': s, 'hull_excess': W / prev['width'] / s, 'rho_growth': ra / prev['rho_after'], 'rho_in_block': rb / prev['rho_after'], 'rho_merge_loss': ra / rb if rb > 0 else None})
        out.append(r)
        prev = r
    return out

def decision_basis_from_rows(rows: dict, rtol: float=1e-09) -> dict:
    """{L: A_L}: an orthonormal basis of the sweep's margin gradients at the stream leaving block L (rows in order of
    closeness, a QR, a direction dropped where its new part is below rtol of the largest) -- `archs.
    arch_decision_inputs`' `crit` from streamed rows, the projected merge's read directions (a tightness input)."""
    out = {}
    for L, a in rows.items():
        if L < 0:
            continue
        Q, Rm = np.linalg.qr(np.asarray(a, np.float64).T)
        d = np.abs(np.diag(Rm))
        out[L] = np.ascontiguousarray(Q[:, d > rtol * d.max()].T) if d.size and d.max() > 0 else np.zeros((0, a.shape[1]))
    return out

def cost_model(D: int, F: int, NH: int, NKV: int, DH: int, V: int, T: int, k: int, chunks: int=1, gflops: float=850.0) -> dict:
    """Per block of the affine enclosure at k symbols, T positions: the dgemm flops of the symbol products (2 k T
    P_blk, P_blk the block's weights), their time at `gflops`, and the bytes of the forms: one stream copy k T D, the
    K | V stacks 2 k T N_KV d_h, one position's MLP read k 2F (divided by the chunk count) and the activation form k F,
    the block's float64 weights and |W| copies, the readout's at the end. The memory passes (elementwise bounds) are
    not modelled: the run measures the total."""
    P_blk = D * NH * DH + 2 * D * NKV * DH + NH * DH * D + 3 * D * F
    gb = lambda x: round(x * 8 / 2 ** 30, 2)
    fl = 2.0 * k * T * P_blk
    return {'block_params': P_blk, 'flops_per_block': fl, 'dgemm_seconds_per_block': round(fl / (gflops * 1000000000.0), 1), 'stream_copy_GB': gb(k * T * D), 'kv_stacks_GB': gb(2 * k * T * NKV * DH), 'mlp_read_GB': gb(k * 2 * F / chunks), 'activation_form_GB': gb(k * F), 'block_weights_with_abs_GB': gb(2 * P_blk), 'readout_with_abs_GB': gb(3 * V * D), 'floor_symbols_N': T * D, 'stream_copy_at_floor_GB': gb(T * D * T * D)}
