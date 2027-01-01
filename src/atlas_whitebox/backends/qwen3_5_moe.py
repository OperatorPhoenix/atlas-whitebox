"""The Qwen3.5-MoE backend (`qwen3_5_moe`, e.g. Qwen/Qwen3.6-35B-A3B): the exact from-weights read of a routed model's
blocks, and the removal of a routed expert, by name, as a from-weights re-forward.

WHERE IT CAME FROM. Lifted (lane MOE, A9, 2026-11-12) from lane MOE1's `moe_read.py`
(`tools/relic_bridge/a_line_consolidation/release/MOE1/moe_read.py`, as committed at `ba0935f112`, A7, 2026-11-10).
Everything from `sigmoid` to `final_logits` is that module's code, VERBATIM; the only changes are this docstring, the
import of the dense backend's primitives made package-relative (the source put a host path on `sys.path` and asserted
it), in `read_block` the `removal=` argument (with it omitted the block is read exactly as the source reads it), and
(A10) the DeltaNet's l2norm literal 1e-6 given the name `L2NORM_EPS` (the same value: every number is bit for bit the same).
The `release/` copy stays as the record of the runs that imported it; new code imports this owner. Every number is
recomputed in float64 from the checkpoint's own tensors (bf16 -> float64 is exact), read by name from the safetensors
shards; no model object, no hook, no forward of anyone else's. Owners called, from `backends.llama`: `rms_forward`
(every RMSNorm), `silu` (every gated unit), `_cos_sin` and `_rope` (the gated attention's partial rotary),
`softmax_causal` (its pattern). Imports: numpy, safetensors, and torch (the `Store` opens shards with the "pt"
framework and upcasts with torch: numpy has no bfloat16); the model library is NOT imported, so the read runs on an
interpreter whose transformers predates this architecture.

WHAT IT IS AND IS NOT, BY THE INSTRUMENT'S RULES (lane MASTER2, A10, 2026-11-12, the senior's read). It IS a native read
(`docs/ATLAS_TOOLS.md`): every quantity recomputed from the weights and the token ids, no live forward, no hook. It is
NOT A CONTRACT BACKEND (`ATLAS_TOOLS_MANIFEST.md` section 2): it has no `recon`, `final_norm`, `unembed`,
`neuron_decompose` or `load`, it returns no `writes` dict, it does not subclass `Backend`, and no backend-parametric
reader (the fan, the edit calculus, the removal gate) runs on it; `--qwen3-5-moe-check` is its own gate, not the
contract's three invariants. Of those three it has the first on a planted checkpoint only (cells C4 and C11, the tie to
the library's forward), an analogue of the second at the BLOCK grain (C3: x2 = x0 + heads + experts + shared, and the
write by unit), and not the third. One constant is named where the source had a literal: `L2NORM_EPS`, the Gated
DeltaNet kernel's 1e-6 (same value, same bits; the gate ties it to the library where it shows).

The block, as the checkpoint's own implementation defines it (transformers 5.22.2, `modeling_qwen3_5_moe.py`):
    x0 = embed[ids]  (block 0) or the previous block's x2
    a  = TokenMixer(RMSNorm_zc(x0))            `linear_attention`: a Gated DeltaNet; `full_attention`: gated attention
    x1 = x0 + a
    h  = RMSNorm_zc(x1)                         zero-centred RMSNorm: gamma = 1 + weight
    l  = h @ W_r^T                              router logits [n, 256], no bias
    S  = top-8 of l                             (the module takes top-8 of softmax(l); softmax is monotone)
    w  = softmax(l restricted to S)             == p_S / sum p_S, the module's renormalisation
    m  = sum_{e in S} w_e E_e(h) + sigmoid(g_s . h) E_s(h)
    E(h) = down @ (silu(gate @ h) * up @ h)     512 gated units an expert; the shared expert 512 units
    x2 = x1 + m
and the read-out the truncated (one-block) model applies: logits = RMSNorm_zc(x2; final norm) @ lm_head^T.

THE REMOVAL OF A ROUTED EXPERT, BY NAME (`reforward(store, ids, remove=...)`). A key is ("expert", block, e, kind) and
`kind` is REQUIRED: a 3-tuple is refused, there is NO default kind. At the named block, with S the router's chosen set,
w = softmax(l on S), E_j(h) expert j's output and W the experts withdrawn there:
    "zero_write"            m = sum_{j in S\\W} w_j E_j(h) + shared        the selection and the others' weights held
                                                                          (they no longer sum to 1)
    "withdraw_renormalize"  m = sum_{j in S\\W} w'_j E_j(h) + shared,     w' = softmax(l on S\\W) = w_j / sum_{S\\W} w
                                                                          (refused at a token where S\\W is empty)
    "withdraw_next_enters"  S'' = top-k of l over the experts not in W;   m = sum_{j in S''} softmax(l on S'')_j E_j(h)
                                                                          + shared (refused if fewer than k remain)
Three different questions (the wiki's decision row): the additive write, the ratio among the rest, the jump to the
neighbouring routing cell. THEY ARE THE RELEASE'S THREE DECLARED SUBSTITUTIONS UNDER NEW NAMES
(`release/DESIGN/EXPERT_TEST.md`, "The substitutions"; counted by `release/EXPERT2/expert2_step1c.py`):
    "zero_write"            is its REMOVE                     (p' = 0, the other weights held)
    "withdraw_renormalize"  is its WITHDRAW AND RENORMALIZE   (the rest share the weight, w_k / (1 - w_s))
    "withdraw_next_enters"  is its WITHDRAW WITH THE ENTRANT  (the best unchosen enters, the weights a softmax of the
                                                              new set's scores)
Only "zero_write" is the backend contract's `remove` (a component's write set to zero, the W = 0 case of the write
grain) and the removal `docs/ATLAS_TOOLS.md` names; the two withdrawals change the PROGRAM of the router at that block
(other experts' weights, or the set), so each is a different deterministic changed-program re-forward and a number from
one is never read as a number from another: the kind is part of the key, of the block's record and of every table.
The shared expert is never removed by these. Every later block is recomputed from the changed residual: its mixer
reads the changed positions and its router chooses again on its own input (RELEASED; the release also declared a HELD
form, the later router kept at its base set and weights, which this module does not offer). It is the from-weights
re-forward the home sanctions as a paired confirm, never a hook, a patch or a resample. One kind per block per call (two kinds at one block are refused); several experts of one kind at one
block, and different kinds at different blocks, compose. Under a removal the block's dict records the EDITED program:
"router" is the selection and weights applied (so the block closure and `unit_decomposition` hold on the edited
forward), "router_intact" the intact router's read, "removal" the (kind, withdrawn) applied.
Where the kinds agree, and where they coincide: at a position where no withdrawn expert is chosen, the block's output
is the intact read's for all three; the final logits agree there only if the block is the last (an earlier block's
change reaches later positions through the next mixers). Where the rest of the chosen set writes nothing (the planted
check: top-2, expert 5's down projection zero), zero_write and withdraw_renormalize both leave a routed write of exactly
0 although the expert is chosen; withdrawing a zero-writing expert by zero_write is the intact read.

NOT BUILT HERE (named; each where it would go): the streaming protocol a whole-model read needs (140 GB in float32: a
`load_stream`-style surface on this module, a block's shards released after it, `Store.close()`); the uniform `writes`
keys of the section 2 contract (heads, experts, the shared expert, units) that would make `reforward` a contract
`recon` (this module, beside `read_block`; until then no agnostic reader runs on it); tie thresholds site by site
(this module's docstring and the gate, from MOE1's REPORT_1/REPORT_3 sub-module ties); the Gated DeltaNet's source
split computed per target at long contexts (`deltanet_source_split` is whole-sequence, O(n^2) memory per head).
Gate: `--qwen3-5-moe-check` (`atlas_tools/_check_qwen3_5_moe.py`).
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import json
import math
import os
import numpy as np
from . import RemoveSchemaError, _index
from . import llama as _llama
rms_forward = _llama.rms_forward
silu = _llama.silu
PREFIX = 'model.language_model.'
L2NORM_EPS = 1e-06

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def softplus(x):
    return np.logaddexp(0.0, x)

def softmax_rows(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)

class Store:
    """Tensors by checkpoint name, read lazily from the shards the index names; returned as float64 numpy."""

    def __init__(self, snapshot):
        self.snap = snapshot
        with open(os.path.join(snapshot, 'model.safetensors.index.json'), encoding='utf-8') as f:
            self.wm = json.load(f)['weight_map']
        with open(os.path.join(snapshot, 'config.json'), encoding='utf-8') as f:
            self.config = json.load(f)
        self.cfg = self.config['text_config']
        self._open = {}
        self.t_io = 0.0
        self.bytes_read = 0

    def _file(self, name):
        safe_open = _wb_from_optional_one('safetensors', 'safe_open', extra='hf')
        fn = self.wm[name]
        if fn not in self._open:
            self._open[fn] = safe_open(os.path.join(self.snap, fn), 'pt')
        return self._open[fn]

    def close(self):
        """Drop every open shard (its file mapping); the next read re-opens what it needs."""
        self._open.clear()

    def _np(self, t, t0):
        import time
        torch = _wb_import_optional('torch', extra='torch')
        self.bytes_read += t.numel() * t.element_size()
        out = t.to(torch.float64).numpy()
        self.t_io += time.perf_counter() - t0
        return out

    def get(self, name):
        import time
        t0 = time.perf_counter()
        return self._np(self._file(name).get_tensor(name), t0)

    def get_slice(self, name, i):
        """Row block i of the first axis (an expert of a fused [E, ...] tensor)."""
        import time
        t0 = time.perf_counter()
        return self._np(self._file(name).get_slice(name)[i:i + 1], t0)[0]

    def rows(self, name, ids):
        """Rows `ids` of a [V, d] matrix (the embedding lookup), each read once."""
        import time
        sl = self._file(name).get_slice(name)
        uniq = sorted(set((int(i) for i in ids)))
        tab = {}
        for i in uniq:
            t0 = time.perf_counter()
            tab[i] = self._np(sl[i:i + 1], t0)[0]
        return np.stack([tab[int(i)] for i in ids])

    def files_for(self, names):
        return sorted({self.wm[n] for n in names})

def rmsnorm_zc(x, w, eps):
    """Qwen3.5's zero-centred RMSNorm: gamma = 1 + weight (the toolbox's rms_forward with that gamma)."""
    return rms_forward(x, 1.0 + w, eps)

def block_params(store, layer):
    p = PREFIX + f'layers.{layer}.'
    g = store.get
    P = {'ln1': g(p + 'input_layernorm.weight'), 'ln2': g(p + 'post_attention_layernorm.weight'), 'Wr': g(p + 'mlp.gate.weight'), 'Gs': g(p + 'mlp.shared_expert.gate_proj.weight'), 'Us': g(p + 'mlp.shared_expert.up_proj.weight'), 'Ds': g(p + 'mlp.shared_expert.down_proj.weight'), 'gs': g(p + 'mlp.shared_expert_gate.weight')}
    if store.cfg['layer_types'][layer] == 'linear_attention':
        q = p + 'linear_attn.'
        for k in ('in_proj_qkv', 'in_proj_z', 'in_proj_b', 'in_proj_a', 'out_proj'):
            P[k] = g(q + k + '.weight')
        P['conv'] = g(q + 'conv1d.weight')[:, 0, :]
        P['A_log'], P['dt_bias'], P['gnorm'] = (g(q + 'A_log'), g(q + 'dt_bias'), g(q + 'norm.weight'))
    else:
        q = p + 'self_attn.'
        for k in ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'q_norm', 'k_norm'):
            P[k] = g(q + k + '.weight')
    return P

def gated_attention(hn, P, cfg):
    """The gated full-attention token mixer, float64: q_proj gives each head [query | gate]; zero-centred RMSNorm on q
    and k over the head dim; rotary on the first partial_rotary_factor * head_dim dims (the toolbox's HF table and
    rotate_half; the text-only position streams are equal, so the interleaved mrope recomposition is the identity); GQA;
    causal softmax; the head output times sigmoid(gate) elementwise; o_proj. Returns (write, per-head writes, patterns)."""
    n = hn.shape[0]
    NH, NKV, HD = (cfg['num_attention_heads'], cfg['num_key_value_heads'], cfg['head_dim'])
    eps = cfg['rms_norm_eps']
    rp = cfg['rope_parameters']
    rot = int(HD * rp.get('partial_rotary_factor', cfg.get('partial_rotary_factor', 1.0)))
    qg = (hn @ P['q_proj'].T).reshape(n, NH, 2 * HD)
    q, gate = (qg[..., :HD], qg[..., HD:].reshape(n, NH * HD))
    q = rmsnorm_zc(q, P['q_norm'], eps)
    k = rmsnorm_zc((hn @ P['k_proj'].T).reshape(n, NKV, HD), P['k_norm'], eps)
    v = (hn @ P['v_proj'].T).reshape(n, NKV, HD)
    cos, sin = _llama._cos_sin(n, rot, float(rp['rope_theta']))
    q = np.concatenate([_llama._rope(q[..., :rot], cos, sin), q[..., rot:]], -1)
    k = np.concatenate([_llama._rope(k[..., :rot], cos, sin), k[..., rot:]], -1)
    rep = NH // NKV
    k = np.repeat(k, rep, axis=1)
    v = np.repeat(v, rep, axis=1)
    scale = HD ** (-0.5)
    z = np.zeros((n, NH * HD))
    pats = np.zeros((NH, n, n))
    for hh in range(NH):
        pats[hh] = _llama.softmax_causal(q[:, hh] @ k[:, hh].T * scale)
        z[:, hh * HD:(hh + 1) * HD] = pats[hh] @ v[:, hh]
    z = z * sigmoid(gate)
    Wo = P['o_proj']
    head_w = np.stack([z[:, hh * HD:(hh + 1) * HD] @ Wo[:, hh * HD:(hh + 1) * HD].T for hh in range(NH)], 1)
    return (z @ Wo.T, head_w, {'pats': pats})

def deltanet_source_split(hn, P, cfg):
    """The Gated DeltaNet's exact source split: with S_t = (I - b_t k_t k_t^T) e^{g_t} S_{t-1} + b_t k_t v_t^T, write
    S_t = sum_{s<=t} w_ts v_s^T, so o_t = sum_s a_ts v_s with a_ts = w_ts . q_t (per value head; w_tt = b_t k_t,
    w_ts = (I - b_t k_t k_t^T) e^{g_t} w_(t-1)s). The gated RMSNorm is a per-(t, head) scalar 1/rms(o_t) times
    gamma * silu(z_t), so the head's write splits over source positions exactly. Returns (A [NV, n, n], o [n, NV, DV],
    the per-source head writes are left to the caller)."""
    n = hn.shape[0]
    NK, NV = (cfg['linear_num_key_heads'], cfg['linear_num_value_heads'])
    DK, DV = (cfg['linear_key_head_dim'], cfg['linear_value_head_dim'])
    qkv = hn @ P['in_proj_qkv'].T
    b = hn @ P['in_proj_b'].T
    a = hn @ P['in_proj_a'].T
    W = P['conv']
    K = W.shape[1]
    pad = np.concatenate([np.zeros((K - 1, qkv.shape[1])), qkv], 0)
    conv = silu(sum((W[:, kk][None, :] * pad[kk:kk + n] for kk in range(K))))
    kd = NK * DK
    rep = NV // NK
    q = np.repeat(conv[:, :kd].reshape(n, NK, DK), rep, axis=1)
    k_ = np.repeat(conv[:, kd:2 * kd].reshape(n, NK, DK), rep, axis=1)
    v = conv[:, 2 * kd:].reshape(n, NV, DV)
    q = q / np.sqrt((q * q).sum(-1, keepdims=True) + L2NORM_EPS) / math.sqrt(DK)
    k_ = k_ / np.sqrt((k_ * k_).sum(-1, keepdims=True) + L2NORM_EPS)
    beta = sigmoid(b)
    gdec = -np.exp(P['A_log']) * softplus(a + P['dt_bias'])
    Wm = np.zeros((NV, n, DK))
    A = np.zeros((NV, n, n))
    for t in range(n):
        if t:
            Wm[:, :t] *= np.exp(gdec[t])[:, None, None]
            proj = np.einsum('hsk,hk->hs', Wm[:, :t], k_[t])
            Wm[:, :t] -= beta[t][:, None, None] * proj[:, :, None] * k_[t][:, None, :]
        Wm[:, t] = beta[t][:, None] * k_[t]
        A[:, t, :t + 1] = np.einsum('hsk,hk->hs', Wm[:, :t + 1], q[t])
    o = np.einsum('hts,shv->thv', A, v)
    return (A, o, v)

def gated_deltanet(hn, P, cfg):
    """The Gated DeltaNet token mixer, recurrent form, float64. hn [n, d] the normed input. Returns (write [n, d],
    per-value-head writes [n, NV, d], internals)."""
    n = hn.shape[0]
    NK, NV = (cfg['linear_num_key_heads'], cfg['linear_num_value_heads'])
    DK, DV = (cfg['linear_key_head_dim'], cfg['linear_value_head_dim'])
    eps = cfg['rms_norm_eps']
    qkv = hn @ P['in_proj_qkv'].T
    z = (hn @ P['in_proj_z'].T).reshape(n, NV, DV)
    b = hn @ P['in_proj_b'].T
    a = hn @ P['in_proj_a'].T
    W = P['conv']
    K = W.shape[1]
    pad = np.concatenate([np.zeros((K - 1, qkv.shape[1])), qkv], 0)
    conv = sum((W[:, k][None, :] * pad[k:k + n] for k in range(K)))
    conv = silu(conv)
    kd = NK * DK
    q = conv[:, :kd].reshape(n, NK, DK)
    k_ = conv[:, kd:2 * kd].reshape(n, NK, DK)
    v = conv[:, 2 * kd:].reshape(n, NV, DV)
    rep = NV // NK
    q = np.repeat(q, rep, axis=1)
    k_ = np.repeat(k_, rep, axis=1)
    q = q / np.sqrt((q * q).sum(-1, keepdims=True) + L2NORM_EPS)
    k_ = k_ / np.sqrt((k_ * k_).sum(-1, keepdims=True) + L2NORM_EPS)
    q = q / math.sqrt(DK)
    beta = sigmoid(b)
    gdec = -np.exp(P['A_log']) * softplus(a + P['dt_bias'])
    S = np.zeros((NV, DK, DV))
    o = np.zeros((n, NV, DV))
    for t in range(n):
        S = S * np.exp(gdec[t])[:, None, None]
        kv = np.einsum('hkv,hk->hv', S, k_[t])
        delta = (v[t] - kv) * beta[t][:, None]
        S = S + k_[t][:, :, None] * delta[:, None, :]
        o[t] = np.einsum('hkv,hk->hv', S, q[t])
    on = rms_forward(o, P['gnorm'], eps) * silu(z)
    Wo = P['out_proj']
    head_w = np.einsum('nhv,dhv->nhd', on, Wo.reshape(Wo.shape[0], NV, DV))
    write = on.reshape(n, NV * DV) @ Wo.T
    return (write, head_w, {'beta': beta, 'g': gdec})

def route(h, Wr, k):
    """The router: logits, the full descending order, the chosen set, the weights among the chosen, and the margins.
    gap = l_(k) - l_(k+1); dist = the exact Euclidean distance in h-space to the routing cell's boundary
    min_{i in S, j not in S} (l_i - l_j) / ||W_i - W_j|| (the cell is a polyhedral cone: an intersection of half-spaces)."""
    logits = h @ Wr.T
    order = np.argsort(-logits, axis=1, kind='stable')
    chosen = order[:, :k]
    ls = np.take_along_axis(logits, order, 1)
    w = softmax_rows(ls[:, :k])
    gap = ls[:, k - 1] - ls[:, k]
    return {'logits': logits, 'order': order, 'chosen': chosen, 'w': w, 'gap': gap}

def facet_distance(h_or_x, logits, chosen, Wr, gamma=None, scale=None):
    """Exact distance to the routing cell's boundary. In h-space (gamma None): min over facet pairs of
    (l_i - l_j)/||W_i - W_j||. In residual space x (gamma = the pre-router norm's 1+w, scale = rms(x)): the cell is the
    cone {x : ((W_i - W_j) * gamma) . x >= 0}, so the distance is min (l_i - l_j) * rms(x) / ||(W_i - W_j) * gamma||."""
    n, E = logits.shape
    k = chosen.shape[1]
    out = np.zeros(n)
    arg = np.zeros((n, 2), dtype=np.int64)
    Wg = Wr if gamma is None else Wr * gamma[None, :]
    for t in range(n):
        S = chosen[t]
        mask = np.ones(E, bool)
        mask[S] = False
        U = np.nonzero(mask)[0]
        dl = logits[t, S][:, None] - logits[t, U][None, :]
        diff = Wg[S][:, None, :] - Wg[U][None, :, :]
        nr = np.sqrt((diff * diff).sum(-1))
        d = dl / nr
        if scale is not None:
            d = d * scale[t]
        i, j = np.unravel_index(np.argmin(d), d.shape)
        out[t] = d[i, j]
        arg[t] = (S[i], U[j])
    return (out, arg)

def experts_forward(h, store, layer, chosen, w, extra=None):
    """Each chosen expert's units and write. Returns act [n, k, F] (the gated units silu(g)*u), pre-weight expert
    outputs y [n, k, d] (E_e(h)), weighted writes [n, k, d]. `extra` [n] optional expert ids to evaluate too (unweighted:
    the would-be write of the first unchosen expert)."""
    n, k = chosen.shape
    F = store.cfg['moe_intermediate_size']
    d = h.shape[1]
    p = PREFIX + f'layers.{layer}.mlp.experts.'
    act = np.zeros((n, k, F))
    y = np.zeros((n, k, d))
    yx = np.zeros((n, d)) if extra is not None else None
    need = set(np.unique(chosen).tolist()) | (set(np.unique(extra).tolist()) if extra is not None else set())
    for e in sorted(need):
        gu = store.get_slice(p + 'gate_up_proj', e)
        dn = store.get_slice(p + 'down_proj', e)
        rows, slots = np.nonzero(chosen == e)
        if len(rows):
            pre = h[rows] @ gu.T
            a_ = silu(pre[:, :F]) * pre[:, F:]
            act[rows, slots] = a_
            y[rows, slots] = a_ @ dn.T
        if extra is not None:
            r2 = np.nonzero(extra == e)[0]
            if len(r2):
                pre = h[r2] @ gu.T
                yx[r2] = silu(pre[:, :F]) * pre[:, F:] @ dn.T
    return (act, y, w[:, :, None] * y, yx)

def expert_units(h, store, layer, sets):
    """Every gated unit of the experts sets[t, s] at token t: gate and up pre-activations, act = silu(gate) * up, the
    expert's unweighted output E(h); and per expert its down matrix [d, F] (kept for the caller's shares) and the norms of
    its down columns (a unit's write is coef * down[:, j], so its norm is |coef| * colnorm[j])."""
    n, m = sets.shape
    F = store.cfg['moe_intermediate_size']
    d = h.shape[1]
    p = PREFIX + f'layers.{layer}.mlp.experts.'
    gate = np.zeros((n, m, F))
    up = np.zeros((n, m, F))
    act = np.zeros((n, m, F))
    y = np.zeros((n, m, d))
    down, colnorm = ({}, {})
    for e in sorted(np.unique(sets).tolist()):
        gu = store.get_slice(p + 'gate_up_proj', e)
        dn = store.get_slice(p + 'down_proj', e)
        rows, slots = np.nonzero(sets == e)
        pre = h[rows] @ gu.T
        g, u = (pre[:, :F], pre[:, F:])
        a_ = silu(g) * u
        gate[rows, slots], up[rows, slots], act[rows, slots] = (g, u, a_)
        y[rows, slots] = a_ @ dn.T
        down[e] = dn
        colnorm[e] = np.sqrt((dn * dn).sum(0))
    return (gate, up, act, y, down, colnorm)

def shared_forward(h, P):
    act = silu(h @ P['Gs'].T) * (h @ P['Us'].T)
    sg = sigmoid(h @ P['gs'].T)[:, 0]
    y = act @ P['Ds'].T
    return (act, sg, sg[:, None] * y)

def read_block(store, ids, layer=0, k=None, x0=None, removal=None):
    """One block from the weights, float64 (block 0 from the embedding by default; any linear-attention block from a
    given residual x0). Returns a dict of every intermediate and write.
    `removal` (lane MOE, A9): None reads the block exactly as the source module does; a (kind, withdrawn experts) pair,
    as `validate_expert_remove` returns per block, applies that removal to this block's routed experts (`remove_route`)
    and the dict records the edited program, with "router_intact" and "removal" added (the module docstring)."""
    cfg = store.cfg
    eps = cfg['rms_norm_eps']
    k = k or cfg['num_experts_per_tok']
    P = block_params(store, layer)
    if x0 is None:
        x0 = store.rows(PREFIX + 'embed_tokens.weight', ids)
    hn = rmsnorm_zc(x0, P['ln1'], eps)
    if cfg['layer_types'][layer] == 'linear_attention':
        a, head_w, mix_int = gated_deltanet(hn, P, cfg)
    else:
        a, head_w, mix_int = gated_attention(hn, P, cfg)
    x1 = x0 + a
    h = rmsnorm_zc(x1, P['ln2'], eps)
    R = route(h, P['Wr'], k)
    if removal is not None:
        R_intact, R = (R, remove_route(R, k, removal[0], removal[1], block=layer))
    first_out = R['order'][:, k]
    act, y, ew, y9 = experts_forward(h, store, layer, R['chosen'], R['w'], extra=first_out)
    sact, sg, sw = shared_forward(h, P)
    m = ew.sum(1) + sw
    x2 = x1 + m
    out = {'ids': np.asarray(ids), 'x0': x0, 'hn': hn, 'a': a, 'head_w': head_w, 'x1': x1, 'h': h, 'rms_x1': np.sqrt((x1 * x1).mean(-1) + eps), 'router': R, 'act': act, 'y': y, 'expert_w': ew, 'y_first_out': y9, 'shared_act': sact, 'shared_gate': sg, 'shared_w': sw, 'moe': m, 'x2': x2, 'P': P, 'mix': mix_int}
    if removal is not None:
        out['router_intact'] = R_intact
        out['removal'] = (R['kind'], R['withdrawn'])
    return out

def unit_decomposition(store, layer, B):
    """The MoE write by unit: unit (e, j) at token t writes c_tej * down_e[:, j], c = w_e * act_ej; the shared unit j
    writes sg * act_sj * Ds[:, j]. Recomputed unit by unit (an independent summation order from `experts_forward`'s
    matmul), with the residual against the layer's write and each unit's signed share <write_u, m> / ||m||^2."""
    chosen, w, act = (B['router']['chosen'], B['router']['w'], B['act'])
    n, k, F = act.shape
    d = B['moe'].shape[1]
    p = PREFIX + f'layers.{layer}.mlp.experts.'
    m = B['moe']
    mm = (m * m).sum(1)
    recon = np.zeros((n, d))
    share = np.zeros((n, k, F))
    CH = 16
    for e in sorted(np.unique(chosen).tolist()):
        dn = store.get_slice(p + 'down_proj', e)
        rows_all, slots_all = np.nonzero(chosen == e)
        for s in range(0, len(rows_all), CH):
            rows, slots = (rows_all[s:s + CH], slots_all[s:s + CH])
            c = w[rows, slots][:, None] * act[rows, slots]
            unit_w = c[:, :, None] * dn.T[None, :, :]
            np.add.at(recon, rows, unit_w.sum(1))
            share[rows, slots] = (unit_w * m[rows][:, None, :]).sum(-1) / mm[rows][:, None]
    cs = B['shared_gate'][:, None] * B['shared_act']
    Fs = cs.shape[1]
    sshare = np.zeros((n, Fs))
    DsT = B['P']['Ds'].T
    for s in range(0, n, CH):
        sunit = cs[s:s + CH, :, None] * DsT[None, :, :]
        recon[s:s + CH] += sunit.sum(1)
        sshare[s:s + CH] = (sunit * m[s:s + CH][:, None, :]).sum(-1) / mm[s:s + CH][:, None]
    resid = np.abs(recon - m).max(1)
    rel = np.sqrt(((recon - m) ** 2).sum(1) / mm)
    return {'unit_share': share, 'shared_unit_share': sshare, 'resid_max': resid, 'resid_rel': rel}

def final_logits(store, x2, chunk=16384):
    """The truncated model's read-out: RMSNorm_zc(x2; final norm) @ lm_head^T, float64, the output matrix in chunks."""
    import time
    eps = store.cfg['rms_norm_eps']
    xf = rmsnorm_zc(x2, store.get(PREFIX + 'norm.weight'), eps)
    f = store._file('lm_head.weight')
    sl = f.get_slice('lm_head.weight')
    V = sl.get_shape()[0]
    out = np.zeros((x2.shape[0], V))
    for s in range(0, V, chunk):
        t0 = time.perf_counter()
        U = store._np(sl[s:s + chunk], t0)
        out[:, s:s + U.shape[0]] = xf @ U.T
    return (xf, out)
REMOVAL_KINDS = ('zero_write', 'withdraw_renormalize', 'withdraw_next_enters')

def validate_expert_remove(remove, cfg, n_blocks=None, k=None):
    """Check a `remove=` presentation of routed-expert removals; return {block: (kind, frozenset(experts))}.

    TYPED REFUSALS (`RemoveSchemaError`, the toolbox's carve-out base), never a silent no-op: a mapping or a string in
    place of a set of keys; a key that is not a tuple; any kind but "expert" (this backend offers routed-expert removals
    only: its uniform write keys are not built, so ('h', L, hd) / ('mlp', L) / ('neuron', L, j) would match nothing);
    ("expert", block, e) with NO kind (there is no default: the three kinds answer three different questions); a kind
    outside REMOVAL_KINDS; a bool, negative or non-integer index; a block past the blocks read; an expert past the
    block's count; two kinds at one block; withdraw_next_enters leaving fewer than k experts to choose from."""
    if not remove:
        return {}
    if hasattr(remove, 'items') or isinstance(remove, (str, bytes)):
        raise RemoveSchemaError(f"remove= must be a SET of keys, got {type(remove).__name__}. A key is ('expert', block, e, kind) with kind one of {REMOVAL_KINDS}.")
    L = int(cfg['num_hidden_layers'] if n_blocks is None else n_blocks)
    E = int(cfg['num_experts'])
    k = int(k or cfg['num_experts_per_tok'])
    plan = {}
    for key in remove:
        if not isinstance(key, tuple) or not key:
            raise RemoveSchemaError(f"remove key {key!r} is not a non-empty tuple ('expert', block, e, kind).")
        if key[0] != 'expert':
            raise RemoveSchemaError(f"remove key {key!r}: this backend offers the removal of a ROUTED EXPERT only, ('expert', block, e, kind). Its uniform write keys (heads, the shared expert, units) are not built, so this key would match nothing.")
        if len(key) == 3:
            raise RemoveSchemaError(f"remove key {key!r} names no kind. There is no default: name one of {REMOVAL_KINDS} as the fourth element (zero the write with the others' weights held; withdraw it and renormalize the rest; or withdraw it so that the next expert enters).")
        if len(key) != 4:
            raise RemoveSchemaError(f"remove key {key!r} has the wrong arity: ('expert', block, e, kind).")
        block = _index(key, 1, key[1], RemoveSchemaError)
        e = _index(key, 2, key[2], RemoveSchemaError)
        kind = key[3]
        if not isinstance(kind, str) or kind not in REMOVAL_KINDS:
            raise RemoveSchemaError(f'remove key {key!r}: the kind {kind!r} is not one of {REMOVAL_KINDS}.')
        if block >= L:
            raise RemoveSchemaError(f'remove key {key!r} names block {block}, past the {L} blocks this read computes: it would remove NOTHING.')
        if e >= E:
            raise RemoveSchemaError(f"remove key {key!r} names expert {e}, past this block's {E} routed experts: it would remove NOTHING.")
        if block in plan and plan[block][0] != kind:
            raise RemoveSchemaError(f'remove keys name two kinds at block {block} ({plan[block][0]!r} and {kind!r}). One kind per block per call: the kinds do not compose within a block without a further declaration.')
        plan.setdefault(block, (kind, set()))[1].add(e)
    out = {}
    for block, (kind, W) in sorted(plan.items()):
        if kind == 'withdraw_next_enters' and E - len(W) < k:
            raise RemoveSchemaError(f'withdraw_next_enters at block {block} withdraws {len(W)} of {E} experts, leaving fewer than the k = {k} the router chooses.')
        out[block] = (kind, frozenset(W))
    return out

def remove_route(R, k, kind, withdrawn, block=None):
    """The selection and the weights a named removal applies at one block, from the intact router's read `R` (`route`).
    Returns a dict shaped like `route`'s ("logits" the intact router logits, "order", "chosen", "w" the weights APPLIED,
    "gap"), plus "kind" and "withdrawn". zero_write: the intact selection, the withdrawn slots' weights set to 0.
    withdraw_renormalize: the intact selection, the softmax of the chosen logits with the withdrawn slots at -inf.
    withdraw_next_enters: the router's own top-k and softmax over the logits with the withdrawn experts at -inf."""
    W = np.array(sorted((int(e) for e in withdrawn)), dtype=np.int64)
    if kind == 'zero_write':
        keep = ~np.isin(R['chosen'], W)
        return dict(R, w=R['w'] * keep, kind=kind, withdrawn=W)
    if kind == 'withdraw_renormalize':
        keep = ~np.isin(R['chosen'], W)
        empty = np.nonzero(~keep.any(1))[0]
        if len(empty):
            raise RemoveSchemaError(f'withdraw_renormalize at block {block}: every chosen expert is withdrawn at token(s) {empty[:8].tolist()}, so there is nothing to renormalize over.')
        ls = np.where(keep, np.take_along_axis(R['logits'], R['chosen'], 1), -np.inf)
        return dict(R, w=softmax_rows(ls), kind=kind, withdrawn=W)
    if kind == 'withdraw_next_enters':
        lg = np.array(R['logits'], copy=True)
        lg[:, W] = -np.inf
        order = np.argsort(-lg, axis=1, kind='stable')
        chosen = order[:, :k]
        ls = np.take_along_axis(lg, order, 1)
        w = softmax_rows(ls[:, :k])
        gap = ls[:, k - 1] - ls[:, k]
        return {'logits': R['logits'], 'order': order, 'chosen': chosen, 'w': w, 'gap': gap, 'kind': kind, 'withdrawn': W}
    raise RemoveSchemaError(f'the removal kind {kind!r} is not one of {REMOVAL_KINDS}.')

def reforward(store, ids, remove=None, n_blocks=None, k=None):
    """The whole (or the first `n_blocks`) model from the weights, float64, with the named routed-expert removals applied
    at their blocks and every later block recomputed from the changed residual (the from-weights re-forward; the paired
    confirm, never the primary locate). `remove` is a set of ("expert", block, e, kind) keys (`validate_expert_remove`);
    None or empty reads the intact model. Returns {"logits", "x_final", "xf" (the final-normed stream), "blocks" (each
    `read_block`'s dict), "remove" (the validated plan)}. Resident: the blocks are read one after another from `store`;
    the stream with shards released between blocks is not built here (the module docstring)."""
    cfg = store.cfg
    nb = int(cfg['num_hidden_layers'] if n_blocks is None else n_blocks)
    plan = validate_expert_remove(remove, cfg, nb, k)
    x = None
    blocks = []
    for L in range(nb):
        B = read_block(store, ids, layer=L, k=k, x0=x, removal=plan.get(L))
        blocks.append(B)
        x = B['x2']
    xf, logits = final_logits(store, x)
    return {'logits': logits, 'x_final': x, 'xf': xf, 'blocks': blocks, 'remove': plan}
